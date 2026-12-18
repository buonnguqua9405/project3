"""Pretrain VGAE with optional resource and distance supervision."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from config import Config
from models import MNVGAE
from models.vgae_decoders import VGAEDecoders
from torch_geometric.loader import DataLoader
from data.snapshot_dataset import GraphDataset, add_snapshot_args, load_datasets
from train import _atomic_torch_save, _resolve_device, set_seeds
from utils.vgae_loss import edge_logits, graph_losses, recon_loss_sampled


def ranking_metrics(positive, negative):
    """ROC AUC and non-interpolated AP, grouping ties at a common threshold."""
    scores = np.concatenate((positive, negative))
    labels = np.arange(len(scores)) < len(positive)
    order = np.argsort(-scores)
    ends = np.r_[np.flatnonzero(np.diff(scores[order])), len(scores) - 1]
    tp = np.cumsum(labels[order])[ends]
    fp = ends + 1 - tp
    recall = tp / len(positive)
    fpr = fp / len(negative)
    auc = np.sum(np.diff(np.r_[0., fpr]) * (recall + np.r_[0., recall[:-1]]) / 2)
    ap = np.sum(np.diff(np.r_[0., recall]) * tp / (tp + fp))
    return float(auc), float(ap)


def run_epoch(model, loader, device, optimizer=None, seed=42, heads=None, weights=(.5, .5)):
    training = optimizer is not None
    model.train(training)
    if not training:
        noise = torch.Generator(device=device).manual_seed(seed)
        mask_rng = torch.Generator(device=device).manual_seed(seed + 1)
    if heads is not None:
        heads.train(training)
    groups = defaultdict(list)
    with torch.set_grad_enabled(training):
        for data in loader:
            batch = data.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            z, _, mu, logvar = model(batch.x, batch.edge_index, batch=batch.batch)
            if training:
                recon, kl, _, _ = graph_losses(z, mu, logvar, batch)
            else:
                # Estimate expected reconstruction loss with the same four draws
                # every epoch. Ranking uses the actual inference embedding (mu).
                draws = []
                std = torch.exp(.5 * logvar)
                for _ in range(4):
                    sample = mu + std * torch.randn(mu.shape, generator=noise, device=device)
                    reconstruction, kl, _, _ = graph_losses(sample, mu, logvar, batch)
                    draws.append(reconstruction)
                recon = torch.stack(draws).mean(0)
                pos = edge_logits(mu, batch.pos_index)
                neg = edge_logits(mu, batch.neg_index)
            total = recon + kl
            if heads is not None:
                aux = heads(model, batch, mu, None if training else mask_rng)
                total = total + weights[0] * aux[:, 0] + weights[1] * aux[:, 1]
            loss = total.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite VGAE loss")
            if training:
                loss.backward()
                optimizer.step()
            else:
                pos_graph = batch.batch[batch.pos_index[0]].cpu().numpy()
                neg_graph = batch.batch[batch.neg_index[0]].cpu().numpy()
                pos, neg = pos.cpu().numpy(), neg.cpu().numpy()
            if heads is not None:
                extras = aux.detach().cpu().tolist()
            for i, metrics in enumerate(torch.stack((total, recon, kl), 1).detach().cpu().tolist()):
                if not training:
                    metrics.extend(ranking_metrics(pos[pos_graph == i], neg[neg_graph == i]))
                if heads is not None:
                    metrics.extend(extras[i])
                groups[batch.topology[i]].append(metrics)
    result = {key: np.mean(rows, axis=0).tolist() for key, rows in groups.items()}
    result["macro"] = np.mean(list(result.values()), axis=0).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--episode", help="Single episode (legacy mode)")
    inputs.add_argument("--train-dir")
    parser.add_argument("--val-dir")
    add_snapshot_args(parser)
    parser.add_argument("--resource-weight", type=float, default=.5, help="16 features only")
    parser.add_argument("--distance-weight", type=float, default=.5, help="16 features only")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--neg-ratio", type=float, default=1.)
    parser.add_argument("--mask-fraction", type=float, default=.1)
    parser.add_argument("--patience", type=int, default=15, help="0 disables early stopping")
    parser.add_argument("--min-delta", type=float, default=0.)
    parser.add_argument("--out", type=Path, default=Path("pretrained_vgae.pt"))
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.train_dir and not args.val_dir:
        parser.error("--train-dir requires a separate --val-dir")
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 0 or args.min_delta < 0:
        parser.error("Invalid epoch, batch size or early stopping settings")
    if not 0 < args.mask_fraction < 1 or not 0 < args.neg_ratio < math.inf or not 0 < args.lr < math.inf:
        parser.error("Expected a mask fraction in (0,1) and positive finite lr and neg-ratio")
    if args.snapshot_interval < 0 or ("hrl" in args.policies and not args.policy_checkpoint):
        parser.error("Check --snapshot-interval and --policy-checkpoint")
    csv_path = args.csv or args.out.with_suffix(".csv")
    if csv_path.resolve() == args.out.resolve():
        parser.error("Choose distinct checkpoint and CSV paths")
    if args.policy_checkpoint and args.policy_checkpoint.resolve() in (csv_path.resolve(), args.out.resolve()):
        parser.error("Choose outputs distinct from the snapshot policy checkpoint")

    cfg = Config()
    cfg.vgae.d_in = args.features
    weights = (args.resource_weight, args.distance_weight)
    if not all(0 <= w < math.inf for w in weights):
        parser.error("Auxiliary weights must be finite and non-negative")
    device = _resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    train_data, val_data = load_datasets(args)
    # Cached and uncached rollouts must initialize exactly the same encoder.
    set_seeds(args.seed)
    train_loader = DataLoader(GraphDataset(train_data, args.neg_ratio),
                              batch_size=args.batch_size, shuffle=True)
    val_loader = None
    if val_data:
        val_loader = DataLoader(GraphDataset(val_data, mask_fraction=args.mask_fraction, seed=args.seed),
                                batch_size=args.batch_size, shuffle=False)
    model = MNVGAE(cfg).to(device)
    heads = VGAEDecoders(cfg.vgae.d_latent).to(device) if args.features == 16 else None
    params = list(model.parameters()) + (list(heads.parameters()) if heads is not None else [])
    optimizer = torch.optim.Adam(params, lr=args.lr)
    best, reference, stale, best_epoch = math.inf, math.inf, 0, 0
    criterion = "val" if val_loader is not None else "train"
    arch = {key: getattr(cfg.vgae, key) for key in ("d_in", "d_hidden", "d_latent", "temporal")}
    topologies = sorted({s.topology for s in train_data})
    print(f"Graphs={topologies} train={len(train_data)} val={len(val_data)} device={device}", flush=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        extra_cols = ["resource_loss", "distance_loss", "resource_mae", "hop_mae", "delay_mae"]
        writer.writerow(["epoch", "split", "topology", "loss", "recon", "kl", "auc", "ap"]
                        + (extra_cols if heads is not None else []))
        for epoch in range(1, args.epochs + 1):
            results = {"train": run_epoch(model, train_loader, device, optimizer,
                                          heads=heads, weights=weights)}
            if val_loader is not None:
                results["val"] = run_epoch(model, val_loader, device, seed=args.seed,
                                           heads=heads, weights=weights)
            for split, rows in results.items():
                for name, values in rows.items():
                    row = values[:3] + ["", ""] + values[3:] if split == "train" else values
                    writer.writerow([epoch, split, name, *row])
            handle.flush()
            metrics = results[criterion]["macro"]
            score = metrics[0]
            message = f"Epoch {epoch}/{args.epochs} train_loss={results['train']['macro'][0]:.5f}"
            if val_loader is not None:
                message += f" val_loss={score:.5f} AUC={metrics[3]:.4f} AP={metrics[4]:.4f}"
                if heads is not None:
                    message += f" MAE(resource/hop/delay)={metrics[7]:.4f}/{metrics[8]:.3f}/{metrics[9]:.4f}"
            if score < best:
                best, best_epoch = score, epoch
                _atomic_torch_save(dict(
                    vgae=model.state_dict(), pretrain_cfg=arch, topologies=topologies,
                    decoders=heads.state_dict() if heads is not None else None,
                    topology_id=topologies[0] if len(topologies) == 1 else None,
                    epochs=args.epochs, best_epoch=epoch, best_loss=best,
                    selection=criterion, metrics=results,
                    settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                ), str(args.out))
                message += " *"
            if score < reference - args.min_delta:
                reference, stale = score, 0
            else:
                stale += 1
            print(message, flush=True)
            if val_loader is not None and args.patience and stale >= args.patience:
                print(f"Early stopping after {stale} epochs without improvement")
                break
    print(f"Best {criterion} loss={best:.5f} at epoch {best_epoch}: {args.out}")
    print(f"Metrics: {csv_path}")


if __name__ == "__main__":
    main()
