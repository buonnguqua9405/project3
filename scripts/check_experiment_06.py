"""Smoke-test transfer using only training episodes. No checkpoint writes."""
import gc
import json
import math
from pathlib import Path

import torch

from agents import HLAgent, LLAgent
from config import Config
from data import parse_episode
from env import NFVEnvironment
from models import MNVGAE
from train import encode_graph, run_episode, set_seeds, _validate_ckpt_arch
from utils import ParetoScalarizer


def main():
    torch.set_num_threads(2)
    set_seeds(42)
    cfg = Config()
    cfg.train.seed = 42
    device = torch.device("cpu")
    env = NFVEnvironment(cfg)
    vgae = MNVGAE(cfg)
    hl, ll = HLAgent(cfg, device), LLAgent(cfg, device)
    scalarizer = ParetoScalarizer(cfg)
    train_files = sorted(Path("data/experiment_06/train").glob("episode_*.json"))
    assert len(train_files) == 20
    cogent = Path("data/experiment_02/train/episode_0000.json")
    report = {"seed": 42, "device": "cpu", "split": "train", "checks": []}

    def reset(path):
        g, requests, _, tid = parse_episode(path)
        env.reset(g, requests, tid)
        return len(requests)

    def play(path, optimizer=None):
        n = reset(path)
        training = optimizer is not None
        with torch.set_grad_enabled(training):
            stats = run_episode(env, vgae, hl, ll, optimizer, scalarizer, cfg, device,
                                train=training)
        assert env.total_attempted == n == env.accepted + env.rejected and not env._pending
        assert all(math.isfinite(x) for x in stats.values())
        return dict(file=path.name, requests=n, accepted=env.accepted,
                    hl_updates=stats["hl_updates"], ll_updates=stats["ll_updates"],
                    vgae_loss=stats["vgae_loss"])

    for name in ("last", "best"):
        source = Path(f"runs/experiment_05/{name}.pt")
        ckpt = torch.load(source, weights_only=True, mmap=True, map_location=device)
        _validate_ckpt_arch(ckpt, cfg, check_rl=True)
        env.set_normalization_scales(ckpt["normalization_scales"])
        vgae.load_state_dict(ckpt["vgae"])
        for agent, key in ((hl, "hl_q"), (ll, "ll_q")):
            agent.q_net.load_state_dict(ckpt[key])
            agent.target_net.load_state_dict(ckpt[key])
            agent.q_net.eval()
            agent.epsilon = 0.0
        scalarizer.w_accept, scalarizer.w_cost = ckpt["w_accept"], ckpt["w_cost"]
        epoch = ckpt["epoch"]
        del ckpt
        gc.collect()
        shapes = []
        for path, nodes, servers in ((cogent, 104, 31), (train_files[0], 75, 22),
                                     (cogent, 104, 31)):
            reset(path)
            z, zg, x, edges, _, _ = encode_graph(vgae, env, device, cfg)
            mask = env.build_ll_mask(0.0)
            assert mask.shape == (nodes,) and mask.sum() == servers
            assert z.shape == (nodes, cfg.vgae.d_latent) and x.shape == (nodes, cfg.vgae.d_in)
            assert edges.min() >= 0 and edges.max() < nodes
            assert torch.isfinite(z).all() and torch.isfinite(zg).all()
            shapes.append(dict(nodes=nodes, graph_id=env.topology_id,
                               embedding=list(z.shape), mask=len(mask), servers=servers))
        result = play(train_files[0])
        report["checks"].append(dict(checkpoint=source.as_posix(), epoch=epoch,
                                     shapes=shapes, inference=result))
        print(name, epoch, result, flush=True)

    cfg.train.ablation_mode = "DefaultBaseline"
    baseline = [play(path) for path in train_files]
    total = sum(r["requests"] for r in baseline)
    accepted = sum(r["accepted"] for r in baseline)
    assert 0 < accepted < total
    report["baseline"] = dict(episodes=baseline, requests=total, accepted=accepted)
    print("DefaultBaseline", accepted, total, flush=True)

    # Disposable copy of epoch 29 with new replay buffers and optimizers.
    cfg.train.ablation_mode = "HRL-VGAE"
    assert not hl.buffer.buf and not ll.buffer.buf
    hl.epsilon = ll.epsilon = 0.05
    hl.q_net.train()
    ll.q_net.train()
    optimizer = torch.optim.Adam(vgae.parameters(), lr=cfg.vgae.lr)
    models = {"vgae": vgae, "hl": hl.q_net, "ll": ll.q_net}
    before = {k: [p.detach().clone() for p in m.parameters()] for k, m in models.items()}
    report["training"] = [play(p, optimizer) for p in train_files[:2]]
    for k, m in models.items():
        assert all(torch.isfinite(p).all() for p in m.parameters()), k
        assert any(not torch.equal(a, b) for a, b in zip(before[k], m.parameters())), k
    print("Updates", report["training"])
    output = Path("runs/experiment_06/checks.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
