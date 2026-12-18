"""Materialize CPU-only VGAE snapshots from committed NFV resource timelines."""
import hashlib
import json
from pathlib import Path
import random
from functools import lru_cache
import networkx as nx

import torch
from torch_geometric.data import Data

from config import Config
from data import discover_episodes, get_node_features_from_graph, parse_episode
from data.loader import structural_features
from env import NFVEnvironment
from utils.vgae_loss import non_edges, sample_negatives


def _links(edges, delays):
    return tuple((u, v, d) for (u, v), d in zip(edges.T.tolist(), delays.tolist()) if u < v)


@lru_cache(maxsize=32)
def distance_targets(n, links):
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_weighted_edges_from(links)
    hops = dict(nx.all_pairs_shortest_path_length(graph))
    delays = dict(nx.all_pairs_dijkstra_path_length(graph))
    pairs = [(u, v) for u in graph for v in hops[u] if u < v]
    target = torch.tensor([(hops[u][v], delays[u][v]) for u, v in pairs], dtype=torch.float32)
    return torch.tensor(pairs).T, target, target.amax(0).clamp_min(1e-8)


class GraphDataset(torch.utils.data.Dataset):
    """PyG offsets *_index fields when batching. Sample negatives before batching."""

    def __init__(self, snapshots, neg_ratio=1., mask_fraction=0., seed=42):
        self.items = []
        self.training = mask_fraction == 0
        self.neg_ratio = neg_ratio
        rng = torch.Generator().manual_seed(seed)
        pair_rng = torch.Generator().manual_seed(seed)
        for sample in snapshots:
            full = sample.edge_index
            pos = full[:, full[0] < full[1]]
            negatives = non_edges(full, sample.num_nodes)
            if not pos.size(1) or (not self.training and not negatives.size(1)):
                raise ValueError(f"Need edges and validation non-edges in {sample.episode}")
            x, edges = sample.x, full
            if not self.training:
                # Mask both directions and remove the hidden edges' contribution
                # to degree and mean link utilization (columns 5 and 4).
                count = max(1, round(pos.size(1) * mask_fraction))
                pos = pos[:, torch.randperm(pos.size(1), generator=rng)[:count]]
                hidden = torch.zeros((sample.num_nodes, sample.num_nodes), dtype=torch.bool)
                hidden[pos[0], pos[1]] = True
                hidden[pos[1], pos[0]] = True
                visible = ~hidden[full[0], full[1]]
                edges = full[:, visible]
                degree = torch.bincount(edges[0], minlength=sample.num_nodes)
                used = x.new_zeros(sample.num_nodes).index_add_(0, edges[0], sample.edge_util[visible])
                x = x.clone()
                if x.size(1) == 16:
                    links = _links(edges, sample.edge_delay[visible])
                    x[:, [8, 9, 10, 11, 15]] = torch.tensor(structural_features(len(x), links))
                    x[:, 6] = (degree - used) / degree.clamp_min(1)
                    x[:, 7] = 0
                    x[:, 7].scatter_reduce_(0, edges[0], 1 - sample.edge_util[visible],
                                            reduce="amin", include_self=False)
                else:
                    x[:, 4] = used / degree.clamp_min(1)
                    x[:, 5] = degree / max(1, sample.num_nodes - 1)
            item = Data(x=x, edge_index=edges, pos_index=pos, neg_index=negatives,
                        topology=sample.topology)
            if x.size(1) == 16:
                # Distances are supervision only, never input to the encoder.
                pairs, targets, scale = distance_targets(len(x), _links(full, sample.edge_delay))
                ids = torch.randperm(len(targets), generator=pair_rng)[:128]
                item.pair_index = pairs[:, ids]
                item.distance = targets[ids]
                item.scale = scale[None, :]
            self.items.append(item)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        if not self.training:
            return item
        return Data(**{**item.to_dict(), "neg_index": sample_negatives(
            item.neg_index, item.pos_index.size(1), self.neg_ratio)})


def _place(env, req, rng):
    """FIFO rollout. Pick either a random feasible node or the one with most free CPU."""
    current, start, held, allocations = req.source, env.t, [req.source], []
    destination = None
    for i, vnf in enumerate(req.vnf_sequence):
        _, options = env.placement_options(current, req, i, start, held)
        if not options:
            env.reject_sfc(req, allocations, **env.failure_context)
            return
        node = (rng.choice(list(options)) if rng else
                max(options, key=lambda u: env.get_node_cpu_free(u, start)))
        path, end, destination = options[node]
        item = (node, path, vnf.cpu_req, req.bandwidth, vnf.ram_req, vnf.hdd_req, start, end)
        if not env.allocate(*item):
            env.reject_sfc(req, allocations)
            return
        allocations.append(item)
        held.extend(path[1:])
        current, start = node, end
    if not req.F_k:
        destination = env.find_stage(current, req.dest, req, start, held)
    if destination is not None:
        path, end = destination
        item = (req.dest, path, 0., req.bandwidth, 0., 0., start, end)
        if env.allocate(*item):
            env.commit_sfc(req, allocations + [item])
            return
    env.reject_sfc(req, allocations)


def _snapshot(env, t, name, episode, policy, features):
    edges = list(env.G.edges())
    pairs = torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous()
    util = torch.tensor([1 - env.get_edge_bw_free(u, v, t) / env.G[u][v]["bw_total"]
                         for u, v in edges], dtype=torch.float32)
    x = get_node_features_from_graph(env.G, features, t)
    delay = torch.tensor([env.G[u][v]["delay"] for u, v in edges], dtype=torch.float32)
    return dict(x=torch.from_numpy(x), edge_index=torch.cat([pairs, pairs.flip(0)], 1),
                edge_util=util.repeat(2), edge_delay=delay.repeat(2),
                topology=name, episode=episode, slot=t, policy=policy)


def episode_snapshots(path, interval=5, policy="greedy", seed=42, name=None, hrl=None, features=8):
    graph, requests, _, tid = parse_episode(path)
    if sorted(graph) != list(range(len(graph))):
        raise ValueError(f"Non-contiguous node IDs in {path}")
    env = NFVEnvironment(hrl[0] if hrl else Config())
    env.reset(graph, requests, topology_id=tid)
    meta = (name or tid, Path(path).name, policy, features)
    samples = [_snapshot(env, 0, *meta)]
    if not requests or interval == 0:
        return samples
    if policy == "hrl":
        from train import run_episode, set_seeds
        cfg, vgae, hl, ll, scalarizer = hrl
        set_seeds(seed)
        hl._tie_rng = random.Random(seed)
        ll._tie_rng = random.Random(seed + 1)
        with torch.no_grad():
            run_episode(env, vgae, hl, ll, None, scalarizer, cfg, torch.device("cpu"), train=False)
    else:
        rng = random.Random(seed) if policy == "random" else None
        while True:
            for req in list(env.queue):
                env.remove_sfc_from_queue(req)
                _place(env, req, rng)
            if env.step_time():
                break
    if env.total_attempted != len(requests) or env._pending or env._deferred:
        raise RuntimeError(f"Incomplete snapshot rollout for {path}")
    # The environment keeps the entire history. A commit never changes slots
    # preceding its arrival. Slot 0 above is the unloaded, pre-arrival state.
    for t in range(interval, int(requests[-1].arrival_time) + 1, interval):
        samples.append(_snapshot(env, t, *meta))
    return samples


def paths_for(folder):
    paths = [Path(p) for p in discover_episodes(str(folder))]
    if not paths:
        raise ValueError(f"No episode_*.json in {folder}")
    return paths


def load_split(paths, split, interval, policies, seed, cache_dir=None, checkpoint=None, features=8):
    if interval < 0 or not paths:
        raise ValueError("Expected a non-negative interval and at least one episode")
    if "hrl" in policies and not checkpoint:
        raise ValueError("The hrl policy requires --policy-checkpoint")
    manifest = paths[0].parent.parent / "manifest.json"
    info = json.loads(manifest.read_bytes()).get("splits", {}) if manifest.is_file() else {}
    files = info.get(paths[0].parent.name, {}).get("files", [])
    names = {Path(f["file"]).name: f.get("network") for f in files if isinstance(f, dict) and "file" in f}
    signature = dict(version=1, seed=seed, interval=interval, policies=list(policies),
                     sources=[(p.name, names.get(p.name), hashlib.sha256(p.read_bytes()).hexdigest())
                              for p in paths])
    if "hrl" in policies:
        signature["checkpoint"] = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    if features == 16:
        signature["features"] = 16
    cache = Path(cache_dir) / f"{split}.pt" if cache_dir else None
    if cache and cache.is_file():
        payload = torch.load(cache, map_location="cpu", weights_only=True)
        if payload["signature"] == signature:
            print(f"[{split}] Cached {len(payload['samples'])} snapshots", flush=True)
            return [Data(**s) for s in payload["samples"]]
    hrl = None
    if "hrl" in policies:
        from evaluate import _load_checkpoint
        cfg = Config()
        hrl = (cfg, *_load_checkpoint(checkpoint, cfg, torch.device("cpu")))
    samples = []
    for i, path in enumerate(paths):
        for policy in policies:
            samples.extend(episode_snapshots(path, interval, policy, seed + i, names.get(path.name),
                                             hrl if policy == "hrl" else None, features))
        print(f"[{split}] {i+1}/{len(paths)} {path.name} | snapshots={len(samples)}", flush=True)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        torch.save(dict(signature=signature, samples=samples), tmp)
        tmp.replace(cache)
    return [Data(**s) for s in samples]


def add_snapshot_args(parser):
    parser.add_argument("--features", type=int, choices=[8, 16], default=8)
    parser.add_argument("--snapshot-dir", type=Path, help="Optional cache of train.pt and val.pt")
    parser.add_argument("--snapshot-interval", type=int, default=5, help="0 for unloaded graphs only")
    parser.add_argument("--policies", nargs="+", choices=["greedy", "random", "hrl"], default=["greedy"])
    parser.add_argument("--policy-checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=42)


def load_datasets(args):
    train = [Path(args.episode)] if getattr(args, "episode", None) else paths_for(args.train_dir)
    val = paths_for(args.val_dir) if args.val_dir else []
    hashes = {hashlib.sha256(p.read_bytes()).digest() for p in train}
    if any(hashlib.sha256(p.read_bytes()).digest() in hashes for p in val):
        raise ValueError("An episode is present in both training and validation")
    return [load_split(paths, split, args.snapshot_interval, args.policies, args.seed + offset,
                       args.snapshot_dir, args.policy_checkpoint, args.features) if paths else []
            for paths, split, offset in [(train, "train", 0), (val, "val", 100000)]]
