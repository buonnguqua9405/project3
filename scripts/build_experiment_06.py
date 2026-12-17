"""Build the CONUS splits or verify them with --verify. Run from the repo root."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean

import networkx as nx
import numpy as np

from data import parse_episode
from data.generate_episodes import generate_requests

SOURCE = Path("data/testcase/conus_uniform_hard.json")
ROOT = Path("data/experiment_06")
SPLITS = {"train": (20, 1601), "val": (5, 1602), "test": (10, 1603)}
PARAMS = dict(scheme="hard", sim_duration=50, arrival_rate=1.42,
              bandwidth=[1, 10], delay_ratio=[1, 1.2], segments=8, min_segments=2)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.write_bytes((json.dumps(obj, indent=2, allow_nan=False) + "\n").encode())


def check_episode(path, topo, topology_id, seen):
    data = json.loads(path.read_bytes())
    graph, requests, types, tid = parse_episode(path)
    if tid != topology_id or any(data[k] != v for k, v in topo.items()):
        raise ValueError(f"Topology mismatch in {path}")
    rows = data["R"]
    if not rows or len(rows) != len(requests):
        raise ValueError(f"Empty or incomplete episode {path}")
    prev = -1
    for row, req in zip(rows, requests):
        key = json.dumps(row, sort_keys=True, allow_nan=False)
        if key in seen:
            raise ValueError(f"Duplicate request in {path}")
        seen.add(key)
        valid = (prev <= row["T"] < PARAMS["sim_duration"] and row["T"] >= 0
                 and float(row["T"]).is_integer() and req.deadline > req.arrival_time
                 and 1 <= req.bandwidth <= 10 and 2 <= len(req.vnf_sequence) <= 8
                 and all(0 <= fi < len(types) for fi in row["F_r"])
                 and all(n in graph and not graph.nodes[n]["is_function_node"]
                         for n in (req.source, req.dest)))
        if not valid:
            raise ValueError(f"Invalid request in {path}: {key}")
        prev = row["T"]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    data = json.loads(SOURCE.read_bytes())
    topo = {k: data[k] for k in ("V", "E", "F")}
    g, _, _, tid = parse_episode(SOURCE)
    if not nx.is_connected(g) or set(g) != set(range(len(g))):
        raise ValueError("Expected a connected graph with contiguous zero-based IDs")
    manifest = dict(topology=SOURCE.as_posix(), topology_id=tid, source_sha256=digest(SOURCE),
                    nodes=len(g), edges=g.number_of_edges(),
                    servers=sum(v["server"] for v in topo["V"].values()),
                    parameters=PARAMS, splits={})
    target = ROOT / "manifest.json"
    if not args.verify:
        ROOT.mkdir(exist_ok=False)
    seen, seeds = set(), set()
    for split, (count, seed) in SPLITS.items():
        folder = ROOT / split
        if not args.verify:
            folder.mkdir()
        rng = np.random.default_rng(seed)
        rows, files = [], []
        for i in range(count):
            ep_seed = int(rng.integers(0, 2**31))
            if ep_seed in seeds:
                raise ValueError("Repeated episode seed")
            seeds.add(ep_seed)
            path = folder / f"episode_{i:04d}.json"
            if not args.verify:
                requests = generate_requests(**topo, rng=np.random.default_rng(ep_seed), **PARAMS)
                save(path, {**topo, "R": requests})
            episode = check_episode(path, topo, tid, seen)
            rows.extend(episode)
            files.append(dict(file=path.relative_to(ROOT).as_posix(), seed=ep_seed,
                              count=len(episode), sha256=digest(path)))
        lengths = Counter(len(r["F_r"]) for r in rows)
        if set(lengths) != set(range(2, 9)) or len(list(folder.glob("*.json"))) != count:
            raise ValueError(f"Unexpected split contents: {folder}")
        manifest["splits"][split] = dict(seed=seed, requests=len(rows),
            lengths={str(i): lengths[i] for i in sorted(lengths)},
            avg_bw=mean(r["b_r"] for r in rows),
            avg_deadline_budget=mean(r["d_max"] for r in rows),
            avg_per_slot=len(rows) / (count * PARAMS["sim_duration"]), files=files)
        print(split, count, len(rows), lengths, flush=True)
    if args.verify:
        if manifest != json.loads(target.read_bytes()):
            raise ValueError("Manifest or checksum mismatch")
    else:
        save(target, manifest)


if __name__ == "__main__":
    main()
