"""Build or verify the three-network SFC dataset from the repository root."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import networkx as nx
import numpy as np

from data import parse_episode
from data.generate_episodes import generate_requests
from scripts.build_high_load import MIX, PARAMS, RATES, key, sha


ROOT = Path("data/multi_topology")
NETWORKS = ("cogent", "conus", "nsf")
SPLITS = {
    "train": (3101, ("uniform", "urban", "rural")),
    "val": (3102, ("uniform",)),
    "test": (3103, ("centers",)),
}


def source(network, layout):
    return Path("data/testcase") / f"{network}_{layout}_hard.json"


def static_data(path):
    data = json.loads(path.read_bytes())
    return {k: data[k] for k in ("V", "E", "F")}


def jobs():
    for split, (seed, layouts) in SPLITS.items():
        rng = np.random.default_rng(seed)
        i = 0
        for layout in layouts:
            for rate in RATES:
                for network in NETWORKS:
                    yield dict(file=f"{split}/episode_{i:04d}.json", network=network,
                               layout=layout, rate=rate, seed=int(rng.integers(0, 2**31)))
                    i += 1


def generate_network(root, name):
    cache = {}
    for job in jobs():
        if job["network"] != name:
            continue
        topo = static_data(source(name, job["layout"]))
        rng = np.random.default_rng(job["seed"])
        rows = []
        for lo, hi, share in MIX:
            rows.extend(generate_requests(**topo, rng=rng, arrival_rate=job["rate"] * share,
                                         min_segments=lo, segments=hi, routing_cache=cache, **PARAMS))
        rng.shuffle(rows)
        rows.sort(key=lambda r: r["T"])
        path = root / job["file"]
        path.write_bytes(json.dumps({**topo, "R": rows}, allow_nan=False, indent=2).encode())
        print(job["file"], name, job["layout"], job["rate"], len(rows), flush=True)


def verify(root):
    seen = set()
    for folder in ("testcase", "experiment_02", "experiment_06", "conus_high_load",
                   "train", "topologies", "cogent_uniform_hard"):
        for path in (Path("data") / folder).rglob("*.json"):
            seen.update(key(r) for r in json.loads(path.read_bytes()).get("R", []))
    for path in [*Path("data").glob("*.json"), *Path("train").glob("*.json")]:
        seen.update(key(r) for r in json.loads(path.read_bytes()).get("R", []))

    manifest = dict(params=PARAMS, rates=list(RATES), length_mix=[list(x) for x in MIX],
                    sources={}, splits={})
    expected = {j["file"] for j in jobs()}
    if expected != {p.relative_to(root).as_posix() for p in root.glob("*/*.json")}:
        raise ValueError("Unexpected dataset file list")
    graphs, seeds = {}, set()
    for split, (master, layouts) in SPLITS.items():
        files = []
        counts = Counter()
        lengths = {network: Counter() for network in NETWORKS}
        for job in jobs():
            path = root / job["file"]
            if path.parent.name != split:
                continue
            name = job["network"]
            src = source(name, job["layout"])
            raw = json.loads(path.read_bytes())
            if job["seed"] in seeds or any(raw[k] != v for k, v in static_data(src).items()):
                raise ValueError(f"Seed or source mismatch in {path}")
            seeds.add(job["seed"])
            graph, requests, catalog, tid = parse_episode(path)
            edges = frozenset(tuple(sorted(e)) for e in graph.edges())
            if (not nx.is_connected(graph) or set(graph) != set(range(len(graph)))
                    or graphs.setdefault(name, edges) != edges
                    or not requests or len(requests) != len(raw["R"])):
                raise ValueError(f"Invalid graph or request count in {path}")
            servers = {u for u, d in graph.nodes(data=True) if d["is_function_node"]}
            manifest["sources"][src.as_posix()] = dict(
                sha256=sha(src), topology_id=tid, nodes=len(graph), edges=len(edges),
                servers=len(servers), vnf_types=len(catalog))
            for row, req in zip(raw["R"], requests):
                ident = key(row)
                if (ident in seen or not 0 <= row["T"] < PARAMS["sim_duration"]
                        or not float(row["T"]).is_integer() or req.arrival_time != row["T"]
                        or not req.arrival_time < req.deadline < math.inf
                        or not 1 <= req.bandwidth <= 10 or not 1 <= req.F_k <= 8
                        or any(n not in graph or n in servers for n in (req.source, req.dest))
                        or any(v.cpu_req <= 0 for v in req.vnf_sequence)):
                    raise ValueError(f"Duplicate or invalid request in {path}: {ident}")
                seen.add(ident)
                lengths[name][req.F_k] += 1
            counts[name] += len(requests)
            files.append(dict(**job, count=len(requests), sha256=sha(path),
                              source=src.as_posix(), topology_id=tid))
        if any(set(c) != set(range(1, 9)) for c in lengths.values()):
            raise ValueError(f"Missing chain lengths in {split}")
        manifest["splits"][split] = dict(
            seed=master, layouts=list(layouts), requests=sum(counts.values()),
            by_network=dict(counts), files=files,
            lengths={n: {str(k): c[k] for k in sorted(c)} for n, c in lengths.items()})
    if len(set(graphs.values())) != len(NETWORKS):
        raise ValueError("Expected three distinct networks")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        result = verify(ROOT)
        if result != json.loads((ROOT / "manifest.json").read_bytes()):
            raise ValueError("Manifest mismatch")
    else:
        if ROOT.exists():
            parser.error(f"{ROOT} already exists. Use --verify to inspect it.")
        with TemporaryDirectory(dir=ROOT.parent) as tmp:
            root = Path(tmp) / ROOT.name
            for split in SPLITS:
                (root / split).mkdir(parents=True)
            with ProcessPoolExecutor(max_workers=len(NETWORKS)) as pool:
                list(pool.map(generate_network, [root] * len(NETWORKS), NETWORKS))
            result = verify(root)
            (root / "manifest.json").write_bytes(json.dumps(result, indent=2).encode())
            root.rename(ROOT)
    for split, stats in result["splits"].items():
        print(split, len(stats["files"]), stats["requests"], stats["by_network"])


if __name__ == "__main__":
    main()
