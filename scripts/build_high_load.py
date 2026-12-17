"""Generate a separate high-load CONUS dataset. Run from the repository root."""
import argparse
import hashlib
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np

from data import parse_episode
from data.generate_episodes import generate_requests

SOURCE = Path("data/experiment_06/train/episode_0000.json")
ROOT = Path("data/conus_high_load")
RATES = (5, 15, 30, 50)
SPLITS = {"train": (5, 2701), "val": (2, 2702)}
# Independent Poisson streams. Hard generation uses the unloaded graph.
MIX = ((1, 1, .60), (2, 2, .20), (3, 3, .10), (4, 8, .10))
PARAMS = dict(scheme="hard", sim_duration=50, bandwidth=[1, 10], delay_ratio=[1, 1.2])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def topology():
    src = json.loads(SOURCE.read_bytes())
    return {k: src[k] for k in ("V", "E", "F")}


def generate(job):
    path, seed, rate = job
    topo = topology()
    rng = np.random.default_rng(seed)
    rows = []
    for lo, hi, share in MIX:
        rows.extend(generate_requests(**topo, rng=rng, arrival_rate=rate * share,
                                      min_segments=lo, segments=hi, **PARAMS))
    # Break same-slot ties independently of stream order.
    rng.shuffle(rows)
    rows.sort(key=lambda r: r["T"])
    path.write_bytes(json.dumps({**topo, "R": rows}, allow_nan=False, indent=2).encode())
    print(path.parent.name, path.name, rate, len(rows), flush=True)


def jobs(root):
    for split, (repeats, seed) in SPLITS.items():
        rng = np.random.default_rng(seed)
        for i, rate in enumerate(RATES * repeats):
            yield root / split / f"episode_{i:04d}.json", int(rng.integers(0, 2**31)), rate


def key(r):
    return (r["T"], str(r["st_r"]).lstrip("v"), str(r["d_r"]).lstrip("v"),
            tuple(r["F_r"]), r["b_r"], r["d_max"])


def inspect(root):
    topo = topology()
    seen = set()
    for folder in ("experiment_02", "experiment_06", "testcase"):
        for path in Path("data", folder).rglob("*.json"):
            seen.update(key(r) for r in json.loads(path.read_bytes()).get("R", []))
    result = dict(source=SOURCE.as_posix(), source_sha256=sha(SOURCE), params=PARAMS,
                  rates=list(RATES), length_mix=[list(x) for x in MIX], splits={})
    seeds = set()
    for split, (repeats, master) in SPLITS.items():
        items = [(p, seed, rate) for p, seed, rate in jobs(root) if p.parent.name == split]
        if set((root / split).glob("*.json")) != {p for p, _, _ in items}:
            raise ValueError(f"Unexpected files in {split}")
        files, lengths = [], Counter()
        for path, seed, rate in items:
            raw = json.loads(path.read_bytes())
            if seed in seeds or any(raw[k] != v for k, v in topo.items()):
                raise ValueError(f"Invalid seed or topology in {path}")
            seeds.add(seed)
            g, reqs, types, _ = parse_episode(path)
            if not reqs or len(reqs) != len(raw["R"]):
                raise ValueError(f"Incomplete episode {path}")
            for r, req in zip(raw["R"], reqs):
                ident = key(r)
                if (ident in seen or not 0 <= r["T"] < PARAMS["sim_duration"]
                        or not float(r["T"]).is_integer() or r["T"] != req.arrival_time
                        or not req.arrival_time < req.deadline < math.inf
                        or not 1 <= req.bandwidth <= 10 or not 1 <= req.F_k <= 8
                        or any(g.nodes[n]["is_function_node"] for n in (req.source, req.dest))
                        or any(not 0 <= i < len(types) for i in r["F_r"])):
                    raise ValueError(f"Duplicate or invalid request in {path}: {ident}")
                seen.add(ident)
                lengths[req.F_k] += 1
            files.append(dict(file=path.relative_to(root).as_posix(), seed=seed, rate=rate,
                              count=len(reqs), sha256=sha(path)))
        if set(lengths) != set(range(1, 9)):
            raise ValueError(f"Missing chain lengths in {split}")
        n = sum(lengths.values())
        result["splits"][split] = dict(seed=master, requests=n, files=files,
            lengths={str(i): lengths[i] for i in sorted(lengths)},
            avg_per_slot=n / len(files) / PARAMS["sim_duration"],
            actual_rates={str(rate): mean(f["count"] for f in files if f["rate"] == rate)
                          / PARAMS["sim_duration"] for rate in RATES})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.verify:
        result = inspect(ROOT)
        if result != json.loads((ROOT / "manifest.json").read_bytes()):
            raise ValueError("Manifest mismatch")
    else:
        if ROOT.exists():
            parser.error(f"{ROOT} exists. Use --verify to check it.")
        with TemporaryDirectory(dir=ROOT.parent) as tmp:
            root = Path(tmp) / ROOT.name
            for split in SPLITS:
                (root / split).mkdir(parents=True)
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                list(pool.map(generate, jobs(root)))
            result = inspect(root)
            (root / "manifest.json").write_bytes(json.dumps(result, indent=2).encode())
            root.rename(ROOT)
    for split, stats in result["splits"].items():
        print(split, stats["requests"], stats["actual_rates"], stats["lengths"])


if __name__ == "__main__":
    main()
