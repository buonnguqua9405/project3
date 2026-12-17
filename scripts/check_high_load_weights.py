"""Evaluate high-load checkpoints at the same Pareto preference as the source."""
import csv
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import torch

from config import Config
from data import parse_episode
from env import NFVEnvironment
from evaluate import _load_checkpoint
from train import run_episode, set_seeds

ROOT = Path("runs/experiment_10_high_load")
DATA = Path("data/conus_high_load")


def evaluate(job):
    weights, item = job
    torch.set_num_threads(1)
    set_seeds(42)
    cfg = Config()
    cfg.train.seed = 42
    device = torch.device("cpu")
    v, h, l, s = _load_checkpoint(weights, cfg, device)
    random.seed(42)
    g, requests, _, tid = parse_episode(DATA / item["file"])
    env = NFVEnvironment(cfg)
    env.reset(g, requests, tid)
    with torch.no_grad():
        run_episode(env, v, h, l, None, s, cfg, device, train=False,
                    fixed_weight=(s.w_accept, s.w_cost))
    assert env.total_attempted == len(requests) == item["count"] and not env._pending
    return dict(model=weights.stem, file=item["file"], rate=item["rate"], n=len(requests),
                w_accept=s.w_accept, w_cost=s.w_cost, accepted=env.accepted,
                ar=env.acceptance_ratio(), cost=env.total_deploy_cost)


def main():
    files = json.loads((DATA / "manifest.json").read_bytes())["splits"]["val"]["files"]
    source = torch.load("runs/testcase_eval/Finetune.pt", map_location="cpu", weights_only=True)
    results = []
    with TemporaryDirectory(dir=ROOT) as tmp, ProcessPoolExecutor(max_workers=5) as pool:
        tasks = []
        for name in ("best", "last"):
            c = torch.load(ROOT / (name + ".pt"), map_location="cpu", weights_only=True, mmap=True)
            assert c["finetune_source"]["epoch"] == source["epoch"] == 8
            weights = Path(tmp) / (name + ".pt")
            payload = {key: c[key] for key in source}
            payload.update(w_accept=source["w_accept"], w_cost=source["w_cost"])
            torch.save(payload, weights)
            del c, payload
            print(name, "ready", flush=True)
            tasks.extend(pool.submit(evaluate, (weights, item))
                         for item in sorted(files, key=lambda x: -x["count"]))
        results = [t.result() for t in tasks]
    with (ROOT / "fixed_preference.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    for name in ("best", "last"):
        r = [x for x in results if x["model"] == name]
        a = sum(x["accepted"] for x in r)
        print(name, a, 100 * mean(x["ar"] for x in r), sum(x["cost"] for x in r)/a)


if __name__ == "__main__":
    main()
