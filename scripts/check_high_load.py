"""Measure one training episode per load without updating weights."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from config import Config
from data import parse_episode
from env import NFVEnvironment
from evaluate import _load_checkpoint
from train import run_episode, set_seeds

ROOT = Path("data/conus_high_load")
OUT = Path("runs/high_load_check")


def play(job):
    rate, path, policy, weights = job
    torch.set_num_threads(1)
    set_seeds(42)
    cfg = Config()
    cfg.train.seed = 42
    cfg.train.ablation_mode = policy
    device = torch.device("cpu")
    v, h, l, s = _load_checkpoint(weights, cfg, device)
    g, requests, _, tid = parse_episode(path)
    env = NFVEnvironment(cfg)
    env.reset(g, requests, tid)
    with torch.no_grad():
        run_episode(env, v, h, l, None, s, cfg, device, train=False)
    if env.total_attempted != len(requests) or env._pending:
        raise RuntimeError(f"Incomplete run on {path}")
    result = dict(rate=rate, path=path.as_posix(), policy=policy, requests=len(requests),
                  accepted=env.accepted, ar=env.acceptance_ratio(), reasons=dict(env.rejection_counts))
    print(rate, policy, env.accepted, len(requests), flush=True)
    return result


def main():
    from tempfile import TemporaryDirectory
    files = json.loads((ROOT / "manifest.json").read_bytes())["splits"]["train"]["files"]
    sample = {}
    for f in files:
        sample.setdefault(f["rate"], ROOT / f["file"])
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        source = Path("runs/experiment_09/best.pt")
        weights = Path(tmp) / "weights.pt"
        ckpt = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
        keys = ("vgae", "hl_q", "ll_q", "arch_cfg", "w_accept", "w_cost", "normalization_scales")
        torch.save({k: ckpt[k] for k in keys}, weights)
        epoch = ckpt["epoch"]
        del ckpt
        jobs = [(r, path, policy, weights) for r, path in sample.items()
                for policy in ("DefaultBaseline", "HRL-VGAE")]
        with ProcessPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(play, jobs))
    (OUT / "pilot.json").write_text(json.dumps(dict(source=source.as_posix(), epoch=epoch,
        seed=42, results=results), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
