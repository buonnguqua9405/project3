"""Compare the same HRL-VGAE policy on CONUS validation with WAIT enabled and masked."""
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean

import torch

from config import Config
from data import parse_episode
from env import NFVEnvironment
from evaluate import _load_checkpoint
from train import run_episode, set_seeds


class NoWaitEnvironment(NFVEnvironment):
    """Keep all future features and the retry flag in their original positions."""

    def can_wait(self, sfc):
        return False


@torch.no_grad()
def compare(checkpoint, root, seed):
    cfg = Config()
    cfg.train.seed = seed
    device = torch.device("cpu")
    set_seeds(seed)
    vgae, hl, ll, scalarizer = _load_checkpoint(checkpoint, cfg, device)
    if not cfg.future_wait:
        raise ValueError("Expected a checkpoint trained with --future-wait")
    for model in (vgae, hl.q_net, ll.q_net):
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Non-finite policy parameters")
    print(f"HL={cfg.d_hl_input}, LL={cfg.d_ll_input}, "
          f"WAIT={hl.q_net.wait_head[0].in_features}, objective={cfg.objective}",
          flush=True)
    files = json.loads((root / "manifest.json").read_bytes())["splits"]["val"]["files"]
    rows = []
    for item in files:
        path = root / item["file"]
        graph, reqs, _, tid = parse_episode(path)
        outcomes = {}
        row = dict(file=path.name, rate=item["rate"], requests=len(reqs))
        for mode, cls in (("on", NFVEnvironment), ("off", NoWaitEnvironment)):
            set_seeds(seed)
            hl._tie_rng = random.Random(seed)
            ll._tie_rng = random.Random(seed + 1)
            env = cls(cfg)
            env.reset(graph, reqs, topology_id=tid)
            stats = run_episode(env, vgae, hl, ll, None, scalarizer, cfg, device, train=False)
            ids = {r["sfc_id"] for r in env.outcomes}
            if (len(ids) != len(reqs) or len(env.outcomes) != len(reqs)
                    or env.total_attempted != item["count"] or env._pending or env._deferred):
                raise RuntimeError(f"Inconsistent request accounting: {mode} {path}")
            if mode == "off" and env.waited:
                raise RuntimeError("Masked policy used WAIT")
            outcomes[mode] = {r["sfc_id"] for r in env.outcomes if r["reason"] == "accepted"}
            row[f"accepted_{mode}"] = env.accepted
            row[f"ar_{mode}"] = env.acceptance_ratio()
            if not cfg.ar_only:
                row[f"cost_{mode}"] = env.total_deploy_cost
            row[f"conflicts_{mode}"] = env.rejection_counts["schedule_conflict"]
            if mode == "on":
                row.update(waits=stats["wait_count"], wait_ok=stats["wait_success"])
        row.update(gained=len(outcomes["on"] - outcomes["off"]),
                   lost=len(outcomes["off"] - outcomes["on"]))
        print(path.name, row["accepted_on"], row["accepted_off"], flush=True)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/conus_high_load"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = compare(args.checkpoint, args.data_dir, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    totals = Counter()
    for row in rows:
        totals.update({k: v for k, v in row.items() if k != "file"})
    for mode in ("on", "off"):
        n = totals[f"accepted_{mode}"]
        extra = (f", cost/accepted={totals[f'cost_{mode}'] / max(n, 1):.2f}"
                 if f"cost_{mode}" in totals else "")
        print(f"WAIT {mode}: mean AR={mean(r[f'ar_{mode}'] for r in rows):.4%}, "
              f"pooled AR={n / totals['requests']:.4%}, accepted={n}{extra}")
    print(f"Gained={totals['gained']}, lost={totals['lost']}, "
          f"net={totals['gained'] - totals['lost']:+d}")


if __name__ == "__main__":
    main()
