"""Evaluate every raw data/testcase JSON independently, with no learning."""
import argparse
import csv
import gc
import hashlib
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

import torch

from config import Config
from data import parse_episode
from env import NFVEnvironment
from evaluate import _load_checkpoint
from train import run_episode, set_seeds
from utils.rejections import RejectionLog

MODELS = {"Cogent": ("05/last", 40), "Finetune": ("08/best", 8), "CONUS": ("09/best", 25)}
OUT = Path("runs/testcase_eval")
SEED = 42


def extract(name):
    src, epoch = MODELS[name]
    path = Path("runs/experiment_" + src + ".pt")
    c = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if c["epoch"] != epoch:
        raise ValueError(f"Unexpected checkpoint epoch in {path}")
    keys = ("vgae", "hl_q", "ll_q", "arch_cfg", "epoch", "w_accept", "w_cost", "normalization_scales")
    torch.save({k: c[k] for k in keys}, OUT / (name + ".pt"))


def evaluate_case(path, name, *, output=OUT, split="testcase", episode=1):
    torch.set_num_threads(1)
    set_seeds(SEED)
    cfg = Config()
    cfg.train.seed = SEED
    baseline = name == "DefaultBaseline"
    cfg.train.ablation_mode = "DefaultBaseline" if baseline else "HRL-VGAE"
    device = torch.device("cpu")
    policy = "Cogent" if baseline else name
    v, h, l, s = _load_checkpoint(OUT / (policy + ".pt"), cfg, device)
    random.seed(SEED)
    h._tie_rng = random.Random(SEED)
    l._tie_rng = random.Random(SEED + 1)
    graph, reqs, _, tid = parse_episode(path)
    env = NFVEnvironment(cfg)
    env.reset(graph, reqs, tid)
    with torch.no_grad():
        stats = run_episode(env, v, h, l, None, s, cfg, device, train=False)
    if env.total_attempted != len(reqs) or env._pending:
        raise RuntimeError(f"Incomplete evaluation {name} {path}")
    target = output / name / (path.stem + ".json")
    log = RejectionLog(target)
    log.record(env, str(path), 0 if baseline else MODELS[name][1], split, episode)
    log.flush()
    row = dict(model=name, scenario=path.stem, topology=path.stem.split("_")[0],
               requests=len(reqs), accepted=env.accepted, rejected=env.rejected,
               ar=stats["acceptance_ratio"], cost=env.total_deploy_cost,
               avg_cost=stats["avg_cost_per_accepted"] if env.accepted else None,
               servers=len(env._server_nodes), avg_length=mean(r.F_k for r in reqs),
               single_vnf=sum(r.F_k == 1 for r in reqs),
               first_arrival=reqs[0].arrival_time, last_arrival=reqs[-1].arrival_time,
               sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               reasons=dict(env.rejection_counts))
    target.write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf-8")
    return row


def write_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(files, names):
    rows = []
    dashboard = {}
    lengths = defaultdict(Counter)
    comparisons = []
    for path in files:
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        requests = json.loads(path.read_bytes())["R"]
        scenario = {"scenario": path.stem, "requests": len(requests)}
        dashboard[path.stem] = {}
        for name in names:
            row = json.loads((OUT / name / path.name).read_bytes())
            if row["sha256"] != sha or row["model"] != name:
                raise ValueError(f"Unexpected input for {path} {name}")
            seen = set()
            outcomes = Counter()
            detail = OUT / name / (path.stem + "_requests.csv")
            with detail.open(encoding="utf-8", newline="") as handle:
                for event in csv.DictReader(handle):
                    i = int(event["sfc_id"])
                    size = int(event["length"])
                    if (i in seen or i < 0 or i >= len(requests)
                            or size != len(requests[i]["F_r"])
                            or float(event["arrival"]) != requests[i]["T"]):
                        raise ValueError(f"Invalid SFC {i} in {detail}")
                    seen.add(i)
                    outcomes[event["reason"]] += 1
                    lengths[name, size][event["reason"]] += 1
            if (len(seen) != len(requests) or outcomes.pop("accepted", 0) != row["accepted"]
                    or outcomes != Counter(row["reasons"])):
                raise ValueError(f"Invalid outcome counts in {detail}")
            scenario[name] = round(100 * row["ar"], 4)
            dashboard[path.stem][name] = dict(row)
            row["reasons"] = json.dumps(row["reasons"], sort_keys=True)
            rows.append(row)
        comparisons.append(scenario)
    write_csv("comparison.csv", comparisons)
    write_csv("by_length.csv", [
        dict(model=name, length=size, requests=sum(counts.values()), accepted=counts["accepted"],
             ar_pct=round(100 * counts["accepted"] / sum(counts.values()), 4))
        for (name, size), counts in sorted(lengths.items())
    ])
    write_csv("scenarios.csv", rows)
    summary = []
    for group in ["all", *sorted({r["topology"] for r in rows}), "easy", "normal", "hard"]:
        for name in names:
            z = [r for r in rows if r["model"] == name
                 and group in ("all", r["topology"], r["scenario"].split("_")[-1])]
            a = sum(r["accepted"] for r in z)
            n = sum(r["requests"] for r in z)
            summary.append(dict(group=group, model=name, cases=len(z), requests=n, accepted=a,
                                mean_ar_pct=round(100 * mean(r["ar"] for r in z), 4),
                                pooled_ar_pct=round(100 * a/n, 4),
                                cost_per_sfc=round(sum(r["cost"] for r in z)/a, 2) if a else None))
    write_csv("summary.csv", summary)
    template = Path(__file__).with_name("testcase_report.html").read_text(encoding="utf-8")
    (OUT / "report.html").write_text(
        template.replace("DATA_HERE", json.dumps(dashboard, allow_nan=False).replace("<", "\\u003c")),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="Reuse extracted weights and finished cases for the same run")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(Path("data/testcase").glob("*.json"))
    names = [*MODELS, "DefaultBaseline"]
    for name in MODELS:
        if not args.resume or not (OUT / (name + ".pt")).exists():
            extract(name)
            gc.collect()
    jobs = [(p, n) for p in files for n in names if not (args.resume and (OUT / n / p.name).exists())]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(evaluate_case, *job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            r = future.result()
            print(i, len(jobs), r["model"], r["scenario"], r["accepted"], flush=True)
    summarize(files, names)
