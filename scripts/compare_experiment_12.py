"""Paired validation only, with checkable per-request outcomes for each policy."""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, stdev

ROOT = Path("runs/experiment_12_multi_topology")
OUT = ROOT / "comparison"
DATA = Path("data/multi_topology")


def policy_path(tag):
    return OUT / f"{tag}_policy.pt"


def prepare(tag):
    import torch
    path = policy_path(tag)
    if not path.exists() or path.stat().st_mtime_ns < (ROOT / f"{tag}.pt").stat().st_mtime_ns:
        full = torch.load(ROOT / f"{tag}.pt", map_location="cpu", mmap=True, weights_only=True)
        keys = ("arch_cfg", "epoch", "w_accept", "w_cost", "normalization_scales",
                "ablation_mode", "vgae", "hl_q", "ll_q")
        torch.save({k: full[k] for k in keys}, path)
    policy = torch.load(path, map_location="cpu", weights_only=True)
    assert policy["epoch"] == (9 if tag == "best" else 10)
    return policy["w_accept"]


def evaluate(job):
    import torch
    from train import Config, NFVEnvironment, run_episode, set_seeds, total_deploy_cost
    from data import parse_episode
    from data.snapshot_dataset import _place
    from evaluate import _load_checkpoint
    from scripts.check_future_wait import NoWaitEnvironment

    label, tag, weight, wait, seed, f = job
    torch.set_num_threads(1)
    set_seeds(seed)
    cfg = Config()
    cfg.train.seed = seed
    path = DATA / f["file"]
    g, reqs, _, tid = parse_episode(path)
    if tag:
        cpu = torch.device("cpu")
        v, h, l, s = _load_checkpoint(policy_path(tag), cfg, cpu)
        assert h.epsilon == l.epsilon == 0 and cfg.future_wait
        env = (NFVEnvironment if wait else NoWaitEnvironment)(cfg)
        env.reset(g, reqs, topology_id=tid)
        with torch.no_grad():
            run_episode(env, v, h, l, None, s, cfg, cpu, train=False,
                        fixed_weight=(weight, 1 - weight))
    else:
        class CostEnv(NFVEnvironment):
            def commit_sfc(self, sfc, allocations, deploy_cost=0):
                return super().commit_sfc(sfc, allocations, total_deploy_cost(self.G, allocations, cfg))

        if label == "greedy_edf":
            cfg.train.ablation_mode = "DefaultBaseline"
        env = CostEnv(cfg)
        env.reset(g, reqs, topology_id=tid)
        rng = random.Random(seed) if label.startswith("random") else None
        while True:
            queue = list(env.queue)
            if rng:
                rng.shuffle(queue)
            elif label.startswith("greedy_edf"):
                queue.sort(key=lambda q: q.deadline)
            for req in queue:
                env.remove_sfc_from_queue(req)
                _place(env, req, rng)
            if env.step_time():
                break
    rows = sorted(env.outcomes, key=lambda r: r["sfc_id"])
    assert [r["sfc_id"] for r in rows] == list(range(f["count"]))
    assert env.total_attempted == len(reqs) and not env._pending and not env._deferred
    assert not env.waited or wait
    accepted = [r for r in rows if r["reason"] == "accepted"]
    assert env.accepted == len(accepted)
    out = dict(policy=label, weight=weight, seed=seed, network=f["network"], rate=f["rate"],
               file=f["file"], n=len(reqs), accepted=len(accepted), ar=env.acceptance_ratio(),
               single=sum(r["length"] == 1 for r in accepted),
               vnfs=sum(r["length"] for r in accepted), cost=env.total_deploy_cost,
               conflicts=env.rejection_counts["schedule_conflict"], waits=len(env.waited),
               wait_ok=sum(r["waited"] for r in accepted))
    detail = [[r["reason"], r["waited"]] for r in rows]
    return out, detail


def save(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_results(files, policies, summary):
    random_runs = [x for x in summary if x["policy"].startswith("random_")]
    save("random_stats.csv", [
        dict(metric=k, mean=mean(x[k] for x in random_runs), sd=stdev(x[k] for x in random_runs))
        for k in random_runs[0] if k not in ("policy", "weight")
    ])
    pairs = []
    for label, tag, weight, wait, seed in policies:
        if not wait:
            continue
        off = "no_wait" if label == "best" else label + "_off"
        for f in files:
            on_row, on_ids = json.loads((OUT / (label + "_" + Path(f["file"]).name)).read_bytes())
            off_row, off_ids = json.loads((OUT / (off + "_" + Path(f["file"]).name)).read_bytes())
            assert len(on_ids) == len(off_ids) == f["count"] and off_row["waits"] == 0
            gained = [a for (a, b) in zip(on_ids, off_ids) if a[0] == "accepted" != b[0]]
            lost = sum(b[0] == "accepted" != a[0] for a, b in zip(on_ids, off_ids))
            net = len(gained) - lost
            assert net == on_row["accepted"] - off_row["accepted"]
            pairs.append(dict(policy=label, weight=weight, network=f["network"], rate=f["rate"],
                              file=f["file"], n=f["count"], ar_on=on_row["ar"], ar_off=off_row["ar"],
                              waits=on_row["waits"], wait_ok=on_row["wait_ok"],
                              gained=len(gained), gained_after_wait=sum(a[1] for a in gained),
                              lost=lost, net=net))
    save("wait_pairs.csv", pairs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--reuse", action="store_true", help="Reuse episodes only if code and inputs are unchanged")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    files = json.loads((DATA / "manifest.json").read_bytes())["splits"]["val"]["files"]
    assert len(files) == 12 and sum(f["count"] for f in files) == 14998
    for f in files:
        assert hashlib.sha256((DATA / f["file"]).read_bytes()).hexdigest() == f["sha256"]
    a, b = prepare("best"), prepare("last")
    policies = [("best", "best", a, True, 42), ("no_wait", "best", a, False, 42),
                ("greedy_edf", None, None, False, 42), ("greedy_fifo", None, None, False, 42),
                ("last", "last", b, True, 42), ("last_at_best", "last", a, True, 42),
                ("best_at_last", "best", b, True, 42)]
    policies.append(("greedy_edf_same_route", None, None, False, 42))
    policies += [(f"random_{s}", None, None, False, s) for s in range(42, 47)]
    policies += [(f"w{w}", "best", w, True, 42) for w in (0, .25, .5, .75, 1)]
    policies += [(label + "_off", tag, w, False, seed)
                 for label, tag, w, wait, seed in policies if wait and label != "best"]
    jobs = [(*p, f) for f in files for p in policies]
    jobs.sort(key=lambda j: -j[-1]["count"] * (1 if j[1] else .25))
    counts = Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = []
        for job in jobs:
            path = OUT / (job[0] + "_" + Path(job[-1]["file"]).name)
            if not (args.reuse and path.exists() and
                    (not job[1] or path.stat().st_mtime_ns >= policy_path(job[1]).stat().st_mtime_ns)):
                futures.append(pool.submit(evaluate, job))
        for future in as_completed(futures):
            row, details = future.result()
            path = OUT / (row["policy"] + "_" + Path(row["file"]).name)
            path.write_text(json.dumps([row, details]), encoding="utf8")
            counts[row["policy"]] += 1
            if counts.total() % 10 == 0:
                print(counts.total(), "/", len(futures), flush=True)
    episodes, summary = [], []
    for label, tag, weight, wait, seed in policies:
        group = [json.loads((OUT / (label + "_" + Path(f["file"]).name)).read_bytes())[0] for f in files]
        episodes.extend(group)
        n = sum(x["accepted"] for x in group)
        summary.append(dict(policy=label, weight=weight, macro=mean(x["ar"] for x in group),
                            pooled=n/14998, accepted=n, cost_per_sfc=sum(x["cost"] for x in group)/n,
                            **{k:sum(x[k] for x in group) for k in
                               ("single","vnfs","conflicts","waits","wait_ok")},
                            **{k:mean(x["ar"] for x in group if x["network"] == k)
                               for k in ("cogent","conus","nsf")}))
    save("episodes.csv", episodes)
    save("summary.csv", summary)
    paired_results(files, policies, summary)


if __name__ == "__main__":
    main()
