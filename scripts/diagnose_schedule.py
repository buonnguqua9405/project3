"""Replay validation and audit conflicts without changing any placement decisions."""
import argparse
import bisect
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import networkx as nx
import torch

from config import Config
from data import parse_episode
from env import NFVEnvironment
from evaluate import _load_checkpoint
from train import run_episode, set_seeds

OUT = Path("runs/schedule_diagnostics")
RUN = Path("runs/experiment_10_high_load")
DATA = Path("data/conus_high_load")


def low(resource, key, t, end):
    # Independent interval check: include value at t and all changes strictly inside.
    xs, ys = resource[f"_{key}_times"], resource[f"_{key}_values"]
    i = bisect.bisect_right(xs, t) - 1
    return min(ys[i:bisect.bisect_left(xs, end)])


def feasible_first(env, req):
    """Check all possible first placements, without requiring a continuation."""
    g, t, v = env.G, env.t, req.vnf_sequence[0]
    graph = nx.Graph()
    graph.add_nodes_from(g)
    for a, b, e in g.edges(data=True):
        if env.get_edge_bw_free(a, b, t) >= req.bandwidth:
            graph.add_edge(a, b, delay=e["delay"])
    _, paths = nx.single_source_dijkstra(graph, req.source, weight="delay")
    for n in env._server_nodes:
        if n not in paths:
            continue
        nd = g.nodes[n]
        route = paths[n]
        candidate = graph
        while True:
            delay = sum(g[a][b]["delay"] for a, b in zip(route, route[1:]))
            end = t + delay + (nd["proc_delay"] + v.delay_at(n))
            if end > req.deadline + 1e-9 or any(
                low(nd, k, t, end) < getattr(v, k + "_req") for k in ("cpu", "ram", "hdd")
            ):
                break
            bad = [(a,b) for a,b in zip(route,route[1:])
                   if low(g[a][b], "bw", t, end) < req.bandwidth]
            if not bad:
                return n
            # Even the fastest route takes this long. No slower route can
            # use any of these links for the full required interval.
            if candidate is graph:
                candidate = graph.copy()
            candidate.remove_edges_from(bad)
            try:
                route = nx.single_source_dijkstra(candidate, req.source, n, weight="delay")[1]
            except nx.NetworkXNoPath:
                break
    return None


class Audit(NFVEnvironment):
    tracing = False

    def commit_sfc(self, sfc, allocations, deploy_cost=0.0):
        success = super().commit_sfc(sfc, allocations, deploy_cost)
        if success:
            for j, item in enumerate(allocations):
                if item[2] > 0:
                    self.reservations.setdefault((item[0], item[6]), []).append(
                        (sfc.sfc_id, j+1, item[7], sfc.arrival_time, item[2], item[4], item[5]))
        return success

    def can_allocate(self, node, path, cpu_req, bw, ram_req, hdd_req, t_start, t_end):
        ok = super().can_allocate(node, path, cpu_req, bw, ram_req, hdd_req, t_start, t_end)
        if self.tracing:
            self.node_fail = []
            if not ok:
                nd = self.G.nodes[node]
                for k, amount in (("cpu", cpu_req), ("ram", ram_req), ("hdd", hdd_req)):
                    free = low(nd, k, t_start, t_end)
                    if free >= amount:
                        continue
                    xs, ys = nd[f"_{k}_times"], nd[f"_{k}_values"]
                    i = bisect.bisect_right(xs, t_start)
                    j = next(j for j in range(i, len(xs)) if ys[j] < amount)
                    assert t_start < xs[j] < t_end and ys[i-1] >= amount
                    self.node_fail.append(dict(node=node, resource=k, start=t_start, end=t_end,
                                               need=amount, initial=ys[i-1], drop_time=xs[j],
                                               at_drop=ys[j], minimum=free))
        return ok

    def find_stage(self, source, target, sfc, start, held_path, vnf=None, trees=None, failures=None):
        if not self.tracing:
            return super().find_stage(source, target, sfc, start, held_path, vnf, trees, failures)
        self.node_fail = []
        before = failures["schedule_conflict"]
        result = super().find_stage(source, target, sfc, start, held_path, vnf, trees, failures)
        if failures["schedule_conflict"] > before:
            tag = "vnf" if vnf else "destination"
            self.causes[tag].append((target, self.node_fail))
        return result

    def placement_options(self, source, sfc, index, start, held_path):
        self.causes = {"vnf": [], "destination": []}
        self.tracing = True
        mask, opts = super().placement_options(source, sfc, index, start, held_path)
        self.tracing = False
        ctx = self.failure_context
        if opts or ctx.get("reason") != "schedule_conflict":
            return mask, opts
        stage = ctx["stage"]
        candidates = self.causes[stage]
        assert candidates
        types = Counter()
        for _, drops in candidates:
            types["+".join(d["resource"] for d in drops) or "bw"] += 1
        first = index == 0 and stage == "vnf"
        alternate = feasible_first(self, sfc) if first else None
        wait = None
        if first and start + 1 < sfc.deadline:
            # Read-only hypothetical probe. No other request is processed.
            _, later = super().placement_options(source, sfc, index, start + 1, held_path)
            wait = len(later)
            self.failure_context = ctx
        example = next((d for _, drops in candidates for d in drops), None)
        if first and example:
            n, drop = example["node"], example["drop_time"]
            example["reserved_by"] = self.reservations.get((n,drop), [])
        self.audit.append(dict(sfc_id=sfc.sfc_id, time=start, length=sfc.F_k,
                               index=index+1, stage=stage, candidates=len(candidates),
                               node=sum(bool(d) for _,d in candidates), bw=types["bw"],
                               causes=dict(types), alternative=alternate, wait_options=wait,
                               example=example, failures=ctx["candidate_failures"]))
        return mask, opts


def replay(item):
    torch.set_num_threads(1)
    set_seeds(42)
    device = torch.device("cpu")
    cfg = Config()
    cfg.train.seed = 42
    v,h,l,s = _load_checkpoint(OUT / "policy.pt", cfg, device)
    path = DATA / item["file"]
    g, reqs, _, tid = parse_episode(path)
    env = Audit(cfg)
    env.reservations = {}
    env.audit = []
    env.reset(g,reqs,tid)
    with torch.no_grad():
        run_episode(env,v,h,l,None,s,cfg,device,train=False)
    actual = {r["sfc_id"]:r["reason"] for r in env.outcomes}
    assert len(actual) == item["count"] and not env._pending
    assert {r["sfc_id"] for r in env.audit} == {i for i,r in actual.items() if r=="schedule_conflict"}
    (OUT / path.name).write_text(json.dumps(env.audit, allow_nan=False),encoding="utf-8")
    print(path.stem,len(env.audit),flush=True)
    return path.name, actual


def summarize(items):
    rows = []
    for item in items:
        path = OUT / Path(item["file"]).name
        for record in json.loads(path.read_bytes()):
            example = record["example"] or {}
            owner = example.get("reserved_by", [])
            rows.append(dict(
                file=path.name, rate=item["rate"], sfc_id=record["sfc_id"],
                stage=record["stage"], vnf_index=record["index"], length=record["length"],
                start=record["time"], node_conflicts=record["node"], link_conflicts=record["bw"],
                alternative_node=record["alternative"], options_after_one_slot=record["wait_options"],
                sample_node=example.get("node"), resource=example.get("resource"),
                required=example.get("need"), free_at_start=example.get("initial"),
                interval_end=example.get("end"), first_drop=example.get("drop_time"),
                free_after_drop=example.get("at_drop"),
                sample_owner_id=owner[0][0] if owner else None,
                owner_vnf_index=owner[0][1] if owner else None,
                owner_arrival=owner[0][3] if owner else None,
            ))
    with (OUT / "conflicts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for rate in ["all", *sorted({item["rate"] for item in items})]:
        group = [r for r in rows if rate in ("all", r["rate"])]
        first = [r for r in group if r["stage"] == "vnf" and r["vnf_index"] == 1]
        print(rate, "total", len(group), "first", len(first),
              "immediate", sum(r["alternative_node"] is not None for r in first),
              "after one slot", sum(bool(r["options_after_one_slot"]) for r in first))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached",action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if not args.cached:
        c = torch.load(RUN / "best.pt", map_location="cpu", weights_only=True, mmap=True)
        assert c["epoch"] == 2
        torch.save({k:c[k] for k in ("vgae","hl_q","ll_q","arch_cfg","epoch","w_accept",
                                    "w_cost","normalization_scales")}, OUT/"policy.pt")
        del c
    items = json.loads((DATA/"manifest.json").read_bytes())["splits"]["val"]["files"]
    with ProcessPoolExecutor(max_workers=5) as pool:
        results = dict(pool.map(replay, sorted(items,key=lambda x:-x["count"])))
    with (RUN/"training_log_requests.csv").open() as f:
        expected = {(Path(r["file"]).name,int(r["sfc_id"])):r["reason"] for r in csv.DictReader(f)
                    if r["epoch"]=="2" and r["split"]=="validation"}
    assert expected == {(p,i):r for p,rows in results.items() for i,r in rows.items()}
    print("Matched",len(expected))
    summarize(items)
