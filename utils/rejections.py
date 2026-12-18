"""Per-request outcomes and disjoint primary rejection counts."""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


class RejectionLog:
    def __init__(self, output):
        stem = Path(output).with_suffix("")
        stem.parent.mkdir(parents=True, exist_ok=True)
        self.details = Path(f"{stem}_requests.csv")
        self.summary = Path(f"{stem}_rejections.csv")
        self.groups = defaultdict(Counter)
        self.started = False

    def record(self, env, path, epoch, split, episode, weight=None):
        counts = Counter(row["reason"] for row in env.outcomes)
        accepted = counts.pop("accepted", 0)
        if (accepted != env.accepted or counts != env.rejection_counts
                or sum(counts.values()) != env.rejected
                or len(env.outcomes) != env.total_attempted
                or len({row["sfc_id"] for row in env.outcomes}) != env.total_attempted
                or (env._dataset_mode and len(env._all_requests) != env.total_attempted)):
            raise RuntimeError(f"Inconsistent SFC accounting for {path}")

        arrivals = Counter(math.floor(row["arrival"]) for row in env.outcomes)
        mode = env.cfg.train.ablation_mode
        common = dict(mode=mode, split=split, epoch=epoch, scan_weight=weight)
        fields = [*common, "episode", "file", "sfc_id", "arrival", "decision_time", "deadline",
                  "length", "arrivals_in_slot", "reason", "stage", "vnf_index", "stage_start",
                  "servers", "after_cpu", "after_ram", "after_hdd", "after_stage",
                  "after_destination", "candidate_failures", "waited"]
        with self.details.open("a" if self.started else "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            if not self.started:
                writer.writeheader()
            for row in env.outcomes:
                load = arrivals[math.floor(row["arrival"])]
                details = {**common, "episode": episode, "file": path, **row, "arrivals_in_slot": load}
                details["candidate_failures"] = json.dumps(row.get("candidate_failures", {}), sort_keys=True)
                writer.writerow(details)
                for group, value in (("all", "all"), ("length", row["length"]), ("arrivals_in_slot", load)):
                    self.groups[mode, split, epoch, weight, group, value][row["reason"]] += 1
        self.started = True

    def flush(self):
        reasons = ["cpu", "ram", "hdd", "bandwidth", "no_path", "deadline",
                   "schedule_conflict", "no_server", "invalid_duration"]
        with self.summary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["mode", "split", "epoch", "scan_weight", "group", "value",
                             "total", "accepted", "rejected", *reasons])
            for key, counts in sorted(self.groups.items()):
                total = sum(counts.values())
                writer.writerow([*key, total, counts["accepted"], total - counts["accepted"],
                                 *(counts[name] for name in reasons)])
