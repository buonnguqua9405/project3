"""Compare existing policies on every high-load validation episode."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

from scripts.eval_testcases import MODELS, OUT as WEIGHTS, evaluate_case, extract

ROOT = Path("data/conus_high_load")
OUT = Path("runs/high_load_validation")
NAMES = [*MODELS, "DefaultBaseline"]


def save(filename, rows):
    with (OUT / filename).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(files):
    rows = []
    by_length = []
    reasons_seen = set()
    for name in NAMES:
        total_by_size, accepted_by_size = Counter(), Counter()
        for f in files:
            path = ROOT / f["file"]
            data = json.loads((OUT / name / path.name).read_bytes())
            if data["sha256"] != f["sha256"] or data["requests"] != f["count"]:
                raise ValueError(f"Input mismatch for {name} {path}")
            with (OUT / name / (path.stem + "_requests.csv")).open(newline="") as source:
                details = list(csv.DictReader(source))
            counts = Counter(r["reason"] for r in details)
            if (len(details) != f["count"] or {int(r["sfc_id"]) for r in details} != set(range(f["count"]))
                    or counts.pop("accepted", 0) != data["accepted"] or counts != Counter(data["reasons"])):
                raise ValueError(f"Inconsistent results for {name} {path}")
            reasons_seen.update(counts)
            raw = json.loads(path.read_bytes())["R"]
            for r in details:
                request = raw[int(r["sfc_id"])]
                length = int(r["length"])
                if length != len(request["F_r"]) or float(r["arrival"]) != request["T"]:
                    raise ValueError(f"Request mismatch for {name} {path}")
                total_by_size[length] += 1
                accepted_by_size[length] += int(r["reason"] == "accepted")
            rows.append(dict(rate=f["rate"], **data))
        for size, total in sorted(total_by_size.items()):
            a = accepted_by_size[size]
            by_length.append(dict(model=name, length=size, requests=total, accepted=a,
                                  ar_pct=round(100 * a / total, 4)))
    save("by_length.csv", by_length)
    save("episodes.csv", [dict(r, reasons=json.dumps(r["reasons"])) for r in rows])
    groups = []
    for rate in ["all", *sorted({f["rate"] for f in files})]:
        for name in NAMES:
            selected = [r for r in rows if r["model"] == name and rate in ("all", r["rate"])]
            total = sum(r["requests"] for r in selected)
            a = sum(r["accepted"] for r in selected)
            reasons = sum((Counter(r["reasons"]) for r in selected), Counter())
            groups.append(dict(rate=rate, model=name, requests=total, accepted=a,
                               mean_ar_pct=100 * mean(r["ar"] for r in selected),
                               pooled_ar_pct=100 * a / total,
                               cost_per_sfc=sum(r["cost"] for r in selected)/a if a else None,
                               **{k: reasons[k] for k in sorted(reasons_seen)}))
    save("summary.csv", groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cached-weights", action="store_true", help="Use verified policy extracts from testcase_eval")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    files = json.loads((ROOT / "manifest.json").read_bytes())["splits"]["val"]["files"]
    for f in files:
        if hashlib.sha256((ROOT / f["file"]).read_bytes()).hexdigest() != f["sha256"]:
            raise ValueError(f"Checksum failed for {f['file']}")
    if not args.summary_only:
        WEIGHTS.mkdir(parents=True, exist_ok=True)
        if not args.cached_weights:
            for name in MODELS:
                extract(name)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            tasks = [pool.submit(evaluate_case, ROOT / f["file"], name, output=OUT,
                                 split="validation", episode=i)
                     for i, f in sorted(enumerate(files, 1), key=lambda item: -item[1]["count"])
                     for name in NAMES]
            for index, task in enumerate(as_completed(tasks), 1):
                r = task.result()
                print(index, len(tasks), r["scenario"], r["model"], r["accepted"], flush=True)
    summarize(files)


if __name__ == "__main__":
    main()
