#!/usr/bin/env python3
"""Prediction cost: time to evaluate a derived model at one cache size.

For every kernel of the accuracy suite, `mrc -i <prediction.json> -c 32768
-b 64` is run REPEATS times; the process wall time (JSON load + spline
evaluation) is recorded. Output: results/prediction-time.csv with the median,
min and the number of turning points (the JSON size that dominates the load).
"""
import csv, json, os, statistics, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEWDATA = HERE.parent.parent
REPO = NEWDATA.parent
MRC = Path(os.environ.get("MRC", REPO / "target" / "release" / "mrc"))
OUT = Path(os.environ.get("COST_OUT", HERE.parent)) / "results"
REPEATS = int(os.environ.get("REPEATS", 20))
CACHE, BLOCK = 32768, 64


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Record the measuring machine next to the results, so the summary names
    # it correctly wherever it is rendered.
    model = subprocess.run(["bash", "-c", "lscpu | grep 'Model name' | sed 's/.*: *//'"], capture_output=True, text=True).stdout.strip()
    (OUT / "machine.txt").write_text(model + "\n")
    rows = []
    for suite in ("einsum", "polybench"):
        for p in sorted((NEWDATA / "predictions" / suite).glob("*.json")):
            n = len(json.load(open(p))["miss_ratio_curve"]["turning_points"])
            times = []
            for _ in range(REPEATS):
                t0 = time.perf_counter()
                subprocess.run([MRC, "-i", p, "-c", str(CACHE), "-b", str(BLOCK)], check=True, capture_output=True)
                times.append(time.perf_counter() - t0)
            rows.append({"suite": suite, "kernel": p.stem, "turning_points": n, "json_bytes": p.stat().st_size,
                         "median_ms": 1000 * statistics.median(times), "min_ms": 1000 * min(times),
                         "max_ms": 1000 * max(times), "repeats": REPEATS})
            print(f"[predict-time] {suite}/{p.stem}: {rows[-1]['median_ms']:.2f} ms ({n} points)")
    with open(OUT / "prediction-time.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"[predict-time] wrote {OUT / 'prediction-time.csv'}")


if __name__ == "__main__":
    sys.exit(main())
