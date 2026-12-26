#!/usr/bin/env python3
"""Stage 3: hardware counters (GB10 Cortex-X925, 64 KiB 4-way L1D) against the
simulations and predictions at the same geometry (4-way, 256 sets, from the
associativity data set) and the fully associative 64 KiB point.
Output: results/comparison.csv and README.md
"""
import csv, json, os, statistics, subprocess
from collections import defaultdict
from pathlib import Path
import jinja2

HERE = Path(__file__).resolve().parent
HW = HERE.parent
NEWDATA = HW.parent
OUT = Path(os.environ.get("HW_OUT", HW))
ASSOC, SETS, CAP = 4, 256, 65536


def read_sim(path, key_sets=None):
    d = {}
    if path.exists():
        for r in csv.DictReader(open(path)):
            if key_sets is None or int(r["sets"]) == key_sets:
                d[r["kernel"]] = (int(r["misses"]), int(r["total_access"]))
    return d


def main():
    hw = defaultdict(list)
    for r in csv.DictReader(open(OUT / "results" / "gb10.csv")):
        hw[(r["suite"], r["kernel"])].append((int(r["l1d_cache"]), int(r["l1d_cache_refill"])))
    rows = []
    for suite in ("einsum", "polybench"):
        fa = {r["kernel"]: (int(r["misses"]), int(r["total_access"])) for r in csv.DictReader(open(NEWDATA / "cachegrind" / f"{suite}.csv")) if int(r["cache_bytes"]) == CAP}
        hashed = read_sim(NEWDATA / "associativity" / "cachegrind" / f"{suite}-a{ASSOC}.csv", SETS)
        modulo = read_sim(NEWDATA / "associativity" / "cachegrind" / f"{suite}-a{ASSOC}-modulo.csv", SETS)
        preds = {}
        p = NEWDATA / "associativity" / "tables" / "points.csv"
        if p.exists():
            for r in csv.DictReader(open(p)):
                if r["suite"] == suite and int(r["assoc"]) == ASSOC and int(r["sets"]) == SETS:
                    preds[r["kernel"]] = (float(r["predicted"]), float(r["fa_predicted"]))
        for (s, kernel), runs in sorted(hw.items()):
            if s != suite:
                continue
            acc = statistics.median(a for a, _ in runs); rf = statistics.median(b for _, b in runs)
            row = {"suite": suite, "kernel": kernel, "hw_accesses": acc, "hw_refills": rf, "hw_refill_ratio": rf / acc,
                   "refill_cv": statistics.pstdev(b for _, b in runs) / rf if rf else 0.0}
            for name, src in (("fa_sim", fa), ("hashed4_sim", hashed), ("modulo4_sim", modulo)):
                if kernel in src:
                    m, t = src[kernel]; row[name] = m / t; row[f"{name}_accesses"] = t
            if kernel in preds:
                row["pred_4way"], row["pred_fa"] = preds[kernel]
            for name in ("fa_sim", "hashed4_sim", "modulo4_sim", "pred_4way", "pred_fa"):
                if name in row:
                    row[f"hw_minus_{name}_pp"] = 100 * (row["hw_refill_ratio"] - row[name])
            rows.append(row)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("suite", "kernel"), k))
    with open(OUT / "results" / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    big = [r for r in rows if r["hw_refills"] >= 600_000]
    def mad(rs, key):
        xs = [abs(r[key]) for r in rs if key in r]
        return statistics.fmean(xs) if xs else float("nan")
    ctx = {"rows": rows, "big": big,
           "mad_all": {k: mad(rows, f"hw_minus_{k}_pp") for k in ("modulo4_sim", "hashed4_sim", "fa_sim", "pred_4way", "pred_fa")},
           "mad_big": {k: mad(big, f"hw_minus_{k}_pp") for k in ("modulo4_sim", "hashed4_sim", "fa_sim", "pred_4way", "pred_fa")},
           "git": subprocess.run(["git", "-C", str(NEWDATA.parent), "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip()}
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(HW / "templates")), trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True)
    (OUT / "README.md").write_text(env.get_template("summary.md.j2").render(**ctx))
    print(f"[hw] {len(rows)} kernels -> {OUT / 'results' / 'comparison.csv'}, README.md")


if __name__ == "__main__":
    main()
