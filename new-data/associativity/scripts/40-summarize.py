#!/usr/bin/env python3
"""Stage 4: errors of the set-associativity transformation and README.

For every (suite, kernel, A, S): the transformed curve (assoc-conv output,
cache size in lines) evaluated at A*S lines, against hashed Cachegrind at the
same geometry (and hashed Dinero IV where A is a power of two). Error in
percentage points. The README describes the full data set, so a partial one gets
only the tables. The unhashed 12-way Cachegrind run (modulo set mapping)
is reported separately to show what the uniform-placement assumption buys.
"""
import bisect
import csv
import json
import os
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import jinja2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from smith import assoc_miss_ratio  # noqa: E402
ADIR = HERE.parent
OUT = Path(os.environ.get("ASSOC_OUT", ADIR))
NEWDATA = ADIR.parent
FA_PREDS = Path(os.environ.get("FA_PREDS_DIR", NEWDATA / "predictions"))
REPO = NEWDATA.parent
ASSOCS = [2, 4, 8, 12, 16]
SETS = [1 << k for k in range(10)]


def env_lists():
    script = f'source "{NEWDATA}/scripts/00-env.sh"; echo "${{EINSUM_KERNELS[*]}}"; echo "${{POLYBENCH_KERNELS[*]}}"'
    out = subprocess.check_output(["bash", "-c", script], text=True).splitlines()
    return {"einsum": out[0].split(), "polybench": out[1].split()}


def curve_at(tp, mr, lines):
    i = bisect.bisect_right(tp, lines) - 1
    return mr[max(i, 0)] if tp else float("nan")


def read_sim(path):
    d = {}
    if path.exists():
        for r in csv.DictReader(open(path)):
            d[(r["kernel"], int(r["sets"]))] = (int(r["misses"]), int(r["total_access"]))
    return d


def dist(xs):
    xs = sorted(xs)
    if not xs:
        return None
    q = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))]
    return {"n": len(xs), "mean": statistics.fmean(xs), "median": statistics.median(xs), "p90": q(0.9),
            "max": max(xs), "within_1pp": sum(x <= 1 for x in xs) / len(xs)}


def main():
    kernels = env_lists()
    tables = OUT / "tables"; tables.mkdir(exist_ok=True, parents=True)
    points, agreement = [], []
    fa = {}
    for suite in ("einsum", "polybench"):
        for kernel in kernels[suite]:
            p = FA_PREDS / suite / f"{kernel}.json"
            if p.exists():
                d = json.load(open(p))
                c = d["miss_ratio_curve"]
                total = int(str(d["total_count"]).split()[0])
                fa[(suite, kernel)] = (c["turning_points"], c["miss_ratio"], total, c["turning_points"][-1] / total)
        for a in ASSOCS:
            cg = read_sim(OUT / "cachegrind" / f"{suite}-a{a}.csv")
            mod = read_sim(OUT / "cachegrind" / f"{suite}-a{a}-modulo.csv")
            d4 = read_sim(OUT / "dinero" / f"{suite}-a{a}.csv")
            simulated = set(cg) | set(mod) | set(d4)
            for kernel in kernels[suite]:
                sets = [s for s in SETS if (kernel, s) in simulated]
                if not sets:
                    continue
                if (suite, kernel) not in fa:
                    sys.exit(f"no prediction for {suite}/{kernel} in {FA_PREDS}")
                fa_tp, fa_mr, total, floor = fa[(suite, kernel)]
                # Cross-check against assoc-conv's full-curve conversion where it exists.
                pred_path = OUT / "predictions" / suite / f"{kernel}-a{a}.json"
                conv = None
                if pred_path.exists():
                    c = json.load(open(pred_path))["miss_ratio_curve"]
                    conv = (c["turning_points"], c["miss_ratio"])
                for s in sets:
                    lines = a * s
                    raw = assoc_miss_ratio(np.asarray(fa_tp), np.asarray(fa_mr), a, s)
                    pred = max(raw, floor)  # single-run floor as in the FA data set
                    fa_pred = max(curve_at(fa_tp, fa_mr, lines), floor)
                    row = {"suite": suite, "kernel": kernel, "assoc": a, "sets": s, "cache_bytes": lines * 64,
                           "predicted": pred, "fa_predicted": fa_pred}
                    if conv and conv[0][0] <= lines <= conv[0][-1]:
                        row["assoc_conv"] = curve_at(conv[0], conv[1], lines)
                        row["eval_vs_conv"] = abs(raw - row["assoc_conv"])
                    # Dinero (exact replay of the hashed access sequence) is the
                    # primary simulator; hashed Cachegrind is the cross-check —
                    # its program carries register spills that count as references.
                    if (kernel, s) in d4:
                        m, t = d4[(kernel, s)]
                        row["dinero"] = m / t
                        row["error_pp"] = 100 * abs(pred - m / t)
                        row["fa_error_pp"] = 100 * abs(fa_pred - m / t)
                    if (kernel, s) in cg:
                        m, t = cg[(kernel, s)]
                        row["cachegrind"] = m / t
                        row["cachegrind_error_pp"] = 100 * abs(pred - m / t)
                        row["cachegrind_extra_refs"] = t - total
                        if "dinero" in row:
                            agreement.append({"suite": suite, "kernel": kernel, "assoc": a, "sets": s,
                                              "miss_diff": abs(m - d4[(kernel, s)][0]),
                                              "ratio_diff_pp": 100 * abs(m / t - row["dinero"]),
                                              "cachegrind_extra_refs": t - total})
                        if "error_pp" not in row:  # no Dinero point: fall back
                            row["error_pp"] = row["cachegrind_error_pp"]
                            row["fa_error_pp"] = 100 * abs(fa_pred - m / t)
                    if (kernel, s) in mod:
                        m, t = mod[(kernel, s)]
                        row["modulo"] = m / t
                        row["modulo_vs_hashed_pp"] = 100 * abs(m / t - row.get("cachegrind", float("nan")))
                        row["modulo_error_pp"] = 100 * abs(pred - m / t)
                    points.append(row)
    if not points:
        sys.exit(f"no simulation results in {OUT}")
    fields = ["suite", "kernel", "assoc", "sets", "cache_bytes", "predicted", "fa_predicted", "dinero", "error_pp",
              "fa_error_pp", "cachegrind", "cachegrind_error_pp", "cachegrind_extra_refs", "modulo",
              "modulo_vs_hashed_pp", "modulo_error_pp", "assoc_conv", "eval_vs_conv"]
    with open(tables / "points.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in points:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    if agreement:
        with open(tables / "agreement.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(agreement[0].keys())); w.writeheader()
            for r in agreement:
                w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})

    # summaries
    by_assoc = []
    for suite in ("einsum", "polybench"):
        for a in ASSOCS:
            sub = [r for r in points if r["suite"] == suite and r["assoc"] == a and "error_pp" in r]
            d = dist(r["error_pp"] for r in sub)
            if d:
                e = {"suite": suite, "assoc": a, **d}
                e["fa_mean"] = statistics.fmean(r["fa_error_pp"] for r in sub)
                dd = [r["cachegrind_error_pp"] for r in sub if "cachegrind_error_pp" in r]
                e["cachegrind_mean"] = statistics.fmean(dd) if dd else float("nan")
                mm = [r["modulo_error_pp"] for r in sub if "modulo_error_pp" in r]
                e["modulo_mean"] = statistics.fmean(mm) if mm else float("nan")
                by_assoc.append(e)
    by_sets = []
    for a in ASSOCS:
        for s in SETS:
            sub = [r for r in points if r["assoc"] == a and r["sets"] == s and "error_pp" in r]
            if sub:
                by_sets.append({"assoc": a, "sets": s, "cache_bytes": a * s * 64, "n": len(sub),
                                "mean": statistics.fmean(r["error_pp"] for r in sub), "max": max(r["error_pp"] for r in sub)})
    by_kernel = []
    for suite in ("einsum", "polybench"):
        for kernel in kernels[suite]:
            if not any(r["suite"] == suite and r["kernel"] == kernel for r in points):
                continue
            e = {"suite": suite, "kernel": kernel}
            for a in ASSOCS:
                sub = [r["error_pp"] for r in points if r["suite"] == suite and r["kernel"] == kernel and r["assoc"] == a and "error_pp" in r]
                e[f"a{a}_mean"] = statistics.fmean(sub) if sub else float("nan")
                e[f"a{a}_max"] = max(sub) if sub else float("nan")
            fa_sub = [r["fa_error_pp"] for r in points if r["suite"] == suite and r["kernel"] == kernel and "fa_error_pp" in r]
            e["fa_curve_mean"] = statistics.fmean(fa_sub) if fa_sub else float("nan")
            by_kernel.append(e)
    for name, rows in (("by-assoc", by_assoc), ("by-sets", by_sets), ("by-kernel", by_kernel)):
        if rows:
            with open(tables / f"{name}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
                for r in rows:
                    w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    if len(by_kernel) < len(kernels["einsum"]) + len(kernels["polybench"]):
        print(f"[summarize] {len(points)} points of {len(by_kernel)} kernels -> {tables}")
        return
    worst = sorted((r for r in points if "error_pp" in r), key=lambda r: -r["error_pp"])[:10]
    conv_checked = [r for r in points if "eval_vs_conv" in r]
    conv_max = max((r["eval_vs_conv"] for r in conv_checked), default=float("nan"))
    overall = dist(r["error_pp"] for r in points if "error_pp" in r)
    extra = [a["cachegrind_extra_refs"] for a in agreement]
    ctx = {"kernels": kernels, "assocs": ASSOCS, "sets": SETS, "points": points, "by_assoc": by_assoc,
           "by_sets": by_sets, "by_kernel": by_kernel, "worst": worst, "overall": overall,
           "agreement_max_pp": max((a["ratio_diff_pp"] for a in agreement), default=0),
           "agreement_mean_pp": statistics.fmean(a["ratio_diff_pp"] for a in agreement) if agreement else 0,
           "agreement_n": len(agreement), "extra_refs_max": max(extra, default=0), "conv_checked": len(conv_checked), "conv_max": conv_max,
           "git": subprocess.run(["git", "-C", str(REPO), "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip()}
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(ADIR / "templates")), trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True)
    (OUT / "README.md").write_text(env.get_template("summary.md.j2").render(**ctx))
    print(f"[summarize] {len(points)} points -> {tables}, {OUT / 'README.md'}")


if __name__ == "__main__":
    main()
