#!/usr/bin/env python3
"""Stage 5: fold predictions and simulations into tables and render README.md.

Inputs  predictions/<suite>/<kernel>.json, cachegrind/<suite>.csv,
        dinero/<suite>.csv, validation/einsum-ports.csv, predictions/timing.csv
Outputs tables/curves.csv       long table: every (kernel, source, size) point
        tables/errors.csv       per (suite, kernel, simulator) error statistics
        tables/agreement.csv    Cachegrind vs Dinero at their common sizes
        tables/suite-summary.csv
        README.md               rendered from templates/summary.md.j2, for all kernels only

The model's miss-ratio curve is a right-continuous step function of the cache
size in lines: for C lines the predicted ratio is r_i with t_i <= C < t_{i+1}
(the working set of every reuse with turning point t_i fits).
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

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("NEWDATA_OUT", HERE.parent))
SRC = HERE.parent
BLOCK = 64


def sh(*cmd, default=""):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
    except Exception:
        return default


def env_from_shell():
    """Kernel lists and grids straight from 00-env.sh, so nothing is duplicated."""
    script = f'source "{HERE}/00-env.sh"; ' \
             'echo "${EINSUM_KERNELS[*]}"; echo "${POLYBENCH_KERNELS[*]}"; ' \
             'cachegrind_sizes | paste -sd,; dinero_sizes | paste -sd,; ' \
             'echo "${ANALYZER_FLAGS[*]}"; echo $MAX_DENSE_BYTES $MAX_CACHE_BYTES'
    out = subprocess.check_output(["bash", "-c", script], text=True).splitlines()
    return {
        "einsum": out[0].split(),
        "polybench": out[1].split(),
        "cg_sizes": [int(x) for x in out[2].split(",")],
        "d4_sizes": [int(x) for x in out[3].split(",")],
        "analyzer_flags": out[4],
        "max_dense": int(out[5].split()[0]),
        "max_cache": int(out[5].split()[1]),
    }


class Model:
    def __init__(self, path):
        d = json.load(open(path))
        c = d["miss_ratio_curve"]
        self.t = [float(x) for x in c["turning_points"]]
        self.r = [float(x) for x in c["miss_ratio"]]
        tc = str(d["total_count"]).split()[0]
        self.total = int(tc)
        at = d.get("analysis_time") or {}
        self.analysis_seconds = at.get("secs", 0) + at.get("nanos", 0) / 1e9
        self.footprint_lines = self.t[-1]
        # Single-run floor: the imaginary reuses that --infinite-repeat turns
        # into hits once the cache holds the footprint are cold misses on a
        # real run, so the curve is clamped at footprint / accesses.
        self.floor = self.footprint_lines / self.total

    def ratio(self, cache_bytes):
        lines = cache_bytes / BLOCK
        i = bisect.bisect_right(self.t, lines) - 1
        return max(self.floor, self.r[max(i, 0)])


def read_sim(path):
    rows = defaultdict(dict)  # kernel -> size -> (misses, total)
    if not path.exists():
        return rows
    for row in csv.DictReader(open(path)):
        rows[row["kernel"]][int(row["cache_bytes"])] = (int(row["misses"]), int(row["total_access"]))
    return rows


def human(n):
    for unit, div in (("MiB", 1 << 20), ("KiB", 1 << 10)):
        if n >= div and n % div == 0:
            return f"{n // div} {unit}"
    return f"{n} B"


def human_approx(n):
    """Rounded size for non-integral byte counts (footprints)."""
    for unit, div in (("MiB", 1 << 20), ("KiB", 1 << 10)):
        if n >= div:
            return f"{n / div:.1f} {unit}"
    return f"{n:.0f} B"


def pct(x, nd=2):
    return f"{100 * x:.{nd}f}"


def main():
    env = env_from_shell()
    tables = ROOT / "tables"
    tables.mkdir(exist_ok=True)
    curves, errors, agreement = [], [], []
    per_suite = {}
    models = {}
    for suite in ("einsum", "polybench"):
        cg = read_sim(ROOT / "cachegrind" / f"{suite}.csv")
        d4 = read_sim(ROOT / "dinero" / f"{suite}.csv")
        suite_errs = {"cachegrind": [], "dinero": []}
        for kernel in env[suite]:
            mpath = ROOT / "predictions" / suite / f"{kernel}.json"
            if not mpath.exists():
                print(f"missing prediction {mpath}", file=sys.stderr)
                continue
            m = Model(mpath)
            models[(suite, kernel)] = m
            # model curve: its own turning points (as bytes) so the plot can step it
            for t, r in zip(m.t, m.r):
                curves.append([suite, kernel, "model", f"{t * BLOCK:.6g}", f"{max(r, m.floor):.8g}", "", m.total])
            for name, sim in (("cachegrind", cg), ("dinero", d4)):
                pts = sim.get(kernel, {})
                errs = []
                for size in sorted(pts):
                    misses, total = pts[size]
                    sr = misses / total
                    pr = m.ratio(size)
                    curves.append([suite, kernel, name, size, f"{sr:.8g}", misses, total])
                    errs.append((abs(pr - sr) * 100, size, sr, pr))
                if not errs:
                    continue
                fp = m.footprint_lines * BLOCK
                suite_errs[name].extend((e[0], e[1], fp) for e in errs)
                window = [e[0] for e in errs if e[1] >= 1024]
                worst = max(errs)
                errors.append({
                    "suite": suite, "kernel": kernel, "simulator": name, "points": len(errs),
                    "mae_pp": statistics.fmean(e[0] for e in errs),
                    "median_pp": statistics.median(e[0] for e in errs),
                    "max_pp": worst[0], "max_at_bytes": worst[1],
                    "max_at_sim_pct": 100 * worst[2], "max_at_model_pct": 100 * worst[3],
                    "mean_sim_miss_pct": 100 * statistics.fmean(e[2] for e in errs),
                    "within_1pp": sum(e[0] <= 1 for e in errs) / len(errs),
                    "window_points": len(window),
                    "mae_pp_window": statistics.fmean(window or [float("nan")]),
                    "max_pp_window": max(window or [float("nan")]),
                    "cold_floor_pct": 100 * m.footprint_lines / pts[worst[1]][1],
                    "total_access": pts[worst[1]][1],
                })
            common = sorted(set(cg.get(kernel, {})) & set(d4.get(kernel, {})))
            if common:
                dm = [abs(cg[kernel][s][0] - d4[kernel][s][0]) for s in common]
                dr = [abs(cg[kernel][s][0] / cg[kernel][s][1] - d4[kernel][s][0] / d4[kernel][s][1]) * 100 for s in common]
                agreement.append({
                    "suite": suite, "kernel": kernel, "common_sizes": len(common),
                    "cachegrind_refs": cg[kernel][common[0]][1], "dinero_refs": d4[kernel][common[0]][1],
                    "max_miss_diff": max(dm), "max_ratio_diff_pp": max(dr),
                })
        per_suite[suite] = suite_errs
    if not errors:
        sys.exit(f"no kernel in {ROOT} has a prediction and a simulation")

    with open(tables / "curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["suite", "kernel", "source", "cache_bytes", "miss_ratio", "misses", "total_access"])
        w.writerows(curves)
    with open(tables / "errors.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(errors[0].keys()))
        w.writeheader()
        for e in errors:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in e.items()})
    with open(tables / "agreement.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(agreement[0].keys()) if agreement else ["suite"])
        w.writeheader()
        for a in agreement:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in a.items()})

    def dist(xs):
        xs = sorted(xs)
        if not xs:
            return None
        q = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))]
        return {"n": len(xs), "mean": statistics.fmean(xs), "median": statistics.median(xs),
                "p90": q(0.9), "max": max(xs),
                "within_1pp": sum(x <= 1 for x in xs) / len(xs),
                "within_0_1pp": sum(x <= 0.1 for x in xs) / len(xs)}

    summary = []
    for suite in ("einsum", "polybench"):
        for name in ("cachegrind", "dinero"):
            for label, keep in (("all sizes", lambda size, fp: True),
                                (">= 1 KiB", lambda size, fp: size >= 1024)):
                d = dist([e for e, size, fp in per_suite[suite][name] if keep(size, fp)])
                if d:
                    summary.append({"suite": suite, "simulator": name, "sizes": label, **d})
    with open(tables / "suite-summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        for s in summary:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in s.items()})

    if len(models) < len(env["einsum"]) + len(env["polybench"]):
        print(f"[summarize] wrote {tables}/*.csv for {len(models)} kernels")
        return

    # --- auxiliary inputs for the report -----------------------------------
    timing = {}
    tpath = ROOT / "predictions" / "timing.csv"
    if tpath.exists():
        for row in csv.DictReader(open(tpath)):
            timing[(row["suite"], row["kernel"])] = float(row["wall_seconds"])
    validation = []
    vpath = ROOT / "validation" / "einsum-ports.csv"
    if vpath.exists():
        validation = list(csv.DictReader(open(vpath)))
    sim_wall = {}
    for suite in ("einsum", "polybench"):
        for name in ("cachegrind", "dinero"):
            p = ROOT / name / f"{suite}.csv"
            if p.exists():
                sim_wall[(suite, name)] = sum(float(r["wall_seconds"]) for r in csv.DictReader(open(p)))

    # Packed-layout variant (stage 25): per-kernel MAE side by side.
    packed = []
    ppath = ROOT / "cachegrind" / "polybench-packed.csv"
    if ppath.exists():
        psim = read_sim(ppath)
        for kernel in env["polybench"]:
            m = models.get(("polybench", kernel))
            pts = psim.get(kernel, {})
            if not m or not pts:
                continue
            fp = m.footprint_lines * BLOCK
            errs = [(abs(m.ratio(sz) - misses / total) * 100, sz) for sz, (misses, total) in sorted(pts.items())]
            aligned = next((e for e in errors if e["suite"] == "polybench" and e["kernel"] == kernel and e["simulator"] == "cachegrind"), None)
            win = [e for e, sz in errs if sz >= 1024]
            packed.append({
                "kernel": kernel,
                "aligned_mae": aligned["mae_pp"] if aligned else float("nan"),
                "aligned_window": aligned["mae_pp_window"] if aligned else float("nan"),
                "packed_mae": statistics.fmean(e for e, _ in errs),
                "packed_window": statistics.fmean(win or [float("nan")]),
                "packed_max": max(e for e, _ in errs),
            })
        with open(tables / "polybench-layout.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(packed[0].keys()))
            w.writeheader()
            for r in packed:
                w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    ctx = {
        "packed": packed,
        "env": env,
        "human": human, "human_approx": human_approx, "pct": pct,
        "wrapper_refs": sorted({a["cachegrind_refs"] - a["dinero_refs"] for a in agreement}),
        "errors": errors, "agreement": agreement, "summary": summary,
        "validation": validation, "timing": timing, "sim_wall": sim_wall,
        "models": {f"{s}/{k}": {"total": m.total, "footprint_bytes": m.footprint_lines * BLOCK,
                                 "analysis_seconds": m.analysis_seconds, "turning_points": len(m.t)}
                   for (s, k), m in models.items()},
        "git": sh("git", "-C", str(SRC), "describe", "--always", "--dirty"),
        "valgrind": sh("valgrind", "--version"),
        "clang": sh("clang++", "--version").splitlines()[0] if sh("clang++", "--version") else "",
        "block": BLOCK,
    }
    tmpl = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(SRC / "templates")),
        trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True,
    ).get_template("summary.md.j2")
    (ROOT / "README.md").write_text(tmpl.render(**ctx))
    print(f"[summarize] wrote {ROOT / 'README.md'} and {tables}/*.csv")


if __name__ == "__main__":
    main()
