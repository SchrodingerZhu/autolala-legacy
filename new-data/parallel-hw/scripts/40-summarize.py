#!/usr/bin/env python3
"""Stage 4: errors per (kernel, T), the plotted curves (tables/curves.csv) and the README.

  model_vs_hw_pp   MAE(model curve, exact LRU curve of the hardware trace), percentage points
  model_vs_hw_mape MAPE(model curve, exact LRU curve), percent, over grid points where the
                   exact miss ratio is at least 1 % (relative error is meaningless near zero)
  model_vs_ri_pp   MAE(model curve, curve from the measured concurrent RIs)
  ri_vs_hw_pp      MAE(curve from measured RIs, exact LRU curve)  [conversion]
  class_pp         largest gap between the model's and the trace's private/shared/cold portions
  shared_ri_ks     KS distance, model vs measured sequential RI of shared data
  private_ri_ks    KS distance, model vs measured same-thread RI of private data
"""
import csv, math, statistics as st, sys
from collections import defaultdict
from config import *

EXACT_BELOW, PER_OCTAVE = 256, 32


def rbin(v):
    return int(v) if v < EXACT_BELOW else EXACT_BELOW + int(math.floor(math.log2(v / EXACT_BELOW) * PER_OCTAVE))


def step(tp, mr, x):
    c = 1.0
    for p, r in zip(tp, mr):
        if p <= x:
            c = r
        else:
            break
    return c


def mae(a, b):
    return 100 * sum(abs(x - y) for x, y in zip(a, b)) / len(a)


MAPE_FLOOR = 0.01


def mape(pred, ref):
    pairs = [(p, r) for p, r in zip(pred, ref) if r >= MAPE_FLOOR]
    return 100 * sum(abs(p - r) / r for p, r in pairs) / len(pairs) if pairs else float("nan")


def ks(model_entries, buckets):
    m, s = defaultdict(float), defaultdict(float)
    for ri, w in model_entries:
        m[rbin(ri)] += w
    for b, c in buckets:
        s[b] += c
    mt, stt = sum(m.values()), sum(s.values())
    if mt <= 0 or stt <= 0:
        # Two empty distributions agree. One empty distribution agrees with nothing.
        return float(mt > 0 or stt > 0)
    cm = cs = worst = 0.0
    for b in sorted(set(m) | set(s)):
        cm += m[b] / mt
        cs += s[b] / stt
        worst = max(worst, abs(cm - cs))
    return worst


def meta_field(text, key):
    for line in text.splitlines():
        f = line.split()
        if f and f[0] == key:
            return int(f[1])
    return None


def evaluate(kernel, threads):
    """The errors of one configuration and the points of its two curves."""
    curves = load_curves(kernel, threads)
    if curves is None:
        return None
    M, H = curves
    cur = H["miss_ratio_curves"]
    sizes, exact, from_ri = cur["cache_sizes"], cur["exact"], cur["from_reuse_interval"]
    c = M["miss_ratio_curve"]
    model = [step(c["turning_points"], c["miss_ratio"], x) for x in sizes]
    N = H["total_accesses"]
    cold = H["cold_accesses"] / N
    shared_seq = [(b["bin"], b["count"]) for b in (H.get("shared_sequential_reuse_interval") or [])]
    private_hw = [(b["bin"], b["count"]) for b in (H.get("private_same_thread_reuse_interval") or [])]
    shared = sum(cnt for _, cnt in shared_seq) / N
    private = 1 - cold - shared
    P = M.get("parallel") or {}
    dist = P.get("reuse_interval_distribution", [])
    pm = [(ri, w) for ri, w, sh in dist if not sh]
    sm = [(ri, w) for ri, w, sh in dist if sh]
    class_pp = 100 * max(abs(P.get("private_portion", private) - private),
                         abs(P.get("shared_portion", shared) - shared),
                         abs(P.get("cold_portion", cold) - cold)) if P else float("nan")
    ticks = meta_field(H.get("trace_meta", ""), "ticks")
    points = [{"kernel": kernel, "threads": threads, "cache_kib": x * LINE_BYTES / 1024, "hardware": e, "model": m}
              for x, e, m in zip(sizes, exact, model) if x > 0]
    return {
        "kernel": kernel, "threads": threads, "accesses": N,
        "model_vs_hw_pp": mae(model, exact), "model_vs_hw_mape": mape(model, exact),
        "model_vs_hw_max_pp": 100 * max(abs(m - e) for m, e in zip(model, exact)),
        "model_vs_ri_pp": mae(model, from_ri), "ri_vs_hw_pp": mae(from_ri, exact),
        "class_pp": class_pp, "shared_fraction_hw": shared, "shared_fraction_model": P.get("shared_portion", float("nan")),
        "degree_hw": (H.get("sharing_degree") or {}).get("mean", float("nan")), "degree_model": P.get("mean_sharing_degree", float("nan")),
        "shared_ri_ks": ks(sm, shared_seq),
        "private_ri_ks": ks(pm, private_hw),
        "analysis_seconds": M["elapsed_seconds"], "trace_ticks": ticks,
        "replay_seconds": H.get("replay_wall_seconds", float("nan")),
    }, points


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def main():
    results = [r for k in KERNEL_NAMES for t in THREADS if (r := evaluate(k, t))]
    if not results:
        sys.exit(f"{RAW} has no configuration with a model and a replay")
    rows = [errors for errors, _ in results]
    write_csv(TABLES / "curves.csv", [p for _, points in results for p in points])
    write_csv(TABLES / "by-kernel-threads.csv", rows)
    by_t = []
    for t in THREADS:
        rs = [r for r in rows if r["threads"] == t]
        if rs:
            by_t.append({"threads": t, "kernels": len(rs),
                         "model_vs_hw_pp": st.mean(r["model_vs_hw_pp"] for r in rs),
                         "model_vs_hw_max_pp": max(r["model_vs_hw_pp"] for r in rs),
                         "model_vs_hw_mape": st.mean(r["model_vs_hw_mape"] for r in rs),
                         "model_vs_ri_pp": st.mean(r["model_vs_ri_pp"] for r in rs),
                         "ri_vs_hw_pp": st.mean(r["ri_vs_hw_pp"] for r in rs),
                         "class_pp": st.mean(r["class_pp"] for r in rs),
                         "shared_ri_ks": st.mean(r["shared_ri_ks"] for r in rs),
                         "private_ri_ks": st.mean(r["private_ri_ks"] for r in rs),
                         "analysis_seconds": st.mean(r["analysis_seconds"] for r in rs)})
    write_csv(TABLES / "by-threads.csv", by_t)
    by_k = []
    for k in KERNEL_NAMES:
        rs = [r for r in rows if r["kernel"] == k]
        if rs:
            by_k.append({"kernel": k, "accesses": rs[0]["accesses"], "threads": len(rs),
                         "model_vs_hw_pp": st.mean(r["model_vs_hw_pp"] for r in rs),
                         "model_vs_hw_max_pp": max(r["model_vs_hw_pp"] for r in rs),
                         "worst_threads": max(rs, key=lambda r: r["model_vs_hw_pp"])["threads"],
                         "model_vs_hw_mape": st.mean(r["model_vs_hw_mape"] for r in rs),
                         "ri_vs_hw_pp": st.mean(r["ri_vs_hw_pp"] for r in rs),
                         "class_pp": max(r["class_pp"] for r in rs),
                         "shared_ri_ks": max(r["shared_ri_ks"] for r in rs),
                         "private_ri_ks": max(r["private_ri_ks"] for r in rs)})
    write_csv(TABLES / "by-kernel.csv", by_k)
    missing = [(k, t) for k in KERNEL_NAMES for t in THREADS if not (model_file(k, t).exists() and replay_file(k, t).exists())]
    from jinja2 import Environment, FileSystemLoader
    env = Environment(loader=FileSystemLoader(str(PHW / "templates")), trim_blocks=True, lstrip_blocks=True)
    machine = ""
    for line in open("/proc/cpuinfo"):
        if line.startswith("model name"):
            machine = line.split(":", 1)[1].strip(); break
    text = env.get_template("README.md.j2").render(
        rows=rows, by_t=by_t, by_k=by_k, kernels=KERNELS, threads=THREADS, missing=missing, machine=machine,
        overall=st.mean(r["model_vs_hw_pp"] for r in rows) if rows else float("nan"),
        overall_mape=st.mean(r["model_vs_hw_mape"] for r in rows) if rows else float("nan"),
        overall_parallel=st.mean(r["model_vs_hw_pp"] for r in rows if r["threads"] > 1) if rows else float("nan"),
        overall_parallel_mape=st.mean(r["model_vs_hw_mape"] for r in rows if r["threads"] > 1) if rows else float("nan"),
        worst=max(rows, key=lambda r: r["model_vs_hw_pp"]) if rows else None,
        parallel_rows=[r for r in rows if r["threads"] > 1])
    (OUT / "README.md").write_text(text)
    print(f"{len(rows)} configurations; {len(missing)} missing")


if __name__ == "__main__":
    main()
