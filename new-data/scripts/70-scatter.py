#!/usr/bin/env python3
"""Predicted-vs-simulated scatter over every point of the three accuracy data
sets (fully associative, set-associative, parallel). figures/error-scatter.pdf"""
import csv, os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("NEWDATA_OUT", HERE.parent))
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "legend.fontsize": 6.3, "xtick.labelsize": 6.3,
                     "ytick.labelsize": 6.3, "axes.linewidth": 0.5, "grid.color": "#e6e6e2", "grid.linewidth": 0.45,
                     "pdf.fonttype": 42, "savefig.dpi": 220})
C = {"einsum": "#2a78d6", "polybench": "#eb6834"}


def fa_points():
    pts = []
    rows = list(csv.DictReader(open(ROOT / "tables" / "curves.csv")))
    model = {}
    for r in rows:
        if r["source"] == "model":
            model.setdefault((r["suite"], r["kernel"]), []).append((float(r["cache_bytes"]), float(r["miss_ratio"])))
    for r in rows:
        if r["source"] != "cachegrind":
            continue
        m = sorted(model[(r["suite"], r["kernel"])]); x = float(r["cache_bytes"]); pr = m[0][1]
        for cx, cy in m:
            if cx <= x: pr = cy
            else: break
        pts.append((r["suite"], float(r["miss_ratio"]), pr))
    return pts


def assoc_points():
    return [(r["suite"], float(r["dinero"]), float(r["predicted"])) for r in csv.DictReader(open(ROOT / "associativity" / "tables" / "points.csv")) if r.get("dinero")]


def parallel_points():
    pts = []
    import json
    for r in csv.DictReader(open(ROOT / "parallel" / "tables" / "configurations.csv")):
        pts.append(("parallel", float(r["overall_pp"]), float(r["parallel_pp"])))
    return pts


def scatter(ax, pts, title, colors, labels):
    lim = (0.02, 100)
    ax.plot(lim, lim, color="#8a8a85", lw=0.6, ls=":", zorder=1)
    for key, color, label in zip(colors, [C.get(k, "#1baf7a") for k in colors], labels):
        xs = [100 * s for k, s, p in pts if k == key]; ys = [100 * p for k, s, p in pts if k == key]
        ax.plot(xs, ys, ls="none", marker="o", ms=2.2, mfc=color, mec="none", alpha=0.55, label=f"{label} ({len(xs)})", zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_title(title, pad=3); ax.set_xlabel("simulated miss ratio (%)")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#c8c8c3")
    ax.tick_params(length=2, color="#c8c8c3"); ax.grid(True)
    ax.legend(frameon=False, loc="upper left", handletextpad=0.3)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    scatter(axes[0], fa_points(), "fully associative (Cachegrind, 53 sizes)", ["einsum", "polybench"], ["Einsum", "PolyBench"])
    scatter(axes[1], assoc_points(), "set-associative (Dinero, 2–16-way × 10 set counts)", ["einsum", "polybench"], ["Einsum", "PolyBench"])
    # parallel: error decomposition scatter (overall vs parallel-transformation error)
    ax = axes[2]
    pts = parallel_points()
    xs = [p for _, o, p in pts]; ys = [o for _, o, p in pts]
    lim = (0.003, 30)
    ax.plot(lim, lim, color="#8a8a85", lw=0.6, ls=":", zorder=1)
    ax.plot(xs, ys, ls="none", marker="o", ms=2.2, mfc="#1baf7a", mec="none", alpha=0.55, label=f"configurations ({len(xs)})", zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_title("parallel: overall vs transformation error", pad=3)
    ax.set_xlabel("parallel-transformation error (pp)"); ax.set_ylabel("overall error vs exact LRU (pp)")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#c8c8c3")
    ax.tick_params(length=2, color="#c8c8c3"); ax.grid(True); ax.legend(frameon=False, loc="upper left")
    axes[0].set_ylabel("predicted miss ratio (%)")
    fig.tight_layout(pad=0.3, w_pad=0.9)
    (ROOT / "figures").mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"error-scatter.{ext}", bbox_inches="tight")
    print("[scatter] wrote figures/error-scatter.pdf")


if __name__ == "__main__":
    main()
