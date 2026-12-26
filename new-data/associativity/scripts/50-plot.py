#!/usr/bin/env python3
"""Stage 5: figures for the set-associativity data set (from tables/points.csv)."""
import csv
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

HERE = Path(__file__).resolve().parent
ADIR = HERE.parent
OUT = Path(os.environ.get("ASSOC_OUT", ADIR))
FIG = OUT / "figures"
NEWDATA = ADIR.parent
ASSOCS = [2, 4, 8, 12, 16]
COLORS = {2: "#2a78d6", 4: "#eb6834", 8: "#1baf7a", 12: "#eda100", 16: "#e87ba4"}
SHORT = {"tensor_regression_network_pattern": "tensor regression\nnetwork", "tucker_decomposition_pattern": "tucker\ndecomposition",
         "tensor_network_2x3_pattern": "tensor network\n2\u00d73", "bilinear_transformation_pattern": "bilinear\ntransformation",
         "weighted_model_counting_pattern": "weighted model\ncounting", "maxcut_quantum_circuit_pattern": "maxcut quantum\ncircuit",
         "mahalanobis_distance_pattern": "mahalanobis\ndistance", "vector_outer_product": "vector outer\nproduct"}
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "legend.fontsize": 6.5, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "axes.linewidth": 0.5, "grid.color": "#e6e6e2",
                     "grid.linewidth": 0.45, "pdf.fonttype": 42, "savefig.dpi": 220})


def human(n):
    n = int(n)
    return f"{n >> 20}M" if n >= 1 << 20 else (f"{n >> 10}K" if n >= 1024 else f"{n}B")


def despine(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c8c8c3")
    ax.tick_params(length=2, color="#c8c8c3")
    ax.grid(True, axis="y")


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def error_figure(points):
    """Mean error against capacity, one line per associativity: the moving
    cliffs sit at the same capacity whatever the associativity."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.9), sharey=True)
    for ax, suite in zip(axes, ("einsum", "polybench")):
        for a in ASSOCS:
            xs, ys = [], []
            for s in sorted({int(r["sets"]) for r in points}):
                sub = [float(r["error_pp"]) for r in points if r["suite"] == suite and int(r["assoc"]) == a
                       and int(r["sets"]) == s and r.get("error_pp")]
                if sub:
                    xs.append(a * 64 * s); ys.append(statistics.fmean(sub))
            if xs:
                ax.plot(xs, ys, marker="o", ms=2.6, lw=1.2, color=COLORS[a], label=f"{a}-way")
        ax.set_xscale("log", base=2)
        ticks = [128, 1 << 10, 8 << 10, 64 << 10, 512 << 10]
        ax.set_xticks(ticks); ax.set_xticklabels([human(t) for t in ticks])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_title(f"{suite}: mean |transformed − simulated|", pad=3)
        ax.set_xlabel("capacity (ways × 64 B × sets, S = 1 … 512)")
        despine(ax)
    axes[0].set_ylabel("mean error (pp)")
    axes[0].set_ylim(bottom=0)
    axes[-1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=1.6)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    save(fig, "assoc-error")


def mrc_figure(points, assoc=12, picks=(("polybench", "gemm"), ("polybench", "symm"), ("polybench", "gramschmidt"),
                                        ("polybench", "trmm"), ("einsum", "tensor_regression_network_pattern"),
                                        ("einsum", "tucker_decomposition_pattern"), ("polybench", "mvt"),
                                        ("polybench", "syr2k"))):
    kernels = list(dict.fromkeys((r["suite"], r["kernel"]) for r in points if int(r["assoc"]) == assoc))
    if not set(picks) <= set(kernels):  # a data set with fewer kernels
        picks = kernels[:len(picks)]
    fig, axes = plt.subplots(1, len(picks), figsize=(max(3.4, 0.875 * len(picks)), 1.55), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, (suite, kernel) in zip(axes, picks):
        sub = sorted((r for r in points if r["suite"] == suite and r["kernel"] == kernel and int(r["assoc"]) == assoc),
                     key=lambda r: int(r["sets"]))
        xs = [int(r["cache_bytes"]) for r in sub]
        pred = [100 * float(r["predicted"]) for r in sub]
        fa = [100 * float(r["fa_predicted"]) for r in sub]
        sim = [100 * float(r["dinero"] if r.get("dinero") else r["cachegrind"]) for r in sub if r.get("dinero") or r.get("cachegrind")]
        ax.plot(xs, fa, color="#8a8a85", lw=0.9, ls=":", label="fully associative curve")
        ax.fill_between(xs, pred, 0, color="#2a78d6", alpha=0.12, lw=0)
        ax.plot(xs, pred, color="#2a78d6", lw=1.3, label=f"{assoc}-way transformed")
        ax.plot(xs[:len(sim)], sim, ls="none", marker="o", ms=2.4, mfc="#eb6834", mec="none", label=f"Dinero IV {assoc}-way (hashed)")
        ax.set_xscale("log", base=2)
        ax.set_ylim(0, 104); ax.set_yticks([0, 50, 100])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
        ticks = [x for x in xs if x in (assoc * 64 * 4, assoc * 64 * 64)]
        ax.set_xticks(ticks); ax.set_xticklabels([human(t) for t in ticks])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        name = SHORT.get(kernel, kernel.replace("_pattern", "").replace("_", " "))
        ax.text(0.97, 0.95, name, transform=ax.transAxes, ha="right", va="top", fontsize=5.6, fontweight="bold", linespacing=1.1)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.grid(True); ax.tick_params(length=0, labelsize=5.8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, -0.02))
    fig.supxlabel(f"cache capacity ({assoc}-way, 64-byte lines, S = 1 … 512 sets)", y=0.12, fontsize=6.5)
    fig.subplots_adjust(left=0.35 / fig.get_figwidth(), right=0.995, top=0.97, bottom=0.34, wspace=0.12)
    save(fig, "assoc-mrc")


def scatter_figure(points):
    """Transformed prediction against Dinero, every (kernel, A, S) point."""
    fig, ax = plt.subplots(figsize=(3.4, 3.1))
    lim = (0.02, 100)
    ax.plot(lim, lim, color="#8a8a85", lw=0.6, ls=":", zorder=1)
    for suite, color, label in (("einsum", "#2a78d6", "Einsum"), ("polybench", "#eb6834", "PolyBench")):
        sub = [r for r in points if r["suite"] == suite and r.get("dinero")]
        ax.plot([100 * float(r["dinero"]) for r in sub], [100 * float(r["predicted"]) for r in sub], ls="none",
                marker="o", ms=2.4, mfc=color, mec="none", alpha=0.55, label=f"{label} ({len(sub)} points)", zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("simulated miss ratio (%), Dinero IV, hashed set mapping")
    ax.set_ylabel("transformed prediction (%)")
    ways = "/".join(str(a) for a in sorted({int(r["assoc"]) for r in points}))
    ax.text(0.03, 0.97, f"{ways}-way × 1…512 sets", transform=ax.transAxes, ha="left", va="top", fontsize=6.3, color="#3d3d3a")
    despine(ax); ax.grid(True)
    ax.legend(frameon=False, loc="lower right", handletextpad=0.3)
    fig.tight_layout(pad=0.3)
    save(fig, "assoc-scatter")


def main():
    FIG.mkdir(exist_ok=True, parents=True)
    points = list(csv.DictReader(open(OUT / "tables" / "points.csv")))
    error_figure(points)
    mrc_figure(points)
    scatter_figure(points)
    print(f"[plot] wrote {FIG}/*.pdf")


if __name__ == "__main__":
    main()
