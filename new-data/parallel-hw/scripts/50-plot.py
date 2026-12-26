#!/usr/bin/env python3
"""Stage 5: one miss-ratio-curve plot per kernel (thread counts by colour;
hardware-thread exact LRU curve solid, model prediction dashed), plus a
compact grid of all kernels for the paper."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import *

COLORS = {1: "#7f7f7f", 2: "#2a78d6", 4: "#1baf7a", 8: "#eb6834", 16: "#8e44ad", 32: "#c0392b"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "pdf.fonttype": 42})


def step(tp, mr, x):
    c = 1.0
    for p, r in zip(tp, mr):
        if p <= x:
            c = r
        else:
            break
    return c


def load(kernel, threads):
    curves = load_curves(kernel, threads)
    if curves is None:
        return None
    M, H = curves
    cur = H["miss_ratio_curves"]
    sizes = cur["cache_sizes"]
    c = M["miss_ratio_curve"]
    kib = [s * LINE_BYTES / 1024 for s in sizes]
    return kib, cur["exact"], [step(c["turning_points"], c["miss_ratio"], x) for x in sizes]


def draw(ax, kernel, title, legend=False):
    """Plot every T; the x-range ends two octaves past the last size at which
    any curve is still above 0.5 % (the rest is a flat zero line)."""
    xmax = 0
    for t in THREADS:
        d = load(kernel, t)
        if d is None:
            continue
        kib, hw, model = d
        ax.plot(kib, hw, color=COLORS[t], lw=1.4, ls="-", label=f"T = {t}")
        ax.plot(kib, model, color=COLORS[t], lw=1.1, ls="--")
        live = [x for x, a, b in zip(kib, hw, model) if max(a, b) > 0.005]
        xmax = max(xmax, (live[-1] if live else kib[-1]) * 4)
    ax.set_xscale("log", base=2)
    ax.set_xlim(LINE_BYTES / 1024, xmax or 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25, lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(title, loc="left", fontweight="bold", pad=3)
    if legend:
        h = [plt.Line2D([], [], color=COLORS[t], lw=1.4, label=f"T = {t}") for t in THREADS if load(kernel, t)]
        h += [plt.Line2D([], [], color="k", lw=1.4, ls="-", label="hardware threads (LRU)"),
              plt.Line2D([], [], color="k", lw=1.1, ls="--", label="prediction")]
        ax.legend(handles=h, frameon=False, loc="upper right", ncol=1)


def main():
    if not any(model_file(k, t).exists() and replay_file(k, t).exists() for k in KERNEL_NAMES for t in THREADS):
        sys.exit(f"{RAW} has no configuration with a model and a replay")
    FIG.mkdir(parents=True, exist_ok=True)
    for kernel, _, desc in KERNELS:
        fig, ax = plt.subplots(figsize=(3.4, 2.3))
        draw(ax, kernel, kernel.replace("_", " "), legend=True)
        ax.set_xlabel("cache size (KiB)"); ax.set_ylabel("miss ratio")
        fig.subplots_adjust(left=0.14, right=0.98, top=0.91, bottom=0.19)
        for ext in ("pdf", "png"):
            fig.savefig(FIG / f"parallel-hw-{kernel}.{ext}", dpi=160)
        plt.close(fig)
    # grid with two columns, single-column width, legend in two rows below the panels
    rows = (len(KERNELS) + 1) // 2
    top, bottom, panel = 0.161, 0.713, 1.242  # inches
    height = top + bottom + rows * panel
    fig, axes = plt.subplots(rows, 2, figsize=(3.4, height), sharey=True, squeeze=False)
    for ax in axes.flat[len(KERNELS):]:
        ax.set_visible(False)
    for ax, (kernel, _, desc) in zip(axes.flat, KERNELS):
        draw(ax, kernel, kernel.replace("_", " "))
        ax.tick_params(labelsize=6.5)
        ax.set_title(kernel.replace("_", " "), loc="left", fontweight="bold", fontsize=7.5, pad=2)
    for ax in axes[-1]:
        ax.set_xlabel("cache size (KiB)", fontsize=7.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("miss ratio", fontsize=7.5)
    h = [plt.Line2D([], [], color=COLORS[t], lw=1.4, label=f"T = {t}") for t in THREADS]
    h += [plt.Line2D([], [], color="k", lw=1.4, ls="-", label="hardware threads (LRU)"),
          plt.Line2D([], [], color="k", lw=1.1, ls="--", label="prediction")]
    fig.legend(handles=h, frameon=False, loc="lower center", ncol=3, fontsize=7,
               columnspacing=1.0, handlelength=1.5, borderaxespad=0.1)
    fig.subplots_adjust(left=0.155, right=0.985, top=1 - top / height, bottom=bottom / height, wspace=0.09, hspace=0.52)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"parallel-hw-mrc.{ext}", dpi=160)
    print(f"wrote {FIG}/parallel-hw-*.pdf")


if __name__ == "__main__":
    main()
