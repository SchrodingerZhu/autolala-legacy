#!/usr/bin/env python3
"""Stage 6: figures from tables/curves.csv (and tables/errors.csv).

figures/mrc-main.{pdf,png}        miss-ratio curves: 11 Einsum + 5 triangular PolyBench kernels (2 x 8)
figures/mrc-appendix.{pdf,png}    miss-ratio curves: the other 26 PolyBench kernels (4 x 7)
figures/polybench-heatmap.{pdf,png}  simulated/predicted miss ratio per size, tinted by error
figures/einsum-heatmap.{pdf,png}     the same for the Einsum kernels (appendix)
figures/error-cdf.{pdf,png}       CDF of the pointwise error per suite

A data set with fewer kernels gives the same figures with fewer panels and columns.

Colors: a fixed categorical assignment (model / Cachegrind / Dinero), validated
for CVD separation; the heatmap uses one sequential hue.
"""
import csv
import os
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("NEWDATA_OUT", HERE.parent))
FIG = ROOT / "figures"
BLOCK = 64

SERIES = {  # fixed order; never cycled
    "model": dict(color="#2a78d6", label="analytical prediction"),
    "cachegrind": dict(color="#eb6834", label="Cachegrind"),
    "dinero": dict(color="#1baf7a", label="Dinero IV"),
}
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "axes.edgecolor": "#8a8a85",
    "grid.color": "#e6e6e2", "grid.linewidth": 0.5, "axes.grid": True,
    "axes.axisbelow": True, "pdf.fonttype": 42, "savefig.dpi": 220,
})

PRETTY = {"floyd_warshall": "floyd-warshall"}
SHORT = {  # panel titles for the 2 x 8 grids: full names, broken over two lines
    "bilinear_transformation_pattern": "bilinear\ntransformation",
    "mahalanobis_distance_pattern": "mahalanobis\ndistance",
    "vector_outer_product": "vector outer\nproduct",
    "maxcut_quantum_circuit_pattern": "maxcut quantum\ncircuit",
    "tensor_network_2x3_pattern": "tensor network\n2\u00d73",
    "tensor_regression_network_pattern": "tensor regression\nnetwork",
    "triplestore_query_pattern": "triplestore\nquery",
    "tucker_decomposition_pattern": "tucker\ndecomposition",
    "weighted_model_counting_pattern": "weighted model\ncounting",
    "floyd_warshall": "floyd-warshall",
}


def pretty(kernel, short=False):
    if short and kernel in SHORT:
        return SHORT[kernel]
    k = PRETTY.get(kernel, kernel)
    return k.replace("_pattern", "").replace("_", " ")


def human(n):
    n = int(n)
    if n >= 1 << 20 and n % (1 << 20) == 0:
        return f"{n >> 20} MiB"
    if n >= 1 << 10 and n % (1 << 10) == 0:
        return f"{n >> 10} KiB"
    return f"{n} B"


def load_curves():
    """Points of each kernel and source. The points of a model stay in the order of the
    file: the sizes increase, and at equal sizes the last ratio is the valid one."""
    data = defaultdict(lambda: defaultdict(list))  # (suite,kernel) -> source -> [(bytes, ratio)]
    for r in csv.DictReader(open(ROOT / "tables" / "curves.csv")):
        key = (r["suite"], r["kernel"])
        data[key][r["source"]].append((float(r["cache_bytes"]), float(r["miss_ratio"])))
        if r["source"] == "model":
            data[key]["total"] = int(r["total_access"])
    return data


def step_model(points, xmin, xmax):
    """Right-continuous step curve of the model over [xmin, xmax], without the
    steps that are too small to see (they make the PDF files large)."""
    xs, ys = [], []
    cur = points[0][1]
    for x, y in points:
        if x > xmax:
            break
        if x <= xmin:
            cur = y
            continue
        if xs and abs(y - cur) < 2e-4 and x < 1.005 * xs[-1]:
            continue
        xs.append(x); ys.append(cur)
        xs.append(x); ys.append(y)
        cur = y
    return [xmin] + xs + [xmax], [points[0][1] if not xs else ys[0]] + ys + [cur]


def mrc_grid(data, items, out, panel_h=0.95):
    """Task-manager style small multiples: shared 0-100% axis, light fill
    under the predicted curve, simulated points on top, ticks only on the
    outer panels, panel title inside. `items` are (suite, kernel) pairs."""
    xmin, xmax = 64, 4 << 20
    ncols = min(8 if len(items) <= 16 else 7, len(items))
    nrows = -(-len(items) // ncols)
    width, height = max(3.4, 0.875 * ncols), panel_h * nrows + 0.55
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), squeeze=False,
                             sharex=True, sharey=True, subplot_kw={"xscale": "log"})
    for ax in axes.flat:
        ax.set_xscale("log", base=2)
    C_MODEL, C_CG, C_D4 = SERIES["model"]["color"], "#3d3d3a", SERIES["cachegrind"]["color"]
    ticks = [64, 4 << 10, 256 << 10]
    for idx, ((suite, kernel), ax) in enumerate(zip(items, axes.flat)):
        d = data[(suite, kernel)]
        mx, my = step_model(d["model"], xmin, xmax)
        my = [100 * y for y in my]
        ax.fill_between(mx, my, 0, color=C_MODEL, alpha=0.12, lw=0, zorder=1)
        ax.plot(mx, my, color=C_MODEL, lw=1.3, zorder=2)
        cg = sorted(d["cachegrind"])
        ax.plot([x for x, _ in cg], [100 * y for _, y in cg], ls="none", marker="o", ms=1.6,
                mfc=C_CG, mec="none", zorder=3, alpha=0.9)
        d4 = sorted(d["dinero"])
        ax.plot([x for x, _ in d4], [100 * y for _, y in d4], ls="none", marker="D", ms=3.0,
                mfc="none", mec=C_D4, mew=0.8, zorder=4)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(0, 104)
        # top-right: the curves are high on the left and low on the right
        ax.text(0.97, 0.95, pretty(kernel, short=True), transform=ax.transAxes, ha="right", va="top",
                fontsize=5.6, fontweight="bold", color="#1a1a19", linespacing=1.1)
        ax.set_xticks(ticks)
        ax.set_xticklabels(["64B", "4K", "256K"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_yticks([0, 50, 100])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
        ax.grid(True, color="#e6e6e2", lw=0.45)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.tick_params(length=0, pad=1.2, labelsize=5.8, colors="#3d3d3a")
        ax.set_facecolor("#fbfbfa")
    for index in range(len(items), nrows * ncols):
        axes.flat[index].axis("off")
        if nrows > 1:  # the panel above is the lowest one in its column
            axes.flat[index - ncols].tick_params(labelbottom=True)
    handles = [
        Line2D([], [], color=C_MODEL, lw=1.3, label="analytical prediction"),
        Line2D([], [], ls="none", marker="o", ms=2.6, mfc=C_CG, mec="none", label="Cachegrind"),
        Line2D([], [], ls="none", marker="D", ms=3.4, mfc="none", mec=C_D4, mew=0.8, label="Dinero IV"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=6.5,
               handlelength=1.8, columnspacing=1.6, bbox_to_anchor=(0.5, 0.0))
    fig.supxlabel("cache size (fully associative LRU, 64-byte lines)", y=0.20825 / height, fontsize=6.5, color="#3d3d3a")
    fig.supylabel("miss ratio", x=0.042 / width, fontsize=6.5, color="#3d3d3a")
    # Fixed margins: tight_layout would shrink the axes to make room for the
    # in-panel titles, which are meant to sit inside the plot area.
    fig.subplots_adjust(left=0.385 / width, right=0.995, top=0.985, bottom=0.49 / height,
                        wspace=0.1, hspace=0.18)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{out}.{ext}", bbox_inches="tight")
    plt.close(fig)


def model_at(model_points, size):
    """Right-continuous step value of the (clamped) model curve at `size` bytes."""
    pr = model_points[0][1]
    for x, y in model_points:
        if x <= size:
            pr = y
        else:
            break
    return pr


def grouped_heatmap(data, suite, kernels, sizes, out):
    """The paper's layout, transposed: kernels as columns; per cache size a
    simulated and a predicted row, both tinted by |predicted - simulated|;
    then the means over all simulated sizes. Height grows only with the
    number of sizes, so the table stays short."""
    rows = []
    for sz in sizes:
        rows += [(human(sz), sz, "sim"), (human(sz), sz, "pred")]
    rows += [("mean", None, "sim"), ("mean", None, "pred")]
    V = np.full((len(rows), len(kernels)), np.nan); E = np.full_like(V, np.nan)
    for j_, kernel in enumerate(kernels):
        d = data[(suite, kernel)]
        cg = dict(d["cachegrind"])
        model = d["model"]
        for i_, (_, sz, kind) in enumerate(rows):
            if sz is None:
                allsz = sorted(cg)
                sims = [cg[x] for x in allsz]; preds = [model_at(model, x) for x in allsz]
                v = np.mean(sims if kind == "sim" else preds)
                e = np.mean([abs(a - b) for a, b in zip(sims, preds)])
            else:
                sim, pred = cg.get(sz, np.nan), model_at(model, sz)
                v = sim if kind == "sim" else pred
                e = abs(sim - pred)
            V[i_, j_] = 100 * v; E[i_, j_] = 100 * e
    fig, ax = plt.subplots(figsize=(7.0 if len(kernels) > 12 else 3.4, 0.118 * len(rows) + 0.62))
    # One cell on a moving cliff must not hide the differences of the others.
    limit, largest = 4.0, float(np.nanmax(E))
    vmax = min(limit, max(1.0, largest))
    im = ax.imshow(E, cmap=BLUES, vmin=0, vmax=vmax, aspect="auto")
    fs = 4.8 if len(kernels) > 12 else 5.4
    for i_ in range(len(rows)):
        for j_ in range(len(kernels)):
            v = V[i_, j_]
            if np.isnan(v):
                continue
            ax.text(j_, i_, f"{v:.1f}" if v >= 9.95 else f"{v:.2f}", ha="center", va="center", fontsize=fs,
                    color="#ffffff" if E[i_, j_] > 0.55 * vmax else "#1a1a19")
    ax.set_xticks(range(len(kernels)))
    ax.set_xticklabels([pretty(k) for k in kernels], fontsize=fs + 0.4, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r[0]} {'sim.' if r[2] == 'sim' else 'pred.'}" for r in rows], fontsize=fs + 0.4)
    ax.tick_params(length=0, pad=1.5)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for j_ in range(1, len(kernels)):
        ax.axvline(j_ - 0.5, color="#ffffff", lw=0.5)
    for i_ in range(1, len(rows)):
        if i_ % 2:
            ax.axhline(i_ - 0.5, color="#ffffff", lw=0.5)
    # box each simulated/predicted pair
    from matplotlib.patches import Rectangle
    for g in range(0, len(rows), 2):
        ax.add_patch(Rectangle((-0.5, g - 0.5), len(kernels), 2, fill=False,
                               edgecolor="#1a1a19", lw=0.7, zorder=5, clip_on=False))
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.015, aspect=18, extend="max" if largest > limit else "neither")
    cb.set_label("|pred. − sim.| (pp)", fontsize=fs + 0.4)
    cb.ax.tick_params(labelsize=fs, length=1.5)
    cb.outline.set_linewidth(0.3)
    fig.tight_layout(pad=0.15)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{out}.{ext}", bbox_inches="tight")
    plt.close(fig)


def size_errors(data, out):
    """Per-size mean/max error per suite (the basis for choosing the sizes shown)."""
    per = defaultdict(list)
    for (suite, kernel), d in data.items():
        model = d["model"]
        for sz, sr in d["cachegrind"]:
            per[(suite, int(sz))].append(abs(model_at(model, sz) - sr) * 100)
    with open(ROOT / "tables" / f"{out}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["suite", "cache_bytes", "kernels", "mean_pp", "max_pp", "kernels_over_0_5pp"])
        for (suite, sz), e in sorted(per.items()):
            w.writerow([suite, sz, len(e), f"{sum(e)/len(e):.4f}", f"{max(e):.4f}", sum(x > 0.5 for x in e)])


def error_cdf(out):
    errs = defaultdict(list)
    data = load_curves()
    for (suite, kernel), d in data.items():
        model = d["model"]
        for s, sr in d["cachegrind"]:
            pr = model[0][1]
            for x, y in model:
                if x <= s:
                    pr = y
                else:
                    break
            errs[suite].append(abs(pr - sr) * 100)
    fig, ax = plt.subplots(figsize=(3.2, 2.1))
    colors = {"einsum": "#2a78d6", "polybench": "#eb6834"}
    for suite, xs in errs.items():
        xs = np.sort(xs)
        ax.step(np.concatenate([[1e-4], xs]), np.concatenate([[0], np.arange(1, len(xs) + 1) / len(xs)]) * 100,
                where="post", color=colors[suite], lw=1.4, label=f"{suite} ({len(xs)} points)")
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("|predicted − simulated| miss ratio (pp), Cachegrind")
    ax.set_ylabel("share of points (%)")
    ax.axvline(1, color="#8a8a85", lw=0.6, ls=":")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{out}.{ext}", bbox_inches="tight")
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    data = load_curves()
    einsum = [k for (s, k) in data if s == "einsum"]
    poly = [k for (s, k) in data if s == "polybench"]
    # keep the order of 00-env.sh (curves.csv is written in that order)
    seen = set(); einsum = [k for k in einsum if not (k in seen or seen.add(k))]
    seen = set(); poly = [k for k in poly if not (k in seen or seen.add(k))]
    # Main figure: all Einsum kernels plus the triangular PolyBench kernels;
    # the remaining PolyBench kernels form the appendix figure.
    triangular = ["cholesky", "lu", "gramschmidt", "symm", "trmm"]
    main_items = [("einsum", k) for k in einsum] + [("polybench", k) for k in triangular if k in poly]
    rest_items = [("polybench", k) for k in poly if k not in triangular]
    mrc_grid(data, main_items, "mrc-main")
    mrc_grid(data, rest_items, "mrc-appendix")
    # Representative sizes away from the moving cliffs, except for deriche at
    # 48 KiB (per-size error means/maxima are in tables/size-errors.csv); the
    # cliffs are summarized in the text and visible in the curve figures.
    sizes = [512, 8 << 10, 48 << 10, 128 << 10]
    grouped_heatmap(data, "polybench", poly, sizes, "polybench-heatmap")
    grouped_heatmap(data, "einsum", einsum, sizes, "einsum-heatmap")
    size_errors(data, "size-errors")
    error_cdf("error-cdf")
    print(f"[plot] wrote {FIG}/*.pdf")


if __name__ == "__main__":
    main()
