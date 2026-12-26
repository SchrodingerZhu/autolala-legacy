#!/usr/bin/env python3
"""Cost summary: derivation time per kernel (from ../predictions/timing.csv),
prediction time per kernel (results/prediction-time.csv), analysis vs
simulation cost against problem size (results/size-scaling.csv) and the
parallel model's analysis time against T (../parallel/tables/analysis-time.csv).
Output: README.md and figures/{derive-vs-predict,size-scaling}.pdf
"""
import csv, os, statistics, subprocess
from pathlib import Path
import jinja2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

HERE = Path(__file__).resolve().parent
COST = HERE.parent
NEWDATA = COST.parent
OUT = Path(os.environ.get("COST_OUT", COST))
FIG = OUT / "figures"
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "legend.fontsize": 6.5, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "axes.linewidth": 0.5, "grid.color": "#e6e6e2", "grid.linewidth": 0.45,
                     "pdf.fonttype": 42, "savefig.dpi": 220})


def despine(ax, axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c8c8c3")
    ax.tick_params(length=2, color="#c8c8c3")
    ax.grid(True, axis=axis)


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def derive_vs_predict(derive, predict):
    """Dot plot: kernels sorted by derivation time; derivation and prediction on one log axis."""
    keys = sorted(derive, key=lambda k: derive[k])
    fig, ax = plt.subplots(figsize=(3.4, 0.11 * len(keys) + 0.7))
    y = np.arange(len(keys))
    ax.hlines(y, [predict[k] / 1000 for k in keys], [derive[k] for k in keys], color="#e6e6e2", lw=0.8, zorder=1)
    ax.plot([derive[k] for k in keys], y, ls="none", marker="o", ms=3, mfc="#2a78d6", mec="none", label="derivation", zorder=3)
    ax.plot([predict[k] / 1000 for k in keys], y, ls="none", marker="D", ms=2.6, mfc="none", mec="#eb6834", mew=0.8, label="prediction (one cache size)", zorder=3)
    ax.set_xscale("log")
    ax.set_yticks(y); ax.set_yticklabels([k[1].replace("_pattern", "").replace("_", " ") for k in keys], fontsize=5.5)
    ax.set_xlabel("time (s)")
    ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    despine(ax, axis="x")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.09), ncol=2, handlelength=1.4)
    fig.tight_layout(pad=0.3)
    save(fig, "derive-vs-predict")


def size_scaling(rows):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.0))
    for ax, kernel in zip(axes, ("gemm", "jacobi_2d")):
        sub = sorted((r for r in rows if r["kernel"] == kernel), key=lambda r: int(r["n"]))
        if not sub:
            ax.axis("off"); continue
        n = [int(r["n"]) for r in sub]
        for key, label, color, marker in (("analyzer_seconds", "analysis (constant size)", "#2a78d6", "o"),
                                          ("cachegrind_seconds", "Cachegrind, one capacity", "#eb6834", "s"),
                                          ("dinero_seconds", "Dinero IV, one capacity", "#1baf7a", "D"),
                                          ("trace_seconds", "trace generation", "#8a8a85", "^")):
            ax.plot(n, [float(r[key]) for r in sub], marker=marker, ms=3, lw=1.2, color=color, label=label)
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xticks(n); ax.set_xticklabels([str(x) for x in n]); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("problem size N"); ax.set_title(kernel.replace("_", " "), pad=3)
        despine(ax)
    axes[0].set_ylabel("time (s)")
    axes[-1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=1.6)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    save(fig, "size-scaling")


def main():
    derive = {}
    timing_candidates = [
        Path(os.environ["FA_TIMING_CSV"]) if os.environ.get("FA_TIMING_CSV") else None,
        OUT / "results" / "timing.csv",
        NEWDATA / "predictions" / "timing.csv",
    ]
    for tp in timing_candidates:
        if tp and tp.exists():
            for r in csv.DictReader(open(tp)):
                derive[(r["suite"], r["kernel"])] = float(r["wall_seconds"])
            if derive:
                break
    predict = {}
    p = OUT / "results" / "prediction-time.csv"
    if p.exists():
        for r in csv.DictReader(open(p)):
            predict[(r["suite"], r["kernel"])] = float(r["median_ms"])
    scaling = list(csv.DictReader(open(OUT / "results" / "size-scaling.csv"))) if (OUT / "results" / "size-scaling.csv").exists() else []
    symbolic = list(csv.DictReader(open(OUT / "results" / "symbolic-time.csv"))) if (OUT / "results" / "symbolic-time.csv").exists() else []
    partime = list(csv.DictReader(open(NEWDATA / "parallel" / "tables" / "analysis-time.csv"))) if (NEWDATA / "parallel" / "tables" / "analysis-time.csv").exists() else []
    matched_derive = {k: v for k, v in derive.items() if k in predict}
    if predict and matched_derive:
        derive_vs_predict(matched_derive, predict)
    if scaling:
        size_scaling(scaling)
    d = sorted(derive.values())
    ctx = {"derive": derive, "predict": predict, "scaling": scaling, "symbolic": symbolic, "partime": partime,
           "derive_stats": ({"n": len(d), "total": sum(d), "mean": statistics.fmean(d), "median": statistics.median(d),
                             "max": max(d), "within_50": sum(x <= 50 for x in d)} if d else
                            {"n": 0, "total": 0.0, "mean": 0.0, "median": 0.0, "max": 0.0, "within_50": 0}),
           "predict_stats": ({"median": statistics.median(predict.values()), "max": max(predict.values()),
                              "min": min(predict.values())} if predict else None),
           "machine": ((OUT / "results" / "machine.txt").read_text().strip() if (OUT / "results" / "machine.txt").exists()
                       else subprocess.run(["bash", "-c", "lscpu | grep 'Model name' | sed 's/.*: *//'"], capture_output=True, text=True).stdout.strip()),
           "git": subprocess.run(["git", "-C", str(NEWDATA.parent), "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip()}
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(COST / "templates")), trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True)
    (OUT / "README.md").write_text(env.get_template("summary.md.j2").render(**ctx))
    print(f"[cost] README.md, figures in {FIG}")


if __name__ == "__main__":
    main()
