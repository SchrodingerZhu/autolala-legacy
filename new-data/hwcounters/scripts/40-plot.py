#!/usr/bin/env python3
"""Hardware-counter figure: per kernel, the GB10 refill ratio against the
simulations/predictions at the same 64 KiB 4-way geometry (dot plot on one
axis; replaces the grouped bar chart). When the machine that made the
comparison did not measure (`hw_source` is `authors`), the figure shows the
authors' measurements from the `author_hw_*` columns and says so."""
import csv, os, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import ScaledTranslation
import matplotlib.ticker
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("HW_OUT", HERE.parent))
FIG = OUT / "figures"
plt.rcParams.update({"font.size": 7, "legend.fontsize": 6.3, "xtick.labelsize": 6.3, "ytick.labelsize": 6,
                     "axes.linewidth": 0.5, "grid.color": "#e6e6e2", "grid.linewidth": 0.45, "pdf.fonttype": 42,
                     "savefig.dpi": 220})


def main():
    FIG.mkdir(exist_ok=True, parents=True)
    rows = list(csv.DictReader(open(OUT / "results" / "comparison.csv")))
    by_authors = any(r.get("hw_source") == "authors" for r in rows)
    hw = "author_hw" if by_authors else "hw"
    rows = [r for r in rows if float(r.get(f"{hw}_refills") or 0) >= 600_000]
    if not rows:
        sys.exit(f"{OUT / 'results' / 'comparison.csv'} has no kernel with 600,000 L1D refills")
    rows.sort(key=lambda r: float(r[f"{hw}_refill_ratio"]))
    names = [r["kernel"].replace("_pattern", "").replace("_", " ") for r in rows]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(3.4, 0.16 * len(rows) + 0.8))
    series = [("modulo4_sim", "Cachegrind, 4-way, modulo mapping", "#eb6834", "s", 4.2, True, 3),
              ("hashed4_sim", "Cachegrind, 4-way, uniform mapping", "#1baf7a", "D", 3.0, False, 4),
              ("pred_4way", "prediction, 4-way transformed", "#2a78d6", "^", 3.4, False, 4),
              (f"{hw}_refill_ratio", "hardware, measured by the authors" if by_authors else "hardware (l1d_cache_refill)",
               "#1a1a19", "o", 2.6, True, 5)]
    for key, label, color, marker, ms, filled, z in series:
        xs = [100 * float(r[key]) if r.get(key) else np.nan for r in rows]
        ax.plot(xs, y, ls="none", marker=marker, ms=ms, mfc=color if filled else "none", mec=color, mew=0.9, label=label, zorder=z)
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.set_xlabel("L1D miss / refill ratio (%), 64 KiB 4-way, 64-byte lines")
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c8c8c3")
    ax.tick_params(length=2, color="#c8c8c3")
    ax.grid(True, axis="x")
    handles, labels = ax.get_legend_handles_labels()
    order = [3, 0, 1, 2]
    below_label = ax.transAxes + ScaledTranslation(0, -0.33, fig.dpi_scale_trans)
    ax.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False, loc="upper center",
              bbox_to_anchor=(0.42, 0), bbox_transform=below_label, ncol=2, handlelength=1.4, columnspacing=1.2)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"hw-vs-sim.{ext}", bbox_inches="tight")
    print(f"[hw] wrote {FIG}/hw-vs-sim.pdf ({len(rows)} kernels)")


if __name__ == "__main__":
    main()
