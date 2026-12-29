#!/usr/bin/env python3
"""Draw the README figures from the numbers published in the internship report.

No data needed: every value below is copied from the report (section in comments).
Usage: python make_readme_figures.py [output_dir]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#b4b4b4"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.edgecolor": NEUTRAL, "axes.labelcolor": MUTED, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
    "savefig.dpi": 200, "savefig.facecolor": "white", "legend.frameon": False,
})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def pipeline():
    """Two-stage pipeline (sections 2 and 3)."""
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set(xlim=(0, 12), ylim=(0, 4.6)); ax.axis("off")

    def box(x, y, w, h, title, sub, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=color + "18", ec=color, lw=1.6))
        ax.text(x + w / 2, y + h - 0.3, title, ha="center", va="center", weight="bold", fontsize=11)
        ax.text(x + w / 2, y + (h - 0.45) / 2, sub, ha="center", va="center", fontsize=9.3,
                color=MUTED, linespacing=1.45)

    def arrow(a, b, color=MUTED):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.6, color=color))

    box(0.1, 2.75, 2.5, 1.5, "CT + masks", "RSNA, 359 scans\nICH / IVH / PHE", BLUE)
    box(0.1, 0.35, 2.5, 1.5, "CT + reports", "CHUM, 201 scans\nFrench free text", ORANGE)
    box(3.4, 2.75, 2.6, 1.5, "Stage 1", "3D MedFormer\nmasks only\n15 classes", BLUE)
    box(3.4, 0.35, 2.6, 1.5, "LLM extraction", "Qwen2.5-72B\nsize, side, structure,\npresence", ORANGE)
    box(6.8, 0.35, 2.4, 1.5, "Weak labels", "volume (ABC/2)\nintensity anchor\nIVH flag", ORANGE)
    box(6.8, 2.75, 2.4, 1.5, "Stage 2", "fine-tuning on\nmasks + reports", AQUA)
    box(9.95, 2.75, 1.95, 1.5, "Evaluation", "Dice on RSNA\nand CHUM", INK)
    for a, b in [((2.65, 3.5), (3.35, 3.5)), ((2.65, 1.1), (3.35, 1.1)), ((6.05, 1.1), (6.75, 1.1)),
                 ((6.05, 3.5), (6.75, 3.5)), ((8.0, 1.9), (8.0, 2.7)), ((9.25, 3.5), (9.9, 3.5))]:
        arrow(a, b)
    ax.text(6.4, 3.68, "init", ha="center", fontsize=9, color=MUTED)
    ax.text(8.12, 2.3, "weak losses", va="center", fontsize=9, color=MUTED)
    save(fig, "pipeline.png")


def generalization():
    """Median Dice vs number of masks (table 8)."""
    x = ["5", "10", "25", "50", "100", "305"]
    n = np.nan
    data = {
        "ICH": ([.69, .80, .84, .89, .90, .90], [.79, .81, .86, .87, .88, .88], "no domain gap"),
        "IVH": ([.19, .19, .55, .68, .73, .77], [.21, .12, .53, .57, .66, .71], "room to improve"),
        "PHE": ([n, n, .56, .61, .67, .69], [n, n, .45, .46, .47, .46], "gap from annotation style"),
    }
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), sharey=True)
    for ax, (name, (rsna, chum, note)) in zip(axes, data.items()):
        for vals, c, lab, mk in [(rsna, BLUE, "RSNA (in-domain)", "o"), (chum, ORANGE, "CHUM (out-of-domain)", "s")]:
            ax.plot(range(6), vals, color=c, lw=2, marker=mk, ms=8, mec="white", mew=1.5, label=lab)
        up = rsna[-1] >= chum[-1]
        ax.annotate(f"{rsna[-1]:.2f}", (5, rsna[-1]), (0, 9 if up else -17), textcoords="offset points", ha="center", fontsize=10)
        ax.annotate(f"{chum[-1]:.2f}", (5, chum[-1]), (0, -17 if up else 9), textcoords="offset points", ha="center", fontsize=10)
        ax.set_title(f"{name}: {note}")
        ax.set(xticks=range(6), xticklabels=x, ylim=(0, 1.02), xlim=(-.3, 5.4), xlabel="training masks")
    axes[0].set_ylabel("median Dice")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.09))
    fig.tight_layout()
    save(fig, "generalization.png")


def why_reports_fail():
    """Containment (table 9), volume error (table 10), exact-volume threshold (section 4.2)."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    specs = [
        ("The cited region misses the lesion", ["cited\nstructure", "all 12\nstructures", "reported\nhemisphere"],
         [9, 51, 100], [ORANGE, NEUTRAL, NEUTRAL], "% of ICH inside region (median)", "{:.0f}%", 112),
        ("The model measures volume better", ["model\n(25 masks)", "report\n(ABC/2)"],
         [1.47, 4.44], [BLUE, ORANGE], "median absolute error (mL)", "{:.2f}", 5),
        ("Volume is not the bottleneck", ["model\noutput", "cut at exact\nvolume"],
         [.862, .868], [BLUE, NEUTRAL], "ICH Dice", "{:.3f}", 1),
    ]
    for ax, (title, labs, vals, cols, ylab, fmt, top) in zip(axes, specs):
        ax.bar(range(len(vals)), vals, width=.5, color=cols)
        for i, v in enumerate(vals):
            ax.annotate(fmt.format(v), (i, v), (0, 4), textcoords="offset points", ha="center", weight="bold")
        ax.set_title(title, fontsize=11.5)
        ax.set(xticks=range(len(vals)), xticklabels=labs, ylabel=ylab, ylim=(0, top), xlim=(-.6, len(vals) - .4))
    fig.tight_layout(w_pad=2.5)
    save(fig, "why_reports_fail.png")


def losses():
    """Size constraint (eq. 2, tau = 0.4) and a schematic of the intensity anchor (section 4.5)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1.25, 1]})
    v, tau = np.linspace(0, 3, 600), .4
    lo, hi = 1 - tau, 1 + tau
    c = (np.clip(lo - v, 0, None) ** 2 + np.clip(v - hi, 0, None) ** 2) / (v + 1) ** 2
    a.axvspan(lo, hi, color=AQUA, alpha=.15, lw=0)
    a.plot(v, c, color=BLUE, lw=2.4)
    a.axvline(1, color=MUTED, lw=1, ls="--")
    a.text(1, .30, "no penalty\n±40%", ha="center", va="center", fontsize=10,
           bbox=dict(fc="#d9f4ef", ec="none", pad=2))
    a.text(.13, .33, "too small", fontsize=10, color=MUTED)
    a.text(2.15, .13, "too large", fontsize=10, color=MUTED)
    a.set_title("Size loss: keep the volume in a band")
    a.set(xlabel="predicted volume / reported volume", ylabel="penalty", xlim=(0, 3), ylim=(-.008, .4))

    b.set_aspect("equal"); b.axis("off")
    b.set(xlim=(-3.2, 5.6), ylim=(-2.5, 2.5))
    b.add_patch(FancyBboxPatch((-3, -2.3), 6, 4.6, boxstyle="round,pad=0,rounding_size=.15", fc=BLUE + "22", ec="none"))
    b.add_patch(Circle((0, 0), 1.9, fc="white", ec=NEUTRAL, lw=1.2))
    b.add_patch(Circle((0, 0), 1.25, fc="none", ec=INK, lw=1.4, ls="--"))
    b.add_patch(Circle((0, 0), .7, fc=ORANGE, ec="none"))
    for y, col, t in [(1.5, ORANGE, "sure lesion\n(eroded 4 mm)"), (.45, None, "pseudo-mask\noutline"),
                      (-.6, "white", "uncertain:\nno supervision"), (-1.65, BLUE + "22", "sure background\n(beyond 6 mm)")]:
        if col is None:
            b.plot([3.3, 3.65], [y, y], color=INK, lw=1.4, ls="--")
        else:
            b.add_patch(FancyBboxPatch((3.33, y - .14), .28, .28, boxstyle="round,pad=0,rounding_size=.05", fc=col, ec=NEUTRAL, lw=.8))
        b.text(3.85, y, t, va="center", fontsize=9.5)
    b.set_title("Intensity anchor (schematic)")
    fig.tight_layout(w_pad=3)
    save(fig, "losses.png")


def results():
    """ICH size loss (figure 7) and IVH size loss (figures 14 and 15)."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    ich = {"ICH on RSNA": ([.69, .80, .85], [.69, .70, .77]), "ICH on CHUM": ([.79, .81, .86], [.78, .79, .82])}
    for ax, (t, (base, ft)) in zip(axes, ich.items()):
        for vals, off, col, lab in [(base, -.19, BLUE, "masks only"), (ft, .19, ORANGE, "masks + reports")]:
            ax.bar(np.arange(3) + off, vals, width=.34, color=col, label=lab)
            for i, v in enumerate(vals):
                ax.annotate(f"{v:.2f}", (i + off, v), (0, 3), textcoords="offset points", ha="center", fontsize=10)
        ax.set_title(t)
        ax.set(xticks=range(3), xticklabels=["5", "10", "25"], xlabel="training masks", ylim=(0, 1))
    axes[0].set_ylabel("median Dice")
    ax = axes[2]
    vals = [.568, .625, .421, .417]
    ax.bar(range(4), vals, width=.55, color=[BLUE, AQUA, ORANGE, ORANGE])
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.3f}", (i, v), (0, 3), textcoords="offset points", ha="center", fontsize=10)
    ax.axhline(.568, color=MUTED, lw=1, ls="--", zorder=0)
    ax.set_title("IVH on RSNA (25 masks)")
    ax.set(xticks=range(4), ylim=(0, 1))
    ax.set_xticklabels(["masks\nonly", "+ true\nvolume", "+ report\nlower bound", "+ report\nrange"], fontsize=9.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", ncol=2, bbox_to_anchor=(.05, 1.09))
    fig.tight_layout(w_pad=1.8)
    save(fig, "results.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (pipeline, generalization, why_reports_fail, losses, results):
        draw()
    print(f"figures written to {OUT}")
