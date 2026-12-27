"""Static figures, regenerated entirely from saved result tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter

from selection import SEEDS

INK, QUIET, RULE = "#102B38", "#476372", "#D5E1E5"
GREY, BLUE, ORANGE, TEAL = "#758995", "#3059A8", "#B24B17", "#00786D"
ARMS = {"uniform": ("Uniform", BLUE, "s"), "hard": ("Hard", ORANGE, "D"), "all": ("All eight", TEAL, "o")}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                     "xtick.color": QUIET, "ytick.color": INK, "axes.labelcolor": QUIET,
                     "axes.edgecolor": RULE, "axes.titlecolor": INK, "axes.titleweight": "bold",
                     "axes.titlesize": 12, "axes.titlelocation": "left", "axes.titlepad": 15})


def canvas(scope, title, caption):
    fig = plt.figure(figsize=(13, 6.55), facecolor="white")
    fig.text(.05, .928, scope, fontsize=10, weight="bold", color=TEAL)
    fig.text(.05, .853, title, fontsize=22, weight="bold")
    fig.text(.05, .791, caption, fontsize=11, color=QUIET)
    fig.add_artist(plt.Line2D([.05,.95], [.148,.148], transform=fig.transFigure, color=RULE, lw=1))
    return fig


def grid(ax, axis):
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.grid(axis=axis, color=RULE, linewidth=.75)
    ax.tick_params(length=0, pad=8)
    ax.set_axisbelow(True)


def primary(stats, destination):
    outcome = stats["fresh"]["bridge"]
    n = outcome["n"]
    fig = canvas("01    /    FRESH BRIDGE QUESTIONS", "Choosing two negatives from eight",
                 f"Both annotated paragraphs in the first five    ·    {n:,} questions    ·    Five paired training seeds")
    a = fig.add_axes([.154, .246, .275, .416])
    b = fig.add_axes([.59, .246, .267, .416])
    a.set_title("Mean coverage across runs")
    b.set_title("Hard minus uniform, percentage points")
    grid(a, "x")
    grid(b, "x")
    ref = outcome["methods"]
    left = [("BM25", "bm25", GREY, "o"), ("Frozen", "frozen", GREY, "o")]
    left.extend((name, key, color, shape) for key, (name, color, shape) in ARMS.items())
    ypos = [4.5, 3.5, 2, 1, 0]
    for y, (_, key, color, shape) in zip(ypos, left, strict=True):
        x = ref[key]["both"]*100
        a.plot([0, x], [y, y], color=color, lw=2, alpha=.72)
        a.scatter(x, y, marker=shape, color=color, s=63, zorder=3)
        a.text(x+3.1, y, f"{x:.1f}%", va="center", weight="bold", fontsize=10)
    a.set_yticks(ypos, [p[0] for p in left])
    a.set(ylim=(-.55,5.05), xlim=(0,113), xticks=[0,25,50,75,100])
    a.xaxis.set_major_formatter(PercentFormatter(100, 0))
    gains = [100*outcome["paired"][str(s)]["gain"] for s in SEEDS]
    delta = 100*outcome["difference"]
    lo, hi = np.array(outcome["intervals"]["question_ci95"])*100
    spread = max(abs(lo), abs(hi), max(map(abs, gains)), 2.5)
    b.axvspan(-2, 2, color="#F1F4F7")
    b.axvline(0, color=QUIET, lw=1.1)
    for y, v in zip(range(5, 0, -1), gains, strict=True):
        b.plot([0,v], [y,y], color=GREY, lw=1.5)
        b.scatter(v, y, color=INK, s=47, zorder=3)
        b.text(1.05, y, f"{v:+.2f}", transform=b.get_yaxis_transform(), va="center", fontsize=10)
    b.plot([lo,hi], [-.42,-.42], color=TEAL, lw=3, solid_capstyle="round")
    b.scatter(delta, -.42, marker="D", s=73, color=TEAL, zorder=3)
    b.text(1.05, -.42, f"{delta:+.2f}", transform=b.get_yaxis_transform(), va="center",
           weight="bold", color=TEAL, fontsize=10)
    b.set_yticks([5,4,3,2,1,-.42], [f"Seed {s}" for s in SEEDS]+["Mean"])
    b.set(ylim=(-1.1,5.6), xlim=(min(-2.5, min([*gains,lo,0])-spread*.15),
                                  max(2.5, max([*gains,hi,0])+spread*.15)))
    b.xaxis.set_major_locator(MaxNLocator(6))
    fig.text(.05, .087, f"Paired difference {delta:+.2f} points   ·   95% question bootstrap interval "
             f"[{lo:+.2f}, {hi:+.2f}]   ·   Shading spans the ±2 point practical thresholds.", fontsize=10.4)
    fig.text(.05, .041, "Positive differences favor hard negatives. Each run ranks the same ten candidates. "
             "All eight uses a larger training budget.", fontsize=10, color=QUIET)
    fig.savefig(destination/"bridge.png", dpi=165)
    plt.close(fig)


def learning(stats, training, destination):
    fits = training["fits"]
    fig = canvas("02    /    DEVELOPMENT", "Learning curves for three sampling rules",
                 "4,096 training questions    ·    768 development questions    ·    Lines show means and bands show seed ranges")
    a = fig.add_axes([.096, .257, .352, .411])
    b = fig.add_axes([.581, .257, .352, .411])
    a.set_title("Pairwise loss on selected training examples")
    b.set_title("Both paragraphs in the first five")
    for ax in (a, b):
        grid(ax, "y")
        ax.set(xlim=(.88, 3.12), xticks=[1, 2, 3], xlabel="Epoch")
        ax.yaxis.set_major_locator(MaxNLocator(5))
    for arm, (name, color, shape) in ARMS.items():
        runs = [fits[f"{arm}-{s}"]["history"] for s in SEEDS]
        raw = np.array([[h["training_loss"] for h in run] for run in runs])
        cover = np.array([[h["dev"]["both_at_5"] for h in run] for run in runs])
        for ax, arr in ((a, raw), (b, cover)):
            ax.fill_between([1, 2, 3], arr.min(axis=0), arr.max(axis=0), color=color, alpha=.14, lw=0)
            ax.plot([1, 2, 3], arr.mean(axis=0), color=color, marker=shape, label=name, lw=2.1, ms=6)
    b.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    fig.legend(*a.get_legend_handles_labels(), loc="upper right", ncol=3, bbox_to_anchor=(.96,.965),
               frameon=False, handlelength=1.8, columnspacing=1.6)
    fig.text(.05, .092, "Training losses use different sets of negatives. Compare their trends within each method.", fontsize=10.4)
    fig.text(.05, .044, "Development coverage uses the same ten candidates for every method. "
             "All final checkpoints were fixed at epoch three.", color=QUIET, fontsize=10)
    fig.savefig(destination/"learning.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    folder = parser.parse_args().results
    stats = json.loads((folder/"summary.json").read_bytes())
    primary(stats, folder)
    learning(stats, json.loads((folder/"training.json").read_bytes()), folder)
