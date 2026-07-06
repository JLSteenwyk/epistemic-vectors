"""Supp. Fig. S14 -- MMLU-Pro questions in epistemic PC1-PC3 space,
coloured by correctness (one panel per model).

Uses the GIF-aesthetic 3D style: white panes, no chrome.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from config import (
    DOUBLE_COL, MODELS, MODEL_LABELS,
    AXIS_LABEL_SIZE, TICK_SIZE, TITLE_SIZE, LEGEND_SIZE, PAPER_DIR,
)
from style import setup_style
from utils import save_fig, load_json

setup_style()

REPORT = (PAPER_DIR / "figures" / "domain_geometry"
          / "domain_geometry_report.json")

C_CORRECT = "#117733"   # green
C_WRONG   = "#CC3311"   # red


def _strip(ax):
    ax.set_facecolor("white")
    ax.grid(False)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor("white"); pane.set_edgecolor("white"); pane.set_alpha(0)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.line.set_color((1, 1, 1, 0))
        axis.set_ticks([]); axis.set_ticklabels([])
        axis.label.set_visible(False)


def _panel(ax, model, report):
    r = report.get(model)
    if r is None or "mmlu_per_question" not in r:
        return
    _strip(ax)
    q = r["mmlu_per_question"]
    coords = np.array(q["coords_3d"])
    correct = np.array(q.get("correct", [True] * len(coords)), dtype=bool)
    wrong = ~correct
    if wrong.any():
        ax.scatter(coords[wrong, 0], coords[wrong, 1], coords[wrong, 2],
                   c=C_WRONG, s=6, alpha=0.55, depthshade=False,
                   edgecolors="none")
    if correct.any():
        ax.scatter(coords[correct, 0], coords[correct, 1], coords[correct, 2],
                   c=C_CORRECT, s=6, alpha=0.78, depthshade=False,
                   edgecolors="none")
    n_c, n_w = int(correct.sum()), int(wrong.sum())
    ax.view_init(elev=20, azim=-58)
    ax.text2D(0.5, 0.99, MODEL_LABELS[model],
              transform=ax.transAxes, ha="center", va="top",
              fontsize=TITLE_SIZE, fontweight="bold")
    ax.text2D(0.5, 0.92,
              f"{n_c} correct  ·  {n_w} wrong",
              transform=ax.transAxes, ha="center", va="top",
              fontsize=TICK_SIZE, color="#555555")


def generate():
    report = load_json(REPORT)
    fig = plt.figure(figsize=(DOUBLE_COL, 4.4))
    gs = gridspec.GridSpec(
        2, 3, figure=fig, wspace=0.02, hspace=0.10,
        left=0.005, right=0.995, top=0.96, bottom=0.02,
    )
    letters = "abcde"
    for i, m in enumerate(MODELS):
        r, c = divmod(i, 3)
        ax = fig.add_subplot(gs[r, c], projection="3d")
        _panel(ax, m, report)
        ax.text2D(0.04, 0.99, letters[i],
                  transform=ax.transAxes,
                  fontsize=10, fontweight="bold",
                  va="top", ha="left")

    # Legend in cell (1, 2)
    ax_leg = fig.add_subplot(gs[1, 2])
    ax_leg.axis("off")
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="",
                   markerfacecolor=C_CORRECT, markeredgecolor="none",
                   markersize=8, label="Correct"),
        plt.Line2D([0], [0], marker="o", linestyle="",
                   markerfacecolor=C_WRONG, markeredgecolor="none",
                   markersize=8, label="Wrong"),
    ]
    ax_leg.legend(handles=handles, loc="center", frameon=False,
                  fontsize=AXIS_LABEL_SIZE, title="MMLU-Pro answer",
                  title_fontsize=AXIS_LABEL_SIZE,
                  handletextpad=0.5, labelspacing=1.2)

    save_fig(fig, "figure_s14_3d_per_model")


if __name__ == "__main__":
    generate()
