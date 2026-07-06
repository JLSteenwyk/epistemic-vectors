"""Supp. Fig. S15 -- variance partition of QA activations.

a  stacked bar: epistemic-only / shared / subject-only / residual
b  principal angles between epistemic and subject subspaces
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from config import (
    DOUBLE_COL, MODELS, MODEL_LABELS, MODEL_COLOR,
    AXIS_LABEL_SIZE, TICK_SIZE, TITLE_SIZE, LEGEND_SIZE, PAPER_DIR,
    COLOR_CHANCE,
)
from style import setup_style
from utils import save_fig, panel_label, load_json, legend_below

setup_style()

REPORT = (PAPER_DIR / "figures" / "variance_partition"
          / "variance_partition_report.json")

PARTS = ["E_only", "shared", "S_only", "residual"]
PART_LABELS = {
    "E_only":   "Epistemic only",
    "shared":   "Shared (E ∩ S)",
    "S_only":   "Subject only",
    "residual": "Residual",
}
PART_COLORS = {
    "E_only":   "#2166AC",   # blue
    "shared":   "#9970AB",   # purple
    "S_only":   "#E08214",   # orange
    "residual": "#BBBBBB",   # grey
}


def _panel_a(ax, report):
    x = np.arange(len(MODELS))
    bottoms = np.zeros(len(MODELS))
    for p in PARTS:
        vals = np.array([100 * report[m]["frac"][p] for m in MODELS])
        ax.bar(x, vals, bottom=bottoms, color=PART_COLORS[p],
               edgecolor="white", linewidth=0.5, label=PART_LABELS[p])
        for i, v in enumerate(vals):
            if v > 3:
                ax.text(x[i], bottoms[i] + v / 2, f"{v:.0f}%",
                        ha="center", va="center",
                        fontsize=TICK_SIZE - 1,
                        color="white" if p != "residual" else "#222222")
        bottoms += vals
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS],
                       rotation=15, ha="right")
    ax.set_ylabel("% of QA activation variance")
    ax.set_ylim(0, 100)
    ax.set_title("Variance partition: epistemic vs subject vs residual",
                 fontsize=TITLE_SIZE, pad=4)
    legend_below(ax, ncol=4, y=-0.36, fontsize=LEGEND_SIZE - 0.5)


def _panel_b(ax, report):
    for k, m in enumerate(MODELS):
        angles = report[m]["principal_angles_deg"]
        xs = np.full(len(angles), k) + np.linspace(-0.18, 0.18, len(angles))
        ax.scatter(xs, angles, c=MODEL_COLOR[m], s=22,
                   edgecolors="white", linewidths=0.4, zorder=3)
        ax.hlines(np.mean(angles), k - 0.25, k + 0.25,
                  color="#222222", linewidth=1.0, zorder=2)
    ax.axhline(90, color=COLOR_CHANCE, linewidth=0.5, linestyle="--")
    ax.text(len(MODELS) - 0.5, 91, "fully orthogonal",
            fontsize=TICK_SIZE - 1, color=COLOR_CHANCE,
            ha="right", va="bottom")
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS],
                       rotation=15, ha="right")
    ax.set_ylabel("Principal angle (deg)")
    ax.set_ylim(40, 100)
    ax.set_title("Principal angles: epistemic vs subject subspaces",
                 fontsize=TITLE_SIZE, pad=4)


def generate():
    report = load_json(REPORT)
    fig = plt.figure(figsize=(DOUBLE_COL, 3.2))
    gs = gridspec.GridSpec(
        1, 2, figure=fig, wspace=0.30,
        left=0.075, right=0.985, top=0.88, bottom=0.30,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    _panel_a(ax_a, report); panel_label(ax_a, "a")
    _panel_b(ax_b, report); panel_label(ax_b, "b")
    save_fig(fig, "figure_s15_variance_partition")


if __name__ == "__main__":
    generate()
