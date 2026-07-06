"""Supp. Fig. S1 -- behavioural validation across models.

a  tracking correlations (Pearson r) for the 4 tracking states across all 5 models
b  internal vs expressed ECE per model
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from config import (
    DOUBLE_COL, MODELS, MODEL_LABELS,
    TRACK_STATES, TRACK_SHORT,
    CAT_SELF, CAT_WORLD,
    AXIS_LABEL_SIZE, TICK_SIZE, TITLE_SIZE, LEGEND_SIZE, PAPER_DIR,
)
from style import setup_style
from utils import save_fig, panel_label, load_json, legend_below

setup_style()

FIG_DIR = PAPER_DIR / "figures"

STATE_COLOR = {
    "certain":       "#2166AC",   # blue (calm confidence)
    "uncertain":     "#E69F00",
    "guessing":      "#D55E00",
    "confabulating": "#7f1d1d",
}


def _panel_a(ax):
    x = np.arange(len(MODELS))
    w = 0.20
    for k, state in enumerate(TRACK_STATES):
        rs = []
        for m in MODELS:
            p4 = load_json(FIG_DIR / "phase4" / f"phase4_report_{m}.json")
            rs.append(p4["experiment_a"]["correlations"][state]["r"])
        offset = (k - 1.5) * w
        ax.bar(x + offset, rs, w, color=STATE_COLOR[state],
               edgecolor="white", linewidth=0.4,
               label=TRACK_SHORT[state])
    ax.axhline(0, color="#444444", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS],
                       rotation=15, ha="right")
    ax.set_ylabel(r"Pearson $r$ with correctness")
    ax.set_title("Tracking correlations across models",
                 fontsize=TITLE_SIZE, pad=4)
    legend_below(ax, ncol=4, y=-0.36)


def _panel_b(ax):
    x = np.arange(len(MODELS))
    w = 0.36
    ie, ee = [], []
    for m in MODELS:
        p4 = load_json(FIG_DIR / "phase4" / f"phase4_report_{m}.json")
        ie.append(p4["experiment_b"]["calibration"]["internal"]["ece"])
        ee.append(p4["experiment_b"]["calibration"]["expressed"]["ece"])
    ax.bar(x - w / 2, ie, w, color="#004488", edgecolor="white",
           linewidth=0.5, label="Internal")
    ax.bar(x + w / 2, ee, w, color="#BB5566", edgecolor="white",
           linewidth=0.5, label="Expressed")
    for xv, v in zip(np.concatenate([x - w / 2, x + w / 2]), ie + ee):
        ax.text(xv, v + 0.005, f"{v:.2f}", ha="center", va="bottom",
                fontsize=TICK_SIZE - 0.5, color="#222222")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS],
                       rotation=15, ha="right")
    ax.set_ylabel("Expected calibration error")
    ax.set_title("Calibration: internal vs expressed",
                 fontsize=TITLE_SIZE, pad=4)
    legend_below(ax, ncol=2, y=-0.36)


def generate():
    fig = plt.figure(figsize=(DOUBLE_COL, 3.1))
    gs = gridspec.GridSpec(
        1, 2, figure=fig, wspace=0.30,
        left=0.075, right=0.985, top=0.86, bottom=0.30,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    _panel_a(ax_a); panel_label(ax_a, "a")
    _panel_b(ax_b); panel_label(ax_b, "b")
    save_fig(fig, "figure_s1_behavioral")


if __name__ == "__main__":
    generate()
