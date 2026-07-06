"""Supp. Fig. S18 -- letter-token entropy vs confabulating projection.

a  ROC-AUC for error detection by entropy / logprob / confab / ensembles
b  Pearson r of letter entropy vs (logprob, confab, wrong-indicator)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pypubfigs.palettes import friendly_pal

from config import (
    DOUBLE_COL, MODELS, MODEL_LABELS,
    AXIS_LABEL_SIZE, TICK_SIZE, TITLE_SIZE, LEGEND_SIZE, PAPER_DIR,
)
from style import setup_style
from utils import save_fig, panel_label, load_json, legend_below

setup_style()

REPORT = (PAPER_DIR / "figures" / "letter_entropy"
          / "letter_entropy_report.json")

VIB = friendly_pal("vibrant_seven")
METHODS = [
    ("auc_entropy",                "Entropy",           VIB[0]),
    ("auc_logprob_only",           "Logprob",           "#BBBBBB"),
    ("auc_confab",                 "Confab. vector",    VIB[1]),
    ("auc_entropy_plus_confab",    "Entropy + confab",  VIB[3]),
    ("auc_all_three",              "All three",         VIB[4]),
]

R_PAIRS = [
    ("r_entropy_vs_logprob", "vs logprob", "#BBBBBB"),
    ("r_entropy_vs_confab",  "vs confab",  VIB[1]),
    ("r_entropy_vs_wrong",   "vs wrong",   VIB[3]),
]


def _mean(v):
    if isinstance(v, dict):
        return v.get("mean", 0)
    return v or 0


def _panel_a(ax, report):
    x = np.arange(len(MODELS))
    w = 0.16
    for k, (key, label, color) in enumerate(METHODS):
        vals = [_mean(report[m].get(key, 0)) for m in MODELS]
        offset = (k - 2) * w
        ax.bar(x + offset, vals, w, color=color, edgecolor="white",
               linewidth=0.4, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS],
                       rotation=15, ha="right")
    ax.set_ylabel("ROC-AUC (error detection)")
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Letter-token entropy vs confab projection",
                 fontsize=TITLE_SIZE, pad=4)
    legend_below(ax, ncol=5, y=-0.34, fontsize=LEGEND_SIZE - 1)


def _panel_b(ax, report):
    x = np.arange(len(MODELS))
    w = 0.27
    for k, (key, label, color) in enumerate(R_PAIRS):
        vals = [report[m].get(key, 0) for m in MODELS]
        offset = (k - 1) * w
        ax.bar(x + offset, vals, w, color=color, edgecolor="white",
               linewidth=0.4, label=label)
    ax.axhline(0, color="#444444", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS],
                       rotation=15, ha="right")
    ax.set_ylabel(r"Pearson $r$")
    ax.set_ylim(-0.2, 1.0)
    ax.set_title("Letter-entropy correlations",
                 fontsize=TITLE_SIZE, pad=4)
    legend_below(ax, ncol=3, y=-0.34, fontsize=LEGEND_SIZE - 1)


def generate():
    report = load_json(REPORT)
    fig = plt.figure(figsize=(DOUBLE_COL, 3.1))
    gs = gridspec.GridSpec(
        1, 2, figure=fig, wspace=0.30,
        width_ratios=[1.4, 1.0],
        left=0.075, right=0.985, top=0.86, bottom=0.32,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    _panel_a(ax_a, report); panel_label(ax_a, "a")
    _panel_b(ax_b, report); panel_label(ax_b, "b")
    save_fig(fig, "figure_s18_letter_entropy")


if __name__ == "__main__":
    generate()
