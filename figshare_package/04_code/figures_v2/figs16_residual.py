"""Supp. Fig. S16 -- geometry of the residual subspace.

a  cumulative variance of top-10 residual PCs (per model)
b  max |r| over top-3 residual PCs vs feature (per model)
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
)
from style import setup_style
from utils import save_fig, panel_label, load_json, legend_below

setup_style()

REPORT = (PAPER_DIR / "figures" / "residual_subspace"
          / "residual_subspace_report.json")

FEATURES = ["correct", "logprob", "char_len", "word_count", "answer_idx"]
FEATURE_LABELS = ["correct", "logprob", "|question|", "#words", "answer idx"]


def _panel_a(ax, report):
    for m in MODELS:
        var = report[m]["top_pc_variance"]
        cum = np.cumsum(var) * 100
        K = min(10, len(cum))
        ax.plot(range(1, K + 1), cum[:K], "o-",
                color=MODEL_COLOR[m], linewidth=1.0, markersize=3.0,
                label=MODEL_LABELS[m])
    ax.set_xlabel("# residual principal components")
    ax.set_ylabel("Cumulative variance (% of residual)")
    ax.set_xticks([1, 3, 5, 7, 9])
    ax.set_title("Residual subspace is diffuse",
                 fontsize=TITLE_SIZE, pad=4)
    legend_below(ax, ncol=5, y=-0.32, fontsize=LEGEND_SIZE - 0.5)


def _panel_b(ax, report):
    x = np.arange(len(FEATURES))
    w = 0.16
    for k, m in enumerate(MODELS):
        fc = report[m]["feature_correlations"]
        vals = [max(abs(fc[pc][f]) for pc in fc) for f in FEATURES]
        offset = (k - 2) * w
        ax.bar(x + offset, vals, w,
               color=MODEL_COLOR[m], edgecolor="white", linewidth=0.4,
               label=MODEL_LABELS[m])
    ax.set_xticks(x)
    ax.set_xticklabels(FEATURE_LABELS)
    ax.set_ylabel(r"Max $|r|$ over top-3 residual PCs")
    ax.set_ylim(0, 0.5)
    ax.set_title("Residual PCs correlate modestly with surface features",
                 fontsize=TITLE_SIZE, pad=4)
    legend_below(ax, ncol=5, y=-0.32, fontsize=LEGEND_SIZE - 0.5)


def generate():
    report = load_json(REPORT)
    fig = plt.figure(figsize=(DOUBLE_COL, 3.2))
    gs = gridspec.GridSpec(
        1, 2, figure=fig, wspace=0.30,
        left=0.075, right=0.985, top=0.88, bottom=0.28,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    _panel_a(ax_a, report); panel_label(ax_a, "a")
    _panel_b(ax_b, report); panel_label(ax_b, "b")
    save_fig(fig, "figure_s16_residual_subspace")


if __name__ == "__main__":
    generate()
