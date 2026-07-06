"""Supp. Fig. S17 -- calibration of vector-based wrongness probabilities.

a  reliability diagrams per model (vector, logprob, combined)
b  ECE per model
c  Brier per model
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
from utils import save_fig, panel_label, load_json

setup_style()

REPORT = (PAPER_DIR / "figures" / "calibration" / "calibration_report.json")

VIB = friendly_pal("vibrant_seven")
METHODS = [
    ("vector",   "Vector",   VIB[0]),
    ("logprob",  "Logprob",  "#BBBBBB"),
    ("combined", "Combined", VIB[4]),
]


def _panel_reliability(ax, m, report, show_y=False):
    """Reliability diagram. ECE values shown as a compact text block in
    the lower-right corner (away from the rising calibration curve),
    rather than a legend that covers the diagonal. The shared legend
    below the row identifies the colours."""
    r = report[m]
    ax.plot([0, 1], [0, 1], color="#BBBBBB",
            linewidth=0.6, linestyle="--", zorder=1)
    ece_lines = []
    for key, label, color in METHODS:
        d = r[key]
        pred = np.array(d["pred_mean"])
        obs = np.array(d["obs_mean"])
        mask = ~np.isnan(pred)
        ax.plot(pred[mask], obs[mask], "o-", color=color,
                linewidth=1.0, markersize=2.8)
        ece_lines.append((label, color, d["ece"]))

    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title(MODEL_LABELS[m], fontsize=TITLE_SIZE - 1, pad=2)
    ax.set_xlabel(r"Predicted $P(\mathrm{wrong})$",
                  fontsize=AXIS_LABEL_SIZE - 1)
    if show_y:
        ax.set_ylabel("Observed wrong rate",
                      fontsize=AXIS_LABEL_SIZE - 1)

    # ECE values block in the bottom-right corner, away from the curve.
    y_base = 0.30
    for i, (label, color, ece) in enumerate(ece_lines):
        ax.text(0.97, y_base - i * 0.085,
                f"ECE = {ece:.02f}",
                fontsize=LEGEND_SIZE - 1.5, color=color,
                ha="right", va="top",
                transform=ax.transAxes, fontweight="semibold")

    ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1.0]); ax.set_yticks([0, 0.5, 1.0])


def _panel_bars(ax, key, report, ylabel, title):
    """Bar panel for ECE / Brier. The shared legend at the centre of the
    figure carries the method colours, so no in-axes legend is needed."""
    x = np.arange(len(MODELS))
    w = 0.27
    for j, (mk, label, color) in enumerate(METHODS):
        vals = [report[m][mk][key] for m in MODELS]
        offset = (j - 1) * w
        ax.bar(x + offset, vals, w, color=color,
               edgecolor="white", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS],
                       rotation=15, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=TITLE_SIZE, pad=4)


def generate():
    report = load_json(REPORT)
    fig = plt.figure(figsize=(DOUBLE_COL, 5.6))
    gs = gridspec.GridSpec(
        2, 5, figure=fig,
        height_ratios=[1.5, 1.0],
        hspace=0.70, wspace=0.30,
        left=0.075, right=0.985, top=0.93, bottom=0.10,
    )
    for k, m in enumerate(MODELS):
        ax = fig.add_subplot(gs[0, k])
        _panel_reliability(ax, m, report, show_y=(k == 0))
        if k == 0:
            panel_label(ax, "a", x=-0.30)

    # Shared method-color legend below the reliability row.
    leg_handles = [plt.Line2D([0], [0], marker="o", color=color,
                              linewidth=1.0, markersize=4.0, label=label)
                   for _, label, color in METHODS]
    leg = fig.legend(handles=leg_handles, loc="upper center",
                     bbox_to_anchor=(0.5, 0.585),
                     ncol=3, frameon=False,
                     fontsize=LEGEND_SIZE,
                     handlelength=1.4, handletextpad=0.4,
                     columnspacing=1.5)

    ax_ece = fig.add_subplot(gs[1, :3])
    ax_bri = fig.add_subplot(gs[1, 3:])
    _panel_bars(ax_ece, "ece", report, "ECE",
                "Expected calibration error (lower is better)")
    _panel_bars(ax_bri, "brier", report, "Brier",
                "Brier score (lower is better)")
    panel_label(ax_ece, "b")
    panel_label(ax_bri, "c", x=-0.18)

    save_fig(fig, "figure_s17_calibration")


if __name__ == "__main__":
    generate()
