"""Supp. Fig. S9 -- semantic-content control.

a  best-layer |r| vs surface-controlled |r| (Pearson) per state, per model
b  layer-0 |r| vs best-layer |r| per state, per model (showing surface vs deep)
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
    AXIS_LABEL_SIZE, TICK_SIZE, TITLE_SIZE, LEGEND_SIZE, PAPER_DIR,
)
from style import setup_style
from utils import save_fig, panel_label, load_json

setup_style()

REPORT = (PAPER_DIR / "figures" / "semantic_control"
          / "semantic_control_report.json")

STATE_COLOR = {
    "certain":       "#2166AC",
    "uncertain":     "#E69F00",
    "guessing":      "#D55E00",
    "confabulating": "#7f1d1d",
}


def _panel(ax, kind, report):
    """kind = 'surface' (raw vs partial(surface)) or 'depth' (L0 vs best)"""
    x = np.arange(len(MODELS))
    w = 0.20
    for k, state in enumerate(TRACK_STATES):
        first, second = [], []
        for m in MODELS:
            mr = report[m][state]
            if kind == "surface":
                first.append(abs(mr.get("r_raw_best", 0)))
                second.append(abs(mr.get("r_partial_surface", 0)))
            else:
                first.append(abs(mr.get("r0_layer0", 0)))
                second.append(abs(mr.get("r_raw_best", 0)))
        offset = (k - 1.5) * w
        ax.bar(x + offset - w * 0.22, first, w * 0.42,
               color=STATE_COLOR[state], edgecolor="white",
               linewidth=0.3, alpha=1.0,
               label=TRACK_SHORT[state] if kind == "surface" else None)
        ax.bar(x + offset + w * 0.22, second, w * 0.42,
               color=STATE_COLOR[state], edgecolor="white",
               linewidth=0.3, alpha=0.45)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS],
                       rotation=15, ha="right")
    ax.set_ylabel(r"$|r|$ with correctness")
    if kind == "surface":
        ax.set_title("Raw (dark) vs surface-controlled (light)",
                     fontsize=TITLE_SIZE, pad=4)
        # Headroom so legend doesn't overlap bars.
        ax.set_ylim(0, max(0.7, ax.get_ylim()[1]) * 1.05)
        ax.legend(loc="upper center",
                  bbox_to_anchor=(0.5, 1.30),
                  ncol=4, fontsize=LEGEND_SIZE - 1,
                  handlelength=0.9, handletextpad=0.3,
                  columnspacing=0.8, frameon=False,
                  borderaxespad=0.1)
    else:
        ax.set_title("Layer 0 (light) vs best layer (dark)",
                     fontsize=TITLE_SIZE, pad=4)


def generate():
    report = load_json(REPORT)
    fig = plt.figure(figsize=(DOUBLE_COL, 3.0))
    gs = gridspec.GridSpec(
        1, 2, figure=fig, wspace=0.30,
        left=0.075, right=0.985, top=0.78, bottom=0.20,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    _panel(ax_a, "surface", report); panel_label(ax_a, "a")
    _panel(ax_b, "depth",   report); panel_label(ax_b, "b")
    save_fig(fig, "figure_s17_semantic_control")


if __name__ == "__main__":
    generate()
