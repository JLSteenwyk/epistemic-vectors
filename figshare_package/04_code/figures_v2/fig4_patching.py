"""Figure 4 -- targeted activation patching of the confabulating direction.

a  wrong-answer patching: any answer change vs rescue to correct
b  right-answer patching (control): any answer change vs disrupt to wrong
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

from config import (
    DOUBLE_COL, MODELS, MODEL_LABELS,
    AXIS_LABEL_SIZE, TICK_SIZE, TITLE_SIZE, LEGEND_SIZE, PAPER_DIR,
)
from style import setup_style
from utils import save_fig, panel_label, load_json, legend_below

setup_style()

FIG_DIR = PAPER_DIR / "figures"

C_FLIP    = "#BBBBBB"   # neutral grey for "any answer change"
C_RESCUE  = "#0077BB"   # blue for rescue-to-correct (good)
C_DISRUPT = "#CC3311"   # red for disrupt-to-wrong (bad)


def _load_all():
    rows = {}
    for m in MODELS:
        rows[m] = load_json(FIG_DIR / "activation_patching" /
                            f"activation_patching_{m}.json")
    return rows


def _grouped_bars(ax, models, vals1, vals2, c1, c2, label1, label2, ylim=(0, 100)):
    x = np.arange(len(models))
    w = 0.38
    bars1 = ax.bar(x - w / 2, vals1, w, color=c1, edgecolor="white",
                   linewidth=0.5, label=label1)
    bars2 = ax.bar(x + w / 2, vals2, w, color=c2, edgecolor="white",
                   linewidth=0.5, label=label2)

    for bars in (bars1, bars2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.5,
                    f"{h:.0f}%", ha="center", va="bottom",
                    fontsize=TICK_SIZE - 0.5, color="#222222")

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in models])
    ax.set_ylabel("% of patched questions")
    ax.set_ylim(*ylim)
    legend_below(ax, ncol=2, y=-0.22)


def _panel_a(ax, rows):
    """Wrong-answer patching."""
    flip = [rows[m]["wrong_flip_rate"] * 100 for m in MODELS]
    rescue = [rows[m]["rescue_rate"] * 100 for m in MODELS]
    _grouped_bars(ax, MODELS, flip, rescue, C_FLIP, C_RESCUE,
                  "Any answer change", "Rescued to correct")
    ax.set_title("Wrong-answer patching",
                 fontsize=TITLE_SIZE, pad=4)


def _panel_b(ax, rows):
    """Right-answer patching (control)."""
    flip = [rows[m]["right_flip_rate"] * 100 for m in MODELS]
    disrupt = [rows[m]["disrupt_rate"] * 100 for m in MODELS]
    _grouped_bars(ax, MODELS, flip, disrupt, C_FLIP, C_DISRUPT,
                  "Any answer change", "Disrupted to wrong",
                  ylim=(0, 100))
    ax.set_title("Right-answer patching (control)",
                 fontsize=TITLE_SIZE, pad=4)


def generate():
    rows = _load_all()
    fig = plt.figure(figsize=(DOUBLE_COL, 3.3))
    gs = gridspec.GridSpec(
        1, 2, figure=fig,
        wspace=0.30,
        left=0.07, right=0.985, top=0.88, bottom=0.26,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    _panel_a(ax_a, rows); panel_label(ax_a, "a")
    _panel_b(ax_b, rows); panel_label(ax_b, "b")

    save_fig(fig, "figure4_patching")


if __name__ == "__main__":
    generate()
