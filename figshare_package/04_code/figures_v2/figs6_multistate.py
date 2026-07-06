"""Supp. Fig. S6 -- multi-state steering dose-response.

Three pilot models, three states each.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from config import (
    DOUBLE_COL, MODEL_LABELS,
    CAT_SELF, CAT_WORLD, CAT_STANCE,
    AXIS_LABEL_SIZE, TICK_SIZE, TITLE_SIZE, LEGEND_SIZE, PAPER_DIR,
)
from style import setup_style
from utils import save_fig, panel_label, load_json, chance_line, fig_legend_below

setup_style()

PILOT = ["qwen25_1_5b"]
FIG_DIR = PAPER_DIR / "figures"

STATE_COLOR = {
    "uncertain": CAT_SELF,
    "certain":   CAT_WORLD,
    "hedging":   CAT_STANCE,
}
STATE_LABEL = {"uncertain": "Uncertain", "certain": "Certain", "hedging": "Hedging"}


def _panel(ax, model):
    report = load_json(FIG_DIR / "multi_state_steering" /
                       f"multi_state_steering_{model}.json")
    for state in ("uncertain", "certain", "hedging"):
        if state not in report.get("states", {}):
            continue
        sdata = report["states"][state]["strengths"]
        strengths = sorted(float(s) for s in sdata)
        accs = [sdata[str(s)]["accuracy"] for s in strengths]
        ax.plot(strengths, accs, "o-",
                color=STATE_COLOR[state], linewidth=1.1, markersize=3,
                label=STATE_LABEL[state])
    chance_line(ax, 0.25)
    ax.set_xlabel(r"Steering strength $\alpha$")
    ax.set_title(MODEL_LABELS[model], fontsize=TITLE_SIZE, pad=4)
    ax.set_ylim(-0.02, 1.02)


def generate():
    fig = plt.figure(figsize=(DOUBLE_COL, 2.9))
    gs = gridspec.GridSpec(
        1, 3, figure=fig, wspace=0.25,
        left=0.075, right=0.985, top=0.86, bottom=0.28,
    )
    handles_capture = None
    for i, m in enumerate(PILOT):
        ax = fig.add_subplot(gs[0, i])
        _panel(ax, m)
        if i == 0:
            ax.set_ylabel("Accuracy")
            handles_capture = ax.get_legend_handles_labels()
        else:
            ax.tick_params(labelleft=False)
        panel_label(ax, "abc"[i])

    if handles_capture:
        h, lab = handles_capture
        from matplotlib.lines import Line2D
        fig_legend_below(fig, handles=h, labels=lab, y=0.02, ncol=len(h))

    save_fig(fig, "figure_s6_multistate_steering")


if __name__ == "__main__":
    generate()
