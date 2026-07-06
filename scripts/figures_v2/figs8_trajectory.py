"""Supp. Fig. S8 -- within-layer trajectory of epistemic projections.

One panel per pilot model. Lines are Cohen's d between correctly and
incorrectly answered held-out questions, projected onto each tracking
state's vector at each layer.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from config import (
    DOUBLE_COL, MODEL_LABELS,
    CAT_SELF, CAT_WORLD, CAT_REASON, CAT_STANCE,
    AXIS_LABEL_SIZE, TICK_SIZE, TITLE_SIZE, LEGEND_SIZE, PAPER_DIR,
)
from style import setup_style
from utils import save_fig, panel_label, load_json, fig_legend_below

setup_style()

REPORT = PAPER_DIR / "figures" / "trajectory" / "trajectory_report.json"
PILOT = ["qwen25_1_5b"]

STATE_COLOR = {
    "confabulating": "#7f1d1d",
    "uncertain":     CAT_SELF,
    "guessing":      "#D55E00",
    "certain":       CAT_WORLD,
}
STATE_LABEL = {
    "confabulating": "Confabulating",
    "uncertain":     "Uncertain",
    "guessing":      "Guessing",
    "certain":       "Certain",
}


def _panel(ax, model, report):
    mdata = report.get(model)
    if not mdata:
        return
    layers = mdata["layers"]
    max_l = max(layers)
    pct = [l / max_l * 100 for l in layers]
    for state in ("confabulating", "uncertain", "guessing", "certain"):
        if state not in mdata:
            continue
        d = np.array(mdata[state]["cohens_d"])
        ax.plot(pct, d, linewidth=1.1, color=STATE_COLOR[state],
                label=STATE_LABEL[state])
    ax.axhline(0, color="#888888", linewidth=0.4, linestyle="--")
    ax.set_xlabel("Depth (% of layers)")
    ax.set_title(MODEL_LABELS[model], fontsize=TITLE_SIZE, pad=4)


def generate():
    report = load_json(REPORT)
    fig = plt.figure(figsize=(DOUBLE_COL, 2.9))
    gs = gridspec.GridSpec(
        1, 3, figure=fig, wspace=0.20,
        left=0.075, right=0.985, top=0.86, bottom=0.28,
    )
    handles_capture = None
    for i, m in enumerate(PILOT):
        ax = fig.add_subplot(gs[0, i])
        _panel(ax, m, report)
        if i == 0:
            ax.set_ylabel(r"Cohen's $d$ correct vs wrong")
            handles_capture = ax.get_legend_handles_labels()
        else:
            ax.tick_params(labelleft=False)
        panel_label(ax, "abc"[i])

    if handles_capture:
        h, lab = handles_capture
        fig_legend_below(fig, handles=h, labels=lab, y=0.02, ncol=len(h))

    save_fig(fig, "figure_s16_trajectory")


if __name__ == "__main__":
    generate()
