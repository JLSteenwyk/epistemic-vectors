"""Supp. Fig. S3 -- full 15x15 steering-specificity matrices for the 3 pilot models."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle

from config import (
    DOUBLE_COL, MODEL_LABELS,
    AXIS_LABEL_SIZE, TICK_SIZE, TITLE_SIZE, LEGEND_SIZE, PAPER_DIR,
)
from style import setup_style
from utils import save_fig, panel_label, load_json

setup_style()

FIG_DIR = PAPER_DIR / "figures"
PILOT = ["qwen25_1_5b"]

SHORT = {
    "analogizing": "Analog.", "asserting": "Assert.", "certain": "Certain",
    "confabulating": "Confab.", "contested": "Contest.", "deriving": "Deriv.",
    "established_consensus": "Est. cons.", "estimating": "Estim.",
    "guessing": "Guess.", "hedging": "Hedg.", "recalling": "Recall.",
    "recently_revised": "Rev.", "speculating": "Specul.",
    "uncertain": "Uncert.", "unknown_to_science": "Unknown",
}


def _panel(ax, model, fig):
    sp = load_json(FIG_DIR / "phase8c_specificity" /
                   f"phase8c_report_{model}.json")
    matrix = np.array(sp["matrix"])
    snames = sp["state_names"]
    n = len(snames)
    diag = np.diag(matrix).copy()
    diag[diag == 0] = 1
    norm = matrix / np.abs(diag)[:, None]
    vmax = max(abs(norm.min()), abs(norm.max()), 0.01)
    im = ax.imshow(norm, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([SHORT[s] for s in snames],
                       rotation=55, ha="right", fontsize=TICK_SIZE - 2.5)
    ax.set_yticklabels([SHORT[s] for s in snames],
                       fontsize=TICK_SIZE - 2.5)
    ax.tick_params(length=0)
    ax.set_title(MODEL_LABELS[model], fontsize=TITLE_SIZE, pad=4)
    for i in range(n):
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1,
                               fill=False, edgecolor="#DDAA33", linewidth=0.7))
    for sp_ in ax.spines.values():
        sp_.set_visible(True); sp_.set_linewidth(0.4)
    return im


def generate():
    fig = plt.figure(figsize=(DOUBLE_COL, 3.3))
    gs = gridspec.GridSpec(
        1, 3, figure=fig, wspace=0.40,
        left=0.06, right=0.93, top=0.86, bottom=0.27,
    )
    last = None
    for i, m in enumerate(PILOT):
        ax = fig.add_subplot(gs[0, i])
        last = _panel(ax, m, fig)
        if i == 0:
            ax.set_ylabel("Steering vector", fontsize=AXIS_LABEL_SIZE)
        panel_label(ax, "abc"[i], x=-0.2)

    # Shared colorbar on the right
    cax = fig.add_axes([0.945, 0.27, 0.015, 0.55])
    cb = fig.colorbar(last, cax=cax)
    cb.set_label("Normalised projection change", fontsize=AXIS_LABEL_SIZE)
    cb.ax.tick_params(labelsize=TICK_SIZE - 1, width=0.4, length=2.5)
    cb.outline.set_linewidth(0.4)

    save_fig(fig, "figure_s5_specificity")


if __name__ == "__main__":
    generate()
