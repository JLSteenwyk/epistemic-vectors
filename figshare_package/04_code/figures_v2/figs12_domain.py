"""Supp. Fig. S12 -- domain generalisation of epistemic tracking.

One panel per tracking state (2x2): rows = models, cols = science subjects.
Cell = sign-aligned point-biserial correlation with correctness.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from config import (
    DOUBLE_COL, MODELS, MODEL_LABELS,
    AXIS_LABEL_SIZE, TICK_SIZE, TITLE_SIZE, LEGEND_SIZE, PAPER_DIR,
)
from style import setup_style
from utils import save_fig, panel_label, load_json

setup_style()

REPORT = (PAPER_DIR / "figures" / "domain_tracking"
          / "domain_tracking_report.json")

STATES = ["certain", "uncertain", "guessing", "confabulating"]
STATE_LABEL = {"certain": "Certain", "uncertain": "Uncertain",
               "guessing": "Guessing", "confabulating": "Confabulating"}
EXPECTED_SIGN = {"certain": +1, "uncertain": -1,
                 "guessing": -1, "confabulating": -1}
SUBJECTS = ["biology", "chemistry", "health", "math", "physics", "engineering"]
SUBJ_LABEL = ["Biology", "Chemistry", "Health", "Math", "Physics", "Eng."]


def _panel(ax, report, state):
    sign = EXPECTED_SIGN[state]
    H = np.full((len(MODELS), len(SUBJECTS) + 1), np.nan)
    for i, m in enumerate(MODELS):
        sr = report[m][state]
        for j, sub in enumerate(SUBJECTS):
            r = sr.get(sub, {}).get("r", np.nan)
            if not np.isnan(r):
                H[i, j] = sign * r
        ov = sr.get("overall", {}).get("r", np.nan)
        if not np.isnan(ov):
            H[i, -1] = sign * ov
    vmax = 0.5
    im = ax.imshow(H, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            if np.isnan(H[i, j]): continue
            col = "white" if abs(H[i, j]) > 0.30 else "#222222"
            ax.text(j, i, f"{H[i, j]:+.2f}", ha="center", va="center",
                    fontsize=TICK_SIZE - 1.5, color=col)
    ax.axvline(len(SUBJECTS) - 0.5, color="#222222", linewidth=0.7)
    ax.set_xticks(range(len(SUBJECTS) + 1))
    ax.set_xticklabels(SUBJ_LABEL + ["All"],
                       rotation=40, ha="right", fontsize=TICK_SIZE - 1)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels([MODEL_LABELS[m] for m in MODELS],
                       fontsize=TICK_SIZE)
    ax.tick_params(length=0)
    ax.set_title(STATE_LABEL[state], fontsize=TITLE_SIZE, pad=4)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.4)
    return im


def generate():
    report = load_json(REPORT)
    fig = plt.figure(figsize=(DOUBLE_COL, 4.6))
    gs = gridspec.GridSpec(
        2, 2, figure=fig, hspace=0.65, wspace=0.30,
        left=0.10, right=0.88, top=0.93, bottom=0.10,
    )
    last = None
    for k, state in enumerate(STATES):
        ax = fig.add_subplot(gs[k // 2, k % 2])
        last = _panel(ax, report, state)
        panel_label(ax, "abcd"[k], x=-0.16)
    # Shared colorbar
    cax = fig.add_axes([0.90, 0.18, 0.018, 0.68])
    cb = fig.colorbar(last, cax=cax)
    cb.set_label("Sign-aligned $r$\n(positive = tracks as expected)",
                 fontsize=AXIS_LABEL_SIZE - 1)
    cb.ax.tick_params(labelsize=TICK_SIZE - 1, width=0.4, length=2.5)
    cb.outline.set_linewidth(0.4)
    save_fig(fig, "figure_s12_domain_tracking")


if __name__ == "__main__":
    generate()
