"""Supp. Fig. S10 -- supervised-probe baseline.

Five conditions per model: contrastive only, supervised probe, logprob only,
contrastive+logprob, probe+logprob.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
from pypubfigs.palettes import friendly_pal

from config import (
    DOUBLE_COL, MODELS, MODEL_LABELS,
    AXIS_LABEL_SIZE, TICK_SIZE, TITLE_SIZE, LEGEND_SIZE, PAPER_DIR,
)
from style import setup_style
from utils import save_fig, panel_label, load_json, legend_below

setup_style()

REPORT = PAPER_DIR / "figures" / "probe_baseline" / "probe_baseline_report.json"

VIB = friendly_pal("vibrant_seven")
METHODS = [
    ("auc_logprob_only",          "Logprob (1)",                  "#BBBBBB"),
    ("auc_contrastive_only",      "Contrastive vectors (4)",      VIB[0]),
    ("auc_contrastive_plus_logprob", "Contrastive + logprob (5)", VIB[4]),
    ("auc_probe_only",            r"Supervised probe ($\sim$4k)", VIB[1]),
    ("auc_probe_plus_logprob",    r"Probe + logprob",             VIB[3]),
]


def generate():
    report = load_json(REPORT)
    fig, ax = plt.subplots(figsize=(DOUBLE_COL, 3.2))

    x = np.arange(len(MODELS))
    w = 0.16
    for k, (key, label, color) in enumerate(METHODS):
        aucs, errs = [], []
        for m in MODELS:
            mr = report.get(m, {}).get(key, {})
            aucs.append(mr.get("mean", 0))
            errs.append(mr.get("std", 0))
        offset = (k - 2) * w
        ax.bar(x + offset, aucs, w, yerr=errs, capsize=2.0,
               color=color, edgecolor="white", linewidth=0.4,
               error_kw=dict(elinewidth=0.5, ecolor="#333333"),
               label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS])
    ax.set_ylabel("5-fold CV ROC-AUC (error detection)")
    ax.set_title(r"Contrastive vectors vs supervised-probe baseline",
                 fontsize=TITLE_SIZE, pad=4)
    ax.set_ylim(0.7, 1.0)
    legend_below(ax, ncol=3, y=-0.35, fontsize=LEGEND_SIZE - 0.5)

    fig.subplots_adjust(left=0.10, right=0.985, top=0.88, bottom=0.34)
    save_fig(fig, "figure_s10_probe_baseline")


if __name__ == "__main__":
    generate()
