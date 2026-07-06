"""Supp. Fig. S4 -- ensemble correctness prediction.

a  AUC: logprob only vs vector only vs ensemble, with delta annotation
b  logistic-regression coefficients per feature, per model
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pypubfigs.palettes import friendly_pal

from config import (
    DOUBLE_COL, MODEL_LABELS,
    TRACK_STATES, TRACK_SHORT,
    AXIS_LABEL_SIZE, TICK_SIZE, TITLE_SIZE, LEGEND_SIZE, PAPER_DIR,
)
from style import setup_style
from utils import save_fig, panel_label, load_json, legend_below

setup_style()

FIG_DIR = PAPER_DIR / "figures"
PILOT = ["qwen25_1_5b"]

VIB = friendly_pal("vibrant_seven")
C_LOG = "#BBBBBB"
C_VEC = VIB[0]
C_ENS = VIB[4]


def _panel_a(ax):
    x = np.arange(len(PILOT))
    w = 0.27
    log_a, vec_a, ens_a = [], [], []
    for m in PILOT:
        r = load_json(FIG_DIR / "phase9d_ensemble" /
                      f"phase9d_report_{m}.json")["cv_results"]
        log_a.append(r["logprob_only"]["mean_auc"])
        vec_a.append(r["vector_only"]["mean_auc"])
        ens_a.append(r["ensemble"]["mean_auc"])
    ax.bar(x - w, log_a, w, color=C_LOG, edgecolor="white", linewidth=0.4,
           label="Logprob only")
    ax.bar(x,     vec_a, w, color=C_VEC, edgecolor="white", linewidth=0.4,
           label="Vector only")
    ax.bar(x + w, ens_a, w, color=C_ENS, edgecolor="white", linewidth=0.4,
           label="Ensemble")
    # Annotate ensemble - logprob gain
    for i, (lg, en) in enumerate(zip(log_a, ens_a)):
        gain = en - lg
        ax.text(x[i] + w, en + 0.005, f"+{gain:.3f}",
                ha="center", va="bottom",
                fontsize=TICK_SIZE - 1, color="#222222")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in PILOT])
    ax.set_ylabel("5-fold CV ROC-AUC (correctness)")
    ax.set_ylim(0.80, 0.96)
    ax.set_title("Correctness prediction",
                 fontsize=TITLE_SIZE, pad=4)
    legend_below(ax, ncol=3, y=-0.30)


def _panel_b(ax):
    x = np.arange(len(PILOT))
    w = 0.16
    feat_order = ["logprob_conf"] + TRACK_STATES
    feat_label = {"logprob_conf": "Logprob"} | TRACK_SHORT
    feat_color = {"logprob_conf": C_LOG,
                  "certain":       "#2166AC",
                  "uncertain":     "#E69F00",
                  "guessing":      "#D55E00",
                  "confabulating": "#7f1d1d"}
    for k, f in enumerate(feat_order):
        vals = []
        for m in PILOT:
            fi = load_json(FIG_DIR / "phase9d_ensemble" /
                           f"phase9d_report_{m}.json")["feature_importance"]
            vals.append(fi.get(f, 0))
        offset = (k - 2) * w
        ax.bar(x + offset, vals, w, color=feat_color[f],
               edgecolor="white", linewidth=0.4, label=feat_label[f])
    ax.axhline(0, color="#444444", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in PILOT])
    ax.set_ylabel(r"Logistic-regression $\beta$")
    ax.set_title("Ensemble feature importance",
                 fontsize=TITLE_SIZE, pad=4)
    legend_below(ax, ncol=5, y=-0.30, fontsize=LEGEND_SIZE - 1)


def generate():
    fig = plt.figure(figsize=(DOUBLE_COL, 3.1))
    gs = gridspec.GridSpec(
        1, 2, figure=fig, wspace=0.32,
        width_ratios=[1.0, 1.2],
        left=0.08, right=0.985, top=0.88, bottom=0.27,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    _panel_a(ax_a); panel_label(ax_a, "a")
    _panel_b(ax_b); panel_label(ax_b, "b")
    save_fig(fig, "figure_s20_ensemble")


if __name__ == "__main__":
    generate()
