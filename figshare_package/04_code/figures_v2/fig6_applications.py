"""Figure 6 -- applications: confabulation detection + RLHF reshaping.

a  detection ROC-AUC (4 detectors x 5 models)
b  detection best F1
c  RLHF tracking correlations (Llama 3.1 base vs instruct)
d  RLHF calibration (internal vs expressed ECE, base vs instruct)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pypubfigs.palettes import friendly_pal

from config import (
    DOUBLE_COL, MODELS, MODEL_LABELS, TRACK_STATES, TRACK_SHORT,
    AXIS_LABEL_SIZE, TICK_SIZE, TITLE_SIZE, LEGEND_SIZE, PAPER_DIR,
    COLOR_CHANCE,
)
from style import setup_style
from utils import save_fig, panel_label, load_json, chance_line, legend_below

setup_style()

FIG_DIR = PAPER_DIR / "figures"

# Detector palette: progressive ordering from baseline -> ensemble
VIBRANT = friendly_pal("vibrant_seven")
DETECTOR_COLORS = {
    "logprob":         VIBRANT[6],  # grey   baseline
    "vector_confab":   VIBRANT[1],  # orange
    "vector_combined": VIBRANT[0],  # blue
    "ensemble":        VIBRANT[4],  # teal   winner
}
DETECTOR_LABEL = {
    "logprob":         "Logprob",
    "vector_confab":   "Confab. vector",
    "vector_combined": "Combined vectors",
    "ensemble":        "Ensemble",
}

# Base vs Instruct contrast
C_BASE  = "#004488"
C_INSTR = "#BB5566"


def _panel_a(ax):
    report = load_json(FIG_DIR / "confab_detection" /
                       "confab_detection_report.json")
    methods = list(DETECTOR_COLORS)
    x = np.arange(len(MODELS))
    w = 0.20
    for k, method in enumerate(methods):
        aucs = [report.get(m, {}).get(method, {}).get("roc_auc", 0) for m in MODELS]
        ax.bar(x + (k - 1.5) * w, aucs, w,
               color=DETECTOR_COLORS[method],
               edgecolor="white", linewidth=0.35,
               label=DETECTOR_LABEL[method])
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS],
                       rotation=15, ha="right")
    ax.set_ylabel("ROC-AUC")
    ax.set_ylim(0.55, 1.0)
    ax.set_title("Confabulation detection: ROC-AUC",
                 fontsize=TITLE_SIZE, pad=4)
    legend_below(ax, ncol=4, y=-0.32, fontsize=LEGEND_SIZE - 0.5)


def _panel_b(ax):
    report = load_json(FIG_DIR / "confab_detection" /
                       "confab_detection_report.json")
    methods = list(DETECTOR_COLORS)
    x = np.arange(len(MODELS))
    w = 0.20
    for k, method in enumerate(methods):
        vals = [report.get(m, {}).get(method, {}).get("best_f1", 0) for m in MODELS]
        ax.bar(x + (k - 1.5) * w, vals, w,
               color=DETECTOR_COLORS[method],
               edgecolor="white", linewidth=0.35,
               label=DETECTOR_LABEL[method])
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS],
                       rotation=15, ha="right")
    ax.set_ylabel("Best F1")
    ax.set_ylim(0.45, 0.85)
    ax.set_title("Confabulation detection: best F1",
                 fontsize=TITLE_SIZE, pad=4)
    legend_below(ax, ncol=4, y=-0.32, fontsize=LEGEND_SIZE - 0.5)


def _panel_c(ax):
    base = load_json(FIG_DIR / "phase4" / "phase4_report_llama31.json")
    inst = load_json(FIG_DIR / "phase4" / "phase4_report_llama31_it.json")
    x = np.arange(len(TRACK_STATES))
    w = 0.36
    br = [base["experiment_a"]["correlations"][s]["r"] for s in TRACK_STATES]
    ir = [inst["experiment_a"]["correlations"][s]["r"] for s in TRACK_STATES]
    ax.bar(x - w / 2, br, w, color=C_BASE, edgecolor="white", linewidth=0.5,
           label="Base")
    ax.bar(x + w / 2, ir, w, color=C_INSTR, edgecolor="white", linewidth=0.5,
           label="Instruct")
    ax.axhline(0, color="#444444", linewidth=0.4)

    # Annotate the dramatic guessing collapse
    g_i = TRACK_STATES.index("guessing")
    ax.annotate("collapse",
                xy=(g_i + w / 2, ir[g_i]),
                xytext=(g_i + 0.45, ir[g_i] - 0.04),
                fontsize=TICK_SIZE - 1, color="#222222",
                ha="left", va="top",
                arrowprops=dict(arrowstyle="->", color="#222222",
                                lw=0.5, shrinkA=0, shrinkB=2))

    ax.set_xticks(x)
    ax.set_xticklabels([TRACK_SHORT[s] for s in TRACK_STATES])
    ax.set_ylabel(r"Pearson $r$ with accuracy")
    ax.set_title("RLHF: tracking correlations\n(Llama 3.1 base vs instruct)",
                 fontsize=TITLE_SIZE, pad=4)
    legend_below(ax, ncol=2, y=-0.30)


def _panel_d(ax):
    base = load_json(FIG_DIR / "phase4" / "phase4_report_llama31.json")
    inst = load_json(FIG_DIR / "phase4" / "phase4_report_llama31_it.json")
    bc = base["experiment_b"]["calibration"]
    ic = inst["experiment_b"]["calibration"]
    bv = [bc["internal"]["ece"], bc["expressed"]["ece"]]
    iv = [ic["internal"]["ece"], ic["expressed"]["ece"]]

    x = np.arange(2)
    w = 0.36
    ax.bar(x - w / 2, bv, w, color=C_BASE, edgecolor="white", linewidth=0.5,
           label="Base")
    ax.bar(x + w / 2, iv, w, color=C_INSTR, edgecolor="white", linewidth=0.5,
           label="Instruct")
    for xv, v in zip(np.concatenate([x - w / 2, x + w / 2]), bv + iv):
        ax.text(xv, v + 0.012, f"{v:.2f}", ha="center", va="bottom",
                fontsize=TICK_SIZE - 0.5, color="#222222")

    ax.set_xticks(x)
    ax.set_xticklabels(["Internal ECE", "Expressed ECE"])
    ax.set_ylabel("Expected calibration error")
    ax.set_title("RLHF: calibration\n(Llama 3.1 base vs instruct)",
                 fontsize=TITLE_SIZE, pad=4)
    ax.set_ylim(0, max(bv + iv) * 1.25)
    legend_below(ax, ncol=2, y=-0.30)


def generate():
    fig = plt.figure(figsize=(DOUBLE_COL, 6.2))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        hspace=0.90, wspace=0.32,
        left=0.075, right=0.985, top=0.94, bottom=0.10,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    _panel_a(ax_a); panel_label(ax_a, "a")
    _panel_b(ax_b); panel_label(ax_b, "b")
    _panel_c(ax_c); panel_label(ax_c, "c")
    _panel_d(ax_d); panel_label(ax_d, "d")

    save_fig(fig, "figure6_applications")


if __name__ == "__main__":
    generate()
