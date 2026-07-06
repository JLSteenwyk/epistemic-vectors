"""Supp. Fig. S5 -- cross-model vector transfer.

a  3x3 transfer matrix for 4096-d models (mean |r|)
b  retention bars (cross-model |r| / within-model |r|)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from config import (
    DOUBLE_COL, MODEL_LABELS, MODEL_COLOR,
    AXIS_LABEL_SIZE, TICK_SIZE, TITLE_SIZE, LEGEND_SIZE, PAPER_DIR,
    COLOR_CHANCE,
)
from style import setup_style
from utils import save_fig, panel_label, load_json

setup_style()

REPORT = (PAPER_DIR / "figures" / "cross_model_transfer"
          / "cross_model_transfer_report.json")


def _panel_a(ax, fig, report):
    dim_4096 = ["qwen25_1_5b"]
    n = len(dim_4096)
    matrix = np.zeros((n, n))
    transfer = report["transfer_results"]
    for i, src in enumerate(dim_4096):
        for j, tgt in enumerate(dim_4096):
            key = f"{src}_to_{tgt}"
            if key in transfer:
                matrix[i, j] = transfer[key]["mean_abs_r"]

    im = ax.imshow(matrix, cmap="YlOrRd", vmin=0, vmax=0.5, aspect="auto")
    for i in range(n):
        for j in range(n):
            c = "white" if matrix[i, j] > 0.32 else "#222222"
            fw = "bold" if i == j else "normal"
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color=c, fontweight=fw)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([MODEL_LABELS[m] for m in dim_4096])
    ax.set_yticklabels([MODEL_LABELS[m] for m in dim_4096])
    ax.set_xlabel("Target model")
    ax.set_ylabel("Source model")
    ax.tick_params(length=0)
    ax.set_title("1,536-dim model: mean $|r|$",
                 fontsize=TITLE_SIZE, pad=4)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.4)
    cb = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.08, aspect=12)
    cb.set_label(r"Mean $|r|$", fontsize=AXIS_LABEL_SIZE, labelpad=4)
    cb.ax.tick_params(labelsize=TICK_SIZE - 1, width=0.4, length=2.5)
    cb.outline.set_linewidth(0.4)


def _panel_b(ax, report):
    retention = report.get("retention", {})
    pairs = sorted(retention.keys())
    vals = [retention[p]["mean_retention"] for p in pairs]
    colors_r = [MODEL_COLOR[p[:p.index("_to_")]] for p in pairs]
    y = np.arange(len(pairs))
    ax.barh(y, vals, color=colors_r, edgecolor="white", linewidth=0.5)
    ax.axvline(1.0, color=COLOR_CHANCE, linewidth=0.6, linestyle="--", zorder=0)
    ax.text(1.02, len(pairs) - 0.3, "100%",
            fontsize=TICK_SIZE - 1, color=COLOR_CHANCE,
            ha="left", va="top")
    for i, v in enumerate(vals):
        ax.text(v + 0.02, i, f"{v:.0%}", va="center",
                fontsize=TICK_SIZE - 0.5, color="#222222")
    pair_labels = []
    for p in pairs:
        idx = p.index("_to_")
        src, tgt = p[:idx], p[idx + 4:]
        pair_labels.append(f"{MODEL_LABELS[src]} → {MODEL_LABELS[tgt]}")
    ax.set_yticks(y)
    ax.set_yticklabels(pair_labels, fontsize=TICK_SIZE - 0.5)
    ax.set_xlabel("Transfer retention")
    ax.set_title("Cross-model retention",
                 fontsize=TITLE_SIZE, pad=4)


def generate():
    report = load_json(REPORT)
    fig = plt.figure(figsize=(DOUBLE_COL, 3.0))
    gs = gridspec.GridSpec(
        1, 2, figure=fig, wspace=0.55,
        width_ratios=[1.0, 1.3],
        left=0.08, right=0.985, top=0.86, bottom=0.18,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    _panel_a(ax_a, fig, report); panel_label(ax_a, "a")
    _panel_b(ax_b, report);       panel_label(ax_b, "b", x=-0.35)
    save_fig(fig, "figure_s19_transfer")


if __name__ == "__main__":
    generate()
