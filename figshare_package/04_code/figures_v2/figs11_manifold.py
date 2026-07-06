"""Supp. Fig. S11 -- geometric manifold structure of the 15 state vectors.

a  cumulative variance vs # PCs (per model)
b  3D PCA scatter (Gemma 2), states colored by category
c  analogy cos(A-B, C-D) heatmap across 5 models
d  per-model summary bars (mean analogy cosine + reconstruction cosine)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.patches import Patch

from config import (
    DOUBLE_COL, MODELS, MODEL_LABELS, MODEL_COLOR,
    CAT_SELF, CAT_WORLD, CAT_REASON, CAT_STANCE,
    AXIS_LABEL_SIZE, TICK_SIZE, TITLE_SIZE, LEGEND_SIZE, PAPER_DIR,
    COLOR_CHANCE,
)
from style import setup_style
from utils import save_fig, panel_label, load_json, legend_below

setup_style()

REPORT = (PAPER_DIR / "figures" / "geometric_manifold"
          / "geometric_manifold_report.json")

CAT_OF = {
    "certain": "self", "uncertain": "self", "guessing": "self", "confabulating": "self",
    "established_consensus": "world", "contested": "world",
    "recently_revised": "world", "unknown_to_science": "world",
    "recalling": "reason", "deriving": "reason",
    "analogizing": "reason", "estimating": "reason",
    "asserting": "stance", "hedging": "stance", "speculating": "stance",
}
CAT_COLOR = {"self": CAT_SELF, "world": CAT_WORLD,
             "reason": CAT_REASON, "stance": CAT_STANCE}
CAT_LABEL = {"self": "Self-knowledge", "world": "World-knowledge",
             "reason": "Reasoning mode", "stance": "Epistemic stance"}

SHORT = {
    "analogizing": "Analog.", "asserting": "Assert.", "certain": "Certain",
    "confabulating": "Confab.", "contested": "Contest.", "deriving": "Deriv.",
    "established_consensus": "Est.\ncons.", "estimating": "Estim.",
    "guessing": "Guess.", "hedging": "Hedg.", "recalling": "Recall.",
    "recently_revised": "Rev.", "speculating": "Specul.",
    "uncertain": "Uncert.", "unknown_to_science": "Unk.",
}


def _panel_a(ax, report):
    for m in MODELS:
        cum = report[m]["cumulative_variance"]
        K = min(10, len(cum))
        ax.plot(range(1, K + 1), [c * 100 for c in cum[:K]], "o-",
                color=MODEL_COLOR[m], linewidth=1.0, markersize=3.0,
                label=MODEL_LABELS[m])
    ax.axhline(80, color=COLOR_CHANCE, linewidth=0.5, linestyle="--")
    ax.text(9.5, 81, "80%", fontsize=TICK_SIZE - 1, color=COLOR_CHANCE,
            ha="right", va="bottom")
    ax.set_xlabel("Number of principal components")
    ax.set_ylabel("Cumulative variance (%)")
    ax.set_xticks([1, 3, 5, 7, 9])
    ax.set_ylim(0, 100)
    ax.set_title("Low intrinsic dimensionality",
                 fontsize=TITLE_SIZE, pad=4)
    legend_below(ax, ncol=5, y=-0.32, fontsize=LEGEND_SIZE - 0.5)


def _panel_b(ax, report):
    """3D PCA of 15 state vectors, coloured by category.

    Per overlap rule 14e: 3D scatter can't be cleanly labelled. We label
    only the four cardinal points that anchor the narrative (certain,
    confabulating, established_consensus, hedging); the rest are
    identified by category colour through the legend.
    """
    g = report["qwen25_1_5b"]
    coords = np.array(g["coords_3d"])
    states = g["states_present"]
    ax.set_facecolor("white")
    ax.grid(False)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor("white"); pane.set_edgecolor("white"); pane.set_alpha(0)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.line.set_color((1, 1, 1, 0))
        axis.set_ticks([]); axis.set_ticklabels([])
        axis.label.set_visible(False)

    CARDINAL = {"certain", "confabulating", "established_consensus", "hedging"}
    for i, s in enumerate(states):
        col = CAT_COLOR[CAT_OF[s]]
        ax.scatter(coords[i, 0], coords[i, 1], coords[i, 2],
                   c=col, s=30, edgecolors="white", linewidths=0.4,
                   depthshade=False)
        if s in CARDINAL:
            ax.text(coords[i, 0], coords[i, 1], coords[i, 2] + 0.012,
                    SHORT[s].replace("\n", " "),
                    fontsize=TICK_SIZE - 1.5, ha="center",
                    color=col, fontweight="semibold")
    ax.view_init(elev=22, azim=-58)
    ax.set_title("Gemma 2 (PC1-PC3)", fontsize=TITLE_SIZE, pad=0)


def _panel_c(ax, fig, report):
    analogies = report["qwen25_1_5b"]["analogies"]
    n_a = len(analogies)
    H = np.zeros((len(MODELS), n_a))
    P = np.ones((len(MODELS), n_a))
    for i, m in enumerate(MODELS):
        for j, a_ref in enumerate(analogies):
            a_match = next(
                a for a in report[m]["analogies"]
                if a["A"] == a_ref["A"] and a["B"] == a_ref["B"]
                and a["C"] == a_ref["C"] and a["D"] == a_ref["D"]
            )
            H[i, j] = a_match["cos"]
            P[i, j] = a_match["p"]
    im = ax.imshow(H, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            txt = f"{H[i, j]:.2f}"
            if P[i, j] < 0.05:
                txt += "*"
            c = "white" if abs(H[i, j]) > 0.5 else "#222222"
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=TICK_SIZE - 2, color=c)
    labs = [f"{SHORT.get(a['A'], a['A'])} − {SHORT.get(a['B'], a['B'])}\n"
            f":: {SHORT.get(a['C'], a['C'])} − {SHORT.get(a['D'], a['D'])}"
            for a in analogies]
    ax.set_xticks(range(n_a))
    ax.set_xticklabels(labs, rotation=45, ha="right",
                       fontsize=TICK_SIZE - 2.5)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels([MODEL_LABELS[m] for m in MODELS],
                       fontsize=TICK_SIZE - 1)
    ax.tick_params(length=0)
    ax.set_title(r"Compositional analogies $\cos(A-B,\ C-D)$"
                 + "   * $p<0.05$",
                 fontsize=TITLE_SIZE, pad=4)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("cosine", fontsize=AXIS_LABEL_SIZE - 1)
    cb.ax.tick_params(labelsize=TICK_SIZE - 1, width=0.4, length=2.5)
    cb.outline.set_linewidth(0.4)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.4)


def _panel_d(ax, report):
    x = np.arange(len(MODELS))
    w = 0.36
    mean_a = [np.mean([a["cos"] for a in report[m]["analogies"]])
              for m in MODELS]
    mean_r = [report[m].get("mean_reconstruction_cos") or 0 for m in MODELS]
    ax.bar(x - w / 2, mean_a, w, color="#2166AC",
           edgecolor="white", linewidth=0.4, label="Mean analogy cosine")
    ax.bar(x + w / 2, mean_r, w, color="#B2182B",
           edgecolor="white", linewidth=0.4, label="Reconstruction cosine")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS],
                       rotation=15, ha="right")
    ax.set_ylabel("Cosine")
    ax.set_ylim(0, 1.0)
    ax.set_title("Manifold summary",
                 fontsize=TITLE_SIZE, pad=4)
    legend_below(ax, ncol=2, y=-0.32, fontsize=LEGEND_SIZE - 0.5)


def generate():
    report = load_json(REPORT)
    fig = plt.figure(figsize=(DOUBLE_COL, 5.4))
    gs = gridspec.GridSpec(
        2, 2, figure=fig, hspace=0.85, wspace=0.40,
        width_ratios=[1.0, 1.2],
        left=0.075, right=0.985, top=0.95, bottom=0.16,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1], projection="3d")
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    _panel_a(ax_a, report); panel_label(ax_a, "a")
    _panel_b(ax_b, report); ax_b.text2D(-0.04, 1.05, "b",
                                        transform=ax_b.transAxes,
                                        fontsize=10, fontweight="bold")

    # Category legend for panel b — placed below panel b
    handles = [Patch(facecolor=CAT_COLOR[c], edgecolor="white",
                     label=CAT_LABEL[c])
               for c in ("self", "world", "reason", "stance")]
    ax_b.legend(handles=handles, loc="lower center",
                bbox_to_anchor=(0.5, -0.13),
                fontsize=LEGEND_SIZE - 0.5, ncol=2, frameon=False,
                handlelength=0.9, handletextpad=0.3, columnspacing=0.6)

    _panel_c(ax_c, fig, report); panel_label(ax_c, "c")
    _panel_d(ax_d, report);       panel_label(ax_d, "d")
    save_fig(fig, "figure_s11_geometric_manifold")


if __name__ == "__main__":
    generate()
