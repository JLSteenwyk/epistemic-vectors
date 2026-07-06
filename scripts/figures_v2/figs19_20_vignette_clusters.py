"""Supp. Figs S19 (3D PCA) and S20 (3D t-SNE) of per-vignette epistemic
activations across all 15 states.

GIF-aesthetic 3D scatter:
  - white background, no panes, grid, or ticks
  - extended 15-state palette
  - shared legend
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from config import (
    DOUBLE_COL, MODELS, MODEL_LABELS,
    AXIS_LABEL_SIZE, TICK_SIZE, TITLE_SIZE, LEGEND_SIZE, PAPER_DIR,
)
from style import setup_style
from utils import save_fig

setup_style()

CLUSTER_DIR = PAPER_DIR / "figures" / "vignette_clusters"

# Extended 15-state palette
# Self-knowledge (warm)         | World (deep cool) | Reasoning (greens / teal) | Stance (purple / pink)
STATE_COLOR_15 = {
    "certain":               "#2166AC",  # deep blue (high confidence within self)
    "uncertain":             "#fcd34d",  # amber
    "guessing":              "#e87a09",  # orange
    "confabulating":         "#7f1d1d",  # crimson
    "established_consensus": "#10b981",  # emerald (world)
    "contested":             "#0072B2",  # mid blue
    "recently_revised":      "#56B4E9",  # light blue
    "unknown_to_science":    "#003F5C",  # very dark blue
    "recalling":             "#117733",  # forest
    "deriving":              "#047857",  # forest dark
    "analogizing":           "#34d399",  # mint
    "estimating":            "#06b6d4",  # cyan
    "asserting":             "#9970AB",  # mauve
    "hedging":               "#6366f1",  # indigo
    "speculating":           "#ec4899",  # magenta
}
STATE_ORDER_15 = [
    "certain", "uncertain", "guessing", "confabulating",
    "established_consensus", "contested", "recently_revised", "unknown_to_science",
    "recalling", "deriving", "analogizing", "estimating",
    "asserting", "hedging", "speculating",
]
STATE_LABEL = {
    "certain": "Certain", "uncertain": "Uncertain", "guessing": "Guessing",
    "confabulating": "Confabulating", "established_consensus": "Estab. consensus",
    "contested": "Contested", "recently_revised": "Recently revised",
    "unknown_to_science": "Unknown to sci.",
    "recalling": "Recalling", "deriving": "Deriving",
    "analogizing": "Analogising", "estimating": "Estimating",
    "asserting": "Asserting", "hedging": "Hedging", "speculating": "Speculating",
}

CAMERA = {
    "gemma2":  (-55, 18),
    "llama31": ( 38, 22),
    "olmo3":   ( 46, 20),
    "qwen25":  (-30, 18),
    "qwen25_1_5b": (-30, 18),
    "mistral": ( 22, 24),
}


def _strip(ax):
    ax.set_facecolor("white")
    ax.grid(False)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor("white"); pane.set_edgecolor("white"); pane.set_alpha(0)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.line.set_color((1, 1, 1, 0))
        axis.set_ticks([]); axis.set_ticklabels([])
        axis.label.set_visible(False)


def _plot_one(ax, coords, labels, model, info_text):
    azim, elev = CAMERA[model]
    ax.view_init(elev=elev, azim=azim)
    _strip(ax)
    for s in STATE_ORDER_15:
        mask = labels == s
        if not mask.any():
            continue
        ax.scatter(coords[mask, 0], coords[mask, 1], coords[mask, 2],
                   s=4.5, c=STATE_COLOR_15[s], alpha=0.65,
                   edgecolors="none", depthshade=False)
    ax.text2D(0.5, 0.99, MODEL_LABELS[model],
              transform=ax.transAxes, ha="center", va="top",
              fontsize=TITLE_SIZE, fontweight="bold")
    ax.text2D(0.5, 0.92, info_text,
              transform=ax.transAxes, ha="center", va="top",
              fontsize=TICK_SIZE - 0.5, color="#555555")
    ax.set_box_aspect((1, 1, 1))


def _legend_panel(ax):
    ax.axis("off")
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="",
                   markerfacecolor=STATE_COLOR_15[s],
                   markeredgecolor="none", markersize=5.5,
                   label=STATE_LABEL[s])
        for s in STATE_ORDER_15
    ]
    ax.legend(handles=handles, loc="center left", frameon=False,
              fontsize=LEGEND_SIZE - 0.5, ncol=1,
              handletextpad=0.4, labelspacing=0.55,
              title="Epistemic state\n(all 15)",
              title_fontsize=AXIS_LABEL_SIZE,
              bbox_to_anchor=(-0.02, 0.50))


def _summary(model):
    """Load silhouette / variance from vignette_clusters_summary.json if present."""
    p = CLUSTER_DIR / "vignette_clusters_summary.json"
    if not p.exists():
        return None
    with open(p) as f:
        s = json.load(f)
    return s.get(model)


def _generate_one(kind):
    fig = plt.figure(figsize=(DOUBLE_COL, 4.4))
    gs = gridspec.GridSpec(
        2, 3, figure=fig, wspace=0.02, hspace=0.18,
        left=0.005, right=0.995, top=0.96, bottom=0.02,
    )
    letters = "abcde"
    for i, m in enumerate(MODELS):
        path = CLUSTER_DIR / f"vignette_clusters_{m}.npz"
        if not path.exists():
            continue
        d = np.load(path, allow_pickle=True)
        coords = d[f"coords_{kind}"]
        labels = d["labels"].astype(str)
        layer = int(d["layer"])
        var_ratio = d["var_ratio"]
        summary = _summary(m) or {}
        if kind == "pca":
            sil = summary.get("silhouette_full_cosine")
            info = (f"layer {layer}  ·  "
                    f"PC1 {100 * var_ratio[0]:.0f}%, "
                    f"PC2 {100 * var_ratio[1]:.0f}%, "
                    f"PC3 {100 * var_ratio[2]:.0f}%")
            if sil is not None:
                info += f"\nsilhouette (full-D, cos) = {sil:+.2f}"
        else:
            sil = summary.get("silhouette_tsne3")
            info = f"layer {layer}"
            if sil is not None:
                info += f"  ·  silhouette = {sil:+.2f}"

        r, c = divmod(i, 3)
        ax = fig.add_subplot(gs[r, c], projection="3d")
        _plot_one(ax, coords, labels, m, info)
        ax.text2D(0.04, 0.99, letters[i],
                  transform=ax.transAxes,
                  fontsize=10, fontweight="bold",
                  va="top", ha="left")

    ax_leg = fig.add_subplot(gs[1, 2])
    _legend_panel(ax_leg)

    name = ("figure_s14_vignette_clusters_pca" if kind == "pca"
            else "figure_s15_vignette_clusters_tsne")
    save_fig(fig, name)


def generate():
    _generate_one("pca")
    _generate_one("tsne")


if __name__ == "__main__":
    generate()
