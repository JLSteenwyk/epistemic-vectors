"""Figure 2 -- distinct epistemic states form 3D clusters across architectures.

GIF-aesthetic 3D scatter:
  - white background, no panes, no grid, no axis ticks/labels
  - SPARKIT-derived 9-state palette
  - filled markers, light depth alpha
  - one panel per model, single shared legend on the right

Layout: 5 model panels in a 2x3 grid; legend in the empty 6th cell.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  -- needed for 3d projection

from config import (
    DISTINCT_DIR, DOUBLE_COL, STATE_COLOR, STATE_SHORT,
    MODELS, MODEL_LABELS, MODEL_LAYERS, AXIS_LABEL_SIZE, TICK_SIZE, LEGEND_SIZE,
    TITLE_SIZE,
)
from style import setup_style
from utils import save_fig, panel_label, load_json

setup_style()


STATE_ORDER = [
    "uncertain", "guessing", "confabulating",
    "established_consensus",
    "deriving", "analogizing", "estimating",
    "hedging", "speculating",
]

# Per-model best camera view (azim, elev) -- picked to mirror the hero frame
# from the GIFs, where the clusters open out toward the camera and don't
# stack along the line of sight.
CAMERA = {
    "gemma2":  (-58, 18),
    "llama31": ( 38, 22),
    "olmo3":   ( 46, 20),
    "qwen25":  (-30, 18),
    "qwen25_1_5b": (-30, 18),
    "mistral": ( 22, 24),
}


def _strip_3d(ax):
    """Remove all matplotlib 3D chrome -- this is the GIF look."""
    ax.set_facecolor("white")
    ax.grid(False)
    # Hide the three panes by making them fully transparent.
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor("white")
        pane.set_edgecolor("white")
        pane.set_alpha(0)
    # Hide axis lines, ticks, labels.
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.line.set_color((1, 1, 1, 0))
        axis.set_ticks([])
        axis.set_ticklabels([])
        axis.label.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])


def _plot_model(ax, model):
    npz_path = DISTINCT_DIR / f"distinct_clusters_{model}.npz"
    if not npz_path.exists():
        ax.text(0.5, 0.5, f"missing {model}", transform=ax.transAxes)
        return
    d = np.load(npz_path, allow_pickle=True)
    coords = d["coords"]
    labels = d["labels"].astype(str)

    azim, elev = CAMERA[model]
    ax.view_init(elev=elev, azim=azim)
    _strip_3d(ax)

    # Render one state at a time so legend order is deterministic, and so that
    # the visually dominant categories sit at consistent z-order.
    for s in STATE_ORDER:
        mask = labels == s
        if not mask.any():
            continue
        ax.scatter(
            coords[mask, 0], coords[mask, 1], coords[mask, 2],
            s=8, c=STATE_COLOR[s], alpha=0.78,
            depthshade=False, edgecolors="none",
        )

    # Tighten the view slightly so the cluster cloud fills the panel.
    ax.set_box_aspect((1, 1, 1))


def _model_title(ax, model, sil):
    """Compact model-name + silhouette title floated above the panel."""
    ax.text2D(
        0.5, 0.99,
        f"{MODEL_LABELS[model]}",
        transform=ax.transAxes,
        ha="center", va="top",
        fontsize=TITLE_SIZE, fontweight="bold",
    )
    ax.text2D(
        0.5, 0.92,
        f"layer {MODEL_LAYERS[model]}  ·  silhouette = {sil:+.2f}",
        transform=ax.transAxes,
        ha="center", va="top",
        fontsize=TICK_SIZE, color="#555555",
    )


def _legend_panel(ax):
    """Frameless legend in its own subplot cell."""
    ax.axis("off")
    handles = []
    labels = []
    for s in STATE_ORDER:
        handles.append(
            plt.Line2D([0], [0], marker="o", linestyle="",
                       markerfacecolor=STATE_COLOR[s], markeredgecolor="none",
                       markersize=6)
        )
        labels.append(STATE_SHORT[s])
    ax.legend(
        handles, labels,
        loc="center left",
        frameon=False,
        fontsize=LEGEND_SIZE,
        handletextpad=0.4,
        labelspacing=0.85,
        title="Epistemic state\n(reliably distinct)",
        title_fontsize=AXIS_LABEL_SIZE,
        bbox_to_anchor=(-0.02, 0.50),
    )


def generate():
    # Load silhouette scores
    summary = load_json(DISTINCT_DIR / "distinct_clusters_summary.json")

    fig = plt.figure(figsize=(DOUBLE_COL, 4.4))
    gs = gridspec.GridSpec(
        2, 3, figure=fig,
        wspace=0.02, hspace=0.18,
        left=0.005, right=0.995, top=0.96, bottom=0.02,
    )

    panel_letters = ["a", "b", "c", "d", "e"]
    for i, m in enumerate(MODELS):
        r, c = divmod(i, 3)
        ax = fig.add_subplot(gs[r, c], projection="3d")
        _plot_model(ax, m)
        _model_title(ax, m, summary[m]["silhouette_tsne3d"])
        # Panel label slightly inside top-left of the cell, in 2D coords
        ax.text2D(
            0.04, 0.99, panel_letters[i],
            transform=ax.transAxes,
            fontsize=10, fontweight="bold",
            va="top", ha="left",
        )

    ax_leg = fig.add_subplot(gs[1, 2])
    _legend_panel(ax_leg)

    save_fig(fig, "figure5_clusters")


if __name__ == "__main__":
    generate()
