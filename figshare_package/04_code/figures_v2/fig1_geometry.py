"""Figure 1 -- epistemic state geometry.

Panels:
  a  schematic of the contrastive vector extraction pipeline
  b  Gemma 2 state-similarity heatmap (15x15 cosine, diverging palette)
  c  Per-model PC1-PC2 projection of the 15 state vectors, color = category
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from sklearn.decomposition import PCA

from config import (
    DOUBLE_COL, MODELS, MODEL_LABELS,
    CAT_SELF, CAT_WORLD, CAT_REASON, CAT_STANCE,
    AXIS_LABEL_SIZE, TICK_SIZE, TITLE_SIZE, LEGEND_SIZE, PAPER_DIR,
)
from style import setup_style
from utils import save_fig, panel_label, load_json

setup_style()

REPORT = (PAPER_DIR / "figures" / "phase9a_separability"
          / "phase9a_separability_report.json")

CAT_OF = {
    # self-knowledge
    "certain": "self", "uncertain": "self", "guessing": "self", "confabulating": "self",
    # world-knowledge
    "established_consensus": "world", "contested": "world",
    "recently_revised": "world", "unknown_to_science": "world",
    # reasoning mode
    "recalling": "reason", "deriving": "reason",
    "analogizing": "reason", "estimating": "reason",
    # epistemic stance
    "asserting": "stance", "hedging": "stance", "speculating": "stance",
}
CAT_COLOR = {"self": CAT_SELF, "world": CAT_WORLD, "reason": CAT_REASON, "stance": CAT_STANCE}
CAT_LABEL = {"self": "Self-knowledge", "world": "World-knowledge",
             "reason": "Reasoning mode", "stance": "Epistemic stance"}

SHORT = {
    "analogizing": "Analog.", "asserting": "Assert.", "certain": "Certain",
    "confabulating": "Confab.", "contested": "Contest.", "deriving": "Deriv.",
    "established_consensus": "Est. cons.", "estimating": "Estim.",
    "guessing": "Guess.", "hedging": "Hedg.", "recalling": "Recall.",
    "recently_revised": "Rev.", "speculating": "Specul.",
    "uncertain": "Uncert.", "unknown_to_science": "Unknown",
}


# ---------------- Panel a: schematic ----------------

def _draw_schematic(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.2)
    ax.axis("off")

    lw = 0.6
    arrow_kw = dict(arrowstyle="->,head_length=4,head_width=2.5",
                    color="#888888", linewidth=0.7)

    def box(x, y, w, h, text, face, edge, fs=6.5, fw="normal"):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.10",
            facecolor=face, edgecolor=edge, linewidth=lw,
        ))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight=fw, color="#222222")

    # Top row: vignettes -> model -> direction
    box(0.05, 1.25, 1.95, 0.85,
        "Present prompt\n\"I'm certain that...\"\n\nNeutral prompt\n\"Explain...\"",
        face="#FFF7E1", edge="#E69F00", fs=5.7)
    ax.text(1.025, 1.10, r"100 pairs/state $\times$ 10 domains",
            ha="center", va="top", fontsize=5.3, color="#666666")

    box(2.45, 1.40, 1.45, 0.65,
        "LLM\nresidual stream\n(every layer)",
        face="#E8F0FE", edge="#4477AA", fs=6.0)

    box(4.30, 1.40, 1.80, 0.65,
        r"$d = \bar{h}_{\mathrm{present}} - \bar{h}_{\mathrm{neutral}}$"
        + "\nUnit direction\nper state, per layer",
        face="#FDEAEA", edge="#BB5566", fs=6.0)

    box(6.55, 1.40, 1.85, 0.65,
        "Geometry analysis\nsimilarity / PCA\nconfidence axis\nself vs. world",
        face="#EFE8F8", edge="#AA3377", fs=6.0)

    # Bottom row: downstream tests
    base_y = 0.20
    cells = [
        (0.10, "Behavioural\ntracking"),
        (1.95, "Causal steering\n+ patching"),
        (3.85, "Domain\ngeneralisation"),
        (5.75, "Cross-model\ntransfer"),
        (7.65, "Confabulation\ndetection"),
    ]
    for x, t in cells:
        box(x, base_y, 1.65, 0.65, t, face="#F6F6F6", edge="#999999", fs=6.0)

    # Arrows: top row chain
    ax.add_patch(FancyArrowPatch((2.05, 1.72), (2.45, 1.72), **arrow_kw))
    ax.add_patch(FancyArrowPatch((3.90, 1.72), (4.30, 1.72), **arrow_kw))
    ax.add_patch(FancyArrowPatch((6.10, 1.72), (6.55, 1.72), **arrow_kw))

    # Arrows: geometry -> each downstream cell
    src_x, src_y = 7.475, 1.40
    for x, _ in cells:
        ax.add_patch(FancyArrowPatch(
            (src_x, src_y), (x + 0.82, 0.85),
            arrowstyle="-",
            color="#BBBBBB", linewidth=0.45,
        ))


# ---------------- Panel b: similarity heatmap ----------------

def _panel_b(ax, fig, report):
    data = report["qwen25_1_5b"]
    snames = data["state_names"]
    sim = np.array(data["sim_matrix"])
    n = len(snames)
    vmax = max(abs(sim.min()), abs(sim.max()), 0.01)

    # Re-order by category, then alphabetically within category
    order = []
    for cat in ("self", "world", "reason", "stance"):
        cat_states = sorted([s for s in snames if CAT_OF[s] == cat])
        order.extend(snames.index(s) for s in cat_states)
    sim_o = sim[np.ix_(order, order)]
    names_o = [snames[i] for i in order]

    im = ax.imshow(sim_o, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([SHORT[s] for s in names_o], rotation=55,
                       ha="right", fontsize=TICK_SIZE - 1)
    ax.set_yticklabels([SHORT[s] for s in names_o], fontsize=TICK_SIZE - 1)
    ax.tick_params(length=0)

    # Category separator lines
    pos = 0
    for cat in ("self", "world", "reason", "stance"):
        pos += sum(1 for s in snames if CAT_OF[s] == cat)
        if pos < n:
            ax.axvline(pos - 0.5, color="white", linewidth=1.0)
            ax.axhline(pos - 0.5, color="white", linewidth=1.0)

    # Tick label colors carry the category
    for tick, name in zip(ax.get_xticklabels() + ax.get_yticklabels(),
                          names_o + names_o):
        tick.set_color(CAT_COLOR[CAT_OF[name]])
        tick.set_fontweight("semibold")

    # Re-show the spines (heatmap looks better framed)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.4)

    ax.set_title("Gemma 2  ·  state-similarity", fontsize=TITLE_SIZE, pad=4)

    # Colorbar
    cb = fig.colorbar(im, ax=ax, shrink=0.62, pad=0.02, aspect=14)
    cb.set_label("Cosine similarity", fontsize=AXIS_LABEL_SIZE)
    cb.ax.tick_params(labelsize=TICK_SIZE - 1, width=0.4, length=2.5)
    cb.outline.set_linewidth(0.4)


# ---------------- Panel c: per-model PC1-PC2 ----------------

def _panel_c(ax, model, report, show_y=False):
    data = report[model]
    snames = data["state_names"]
    sim = np.array(data["sim_matrix"])
    pca = PCA(n_components=2)
    coords = pca.fit_transform(sim)

    # Plot points
    for i, s in enumerate(snames):
        c = CAT_COLOR[CAT_OF[s]]
        ax.scatter(coords[i, 0], coords[i, 1], c=c, s=22,
                   edgecolors="white", linewidths=0.4, zorder=3)

    # Label the 4 cardinal directions of interest (certain, confabulating,
    # established_consensus, hedging) so the panel reads at a glance.
    label_targets = {"certain", "confabulating", "established_consensus", "hedging"}
    for i, s in enumerate(snames):
        if s in label_targets:
            ax.annotate(
                SHORT[s], (coords[i, 0], coords[i, 1]),
                xytext=(4, 4), textcoords="offset points",
                fontsize=TICK_SIZE - 1.5, color=CAT_COLOR[CAT_OF[s]],
                fontweight="semibold",
            )

    ax.set_title(MODEL_LABELS[model], fontsize=TITLE_SIZE, pad=2)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})",
                  fontsize=TICK_SIZE)
    if show_y:
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})",
                      fontsize=TICK_SIZE)
    else:
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})",
                      fontsize=TICK_SIZE)
    ax.tick_params(labelsize=TICK_SIZE - 1)
    ax.axhline(0, color="#DDDDDD", linewidth=0.4, zorder=0)
    ax.axvline(0, color="#DDDDDD", linewidth=0.4, zorder=0)


# ---------------- Main ----------------

def generate():
    report = load_json(REPORT)
    fig = plt.figure(figsize=(DOUBLE_COL, 6.3))
    gs = gridspec.GridSpec(
        3, 4, figure=fig,
        height_ratios=[0.85, 1.0, 1.0],
        width_ratios=[1.3, 1.0, 1.0, 1.0],
        hspace=0.55, wspace=0.55,
        left=0.07, right=0.97, top=0.96, bottom=0.07,
    )

    # a: schematic spans the top row
    ax_a = fig.add_subplot(gs[0, :])
    _draw_schematic(ax_a)
    panel_label(ax_a, "a", x=-0.01, y=1.10)

    # b: heatmap spans rows 1-2 of column 0
    ax_b = fig.add_subplot(gs[1:, 0])
    _panel_b(ax_b, fig, report)
    panel_label(ax_b, "b", x=-0.30, y=1.05)

    # c: 5 per-model PCA panels + legend
    pca_axes = [
        fig.add_subplot(gs[1, 1]),
        fig.add_subplot(gs[1, 2]),
        fig.add_subplot(gs[1, 3]),
        fig.add_subplot(gs[2, 1]),
        fig.add_subplot(gs[2, 2]),
    ]
    for ax, model in zip(pca_axes, MODELS):
        _panel_c(ax, model, report)
    panel_label(pca_axes[0], "c", x=-0.28, y=1.18)

    # Legend in the last cell
    ax_leg = fig.add_subplot(gs[2, 3])
    ax_leg.axis("off")
    handles = [
        Patch(facecolor=CAT_COLOR[c], edgecolor="white", linewidth=0.4,
              label=CAT_LABEL[c])
        for c in ("self", "world", "reason", "stance")
    ]
    ax_leg.legend(handles=handles, loc="center", frameon=False,
                  fontsize=LEGEND_SIZE, title="Category",
                  title_fontsize=AXIS_LABEL_SIZE,
                  handlelength=1.0, labelspacing=0.8)

    save_fig(fig, "figure1_geometry")


if __name__ == "__main__":
    generate()
