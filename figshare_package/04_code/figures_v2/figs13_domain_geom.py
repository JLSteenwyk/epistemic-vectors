"""Supp. Fig. S13 -- scientific domains in epistemic geometric space.

a  Gemma 2 -- 15 state vectors (circles, by category) + 6 domain centroids (X)
   projected into PC1-PC2 of the state cloud
b  Domain centroids on the named (confidence, self/world) axes for all 5 models
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from adjustText import adjust_text

from config import (
    DOUBLE_COL, MODELS, MODEL_LABELS,
    CAT_SELF, CAT_WORLD, CAT_REASON, CAT_STANCE,
    AXIS_LABEL_SIZE, TICK_SIZE, TITLE_SIZE, LEGEND_SIZE, PAPER_DIR,
)
from style import setup_style
from utils import save_fig, panel_label, load_json

setup_style()

REPORT = (PAPER_DIR / "figures" / "domain_geometry"
          / "domain_geometry_report.json")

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

SUBJECTS = ["biology", "chemistry", "health", "math", "physics", "engineering"]
SUBJ_LABEL = {"biology": "Bio", "chemistry": "Chem", "health": "Health",
              "math": "Math", "physics": "Phys", "engineering": "Eng"}
SUBJ_COLOR = {
    "biology":     "#117733",
    "chemistry":   "#CC6677",
    "health":      "#88CCEE",
    "math":        "#332288",
    "physics":     "#AA4499",
    "engineering": "#DDCC77",
}

SHORT = {
    "analogizing": "Analog.", "asserting": "Assert.", "certain": "Certain",
    "confabulating": "Confab.", "contested": "Contest.", "deriving": "Deriv.",
    "established_consensus": "Est. cons.", "estimating": "Estim.",
    "guessing": "Guess.", "hedging": "Hedg.", "recalling": "Recall.",
    "recently_revised": "Rev.", "speculating": "Specul.",
    "uncertain": "Uncert.", "unknown_to_science": "Unknown",
}


def _panel_a(ax, report):
    """15 states (circles) + 6 subject centroids (X) in PC1-PC2 of the
    state cloud. Per overlap rule 14e: label cardinal points only;
    everything else is identified through the (external) legend by
    colour/marker.
    """
    g = report["qwen25_1_5b"]
    states = g["states_present"]
    coords = np.array(g["state_coords"])

    CARDINAL = {"certain", "confabulating", "established_consensus", "hedging",
                "asserting", "estimating", "recalling"}
    texts = []
    for i, s in enumerate(states):
        col = CAT_COLOR[CAT_OF[s]]
        ax.scatter(coords[i, 0], coords[i, 1], c=col, s=30,
                   edgecolors="white", linewidths=0.4, zorder=3)
        if s in CARDINAL:
            texts.append(
                ax.text(coords[i, 0], coords[i, 1], SHORT.get(s, s),
                        fontsize=TICK_SIZE - 1.5, color=col,
                        fontweight="semibold", zorder=5)
            )
    # Subject centroids -- marker only, no inline labels (legend handles it).
    for sub, c in g["domain_coords"].items():
        ax.scatter(c[0], c[1], marker="X", c=SUBJ_COLOR[sub], s=85,
                   edgecolors="white", linewidths=0.5, zorder=4)

    adjust_text(
        texts, ax=ax,
        arrowprops=dict(arrowstyle="-", color="0.6", lw=0.25),
        only_move={"text": "xy"},
        expand=(1.20, 1.40),
    )
    ax.set_xlabel("PC1 of state cloud")
    ax.set_ylabel("PC2 of state cloud")
    ax.axhline(0, color="#DDDDDD", linewidth=0.4, zorder=0)
    ax.axvline(0, color="#DDDDDD", linewidth=0.4, zorder=0)
    ax.set_title("Gemma 2 — 15 state vectors (circles) "
                 "and 6 subject centroids (×)",
                 fontsize=TITLE_SIZE, pad=4)


def _panel_b(ax_row, report):
    """Subject centroids on named axes per model. Per rule 14e:
    subjects are identified by colour through the shared legend; no
    inline labels are drawn (panels are too small for them).
    """
    for k, m in enumerate(MODELS):
        ax = ax_row[k]
        named = report[m]["named_axes"]
        xs, ys, cs = [], [], []
        for sub in SUBJECTS:
            c = named.get(sub)
            if c is None: continue
            xs.append(c[0]); ys.append(c[1])
            cs.append(SUBJ_COLOR[sub])
        ax.scatter(xs, ys, c=cs, s=45, edgecolors="white",
                   linewidths=0.5, zorder=3)
        ax.axhline(0, color="#DDDDDD", linewidth=0.4)
        ax.axvline(0, color="#DDDDDD", linewidth=0.4)
        ax.set_title(MODEL_LABELS[m], fontsize=TITLE_SIZE - 1, pad=3)
        ax.tick_params(labelsize=TICK_SIZE - 1)
        if k == 0:
            ax.set_ylabel("Self/world axis", fontsize=AXIS_LABEL_SIZE)
        if k == 2:
            ax.set_xlabel(r"Confidence axis (certain $-$ uncertain)",
                          fontsize=AXIS_LABEL_SIZE)


def generate():
    report = load_json(REPORT)
    fig = plt.figure(figsize=(DOUBLE_COL, 5.6))
    # Reserve right-column space for the external shared legend.
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.0, 0.9],
        width_ratios=[1.0, 0.22],
        hspace=0.65, wspace=0.04,
        left=0.075, right=0.985, top=0.95, bottom=0.10,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    _panel_a(ax_a, report)
    panel_label(ax_a, "a")

    gs_b = gridspec.GridSpecFromSubplotSpec(
        1, len(MODELS), subplot_spec=gs[1, 0], wspace=0.50,
    )
    ax_row = [fig.add_subplot(gs_b[k]) for k in range(len(MODELS))]
    _panel_b(ax_row, report)
    panel_label(ax_row[0], "b", x=-0.30)

    # Single shared legend in the reserved right column.
    ax_leg = fig.add_subplot(gs[:, 1])
    ax_leg.axis("off")
    handles_states = [Patch(facecolor=CAT_COLOR[c], edgecolor="white",
                            label=CAT_LABEL[c])
                      for c in ("self", "world", "reason", "stance")]
    handles_subj = [plt.Line2D([0], [0], marker="X", color="w",
                               markerfacecolor=SUBJ_COLOR[s],
                               markeredgecolor="white", markeredgewidth=0.4,
                               markersize=8, label=SUBJ_LABEL[s])
                    for s in SUBJECTS]
    leg1 = ax_leg.legend(handles=handles_states, loc="upper left",
                         bbox_to_anchor=(0.0, 1.0),
                         fontsize=LEGEND_SIZE - 0.5,
                         handlelength=0.9, handletextpad=0.3,
                         frameon=False, title="State category",
                         title_fontsize=AXIS_LABEL_SIZE - 1)
    ax_leg.add_artist(leg1)
    ax_leg.legend(handles=handles_subj, loc="lower left",
                  bbox_to_anchor=(0.0, 0.0),
                  fontsize=LEGEND_SIZE - 0.5,
                  handlelength=0.9, handletextpad=0.3,
                  frameon=False, title="MMLU-Pro subject",
                  title_fontsize=AXIS_LABEL_SIZE - 1)

    save_fig(fig, "figure_s13_domain_geometry")


if __name__ == "__main__":
    generate()
