"""Supp. Fig. S2 -- robustness analyses.

a  cross-domain transfer |r| (full vs 5-domain split)
b  template vs Claude-regenerated vignette cosine per state
c  layer-emergence curves (mean Cohen's d vs depth) per model
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from config import (
    DOUBLE_COL, MODELS, MODEL_LABELS, MODEL_COLOR,
    TRACK_STATES, TRACK_SHORT,
    AXIS_LABEL_SIZE, TICK_SIZE, TITLE_SIZE, LEGEND_SIZE, PAPER_DIR,
    COLOR_CHANCE,
)
from style import setup_style
from utils import save_fig, panel_label, load_json

setup_style()

FIG_DIR = PAPER_DIR / "figures"
PILOT = ["qwen25_1_5b"]

SHORT = {
    "uncertain": "Uncert.", "guessing": "Guess.", "confabulating": "Confab.",
    "certain": "Certain", "established_consensus": "Est. cons.",
    "contested": "Contest.", "deriving": "Deriv.", "hedging": "Hedg.",
    "asserting": "Assert.", "speculating": "Specul.",
    "analogizing": "Analog.", "recalling": "Recall.", "estimating": "Estim.",
    "recently_revised": "Rev.", "unknown_to_science": "Unknown",
}


def _panel_a(ax):
    x = np.arange(len(TRACK_STATES))
    w = 0.20
    for k, m in enumerate(PILOT):
        tr = load_json(FIG_DIR / "phase9b_transfer" /
                       f"phase9b_report_{m}.json")
        agg = tr["aggregate"]
        full_r = [abs(agg[s]["full_r"]) for s in TRACK_STATES]
        split_r = [abs(agg[s]["mean_abs_split_r"]) for s in TRACK_STATES]
        offset = (k - 1) * w * 2.1
        ax.bar(x + offset - w / 2, full_r, w,
               color=MODEL_COLOR[m], edgecolor="white", linewidth=0.4)
        ax.bar(x + offset + w / 2, split_r, w,
               color=MODEL_COLOR[m], alpha=0.45,
               edgecolor="white", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([TRACK_SHORT[s] for s in TRACK_STATES],
                       rotation=25, ha="right")
    ax.set_ylabel(r"$|r|$ with correctness")
    ax.set_title("Cross-domain transfer",
                 fontsize=TITLE_SIZE, pad=4)
    # Headroom for legend block above bars
    ax.set_ylim(0, max([abs(load_json(FIG_DIR / "phase9b_transfer" /
                                       f"phase9b_report_{m}.json")
                            ["aggregate"][s]["full_r"])
                        for m in PILOT for s in TRACK_STATES]) * 1.45)
    # Single combined legend, placed outside above the panel.
    from matplotlib.patches import Patch
    handles = []
    labels = []
    for m in PILOT:
        handles.append(Patch(facecolor=MODEL_COLOR[m], alpha=1.0))
        labels.append(f"{MODEL_LABELS[m]} (full)")
        handles.append(Patch(facecolor=MODEL_COLOR[m], alpha=0.45))
        labels.append(f"{MODEL_LABELS[m]} (split)")
    ax.legend(handles=handles, labels=labels,
              loc="upper center",
              bbox_to_anchor=(0.5, 1.32),
              fontsize=LEGEND_SIZE - 1.5,
              ncol=3, columnspacing=0.6,
              handlelength=0.9, handletextpad=0.3,
              frameon=False, borderaxespad=0.1)


def _panel_b(ax):
    """Template vs Claude vignette cosine, per state, mean across pilot models."""
    state_set = None
    rows = {}
    for m in PILOT:
        rob_path = FIG_DIR / "phase10b_robustness" / f"phase10b_report_{m}.json"
        if not rob_path.exists():
            continue
        rob = load_json(rob_path)
        ps = rob["per_state"]
        if state_set is None:
            state_set = sorted(ps.keys())
        rows[m] = [ps[s]["cosine_at_best"] for s in state_set]

    if state_set is None:
        ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center")
        return

    x = np.arange(len(state_set))
    w = 0.27
    for k, m in enumerate(PILOT):
        if m not in rows: continue
        offset = (k - 1) * w
        ax.bar(x + offset, rows[m], w,
               color=MODEL_COLOR[m], edgecolor="white", linewidth=0.4,
               label=MODEL_LABELS[m])

    ax.axhline(0.9, color=COLOR_CHANCE, linewidth=0.5, linestyle="--")
    ax.text(len(state_set) - 0.5, 0.91, "0.9", fontsize=TICK_SIZE - 1,
            color=COLOR_CHANCE, ha="right", va="bottom")

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT.get(s, s) for s in state_set],
                       rotation=55, ha="right", fontsize=TICK_SIZE - 1)
    ax.set_ylabel("Cosine sim.\n(template vs Claude)")
    ax.set_title("Vignette-regeneration robustness",
                 fontsize=TITLE_SIZE, pad=4)
    ax.set_ylim(0, 1.20)
    ax.legend(loc="upper center",
              bbox_to_anchor=(0.5, 1.32),
              fontsize=LEGEND_SIZE - 1,
              handlelength=0.9, handletextpad=0.3,
              ncol=2, columnspacing=0.6, frameon=False,
              borderaxespad=0.1)


def _panel_c(ax):
    """Mean Cohen's d across all states, vs network depth, per model."""
    for m in MODELS:
        emg = load_json(FIG_DIR / "phase9c_emergence" /
                        f"phase9c_report_{m}.json")
        curves = emg["curves"]
        all_layers = sorted(set(int(l) for s in curves for l in curves[s]))
        vals = [[curves[s].get(str(l), 0) for l in all_layers] for s in curves]
        mean_d = np.mean(vals, axis=0)
        pct = [l / (emg["num_layers"] - 1) * 100 for l in all_layers]
        ax.plot(pct, mean_d, linewidth=1.1, color=MODEL_COLOR[m],
                label=MODEL_LABELS[m])
    ax.set_xlabel("Depth (% of layers)")
    ax.set_ylabel(r"Mean Cohen's $d$")
    ax.set_title("Layer emergence",
                 fontsize=TITLE_SIZE, pad=4)
    ax.legend(loc="lower right", fontsize=LEGEND_SIZE - 0.5,
              handlelength=1.0, handletextpad=0.4,
              ncol=2, columnspacing=0.6)


def generate():
    fig = plt.figure(figsize=(DOUBLE_COL, 3.1))
    gs = gridspec.GridSpec(
        1, 3, figure=fig, wspace=0.45,
        width_ratios=[1.0, 1.4, 1.0],
        left=0.06, right=0.985, top=0.78, bottom=0.27,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    _panel_a(ax_a); panel_label(ax_a, "a")
    _panel_b(ax_b); panel_label(ax_b, "b")
    _panel_c(ax_c); panel_label(ax_c, "c")
    save_fig(fig, "figure_s2_robustness")


if __name__ == "__main__":
    generate()
