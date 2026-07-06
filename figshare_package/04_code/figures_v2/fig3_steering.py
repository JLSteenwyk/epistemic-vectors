"""Figure 3 -- causal steering.

a  confabulating-vector dose-response across 3 pilot models
b  multi-state dose-response on Gemma 2 (4 states)
c  diagonal-dominance ratios (specificity) for 3 pilot models
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from config import (
    DOUBLE_COL, MODELS, MODEL_LABELS, MODEL_COLOR,
    CAT_SELF, CAT_WORLD, CAT_REASON, CAT_STANCE,
    AXIS_LABEL_SIZE, TICK_SIZE, TITLE_SIZE, LEGEND_SIZE,
    COLOR_CHANCE, PAPER_DIR,
)
from style import setup_style
from utils import save_fig, panel_label, load_json, chance_line, legend_below

setup_style()

PILOT = ["qwen25_1_5b"]
FIG_DIR = PAPER_DIR / "figures"

# state -> color (uses the category palette from config so it stays
# consistent with figure 1)
STATE_COLOR = {
    "confabulating": CAT_SELF,    # self-knowledge
    "uncertain":     CAT_SELF,
    "certain":       CAT_WORLD,
    "hedging":       CAT_STANCE,
}
STATE_LABEL = {
    "confabulating": "Confabulating",
    "uncertain":     "Uncertain",
    "certain":       "Certain",
    "hedging":       "Hedging",
}


def _panel_a(ax):
    for model in PILOT:
        sr = load_json(FIG_DIR / "steering" / f"steering_report_{model}.json")
        confab = sr["experiment_a_confabulation_steering"]["confabulating"]["strengths"]
        strengths = sorted(float(s) for s in confab)
        accs = [confab[str(s)]["accuracy"] for s in strengths]
        ax.plot(strengths, accs, "o-", color=MODEL_COLOR[model],
                linewidth=1.1, markersize=3, label=MODEL_LABELS[model], zorder=3)

    chance_line(ax, 0.25)
    ax.text(0.50, 0.255, "chance", fontsize=TICK_SIZE - 1,
            color=COLOR_CHANCE, ha="right", va="bottom")
    ax.set_xlabel(r"Steering strength $\alpha$")
    ax.set_ylabel("Accuracy")
    ax.set_title("Confabulating vector", fontsize=TITLE_SIZE, pad=4)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(-0.55, 0.55)
    legend_below(ax, ncol=3, y=-0.32)


def _panel_b(ax):
    # Plot all 4 states on Gemma 2 — use confab from steering/, others from
    # multi_state_steering/.
    sr_g = load_json(FIG_DIR / "steering" / "steering_report_gemma2.json")
    confab_g = sr_g["experiment_a_confabulation_steering"]["confabulating"]["strengths"]
    strengths = sorted(float(s) for s in confab_g)
    accs = [confab_g[str(s)]["accuracy"] for s in strengths]
    ax.plot(strengths, accs, "o-", color=STATE_COLOR["confabulating"],
            linewidth=1.1, markersize=3, label=STATE_LABEL["confabulating"])

    ms_g = load_json(FIG_DIR / "multi_state_steering" /
                     "multi_state_steering_gemma2.json")
    for state in ("uncertain", "certain", "hedging"):
        sdata = ms_g["states"][state]["strengths"]
        strengths = sorted(float(s) for s in sdata)
        accs = [sdata[str(s)]["accuracy"] for s in strengths]
        ax.plot(strengths, accs, "o-", color=STATE_COLOR[state],
                linewidth=1.1, markersize=3, label=STATE_LABEL[state],
                linestyle="--" if state == "hedging" else "-")

    chance_line(ax, 0.25)
    ax.text(0.50, 0.255, "chance", fontsize=TICK_SIZE - 1,
            color=COLOR_CHANCE, ha="right", va="bottom")
    ax.set_xlabel(r"Steering strength $\alpha$")
    ax.set_ylabel("Accuracy")
    ax.set_title("Multi-state, Gemma 2", fontsize=TITLE_SIZE, pad=4)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(-0.55, 0.55)
    legend_below(ax, ncol=4, y=-0.32)


def _panel_c(ax):
    ratios = []
    for model in PILOT:
        sp = load_json(FIG_DIR / "phase8c_specificity" /
                       f"phase8c_report_{model}.json")
        ratios.append(sp["specificity_metrics"]["dominance_ratio"])

    x = np.arange(len(PILOT))
    bar_colors = [MODEL_COLOR[m] for m in PILOT]
    ax.bar(x, ratios, width=0.55, color=bar_colors,
           edgecolor="white", linewidth=0.6)

    chance_line(ax, 1.0)
    # Annotation moved above the bars (rule 14i: don't run text through data).
    ax.text(-0.45, 1.04, "non-specific →",
            fontsize=TICK_SIZE - 1,
            color=COLOR_CHANCE, ha="left", va="bottom",
            fontstyle="italic")

    for i, r in enumerate(ratios):
        ax.text(i, r + 0.06, f"{r:.1f}" + r"$\times$",
                ha="center", va="bottom", fontsize=TICK_SIZE,
                color="#222222", fontweight="semibold")

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in PILOT])
    ax.set_ylabel("Diagonal dominance ratio")
    ax.set_title("Steering specificity", fontsize=TITLE_SIZE, pad=4)
    ax.set_ylim(0, max(ratios) * 1.35)


def generate():
    fig = plt.figure(figsize=(DOUBLE_COL, 2.9))
    gs = gridspec.GridSpec(
        1, 3, figure=fig,
        width_ratios=[1.0, 1.0, 0.7],
        wspace=0.42,
        left=0.07, right=0.985, top=0.86, bottom=0.30,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    _panel_a(ax_a); panel_label(ax_a, "a")
    _panel_b(ax_b); panel_label(ax_b, "b")
    _panel_c(ax_c); panel_label(ax_c, "c")

    save_fig(fig, "figure3_steering")


if __name__ == "__main__":
    generate()
