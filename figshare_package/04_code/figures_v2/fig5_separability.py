"""Figure 5 -- self vs world uncertainty separability.

a  bootstrap CI on the within-between similarity gap (5 models)
b  LOSO classification: which uncertainty states classify as self vs world
c  meta-analysis: -log10(p) for each model + Fisher-combined p
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from config import (
    DOUBLE_COL, MODELS, MODEL_LABELS, MODEL_COLOR,
    AXIS_LABEL_SIZE, TICK_SIZE, TITLE_SIZE, LEGEND_SIZE, PAPER_DIR,
    COLOR_CHANCE,
)
from style import setup_style
from utils import save_fig, panel_label, load_json

setup_style()

REPORT = PAPER_DIR / "figures" / "phase9a_revised" / "phase9a_revised_report.json"

SHORT = {
    "uncertain": "Uncert.", "guessing": "Guess.", "confabulating": "Confab.",
    "contested": "Contest.", "unknown_to_science": "Unknown",
    "recently_revised": "Rev.",
}


def _panel_a(ax, report):
    boot = report["test_3_pair_bootstrap"]
    mlist = [m for m in MODELS if m in boot]
    gaps = [boot[m]["observed_gap"] for m in mlist]
    lo = [boot[m]["ci_95_lower"] for m in mlist]
    hi = [boot[m]["ci_95_upper"] for m in mlist]
    errs = [[g - l for g, l in zip(gaps, lo)],
            [h - g for g, h in zip(gaps, hi)]]
    x = np.arange(len(mlist))
    colors = [MODEL_COLOR[m] for m in mlist]
    ax.bar(x, gaps, width=0.55, color=colors,
           edgecolor="white", linewidth=0.6, zorder=2)
    ax.errorbar(x, gaps, yerr=errs, fmt="none",
                ecolor="#333333", capsize=3, capthick=0.6, linewidth=0.6,
                zorder=3)
    ax.axhline(0, color=COLOR_CHANCE, linewidth=0.5, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in mlist],
                       rotation=30, ha="right")
    ax.set_ylabel(r"Within $-$ between similarity gap")
    ax.set_title("Bootstrap separability", fontsize=TITLE_SIZE, pad=4)


def _panel_b(ax, report):
    loso = report["test_2_loso_classification"]
    unc_states = ["uncertain", "guessing", "confabulating",
                  "contested", "unknown_to_science", "recently_revised"]
    mlist_l = [m for m in MODELS if m in loso]
    n_m, n_s = len(mlist_l), len(unc_states)
    grid = np.zeros((n_m, n_s))
    correct_grid = np.zeros((n_m, n_s), dtype=bool)
    for i, m in enumerate(mlist_l):
        preds = loso[m]["predictions"]
        for j, s in enumerate(unc_states):
            if s in preds:
                grid[i, j] = preds[s]["pair_accuracy"]
                correct_grid[i, j] = preds[s]["correct"]

    im = ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")

    for i in range(n_m):
        for j in range(n_s):
            v = grid[i, j]
            # Mathtext checkmark / cross -- Liberation Sans lacks Unicode glyphs
            marker = r"$\checkmark$" if correct_grid[i, j] else r"$\times$"
            c = "white" if v < 0.30 or v > 0.78 else "#222222"
            ax.text(j, i, marker, ha="center", va="center",
                    fontsize=8, color=c, fontweight="bold")

    # Self / world boundary
    ax.axvline(2.5, color="#222222", linewidth=1.0)

    ax.set_xticks(range(n_s))
    ax.set_xticklabels([SHORT[s] for s in unc_states],
                       rotation=35, ha="right", fontsize=TICK_SIZE - 1)
    ax.set_yticks(range(n_m))
    ax.set_yticklabels([MODEL_LABELS[m] for m in mlist_l],
                       fontsize=TICK_SIZE)
    ax.tick_params(length=0)

    ax.text(0.22, 1.04, "Self", ha="center", va="bottom",
            fontsize=AXIS_LABEL_SIZE, fontweight="bold",
            transform=ax.transAxes)
    ax.text(0.72, 1.04, "World", ha="center", va="bottom",
            fontsize=AXIS_LABEL_SIZE, fontweight="bold",
            transform=ax.transAxes)
    ax.set_title("LOSO classification",
                 fontsize=TITLE_SIZE, pad=18)

    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.4)


def _panel_c(ax, report):
    meta = report["test_1_meta_analysis"]
    ind_p = meta["individual_p_values"]
    fisher_p = meta["fisher_combined_p"]
    mlist = [m for m in MODELS if m in ind_p]
    nlp = [-np.log10(max(ind_p[m], 1e-20)) for m in mlist]
    nlp_f = -np.log10(max(fisher_p, 1e-20))

    x = np.arange(len(mlist) + 1)
    colors = [MODEL_COLOR[m] for m in mlist] + ["#333333"]
    ax.bar(x, nlp + [nlp_f], width=0.6, color=colors,
           edgecolor="white", linewidth=0.5)

    thr = -np.log10(0.05)
    ax.axhline(thr, color=COLOR_CHANCE, linewidth=0.6, linestyle="--", zorder=0)
    ax.text(len(mlist) + 0.5, thr + 0.05, r"$p=0.05$",
            fontsize=TICK_SIZE - 1, color=COLOR_CHANCE,
            ha="right", va="bottom")

    labels = [MODEL_LABELS[m] for m in mlist] + ["Fisher\ncomb."]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right",
                       fontsize=TICK_SIZE - 1)
    ax.set_ylabel(r"$-\log_{10}(p)$")
    ax.set_title("Meta-analysis", fontsize=TITLE_SIZE, pad=4)


def generate():
    report = load_json(REPORT)
    fig = plt.figure(figsize=(DOUBLE_COL, 2.9))
    gs = gridspec.GridSpec(
        1, 3, figure=fig,
        width_ratios=[1.0, 1.2, 0.85],
        wspace=0.55,
        left=0.08, right=0.98, top=0.85, bottom=0.22,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    _panel_a(ax_a, report); panel_label(ax_a, "a")
    _panel_b(ax_b, report); panel_label(ax_b, "b", x=-0.12)
    _panel_c(ax_c, report); panel_label(ax_c, "c")

    save_fig(fig, "figure5_separability")


if __name__ == "__main__":
    generate()
