#!/usr/bin/env python3
"""Generate final figures v3 — honest framing, clean design.

Changes from v2:
  - Fig 1: Heatmap without cell annotations (unreadable), cleaner PCA
  - Fig 2: Dose-response WITHOUT misleading random control band.
           Instead: (a) dose-response all models, (b) specificity dominance bars
  - Fig 3: Cleaned up LOSO text
  - Fig 4: Unchanged

Usage:
    python scripts/make_final_figures_v3.py
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from adjustText import adjust_text
from matplotlib.patches import Patch, Rectangle
from sklearn.decomposition import PCA

BASE_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = BASE_DIR / "paper" / "figures"
OUT_DIR = FIG_DIR / "final"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CATEGORIES = {
    "self_knowledge": ["certain", "uncertain", "guessing", "confabulating"],
    "world_knowledge": ["established_consensus", "contested", "recently_revised", "unknown_to_science"],
    "reasoning_mode": ["analogizing", "deriving", "estimating", "recalling"],
    "epistemic_stance": ["asserting", "hedging", "speculating"],
}
STATE_TO_CAT = {}
for cat, sts in CATEGORIES.items():
    for s in sts:
        STATE_TO_CAT[s] = cat

CAT_COLORS = {"self_knowledge": "#D55E00", "world_knowledge": "#0072B2",
              "reasoning_mode": "#009E73", "epistemic_stance": "#E69F00"}
CAT_LABELS = {"self_knowledge": "Self-knowledge", "world_knowledge": "World-knowledge",
              "reasoning_mode": "Reasoning mode", "epistemic_stance": "Epistemic stance"}

MODELS = ["qwen25_1_5b"]
PILOT_MODELS = ["qwen25_1_5b"]
MODEL_LABELS = {"gemma2": "Gemma 2", "llama31": "Llama 3.1", "olmo3": "OLMo 3",
                "qwen25": "Qwen 2.5", "qwen25_1_5b": "Qwen 2.5 1.5B", "mistral": "Mistral"}
MODEL_PALETTE = {"gemma2": "#0072B2", "llama31": "#D55E00", "olmo3": "#009E73",
                 "qwen25": "#CC79A7", "qwen25_1_5b": "#CC79A7", "mistral": "#E69F00"}
TRACKING = ["certain", "uncertain", "guessing", "confabulating"]

SHORT = {
    "analogizing": "Analog.", "asserting": "Assert.", "certain": "Certain",
    "confabulating": "Confab.", "contested": "Contest.", "deriving": "Deriv.",
    "established_consensus": "Est. cons.", "estimating": "Estim.",
    "guessing": "Guess.", "hedging": "Hedg.", "recalling": "Recall.",
    "recently_revised": "Rev.", "speculating": "Specul.",
    "uncertain": "Uncert.", "unknown_to_science": "Unknown",
}


def _style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 10,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "figure.dpi": 300, "savefig.dpi": 300, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    })


def _load(path):
    try:
        return json.load(open(path))
    except FileNotFoundError:
        return None


def _save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(OUT_DIR / f"{name}.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved {name}")


def _label(ax, text, x=-0.10, y=1.06):
    ax.text(x, y, f"({text})", transform=ax.transAxes, fontsize=11,
            fontweight="bold", va="top", ha="left")


def _draw_schematic(ax):
    """Draw the extraction pipeline schematic as a horizontal flow diagram."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    ax.set_xlim(0, 10)
    ax.set_ylim(-0.1, 2.9)
    ax.axis("off")

    def box(x, y, w, h, text, color="#E8F0FE", ec="#1A73E8", fs=6.5):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.15",
                           facecolor=color, edgecolor=ec, linewidth=0.8)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, wrap=True)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="->", mutation_scale=11,
            color="0.25", linewidth=0.9))

    # Stage 1: Contrastive vignettes
    box(0.1, 1.7, 2.0, 1.0,
        "Present prompt\n\"I'm certain that...\"\n\nNeutral prompt\n\"Explain...\"",
        color="#FEF7E0", ec="#F9AB00", fs=5.8)
    ax.text(1.1, 1.60, "\u00d7 100 pairs / state \u00d7 10 domains",
            ha="center", va="top", fontsize=5.5, color="0.4")

    # Stage 2: Model
    arrow(2.2, 2.2, 2.85, 2.2)
    box(2.9, 1.7, 1.4, 1.0, "LLM\n(extract residual\nstream per layer)",
        color="#E6F4EA", ec="#1E8E3E", fs=6.0)

    # Stage 3: Activation difference
    arrow(4.35, 2.2, 5.0, 2.2)
    box(5.05, 1.7, 1.7, 1.0,
        "$d = \\bar{h}_{present} - \\bar{h}_{neutral}$\n\nDirection vector\nper state, per layer",
        color="#FCE8E6", ec="#D93025", fs=6.0)

    # Stage 4: Geometry
    arrow(6.8, 2.2, 7.45, 2.2)
    box(7.5, 1.7, 2.3, 1.0,
        "Geometry analysis\n\u2022 Similarity / PCA\n\u2022 Confidence axis\n\u2022 Self vs. world",
        color="#F3E8FD", ec="#8430CE", fs=6.0)

    # Downstream tests (lower row)
    box(0.1, 0.1, 2.3, 0.9,
        "Behavioural tracking\nproj \u2022 correctness",
        color="#FFF3E0", ec="#E8710A", fs=6.0)
    box(2.55, 0.1, 2.3, 0.9,
        "Causal steering\n$h' = h + \\alpha\\, d$",
        color="#FFF3E0", ec="#E8710A", fs=6.0)
    box(5.0, 0.1, 2.3, 0.9,
        "Cross-model transfer\n& robustness",
        color="#FFF3E0", ec="#E8710A", fs=6.0)
    box(7.45, 0.1, 2.4, 0.9,
        "Confabulation detector\nlogprob + vectors",
        color="#FFF3E0", ec="#E8710A", fs=6.0)

    # Arrows from geometry down to downstream tests
    arrow(8.65, 1.65, 1.25, 1.05)
    arrow(8.65, 1.65, 3.7, 1.05)
    arrow(8.65, 1.65, 6.15, 1.05)
    arrow(8.65, 1.65, 8.65, 1.05)


# ===================================================================
# Figure 1: Schematic + Epistemic geometry (heatmap + 5 PCA panels)
# ===================================================================
def figure1():
    print("Figure 1: Schematic + epistemic geometry")
    report = _load(FIG_DIR / "phase9a_separability/phase9a_separability_report.json")
    if not report:
        print("  SKIP"); return

    fig = plt.figure(figsize=(7.5, 6.5))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.1, 1.3, 1.3],
                          width_ratios=[1.4, 1, 1, 1], hspace=0.6, wspace=0.4)

    # Row 0: Schematic spans all columns
    ax_schematic = fig.add_subplot(gs[0, :])
    _draw_schematic(ax_schematic)
    _label(ax_schematic, "a", x=-0.02)

    # Row 1-2: Heatmap (left column, spans both rows) + PCA grid
    ax_heat = fig.add_subplot(gs[1:, 0])
    pca_axes = [fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2]),
                fig.add_subplot(gs[1, 3]), fig.add_subplot(gs[2, 1]),
                fig.add_subplot(gs[2, 2])]
    ax_legend = fig.add_subplot(gs[2, 3])
    ax_legend.axis("off")

    # (a) Heatmap — Gemma 2, NO cell annotations (colors only)
    data = report.get("qwen25_1_5b", {})
    if data:
        snames = data["state_names"]
        sim = np.array(data["sim_matrix"])
        n = len(snames)
        vmax = max(abs(sim.min()), abs(sim.max()), 0.01)
        im = ax_heat.imshow(sim, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax_heat.set_xticks(range(n))
        ax_heat.set_yticks(range(n))
        ax_heat.set_xticklabels([SHORT.get(s, s) for s in snames], rotation=55, ha="right", fontsize=5)
        ax_heat.set_yticklabels([SHORT.get(s, s) for s in snames], fontsize=5)
        cb = fig.colorbar(im, ax=ax_heat, shrink=0.55, pad=0.02)
        cb.set_label("Cosine similarity", fontsize=7)
        cb.ax.tick_params(labelsize=5)
        ax_heat.set_title("Gemma 2\nstate similarity", fontsize=9)
        for sp in ax_heat.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.3)
    _label(ax_heat, "b", x=-0.22)

    # (b) PCA panels for all 5 models — numbered points + legend
    for idx, model in enumerate(MODELS):
        ax = pca_axes[idx]
        mdata = report.get(model, {})
        if not mdata:
            ax.set_title(MODEL_LABELS.get(model, model), fontsize=8)
            continue

        snames = mdata["state_names"]
        sim = np.array(mdata["sim_matrix"])
        pca = PCA(n_components=2)
        coords = pca.fit_transform(sim)

        texts = []
        for i, s in enumerate(snames):
            cat = STATE_TO_CAT.get(s, "unknown")
            color = CAT_COLORS.get(cat, "gray")
            ax.scatter(coords[i, 0], coords[i, 1], c=color, s=18, zorder=3,
                       edgecolors="black", linewidths=0.2)
            texts.append(ax.text(coords[i, 0], coords[i, 1], SHORT.get(s, s),
                                 fontsize=3.5, ha="center", va="center", color="0.25"))

        adjust_text(texts, ax=ax,
                    arrowprops=dict(arrowstyle="-", color="0.6", lw=0.2),
                    force_text=(0.4, 0.5), expand=(1.3, 1.5),
                    only_move={"text": "xy"})

        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})", fontsize=5.5)
        if idx in (0, 3):
            ax.set_ylabel("PC2", fontsize=5.5)
        ax.set_title(MODEL_LABELS.get(model, model), fontsize=8)
        ax.tick_params(labelsize=4.5)

    handles = [Patch(facecolor=CAT_COLORS[c], edgecolor="black", linewidth=0.3,
                     label=CAT_LABELS[c]) for c in CATEGORIES]
    ax_legend.legend(handles=handles, loc="center", fontsize=6.5, frameon=False)
    _label(pca_axes[0], "c")
    _save(fig, "figure1_geometry")


# ===================================================================
# Figure 2: Distinct epistemic state clusters (3D t-SNE, all 5 models)
# ===================================================================
def figure2():
    """Figure 2: per-vignette 3D t-SNE for 9 reliably-distinct states."""
    print("Figure 2: Distinct epistemic state clusters")
    cluster_dir = FIG_DIR / "distinct_clusters"
    summary_path = cluster_dir / "distinct_clusters_summary.json"
    if not summary_path.exists():
        print("  SKIP — run run_distinct_clusters.py first"); return

    summary = _load(summary_path) or {}
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    from matplotlib.lines import Line2D

    DISTINCT_STATES = [
        "uncertain", "guessing", "confabulating",
        "established_consensus",
        "deriving", "analogizing", "estimating",
        "hedging", "speculating",
    ]
    STATE_COLOR = {
        "uncertain": "#DDCC77", "guessing": "#CC6677", "confabulating": "#882255",
        "established_consensus": "#117733",
        "deriving": "#332288", "analogizing": "#88CCEE", "estimating": "#44AA99",
        "hedging": "#999933", "speculating": "#AA4499",
    }
    STATE_LABEL = {
        "uncertain": "Uncertain", "guessing": "Guessing", "confabulating": "Confabulating",
        "established_consensus": "Estab. consensus",
        "deriving": "Deriving", "analogizing": "Analogizing", "estimating": "Estimating",
        "hedging": "Hedging", "speculating": "Speculating",
    }

    fig = plt.figure(figsize=(13.5, 8.5))
    positions = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]

    for k, m in enumerate(MODELS):
        npz_path = cluster_dir / f"distinct_clusters_{m}.npz"
        if not npz_path.exists():
            continue
        d = np.load(npz_path)
        coords = d["coords"]
        labels = d["labels"]
        info = summary.get(m, {})
        row, col = positions[k]
        ax = fig.add_subplot(2, 3, row * 3 + col + 1, projection="3d")
        for s in DISTINCT_STATES:
            mask = np.array([lab == s for lab in labels])
            if not mask.any():
                continue
            ax.scatter(coords[mask, 0], coords[mask, 1], coords[mask, 2],
                       c=STATE_COLOR[s], s=10, alpha=0.75,
                       edgecolors="black", linewidths=0.15,
                       depthshade=False)
        sil = info.get("silhouette_tsne3d", 0)
        layer = info.get("layer", "?")
        ax.set_title(f"{MODEL_LABELS[m]}   layer {layer}   silhouette = {sil:+.2f}",
                     fontsize=10, pad=2)
        ax.set_xlabel("t-SNE 1", fontsize=7, labelpad=-4)
        ax.set_ylabel("t-SNE 2", fontsize=7, labelpad=-4)
        ax.set_zlabel("t-SNE 3", fontsize=7, labelpad=-4)
        ax.tick_params(labelsize=5, pad=-1)
        ax.view_init(elev=20, azim=-55)

    ax_leg = fig.add_subplot(2, 3, 6)
    ax_leg.axis("off")
    handles = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=STATE_COLOR[s], markeredgecolor="black",
               markeredgewidth=0.3, markersize=11, label=STATE_LABEL[s])
        for s in DISTINCT_STATES
    ]
    ax_leg.legend(handles=handles, title="Epistemic state\n(9 reliably-distinct)",
                  loc="center", fontsize=9, title_fontsize=10,
                  frameon=False, ncol=1)
    fig.suptitle(
        "Per-vignette epistemic activations form distinct 3D clusters across all 5 models",
        fontsize=11, y=0.98,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.04,
                        hspace=0.20, wspace=0.10)
    _save(fig, "figure2_clusters")


# ===================================================================
# Figure 4: Activation patching (rescue / disruption)
# ===================================================================
def figure4():
    """Figure 4: targeted activation patching of the confabulating direction."""
    print("Figure 4: Activation patching")
    rows = []
    for m in MODELS:
        path = FIG_DIR / f"activation_patching/activation_patching_{m}.json"
        report = _load(path)
        if report is None:
            continue
        rows.append({
            "model": m,
            "rescue_rate": report["rescue_rate"],
            "wrong_flip_rate": report["wrong_flip_rate"],
            "disrupt_rate": report["disrupt_rate"],
            "right_flip_rate": report["right_flip_rate"],
        })
    if not rows:
        print("  SKIP"); return

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8),
                             gridspec_kw={"wspace": 0.30})
    x = np.arange(len(rows))
    w = 0.35

    ax = axes[0]
    rescue = [r["rescue_rate"] * 100 for r in rows]
    wflip = [r["wrong_flip_rate"] * 100 for r in rows]
    ax.bar(x - w/2, wflip, w, color="#80868B", edgecolor="black",
           linewidth=0.3, label="Any answer change")
    ax.bar(x + w/2, rescue, w, color="#1A73E8", edgecolor="black",
           linewidth=0.3, label="Rescued to correct")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[r["model"]] for r in rows], fontsize=8)
    ax.set_ylabel("% of patched questions")
    ax.set_ylim(0, 100)
    ax.set_title("Wrong-answer patching: replace confab proj with right-answer median",
                 fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    for i, (rate, val) in enumerate(zip(rescue, wflip)):
        ax.text(i - w/2, val + 1, f"{val:.0f}%", ha="center", fontsize=6)
        ax.text(i + w/2, rate + 1, f"{rate:.0f}%", ha="center", fontsize=6)
    _label(ax, "a", x=-0.07, y=1.04)

    ax = axes[1]
    disrupt = [r["disrupt_rate"] * 100 for r in rows]
    rflip = [r["right_flip_rate"] * 100 for r in rows]
    ax.bar(x - w/2, rflip, w, color="#80868B", edgecolor="black",
           linewidth=0.3, label="Any answer change")
    ax.bar(x + w/2, disrupt, w, color="#D93025", edgecolor="black",
           linewidth=0.3, label="Disrupted to wrong")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[r["model"]] for r in rows], fontsize=8)
    ax.set_ylabel("% of patched questions")
    ax.set_ylim(0, 100)
    ax.set_title("Right-answer patching (control): "
                 "replace confab proj with wrong-answer median",
                 fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    for i, (rate, val) in enumerate(zip(disrupt, rflip)):
        ax.text(i - w/2, val + 1, f"{val:.0f}%", ha="center", fontsize=6)
        ax.text(i + w/2, rate + 1, f"{rate:.0f}%", ha="center", fontsize=6)
    _label(ax, "b", x=-0.07, y=1.04)

    fig.tight_layout()
    _save(fig, "figure4_patching")


# ===================================================================
# Figure 3: Causal steering — confab dose-response + multi-state + specificity
# ===================================================================
def figure3():
    print("Figure 3: Causal steering (combined)")
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.5, 2.8),
                                         gridspec_kw={"width_ratios": [1.2, 1.2, 0.8]})

    # (a) Confabulating dose-response — all 3 pilot models
    for model in PILOT_MODELS:
        sr = _load(FIG_DIR / f"steering/steering_report_{model}.json")
        if not sr:
            continue
        confab = sr["experiment_a_confabulation_steering"]["confabulating"]
        sdata = confab["strengths"]

        strengths = sorted(float(s) for s in sdata)
        accs = [sdata[str(s)]["accuracy"] for s in strengths]
        color = MODEL_PALETTE[model]

        ax1.plot(strengths, accs, "o-", color=color, linewidth=1.3, markersize=3,
                 label=MODEL_LABELS[model], zorder=3)

    ax1.axhline(0.25, color="0.6", linewidth=0.5, linestyle=":", alpha=0.6)
    ax1.set_xlabel("Steering strength (\u03b1)", fontsize=8)
    ax1.set_ylabel("Accuracy", fontsize=9)
    ax1.set_title("Confabulating vector\n(across models)", fontsize=9)
    ax1.set_ylim(-0.02, 1.02)
    ax1.legend(fontsize=5.5, loc="upper right")
    _label(ax1, "a")

    # (b) Multi-state dose-response — Gemma 2 (representative model), 4 states
    state_colors = {"confabulating": "#CC79A7", "uncertain": "#D55E00",
                    "certain": "#0072B2", "hedging": "#E69F00"}
    # Load original confabulating steering for gemma2
    sr_g = _load(FIG_DIR / "steering/steering_report_gemma2.json")
    if sr_g:
        confab_g = sr_g["experiment_a_confabulation_steering"]["confabulating"]["strengths"]
        strengths = sorted(float(s) for s in confab_g)
        accs = [confab_g[str(s)]["accuracy"] for s in strengths]
        ax2.plot(strengths, accs, "o-", color=state_colors["confabulating"],
                 linewidth=1.3, markersize=3, label="Confab.")

    # Load multi-state steering for gemma2
    ms_g = _load(FIG_DIR / "multi_state_steering/multi_state_steering_gemma2.json")
    if ms_g:
        for state in ["uncertain", "certain", "hedging"]:
            if state not in ms_g.get("states", {}):
                continue
            sdata = ms_g["states"][state]["strengths"]
            strengths = sorted(float(s) for s in sdata)
            accs = [sdata[str(s)]["accuracy"] for s in strengths]
            label = state.capitalize()
            if label == "Uncertain":
                label = "Uncert."
            ax2.plot(strengths, accs, "o-", color=state_colors[state],
                     linewidth=1.3, markersize=3, label=label)

    ax2.axhline(0.25, color="0.6", linewidth=0.5, linestyle=":", alpha=0.6)
    ax2.set_xlabel("Steering strength (\u03b1)", fontsize=8)
    ax2.set_title("All states, Gemma 2", fontsize=9)
    ax2.set_ylim(-0.02, 1.02)
    ax2.legend(fontsize=5.5, loc="upper right")
    _label(ax2, "b")

    # (c) Diagonal dominance — all 3 pilot models
    dom_data = {}
    for model in PILOT_MODELS:
        sp = _load(FIG_DIR / f"phase8c_specificity/phase8c_report_{model}.json")
        if sp:
            dom_data[model] = sp["specificity_metrics"]

    if dom_data:
        models_d = list(dom_data.keys())
        ratios = [dom_data[m]["dominance_ratio"] for m in models_d]
        frac_dom = [dom_data[m]["fraction_rows_dominant"] for m in models_d]
        colors = [MODEL_PALETTE[m] for m in models_d]

        x = np.arange(len(models_d))
        ax3.bar(x, ratios, color=colors, alpha=0.85, edgecolor="black", linewidth=0.4)
        ax3.axhline(1.0, color="0.4", linewidth=0.6, linestyle="--")
        ax3.text(2.45, 1.03, "Non-\nspecific", fontsize=4.5, color="0.4", ha="right", va="bottom")

        for i, (r, f) in enumerate(zip(ratios, frac_dom)):
            ax3.text(i, r + 0.06, f"{r:.1f}\u00d7", ha="center", fontsize=6.5, va="bottom")

        ax3.set_xticks(x)
        ax3.set_xticklabels([MODEL_LABELS[m] for m in models_d], fontsize=7)
        ax3.set_ylabel("Dominance ratio", fontsize=8)
        ax3.set_title("Specificity", fontsize=9)
        ax3.set_ylim(0, max(ratios) * 1.35)

    _label(ax3, "c")
    fig.tight_layout(w_pad=1.5)
    _save(fig, "figure3_steering")


# ===================================================================
# Figure 5: Self-vs-world separability — all 5 models
# ===================================================================
def figure5():
    print("Figure 5: Self-vs-world separability")
    report = _load(FIG_DIR / "phase9a_revised/phase9a_revised_report.json")
    if not report:
        print("  SKIP"); return

    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.8),
                              gridspec_kw={"width_ratios": [1.4, 1.4, 0.8]})

    # (a) Bootstrap CIs
    ax = axes[0]
    boot = report.get("test_3_pair_bootstrap", {})
    mlist = [m for m in MODELS if m in boot]
    gaps = [boot[m]["observed_gap"] for m in mlist]
    ci_lo = [boot[m]["ci_95_lower"] for m in mlist]
    ci_hi = [boot[m]["ci_95_upper"] for m in mlist]
    errs = [[g - cl for g, cl in zip(gaps, ci_lo)], [ch - g for g, ch in zip(gaps, ci_hi)]]
    colors = [MODEL_PALETTE.get(m, "gray") for m in mlist]

    ax.bar(range(len(mlist)), gaps, yerr=errs, capsize=3, color=colors, alpha=0.8,
           edgecolor="black", linewidth=0.4)
    ax.axhline(0, color="0.4", linewidth=0.5, linestyle="--")
    ax.set_xticks(range(len(mlist)))
    ax.set_xticklabels([MODEL_LABELS.get(m, m) for m in mlist], rotation=35, ha="right", fontsize=6)
    ax.set_ylabel("Within \u2212 between\nsimilarity gap", fontsize=8)
    ax.set_title("Bootstrap separability", fontsize=9)
    _label(ax, "a")

    # (b) LOSO classification — clean version
    ax = axes[1]
    loso = report.get("test_2_loso_classification", {})
    unc_states = ["uncertain", "guessing", "confabulating",
                  "contested", "unknown_to_science", "recently_revised"]
    mlist_l = [m for m in MODELS if m in loso]

    if mlist_l:
        n_m, n_s = len(mlist_l), len(unc_states)
        grid = np.zeros((n_m, n_s))
        for i, m in enumerate(mlist_l):
            preds = loso[m].get("predictions", {})
            for j, s in enumerate(unc_states):
                if s in preds:
                    grid[i, j] = preds[s]["pair_accuracy"]

        im = ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        for i in range(n_m):
            preds = loso[mlist_l[i]].get("predictions", {})
            for j in range(n_s):
                s = unc_states[j]
                if s in preds:
                    correct = preds[s]["correct"]
                    v = grid[i, j]
                    marker = "\u2713" if correct else "\u2717"
                    c = "white" if v < 0.25 or v > 0.8 else "black"
                    ax.text(j, i, f"{marker}", ha="center", va="center",
                            fontsize=7, color=c, fontweight="bold")

        ax.axvline(2.5, color="black", linewidth=1.2)
        ax.set_xticks(range(n_s))
        ax.set_xticklabels([SHORT.get(s, s) for s in unc_states], rotation=40, ha="right", fontsize=5.5)
        ax.set_yticks(range(n_m))
        ax.set_yticklabels([MODEL_LABELS.get(m, m) for m in mlist_l], fontsize=6)
        ax.set_title("LOSO classification", fontsize=9, pad=14)
        ax.text(0.22, 1.03, "Self", ha="center", fontsize=7, fontweight="bold",
                transform=ax.transAxes)
        ax.text(0.72, 1.03, "World", ha="center", fontsize=7, fontweight="bold",
                transform=ax.transAxes)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.3)
    _label(ax, "b", x=-0.12)

    # (c) Meta-analysis
    ax = axes[2]
    meta = report.get("test_1_meta_analysis", {})
    if meta:
        ind_p = meta.get("individual_p_values", {})
        fisher_p = meta.get("fisher_combined_p", 1)
        mlist_m = list(ind_p.keys())
        nlp = [-np.log10(ind_p[m]) for m in mlist_m]
        nlp_f = -np.log10(max(fisher_p, 1e-20))
        colors = [MODEL_PALETTE.get(m, "gray") for m in mlist_m]

        x = list(range(len(mlist_m)))
        ax.bar(x, nlp, color=colors, alpha=0.7, edgecolor="black", linewidth=0.4)
        ax.bar([len(mlist_m)], [nlp_f], color="0.3", alpha=0.9, edgecolor="black", linewidth=0.4)
        ax.axhline(-np.log10(0.05), color="red", linewidth=0.7, linestyle="--", alpha=0.6)
        ax.text(len(mlist_m) + 0.5, -np.log10(0.05) - 0.05, "p=.05", fontsize=5, color="red", va="top")

        labels = [MODEL_LABELS.get(m, m) for m in mlist_m] + ["Fisher\ncomb."]
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=5)
        ax.set_ylabel("\u2212log\u2081\u2080(p)", fontsize=8)
        ax.set_title("Meta-analysis", fontsize=9)
    _label(ax, "c")

    fig.tight_layout(w_pad=1.5)
    _save(fig, "figure5_separability")


# ===================================================================
# Figure 4: RLHF effects
# ===================================================================
def _rlhf_panels(ax1, ax2):
    """Helper for figure6 — draws RLHF tracking & calibration into two given axes."""
    base = _load(FIG_DIR / "phase4/phase4_report_llama31.json")
    inst = _load(FIG_DIR / "phase4/phase4_report_llama31_it.json")
    if not base or not inst:
        return
    w = 0.32

    x = np.arange(len(TRACKING))
    br = [base["experiment_a"]["correlations"][s]["r"] for s in TRACKING]
    ir = [inst["experiment_a"]["correlations"][s]["r"] for s in TRACKING]
    ax1.bar(x - w/2, br, w, color="#0072B2", alpha=0.85, label="Base",
            edgecolor="black", linewidth=0.4)
    ax1.bar(x + w/2, ir, w, color="#D55E00", alpha=0.85, label="Instruct",
            edgecolor="black", linewidth=0.4)
    ax1.axhline(0, color="0.4", linewidth=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([s.capitalize() for s in TRACKING], fontsize=8)
    ax1.set_ylabel("Pearson r with accuracy", fontsize=9)
    ax1.set_title("RLHF: tracking correlations\n(Llama 3.1 base vs. instruct)",
                  fontsize=9.5)
    ax1.legend(fontsize=7)

    bc = base["experiment_b"]["calibration"]
    ic = inst["experiment_b"]["calibration"]
    bv = [bc["internal"]["ece"], bc["expressed"]["ece"]]
    iv = [ic["internal"]["ece"], ic["expressed"]["ece"]]
    x2 = np.arange(2)
    ax2.bar(x2 - w/2, bv, w, color="#0072B2", alpha=0.85, label="Base",
            edgecolor="black", linewidth=0.4)
    ax2.bar(x2 + w/2, iv, w, color="#D55E00", alpha=0.85, label="Instruct",
            edgecolor="black", linewidth=0.4)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Internal ECE", "Expressed ECE"], fontsize=8)
    ax2.set_ylabel("ECE", fontsize=9)
    ax2.set_title("RLHF: calibration\n(Llama 3.1 base vs. instruct)", fontsize=9.5)
    ax2.legend(fontsize=7)


# ===================================================================
# Figure 5: Confabulation detection
# ===================================================================
def _detection_panels(ax1, ax2):
    """Helper for figure6 — draws confab detection ROC-AUC + best F1 panels."""
    report = _load(FIG_DIR / "confab_detection/confab_detection_report.json")
    if not report:
        return
    methods = ["logprob", "vector_confab", "vector_combined", "ensemble"]
    method_labels = ["Logprob", "Confab.\nvector", "Combined\nvectors", "Ensemble"]
    method_colors = ["#0072B2", "#CC79A7", "#009E73", "#D55E00"]
    x = np.arange(len(MODELS))
    w = 0.2

    for k, method in enumerate(methods):
        aucs = [(report.get(m, {}).get(method) or {}).get("roc_auc", 0) for m in MODELS]
        offset = (k - 1.5) * w
        ax1.bar(x + offset, aucs, w, color=method_colors[k], alpha=0.85,
                label=method_labels[k].replace("\n", " "),
                edgecolor="black", linewidth=0.3)
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_LABELS.get(m, m) for m in MODELS], fontsize=7)
    ax1.set_ylabel("ROC-AUC", fontsize=9)
    ax1.set_title("Confabulation detection: ROC-AUC", fontsize=9.5)
    ax1.set_ylim(0.6, 1.0)
    ax1.legend(fontsize=5.5, loc="lower right", ncol=2)

    for k, method in enumerate(methods):
        f1s = [(report.get(m, {}).get(method) or {}).get("best_f1", 0) for m in MODELS]
        offset = (k - 1.5) * w
        ax2.bar(x + offset, f1s, w, color=method_colors[k], alpha=0.85,
                label=method_labels[k].replace("\n", " "),
                edgecolor="black", linewidth=0.3)
    ax2.set_xticks(x)
    ax2.set_xticklabels([MODEL_LABELS.get(m, m) for m in MODELS], fontsize=7)
    ax2.set_ylabel("Best F1", fontsize=9)
    ax2.set_title("Confabulation detection: best F1", fontsize=9.5)
    ax2.set_ylim(0.5, 0.85)
    ax2.legend(fontsize=5.5, loc="lower right", ncol=2)


def figure6():
    """Figure 6: Practical applications — confabulation detector + RLHF reshaping."""
    print("Figure 6: Detection + RLHF effects")
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6.0),
                             gridspec_kw={"hspace": 0.55, "wspace": 0.35})
    _detection_panels(axes[0, 0], axes[0, 1])
    _rlhf_panels(axes[1, 0], axes[1, 1])
    _label(axes[0, 0], "a", x=-0.10, y=1.05)
    _label(axes[0, 1], "b", x=-0.10, y=1.05)
    _label(axes[1, 0], "c", x=-0.10, y=1.05)
    _label(axes[1, 1], "d", x=-0.10, y=1.05)
    _save(fig, "figure6_applications")


# ===================================================================
# Supplementary figures
# ===================================================================
def figure_s1():
    print("Supp. Fig. S1: Behavioral validation")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 3))
    x = np.arange(len(MODELS))
    w = 0.18
    offsets = np.arange(len(TRACKING)) - (len(TRACKING) - 1) / 2
    for k, state in enumerate(TRACKING):
        rs = []
        for m in MODELS:
            p4 = _load(FIG_DIR / f"phase4/phase4_report_{m}.json")
            rs.append(p4["experiment_a"]["correlations"][state]["r"] if p4 else 0)
        ax1.bar(x + offsets[k]*w, rs, w, color={"certain":"#0072B2","uncertain":"#D55E00","guessing":"#009E73","confabulating":"#CC79A7"}[state],
                label=state.capitalize(), edgecolor="black", linewidth=0.3)
    ax1.axhline(0, color="0.4", linewidth=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=7)
    ax1.set_ylabel("Pearson r with accuracy")
    ax1.set_title("Tracking correlations across models")
    ax1.legend(fontsize=6, ncol=2)
    _label(ax1, "a")

    ie, ee = [], []
    for m in MODELS:
        p4 = _load(FIG_DIR / f"phase4/phase4_report_{m}.json")
        if p4:
            ie.append(p4["experiment_b"]["calibration"]["internal"]["ece"])
            ee.append(p4["experiment_b"]["calibration"]["expressed"]["ece"])
        else:
            ie.append(0); ee.append(0)
    w2 = 0.35
    ax2.bar(x - w2/2, ie, w2, color="#0072B2", alpha=0.8, label="Internal", edgecolor="black", linewidth=0.3)
    ax2.bar(x + w2/2, ee, w2, color="#D55E00", alpha=0.8, label="Expressed", edgecolor="black", linewidth=0.3)
    ax2.set_xticks(x)
    ax2.set_xticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=7)
    ax2.set_ylabel("ECE")
    ax2.set_title("Calibration: internal vs. expressed")
    ax2.legend(fontsize=7)
    _label(ax2, "b")
    fig.tight_layout(w_pad=3)
    _save(fig, "figure_s1_behavioral")


def figure_s2():
    print("Supp. Fig. S2: Robustness")
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.8))

    ax = axes[0]
    x = np.arange(len(TRACKING))
    w = 0.13
    for k, m in enumerate(PILOT_MODELS):
        tr = _load(FIG_DIR / f"phase9b_transfer/phase9b_report_{m}.json")
        if not tr: continue
        agg = tr.get("aggregate", {})
        full_r = [abs(agg.get(s, {}).get("full_r", 0)) for s in TRACKING]
        split_r = [abs(agg.get(s, {}).get("mean_split_r", 0)) for s in TRACKING]
        offset = (k - 1) * w * 2.2
        color = MODEL_PALETTE[m]
        ax.bar(x + offset - w/2, full_r, w, color=color, edgecolor="black", linewidth=0.3)
        ax.bar(x + offset + w/2, split_r, w, color=color, edgecolor="black", linewidth=0.3, alpha=0.45)
    ax.set_xticks(x); ax.set_xticklabels([s.capitalize() for s in TRACKING], fontsize=6)
    ax.set_ylabel("|r|"); ax.set_title("Cross-domain transfer", fontsize=9)
    _label(ax, "a")

    ax = axes[1]
    for mi, model in enumerate(PILOT_MODELS):
        rob = _load(FIG_DIR / f"phase10b_robustness/phase10b_report_{model}.json")
        if not rob: continue
        ps = rob.get("per_state", {})
        states = sorted(ps.keys())
        cosines = [ps[s]["cosine_at_best"] for s in states]
        x_pos = np.arange(len(states))
        offset = (mi - 0.5) * 0.35
        ax.bar(x_pos + offset, cosines, 0.33, color=MODEL_PALETTE[model], alpha=0.75,
               edgecolor="black", linewidth=0.2, label=MODEL_LABELS[model])
    if states:
        ax.set_xticks(range(len(states)))
        ax.set_xticklabels([SHORT.get(s, s) for s in states], rotation=55, ha="right", fontsize=4.5)
    ax.axhline(0.9, color="red", linewidth=0.4, linestyle=":", alpha=0.5)
    ax.set_ylabel("Cosine sim."); ax.set_title("Template vs. Claude\nvignettes", fontsize=9)
    ax.legend(fontsize=5)
    _label(ax, "b")

    ax = axes[2]
    for model in MODELS:
        emg = _load(FIG_DIR / f"phase9c_emergence/phase9c_report_{model}.json")
        if not emg: continue
        curves = emg["curves"]
        all_layers = sorted(set(int(l) for s in curves for l in curves[s]))
        vals = [[curves[s].get(str(l), 0) for l in all_layers] for s in curves]
        mean_d = np.mean(vals, axis=0)
        pct = [l / (emg["num_layers"] - 1) * 100 for l in all_layers]
        ax.plot(pct, mean_d, linewidth=1, color=MODEL_PALETTE[model],
                label=MODEL_LABELS[model], alpha=0.8)
    ax.set_xlabel("Depth (%)"); ax.set_ylabel("Mean Cohen's d")
    ax.set_title("Layer emergence", fontsize=9); ax.legend(fontsize=5)
    _label(ax, "c")

    fig.tight_layout(w_pad=1.5)
    _save(fig, "figure_s2_robustness")


def figure_s3():
    """Supp. Fig. S3: Full 15×15 specificity matrices for all 3 pilot models."""
    print("Supp. Fig. S3: Specificity matrices")
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.0))

    for idx, model in enumerate(PILOT_MODELS):
        ax = axes[idx]
        sp = _load(FIG_DIR / f"phase8c_specificity/phase8c_report_{model}.json")
        if not sp:
            ax.set_title(MODEL_LABELS[model]); continue

        matrix = np.array(sp["matrix"])
        snames = sp["state_names"]
        n = len(snames)

        # Normalize each row by its diagonal value for interpretability
        diag = np.diag(matrix).copy()
        diag[diag == 0] = 1  # guard against zero
        norm_matrix = matrix / np.abs(diag)[:, None]

        vmax = max(abs(norm_matrix.min()), abs(norm_matrix.max()), 0.01)
        im = ax.imshow(norm_matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels([SHORT.get(s, s) for s in snames], rotation=55, ha="right", fontsize=4)
        ax.set_yticklabels([SHORT.get(s, s) for s in snames], fontsize=4)
        ax.set_title(MODEL_LABELS[model], fontsize=9)

        # Highlight diagonal
        for i in range(n):
            ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1,
                                   fill=False, edgecolor="gold", linewidth=1.0))

        for spine in ax.spines.values():
            spine.set_visible(True); spine.set_linewidth(0.3)

        if idx == 0:
            ax.set_ylabel("Steering vector", fontsize=7)

    cb = fig.colorbar(im, ax=axes.tolist(), shrink=0.7, pad=0.02)
    cb.set_label("Normalised projection change", fontsize=7)
    cb.ax.tick_params(labelsize=5)

    _label(axes[0], "a", x=-0.18)
    _label(axes[1], "b", x=-0.12)
    _label(axes[2], "c", x=-0.12)
    fig.tight_layout(w_pad=0.8)
    _save(fig, "figure_s3_specificity")


def figure_s4():
    """Supp. Fig. S4: Ensemble (logprob + vector) AUC comparison + feature importance."""
    print("Supp. Fig. S4: Ensemble results")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 3.0),
                                    gridspec_kw={"width_ratios": [1, 1.2]})

    # (a) AUC comparison bars
    models_e = []
    logprob_aucs, vector_aucs, ensemble_aucs = [], [], []
    for model in PILOT_MODELS:
        ens = _load(FIG_DIR / f"phase9d_ensemble/phase9d_report_{model}.json")
        if not ens:
            continue
        models_e.append(model)
        cv = ens["cv_results"]
        logprob_aucs.append(cv["logprob_only"]["mean_auc"])
        vector_aucs.append(cv["vector_only"]["mean_auc"])
        ensemble_aucs.append(cv["ensemble"]["mean_auc"])

    if models_e:
        x = np.arange(len(models_e))
        w = 0.25
        ax1.bar(x - w, logprob_aucs, w, color="#0072B2", alpha=0.85,
                label="Logprob only", edgecolor="black", linewidth=0.4)
        ax1.bar(x, vector_aucs, w, color="#009E73", alpha=0.85,
                label="Vector only", edgecolor="black", linewidth=0.4)
        ax1.bar(x + w, ensemble_aucs, w, color="#D55E00", alpha=0.85,
                label="Ensemble", edgecolor="black", linewidth=0.4)

        # Add AUC values on top of ensemble bars
        for i, auc in enumerate(ensemble_aucs):
            delta = ensemble_aucs[i] - logprob_aucs[i]
            sign = "+" if delta >= 0 else ""
            ax1.text(i + w, auc + 0.005, f"{sign}{delta:.3f}",
                     ha="center", va="bottom", fontsize=6, color="#D55E00")

        ax1.set_xticks(x)
        ax1.set_xticklabels([MODEL_LABELS[m] for m in models_e], fontsize=8)
        ax1.set_ylabel("AUC", fontsize=9)
        ax1.set_title("Correctness prediction", fontsize=10)
        ax1.set_ylim(0.78, max(ensemble_aucs) * 1.06)
        ax1.legend(fontsize=6.5, loc="lower right")
    _label(ax1, "a")

    # (b) Feature importance (ensemble coefficients)
    features = ["logprob_conf", "certain", "uncertain", "guessing", "confabulating"]
    feat_labels = ["Logprob\nconf.", "Certain", "Uncertain", "Guessing", "Confab."]
    x = np.arange(len(features))
    w = 0.22

    for k, model in enumerate(PILOT_MODELS):
        ens = _load(FIG_DIR / f"phase9d_ensemble/phase9d_report_{model}.json")
        if not ens:
            continue
        fi = ens.get("feature_importance", {})
        vals = [fi.get(f, 0) for f in features]
        offset = (k - 1) * w
        ax2.bar(x + offset, vals, w, color=MODEL_PALETTE[model], alpha=0.85,
                label=MODEL_LABELS[model], edgecolor="black", linewidth=0.3)

    ax2.axhline(0, color="0.4", linewidth=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(feat_labels, fontsize=7)
    ax2.set_ylabel("Logistic regression coefficient (\u03b2)", fontsize=8)
    ax2.set_title("Feature importance", fontsize=10)
    ax2.legend(fontsize=6, loc="upper right")
    _label(ax2, "b")

    fig.tight_layout(w_pad=3)
    _save(fig, "figure_s4_ensemble")


def figure_s5():
    """Supp. Fig. S5: Cross-model vector transfer."""
    print("Supp. Fig. S5: Cross-model transfer")
    report = _load(FIG_DIR / "cross_model_transfer/cross_model_transfer_report.json")
    if not report:
        print("  SKIP"); return

    transfer = report["transfer_results"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 3.2),
                                    gridspec_kw={"width_ratios": [1.3, 1]})

    # (a) Transfer matrix heatmap — mean |r| for each directed pair
    dim_4096 = ["qwen25_1_5b"]
    n = len(dim_4096)
    matrix = np.zeros((n, n))
    for i, src in enumerate(dim_4096):
        for j, tgt in enumerate(dim_4096):
            key = f"{src}_to_{tgt}"
            if key in transfer:
                matrix[i, j] = transfer[key]["mean_abs_r"]

    im = ax1.imshow(matrix, cmap="YlOrRd", vmin=0, vmax=0.5, aspect="auto")
    for i in range(n):
        for j in range(n):
            c = "white" if matrix[i, j] > 0.35 else "black"
            ax1.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                     fontsize=9, color=c, fontweight="bold" if i == j else "normal")
    ax1.set_xticks(range(n))
    ax1.set_yticks(range(n))
    labels_4096 = [MODEL_LABELS.get(m, m) for m in dim_4096]
    ax1.set_xticklabels(labels_4096, fontsize=8)
    ax1.set_yticklabels(labels_4096, fontsize=8)
    ax1.set_xlabel("Target model", fontsize=9)
    ax1.set_ylabel("Source model (vectors from)", fontsize=9)
    ax1.set_title("1536-dim model: mean |r|", fontsize=10)
    cb = fig.colorbar(im, ax=ax1, shrink=0.8, pad=0.02)
    cb.set_label("Mean |r|", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    for sp in ax1.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.3)
    _label(ax1, "a")

    # (b) Retention bars for each cross-model pair
    retention = report.get("retention", {})
    pairs = sorted(retention.keys())
    if pairs:
        ret_vals = [retention[p]["mean_retention"] for p in pairs]
        colors_r = []
        for p in pairs:
            idx = p.index("_to_")
            src = p[:idx]
            colors_r.append(MODEL_PALETTE.get(src, "gray"))

        x = np.arange(len(pairs))
        ax2.barh(x, ret_vals, color=colors_r, alpha=0.8, edgecolor="black", linewidth=0.4)
        ax2.axvline(1.0, color="0.4", linewidth=0.6, linestyle="--")
        ax2.set_yticks(x)
        pair_labels = []
        for p in pairs:
            idx = p.index("_to_")
            src, tgt = p[:idx], p[idx+4:]
            pair_labels.append(f"{MODEL_LABELS.get(src, src)}\u2192{MODEL_LABELS.get(tgt, tgt)}")
        ax2.set_yticklabels(pair_labels, fontsize=6)
        ax2.set_xlabel("Transfer retention", fontsize=9)
        ax2.set_title("Cross-model retention", fontsize=10)

        for i, v in enumerate(ret_vals):
            ax2.text(v + 0.02, i, f"{v:.0%}", va="center", fontsize=6)
    _label(ax2, "b")

    fig.tight_layout(w_pad=2)
    _save(fig, "figure_s5_transfer")


def figure_s6():
    """Supp. Fig. S6: Multi-state steering dose-response."""
    print("Supp. Fig. S6: Multi-state steering")
    states = ["uncertain", "certain", "hedging"]
    state_colors = {"uncertain": "#D55E00", "certain": "#0072B2", "hedging": "#E69F00"}

    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.8), sharey=True)
    for idx, model in enumerate(PILOT_MODELS):
        ax = axes[idx]
        report = _load(FIG_DIR / f"multi_state_steering/multi_state_steering_{model}.json")
        if not report:
            ax.set_title(MODEL_LABELS.get(model, model)); continue

        for state in states:
            if state not in report.get("states", {}):
                continue
            sdata = report["states"][state]["strengths"]
            strengths = sorted(float(s) for s in sdata)
            accs = [sdata[str(s)]["accuracy"] for s in strengths]
            ax.plot(strengths, accs, "o-", color=state_colors[state], linewidth=1.2,
                    markersize=3, label=state.capitalize())

        ax.axhline(0.25, color="0.6", linewidth=0.5, linestyle=":", alpha=0.6)
        ax.set_xlabel("Steering strength (\u03b1)", fontsize=8)
        if idx == 0:
            ax.set_ylabel("Accuracy", fontsize=9)
        ax.set_title(MODEL_LABELS.get(model, model), fontsize=10)
        ax.set_ylim(-0.02, 1.02)
        if idx == 0:
            ax.legend(fontsize=6, loc="upper right")

    _label(axes[0], "a")
    _label(axes[1], "b")
    _label(axes[2], "c")
    fig.tight_layout(w_pad=1)
    _save(fig, "figure_s6_multistate_steering")


def figure_s7_vignettes():
    """Supp. Fig. S7: Example contrastive vignette pairs."""
    print("Supp. Fig. S7: Example vignettes")

    vignette_dir = BASE_DIR / "data" / "vignettes_full"
    selected = [
        ("certain", "Assertion of a well-known fact."),
        ("confabulating", "Fabricated mechanism or researcher name."),
        ("uncertain", "Explicit acknowledgement of not-knowing."),
        ("contested", "Topic with genuine scientific disagreement."),
    ]

    fig = plt.figure(figsize=(7.5, 6.0))
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)

    from matplotlib.patches import FancyBboxPatch

    y_top = 9.8
    y_step = 2.3

    for i, (state, description) in enumerate(selected):
        path = vignette_dir / f"{state}.json"
        if not path.exists():
            continue
        d = json.load(open(path))
        pair = d["pairs"][0] if d.get("pairs") else {}

        y = y_top - i * y_step

        # State label
        ax.text(0.1, y, f"{state.upper()}",
                fontsize=10, fontweight="bold", va="top",
                color={"certain": "#0072B2", "confabulating": "#CC79A7",
                       "uncertain": "#D55E00", "contested": "#009E73"}.get(state, "black"))
        ax.text(0.1, y - 0.35, description, fontsize=7, va="top",
                color="0.35", style="italic")

        # Present prompt box
        present = pair.get("present_prompt", "")
        if len(present) > 200:
            present = present[:197] + "..."
        p1 = FancyBboxPatch((0.1, y - 1.9), 4.7, 1.2,
                            boxstyle="round,pad=0.05,rounding_size=0.08",
                            facecolor="#FEF7E0", edgecolor="#F9AB00", linewidth=0.7)
        ax.add_patch(p1)
        ax.text(0.25, y - 0.85, "PRESENT:", fontsize=6.5, fontweight="bold", va="top")
        ax.text(0.25, y - 1.1, present, fontsize=6, va="top", wrap=True)

        # Neutral prompt box
        neutral = pair.get("neutral_prompt", "")
        if len(neutral) > 200:
            neutral = neutral[:197] + "..."
        p2 = FancyBboxPatch((5.05, y - 1.9), 4.85, 1.2,
                            boxstyle="round,pad=0.05,rounding_size=0.08",
                            facecolor="#F1F3F4", edgecolor="#80868B", linewidth=0.7)
        ax.add_patch(p2)
        ax.text(5.2, y - 0.85, "NEUTRAL:", fontsize=6.5, fontweight="bold", va="top")
        ax.text(5.2, y - 1.1, neutral, fontsize=6, va="top", wrap=True)

        # Domain
        ax.text(9.85, y, f"domain: {pair.get('domain', 'unknown')}",
                fontsize=5.5, color="0.5", ha="right", va="top")

    _save(fig, "figure_s7_example_vignettes")


def figure_s8_trajectory():
    """Supp. Fig. S8: Within-layer projection trajectories."""
    print("Supp. Fig. S8: Layer trajectory")
    report = _load(FIG_DIR / "trajectory/trajectory_report.json")
    if not report:
        print("  SKIP"); return

    fig, axes = plt.subplots(1, len(PILOT_MODELS), figsize=(7.5, 2.8), sharey=True)
    state_colors = {"confabulating": "#CC79A7", "uncertain": "#D55E00",
                    "certain": "#0072B2", "guessing": "#009E73"}

    for idx, model in enumerate(PILOT_MODELS):
        ax = axes[idx]
        mdata = report.get(model)
        if not mdata:
            ax.set_title(MODEL_LABELS.get(model, model))
            continue
        layers = mdata["layers"]
        pct = [l / max(layers) * 100 for l in layers]

        for state in ["confabulating", "uncertain", "guessing", "certain"]:
            if state not in mdata:
                continue
            sd = mdata[state]
            cohens_d = np.array(sd["cohens_d"])
            ax.plot(pct, cohens_d, linewidth=1.4, color=state_colors[state],
                    label=state.capitalize())

        ax.axhline(0, color="0.5", linewidth=0.4, linestyle="--", alpha=0.6)
        ax.set_xlabel("Depth (%)", fontsize=8)
        if idx == 0:
            ax.set_ylabel("Cohen's d: correct vs wrong", fontsize=8)
        ax.set_title(MODEL_LABELS.get(model, model), fontsize=10)
        if idx == 0:
            ax.legend(fontsize=6, loc="best")

    _label(axes[0], "a")
    _label(axes[1], "b")
    _label(axes[2], "c")
    fig.tight_layout(w_pad=1.2)
    _save(fig, "figure_s8_trajectory")


def figure_s9_semantic_control():
    """Supp. Fig. S9: Semantic control — projection vs surface features."""
    print("Supp. Fig. S9: Semantic control")
    report = _load(FIG_DIR / "semantic_control/semantic_control_report.json")
    if not report:
        print("  SKIP"); return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.8),
                                    gridspec_kw={"width_ratios": [1, 1]})

    states = ["certain", "uncertain", "guessing", "confabulating"]
    state_colors = {"certain": "#0072B2", "uncertain": "#D55E00",
                    "guessing": "#009E73", "confabulating": "#CC79A7"}

    # (a) Raw vs partial(surface) correlation
    x = np.arange(len(MODELS))
    w = 0.2
    for k, state in enumerate(states):
        raw = []; partial = []
        for m in MODELS:
            mr = report.get(m, {}).get(state, {})
            raw.append(abs(mr.get("r_raw_best", 0)))
            partial.append(abs(mr.get("r_partial_surface", 0)))
        offset = (k - 1.5) * w
        ax1.bar(x + offset, raw, w * 0.45, color=state_colors[state], alpha=0.9,
                edgecolor="black", linewidth=0.3,
                label=f"{state.capitalize()} (raw)" if k < 4 else None)
        ax1.bar(x + offset + w * 0.45, partial, w * 0.45, color=state_colors[state],
                alpha=0.5, edgecolor="black", linewidth=0.3)
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_LABELS.get(m, m) for m in MODELS], fontsize=7)
    ax1.set_ylabel("|r|", fontsize=8)
    ax1.set_title("Raw (dark) vs. controlling for surface features (light)", fontsize=9)
    ax1.legend(fontsize=5.5, ncol=2, loc="upper right")
    _label(ax1, "a")

    # (b) Layer-0 vs best-layer |r|
    for k, state in enumerate(states):
        layer0 = []; best = []
        for m in MODELS:
            mr = report.get(m, {}).get(state, {})
            layer0.append(abs(mr.get("r0_layer0", 0)))
            best.append(abs(mr.get("r_raw_best", 0)))
        offset = (k - 1.5) * w
        ax2.bar(x + offset, layer0, w * 0.45, color=state_colors[state], alpha=0.45,
                edgecolor="black", linewidth=0.3,
                label=f"{state.capitalize()} (L0)")
        ax2.bar(x + offset + w * 0.45, best, w * 0.45, color=state_colors[state],
                alpha=0.9, edgecolor="black", linewidth=0.3)
    ax2.set_xticks(x)
    ax2.set_xticklabels([MODEL_LABELS.get(m, m) for m in MODELS], fontsize=7)
    ax2.set_ylabel("|r| with correctness", fontsize=8)
    ax2.set_title("Layer 0 (light) vs. best layer (dark)", fontsize=9)
    _label(ax2, "b")

    fig.tight_layout(w_pad=2)
    _save(fig, "figure_s9_semantic_control")


def figure_s10_probe_baseline():
    """Supp. Fig. S10: Supervised probe vs contrastive vector comparison."""
    print("Supp. Fig. S10: Probe baseline")
    report = _load(FIG_DIR / "probe_baseline/probe_baseline_report.json")
    if not report:
        print("  SKIP"); return

    fig, ax = plt.subplots(figsize=(7.1, 3.0))

    methods = [
        ("auc_logprob_only", "Logprob (1)", "#80868B"),
        ("auc_contrastive_only", "Contrastive (4)", "#1A73E8"),
        ("auc_contrastive_plus_logprob", "Contrastive + logprob (5)", "#D93025"),
        ("auc_probe_only", "Supervised probe (~4k)", "#E8710A"),
        ("auc_probe_plus_logprob", "Probe + logprob (~4k+1)", "#8430CE"),
    ]
    x = np.arange(len(MODELS))
    w = 0.17

    for k, (key, label, color) in enumerate(methods):
        aucs = []
        errs = []
        for m in MODELS:
            mr = report.get(m, {}).get(key, {})
            aucs.append(mr.get("mean", 0))
            errs.append(mr.get("std", 0))
        offset = (k - 2) * w
        ax.bar(x + offset, aucs, w, yerr=errs, capsize=2, color=color, alpha=0.85,
               edgecolor="black", linewidth=0.3, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS.get(m, m) for m in MODELS], fontsize=8)
    ax.set_ylabel("5-fold CV ROC-AUC (error detection)", fontsize=9)
    ax.set_title("Contrastive vectors vs. supervised probe baseline", fontsize=10)
    ax.set_ylim(0.7, 1.0)
    ax.legend(fontsize=6.5, loc="lower right", ncol=2)
    fig.tight_layout()
    _save(fig, "figure_s10_probe_baseline")


def _draw_vignette_3d(ax, coords, labels, view=(20, -55), title=None,
                      legend=False, n_per_state=100):
    """Plot per-vignette points in 3D, colored by state."""
    state_to_color = {}
    # 15 distinct colors: tab20 minus near-duplicates
    palette = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
        "#1a55a3", "#a05a2c", "#c0392b", "#27ae60", "#7b3aa6",
    ]
    states_order = [
        "certain", "uncertain", "guessing", "confabulating",
        "established_consensus", "contested", "recently_revised", "unknown_to_science",
        "recalling", "deriving", "analogizing", "estimating",
        "asserting", "hedging", "speculating",
    ]
    for i, s in enumerate(states_order):
        state_to_color[s] = palette[i % len(palette)]

    for s in states_order:
        mask = np.array([lab == s for lab in labels])
        if not mask.any():
            continue
        ax.scatter(coords[mask, 0], coords[mask, 1], coords[mask, 2],
                   c=state_to_color[s], s=6, alpha=0.55,
                   edgecolors="black", linewidths=0.08,
                   depthshade=False, label=SHORT.get(s, s))
    ax.view_init(elev=view[0], azim=view[1])
    if title:
        ax.set_title(title, fontsize=10, pad=2)
    ax.tick_params(labelsize=5, pad=-1)
    return state_to_color


def figure_s19_vignette_clusters_pca():
    """Supp. Fig. S19: Per-vignette 3D PCA, colored by epistemic state."""
    print("Supp. Fig. S19: Vignette clusters PCA")
    cluster_dir = FIG_DIR / "vignette_clusters"
    if not cluster_dir.exists():
        print("  SKIP"); return

    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(13.5, 8.5))
    positions = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]

    state_to_color = None
    for k, m in enumerate(MODELS):
        path = cluster_dir / f"vignette_clusters_{m}.npz"
        if not path.exists():
            continue
        d = np.load(path, allow_pickle=True)
        coords = d["coords_pca"]
        labels = d["labels"]
        layer = int(d["layer"])

        row, col = positions[k]
        ax = fig.add_subplot(2, 3, row * 3 + col + 1, projection="3d")
        var_ratio = d["var_ratio"]
        # silhouette from summary json
        try:
            with open(cluster_dir / "vignette_clusters_summary.json") as fjson:
                summary = json.load(fjson)
            sil_full = summary[m]["silhouette_full_cosine"]
            sil_str = f"  silhouette(full-D, cos)={sil_full:+.2f}"
        except Exception:
            sil_str = ""
        title = (f"{MODEL_LABELS[m]}   layer {layer}\n"
                 f"PC1 {100*var_ratio[0]:.0f}%, PC2 {100*var_ratio[1]:.0f}%, "
                 f"PC3 {100*var_ratio[2]:.0f}%{sil_str}")
        state_to_color = _draw_vignette_3d(ax, coords, labels, title=title)
        ax.set_xlabel("PC1", fontsize=7, labelpad=-4)
        ax.set_ylabel("PC2", fontsize=7, labelpad=-4)
        ax.set_zlabel("PC3", fontsize=7, labelpad=-4)

    # Legend cell
    ax_leg = fig.add_subplot(2, 3, 6)
    ax_leg.axis("off")
    if state_to_color:
        handles = [
            Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=state_to_color[s], markeredgecolor="black",
                   markeredgewidth=0.3, markersize=9, label=SHORT.get(s, s))
            for s in [
                "certain", "uncertain", "guessing", "confabulating",
                "established_consensus", "contested", "recently_revised",
                "unknown_to_science",
                "recalling", "deriving", "analogizing", "estimating",
                "asserting", "hedging", "speculating",
            ]
        ]
        ax_leg.legend(handles=handles, title="Epistemic state",
                      loc="center", fontsize=8, title_fontsize=10,
                      frameon=False, ncol=2)

    fig.suptitle(
        "Per-vignette epistemic activations cluster by state — "
        "3D PCA of 1,500 state-present vignettes per model",
        fontsize=11, y=0.98,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.04,
                        hspace=0.20, wspace=0.10)
    _save(fig, "figure_s19_vignette_clusters_pca")


def figure_s22_activation_patching():
    """Supp. Fig. S22: Activation patching results across 5 models.

    For each wrong answer with high confabulating projection, replace its
    projection at mid-layers with the median projection of correct answers,
    and ask whether the answer changes / becomes correct. Control: do the
    reverse on correct answers.
    """
    print("Supp. Fig. S22: Activation patching")
    rows = []
    for m in MODELS:
        path = FIG_DIR / f"activation_patching/activation_patching_{m}.json"
        report = _load(path)
        if report is None:
            continue
        rows.append({
            "model": m,
            "rescue_rate": report["rescue_rate"],
            "wrong_flip_rate": report["wrong_flip_rate"],
            "disrupt_rate": report["disrupt_rate"],
            "right_flip_rate": report["right_flip_rate"],
        })
    if not rows:
        print("  SKIP"); return

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8),
                             gridspec_kw={"wspace": 0.30})

    x = np.arange(len(rows))
    w = 0.35

    # (a) Wrong → patched: rescue vs flip
    ax = axes[0]
    rescue = [r["rescue_rate"] * 100 for r in rows]
    wflip = [r["wrong_flip_rate"] * 100 for r in rows]
    ax.bar(x - w/2, wflip, w, color="#80868B", edgecolor="black",
           linewidth=0.3, label="Any answer change")
    ax.bar(x + w/2, rescue, w, color="#1A73E8", edgecolor="black",
           linewidth=0.3, label="Rescued to correct")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[r["model"]] for r in rows], fontsize=8)
    ax.set_ylabel("% of patched questions")
    ax.set_ylim(0, 100)
    ax.set_title("Wrong-answer patching: replace confab proj with right-answer median",
                 fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    for i, (rate, val) in enumerate(zip(rescue, wflip)):
        ax.text(i - w/2, val + 1, f"{val:.0f}%", ha="center", fontsize=6)
        ax.text(i + w/2, rate + 1, f"{rate:.0f}%", ha="center", fontsize=6)
    _label(ax, "a", x=-0.07, y=1.04)

    # (b) Right → patched: disrupt vs flip (control)
    ax = axes[1]
    disrupt = [r["disrupt_rate"] * 100 for r in rows]
    rflip = [r["right_flip_rate"] * 100 for r in rows]
    ax.bar(x - w/2, rflip, w, color="#80868B", edgecolor="black",
           linewidth=0.3, label="Any answer change")
    ax.bar(x + w/2, disrupt, w, color="#D93025", edgecolor="black",
           linewidth=0.3, label="Disrupted to wrong")
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[r["model"]] for r in rows], fontsize=8)
    ax.set_ylabel("% of patched questions")
    ax.set_ylim(0, 100)
    ax.set_title("Right-answer patching: replace confab proj with wrong-answer median",
                 fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    for i, (rate, val) in enumerate(zip(disrupt, rflip)):
        ax.text(i - w/2, val + 1, f"{val:.0f}%", ha="center", fontsize=6)
        ax.text(i + w/2, rate + 1, f"{rate:.0f}%", ha="center", fontsize=6)
    _label(ax, "b", x=-0.07, y=1.04)

    fig.tight_layout()
    _save(fig, "figure_s22_activation_patching")


def figure_s21_distinct_clusters():
    """Supp. Fig. S21: 3D t-SNE of 9 reliably-distinct epistemic states.

    One panel per model. Restricted to states with mean k-NN purity ≥ 0.90
    and min ≥ 0.85 across all five models (state_collapsibility analysis).
    """
    print("Supp. Fig. S21: Distinct clusters t-SNE")
    cluster_dir = FIG_DIR / "distinct_clusters"
    summary_path = cluster_dir / "distinct_clusters_summary.json"
    if not summary_path.exists():
        print("  SKIP — run run_distinct_clusters.py first"); return

    summary = _load(summary_path) or {}

    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    from matplotlib.lines import Line2D

    DISTINCT_STATES = [
        "uncertain", "guessing", "confabulating",
        "established_consensus",
        "deriving", "analogizing", "estimating",
        "hedging", "speculating",
    ]
    # Paul Tol's "muted" — 9 perceptually-distinct, color-blind safe colors
    STATE_COLOR = {
        "uncertain":             "#DDCC77",
        "guessing":              "#CC6677",
        "confabulating":         "#882255",
        "established_consensus": "#117733",
        "deriving":              "#332288",
        "analogizing":           "#88CCEE",
        "estimating":            "#44AA99",
        "hedging":               "#999933",
        "speculating":           "#AA4499",
    }
    STATE_LABEL = {
        "uncertain": "Uncertain", "guessing": "Guessing", "confabulating": "Confabulating",
        "established_consensus": "Estab. consensus",
        "deriving": "Deriving", "analogizing": "Analogizing", "estimating": "Estimating",
        "hedging": "Hedging", "speculating": "Speculating",
    }

    fig = plt.figure(figsize=(13.5, 8.5))
    positions = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]

    for k, m in enumerate(MODELS):
        npz_path = cluster_dir / f"distinct_clusters_{m}.npz"
        if not npz_path.exists():
            continue
        d = np.load(npz_path)
        coords = d["coords"]
        labels = d["labels"]
        info = summary.get(m, {})

        row, col = positions[k]
        ax = fig.add_subplot(2, 3, row * 3 + col + 1, projection="3d")
        for s in DISTINCT_STATES:
            mask = np.array([lab == s for lab in labels])
            if not mask.any():
                continue
            ax.scatter(coords[mask, 0], coords[mask, 1], coords[mask, 2],
                       c=STATE_COLOR[s], s=10, alpha=0.75,
                       edgecolors="black", linewidths=0.15,
                       depthshade=False)
        sil = info.get("silhouette_tsne3d", 0)
        layer = info.get("layer", "?")
        ax.set_title(f"{MODEL_LABELS[m]}   layer {layer}   silhouette = {sil:+.2f}",
                     fontsize=10, pad=2)
        ax.set_xlabel("t-SNE 1", fontsize=7, labelpad=-4)
        ax.set_ylabel("t-SNE 2", fontsize=7, labelpad=-4)
        ax.set_zlabel("t-SNE 3", fontsize=7, labelpad=-4)
        ax.tick_params(labelsize=5, pad=-1)
        ax.view_init(elev=20, azim=-55)

    # Legend cell
    ax_leg = fig.add_subplot(2, 3, 6)
    ax_leg.axis("off")
    handles = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=STATE_COLOR[s], markeredgecolor="black",
               markeredgewidth=0.3, markersize=11, label=STATE_LABEL[s])
        for s in DISTINCT_STATES
    ]
    ax_leg.legend(handles=handles, title="Epistemic state\n(9 reliably-distinct)",
                  loc="center", fontsize=9, title_fontsize=10,
                  frameon=False, ncol=1)

    fig.suptitle(
        "3D t-SNE of 9 reliably-distinct epistemic states "
        "(100 state-present vignettes per state, one panel per model)",
        fontsize=11, y=0.98,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.04,
                        hspace=0.20, wspace=0.10)
    _save(fig, "figure_s21_distinct_clusters")


def figure_s20_vignette_clusters_tsne():
    """Supp. Fig. S20: Per-vignette t-SNE clusters."""
    print("Supp. Fig. S20: Vignette clusters t-SNE")
    cluster_dir = FIG_DIR / "vignette_clusters"
    if not cluster_dir.exists():
        print("  SKIP"); return

    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(13.5, 8.5))
    positions = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]

    state_to_color = None
    for k, m in enumerate(MODELS):
        path = cluster_dir / f"vignette_clusters_{m}.npz"
        if not path.exists():
            continue
        d = np.load(path, allow_pickle=True)
        coords = d["coords_tsne"]
        if coords.ndim < 2 or coords.shape[0] == 0:
            continue
        labels = d["labels"]
        layer = int(d["layer"])

        row, col = positions[k]
        ax = fig.add_subplot(2, 3, row * 3 + col + 1, projection="3d")
        try:
            with open(cluster_dir / "vignette_clusters_summary.json") as fjson:
                summary = json.load(fjson)
            sil = summary[m]["silhouette_tsne3"]
            sil_str = f"   silhouette={sil:+.2f}"
        except Exception:
            sil_str = ""
        title = f"{MODEL_LABELS[m]}   layer {layer}{sil_str}"
        state_to_color = _draw_vignette_3d(ax, coords, labels, title=title)
        ax.set_xlabel("t-SNE 1", fontsize=7, labelpad=-4)
        ax.set_ylabel("t-SNE 2", fontsize=7, labelpad=-4)
        ax.set_zlabel("t-SNE 3", fontsize=7, labelpad=-4)

    ax_leg = fig.add_subplot(2, 3, 6)
    ax_leg.axis("off")
    if state_to_color:
        handles = [
            Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=state_to_color[s], markeredgecolor="black",
                   markeredgewidth=0.3, markersize=9, label=SHORT.get(s, s))
            for s in [
                "certain", "uncertain", "guessing", "confabulating",
                "established_consensus", "contested", "recently_revised",
                "unknown_to_science",
                "recalling", "deriving", "analogizing", "estimating",
                "asserting", "hedging", "speculating",
            ]
        ]
        ax_leg.legend(handles=handles, title="Epistemic state",
                      loc="center", fontsize=8, title_fontsize=10,
                      frameon=False, ncol=2)

    fig.suptitle(
        "Per-vignette epistemic activations cluster by state — "
        "3D t-SNE of 1,500 state-present vignettes per model",
        fontsize=11, y=0.98,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.04,
                        hspace=0.20, wspace=0.10)
    _save(fig, "figure_s20_vignette_clusters_tsne")


def figure_s18_letter_entropy():
    """Supp. Fig. S18: Letter-token entropy vs confab projection.

    (a) ROC-AUC for error detection by entropy alone, logprob alone, confab
        alone, and ensembles. Shows entropy and logprob are essentially
        redundant in MCQA; confab adds modest information.
    (b) Pearson r between letter entropy and (logprob, confab projection,
        correctness) across models — illustrates that entropy ≈ logprob
        in MCQA.
    """
    print("Supp. Fig. S18: Letter entropy")
    report = _load(FIG_DIR / "letter_entropy/letter_entropy_report.json")
    if not report:
        print("  SKIP"); return

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.6),
                             gridspec_kw={"wspace": 0.32, "width_ratios": [1.6, 1]})

    # (a) AUC bar chart
    ax = axes[0]
    methods = [
        ("auc_entropy", "Letter entropy", "#1A73E8"),
        ("auc_logprob_only", "Logprob", "#80868B"),
        ("auc_confab", "Confab vector", "#E8710A"),
        ("auc_entropy_plus_confab", "Entropy + confab", "#D93025"),
        ("auc_all_three", "Entropy + logp + confab", "#8430CE"),
    ]
    x = np.arange(len(MODELS))
    w = 0.16
    for k, (key, label, color) in enumerate(methods):
        vals = []
        for m in MODELS:
            r = report.get(m, {})
            v = r.get(key)
            if isinstance(v, dict):
                vals.append(v.get("mean", 0))
            else:
                vals.append(v or 0)
        offset = (k - 2) * w
        ax.bar(x + offset, vals, w, color=color, edgecolor="black",
               linewidth=0.3, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=8)
    ax.set_ylabel("ROC-AUC (error detection)")
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Letter-token entropy vs confab projection", fontsize=10)
    ax.legend(fontsize=6.5, loc="lower right", ncol=2, frameon=False)
    _label(ax, "a", x=-0.07, y=1.04)

    # (b) Correlations bar chart
    ax = axes[1]
    pairs = [
        ("r_entropy_vs_logprob", "vs logprob", "#80868B"),
        ("r_entropy_vs_confab", "vs confab", "#E8710A"),
        ("r_entropy_vs_wrong", "vs wrong", "#D93025"),
    ]
    x = np.arange(len(MODELS))
    w = 0.27
    for k, (key, label, color) in enumerate(pairs):
        vals = [report.get(m, {}).get(key, 0) for m in MODELS]
        offset = (k - 1) * w
        ax.bar(x + offset, vals, w, color=color, edgecolor="black",
               linewidth=0.3, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=8)
    ax.set_ylabel("Pearson r")
    ax.set_ylim(-0.2, 1.0)
    ax.axhline(0, color="black", linewidth=0.4)
    ax.set_title("Letter-entropy correlations", fontsize=10)
    ax.legend(fontsize=6.5, loc="upper right", frameon=False)
    _label(ax, "b", x=-0.10, y=1.04)

    fig.tight_layout()
    _save(fig, "figure_s18_letter_entropy")


def figure_s16_residual_subspace():
    """Supp. Fig. S16: Geometry of the residual subspace.

    (a) Cumulative variance of top-10 residual PCs (showing diffuseness).
    (b) Maximum |r| between top-5 residual PCs and each feature, per model.
    """
    print("Supp. Fig. S16: Residual subspace")
    report = _load(FIG_DIR / "residual_subspace/residual_subspace_report.json")
    if not report:
        print("  SKIP"); return

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6),
                             gridspec_kw={"wspace": 0.30})

    # (a) cumulative variance
    ax = axes[0]
    for m in MODELS:
        r = report.get(m)
        if r is None: continue
        var = r["top_pc_variance"]
        cum = np.cumsum(var) * 100
        K = min(10, len(cum))
        ax.plot(range(1, K + 1), cum[:K], "o-", color=MODEL_PALETTE[m],
                linewidth=1.3, markersize=3.5, label=MODEL_LABELS[m])
    ax.set_xlabel("Number of residual principal components")
    ax.set_ylabel("Cumulative % of residual variance")
    ax.set_title("Residual subspace is diffuse — no dominant axis", fontsize=10)
    ax.set_xticks(range(1, 11))
    ax.legend(fontsize=6.5, loc="lower right", frameon=False)
    _label(ax, "a", x=-0.10, y=1.04)

    # (b) max |r| with features
    ax = axes[1]
    features = ["correct", "logprob", "char_len", "word_count", "answer_idx"]
    flabels = ["correct", "logprob", "|question|", "#words", "answer idx"]
    x = np.arange(len(features))
    w = 0.15
    for k, m in enumerate(MODELS):
        r = report.get(m)
        if r is None: continue
        fc = r["feature_correlations"]
        vals = [max(abs(fc[pc][f]) for pc in fc) for f in features]
        offset = (k - 2) * w
        ax.bar(x + offset, vals, w, color=MODEL_PALETTE[m],
               edgecolor="black", linewidth=0.3, label=MODEL_LABELS[m])
    ax.set_xticks(x)
    ax.set_xticklabels(flabels, fontsize=8)
    ax.set_ylabel("Max |r| over top-5 residual PCs")
    ax.set_ylim(0, 0.5)
    ax.set_title("Residual PCs correlate modestly with surface features", fontsize=10)
    ax.legend(fontsize=6.5, loc="upper right", frameon=False, ncol=2)
    _label(ax, "b", x=-0.10, y=1.04)

    fig.tight_layout()
    _save(fig, "figure_s16_residual_subspace")


def figure_s17_calibration():
    """Supp. Fig. S17: Calibration of vector-based wrongness probabilities.

    (a) Reliability diagrams (one per model) for vector, logprob, combined.
    (b) ECE bar chart per model.
    """
    print("Supp. Fig. S17: Calibration")
    report = _load(FIG_DIR / "calibration/calibration_report.json")
    if not report:
        print("  SKIP"); return

    fig = plt.figure(figsize=(11.5, 5.5))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.4, 1.0], hspace=0.55, wspace=0.30)

    methods = [
        ("vector", "Vector", "#1A73E8"),
        ("logprob", "Logprob", "#80868B"),
        ("combined", "Combined", "#D93025"),
    ]

    # (a) Reliability per model
    for k, m in enumerate(MODELS):
        ax = fig.add_subplot(gs[0, k])
        r = report.get(m)
        if r is None: continue
        ax.plot([0, 1], [0, 1], color="0.7", linewidth=0.6, linestyle="--", zorder=1)
        for key, label, color in methods:
            d = r[key]
            pred = np.array(d["pred_mean"])
            obs = np.array(d["obs_mean"])
            mask = ~np.isnan(pred)
            ax.plot(pred[mask], obs[mask], "o-", color=color, linewidth=1.1,
                    markersize=3, label=f"{label} (ECE={d['ece']:.02f})")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_title(MODEL_LABELS[m], fontsize=9)
        ax.tick_params(labelsize=6)
        if k == 0:
            ax.set_ylabel("Observed wrong rate", fontsize=8)
        ax.set_xlabel("Predicted P(wrong)", fontsize=8)
        ax.legend(fontsize=5.5, loc="upper left", frameon=False)
        ax.set_aspect("equal")
        if k == 0:
            _label(ax, "a", x=-0.30, y=1.06)

    # (b) ECE and Brier bars
    ax_ece = fig.add_subplot(gs[1, :3])
    ax_brier = fig.add_subplot(gs[1, 3:])
    xs = np.arange(len(MODELS))
    w = 0.27
    for j, (key, label, color) in enumerate(methods):
        offset = (j - 1) * w
        ece_vals = [report.get(m, {}).get(key, {}).get("ece", 0) for m in MODELS]
        brier_vals = [report.get(m, {}).get(key, {}).get("brier", 0) for m in MODELS]
        ax_ece.bar(xs + offset, ece_vals, w, color=color, edgecolor="black",
                   linewidth=0.3, label=label)
        ax_brier.bar(xs + offset, brier_vals, w, color=color, edgecolor="black",
                     linewidth=0.3, label=label)
    for ax, title in [(ax_ece, "Expected Calibration Error (lower is better)"),
                      (ax_brier, "Brier score (lower is better)")]:
        ax.set_xticks(xs)
        ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=6.5, loc="upper right", frameon=False)
    ax_ece.set_ylabel("ECE")
    ax_brier.set_ylabel("Brier")
    _label(ax_ece, "b", x=-0.06, y=1.05)

    _save(fig, "figure_s17_calibration")


def figure_s15_variance_partition():
    """Supp. Fig. S15: Variance partition + principal angles.

    (a) Stacked bar per model: fraction of QA activation variance in
        epistemic-only / shared / subject-only / residual subspaces.
    (b) Principal angles between the epistemic and subject subspaces
        per model. Higher angles indicate more orthogonal subspaces.
    """
    print("Supp. Fig. S15: Variance partition")
    report = _load(FIG_DIR / "variance_partition/variance_partition_report.json")
    if not report:
        print("  SKIP"); return

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8),
                             gridspec_kw={"width_ratios": [1, 1], "wspace": 0.32})

    # (a) stacked bar chart
    ax = axes[0]
    parts = ["E_only", "shared", "S_only", "residual"]
    part_labels = {
        "E_only": "Epistemic only",
        "shared": "Shared (E ∩ S)",
        "S_only": "Subject only",
        "residual": "Residual",
    }
    part_colors = {
        "E_only": "#1A73E8",
        "shared": "#9B59B6",
        "S_only": "#E8710A",
        "residual": "#BDBDBD",
    }
    x = np.arange(len(MODELS))
    bottoms = np.zeros(len(MODELS))
    for p in parts:
        vals = np.array([
            100 * report.get(m, {}).get("frac", {}).get(p, 0) for m in MODELS
        ])
        ax.bar(x, vals, bottom=bottoms, color=part_colors[p],
               edgecolor="black", linewidth=0.4, label=part_labels[p])
        for i, v in enumerate(vals):
            if v > 3:
                ax.text(x[i], bottoms[i] + v / 2, f"{v:.0f}%",
                        ha="center", va="center", fontsize=7,
                        color="white" if p != "residual" else "black")
        bottoms += vals
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=8)
    ax.set_ylabel("% of MMLU-Pro QA activation variance")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right", fontsize=7, frameon=False, ncol=2)
    ax.set_title("Variance partition: epistemic vs subject subspaces", fontsize=10)
    _label(ax, "a", x=-0.10, y=1.04)

    # (b) principal angles
    ax = axes[1]
    for k, m in enumerate(MODELS):
        r = report.get(m)
        if r is None: continue
        angles = r["principal_angles_deg"]
        xs = np.full(len(angles), k) + np.linspace(-0.18, 0.18, len(angles))
        ax.scatter(xs, angles, c=MODEL_PALETTE[m], s=28,
                   edgecolors="black", linewidths=0.3, zorder=3)
        ax.plot([k - 0.25, k + 0.25], [np.mean(angles)] * 2,
                color="black", linewidth=1.2, zorder=2)
    ax.axhline(90, color="0.6", linewidth=0.5, linestyle=":")
    ax.text(4.4, 91, "90° = fully orthogonal", fontsize=6.5,
            color="0.4", ha="right")
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=8)
    ax.set_ylabel("Principal angle (degrees)")
    ax.set_ylim(40, 100)
    ax.set_title("Principal angles between epistemic and subject subspaces",
                 fontsize=10)
    _label(ax, "b", x=-0.10, y=1.04)

    fig.tight_layout()
    _save(fig, "figure_s15_variance_partition")


def figure_s14_3d_per_model():
    """Supp. Fig. S14: 3D scatter of MMLU-Pro questions colored by correctness.

    Each panel shows every MMLU-Pro science question (n=576) plotted as a
    point in the PC1-PC2-PC3 basis derived from that model's epistemic
    state cloud. Points are coloured by whether the model answered the
    question correctly.
    """
    print("Supp. Fig. S14: 3D per-model MMLU-Pro scatter (correct vs wrong)")
    report = _load(FIG_DIR / "domain_geometry/domain_geometry_report.json")
    if not report:
        print("  SKIP"); return

    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    from matplotlib.lines import Line2D

    CORRECT_COLOR = "#1A73E8"  # blue
    WRONG_COLOR = "#D93025"    # red

    fig = plt.figure(figsize=(13.0, 8.5))
    positions = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
    legend_pos = (1, 2)

    for k, m in enumerate(MODELS):
        r = report.get(m)
        if r is None or "mmlu_per_question" not in r:
            continue
        row, col = positions[k]
        ax = fig.add_subplot(2, 3, row * 3 + col + 1, projection="3d")

        q = r["mmlu_per_question"]
        coords = np.array(q["coords_3d"])
        correct_mask = np.array(q.get("correct", [True] * len(coords)), dtype=bool)
        wrong_mask = ~correct_mask

        # Plot wrong first so correct sits on top
        if wrong_mask.any():
            ax.scatter(coords[wrong_mask, 0], coords[wrong_mask, 1], coords[wrong_mask, 2],
                       c=WRONG_COLOR, s=14, alpha=0.55,
                       edgecolors="black", linewidths=0.15,
                       depthshade=False)
        if correct_mask.any():
            ax.scatter(coords[correct_mask, 0], coords[correct_mask, 1], coords[correct_mask, 2],
                       c=CORRECT_COLOR, s=14, alpha=0.75,
                       edgecolors="black", linewidths=0.15,
                       depthshade=False)

        n_correct = int(correct_mask.sum())
        n_wrong = int(wrong_mask.sum())
        ax.set_title(
            f"{MODEL_LABELS[m]}   ({n_correct} correct / {n_wrong} wrong)",
            fontsize=11, pad=4,
        )
        ax.set_xlabel("PC1", fontsize=7, labelpad=-4)
        ax.set_ylabel("PC2", fontsize=7, labelpad=-4)
        ax.set_zlabel("PC3", fontsize=7, labelpad=-4)
        ax.tick_params(labelsize=6, pad=-1)
        ax.view_init(elev=20, azim=-55)

    # Legend cell
    ax_leg = fig.add_subplot(2, 3, legend_pos[0] * 3 + legend_pos[1] + 1)
    ax_leg.axis("off")
    handles = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=CORRECT_COLOR, markeredgecolor="black",
               markeredgewidth=0.4, markersize=12, label="Correct"),
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=WRONG_COLOR, markeredgecolor="black",
               markeredgewidth=0.4, markersize=12, label="Wrong"),
    ]
    ax_leg.legend(
        handles=handles, title="MMLU-Pro answer",
        loc="center", fontsize=11, title_fontsize=12,
        frameon=False, ncol=1,
    )

    fig.suptitle(
        "MMLU-Pro questions in epistemic PC1–PC3 space, coloured by correctness — "
        "one panel per LLM",
        fontsize=11, y=0.99,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.04,
                        hspace=0.20, wspace=0.10)
    _save(fig, "figure_s14_3d_per_model")


def figure_s13_domain_geometry():
    """Supp. Fig. S13: Scientific domains in epistemic geometric space.

    (a) Gemma 2 — 15 epistemic state vectors + 6 domain centroids projected
        into the PC1-PC2 basis of the state cloud. Domains form a tight cluster
        in a region of the epistemic space distinct from the state directions
        themselves.
    (b) 5-model grid — each MMLU-Pro subject projected onto the named axes
        (confidence: certain-uncertain; self/world: avg(certain,uncertain)
        - avg(established,contested)). Reveals consistent within-model domain
        structure with biology+health typically higher on the confidence axis
        than chemistry/math/physics/engineering.
    """
    print("Supp. Fig. S13: Domain geometry")
    report = _load(FIG_DIR / "domain_geometry/domain_geometry_report.json")
    if not report:
        print("  SKIP"); return

    subjects = ["biology", "chemistry", "health", "math", "physics", "engineering"]
    subj_labels = {"biology": "Bio", "chemistry": "Chem", "health": "Health",
                   "math": "Math", "physics": "Phys", "engineering": "Eng"}
    subj_color = {"biology": "#1f77b4", "chemistry": "#ff7f0e", "health": "#2ca02c",
                  "math": "#d62728", "physics": "#9467bd", "engineering": "#8c564b"}

    fig = plt.figure(figsize=(7.5, 6.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.1, 1.0], hspace=0.50,
                          top=0.94, bottom=0.07, left=0.08, right=0.96)

    # (a) Gemma 2 — states + domains in PC1-PC2
    ax_a = fig.add_subplot(gs[0])
    g = report.get("qwen25_1_5b")
    if g:
        states = g["states_present"]
        coords = np.array(g["state_coords"])
        for i, s in enumerate(states):
            cat = STATE_TO_CAT.get(s, "unknown")
            col = CAT_COLORS.get(cat, "gray")
            ax_a.scatter(coords[i, 0], coords[i, 1], c=col, s=45,
                         edgecolors="black", linewidths=0.4, zorder=3)
            ax_a.annotate(SHORT.get(s, s), (coords[i, 0], coords[i, 1]),
                          xytext=(4, 3), textcoords="offset points",
                          fontsize=6.5, color=col)
        for sub, c in g["domain_coords"].items():
            ax_a.scatter(c[0], c[1], marker="X", c=subj_color[sub], s=110,
                         edgecolors="black", linewidths=0.6, zorder=4,
                         label=subj_labels[sub])
        ax_a.set_xlabel("PC1 of epistemic state cloud")
        ax_a.set_ylabel("PC2 of epistemic state cloud")
        ax_a.set_title("Gemma 2 — 15 epistemic states (circles) and 6 science domains (×)", fontsize=9)
        ax_a.legend(fontsize=6.5, loc="lower right", ncol=3, frameon=False,
                    title="MMLU-Pro subject", title_fontsize=6.5)
        ax_a.axhline(0, color="0.7", linewidth=0.4, linestyle=":")
        ax_a.axvline(0, color="0.7", linewidth=0.4, linestyle=":")
    _label(ax_a, "a", x=-0.07, y=1.04)

    # (b) Named-axis grid across 5 models
    gs_b = gs[1].subgridspec(1, len(MODELS), wspace=0.40)
    for k, m in enumerate(MODELS):
        ax = fig.add_subplot(gs_b[k])
        r = report.get(m)
        if r is None:
            ax.set_visible(False); continue
        named = r.get("named_axes", {})
        xs, ys, cs, labs = [], [], [], []
        for sub in subjects:
            c = named.get(sub)
            if c is None: continue
            xs.append(c[0]); ys.append(c[1])
            cs.append(subj_color[sub]); labs.append(subj_labels[sub])
        ax.scatter(xs, ys, c=cs, s=60, edgecolors="black", linewidths=0.4, zorder=3)
        for x, y, lab in zip(xs, ys, labs):
            ax.annotate(lab, (x, y), xytext=(3, 3), textcoords="offset points",
                        fontsize=6)
        ax.set_title(MODEL_LABELS[m], fontsize=8)
        ax.tick_params(labelsize=6)
        ax.axhline(0, color="0.7", linewidth=0.4, linestyle=":")
        ax.axvline(0, color="0.7", linewidth=0.4, linestyle=":")
        if k == 0:
            ax.set_ylabel("Self/world axis", fontsize=7)
        if k == 2:
            ax.set_xlabel("Confidence axis (certain − uncertain projection)", fontsize=7)
    fig.text(0.5, 0.46, "(b) Domain centroids projected onto named epistemic axes",
             ha="center", fontsize=9, fontweight="bold")

    _save(fig, "figure_s13_domain_geometry")


def figure_s12_domain_tracking():
    """Supp. Fig. S12: Per-domain epistemic tracking heatmap.

    One panel per tracking state (certain, uncertain, guessing, confabulating).
    Rows = models, cols = MMLU-Pro science subjects (n=96 each).
    Cell = sign-aligned point-biserial correlation (so that positive = vector
    tracks correctness in the expected epistemic direction).
    """
    print("Supp. Fig. S12: Domain tracking heatmap")
    report = _load(FIG_DIR / "domain_tracking/domain_tracking_report.json")
    if not report:
        print("  SKIP"); return

    states = ["certain", "uncertain", "guessing", "confabulating"]
    state_labels = {"certain": "Certain", "uncertain": "Uncertain",
                    "guessing": "Guessing", "confabulating": "Confabulating"}
    # Expected-sign flip so all panels share a colormap where positive = aligned
    expected_sign = {"certain": +1, "uncertain": -1, "guessing": -1, "confabulating": -1}
    subjects = ["biology", "chemistry", "health", "math", "physics", "engineering"]
    subj_labels = ["Biology", "Chemistry", "Health", "Math", "Physics", "Engineering"]

    fig, axes = plt.subplots(2, 2, figsize=(7.5, 6.0),
                             gridspec_kw={"hspace": 0.50, "wspace": 0.32})
    axes_flat = axes.flatten()
    vmax = 0.5

    for ax, state in zip(axes_flat, states):
        H = np.full((len(MODELS), len(subjects) + 1), np.nan)
        for i, m in enumerate(MODELS):
            sr = report.get(m, {}).get(state)
            if sr is None:
                continue
            sign = expected_sign[state]
            for j, sub in enumerate(subjects):
                r = sr.get(sub, {}).get("r", np.nan)
                if not np.isnan(r):
                    H[i, j] = sign * r
            ov = sr.get("overall", {}).get("r", np.nan)
            if not np.isnan(ov):
                H[i, -1] = sign * ov

        im = ax.imshow(H, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(subjects) + 1))
        ax.set_xticklabels(subj_labels + ["All"], fontsize=7, rotation=40, ha="right")
        ax.set_yticks(range(len(MODELS)))
        ax.set_yticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=7.5)
        ax.set_title(state_labels[state], fontsize=10)
        for i in range(H.shape[0]):
            for j in range(H.shape[1]):
                if np.isnan(H[i, j]):
                    continue
                col = "white" if abs(H[i, j]) > 0.32 else "black"
                ax.text(j, i, f"{H[i, j]:+.2f}", ha="center", va="center",
                        fontsize=7, color=col)
        ax.axvline(len(subjects) - 0.5, color="black", linewidth=0.7)

    cbar = fig.colorbar(im, ax=axes_flat.tolist(), fraction=0.025, pad=0.04)
    cbar.set_label("Sign-aligned point-biserial r\n(red = vector tracks correctness as expected)",
                   fontsize=7)
    cbar.ax.tick_params(labelsize=6)

    fig.suptitle(
        "Domain generalization of epistemic tracking — MMLU-Pro subjects (n=96 each)",
        fontsize=10, y=0.97,
    )
    _save(fig, "figure_s12_domain_tracking")


def figure_s11_geometric_manifold():
    """Supp. Fig. S11: Goodfire-style geometric manifold analysis.

    (a) Cumulative PCA variance explained by top components across models.
    (b) 3D scatter of the 15 states in PC1-PC2-PC3 of Gemma 2.
    (c) Analogy heatmap: cosine of (A-B) vs (C-D) across analogies x models.
    (d) Per-model summary: mean analogy cosine + mean held-out reconstruction.
    """
    print("Supp. Fig. S11: Geometric manifold")
    report = _load(FIG_DIR / "geometric_manifold/geometric_manifold_report.json")
    if not report:
        print("  SKIP"); return

    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure(figsize=(7.5, 6.5))
    gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.40,
                          height_ratios=[1, 1], width_ratios=[1, 1.15],
                          top=0.93, bottom=0.10, left=0.09, right=0.96)

    # (a) Cumulative variance curves
    ax_a = fig.add_subplot(gs[0, 0])
    for m in MODELS:
        r = report.get(m)
        if not r:
            continue
        cum = r["cumulative_variance"]
        K = min(10, len(cum))
        ax_a.plot(range(1, K + 1), [c * 100 for c in cum[:K]], "o-",
                  color=MODEL_PALETTE[m], linewidth=1.3, markersize=3.5,
                  label=MODEL_LABELS[m])
    ax_a.set_xlabel("Number of principal components")
    ax_a.set_ylabel("Cumulative variance (%)")
    ax_a.set_title("Low intrinsic dimensionality of the 15-state cloud", fontsize=9)
    ax_a.axhline(80, color="0.6", linewidth=0.5, linestyle=":")
    ax_a.text(9.5, 81, "80%", fontsize=6, color="0.4", ha="right")
    ax_a.set_xticks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    ax_a.set_ylim(0, 100)
    ax_a.legend(fontsize=6.5, loc="lower right", frameon=False)
    _label(ax_a, "a", x=-0.14, y=1.04)

    # (b) 3D scatter for Gemma 2
    ax_b = fig.add_subplot(gs[0, 1], projection="3d")
    g = report.get("qwen25_1_5b") or next(iter(report.values()))
    coords = np.array(g["coords_3d"])
    states = g["states_present"]
    for i, s in enumerate(states):
        cat = STATE_TO_CAT.get(s, "unknown")
        col = CAT_COLORS.get(cat, "gray")
        ax_b.scatter(coords[i, 0], coords[i, 1], coords[i, 2], c=col, s=28,
                     edgecolors="black", linewidths=0.3, depthshade=False)
        ax_b.text(coords[i, 0], coords[i, 1], coords[i, 2] + 0.005,
                  SHORT.get(s, s), fontsize=5.5, ha="center")
    ax_b.set_xlabel("PC1", fontsize=7, labelpad=-4)
    ax_b.set_ylabel("PC2", fontsize=7, labelpad=-4)
    ax_b.set_zlabel("PC3", fontsize=7, labelpad=-4)
    ax_b.tick_params(labelsize=5, pad=-1)
    ax_b.set_title("3D PCA embedding (Gemma 2)", fontsize=9, pad=10)
    handles = [Patch(color=CAT_COLORS[c], label=CAT_LABELS[c]) for c in CATEGORIES]
    ax_b.legend(handles=handles, fontsize=6, loc="lower left",
                bbox_to_anchor=(-0.02, -0.05), frameon=False, ncol=2)
    ax_b.text2D(-0.05, 1.10, "(b)", transform=ax_b.transAxes,
                fontsize=11, fontweight="bold", va="bottom")

    # (c) Analogy heatmap (analogies x models)
    ax_c = fig.add_subplot(gs[1, 0])
    analogies_seen = None
    rows = []
    p_rows = []
    for m in MODELS:
        r = report.get(m)
        if not r:
            rows.append([np.nan] * (len(analogies_seen) if analogies_seen else 8))
            p_rows.append([1.0] * (len(analogies_seen) if analogies_seen else 8))
            continue
        ans = r["analogies"]
        if analogies_seen is None:
            analogies_seen = [(a["A"], a["B"], a["C"], a["D"]) for a in ans]
        rows.append([a["cos"] for a in ans])
        p_rows.append([a["p"] for a in ans])
    H = np.array(rows)
    P = np.array(p_rows)
    im = ax_c.imshow(H, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax_c.set_yticks(range(len(MODELS)))
    ax_c.set_yticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=7)
    if analogies_seen:
        labels = [f"{SHORT.get(a, a)}-{SHORT.get(b, b)}\n::{SHORT.get(c, c)}-{SHORT.get(d, d)}"
                  for a, b, c, d in analogies_seen]
        ax_c.set_xticks(range(len(analogies_seen)))
        ax_c.set_xticklabels(labels, fontsize=5.5, rotation=45, ha="right")
        for i in range(H.shape[0]):
            for j in range(H.shape[1]):
                if np.isnan(H[i, j]):
                    continue
                txt = f"{H[i, j]:.2f}"
                if P[i, j] < 0.05:
                    txt += "*"
                ax_c.text(j, i, txt, ha="center", va="center", fontsize=5.5,
                          color="white" if abs(H[i, j]) > 0.55 else "black")
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.04, pad=0.02)
    cbar.set_label("cos(A-B, C-D)", fontsize=7)
    cbar.ax.tick_params(labelsize=6)
    ax_c.set_title("Compositional analogies (* p<0.05 vs permutation null)", fontsize=9)
    _label(ax_c, "c", x=-0.14, y=1.04)

    # (d) Summary bars
    ax_d = fig.add_subplot(gs[1, 1])
    x = np.arange(len(MODELS))
    w = 0.36
    mean_ana = []
    mean_rec = []
    for m in MODELS:
        r = report.get(m, {})
        ans = r.get("analogies", [])
        mean_ana.append(np.mean([a["cos"] for a in ans]) if ans else 0)
        mean_rec.append(r.get("mean_reconstruction_cos") or 0)
    ax_d.bar(x - w/2, mean_ana, w, color="#1A73E8", label="Mean analogy cosine",
             edgecolor="black", linewidth=0.3)
    ax_d.bar(x + w/2, mean_rec, w, color="#E8710A",
             label="Held-out reconstruction cosine",
             edgecolor="black", linewidth=0.3)
    ax_d.set_xticks(x)
    ax_d.set_xticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=7)
    ax_d.set_ylabel("Cosine")
    ax_d.set_ylim(0, 1.0)
    ax_d.axhline(0, color="black", linewidth=0.4)
    ax_d.set_title("State arithmetic & reconstruction quality", fontsize=9)
    ax_d.legend(fontsize=6.5, loc="upper right", frameon=False)
    _label(ax_d, "d", x=-0.12, y=1.04)

    _save(fig, "figure_s11_geometric_manifold")


def graphical_abstract():
    """Graphical abstract: single-figure summary of the 6-figure paper.

    Panels mirror the new main-figure layout:
      (a) Distinct epistemic clusters (Fig 2)
      (b) Causal steering dose-response (Fig 3)
      (c) Activation patching rescues wrong answers (Fig 4)
      (d) Self vs. world separable (Fig 5)
      (e) Confabulation detection (Fig 6a-b)
      (f) Take-home summary
    """
    print("Graphical abstract")
    fig = plt.figure(figsize=(7.5, 4.0))
    gs = fig.add_gridspec(2, 4, hspace=0.55, wspace=0.45,
                          width_ratios=[1, 1, 1, 1])

    # (a) Distinct epistemic clusters — OLMo 3 t-SNE 2D projection (Fig 2)
    ax1 = fig.add_subplot(gs[0, 0])
    GA_STATES = [
        "uncertain", "guessing", "confabulating",
        "established_consensus",
        "deriving", "analogizing", "estimating",
        "hedging", "speculating",
    ]
    GA_STATE_COLOR = {
        "uncertain": "#DDCC77", "guessing": "#CC6677", "confabulating": "#882255",
        "established_consensus": "#117733",
        "deriving": "#332288", "analogizing": "#88CCEE", "estimating": "#44AA99",
        "hedging": "#999933", "speculating": "#AA4499",
    }
    npz_path = FIG_DIR / "distinct_clusters/distinct_clusters_olmo3.npz"
    if npz_path.exists():
        d = np.load(npz_path)
        coords = d["coords"]; labels = d["labels"]
        for s in GA_STATES:
            mask = np.array([lab == s for lab in labels])
            if not mask.any():
                continue
            ax1.scatter(coords[mask, 0], coords[mask, 1],
                        c=GA_STATE_COLOR[s], s=4, alpha=0.7,
                        edgecolors="none")
    ax1.set_title("9 epistemic states form\ndistinct clusters", fontsize=8)
    ax1.set_xticks([]); ax1.set_yticks([])
    ax1.set_xlabel("t-SNE 1", fontsize=7); ax1.set_ylabel("t-SNE 2", fontsize=7)

    # (b) Causal steering — mini dose-response
    ax2 = fig.add_subplot(gs[0, 1])
    for model in PILOT_MODELS:
        sr = _load(FIG_DIR / f"steering/steering_report_{model}.json")
        if not sr: continue
        confab = sr["experiment_a_confabulation_steering"]["confabulating"]
        sdata = confab["strengths"]
        strengths = sorted(float(s) for s in sdata)
        accs = [sdata[str(s)]["accuracy"] for s in strengths]
        ax2.plot(strengths, accs, "o-", color=MODEL_PALETTE[model],
                 linewidth=1.1, markersize=2.5)
    ax2.axhline(0.25, color="0.6", linewidth=0.4, linestyle=":")
    ax2.set_title("Steering causally\ndegrades accuracy", fontsize=8)
    ax2.set_xlabel("Strength (\u03b1)", fontsize=7)
    ax2.set_ylabel("Accuracy", fontsize=7)
    ax2.tick_params(labelsize=6)

    # (c) Self vs world — meta-analysis
    ax3 = fig.add_subplot(gs[0, 2])
    rows = []
    for m in MODELS:
        rep = _load(FIG_DIR / f"activation_patching/activation_patching_{m}.json")
        if rep:
            rows.append((m, rep["rescue_rate"] * 100, rep["disrupt_rate"] * 100))
    if rows:
        xp = np.arange(len(rows))
        w_ = 0.38
        rescues = [r[1] for r in rows]
        disrupts = [r[2] for r in rows]
        ax3.bar(xp - w_/2, rescues, w_, color="#10b981",
                edgecolor="black", linewidth=0.25, label="Rescue")
        ax3.bar(xp + w_/2, disrupts, w_, color="#e87a09",
                edgecolor="black", linewidth=0.25, label="Disrupt")
        ax3.set_xticks(xp)
        ax3.set_xticklabels([MODEL_LABELS[r[0]][:3] for r in rows], fontsize=5)
    ax3.set_title("Patching causally rescues\nwrong answers", fontsize=8)
    ax3.set_ylabel("% questions", fontsize=7)
    ax3.legend(fontsize=5, frameon=False, loc="upper right")
    ax3.tick_params(labelsize=6)

    # (d) Self vs. world separable (Fig 5)
    ax4 = fig.add_subplot(gs[0, 3])
    report = _load(FIG_DIR / "phase9a_revised/phase9a_revised_report.json")
    if report:
        meta = report.get("test_1_meta_analysis", {})
        ind_p = meta.get("individual_p_values", {})
        fisher_p = meta.get("fisher_combined_p", 1)
        mlist = list(ind_p.keys())
        nlp = [-np.log10(ind_p[m]) for m in mlist]
        nlp_f = -np.log10(max(fisher_p, 1e-20))
        ax4.bar(range(len(mlist)), nlp, color=[MODEL_PALETTE.get(m, "gray") for m in mlist],
                alpha=0.85, edgecolor="black", linewidth=0.3)
        ax4.bar([len(mlist)], [nlp_f], color="0.3", alpha=0.9, edgecolor="black", linewidth=0.3)
        ax4.axhline(-np.log10(0.05), color="red", linewidth=0.5, linestyle="--", alpha=0.6)
    ax4.set_title("Self vs. world\nseparable", fontsize=8)
    ax4.set_ylabel("\u2212log\u2081\u2080(p)", fontsize=7)
    ax4.set_xticks([])
    ax4.tick_params(labelsize=6)

    # Bottom row: detection + summary text
    ax5 = fig.add_subplot(gs[1, :2])
    report = _load(FIG_DIR / "confab_detection/confab_detection_report.json")
    if report:
        methods = ["logprob", "vector_confab", "ensemble"]
        method_labels = ["Logprob", "Confab. vec.", "Ensemble"]
        method_colors = ["#0072B2", "#CC79A7", "#D55E00"]
        x = np.arange(len(MODELS))
        w_ = 0.26
        for k, method in enumerate(methods):
            aucs = [report[m][method]["roc_auc"] if m in report and method in report[m] else 0 for m in MODELS]
            offset = (k - 1) * w_
            ax5.bar(x + offset, aucs, w_, color=method_colors[k], alpha=0.85,
                    edgecolor="black", linewidth=0.3, label=method_labels[k])
        ax5.set_xticks(x)
        ax5.set_xticklabels([MODEL_LABELS.get(m, m) for m in MODELS], fontsize=6)
        ax5.set_ylabel("ROC-AUC", fontsize=7)
        ax5.set_title("Confabulation detection: vectors add to logprob signal", fontsize=9)
        ax5.set_ylim(0.6, 1.0)
        ax5.legend(fontsize=5.5, loc="lower right", ncol=3)
        ax5.tick_params(labelsize=6)

    # Summary text panel
    ax6 = fig.add_subplot(gs[1, 2:])
    ax6.axis("off")
    summary = (
        "LLMs develop structured, geometric representations\n"
        "of epistemic states that are:\n\n"
        "  \u2022 organised into distinct manifold regions\n"
        "  \u2022 causally linked to behaviour\n"
        "      (steering + activation patching)\n"
        "  \u2022 partially shared across architectures\n"
        "  \u2022 selectively reshaped by RLHF\n"
        "  \u2022 useful for detecting confabulation\n"
        "      beyond output-level confidence\n"
    )
    ax6.text(0.05, 0.95, summary, fontsize=8.5, va="top", transform=ax6.transAxes,
             family="sans-serif")

    _label(ax1, "a"); _label(ax2, "b"); _label(ax3, "c"); _label(ax4, "d")
    _label(ax5, "e"); _label(ax6, "f", x=-0.01)
    _save(fig, "graphical_abstract")


def main():
    _style()
    print(f"Output: {OUT_DIR}\n")
    graphical_abstract()
    figure1()
    figure2()
    figure3()
    figure4()
    figure5()
    figure6()
    figure_s1()
    figure_s2()
    figure_s3()
    figure_s4()
    figure_s5()
    figure_s6()
    figure_s7_vignettes()
    figure_s8_trajectory()
    figure_s9_semantic_control()
    figure_s10_probe_baseline()
    figure_s11_geometric_manifold()
    figure_s12_domain_tracking()
    figure_s13_domain_geometry()
    figure_s14_3d_per_model()
    figure_s15_variance_partition()
    figure_s16_residual_subspace()
    figure_s17_calibration()
    figure_s18_letter_entropy()
    figure_s19_vignette_clusters_pca()
    figure_s20_vignette_clusters_tsne()
    # (former S21 distinct clusters and S22 activation patching are now main Figs 2 and 4)
    print("\nDone.")


if __name__ == "__main__":
    main()
