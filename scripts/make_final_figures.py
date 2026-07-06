#!/usr/bin/env python3
"""Generate final 4 main figures + supplementary for NMI submission.

Main figures:
  1. Epistemic geometry (heatmap + PCA)
  2. Causal steering (dose-response + specificity)
  3. Self-vs-world separability (bootstrap + LOSO + meta)
  4. RLHF effects (correlations + calibration)

Supplementary figures:
  S1. Behavioral validation across 5 models
  S2. Cross-domain transfer + vignette robustness + layer emergence

Usage:
    python scripts/make_final_figures.py
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from matplotlib.patches import Patch, Rectangle
from sklearn.decomposition import PCA

BASE_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = BASE_DIR / "paper" / "figures"
OUT_DIR = FIG_DIR / "final"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CATEGORIES = {
    "self_knowledge": ["certain", "uncertain", "guessing", "confabulating"],
    "world_knowledge": ["established_consensus", "contested", "recently_revised", "unknown_to_science"],
    "reasoning_mode": ["analogizing", "deriving", "estimating", "recalling"],
    "epistemic_stance": ["asserting", "hedging", "speculating"],
}

STATE_TO_CAT = {}
for cat, states in CATEGORIES.items():
    for s in states:
        STATE_TO_CAT[s] = cat

CAT_COLORS = {
    "self_knowledge": "#D55E00",
    "world_knowledge": "#0072B2",
    "reasoning_mode": "#009E73",
    "epistemic_stance": "#E69F00",
}
CAT_LABELS = {
    "self_knowledge": "Self-knowledge",
    "world_knowledge": "World-knowledge",
    "reasoning_mode": "Reasoning mode",
    "epistemic_stance": "Epistemic stance",
}

MODELS = ["qwen25_1_5b"]
MODEL_LABELS = {"gemma2": "Gemma 2", "llama31": "Llama 3.1", "olmo3": "OLMo 3",
                "qwen25": "Qwen 2.5", "qwen25_1_5b": "Qwen 2.5 1.5B", "mistral": "Mistral"}
TRACKING = ["certain", "uncertain", "guessing", "confabulating"]
STATE_PALETTE = {"certain": "#0072B2", "uncertain": "#D55E00",
                 "guessing": "#009E73", "confabulating": "#CC79A7"}
MODEL_PALETTE = {"gemma2": "#0072B2", "llama31": "#D55E00", "olmo3": "#009E73",
                 "qwen25": "#CC79A7", "qwen25_1_5b": "#CC79A7", "mistral": "#E69F00"}

PRETTY_STATE = {
    "analogizing": "Analogizing", "asserting": "Asserting", "certain": "Certain",
    "confabulating": "Confabulating", "contested": "Contested", "deriving": "Deriving",
    "established_consensus": "Est. consensus", "estimating": "Estimating",
    "guessing": "Guessing", "hedging": "Hedging", "recalling": "Recalling",
    "recently_revised": "Recently revised", "speculating": "Speculating",
    "uncertain": "Uncertain", "unknown_to_science": "Unknown to science",
}


def _style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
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


def _panel_label(ax, label, x=-0.12, y=1.08):
    ax.text(x, y, f"({label})", transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="top", ha="left")


# ---------------------------------------------------------------------------
# Figure 1: Epistemic geometry
# ---------------------------------------------------------------------------
def figure1():
    print("Figure 1: Epistemic geometry")
    report = _load(FIG_DIR / "phase9a_separability/phase9a_separability_report.json")
    if not report or "qwen25_1_5b" not in report:
        print("  SKIP: missing data")
        return

    data = report["qwen25_1_5b"]
    state_names = data["state_names"]
    sim = np.array(data["sim_matrix"])
    n = len(state_names)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 3.2),
                                    gridspec_kw={"width_ratios": [1.2, 1]})

    # (a) Heatmap
    vmax = max(abs(sim.min()), abs(sim.max()), 0.01)
    im = ax1.imshow(sim, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax1.set_xticks(range(n))
    ax1.set_yticks(range(n))
    pretty = [PRETTY_STATE.get(s, s) for s in state_names]
    ax1.set_xticklabels(pretty, rotation=55, ha="right", fontsize=5.5)
    ax1.set_yticklabels(pretty, fontsize=5.5)

    # Cell annotations
    for i in range(n):
        for j in range(n):
            color = "white" if abs(sim[i, j]) > vmax * 0.65 else "black"
            ax1.text(j, i, f"{sim[i,j]:.2f}", ha="center", va="center",
                     fontsize=4, color=color)

    cb = fig.colorbar(im, ax=ax1, shrink=0.75, pad=0.02)
    cb.set_label("Cosine similarity", fontsize=8)
    cb.ax.tick_params(labelsize=6)
    ax1.set_title("Gemma 2 — state similarity", fontsize=10)
    # Re-enable spines for heatmap
    for spine in ax1.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.4)
    _panel_label(ax1, "a", x=-0.18)

    # (b) PCA
    pca = PCA(n_components=2)
    coords = pca.fit_transform(sim)

    for i, state in enumerate(state_names):
        cat = STATE_TO_CAT.get(state, "unknown")
        color = CAT_COLORS.get(cat, "gray")
        ax2.scatter(coords[i, 0], coords[i, 1], c=color, s=50, zorder=3,
                    edgecolors="black", linewidths=0.3)

    # Smart label placement with adjustText-like offsets
    for i, state in enumerate(state_names):
        label = PRETTY_STATE.get(state, state)
        # Offset labels to reduce overlap
        offset_x, offset_y = 0.15, 0.08
        ha = "left"
        if coords[i, 0] > np.median(coords[:, 0]):
            offset_x = -0.15
            ha = "right"
        ax2.annotate(label, (coords[i, 0], coords[i, 1]),
                     xytext=(offset_x, offset_y), textcoords="offset fontsize",
                     fontsize=5.5, ha=ha, va="bottom", color="0.2")

    ax2.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} var.)", fontsize=9)
    ax2.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%} var.)", fontsize=9)
    ax2.set_title("PCA of state vectors", fontsize=10)

    legend_handles = [Patch(facecolor=CAT_COLORS[c], edgecolor="black", linewidth=0.3,
                            label=CAT_LABELS[c]) for c in CATEGORIES]
    ax2.legend(handles=legend_handles, fontsize=6, loc="lower right",
               framealpha=0.9, edgecolor="0.7")
    _panel_label(ax2, "b")

    fig.tight_layout(w_pad=2.5)
    _save(fig, "figure1_geometry")


# ---------------------------------------------------------------------------
# Figure 2: Causal steering
# ---------------------------------------------------------------------------
def figure2():
    print("Figure 2: Causal steering")
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5),
                              gridspec_kw={"width_ratios": [1, 1, 1.3]})

    # (a) Dose-response for the configured model.
    for ax, model, label in [(axes[0], "qwen25_1_5b", "Qwen 2.5 1.5B")]:
        sr = _load(FIG_DIR / f"steering/steering_report_{model}.json")
        if not sr:
            continue

        confab = sr["experiment_a_confabulation_steering"]["confabulating"]
        strengths_data = confab["strengths"]
        controls = confab.get("controls", {})

        strengths = sorted([float(s) for s in strengths_data])
        accs = [strengths_data[str(s)]["accuracy"] for s in strengths]

        ax.plot(strengths, accs, "o-", color="#D55E00", linewidth=1.5,
                markersize=4, label="Confabulating vector", zorder=3)

        # Control band
        ctrl_s, ctrl_m, ctrl_sd = [], [], []
        for s in strengths:
            if str(s) in controls:
                ctrl_s.append(s)
                ctrl_m.append(controls[str(s)]["mean"])
                ctrl_sd.append(controls[str(s)]["std"])
        if ctrl_m:
            ctrl_m, ctrl_sd = np.array(ctrl_m), np.array(ctrl_sd)
            ax.fill_between(ctrl_s, ctrl_m - 2*ctrl_sd, ctrl_m + 2*ctrl_sd,
                            color="0.7", alpha=0.3, label="Random control\n(mean ± 2 SD)")
            ax.plot(ctrl_s, ctrl_m, "--", color="0.5", linewidth=0.8)

        ax.set_xlabel("Steering strength (α)", fontsize=8)
        ax.set_ylabel("Accuracy", fontsize=8)
        ax.set_title(label, fontsize=9)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(fontsize=5.5, loc="upper right")

    _panel_label(axes[0], "a")
    _panel_label(axes[1], "b")

    # (c) Specificity heatmap
    ax = axes[2]
    sp = _load(FIG_DIR / "phase8c_specificity/phase8c_report_gemma2.json")
    if sp:
        matrix = np.array(sp["matrix"])
        snames = sp["state_names"]
        n = len(snames)

        # Normalize rows by diagonal for interpretability
        diag = np.diag(matrix).copy()
        diag[diag == 0] = 1
        norm_matrix = matrix / np.abs(diag)[:, None]

        vmax = max(abs(norm_matrix.min()), abs(norm_matrix.max()), 0.01)
        im = ax.imshow(norm_matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

        pretty_s = [PRETTY_STATE.get(s, s) for s in snames]
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(pretty_s, rotation=55, ha="right", fontsize=4.5)
        ax.set_yticklabels(pretty_s, fontsize=4.5)
        ax.set_xlabel("Measured state", fontsize=7)
        ax.set_ylabel("Steering vector", fontsize=7)
        ax.set_title("Steering specificity\n(Gemma 2)", fontsize=9)

        # Highlight diagonal
        for i in range(n):
            ax.add_patch(Rectangle((i-0.5, i-0.5), 1, 1, linewidth=1,
                                   edgecolor="gold", facecolor="none"))

        cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
        cb.set_label("Normalised effect", fontsize=6)
        cb.ax.tick_params(labelsize=5)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.4)

    _panel_label(axes[2], "c", x=-0.15)
    fig.tight_layout(w_pad=1.5)
    _save(fig, "figure2_steering")


# ---------------------------------------------------------------------------
# Figure 3: Self-vs-world separability
# ---------------------------------------------------------------------------
def figure3():
    print("Figure 3: Self-vs-world separability")
    report = _load(FIG_DIR / "phase9a_revised/phase9a_revised_report.json")
    if not report:
        print("  SKIP: missing data")
        return

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5),
                              gridspec_kw={"width_ratios": [1, 1.3, 0.8]})

    # (a) Bootstrap CIs
    ax = axes[0]
    boot = report.get("test_3_pair_bootstrap", {})
    models_with_data = [m for m in MODELS if m in boot]

    gaps = [boot[m]["observed_gap"] for m in models_with_data]
    ci_lo = [boot[m]["ci_95_lower"] for m in models_with_data]
    ci_hi = [boot[m]["ci_95_upper"] for m in models_with_data]
    errs_lo = [g - cl for g, cl in zip(gaps, ci_lo)]
    errs_hi = [ch - g for g, ch in zip(gaps, ci_hi)]
    colors = [MODEL_PALETTE.get(m, "gray") for m in models_with_data]

    ax.bar(range(len(models_with_data)), gaps,
           yerr=[errs_lo, errs_hi], capsize=3,
           color=colors, alpha=0.8, edgecolor="black", linewidth=0.4)
    ax.axhline(0, color="0.4", linewidth=0.5, linestyle="--")
    ax.set_xticks(range(len(models_with_data)))
    ax.set_xticklabels([MODEL_LABELS.get(m, m) for m in models_with_data],
                       rotation=35, ha="right", fontsize=6)
    ax.set_ylabel("Within − between\nsimilarity gap", fontsize=8)
    ax.set_title("Bootstrap separability", fontsize=9)
    _panel_label(ax, "a")

    # (b) LOSO classification
    ax = axes[1]
    loso = report.get("test_2_loso_classification", {})
    uncertainty_states = ["uncertain", "guessing", "confabulating",
                          "contested", "unknown_to_science", "recently_revised"]
    models_loso = [m for m in MODELS if m in loso]

    if models_loso:
        n_models = len(models_loso)
        n_states = len(uncertainty_states)
        grid = np.zeros((n_models, n_states))

        for i, m in enumerate(models_loso):
            preds = loso[m].get("predictions", {})
            for j, state in enumerate(uncertainty_states):
                if state in preds:
                    grid[i, j] = preds[state]["pair_accuracy"]

        im = ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")

        for i in range(n_models):
            preds = loso[models_loso[i]].get("predictions", {})
            for j in range(n_states):
                state = uncertainty_states[j]
                if state in preds:
                    correct = preds[state]["correct"]
                    val = grid[i, j]
                    marker = "Y" if correct else "N"
                    color = "black" if 0.3 < val < 0.7 else "white"
                    ax.text(j, i, f"{val:.0%}\n{marker}", ha="center", va="center",
                            fontsize=5, color=color, fontweight="bold" if not correct else "normal")

        # Dividing line between self and world states
        ax.axvline(2.5, color="black", linewidth=1.5, linestyle="-")
        ax.text(1, -0.7, "Self", ha="center", fontsize=7, fontweight="bold")
        ax.text(4, -0.7, "World", ha="center", fontsize=7, fontweight="bold")

        pretty_us = [PRETTY_STATE.get(s, s) for s in uncertainty_states]
        ax.set_xticks(range(n_states))
        ax.set_xticklabels(pretty_us, rotation=45, ha="right", fontsize=5.5)
        ax.set_yticks(range(n_models))
        ax.set_yticklabels([MODEL_LABELS.get(m, m) for m in models_loso], fontsize=6)
        ax.set_title("LOSO classification", fontsize=9)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.4)

    _panel_label(ax, "b", x=-0.15)

    # (c) Meta-analysis
    ax = axes[2]
    meta = report.get("test_1_meta_analysis", {})
    if meta:
        ind_p = meta.get("individual_p_values", {})
        fisher_p = meta.get("fisher_combined_p", 1)
        all_models = list(ind_p.keys())
        neg_log_p = [-np.log10(ind_p[m]) for m in all_models]
        neg_log_fisher = -np.log10(fisher_p)

        colors = [MODEL_PALETTE.get(m, "gray") for m in all_models]
        x = list(range(len(all_models)))
        ax.bar(x, neg_log_p, color=colors, alpha=0.7, edgecolor="black", linewidth=0.4)
        ax.bar([len(all_models)], [neg_log_fisher], color="0.3", alpha=0.9,
               edgecolor="black", linewidth=0.4)

        ax.axhline(-np.log10(0.05), color="red", linewidth=0.8, linestyle="--", alpha=0.6)
        ax.text(len(all_models) + 0.4, -np.log10(0.05), "p = 0.05", fontsize=5,
                color="red", va="center")

        labels = [MODEL_LABELS.get(m, m) for m in all_models] + ["Fisher\ncombined"]
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=5.5)
        ax.set_ylabel("−log₁₀(p)", fontsize=8)
        ax.set_title("Meta-analysis", fontsize=9)

    _panel_label(ax, "c")
    fig.tight_layout(w_pad=1.5)
    _save(fig, "figure3_separability")


# ---------------------------------------------------------------------------
# Figure 4: RLHF effects
# ---------------------------------------------------------------------------
def figure4():
    print("Figure 4: RLHF effects")
    base = _load(FIG_DIR / "phase4/phase4_report_llama31.json")
    inst = _load(FIG_DIR / "phase4/phase4_report_llama31_it.json")
    if not base or not inst:
        print("  SKIP: missing data")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.8),
                                    gridspec_kw={"width_ratios": [1.3, 1]})

    # (a) Tracking correlations
    x = np.arange(len(TRACKING))
    w = 0.35

    base_rs = [base["experiment_a"]["correlations"][s]["r"] for s in TRACKING]
    inst_rs = [inst["experiment_a"]["correlations"][s]["r"] for s in TRACKING]

    ax1.bar(x - w/2, base_rs, w, color="#0072B2", alpha=0.85, label="Base",
            edgecolor="black", linewidth=0.4)
    ax1.bar(x + w/2, inst_rs, w, color="#D55E00", alpha=0.85, label="Instruct",
            edgecolor="black", linewidth=0.4)
    ax1.axhline(0, color="0.4", linewidth=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([s.capitalize() for s in TRACKING], fontsize=8)
    ax1.set_ylabel("Pearson r with accuracy", fontsize=9)
    ax1.set_title("Tracking correlations: Llama 3.1\nbase vs. instruct", fontsize=10)
    ax1.legend(fontsize=7)
    _panel_label(ax1, "a")

    # (b) Calibration
    base_cal = base["experiment_b"]["calibration"]
    inst_cal = inst["experiment_b"]["calibration"]

    labels = ["Internal ECE", "Expressed ECE"]
    base_vals = [base_cal["internal"]["ece"], base_cal["expressed"]["ece"]]
    inst_vals = [inst_cal["internal"]["ece"], inst_cal["expressed"]["ece"]]

    x2 = np.arange(2)
    ax2.bar(x2 - w/2, base_vals, w, color="#0072B2", alpha=0.85, label="Base",
            edgecolor="black", linewidth=0.4)
    ax2.bar(x2 + w/2, inst_vals, w, color="#D55E00", alpha=0.85, label="Instruct",
            edgecolor="black", linewidth=0.4)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylabel("ECE", fontsize=9)
    ax2.set_title("Calibration: Llama 3.1\nbase vs. instruct", fontsize=10)
    ax2.legend(fontsize=7)
    _panel_label(ax2, "b")

    fig.tight_layout(w_pad=3)
    _save(fig, "figure4_rlhf")


# ---------------------------------------------------------------------------
# Supplementary Figure S1: Behavioral validation
# ---------------------------------------------------------------------------
def figure_s1():
    print("Figure S1: Behavioral validation")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 3))

    # (a) Correlations across 5 models
    x = np.arange(len(MODELS))
    w = 0.18
    offsets = np.arange(len(TRACKING)) - (len(TRACKING) - 1) / 2

    for k, state in enumerate(TRACKING):
        rs = []
        for m in MODELS:
            p4 = _load(FIG_DIR / f"phase4/phase4_report_{m}.json")
            if p4:
                rs.append(p4["experiment_a"]["correlations"][state]["r"])
            else:
                rs.append(0)
        ax1.bar(x + offsets[k] * w, rs, w, color=STATE_PALETTE[state],
                label=state.capitalize(), edgecolor="black", linewidth=0.3)

    ax1.axhline(0, color="0.4", linewidth=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=7)
    ax1.set_ylabel("Pearson r with accuracy", fontsize=9)
    ax1.set_title("Tracking correlations across models", fontsize=10)
    ax1.legend(fontsize=6, ncol=2)
    _panel_label(ax1, "a")

    # (b) Calibration
    int_eces, exp_eces = [], []
    for m in MODELS:
        p4 = _load(FIG_DIR / f"phase4/phase4_report_{m}.json")
        if p4:
            int_eces.append(p4["experiment_b"]["calibration"]["internal"]["ece"])
            exp_eces.append(p4["experiment_b"]["calibration"]["expressed"]["ece"])
        else:
            int_eces.append(0)
            exp_eces.append(0)

    w2 = 0.35
    ax2.bar(x - w2/2, int_eces, w2, color="#0072B2", alpha=0.8, label="Internal ECE",
            edgecolor="black", linewidth=0.3)
    ax2.bar(x + w2/2, exp_eces, w2, color="#D55E00", alpha=0.8, label="Expressed ECE",
            edgecolor="black", linewidth=0.3)
    ax2.set_xticks(x)
    ax2.set_xticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=7)
    ax2.set_ylabel("Expected Calibration Error", fontsize=9)
    ax2.set_title("Internal vs. expressed calibration", fontsize=10)
    ax2.legend(fontsize=7)
    _panel_label(ax2, "b")

    fig.tight_layout(w_pad=3)
    _save(fig, "figure_s1_behavioral")


# ---------------------------------------------------------------------------
# Supplementary Figure S2: Robustness
# ---------------------------------------------------------------------------
def figure_s2():
    print("Figure S2: Robustness")
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.8))

    # (a) Cross-domain transfer
    ax = axes[0]
    pilot_models = ["qwen25_1_5b"]
    x = np.arange(len(TRACKING))
    w = 0.13
    colors_full = {"qwen25_1_5b": "#CC79A7"}
    colors_split = {"qwen25_1_5b": "#DFA6C7"}

    for k, m in enumerate(pilot_models):
        tr = _load(FIG_DIR / f"phase9b_transfer/phase9b_report_{m}.json")
        if not tr:
            continue
        agg = tr.get("aggregate", {})
        full_rs = [abs(agg.get(s, {}).get("full_r", 0)) for s in TRACKING]
        split_rs = [abs(agg.get(s, {}).get("mean_split_r", 0)) for s in TRACKING]

        offset = (k - 1) * w * 2.2
        ax.bar(x + offset - w/2, full_rs, w, color=colors_full[m],
               edgecolor="black", linewidth=0.3, label=f"{MODEL_LABELS[m]} (full)" if k == 0 else "")
        ax.bar(x + offset + w/2, split_rs, w, color=colors_split[m],
               edgecolor="black", linewidth=0.3, alpha=0.7)

    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in TRACKING], fontsize=6)
    ax.set_ylabel("|r|", fontsize=8)
    ax.set_title("Cross-domain transfer", fontsize=9)
    _panel_label(ax, "a")

    # (b) Vignette robustness
    ax = axes[1]
    rob = _load(FIG_DIR / "phase10b_robustness/phase10b_report_gemma2.json")
    if rob:
        ps = rob.get("per_state", {})
        states = sorted(ps.keys())
        cosines = [ps[s]["cosine_at_best"] for s in states]
        colors = [CAT_COLORS.get(STATE_TO_CAT.get(s), "gray") for s in states]

        ax.bar(range(len(states)), cosines, color=colors, alpha=0.8,
               edgecolor="black", linewidth=0.3)
        ax.set_xticks(range(len(states)))
        ax.set_xticklabels([PRETTY_STATE.get(s, s) for s in states],
                           rotation=55, ha="right", fontsize=4.5)
        ax.set_ylabel("Cosine similarity", fontsize=8)
        ax.set_title("Template vs. Claude\nvignettes (Gemma 2)", fontsize=9)
        ax.axhline(0.9, color="red", linewidth=0.5, linestyle=":", alpha=0.5)
    _panel_label(ax, "b")

    # (c) Layer emergence
    ax = axes[2]
    emg = _load(FIG_DIR / "phase9c_emergence/phase9c_report_gemma2.json")
    if emg:
        curves = emg["curves"]
        num_layers = emg["num_layers"]

        for cat, cat_states in CATEGORIES.items():
            available = [s for s in cat_states if s in curves]
            if not available:
                continue
            all_layers = sorted(set(int(l) for s in available for l in curves[s]))
            matrix = []
            for s in available:
                matrix.append([curves[s].get(str(l), 0) for l in all_layers])
            matrix = np.array(matrix)
            mean_d = matrix.mean(axis=0)
            ax.plot(all_layers, mean_d, linewidth=1.2, color=CAT_COLORS[cat],
                    label=CAT_LABELS[cat])

        ax.set_xlabel("Layer", fontsize=8)
        ax.set_ylabel("Cohen's d", fontsize=8)
        ax.set_title("Layer emergence\n(Gemma 2)", fontsize=9)
        ax.legend(fontsize=5, loc="upper right")
    _panel_label(ax, "c")

    fig.tight_layout(w_pad=1.5)
    _save(fig, "figure_s2_robustness")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    _style()
    print(f"Output: {OUT_DIR}\n")
    figure1()
    figure2()
    figure3()
    figure4()
    figure_s1()
    figure_s2()
    print("\nDone.")


if __name__ == "__main__":
    main()
