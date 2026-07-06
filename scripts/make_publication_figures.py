#!/usr/bin/env python3
"""
Generate publication-quality figures for Nature Machine Intelligence paper
on epistemic state representations in LLMs.

Usage:
    python scripts/make_publication_figures.py
"""

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from matplotlib.patches import Patch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = BASE_DIR / "paper" / "figures"
OUT_DIR = FIG_DIR / "publication"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------
CATEGORIES = {
    "self_knowledge": ["certain", "uncertain", "guessing", "confabulating"],
    "world_knowledge": [
        "established_consensus",
        "contested",
        "recently_revised",
        "unknown_to_science",
    ],
    "reasoning_mode": ["analogizing", "deriving", "estimating", "recalling"],
    "epistemic_stance": ["asserting", "hedging", "speculating"],
}

STATE_TO_CATEGORY = {}
for cat, states in CATEGORIES.items():
    for s in states:
        STATE_TO_CATEGORY[s] = cat

CATEGORY_COLORS = {
    "self_knowledge": "#D55E00",      # vermilion (red-ish)
    "world_knowledge": "#0072B2",     # blue
    "reasoning_mode": "#009E73",      # bluish-green
    "epistemic_stance": "#E69F00",    # orange
}

CATEGORY_LABELS = {
    "self_knowledge": "Self-knowledge",
    "world_knowledge": "World-knowledge",
    "reasoning_mode": "Reasoning mode",
    "epistemic_stance": "Epistemic stance",
}

MODEL_NAMES = ["qwen25_1_5b"]
MODEL_LABELS = {
    "gemma2": "Gemma 2",
    "llama31": "Llama 3.1",
    "olmo3": "OLMo 3",
    "qwen25": "Qwen 2.5", "qwen25_1_5b": "Qwen 2.5 1.5B",
    "mistral": "Mistral",
}

TRACKING_STATES = ["certain", "uncertain", "guessing", "confabulating"]

# Colorblind-friendly model palette (Wong, 2011 + extensions)
MODEL_PALETTE = {
    "gemma2": "#0072B2",
    "llama31": "#D55E00",
    "olmo3": "#009E73",
    "qwen25": "#CC79A7", "qwen25_1_5b": "#CC79A7",
    "mistral": "#E69F00",
}

# Tracking state palette
STATE_PALETTE = {
    "certain": "#0072B2",
    "uncertain": "#D55E00",
    "guessing": "#009E73",
    "confabulating": "#CC79A7",
}


# ---------------------------------------------------------------------------
# Style helpers
# ---------------------------------------------------------------------------
def _apply_style():
    """Set global matplotlib style matching Nature MI requirements."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 10,
        "axes.titlesize": 12,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "pdf.fonttype": 42,   # editable text in PDFs
        "ps.fonttype": 42,
    })


def _panel_label(ax, label, x=-0.12, y=1.08):
    """Add a bold panel label like (a), (b), (c)."""
    ax.text(
        x, y, label, transform=ax.transAxes,
        fontsize=12, fontweight="bold", va="top", ha="left",
    )


def _save(fig, name):
    """Save figure as both PNG and PDF."""
    for fmt in ("png", "pdf"):
        path = OUT_DIR / f"{name}.{fmt}"
        fig.savefig(path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved {name}.png / .pdf")


def _load(path):
    """Load JSON, return dict or None on failure."""
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        print(f"  WARNING: could not load {path}: {e}")
        return None


def _pretty(state_name):
    """Prettify a state name for axis labels."""
    return state_name.replace("_", " ").capitalize()


# ---------------------------------------------------------------------------
# Figure 1 — Methods & geometry overview
# ---------------------------------------------------------------------------
def figure1():
    """Cosine similarity heatmap + PCA scatter for Gemma 2."""
    print("Figure 1: Methods & geometry overview")
    data = _load(FIG_DIR / "phase9a_separability" / "phase9a_separability_report.json")
    if data is None or "qwen25_1_5b" not in data:
        print("  SKIP: missing data")
        return

    g = data["qwen25_1_5b"]
    state_names = g["state_names"]
    sim = np.array(g["sim_matrix"])
    n = len(state_names)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [1, 1]})

    # --- (a) Heatmap ---
    ax = axes[0]
    im = ax.imshow(sim, cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    pretty_names = [_pretty(s) for s in state_names]
    ax.set_xticklabels(pretty_names, rotation=90, fontsize=6)
    ax.set_yticklabels(pretty_names, fontsize=6)
    # annotate cells
    for i in range(n):
        for j in range(n):
            val = sim[i, j]
            color = "white" if abs(val) > 0.5 else "black"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=4, color=color)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Cosine similarity", fontsize=8)
    cb.ax.tick_params(labelsize=6)
    ax.set_title("Gemma 2 — state similarity", fontsize=10)
    _panel_label(ax, "(a)", x=-0.22)

    # --- (b) PCA scatter ---
    ax = axes[1]
    # PCA on the similarity matrix rows
    from sklearn.decomposition import PCA  # type: ignore
    try:
        pca = PCA(n_components=2)
        coords = pca.fit_transform(sim)
    except Exception:
        # Fallback: manual PCA via numpy
        sim_c = sim - sim.mean(axis=0, keepdims=True)
        U, S, Vt = np.linalg.svd(sim_c, full_matrices=False)
        coords = U[:, :2] * S[:2]

    for idx, sname in enumerate(state_names):
        cat = STATE_TO_CATEGORY.get(sname, "epistemic_stance")
        color = CATEGORY_COLORS[cat]
        ax.scatter(coords[idx, 0], coords[idx, 1], c=color, s=40, zorder=3, edgecolors="white", linewidths=0.4)

    # Use adjustText if available, else basic offset
    texts = []
    for idx, sname in enumerate(state_names):
        texts.append(ax.annotate(
            _pretty(sname), (coords[idx, 0], coords[idx, 1]),
            fontsize=5.5, ha="center", va="bottom",
            xytext=(0, 5), textcoords="offset points",
        ))
    try:
        from adjustText import adjust_text  # type: ignore
        adjust_text(texts, ax=ax)
    except ImportError:
        pass  # fall back to basic offset labels

    # Legend
    handles = [Patch(facecolor=CATEGORY_COLORS[c], label=CATEGORY_LABELS[c]) for c in CATEGORIES]
    ax.legend(handles=handles, fontsize=6, loc="lower right", frameon=False)

    try:
        var_explained = pca.explained_variance_ratio_
        ax.set_xlabel(f"PC1 ({var_explained[0]*100:.1f}% var.)", fontsize=9)
        ax.set_ylabel(f"PC2 ({var_explained[1]*100:.1f}% var.)", fontsize=9)
    except Exception:
        ax.set_xlabel("PC1", fontsize=9)
        ax.set_ylabel("PC2", fontsize=9)

    ax.set_title("PCA of epistemic state vectors", fontsize=10)
    _panel_label(ax, "(b)", x=-0.15)

    fig.tight_layout()
    _save(fig, "figure1_geometry")


# ---------------------------------------------------------------------------
# Figure 2 — Behavioral validation
# ---------------------------------------------------------------------------
def figure2():
    """Tracking correlations + calibration comparison across 5 models."""
    print("Figure 2: Behavioral validation")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))

    # --- Load phase4 data ---
    phase4 = {}
    for m in MODEL_NAMES:
        d = _load(FIG_DIR / "phase4" / f"phase4_report_{m}.json")
        if d is not None:
            phase4[m] = d

    if not phase4:
        print("  SKIP: no phase4 data")
        plt.close(fig)
        return

    # --- (a) Grouped bar chart of tracking correlations ---
    ax = axes[0]
    n_models = len(MODEL_NAMES)
    n_states = len(TRACKING_STATES)
    bar_width = 0.18
    x = np.arange(n_models)

    for si, state in enumerate(TRACKING_STATES):
        vals = []
        for m in MODEL_NAMES:
            try:
                vals.append(phase4[m]["experiment_a"]["correlations"][state]["r"])
            except (KeyError, TypeError):
                vals.append(0)
        offset = (si - (n_states - 1) / 2) * bar_width
        ax.bar(x + offset, vals, bar_width * 0.9, label=_pretty(state),
               color=STATE_PALETTE[state], edgecolor="white", linewidth=0.3)

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS.get(m, m) for m in MODEL_NAMES], fontsize=7)
    ax.set_ylabel("Pearson r with accuracy")
    ax.set_title("Activation-accuracy correlations", fontsize=10)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.legend(fontsize=6, ncol=2, frameon=False, loc="lower left")
    _panel_label(ax, "(a)")

    # --- (b) ECE comparison ---
    ax = axes[1]
    internal_ece = []
    expressed_ece = []
    model_labels = []
    for m in MODEL_NAMES:
        try:
            ie = phase4[m]["experiment_b"]["calibration"]["internal"]["ece"]
            ee = phase4[m]["experiment_b"]["calibration"]["expressed"]["ece"]
            internal_ece.append(ie)
            expressed_ece.append(ee)
            model_labels.append(MODEL_LABELS.get(m, m))
        except (KeyError, TypeError):
            pass

    x = np.arange(len(model_labels))
    w = 0.32
    ax.bar(x - w / 2, internal_ece, w, label="Internal ECE", color="#0072B2", edgecolor="white", linewidth=0.3)
    ax.bar(x + w / 2, expressed_ece, w, label="Expressed ECE", color="#D55E00", edgecolor="white", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(model_labels, fontsize=7)
    ax.set_ylabel("Expected Calibration Error")
    ax.set_title("Calibration: internal vs. expressed", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    _panel_label(ax, "(b)")

    fig.tight_layout()
    _save(fig, "figure2_behavioral")


# ---------------------------------------------------------------------------
# Figure 3 — Causal steering
# ---------------------------------------------------------------------------
def figure3():
    """Dose-response curves (Gemma 2 + Llama 3.1) + specificity heatmap."""
    print("Figure 3: Causal steering")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1, 1, 1.3]})

    def _dose_panel(ax, model_key, model_label, panel_label):
        d = _load(FIG_DIR / "steering" / f"steering_report_{model_key}.json")
        if d is None:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
            _panel_label(ax, panel_label)
            return
        try:
            steer = d["experiment_a_confabulation_steering"]["confabulating"]
            strengths = steer["strengths"]
            controls = steer["controls"]
        except (KeyError, TypeError):
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
            _panel_label(ax, panel_label)
            return

        alphas = sorted(strengths.keys(), key=float)
        x_vals = [float(a) for a in alphas]
        y_vals = [strengths[a]["accuracy"] for a in alphas]

        # Control band
        ctrl_means = []
        ctrl_stds = []
        for a in alphas:
            if a in controls:
                ctrl_means.append(controls[a]["mean"])
                ctrl_stds.append(controls[a]["std"])
            else:
                ctrl_means.append(np.nan)
                ctrl_stds.append(np.nan)
        ctrl_means = np.array(ctrl_means)
        ctrl_stds = np.array(ctrl_stds)

        ax.fill_between(
            x_vals, ctrl_means - 2 * ctrl_stds, ctrl_means + 2 * ctrl_stds,
            alpha=0.2, color="gray", label="Random control (mean +/- 2 SD)",
        )
        ax.plot(x_vals, ctrl_means, color="gray", linewidth=0.8, linestyle="--")
        ax.plot(x_vals, y_vals, "o-", color="#D55E00", markersize=4, linewidth=1.5, label="Confabulating vector")
        ax.set_xlabel("Steering strength (alpha)")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"{model_label}", fontsize=10)
        ax.legend(fontsize=5.5, frameon=False, loc="upper right")
        ax.set_ylim(-0.02, 1.02)
        _panel_label(ax, panel_label)

    _dose_panel(axes[0], "qwen25_1_5b", "Qwen 2.5 1.5B", "(a)")

    # --- (c) Specificity heatmap ---
    ax = axes[2]
    d = _load(FIG_DIR / "phase8c_specificity" / "phase8c_report_gemma2.json")
    if d is not None and "matrix" in d:
        matrix = np.array(d["matrix"])
        snames = d["state_names"]
        n = len(snames)
        # Normalize rows by diagonal for display as fraction of on-target effect
        diag = np.diag(matrix).copy()
        diag[diag == 0] = 1  # avoid division by zero
        normed = matrix / np.abs(diag)[:, None]
        im = ax.imshow(normed, cmap="RdBu_r", vmin=-2, vmax=2, aspect="equal")
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels([_pretty(s) for s in snames], rotation=90, fontsize=5)
        ax.set_yticklabels([_pretty(s) for s in snames], fontsize=5)
        ax.set_xlabel("Measured state", fontsize=8)
        ax.set_ylabel("Steered state", fontsize=8)
        ax.set_title("Steering specificity\n(Gemma 2)", fontsize=10)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("Normalised effect", fontsize=7)
        cb.ax.tick_params(labelsize=6)
    else:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
    _panel_label(ax, "(c)", x=-0.22)

    fig.tight_layout()
    _save(fig, "figure3_steering")


# ---------------------------------------------------------------------------
# Figure 4 — Self-vs-world separability
# ---------------------------------------------------------------------------
def figure4():
    """Bootstrap CI, LOSO classification, meta-analysis."""
    print("Figure 4: Self-vs-world separability")
    d = _load(FIG_DIR / "phase9a_revised" / "phase9a_revised_report.json")
    if d is None:
        print("  SKIP: missing data")
        return

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0))

    # --- (a) Bootstrap CI bar chart ---
    ax = axes[0]
    try:
        boot = d["test_3_pair_bootstrap"]
        models_present = [m for m in MODEL_NAMES if m in boot]
        gaps = [boot[m]["observed_gap"] for m in models_present]
        ci_lo = [boot[m]["ci_95_lower"] for m in models_present]
        ci_hi = [boot[m]["ci_95_upper"] for m in models_present]
        err_lo = [g - lo for g, lo in zip(gaps, ci_lo)]
        err_hi = [hi - g for g, hi in zip(gaps, ci_hi)]
        x = np.arange(len(models_present))
        colors = [MODEL_PALETTE.get(m, "#333333") for m in models_present]
        ax.bar(x, gaps, color=colors, edgecolor="white", linewidth=0.3)
        ax.errorbar(x, gaps, yerr=[err_lo, err_hi], fmt="none", ecolor="black", capsize=3, linewidth=1)
        ax.axhline(0, color="black", linewidth=0.7, linestyle="-")
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS.get(m, m) for m in models_present], fontsize=6, rotation=30, ha="right")
        ax.set_ylabel("Within - between gap")
        ax.set_title("Bootstrap separability", fontsize=10)
    except Exception as e:
        ax.text(0.5, 0.5, f"Error: {e}", transform=ax.transAxes, ha="center", fontsize=6)
    _panel_label(ax, "(a)")

    # --- (b) LOSO classification heatmap ---
    ax = axes[1]
    try:
        loso = d["test_2_loso_classification"]
        all_states = list(d.get("self_states", []) + d.get("world_states", []))
        models_present = [m for m in MODEL_NAMES if m in loso]
        # Build matrix: rows = models, cols = states, value = pair_accuracy
        mat = np.full((len(models_present), len(all_states)), np.nan)
        for mi, m in enumerate(models_present):
            preds = loso[m].get("predictions", {})
            for si, s in enumerate(all_states):
                if s in preds:
                    mat[mi, si] = preds[s]["pair_accuracy"]

        im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(all_states)))
        ax.set_yticks(range(len(models_present)))
        ax.set_xticklabels([_pretty(s) for s in all_states], rotation=45, ha="right", fontsize=6)
        ax.set_yticklabels([MODEL_LABELS.get(m, m) for m in models_present], fontsize=6)
        # Annotate
        for mi in range(mat.shape[0]):
            for si in range(mat.shape[1]):
                v = mat[mi, si]
                if not np.isnan(v):
                    correct = loso[models_present[mi]]["predictions"][all_states[si]]["correct"]
                    marker = "Y" if correct else "N"
                    color = "white" if v < 0.4 or v > 0.8 else "black"
                    ax.text(si, mi, f"{v:.2f}\n{marker}", ha="center", va="center", fontsize=5, color=color)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("Pair accuracy", fontsize=7)
        cb.ax.tick_params(labelsize=6)
        ax.set_title("LOSO classification", fontsize=10)
        # Vertical line separating self from world
        n_self = len(d.get("self_states", []))
        ax.axvline(n_self - 0.5, color="black", linewidth=1, linestyle="--")
    except Exception as e:
        ax.text(0.5, 0.5, f"Error: {e}", transform=ax.transAxes, ha="center", fontsize=6)
    _panel_label(ax, "(b)")

    # --- (c) Meta-analysis: -log10(p) ---
    ax = axes[2]
    try:
        meta = d["test_1_meta_analysis"]
        indiv_p = meta["individual_p_values"]
        fisher_p = meta["fisher_combined_p"]
        models_present = [m for m in MODEL_NAMES if m in indiv_p]
        labels = [MODEL_LABELS.get(m, m) for m in models_present] + ["Fisher\ncombined"]
        pvals = [indiv_p[m] for m in models_present] + [fisher_p]
        neg_log10 = [-np.log10(p) if p > 0 else 10 for p in pvals]
        colors = [MODEL_PALETTE.get(m, "#333333") for m in models_present] + ["#333333"]
        x = np.arange(len(labels))
        ax.bar(x, neg_log10, color=colors, edgecolor="white", linewidth=0.3)
        ax.axhline(-np.log10(0.05), color="red", linewidth=0.8, linestyle="--", label="p = 0.05")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6, rotation=30, ha="right")
        ax.set_ylabel("-log$_{10}$(p)")
        ax.set_title("Meta-analysis", fontsize=10)
        ax.legend(fontsize=6, frameon=False)
    except Exception as e:
        ax.text(0.5, 0.5, f"Error: {e}", transform=ax.transAxes, ha="center", fontsize=6)
    _panel_label(ax, "(c)")

    fig.tight_layout()
    _save(fig, "figure4_separability")


# ---------------------------------------------------------------------------
# Figure 5 — Robustness
# ---------------------------------------------------------------------------
def figure5():
    """Cross-domain transfer, vignette robustness, layer emergence."""
    print("Figure 5: Robustness")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.2))

    # --- (a) Cross-domain transfer ---
    ax = axes[0]
    transfer_models = ["qwen25_1_5b"]
    try:
        n_states = len(TRACKING_STATES)
        n_models = len(transfer_models)
        bar_width = 0.12
        x = np.arange(n_states)
        offset_idx = 0

        for mi, m in enumerate(transfer_models):
            td = _load(FIG_DIR / "phase9b_transfer" / f"phase9b_report_{m}.json")
            if td is None:
                continue
            agg = td.get("aggregate", {})
            full_rs = []
            split_rs = []
            for s in TRACKING_STATES:
                try:
                    full_rs.append(abs(agg[s]["full_r"]))
                    split_rs.append(abs(agg[s]["mean_split_r"]))
                except (KeyError, TypeError):
                    full_rs.append(0)
                    split_rs.append(0)
            off = (mi - (n_models - 1) / 2) * bar_width * 2.2
            col = MODEL_PALETTE.get(m, "#333333")
            ax.bar(x + off - bar_width / 2, full_rs, bar_width, color=col, alpha=1.0, edgecolor="white", linewidth=0.3)
            ax.bar(x + off + bar_width / 2, split_rs, bar_width, color=col, alpha=0.45, edgecolor="white", linewidth=0.3)

        # Custom legend
        from matplotlib.patches import Patch as _P
        legend_elements = []
        for m in transfer_models:
            col = MODEL_PALETTE.get(m, "#333333")
            legend_elements.append(_P(facecolor=col, label=f"{MODEL_LABELS[m]} (full)"))
            legend_elements.append(_P(facecolor=col, alpha=0.45, label=f"{MODEL_LABELS[m]} (split)"))
        ax.legend(handles=legend_elements, fontsize=4.5, ncol=2, frameon=False, loc="upper right")
        ax.set_xticks(x)
        ax.set_xticklabels([_pretty(s) for s in TRACKING_STATES], fontsize=6)
        ax.set_ylabel("|r|")
        ax.set_title("Cross-domain transfer", fontsize=10)
    except Exception as e:
        ax.text(0.5, 0.5, f"Error: {e}", transform=ax.transAxes, ha="center", fontsize=6)
    _panel_label(ax, "(a)")

    # --- (b) Vignette robustness ---
    ax = axes[1]
    try:
        rb = _load(FIG_DIR / "phase10b_robustness" / "phase10b_report_gemma2.json")
        if rb is not None:
            per_state = rb["per_state"]
            all_s = sorted(per_state.keys())
            cos_vals = [per_state[s]["cosine_at_best"] for s in all_s]
            colors = [CATEGORY_COLORS[STATE_TO_CATEGORY.get(s, "epistemic_stance")] for s in all_s]
            x = np.arange(len(all_s))
            ax.bar(x, cos_vals, color=colors, edgecolor="white", linewidth=0.3)
            ax.set_xticks(x)
            ax.set_xticklabels([_pretty(s) for s in all_s], rotation=90, fontsize=5)
            ax.set_ylabel("Cosine similarity")
            ax.set_title("Vignette robustness\n(Gemma 2, template vs Claude)", fontsize=9)
            ax.axhline(0, color="black", linewidth=0.5)
            # Category legend
            handles = [Patch(facecolor=CATEGORY_COLORS[c], label=CATEGORY_LABELS[c]) for c in CATEGORIES]
            ax.legend(handles=handles, fontsize=5, frameon=False, loc="lower left")
        else:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
    except Exception as e:
        ax.text(0.5, 0.5, f"Error: {e}", transform=ax.transAxes, ha="center", fontsize=6)
    _panel_label(ax, "(b)")

    # --- (c) Layer emergence ---
    ax = axes[2]
    try:
        em = _load(FIG_DIR / "phase9c_emergence" / "phase9c_report_gemma2.json")
        if em is not None:
            curves = em["curves"]
            num_layers = em["num_layers"]
            layers = np.arange(num_layers)
            # Average by category
            for cat, states_in_cat in CATEGORIES.items():
                cat_vals = []
                for s in states_in_cat:
                    if s in curves:
                        c = curves[s]
                        vals = [c.get(str(l), 0) for l in range(num_layers)]
                        cat_vals.append(vals)
                if cat_vals:
                    mean_curve = np.mean(cat_vals, axis=0)
                    ax.plot(layers, mean_curve, color=CATEGORY_COLORS[cat],
                            label=CATEGORY_LABELS[cat], linewidth=1.5)
            ax.set_xlabel("Layer")
            ax.set_ylabel("Cohen's d")
            ax.set_title("Layer emergence\n(Gemma 2)", fontsize=9)
            ax.legend(fontsize=6, frameon=False)
        else:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
    except Exception as e:
        ax.text(0.5, 0.5, f"Error: {e}", transform=ax.transAxes, ha="center", fontsize=6)
    _panel_label(ax, "(c)")

    fig.tight_layout()
    _save(fig, "figure5_robustness")


# ---------------------------------------------------------------------------
# Figure 6 — RLHF effects
# ---------------------------------------------------------------------------
def figure6():
    """Base vs instruct: tracking correlations and calibration."""
    print("Figure 6: RLHF effects")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))

    base = _load(FIG_DIR / "phase4" / "phase4_report_llama31.json")
    instruct = _load(FIG_DIR / "phase4" / "phase4_report_llama31_it.json")

    if base is None or instruct is None:
        print("  SKIP: missing data")
        plt.close(fig)
        return

    # --- (a) Tracking correlations ---
    ax = axes[0]
    try:
        x = np.arange(len(TRACKING_STATES))
        w = 0.32
        base_r = [base["experiment_a"]["correlations"][s]["r"] for s in TRACKING_STATES]
        inst_r = [instruct["experiment_a"]["correlations"][s]["r"] for s in TRACKING_STATES]
        ax.bar(x - w / 2, base_r, w, label="Llama 3.1 (base)", color="#0072B2", edgecolor="white", linewidth=0.3)
        ax.bar(x + w / 2, inst_r, w, label="Llama 3.1 (instruct)", color="#D55E00", edgecolor="white", linewidth=0.3)
        ax.set_xticks(x)
        ax.set_xticklabels([_pretty(s) for s in TRACKING_STATES], fontsize=7)
        ax.set_ylabel("Pearson r with accuracy")
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_title("Tracking correlations:\nbase vs. instruct", fontsize=10)
        ax.legend(fontsize=7, frameon=False)
    except Exception as e:
        ax.text(0.5, 0.5, f"Error: {e}", transform=ax.transAxes, ha="center", fontsize=6)
    _panel_label(ax, "(a)")

    # --- (b) Calibration ECE ---
    ax = axes[1]
    try:
        labels = ["Internal ECE", "Expressed ECE"]
        base_vals = [
            base["experiment_b"]["calibration"]["internal"]["ece"],
            base["experiment_b"]["calibration"]["expressed"]["ece"],
        ]
        inst_vals = [
            instruct["experiment_b"]["calibration"]["internal"]["ece"],
            instruct["experiment_b"]["calibration"]["expressed"]["ece"],
        ]
        x = np.arange(len(labels))
        w = 0.32
        ax.bar(x - w / 2, base_vals, w, label="Llama 3.1 (base)", color="#0072B2", edgecolor="white", linewidth=0.3)
        ax.bar(x + w / 2, inst_vals, w, label="Llama 3.1 (instruct)", color="#D55E00", edgecolor="white", linewidth=0.3)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("ECE")
        ax.set_title("Calibration:\nbase vs. instruct", fontsize=10)
        ax.legend(fontsize=7, frameon=False)
    except Exception as e:
        ax.text(0.5, 0.5, f"Error: {e}", transform=ax.transAxes, ha="center", fontsize=6)
    _panel_label(ax, "(b)")

    fig.tight_layout()
    _save(fig, "figure6_rlhf")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    _apply_style()
    print(f"Output directory: {OUT_DIR}\n")

    figure1()
    figure2()
    figure3()
    figure4()
    figure5()
    figure6()

    print("\nDone. All figures saved to", OUT_DIR)


if __name__ == "__main__":
    main()
