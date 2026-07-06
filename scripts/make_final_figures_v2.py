#!/usr/bin/env python3
"""Generate final 4 main figures + 2 supplementary for NMI submission (v2).

Fixes from v1:
  - All models shown in all applicable figures
  - No overlapping text (uses adjustText + numbered points)
  - Cleaner layout

Main figures:
  1. Epistemic geometry: (a) heatmap (Gemma 2), (b) PCA x5 models
  2. Causal steering: (a) dose-response x3 models overlaid, (b) dominance ratio x3 models
  3. Self-vs-world: (a) bootstrap x5, (b) LOSO x5, (c) meta-analysis x5
  4. RLHF: (a) correlations, (b) calibration

Supplementary:
  S1. Behavioral validation across 5 models
  S2. Robustness (transfer + vignette + emergence)

Usage:
    python scripts/make_final_figures_v2.py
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
STATE_PALETTE = {"certain": "#0072B2", "uncertain": "#D55E00",
                 "guessing": "#009E73", "confabulating": "#CC79A7"}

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


# ===================================================================
# Figure 1: Epistemic geometry — heatmap + PCA for ALL 5 models
# ===================================================================
def figure1():
    print("Figure 1: Epistemic geometry")
    report = _load(FIG_DIR / "phase9a_separability/phase9a_separability_report.json")
    if not report:
        print("  SKIP"); return

    # Layout: heatmap on left, 5 PCA panels on right (2 rows x 3 cols, last cell empty)
    fig = plt.figure(figsize=(7.1, 4.5))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.4, 1, 1, 1], hspace=0.45, wspace=0.35)
    ax_heat = fig.add_subplot(gs[:, 0])
    pca_axes = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[0, 3]),
                fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])]
    # Hide the 6th cell
    ax_legend = fig.add_subplot(gs[1, 3])
    ax_legend.axis("off")

    # (a) Heatmap — Gemma 2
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
        for i in range(n):
            for j in range(n):
                c = "white" if abs(sim[i,j]) > vmax*0.6 else "black"
                ax_heat.text(j, i, f"{sim[i,j]:.1f}", ha="center", va="center", fontsize=3.5, color=c)
        cb = fig.colorbar(im, ax=ax_heat, shrink=0.6, pad=0.02)
        cb.set_label("Cosine sim.", fontsize=7)
        cb.ax.tick_params(labelsize=5)
        ax_heat.set_title("Gemma 2 — state similarity", fontsize=9)
        for sp in ax_heat.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.3)
    _label(ax_heat, "a", x=-0.22)

    # (b) PCA panels for all 5 models
    for idx, model in enumerate(MODELS):
        ax = pca_axes[idx]
        mdata = report.get(model, {})
        if not mdata:
            ax.set_title(MODEL_LABELS.get(model, model), fontsize=8)
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
            continue

        snames = mdata["state_names"]
        sim = np.array(mdata["sim_matrix"])
        pca = PCA(n_components=2)
        coords = pca.fit_transform(sim)

        texts = []
        for i, s in enumerate(snames):
            cat = STATE_TO_CAT.get(s, "unknown")
            color = CAT_COLORS.get(cat, "gray")
            ax.scatter(coords[i, 0], coords[i, 1], c=color, s=20, zorder=3,
                       edgecolors="black", linewidths=0.2)
            texts.append(ax.text(coords[i, 0], coords[i, 1], SHORT.get(s, s),
                                 fontsize=4, ha="center", va="center", color="0.2"))

        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="0.6", lw=0.3),
                    force_text=(0.3, 0.3), expand=(1.2, 1.4))

        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})", fontsize=6)
        if idx in (0, 3):
            ax.set_ylabel(f"PC2", fontsize=6)
        ax.set_title(MODEL_LABELS.get(model, model), fontsize=8)
        ax.tick_params(labelsize=5)

    # Category legend in the empty cell
    handles = [Patch(facecolor=CAT_COLORS[c], edgecolor="black", linewidth=0.3,
                     label=CAT_LABELS[c]) for c in CATEGORIES]
    ax_legend.legend(handles=handles, loc="center", fontsize=7, frameon=False)
    _label(pca_axes[0], "b")

    _save(fig, "figure1_geometry")


# ===================================================================
# Figure 2: Causal steering — all 3 pilot models
# ===================================================================
def figure2():
    print("Figure 2: Causal steering")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.8),
                                    gridspec_kw={"width_ratios": [1.5, 1]})

    # (a) Dose-response — all 3 pilot models overlaid
    for model in PILOT_MODELS:
        sr = _load(FIG_DIR / f"steering/steering_report_{model}.json")
        if not sr:
            continue
        confab = sr["experiment_a_confabulation_steering"]["confabulating"]
        sdata = confab["strengths"]
        controls = confab.get("controls", {})

        strengths = sorted(float(s) for s in sdata)
        accs = [sdata[str(s)]["accuracy"] for s in strengths]
        color = MODEL_PALETTE[model]
        label = MODEL_LABELS[model]

        ax1.plot(strengths, accs, "o-", color=color, linewidth=1.3, markersize=3.5,
                 label=label, zorder=3)

        # Control band (only for first model to avoid clutter)
        if model == "qwen25_1_5b":
            cs, cm, csd = [], [], []
            for s in strengths:
                if str(s) in controls:
                    cs.append(s); cm.append(controls[str(s)]["mean"]); csd.append(controls[str(s)]["std"])
            if cm:
                cm, csd = np.array(cm), np.array(csd)
                ax1.fill_between(cs, cm - 2*csd, cm + 2*csd, color="0.8", alpha=0.25,
                                 label="Random control (± 2 SD)", zorder=1)

    ax1.set_xlabel("Steering strength (\u03b1)")
    ax1.set_ylabel("Accuracy")
    ax1.set_title("Confabulating vector steering")
    ax1.set_ylim(-0.02, 1.02)
    ax1.legend(fontsize=6, loc="upper right")
    _label(ax1, "a")

    # (b) Diagonal dominance — all 3 pilot models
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
        bars = ax2.bar(x, ratios, color=colors, alpha=0.85, edgecolor="black", linewidth=0.4)
        ax2.axhline(1.0, color="0.4", linewidth=0.5, linestyle="--")

        for i, (r, f) in enumerate(zip(ratios, frac_dom)):
            ax2.text(i, r + 0.05, f"{r:.1f}\u00d7\n({f:.0%})", ha="center", fontsize=6, va="bottom")

        ax2.set_xticks(x)
        ax2.set_xticklabels([MODEL_LABELS[m] for m in models_d], fontsize=8)
        ax2.set_ylabel("Diagonal dominance ratio")
        ax2.set_title("Steering specificity")
        ax2.set_ylim(0, max(ratios) * 1.35)

    _label(ax2, "b")
    fig.tight_layout(w_pad=3)
    _save(fig, "figure2_steering")


# ===================================================================
# Figure 3: Self-vs-world separability — all 5 models
# ===================================================================
def figure3():
    print("Figure 3: Self-vs-world separability")
    report = _load(FIG_DIR / "phase9a_revised/phase9a_revised_report.json")
    if not report:
        print("  SKIP"); return

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.8),
                              gridspec_kw={"width_ratios": [1, 1.4, 0.8]})

    # (a) Bootstrap CIs — all 5 models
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

    # (b) LOSO classification — all 5 models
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
                    marker = "Y" if correct else "N"
                    c = "white" if v < 0.3 or v > 0.8 else "black"
                    ax.text(j, i, f"{v:.0%}\n{marker}", ha="center", va="center",
                            fontsize=4.5, color=c, fontweight="bold" if not correct else "normal")

        ax.axvline(2.5, color="black", linewidth=1.2)
        ax.text(1, -0.8, "Self", ha="center", fontsize=6.5, fontweight="bold")
        ax.text(4, -0.8, "World", ha="center", fontsize=6.5, fontweight="bold")
        ax.set_xticks(range(n_s))
        ax.set_xticklabels([SHORT.get(s, s) for s in unc_states], rotation=40, ha="right", fontsize=5.5)
        ax.set_yticks(range(n_m))
        ax.set_yticklabels([MODEL_LABELS.get(m, m) for m in mlist_l], fontsize=6)
        ax.set_title("LOSO classification", fontsize=9)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.3)
    _label(ax, "b", x=-0.12)

    # (c) Meta-analysis — all 5 models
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

        labels = [MODEL_LABELS.get(m, m) for m in mlist_m] + ["Fisher\ncombined"]
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=5)
        ax.set_ylabel("\u2212log\u2081\u2080(p)", fontsize=8)
        ax.set_title("Meta-analysis", fontsize=9)
    _label(ax, "c")

    fig.tight_layout(w_pad=1.5)
    _save(fig, "figure3_separability")


# ===================================================================
# Figure 4: RLHF effects — Llama base vs instruct
# ===================================================================
def figure4():
    print("Figure 4: RLHF effects")
    base = _load(FIG_DIR / "phase4/phase4_report_llama31.json")
    inst = _load(FIG_DIR / "phase4/phase4_report_llama31_it.json")
    if not base or not inst:
        print("  SKIP"); return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.8),
                                    gridspec_kw={"width_ratios": [1.3, 1]})
    w = 0.32

    # (a) Correlations
    x = np.arange(len(TRACKING))
    br = [base["experiment_a"]["correlations"][s]["r"] for s in TRACKING]
    ir = [inst["experiment_a"]["correlations"][s]["r"] for s in TRACKING]
    ax1.bar(x - w/2, br, w, color="#0072B2", alpha=0.85, label="Base", edgecolor="black", linewidth=0.4)
    ax1.bar(x + w/2, ir, w, color="#D55E00", alpha=0.85, label="Instruct", edgecolor="black", linewidth=0.4)
    ax1.axhline(0, color="0.4", linewidth=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([s.capitalize() for s in TRACKING], fontsize=8)
    ax1.set_ylabel("Pearson r with accuracy", fontsize=9)
    ax1.set_title("Tracking correlations:\nLlama 3.1 base vs. instruct", fontsize=10)
    ax1.legend(fontsize=7)
    _label(ax1, "a")

    # (b) Calibration
    bc = base["experiment_b"]["calibration"]
    ic = inst["experiment_b"]["calibration"]
    labels = ["Internal ECE", "Expressed ECE"]
    bv = [bc["internal"]["ece"], bc["expressed"]["ece"]]
    iv = [ic["internal"]["ece"], ic["expressed"]["ece"]]
    x2 = np.arange(2)
    ax2.bar(x2 - w/2, bv, w, color="#0072B2", alpha=0.85, label="Base", edgecolor="black", linewidth=0.4)
    ax2.bar(x2 + w/2, iv, w, color="#D55E00", alpha=0.85, label="Instruct", edgecolor="black", linewidth=0.4)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylabel("ECE", fontsize=9)
    ax2.set_title("Calibration:\nLlama 3.1 base vs. instruct", fontsize=10)
    ax2.legend(fontsize=7)
    _label(ax2, "b")

    fig.tight_layout(w_pad=3)
    _save(fig, "figure4_rlhf")


# ===================================================================
# Supplementary S1: Behavioral validation — all 5 models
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
        ax1.bar(x + offsets[k]*w, rs, w, color=STATE_PALETTE[state],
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
    ax2.bar(x - w2/2, ie, w2, color="#0072B2", alpha=0.8, label="Internal ECE", edgecolor="black", linewidth=0.3)
    ax2.bar(x + w2/2, ee, w2, color="#D55E00", alpha=0.8, label="Expressed ECE", edgecolor="black", linewidth=0.3)
    ax2.set_xticks(x)
    ax2.set_xticklabels([MODEL_LABELS[m] for m in MODELS], fontsize=7)
    ax2.set_ylabel("Expected Calibration Error")
    ax2.set_title("Internal vs. expressed calibration")
    ax2.legend(fontsize=7)
    _label(ax2, "b")
    fig.tight_layout(w_pad=3)
    _save(fig, "figure_s1_behavioral")


# ===================================================================
# Supplementary S2: Robustness — all applicable models
# ===================================================================
def figure_s2():
    print("Supp. Fig. S2: Robustness")
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.8))

    # (a) Cross-domain transfer — all 3 pilot models
    ax = axes[0]
    x = np.arange(len(TRACKING))
    w = 0.13
    for k, m in enumerate(PILOT_MODELS):
        tr = _load(FIG_DIR / f"phase9b_transfer/phase9b_report_{m}.json")
        if not tr:
            continue
        agg = tr.get("aggregate", {})
        full_r = [abs(agg.get(s, {}).get("full_r", 0)) for s in TRACKING]
        split_r = [abs(agg.get(s, {}).get("mean_split_r", 0)) for s in TRACKING]
        offset = (k - 1) * w * 2.2
        color = MODEL_PALETTE[m]
        light = f"{color}88"
        ax.bar(x + offset - w/2, full_r, w, color=color, edgecolor="black", linewidth=0.3)
        ax.bar(x + offset + w/2, split_r, w, color=color, edgecolor="black", linewidth=0.3, alpha=0.45)
    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in TRACKING], fontsize=6)
    ax.set_ylabel("|r|", fontsize=8)
    ax.set_title("Cross-domain transfer", fontsize=9)
    _label(ax, "a")

    # (b) Vignette robustness — Gemma 2 + Llama 3.1
    ax = axes[1]
    for mi, model in enumerate(PILOT_MODELS):
        rob = _load(FIG_DIR / f"phase10b_robustness/phase10b_report_{model}.json")
        if not rob:
            continue
        ps = rob.get("per_state", {})
        states = sorted(ps.keys())
        cosines = [ps[s]["cosine_at_best"] for s in states]
        x_pos = np.arange(len(states))
        offset = (mi - 0.5) * 0.35
        color = MODEL_PALETTE[model]
        ax.bar(x_pos + offset, cosines, 0.33, color=color, alpha=0.75,
               edgecolor="black", linewidth=0.2, label=MODEL_LABELS[model])
    if states:
        ax.set_xticks(range(len(states)))
        ax.set_xticklabels([SHORT.get(s, s) for s in states], rotation=55, ha="right", fontsize=4.5)
    ax.axhline(0.9, color="red", linewidth=0.4, linestyle=":", alpha=0.5)
    ax.set_ylabel("Cosine similarity", fontsize=7)
    ax.set_title("Template vs. Claude\nvignettes", fontsize=9)
    ax.legend(fontsize=5)
    _label(ax, "b")

    # (c) Layer emergence — all 5 models averaged
    ax = axes[2]
    for model in MODELS:
        emg = _load(FIG_DIR / f"phase9c_emergence/phase9c_report_{model}.json")
        if not emg:
            continue
        curves = emg["curves"]
        # Average all states
        all_layers = sorted(set(int(l) for s in curves for l in curves[s]))
        vals = []
        for s in curves:
            vals.append([curves[s].get(str(l), 0) for l in all_layers])
        mean_d = np.mean(vals, axis=0)
        # Normalize x to % of network depth for cross-model comparison
        pct = [l / (emg["num_layers"] - 1) * 100 for l in all_layers]
        ax.plot(pct, mean_d, linewidth=1, color=MODEL_PALETTE[model],
                label=MODEL_LABELS[model], alpha=0.8)
    ax.set_xlabel("Network depth (%)", fontsize=7)
    ax.set_ylabel("Mean Cohen's d", fontsize=7)
    ax.set_title("Layer emergence\n(all models)", fontsize=9)
    ax.legend(fontsize=5)
    _label(ax, "c")

    fig.tight_layout(w_pad=1.5)
    _save(fig, "figure_s2_robustness")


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
