#!/usr/bin/env python3
"""Phase 9c: Layer emergence curves for epistemic state representations.

For each model, computes Cohen's d (effect size) between state-present and
neutral activations at every layer. This reveals WHERE in the network each
epistemic state emerges and whether different state categories emerge at
different depths.

Uses cached HDF5 activations — no model loading needed.

Key outputs:
  - Per-model emergence curve plots (Cohen's d vs layer for all 15 states)
  - Cross-model comparison of emergence patterns
  - Emergence order analysis (which states emerge first?)
  - JSON report

Usage:
    python scripts/run_phase9c_emergence.py --model qwen25_1_5b
    python scripts/run_phase9c_emergence.py --model all
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.loader import get_model_config, list_model_names
from src.models.activations import load_activations
from src.vectors.extraction import (
    compute_contrastive_vector,
    EpistemicVector,
    compute_activation_projection,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    force=True,
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)

PILOT_MODELS = ["qwen25_1_5b"]
ALL_MODELS = PILOT_MODELS

ALL_STATES = [
    "analogizing", "asserting", "certain", "confabulating", "contested",
    "deriving", "established_consensus", "estimating", "guessing", "hedging",
    "recalling", "recently_revised", "speculating", "uncertain",
    "unknown_to_science",
]

# Category assignments for coloring
CATEGORIES = {
    "self_knowledge": ["certain", "uncertain", "guessing", "confabulating"],
    "world_knowledge": ["established_consensus", "contested", "recently_revised", "unknown_to_science"],
    "reasoning_mode": ["analogizing", "deriving", "estimating", "speculating"],
    "epistemic_stance": ["asserting", "hedging", "recalling"],
}

CATEGORY_COLORS = {
    "self_knowledge": "#E91E63",
    "world_knowledge": "#2196F3",
    "reasoning_mode": "#4CAF50",
    "epistemic_stance": "#FF9800",
}

VECTORS_DIR = Path("data/vectors")


def get_state_category(state_name: str) -> str:
    for cat, states in CATEGORIES.items():
        if state_name in states:
            return cat
    return "unknown"


def compute_cohens_d_per_layer(
    model_short: str,
    state_name: str,
) -> dict[int, float]:
    """Compute Cohen's d at each layer for a given state.

    Loads cached present/neutral activations and computes the effect size
    of the contrastive direction at each layer.

    Returns dict mapping layer -> Cohen's d value.
    """
    present_path = VECTORS_DIR / f"{model_short}_{state_name}_present.h5"
    neutral_path = VECTORS_DIR / f"{model_short}_{state_name}_neutral.h5"

    if not present_path.exists() or not neutral_path.exists():
        logger.warning(f"Missing activations for {model_short}/{state_name}")
        return {}

    present_acts = load_activations(present_path)
    neutral_acts = load_activations(neutral_path)

    common_layers = sorted(set(present_acts.keys()) & set(neutral_acts.keys()))

    cohens_d = {}
    for layer in common_layers:
        p = present_acts[layer]  # (num_pairs, hidden_dim)
        n = neutral_acts[layer]  # (num_pairs, hidden_dim)

        # Compute contrastive vector at this layer
        vec, norm = compute_contrastive_vector(p, n, normalize=True)

        # Create EpistemicVector for projection
        ev = EpistemicVector(
            state_name=state_name,
            layer=layer,
            vector=vec,
            norm=norm,
            num_pairs=p.shape[0],
            model_name=model_short,
        )

        # Project both sets onto the contrastive direction
        proj_p = compute_activation_projection(p, ev)
        proj_n = compute_activation_projection(n, ev)

        # Cohen's d = (mean_p - mean_n) / pooled_std
        mean_diff = proj_p.mean() - proj_n.mean()
        pooled_std = np.sqrt((proj_p.var() + proj_n.var()) / 2)
        d = mean_diff / (pooled_std + 1e-10)

        cohens_d[layer] = float(d)

    return cohens_d


def run_emergence_for_model(
    model_name: str,
    output_dir: Path = Path("paper/figures/phase9c_emergence"),
) -> dict | None:
    """Compute and plot layer emergence curves for a single model."""
    config = get_model_config(model_name)
    model_short = config.short_name
    num_layers = config.num_layers
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"\n{'='*60}")
    logger.info(f"Phase 9c: Layer emergence for {model_name} ({num_layers} layers)")
    logger.info(f"{'='*60}")

    # Compute Cohen's d curves for all states
    all_curves = {}
    available_states = []

    for state in ALL_STATES:
        d_curve = compute_cohens_d_per_layer(model_short, state)
        if d_curve:
            all_curves[state] = d_curve
            available_states.append(state)
            layers = sorted(d_curve.keys())
            peak_layer = max(layers, key=lambda l: d_curve[l])
            peak_d = d_curve[peak_layer]
            logger.info(f"  {state:25s}: peak d={peak_d:.2f} at layer {peak_layer}/{num_layers-1} ({peak_layer/(num_layers-1)*100:.0f}%)")

    if not available_states:
        logger.warning(f"No states available for {model_name}")
        return None

    # --- Analysis ---

    # Peak layer per state
    peak_layers = {}
    peak_ds = {}
    for state in available_states:
        layers = sorted(all_curves[state].keys())
        peak = max(layers, key=lambda l: all_curves[state][l])
        peak_layers[state] = peak
        peak_ds[state] = all_curves[state][peak]

    # Emergence order: sort by the layer at which d first exceeds 50% of peak
    emergence_order = {}
    for state in available_states:
        layers = sorted(all_curves[state].keys())
        peak_d = peak_ds[state]
        threshold = peak_d * 0.5
        for l in layers:
            if all_curves[state][l] >= threshold:
                emergence_order[state] = l
                break
        else:
            emergence_order[state] = layers[-1]

    sorted_emergence = sorted(emergence_order.items(), key=lambda x: x[1])

    logger.info(f"\nEmergence order (layer where d first reaches 50% of peak):")
    for state, layer in sorted_emergence:
        cat = get_state_category(state)
        logger.info(f"  {layer:3d} ({layer/(num_layers-1)*100:4.0f}%): {state} [{cat}]")

    # Category-level emergence
    category_emergence = {}
    for cat, states in CATEGORIES.items():
        cat_layers = [emergence_order[s] for s in states if s in emergence_order]
        if cat_layers:
            category_emergence[cat] = {
                "mean_layer": float(np.mean(cat_layers)),
                "std_layer": float(np.std(cat_layers)),
                "mean_pct": float(np.mean(cat_layers) / (num_layers - 1) * 100),
            }

    # --- Plots ---

    # Plot 1: All states, colored by category
    plot_emergence_curves(all_curves, available_states, num_layers, model_short, output_dir)

    # Plot 2: Category-averaged curves
    plot_category_curves(all_curves, available_states, num_layers, model_short, output_dir)

    # Plot 3: Peak layer distribution
    plot_peak_distribution(peak_layers, peak_ds, num_layers, model_short, output_dir)

    # --- Report ---
    report = {
        "model": model_short,
        "num_layers": num_layers,
        "states_analyzed": available_states,
        "peak_layers": peak_layers,
        "peak_cohens_d": peak_ds,
        "emergence_order": {s: int(l) for s, l in sorted_emergence},
        "category_emergence": category_emergence,
        "curves": {s: {str(l): d for l, d in curve.items()} for s, curve in all_curves.items()},
    }

    report_path = output_dir / f"phase9c_report_{model_short}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Saved report to {report_path}")

    return report


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_emergence_curves(
    all_curves: dict,
    states: list[str],
    num_layers: int,
    model_short: str,
    output_dir: Path,
) -> None:
    """Plot Cohen's d vs layer for all states, colored by category."""
    fig, ax = plt.subplots(1, 1, figsize=(14, 7))

    for state in states:
        curve = all_curves[state]
        layers = sorted(curve.keys())
        ds = [curve[l] for l in layers]
        cat = get_state_category(state)
        color = CATEGORY_COLORS.get(cat, "gray")

        ax.plot(layers, ds, linewidth=1.5, color=color, alpha=0.7, label=state)

    ax.set_xlabel("Layer", fontsize=12)
    ax.set_ylabel("Cohen's d", fontsize=12)
    ax.set_title(f"Epistemic State Emergence — {model_short}\n"
                 f"(Cohen's d between state-present and neutral activations)", fontsize=13)

    # Add mid-layer region shading
    mid_start = num_layers // 3
    mid_end = 2 * num_layers // 3
    ax.axvspan(mid_start, mid_end, alpha=0.08, color="gray", label="Mid layers (steering target)")

    # Category legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color=CATEGORY_COLORS["self_knowledge"], lw=2, label="Self-knowledge"),
        Line2D([0], [0], color=CATEGORY_COLORS["world_knowledge"], lw=2, label="World-knowledge"),
        Line2D([0], [0], color=CATEGORY_COLORS["reasoning_mode"], lw=2, label="Reasoning mode"),
        Line2D([0], [0], color=CATEGORY_COLORS["epistemic_stance"], lw=2, label="Epistemic stance"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=9)

    ax.set_xlim(0, num_layers - 1)
    ax.grid(alpha=0.2)
    plt.tight_layout()

    out_path = output_dir / f"emergence_curves_{model_short}.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved emergence curves to {out_path}")


def plot_category_curves(
    all_curves: dict,
    states: list[str],
    num_layers: int,
    model_short: str,
    output_dir: Path,
) -> None:
    """Plot category-averaged emergence curves with ±1 SD bands."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))

    for cat, cat_states in CATEGORIES.items():
        cat_available = [s for s in cat_states if s in all_curves]
        if not cat_available:
            continue

        # Collect all layers
        all_layers = set()
        for s in cat_available:
            all_layers.update(all_curves[s].keys())
        layers = sorted(all_layers)

        # Build matrix
        matrix = []
        for s in cat_available:
            row = [all_curves[s].get(l, 0) for l in layers]
            matrix.append(row)
        matrix = np.array(matrix)

        mean_d = matrix.mean(axis=0)
        std_d = matrix.std(axis=0)

        color = CATEGORY_COLORS[cat]
        ax.plot(layers, mean_d, linewidth=2, color=color, label=f"{cat} (n={len(cat_available)})")
        ax.fill_between(layers, mean_d - std_d, mean_d + std_d, alpha=0.15, color=color)

    ax.set_xlabel("Layer", fontsize=12)
    ax.set_ylabel("Mean Cohen's d", fontsize=12)
    ax.set_title(f"Category-Averaged Emergence — {model_short}", fontsize=13)
    ax.legend(fontsize=10)
    ax.set_xlim(0, num_layers - 1)
    ax.grid(alpha=0.2)
    plt.tight_layout()

    out_path = output_dir / f"category_emergence_{model_short}.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved category emergence to {out_path}")


def plot_peak_distribution(
    peak_layers: dict,
    peak_ds: dict,
    num_layers: int,
    model_short: str,
    output_dir: Path,
) -> None:
    """Scatter plot: peak layer vs peak Cohen's d for each state."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    for state in peak_layers:
        cat = get_state_category(state)
        color = CATEGORY_COLORS.get(cat, "gray")
        layer = peak_layers[state]
        d = peak_ds[state]
        ax.scatter(layer, d, color=color, s=100, zorder=3, edgecolors="black", linewidth=0.5)
        ax.annotate(state, (layer, d), fontsize=7, ha="center", va="bottom",
                    xytext=(0, 5), textcoords="offset points")

    ax.set_xlabel("Peak layer", fontsize=12)
    ax.set_ylabel("Peak Cohen's d", fontsize=12)
    ax.set_title(f"Peak Discriminability per State — {model_short}", fontsize=13)
    ax.set_xlim(-1, num_layers)
    ax.grid(alpha=0.2)

    # Add category legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=CATEGORY_COLORS[cat],
               markersize=10, label=cat.replace("_", " ").title())
        for cat in CATEGORY_COLORS
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=9)

    plt.tight_layout()
    out_path = output_dir / f"peak_distribution_{model_short}.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved peak distribution to {out_path}")


# ---------------------------------------------------------------------------
# Cross-model comparison
# ---------------------------------------------------------------------------

def plot_cross_model_comparison(
    reports: list[dict],
    output_dir: Path,
) -> None:
    """Compare emergence patterns across models."""
    if len(reports) < 2:
        return

    fig, axes = plt.subplots(1, len(reports), figsize=(6 * len(reports), 5), sharey=True)
    if len(reports) == 1:
        axes = [axes]

    key_states = ["certain", "confabulating", "uncertain", "guessing",
                  "established_consensus", "contested"]

    for ax, report in zip(axes, reports):
        model = report["model"]
        num_layers = report["num_layers"]
        curves = report["curves"]

        for state in key_states:
            if state not in curves:
                continue
            curve = curves[state]
            layers = sorted([int(l) for l in curve.keys()])
            ds = [curve[str(l)] for l in layers]
            cat = get_state_category(state)
            color = CATEGORY_COLORS.get(cat, "gray")
            linestyle = "-" if state in ["certain", "confabulating", "established_consensus"] else "--"
            ax.plot(layers, ds, linewidth=1.5, color=color, linestyle=linestyle, label=state)

        ax.set_title(model, fontsize=12, fontweight="bold")
        ax.set_xlabel("Layer")
        ax.set_xlim(0, num_layers - 1)
        ax.grid(alpha=0.2)

    axes[0].set_ylabel("Cohen's d")
    axes[-1].legend(fontsize=7, loc="upper left")
    fig.suptitle("Cross-Model Emergence Comparison (Key States)", fontsize=13, y=1.02)
    plt.tight_layout()

    out_path = output_dir / "cross_model_emergence.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved cross-model comparison to {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Phase 9c: Layer emergence curves")
    parser.add_argument("--model", type=str, default="all",
                        help="Model name or 'all' for all available models")
    parser.add_argument("--output-dir", type=str,
                        default="paper/figures/phase9c_emergence")
    args = parser.parse_args()

    if args.model == "all":
        models = ALL_MODELS
    elif args.model == "pilot":
        models = PILOT_MODELS
    else:
        models = [args.model]

    output_dir = Path(args.output_dir)
    reports = []

    for model_name in models:
        try:
            report = run_emergence_for_model(model_name, output_dir=output_dir)
            if report:
                reports.append(report)
        except Exception as e:
            logger.error(f"Failed for {model_name}: {e}", exc_info=True)
            continue

    # Cross-model comparison
    if len(reports) >= 2:
        plot_cross_model_comparison(reports, output_dir)


if __name__ == "__main__":
    main()
