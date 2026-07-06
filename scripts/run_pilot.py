#!/usr/bin/env python3
"""Run the pilot separability check for epistemic state vectors.

Phase 3 of the epistemic vectors project. Extracts activations from all
vignette pairs, computes contrastive direction vectors, and tests whether
epistemic states are geometrically separable in activation space.

This is the go/no-go check before scaling to 100 pairs per state.

Usage:
    python scripts/run_pilot.py --model qwen25_1_5b
    python scripts/run_pilot.py --model gemma4_e4b
    python scripts/run_pilot.py --model qwen25_1_5b
    python scripts/run_pilot.py --model all
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.activations import ExtractionConfig, extract_and_cache
from src.models.loader import ModelWrapper, get_model_config, list_model_names
from src.taxonomy.states import ALL_STATES, EpistemicCategory, STATES_BY_CATEGORY
from src.taxonomy.vignettes import VignetteSet, load_vignettes
from src.vectors.extraction import (
    EpistemicVector,
    compute_contrastive_vector,
    extract_epistemic_vectors,
    find_best_layer,
    save_vectors,
)
from src.vectors.geometry import (
    compute_cosine_similarity_matrix,
    compute_full_analysis,
    compute_layer_discriminability,
    test_personal_vs_world_separation,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PILOT_MODELS = ["qwen25_1_5b"]

# Category colors for plots
CATEGORY_COLORS = {
    "self_knowledge": "#1f77b4",     # blue
    "world_knowledge": "#d62728",    # red
    "reasoning_mode": "#2ca02c",     # green
    "epistemic_stance": "#9467bd",   # purple
}

# Readable category labels
CATEGORY_LABELS = {
    "self_knowledge": "Self-Knowledge",
    "world_knowledge": "World-Knowledge",
    "reasoning_mode": "Reasoning Mode",
    "epistemic_stance": "Epistemic Stance",
}

STATE_TO_CATEGORY = {s.id: s.category.value for s in ALL_STATES}


# ---------------------------------------------------------------------------
# Step 1: Extract activations
# ---------------------------------------------------------------------------

def extract_all_activations(
    model: ModelWrapper,
    vignette_sets: dict[str, VignetteSet],
    force: bool = False,
) -> tuple[dict[str, dict[int, np.ndarray]], dict[str, dict[int, np.ndarray]]]:
    """Extract and cache activations for all vignette pairs.

    Returns:
        (present_acts, neutral_acts): Each is state_name -> layer -> (n_pairs, hidden_dim).
    """
    config = ExtractionConfig(
        layers=None,  # all layers
        token_position="last",
    )
    short = model.config.short_name

    present_acts = {}
    neutral_acts = {}

    for state_name, vset in sorted(vignette_sets.items()):
        logger.info(f"Extracting: {state_name} ({vset.num_pairs} pairs)")

        p_acts = extract_and_cache(
            model,
            vset.present_prompts,
            cache_name=f"{short}_{state_name}_present",
            config=config,
            force=force,
        )
        n_acts = extract_and_cache(
            model,
            vset.neutral_prompts,
            cache_name=f"{short}_{state_name}_neutral",
            config=config,
            force=force,
        )

        present_acts[state_name] = p_acts
        neutral_acts[state_name] = n_acts

    return present_acts, neutral_acts


# ---------------------------------------------------------------------------
# Step 2: Compute contrastive vectors
# ---------------------------------------------------------------------------

def compute_all_vectors(
    present_acts: dict[str, dict[int, np.ndarray]],
    neutral_acts: dict[str, dict[int, np.ndarray]],
    model_name: str,
) -> dict[str, dict[int, EpistemicVector]]:
    """Compute contrastive vectors for all states at all layers.

    Returns:
        state_name -> layer -> EpistemicVector
    """
    all_vectors = {}

    for state_name in sorted(present_acts.keys()):
        vectors = extract_epistemic_vectors(
            activations_present=present_acts[state_name],
            activations_neutral=neutral_acts[state_name],
            state_name=state_name,
            model_name=model_name,
            normalize=True,
        )
        all_vectors[state_name] = vectors

    return all_vectors


# ---------------------------------------------------------------------------
# Step 3: Find best layer per state
# ---------------------------------------------------------------------------

def find_best_layers(
    all_vectors: dict[str, dict[int, EpistemicVector]],
    present_acts: dict[str, dict[int, np.ndarray]],
    neutral_acts: dict[str, dict[int, np.ndarray]],
) -> dict[str, int]:
    """Find the most discriminative layer for each epistemic state."""
    best_layers = {}
    for state_name, layer_vecs in all_vectors.items():
        best_l = find_best_layer(
            layer_vecs, present_acts[state_name], neutral_acts[state_name]
        )
        best_layers[state_name] = best_l
    return best_layers


# ---------------------------------------------------------------------------
# Step 4: Geometry analysis at best layers
# ---------------------------------------------------------------------------

def run_geometry_analysis(
    all_vectors: dict[str, dict[int, EpistemicVector]],
    best_layers: dict[str, int],
    present_acts: dict[str, dict[int, np.ndarray]],
    neutral_acts: dict[str, dict[int, np.ndarray]],
    model_name: str,
) -> dict:
    """Run the full geometric analysis."""
    # Get vectors at each state's best layer
    best_vectors = {
        state: all_vectors[state][layer]
        for state, layer in best_layers.items()
        if layer in all_vectors[state]
    }

    # Also get vectors at a single shared layer (median of best layers)
    median_layer = int(np.median(list(best_layers.values())))
    shared_vectors = {
        state: layer_vecs[median_layer]
        for state, layer_vecs in all_vectors.items()
        if median_layer in layer_vecs
    }

    # Cosine similarities (at shared layer for fair comparison)
    sim_matrix, state_names = compute_cosine_similarity_matrix(shared_vectors)

    # Key hypothesis test
    separability = test_personal_vs_world_separation(shared_vectors)

    # PCA
    full_analysis = compute_full_analysis(shared_vectors)

    # Layer discriminability
    vectors_by_layer = {}
    layers = sorted(next(iter(all_vectors.values())).keys())
    for l in layers:
        vectors_by_layer[l] = {
            state: vecs[l] for state, vecs in all_vectors.items() if l in vecs
        }
    discriminability = compute_layer_discriminability(vectors_by_layer)

    # Cohen's d at best layer per state
    cohens_d = {}
    for state_name, layer in best_layers.items():
        vec = all_vectors[state_name][layer]
        p_proj = present_acts[state_name][layer] @ vec.direction
        n_proj = neutral_acts[state_name][layer] @ vec.direction
        d = (p_proj.mean() - n_proj.mean()) / (
            np.sqrt((p_proj.var() + n_proj.var()) / 2) + 1e-10
        )
        cohens_d[state_name] = float(d)

    return {
        "sim_matrix": sim_matrix,
        "state_names": state_names,
        "separability": separability,
        "full_analysis": full_analysis,
        "discriminability": discriminability,
        "median_layer": median_layer,
        "best_layers": best_layers,
        "cohens_d": cohens_d,
        "best_vectors": best_vectors,
        "shared_vectors": shared_vectors,
    }


# ---------------------------------------------------------------------------
# Step 5: Visualization
# ---------------------------------------------------------------------------

def plot_cosine_heatmap(
    sim_matrix: np.ndarray,
    state_names: list[str],
    model_name: str,
    output_dir: Path,
) -> None:
    """Plot cosine similarity heatmap between all epistemic state vectors."""
    fig, ax = plt.subplots(figsize=(12, 10))

    # Order states by category for visual clustering
    category_order = [
        "self_knowledge", "world_knowledge", "reasoning_mode", "epistemic_stance"
    ]
    ordered_indices = []
    ordered_names = []
    for cat in category_order:
        for i, name in enumerate(state_names):
            if STATE_TO_CATEGORY.get(name) == cat:
                ordered_indices.append(i)
                ordered_names.append(name)

    reordered = sim_matrix[np.ix_(ordered_indices, ordered_indices)]

    mask = np.zeros_like(reordered, dtype=bool)
    np.fill_diagonal(mask, True)

    sns.heatmap(
        reordered,
        mask=mask,
        xticklabels=ordered_names,
        yticklabels=ordered_names,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        square=True,
        ax=ax,
        cbar_kws={"label": "Cosine Similarity", "shrink": 0.8},
    )

    # Add category dividers
    cat_sizes = []
    for cat in category_order:
        n = sum(1 for name in ordered_names if STATE_TO_CATEGORY.get(name) == cat)
        cat_sizes.append(n)

    cumulative = 0
    for i, size in enumerate(cat_sizes[:-1]):
        cumulative += size
        ax.axhline(y=cumulative, color="black", linewidth=2)
        ax.axvline(x=cumulative, color="black", linewidth=2)

    ax.set_title(f"Epistemic State Vector Cosine Similarities\n{model_name}", fontsize=14)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()

    path = output_dir / f"cosine_similarity_{model_name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {path}")


def plot_pca_scatter(
    full_analysis,
    model_name: str,
    output_dir: Path,
) -> None:
    """Plot 2D PCA scatter of epistemic vectors, colored by category."""
    projections = full_analysis.pca_projections
    state_names = full_analysis.state_names
    var_explained = full_analysis.pca_explained_variance

    fig, ax = plt.subplots(figsize=(10, 8))

    for i, name in enumerate(state_names):
        cat = STATE_TO_CATEGORY.get(name, "unknown")
        color = CATEGORY_COLORS.get(cat, "gray")
        label = CATEGORY_LABELS.get(cat, cat)

        ax.scatter(
            projections[i, 0],
            projections[i, 1],
            c=color,
            s=120,
            edgecolors="white",
            linewidth=0.5,
            zorder=3,
        )
        ax.annotate(
            name,
            (projections[i, 0], projections[i, 1]),
            fontsize=8,
            ha="left",
            va="bottom",
            xytext=(5, 5),
            textcoords="offset points",
        )

    # Legend (deduplicated)
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=CATEGORY_COLORS[cat], label=CATEGORY_LABELS[cat])
        for cat in ["self_knowledge", "world_knowledge", "reasoning_mode", "epistemic_stance"]
    ]
    ax.legend(handles=handles, loc="best", fontsize=10)

    ax.set_xlabel(f"PC1 ({var_explained[0]:.1%} variance)", fontsize=12)
    ax.set_ylabel(f"PC2 ({var_explained[1]:.1%} variance)", fontsize=12)
    ax.set_title(f"PCA of Epistemic State Vectors\n{model_name}", fontsize=14)
    ax.axhline(y=0, color="gray", linewidth=0.5, linestyle="--")
    ax.axvline(x=0, color="gray", linewidth=0.5, linestyle="--")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    path = output_dir / f"pca_scatter_{model_name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {path}")


def plot_layer_discriminability(
    discriminability: dict[int, float],
    best_layers: dict[str, int],
    model_name: str,
    num_layers: int,
    output_dir: Path,
) -> None:
    """Plot mean vector norm across layers, showing where epistemic states are strongest."""
    fig, ax = plt.subplots(figsize=(12, 5))

    layers = sorted(discriminability.keys())
    norms = [discriminability[l] for l in layers]

    ax.plot(layers, norms, "b-", linewidth=2, label="Mean vector norm")
    ax.fill_between(layers, norms, alpha=0.2)

    # Mark best layers for each state
    best_layer_counts = {}
    for state, l in best_layers.items():
        best_layer_counts[l] = best_layer_counts.get(l, 0) + 1

    for l, count in best_layer_counts.items():
        ax.axvline(x=l, color="red", alpha=0.3, linewidth=1, linestyle="--")

    # Mark middle third
    mid_start = num_layers // 3
    mid_end = 2 * num_layers // 3
    ax.axvspan(mid_start, mid_end, alpha=0.1, color="green", label="Middle third")

    ax.set_xlabel("Layer", fontsize=12)
    ax.set_ylabel("Mean Contrastive Vector Norm", fontsize=12)
    ax.set_title(f"Layer Discriminability — {model_name}", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    path = output_dir / f"layer_discriminability_{model_name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {path}")


def plot_cohens_d(
    cohens_d: dict[str, float],
    model_name: str,
    output_dir: Path,
) -> None:
    """Bar chart of Cohen's d per epistemic state at best layer."""
    fig, ax = plt.subplots(figsize=(12, 5))

    # Sort by category then by name
    category_order = [
        "self_knowledge", "world_knowledge", "reasoning_mode", "epistemic_stance"
    ]
    ordered = []
    for cat in category_order:
        for state in sorted(cohens_d.keys()):
            if STATE_TO_CATEGORY.get(state) == cat:
                ordered.append(state)

    values = [cohens_d[s] for s in ordered]
    colors = [CATEGORY_COLORS.get(STATE_TO_CATEGORY.get(s, ""), "gray") for s in ordered]

    bars = ax.bar(range(len(ordered)), values, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_xticks(range(len(ordered)))
    ax.set_xticklabels(ordered, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Cohen's d (effect size)", fontsize=12)
    ax.set_title(f"Epistemic State Separability (Cohen's d at Best Layer)\n{model_name}", fontsize=14)

    # Reference lines
    ax.axhline(y=0.8, color="gray", linewidth=1, linestyle="--", alpha=0.5)
    ax.text(len(ordered) - 0.5, 0.85, "large effect (0.8)", ha="right", fontsize=8, color="gray")
    ax.axhline(y=0.5, color="gray", linewidth=1, linestyle="--", alpha=0.3)
    ax.text(len(ordered) - 0.5, 0.55, "medium effect (0.5)", ha="right", fontsize=8, color="gray")

    # Legend
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=CATEGORY_COLORS[cat], label=CATEGORY_LABELS[cat])
        for cat in category_order
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()

    path = output_dir / f"cohens_d_{model_name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {path}")


# ---------------------------------------------------------------------------
# Step 6: Report
# ---------------------------------------------------------------------------

def generate_report(results: dict, model_name: str, output_dir: Path, num_pairs: int = 10) -> dict:
    """Generate the pilot report with go/no-go assessment."""
    sep = results["separability"]
    cohens_d = results["cohens_d"]
    best_layers = results["best_layers"]
    median_layer = results["median_layer"]
    disc = results["discriminability"]

    # Compute summary statistics
    d_values = list(cohens_d.values())
    mean_d = np.mean(d_values)
    median_d = np.median(d_values)
    states_above_08 = sum(1 for d in d_values if d > 0.8)
    states_above_05 = sum(1 for d in d_values if d > 0.5)

    # Peak layer
    peak_layer = max(disc, key=disc.get)
    peak_norm = disc[peak_layer]

    report = {
        "model": model_name,
        "num_states": len(cohens_d),
        "num_pairs_per_state": num_pairs,
        "median_analysis_layer": median_layer,
        "peak_discriminability_layer": peak_layer,
        "peak_discriminability_norm": peak_norm,
        "separability_metrics": {k: round(v, 4) for k, v in sep.items()},
        "cohens_d": {k: round(v, 3) for k, v in sorted(cohens_d.items())},
        "best_layers": best_layers,
        "summary": {
            "mean_cohens_d": round(mean_d, 3),
            "median_cohens_d": round(median_d, 3),
            "states_d_above_0.8": states_above_08,
            "states_d_above_0.5": states_above_05,
        },
    }

    # Go/no-go assessment
    go_criteria = []

    # Criterion 1: Mean Cohen's d > 0.5 (medium effect)
    c1 = mean_d > 0.5
    go_criteria.append(("Mean Cohen's d > 0.5", c1, f"{mean_d:.3f}"))

    # Criterion 2: At least 10/15 states have d > 0.5
    c2 = states_above_05 >= 10
    go_criteria.append((">=10 states with d > 0.5", c2, f"{states_above_05}/15"))

    # Criterion 3: Key separability — uncertain vs contested cosine sim < 0.5
    uc_sim = sep.get("uncertain_vs_contested", float("nan"))
    c3 = uc_sim < 0.5
    go_criteria.append(("uncertain vs contested sim < 0.5", c3, f"{uc_sim:.4f}"))

    # Criterion 4: Cross-category similarity < within-category
    within_self = sep.get("within_self_knowledge_mean", float("nan"))
    cross = sep.get("cross_self_world_mean", float("nan"))
    c4 = cross < within_self if not np.isnan(cross) else False
    go_criteria.append((
        "Cross-category sim < within-category",
        c4,
        f"cross={cross:.4f} vs within_self={within_self:.4f}"
    ))

    all_pass = all(passed for _, passed, _ in go_criteria)
    report["go_no_go"] = {
        "criteria": [
            {"criterion": c, "passed": p, "value": v} for c, p, v in go_criteria
        ],
        "verdict": "GO" if all_pass else "CONDITIONAL" if sum(p for _, p, _ in go_criteria) >= 3 else "NO-GO",
    }

    # Save report
    report_path = output_dir / f"pilot_report_{model_name}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info(f"Saved: {report_path}")

    return report


def print_report(report: dict) -> None:
    """Print the pilot report to stdout."""
    print("\n" + "=" * 70)
    print(f"PILOT SEPARABILITY REPORT — {report['model']}")
    print("=" * 70)

    print(f"\nAnalysis layer (median best): {report['median_analysis_layer']}")
    print(f"Peak discriminability: layer {report['peak_discriminability_layer']} "
          f"(norm={report['peak_discriminability_norm']:.4f})")

    print(f"\n--- KEY HYPOTHESIS: Personal vs World Uncertainty ---")
    sep = report["separability_metrics"]
    for key, val in sep.items():
        marker = ""
        if key == "uncertain_vs_contested":
            marker = "  <-- CORE TEST"
        print(f"  {key}: {val}{marker}")

    print(f"\n--- EFFECT SIZES (Cohen's d at best layer) ---")
    for state, d in sorted(report["cohens_d"].items(), key=lambda x: -x[1]):
        bar = "#" * int(min(d, 5) * 8)
        print(f"  {state:<25s}  d={d:>6.3f}  {bar}")

    summ = report["summary"]
    print(f"\n  Mean d: {summ['mean_cohens_d']:.3f}  |  "
          f"Median d: {summ['median_cohens_d']:.3f}")
    print(f"  States d > 0.8: {summ['states_d_above_0.8']}/15  |  "
          f"States d > 0.5: {summ['states_d_above_0.5']}/15")

    print(f"\n--- GO / NO-GO ---")
    verdict = report["go_no_go"]
    for c in verdict["criteria"]:
        status = "PASS" if c["passed"] else "FAIL"
        print(f"  [{status}] {c['criterion']}: {c['value']}")

    v = verdict["verdict"]
    print(f"\n  VERDICT: {'>>> ' + v + ' <<<':^40s}")
    print("=" * 70)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pilot_for_model(
    model_name: str,
    force: bool = False,
    output_dir: Path | None = None,
    vignettes_dir: Path | None = None,
) -> dict:
    """Run the complete pilot pipeline for a single model."""
    output_dir = output_dir or Path("paper/figures/pilot")
    output_dir.mkdir(parents=True, exist_ok=True)

    config = get_model_config(model_name)
    short = config.short_name
    logger.info(f"{'='*60}")
    logger.info(f"PILOT: {model_name} ({config.organization} — {config.num_layers} layers)")
    logger.info(f"{'='*60}")

    # Load vignettes
    logger.info("Loading vignettes...")
    vignette_sets = load_vignettes(input_dir=vignettes_dir)
    total_pairs = sum(v.num_pairs for v in vignette_sets.values())
    logger.info(f"Loaded {total_pairs} pairs across {len(vignette_sets)} states")

    # Load model
    logger.info(f"Loading model {model_name}...")
    t0 = time.time()
    model = ModelWrapper(model_name, backend="nnsight")
    logger.info(f"Model loaded in {time.time()-t0:.1f}s")

    # Extract activations
    logger.info("Extracting activations (this may take a few minutes)...")
    t0 = time.time()
    present_acts, neutral_acts = extract_all_activations(model, vignette_sets, force=force)
    logger.info(f"Extraction complete in {time.time()-t0:.1f}s")

    # Free GPU memory before compute
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Compute vectors
    logger.info("Computing contrastive vectors...")
    all_vectors = compute_all_vectors(present_acts, neutral_acts, model_name)

    # Save vectors
    vec_dir = Path("data/vectors") / short
    save_vectors(all_vectors, vec_dir)

    # Find best layers
    logger.info("Finding best layers per state...")
    best_layers = find_best_layers(all_vectors, present_acts, neutral_acts)

    # Geometry analysis
    logger.info("Running geometry analysis...")
    results = run_geometry_analysis(
        all_vectors, best_layers, present_acts, neutral_acts, model_name
    )

    # Plots
    logger.info("Generating plots...")
    plot_cosine_heatmap(results["sim_matrix"], results["state_names"], short, output_dir)
    plot_pca_scatter(results["full_analysis"], short, output_dir)
    plot_layer_discriminability(
        results["discriminability"], best_layers, short, config.num_layers, output_dir
    )
    plot_cohens_d(results["cohens_d"], short, output_dir)

    # Report
    num_pairs = next(iter(vignette_sets.values())).num_pairs
    report = generate_report(results, short, output_dir, num_pairs=num_pairs)
    print_report(report)

    return report


def main():
    parser = argparse.ArgumentParser(description="Run pilot separability check")
    all_models = list_model_names()
    parser.add_argument(
        "--model",
        type=str,
        default="qwen25_1_5b",
        choices=all_models + ["all", "pilot"],
        help="Which model(s) to run. 'all' = every configured model. 'pilot' = original 3 pilot models.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-extraction even if cached activations exist",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper/figures/pilot"),
        help="Output directory for plots and reports",
    )
    parser.add_argument(
        "--vignettes-dir",
        type=Path,
        default=None,
        help="Custom vignettes directory (default: data/vignettes). Use data/vignettes_full for scaled set.",
    )
    args = parser.parse_args()

    if args.model == "all":
        models = all_models
    elif args.model == "pilot":
        models = PILOT_MODELS
    else:
        models = [args.model]
    reports = {}

    for model_name in models:
        report = run_pilot_for_model(
            model_name, force=args.force, output_dir=args.output_dir,
            vignettes_dir=args.vignettes_dir,
        )
        reports[model_name] = report

    # Cross-model comparison if multiple models
    if len(reports) > 1:
        print("\n" + "=" * 70)
        print("CROSS-MODEL COMPARISON")
        print("=" * 70)
        for model_name, report in reports.items():
            v = report["go_no_go"]["verdict"]
            d = report["summary"]["mean_cohens_d"]
            uc = report["separability_metrics"].get("uncertain_vs_contested", float("nan"))
            print(f"  {model_name:<15s}  verdict={v:<12s}  mean_d={d:.3f}  uc_sim={uc:.4f}")
        print("=" * 70)


if __name__ == "__main__":
    main()
