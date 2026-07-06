#!/usr/bin/env python3
"""Phase 7: Investigate OLMo anomalies in epistemic state tracking.

OLMo 3 7B showed anomalous Phase 4 results:
  - uncertain correlates POSITIVELY with correctness (r=+0.19)
  - guessing correlates POSITIVELY with correctness (r=+0.18)
  - certain has NO correlation (r=0.004, p=0.86)
  - Only confabulating behaves as expected (r=-0.24)

This script runs three diagnostic analyses:
  A. Polarity check — re-extract with swapped contrastive pairs
  B. Layer analysis — compare optimal layers across models
  C. Cluster analysis — how OLMo organizes its epistemic vectors

Usage:
    python scripts/investigate_olmo.py --analysis all
    python scripts/investigate_olmo.py --analysis polarity
    python scripts/investigate_olmo.py --analysis layers
    python scripts/investigate_olmo.py --analysis clusters
"""

from __future__ import annotations

import argparse
import functools
import gc
import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.activations import ExtractionConfig, extract_activations_batch
from src.models.loader import ModelWrapper, get_model_config
from src.taxonomy.vignettes import load_vignettes
from src.vectors.extraction import (
    EpistemicVector,
    compute_activation_projection,
    compute_contrastive_vector,
    extract_epistemic_vectors,
    find_best_layer,
    load_vectors,
    save_vectors,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    force=True,
    stream=sys.stderr,
)
print = functools.partial(print, flush=True)
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("paper/figures/olmo_investigation")

TRACKING_STATES = ["certain", "uncertain", "guessing", "confabulating"]
ALL_MODELS = ["qwen25_1_5b"]


# ---------------------------------------------------------------------------
# Analysis A: Polarity Check
# ---------------------------------------------------------------------------

def polarity_check(
    vignettes_dir: Path,
    output_dir: Path,
) -> dict:
    """Re-extract OLMo vectors with swapped contrastive pairs.

    Normal: v = mean(present) - mean(neutral)
    Swapped: v = mean(neutral) - mean(present)

    If the Phase 4 sign anomaly disappears with swapped vectors, the issue
    is in the extraction pipeline's polarity assumption.
    """
    print("\n" + "=" * 60)
    print("Analysis A: Polarity Check")
    print("=" * 60)

    model = ModelWrapper("qwen25_1_5b", backend="nnsight")
    vignette_sets = load_vignettes(input_dir=vignettes_dir)
    config = ExtractionConfig(layers=None, token_position="last")

    results = {}

    for state_name in TRACKING_STATES:
        if state_name not in vignette_sets:
            continue

        vset = vignette_sets[state_name]
        logger.info(f"Extracting {state_name} ({vset.num_pairs} pairs)...")

        # Extract activations
        p_acts = extract_activations_batch(model, vset.present_prompts, config=config)
        n_acts = extract_activations_batch(model, vset.neutral_prompts, config=config)

        # Normal direction: present - neutral
        normal_vecs = extract_epistemic_vectors(
            p_acts, n_acts, state_name, "qwen25_1_5b", normalize=True
        )
        normal_best = find_best_layer(normal_vecs, p_acts, n_acts)

        # Swapped direction: neutral - present
        swapped_vecs = extract_epistemic_vectors(
            n_acts, p_acts, f"{state_name}_swapped", "qwen25_1_5b", normalize=True
        )
        swapped_best = find_best_layer(swapped_vecs, n_acts, p_acts)

        # Compare at the normal best layer
        normal_vec = normal_vecs[normal_best].direction
        swapped_vec = swapped_vecs[normal_best].direction

        cosine_sim = float(np.dot(normal_vec, swapped_vec))

        results[state_name] = {
            "normal_best_layer": normal_best,
            "swapped_best_layer": swapped_best,
            "cosine_similarity_normal_vs_swapped": cosine_sim,
            "expected_cosine": -1.0,  # should be exactly -1 if method is symmetric
            "note": "cosine ~ -1 means swapped is just the negation (expected behavior)"
        }

        print(f"  {state_name}: cos(normal, swapped) = {cosine_sim:.4f}")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return results


# ---------------------------------------------------------------------------
# Analysis B: Layer-by-Layer Discriminability Comparison
# ---------------------------------------------------------------------------

def layer_analysis(
    vignettes_dir: Path,
    output_dir: Path,
) -> dict:
    """Compare layer discriminability profiles across all 3 pilot models.

    For each model, compute Cohen's d at every layer for each tracking state.
    Plot layer curves to see if OLMo has different optimal layers.
    """
    print("\n" + "=" * 60)
    print("Analysis B: Layer Discriminability Comparison")
    print("=" * 60)

    results = {}
    all_curves = {}  # model -> state -> [d_per_layer]

    for model_name in ALL_MODELS:
        config = get_model_config(model_name)
        short = config.short_name

        # Load pre-extracted vectors
        vdir = Path(f"data/vectors/{short}")
        if not vdir.exists():
            logger.warning(f"No vectors for {model_name}, skipping")
            continue

        vectors = load_vectors(vdir, state_names=TRACKING_STATES)

        model_curves = {}
        model_results = {}

        for state_name in TRACKING_STATES:
            if state_name not in vectors:
                continue

            layer_vecs = vectors[state_name]
            layers = sorted(layer_vecs.keys())

            # Compute Cohen's d at each layer using the vector norms
            # (norm of the mean-difference vector is proportional to discriminability)
            d_values = []
            for l in layers:
                d_values.append(layer_vecs[l].norm)

            model_curves[state_name] = {
                "layers": layers,
                "norms": d_values,
                "peak_layer": layers[np.argmax(d_values)],
                "peak_norm": float(max(d_values)),
            }

            model_results[state_name] = {
                "peak_layer": layers[np.argmax(d_values)],
                "peak_norm": float(max(d_values)),
                "total_layers": len(layers),
            }

        all_curves[model_name] = model_curves
        results[model_name] = model_results

        logger.info(f"{model_name}: peak layers = " +
                    ", ".join(f"{s}@L{r['peak_layer']}" for s, r in model_results.items()))

    # Plot comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    model_colors = {"qwen25_1_5b": "#CC79A7"}
    model_labels = {"qwen25_1_5b": "Qwen 2.5 1.5B"}

    for idx, state_name in enumerate(TRACKING_STATES):
        ax = axes[idx]
        for model_name in ALL_MODELS:
            if model_name not in all_curves:
                continue
            if state_name not in all_curves[model_name]:
                continue
            curve = all_curves[model_name][state_name]
            # Normalize layers to 0-1 range for comparison across different depths
            layers_norm = np.array(curve["layers"]) / max(curve["layers"])
            norms = curve["norms"]
            ax.plot(layers_norm, norms, "-", color=model_colors[model_name],
                    label=model_labels[model_name], linewidth=1.5)

        ax.set_title(state_name, fontsize=13)
        ax.set_xlabel("Relative layer position", fontsize=10)
        ax.set_ylabel("Vector norm (discriminability)", fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Layer Discriminability: Cross-Model Comparison", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(output_dir / "layer_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved layer comparison plot")

    return results


# ---------------------------------------------------------------------------
# Analysis C: Cluster Structure Comparison
# ---------------------------------------------------------------------------

def cluster_analysis(
    output_dir: Path,
) -> dict:
    """Compare how models organize their epistemic state vectors.

    Compute hierarchical clustering of all 15 state vectors per model.
    If OLMo clusters uncertain/guessing with "careful reasoning" states,
    that would explain the positive correlation with correctness.
    """
    print("\n" + "=" * 60)
    print("Analysis C: Cluster Structure Comparison")
    print("=" * 60)

    results = {}

    fig, axes = plt.subplots(1, 3, figsize=(20, 8))
    model_labels = {"qwen25_1_5b": "Qwen 2.5 1.5B"}

    for idx, model_name in enumerate(ALL_MODELS):
        config = get_model_config(model_name)
        short = config.short_name

        vdir = Path(f"data/vectors/{short}")
        if not vdir.exists():
            continue

        vectors = load_vectors(vdir)
        state_names = sorted(vectors.keys())

        # Use vectors at each state's best layer (highest norm)
        best_vecs = {}
        for sn in state_names:
            layer_vecs = vectors[sn]
            best_l = max(layer_vecs.keys(), key=lambda l: layer_vecs[l].norm)
            best_vecs[sn] = layer_vecs[best_l].direction

        # Cosine similarity matrix
        n = len(state_names)
        sim_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                sim_matrix[i, j] = np.dot(best_vecs[state_names[i]],
                                           best_vecs[state_names[j]])

        # Convert to distance for hierarchical clustering
        dist_matrix = 1 - sim_matrix
        np.fill_diagonal(dist_matrix, 0)
        # Ensure symmetry
        dist_matrix = (dist_matrix + dist_matrix.T) / 2
        # Clip to avoid negative distances from numerical issues
        dist_matrix = np.clip(dist_matrix, 0, 2)

        condensed = squareform(dist_matrix)
        Z = linkage(condensed, method="ward")

        ax = axes[idx]
        dendrogram(Z, labels=state_names, ax=ax, leaf_rotation=90, leaf_font_size=9)
        ax.set_title(model_labels[model_name], fontsize=13)
        ax.set_ylabel("Distance (1 - cosine sim)", fontsize=10)

        # Report clusters at a height cutoff
        from scipy.cluster.hierarchy import fcluster
        clusters = fcluster(Z, t=3, criterion="maxclust")
        cluster_dict = {}
        for sn, c in zip(state_names, clusters):
            cluster_dict.setdefault(int(c), []).append(sn)

        results[model_name] = {
            "clusters_3": cluster_dict,
            "uncertain_guessing_same_cluster": (
                clusters[state_names.index("uncertain")] == clusters[state_names.index("guessing")]
                if "uncertain" in state_names and "guessing" in state_names
                else None
            ),
        }

        print(f"\n{model_labels[model_name]} — 3 clusters:")
        for c, members in sorted(cluster_dict.items()):
            print(f"  Cluster {c}: {', '.join(members)}")

    fig.suptitle("Hierarchical Clustering of Epistemic State Vectors", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_dir / "cluster_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved cluster comparison plot")

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Phase 7: Investigate OLMo anomalies")
    parser.add_argument(
        "--analysis", type=str, default="all",
        choices=["all", "polarity", "layers", "clusters"],
    )
    parser.add_argument(
        "--vignettes-dir", type=Path, default=Path("data/vignettes_full"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUT_DIR,
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    if args.analysis in ("all", "polarity"):
        results["polarity"] = polarity_check(args.vignettes_dir, args.output_dir)

    if args.analysis in ("all", "layers"):
        results["layers"] = layer_analysis(args.vignettes_dir, args.output_dir)

    if args.analysis in ("all", "clusters"):
        results["clusters"] = cluster_analysis(args.output_dir)

    # Save combined report
    report_path = args.output_dir / "olmo_investigation_report.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved investigation report to {report_path}")


if __name__ == "__main__":
    main()
