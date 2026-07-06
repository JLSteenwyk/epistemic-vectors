#!/usr/bin/env python3
"""Phase 5 completion: Bootstrap CIs and 10-vs-100 pair stability analysis.

Computes:
  1. Bootstrap 95% CIs on vector directions (1000 resamples from 100 pairs)
  2. Stability comparison: vectors from 10-pair subsets vs full 100-pair vectors

No GPU required — works entirely from saved activation H5 files and vector NPZs.

Usage:
    python scripts/run_phase5_stability.py
    python scripts/run_phase5_stability.py --models gemma2 llama31
    python scripts/run_phase5_stability.py --n-bootstrap 2000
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
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    force=True,
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)

ALL_MODELS = ["qwen25_1_5b"]

ALL_STATES = [
    "analogizing", "asserting", "certain", "confabulating", "contested",
    "deriving", "established_consensus", "estimating", "guessing", "hedging",
    "recalling", "recently_revised", "speculating", "uncertain",
    "unknown_to_science",
]

VECTORS_DIR = Path("data/vectors")
H5_DIR = Path("data/vectors")  # H5 raw activation files are here too
OUTPUT_DIR = Path("paper/figures/phase5_stability")


def load_pair_activations(model_short: str, state: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Load per-pair activations from H5 files for a model/state.

    Returns (present_acts, neutral_acts) each of shape (num_pairs, hidden_dim)
    at the best layer, or None if files are missing.
    """
    import h5py

    present_path = H5_DIR / f"{model_short}_{state}_present.h5"
    neutral_path = H5_DIR / f"{model_short}_{state}_neutral.h5"

    if not present_path.exists() or not neutral_path.exists():
        return None

    # Find the best layer from the saved vectors (highest norm)
    vec_path = VECTORS_DIR / model_short / f"{state}.npz"
    if not vec_path.exists():
        return None

    vec_data = np.load(vec_path, allow_pickle=True)
    best_layer = -1
    best_norm = -1
    for key in vec_data.files:
        if key.startswith("layer_") and key.endswith("_norm"):
            layer = int(key.split("_")[1])
            norm = float(vec_data[key][0])
            if norm > best_norm:
                best_norm = norm
                best_layer = layer

    if best_layer < 0:
        return None

    layer_key = f"layer_{best_layer}"

    with h5py.File(present_path, "r") as f:
        present_acts = f[layer_key]["activations"][:]

    with h5py.File(neutral_path, "r") as f:
        neutral_acts = f[layer_key]["activations"][:]

    return present_acts, neutral_acts


def compute_contrastive_vector(present: np.ndarray, neutral: np.ndarray) -> np.ndarray:
    """Compute unit-normalized contrastive vector from paired activations."""
    diff = present.mean(axis=0) - neutral.mean(axis=0)
    norm = np.linalg.norm(diff)
    if norm > 1e-10:
        diff = diff / norm
    return diff


def bootstrap_vector_ci(
    present: np.ndarray,
    neutral: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict:
    """Compute bootstrap CIs on the vector direction.

    Resamples pairs (with replacement) and recomputes the contrastive vector.
    Reports:
      - Mean pairwise cosine similarity between bootstrap vectors (stability)
      - 95% CI on cosine similarity to the full-data vector (consistency)
      - Angular standard deviation
    """
    rng = np.random.RandomState(seed)
    n_pairs = present.shape[0]

    # Full-data vector
    full_vec = compute_contrastive_vector(present, neutral)

    # Bootstrap
    boot_cosines = []
    boot_vectors = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n_pairs, size=n_pairs, replace=True)
        boot_vec = compute_contrastive_vector(present[idx], neutral[idx])
        cos_sim = float(np.dot(full_vec, boot_vec))
        boot_cosines.append(cos_sim)
        boot_vectors.append(boot_vec)

    boot_cosines = np.array(boot_cosines)

    # Pairwise cosine similarities between bootstrap samples (subsample for speed)
    n_compare = min(200, n_bootstrap)
    pairwise_cos = []
    for i in range(n_compare):
        for j in range(i + 1, n_compare):
            pairwise_cos.append(float(np.dot(boot_vectors[i], boot_vectors[j])))
    pairwise_cos = np.array(pairwise_cos)

    # Angular std: convert cosine to angle, compute std
    angles_rad = np.arccos(np.clip(boot_cosines, -1, 1))
    angular_std_deg = float(np.degrees(angles_rad.std()))

    return {
        "cosine_to_full_mean": float(boot_cosines.mean()),
        "cosine_to_full_std": float(boot_cosines.std()),
        "cosine_to_full_ci_lower": float(np.percentile(boot_cosines, 2.5)),
        "cosine_to_full_ci_upper": float(np.percentile(boot_cosines, 97.5)),
        "pairwise_cosine_mean": float(pairwise_cos.mean()),
        "pairwise_cosine_std": float(pairwise_cos.std()),
        "angular_std_degrees": angular_std_deg,
        "n_bootstrap": n_bootstrap,
        "n_pairs": n_pairs,
    }


def stability_10_vs_100(
    present: np.ndarray,
    neutral: np.ndarray,
    n_subsets: int = 50,
    subset_size: int = 10,
    seed: int = 42,
) -> dict:
    """Compare vectors from 10-pair subsets to the full 100-pair vector.

    Simulates what we had in the pilot (10 pairs) vs the scaled-up (100 pairs).
    """
    rng = np.random.RandomState(seed)
    n_pairs = present.shape[0]

    full_vec = compute_contrastive_vector(present, neutral)

    subset_cosines = []
    for _ in range(n_subsets):
        idx = rng.choice(n_pairs, size=subset_size, replace=False)
        sub_vec = compute_contrastive_vector(present[idx], neutral[idx])
        cos_sim = float(np.dot(full_vec, sub_vec))
        subset_cosines.append(cos_sim)

    subset_cosines = np.array(subset_cosines)

    return {
        "subset_size": subset_size,
        "n_subsets": n_subsets,
        "cosine_to_full_mean": float(subset_cosines.mean()),
        "cosine_to_full_std": float(subset_cosines.std()),
        "cosine_to_full_min": float(subset_cosines.min()),
        "cosine_to_full_max": float(subset_cosines.max()),
        "cosine_to_full_ci_lower": float(np.percentile(subset_cosines, 2.5)),
        "cosine_to_full_ci_upper": float(np.percentile(subset_cosines, 97.5)),
    }


def plot_bootstrap_summary(results: dict, output_dir: Path) -> None:
    """Plot bootstrap CI summary across all models and states."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left: Bootstrap cosine-to-full CIs per model
    ax = axes[0]
    models = sorted(results.keys())
    y_pos = 0
    y_ticks = []
    y_labels = []
    colors = plt.cm.Set2(np.linspace(0, 1, len(models)))

    for mi, model in enumerate(models):
        states = sorted(results[model]["bootstrap"].keys())
        for state in states:
            b = results[model]["bootstrap"][state]
            ax.errorbar(
                b["cosine_to_full_mean"],
                y_pos,
                xerr=[[b["cosine_to_full_mean"] - b["cosine_to_full_ci_lower"]],
                       [b["cosine_to_full_ci_upper"] - b["cosine_to_full_mean"]]],
                fmt="o", color=colors[mi], markersize=4, capsize=2,
            )
            y_ticks.append(y_pos)
            y_labels.append(f"{model}/{state}")
            y_pos += 1
        y_pos += 0.5  # gap between models

    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels, fontsize=6)
    ax.set_xlabel("Cosine similarity to full-data vector", fontsize=11)
    ax.set_title("Bootstrap 95% CIs on vector direction", fontsize=12)
    ax.axvline(x=1.0, color="gray", linestyle=":", alpha=0.5)
    ax.set_xlim(0.8, 1.01)
    ax.grid(True, axis="x", alpha=0.3)
    ax.invert_yaxis()

    # Right: 10-vs-100 stability comparison
    ax = axes[1]
    for mi, model in enumerate(models):
        states = sorted(results[model]["stability"].keys())
        cosines = [results[model]["stability"][s]["cosine_to_full_mean"] for s in states]
        ax.scatter([mi] * len(cosines), cosines, color=colors[mi], alpha=0.6, s=30)
        ax.errorbar(
            mi, np.mean(cosines), yerr=np.std(cosines),
            fmt="D", color=colors[mi], markersize=8, capsize=4,
            label=model,
        )

    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylabel("Cosine sim (10-pair subset vs 100-pair full)", fontsize=11)
    ax.set_title("10-pair vs 100-pair vector stability", fontsize=12)
    ax.axhline(y=1.0, color="gray", linestyle=":", alpha=0.5)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=9)

    plt.tight_layout()
    fig.savefig(output_dir / "bootstrap_stability_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved summary plot")


def plot_angular_std(results: dict, output_dir: Path) -> None:
    """Plot angular standard deviation per state across models."""
    models = sorted(results.keys())
    all_states = set()
    for m in models:
        all_states |= results[m]["bootstrap"].keys()
    states = sorted(all_states)

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(states))
    width = 0.15
    colors = plt.cm.Set2(np.linspace(0, 1, len(models)))

    for mi, model in enumerate(models):
        vals = []
        for s in states:
            if s in results[model]["bootstrap"]:
                vals.append(results[model]["bootstrap"][s]["angular_std_degrees"])
            else:
                vals.append(0)
        ax.bar(x + mi * width, vals, width, label=model, color=colors[mi])

    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(states, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Angular std (degrees)", fontsize=11)
    ax.set_title("Bootstrap angular variability of epistemic vectors", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_dir / "angular_std_by_state.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Phase 5: Bootstrap CIs + stability")
    parser.add_argument("--models", nargs="+", default=ALL_MODELS)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for model in args.models:
        logger.info(f"\n{'='*60}")
        logger.info(f"Model: {model}")
        logger.info(f"{'='*60}")

        model_results = {"bootstrap": {}, "stability": {}}

        for state in ALL_STATES:
            data = load_pair_activations(model, state)
            if data is None:
                logger.warning(f"  {state}: missing H5 activations, skipping")
                continue

            present, neutral = data
            logger.info(f"  {state}: {present.shape[0]} pairs, dim={present.shape[1]}")

            # Bootstrap CIs
            boot = bootstrap_vector_ci(present, neutral, n_bootstrap=args.n_bootstrap)
            model_results["bootstrap"][state] = boot
            logger.info(
                f"    Bootstrap: cos_to_full={boot['cosine_to_full_mean']:.4f} "
                f"[{boot['cosine_to_full_ci_lower']:.4f}, {boot['cosine_to_full_ci_upper']:.4f}] "
                f"angular_std={boot['angular_std_degrees']:.2f} deg"
            )

            # 10-vs-100 stability
            if present.shape[0] >= 20:  # need enough for subsampling
                stab = stability_10_vs_100(present, neutral)
                model_results["stability"][state] = stab
                logger.info(
                    f"    10-vs-100: cos={stab['cosine_to_full_mean']:.4f} "
                    f"[{stab['cosine_to_full_ci_lower']:.4f}, {stab['cosine_to_full_ci_upper']:.4f}]"
                )

        all_results[model] = model_results

    # Save results
    # Convert for JSON serialization
    report = {}
    for model, mr in all_results.items():
        report[model] = {
            "bootstrap": mr["bootstrap"],
            "stability": mr["stability"],
        }

    report_path = args.output_dir / "phase5_stability_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"\nSaved report: {report_path}")

    # Summary statistics
    print("\n" + "=" * 70)
    print("PHASE 5 STABILITY SUMMARY")
    print("=" * 70)

    for model in sorted(all_results.keys()):
        boot = all_results[model]["bootstrap"]
        stab = all_results[model]["stability"]

        if boot:
            cos_means = [b["cosine_to_full_mean"] for b in boot.values()]
            ang_stds = [b["angular_std_degrees"] for b in boot.values()]
            print(f"\n{model}:")
            print(f"  Bootstrap cos-to-full: {np.mean(cos_means):.4f} +/- {np.std(cos_means):.4f}")
            print(f"  Angular std: {np.mean(ang_stds):.2f} +/- {np.std(ang_stds):.2f} deg")

        if stab:
            stab_cos = [s["cosine_to_full_mean"] for s in stab.values()]
            print(f"  10-vs-100 cos: {np.mean(stab_cos):.4f} +/- {np.std(stab_cos):.4f}")

    # Plots
    if all_results:
        plot_bootstrap_summary(all_results, args.output_dir)
        plot_angular_std(all_results, args.output_dir)
        logger.info(f"Plots saved to {args.output_dir}")

    print("=" * 70)


if __name__ == "__main__":
    main()
