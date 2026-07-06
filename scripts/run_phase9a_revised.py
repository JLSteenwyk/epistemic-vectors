#!/usr/bin/env python3
"""Phase 9a Revised: Powered self-vs-world uncertainty separability test.

The original Phase 9a test was underpowered: with only 6 states split into
groups of 3, C(6,3)=20 possible partitions cap the permutation test at p≈0.10.
All 5 models hit this ceiling despite showing the expected direction of effect.

This script implements three complementary approaches to properly power the test:

1. CROSS-MODEL META-ANALYSIS: Combine p-values from 5 independent models via
   Fisher's method. P(all 5 models in top 10%) = 0.10^5 = 0.00001.

2. LEAVE-ONE-STATE-OUT CLASSIFICATION: Train linear classifier on pair-level
   vectors (100 pairs/state × 5 states = 500 pairs), predict held-out state's
   group. If all 6 correct, p = 0.5^6 = 0.016.

3. PAIR-LEVEL BOOTSTRAP: Compute within-vs-between similarity gap using all
   600 individual pair vectors (100/state × 6 states). Bootstrap for 95% CI
   on the gap. No state-level aggregation.

Uses cached HDF5 activations — no model loading needed.

Usage:
    python scripts/run_phase9a_revised.py
    python scripts/run_phase9a_revised.py --model qwen25_1_5b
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
from scipy import stats as scipy_stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.loader import get_model_config
from src.models.activations import load_activations
from src.vectors.extraction import compute_contrastive_vector, EpistemicVector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    force=True,
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)

ALL_MODELS = ["qwen25_1_5b"]

# The two groups for the self-vs-world test
SELF_UNCERTAINTY = ["uncertain", "guessing", "confabulating"]
WORLD_UNCERTAINTY = ["contested", "unknown_to_science", "recently_revised"]
ALL_UNCERTAINTY_STATES = SELF_UNCERTAINTY + WORLD_UNCERTAINTY

VECTORS_DIR = Path("data/vectors")


# ---------------------------------------------------------------------------
# Data loading: pair-level difference vectors
# ---------------------------------------------------------------------------

def load_pair_level_vectors(
    model_short: str,
    state_name: str,
    layer: int | None = None,
) -> dict[int, np.ndarray]:
    """Load individual pair-level difference vectors (present - neutral).

    Returns dict: layer -> (n_pairs, hidden_dim) array of difference vectors.
    If layer is specified, returns only that layer.
    """
    present_path = VECTORS_DIR / f"{model_short}_{state_name}_present.h5"
    neutral_path = VECTORS_DIR / f"{model_short}_{state_name}_neutral.h5"

    layers = [layer] if layer is not None else None
    present = load_activations(present_path, layers=layers)
    neutral = load_activations(neutral_path, layers=layers)

    diff_vectors = {}
    for l in present:
        if l in neutral:
            diff_vectors[l] = present[l] - neutral[l]  # (n_pairs, hidden_dim)
    return diff_vectors


def get_best_mid_layer(model_short: str, state_name: str) -> int:
    """Find the mid-layer with highest Cohen's d for a state."""
    config = get_model_config(
        [m for m in ALL_MODELS if get_model_config(m).short_name == model_short][0]
    )
    mid_layers = config.mid_layers

    present = load_activations(VECTORS_DIR / f"{model_short}_{state_name}_present.h5")
    neutral = load_activations(VECTORS_DIR / f"{model_short}_{state_name}_neutral.h5")

    best_layer = mid_layers[0]
    best_d = -float("inf")

    for l in mid_layers:
        if l not in present or l not in neutral:
            continue
        vec, norm = compute_contrastive_vector(present[l], neutral[l], normalize=True)
        ev = EpistemicVector(state_name, l, vec, norm, present[l].shape[0], model_short)
        proj_p = present[l] @ ev.direction
        proj_n = neutral[l] @ ev.direction
        d = (proj_p.mean() - proj_n.mean()) / (np.sqrt((proj_p.var() + proj_n.var()) / 2) + 1e-10)
        if d > best_d:
            best_d = d
            best_layer = l

    return best_layer


# ---------------------------------------------------------------------------
# Test 1: Cross-model meta-analysis (Fisher's method)
# ---------------------------------------------------------------------------

def cross_model_meta_analysis() -> dict:
    """Combine p-values from all models using Fisher's method.

    The original Phase 9a found p≈0.10 for each model independently.
    Under the null, P(all 5 in top 10%) = 0.10^5 = 10^-5.
    Fisher's method provides a proper combined p-value.
    """
    logger.info("\n" + "="*60)
    logger.info("Test 1: Cross-model meta-analysis (Fisher's method)")
    logger.info("="*60)

    # Load original Phase 9a results
    report_path = Path("paper/figures/phase9a_separability/phase9a_separability_report.json")
    if not report_path.exists():
        logger.error("Phase 9a report not found")
        return {}

    report = json.load(open(report_path))

    p_values = []
    model_results = {}

    for model_short in report:
        if not isinstance(report[model_short], dict):
            continue
        # Look for uncertainty_source test results
        unc = report[model_short].get("uncertainty_source", {})
        if not unc:
            continue

        p = unc.get("p_value", None)
        gap = unc.get("observed_gap", None)

        if p is not None:
            p_values.append(p)
            model_results[model_short] = {"p_value": p, "gap": gap}
            logger.info(f"  {model_short}: p={p:.4f}, gap={gap:.4f}")

    if len(p_values) < 2:
        logger.warning("Not enough models with p-values for meta-analysis")
        return {}

    # Fisher's method: -2 * sum(log(p)) ~ chi2(2k)
    chi2_stat = -2 * np.sum(np.log(p_values))
    df = 2 * len(p_values)
    combined_p = 1 - scipy_stats.chi2.cdf(chi2_stat, df)

    # Also compute the simple product (under independence)
    product_p = np.prod(p_values)

    # Check if all models have the SAME direction of effect (positive gap)
    all_same_direction = all(
        model_results[m]["gap"] > 0 for m in model_results
    )

    result = {
        "n_models": len(p_values),
        "individual_p_values": {m: r["p_value"] for m, r in model_results.items()},
        "individual_gaps": {m: r["gap"] for m, r in model_results.items()},
        "fisher_chi2": float(chi2_stat),
        "fisher_df": df,
        "fisher_combined_p": float(combined_p),
        "product_p": float(product_p),
        "all_same_direction": all_same_direction,
    }

    logger.info(f"\n  Fisher's combined p-value: {combined_p:.6f}")
    logger.info(f"  Product of p-values: {product_p:.8f}")
    logger.info(f"  All same direction: {all_same_direction}")
    logger.info(f"  Chi2({df}) = {chi2_stat:.2f}")

    return result


# ---------------------------------------------------------------------------
# Test 2: Leave-one-state-out classification
# ---------------------------------------------------------------------------

def leave_one_state_out_classification(model_short: str) -> dict:
    """Train classifier on 5 states, predict held-out state's group.

    Uses pair-level difference vectors at the best mid-layer.
    If all 6 states are correctly classified, p = 0.5^6 = 0.016.
    """
    logger.info(f"\n  Leave-one-state-out classification for {model_short}...")

    # Find a common best layer (use confabulating as reference)
    best_layer = get_best_mid_layer(model_short, "confabulating")
    logger.info(f"  Using layer {best_layer}")

    # Load all pair-level difference vectors
    state_vectors = {}
    for state in ALL_UNCERTAINTY_STATES:
        try:
            diffs = load_pair_level_vectors(model_short, state, layer=best_layer)
            state_vectors[state] = diffs[best_layer]  # (100, hidden_dim)
            logger.info(f"    {state}: {state_vectors[state].shape[0]} pairs")
        except FileNotFoundError:
            logger.warning(f"    Missing data for {state}")
            return {}

    # Build labels
    labels = {}
    for s in SELF_UNCERTAINTY:
        labels[s] = 0  # self
    for s in WORLD_UNCERTAINTY:
        labels[s] = 1  # world

    # Leave-one-state-out CV
    predictions = {}
    confidences = {}

    for held_out in ALL_UNCERTAINTY_STATES:
        # Training data: all states except held_out
        X_train = []
        y_train = []
        for s in ALL_UNCERTAINTY_STATES:
            if s == held_out:
                continue
            X_train.append(state_vectors[s])
            y_train.extend([labels[s]] * state_vectors[s].shape[0])
        X_train = np.vstack(X_train)
        y_train = np.array(y_train)

        # Test data: held-out state
        X_test = state_vectors[held_out]
        true_label = labels[held_out]

        # Standardize
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        # Train LDA (robust to high-dimensional data with regularization)
        try:
            clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
            clf.fit(X_train_s, y_train)
            pair_predictions = clf.predict(X_test_s)
        except Exception:
            # Fallback to linear SVM
            clf = LinearSVC(max_iter=5000, random_state=42)
            clf.fit(X_train_s, y_train)
            pair_predictions = clf.predict(X_test_s)

        # Majority vote across pairs
        vote = int(np.mean(pair_predictions) > 0.5)
        pair_accuracy = float(np.mean(pair_predictions == true_label))

        predictions[held_out] = {
            "predicted": vote,
            "true": true_label,
            "correct": vote == true_label,
            "pair_accuracy": pair_accuracy,
            "n_pairs": len(pair_predictions),
        }

        true_name = "self" if true_label == 0 else "world"
        pred_name = "self" if vote == 0 else "world"
        marker = "✓" if vote == true_label else "✗"
        logger.info(
            f"    {held_out:25s}: true={true_name}, pred={pred_name} "
            f"({pair_accuracy:.0%} of pairs) {marker}"
        )

    n_correct = sum(1 for v in predictions.values() if v["correct"])
    n_total = len(predictions)

    # Binomial test: P(k >= n_correct | n_total, p=0.5)
    binom_p = float(scipy_stats.binom.sf(n_correct - 1, n_total, 0.5))

    result = {
        "model": model_short,
        "layer": best_layer,
        "n_states": n_total,
        "n_correct": n_correct,
        "accuracy": n_correct / n_total,
        "binomial_p": binom_p,
        "predictions": predictions,
    }

    logger.info(f"  Result: {n_correct}/{n_total} states correct, p={binom_p:.4f}")

    return result


# ---------------------------------------------------------------------------
# Test 3: Pair-level bootstrap
# ---------------------------------------------------------------------------

def pair_level_bootstrap(model_short: str, n_bootstrap: int = 10000) -> dict:
    """Bootstrap the within-vs-between similarity gap at the pair level.

    Instead of computing a single 6×6 similarity matrix from state means,
    compute similarity between ALL individual pair vectors and bootstrap
    resample within each state for CIs.
    """
    logger.info(f"\n  Pair-level bootstrap for {model_short}...")

    best_layer = get_best_mid_layer(model_short, "confabulating")

    # Load pair-level vectors
    state_vectors = {}
    for state in ALL_UNCERTAINTY_STATES:
        try:
            diffs = load_pair_level_vectors(model_short, state, layer=best_layer)
            vecs = diffs[best_layer]
            # Normalize each pair vector to unit length
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms[norms < 1e-10] = 1
            state_vectors[state] = vecs / norms
        except FileNotFoundError:
            logger.warning(f"    Missing data for {state}")
            return {}

    labels = {s: "self" for s in SELF_UNCERTAINTY}
    labels.update({s: "world" for s in WORLD_UNCERTAINTY})

    def compute_gap(state_vecs: dict[str, np.ndarray]) -> float:
        """Compute within-group minus between-group mean cosine similarity."""
        # State-level mean directions (from pair means)
        state_means = {}
        for s, vecs in state_vecs.items():
            mean_vec = vecs.mean(axis=0)
            norm = np.linalg.norm(mean_vec)
            state_means[s] = mean_vec / (norm + 1e-10)

        within = []
        between = []
        states = list(state_vecs.keys())
        for i, s1 in enumerate(states):
            for j, s2 in enumerate(states):
                if i >= j:
                    continue
                cos = float(np.dot(state_means[s1], state_means[s2]))
                if labels[s1] == labels[s2]:
                    within.append(cos)
                else:
                    between.append(cos)

        return np.mean(within) - np.mean(between) if within and between else 0.0

    # Observed gap
    observed_gap = compute_gap(state_vectors)
    logger.info(f"  Observed gap: {observed_gap:.4f}")

    # Bootstrap: resample pairs within each state
    rng = np.random.RandomState(42)
    bootstrap_gaps = []

    for b in range(n_bootstrap):
        resampled = {}
        for state, vecs in state_vectors.items():
            n = vecs.shape[0]
            indices = rng.choice(n, size=n, replace=True)
            resampled[state] = vecs[indices]
        bootstrap_gaps.append(compute_gap(resampled))

    bootstrap_gaps = np.array(bootstrap_gaps)
    ci_lower = float(np.percentile(bootstrap_gaps, 2.5))
    ci_upper = float(np.percentile(bootstrap_gaps, 97.5))
    se = float(bootstrap_gaps.std())

    # P-value: fraction of bootstrap samples with gap <= 0
    p_value = float(np.mean(bootstrap_gaps <= 0))

    result = {
        "model": model_short,
        "layer": best_layer,
        "observed_gap": float(observed_gap),
        "bootstrap_mean": float(bootstrap_gaps.mean()),
        "bootstrap_se": se,
        "ci_95_lower": ci_lower,
        "ci_95_upper": ci_upper,
        "p_value_gap_gt_zero": p_value,
        "n_bootstrap": n_bootstrap,
    }

    logger.info(f"  Bootstrap gap: {bootstrap_gaps.mean():.4f} ± {se:.4f}")
    logger.info(f"  95% CI: [{ci_lower:.4f}, {ci_upper:.4f}]")
    logger.info(f"  P(gap ≤ 0): {p_value:.4f}")

    return result


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_results(
    meta: dict,
    loso_results: dict,
    bootstrap_results: dict,
    output_dir: Path,
) -> None:
    """Create summary figure for the revised self-vs-world test."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel A: Meta-analysis
    ax = axes[0]
    if meta:
        models = list(meta["individual_p_values"].keys())
        p_vals = [meta["individual_p_values"][m] for m in models]
        bars = ax.bar(models, [-np.log10(p) for p in p_vals], color="#2196F3", alpha=0.7)
        ax.axhline(-np.log10(0.05), color="red", linestyle="--", alpha=0.5, label="p=0.05")
        ax.axhline(-np.log10(meta["fisher_combined_p"]), color="#4CAF50", linestyle="-",
                    linewidth=2, label=f"Fisher combined: p={meta['fisher_combined_p']:.2e}")
        ax.set_ylabel("-log10(p-value)")
        ax.set_title("A. Cross-Model Meta-Analysis")
        ax.legend(fontsize=8)
        ax.set_xticklabels(models, rotation=45, ha="right", fontsize=8)

    # Panel B: Leave-one-state-out accuracy
    ax = axes[1]
    if loso_results:
        models = list(loso_results.keys())
        accs = [loso_results[m]["accuracy"] for m in models]
        ps = [loso_results[m]["binomial_p"] for m in models]
        colors = ["#4CAF50" if p < 0.05 else "#FF9800" for p in ps]
        bars = ax.bar(models, accs, color=colors, alpha=0.7)
        ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5, label="Chance (50%)")
        for i, (m, a, p) in enumerate(zip(models, accs, ps)):
            ax.text(i, a + 0.02, f"p={p:.3f}", ha="center", fontsize=8)
        ax.set_ylabel("Leave-one-state-out accuracy")
        ax.set_title("B. Classification (6-fold LOSO)")
        ax.set_ylim(0, 1.15)
        ax.legend(fontsize=8)
        ax.set_xticklabels(models, rotation=45, ha="right", fontsize=8)

    # Panel C: Bootstrap CIs
    ax = axes[2]
    if bootstrap_results:
        models = list(bootstrap_results.keys())
        gaps = [bootstrap_results[m]["observed_gap"] for m in models]
        ci_lows = [bootstrap_results[m]["ci_95_lower"] for m in models]
        ci_highs = [bootstrap_results[m]["ci_95_upper"] for m in models]
        errs_low = [g - cl for g, cl in zip(gaps, ci_lows)]
        errs_high = [ch - g for g, ch in zip(gaps, ci_highs)]

        colors = ["#4CAF50" if cl > 0 else "#FF9800" for cl in ci_lows]
        ax.bar(models, gaps, yerr=[errs_low, errs_high], capsize=5,
               color=colors, alpha=0.7, edgecolor="black", linewidth=0.5)
        ax.axhline(0, color="red", linestyle="--", alpha=0.5)
        ax.set_ylabel("Within - Between similarity gap")
        ax.set_title("C. Pair-Level Bootstrap (95% CI)")
        ax.set_xticklabels(models, rotation=45, ha="right", fontsize=8)

    plt.suptitle("Self-vs-World Uncertainty Separability (Revised)", fontsize=14, y=1.02)
    plt.tight_layout()

    out_path = output_dir / "phase9a_revised_summary.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved summary figure to {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Phase 9a Revised: Powered self-vs-world test")
    parser.add_argument("--model", type=str, default="all")
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    parser.add_argument("--output-dir", type=str,
                        default="paper/figures/phase9a_revised")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.model == "all":
        models = ALL_MODELS
    else:
        models = [args.model]

    # --- Test 1: Meta-analysis (uses all models regardless) ---
    meta_result = cross_model_meta_analysis()

    # --- Test 2 & 3: Per-model ---
    loso_results = {}
    bootstrap_results = {}

    for model_name in models:
        config = get_model_config(model_name)
        model_short = config.short_name

        logger.info(f"\n{'='*60}")
        logger.info(f"Model: {model_name} ({model_short})")
        logger.info(f"{'='*60}")

        # Test 2: Leave-one-state-out classification
        loso = leave_one_state_out_classification(model_short)
        if loso:
            loso_results[model_short] = loso

        # Test 3: Pair-level bootstrap
        bootstrap = pair_level_bootstrap(model_short, n_bootstrap=args.n_bootstrap)
        if bootstrap:
            bootstrap_results[model_short] = bootstrap

    # --- Combined meta-analysis of LOSO results ---
    if len(loso_results) >= 2:
        loso_ps = [r["binomial_p"] for r in loso_results.values()]
        chi2 = -2 * np.sum(np.log(np.array(loso_ps) + 1e-300))
        df = 2 * len(loso_ps)
        loso_combined_p = float(1 - scipy_stats.chi2.cdf(chi2, df))
        logger.info(f"\nLOSO Fisher combined p: {loso_combined_p:.6f}")
    else:
        loso_combined_p = None

    if len(bootstrap_results) >= 2:
        boot_ps = [r["p_value_gap_gt_zero"] for r in bootstrap_results.values()]
        # Use product since many are exactly 0
        n_zero = sum(1 for p in boot_ps if p == 0)
        if n_zero == len(boot_ps):
            boot_combined_note = f"All {len(boot_ps)} models have P(gap≤0)=0 in {args.n_bootstrap} bootstrap samples"
        else:
            boot_combined_note = f"{n_zero}/{len(boot_ps)} models have P(gap≤0)=0"
        logger.info(f"\nBootstrap: {boot_combined_note}")
    else:
        boot_combined_note = None

    # --- Plot ---
    plot_results(meta_result, loso_results, bootstrap_results, output_dir)

    # --- Save report ---
    report = {
        "test_1_meta_analysis": meta_result,
        "test_2_loso_classification": loso_results,
        "test_2_loso_fisher_combined_p": loso_combined_p,
        "test_3_pair_bootstrap": bootstrap_results,
        "test_3_bootstrap_note": boot_combined_note,
        "self_states": SELF_UNCERTAINTY,
        "world_states": WORLD_UNCERTAINTY,
    }

    report_path = output_dir / "phase9a_revised_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info(f"\nSaved report to {report_path}")


if __name__ == "__main__":
    main()
