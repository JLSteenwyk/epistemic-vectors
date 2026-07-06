#!/usr/bin/env python3
"""Partial correlation analysis: do epistemic vectors predict correctness
beyond what logprob confidence already captures?

For each model and tracking state:
  1. Raw correlation: r(projection, correctness)
  2. Partial correlation: r(projection, correctness | logprob_conf)
     — residualize both projection and correctness on logprob_conf,
       then correlate the residuals
  3. FDR correction across all tests

If partial correlations remain significant, the vectors capture information
about model reliability that is not reducible to output-level confidence.

Uses cached QA activations from run_cross_model_transfer.py.

Usage:
    python scripts/run_partial_correlation.py
"""

from __future__ import annotations

import functools
import json
import logging
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.vectors.extraction import compute_activation_projection, load_vectors

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    force=True,
    stream=sys.stderr,
)
print = functools.partial(print, flush=True)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
VECTOR_DIR = BASE_DIR / "data" / "vectors"
CACHE_DIR = BASE_DIR / "data" / "qa_cache"
FIG_DIR = BASE_DIR / "paper" / "figures" / "partial_correlation"

MODELS = ["qwen25_1_5b"]
TRACKING_STATES = ["certain", "uncertain", "guessing", "confabulating"]

# Expected signs for orientation
EXPECTED_SIGNS = {"certain": +1, "uncertain": -1, "guessing": -1, "confabulating": -1}


def load_qa_cache(short_name):
    cache_path = CACHE_DIR / f"qa_activations_{short_name}.npz"
    if not cache_path.exists():
        return None
    data = np.load(cache_path, allow_pickle=True)
    return {
        "activations": {int(k.split("_")[1]): data[k] for k in data.files if k.startswith("layer_")},
        "correct": data["correct"],
        "logprob_conf": data["logprob_conf"],
    }


def load_model_vectors(short_name):
    vdir = VECTOR_DIR / short_name
    if not vdir.exists():
        return None, None
    vectors = load_vectors(vdir)
    best_layers = {}
    for state_name, layer_vecs in vectors.items():
        best_layers[state_name] = max(layer_vecs.keys(), key=lambda l: layer_vecs[l].norm)
    return vectors, best_layers


def partial_correlation(x, y, z):
    """Compute partial correlation r(x, y | z).

    Residualize x and y on z via OLS, then correlate residuals.

    Args:
        x: array of shape (n,)
        y: array of shape (n,)
        z: array of shape (n,) or (n, k) — covariates to control for

    Returns:
        (r_partial, p_value)
    """
    z = np.atleast_2d(z).T if z.ndim == 1 else z
    # Add intercept
    Z = np.column_stack([np.ones(len(z)), z])

    # Residualize x on z
    beta_x = np.linalg.lstsq(Z, x, rcond=None)[0]
    resid_x = x - Z @ beta_x

    # Residualize y on z
    beta_y = np.linalg.lstsq(Z, y, rcond=None)[0]
    resid_y = y - Z @ beta_y

    # Correlate residuals
    r, p = stats.pearsonr(resid_x, resid_y)
    return float(r), float(p)


def orient_projection(proj, state, model_short):
    """Flip projection sign if phase4 correlation was inverted."""
    p4_path = BASE_DIR / "paper" / "figures" / "phase4" / f"phase4_report_{model_short}.json"
    if not p4_path.exists():
        return proj
    with open(p4_path) as f:
        p4 = json.load(f)
    corrs = p4.get("experiment_a", {}).get("correlations", {})
    if state in corrs:
        observed_sign = np.sign(corrs[state]["r"])
        expected_sign = EXPECTED_SIGNS.get(state, -1)
        if observed_sign != expected_sign and corrs[state]["r"] != 0:
            return -proj
    return proj


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    all_results = {}
    all_p_values = []  # For FDR correction
    all_p_labels = []

    for model_short in MODELS:
        logger.info(f"\n{'='*60}\n{model_short}\n{'='*60}")

        qa_data = load_qa_cache(model_short)
        if qa_data is None:
            logger.warning(f"No cached QA data for {model_short}")
            continue

        vectors, best_layers = load_model_vectors(model_short)
        if vectors is None:
            continue

        correct = qa_data["correct"].astype(float)
        logprob_conf = qa_data["logprob_conf"]
        n = len(correct)

        model_results = {"n": n, "accuracy": float(correct.mean()), "states": {}}

        for state in TRACKING_STATES:
            if state not in vectors or state not in best_layers:
                continue

            layer = best_layers[state]
            if layer not in qa_data["activations"]:
                logger.warning(f"  {state}: layer {layer} not in cache")
                continue

            vec = vectors[state][layer]
            acts = qa_data["activations"][layer]
            proj = compute_activation_projection(acts, vec)
            proj = orient_projection(proj, state, model_short)

            # 1. Raw correlation
            r_raw, p_raw = stats.pointbiserialr(correct, proj)

            # 2. Partial correlation controlling for logprob confidence
            r_partial, p_partial = partial_correlation(proj, correct, logprob_conf)

            # 3. Also compute: does logprob conf still predict after controlling for vector?
            r_logprob_partial, p_logprob_partial = partial_correlation(
                logprob_conf, correct, proj
            )

            # 4. Incremental R² — how much variance does vector add beyond logprob?
            # R² of logprob alone
            r_logprob_raw, _ = stats.pointbiserialr(correct, logprob_conf)
            r2_logprob = r_logprob_raw ** 2

            # R² of logprob + vector (multiple regression)
            X = np.column_stack([np.ones(n), logprob_conf, proj])
            beta = np.linalg.lstsq(X, correct, rcond=None)[0]
            pred = X @ beta
            ss_res = np.sum((correct - pred) ** 2)
            ss_tot = np.sum((correct - correct.mean()) ** 2)
            r2_combined = 1 - ss_res / ss_tot
            delta_r2 = r2_combined - r2_logprob

            state_result = {
                "layer": layer,
                "r_raw": float(r_raw),
                "p_raw": float(p_raw),
                "r_partial": float(r_partial),
                "p_partial": float(p_partial),
                "r_logprob_partial": float(r_logprob_partial),
                "p_logprob_partial": float(p_logprob_partial),
                "r2_logprob_only": float(r2_logprob),
                "r2_combined": float(r2_combined),
                "delta_r2": float(delta_r2),
            }
            model_results["states"][state] = state_result

            # Collect for FDR
            all_p_values.append(p_raw)
            all_p_labels.append(f"{model_short}_{state}_raw")
            all_p_values.append(p_partial)
            all_p_labels.append(f"{model_short}_{state}_partial")

            logger.info(
                f"  {state:20s}  raw r={r_raw:+.3f} (p={p_raw:.2e})  "
                f"partial r={r_partial:+.3f} (p={p_partial:.2e})  "
                f"ΔR²={delta_r2:+.4f}"
            )

        all_results[model_short] = model_results

    # FDR correction (Benjamini-Hochberg)
    if all_p_values:
        rejected, p_corrected, _, _ = multipletests(all_p_values, method="fdr_bh")
        fdr_results = {}
        for label, p_orig, p_corr, rej in zip(all_p_labels, all_p_values, p_corrected, rejected):
            fdr_results[label] = {
                "p_original": float(p_orig),
                "p_fdr": float(p_corr),
                "significant_fdr": bool(rej),
            }
        all_results["fdr_correction"] = fdr_results

    # Save
    report_path = FIG_DIR / "partial_correlation_report.json"
    with open(report_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nSaved report to {report_path}")

    # Print summary
    print("\n" + "=" * 80)
    print("PARTIAL CORRELATION ANALYSIS: Do vectors predict beyond logprob confidence?")
    print("=" * 80)
    print(f"{'Model':<10} {'State':<16} {'r_raw':>8} {'r_partial':>10} {'p_partial':>12} {'ΔR²':>8} {'FDR sig':>8}")
    print("-" * 80)

    for model_short in MODELS:
        if model_short not in all_results:
            continue
        res = all_results[model_short]
        for state in TRACKING_STATES:
            if state not in res["states"]:
                continue
            sr = res["states"][state]
            fdr_key = f"{model_short}_{state}_partial"
            fdr_sig = all_results.get("fdr_correction", {}).get(fdr_key, {}).get("significant_fdr", False)
            sig_marker = "***" if fdr_sig else "ns"
            print(
                f"{model_short:<10} {state:<16} {sr['r_raw']:+.3f}   "
                f"{sr['r_partial']:+.3f}     {sr['p_partial']:.2e}   "
                f"{sr['delta_r2']:+.4f}   {sig_marker}"
            )
        print()

    # Summary statistics
    partial_rs = []
    delta_r2s = []
    for model_short in MODELS:
        if model_short not in all_results:
            continue
        for state, sr in all_results[model_short]["states"].items():
            partial_rs.append(abs(sr["r_partial"]))
            delta_r2s.append(sr["delta_r2"])

    if partial_rs:
        print(f"Mean |r_partial|: {np.mean(partial_rs):.3f}")
        print(f"Mean ΔR²: {np.mean(delta_r2s):+.4f}")

        # Count how many remain significant after FDR
        fdr = all_results.get("fdr_correction", {})
        n_partial_tests = sum(1 for k in fdr if k.endswith("_partial"))
        n_sig = sum(1 for k in fdr if k.endswith("_partial") and fdr[k]["significant_fdr"])
        print(f"FDR-significant partial correlations: {n_sig}/{n_partial_tests}")

    print("\nDone.")


if __name__ == "__main__":
    main()
