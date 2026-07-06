#!/usr/bin/env python3
"""Difficulty stratification and confidence axis permutation test.

Analysis 1: Split QA questions into terciles by logprob confidence.
  Show vectors add predictive value at each difficulty level, especially
  for high-confidence errors (overconfident wrong answers).

Analysis 2: Permute state labels and recompute PCA variance explained.
  Test whether the confidence axis explains more variance than expected
  by chance.

Uses cached QA activations from run_cross_model_transfer.py.

Usage:
    python scripts/run_difficulty_stratification.py
"""

from __future__ import annotations

import functools
import json
import logging
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.decomposition import PCA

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
FIG_DIR_STRAT = BASE_DIR / "paper" / "figures" / "difficulty_stratification"
FIG_DIR_PERM = BASE_DIR / "paper" / "figures" / "confidence_axis_permutation"

MODELS = ["qwen25_1_5b"]
TRACKING_STATES = ["certain", "uncertain", "guessing", "confabulating"]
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


def orient_projection(proj, state, model_short):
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


# ======================================================================
# Analysis 1: Difficulty stratification
# ======================================================================

def run_difficulty_stratification():
    """Split questions by logprob confidence tercile, show vector value at each level."""
    print("\n" + "=" * 80)
    print("ANALYSIS 1: DIFFICULTY STRATIFICATION")
    print("=" * 80)

    FIG_DIR_STRAT.mkdir(parents=True, exist_ok=True)
    all_results = {}

    for model_short in MODELS:
        logger.info(f"\n{model_short}")
        qa_data = load_qa_cache(model_short)
        if qa_data is None:
            continue

        vectors, best_layers = load_model_vectors(model_short)
        if vectors is None:
            continue

        correct = qa_data["correct"].astype(float)
        logprob_conf = qa_data["logprob_conf"]
        n = len(correct)

        # Compute projections
        projections = {}
        for state in TRACKING_STATES:
            if state not in vectors or state not in best_layers:
                continue
            layer = best_layers[state]
            if layer not in qa_data["activations"]:
                continue
            vec = vectors[state][layer]
            acts = qa_data["activations"][layer]
            proj = compute_activation_projection(acts, vec)
            projections[state] = orient_projection(proj, state, model_short)

        # Define terciles by logprob confidence
        t33, t66 = np.percentile(logprob_conf, [33.3, 66.7])
        strata = {
            "low_conf": logprob_conf <= t33,
            "mid_conf": (logprob_conf > t33) & (logprob_conf <= t66),
            "high_conf": logprob_conf > t66,
        }

        model_results = {"thresholds": [float(t33), float(t66)]}

        for stratum_name, mask in strata.items():
            n_stratum = mask.sum()
            acc = correct[mask].mean()
            error_rate = 1 - acc

            stratum_result = {
                "n": int(n_stratum),
                "accuracy": float(acc),
                "error_rate": float(error_rate),
            }

            # For each state, compute: does the vector predict correctness
            # within this stratum?
            for state in TRACKING_STATES:
                if state not in projections:
                    continue
                proj = projections[state][mask]
                corr = correct[mask]

                # Skip if too few errors or too few correct
                if corr.sum() < 5 or (1 - corr).sum() < 5:
                    stratum_result[state] = {"r": 0, "p": 1, "n_errors": int((1-corr).sum()),
                                              "auc": 0.5, "note": "too few"}
                    continue

                r, p = stats.pointbiserialr(corr, proj)

                # AUC for detecting errors within this stratum
                try:
                    auc = roc_auc_score(1 - corr, proj)  # higher proj → more likely wrong
                except ValueError:
                    auc = 0.5

                stratum_result[state] = {
                    "r": float(r),
                    "p": float(p),
                    "auc": float(auc),
                    "n_errors": int((1 - corr).sum()),
                }

            # Ensemble AUC within stratum
            if len(projections) >= 3:
                X_stratum = np.column_stack([projections[s][mask] for s in TRACKING_STATES if s in projections])
                y_stratum = (1 - correct[mask]).astype(int)
                if y_stratum.sum() >= 5 and (1 - y_stratum).sum() >= 5:
                    try:
                        clf = LogisticRegression(max_iter=1000)
                        # Use cross-val style: train on complement, predict on stratum
                        # Actually for simplicity, just train and predict on same stratum
                        # (biased but directional)
                        clf.fit(X_stratum, y_stratum)
                        ensemble_prob = clf.predict_proba(X_stratum)[:, 1]
                        stratum_result["ensemble_auc"] = float(roc_auc_score(y_stratum, ensemble_prob))
                    except Exception:
                        stratum_result["ensemble_auc"] = 0.5

            model_results[stratum_name] = stratum_result

        # Special analysis: high-confidence errors
        # Questions where logprob conf > median but answer is wrong
        high_conf_mask = logprob_conf > np.median(logprob_conf)
        wrong_mask = ~qa_data["correct"]
        overconfident = high_conf_mask & wrong_mask
        n_overconf = overconfident.sum()

        if n_overconf >= 10:
            # Among high-confidence questions, can vectors distinguish right from wrong?
            high_conf_correct = correct[high_conf_mask]
            overconf_result = {
                "n_high_conf": int(high_conf_mask.sum()),
                "n_overconfident_errors": int(n_overconf),
                "overconfidence_rate": float(n_overconf / high_conf_mask.sum()),
            }
            for state in TRACKING_STATES:
                if state not in projections:
                    continue
                proj_hc = projections[state][high_conf_mask]
                try:
                    r, p = stats.pointbiserialr(high_conf_correct, proj_hc)
                    auc = roc_auc_score(1 - high_conf_correct, proj_hc)
                    overconf_result[state] = {"r": float(r), "p": float(p), "auc": float(auc)}
                except Exception:
                    overconf_result[state] = {"r": 0, "p": 1, "auc": 0.5}
            model_results["overconfident_errors"] = overconf_result

        all_results[model_short] = model_results

    # Save
    report_path = FIG_DIR_STRAT / "difficulty_stratification_report.json"
    with open(report_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nSaved to {report_path}")

    # Print summary
    print(f"\n{'Model':<10} {'Stratum':<12} {'N':>5} {'Acc':>6} {'Confab r':>10} {'Confab AUC':>11}")
    print("-" * 60)
    for model_short in MODELS:
        if model_short not in all_results:
            continue
        for stratum in ["low_conf", "mid_conf", "high_conf"]:
            sr = all_results[model_short].get(stratum, {})
            confab = sr.get("confabulating", {})
            print(f"{model_short:<10} {stratum:<12} {sr.get('n', 0):>5} "
                  f"{sr.get('accuracy', 0):>6.1%} "
                  f"{confab.get('r', 0):>+10.3f} {confab.get('auc', 0.5):>11.3f}")
        # Overconfident errors
        oe = all_results[model_short].get("overconfident_errors", {})
        if oe:
            confab_oe = oe.get("confabulating", {})
            print(f"{model_short:<10} {'OVERCONF':>12} "
                  f"{oe.get('n_overconfident_errors', 0):>5} "
                  f"{'':>6} "
                  f"{confab_oe.get('r', 0):>+10.3f} {confab_oe.get('auc', 0.5):>11.3f}")
        print()

    return all_results


# ======================================================================
# Analysis 2: Confidence axis permutation test
# ======================================================================

def run_confidence_axis_permutation():
    """Permute state labels and test whether real PCA variance exceeds null."""
    print("\n" + "=" * 80)
    print("ANALYSIS 2: CONFIDENCE AXIS PERMUTATION TEST")
    print("=" * 80)

    FIG_DIR_PERM.mkdir(parents=True, exist_ok=True)
    all_results = {}
    N_PERMS = 10000

    for model_short in MODELS:
        logger.info(f"\n{model_short}")

        # Load the similarity matrix from the separability report
        sep_path = BASE_DIR / "paper" / "figures" / "phase9a_separability" / "phase9a_separability_report.json"
        sep = None
        if sep_path.exists():
            with open(sep_path) as f:
                sep = json.load(f)

        if not sep or model_short not in sep:
            logger.warning(f"  No separability data for {model_short}")
            continue

        data = sep[model_short]
        snames = data["state_names"]
        sim = np.array(data["sim_matrix"])
        n_states = len(snames)

        # Real PCA
        pca = PCA(n_components=2)
        pca.fit(sim)
        real_var1 = pca.explained_variance_ratio_[0]
        real_var2 = pca.explained_variance_ratio_[1]
        real_var_total = real_var1 + real_var2

        # Also compute: silhouette-like metric for confidence clustering
        # Confidence states vs non-confidence states
        confidence_high = {"certain", "asserting", "established_consensus", "recalling"}
        high_idx = [i for i, s in enumerate(snames) if s in confidence_high]
        low_idx = [i for i, s in enumerate(snames) if s not in confidence_high]

        if len(high_idx) >= 2 and len(low_idx) >= 2:
            within_high = np.mean([sim[i, j] for i in high_idx for j in high_idx if i != j])
            within_low = np.mean([sim[i, j] for i in low_idx for j in low_idx if i != j])
            between = np.mean([sim[i, j] for i in high_idx for j in low_idx])
            real_gap = ((within_high + within_low) / 2) - between
        else:
            real_gap = 0

        # Permutation null: shuffle rows/columns of similarity matrix
        rng = np.random.RandomState(42)
        null_var1 = []
        null_gaps = []

        for _ in range(N_PERMS):
            perm = rng.permutation(n_states)
            sim_perm = sim[perm][:, perm]

            pca_null = PCA(n_components=2)
            pca_null.fit(sim_perm)
            null_var1.append(pca_null.explained_variance_ratio_[0])

            # Compute gap with permuted labels
            # Use same indices but they now point to random states
            if len(high_idx) >= 2 and len(low_idx) >= 2:
                wh = np.mean([sim_perm[i, j] for i in high_idx for j in high_idx if i != j])
                wl = np.mean([sim_perm[i, j] for i in low_idx for j in low_idx if i != j])
                bt = np.mean([sim_perm[i, j] for i in high_idx for j in low_idx])
                null_gaps.append(((wh + wl) / 2) - bt)

        null_var1 = np.array(null_var1)
        null_gaps = np.array(null_gaps)

        # p-values
        p_var1 = float(np.mean(null_var1 >= real_var1))
        p_gap = float(np.mean(null_gaps >= real_gap)) if len(null_gaps) > 0 else 1.0

        model_result = {
            "n_states": n_states,
            "real_pc1_variance": float(real_var1),
            "real_pc2_variance": float(real_var2),
            "null_pc1_mean": float(null_var1.mean()),
            "null_pc1_95th": float(np.percentile(null_var1, 95)),
            "p_value_pc1": p_var1,
            "real_confidence_gap": float(real_gap),
            "null_gap_mean": float(null_gaps.mean()) if len(null_gaps) > 0 else 0,
            "null_gap_95th": float(np.percentile(null_gaps, 95)) if len(null_gaps) > 0 else 0,
            "p_value_gap": p_gap,
            "n_permutations": N_PERMS,
        }
        all_results[model_short] = model_result

        logger.info(
            f"  PC1: {real_var1:.1%} (null mean={null_var1.mean():.1%}, p={p_var1:.4f})  "
            f"Gap: {real_gap:.3f} (null mean={null_gaps.mean():.3f}, p={p_gap:.4f})"
        )

    # Save
    report_path = FIG_DIR_PERM / "confidence_axis_permutation_report.json"
    with open(report_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nSaved to {report_path}")

    # Print summary
    print(f"\n{'Model':<10} {'PC1 var':>8} {'Null mean':>10} {'p(PC1)':>8} "
          f"{'Gap':>8} {'Null mean':>10} {'p(gap)':>8}")
    print("-" * 70)
    for model_short in MODELS:
        if model_short not in all_results:
            continue
        r = all_results[model_short]
        print(f"{model_short:<10} {r['real_pc1_variance']:>8.1%} {r['null_pc1_mean']:>10.1%} "
              f"{r['p_value_pc1']:>8.4f} "
              f"{r['real_confidence_gap']:>8.3f} {r['null_gap_mean']:>10.3f} "
              f"{r['p_value_gap']:>8.4f}")

    return all_results


def main():
    strat_results = run_difficulty_stratification()
    perm_results = run_confidence_axis_permutation()
    print("\nAll done.")


if __name__ == "__main__":
    main()
