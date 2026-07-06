#!/usr/bin/env python3
"""Confabulation detection evaluation.

Reframes the epistemic vector analysis as a practical hallucination detector.
Computes precision/recall/F1 at various thresholds for:
  1. Logprob-only detector (flag low-confidence answers)
  2. Vector-only detector (flag high confabulating / low certain projection)
  3. Ensemble detector (logistic regression combining both)

Uses cached QA activations from run_cross_model_transfer.py.

Usage:
    python scripts/run_confab_detection.py
"""

from __future__ import annotations

import functools
import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.vectors.extraction import EpistemicVector, compute_activation_projection, load_vectors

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
FIG_DIR = BASE_DIR / "paper" / "figures" / "confab_detection"

MODELS = ["qwen25_1_5b"]
TRACKING_STATES = ["certain", "uncertain", "guessing", "confabulating"]

# Expected signs for orientation
EXPECTED_SIGNS = {"certain": +1, "uncertain": -1, "guessing": -1, "confabulating": -1}


def load_qa_cache(short_name):
    """Load cached QA activations and labels."""
    cache_path = CACHE_DIR / f"qa_activations_{short_name}.npz"
    if not cache_path.exists():
        logger.warning(f"No cache for {short_name} — run run_cross_model_transfer.py first")
        return None
    data = np.load(cache_path, allow_pickle=True)
    return {
        "activations": {int(k.split("_")[1]): data[k] for k in data.files if k.startswith("layer_")},
        "correct": data["correct"],
        "logprob_conf": data["logprob_conf"],
    }


def load_model_vectors(short_name):
    """Load vectors and find best layers."""
    vdir = VECTOR_DIR / short_name
    if not vdir.exists():
        return None, None
    vectors = load_vectors(vdir)
    best_layers = {}
    for state_name, layer_vecs in vectors.items():
        best_layers[state_name] = max(layer_vecs.keys(), key=lambda l: layer_vecs[l].norm)
    return vectors, best_layers


def orient_projections(projections, model_short):
    """Orient projections based on phase4 correlations."""
    p4_path = BASE_DIR / "paper" / "figures" / "phase4" / f"phase4_report_{model_short}.json"
    if not p4_path.exists():
        return projections

    with open(p4_path) as f:
        p4 = json.load(f)
    corrs = p4.get("experiment_a", {}).get("correlations", {})

    oriented = {}
    for state, proj in projections.items():
        if state in corrs:
            observed_sign = np.sign(corrs[state]["r"])
            expected_sign = EXPECTED_SIGNS.get(state, -1)
            if observed_sign != expected_sign and corrs[state]["r"] != 0:
                oriented[state] = -proj
            else:
                oriented[state] = proj
        else:
            oriented[state] = proj
    return oriented


def compute_projections(qa_data, vectors, best_layers):
    """Compute tracking state projections for QA activations."""
    projections = {}
    for state in TRACKING_STATES:
        if state not in vectors or state not in best_layers:
            continue
        layer = best_layers[state]
        if layer not in qa_data["activations"]:
            continue
        vec = vectors[state][layer]
        acts = qa_data["activations"][layer]
        projections[state] = compute_activation_projection(acts, vec)
    return projections


def evaluate_detector(y_true, y_score, name):
    """Evaluate a detector's precision/recall/F1/AUC.

    y_true: 1 = incorrect (confabulation), 0 = correct
    y_score: higher = more likely confabulating
    """
    # ROC
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = roc_auc_score(y_true, y_score)

    # PR curve
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    pr_auc = average_precision_score(y_true, y_score)

    # Best F1
    f1_scores = 2 * precision * recall / (precision + recall + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_f1 = f1_scores[best_idx]
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0

    # F1 at common thresholds
    f1_at_thresholds = {}
    for target_recall in [0.5, 0.7, 0.8, 0.9]:
        idx = np.argmin(np.abs(recall - target_recall))
        f1_at_thresholds[f"recall_{target_recall:.1f}"] = {
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1": float(f1_scores[idx]),
        }

    return {
        "name": name,
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "best_f1": float(best_f1),
        "best_threshold": float(best_threshold),
        "f1_at_thresholds": f1_at_thresholds,
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
    }


def run_detection(model_short, qa_data, projections):
    """Run full detection evaluation for one model."""
    correct = qa_data["correct"]
    logprob_conf = qa_data["logprob_conf"]

    # Detection target: incorrect answers (potential confabulations)
    y_true = (~correct).astype(int)  # 1 = incorrect
    error_rate = y_true.mean()
    logger.info(f"  {model_short}: {y_true.sum()}/{len(y_true)} incorrect ({error_rate:.1%})")

    results = {"error_rate": float(error_rate), "n": int(len(y_true))}

    # 1. Logprob-only detector: low confidence → likely wrong
    logprob_score = 1 - logprob_conf  # higher = more likely wrong
    results["logprob"] = evaluate_detector(y_true, logprob_score, "Logprob")

    # 2. Vector-only detector: high confabulating projection → likely wrong
    if "confabulating" in projections:
        confab_score = projections["confabulating"]  # oriented: higher = more confabulating
        results["vector_confab"] = evaluate_detector(y_true, confab_score, "Confab vector")

    # 3. Multi-vector detector: combine all tracking projections
    if len(projections) >= 3:
        # Combine: confab + uncertain - certain (all oriented)
        combined = np.zeros(len(y_true))
        weights = {"confabulating": 1.0, "uncertain": 0.8, "guessing": 0.5, "certain": -1.0}
        for state, w in weights.items():
            if state in projections:
                combined += w * projections[state]
        results["vector_combined"] = evaluate_detector(y_true, combined, "Combined vectors")

    # 4. Ensemble: logistic regression with CV
    feature_names = ["logprob_conf"] + [s for s in TRACKING_STATES if s in projections]
    X = np.column_stack(
        [logprob_conf] + [projections[s] for s in TRACKING_STATES if s in projections]
    )
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    ensemble_scores = np.zeros(len(y_true))

    for train_idx, test_idx in skf.split(X_scaled, y_true):
        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(X_scaled[train_idx], y_true[train_idx])
        ensemble_scores[test_idx] = clf.predict_proba(X_scaled[test_idx])[:, 1]

    results["ensemble"] = evaluate_detector(y_true, ensemble_scores, "Ensemble")

    # Get feature importance from a full-data fit
    clf_full = LogisticRegression(max_iter=1000, C=1.0)
    clf_full.fit(X_scaled, y_true)
    results["ensemble_coefficients"] = {
        name: float(coef) for name, coef in zip(feature_names, clf_full.coef_[0])
    }

    return results


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    all_results = {}
    for model_short in MODELS:
        logger.info(f"\n{'='*60}\n{model_short}\n{'='*60}")

        qa_data = load_qa_cache(model_short)
        if qa_data is None:
            continue

        vectors, best_layers = load_model_vectors(model_short)
        if vectors is None:
            continue

        projections = compute_projections(qa_data, vectors, best_layers)
        projections = orient_projections(projections, model_short)
        logger.info(f"  Projections computed for: {list(projections.keys())}")

        results = run_detection(model_short, qa_data, projections)
        all_results[model_short] = results

    # Save report
    report_path = FIG_DIR / "confab_detection_report.json"
    with open(report_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"\nSaved report to {report_path}")

    # Print summary
    print("\n" + "="*70)
    print("CONFABULATION DETECTION RESULTS")
    print("="*70)
    for model_short, res in all_results.items():
        print(f"\n{model_short} (error rate: {res['error_rate']:.1%}, n={res['n']}):")
        for method in ["logprob", "vector_confab", "vector_combined", "ensemble"]:
            if method in res:
                m = res[method]
                print(f"  {m['name']:20s}  ROC-AUC={m['roc_auc']:.3f}  PR-AUC={m['pr_auc']:.3f}  best-F1={m['best_f1']:.3f}")
        if "ensemble_coefficients" in res:
            print(f"  Ensemble coefs: {res['ensemble_coefficients']}")

    print("\nDone.")


if __name__ == "__main__":
    main()
