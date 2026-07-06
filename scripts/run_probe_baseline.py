#!/usr/bin/env python3
"""Linear probe baseline comparison.

Compares the contrastive mean-difference vectors against supervised linear
probes trained directly to predict correctness. Answers: do we need the
structured epistemic vector approach, or would any linear probe on activations
capture the same information?

Three conditions per model (5-fold CV):
  1. Contrastive vector projections at best layers (4 features)
  2. Supervised probe: logistic regression on raw activations at best layer
  3. Ensemble: contrastive projections + logprob confidence

We compare AUC on held-out folds. If (2) matches (1), the structured
approach is unnecessary. If (1) >= (2), the taxonomy-based extraction
captures task-relevant structure more efficiently than supervised probing.

Uses cached QA activations.

Usage:
    python scripts/run_probe_baseline.py
"""

from __future__ import annotations

import functools
import json
import logging
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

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
FIG_DIR = BASE_DIR / "paper" / "figures" / "probe_baseline"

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


def cross_val_auc(X, y, n_splits=5, C=1.0):
    """5-fold CV AUC for logistic regression."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = []
    for tr_idx, te_idx in skf.split(X, y):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr_idx])
        X_te = scaler.transform(X[te_idx])
        clf = LogisticRegression(max_iter=2000, C=C)
        clf.fit(X_tr, y[tr_idx])
        proba = clf.predict_proba(X_te)[:, 1]
        scores.append(roc_auc_score(y[te_idx], proba))
    return float(np.mean(scores)), float(np.std(scores))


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

        correct = qa_data["correct"].astype(int)
        logprob_conf = qa_data["logprob_conf"]
        y_errors = 1 - correct  # detect errors

        # Build contrastive projections for tracking states
        projections = {}
        for state in TRACKING_STATES:
            if state not in vectors or state not in best_layers:
                continue
            bl = best_layers[state]
            if bl not in qa_data["activations"]:
                continue
            vec = vectors[state][bl]
            acts = qa_data["activations"][bl]
            projections[state] = orient_projection(
                compute_activation_projection(acts, vec), state, model_short
            )

        if not projections:
            continue

        # Condition 1: Contrastive projections only
        X_contrastive = np.column_stack([projections[s] for s in TRACKING_STATES if s in projections])
        auc_c, std_c = cross_val_auc(X_contrastive, y_errors)

        # Condition 2: Supervised probe on raw activations at a representative layer
        # Use the best layer of the confabulating vector as the representative layer
        rep_layer = best_layers.get("confabulating", list(best_layers.values())[0])
        X_raw = qa_data["activations"][rep_layer]
        auc_raw, std_raw = cross_val_auc(X_raw, y_errors, C=0.01)  # strong regularization for high-dim

        # Condition 3: Logprob only
        auc_lp, std_lp = cross_val_auc(logprob_conf.reshape(-1, 1), y_errors)

        # Condition 4: Contrastive + logprob
        X_full = np.column_stack([X_contrastive, logprob_conf])
        auc_full, std_full = cross_val_auc(X_full, y_errors)

        # Condition 5: Supervised probe + logprob (raw high-dim + scalar)
        X_raw_lp = np.column_stack([X_raw, logprob_conf])
        auc_raw_lp, std_raw_lp = cross_val_auc(X_raw_lp, y_errors, C=0.01)

        model_result = {
            "n": int(len(correct)),
            "rep_layer": int(rep_layer),
            "hidden_dim": int(X_raw.shape[1]),
            "auc_contrastive_only": {"mean": auc_c, "std": std_c},
            "auc_probe_only": {"mean": auc_raw, "std": std_raw},
            "auc_logprob_only": {"mean": auc_lp, "std": std_lp},
            "auc_contrastive_plus_logprob": {"mean": auc_full, "std": std_full},
            "auc_probe_plus_logprob": {"mean": auc_raw_lp, "std": std_raw_lp},
            "parameters": {
                "contrastive": len(projections),
                "probe": int(X_raw.shape[1]),
                "logprob": 1,
                "contrastive_plus_logprob": len(projections) + 1,
                "probe_plus_logprob": int(X_raw.shape[1]) + 1,
            },
        }
        all_results[model_short] = model_result

        logger.info(
            f"  Contrastive (4 params): AUC = {auc_c:.3f} ± {std_c:.3f}\n"
            f"  Probe ({X_raw.shape[1]} params): AUC = {auc_raw:.3f} ± {std_raw:.3f}\n"
            f"  Logprob (1 param): AUC = {auc_lp:.3f} ± {std_lp:.3f}\n"
            f"  Contrastive + logprob (5 params): AUC = {auc_full:.3f} ± {std_full:.3f}\n"
            f"  Probe + logprob: AUC = {auc_raw_lp:.3f} ± {std_raw_lp:.3f}"
        )

    # Save
    report_path = FIG_DIR / "probe_baseline_report.json"
    with open(report_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nSaved to {report_path}")

    # Print summary
    print("\n" + "=" * 85)
    print("PROBE BASELINE: Are contrastive vectors as good as supervised probes?")
    print("=" * 85)
    print(f"{'Model':<10} {'Contrastive':>13} {'Probe':>13} {'Logprob':>12} {'Contr+LP':>12} {'Probe+LP':>12}")
    print(f"{'':<10} {'(4 params)':>13} {'(4k params)':>13} {'(1 param)':>12} {'(5 params)':>12} {'(4k+1)':>12}")
    print("-" * 85)
    for model_short in MODELS:
        if model_short not in all_results:
            continue
        r = all_results[model_short]
        print(
            f"{model_short:<10} "
            f"{r['auc_contrastive_only']['mean']:>8.3f}     "
            f"{r['auc_probe_only']['mean']:>8.3f}     "
            f"{r['auc_logprob_only']['mean']:>8.3f}    "
            f"{r['auc_contrastive_plus_logprob']['mean']:>8.3f}    "
            f"{r['auc_probe_plus_logprob']['mean']:>8.3f}"
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
