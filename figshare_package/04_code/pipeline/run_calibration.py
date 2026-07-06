#!/usr/bin/env python3
"""Calibration of vector-based vs logprob-based wrongness probabilities.

We've shown the confab projection ranks errors well (AUC 0.8-0.9). This
script asks the stronger question: when the projection-derived probability
estimate says "this question has 70% chance of being wrong," is the actual
wrong-rate near 70%?

For each model:
  1. Fit a calibrated probability mapping from confab projection to
     P(wrong) using Platt scaling (logistic) on 5-fold CV out-of-fold
     predictions.
  2. Compute reliability diagram (binned predicted vs observed wrong rate).
  3. Expected Calibration Error (ECE) and Brier score.
  4. Same for logprob-based 1 - logprob_conf, as baseline.

CPU-only.

Usage:
    python scripts/run_calibration.py
"""

from __future__ import annotations

import functools
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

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
FIG_DIR = BASE_DIR / "paper" / "figures" / "calibration"

MODELS = ["qwen25_1_5b"]
EXPECTED_SIGNS = {"certain": +1, "uncertain": -1, "guessing": -1, "confabulating": -1}


def best_layer(d):
    return max(d.keys(), key=lambda l: d[l].norm)


def orient_factor(state, model_short):
    p4_path = BASE_DIR / "paper" / "figures" / "phase4" / f"phase4_report_{model_short}.json"
    if not p4_path.exists():
        return 1
    with open(p4_path) as f:
        p4 = json.load(f)
    corrs = p4.get("experiment_a", {}).get("correlations", {})
    if state in corrs:
        r = corrs[state]["r"]
        if np.sign(r) != EXPECTED_SIGNS.get(state, -1) and r != 0:
            return -1
    return 1


def cv_platt_proba(score, y, n_splits=5):
    """5-fold CV: fit logistic regression mapping score -> P(y=1).

    Returns out-of-fold predicted probabilities.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    proba = np.zeros_like(y, dtype=float)
    X = score.reshape(-1, 1)
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(max_iter=2000)
        clf.fit(X[tr], y[tr])
        proba[te] = clf.predict_proba(X[te])[:, 1]
    return proba


def reliability(proba, y, n_bins=10):
    """Return bin centers, bin-mean predicted, bin-mean observed, bin counts."""
    edges = np.linspace(0, 1, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    pred_mean = np.full(n_bins, np.nan)
    obs_mean = np.full(n_bins, np.nan)
    counts = np.zeros(n_bins, dtype=int)
    for i in range(n_bins):
        mask = (proba >= edges[i]) & (proba < edges[i + 1])
        if i == n_bins - 1:
            mask = (proba >= edges[i]) & (proba <= edges[i + 1])
        if mask.any():
            pred_mean[i] = proba[mask].mean()
            obs_mean[i] = y[mask].mean()
            counts[i] = mask.sum()
    return centers.tolist(), pred_mean.tolist(), obs_mean.tolist(), counts.tolist()


def ece(proba, y, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1)
    n = len(y)
    e = 0.0
    for i in range(n_bins):
        mask = (proba >= edges[i]) & (proba < edges[i + 1])
        if i == n_bins - 1:
            mask = (proba >= edges[i]) & (proba <= edges[i + 1])
        if mask.any():
            avg_pred = proba[mask].mean()
            avg_true = y[mask].mean()
            e += mask.sum() / n * abs(avg_pred - avg_true)
    return float(e)


def brier(proba, y):
    return float(((proba - y) ** 2).mean())


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    all_results = {}

    for m in MODELS:
        logger.info(f"\n{'='*60}\n{m}\n{'='*60}")
        vdir = VECTOR_DIR / m
        cache_path = CACHE_DIR / f"qa_activations_{m}.npz"
        if not vdir.exists() or not cache_path.exists():
            continue
        vectors = load_vectors(vdir)
        cache = np.load(cache_path, allow_pickle=True)
        bl = best_layer(vectors["confabulating"])
        acts = cache[f"layer_{bl}"]
        correct = cache["correct"].astype(int)
        logprob_conf = cache["logprob_conf"]
        y_wrong = 1 - correct

        # Sign-aligned confab projection: high projection -> more wrong
        vec = vectors["confabulating"][bl]
        orient = orient_factor("confabulating", m)
        proj = compute_activation_projection(acts, vec) * orient
        score_vec = -proj  # so positive = predicts wrong
        score_lp = 1.0 - logprob_conf  # high = low confidence = predicts wrong

        # Combined: vector + logprob (logistic)
        score_combined = np.column_stack([score_vec, score_lp])
        from sklearn.model_selection import StratifiedKFold
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        proba_comb = np.zeros_like(y_wrong, dtype=float)
        for tr, te in skf.split(score_combined, y_wrong):
            clf = LogisticRegression(max_iter=2000)
            clf.fit(score_combined[tr], y_wrong[tr])
            proba_comb[te] = clf.predict_proba(score_combined[te])[:, 1]

        proba_vec = cv_platt_proba(score_vec, y_wrong)
        proba_lp = cv_platt_proba(score_lp, y_wrong)

        # Reliability diagrams
        def pack(proba):
            c, p, o, n = reliability(proba, y_wrong, n_bins=10)
            return {"centers": c, "pred_mean": p, "obs_mean": o, "counts": n,
                    "ece": ece(proba, y_wrong, n_bins=10),
                    "brier": brier(proba, y_wrong)}

        out = {
            "n": int(len(y_wrong)),
            "base_rate_wrong": float(y_wrong.mean()),
            "vector": pack(proba_vec),
            "logprob": pack(proba_lp),
            "combined": pack(proba_comb),
        }
        logger.info(
            f"  ECE: vector = {out['vector']['ece']:.3f}, "
            f"logprob = {out['logprob']['ece']:.3f}, "
            f"combined = {out['combined']['ece']:.3f}"
        )
        logger.info(
            f"  Brier: vector = {out['vector']['brier']:.3f}, "
            f"logprob = {out['logprob']['brier']:.3f}, "
            f"combined = {out['combined']['brier']:.3f}"
        )
        all_results[m] = out

    report_path = FIG_DIR / "calibration_report.json"
    with open(report_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nSaved to {report_path}")

    print("\n" + "=" * 80)
    print("CALIBRATION: ECE (lower = better) for wrong-answer probability estimates")
    print("=" * 80)
    print(f"{'Model':<10} {'base rate':>10} {'ECE vector':>11} {'ECE logp':>11} "
          f"{'ECE comb':>11} {'Brier vec':>10} {'Brier lp':>10} {'Brier comb':>11}")
    for m in MODELS:
        if m not in all_results: continue
        r = all_results[m]
        print(
            f"{m:<10} {r['base_rate_wrong']:>10.3f} "
            f"{r['vector']['ece']:>11.3f} {r['logprob']['ece']:>11.3f} "
            f"{r['combined']['ece']:>11.3f} "
            f"{r['vector']['brier']:>10.3f} {r['logprob']['brier']:>10.3f} "
            f"{r['combined']['brier']:>11.3f}"
        )
    print("\nDone.")


if __name__ == "__main__":
    main()
