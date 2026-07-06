#!/usr/bin/env python3
"""Compare letter-entropy error detection to confab projection.

Reads letter_entropy_{model}.npz and qa_activations_{model}.npz; computes:
  - AUC of -entropy for predicting wrong answers
  - AUC of -logprob_conf (existing) for predicting wrong answers
  - AUC of sign-aligned confab projection
  - AUC of combined letter-entropy + confab projection (logistic regression)
  - 5-fold CV for the combined model

Writes paper/figures/letter_entropy/letter_entropy_report.json.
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
from sklearn.model_selection import StratifiedKFold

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
FIG_DIR = BASE_DIR / "paper" / "figures" / "letter_entropy"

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


def cv_auc(X, y, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    aucs = []
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(max_iter=2000)
        clf.fit(X[tr], y[tr])
        proba = clf.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y[te], proba))
    return float(np.mean(aucs)), float(np.std(aucs))


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    all_results = {}

    for m in MODELS:
        le_path = CACHE_DIR / f"letter_entropy_{m}.npz"
        qa_path = CACHE_DIR / f"qa_activations_{m}.npz"
        if not le_path.exists() or not qa_path.exists():
            logger.warning(f"  missing data for {m}, skipping")
            continue
        le = np.load(le_path)
        qa = np.load(qa_path, allow_pickle=True)
        vdir = VECTOR_DIR / m
        vectors = load_vectors(vdir)

        entropy = le["entropy"]
        correct = qa["correct"].astype(bool)
        logprob_conf = qa["logprob_conf"]
        y_wrong = (~correct).astype(int)

        valid = ~np.isnan(entropy)
        entropy = entropy[valid]
        correct = correct[valid]
        logprob_conf = logprob_conf[valid]
        y_wrong = y_wrong[valid]

        # Confab projection at best layer
        bl = best_layer(vectors["confabulating"])
        acts = qa[f"layer_{bl}"][valid]
        vec = vectors["confabulating"][bl]
        orient = orient_factor("confabulating", m)
        # Oriented projection: higher value = more confabulating = more likely wrong
        confab_score = compute_activation_projection(acts, vec) * orient

        n = int(valid.sum())

        # Single-feature AUCs
        auc_entropy = roc_auc_score(y_wrong, entropy)
        auc_neg_logp = roc_auc_score(y_wrong, 1.0 - logprob_conf)
        auc_confab = roc_auc_score(y_wrong, confab_score)

        # CV combined: entropy + confab
        X_ent_confab = np.column_stack([entropy, confab_score])
        auc_eb, std_eb = cv_auc(X_ent_confab, y_wrong)

        # CV combined: entropy + logprob_conf
        X_ent_lp = np.column_stack([entropy, 1.0 - logprob_conf])
        auc_elp, std_elp = cv_auc(X_ent_lp, y_wrong)

        # CV combined: all three
        X_all = np.column_stack([entropy, 1.0 - logprob_conf, confab_score])
        auc_all, std_all = cv_auc(X_all, y_wrong)

        # Correlation between entropy and confab score
        r_ent_confab = float(stats.pearsonr(entropy, confab_score).statistic)
        r_ent_logp = float(stats.pearsonr(entropy, 1.0 - logprob_conf).statistic)
        r_ent_correct = float(stats.pointbiserialr(y_wrong, entropy).statistic)

        all_results[m] = {
            "n": n,
            "rep_layer": int(bl),
            "auc_entropy": auc_entropy,
            "auc_logprob_only": auc_neg_logp,
            "auc_confab": auc_confab,
            "auc_entropy_plus_confab": {"mean": auc_eb, "std": std_eb},
            "auc_entropy_plus_logprob": {"mean": auc_elp, "std": std_elp},
            "auc_all_three": {"mean": auc_all, "std": std_all},
            "r_entropy_vs_confab": r_ent_confab,
            "r_entropy_vs_logprob": r_ent_logp,
            "r_entropy_vs_wrong": r_ent_correct,
            "mean_entropy": float(entropy.mean()),
            "mean_entropy_correct": float(entropy[~y_wrong.astype(bool)].mean()),
            "mean_entropy_wrong": float(entropy[y_wrong.astype(bool)].mean()),
        }

        logger.info(
            f"  {m:<10} n={n:<5}  "
            f"AUC: entropy={auc_entropy:.3f}, logp={auc_neg_logp:.3f}, "
            f"confab={auc_confab:.3f}, ent+confab={auc_eb:.3f}, "
            f"all3={auc_all:.3f}"
        )
        logger.info(
            f"          r(entropy, confab)={r_ent_confab:+.3f}  "
            f"r(entropy, logp)={r_ent_logp:+.3f}  "
            f"r(entropy, wrong)={r_ent_correct:+.3f}"
        )

    out_path = FIG_DIR / "letter_entropy_report.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nSaved to {out_path}")

    # Summary table
    print("\n" + "=" * 95)
    print("LETTER-ENTROPY vs CONFAB-PROJECTION error detection (AUC)")
    print("=" * 95)
    print(f"{'Model':<10} {'n':>5} {'Entropy':>9} {'Logprob':>9} {'Confab':>9} "
          f"{'Ent+Confab':>11} {'Ent+LP':>9} {'All 3':>9}")
    for m in MODELS:
        if m not in all_results: continue
        r = all_results[m]
        print(f"{m:<10} {r['n']:>5d} {r['auc_entropy']:>9.3f} "
              f"{r['auc_logprob_only']:>9.3f} {r['auc_confab']:>9.3f} "
              f"{r['auc_entropy_plus_confab']['mean']:>11.3f} "
              f"{r['auc_entropy_plus_logprob']['mean']:>9.3f} "
              f"{r['auc_all_three']['mean']:>9.3f}")
    print("\nDone.")


if __name__ == "__main__":
    main()
