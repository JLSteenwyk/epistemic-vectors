#!/usr/bin/env python3
"""Which epistemic states are collapsible vs genuinely distinct?

For each model:
  1. Hierarchical clustering of the 15 state-mean activations (cosine distance,
     average linkage). Report which pairs/triples merge at low distance.
  2. k-NN confusion matrix using the 1,500 vignette activations (k=5,
     leave-one-out). Per-state purity = (TP / TP+FN).
  3. Aggregate confusion across all 5 models to identify pairs that the
     models *consistently* confuse vs ones they reliably separate.

CPU-only. Reads paper/figures/vignette_clusters/*.npz.

Usage:
    python scripts/run_state_collapsibility.py
"""

from __future__ import annotations

import functools
import json
import logging
import sys
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import LeaveOneOut

sys.path.insert(0, str(Path(__file__).parent.parent))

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
CLUSTER_DIR = BASE_DIR / "paper" / "figures" / "vignette_clusters"
OUT_DIR = BASE_DIR / "paper" / "figures" / "state_collapsibility"

MODELS = ["qwen25_1_5b"]

STATES_ORDER = [
    "certain", "uncertain", "guessing", "confabulating",
    "established_consensus", "contested", "recently_revised", "unknown_to_science",
    "recalling", "deriving", "analogizing", "estimating",
    "asserting", "hedging", "speculating",
]


def load_vignette_data(model_short):
    """Load 1500 vignette activations + labels from the cluster cache.

    Returns coords_full (1500, D), labels (1500,), state_means dict.
    The cluster cache only stored coords_pca and coords_tsne, NOT full-D
    activations. So we have to re-load from h5.
    """
    import h5py
    VECTOR_DIR = BASE_DIR / "data" / "vectors"
    # Need the layer used by cluster script — read it from summary
    with open(CLUSTER_DIR / "vignette_clusters_summary.json") as f:
        summary = json.load(f)
    layer = summary[model_short]["layer"]

    rows, labels = [], []
    for s in STATES_ORDER:
        path = VECTOR_DIR / f"{model_short}_{s}_present.h5"
        if not path.exists():
            continue
        with h5py.File(path, "r") as f:
            key = f"layer_{layer}"
            acts = np.array(f[key]["activations"])
        rows.append(acts)
        labels.extend([s] * acts.shape[0])
    X = np.vstack(rows)
    labels = np.array(labels)

    state_means = {s: X[labels == s].mean(axis=0) for s in np.unique(labels)}
    return X, labels, state_means, layer


def cosine_distance_matrix(state_means, states):
    M = np.array([state_means[s] / (np.linalg.norm(state_means[s]) + 1e-12)
                  for s in states])
    sim = M @ M.T
    np.fill_diagonal(sim, 1.0)
    return 1.0 - sim


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_dist = []
    all_confusion = []
    all_results = {}

    for m in MODELS:
        logger.info(f"\n{'='*60}\n{m}\n{'='*60}")
        X, labels, state_means, layer = load_vignette_data(m)

        states_present = [s for s in STATES_ORDER if s in state_means]
        D = cosine_distance_matrix(state_means, states_present)

        # Hierarchical clustering with average linkage
        Z = linkage(squareform(D, checks=False), method="average")

        # Find pairs that merge below threshold 0.30 cosine distance
        close_pairs = []
        for i in range(len(states_present)):
            for j in range(i + 1, len(states_present)):
                if D[i, j] < 0.30:
                    close_pairs.append((states_present[i], states_present[j],
                                        float(D[i, j])))
        close_pairs.sort(key=lambda x: x[2])
        logger.info(f"  Pairs with cosine distance < 0.30:")
        for a, b, d in close_pairs[:10]:
            logger.info(f"    {a:<22} ↔ {b:<22}  d = {d:.3f}")

        # k-NN classifier with 5-fold CV on the 1,500 vignettes
        from sklearn.model_selection import StratifiedKFold
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        y = np.array([states_present.index(l) for l in labels])
        n_classes = len(states_present)
        confusion = np.zeros((n_classes, n_classes), dtype=float)
        # Normalize for cosine similarity classification
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
        for tr, te in skf.split(Xn, y):
            clf = KNeighborsClassifier(n_neighbors=5, metric="cosine")
            clf.fit(Xn[tr], y[tr])
            pred = clf.predict(Xn[te])
            for t, p in zip(y[te], pred):
                confusion[t, p] += 1

        # Row-normalize confusion (row-sums = per-state recall=1)
        row_sums = confusion.sum(axis=1, keepdims=True)
        confusion_norm = confusion / (row_sums + 1e-12)
        per_state_acc = np.diag(confusion_norm)

        logger.info(f"  k-NN per-state accuracy (purity), sorted:")
        order = np.argsort(per_state_acc)
        for idx in order[:5]:
            logger.info(f"    LOW : {states_present[idx]:<22}  acc = {per_state_acc[idx]:.3f}")
        for idx in order[::-1][:5]:
            logger.info(f"    HIGH: {states_present[idx]:<22}  acc = {per_state_acc[idx]:.3f}")

        all_dist.append(D)
        all_confusion.append(confusion_norm)
        all_results[m] = {
            "layer": int(layer),
            "states_present": states_present,
            "cosine_distance_matrix": D.tolist(),
            "linkage_average": Z.tolist(),
            "close_pairs": close_pairs,
            "confusion_norm": confusion_norm.tolist(),
            "per_state_purity": {s: float(per_state_acc[i])
                                  for i, s in enumerate(states_present)},
        }

    # Average across models
    mean_D = np.mean(all_dist, axis=0)
    mean_conf = np.mean(all_confusion, axis=0)
    states = MODELS and STATES_ORDER  # full ordered list

    # For aggregate analysis we need state names from the first model
    states_present = all_results[MODELS[0]]["states_present"]

    # Find pairs CONSISTENTLY confused (off-diagonal > 0.05 across models)
    consistent_confused = []
    for i in range(len(states_present)):
        for j in range(len(states_present)):
            if i == j: continue
            offdiag = mean_conf[i, j]
            if offdiag > 0.05:
                consistent_confused.append(
                    (states_present[i], states_present[j], float(offdiag))
                )
    consistent_confused.sort(key=lambda x: -x[2])

    logger.info("\n\nCROSS-MODEL CONFUSION (mean off-diagonal > 0.05):")
    for a, b, x in consistent_confused[:20]:
        logger.info(f"  {a:<22} → {b:<22}  P(predict={b} | true={a}) = {x:.3f}")

    # Find pairs with low mean cosine distance across models (likely collapsible)
    mean_close = []
    for i in range(len(states_present)):
        for j in range(i + 1, len(states_present)):
            mean_close.append((states_present[i], states_present[j],
                              float(mean_D[i, j])))
    mean_close.sort(key=lambda x: x[2])

    logger.info("\n\nCROSS-MODEL CLOSEST PAIRS (mean cosine distance):")
    for a, b, d in mean_close[:15]:
        logger.info(f"  {a:<22} ↔ {b:<22}  mean d = {d:.3f}")

    # Save
    out = {
        "models": all_results,
        "cross_model": {
            "mean_distance_matrix": mean_D.tolist(),
            "mean_confusion": mean_conf.tolist(),
            "states_order": states_present,
            "consistently_confused_pairs": consistent_confused,
            "closest_pairs": mean_close,
        },
    }
    out_path = OUT_DIR / "state_collapsibility_report.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    logger.info(f"\nSaved to {out_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
