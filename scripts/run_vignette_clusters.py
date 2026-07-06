#!/usr/bin/env python3
"""Goodfire-style 3D cluster plots: do per-vignette activations cluster by state?

For each model:
  1. Load all 1,500 state-present vignette activations (100 per state x 15 states)
     at a deep layer (default: 70% of network depth).
  2. PCA → 3D.
  3. Also compute t-SNE → 3D using `sklearn.manifold.TSNE` with init from PCA.

Saves coordinates per model to paper/figures/vignette_clusters/.

CPU-only.

Usage:
    python scripts/run_vignette_clusters.py
"""

from __future__ import annotations

import functools
import json
import logging
import sys
from pathlib import Path

import h5py
import numpy as np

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
VECTOR_DIR = BASE_DIR / "data" / "vectors"
FIG_DIR = BASE_DIR / "paper" / "figures" / "vignette_clusters"

MODELS = ["qwen25_1_5b"]
MODEL_NUM_LAYERS = {
    "gemma2": 42, "llama31": 32, "olmo3": 32, "qwen25": 28, "qwen25_1_5b": 28, "mistral": 32,
}

STATES = [
    "certain", "uncertain", "guessing", "confabulating",
    "established_consensus", "contested", "recently_revised", "unknown_to_science",
    "recalling", "deriving", "analogizing", "estimating",
    "asserting", "hedging", "speculating",
]


def deep_layer(model_short):
    """Pick a representative deep layer (70% of network depth)."""
    n = MODEL_NUM_LAYERS[model_short]
    return int(round(0.70 * n))


def load_present_vignettes(model_short, layer):
    """Load all 1500 present-state vignette activations at given layer.

    Returns (X (1500, D), state_labels (1500,))
    """
    rows = []
    labels = []
    for s in STATES:
        h5 = VECTOR_DIR / f"{model_short}_{s}_present.h5"
        if not h5.exists():
            continue
        with h5py.File(h5, "r") as f:
            key = f"layer_{layer}"
            if key not in f:
                continue
            acts = np.array(f[key]["activations"])
        rows.append(acts)
        labels.extend([s] * acts.shape[0])
    if not rows:
        return None, None
    return np.vstack(rows), np.array(labels)


def pca_3d(X):
    """Centered PCA to 3D."""
    Xc = X - X.mean(axis=0, keepdims=True)
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    coords = Xc @ Vt[:3].T
    var = (s ** 2) / max(1, X.shape[0] - 1)
    return coords, (var / var.sum())[:3]


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    all_out = {}

    for m in MODELS:
        layer = deep_layer(m)
        logger.info(f"\n{'='*60}\n{m}: layer {layer} (of {MODEL_NUM_LAYERS[m]})\n{'='*60}")
        X, labels = load_present_vignettes(m, layer)
        if X is None:
            logger.warning(f"  no data for {m}")
            continue
        logger.info(f"  shape {X.shape} ({len(set(labels.tolist()))} states)")

        coords_pca, var_ratio = pca_3d(X)
        logger.info(f"  PCA var ratio: PC1-3 = {[f'{v:.3f}' for v in var_ratio]}")

        # t-SNE — initialize from PCA for stability
        try:
            from sklearn.manifold import TSNE
            tsne = TSNE(
                n_components=3, init=coords_pca,
                perplexity=30, learning_rate="auto",
                random_state=42, max_iter=1500, verbose=0,
            )
            coords_tsne = tsne.fit_transform(X)
        except Exception as e:
            logger.warning(f"  t-SNE failed: {e}")
            coords_tsne = None

        # Save
        out_path = FIG_DIR / f"vignette_clusters_{m}.npz"
        np.savez_compressed(
            out_path,
            coords_pca=coords_pca,
            coords_tsne=coords_tsne if coords_tsne is not None else np.zeros((0,)),
            labels=labels,
            var_ratio=var_ratio,
            layer=layer,
        )
        # Cluster quality metrics
        from sklearn.metrics import silhouette_score
        # state -> integer label
        state_to_int = {s: i for i, s in enumerate(sorted(set(labels.tolist())))}
        y = np.array([state_to_int[s] for s in labels])
        try:
            sil_full = float(silhouette_score(X, y, metric="cosine", sample_size=1000,
                                              random_state=42))
        except Exception:
            sil_full = float("nan")
        try:
            sil_pca3 = float(silhouette_score(coords_pca, y))
        except Exception:
            sil_pca3 = float("nan")
        try:
            sil_tsne = float(silhouette_score(coords_tsne, y)) if coords_tsne is not None else float("nan")
        except Exception:
            sil_tsne = float("nan")
        logger.info(f"  silhouette (cosine, full-D) = {sil_full:.3f}; "
                    f"PCA-3 (Euclidean) = {sil_pca3:.3f}; t-SNE = {sil_tsne:.3f}")

        all_out[m] = {
            "layer": int(layer),
            "n": int(X.shape[0]),
            "var_ratio_pc1_3": [float(v) for v in var_ratio],
            "states_present": sorted(set(labels.tolist())),
            "silhouette_full_cosine": sil_full,
            "silhouette_pca3": sil_pca3,
            "silhouette_tsne3": sil_tsne,
        }
        logger.info(f"  saved {out_path}")

    with open(FIG_DIR / "vignette_clusters_summary.json", "w") as f:
        json.dump(all_out, f, indent=2)
    logger.info("\nDone.")


if __name__ == "__main__":
    main()
