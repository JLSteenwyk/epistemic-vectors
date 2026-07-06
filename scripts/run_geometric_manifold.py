#!/usr/bin/env python3
"""Geometric manifold analysis of the 15 epistemic state vectors.

Three analyses inspired by Goodfire's "geometric calculator" framing:

  1. Intrinsic dimensionality: PCA on the 15 unit-direction vectors per model.
     What fraction of structure lives in the top 2-3 components?

  2. Compositional algebra: test whether epistemic states obey vector
     arithmetic. For analogy pairs (A:B :: C:D), compare cos(A-B, C-D)
     against a permutation null.

  3. 3D embedding: project the 15 states onto PC1-PC2-PC3 for visualization.

CPU-only. Operates on cached vectors in data/vectors/{model}/.

Usage:
    python scripts/run_geometric_manifold.py
"""

from __future__ import annotations

import functools
import json
import logging
import sys
from itertools import permutations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.vectors.extraction import load_vectors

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
FIG_DIR = BASE_DIR / "paper" / "figures" / "geometric_manifold"

MODELS = ["qwen25_1_5b"]

STATES = [
    "certain", "uncertain", "guessing", "confabulating",
    "established_consensus", "contested", "recently_revised", "unknown_to_science",
    "recalling", "deriving", "analogizing", "estimating",
    "asserting", "hedging", "speculating",
]

ANALOGIES = [
    ("certain", "uncertain", "asserting", "hedging"),
    ("certain", "uncertain", "established_consensus", "contested"),
    ("certain", "uncertain", "recalling", "estimating"),
    ("asserting", "hedging", "established_consensus", "contested"),
    ("asserting", "speculating", "established_consensus", "unknown_to_science"),
    ("recalling", "estimating", "established_consensus", "unknown_to_science"),
    ("certain", "confabulating", "asserting", "speculating"),
    ("guessing", "certain", "estimating", "recalling"),
]


def stack_state_vectors(vectors):
    """Pick best layer (max norm) per state and stack unit-direction vectors.

    Returns (state_names_present, matrix (S x D)).
    """
    rows = []
    present = []
    for s in STATES:
        if s not in vectors:
            continue
        layer_dict = vectors[s]
        best_l = max(layer_dict.keys(), key=lambda l: layer_dict[l].norm)
        v = layer_dict[best_l].vector
        v = v / (np.linalg.norm(v) + 1e-12)
        rows.append(v)
        present.append(s)
    return present, np.array(rows)


def pca_variance(M):
    """Return cumulative variance ratio of top components.

    M: (S, D) row-centered before SVD.
    """
    Mc = M - M.mean(axis=0, keepdims=True)
    # SVD: Mc = U S V^T; variance per PC = s^2 / (S-1)
    _, s, _ = np.linalg.svd(Mc, full_matrices=False)
    var = (s ** 2) / max(1, Mc.shape[0] - 1)
    ratio = var / var.sum()
    return ratio.tolist()


def pca_coords(M, k=3):
    """Return (S, k) coordinates of states in top-k PCA basis."""
    Mc = M - M.mean(axis=0, keepdims=True)
    U, s, Vt = np.linalg.svd(Mc, full_matrices=False)
    coords = Mc @ Vt[:k].T
    return coords, Vt[:k]


def cos_sim(a, b):
    return float(
        np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    )


def analogy_test(state_to_vec, A, B, C, D, n_perm=2000, rng=None):
    """Test whether (A-B) ~ (C-D) above a permutation null.

    Null: hold (A,B) fixed; randomize the pairing of (C,D) by drawing
    two other distinct states from the cloud. We compute cos(A-B, X-Y)
    for n_perm random (X,Y) pairs and return the right-tailed p-value.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    if any(s not in state_to_vec for s in (A, B, C, D)):
        return None
    ab = state_to_vec[A] - state_to_vec[B]
    cd = state_to_vec[C] - state_to_vec[D]
    obs = cos_sim(ab, cd)

    names = list(state_to_vec.keys())
    null = []
    for _ in range(n_perm):
        x, y = rng.choice(names, size=2, replace=False)
        if x == A and y == B:
            continue
        xy = state_to_vec[x] - state_to_vec[y]
        null.append(cos_sim(ab, xy))
    null = np.array(null)
    p = float((null >= obs).mean())
    return {
        "A": A, "B": B, "C": C, "D": D,
        "cos": obs,
        "null_mean": float(null.mean()),
        "null_std": float(null.std()),
        "p": p,
    }


def held_out_reconstruction(state_to_vec, target, basis_states):
    """Predict the unit-direction of `target` from a linear combination
    of `basis_states` (least-squares fit, target excluded from basis).

    Returns cosine between predicted and true direction.
    """
    basis = [s for s in basis_states if s != target and s in state_to_vec]
    if len(basis) < 2 or target not in state_to_vec:
        return None
    B = np.array([state_to_vec[s] for s in basis])  # (k, D)
    t = state_to_vec[target]
    coef, *_ = np.linalg.lstsq(B.T, t, rcond=None)
    pred = coef @ B
    return cos_sim(pred, t)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    all_results = {}

    for model_short in MODELS:
        logger.info(f"\n{'='*50}\n{model_short}\n{'='*50}")
        vdir = VECTOR_DIR / model_short
        if not vdir.exists():
            continue
        vectors = load_vectors(vdir)
        present, M = stack_state_vectors(vectors)
        if M.shape[0] < 5:
            logger.warning(f"  Only {M.shape[0]} states present; skipping.")
            continue

        # 1) PCA variance explained
        var_ratio = pca_variance(M)
        cum = np.cumsum(var_ratio).tolist()
        logger.info(
            f"  PCA cumulative variance: PC1={cum[0]:.2f} "
            f"PC1-2={cum[1]:.2f} PC1-3={cum[2]:.2f} PC1-5={cum[min(4, len(cum)-1)]:.2f}"
        )

        # 2) 3D coordinates
        coords3, basis = pca_coords(M, k=3)

        # 3) Compositional algebra
        state_to_vec = {s: M[i] for i, s in enumerate(present)}
        analogy_results = []
        for A, B, C, D in ANALOGIES:
            r = analogy_test(state_to_vec, A, B, C, D, n_perm=2000, rng=rng)
            if r is not None:
                analogy_results.append(r)
                logger.info(
                    f"  {A}-{B} :: {C}-{D}  "
                    f"cos={r['cos']:+.3f} "
                    f"null={r['null_mean']:+.3f}+/-{r['null_std']:.3f} "
                    f"p={r['p']:.4f}"
                )

        # 4) Held-out reconstruction: predict each state from a low-rank
        # combination of the other 14
        reconstruction = {}
        for s in present:
            cos = held_out_reconstruction(state_to_vec, s, present)
            if cos is not None:
                reconstruction[s] = cos
        mean_recon = float(np.mean(list(reconstruction.values()))) if reconstruction else None
        logger.info(f"  Mean held-out reconstruction cosine: {mean_recon:.3f}")

        all_results[model_short] = {
            "states_present": present,
            "variance_ratio": var_ratio,
            "cumulative_variance": cum,
            "coords_3d": coords3.tolist(),
            "analogies": analogy_results,
            "reconstruction_cos": reconstruction,
            "mean_reconstruction_cos": mean_recon,
        }

    # Save
    report_path = FIG_DIR / "geometric_manifold_report.json"
    with open(report_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nSaved to {report_path}")

    # Summary table
    print("\n" + "=" * 78)
    print("GEOMETRIC MANIFOLD SUMMARY")
    print("=" * 78)
    print(f"{'Model':<10} {'%var PC1':>10} {'%var PC1-2':>12} {'%var PC1-3':>12} "
          f"{'mean analogy cos':>18} {'mean recon cos':>16}")
    print("-" * 78)
    for m in MODELS:
        if m not in all_results:
            continue
        r = all_results[m]
        cum = r["cumulative_variance"]
        ans = [a["cos"] for a in r["analogies"]]
        mean_ana = float(np.mean(ans)) if ans else float("nan")
        print(
            f"{m:<10} "
            f"{cum[0]*100:>9.1f}% "
            f"{cum[1]*100:>11.1f}% "
            f"{cum[2]*100:>11.1f}% "
            f"{mean_ana:>+18.3f} "
            f"{r['mean_reconstruction_cos']:>+16.3f}"
        )

    # Cross-model analogy summary
    print("\n" + "=" * 90)
    print("PER-ANALOGY COSINE (above null with p<0.05 marked *)")
    print("=" * 90)
    print(f"{'A':<10} {'B':<10} {'C':<22} {'D':<22} " + " ".join(f"{m:>9}" for m in MODELS))
    for analogy_idx, (A, B, C, D) in enumerate(ANALOGIES):
        row = []
        for m in MODELS:
            if m not in all_results:
                row.append("    -    ")
                continue
            ans = all_results[m]["analogies"]
            if analogy_idx >= len(ans):
                row.append("    -    ")
                continue
            r = ans[analogy_idx]
            mark = "*" if r["p"] < 0.05 else " "
            row.append(f"{r['cos']:+.3f}{mark}  ")
        print(f"{A:<10} {B:<10} {C:<22} {D:<22} " + " ".join(row))

    print("\nDone.")


if __name__ == "__main__":
    main()
