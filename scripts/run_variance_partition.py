#!/usr/bin/env python3
"""Variance partition: epistemic subspace vs subject subspace vs residual.

For each model, decompose the variance of QA activations at a representative
deep layer into:

  - V_E: variance captured by the 15-dim epistemic-state subspace
         (orthonormalized span of the 15 contrastive state directions)
  - V_S: variance captured by the subject-identity subspace
         (orthonormalized span of 6 MMLU-Pro subject mean-difference
         vectors, rank ≤ 5)
  - V_E∪S: variance captured by their joint span
  - V_E_only = V_E∪S - V_S    (variance unique to epistemic)
  - V_S_only = V_E∪S - V_E    (variance unique to subject)
  - V_shared = V_E + V_S - V_E∪S
  - V_resid  = V_total - V_E∪S

Also compute principal angles between E and S — Goodfire's parallel-axis
claim is that the two subspaces should be approximately orthogonal
(all principal angles near 90°).

CPU-only, operates on cached vectors + QA activations.

Usage:
    python scripts/run_variance_partition.py
"""

from __future__ import annotations

import functools
import json
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.vectors.extraction import load_vectors
from src.utils.data import load_arc_challenge, load_mmlu_pro_science, load_sciq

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
FIG_DIR = BASE_DIR / "paper" / "figures" / "variance_partition"

MODELS = ["qwen25_1_5b"]
MMLU_SUBJECTS = ["biology", "chemistry", "health", "math", "physics", "engineering"]

STATES = [
    "certain", "uncertain", "guessing", "confabulating",
    "established_consensus", "contested", "recently_revised", "unknown_to_science",
    "recalling", "deriving", "analogizing", "estimating",
    "asserting", "hedging", "speculating",
]


def best_layer(d):
    return max(d.keys(), key=lambda l: d[l].norm)


def load_questions_aligned():
    per_source = 2000 // 3
    mmlu = load_mmlu_pro_science(max_per_subject=per_source // 7 + 1)[:per_source]
    sciq = load_sciq(max_questions=per_source)[:per_source]
    arc = load_arc_challenge(max_questions=per_source)[:per_source]
    return mmlu + sciq + arc


def orthonormal_basis(M, tol=1e-8):
    """Return an orthonormal basis spanning the rows of M (rank-truncated)."""
    if M.shape[0] == 0:
        return np.zeros((0, M.shape[1]))
    # SVD: M = U S Vt; Vt rows span row space; keep singular values > tol
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    rank = int((s > tol * s.max()).sum())
    return Vt[:rank]  # (rank, D) orthonormal rows


def variance_in_subspace(X, B):
    """Mean ||B B^T x||^2 over rows of X. B has orthonormal rows (k, D)."""
    if B.shape[0] == 0:
        return 0.0
    Y = X @ B.T  # (N, k)
    return float((Y ** 2).sum(axis=1).mean())


def union_basis(B1, B2, tol=1e-8):
    """Orthonormal basis spanning B1 ∪ B2 (rows of stacked matrices)."""
    stacked = np.vstack([B1, B2]) if B1.shape[0] and B2.shape[0] else \
              (B1 if B1.shape[0] else B2)
    return orthonormal_basis(stacked, tol=tol)


def principal_angles(B1, B2):
    """Return principal angles between row spans of B1 and B2 (in degrees).

    B1, B2 have orthonormal rows (k1, D), (k2, D).
    """
    if B1.shape[0] == 0 or B2.shape[0] == 0:
        return []
    M = B1 @ B2.T  # (k1, k2)
    s = np.linalg.svd(M, compute_uv=False)
    s = np.clip(s, -1.0, 1.0)
    angles = np.degrees(np.arccos(s))
    return angles.tolist()


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Loading questions for subject labels...")
    qs = load_questions_aligned()
    subjects = np.array([q.subject for q in qs])

    all_results = {}

    for m in MODELS:
        logger.info(f"\n{'='*60}\n{m}\n{'='*60}")
        vdir = VECTOR_DIR / m
        if not vdir.exists():
            continue
        vectors = load_vectors(vdir)

        cache_path = CACHE_DIR / f"qa_activations_{m}.npz"
        if not cache_path.exists():
            continue
        cache = np.load(cache_path, allow_pickle=True)
        rep_layer = best_layer(vectors["confabulating"])
        acts = cache[f"layer_{rep_layer}"]  # (N, D)
        n_qa = min(len(acts), len(subjects))
        acts = acts[:n_qa]
        subj = subjects[:n_qa]

        # Build epistemic subspace: span of 15 state directions (unit norm)
        E_rows = []
        for s in STATES:
            if s in vectors:
                bl = best_layer(vectors[s])
                v = vectors[s][bl].vector
                E_rows.append(v / (np.linalg.norm(v) + 1e-12))
        E_raw = np.array(E_rows)
        B_E = orthonormal_basis(E_raw)
        logger.info(f"  Epistemic subspace dim = {B_E.shape[0]} (raw rows {E_raw.shape[0]})")

        # Build subject subspace: 6 subject mean-difference vectors
        # (subject mean - grand mean), then orthonormalize. Rank ≤ 5.
        mmlu_mask = np.isin(subj, MMLU_SUBJECTS)
        mmlu_acts = acts[mmlu_mask]
        grand_mean = mmlu_acts.mean(axis=0)
        S_rows = []
        for sub in MMLU_SUBJECTS:
            mask = subj == sub
            if mask.sum() < 5:
                continue
            sub_mean = acts[mask].mean(axis=0)
            S_rows.append(sub_mean - grand_mean)
        S_raw = np.array(S_rows)
        B_S = orthonormal_basis(S_raw)
        logger.info(f"  Subject subspace dim = {B_S.shape[0]} (raw rows {S_raw.shape[0]})")

        # Center QA activations (use MMLU subset for fair comparison)
        X = mmlu_acts - grand_mean  # (N, D)

        V_total = float((X ** 2).sum(axis=1).mean())
        V_E = variance_in_subspace(X, B_E)
        V_S = variance_in_subspace(X, B_S)
        B_union = union_basis(B_E, B_S)
        V_union = variance_in_subspace(X, B_union)

        V_E_only = V_union - V_S
        V_S_only = V_union - V_E
        V_shared = V_E + V_S - V_union
        V_resid = V_total - V_union

        # Principal angles
        angles = principal_angles(B_E, B_S)

        logger.info(f"  V_total       = {V_total:.4g}")
        logger.info(f"  V_E           = {V_E:.4g}  ({100*V_E/V_total:.1f}%)")
        logger.info(f"  V_S           = {V_S:.4g}  ({100*V_S/V_total:.1f}%)")
        logger.info(f"  V_E∪S         = {V_union:.4g}  ({100*V_union/V_total:.1f}%)")
        logger.info(f"  V_E_only      = {V_E_only:.4g}  ({100*V_E_only/V_total:.1f}%)")
        logger.info(f"  V_S_only      = {V_S_only:.4g}  ({100*V_S_only/V_total:.1f}%)")
        logger.info(f"  V_shared      = {V_shared:.4g}  ({100*V_shared/V_total:.1f}%)")
        logger.info(f"  V_residual    = {V_resid:.4g}  ({100*V_resid/V_total:.1f}%)")
        logger.info(f"  Principal angles (deg): "
                    f"{['%.1f' % a for a in angles]}")
        logger.info(f"  min angle = {min(angles):.1f}° ; max angle = {max(angles):.1f}° ; "
                    f"mean = {np.mean(angles):.1f}°")

        all_results[m] = {
            "rep_layer": int(rep_layer),
            "dim_E": int(B_E.shape[0]),
            "dim_S": int(B_S.shape[0]),
            "V_total": V_total,
            "V_E": V_E,
            "V_S": V_S,
            "V_union": V_union,
            "V_E_only": V_E_only,
            "V_S_only": V_S_only,
            "V_shared": V_shared,
            "V_residual": V_resid,
            "principal_angles_deg": angles,
            "frac": {
                "E": V_E / V_total,
                "S": V_S / V_total,
                "union": V_union / V_total,
                "E_only": V_E_only / V_total,
                "S_only": V_S_only / V_total,
                "shared": V_shared / V_total,
                "residual": V_resid / V_total,
            },
        }

    # Save
    out_path = FIG_DIR / "variance_partition_report.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nSaved to {out_path}")

    # Summary table
    print("\n" + "=" * 88)
    print("VARIANCE PARTITION (% of total MMLU-Pro QA activation variance)")
    print("=" * 88)
    print(f"{'Model':<10} {'dim_E':>6} {'dim_S':>6} {'%E_only':>9} {'%shared':>9} "
          f"{'%S_only':>9} {'%residual':>10} {'min∠(°)':>9} {'mean∠(°)':>10}")
    print("-" * 88)
    for m in MODELS:
        if m not in all_results: continue
        r = all_results[m]
        f = r["frac"]
        ang = r["principal_angles_deg"]
        print(f"{m:<10} {r['dim_E']:>6} {r['dim_S']:>6} "
              f"{100*f['E_only']:>8.1f}% {100*f['shared']:>8.1f}% "
              f"{100*f['S_only']:>8.1f}% {100*f['residual']:>9.1f}% "
              f"{min(ang):>8.1f}° {np.mean(ang):>9.1f}°")

    print("\nNote: principal angles near 90° indicate orthogonal subspaces.")
    print("Done.")


if __name__ == "__main__":
    main()
