#!/usr/bin/env python3
"""Geometry of the residual subspace.

After partitioning QA activations into epistemic + subject subspaces, 47-70%
of the variance remains unexplained. This script asks: what is in the
residual subspace, and does it correlate with anything systematic?

For each model:
  1. Compute residuals X_resid = X - P_union @ X, where P_union projects
     onto the joint span of the epistemic and subject subspaces.
  2. PCA on the residuals; report variance captured by top-k components.
  3. For each of the top-3 residual PCs, compute its correlation with:
       - logprob confidence
       - correctness
       - question character length
       - question word count
       - answer letter index (0=A, 1=B, ...)
  4. Report whether anything in the residual subspace lines up with any
     surface or output feature.

CPU-only.

Usage:
    python scripts/run_residual_subspace.py
"""

from __future__ import annotations

import functools
import json
import logging
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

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
FIG_DIR = BASE_DIR / "paper" / "figures" / "residual_subspace"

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
    if M.shape[0] == 0:
        return np.zeros((0, M.shape[1]))
    _, s, Vt = np.linalg.svd(M, full_matrices=False)
    rank = int((s > tol * s.max()).sum())
    return Vt[:rank]


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    qs = load_questions_aligned()
    subjects = np.array([q.subject for q in qs])
    char_lens = np.array([len(q.question) for q in qs])
    word_counts = np.array([
        len(re.findall(r"\b[a-zA-Z]+\b", q.question)) for q in qs
    ])
    # Answer letter index: 0=A ... 9=J  (position of correct answer in choices)
    def _ans_idx(q):
        if not q.choices:
            return 0
        try:
            return q.choices.index(q.correct_answer)
        except ValueError:
            return 0
    answer_idx = np.array([_ans_idx(q) for q in qs])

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
        acts = cache[f"layer_{rep_layer}"]
        correct = cache["correct"].astype(bool)
        logprob_conf = cache["logprob_conf"]

        n_qa = min(len(acts), len(subjects))
        acts = acts[:n_qa]
        subj = subjects[:n_qa]
        correct = correct[:n_qa]
        logprob_conf = logprob_conf[:n_qa]
        char_lens_m = char_lens[:n_qa]
        word_counts_m = word_counts[:n_qa]
        answer_idx_m = answer_idx[:n_qa]

        # Restrict to MMLU subset for consistency with the variance-partition
        mmlu_mask = np.isin(subj, MMLU_SUBJECTS)
        X_full = acts[mmlu_mask]
        grand_mean = X_full.mean(axis=0)
        X = X_full - grand_mean
        N = X.shape[0]

        # Build E and S, then their union
        E_rows = []
        for s in STATES:
            if s in vectors:
                bl = best_layer(vectors[s])
                v = vectors[s][bl].vector
                E_rows.append(v / (np.linalg.norm(v) + 1e-12))
        B_E = orthonormal_basis(np.array(E_rows))
        S_rows = []
        for sub in MMLU_SUBJECTS:
            mask = subj == sub
            if mask.sum() < 5:
                continue
            sub_mean = acts[mask].mean(axis=0)
            S_rows.append(sub_mean - grand_mean)
        B_S = orthonormal_basis(np.array(S_rows))
        B_union = orthonormal_basis(np.vstack([B_E, B_S]))

        # Residuals
        X_proj = X @ B_union.T @ B_union  # in original space
        X_resid = X - X_proj

        V_total = float((X ** 2).sum(axis=1).mean())
        V_resid = float((X_resid ** 2).sum(axis=1).mean())
        logger.info(f"  Residual variance fraction: {V_resid / V_total:.3f}")

        # PCA on residual
        _, s_vals, Vt = np.linalg.svd(X_resid, full_matrices=False)
        var = (s_vals ** 2) / max(1, N - 1)
        var_ratio = var / var.sum()
        logger.info(f"  Top residual PCs (% of residual variance):")
        for k in range(min(5, len(var_ratio))):
            logger.info(f"    rPC{k+1}: {100 * var_ratio[k]:.1f}%")

        # Project each QA activation onto the top-5 residual PCs
        K = min(5, Vt.shape[0])
        coords = X_resid @ Vt[:K].T  # (N, K)

        # Restrict aligned features to the MMLU subset
        c_m = correct[mmlu_mask]
        lp_m = logprob_conf[mmlu_mask]
        cl_m = char_lens_m[mmlu_mask]
        wc_m = word_counts_m[mmlu_mask]
        ai_m = answer_idx_m[mmlu_mask]

        feat_corrs = {}
        logger.info(f"  Correlations of top residual PCs with features:")
        for k in range(K):
            x = coords[:, k]
            r_corr, _ = stats.pointbiserialr(c_m.astype(int), x)
            r_lp = stats.pearsonr(lp_m, x).statistic
            r_cl = stats.pearsonr(cl_m, x).statistic
            r_wc = stats.pearsonr(wc_m, x).statistic
            r_ai = stats.spearmanr(ai_m, x).statistic
            feat_corrs[f"rPC{k+1}"] = {
                "correct": float(r_corr),
                "logprob": float(r_lp),
                "char_len": float(r_cl),
                "word_count": float(r_wc),
                "answer_idx": float(r_ai),
            }
            logger.info(
                f"    rPC{k+1}: correct r={r_corr:+.3f}  "
                f"logp r={r_lp:+.3f}  char r={r_cl:+.3f}  "
                f"word r={r_wc:+.3f}  ans r={r_ai:+.3f}"
            )

        all_results[m] = {
            "rep_layer": int(rep_layer),
            "n": int(N),
            "V_resid_frac": V_resid / V_total,
            "top_pc_variance": var_ratio[:10].tolist(),
            "feature_correlations": feat_corrs,
        }

    out_path = FIG_DIR / "residual_subspace_report.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nSaved to {out_path}")

    print("\n" + "=" * 88)
    print("RESIDUAL SUBSPACE: TOP PCs vs FEATURES (max |r| across rPC1-rPC5)")
    print("=" * 88)
    print(f"{'Model':<10} {'max |r| correct':>17} {'max |r| logprob':>17} "
          f"{'max |r| char_len':>18} {'max |r| word':>14} {'max |r| ans':>13}")
    for m in MODELS:
        if m not in all_results: continue
        fc = all_results[m]["feature_correlations"]
        def max_abs(key):
            return max(abs(v[key]) for v in fc.values())
        print(f"{m:<10} {max_abs('correct'):>17.3f} {max_abs('logprob'):>17.3f} "
              f"{max_abs('char_len'):>18.3f} {max_abs('word_count'):>14.3f} "
              f"{max_abs('answer_idx'):>13.3f}")
    print("\nDone.")


if __name__ == "__main__":
    main()
