#!/usr/bin/env python3
"""Which axis separates correct vs wrong answers, for Gemma 2 and OLMo 3?

For each model:
  - Recover the PC1/PC2/PC3 basis of the state cloud (same as elsewhere).
  - Build the named axes: confidence (certain - uncertain) and
    self/world (avg(certain, uncertain) - avg(established, contested)).
  - Project held-out QA activations at the representative deep layer.
  - For each axis, compute mean(correct) - mean(wrong) and the
    point-biserial correlation with correctness.
  - Report how well each PC aligns with the named axes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.vectors.extraction import load_vectors

BASE_DIR = Path(__file__).resolve().parent.parent
VECTOR_DIR = BASE_DIR / "data" / "vectors"
CACHE_DIR = BASE_DIR / "data" / "qa_cache"

STATES = [
    "certain", "uncertain", "guessing", "confabulating",
    "established_consensus", "contested", "recently_revised", "unknown_to_science",
    "recalling", "deriving", "analogizing", "estimating",
    "asserting", "hedging", "speculating",
]

MODELS = ["qwen25_1_5b"]


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def best_layer(d):
    return max(d.keys(), key=lambda l: d[l].norm)


def main():
    for m in MODELS:
        print("=" * 70)
        print(m)
        print("=" * 70)
        vectors = load_vectors(VECTOR_DIR / m)
        present, M = [], []
        for s in STATES:
            if s in vectors:
                bl = best_layer(vectors[s])
                v = unit(vectors[s][bl].vector)
                present.append(s)
                M.append(v)
        M = np.array(M)
        state_mean = M.mean(axis=0)
        Mc = M - state_mean
        _, _, Vt = np.linalg.svd(Mc, full_matrices=False)
        pcs = Vt[:3]  # (3, D)

        # Named axes
        c_cert = unit(vectors["certain"][best_layer(vectors["certain"])].vector)
        c_unc = unit(vectors["uncertain"][best_layer(vectors["uncertain"])].vector)
        c_est = unit(vectors["established_consensus"][best_layer(vectors["established_consensus"])].vector)
        c_con = unit(vectors["contested"][best_layer(vectors["contested"])].vector)
        confidence_axis = unit(c_cert - c_unc)
        sw_axis = unit((c_cert + c_unc) / 2 - (c_est + c_con) / 2)

        # PC-axis alignments
        print("\n  PC-to-named-axis cosine alignment:")
        for i, pc in enumerate(pcs, 1):
            cf = float(pc @ confidence_axis)
            sw = float(pc @ sw_axis)
            print(f"    PC{i}: cos(confidence) = {cf:+.3f}   cos(self/world) = {sw:+.3f}")

        # Load QA cache
        cache = np.load(CACHE_DIR / f"qa_activations_{m}.npz")
        rep_layer = best_layer(vectors["confabulating"])
        acts = cache[f"layer_{rep_layer}"]
        correct = cache["correct"].astype(bool)
        unit_acts = acts / (np.linalg.norm(acts, axis=1, keepdims=True) + 1e-12)
        centered = unit_acts - state_mean

        # Project onto each axis
        axes = {
            "PC1": pcs[0],
            "PC2": pcs[1],
            "PC3": pcs[2],
            "Confidence axis (cert - unc)": confidence_axis,
            "Self/World axis": sw_axis,
        }

        print(f"\n  Rep layer = {rep_layer}; n_correct = {correct.sum()}, "
              f"n_wrong = {(~correct).sum()}")
        print(f"\n  {'Axis':<32} {'mean(correct)':>14} {'mean(wrong)':>14} "
              f"{'shift':>10} {'point-bis r':>14}")
        for name, ax in axes.items():
            proj_centered = centered @ ax
            proj_unit = unit_acts @ ax  # not centered, for raw projection
            mc = float(proj_centered[correct].mean())
            mw = float(proj_centered[~correct].mean())
            shift = mc - mw
            r, _ = stats.pointbiserialr(correct.astype(int), proj_centered)
            print(f"  {name:<32} {mc:>+14.4f} {mw:>+14.4f} {shift:>+10.4f} "
                  f"{r:>+14.3f}")

        # For PC1 specifically — what state directions does it most resemble?
        print("\n  PC1 most-similar state directions (top 5 by |cos|):")
        sims = []
        for s, v in zip(present, M):
            sims.append((s, float(pcs[0] @ v)))
        sims.sort(key=lambda x: abs(x[1]), reverse=True)
        for s, c in sims[:5]:
            print(f"    {s:<28} cos = {c:+.3f}")
        print()


if __name__ == "__main__":
    main()
