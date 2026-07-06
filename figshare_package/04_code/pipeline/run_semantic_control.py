#!/usr/bin/env python3
"""Semantic content control: is the confabulating vector just detecting
'fake-science-sounding' surface features?

Two tests:
  1. Partial correlation controlling for surface features of QA questions
     (length, word rarity, average token logprob as perplexity proxy).
     If vector still predicts correctness after partialing these out,
     it captures more than surface features.
  2. Layer-0 vs best-layer projection. If the signal emerges only after
     middle-layer computation (not at embedding layer), it is not purely
     lexical.

Uses cached QA activations.

Usage:
    python scripts/run_semantic_control.py
"""

from __future__ import annotations

import functools
import json
import logging
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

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
FIG_DIR = BASE_DIR / "paper" / "figures" / "semantic_control"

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


def compute_surface_features(questions, max_q=None):
    """Compute surface features for each QA question.

    Returns (N, 4) array: [char_length, word_count, avg_word_length, rare_word_frac]
    """
    # Build word frequency counter from all questions
    all_words = []
    for q in questions[:max_q]:
        text = q.question if hasattr(q, "question") else str(q)
        words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
        all_words.extend(words)
    word_counts = Counter(all_words)

    features = []
    for q in questions[:max_q]:
        text = q.question if hasattr(q, "question") else str(q)
        words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
        if not words:
            features.append([0, 0, 0, 0])
            continue
        char_len = len(text)
        word_count = len(words)
        avg_word_len = np.mean([len(w) for w in words])
        # Rare word fraction: words appearing only once in corpus
        rare_frac = sum(1 for w in words if word_counts[w] == 1) / len(words)
        features.append([char_len, word_count, avg_word_len, rare_frac])

    return np.array(features)


def load_science_questions(max_questions=2000):
    from src.utils.data import load_arc_challenge, load_mmlu_pro_science, load_sciq
    questions = []
    per_source = max_questions // 3
    try:
        questions.extend(load_mmlu_pro_science(max_per_subject=per_source // 7 + 1)[:per_source])
    except Exception:
        pass
    try:
        questions.extend(load_sciq(max_questions=per_source)[:per_source])
    except Exception:
        pass
    try:
        questions.extend(load_arc_challenge(max_questions=per_source)[:per_source])
    except Exception:
        pass
    return questions


def partial_correlation_multi(y, x, Z):
    """Partial correlation r(x, y | Z) where Z is a matrix of covariates.

    Returns (r, p).
    """
    Z_full = np.column_stack([np.ones(len(Z))] + [Z[:, i] for i in range(Z.shape[1])])

    # Residualize x on Z
    beta_x = np.linalg.lstsq(Z_full, x, rcond=None)[0]
    resid_x = x - Z_full @ beta_x

    # Residualize y on Z
    beta_y = np.linalg.lstsq(Z_full, y, rcond=None)[0]
    resid_y = y - Z_full @ beta_y

    r, p = stats.pearsonr(resid_x, resid_y)
    return float(r), float(p)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading questions to compute surface features...")
    questions = load_science_questions(max_questions=2000)
    surface_features = compute_surface_features(questions)
    logger.info(f"Surface features shape: {surface_features.shape}")

    all_results = {}

    for model_short in MODELS:
        logger.info(f"\n{'='*60}\n{model_short}\n{'='*60}")
        qa_data = load_qa_cache(model_short)
        if qa_data is None:
            continue

        vectors, best_layers = load_model_vectors(model_short)
        if vectors is None:
            continue

        n = len(qa_data["correct"])
        # Align surface features (may have fewer if questions loaded fewer than cached)
        n_use = min(n, len(surface_features))
        correct = qa_data["correct"][:n_use].astype(float)
        logprob_conf = qa_data["logprob_conf"][:n_use]
        surf = surface_features[:n_use]

        model_result = {"n": int(n_use)}

        # Combined covariates: surface features + logprob
        Z_combined = np.column_stack([surf, logprob_conf])

        for state in TRACKING_STATES:
            if state not in vectors or state not in best_layers:
                continue

            best_layer = best_layers[state]
            if best_layer not in qa_data["activations"]:
                continue

            # Projection at best layer
            vec_best = vectors[state][best_layer]
            acts_best = qa_data["activations"][best_layer][:n_use]
            proj_best = compute_activation_projection(acts_best, vec_best)
            proj_best = orient_projection(proj_best, state, model_short)

            # Projection at layer 0 (embedding)
            if 0 in vectors[state] and 0 in qa_data["activations"]:
                vec_0 = vectors[state][0]
                acts_0 = qa_data["activations"][0][:n_use]
                proj_0 = compute_activation_projection(acts_0, vec_0)
                proj_0 = orient_projection(proj_0, state, model_short)
                r0_correct, p0 = stats.pointbiserialr(correct, proj_0)
            else:
                proj_0 = None
                r0_correct, p0 = 0, 1

            # Raw correlation at best layer
            r_raw, p_raw = stats.pointbiserialr(correct, proj_best)

            # Partial correlation controlling for SURFACE ONLY
            r_surf, p_surf = partial_correlation_multi(correct, proj_best, surf)

            # Partial correlation controlling for SURFACE + LOGPROB
            r_full, p_full = partial_correlation_multi(correct, proj_best, Z_combined)

            # How correlated is the best-layer projection with surface features?
            # Report max absolute correlation with any surface feature
            surf_corrs = [stats.pearsonr(proj_best, surf[:, i])[0] for i in range(surf.shape[1])]
            max_surf_corr = max(abs(c) for c in surf_corrs)

            state_result = {
                "best_layer": int(best_layer),
                "r_raw_best": float(r_raw),
                "r0_layer0": float(r0_correct),
                "p0_layer0": float(p0),
                "r_partial_surface": float(r_surf),
                "p_partial_surface": float(p_surf),
                "r_partial_full": float(r_full),
                "p_partial_full": float(p_full),
                "max_surface_correlation": float(max_surf_corr),
                "surface_correlations": [float(c) for c in surf_corrs],
            }
            model_result[state] = state_result

            logger.info(
                f"  {state:15s} best-layer r={r_raw:+.3f} | "
                f"layer-0 r={r0_correct:+.3f} | "
                f"partial(surf) r={r_surf:+.3f} | "
                f"max surf corr={max_surf_corr:.3f}"
            )

        all_results[model_short] = model_result

    # Save
    report_path = FIG_DIR / "semantic_control_report.json"
    with open(report_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nSaved to {report_path}")

    # Print summary
    print("\n" + "=" * 90)
    print("SEMANTIC CONTROL: Does the vector capture more than surface features?")
    print("=" * 90)
    print(f"{'Model':<10} {'State':<15} {'r(raw)':>8} {'r(L0)':>8} {'r(|surf)':>10} {'r(|full)':>10} {'max|surf r|':>12}")
    print("-" * 90)

    for model_short in MODELS:
        if model_short not in all_results:
            continue
        for state in TRACKING_STATES:
            sr = all_results[model_short].get(state)
            if sr is None:
                continue
            print(f"{model_short:<10} {state:<15} "
                  f"{sr['r_raw_best']:>+8.3f} "
                  f"{sr['r0_layer0']:>+8.3f} "
                  f"{sr['r_partial_surface']:>+10.3f} "
                  f"{sr['r_partial_full']:>+10.3f} "
                  f"{sr['max_surface_correlation']:>12.3f}")
        print()

    print("\nInterpretation:")
    print("  r(raw):    raw correlation of best-layer projection with correctness")
    print("  r(L0):     same at layer 0 (embedding) — high value ⇒ surface signal")
    print("  r(|surf):  partial correlation controlling for surface features")
    print("  r(|full):  partial correlation controlling for surface + logprob")
    print("  If r(|surf) is close to r(raw), the signal is NOT primarily surface.")
    print("\nDone.")


if __name__ == "__main__":
    main()
