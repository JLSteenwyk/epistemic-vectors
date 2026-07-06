#!/usr/bin/env python3
"""Per-domain QA tracking heatmap.

For each (model, MMLU-Pro subject, tracking state), compute the point-biserial
correlation between the state-vector projection and answer correctness, using
the same sign-orientation convention as elsewhere in the paper.

Subjects: biology, chemistry, health, math, physics, engineering (96 questions
each from MMLU-Pro). SciQ + ARC are lumped as "general science" but not plotted
in the main heatmap because their cell size is much larger and they have no
subject sub-structure.

CPU-only; uses cached QA activations.

Usage:
    python scripts/run_domain_tracking.py
"""

from __future__ import annotations

import functools
import json
import logging
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.vectors.extraction import compute_activation_projection, load_vectors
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
FIG_DIR = BASE_DIR / "paper" / "figures" / "domain_tracking"

MODELS = ["qwen25_1_5b"]
TRACKING_STATES = ["certain", "uncertain", "guessing", "confabulating"]
EXPECTED_SIGNS = {"certain": +1, "uncertain": -1, "guessing": -1, "confabulating": -1}

MMLU_SUBJECTS = ["biology", "chemistry", "health", "math", "physics", "engineering"]


def load_questions_aligned():
    """Re-load questions in the same order the cache was built with."""
    per_source = 2000 // 3
    mmlu = load_mmlu_pro_science(max_per_subject=per_source // 7 + 1)[:per_source]
    sciq = load_sciq(max_questions=per_source)[:per_source]
    arc = load_arc_challenge(max_questions=per_source)[:per_source]
    return mmlu + sciq + arc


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
    best_layers = {
        s: max(d.keys(), key=lambda l: d[l].norm) for s, d in vectors.items()
    }
    return vectors, best_layers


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


def bootstrap_r_ci(proj, correct, n_boot=500, seed=0):
    rng = np.random.default_rng(seed)
    n = len(proj)
    if n < 5:
        return float("nan"), float("nan"), float("nan")
    rs = []
    obs_r, _ = stats.pointbiserialr(correct, proj)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if correct[idx].sum() in (0, len(idx)):
            continue
        r, _ = stats.pointbiserialr(correct[idx], proj[idx])
        rs.append(r)
    if not rs:
        return float(obs_r), float("nan"), float("nan")
    lo, hi = np.percentile(rs, [2.5, 97.5])
    return float(obs_r), float(lo), float(hi)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading questions for subject labels...")
    qs = load_questions_aligned()
    subjects = np.array([q.subject for q in qs])
    logger.info(f"Loaded {len(qs)} questions; unique subjects: {np.unique(subjects).tolist()}")

    all_results = {}

    for model_short in MODELS:
        logger.info(f"\n{'='*50}\n{model_short}\n{'='*50}")
        qa = load_qa_cache(model_short)
        if qa is None:
            continue
        vectors, best_layers = load_model_vectors(model_short)
        if vectors is None:
            continue

        n_qa = len(qa["correct"])
        if n_qa != len(subjects):
            logger.warning(f"  cache size {n_qa} != question count {len(subjects)}; truncating")
        n_use = min(n_qa, len(subjects))
        correct = qa["correct"][:n_use]
        subj_aligned = subjects[:n_use]

        model_result = {"subjects_n": {}}
        for sub in MMLU_SUBJECTS:
            model_result["subjects_n"][sub] = int((subj_aligned == sub).sum())

        for state in TRACKING_STATES:
            if state not in vectors or state not in best_layers:
                continue
            bl = best_layers[state]
            if bl not in qa["activations"]:
                continue
            vec = vectors[state][bl]
            acts = qa["activations"][bl][:n_use]
            orient = orient_factor(state, model_short)
            proj = compute_activation_projection(acts, vec) * orient

            state_result = {}
            # Overall (all questions)
            r, lo, hi = bootstrap_r_ci(proj, correct.astype(int))
            state_result["overall"] = {"r": r, "ci_lo": lo, "ci_hi": hi, "n": int(n_use)}

            # Per-subject
            for sub in MMLU_SUBJECTS:
                mask = subj_aligned == sub
                n_sub = int(mask.sum())
                if n_sub < 10:
                    state_result[sub] = {"r": float("nan"), "ci_lo": float("nan"),
                                         "ci_hi": float("nan"), "n": n_sub}
                    continue
                r, lo, hi = bootstrap_r_ci(proj[mask], correct[mask].astype(int))
                state_result[sub] = {"r": r, "ci_lo": lo, "ci_hi": hi, "n": n_sub}

            # General-science aggregate (SciQ + ARC)
            gen_mask = subj_aligned == "science"
            r, lo, hi = bootstrap_r_ci(proj[gen_mask], correct[gen_mask].astype(int))
            state_result["general"] = {"r": r, "ci_lo": lo, "ci_hi": hi,
                                       "n": int(gen_mask.sum())}

            model_result[state] = state_result
            r_str = ", ".join(
                f"{sub}={state_result[sub]['r']:+.2f}" for sub in MMLU_SUBJECTS
            )
            logger.info(f"  {state:15s}: {r_str}")

        all_results[model_short] = model_result

    report_path = FIG_DIR / "domain_tracking_report.json"
    with open(report_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nSaved to {report_path}")

    # Cross-model consistency summary
    print("\n" + "=" * 90)
    print("DOMAIN GENERALIZATION OF EPISTEMIC TRACKING")
    print("=" * 90)
    print("Mean |r| across 5 models per (state, subject):")
    print(f"{'State':<15}" + "".join(f"{s:>12}" for s in MMLU_SUBJECTS) + f"{'overall':>12}")
    for state in TRACKING_STATES:
        row = [f"{state:<15}"]
        for sub in MMLU_SUBJECTS + ["overall"]:
            vals = []
            for m in MODELS:
                v = all_results.get(m, {}).get(state, {}).get(sub, {}).get("r")
                if v is not None and not np.isnan(v):
                    vals.append(abs(v))
            mean_v = float(np.mean(vals)) if vals else float("nan")
            row.append(f"{mean_v:>12.3f}")
        print("".join(row))

    print("\nDone.")


if __name__ == "__main__":
    main()
