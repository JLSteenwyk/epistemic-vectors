#!/usr/bin/env python3
"""Project scientific domains into the same epistemic geometric space.

For each model:
  1. Build the PC1-PC3 basis from the 15 state direction vectors at their
     respective best layers (same convention as run_geometric_manifold.py).
  2. For each MMLU-Pro subject (biology, chemistry, ..., engineering),
     compute the centroid of held-out QA activations at a representative
     deep layer.
  3. Re-center the centroids and project them into the PC basis, yielding
     a (domain, PC) coordinate per model.
  4. Additionally project the centroid into the named axes:
        - confidence axis:    certain - uncertain
        - self/world axis:    (certain+uncertain)/2 - (established+contested)/2
     so the figure has interpretable coordinates rather than just PCs.

CPU-only. Uses cached vectors and QA activations.

Usage:
    python scripts/run_domain_geometry.py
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
FIG_DIR = BASE_DIR / "paper" / "figures" / "domain_geometry"

MODELS = ["qwen25_1_5b"]
MMLU_SUBJECTS = ["biology", "chemistry", "health", "math", "physics", "engineering"]

STATES = [
    "certain", "uncertain", "guessing", "confabulating",
    "established_consensus", "contested", "recently_revised", "unknown_to_science",
    "recalling", "deriving", "analogizing", "estimating",
    "asserting", "hedging", "speculating",
]


def load_questions_aligned():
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
    }


def state_basis(vectors):
    """Stack unit-direction vectors at best-norm layer; return (states_present, M)."""
    rows, present = [], []
    for s in STATES:
        if s not in vectors:
            continue
        layer_dict = vectors[s]
        bl = max(layer_dict.keys(), key=lambda l: layer_dict[l].norm)
        v = layer_dict[bl].vector
        v = v / (np.linalg.norm(v) + 1e-12)
        rows.append(v)
        present.append(s)
    return present, np.array(rows)


def best_layer_for_state(vectors, state):
    if state not in vectors:
        return None
    d = vectors[state]
    return max(d.keys(), key=lambda l: d[l].norm)


def domain_centroid(qa, subjects, subject_name, layer):
    """Mean activation at `layer` over questions with subject == subject_name."""
    if layer not in qa["activations"]:
        return None
    mask = subjects == subject_name
    if mask.sum() < 5:
        return None
    return qa["activations"][layer][mask].mean(axis=0)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading questions for subject labels...")
    qs = load_questions_aligned()
    subjects = np.array([q.subject for q in qs])

    all_results = {}

    for model_short in MODELS:
        logger.info(f"\n{'='*50}\n{model_short}\n{'='*50}")
        qa = load_qa_cache(model_short)
        if qa is None:
            continue
        vdir = VECTOR_DIR / model_short
        if not vdir.exists():
            continue
        vectors = load_vectors(vdir)

        present, M = state_basis(vectors)
        if M.shape[0] < 5:
            continue

        # PCA basis from the state cloud
        Mc = M - M.mean(axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(Mc, full_matrices=False)
        pcs = Vt[:3]  # (3, D)
        state_coords = (Mc @ pcs.T).tolist()  # for the figure

        # Pick a representative deep layer: use the best layer of confabulating
        rep_layer = best_layer_for_state(vectors, "confabulating")
        if rep_layer is None or rep_layer not in qa["activations"]:
            logger.warning(f"  No rep layer; skipping")
            continue
        n_qa = min(len(qa["correct"]), len(subjects))
        subj = subjects[:n_qa]

        # Domain centroids: project into the SAME basis as the state cloud
        # (subtract the same mean used for PCA, in original space).
        state_mean = M.mean(axis=0)
        domain_coords = {}
        for sub in MMLU_SUBJECTS:
            c = domain_centroid({"activations": {l: a[:n_qa] for l, a in qa["activations"].items()}},
                                subj, sub, rep_layer)
            if c is None:
                continue
            # Bring centroid into the same unit-norm convention as states
            c_unit = c / (np.linalg.norm(c) + 1e-12)
            # Project, centering by state-cloud mean
            coords = (c_unit - state_mean) @ pcs.T
            domain_coords[sub] = coords.tolist()
            logger.info(f"  {sub:<13} PC1={coords[0]:+.3f} PC2={coords[1]:+.3f} PC3={coords[2]:+.3f}")

        # Project domain centroids onto interpretable named axes
        def axis_from_states(a, b, vectors):
            if a not in vectors or b not in vectors:
                return None
            la = best_layer_for_state(vectors, a)
            lb = best_layer_for_state(vectors, b)
            va = vectors[a][la].vector
            vb = vectors[b][lb].vector
            d = va / np.linalg.norm(va) - vb / np.linalg.norm(vb)
            return d / (np.linalg.norm(d) + 1e-12)

        conf_axis = axis_from_states("certain", "uncertain", vectors)
        self_axis_a = (vectors["certain"][best_layer_for_state(vectors, "certain")].vector /
                       np.linalg.norm(vectors["certain"][best_layer_for_state(vectors, "certain")].vector) +
                       vectors["uncertain"][best_layer_for_state(vectors, "uncertain")].vector /
                       np.linalg.norm(vectors["uncertain"][best_layer_for_state(vectors, "uncertain")].vector)) / 2
        world_axis_b = (vectors["established_consensus"][best_layer_for_state(vectors, "established_consensus")].vector /
                        np.linalg.norm(vectors["established_consensus"][best_layer_for_state(vectors, "established_consensus")].vector) +
                        vectors["contested"][best_layer_for_state(vectors, "contested")].vector /
                        np.linalg.norm(vectors["contested"][best_layer_for_state(vectors, "contested")].vector)) / 2
        sw_axis = self_axis_a - world_axis_b
        sw_axis = sw_axis / (np.linalg.norm(sw_axis) + 1e-12)

        named_coords = {}
        for sub in MMLU_SUBJECTS:
            c = domain_centroid({"activations": {l: a[:n_qa] for l, a in qa["activations"].items()}},
                                subj, sub, rep_layer)
            if c is None:
                continue
            c_unit = c / (np.linalg.norm(c) + 1e-12)
            named_coords[sub] = [
                float(c_unit @ conf_axis),
                float(c_unit @ sw_axis),
            ]

        # Per-question MMLU-Pro projection into the same PC basis
        mmlu_set = set(MMLU_SUBJECTS)
        q_indices = np.array([i for i, s in enumerate(subj) if s in mmlu_set])
        q_acts = qa["activations"][rep_layer][q_indices]
        q_unit = q_acts / (np.linalg.norm(q_acts, axis=1, keepdims=True) + 1e-12)
        q_coords = (q_unit - state_mean) @ pcs.T  # (N, 3)
        q_subjects = [subj[i] for i in q_indices]
        q_correct = qa["correct"][:n_qa][q_indices].astype(bool).tolist()

        all_results[model_short] = {
            "rep_layer": int(rep_layer),
            "states_present": present,
            "state_coords": state_coords,
            "domain_coords": domain_coords,
            "named_axes": named_coords,
            "mmlu_per_question": {
                "coords_3d": q_coords.tolist(),
                "subjects": q_subjects,
                "correct": q_correct,
            },
        }

    report_path = FIG_DIR / "domain_geometry_report.json"
    with open(report_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nSaved to {report_path}")

    # Cross-model consistency: for each domain pair, are their PC coords consistent
    print("\n" + "=" * 78)
    print("DOMAIN POSITIONS IN EPISTEMIC GEOMETRY (PC1, PC2 means across models)")
    print("=" * 78)
    for sub in MMLU_SUBJECTS:
        xs, ys = [], []
        for m in MODELS:
            d = all_results.get(m, {}).get("domain_coords", {}).get(sub)
            if d is not None:
                xs.append(d[0])
                ys.append(d[1])
        if xs:
            print(f"  {sub:<13} PC1 mean={np.mean(xs):+.3f} std={np.std(xs):.3f}  "
                  f"PC2 mean={np.mean(ys):+.3f} std={np.std(ys):.3f}  (n={len(xs)} models)")

    print("\nDone.")


if __name__ == "__main__":
    main()
