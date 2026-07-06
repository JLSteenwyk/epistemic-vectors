#!/usr/bin/env python3
"""Within-layer trajectory analysis.

Shows how a single question's activations flow through layers, visualizing
the emergence of the epistemic signal. Compares trajectories of correct vs.
wrong answers in projection space.

Uses cached QA activations. CPU-only.

Usage:
    python scripts/run_trajectory_analysis.py
"""

from __future__ import annotations

import functools
import json
import logging
import sys
from pathlib import Path

import numpy as np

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
FIG_DIR = BASE_DIR / "paper" / "figures" / "trajectory"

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
        return None
    return load_vectors(vdir)


def orient_factor(state, model_short):
    p4_path = BASE_DIR / "paper" / "figures" / "phase4" / f"phase4_report_{model_short}.json"
    if not p4_path.exists():
        return 1
    p4 = json.load(open(p4_path))
    corrs = p4.get("experiment_a", {}).get("correlations", {})
    if state in corrs:
        r = corrs[state]["r"]
        if np.sign(r) != EXPECTED_SIGNS.get(state, -1) and r != 0:
            return -1
    return 1


def compute_trajectories(qa_data, vectors, model_short):
    """For each (question, state), compute projection across all layers.

    Returns dict[state] -> (num_questions, num_layers) array.
    """
    layers = sorted(qa_data["activations"].keys())
    trajectories = {}

    for state in TRACKING_STATES:
        if state not in vectors:
            continue
        orient = orient_factor(state, model_short)

        # For each layer, project QA activations onto vector at that layer
        state_traj = []
        for l in layers:
            if l not in vectors[state] or l not in qa_data["activations"]:
                state_traj.append(np.zeros(qa_data["activations"][layers[0]].shape[0]))
                continue
            vec = vectors[state][l]
            acts = qa_data["activations"][l]
            proj = compute_activation_projection(acts, vec) * orient
            state_traj.append(proj)

        trajectories[state] = np.array(state_traj).T  # (num_q, num_layers)

    return trajectories, layers


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    all_results = {}

    for model_short in MODELS:
        logger.info(f"\n{model_short}")
        qa_data = load_qa_cache(model_short)
        if qa_data is None:
            continue
        vectors = load_model_vectors(model_short)
        if vectors is None:
            continue

        trajectories, layers = compute_trajectories(qa_data, vectors, model_short)

        correct = qa_data["correct"]

        # Compute mean trajectory for correct vs wrong answers per state
        model_result = {
            "layers": layers,
            "num_correct": int(correct.sum()),
            "num_wrong": int((~correct).sum()),
        }

        for state in TRACKING_STATES:
            if state not in trajectories:
                continue
            traj = trajectories[state]
            mean_correct = traj[correct].mean(axis=0)
            mean_wrong = traj[~correct].mean(axis=0)
            std_correct = traj[correct].std(axis=0)
            std_wrong = traj[~correct].std(axis=0)
            # Discriminability: Cohen's d between correct and wrong at each layer
            pooled_std = np.sqrt((std_correct**2 + std_wrong**2) / 2)
            cohens_d = (mean_correct - mean_wrong) / (pooled_std + 1e-10)

            model_result[state] = {
                "mean_correct": mean_correct.tolist(),
                "mean_wrong": mean_wrong.tolist(),
                "std_correct": std_correct.tolist(),
                "std_wrong": std_wrong.tolist(),
                "cohens_d": cohens_d.tolist(),
            }

        all_results[model_short] = model_result
        logger.info(f"  Computed trajectories for {len(model_result)-3} states across {len(layers)} layers")

    report_path = FIG_DIR / "trajectory_report.json"
    with open(report_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nSaved to {report_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
