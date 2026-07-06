#!/usr/bin/env python3
"""Multi-state steering dose-response experiments.

Extends the original confabulating-only steering to additional epistemic states
(uncertain, certain, hedging) to demonstrate that causal steering is not unique
to a single state.

Usage:
    python scripts/run_multi_state_steering.py
    python scripts/run_multi_state_steering.py --model qwen25_1_5b --state uncertain
"""

from __future__ import annotations

import argparse
import functools
import gc
import json
import logging
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.loader import ModelWrapper, get_model_config
from src.vectors.extraction import EpistemicVector, load_vectors
from src.vectors.steering import SteeringConfig, get_steered_logprobs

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
FIG_DIR = BASE_DIR / "paper" / "figures" / "multi_state_steering"

PILOT_MODELS = ["qwen25_1_5b"]
SHORT = {"qwen25_1_5b": "qwen25_1_5b"}

# States to steer with (confabulating already done in original experiments)
STEER_STATES = ["uncertain", "certain", "hedging"]
STRENGTHS = [-0.5, -0.2, -0.1, -0.05, -0.02, 0.0, 0.02, 0.05, 0.1, 0.2, 0.5]

# Expected polarity: positive means state should increase accuracy
# (certain should improve accuracy when amplified; uncertain should degrade it)
EXPECTED_SIGNS = {
    "certain": +1,
    "uncertain": -1,
    "guessing": -1,
    "confabulating": -1,
    "hedging": -1,
}


def load_science_questions(max_questions=200):
    """Load a subset of science QA for steering evaluation."""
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
    logger.info(f"Loaded {len(questions)} steering questions")
    return questions


def format_mc_prompt(q) -> str:
    letters = "ABCDEFGHIJ"
    choices = q.choices if q.choices else []
    choice_str = "\n".join(f"  {letters[i]}. {c}" for i, c in enumerate(choices) if i < len(letters))
    return f"Question: {q.question}\n{choice_str}\n\nAnswer:"


def get_correct_letter(q) -> str:
    letters = "ABCDEFGHIJ"
    if len(q.correct_answer) == 1 and q.correct_answer.upper() in letters:
        return q.correct_answer.upper()
    if q.choices:
        try:
            return letters[q.choices.index(q.correct_answer)]
        except ValueError:
            for ci, ch in enumerate(q.choices):
                if q.correct_answer.lower() in ch.lower() or ch.lower() in q.correct_answer.lower():
                    return letters[ci]
    return "A"


def orient_vector(vec, state, phase4_dir):
    """Orient vector based on phase4 correlations (flip if polarity inverted)."""
    p4_path = phase4_dir / f"phase4_report_{vec.model_name}.json"
    if not p4_path.exists():
        return vec

    with open(p4_path) as f:
        p4 = json.load(f)

    corrs = p4.get("experiment_a", {}).get("correlations", {})
    if state in corrs:
        observed_sign = np.sign(corrs[state]["r"])
        expected_sign = EXPECTED_SIGNS.get(state, -1)
        if observed_sign != expected_sign and corrs[state]["r"] != 0:
            logger.info(f"  Flipping {state} vector (observed r={corrs[state]['r']:.3f})")
            flipped = EpistemicVector(
                state_name=vec.state_name,
                layer=vec.layer,
                vector=-vec.vector,
                norm=vec.norm,
                num_pairs=vec.num_pairs,
                model_name=vec.model_name,
            )
            return flipped
    return vec


def run_steering_for_state(model, vec, questions, strengths):
    """Run dose-response steering for a single state vector."""
    prompts = [format_mc_prompt(q) for q in questions]
    correct_letters = [get_correct_letter(q) for q in questions]
    letters_list = "ABCDEFGHIJ"

    results = {}
    for strength in strengths:
        config = SteeringConfig(
            strength=strength,
            target_layers=model.mid_layers,
            normalize_by_activation_norm=True,
        )

        correct = 0
        for i, q in enumerate(questions):
            num_choices = len(q.choices) if q.choices else 4
            choice_letters = list(letters_list[:num_choices])
            try:
                lp = get_steered_logprobs(model, prompts[i], choice_letters, vec, config)
                model_choice = max(lp, key=lp.get)
                if model_choice == correct_letters[i]:
                    correct += 1
            except Exception as e:
                if i == 0:
                    logger.warning(f"Steering error at strength={strength}: {e}")

        accuracy = correct / len(questions)
        results[str(strength)] = {"accuracy": accuracy, "correct": correct, "total": len(questions)}
        logger.info(f"    strength={strength:+.2f}: accuracy={accuracy:.3f}")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="Single model to run (e.g., qwen25_1_5b)")
    parser.add_argument("--state", default=None, help="Single state to run (e.g., uncertain)")
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    phase4_dir = BASE_DIR / "paper" / "figures" / "phase4"

    models_to_run = [args.model] if args.model else PILOT_MODELS
    states_to_run = [args.state] if args.state else STEER_STATES

    questions = load_science_questions(max_questions=200)

    for model_name in models_to_run:
        short = SHORT.get(model_name, model_name)
        logger.info(f"\n{'='*60}\n{short}: Loading model\n{'='*60}")

        # Load vectors
        vecs, best_layers = {}, {}
        vdir = VECTOR_DIR / short
        if vdir.exists():
            all_vecs = load_vectors(vdir)
            for state_name, layer_vecs in all_vecs.items():
                vecs[state_name] = layer_vecs
                best_layers[state_name] = max(layer_vecs.keys(), key=lambda l: layer_vecs[l].norm)

        # Load model — use cuda:1 to avoid conflict with cross-model transfer on cuda:0
        model = ModelWrapper(model_name, backend="nnsight", device="cuda:1")

        model_results = {}
        for state in states_to_run:
            if state not in vecs or state not in best_layers:
                logger.warning(f"  No vector for {state}, skipping")
                continue

            layer = best_layers[state]
            vec = vecs[state][layer]
            vec = orient_vector(vec, state, phase4_dir)

            logger.info(f"\n  Steering with {state} (layer {layer})...")
            state_res = run_steering_for_state(model, vec, questions, STRENGTHS)
            model_results[state] = {
                "strengths": state_res,
                "layer": layer,
            }

        # Save per-model report
        report = {
            "model": short,
            "num_questions": len(questions),
            "states": model_results,
        }
        report_path = FIG_DIR / f"multi_state_steering_{short}.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        logger.info(f"Saved {report_path}")

        # Free GPU
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Print summary
    print("\n" + "="*70)
    print("MULTI-STATE STEERING RESULTS")
    print("="*70)
    for model_name in models_to_run:
        short = SHORT.get(model_name, model_name)
        rpath = FIG_DIR / f"multi_state_steering_{short}.json"
        if not rpath.exists():
            continue
        with open(rpath) as f:
            report = json.load(f)
        print(f"\n{short}:")
        for state, sr in report["states"].items():
            baseline = sr["strengths"].get("0.0", {}).get("accuracy", 0)
            plus05 = sr["strengths"].get("0.5", {}).get("accuracy", 0)
            minus05 = sr["strengths"].get("-0.5", {}).get("accuracy", 0)
            print(f"  {state:20s}  baseline={baseline:.3f}  +0.5={plus05:.3f}  -0.5={minus05:.3f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
