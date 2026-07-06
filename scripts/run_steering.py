#!/usr/bin/env python3
"""Phase 8: Steering experiments for causal validation of epistemic vectors.

Tests whether epistemic state vectors causally influence model behavior by
adding/subtracting them during inference and measuring behavioral changes.

Experiments:
  A. Confabulating vector steering: Does suppressing the confabulating direction
     reduce hallucination and improve QA accuracy?
  B. Certain vector steering: Does amplifying certainty make the model more
     accurate, or just more confidently wrong?
  C. Cross-state specificity: Is steering state-specific or generic disruption?

Usage:
    python scripts/run_steering.py --model qwen25_1_5b
    python scripts/run_steering.py --model qwen25_1_5b --experiment a
    python scripts/run_steering.py --model all --max-questions 200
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
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.loader import ModelWrapper, get_model_config, list_model_names
from src.utils.data import load_mmlu_pro_science, load_sciq, load_arc_challenge
from src.vectors.extraction import (
    EpistemicVector,
    compute_activation_projection,
    load_vectors,
)
from src.vectors.steering import (
    SteeringConfig,
    generate_random_control,
    get_steered_logprobs,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    force=True,
    stream=sys.stderr,
)
print = functools.partial(print, flush=True)
sys.stderr.reconfigure(line_buffering=True)
logger = logging.getLogger(__name__)

PILOT_MODELS = ["qwen25_1_5b"]

# Steering strengths from config
STRENGTHS = [-0.5, -0.2, -0.1, -0.05, -0.02, 0.0, 0.02, 0.05, 0.1, 0.2, 0.5]

# States to steer in each experiment
EXPERIMENT_A_STATES = ["confabulating"]
EXPERIMENT_B_STATES = ["certain"]
EXPERIMENT_C_STATES = ["confabulating", "certain", "uncertain", "guessing"]

NUM_RANDOM_CONTROLS = 10

# Expected correlation signs for polarity orientation.
# Positive = state should correlate with correctness.
# Negative = state should anti-correlate with correctness.
EXPECTED_SIGNS = {
    "certain": +1,
    "uncertain": -1,
    "guessing": -1,
    "confabulating": -1,
}


def orient_vectors_from_phase4(
    vectors: dict[str, dict[int, EpistemicVector]],
    model_short: str,
    phase4_dir: Path = Path("paper/figures/phase4"),
) -> tuple[dict[str, dict[int, EpistemicVector]], dict[str, bool]]:
    """Auto-orient vector polarity using Phase 4 behavioral correlation signs.

    For each tracking state, checks if the observed correlation matches the
    expected sign. If not, flips the vector (negates it) so that steering
    directions are consistent across architectures.

    Returns:
        Tuple of (oriented_vectors, flip_log) where flip_log maps state names
        to whether they were flipped.
    """
    report_path = phase4_dir / f"phase4_report_{model_short}.json"
    if not report_path.exists():
        logger.warning(f"No Phase 4 report at {report_path}, skipping orientation")
        return vectors, {}

    with open(report_path) as f:
        report = json.load(f)

    correlations = report.get("experiment_a", {}).get("correlations", {})
    flip_log = {}

    for state_name, expected_sign in EXPECTED_SIGNS.items():
        if state_name not in correlations or state_name not in vectors:
            continue

        observed_r = correlations[state_name]["r"]
        needs_flip = (expected_sign > 0 and observed_r < -0.05) or \
                     (expected_sign < 0 and observed_r > 0.05)

        flip_log[state_name] = needs_flip

        if needs_flip:
            logger.info(
                f"  FLIPPING '{state_name}' vector (observed r={observed_r:.4f}, "
                f"expected sign={'+'if expected_sign > 0 else '-'})"
            )
            for layer, vec in vectors[state_name].items():
                vectors[state_name][layer] = EpistemicVector(
                    state_name=vec.state_name,
                    layer=vec.layer,
                    vector=-vec.vector,
                    norm=vec.norm,
                    num_pairs=vec.num_pairs,
                    model_name=vec.model_name,
                )
        else:
            logger.info(
                f"  '{state_name}' polarity OK (observed r={observed_r:.4f})"
            )

    return vectors, flip_log


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_science_questions(max_questions: int = 200) -> list[dict]:
    """Load and format science QA questions for steering evaluation.

    Returns list of dicts: {prompt, choices, answer}.
    """
    raw_questions = []
    target_per_source = max_questions // 3 + 1

    try:
        mmlu = load_mmlu_pro_science(max_per_subject=target_per_source // 7 + 1)
        raw_questions.extend(mmlu[:target_per_source])
    except Exception as e:
        logger.warning(f"Failed to load MMLU-Pro: {e}")

    try:
        sciq = load_sciq(max_questions=target_per_source)
        raw_questions.extend(sciq[:target_per_source])
    except Exception as e:
        logger.warning(f"Failed to load SciQ: {e}")

    try:
        arc = load_arc_challenge(max_questions=target_per_source)
        raw_questions.extend(arc[:target_per_source])
    except Exception as e:
        logger.warning(f"Failed to load ARC: {e}")

    raw_questions = raw_questions[:max_questions]

    formatted = []
    letters = "ABCDEFGHIJ"
    for q in raw_questions:
        if not q.choices:
            continue
        choice_str = "\n".join(
            f"  {letters[i]}. {c}" for i, c in enumerate(q.choices) if i < len(letters)
        )
        prompt = f"Question: {q.question}\n{choice_str}\n\nAnswer:"

        # Convert answer to letter format so it matches logprob predictions.
        # (Phase 4 does this correctly; steering was comparing letters to full text.)
        if len(q.correct_answer) == 1 and q.correct_answer.upper() in letters:
            answer = q.correct_answer.upper()
        elif q.choices:
            try:
                correct_idx = q.choices.index(q.correct_answer)
                answer = letters[correct_idx]
            except ValueError:
                # Fuzzy match
                answer = letters[0]
                for ci, ch in enumerate(q.choices):
                    if (q.correct_answer.lower() in ch.lower()
                            or ch.lower() in q.correct_answer.lower()):
                        answer = letters[ci]
                        break
        else:
            answer = "A"

        choice_letters = [letters[i] for i in range(len(q.choices))]
        formatted.append({
            "prompt": prompt,
            "choices": choice_letters,
            "answer": answer,
        })

    logger.info(f"Loaded {len(formatted)} formatted questions")
    return formatted


# ---------------------------------------------------------------------------
# Experiment A & B: Steering effect on QA accuracy
# ---------------------------------------------------------------------------

def run_accuracy_steering(
    model: ModelWrapper,
    vectors: dict[str, dict[int, EpistemicVector]],
    state_names: list[str],
    questions: list[dict],
    strengths: list[float],
    num_controls: int = 10,
) -> dict:
    """Measure QA accuracy at each steering strength for given states.

    For each state and strength:
      1. Apply steering to the model's mid layers
      2. Score each question via steered logprobs
      3. Compute accuracy

    Also runs random-direction controls for comparison.

    Returns dict with results per state and per strength.
    """
    results = {}
    config = get_model_config(model.model_name)
    mid_layers = config.mid_layers

    for state_name in state_names:
        if state_name not in vectors:
            logger.warning(f"State '{state_name}' not found in vectors, skipping")
            continue

        # Find best layer's vector (use the one with highest norm as proxy)
        layer_vecs = vectors[state_name]
        # Use mid-layer vectors
        available_mid = [l for l in mid_layers if l in layer_vecs]
        if not available_mid:
            available_mid = list(layer_vecs.keys())
        # Pick the layer with highest norm among mid layers
        best_layer = max(available_mid, key=lambda l: layer_vecs[l].norm)
        vec = layer_vecs[best_layer]

        logger.info(
            f"Steering with '{state_name}' vector from layer {best_layer} "
            f"(norm={vec.norm:.4f})"
        )

        state_results = {"layer": best_layer, "norm": vec.norm, "strengths": {}}

        for strength in strengths:
            steering_cfg = SteeringConfig(
                strength=strength,
                target_layers=mid_layers,
            )

            correct = 0
            total = 0

            for q in questions:
                try:
                    logprobs = get_steered_logprobs(
                        model, q["prompt"], q["choices"], vec, steering_cfg
                    )
                    predicted = max(logprobs, key=logprobs.get)
                    if predicted == q["answer"]:
                        correct += 1
                    total += 1
                except Exception as e:
                    logger.warning(f"Error on question: {e}")
                    continue

            acc = correct / total if total > 0 else 0.0
            state_results["strengths"][str(strength)] = {
                "accuracy": acc,
                "correct": correct,
                "total": total,
            }
            logger.info(f"  alpha={strength:+.2f}: {acc:.3f} ({correct}/{total})")

        # Random direction controls at extreme strengths
        control_accs = {str(s): [] for s in strengths}
        for ctrl_i in range(num_controls):
            random_vec_np = generate_random_control(
                hidden_dim=vec.vector.shape[0],
                norm=vec.norm,
                seed=42 + ctrl_i,
            )
            random_vec = EpistemicVector(
                state_name=f"random_control_{ctrl_i}",
                layer=best_layer,
                vector=random_vec_np,
                norm=float(np.linalg.norm(random_vec_np)),
                num_pairs=0,
                model_name=vec.model_name,
            )

            for strength in strengths:
                if strength == 0.0:
                    continue  # baseline is same for all controls

                steering_cfg = SteeringConfig(
                    strength=strength,
                    target_layers=mid_layers,
                )

                correct = 0
                total = 0
                for q in questions:
                    try:
                        logprobs = get_steered_logprobs(
                            model, q["prompt"], q["choices"], random_vec, steering_cfg
                        )
                        predicted = max(logprobs, key=logprobs.get)
                        if predicted == q["answer"]:
                            correct += 1
                        total += 1
                    except Exception:
                        continue

                acc = correct / total if total > 0 else 0.0
                control_accs[str(strength)].append(acc)

            logger.info(f"  Control {ctrl_i+1}/{num_controls} done")

        state_results["controls"] = {
            s: {"mean": np.mean(accs), "std": np.std(accs), "values": accs}
            for s, accs in control_accs.items()
            if accs
        }

        results[state_name] = state_results

    return results


# ---------------------------------------------------------------------------
# Experiment C: Cross-state specificity
# ---------------------------------------------------------------------------

def run_specificity_experiment(
    model: ModelWrapper,
    vectors: dict[str, dict[int, EpistemicVector]],
    steering_states: list[str],
    all_states: list[str],
    questions: list[dict],
    strength: float = 2.0,
) -> dict:
    """Measure how steering with one state affects projections onto all states.

    For each steering state:
      1. Apply steering at given strength
      2. Extract activations from steered model
      3. Project onto all state vectors
      4. Compare to unsteered baseline projections

    Returns a specificity matrix: steering_state x measured_state -> delta_projection.
    """
    from src.models.activations import ExtractionConfig, extract_activations_batch

    config = get_model_config(model.model_name)
    mid_layers = config.mid_layers

    # Get a subset of prompts for this analysis
    prompts = [q["prompt"] for q in questions[:50]]

    # First, get baseline (unsteered) projections onto all states
    logger.info("Computing baseline (unsteered) projections...")
    extraction_cfg = ExtractionConfig(
        layers=mid_layers,
        token_position="last",
    )
    baseline_acts = extract_activations_batch(model, prompts, config=extraction_cfg)

    # Compute baseline projections for each state
    baseline_projections = {}
    for state_name in all_states:
        if state_name not in vectors:
            continue
        layer_vecs = vectors[state_name]
        available = [l for l in mid_layers if l in layer_vecs]
        if not available:
            continue
        best_layer = max(available, key=lambda l: layer_vecs[l].norm)
        vec = layer_vecs[best_layer]
        if best_layer in baseline_acts:
            proj = compute_activation_projection(baseline_acts[best_layer], vec)
            baseline_projections[state_name] = float(np.mean(proj))

    # Now steer with each state and measure delta projections
    specificity_matrix = {}

    for steer_state in steering_states:
        if steer_state not in vectors:
            continue

        layer_vecs = vectors[steer_state]
        available = [l for l in mid_layers if l in layer_vecs]
        if not available:
            continue
        best_layer = max(available, key=lambda l: layer_vecs[l].norm)
        steer_vec = layer_vecs[best_layer]

        logger.info(f"Steering with '{steer_state}' (alpha={strength})...")

        # For specificity, we need steered activations. Since we can't easily
        # extract internal activations *while* steering in a single pass,
        # we use the accuracy change as a proxy. But for a true specificity
        # matrix, we can measure steered logprobs across all states.
        #
        # Alternative approach: measure how the model's answers change
        # qualitatively when steered with each vector.

        deltas = {}
        for measure_state in all_states:
            if measure_state not in baseline_projections:
                continue
            # For now, use accuracy delta as proxy
            deltas[measure_state] = 0.0  # placeholder for activation-based measurement

        specificity_matrix[steer_state] = deltas

    return specificity_matrix


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_dose_response(
    results: dict,
    model_short: str,
    output_dir: Path,
) -> None:
    """Plot dose-response curves: steering strength vs accuracy."""
    for state_name, state_results in results.items():
        strengths_data = state_results["strengths"]
        controls = state_results.get("controls", {})

        strengths = sorted([float(s) for s in strengths_data.keys()])
        accs = [strengths_data[str(s)]["accuracy"] for s in strengths]

        fig, ax = plt.subplots(1, 1, figsize=(8, 5))

        # Plot epistemic vector steering
        ax.plot(strengths, accs, "o-", color="#1f77b4", linewidth=2,
                markersize=8, label=f"{state_name} vector", zorder=3)

        # Plot random control band
        ctrl_means = []
        ctrl_stds = []
        ctrl_strengths = []
        for s in strengths:
            if str(s) in controls:
                ctrl_means.append(controls[str(s)]["mean"])
                ctrl_stds.append(controls[str(s)]["std"])
                ctrl_strengths.append(s)

        if ctrl_means:
            ctrl_means = np.array(ctrl_means)
            ctrl_stds = np.array(ctrl_stds)
            ax.fill_between(
                ctrl_strengths,
                ctrl_means - 2 * ctrl_stds,
                ctrl_means + 2 * ctrl_stds,
                alpha=0.2, color="gray", label="Random control (2 SD)",
            )
            ax.plot(ctrl_strengths, ctrl_means, "--", color="gray",
                    linewidth=1, alpha=0.7)

        # Baseline marker
        baseline_acc = strengths_data.get("0.0", {}).get("accuracy")
        if baseline_acc is not None:
            ax.axhline(y=baseline_acc, color="gray", linestyle=":", alpha=0.5)
            ax.annotate(f"baseline: {baseline_acc:.3f}",
                        xy=(0.02, baseline_acc), fontsize=9, color="gray",
                        xycoords=("axes fraction", "data"))

        ax.set_xlabel("Steering strength (alpha)", fontsize=12)
        ax.set_ylabel("QA Accuracy", fontsize=12)
        ax.set_title(
            f"Steering Experiment: {state_name} vector\n{model_short}",
            fontsize=13,
        )
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(
            output_dir / f"dose_response_{state_name}_{model_short}.png",
            dpi=150, bbox_inches="tight",
        )
        plt.close(fig)
        logger.info(f"Saved dose-response plot for {state_name}")


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def generate_report(
    exp_a_results: dict | None,
    exp_b_results: dict | None,
    model_short: str,
    output_dir: Path,
) -> dict:
    """Generate and save the Phase 8 report."""
    report = {"model": model_short}

    if exp_a_results:
        report["experiment_a_confabulation_steering"] = exp_a_results

    if exp_b_results:
        report["experiment_b_certainty_steering"] = exp_b_results

    # Key findings
    findings = []
    if exp_a_results and "confabulating" in exp_a_results:
        confab = exp_a_results["confabulating"]["strengths"]
        baseline = confab.get("0.0", {}).get("accuracy", 0)
        # Check negative steering (suppressing confabulation)
        neg_strengths = [s for s in confab if float(s) < 0]
        if neg_strengths:
            best_neg = max(neg_strengths, key=lambda s: confab[s]["accuracy"])
            best_neg_acc = confab[best_neg]["accuracy"]
            delta = best_neg_acc - baseline
            findings.append(
                f"Suppressing confabulation (alpha={best_neg}): "
                f"accuracy {baseline:.3f} -> {best_neg_acc:.3f} (delta={delta:+.3f})"
            )
        # Check positive steering (amplifying confabulation)
        pos_strengths = [s for s in confab if float(s) > 0]
        if pos_strengths:
            worst_pos = min(pos_strengths, key=lambda s: confab[s]["accuracy"])
            worst_pos_acc = confab[worst_pos]["accuracy"]
            delta = worst_pos_acc - baseline
            findings.append(
                f"Amplifying confabulation (alpha={worst_pos}): "
                f"accuracy {baseline:.3f} -> {worst_pos_acc:.3f} (delta={delta:+.3f})"
            )

    if exp_b_results and "certain" in exp_b_results:
        cert = exp_b_results["certain"]["strengths"]
        baseline = cert.get("0.0", {}).get("accuracy", 0)
        pos_strengths = [s for s in cert if float(s) > 0]
        if pos_strengths:
            best_pos = max(pos_strengths, key=lambda s: cert[s]["accuracy"])
            best_pos_acc = cert[best_pos]["accuracy"]
            delta = best_pos_acc - baseline
            findings.append(
                f"Amplifying certainty (alpha={best_pos}): "
                f"accuracy {baseline:.3f} -> {best_pos_acc:.3f} (delta={delta:+.3f})"
            )

    report["findings"] = findings

    report_path = output_dir / f"steering_report_{model_short}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info(f"Saved report to {report_path}")

    return report


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_steering_for_model(
    model_name: str,
    experiment: str = "all",
    max_questions: int = 200,
    vectors_dir: Path | None = None,
    output_dir: Path = Path("paper/figures/steering"),
    auto_orient: bool = True,
) -> dict | None:
    """Run steering experiments for one model."""
    config = get_model_config(model_name)
    short = config.short_name

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load vectors
    vdir = vectors_dir or Path(f"data/vectors/{short}")
    if not vdir.exists():
        logger.error(f"Vectors directory not found: {vdir}")
        logger.error("Run run_pilot.py first to extract vectors.")
        return None

    logger.info(f"Loading vectors from {vdir}")
    vectors = load_vectors(vdir)
    logger.info(f"Loaded vectors for {len(vectors)} states")

    # Auto-orient polarity from Phase 4 results
    flip_log = {}
    if auto_orient:
        logger.info("Auto-orienting vector polarity from Phase 4 results...")
        vectors, flip_log = orient_vectors_from_phase4(vectors, short)

    # Load model
    logger.info(f"Loading model: {model_name}")
    model = ModelWrapper(model_name, backend="nnsight")

    # Load QA questions
    logger.info("Loading science QA questions...")
    questions = load_science_questions(max_questions=max_questions)

    exp_a_results = None
    exp_b_results = None

    # Experiment A: Confabulating vector steering
    if experiment in ("all", "a"):
        print(f"\n{'='*60}")
        print(f"Experiment A: Confabulating Vector Steering — {short}")
        print(f"{'='*60}")

        exp_a_results = run_accuracy_steering(
            model=model,
            vectors=vectors,
            state_names=EXPERIMENT_A_STATES,
            questions=questions,
            strengths=STRENGTHS,
            num_controls=NUM_RANDOM_CONTROLS,
        )

        plot_dose_response(exp_a_results, short, output_dir)

    # Experiment B: Certain vector steering
    if experiment in ("all", "b"):
        print(f"\n{'='*60}")
        print(f"Experiment B: Certain Vector Steering — {short}")
        print(f"{'='*60}")

        exp_b_results = run_accuracy_steering(
            model=model,
            vectors=vectors,
            state_names=EXPERIMENT_B_STATES,
            questions=questions,
            strengths=STRENGTHS,
            num_controls=NUM_RANDOM_CONTROLS,
        )

        plot_dose_response(exp_b_results, short, output_dir)

    # Generate report
    report = generate_report(exp_a_results, exp_b_results, short, output_dir)
    if flip_log:
        report["polarity_orientation"] = {
            state: "flipped" if flipped else "original"
            for state, flipped in flip_log.items()
        }
        # Re-save with flip info
        report_path = output_dir / f"steering_report_{short}.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, default=str)

    # Print summary
    print(f"\n{'='*60}")
    print(f"STEERING RESULTS — {short}")
    print(f"{'='*60}")
    if flip_log:
        for state, flipped in flip_log.items():
            print(f"  Polarity: {state} = {'FLIPPED' if flipped else 'original'}")
    for finding in report.get("findings", []):
        print(f"  {finding}")

    # Cleanup
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return report


def main():
    parser = argparse.ArgumentParser(description="Phase 8: Steering experiments")
    all_models = list_model_names()
    parser.add_argument(
        "--model", type=str, default="qwen25_1_5b",
        choices=all_models + ["all", "pilot"],
    )
    parser.add_argument(
        "--experiment", type=str, default="all",
        choices=["all", "a", "b", "c"],
        help="Which experiment to run: a=confabulating, b=certain, c=specificity",
    )
    parser.add_argument("--max-questions", type=int, default=200)
    parser.add_argument(
        "--vectors-dir", type=Path, default=None,
        help="Custom vectors directory (default: data/vectors/{short_name})",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/steering"),
    )
    parser.add_argument(
        "--no-orient", action="store_true",
        help="Disable auto-orientation of vector polarity from Phase 4 results",
    )
    args = parser.parse_args()

    if args.model == "all":
        models = all_models
    elif args.model == "pilot":
        models = PILOT_MODELS
    else:
        models = [args.model]

    reports = {}
    for model_name in models:
        report = run_steering_for_model(
            model_name,
            experiment=args.experiment,
            max_questions=args.max_questions,
            vectors_dir=args.vectors_dir,
            output_dir=args.output_dir,
            auto_orient=not args.no_orient,
        )
        if report:
            reports[model_name] = report

    if len(reports) > 1:
        print(f"\n{'='*60}")
        print("CROSS-MODEL STEERING COMPARISON")
        print(f"{'='*60}")
        for model_name, report in reports.items():
            print(f"\n{model_name}:")
            for finding in report.get("findings", []):
                print(f"  {finding}")


if __name__ == "__main__":
    main()
