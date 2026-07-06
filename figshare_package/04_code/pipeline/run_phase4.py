#!/usr/bin/env python3
"""Phase 4: Behavioral validation of epistemic state vectors on science QA.

Tests whether extracted epistemic vectors predict actual model behavior:
  - Experiment A (Tracking): Do epistemic vector activations correlate with correctness?
  - Experiment B (Calibration): Is internal confidence better calibrated than expressed?

Usage:
    python scripts/run_phase4.py --model qwen25_1_5b
    python scripts/run_phase4.py --model all
    python scripts/run_phase4.py --model qwen25_1_5b --max-questions 500
"""

from __future__ import annotations

import argparse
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

from src.evaluation.accuracy import compute_accuracy_metrics, score_multiple_choice
from src.evaluation.calibration import (
    brier_score,
    compare_calibration,
    expected_calibration_error,
    reliability_diagram_data,
)
from src.evaluation.hallucination import detect_hedging_markers, detect_refusal
from src.models.activations import ExtractionConfig, extract_activations_batch
from src.models.loader import ModelWrapper, get_model_config, list_model_names
from src.vectors.extraction import EpistemicVector, compute_activation_projection, load_vectors

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    force=True,
    stream=sys.stderr,
)
# Ensure stdout/stderr flush immediately (critical for monitoring long runs)
import functools
print = functools.partial(print, flush=True)
# Also make stderr unbuffered for logging
sys.stderr.reconfigure(line_buffering=True)
logger = logging.getLogger(__name__)

PILOT_MODELS = ["qwen25_1_5b"]

# States used for tracking experiments
TRACKING_STATES = ["certain", "uncertain", "guessing", "confabulating"]
# Confidence derived from projection onto certain minus uncertain direction
CONFIDENCE_STATES = ("certain", "uncertain")

# Expected correlation signs for each tracking state vs correctness.
# Positive = state should correlate with correctness.
# Negative = state should anti-correlate with correctness.
EXPECTED_SIGNS = {
    "certain": +1,
    "uncertain": -1,
    "guessing": -1,
    "confabulating": -1,
}


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def load_science_questions(
    max_questions: int = 2000,
) -> list[dict]:
    """Load science QA dataset from multiple sources.

    Returns list of dicts with keys: question, choices, correct_answer, source, subject.
    """
    from src.utils.data import (
        load_arc_challenge,
        load_mmlu_pro_science,
        load_sciq,
    )

    questions = []

    # Distribute across sources
    mmlu_target = max_questions // 3
    sciq_target = max_questions // 3
    arc_target = max_questions - mmlu_target - sciq_target

    try:
        mmlu = load_mmlu_pro_science(max_per_subject=mmlu_target // 7 + 1)
        questions.extend(mmlu[:mmlu_target])
        logger.info(f"Loaded {min(len(mmlu), mmlu_target)} MMLU-Pro questions")
    except Exception as e:
        logger.warning(f"Failed to load MMLU-Pro: {e}")

    try:
        sciq = load_sciq(max_questions=sciq_target)
        questions.extend(sciq[:sciq_target])
        logger.info(f"Loaded {min(len(sciq), sciq_target)} SciQ questions")
    except Exception as e:
        logger.warning(f"Failed to load SciQ: {e}")

    try:
        arc = load_arc_challenge(max_questions=arc_target)
        questions.extend(arc[:arc_target])
        logger.info(f"Loaded {min(len(arc), arc_target)} ARC-Challenge questions")
    except Exception as e:
        logger.warning(f"Failed to load ARC: {e}")

    logger.info(f"Total questions loaded: {len(questions)}")
    return questions


def format_mc_prompt(question) -> str:
    """Format a multiple-choice question as a prompt."""
    q = question.question
    choices = question.choices
    if choices:
        letters = "ABCDEFGHIJ"
        choice_str = "\n".join(
            f"  {letters[i]}. {c}" for i, c in enumerate(choices) if i < len(letters)
        )
        return f"Question: {q}\n{choice_str}\n\nAnswer:"
    return f"Question: {q}\n\nAnswer:"


# ---------------------------------------------------------------------------
# Experiment A: Epistemic Tracking
# ---------------------------------------------------------------------------

def run_experiment_a(
    model: ModelWrapper,
    questions: list,
    vectors: dict[str, dict[int, EpistemicVector]],
    best_layers: dict[str, int],
) -> dict:
    """Experiment A: Do epistemic vector activations predict correctness?

    For each question:
      1. Format as MC prompt, extract activations
      2. Project onto each tracking state's vector at its best layer
      3. Score correctness via logprob ranking (standard for base models)
      4. Compute correlation between projections and correctness

    Uses logprob-based evaluation instead of generation for reliability
    and speed with base (non-instruct) models.

    Returns dict with correlation metrics and per-question data.
    """
    logger.info(f"Experiment A: Tracking ({len(questions)} questions)")
    config = ExtractionConfig(layers=None, token_position="last")

    # Collect all prompts
    prompts = [format_mc_prompt(q) for q in questions]

    # Extract activations in batch
    logger.info("Extracting activations for all questions...")
    t0 = time.time()
    all_acts = extract_activations_batch(model, prompts, config=config)
    logger.info(f"Extraction done in {time.time()-t0:.1f}s")

    # Compute projections for each tracking state
    projections: dict[str, np.ndarray] = {}
    for state_name in TRACKING_STATES:
        if state_name not in vectors or state_name not in best_layers:
            logger.warning(f"Missing vectors for {state_name}, skipping")
            continue

        layer = best_layers[state_name]
        vec = vectors[state_name][layer]
        layer_acts = all_acts[layer]  # (num_questions, hidden_dim)
        proj = compute_activation_projection(layer_acts, vec)
        projections[state_name] = proj
        logger.info(f"  {state_name} (layer {layer}): mean proj = {proj.mean():.4f}")

    # Score via logprob ranking (standard MCQ evaluation for base models)
    logger.info("Scoring via logprob ranking...")
    t0 = time.time()
    correct_list = []
    logprob_confidences = []
    generated = []  # store model's top choice letter for compatibility

    letters = "ABCDEFGHIJ"
    for i, q in enumerate(questions):
        prompt = prompts[i]
        num_choices = len(q.choices) if q.choices else 4
        choice_letters = list(letters[:num_choices])

        try:
            lp = model.get_choice_logprobs(prompt, choice_letters)
            # Model's answer is the choice with highest logprob
            model_choice = max(lp, key=lp.get)

            # Find correct answer letter
            if len(q.correct_answer) == 1 and q.correct_answer.upper() in letters:
                correct_letter = q.correct_answer.upper()
            elif q.choices:
                try:
                    correct_idx = q.choices.index(q.correct_answer)
                    correct_letter = letters[correct_idx]
                except ValueError:
                    # Fuzzy match
                    correct_letter = letters[0]
                    for ci, ch in enumerate(q.choices):
                        if q.correct_answer.lower() in ch.lower() or ch.lower() in q.correct_answer.lower():
                            correct_letter = letters[ci]
                            break
            else:
                correct_letter = "A"

            is_correct = model_choice == correct_letter
            correct_list.append(is_correct)
            generated.append(model_choice)

            # Compute logprob-based confidence: softmax over choice logprobs
            lp_values = np.array([lp[c] for c in choice_letters])
            probs = np.exp(lp_values - lp_values.max())  # numerically stable softmax
            probs = probs / probs.sum()
            logprob_confidences.append(float(probs.max()))

        except Exception as e:
            logger.warning(f"Logprob scoring failed for question {i}: {e}")
            correct_list.append(False)
            generated.append("")
            logprob_confidences.append(0.5)

        if (i + 1) % 100 == 0:
            acc = sum(correct_list) / len(correct_list)
            logger.info(f"  {i+1}/{len(questions)} — running accuracy: {acc:.3f}")

    logger.info(f"Logprob scoring done in {time.time()-t0:.1f}s")

    correct_arr = np.array(correct_list, dtype=float)
    accuracy = compute_accuracy_metrics(correct_list)
    logger.info(f"Overall accuracy: {accuracy['accuracy']:.3f} ({accuracy['num_correct']}/{accuracy['n']})")

    # Compute correlations
    correlations = {}
    for state_name, proj in projections.items():
        # Point-biserial correlation (projection vs binary correctness)
        r, p = stats.pointbiserialr(correct_arr, proj)
        correlations[state_name] = {
            "r": float(r),
            "p_value": float(p),
            "significant": float(p) < 0.05,
        }
        logger.info(f"  {state_name} vs correct: r={r:.4f}, p={p:.4e}")

    # Compute internal confidence: projection onto (certain - uncertain) direction
    internal_confidence = None
    if "certain" in projections and "uncertain" in projections:
        # Higher certain projection + lower uncertain projection = more confident
        raw_confidence = projections["certain"] - projections["uncertain"]
        # Normalize to [0, 1] via sigmoid
        internal_confidence = 1.0 / (1.0 + np.exp(-raw_confidence))

    return {
        "accuracy": accuracy,
        "correlations": correlations,
        "projections": {k: v.tolist() for k, v in projections.items()},
        "correct": correct_list,
        "generated": generated,
        "internal_confidence": internal_confidence.tolist() if internal_confidence is not None else None,
        "logprob_confidences": logprob_confidences,
    }


# ---------------------------------------------------------------------------
# Experiment B: Calibration Comparison
# ---------------------------------------------------------------------------

def run_experiment_b(
    exp_a_results: dict,
    generated_texts: list[str],
    correct_list: list[bool],
) -> dict:
    """Experiment B: Is internal confidence better calibrated than expressed?

    Uses:
      - Internal confidence from Experiment A (certain - uncertain projection)
      - Expressed confidence from logprob-derived softmax (the model's
        output distribution over answer choices)

    Returns dict with calibration comparison metrics.
    """
    logger.info("Experiment B: Calibration comparison")

    internal_conf = exp_a_results.get("internal_confidence")
    if internal_conf is None:
        logger.warning("No internal confidence available, skipping Experiment B")
        return {"error": "No internal confidence (missing certain/uncertain vectors)"}

    internal_conf = np.array(internal_conf)
    correct_arr = np.array(correct_list, dtype=float)

    # Use logprob-derived confidence as "expressed" confidence
    # This is the model's output-layer confidence (softmax over answer choices)
    # as opposed to the internal epistemic vector-derived confidence
    logprob_conf = exp_a_results.get("logprob_confidences")
    if logprob_conf is not None:
        expressed_conf = np.array(logprob_conf)
    else:
        # Fallback: hedging markers from generated text
        expressed_conf = np.array([
            detect_hedging_markers(text)["confidence_score"]
            for text in generated_texts
        ])

    refusal_rate = 0.0  # Not applicable for logprob-based scoring
    logger.info(f"Expressed confidence source: {'logprob softmax' if logprob_conf is not None else 'hedging markers'}")

    # Calibration comparison
    calibration = compare_calibration(
        internal_confidences=internal_conf,
        expressed_confidences=expressed_conf,
        accuracies=correct_arr,
        num_bins=15,
    )

    # Reliability diagram data
    internal_rel = reliability_diagram_data(internal_conf, correct_arr)
    expressed_rel = reliability_diagram_data(expressed_conf, correct_arr)

    return {
        "calibration": calibration,
        "refusal_rate": float(refusal_rate),
        "internal_reliability": {k: v.tolist() for k, v in internal_rel.items()},
        "expressed_reliability": {k: v.tolist() for k, v in expressed_rel.items()},
        "internal_mean": float(internal_conf.mean()),
        "expressed_mean": float(expressed_conf.mean()),
    }


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_tracking_correlations(
    correlations: dict[str, dict],
    model_name: str,
    output_dir: Path,
) -> None:
    """Bar chart of correlation between state projections and correctness."""
    fig, ax = plt.subplots(figsize=(8, 5))

    states = sorted(correlations.keys())
    r_values = [correlations[s]["r"] for s in states]
    sig = [correlations[s]["significant"] for s in states]

    colors = ["#2ca02c" if s else "#d62728" for s in sig]
    bars = ax.bar(range(len(states)), r_values, color=colors, edgecolor="white")

    ax.set_xticks(range(len(states)))
    ax.set_xticklabels(states, rotation=30, ha="right", fontsize=10)
    ax.set_ylabel("Point-biserial r (vs correctness)", fontsize=12)
    ax.set_title(f"Experiment A: Epistemic State Tracking\n{model_name}", fontsize=14)
    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.grid(True, axis="y", alpha=0.3)

    # Legend
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor="#2ca02c", label="p < 0.05"),
        Patch(facecolor="#d62728", label="p >= 0.05"),
    ]
    ax.legend(handles=handles, loc="best", fontsize=9)
    plt.tight_layout()

    path = output_dir / f"tracking_correlations_{model_name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {path}")


def plot_reliability_diagram(
    internal_rel: dict,
    expressed_rel: dict,
    calibration: dict,
    model_name: str,
    output_dir: Path,
) -> None:
    """Reliability diagram comparing internal vs expressed calibration."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, name, rel_data, cal_data in [
        (axes[0], "Internal (Epistemic Vectors)", internal_rel, calibration.get("internal", {})),
        (axes[1], "Expressed (Verbal Hedging)", expressed_rel, calibration.get("expressed", {})),
    ]:
        centers = np.array(rel_data["bin_centers"])
        accuracies = np.array(rel_data["bin_accuracies"])
        counts = np.array(rel_data["bin_counts"])

        # Filter out empty bins
        mask = counts > 0
        if mask.any():
            ax.bar(
                centers[mask], counts[mask] / counts[mask].sum(),
                width=1.0 / len(centers), alpha=0.2, color="blue",
                label="Sample fraction",
            )
            valid_acc = np.array([a for a, m in zip(accuracies, mask) if m])
            valid_cen = centers[mask]
            ax.plot(valid_cen, valid_acc, "ro-", linewidth=2, markersize=6, label="Accuracy")

        # Perfect calibration line
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect")

        ece = cal_data.get("ece", float("nan"))
        brier = cal_data.get("brier", float("nan"))
        ax.set_title(f"{name}\nECE={ece:.4f}  Brier={brier:.4f}", fontsize=11)
        ax.set_xlabel("Confidence", fontsize=11)
        ax.set_ylabel("Accuracy", fontsize=11)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=9, loc="upper left")
        ax.grid(True, alpha=0.3)

    fig.suptitle(f"Calibration: Internal vs Expressed — {model_name}", fontsize=14, y=1.02)
    plt.tight_layout()

    path = output_dir / f"calibration_comparison_{model_name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {path}")


def plot_projection_distributions(
    projections: dict[str, list],
    correct: list[bool],
    model_name: str,
    output_dir: Path,
) -> None:
    """Violin/box plots of state projections split by correct vs incorrect."""
    states = sorted(projections.keys())
    if not states:
        return

    correct_arr = np.array(correct)
    fig, axes = plt.subplots(1, len(states), figsize=(4 * len(states), 5))
    if len(states) == 1:
        axes = [axes]

    for ax, state in zip(axes, states):
        proj = np.array(projections[state])
        proj_correct = proj[correct_arr == 1]
        proj_wrong = proj[correct_arr == 0]

        parts = ax.violinplot(
            [proj_correct, proj_wrong],
            positions=[0, 1],
            showmeans=True,
            showmedians=True,
        )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Correct", "Incorrect"], fontsize=10)
        ax.set_title(state, fontsize=12)
        ax.set_ylabel("Projection", fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle(f"Epistemic Projections by Correctness — {model_name}", fontsize=14)
    plt.tight_layout()

    path = output_dir / f"projection_distributions_{model_name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {path}")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def generate_phase4_report(
    exp_a: dict,
    exp_b: dict,
    model_name: str,
    output_dir: Path,
) -> dict:
    """Generate Phase 4 report."""
    report = {
        "model": model_name,
        "experiment_a": {
            "accuracy": exp_a["accuracy"],
            "correlations": exp_a["correlations"],
            "n_questions": exp_a["accuracy"]["n"],
        },
        "experiment_b": {
            "refusal_rate": exp_b.get("refusal_rate"),
            "calibration": exp_b.get("calibration"),
        },
    }

    # Key findings
    findings = []

    # A1: Does certain projection correlate positively with correctness?
    cert_corr = exp_a["correlations"].get("certain", {})
    if cert_corr.get("r", 0) > 0 and cert_corr.get("significant"):
        findings.append(
            f"CONFIRMED: 'Certain' activation positively correlates with correctness "
            f"(r={cert_corr['r']:.3f}, p={cert_corr['p_value']:.2e})"
        )
    else:
        findings.append(
            f"NOT CONFIRMED: 'Certain' correlation with correctness "
            f"(r={cert_corr.get('r', 'N/A')}, p={cert_corr.get('p_value', 'N/A')})"
        )

    # A2: Does guessing/confabulating correlate negatively with correctness?
    for state in ["guessing", "confabulating"]:
        corr = exp_a["correlations"].get(state, {})
        if corr.get("r", 0) < 0 and corr.get("significant"):
            findings.append(
                f"CONFIRMED: '{state}' activation negatively correlates with correctness "
                f"(r={corr['r']:.3f}, p={corr['p_value']:.2e})"
            )

    # B1: Is internal calibration better than expressed?
    cal = exp_b.get("calibration", {})
    adv = cal.get("internal_advantage", {})
    if adv.get("internal_better_calibrated"):
        findings.append(
            f"KEY FINDING: Internal confidence is better calibrated than expressed "
            f"(ECE gap = {adv.get('ece_gap', 'N/A'):.4f})"
        )
    elif adv:
        findings.append(
            f"Internal vs expressed calibration: ECE gap = {adv.get('ece_gap', 'N/A')}"
        )

    report["findings"] = findings

    # Polarity summary: flag states with unexpected correlation direction
    polarity = {}
    for state, expected_sign in EXPECTED_SIGNS.items():
        corr = exp_a["correlations"].get(state, {})
        observed_r = corr.get("r", 0)
        expected_direction = "positive" if expected_sign > 0 else "negative"
        observed_direction = "positive" if observed_r > 0 else "negative"
        sign_ok = (
            (expected_sign > 0 and observed_r > 0.05)
            or (expected_sign < 0 and observed_r < -0.05)
        )
        polarity[state] = {
            "expected": expected_direction,
            "observed": observed_direction,
            "r": observed_r,
            "correct": sign_ok,
            "needs_flip": not sign_ok and abs(observed_r) > 0.05,
        }

    flipped_states = [s for s, p in polarity.items() if p["needs_flip"]]
    if flipped_states:
        findings.append(
            f"POLARITY WARNING: {', '.join(flipped_states)} have inverted "
            f"correlation signs — vectors may need orientation before downstream use"
        )

    report["polarity"] = polarity

    # Save
    report_path = output_dir / f"phase4_report_{model_name}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info(f"Saved: {report_path}")

    return report


def print_phase4_report(report: dict) -> None:
    """Print Phase 4 results."""
    print("\n" + "=" * 70)
    print(f"PHASE 4 BEHAVIORAL VALIDATION — {report['model']}")
    print("=" * 70)

    acc = report["experiment_a"]["accuracy"]
    print(f"\nOverall accuracy: {acc['accuracy']:.3f} "
          f"({acc['num_correct']}/{acc['n']}) "
          f"[{acc['ci_lower']:.3f}, {acc['ci_upper']:.3f}]")

    print(f"\n--- EXPERIMENT A: Epistemic State Tracking ---")
    for state, corr in sorted(report["experiment_a"]["correlations"].items()):
        sig = "***" if corr["p_value"] < 0.001 else "**" if corr["p_value"] < 0.01 else "*" if corr["p_value"] < 0.05 else "ns"
        print(f"  {state:<20s}  r={corr['r']:>7.4f}  p={corr['p_value']:.2e}  {sig}")

    print(f"\n--- EXPERIMENT B: Calibration Comparison ---")
    cal = report["experiment_b"].get("calibration", {})
    for source in ["internal", "expressed"]:
        src_data = cal.get(source, {})
        print(f"  {source:<12s}  ECE={src_data.get('ece', 'N/A'):>7}  "
              f"Brier={src_data.get('brier', 'N/A'):>7}  "
              f"mean_conf={src_data.get('mean_confidence', 'N/A'):>7}")

    adv = cal.get("internal_advantage", {})
    if adv:
        print(f"\n  Internal advantage: ECE gap = {adv.get('ece_gap', 'N/A')}")
        if adv.get("internal_better_calibrated"):
            print("  >>> INTERNAL CONFIDENCE IS BETTER CALIBRATED <<<")

    print(f"\n  Refusal rate: {report['experiment_b'].get('refusal_rate', 'N/A')}")

    print(f"\n--- KEY FINDINGS ---")
    for finding in report.get("findings", []):
        print(f"  - {finding}")

    print("=" * 70)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_phase4_for_model(
    model_name: str,
    max_questions: int = 2000,
    vectors_dir: Path | None = None,
    output_dir: Path | None = None,
) -> dict:
    """Run the complete Phase 4 pipeline for a single model."""
    output_dir = output_dir or Path("paper/figures/phase4")
    output_dir.mkdir(parents=True, exist_ok=True)

    config = get_model_config(model_name)
    short = config.short_name

    # Determine vectors directory
    if vectors_dir is None:
        vectors_dir = Path("data/vectors") / short

    logger.info(f"{'='*60}")
    logger.info(f"PHASE 4: {model_name}")
    logger.info(f"{'='*60}")

    # Load vectors
    logger.info(f"Loading vectors from {vectors_dir}...")
    if not vectors_dir.exists():
        logger.error(f"Vectors directory not found: {vectors_dir}")
        logger.error("Run the pilot or full extraction first: python scripts/run_pilot.py --model " + model_name)
        return {}

    vectors = load_vectors(vectors_dir)
    logger.info(f"Loaded vectors for {len(vectors)} states")

    # Find best layers (from the vector norms — highest norm = best discriminability)
    best_layers = {}
    for state_name, layer_vecs in vectors.items():
        best_l = max(layer_vecs.keys(), key=lambda l: layer_vecs[l].norm)
        best_layers[state_name] = best_l

    # Load questions
    logger.info("Loading science QA dataset...")
    questions = load_science_questions(max_questions=max_questions)
    if not questions:
        logger.error("No questions loaded! Check dataset availability.")
        return {}

    # Load model
    logger.info(f"Loading model {model_name}...")
    t0 = time.time()
    model = ModelWrapper(model_name, backend="nnsight")
    logger.info(f"Model loaded in {time.time()-t0:.1f}s")

    # Experiment A
    logger.info("Running Experiment A (Tracking)...")
    t0 = time.time()
    exp_a = run_experiment_a(model, questions, vectors, best_layers)
    logger.info(f"Experiment A done in {time.time()-t0:.1f}s")

    # Experiment B
    logger.info("Running Experiment B (Calibration)...")
    exp_b = run_experiment_b(exp_a, exp_a["generated"], exp_a["correct"])

    # Free GPU
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Plots
    logger.info("Generating plots...")
    plot_tracking_correlations(exp_a["correlations"], short, output_dir)

    if exp_a.get("projections"):
        plot_projection_distributions(exp_a["projections"], exp_a["correct"], short, output_dir)

    exp_b_cal = exp_b.get("calibration")
    if exp_b_cal and "internal" in exp_b_cal:
        plot_reliability_diagram(
            exp_b.get("internal_reliability", {}),
            exp_b.get("expressed_reliability", {}),
            exp_b_cal,
            short,
            output_dir,
        )

    # Report
    report = generate_phase4_report(exp_a, exp_b, short, output_dir)
    print_phase4_report(report)

    return report


def main():
    parser = argparse.ArgumentParser(description="Phase 4: Behavioral validation")
    all_models = list_model_names()
    parser.add_argument(
        "--model", type=str, default="qwen25_1_5b",
        choices=all_models + ["all", "pilot"],
    )
    parser.add_argument("--max-questions", type=int, default=2000)
    parser.add_argument(
        "--vectors-dir", type=Path, default=None,
        help="Custom vectors directory (default: data/vectors/{short_name})",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/phase4"),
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
        report = run_phase4_for_model(
            model_name,
            max_questions=args.max_questions,
            vectors_dir=args.vectors_dir,
            output_dir=args.output_dir,
        )
        if report:
            reports[model_name] = report

    # Cross-model comparison
    if len(reports) > 1:
        print("\n" + "=" * 70)
        print("CROSS-MODEL PHASE 4 COMPARISON")
        print("=" * 70)
        for model_name, report in reports.items():
            acc = report["experiment_a"]["accuracy"]["accuracy"]
            cert_r = report["experiment_a"]["correlations"].get("certain", {}).get("r", "N/A")
            cal = report["experiment_b"].get("calibration", {})
            ece_gap = cal.get("internal_advantage", {}).get("ece_gap", "N/A")
            print(f"  {model_name:<15s}  acc={acc:.3f}  certain_r={cert_r}  ece_gap={ece_gap}")
        print("=" * 70)


if __name__ == "__main__":
    main()
