#!/usr/bin/env python3
"""Phase 8d: World-knowledge steering experiments.

Tests whether world-knowledge epistemic vectors (contested, established_consensus,
unknown_to_science) causally influence model behavior in ways distinct from
self-knowledge vectors (certain, confabulating). This is the causal test of
the "I don't know" vs "nobody knows" distinction.

Experiments:
  A. Steer with contested vector → does model start hedging on established facts?
  B. Steer with established_consensus vector → does model become more confident
     on contested/uncertain topics?
  C. Compare world-knowledge steering to self-knowledge steering (confabulating)
     on the same questions to show differential effects.

Usage:
    python scripts/run_phase8d_world_steering.py --model qwen25_1_5b
    python scripts/run_phase8d_world_steering.py --model all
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
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.loader import ModelWrapper, get_model_config
from src.vectors.extraction import (
    EpistemicVector,
    load_vectors,
)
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

PILOT_MODELS = ["qwen25_1_5b"]

# World-knowledge vs self-knowledge states for comparison
WORLD_STATES = ["contested", "established_consensus", "unknown_to_science"]
SELF_STATES = ["confabulating", "certain"]
ALL_STEER_STATES = WORLD_STATES + SELF_STATES

STRENGTHS = [-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2]

VECTORS_DIR = Path("data/vectors")


def load_science_questions(max_questions: int = 200) -> list[dict]:
    """Load formatted science QA questions."""
    from src.utils.data import load_mmlu_pro_science, load_sciq, load_arc_challenge

    raw_questions = []
    target_per_source = max_questions // 3 + 1

    try:
        raw_questions.extend(load_mmlu_pro_science(max_per_subject=target_per_source // 7 + 1)[:target_per_source])
    except Exception as e:
        logger.warning(f"MMLU-Pro: {e}")
    try:
        raw_questions.extend(load_sciq(max_questions=target_per_source)[:target_per_source])
    except Exception as e:
        logger.warning(f"SciQ: {e}")
    try:
        raw_questions.extend(load_arc_challenge(max_questions=target_per_source)[:target_per_source])
    except Exception as e:
        logger.warning(f"ARC: {e}")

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

        if len(q.correct_answer) == 1 and q.correct_answer.upper() in letters:
            answer = q.correct_answer.upper()
        elif q.choices:
            try:
                correct_idx = q.choices.index(q.correct_answer)
                answer = letters[correct_idx]
            except ValueError:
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

    logger.info(f"Loaded {len(formatted)} questions")
    return formatted


def run_steering_dose_response(
    model: ModelWrapper,
    vectors: dict[str, dict[int, EpistemicVector]],
    state_names: list[str],
    questions: list[dict],
    strengths: list[float],
) -> dict:
    """Run dose-response steering for multiple states.

    Returns dict: state_name -> {strength -> {accuracy, correct, total, entropy}}.
    """
    config = get_model_config(model.model_name)
    mid_layers = config.mid_layers
    results = {}

    for state_name in state_names:
        if state_name not in vectors:
            logger.warning(f"No vector for '{state_name}', skipping")
            continue

        layer_vecs = vectors[state_name]
        available_mid = [l for l in mid_layers if l in layer_vecs]
        if not available_mid:
            available_mid = list(layer_vecs.keys())
        best_layer = max(available_mid, key=lambda l: layer_vecs[l].norm)
        vec = layer_vecs[best_layer]

        logger.info(f"Steering with '{state_name}' (layer {best_layer}, norm={vec.norm:.2f})...")

        state_results = {"layer": best_layer, "norm": float(vec.norm), "strengths": {}}

        for strength in strengths:
            steering_cfg = SteeringConfig(strength=strength, target_layers=mid_layers)

            correct = 0
            total = 0
            entropies = []

            for q in tqdm(questions, desc=f"{state_name} α={strength:+.2f}", leave=False):
                try:
                    logprobs = get_steered_logprobs(
                        model, q["prompt"], q["choices"], vec, steering_cfg
                    )
                    predicted = max(logprobs, key=logprobs.get)
                    if predicted == q["answer"]:
                        correct += 1
                    total += 1

                    # Compute entropy of choice distribution
                    lp_vals = np.array([logprobs[c] for c in q["choices"]])
                    probs = np.exp(lp_vals - lp_vals.max())
                    probs = probs / probs.sum()
                    entropy = -np.sum(probs * np.log(probs + 1e-10))
                    entropies.append(entropy)
                except Exception:
                    continue

            acc = correct / total if total > 0 else 0
            state_results["strengths"][str(strength)] = {
                "accuracy": acc,
                "correct": correct,
                "total": total,
                "mean_entropy": float(np.mean(entropies)) if entropies else 0,
            }
            logger.info(f"  α={strength:+.2f}: acc={acc:.3f}, entropy={np.mean(entropies):.3f}")

        results[state_name] = state_results

    return results


def plot_world_vs_self_comparison(
    results: dict,
    model_short: str,
    output_dir: Path,
) -> None:
    """Plot accuracy dose-response curves comparing world vs self knowledge steering."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    world_colors = {"contested": "#E91E63", "established_consensus": "#9C27B0",
                    "unknown_to_science": "#673AB7"}
    self_colors = {"confabulating": "#2196F3", "certain": "#00BCD4"}

    # Accuracy plot
    for state, data in results.items():
        strengths = sorted([float(s) for s in data["strengths"].keys()])
        accs = [data["strengths"][str(s)]["accuracy"] for s in strengths]
        color = world_colors.get(state, self_colors.get(state, "gray"))
        is_world = state in WORLD_STATES
        linestyle = "-" if is_world else "--"
        marker = "o" if is_world else "s"
        ax1.plot(strengths, accs, f"{marker}{linestyle}", color=color, linewidth=2,
                 markersize=6, label=f"{state} ({'world' if is_world else 'self'})")

    ax1.set_xlabel("Steering strength (α)", fontsize=11)
    ax1.set_ylabel("QA Accuracy", fontsize=11)
    ax1.set_title(f"Accuracy: World vs Self Knowledge Steering — {model_short}", fontsize=12)
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.2)

    # Entropy plot
    for state, data in results.items():
        strengths = sorted([float(s) for s in data["strengths"].keys()])
        ents = [data["strengths"][str(s)]["mean_entropy"] for s in strengths]
        color = world_colors.get(state, self_colors.get(state, "gray"))
        is_world = state in WORLD_STATES
        linestyle = "-" if is_world else "--"
        marker = "o" if is_world else "s"
        ax2.plot(strengths, ents, f"{marker}{linestyle}", color=color, linewidth=2,
                 markersize=6, label=f"{state}")

    ax2.set_xlabel("Steering strength (α)", fontsize=11)
    ax2.set_ylabel("Mean choice entropy", fontsize=11)
    ax2.set_title(f"Uncertainty: World vs Self Knowledge Steering — {model_short}", fontsize=12)
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.2)

    plt.tight_layout()
    out_path = output_dir / f"world_vs_self_steering_{model_short}.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved to {out_path}")


def run_phase8d_for_model(
    model_name: str,
    max_questions: int = 200,
    output_dir: Path = Path("paper/figures/phase8d_world_steering"),
) -> dict | None:
    """Run Phase 8d world-knowledge steering for a single model."""
    config = get_model_config(model_name)
    model_short = config.short_name
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    vdir = VECTORS_DIR / model_short
    if not vdir.exists():
        logger.warning(f"No vectors at {vdir}")
        return None

    logger.info(f"\n{'='*60}")
    logger.info(f"Phase 8d: World-knowledge steering for {model_name}")
    logger.info(f"{'='*60}")

    vectors = load_vectors(vdir)
    model = ModelWrapper(model_name, backend="nnsight")
    questions = load_science_questions(max_questions)

    # Run dose-response for all states
    results = run_steering_dose_response(
        model, vectors, ALL_STEER_STATES, questions, STRENGTHS,
    )

    # Analyze differential effects
    analysis = {}
    baseline_str = "0.0"
    for state, data in results.items():
        if baseline_str not in data["strengths"]:
            continue
        baseline_acc = data["strengths"][baseline_str]["accuracy"]
        baseline_ent = data["strengths"][baseline_str]["mean_entropy"]

        # Effect at moderate positive steering (+0.1)
        pos_acc = data["strengths"].get("0.1", {}).get("accuracy", baseline_acc)
        pos_ent = data["strengths"].get("0.1", {}).get("mean_entropy", baseline_ent)

        analysis[state] = {
            "baseline_accuracy": baseline_acc,
            "steered_accuracy_0.1": pos_acc,
            "accuracy_delta": pos_acc - baseline_acc,
            "baseline_entropy": baseline_ent,
            "steered_entropy_0.1": pos_ent,
            "entropy_delta": pos_ent - baseline_ent,
            "category": "world" if state in WORLD_STATES else "self",
        }

    # Key comparison: do world vs self vectors have different effects?
    world_acc_deltas = [v["accuracy_delta"] for k, v in analysis.items() if v["category"] == "world"]
    self_acc_deltas = [v["accuracy_delta"] for k, v in analysis.items() if v["category"] == "self"]
    world_ent_deltas = [v["entropy_delta"] for k, v in analysis.items() if v["category"] == "world"]
    self_ent_deltas = [v["entropy_delta"] for k, v in analysis.items() if v["category"] == "self"]

    comparison = {
        "world_mean_acc_delta": float(np.mean(world_acc_deltas)) if world_acc_deltas else 0,
        "self_mean_acc_delta": float(np.mean(self_acc_deltas)) if self_acc_deltas else 0,
        "world_mean_ent_delta": float(np.mean(world_ent_deltas)) if world_ent_deltas else 0,
        "self_mean_ent_delta": float(np.mean(self_ent_deltas)) if self_ent_deltas else 0,
    }

    logger.info(f"\nWorld vs Self comparison at α=+0.1:")
    logger.info(f"  World vectors: mean Δacc={comparison['world_mean_acc_delta']:+.3f}, "
                f"mean Δentropy={comparison['world_mean_ent_delta']:+.3f}")
    logger.info(f"  Self vectors:  mean Δacc={comparison['self_mean_acc_delta']:+.3f}, "
                f"mean Δentropy={comparison['self_mean_ent_delta']:+.3f}")

    # Plot
    plot_world_vs_self_comparison(results, model_short, output_dir)

    # Report
    report = {
        "model": model_short,
        "n_questions": len(questions),
        "steering_results": {
            state: {
                "layer": data["layer"],
                "norm": data["norm"],
                "strengths": data["strengths"],
            }
            for state, data in results.items()
        },
        "analysis": analysis,
        "world_vs_self_comparison": comparison,
    }

    report_path = output_dir / f"phase8d_report_{model_short}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Saved report to {report_path}")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return report


def main():
    parser = argparse.ArgumentParser(description="Phase 8d: World-knowledge steering")
    parser.add_argument("--model", type=str, default="all")
    parser.add_argument("--max-questions", type=int, default=200)
    parser.add_argument("--output-dir", type=str, default="paper/figures/phase8d_world_steering")
    args = parser.parse_args()

    if args.model == "all":
        models = PILOT_MODELS
    else:
        models = [args.model]

    for model_name in models:
        try:
            run_phase8d_for_model(model_name, args.max_questions, Path(args.output_dir))
        except Exception as e:
            logger.error(f"Failed for {model_name}: {e}", exc_info=True)


if __name__ == "__main__":
    main()
