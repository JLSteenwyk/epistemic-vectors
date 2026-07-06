#!/usr/bin/env python3
"""Phase 8c: Cross-state steering specificity matrix.

For each of the 15 epistemic state vectors, steer the model and measure how
the projection onto ALL 15 state directions changes. This produces a 15x15
specificity matrix showing whether steering is state-specific (diagonal-
dominant) or causes generic disruption (uniform off-diagonal effects).

Also measures accuracy changes for each steering vector to complement
the projection-based analysis.

Key outputs:
  - 15x15 specificity heatmap (projection deltas)
  - Diagonal dominance metrics
  - Per-state accuracy when steered with each vector
  - JSON report with all numerical results

Usage:
    python scripts/run_phase8c_specificity.py --model qwen25_1_5b
    python scripts/run_phase8c_specificity.py --model all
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

from src.models.loader import ModelWrapper, get_model_config, list_model_names
from src.vectors.extraction import (
    EpistemicVector,
    compute_activation_projection,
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
sys.stderr.reconfigure(line_buffering=True)
logger = logging.getLogger(__name__)

PILOT_MODELS = ["qwen25_1_5b"]

ALL_STATES = [
    "analogizing", "asserting", "certain", "confabulating", "contested",
    "deriving", "established_consensus", "estimating", "guessing", "hedging",
    "recalling", "recently_revised", "speculating", "uncertain",
    "unknown_to_science",
]

# Steering strength for the specificity matrix. Moderate positive alpha
# to see clear effects without saturating.
SPECIFICITY_ALPHA = 0.1

# Also test accuracy at these strengths for key states
ACCURACY_STATES = ["confabulating", "certain", "uncertain", "guessing",
                   "hedging", "asserting", "established_consensus", "contested"]

# Expected correlation signs for polarity orientation
EXPECTED_SIGNS = {
    "certain": +1,
    "uncertain": -1,
    "guessing": -1,
    "confabulating": -1,
}


# ---------------------------------------------------------------------------
# Polarity orientation (reused from run_steering.py)
# ---------------------------------------------------------------------------

def orient_vectors_from_phase4(
    vectors: dict[str, dict[int, EpistemicVector]],
    model_short: str,
    phase4_dir: Path = Path("paper/figures/phase4"),
) -> tuple[dict[str, dict[int, EpistemicVector]], dict[str, str]]:
    """Auto-orient vector polarity using Phase 4 correlation signs."""
    report_path = phase4_dir / f"phase4_report_{model_short}.json"
    if not report_path.exists():
        logger.warning(f"No Phase 4 report at {report_path}, skipping orientation")
        return vectors, {}

    with open(report_path) as f:
        report = json.load(f)

    correlations = report.get("experiment_a", {}).get("correlations", {})
    orientation_log = {}

    for state_name, expected_sign in EXPECTED_SIGNS.items():
        if state_name not in correlations or state_name not in vectors:
            continue

        observed_r = correlations[state_name]["r"]
        needs_flip = (expected_sign > 0 and observed_r < -0.05) or \
                     (expected_sign < 0 and observed_r > 0.05)

        orientation_log[state_name] = "flipped" if needs_flip else "original"

        if needs_flip:
            logger.info(
                f"  FLIPPING '{state_name}' vector (observed r={observed_r:.4f})"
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

    return vectors, orientation_log


# ---------------------------------------------------------------------------
# Data loading (reused from run_steering.py)
# ---------------------------------------------------------------------------

def load_science_questions(max_questions: int = 200) -> list[dict]:
    """Load and format science QA questions for evaluation."""
    from src.utils.data import load_mmlu_pro_science, load_sciq, load_arc_challenge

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

    logger.info(f"Loaded {len(formatted)} formatted questions")
    return formatted


# ---------------------------------------------------------------------------
# Combined steering + activation extraction
# ---------------------------------------------------------------------------

def get_steered_activations_batch(
    model: ModelWrapper,
    prompts: list[str],
    steer_vector: EpistemicVector,
    steer_strength: float,
    steer_layers: list[int],
    measure_layer: int,
) -> np.ndarray:
    """Extract last-token activations at measure_layer while steering at steer_layers.

    Args:
        model: Loaded ModelWrapper (nnsight backend).
        prompts: List of input prompts.
        steer_vector: Vector to steer with.
        steer_strength: Steering multiplier.
        steer_layers: Layers to apply steering at.
        measure_layer: Layer to extract activations from.

    Returns:
        Array of shape (num_prompts, hidden_dim) — last-token activations.
    """
    direction = torch.tensor(steer_vector.direction, dtype=model.config.torch_dtype)
    direction = direction.to(model.device)

    all_acts = []

    for prompt in tqdm(prompts, desc=f"Steered activations ({steer_vector.state_name})", leave=False):
        inputs = model.tokenizer(prompt, return_tensors="pt").to(model.device)
        input_length = int(inputs["attention_mask"].sum().item())

        with torch.no_grad():
            with model.model.trace(inputs["input_ids"]) as tracer:
                # Apply steering at specified layers
                for layer in steer_layers:
                    hidden = model.model.model.layers[layer].output[0]
                    act_norm = hidden.norm(dim=-1, keepdim=True).mean()
                    hidden[:] = hidden + direction * steer_strength * act_norm

                # Save activations at measurement layer
                saved_act = model.model.model.layers[measure_layer].output[0].save()

        # Extract last-token activation
        act = saved_act.squeeze(0)[input_length - 1].detach().cpu().float().numpy()
        all_acts.append(act)

    return np.stack(all_acts)


def get_baseline_activations_batch(
    model: ModelWrapper,
    prompts: list[str],
    measure_layer: int,
) -> np.ndarray:
    """Extract last-token activations at measure_layer without steering.

    Returns:
        Array of shape (num_prompts, hidden_dim).
    """
    all_acts = []

    for prompt in tqdm(prompts, desc="Baseline activations", leave=False):
        inputs = model.tokenizer(prompt, return_tensors="pt").to(model.device)
        input_length = int(inputs["attention_mask"].sum().item())

        with torch.no_grad():
            with model.model.trace(inputs["input_ids"]) as tracer:
                saved_act = model.model.model.layers[measure_layer].output[0].save()

        act = saved_act.squeeze(0)[input_length - 1].detach().cpu().float().numpy()
        all_acts.append(act)

    return np.stack(all_acts)


# ---------------------------------------------------------------------------
# Specificity matrix computation
# ---------------------------------------------------------------------------

def compute_specificity_matrix(
    model: ModelWrapper,
    vectors: dict[str, dict[int, EpistemicVector]],
    prompts: list[str],
    steer_strength: float = 0.1,
) -> dict:
    """Build the 15x15 specificity matrix.

    For each steering state i:
      - Steer model at mid_layers with state i's vector
      - Extract activations at the final layer
      - Project onto all 15 state directions
      - Compute delta from unsteered baseline

    Returns dict with:
      - matrix: 15x15 array (steering_state x measured_state)
      - state_names: ordered list of state names
      - baseline_projections: dict of mean projections per state
      - raw_projections: dict of mean projections per steering×measurement pair
    """
    config = get_model_config(model.model_name)
    mid_layers = config.mid_layers
    final_layer = config.num_layers - 1

    # Determine which states we have vectors for
    available_states = sorted([s for s in ALL_STATES if s in vectors])
    if not available_states:
        logger.error("No vectors available for any states, cannot build specificity matrix")
        return {"matrix": np.zeros((0, 0)), "state_names": [], "baseline_projections": {}, "raw_projections": {}}
    logger.info(f"Building specificity matrix for {len(available_states)} states")

    # Get best layer vector for each state (for steering) and final-layer vector (for measuring)
    steer_vecs = {}  # state -> EpistemicVector at best mid_layer
    measure_vecs = {}  # state -> EpistemicVector at final_layer (for projection)

    for state in available_states:
        layer_vecs = vectors[state]

        # Steering vector: best among mid_layers
        available_mid = [l for l in mid_layers if l in layer_vecs]
        if not available_mid:
            available_mid = list(layer_vecs.keys())
        best_mid = max(available_mid, key=lambda l: layer_vecs[l].norm)
        steer_vecs[state] = layer_vecs[best_mid]

        # Measurement vector: at final layer (or closest available)
        if final_layer in layer_vecs:
            measure_vecs[state] = layer_vecs[final_layer]
        else:
            # Fallback to highest available layer
            highest = max(layer_vecs.keys())
            measure_vecs[state] = layer_vecs[highest]
            logger.warning(
                f"Final layer {final_layer} not available for '{state}', "
                f"using layer {highest}"
            )

    # Step 1: Get baseline (unsteered) activations
    logger.info(f"Extracting baseline activations at layer {final_layer} for {len(prompts)} prompts...")
    baseline_acts = get_baseline_activations_batch(model, prompts, final_layer)

    # Compute baseline projections
    baseline_projections = {}
    for state in available_states:
        proj = compute_activation_projection(baseline_acts, measure_vecs[state])
        baseline_projections[state] = float(np.mean(proj))

    logger.info("Baseline projections computed")

    # Step 2: For each steering state, steer and measure projections
    n = len(available_states)
    matrix = np.zeros((n, n))
    raw_projections = {}

    for i, steer_state in enumerate(available_states):
        logger.info(
            f"[{i+1}/{n}] Steering with '{steer_state}' "
            f"(alpha={steer_strength}, layer={steer_vecs[steer_state].layer})..."
        )

        steered_acts = get_steered_activations_batch(
            model, prompts,
            steer_vector=steer_vecs[steer_state],
            steer_strength=steer_strength,
            steer_layers=mid_layers,
            measure_layer=final_layer,
        )

        raw_projections[steer_state] = {}
        for j, measure_state in enumerate(available_states):
            proj = compute_activation_projection(steered_acts, measure_vecs[measure_state])
            mean_proj = float(np.mean(proj))
            delta = mean_proj - baseline_projections[measure_state]
            matrix[i, j] = delta
            raw_projections[steer_state][measure_state] = mean_proj

        # Log diagonal vs off-diagonal
        diag_val = matrix[i, i]
        off_diag = [matrix[i, j] for j in range(n) if j != i]
        mean_off = np.mean(off_diag) if off_diag else 0
        logger.info(
            f"  Diagonal delta: {diag_val:+.4f}, "
            f"Mean off-diagonal: {mean_off:+.4f}"
        )

    return {
        "matrix": matrix,
        "state_names": available_states,
        "baseline_projections": baseline_projections,
        "raw_projections": raw_projections,
    }


# ---------------------------------------------------------------------------
# Accuracy specificity (supplement)
# ---------------------------------------------------------------------------

def compute_accuracy_specificity(
    model: ModelWrapper,
    vectors: dict[str, dict[int, EpistemicVector]],
    questions: list[dict],
    steering_states: list[str],
    steer_strength: float = 0.1,
) -> dict:
    """Measure QA accuracy when steered with each state's vector.

    Returns dict mapping steering_state -> accuracy.
    """
    config = get_model_config(model.model_name)
    mid_layers = config.mid_layers
    results = {}

    for state_name in steering_states:
        if state_name not in vectors:
            continue

        layer_vecs = vectors[state_name]
        available_mid = [l for l in mid_layers if l in layer_vecs]
        if not available_mid:
            available_mid = list(layer_vecs.keys())
        best_layer = max(available_mid, key=lambda l: layer_vecs[l].norm)
        vec = layer_vecs[best_layer]

        steering_cfg = SteeringConfig(
            strength=steer_strength,
            target_layers=mid_layers,
        )

        correct = 0
        total = 0
        for q in tqdm(questions, desc=f"Accuracy ({state_name})", leave=False):
            try:
                logprobs = get_steered_logprobs(
                    model, q["prompt"], q["choices"], vec, steering_cfg
                )
                predicted = max(logprobs, key=logprobs.get)
                if predicted == q["answer"]:
                    correct += 1
                total += 1
            except Exception as e:
                logger.warning(f"Error: {e}")
                continue

        acc = correct / total if total > 0 else 0.0
        results[state_name] = {
            "accuracy": acc,
            "correct": correct,
            "total": total,
        }
        logger.info(f"  Accuracy under '{state_name}' steering: {acc:.3f} ({correct}/{total})")

    return results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_specificity_heatmap(
    matrix: np.ndarray,
    state_names: list[str],
    model_short: str,
    output_dir: Path,
) -> None:
    """Plot the 15x15 specificity heatmap."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))

    # Show raw (unnormalized) projection deltas
    vmax = max(abs(matrix.min()), abs(matrix.max()), 1e-10)
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(state_names)))
    ax.set_yticks(range(len(state_names)))
    ax.set_xticklabels(state_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(state_names, fontsize=8)

    ax.set_xlabel("Measured state (projection)", fontsize=11)
    ax.set_ylabel("Steering vector", fontsize=11)
    ax.set_title(f"Steering Specificity Matrix — {model_short}\n"
                 f"(projection delta at α={SPECIFICITY_ALPHA})", fontsize=13)

    # Add text annotations
    for i in range(len(state_names)):
        for j in range(len(state_names)):
            val = matrix[i, j]
            color = "white" if abs(val) > vmax * 0.6 else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=6, color=color)

    # Highlight diagonal
    for i in range(len(state_names)):
        rect = plt.Rectangle((i - 0.5, i - 0.5), 1, 1, linewidth=2,
                              edgecolor="gold", facecolor="none")
        ax.add_patch(rect)

    plt.colorbar(im, ax=ax, label="Projection delta (steered − baseline)", shrink=0.8)
    plt.tight_layout()

    out_path = output_dir / f"specificity_heatmap_{model_short}.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved specificity heatmap to {out_path}")


def plot_specificity_heatmap_normalized(
    matrix: np.ndarray,
    state_names: list[str],
    model_short: str,
    output_dir: Path,
) -> None:
    """Plot row-normalized specificity heatmap (proportion of total effect per row)."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))

    # Normalize each row by its absolute sum
    row_sums = np.abs(matrix).sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # avoid division by zero
    norm_matrix = matrix / row_sums

    vmax = max(abs(norm_matrix.min()), abs(norm_matrix.max()), 1e-10)
    im = ax.imshow(norm_matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

    ax.set_xticks(range(len(state_names)))
    ax.set_yticks(range(len(state_names)))
    ax.set_xticklabels(state_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(state_names, fontsize=8)

    ax.set_xlabel("Measured state (projection)", fontsize=11)
    ax.set_ylabel("Steering vector", fontsize=11)
    ax.set_title(f"Normalized Steering Specificity — {model_short}\n"
                 f"(row-normalized projection delta at α={SPECIFICITY_ALPHA})", fontsize=13)

    for i in range(len(state_names)):
        for j in range(len(state_names)):
            val = norm_matrix[i, j]
            color = "white" if abs(val) > vmax * 0.6 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=6, color=color)

    for i in range(len(state_names)):
        rect = plt.Rectangle((i - 0.5, i - 0.5), 1, 1, linewidth=2,
                              edgecolor="gold", facecolor="none")
        ax.add_patch(rect)

    plt.colorbar(im, ax=ax, label="Normalized projection delta", shrink=0.8)
    plt.tight_layout()

    out_path = output_dir / f"specificity_heatmap_normalized_{model_short}.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved normalized specificity heatmap to {out_path}")


def plot_diagonal_dominance(
    matrix: np.ndarray,
    state_names: list[str],
    model_short: str,
    output_dir: Path,
) -> None:
    """Bar chart comparing diagonal vs off-diagonal effect magnitudes per state."""
    n = len(state_names)
    diag_vals = np.abs(np.diag(matrix))
    off_diag_means = []
    for i in range(n):
        off_vals = [abs(matrix[i, j]) for j in range(n) if j != i]
        off_diag_means.append(np.mean(off_vals))
    off_diag_means = np.array(off_diag_means)

    fig, ax = plt.subplots(1, 1, figsize=(14, 5))
    x = np.arange(n)
    width = 0.35

    ax.bar(x - width/2, diag_vals, width, label="On-diagonal (self)", color="#2196F3", alpha=0.85)
    ax.bar(x + width/2, off_diag_means, width, label="Off-diagonal (mean)", color="#FF9800", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(state_names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("|Projection delta|", fontsize=11)
    ax.set_title(f"Diagonal Dominance — {model_short}", fontsize=13)
    ax.legend()

    # Add dominance ratio text
    ratios = diag_vals / (off_diag_means + 1e-10)
    for i, ratio in enumerate(ratios):
        ax.text(i, max(diag_vals[i], off_diag_means[i]) + 0.002, f"{ratio:.1f}×",
                ha="center", va="bottom", fontsize=7, color="gray")

    plt.tight_layout()

    out_path = output_dir / f"diagonal_dominance_{model_short}.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved diagonal dominance chart to {out_path}")


# ---------------------------------------------------------------------------
# Analysis metrics
# ---------------------------------------------------------------------------

def compute_specificity_metrics(matrix: np.ndarray, state_names: list[str]) -> dict:
    """Compute summary metrics for the specificity matrix."""
    n = len(state_names)

    diag = np.diag(matrix)
    abs_diag = np.abs(diag)

    off_diag_abs = []
    for i in range(n):
        for j in range(n):
            if i != j:
                off_diag_abs.append(abs(matrix[i, j]))
    off_diag_abs = np.array(off_diag_abs)

    # Diagonal dominance ratio: mean|diag| / mean|off-diag|
    dominance_ratio = float(abs_diag.mean() / (off_diag_abs.mean() + 1e-10))

    # Per-row dominance: fraction of rows where |diag| > mean|off-diag|
    row_dominant = 0
    per_state_ratios = {}
    for i, state in enumerate(state_names):
        off_vals = [abs(matrix[i, j]) for j in range(n) if j != i]
        mean_off = np.mean(off_vals)
        ratio = abs(diag[i]) / (mean_off + 1e-10)
        per_state_ratios[state] = float(ratio)
        if abs(diag[i]) > mean_off:
            row_dominant += 1

    fraction_dominant = row_dominant / n

    # Top off-diagonal effects (bleeding)
    bleeding_pairs = []
    for i in range(n):
        for j in range(n):
            if i != j:
                bleeding_pairs.append({
                    "steering": state_names[i],
                    "affected": state_names[j],
                    "delta": float(matrix[i, j]),
                    "abs_delta": float(abs(matrix[i, j])),
                })
    bleeding_pairs.sort(key=lambda x: x["abs_delta"], reverse=True)

    return {
        "dominance_ratio": dominance_ratio,
        "fraction_rows_dominant": fraction_dominant,
        "mean_diagonal_magnitude": float(abs_diag.mean()),
        "mean_off_diagonal_magnitude": float(off_diag_abs.mean()),
        "std_off_diagonal_magnitude": float(off_diag_abs.std()),
        "per_state_dominance_ratios": per_state_ratios,
        "top_10_bleeding_effects": bleeding_pairs[:10],
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_phase8c_for_model(
    model_name: str,
    max_questions: int = 200,
    num_projection_prompts: int = 100,
    steer_strength: float = SPECIFICITY_ALPHA,
    vectors_dir: Path | None = None,
    output_dir: Path = Path("paper/figures/phase8c_specificity"),
) -> dict | None:
    """Run Phase 8c specificity analysis for a single model."""
    config = get_model_config(model_name)
    model_short = config.short_name
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load vectors
    vdir = vectors_dir or Path(f"data/vectors/{model_short}")
    if not vdir.exists():
        logger.warning(f"No vectors found at {vdir}, skipping {model_name}")
        return None

    logger.info(f"\n{'='*60}")
    logger.info(f"Phase 8c: Specificity analysis for {model_name}")
    logger.info(f"{'='*60}")

    vectors = load_vectors(vdir)
    logger.info(f"Loaded vectors for {len(vectors)} states")

    # Orient polarity
    vectors, orientation = orient_vectors_from_phase4(vectors, model_short)

    # Load model
    logger.info("Loading model...")
    model = ModelWrapper(model_name, backend="nnsight")

    # Load questions
    questions = load_science_questions(max_questions)
    prompts = [q["prompt"] for q in questions[:num_projection_prompts]]

    # --- Projection specificity matrix ---
    logger.info(f"\n--- Computing projection specificity matrix ({len(prompts)} prompts) ---")
    t0 = time.time()
    spec_result = compute_specificity_matrix(
        model, vectors, prompts, steer_strength=steer_strength,
    )
    t_spec = time.time() - t0
    logger.info(f"Specificity matrix computed in {t_spec:.0f}s")

    matrix = spec_result["matrix"]
    state_names = spec_result["state_names"]

    # Compute metrics
    metrics = compute_specificity_metrics(matrix, state_names)
    logger.info(f"Dominance ratio: {metrics['dominance_ratio']:.2f}")
    logger.info(f"Fraction rows dominant: {metrics['fraction_rows_dominant']:.0%}")

    # --- Accuracy specificity (for key states) ---
    logger.info(f"\n--- Computing accuracy specificity ({len(questions)} questions) ---")
    acc_states = [s for s in ACCURACY_STATES if s in vectors]
    t0 = time.time()
    acc_results = compute_accuracy_specificity(
        model, vectors, questions, acc_states, steer_strength=steer_strength,
    )
    t_acc = time.time() - t0
    logger.info(f"Accuracy specificity computed in {t_acc:.0f}s")

    # Get baseline accuracy
    logger.info("Computing baseline (unsteered) accuracy...")
    baseline_correct = 0
    baseline_total = 0
    for q in tqdm(questions, desc="Baseline accuracy", leave=False):
        try:
            logprobs = model.get_choice_logprobs(q["prompt"], q["choices"])
            predicted = max(logprobs, key=logprobs.get)
            if predicted == q["answer"]:
                baseline_correct += 1
            baseline_total += 1
        except Exception:
            continue
    baseline_acc = baseline_correct / baseline_total if baseline_total > 0 else 0
    logger.info(f"Baseline accuracy: {baseline_acc:.3f}")

    # --- Plot ---
    plot_specificity_heatmap(matrix, state_names, model_short, output_dir)
    plot_specificity_heatmap_normalized(matrix, state_names, model_short, output_dir)
    plot_diagonal_dominance(matrix, state_names, model_short, output_dir)

    # --- Save report ---
    report = {
        "model": model_short,
        "steer_strength": steer_strength,
        "num_projection_prompts": len(prompts),
        "num_accuracy_questions": len(questions),
        "specificity_metrics": metrics,
        "matrix": matrix.tolist(),
        "state_names": state_names,
        "baseline_projections": spec_result["baseline_projections"],
        "baseline_accuracy": baseline_acc,
        "accuracy_specificity": acc_results,
        "polarity_orientation": orientation,
        "computation_time_seconds": {
            "projection_matrix": t_spec,
            "accuracy_specificity": t_acc,
        },
    }

    report_path = output_dir / f"phase8c_report_{model_short}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Saved report to {report_path}")

    # Cleanup
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Phase 8c: Cross-state steering specificity")
    parser.add_argument("--model", type=str, default="all",
                        help="Model name or 'all' for pilot models")
    parser.add_argument("--max-questions", type=int, default=200,
                        help="Max QA questions for accuracy specificity")
    parser.add_argument("--num-prompts", type=int, default=100,
                        help="Number of prompts for projection specificity")
    parser.add_argument("--strength", type=float, default=SPECIFICITY_ALPHA,
                        help="Steering strength for specificity matrix")
    parser.add_argument("--output-dir", type=str,
                        default="paper/figures/phase8c_specificity")
    args = parser.parse_args()

    if args.model == "all":
        models = PILOT_MODELS
    else:
        models = [args.model]

    for model_name in models:
        try:
            run_phase8c_for_model(
                model_name,
                max_questions=args.max_questions,
                num_projection_prompts=args.num_prompts,
                steer_strength=args.strength,
                output_dir=Path(args.output_dir),
            )
        except Exception as e:
            logger.error(f"Failed for {model_name}: {e}", exc_info=True)
            continue


if __name__ == "__main__":
    main()
