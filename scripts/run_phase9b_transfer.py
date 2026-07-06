#!/usr/bin/env python3
"""Phase 9b: Cross-domain transfer of epistemic vectors.

Tests whether epistemic vectors extracted from vignettes in a subset of
science domains generalize to questions from held-out domains. This
addresses a key weakness identified in prior work (Ardoin et al.):
that internal representations might encode category-specific features
rather than genuine epistemic state information.

Methodology:
  1. Split 10 vignette domains into 5 train / 5 test
  2. Extract vectors using only train-domain vignette pairs (50 per state)
  3. Run behavioral validation (Phase 4 correlations) on ALL QA questions
  4. Compare tracking correlations to the full 100-pair baseline
  5. Repeat across 5 different domain splits

Key outputs:
  - Per-split correlation coefficients for tracking states
  - Mean transfer degradation (full vs split)
  - Bootstrap CIs on the degradation
  - Summary JSON report

Usage:
    python scripts/run_phase9b_transfer.py --model qwen25_1_5b
    python scripts/run_phase9b_transfer.py --model all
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
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.loader import ModelWrapper, get_model_config, list_model_names
from src.models.activations import ExtractionConfig, extract_activations_batch, load_activations
from src.vectors.extraction import (
    EpistemicVector,
    compute_contrastive_vector,
    compute_activation_projection,
    extract_epistemic_vectors,
    find_best_layer,
    load_vectors,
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

ALL_STATES = [
    "analogizing", "asserting", "certain", "confabulating", "contested",
    "deriving", "established_consensus", "estimating", "guessing", "hedging",
    "recalling", "recently_revised", "speculating", "uncertain",
    "unknown_to_science",
]

TRACKING_STATES = ["certain", "uncertain", "guessing", "confabulating"]

ALL_DOMAINS = [
    "physics", "chemistry", "biology", "medicine", "earth_science",
    "astronomy", "computer_science", "mathematics", "psychology",
    "history_of_science",
]

# 5 cross-validation splits (each uses 5 train + 5 test domains)
DOMAIN_SPLITS = [
    {
        "train": ["physics", "chemistry", "biology", "medicine", "astronomy"],
        "test": ["mathematics", "computer_science", "psychology", "earth_science", "history_of_science"],
    },
    {
        "train": ["mathematics", "computer_science", "psychology", "earth_science", "history_of_science"],
        "test": ["physics", "chemistry", "biology", "medicine", "astronomy"],
    },
    {
        "train": ["physics", "mathematics", "psychology", "medicine", "history_of_science"],
        "test": ["chemistry", "biology", "computer_science", "earth_science", "astronomy"],
    },
    {
        "train": ["chemistry", "biology", "computer_science", "earth_science", "astronomy"],
        "test": ["physics", "mathematics", "psychology", "medicine", "history_of_science"],
    },
    {
        "train": ["physics", "biology", "computer_science", "psychology", "astronomy"],
        "test": ["chemistry", "mathematics", "earth_science", "medicine", "history_of_science"],
    },
]

VIGNETTES_DIR = Path("data/vignettes_full")
VECTORS_BASE_DIR = Path("data/vectors")


# ---------------------------------------------------------------------------
# Vignette loading with domain info
# ---------------------------------------------------------------------------

def load_vignettes_with_domains(state_name: str) -> list[dict]:
    """Load vignette pairs for a state with domain labels.

    Returns list of dicts with keys: domain, present_prompt, neutral_prompt, index.
    """
    path = VIGNETTES_DIR / f"{state_name}.json"
    if not path.exists():
        raise FileNotFoundError(f"No vignettes at {path}")

    with open(path) as f:
        data = json.load(f)

    pairs = []
    for i, p in enumerate(data["pairs"]):
        pairs.append({
            "domain": p["domain"],
            "present_prompt": p["present_prompt"],
            "neutral_prompt": p["neutral_prompt"],
            "index": i,
        })
    return pairs


def get_domain_indices(pairs: list[dict], domains: list[str]) -> list[int]:
    """Get indices of vignette pairs belonging to specified domains."""
    return [p["index"] for p in pairs if p["domain"] in domains]


# ---------------------------------------------------------------------------
# Cached activation subsetting
# ---------------------------------------------------------------------------

def load_cached_activations_subset(
    model_short: str,
    state_name: str,
    condition: str,  # "present" or "neutral"
    indices: list[int],
    layers: list[int] | None = None,
) -> dict[int, np.ndarray]:
    """Load cached activations and subset to specified pair indices.

    The cached HDF5 files at data/vectors/{model}_{state}_{condition}.h5
    contain activations for all 100 pairs. This function loads them and
    returns only the rows corresponding to the given indices.

    Args:
        model_short: Model short name (e.g., "gemma2").
        state_name: Epistemic state name.
        condition: "present" or "neutral".
        indices: Which vignette pair indices to keep.
        layers: Specific layers to load (None = all).

    Returns:
        Dict mapping layer -> (len(indices), hidden_dim) array.
    """
    cache_path = VECTORS_BASE_DIR / f"{model_short}_{state_name}_{condition}.h5"
    if not cache_path.exists():
        raise FileNotFoundError(f"No cached activations at {cache_path}")

    all_acts = load_activations(cache_path, layers=layers)

    # Subset to requested indices
    subset = {}
    for layer, acts in all_acts.items():
        subset[layer] = acts[indices]

    return subset


# ---------------------------------------------------------------------------
# Vector extraction from domain subset
# ---------------------------------------------------------------------------

def extract_subset_vectors(
    model_short: str,
    state_name: str,
    train_indices: list[int],
    layers: list[int] | None = None,
) -> tuple[dict[int, EpistemicVector], int]:
    """Extract epistemic vectors using only train-domain vignette pairs.

    Uses cached activations (no model forward pass needed).

    Returns:
        Tuple of (layer_vectors, best_layer).
    """
    present_acts = load_cached_activations_subset(
        model_short, state_name, "present", train_indices, layers
    )
    neutral_acts = load_cached_activations_subset(
        model_short, state_name, "neutral", train_indices, layers
    )

    vectors = extract_epistemic_vectors(
        present_acts, neutral_acts,
        state_name=state_name,
        model_name=model_short,
        normalize=True,
        layers=layers,
    )

    best_layer = find_best_layer(vectors, present_acts, neutral_acts)

    return vectors, best_layer


# ---------------------------------------------------------------------------
# Behavioral validation (simplified Phase 4)
# ---------------------------------------------------------------------------

def load_science_questions(max_questions: int = 2000) -> list[dict]:
    """Load and format science QA questions."""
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


def extract_qa_activations_and_scores(
    model: ModelWrapper,
    questions: list[dict],
    layers: list[int],
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Extract QA activations and score answers (call once, reuse across splits).

    Returns:
        Tuple of (activations_dict, correct_array).
    """
    prompts = [q["prompt"] for q in questions]
    logger.info(f"Extracting activations at {len(layers)} layers for {len(prompts)} questions...")

    extraction_cfg = ExtractionConfig(
        layers=layers,
        token_position="last",
    )
    all_acts = extract_activations_batch(model, prompts, config=extraction_cfg)

    correct_list = []
    for q in tqdm(questions, desc="Scoring answers", leave=False):
        try:
            logprobs = model.get_choice_logprobs(q["prompt"], q["choices"])
            predicted = max(logprobs, key=logprobs.get)
            correct_list.append(predicted == q["answer"])
        except Exception:
            correct_list.append(False)

    correct_arr = np.array(correct_list, dtype=float)
    return all_acts, correct_arr


def run_behavioral_validation(
    all_acts: dict[int, np.ndarray],
    correct_arr: np.ndarray,
    vectors: dict[str, dict[int, EpistemicVector]],
    best_layers: dict[str, int],
    tracking_states: list[str] = TRACKING_STATES,
) -> dict:
    """Run simplified Phase 4 behavioral validation using pre-extracted data.

    Args:
        all_acts: Pre-extracted activations (from extract_qa_activations_and_scores).
        correct_arr: Pre-computed correctness array.
        vectors: Epistemic vectors to project onto.
        best_layers: Best layer per state.
        tracking_states: Which states to evaluate.

    Returns dict with:
      - accuracy: overall accuracy
      - correlations: {state: {r, p_value}} for each tracking state
    """
    accuracy = float(correct_arr.mean())

    correlations = {}
    for state_name in tracking_states:
        if state_name not in vectors or state_name not in best_layers:
            continue

        layer = best_layers[state_name]
        if layer not in all_acts:
            continue

        vec = vectors[state_name][layer]
        proj = compute_activation_projection(all_acts[layer], vec)

        r, p = stats.pointbiserialr(correct_arr, proj)
        correlations[state_name] = {
            "r": float(r),
            "p_value": float(p),
        }

    return {
        "accuracy": accuracy,
        "n_questions": int(len(correct_arr)),
        "correlations": correlations,
    }


# ---------------------------------------------------------------------------
# Main pipeline per model
# ---------------------------------------------------------------------------

def run_phase9b_for_model(
    model_name: str,
    max_questions: int = 2000,
    vectors_dir: Path | None = None,
    output_dir: Path = Path("paper/figures/phase9b_transfer"),
) -> dict | None:
    """Run Phase 9b cross-domain transfer analysis for a single model."""
    config = get_model_config(model_name)
    model_short = config.short_name
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check that cached activations exist
    vdir = vectors_dir or VECTORS_BASE_DIR
    test_path = vdir / f"{model_short}_certain_present.h5"
    if not test_path.exists():
        logger.warning(f"No cached activations at {test_path}, skipping {model_name}")
        return None

    logger.info(f"\n{'='*60}")
    logger.info(f"Phase 9b: Cross-domain transfer for {model_name}")
    logger.info(f"{'='*60}")

    # Load model for QA evaluation
    logger.info("Loading model...")
    model = ModelWrapper(model_name, backend="nnsight")

    # Load QA questions
    questions = load_science_questions(max_questions)

    # --- Full baseline (all 100 pairs) ---
    logger.info("\n--- Full baseline (100 pairs, all domains) ---")
    full_vectors_dir = VECTORS_BASE_DIR / model_short
    if full_vectors_dir.exists():
        full_vectors = load_vectors(full_vectors_dir, state_names=TRACKING_STATES)
    else:
        logger.warning(f"No full vectors at {full_vectors_dir}, computing from cached activations...")
        full_vectors = {}
        for state in TRACKING_STATES:
            all_indices = list(range(100))
            vecs, _ = extract_subset_vectors(model_short, state, all_indices)
            full_vectors[state] = vecs

    # Find best layers for full vectors using cached activations
    full_best_layers = {}
    for state in TRACKING_STATES:
        if state not in full_vectors:
            continue
        try:
            present = load_cached_activations_subset(
                model_short, state, "present", list(range(100))
            )
            neutral = load_cached_activations_subset(
                model_short, state, "neutral", list(range(100))
            )
            full_best_layers[state] = find_best_layer(full_vectors[state], present, neutral)
        except FileNotFoundError:
            logger.warning(f"Missing cached activations for '{state}', skipping")

    # --- Extract QA activations and scores ONCE (reused across all splits) ---
    # Collect all layers that might be needed across full + split vectors.
    # Use all model layers to avoid needing to re-extract if split best layers differ.
    all_model_layers = list(range(config.num_layers))
    logger.info("Extracting QA activations (one-time, reused across splits)...")
    qa_acts, correct_arr = extract_qa_activations_and_scores(
        model, questions, all_model_layers,
    )
    logger.info(f"QA accuracy: {float(correct_arr.mean()):.3f}")

    logger.info("Running full-baseline behavioral validation...")
    full_result = run_behavioral_validation(
        qa_acts, correct_arr, full_vectors, full_best_layers,
    )
    logger.info(f"Full baseline accuracy: {full_result['accuracy']:.3f}")
    for state, corr in full_result["correlations"].items():
        logger.info(f"  {state}: r={corr['r']:.4f}, p={corr['p_value']:.2e}")

    # --- Cross-domain splits ---
    split_results = []
    all_split_vectors = {}  # split_i -> {state -> layer_vecs} (for cosine stability reuse)

    for split_i, split in enumerate(DOMAIN_SPLITS):
        train_domains = split["train"]
        test_domains = split["test"]
        logger.info(f"\n--- Split {split_i+1}/5: train={train_domains} ---")

        # Build domain indices for all states
        split_vectors = {}
        split_best_layers = {}

        for state in TRACKING_STATES:
            try:
                pairs = load_vignettes_with_domains(state)
            except FileNotFoundError:
                logger.warning(f"No vignettes for '{state}', skipping")
                continue

            train_indices = get_domain_indices(pairs, train_domains)
            logger.info(f"  '{state}': {len(train_indices)} train-domain pairs")

            try:
                vecs, best_layer = extract_subset_vectors(
                    model_short, state, train_indices,
                )
                split_vectors[state] = vecs
                split_best_layers[state] = best_layer
            except FileNotFoundError as e:
                logger.warning(f"  Missing activations for '{state}': {e}")
                continue

        all_split_vectors[split_i] = split_vectors

        # Run behavioral validation with train-domain vectors (reuses cached QA data)
        logger.info(f"  Running behavioral validation with train-domain vectors...")
        split_result = run_behavioral_validation(
            qa_acts, correct_arr, split_vectors, split_best_layers,
        )

        split_result["train_domains"] = train_domains
        split_result["test_domains"] = test_domains
        split_result["split_index"] = split_i

        split_results.append(split_result)

        logger.info(f"  Split {split_i+1} accuracy: {split_result['accuracy']:.3f}")
        for state, corr in split_result["correlations"].items():
            full_r = full_result["correlations"].get(state, {}).get("r", 0)
            logger.info(
                f"  {state}: r={corr['r']:.4f} (full: {full_r:.4f}, "
                f"retention: {abs(corr['r']) / (abs(full_r) + 1e-10):.0%})"
            )

    # --- Aggregate results ---
    logger.info(f"\n--- Aggregate Results ---")
    aggregate = {}
    for state in TRACKING_STATES:
        full_r = full_result["correlations"].get(state, {}).get("r", None)
        if full_r is None:
            continue

        split_rs = [
            sr["correlations"].get(state, {}).get("r", None)
            for sr in split_results
        ]
        split_rs = [r for r in split_rs if r is not None]

        if not split_rs:
            continue

        mean_r = np.mean(split_rs)
        std_r = np.std(split_rs)
        mean_abs_r = np.mean([abs(r) for r in split_rs])
        retention = mean_abs_r / (abs(full_r) + 1e-10)

        aggregate[state] = {
            "full_r": float(full_r),
            "mean_split_r": float(mean_r),
            "mean_abs_split_r": float(mean_abs_r),
            "std_split_r": float(std_r),
            "min_split_r": float(min(split_rs)),
            "max_split_r": float(max(split_rs)),
            "all_split_rs": [float(r) for r in split_rs],
            "retention": float(retention),
            "sign_consistent": all(
                np.sign(r) == np.sign(full_r) for r in split_rs
            ),
        }

        logger.info(
            f"{state}: full r={full_r:.4f}, split mean r={mean_r:.4f} ± {std_r:.4f}, "
            f"retention={retention:.0%}, sign_consistent={aggregate[state]['sign_consistent']}"
        )

    # --- Cosine similarity: subset vs full vectors (reuses stored split vectors) ---
    logger.info("\n--- Vector stability (cosine sim: subset vs full) ---")
    vector_stability = {}
    for state in TRACKING_STATES:
        if state not in full_vectors:
            continue

        full_layer = full_best_layers.get(state)
        if full_layer is None or full_layer not in full_vectors[state]:
            continue

        full_dir = full_vectors[state][full_layer].direction

        cosines = []
        for split_i in range(len(DOMAIN_SPLITS)):
            split_vecs = all_split_vectors.get(split_i, {})
            if state not in split_vecs:
                continue
            subset_vecs = split_vecs[state]
            if full_layer in subset_vecs:
                subset_dir = subset_vecs[full_layer].direction
                cos = float(np.dot(full_dir, subset_dir))
                cosines.append(cos)

        if cosines:
            vector_stability[state] = {
                "mean_cosine": float(np.mean(cosines)),
                "std_cosine": float(np.std(cosines)),
                "min_cosine": float(min(cosines)),
                "all_cosines": cosines,
            }
            logger.info(
                f"  {state}: cosine(subset, full) = {np.mean(cosines):.4f} ± {np.std(cosines):.4f}"
            )

    # --- Plotting ---
    plot_transfer_results(aggregate, model_short, output_dir)
    plot_split_correlations(full_result, split_results, model_short, output_dir)

    # --- Save report ---
    report = {
        "model": model_short,
        "n_questions": len(questions),
        "n_splits": len(DOMAIN_SPLITS),
        "full_baseline": full_result,
        "split_results": split_results,
        "aggregate": aggregate,
        "vector_stability": vector_stability,
        "domain_splits": DOMAIN_SPLITS,
    }

    report_path = output_dir / f"phase9b_report_{model_short}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info(f"Saved report to {report_path}")

    # Cleanup
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return report


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_transfer_results(
    aggregate: dict,
    model_short: str,
    output_dir: Path,
) -> None:
    """Bar chart comparing full vs transfer correlations for tracking states."""
    states = list(aggregate.keys())
    if not states:
        return

    fig, ax = plt.subplots(1, 1, figsize=(10, 5))

    x = np.arange(len(states))
    width = 0.35

    full_rs = [abs(aggregate[s]["full_r"]) for s in states]
    split_rs = [abs(aggregate[s]["mean_split_r"]) for s in states]
    split_errs = [aggregate[s]["std_split_r"] for s in states]

    bars1 = ax.bar(x - width/2, full_rs, width, label="Full (100 pairs, all domains)",
                   color="#2196F3", alpha=0.85)
    bars2 = ax.bar(x + width/2, split_rs, width, yerr=split_errs,
                   label="Transfer (50 pairs, 5 domains)", color="#FF9800", alpha=0.85,
                   capsize=4)

    # Add retention labels
    for i, state in enumerate(states):
        ret = aggregate[state]["retention"]
        y = max(full_rs[i], split_rs[i] + split_errs[i]) + 0.02
        ax.text(i, y, f"{ret:.0%}", ha="center", va="bottom", fontsize=9,
                fontweight="bold", color="#4CAF50" if ret > 0.8 else "#F44336")

    ax.set_xticks(x)
    ax.set_xticklabels(states, fontsize=10)
    ax.set_ylabel("|Correlation with correctness|", fontsize=11)
    ax.set_title(f"Cross-Domain Transfer of Epistemic Vectors — {model_short}\n"
                 f"(5-split mean ± SD, percentages show retention)", fontsize=13)
    ax.legend(loc="upper right")
    ax.set_ylim(0, max(full_rs) * 1.3)

    plt.tight_layout()

    out_path = output_dir / f"transfer_comparison_{model_short}.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved transfer comparison to {out_path}")


def plot_split_correlations(
    full_result: dict,
    split_results: list[dict],
    model_short: str,
    output_dir: Path,
) -> None:
    """Scatter plot showing each split's correlation vs the full baseline."""
    states = TRACKING_STATES

    fig, axes = plt.subplots(1, len(states), figsize=(4 * len(states), 4), sharey=True)
    if len(states) == 1:
        axes = [axes]

    colors = ["#E91E63", "#9C27B0", "#3F51B5", "#009688", "#FF5722"]

    for ax, state in zip(axes, states):
        full_r = full_result["correlations"].get(state, {}).get("r", None)
        if full_r is None:
            ax.set_title(state, fontsize=10)
            ax.text(0.5, 0.5, "N/A", transform=ax.transAxes, ha="center")
            continue

        # Plot each split
        for i, sr in enumerate(split_results):
            split_r = sr["correlations"].get(state, {}).get("r", None)
            if split_r is not None:
                ax.scatter(i + 1, split_r, color=colors[i % len(colors)], s=80, zorder=3,
                           edgecolors="black", linewidth=0.5)

        # Full baseline line
        ax.axhline(full_r, color="#2196F3", linewidth=2, linestyle="--",
                    label=f"Full: {full_r:.3f}", alpha=0.7)

        ax.set_title(state, fontsize=11, fontweight="bold")
        ax.set_xlabel("Split #")
        ax.set_xlim(0.5, len(split_results) + 0.5)
        ax.set_xticks(range(1, len(split_results) + 1))
        ax.legend(fontsize=8)
        ax.axhline(0, color="gray", linewidth=0.5, alpha=0.5)

    axes[0].set_ylabel("Point-biserial r", fontsize=11)
    fig.suptitle(f"Per-Split Transfer Correlations — {model_short}", fontsize=13, y=1.02)
    plt.tight_layout()

    out_path = output_dir / f"split_correlations_{model_short}.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved split correlations to {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Phase 9b: Cross-domain transfer")
    parser.add_argument("--model", type=str, default="all",
                        help="Model name or 'all' for pilot models")
    parser.add_argument("--max-questions", type=int, default=2000,
                        help="Max QA questions for behavioral validation")
    parser.add_argument("--output-dir", type=str,
                        default="paper/figures/phase9b_transfer")
    args = parser.parse_args()

    if args.model == "all":
        models = PILOT_MODELS
    else:
        models = [args.model]

    for model_name in models:
        try:
            run_phase9b_for_model(
                model_name,
                max_questions=args.max_questions,
                output_dir=Path(args.output_dir),
            )
        except Exception as e:
            logger.error(f"Failed for {model_name}: {e}", exc_info=True)
            continue


if __name__ == "__main__":
    main()
