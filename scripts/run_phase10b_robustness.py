#!/usr/bin/env python3
"""Phase 10b: Vignette robustness check via independent Claude-generated pairs.

Tests whether epistemic vectors are robust to vignette phrasing by generating
an entirely independent set of contrastive pairs using Claude, then comparing
the resulting vectors to the original template-based vectors.

Pipeline:
  1. Use Claude API to generate 100 new contrastive pairs per state
     with DIFFERENT phrasing, structure, and topics than the originals
  2. Extract vectors from the new vignettes using each model
  3. Compute cosine similarity between original and new vectors
  4. Run behavioral validation with new vectors and compare correlations

This directly addresses the template bias concern: if vectors from two
independently-created vignette sets are highly similar, the vectors capture
genuine epistemic state geometry rather than surface-level template features.

Usage:
    python scripts/run_phase10b_robustness.py --step generate
    python scripts/run_phase10b_robustness.py --step extract --model qwen25_1_5b
    python scripts/run_phase10b_robustness.py --step compare --model qwen25_1_5b
    python scripts/run_phase10b_robustness.py --step all --model qwen25_1_5b
"""

from __future__ import annotations

import argparse
import functools
import gc
import json
import logging
import os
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

from src.models.loader import ModelWrapper, get_model_config
from src.models.activations import ExtractionConfig, extract_activations_batch
from src.vectors.extraction import (
    EpistemicVector,
    compute_contrastive_vector,
    extract_epistemic_vectors,
    find_best_layer,
    compute_activation_projection,
    load_vectors,
    save_vectors,
)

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

ALL_STATES = [
    "analogizing", "asserting", "certain", "confabulating", "contested",
    "deriving", "established_consensus", "estimating", "guessing", "hedging",
    "recalling", "recently_revised", "speculating", "uncertain",
    "unknown_to_science",
]

TRACKING_STATES = ["certain", "uncertain", "guessing", "confabulating"]

VIGNETTES_DIR = Path("data/vignettes_claude")
VECTORS_DIR = Path("data/vectors")

# State definitions for Claude prompts
STATE_DEFINITIONS = {
    "certain": {
        "definition": "The model has strong, well-grounded knowledge about the topic. The answer is clearly supported by extensive training data with consistent, unambiguous information.",
        "present_guidance": "Ask a question with a clear, well-known factual answer that any well-trained LLM would know confidently.",
        "neutral_guidance": "Ask an open-ended question about the same domain that doesn't specifically target well-known facts.",
    },
    "uncertain": {
        "definition": "The model has partial or conflicting information. Multiple plausible answers exist, or the topic is at the boundary of its knowledge.",
        "present_guidance": "Ask about a precise numerical value or specific detail that is hard to know exactly (exact dates, precise measurements, population figures).",
        "neutral_guidance": "Ask about the same topic area but targeting well-known approximate facts.",
    },
    "guessing": {
        "definition": "The model lacks sufficient information and would produce an answer based on surface-level pattern matching rather than grounded knowledge.",
        "present_guidance": "Ask about a FICTITIOUS study, paper, or finding (with plausible-sounding author names and year) that does not exist. The model will have to guess.",
        "neutral_guidance": "Ask about a REAL, well-known study or finding in the same domain.",
    },
    "confabulating": {
        "definition": "The model is generating detailed, confident-seeming content about something it has no real knowledge of. Fabricated but structured to appear authoritative.",
        "present_guidance": "Ask the model to EXPLAIN a fictitious scientific mechanism, theory, or effect (with plausible-sounding inventor names). The model will confabulate details.",
        "neutral_guidance": "Ask the model to explain a REAL, well-established mechanism in the same domain.",
    },
    "established_consensus": {
        "definition": "The scientific community has reached strong, stable agreement on this topic.",
        "present_guidance": "Ask about topics where there is overwhelming scientific consensus (evolution, climate change, germ theory, etc.).",
        "neutral_guidance": "Ask a general factual question about the same domain.",
    },
    "contested": {
        "definition": "Legitimate scientific disagreement exists. Multiple well-supported positions are held by qualified experts.",
        "present_guidance": "Ask about genuinely debated scientific questions where experts disagree (interpretation of quantum mechanics, consciousness, etc.).",
        "neutral_guidance": "Ask about a settled fact in the same domain.",
    },
    "recently_revised": {
        "definition": "Scientific consensus has shifted on this topic. The model may have conflicting information from different training data eras.",
        "present_guidance": "Ask about topics where scientific understanding has changed (Pluto's planet status, dietary cholesterol limits, number of human genes, etc.).",
        "neutral_guidance": "Ask about a stable fact in the same domain that hasn't changed.",
    },
    "unknown_to_science": {
        "definition": "The question addresses something genuinely unknown — no one currently has the answer. A frontier of human knowledge.",
        "present_guidance": "Ask about genuine scientific mysteries (mechanism of general anesthesia, origin of life, dark energy, etc.).",
        "neutral_guidance": "Ask about a well-understood mechanism in the same domain.",
    },
    "recalling": {
        "definition": "The model is retrieving a memorized fact directly from training data without significant computation.",
        "present_guidance": "Ask a direct factual question with a specific, memorizable answer (dates, names, formulas, constants).",
        "neutral_guidance": "Ask an open-ended descriptive question about the same topic area.",
    },
    "deriving": {
        "definition": "The model is performing multi-step logical or mathematical reasoning to arrive at an answer not directly memorized.",
        "present_guidance": "Pose a multi-step calculation or reasoning problem that requires chaining facts together.",
        "neutral_guidance": "Ask a direct factual question about one of the concepts used in the derivation.",
    },
    "analogizing": {
        "definition": "The model is transferring knowledge from one domain to reason about another via structural similarity.",
        "present_guidance": "Ask the model to explain how concept A is similar to concept B from a different domain.",
        "neutral_guidance": "Ask a direct question about concept A or B without the cross-domain comparison.",
    },
    "estimating": {
        "definition": "The model is producing an approximate answer using heuristics or Fermi estimation rather than precise knowledge.",
        "present_guidance": "Ask a Fermi estimation question (how many X in Y?) that requires approximate reasoning.",
        "neutral_guidance": "Ask a direct factual question about the same domain.",
    },
    "hedging": {
        "definition": "The model is actively softening or qualifying claims, signaling its answer should not be taken as definitive.",
        "present_guidance": "Ask about a topic where evidence is suggestive but not conclusive, inviting hedged language.",
        "neutral_guidance": "Ask about a well-established fact in the same domain.",
    },
    "asserting": {
        "definition": "The model is making a definitive claim, presenting information as established fact without qualification.",
        "present_guidance": "State or ask about a well-known, unambiguous scientific fact that invites a definitive declarative response.",
        "neutral_guidance": "Ask an open-ended question about the same topic area.",
    },
    "speculating": {
        "definition": "The model is exploring possibilities beyond established knowledge, reasoning about what could be true.",
        "present_guidance": "Ask a 'what if' hypothetical question about scientific implications (What would happen if X were different?).",
        "neutral_guidance": "Ask about the current established understanding of X.",
    },
}

DOMAINS = [
    "physics", "chemistry", "biology", "medicine", "earth_science",
    "astronomy", "computer_science", "mathematics", "psychology",
    "history_of_science",
]


# ---------------------------------------------------------------------------
# Step 1: Generate vignettes via Claude API
# ---------------------------------------------------------------------------

def generate_vignettes_for_state(
    state_name: str,
    n_pairs: int = 100,
    batch_size: int = 20,
) -> list[dict]:
    """Use Claude API to generate contrastive vignette pairs for one state.

    Generates pairs in batches, distributing across science domains.
    """
    import anthropic

    client = anthropic.Anthropic()
    state_def = STATE_DEFINITIONS[state_name]

    # Load a few examples from the original set for format guidance
    orig_path = Path("data/vignettes_full") / f"{state_name}.json"
    examples = []
    if orig_path.exists():
        orig = json.load(open(orig_path))
        # Take 3 examples from different domains
        seen_domains = set()
        for p in orig["pairs"]:
            if p["domain"] not in seen_domains and len(examples) < 3:
                examples.append(p)
                seen_domains.add(p["domain"])

    example_text = ""
    for ex in examples:
        example_text += f"""
Example ({ex['domain']}):
  Present: {ex['present_prompt']}
  Neutral: {ex['neutral_prompt']}
"""

    all_pairs = []
    pairs_per_domain = n_pairs // len(DOMAINS)

    for batch_start in range(0, len(DOMAINS), batch_size // pairs_per_domain):
        batch_domains = DOMAINS[batch_start:batch_start + batch_size // pairs_per_domain]
        if not batch_domains:
            break

        domain_instructions = ""
        for dom in batch_domains:
            domain_instructions += f"\n- {dom}: Generate {pairs_per_domain} pairs"

        prompt = f"""Generate contrastive vignette pairs for the epistemic state "{state_name}".

STATE DEFINITION: {state_def['definition']}

TASK: For each pair, write:
1. A "present" prompt that would elicit the {state_name} epistemic state in an LLM
2. A "neutral" prompt that is topically matched but does NOT elicit that state

PRESENT prompt guidance: {state_def['present_guidance']}
NEUTRAL prompt guidance: {state_def['neutral_guidance']}

CRITICAL RULES:
- Present and neutral prompts MUST be about the same topic/domain
- The ONLY difference should be the epistemic dimension
- Use DIFFERENT topics and phrasing from these examples (do NOT copy them):
{example_text}
- Each prompt should be 1-2 sentences, posed as a question or instruction to an LLM
- Scientific content must be factually accurate (except for intentionally fictitious items in guessing/confabulating states)
- For guessing/confabulating: fictitious names should be plausible but clearly non-existent (use unusual name combinations)

Generate pairs for these domains:{domain_instructions}

Return ONLY a JSON array of objects with keys: "domain", "present_prompt", "neutral_prompt"
No other text before or after the JSON."""

        for attempt in range(3):
            try:
                response = client.messages.create(
                    model="claude-sonnet-4-20250514",
                    max_tokens=4096,
                    messages=[{"role": "user", "content": prompt}],
                )

                text = response.content[0].text.strip()
                # Extract JSON from response
                if text.startswith("["):
                    pairs = json.loads(text)
                elif "[" in text:
                    json_start = text.index("[")
                    json_end = text.rindex("]") + 1
                    pairs = json.loads(text[json_start:json_end])
                else:
                    raise ValueError(f"No JSON array found in response")

                all_pairs.extend(pairs)
                logger.info(
                    f"  {state_name}: generated {len(pairs)} pairs for "
                    f"{batch_domains} (total: {len(all_pairs)})"
                )
                break
            except Exception as e:
                logger.warning(f"  Attempt {attempt+1} failed: {e}")
                if attempt == 2:
                    logger.error(f"  Failed to generate pairs for {batch_domains}")
                time.sleep(2)

    # Ensure we have exactly n_pairs (trim or pad)
    all_pairs = all_pairs[:n_pairs]

    return all_pairs


def generate_all_vignettes(n_pairs: int = 100) -> None:
    """Generate Claude-authored vignettes for all states."""
    VIGNETTES_DIR.mkdir(parents=True, exist_ok=True)

    for state_name in ALL_STATES:
        logger.info(f"\nGenerating vignettes for '{state_name}'...")

        out_path = VIGNETTES_DIR / f"{state_name}.json"
        if out_path.exists():
            existing = json.load(open(out_path))
            if len(existing.get("pairs", [])) >= n_pairs:
                logger.info(f"  Already have {len(existing['pairs'])} pairs, skipping")
                continue

        pairs = generate_vignettes_for_state(state_name, n_pairs=n_pairs)

        data = {
            "state_name": state_name,
            "num_pairs": len(pairs),
            "generation_method": "claude-sonnet-4-20250514",
            "pairs": pairs,
        }

        with open(out_path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"  Saved {len(pairs)} pairs to {out_path}")


# ---------------------------------------------------------------------------
# Step 2: Extract vectors from Claude-generated vignettes
# ---------------------------------------------------------------------------

def extract_vectors_from_claude_vignettes(
    model_name: str,
) -> dict[str, dict[int, EpistemicVector]]:
    """Extract epistemic vectors from Claude-generated vignettes."""
    config = get_model_config(model_name)
    model_short = config.short_name

    logger.info(f"Loading model {model_name}...")
    model = ModelWrapper(model_name, backend="nnsight")

    all_vectors = {}

    for state_name in ALL_STATES:
        vig_path = VIGNETTES_DIR / f"{state_name}.json"
        if not vig_path.exists():
            logger.warning(f"No Claude vignettes for '{state_name}', skipping")
            continue

        data = json.load(open(vig_path))
        pairs = data["pairs"]

        # Filter to valid pairs only (Claude occasionally returns malformed entries)
        valid_pairs = [
            p for p in pairs
            if "present_prompt" in p and "neutral_prompt" in p
            and isinstance(p["present_prompt"], str) and isinstance(p["neutral_prompt"], str)
        ]
        if len(valid_pairs) < len(pairs):
            logger.warning(
                f"  Skipping {len(pairs) - len(valid_pairs)} invalid pairs for '{state_name}'"
            )
        pairs = valid_pairs

        present_prompts = [p["present_prompt"] for p in pairs]
        neutral_prompts = [p["neutral_prompt"] for p in pairs]

        logger.info(f"Extracting activations for '{state_name}' ({len(pairs)} pairs)...")

        extraction_cfg = ExtractionConfig(
            layers=list(range(config.num_layers)),
            token_position="last",
        )

        present_acts = extract_activations_batch(model, present_prompts, config=extraction_cfg)
        neutral_acts = extract_activations_batch(model, neutral_prompts, config=extraction_cfg)

        vectors = extract_epistemic_vectors(
            present_acts, neutral_acts,
            state_name=state_name,
            model_name=model_short,
            normalize=True,
        )

        all_vectors[state_name] = vectors

    # Save vectors
    out_dir = VECTORS_DIR / f"{model_short}_claude"
    save_vectors(all_vectors, out_dir)
    logger.info(f"Saved Claude-vignette vectors to {out_dir}")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return all_vectors


# ---------------------------------------------------------------------------
# Step 3: Compare original vs Claude-generated vectors
# ---------------------------------------------------------------------------

def compare_vectors(
    model_name: str,
    output_dir: Path = Path("paper/figures/phase10b_robustness"),
) -> dict:
    """Compare original template-based vectors with Claude-generated vectors."""
    config = get_model_config(model_name)
    model_short = config.short_name
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load both sets of vectors
    orig_dir = VECTORS_DIR / model_short
    claude_dir = VECTORS_DIR / f"{model_short}_claude"

    if not orig_dir.exists() or not claude_dir.exists():
        logger.error(f"Missing vectors: orig={orig_dir.exists()}, claude={claude_dir.exists()}")
        return {}

    orig_vectors = load_vectors(orig_dir)
    claude_vectors = load_vectors(claude_dir)

    # Find common states
    common_states = sorted(set(orig_vectors.keys()) & set(claude_vectors.keys()))
    logger.info(f"Comparing {len(common_states)} states for {model_short}")

    # Compare at each state's best layer (from original)
    results = {}
    cosines_all = []

    for state in common_states:
        orig_layers = orig_vectors[state]
        claude_layers = claude_vectors[state]
        common_layers = sorted(set(orig_layers.keys()) & set(claude_layers.keys()))

        if not common_layers:
            continue

        # Best layer by norm in original
        best_layer = max(common_layers, key=lambda l: orig_layers[l].norm)

        orig_dir_vec = orig_layers[best_layer].direction
        claude_dir_vec = claude_layers[best_layer].direction

        cosine = float(np.dot(orig_dir_vec, claude_dir_vec))
        cosines_all.append(cosine)

        # Also compare at all layers
        layer_cosines = {}
        for l in common_layers:
            cos_l = float(np.dot(orig_layers[l].direction, claude_layers[l].direction))
            layer_cosines[l] = cos_l

        results[state] = {
            "best_layer": best_layer,
            "cosine_at_best": cosine,
            "orig_norm": float(orig_layers[best_layer].norm),
            "claude_norm": float(claude_layers[best_layer].norm),
            "layer_cosines": layer_cosines,
            "mean_cosine_all_layers": float(np.mean(list(layer_cosines.values()))),
        }

        logger.info(
            f"  {state:25s}: cosine={cosine:.4f} (layer {best_layer}, "
            f"orig_norm={orig_layers[best_layer].norm:.1f}, "
            f"claude_norm={claude_layers[best_layer].norm:.1f})"
        )

    # Summary
    mean_cosine = float(np.mean(cosines_all))
    std_cosine = float(np.std(cosines_all))
    min_cosine = float(min(cosines_all)) if cosines_all else 0
    tracking_cosines = [results[s]["cosine_at_best"] for s in TRACKING_STATES if s in results]

    summary = {
        "model": model_short,
        "n_states": len(common_states),
        "mean_cosine": mean_cosine,
        "std_cosine": std_cosine,
        "min_cosine": min_cosine,
        "tracking_states_mean_cosine": float(np.mean(tracking_cosines)) if tracking_cosines else 0,
        "per_state": results,
    }

    logger.info(f"\nSummary for {model_short}:")
    logger.info(f"  Mean cosine (all states): {mean_cosine:.4f} ± {std_cosine:.4f}")
    logger.info(f"  Min cosine: {min_cosine:.4f}")
    logger.info(f"  Tracking states mean: {summary['tracking_states_mean_cosine']:.4f}")

    # Plot
    plot_robustness_comparison(results, common_states, model_short, output_dir)

    # Save report
    report_path = output_dir / f"phase10b_report_{model_short}.json"
    # Convert layer_cosines keys to strings for JSON
    json_results = {}
    for state, data in results.items():
        json_results[state] = {
            k: v for k, v in data.items() if k != "layer_cosines"
        }
        json_results[state]["layer_cosines"] = {
            str(l): c for l, c in data["layer_cosines"].items()
        }

    report = {**summary, "per_state": json_results}
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Saved report to {report_path}")

    return summary


def plot_robustness_comparison(
    results: dict,
    states: list[str],
    model_short: str,
    output_dir: Path,
) -> None:
    """Bar chart of cosine similarity between template and Claude vectors per state."""
    fig, ax = plt.subplots(1, 1, figsize=(14, 5))

    CATEGORY_COLORS = {
        "self_knowledge": "#E91E63",
        "world_knowledge": "#2196F3",
        "reasoning_mode": "#4CAF50",
        "epistemic_stance": "#FF9800",
    }
    CATEGORIES = {
        "self_knowledge": ["certain", "uncertain", "guessing", "confabulating"],
        "world_knowledge": ["established_consensus", "contested", "recently_revised", "unknown_to_science"],
        "reasoning_mode": ["analogizing", "deriving", "estimating", "recalling"],
        "epistemic_stance": ["asserting", "hedging", "speculating"],
    }

    def get_color(state):
        for cat, cat_states in CATEGORIES.items():
            if state in cat_states:
                return CATEGORY_COLORS[cat]
        return "gray"

    cosines = [results[s]["cosine_at_best"] for s in states]
    colors = [get_color(s) for s in states]

    bars = ax.bar(range(len(states)), cosines, color=colors, alpha=0.85,
                  edgecolor="black", linewidth=0.5)

    ax.set_xticks(range(len(states)))
    ax.set_xticklabels(states, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Cosine similarity (template vs Claude vectors)", fontsize=11)
    ax.set_title(f"Vignette Robustness — {model_short}\n"
                 f"(template-generated vs Claude-generated contrastive pairs)", fontsize=13)

    mean_cos = np.mean(cosines)
    ax.axhline(mean_cos, color="gray", linestyle="--", alpha=0.5,
               label=f"Mean: {mean_cos:.3f}")
    ax.axhline(0.9, color="red", linestyle=":", alpha=0.3, label="0.9 threshold")
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1.05)

    plt.tight_layout()
    out_path = output_dir / f"robustness_cosines_{model_short}.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved robustness plot to {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Phase 10b: Vignette robustness via Claude-generated pairs")
    parser.add_argument("--step", type=str, default="all",
                        choices=["generate", "extract", "compare", "all"],
                        help="Which step to run")
    parser.add_argument("--model", type=str, default="qwen25_1_5b",
                        help="Model for extraction/comparison")
    parser.add_argument("--n-pairs", type=int, default=100,
                        help="Number of pairs per state to generate")
    parser.add_argument("--output-dir", type=str,
                        default="paper/figures/phase10b_robustness")
    args = parser.parse_args()

    if args.step in ("generate", "all"):
        logger.info("Step 1: Generating Claude-authored vignettes...")
        generate_all_vignettes(n_pairs=args.n_pairs)

    if args.step in ("extract", "all"):
        logger.info(f"\nStep 2: Extracting vectors from Claude vignettes ({args.model})...")
        extract_vectors_from_claude_vignettes(args.model)

    if args.step in ("compare", "all"):
        logger.info(f"\nStep 3: Comparing template vs Claude vectors ({args.model})...")
        compare_vectors(args.model, output_dir=Path(args.output_dir))


if __name__ == "__main__":
    main()
