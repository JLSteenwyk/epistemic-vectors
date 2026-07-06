#!/usr/bin/env python3
"""Cross-model vector transfer analysis.

Tests whether epistemic vectors extracted from model A can predict behavior
in model B. Direct projection transfer is tested within same-dimension groups:
  - 4096-dim: llama31, mistral, olmo3
  - 3584-dim: gemma2, qwen25

For each directed pair (A→B), we project model B's QA activations onto model A's
vectors and compute tracking correlations with correctness.

Usage:
    python scripts/run_cross_model_transfer.py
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

from src.models.activations import ExtractionConfig, extract_activations_batch
from src.models.loader import ModelWrapper, get_model_config
from src.vectors.extraction import EpistemicVector, compute_activation_projection, load_vectors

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
FIG_DIR = BASE_DIR / "paper" / "figures" / "cross_model_transfer"
CACHE_DIR = BASE_DIR / "data" / "qa_cache"

MODELS = ["qwen25_1_5b"]
SHORT = {"qwen25_1_5b": "qwen25_1_5b"}

TRACKING_STATES = ["certain", "uncertain", "guessing", "confabulating"]

# Groups that share hidden dimensions (direct transfer possible)
DIM_GROUPS = {
    1536: ["qwen25_1_5b"],
}


def load_science_questions(max_questions=2000):
    """Load science QA dataset."""
    from src.utils.data import load_arc_challenge, load_mmlu_pro_science, load_sciq
    questions = []
    per_source = max_questions // 3
    try:
        mmlu = load_mmlu_pro_science(max_per_subject=per_source // 7 + 1)
        questions.extend(mmlu[:per_source])
    except Exception as e:
        logger.warning(f"MMLU-Pro: {e}")
    try:
        sciq = load_sciq(max_questions=per_source)
        questions.extend(sciq[:per_source])
    except Exception as e:
        logger.warning(f"SciQ: {e}")
    try:
        arc = load_arc_challenge(max_questions=per_source)
        questions.extend(arc[:per_source])
    except Exception as e:
        logger.warning(f"ARC: {e}")
    logger.info(f"Loaded {len(questions)} questions")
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


def extract_qa_data(model_name, questions):
    """Extract QA activations and correctness labels. Caches to disk."""
    short = SHORT[model_name]
    cache_path = CACHE_DIR / f"qa_activations_{short}.npz"

    if cache_path.exists():
        logger.info(f"Loading cached QA data for {short}")
        data = np.load(cache_path, allow_pickle=True)
        return {
            "activations": {int(k.split("_")[1]): data[k] for k in data.files if k.startswith("layer_")},
            "correct": data["correct"],
            "logprob_conf": data["logprob_conf"],
        }

    logger.info(f"Extracting QA activations for {short}...")
    model = ModelWrapper(model_name, backend="nnsight", device="cuda:0")
    # Extract all layers — best layers vary widely across states
    config = ExtractionConfig(layers=list(range(model.num_layers)), token_position="last")

    prompts = [format_mc_prompt(q) for q in questions]
    all_acts = extract_activations_batch(model, prompts, config=config)

    # Score correctness
    correct_list = []
    logprob_conf_list = []
    letters = "ABCDEFGHIJ"
    for i, q in enumerate(questions):
        num_choices = len(q.choices) if q.choices else 4
        choice_letters = list(letters[:num_choices])
        try:
            lp = model.get_choice_logprobs(prompts[i], choice_letters)
            model_choice = max(lp, key=lp.get)
            correct_letter = get_correct_letter(q)
            correct_list.append(model_choice == correct_letter)
            lp_vals = np.array([lp[c] for c in choice_letters])
            probs = np.exp(lp_vals - lp_vals.max())
            probs /= probs.sum()
            logprob_conf_list.append(float(probs.max()))
        except Exception:
            correct_list.append(False)
            logprob_conf_list.append(0.5)
        if (i + 1) % 200 == 0:
            logger.info(f"  {i+1}/{len(questions)} scored")

    # Save cache
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    save_dict = {
        "correct": np.array(correct_list, dtype=bool),
        "logprob_conf": np.array(logprob_conf_list),
    }
    for layer_idx, acts in all_acts.items():
        save_dict[f"layer_{layer_idx}"] = acts
    np.savez_compressed(cache_path, **save_dict)
    logger.info(f"Cached to {cache_path}")

    # Free GPU
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "activations": all_acts,
        "correct": np.array(correct_list, dtype=bool),
        "logprob_conf": np.array(logprob_conf_list),
    }


def load_model_vectors(short_name):
    """Load vectors and find best layers."""
    vdir = VECTOR_DIR / short_name
    if not vdir.exists():
        return None, None
    vectors = load_vectors(vdir)
    best_layers = {}
    for state_name, layer_vecs in vectors.items():
        best_layers[state_name] = max(layer_vecs.keys(), key=lambda l: layer_vecs[l].norm)
    return vectors, best_layers


def compute_transfer_matrix(qa_data, all_vectors, all_best_layers):
    """Compute the cross-model transfer matrix.

    For each pair (source_model, target_model) with matching hidden dims:
    Project target's QA activations onto source's vectors, compute correlation.

    Returns dict with transfer results.
    """
    results = {}
    model_shorts = list(qa_data.keys())

    for source in model_shorts:
        src_vecs, src_best = all_vectors.get(source), all_best_layers.get(source)
        if not src_vecs:
            continue
        src_config = get_model_config([m for m in MODELS if SHORT[m] == source][0])

        for target in model_shorts:
            tgt_config = get_model_config([m for m in MODELS if SHORT[m] == target][0])

            # Check dimension compatibility
            if src_config.hidden_dim != tgt_config.hidden_dim:
                continue

            pair_key = f"{source}_to_{target}"
            is_self = source == target
            tgt_acts = qa_data[target]["activations"]
            tgt_correct = qa_data[target]["correct"].astype(float)

            state_results = {}
            for state in TRACKING_STATES:
                if state not in src_vecs or state not in src_best:
                    continue

                src_layer = src_best[state]

                # Map source layer to target layer by relative depth
                relative_depth = src_layer / src_config.num_layers
                tgt_layer = int(round(relative_depth * tgt_config.num_layers))
                tgt_layer = min(tgt_layer, tgt_config.num_layers - 1)

                if tgt_layer not in tgt_acts:
                    continue

                vec = src_vecs[state][src_layer]
                acts = tgt_acts[tgt_layer]
                proj = compute_activation_projection(acts, vec)
                r, p = stats.pointbiserialr(tgt_correct, proj)

                state_results[state] = {
                    "r": float(r),
                    "p_value": float(p),
                    "source_layer": src_layer,
                    "target_layer": tgt_layer,
                    "is_self_transfer": is_self,
                }

            mean_abs_r = np.mean([abs(v["r"]) for v in state_results.values()]) if state_results else 0
            results[pair_key] = {
                "states": state_results,
                "mean_abs_r": float(mean_abs_r),
                "is_self": is_self,
                "hidden_dim": src_config.hidden_dim,
            }

    return results


def compute_retention(transfer_results):
    """Compute transfer retention: cross-model |r| / self-model |r|."""
    retention = {}
    model_shorts = set()
    for key in transfer_results:
        if "_to_" in key:
            idx = key.index("_to_")
            model_shorts.add(key[:idx])
            model_shorts.add(key[idx + 4:])

    for key, res in transfer_results.items():
        if res["is_self"]:
            continue
        # Key format: "modelA_to_modelB" — split on first "_to_"
        idx = key.index("_to_")
        src = key[:idx]
        tgt = key[idx + 4:]
        self_key = f"{src}_to_{src}"
        if self_key not in transfer_results:
            continue

        self_res = transfer_results[self_key]
        state_retention = {}
        for state in TRACKING_STATES:
            if state in res["states"] and state in self_res["states"]:
                self_r = abs(self_res["states"][state]["r"])
                cross_r = abs(res["states"][state]["r"])
                state_retention[state] = float(cross_r / self_r) if self_r > 0.01 else 0.0

        mean_ret = np.mean(list(state_retention.values())) if state_retention else 0
        retention[key] = {
            "states": state_retention,
            "mean_retention": float(mean_ret),
        }

    return retention


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    questions = load_science_questions(max_questions=2000)

    # Extract QA data for all models (with caching)
    qa_data = {}
    for model_name in MODELS:
        short = SHORT[model_name]
        logger.info(f"\n{'='*60}\nProcessing {short}\n{'='*60}")
        qa_data[short] = extract_qa_data(model_name, questions)

    # Load all vectors
    all_vectors = {}
    all_best_layers = {}
    for model_name in MODELS:
        short = SHORT[model_name]
        vecs, bls = load_model_vectors(short)
        if vecs:
            all_vectors[short] = vecs
            all_best_layers[short] = bls
            logger.info(f"Loaded vectors for {short}: {list(vecs.keys())}")

    # Compute transfer matrix
    logger.info("\nComputing cross-model transfer matrix...")
    transfer = compute_transfer_matrix(qa_data, all_vectors, all_best_layers)
    retention = compute_retention(transfer)

    # Build summary
    report = {
        "transfer_results": transfer,
        "retention": retention,
        "dim_groups": {str(k): [SHORT[m] for m in v] for k, v in DIM_GROUPS.items()},
        "num_questions": len(questions),
        "tracking_states": TRACKING_STATES,
    }

    report_path = FIG_DIR / "cross_model_transfer_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Saved report to {report_path}")

    # Print summary
    print("\n" + "="*70)
    print("CROSS-MODEL TRANSFER RESULTS")
    print("="*70)
    for key, res in sorted(transfer.items()):
        tag = " [SELF]" if res["is_self"] else ""
        print(f"\n{key} (dim={res['hidden_dim']}){tag}:")
        for state, sr in res["states"].items():
            print(f"  {state:20s}  r={sr['r']:+.3f}  p={sr['p_value']:.2e}")
        print(f"  {'mean |r|':20s}  {res['mean_abs_r']:.3f}")

    if retention:
        print("\n" + "="*70)
        print("TRANSFER RETENTION (cross-model |r| / self-model |r|)")
        print("="*70)
        for key, ret in sorted(retention.items()):
            print(f"\n{key}:")
            for state, r in ret["states"].items():
                print(f"  {state:20s}  {r:.1%}")
            print(f"  {'mean':20s}  {ret['mean_retention']:.1%}")

    print("\nDone.")


if __name__ == "__main__":
    main()
