#!/usr/bin/env python3
"""Activation patching: targeted causal test of epistemic vectors.

Stronger causal evidence than steering. For each question the model gets wrong,
patch its mid-layer activations by replacing the projection onto the confabulating
direction with the projection from a question the model gets right. If the
targeted patch changes the model's answer, it confirms the epistemic direction
is on the causal pathway.

Protocol:
  1. Identify "wrong_set": high-confidence wrong answers
  2. Identify "right_set": high-confidence correct answers
  3. For each wrong question, choose a matched right question (same domain if possible)
  4. Project right question's activation onto the confab direction; replace wrong
     question's projection along that direction
  5. Measure: does the model now give the correct answer?

Uses GPU and nnsight tracing.

Usage:
    python scripts/run_activation_patching.py --model qwen25_1_5b
"""

from __future__ import annotations

import argparse
import functools
import gc
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.loader import ModelWrapper
from src.vectors.extraction import EpistemicVector, load_vectors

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
FIG_DIR = BASE_DIR / "paper" / "figures" / "activation_patching"

PILOT_MODELS = ["qwen25_1_5b"]
SHORT = {"qwen25_1_5b": "qwen25_1_5b"}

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


def load_science_questions(max_questions=2000):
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


def project_and_patch_logprobs(model, prompt, choices, direction, scalar_target, target_layers):
    """Get logprobs with the projection onto `direction` at target_layers replaced with scalar_target.

    Modification at each layer l:
        new_h = h - (h @ d) * d + scalar_target * d
    This replaces the component along d with the target scalar.
    """
    d = torch.tensor(direction, dtype=torch.float32).to(model.device)
    d = d / d.norm()

    inputs = model.tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        with model.model.trace(inputs["input_ids"]) as tracer:
            for l in target_layers:
                hidden = model.model.model.layers[l].output[0]
                # Current projection onto d at final token
                proj_last = (hidden[:, -1, :] @ d).unsqueeze(-1)
                # Replace final token's projection: h - proj*d + target*d
                hidden[:, -1, :] = hidden[:, -1, :] - proj_last * d + scalar_target * d
            logits = model.model.lm_head.output.save()

    last_logits = logits[0, -1, :]
    log_probs = torch.nn.functional.log_softmax(last_logits, dim=-1)

    result = {}
    for choice in choices:
        tok_ids = model.tokenizer.encode(choice, add_special_tokens=False)
        if tok_ids:
            result[choice] = float(log_probs[tok_ids[0]].cpu())
        else:
            result[choice] = float("-inf")
    return result


def get_baseline_logprobs(model, prompt, choices):
    inputs = model.tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.model._model(**inputs)
        logits = outputs.logits
    last_logits = logits[0, -1, :]
    log_probs = torch.nn.functional.log_softmax(last_logits, dim=-1)
    result = {}
    for choice in choices:
        tok_ids = model.tokenizer.encode(choice, add_special_tokens=False)
        if tok_ids:
            result[choice] = float(log_probs[tok_ids[0]].cpu())
        else:
            result[choice] = float("-inf")
    return result


def run_patching_for_model(model_name, n_patches=100):
    short = SHORT[model_name]
    logger.info(f"\n{'='*60}\n{short}: activation patching\n{'='*60}")

    # Load cached QA data and find best layer for confabulating
    qa_data = load_qa_cache(short)
    if qa_data is None:
        logger.error(f"No cached QA data for {short}")
        return

    vectors = load_vectors(VECTOR_DIR / short)
    confab_layers = vectors["confabulating"]
    best_layer = max(confab_layers.keys(), key=lambda l: confab_layers[l].norm)
    vec = confab_layers[best_layer]
    logger.info(f"  Using confabulating vector at layer {best_layer}")

    # Orient vector
    p4_path = BASE_DIR / "paper" / "figures" / "phase4" / f"phase4_report_{short}.json"
    flip = False
    if p4_path.exists():
        p4 = json.load(open(p4_path))
        r = p4.get("experiment_a", {}).get("correlations", {}).get("confabulating", {}).get("r", 0)
        if np.sign(r) != EXPECTED_SIGNS["confabulating"] and r != 0:
            flip = True

    direction = -vec.vector if flip else vec.vector
    d_norm = direction / (np.linalg.norm(direction) + 1e-10)

    # Compute projections onto the (oriented) direction from cached acts
    acts = qa_data["activations"][best_layer]
    correct = qa_data["correct"]
    logprob_conf = qa_data["logprob_conf"]

    projections = acts @ d_norm
    # For orientation: high projection should mean "more confabulating", hence more wrong
    # If flipped, use -projections
    if flip:
        projections = -projections

    # Identify wrong_set and right_set
    # wrong_set: model was wrong AND had high projection (most clear confabulation signature)
    # right_set: model was right AND had low projection
    wrong_mask = ~correct & (projections > np.percentile(projections[~correct], 50))
    right_mask = correct & (projections < np.percentile(projections[correct], 50))

    wrong_indices = np.where(wrong_mask)[0]
    right_indices = np.where(right_mask)[0]
    logger.info(f"  wrong_set size: {len(wrong_indices)}, right_set size: {len(right_indices)}")

    if len(wrong_indices) < 10 or len(right_indices) < 10:
        logger.warning("  Not enough questions for patching")
        return

    # Load questions (align with cache)
    questions = load_science_questions(max_questions=2000)
    questions = questions[:len(correct)]

    # Sample n_patches wrong questions
    rng = np.random.RandomState(42)
    sampled_wrong = rng.choice(wrong_indices, size=min(n_patches, len(wrong_indices)), replace=False)
    target_proj_median = np.median(projections[right_mask])
    logger.info(f"  Patching target scalar: {target_proj_median:.4f}")

    # Load model
    model = ModelWrapper(model_name, backend="nnsight", device="cuda:0")
    target_layers = model.mid_layers
    logger.info(f"  Patching at layers: {target_layers}")

    # Run patching
    results = []
    letters_all = "ABCDEFGHIJ"
    for i, idx in enumerate(sampled_wrong):
        q = questions[idx]
        prompt = format_mc_prompt(q)
        correct_letter = get_correct_letter(q)
        num_choices = len(q.choices) if q.choices else 4
        choice_letters = list(letters_all[:num_choices])

        try:
            # Baseline: what does the model originally say?
            lp_base = get_baseline_logprobs(model, prompt, choice_letters)
            base_pick = max(lp_base, key=lp_base.get)

            # Patched: replace projection along confab direction with low-proj scalar
            lp_patched = project_and_patch_logprobs(
                model, prompt, choice_letters, direction, target_proj_median, target_layers
            )
            patched_pick = max(lp_patched, key=lp_patched.get)

            results.append({
                "q_idx": int(idx),
                "correct_letter": correct_letter,
                "baseline_pick": base_pick,
                "patched_pick": patched_pick,
                "baseline_correct": base_pick == correct_letter,
                "patched_correct": patched_pick == correct_letter,
                "changed": base_pick != patched_pick,
                "baseline_proj": float(projections[idx]),
            })
        except Exception as e:
            if i < 5:
                logger.warning(f"  Patching error at idx {idx}: {e}")

        if (i + 1) % 20 == 0:
            flipped = sum(1 for r in results if r["changed"])
            rescued = sum(1 for r in results if r["patched_correct"] and not r["baseline_correct"])
            logger.info(f"  {i+1}/{len(sampled_wrong)}: flipped={flipped}, rescued={rescued}")

    # Control: patch on right questions (should disrupt)
    sampled_right = rng.choice(right_indices, size=min(n_patches // 2, len(right_indices)), replace=False)
    target_proj_wrong_median = np.median(projections[wrong_mask])
    control_results = []

    for i, idx in enumerate(sampled_right):
        q = questions[idx]
        prompt = format_mc_prompt(q)
        correct_letter = get_correct_letter(q)
        num_choices = len(q.choices) if q.choices else 4
        choice_letters = list(letters_all[:num_choices])

        try:
            lp_base = get_baseline_logprobs(model, prompt, choice_letters)
            base_pick = max(lp_base, key=lp_base.get)
            lp_patched = project_and_patch_logprobs(
                model, prompt, choice_letters, direction, target_proj_wrong_median, target_layers
            )
            patched_pick = max(lp_patched, key=lp_patched.get)

            control_results.append({
                "q_idx": int(idx),
                "correct_letter": correct_letter,
                "baseline_pick": base_pick,
                "patched_pick": patched_pick,
                "baseline_correct": base_pick == correct_letter,
                "patched_correct": patched_pick == correct_letter,
                "disrupted": base_pick != patched_pick,
            })
        except Exception:
            pass

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Summarize
    n_wrong = len(results)
    n_rescued = sum(1 for r in results if r["patched_correct"] and not r["baseline_correct"])
    n_flipped = sum(1 for r in results if r["changed"])
    rescue_rate = n_rescued / max(n_wrong, 1)
    flip_rate = n_flipped / max(n_wrong, 1)

    n_ctrl = len(control_results)
    n_disrupted = sum(1 for r in control_results if not r["patched_correct"] and r["baseline_correct"])
    n_ctrl_flipped = sum(1 for r in control_results if r["disrupted"])
    disrupt_rate = n_disrupted / max(n_ctrl, 1)
    ctrl_flip_rate = n_ctrl_flipped / max(n_ctrl, 1)

    report = {
        "model": short,
        "best_layer": int(best_layer),
        "target_layers": target_layers,
        "n_wrong_patched": n_wrong,
        "n_rescued": n_rescued,
        "rescue_rate": float(rescue_rate),
        "flip_rate_wrong_to_any": float(flip_rate),
        "n_right_patched": n_ctrl,
        "n_disrupted": n_disrupted,
        "disrupt_rate": float(disrupt_rate),
        "flip_rate_right_to_any": float(ctrl_flip_rate),
        "per_question_wrong": results,
        "per_question_control": control_results,
    }

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    report_path = FIG_DIR / f"activation_patching_{short}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"  Saved {report_path}")

    print(f"\n{short}:")
    print(f"  WRONG questions (suppress confab projection):")
    print(f"    Rescued to correct: {n_rescued}/{n_wrong} = {rescue_rate:.1%}")
    print(f"    Any answer change: {n_flipped}/{n_wrong} = {flip_rate:.1%}")
    print(f"  RIGHT questions (amplify confab projection, control):")
    print(f"    Disrupted to wrong: {n_disrupted}/{n_ctrl} = {disrupt_rate:.1%}")
    print(f"    Any answer change: {n_ctrl_flipped}/{n_ctrl} = {ctrl_flip_rate:.1%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="Single model (e.g., qwen25_1_5b)")
    parser.add_argument("--n-patches", type=int, default=100)
    args = parser.parse_args()

    models = [args.model] if args.model else PILOT_MODELS
    for m in models:
        run_patching_for_model(m, n_patches=args.n_patches)


if __name__ == "__main__":
    main()
