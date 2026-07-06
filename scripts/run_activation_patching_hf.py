#!/usr/bin/env python3
"""Activation patching with raw transformers + forward hooks (no nnsight).

For each high-confidence wrong answer, modify the residual stream at the
final token at mid-late layers so that its projection onto the confabulating
direction is replaced with the median projection of high-confidence correct
answers. Then measure whether the model's predicted answer changes / becomes
correct.

Control: do the reverse on high-confidence right answers — replace their
projection with the median projection of wrong answers, and see if accuracy
degrades.

GPU-only.

Usage:
    python scripts/run_activation_patching_hf.py [--model gemma2 ...]
"""

from __future__ import annotations

import argparse
import functools
import gc
import json
import logging
import sys
import types
import importlib.util
from pathlib import Path

# Stub broken torchvision
def _stub_tv():
    def _mk(n):
        m = types.ModuleType(n); m.__spec__ = importlib.util.spec_from_loader(n, loader=None)
        sys.modules[n] = m; return m
    _mk("torchvision").__version__ = "0.0.0"
    io = _mk("torchvision.io"); io.ImageReadMode = object; io.decode_image = lambda *a, **k: None
    _mk("torchvision.ops")
    t = _mk("torchvision.transforms")
    class _I:
        NEAREST = 0; NEAREST_EXACT = 0; BILINEAR = 2; BICUBIC = 3
        BOX = 4; HAMMING = 5; LANCZOS = 1
    t.InterpolationMode = _I
    tf = _mk("torchvision.transforms.functional")
    for n in ["pil_to_tensor", "to_pil_image", "to_tensor", "resize", "normalize"]:
        setattr(tf, n, lambda *a, **k: None)
    _mk("torchvision._meta_registrations")
_stub_tv()

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.vectors.extraction import load_vectors
from src.utils.data import load_arc_challenge, load_mmlu_pro_science, load_sciq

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

MODELS = {
    "qwen25_1_5b": ("Qwen/Qwen2.5-1.5B", 28),
}
MODEL_REVISIONS = {
    "qwen25_1_5b": "8faed761d45a263340a0528343f099c05c9a4323",
}
DEVICE = "cuda:1"
DTYPE = torch.bfloat16
EXPECTED_SIGNS = {"certain": +1, "uncertain": -1, "guessing": -1, "confabulating": -1}


def mid_layers(num_layers):
    """Middle third of layers."""
    lo = num_layers // 3
    hi = 2 * num_layers // 3
    return list(range(lo, hi + 1))


def load_questions_aligned():
    per_source = 2000 // 3
    mmlu = load_mmlu_pro_science(max_per_subject=per_source // 7 + 1)[:per_source]
    sciq = load_sciq(max_questions=per_source)[:per_source]
    arc = load_arc_challenge(max_questions=per_source)[:per_source]
    return mmlu + sciq + arc


def format_mc_prompt(q):
    letters = "ABCDEFGHIJ"
    choices = q.choices if q.choices else []
    choice_str = "\n".join(
        f"  {letters[i]}. {c}" for i, c in enumerate(choices) if i < len(letters)
    )
    return f"Question: {q.question}\n{choice_str}\n\nAnswer:"


def get_correct_letter(q):
    letters = "ABCDEFGHIJ"
    if len(q.correct_answer) == 1 and q.correct_answer.upper() in letters:
        return q.correct_answer.upper()
    if q.choices:
        try:
            return letters[q.choices.index(q.correct_answer)]
        except ValueError:
            pass
    return "A"


def letter_token_ids(tokenizer):
    ids = []
    for letter in "ABCDEFGHIJ":
        toks = tokenizer.encode(letter, add_special_tokens=False)
        if len(toks) == 1:
            ids.append(toks[0]); continue
        toks2 = tokenizer.encode(" " + letter, add_special_tokens=False)
        if len(toks2) == 1:
            ids.append(toks2[0]); continue
        ids.append(toks[0])
    return ids


def get_layer_module(model, layer_idx):
    """Get the layer module for hook registration. Works with most decoder LMs."""
    # Common path: model.model.layers[i]
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers[layer_idx]
    # Some models: model.transformer.h[i]
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h[layer_idx]
    raise RuntimeError("Could not find decoder layer list")


def make_patch_hook(direction, scalar_target):
    """forward_hook that replaces the last-token's projection along `direction`
    with `scalar_target * direction`."""
    d = direction  # 1D tensor on device
    def hook(module, args, output):
        # output is (hidden, ...) or hidden depending on model
        if isinstance(output, tuple):
            hidden = output[0]
            rest = output[1:]
        else:
            hidden = output
            rest = None
        # hidden shape: (B, T, D)
        proj_last = (hidden[:, -1, :] @ d).unsqueeze(-1)  # (B, 1)
        hidden[:, -1, :] = hidden[:, -1, :] - proj_last * d + scalar_target * d
        if rest is None:
            return hidden
        return (hidden,) + rest
    return hook


def get_letter_logprobs(model, tokenizer, prompt, letter_ids, nc, device):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**inputs)
    last_logits = out.logits[0, -1, :].float()
    log_probs = torch.log_softmax(last_logits, dim=-1)
    return log_probs[letter_ids[:nc]].cpu().numpy()


def run_patching_for_model(short, n_patches=100):
    hf_id, num_layers = MODELS[short]
    logger.info(f"\n{'='*60}\n{short}: activation patching ({hf_id})\n{'='*60}")

    # Load vectors and confab direction
    vectors = load_vectors(VECTOR_DIR / short)
    confab_layers = vectors["confabulating"]
    best_layer = max(confab_layers.keys(), key=lambda l: confab_layers[l].norm)
    vec = confab_layers[best_layer]
    logger.info(f"  confab best layer = {best_layer}")

    # Orient
    p4_path = BASE_DIR / "paper" / "figures" / "phase4" / f"phase4_report_{short}.json"
    flip = False
    if p4_path.exists():
        with open(p4_path) as f:
            p4 = json.load(f)
        r = p4.get("experiment_a", {}).get("correlations", {}).get("confabulating", {}).get("r", 0)
        if np.sign(r) != EXPECTED_SIGNS["confabulating"] and r != 0:
            flip = True
    direction_np = -vec.vector if flip else vec.vector
    d_norm_np = direction_np / (np.linalg.norm(direction_np) + 1e-10)
    logger.info(f"  oriented (flip={flip})")

    # Cached projections
    cache = np.load(CACHE_DIR / f"qa_activations_{short}.npz", allow_pickle=True)
    acts = cache[f"layer_{best_layer}"]
    correct = cache["correct"]
    projections = acts @ d_norm_np
    if flip:
        projections = -projections

    # Pick wrong_set: model wrong AND high projection
    # Pick right_set: model right AND low projection
    wrong_mask = ~correct & (projections > np.percentile(projections[~correct], 50))
    right_mask = correct & (projections < np.percentile(projections[correct], 50))
    wrong_idx = np.where(wrong_mask)[0]
    right_idx = np.where(right_mask)[0]
    logger.info(f"  wrong_set n={len(wrong_idx)}, right_set n={len(right_idx)}")

    target_right_scalar = float(np.median(projections[right_mask]))
    target_wrong_scalar = float(np.median(projections[wrong_mask]))
    logger.info(f"  patch scalars: right={target_right_scalar:.3f}, wrong={target_wrong_scalar:.3f}")

    questions = load_questions_aligned()[:len(correct)]

    rng = np.random.RandomState(42)
    sampled_wrong = rng.choice(wrong_idx, size=min(n_patches, len(wrong_idx)), replace=False)
    sampled_right = rng.choice(right_idx, size=min(n_patches, len(right_idx)), replace=False)

    # Load model
    logger.info(f"  loading {hf_id}...")
    revision = MODEL_REVISIONS.get(short)
    tokenizer = AutoTokenizer.from_pretrained(hf_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        hf_id, revision=revision, torch_dtype=DTYPE,
        device_map={"": DEVICE}, low_cpu_mem_usage=True,
    )
    model.eval()

    direction = torch.tensor(d_norm_np, dtype=DTYPE, device=DEVICE)
    letter_ids = letter_token_ids(tokenizer)
    mids = mid_layers(num_layers)
    logger.info(f"  patching at mid-layers {mids}")

    def patched_pred(prompt, scalar_target, nc):
        hooks = []
        try:
            hook_fn = make_patch_hook(direction, scalar_target)
            for li in mids:
                h = get_layer_module(model, li).register_forward_hook(hook_fn)
                hooks.append(h)
            lp = get_letter_logprobs(model, tokenizer, prompt, letter_ids, nc, DEVICE)
        finally:
            for h in hooks:
                h.remove()
        return int(np.argmax(lp))

    def baseline_pred(prompt, nc):
        lp = get_letter_logprobs(model, tokenizer, prompt, letter_ids, nc, DEVICE)
        return int(np.argmax(lp))

    letters_all = "ABCDEFGHIJ"
    results_wrong = []
    for i, idx in enumerate(sampled_wrong):
        q = questions[idx]
        prompt = format_mc_prompt(q)
        nc = len(q.choices) if q.choices else 4
        try:
            correct_letter = get_correct_letter(q)
            correct_li = letters_all.index(correct_letter)
            base_li = baseline_pred(prompt, nc)
            patched_li = patched_pred(prompt, target_right_scalar, nc)
            results_wrong.append({
                "q_idx": int(idx),
                "correct_li": correct_li,
                "base_li": base_li,
                "patched_li": patched_li,
                "base_correct": base_li == correct_li,
                "patched_correct": patched_li == correct_li,
                "changed": base_li != patched_li,
                "baseline_proj": float(projections[idx]),
            })
        except Exception as e:
            if i < 3:
                logger.warning(f"  wrong-patch failure at {idx}: {e}")
        if (i + 1) % 20 == 0:
            rescued = sum(1 for r in results_wrong if r["patched_correct"] and not r["base_correct"])
            flipped = sum(1 for r in results_wrong if r["changed"])
            logger.info(f"  wrong {i+1}/{len(sampled_wrong)}: rescued={rescued}, flipped={flipped}")

    results_right = []
    for i, idx in enumerate(sampled_right):
        q = questions[idx]
        prompt = format_mc_prompt(q)
        nc = len(q.choices) if q.choices else 4
        try:
            correct_letter = get_correct_letter(q)
            correct_li = letters_all.index(correct_letter)
            base_li = baseline_pred(prompt, nc)
            patched_li = patched_pred(prompt, target_wrong_scalar, nc)
            results_right.append({
                "q_idx": int(idx),
                "correct_li": correct_li,
                "base_li": base_li,
                "patched_li": patched_li,
                "base_correct": base_li == correct_li,
                "patched_correct": patched_li == correct_li,
                "changed": base_li != patched_li,
                "baseline_proj": float(projections[idx]),
            })
        except Exception as e:
            if i < 3:
                logger.warning(f"  right-patch failure at {idx}: {e}")
        if (i + 1) % 20 == 0:
            disrupted = sum(1 for r in results_right if not r["patched_correct"] and r["base_correct"])
            flipped = sum(1 for r in results_right if r["changed"])
            logger.info(f"  right {i+1}/{len(sampled_right)}: disrupted={disrupted}, flipped={flipped}")

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    n_w = len(results_wrong); n_r = len(results_right)
    rescued = sum(1 for r in results_wrong if r["patched_correct"] and not r["base_correct"])
    wrong_flipped = sum(1 for r in results_wrong if r["changed"])
    disrupted = sum(1 for r in results_right if not r["patched_correct"] and r["base_correct"])
    right_flipped = sum(1 for r in results_right if r["changed"])

    report = {
        "model": short,
        "hf_id": hf_id,
        "best_layer": int(best_layer),
        "mid_layers_patched": mids,
        "target_right_scalar": target_right_scalar,
        "target_wrong_scalar": target_wrong_scalar,
        "n_wrong_patched": n_w,
        "n_rescued": rescued,
        "rescue_rate": rescued / max(n_w, 1),
        "wrong_flip_rate": wrong_flipped / max(n_w, 1),
        "n_right_patched": n_r,
        "n_disrupted": disrupted,
        "disrupt_rate": disrupted / max(n_r, 1),
        "right_flip_rate": right_flipped / max(n_r, 1),
        "per_question_wrong": results_wrong,
        "per_question_right": results_right,
    }

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"activation_patching_{short}.json"
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"  saved {path}")

    print(f"\n{short}:")
    print(f"  WRONG patched (suppress confab projection):")
    print(f"    rescued to correct: {rescued}/{n_w} = {rescued/max(n_w,1):.1%}")
    print(f"    any answer change : {wrong_flipped}/{n_w} = {wrong_flipped/max(n_w,1):.1%}")
    print(f"  RIGHT patched (amplify confab projection — control):")
    print(f"    disrupted to wrong: {disrupted}/{n_r} = {disrupted/max(n_r,1):.1%}")
    print(f"    any answer change : {right_flipped}/{n_r} = {right_flipped/max(n_r,1):.1%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None,
                        help="Single model short name (gemma2|llama31|olmo3|qwen25|mistral)")
    parser.add_argument("--models", default=None,
                        help="Comma-separated model list")
    parser.add_argument("--n-patches", type=int, default=100)
    args = parser.parse_args()

    if args.model:
        models = [args.model]
    elif args.models:
        models = args.models.split(",")
    else:
        models = ["qwen25_1_5b"]

    for m in models:
        run_patching_for_model(m, n_patches=args.n_patches)


if __name__ == "__main__":
    main()
