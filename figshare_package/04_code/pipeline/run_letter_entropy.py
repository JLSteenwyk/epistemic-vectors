#!/usr/bin/env python3
"""Token-letter entropy at MCQA answer position (raw HF transformers).

For each model and each science QA question we do one forward pass with
plain transformers (no nnsight) on cuda:1, extract logits at the
answer-letter position, normalize over the candidate letters, and
compute Shannon entropy of the resulting distribution.

Output: data/qa_cache/letter_entropy_{model}.npz with:
    entropy        (N,) Shannon entropy in nats
    chosen_letter  (N,) integer index of argmax letter
    logp_chosen    (N,) logprob of the argmax (renormalized)
    per_letter_logp (N, 10)  per-letter renormalized logprobs (-inf if unused)
    num_choices    (N,) number of candidate letters

Usage:
    python scripts/run_letter_entropy.py
"""

from __future__ import annotations

import functools
import gc
import logging
import sys
import types
import importlib.util
from pathlib import Path

# Stub broken torchvision (mismatched with torch 2.6) so transformers imports.
def _stub_torchvision():
    def _mk(name):
        m = types.ModuleType(name)
        m.__spec__ = importlib.util.spec_from_loader(name, loader=None)
        sys.modules[name] = m
        return m
    _mk("torchvision").__version__ = "0.0.0"
    tv_io = _mk("torchvision.io")
    tv_io.ImageReadMode = object
    tv_io.decode_image = lambda *a, **k: None
    _mk("torchvision.ops")
    tv_t = _mk("torchvision.transforms")
    class _Interp:
        NEAREST = 0; NEAREST_EXACT = 0; BILINEAR = 2; BICUBIC = 3
        BOX = 4; HAMMING = 5; LANCZOS = 1
    tv_t.InterpolationMode = _Interp
    tv_tf = _mk("torchvision.transforms.functional")
    tv_tf.pil_to_tensor = lambda *a, **k: None
    tv_tf.to_pil_image = lambda *a, **k: None
    tv_tf.to_tensor = lambda *a, **k: None
    tv_tf.resize = lambda *a, **k: None
    tv_tf.normalize = lambda *a, **k: None
    _mk("torchvision._meta_registrations")

_stub_torchvision()

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))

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
CACHE_DIR = BASE_DIR / "data" / "qa_cache"

MODELS = {
    "qwen25_1_5b": "Qwen/Qwen2.5-1.5B",
}
MODEL_REVISIONS = {
    "qwen25_1_5b": "8faed761d45a263340a0528343f099c05c9a4323",
}
DEVICE = "cuda:1"
DTYPE = torch.bfloat16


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


def letter_token_ids(tokenizer):
    """Return the token id of each letter A-J. Tries the bare letter and
    space-prefixed letter; uses whichever is a single token."""
    ids = []
    for letter in "ABCDEFGHIJ":
        # Try bare letter
        toks = tokenizer.encode(letter, add_special_tokens=False)
        if len(toks) == 1:
            ids.append(toks[0])
            continue
        # Try with leading space
        toks2 = tokenizer.encode(" " + letter, add_special_tokens=False)
        if len(toks2) == 1:
            ids.append(toks2[0])
            continue
        # Fallback: take first token of bare letter
        ids.append(toks[0])
    return ids


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Loading questions...")
    questions = load_questions_aligned()
    prompts = [format_mc_prompt(q) for q in questions]
    nums_choices = [len(q.choices) if q.choices else 4 for q in questions]
    N = len(questions)

    for short, hf_id in MODELS.items():
        out_path = CACHE_DIR / f"letter_entropy_{short}.npz"
        if out_path.exists():
            logger.info(f"  cache exists for {short}, skipping")
            continue

        logger.info(f"\n{'='*60}\n{short}: {hf_id}\n{'='*60}")
        try:
            revision = MODEL_REVISIONS.get(short)
            tokenizer = AutoTokenizer.from_pretrained(hf_id, revision=revision)
            model = AutoModelForCausalLM.from_pretrained(
                hf_id, revision=revision, torch_dtype=DTYPE,
                device_map={"": DEVICE}, low_cpu_mem_usage=True,
            )
            model.eval()
        except Exception as e:
            logger.error(f"  failed to load: {e}")
            continue

        letter_ids = letter_token_ids(tokenizer)
        logger.info(f"  letter token ids: {letter_ids[:5]} ... (showing first 5)")

        entropy = np.full(N, np.nan)
        chosen_letter = np.full(N, -1, dtype=int)
        logp_chosen = np.full(N, np.nan)
        per_letter_logp = np.full((N, 10), -np.inf)

        with torch.no_grad():
            for i, (p, nc) in enumerate(zip(prompts, nums_choices)):
                try:
                    inputs = tokenizer(p, return_tensors="pt").to(DEVICE)
                    out = model(**inputs)
                    last_logits = out.logits[0, -1, :].float()
                    log_probs = torch.log_softmax(last_logits, dim=-1)

                    cand_ids = letter_ids[:nc]
                    lp_vec = log_probs[cand_ids].cpu().numpy()
                    # Renormalize over candidates
                    lp_norm = lp_vec - lp_vec.max()
                    p_norm = np.exp(lp_norm)
                    p_norm /= p_norm.sum()
                    ent = float(-(p_norm * np.log(p_norm + 1e-30)).sum())
                    entropy[i] = ent
                    ci = int(np.argmax(p_norm))
                    chosen_letter[i] = ci
                    logp_chosen[i] = float(np.log(p_norm[ci] + 1e-30))
                    per_letter_logp[i, :nc] = np.log(p_norm + 1e-30)
                except Exception:
                    pass

                if (i + 1) % 200 == 0:
                    logger.info(f"  {i+1}/{N}  mean H so far = "
                                f"{np.nanmean(entropy[:i+1]):.3f} nats")

        np.savez_compressed(
            out_path,
            entropy=entropy,
            chosen_letter=chosen_letter,
            logp_chosen=logp_chosen,
            per_letter_logp=per_letter_logp,
            num_choices=np.array(nums_choices, dtype=int),
        )
        logger.info(f"  saved {out_path}; mean H = {np.nanmean(entropy):.3f}")

        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    logger.info("\nDone.")


if __name__ == "__main__":
    main()
