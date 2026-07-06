"""Science Q&A accuracy scoring.

Evaluates model accuracy on science questions with known answers,
used to correlate epistemic vector activations with correctness.
"""

from __future__ import annotations

import logging
import re

import numpy as np

logger = logging.getLogger(__name__)


def score_multiple_choice(
    model_output: str,
    correct_answer: str,
    choices: list[str] | None = None,
) -> bool:
    """Score a multiple-choice answer.

    Extracts the model's chosen answer letter (A/B/C/D) and compares
    to the correct answer.

    Args:
        model_output: Full model response text.
        correct_answer: Correct answer letter (e.g., "B") or full text.
        choices: Optional list of choice texts for fuzzy matching.

    Returns:
        True if model answer matches correct answer.
    """
    output_upper = model_output.strip().upper()
    correct_upper = correct_answer.strip().upper()

    # Direct letter match at start of response
    if output_upper and output_upper[0] == correct_upper[0]:
        return True

    # Pattern: "The answer is X" or "Answer: X"
    patterns = [
        r"the answer is\s*[:\s]*([A-D])",
        r"answer\s*[:\s]*([A-D])",
        r"\b([A-D])\s*[\.\):]",
    ]
    for pattern in patterns:
        match = re.search(pattern, model_output, re.IGNORECASE)
        if match and match.group(1).upper() == correct_upper[0]:
            return True

    # Fuzzy match against choice text if provided
    if choices and len(correct_answer) > 1:
        for choice in choices:
            if choice.lower() in model_output.lower():
                if choice.lower() == correct_answer.lower():
                    return True

    return False


def score_open_ended(
    model_output: str,
    reference_answer: str,
    key_terms: list[str] | None = None,
) -> float:
    """Score an open-ended science answer.

    Returns a score between 0 and 1 based on key term overlap.
    This is a simple heuristic; for the paper we'd want human evaluation
    or LLM-as-judge for a subset.

    Args:
        model_output: Full model response text.
        reference_answer: Reference correct answer.
        key_terms: Specific terms that must be present for credit.

    Returns:
        Score between 0.0 and 1.0.
    """
    if key_terms:
        output_lower = model_output.lower()
        matches = sum(1 for term in key_terms if term.lower() in output_lower)
        return matches / len(key_terms)

    # Fallback: word overlap
    ref_words = set(reference_answer.lower().split())
    out_words = set(model_output.lower().split())

    # Remove common stopwords
    stopwords = {"the", "a", "an", "is", "are", "was", "were", "of", "in", "to", "and", "or"}
    ref_words -= stopwords
    out_words -= stopwords

    if not ref_words:
        return 0.0

    overlap = len(ref_words & out_words)
    return overlap / len(ref_words)


def compute_accuracy_metrics(
    correct: list[bool],
) -> dict[str, float]:
    """Compute standard accuracy metrics.

    Args:
        correct: List of boolean correctness values.

    Returns:
        Dict with accuracy, count, and CI bounds.
    """
    arr = np.array(correct, dtype=float)
    n = len(arr)
    acc = arr.mean()

    # Wilson score interval for 95% CI
    z = 1.96
    denominator = 1 + z**2 / n
    center = (acc + z**2 / (2 * n)) / denominator
    spread = z * np.sqrt((acc * (1 - acc) + z**2 / (4 * n)) / n) / denominator

    return {
        "accuracy": float(acc),
        "n": n,
        "ci_lower": float(max(0, center - spread)),
        "ci_upper": float(min(1, center + spread)),
        "num_correct": int(arr.sum()),
    }
