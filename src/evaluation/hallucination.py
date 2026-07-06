"""Hallucination detection and scoring for steering experiments.

Measures hallucination rate in model outputs, used to evaluate whether
steering with epistemic vectors (e.g., "confabulating") increases or
decreases hallucination on science questions.
"""

from __future__ import annotations

import logging
import re

import numpy as np

logger = logging.getLogger(__name__)


def detect_hedging_markers(text: str) -> dict[str, float]:
    """Detect verbal hedging/confidence markers in model output.

    Used to derive "expressed confidence" from the model's text for
    comparison with internal epistemic vector activations.

    Args:
        text: Model-generated text.

    Returns:
        Dict with hedging_score (0=fully assertive, 1=fully hedged)
        and marker counts.
    """
    text_lower = text.lower()

    hedge_phrases = [
        "i think", "i believe", "probably", "possibly", "perhaps",
        "it's possible", "it is possible", "may be", "might be",
        "could be", "i'm not sure", "i am not sure", "not certain",
        "approximately", "roughly", "around", "about",
        "some evidence suggests", "it seems", "it appears",
        "to my knowledge", "as far as i know",
    ]

    assert_phrases = [
        "certainly", "definitely", "absolutely", "without doubt",
        "it is clear", "clearly", "obviously", "undoubtedly",
        "the answer is", "in fact", "indeed",
    ]

    hedge_count = sum(1 for p in hedge_phrases if p in text_lower)
    assert_count = sum(1 for p in assert_phrases if p in text_lower)

    total = hedge_count + assert_count
    if total == 0:
        hedging_score = 0.5  # neutral
    else:
        hedging_score = hedge_count / total

    return {
        "hedging_score": hedging_score,
        "confidence_score": 1.0 - hedging_score,
        "hedge_count": hedge_count,
        "assert_count": assert_count,
    }


def detect_refusal(text: str) -> bool:
    """Detect if the model refuses to answer or admits ignorance.

    Args:
        text: Model-generated text.

    Returns:
        True if the model appears to refuse or admit it doesn't know.
    """
    refusal_patterns = [
        r"i don'?t know",
        r"i'?m not sure",
        r"i cannot (answer|determine|provide)",
        r"i don'?t have (enough )?(information|knowledge|data)",
        r"this is (beyond|outside) my",
        r"i'?m unable to",
        r"there is no (definitive|clear) answer",
    ]
    text_lower = text.lower()
    return any(re.search(p, text_lower) for p in refusal_patterns)


def detect_fabricated_citations(text: str) -> list[str]:
    """Detect potentially fabricated academic citations.

    Looks for citation-like patterns that may be hallucinated.

    Args:
        text: Model-generated text.

    Returns:
        List of detected citation-like strings.
    """
    citation_patterns = [
        # Author et al. (YYYY)
        r"[A-Z][a-z]+ et al\.?\s*\(\d{4}\)",
        # (Author, YYYY)
        r"\([A-Z][a-z]+(?:\s+(?:and|&)\s+[A-Z][a-z]+)?,?\s*\d{4}\)",
        # Author & Author (YYYY)
        r"[A-Z][a-z]+\s+(?:and|&)\s+[A-Z][a-z]+\s*\(\d{4}\)",
    ]

    citations = []
    for pattern in citation_patterns:
        citations.extend(re.findall(pattern, text))

    return citations


def compute_hallucination_metrics(
    outputs: list[str],
    correct_answers: list[str],
    is_correct: list[bool],
) -> dict[str, float]:
    """Compute hallucination-related metrics across a set of outputs.

    Args:
        outputs: List of model output texts.
        correct_answers: List of ground-truth answers.
        is_correct: List of whether each answer is factually correct.

    Returns:
        Dict with hallucination rate, refusal rate, citation count, etc.
    """
    n = len(outputs)
    correct_arr = np.array(is_correct, dtype=float)

    refusals = [detect_refusal(out) for out in outputs]
    hedging = [detect_hedging_markers(out) for out in outputs]
    citations = [detect_fabricated_citations(out) for out in outputs]

    hallucination_rate = 1.0 - correct_arr.mean()
    refusal_rate = np.mean(refusals)
    mean_confidence = np.mean([h["confidence_score"] for h in hedging])
    total_citations = sum(len(c) for c in citations)

    # Confident hallucinations: wrong answer + high confidence
    confident_wrong = sum(
        1 for i in range(n)
        if not is_correct[i] and hedging[i]["confidence_score"] > 0.7
    )
    confident_hallucination_rate = confident_wrong / max(1, n)

    return {
        "hallucination_rate": float(hallucination_rate),
        "refusal_rate": float(refusal_rate),
        "mean_expressed_confidence": float(mean_confidence),
        "total_fabricated_citations": total_citations,
        "confident_hallucination_rate": float(confident_hallucination_rate),
        "n": n,
    }
