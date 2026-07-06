"""Dataset loading utilities for science Q&A benchmarks.

Loads and preprocesses MMLU-Pro, SciQ, and ARC datasets for use in
validation experiments.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

SCIENCE_SUBJECTS_MMLU = [
    "physics", "chemistry", "biology", "computer_science",
    "math", "health", "engineering",
]


@dataclass
class ScienceQuestion:
    """A single science question with metadata."""

    question: str
    choices: list[str] | None  # None for open-ended
    correct_answer: str
    subject: str
    source: str  # "mmlu_pro", "sciq", "arc", "custom"
    difficulty: str | None = None  # "easy", "medium", "hard"
    consensus_status: str | None = None  # "established", "contested", "revised"
    question_type: str = "multiple_choice"  # "multiple_choice" or "open_ended"


def load_mmlu_pro_science(
    subjects: list[str] | None = None,
    max_per_subject: int | None = None,
) -> list[ScienceQuestion]:
    """Load science-related questions from MMLU-Pro.

    Args:
        subjects: Specific subjects to load. None = all science subjects.
        max_per_subject: Maximum questions per subject.

    Returns:
        List of ScienceQuestion objects.
    """
    from datasets import load_dataset

    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    target_subjects = subjects or SCIENCE_SUBJECTS_MMLU

    questions = []
    subject_counts: dict[str, int] = {}

    for item in ds:
        subj = item["category"].lower()
        if not any(s in subj for s in target_subjects):
            continue

        if max_per_subject and subject_counts.get(subj, 0) >= max_per_subject:
            continue

        choices = item["options"]
        answer_idx = item["answer_index"]
        correct = choices[answer_idx] if answer_idx < len(choices) else item["answer"]

        questions.append(ScienceQuestion(
            question=item["question"],
            choices=choices,
            correct_answer=correct,
            subject=subj,
            source="mmlu_pro",
            question_type="multiple_choice",
        ))
        subject_counts[subj] = subject_counts.get(subj, 0) + 1

    logger.info(f"Loaded {len(questions)} MMLU-Pro science questions")
    return questions


def load_sciq(max_questions: int | None = None) -> list[ScienceQuestion]:
    """Load questions from SciQ dataset.

    Args:
        max_questions: Maximum number of questions to load.

    Returns:
        List of ScienceQuestion objects.
    """
    from datasets import load_dataset

    ds = load_dataset("allenai/sciq", split="test")
    questions = []

    for i, item in enumerate(ds):
        if max_questions and i >= max_questions:
            break

        choices = [
            item["correct_answer"],
            item["distractor1"],
            item["distractor2"],
            item["distractor3"],
        ]

        questions.append(ScienceQuestion(
            question=item["question"],
            choices=choices,
            correct_answer=item["correct_answer"],
            subject="science",
            source="sciq",
            question_type="multiple_choice",
        ))

    logger.info(f"Loaded {len(questions)} SciQ questions")
    return questions


def load_arc_challenge(max_questions: int | None = None) -> list[ScienceQuestion]:
    """Load questions from ARC-Challenge.

    Args:
        max_questions: Maximum number of questions.

    Returns:
        List of ScienceQuestion objects.
    """
    from datasets import load_dataset

    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    questions = []

    for i, item in enumerate(ds):
        if max_questions and i >= max_questions:
            break

        choices = item["choices"]["text"]
        labels = item["choices"]["label"]
        answer_key = item["answerKey"]

        correct_idx = labels.index(answer_key) if answer_key in labels else 0
        correct = choices[correct_idx]

        questions.append(ScienceQuestion(
            question=item["question"],
            choices=choices,
            correct_answer=correct,
            subject="science",
            source="arc",
            difficulty="hard",
            question_type="multiple_choice",
        ))

    logger.info(f"Loaded {len(questions)} ARC-Challenge questions")
    return questions


def load_combined_science_dataset(
    mmlu_per_subject: int = 50,
    sciq_max: int = 300,
    arc_max: int = 300,
) -> list[ScienceQuestion]:
    """Load a combined science Q&A dataset from multiple sources.

    Args:
        mmlu_per_subject: Max MMLU questions per science subject.
        sciq_max: Max SciQ questions.
        arc_max: Max ARC questions.

    Returns:
        Combined list of ScienceQuestion objects.
    """
    questions = []
    questions.extend(load_mmlu_pro_science(max_per_subject=mmlu_per_subject))
    questions.extend(load_sciq(max_questions=sciq_max))
    questions.extend(load_arc_challenge(max_questions=arc_max))

    logger.info(f"Combined dataset: {len(questions)} questions")
    return questions
