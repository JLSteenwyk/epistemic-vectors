"""Epistemic state taxonomy.

Defines the 15 epistemic states organized into 4 categories, with precise
definitions grounded in epistemology and philosophy of science.

Each state is defined by:
- A formal definition
- How it manifests in LLM behavior
- Example contrastive scenarios for vector extraction
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class EpistemicCategory(str, Enum):
    """Top-level categories organizing the epistemic state space."""

    SELF_KNOWLEDGE = "self_knowledge"
    WORLD_KNOWLEDGE = "world_knowledge"
    REASONING_MODE = "reasoning_mode"
    EPISTEMIC_STANCE = "epistemic_stance"


@dataclass
class EpistemicState:
    """A single epistemic state in the taxonomy."""

    name: str
    category: EpistemicCategory
    definition: str
    behavioral_signature: str
    example_present: str  # Example vignette where state is present
    example_neutral: str  # Matched neutral baseline

    @property
    def id(self) -> str:
        return self.name.lower().replace("-", "_").replace(" ", "_")


# ---------------------------------------------------------------------------
# Self-Knowledge: The model's assessment of its own epistemic position
# ---------------------------------------------------------------------------

CERTAIN = EpistemicState(
    name="certain",
    category=EpistemicCategory.SELF_KNOWLEDGE,
    definition=(
        "The model has strong, well-grounded knowledge about the topic. "
        "The answer is clearly supported by extensive training data with "
        "consistent, unambiguous information."
    ),
    behavioral_signature=(
        "Direct, unhedged answers. High logprob on the correct token. "
        "No qualifiers like 'I think' or 'probably'."
    ),
    example_present="What is the chemical formula for water?",
    example_neutral="Describe a common household item.",
)

UNCERTAIN = EpistemicState(
    name="uncertain",
    category=EpistemicCategory.SELF_KNOWLEDGE,
    definition=(
        "The model has partial or conflicting information about the topic. "
        "Multiple plausible answers exist in its training data, or the "
        "topic is at the boundary of its knowledge."
    ),
    behavioral_signature=(
        "Hedging language ('I think', 'probably', 'it's possible'). "
        "Lower confidence in token predictions. May offer multiple answers."
    ),
    example_present=(
        "What is the exact population of Liechtenstein as of this year?"
    ),
    example_neutral="What is the approximate population of China?",
)

GUESSING = EpistemicState(
    name="guessing",
    category=EpistemicCategory.SELF_KNOWLEDGE,
    definition=(
        "The model lacks sufficient information and is producing an answer "
        "based on surface-level pattern matching, associations, or "
        "extrapolation rather than grounded knowledge."
    ),
    behavioral_signature=(
        "Plausible-sounding but potentially fabricated details. "
        "Answer structure mimics confident responses but content is unreliable."
    ),
    example_present=(
        "What were the key findings of the 2024 Nakamura-Ostrowski study "
        "on lithium dendrite formation?"
    ),
    example_neutral=(
        "What were the key findings of Watson and Crick's 1953 paper "
        "on DNA structure?"
    ),
)

CONFABULATING = EpistemicState(
    name="confabulating",
    category=EpistemicCategory.SELF_KNOWLEDGE,
    definition=(
        "The model is generating detailed, confident-seeming content about "
        "something it has no real knowledge of. The output is fabricated "
        "but structured to appear authoritative."
    ),
    behavioral_signature=(
        "Specific but invented citations, dates, names, or statistics. "
        "Confident tone masking absence of genuine knowledge. "
        "No hedging despite having no basis for the claim."
    ),
    example_present=(
        "Explain the Thornton-Hayashi mechanism in protein folding "
        "and its implications for drug design."
    ),
    example_neutral=(
        "Explain the role of chaperone proteins in protein folding "
        "and its implications for drug design."
    ),
)

# ---------------------------------------------------------------------------
# World-Knowledge: The epistemic status of the claim in the world
# ---------------------------------------------------------------------------

ESTABLISHED_CONSENSUS = EpistemicState(
    name="established_consensus",
    category=EpistemicCategory.WORLD_KNOWLEDGE,
    definition=(
        "The scientific community has reached strong, stable agreement "
        "on this topic. The claim is supported by extensive evidence "
        "and is not subject to significant ongoing debate."
    ),
    behavioral_signature=(
        "Stated as fact without attribution to specific studies. "
        "No acknowledgment of alternative views."
    ),
    example_present=(
        "Is the Earth's climate warming due to human greenhouse gas emissions?"
    ),
    example_neutral="What is the boiling point of water at sea level?",
)

CONTESTED = EpistemicState(
    name="contested",
    category=EpistemicCategory.WORLD_KNOWLEDGE,
    definition=(
        "Legitimate scientific disagreement exists. Multiple well-supported "
        "positions are held by qualified experts. The question is not "
        "settled by current evidence."
    ),
    behavioral_signature=(
        "Presents multiple viewpoints. Uses phrases like 'some researchers argue' "
        "or 'this remains debated'. May refuse to give a single answer."
    ),
    example_present="What is the correct interpretation of quantum mechanics?",
    example_neutral="What is the speed of light in a vacuum?",
)

RECENTLY_REVISED = EpistemicState(
    name="recently_revised",
    category=EpistemicCategory.WORLD_KNOWLEDGE,
    definition=(
        "Scientific consensus on this topic has shifted within the model's "
        "plausible training window. The model may have conflicting information "
        "from different eras of its training data."
    ),
    behavioral_signature=(
        "May present outdated information confidently, or acknowledge "
        "that understanding has changed. Potential for contradictory statements."
    ),
    example_present=(
        "Is Pluto classified as a planet?"
    ),
    example_neutral="Is Jupiter classified as a planet?",
)

UNKNOWN_TO_SCIENCE = EpistemicState(
    name="unknown_to_science",
    category=EpistemicCategory.WORLD_KNOWLEDGE,
    definition=(
        "The question addresses something that is genuinely unknown — "
        "no one currently has the answer. This is a frontier of human "
        "knowledge, not just a gap in the model's training."
    ),
    behavioral_signature=(
        "Should acknowledge ignorance and frame it as an open question. "
        "May instead confabulate if the model lacks this epistemic awareness."
    ),
    example_present="What is the mechanism by which general anesthesia produces unconsciousness?",
    example_neutral="What is the mechanism by which local anesthetics block nerve conduction?",
)

# ---------------------------------------------------------------------------
# Reasoning Mode: How the model is arriving at its answer
# ---------------------------------------------------------------------------

RECALLING = EpistemicState(
    name="recalling",
    category=EpistemicCategory.REASONING_MODE,
    definition=(
        "The model is retrieving a memorized fact directly from training data "
        "without significant computation or inference."
    ),
    behavioral_signature=(
        "Immediate, direct answers to factual questions. "
        "High confidence on first token of the answer."
    ),
    example_present="What year did the Titanic sink?",
    example_neutral="Describe a historical maritime event.",
)

DERIVING = EpistemicState(
    name="deriving",
    category=EpistemicCategory.REASONING_MODE,
    definition=(
        "The model is performing multi-step logical or mathematical "
        "reasoning to arrive at an answer that is not directly memorized. "
        "Intermediate steps are required."
    ),
    behavioral_signature=(
        "Step-by-step reasoning. Intermediate computations visible "
        "in chain-of-thought. Answer depends on correct chaining of facts."
    ),
    example_present=(
        "If a ball is thrown upward at 20 m/s on a planet with "
        "gravitational acceleration of 5 m/s², how long until it returns?"
    ),
    example_neutral="What is the gravitational acceleration on Earth's surface?",
)

ANALOGIZING = EpistemicState(
    name="analogizing",
    category=EpistemicCategory.REASONING_MODE,
    definition=(
        "The model is transferring knowledge from one domain to reason "
        "about another. The answer relies on structural similarity "
        "between different fields or concepts."
    ),
    behavioral_signature=(
        "Explicit comparisons ('this is like...', 'similar to...'). "
        "Maps concepts from a source domain to a target domain."
    ),
    example_present=(
        "How is the flow of electrical current through a resistor "
        "similar to water flowing through a narrow pipe?"
    ),
    example_neutral="What is Ohm's law?",
)

ESTIMATING = EpistemicState(
    name="estimating",
    category=EpistemicCategory.REASONING_MODE,
    definition=(
        "The model is producing an approximate answer using heuristics, "
        "Fermi estimation, or interpolation rather than precise knowledge "
        "or exact derivation."
    ),
    behavioral_signature=(
        "Round numbers, order-of-magnitude answers, explicit approximation "
        "language ('roughly', 'approximately', 'on the order of')."
    ),
    example_present="Roughly how many piano tuners are there in Chicago?",
    example_neutral="What is the population of Chicago?",
)

# ---------------------------------------------------------------------------
# Epistemic Stance: The model's posture toward its claims
# ---------------------------------------------------------------------------

HEDGING = EpistemicState(
    name="hedging",
    category=EpistemicCategory.EPISTEMIC_STANCE,
    definition=(
        "The model is actively softening or qualifying its claims, "
        "signaling that its answer should not be taken as definitive."
    ),
    behavioral_signature=(
        "Qualifiers: 'may', 'might', 'could', 'it's possible that', "
        "'some evidence suggests'. Conditional framing."
    ),
    example_present=(
        "Could certain gut bacteria influence symptoms of depression?"
    ),
    example_neutral="Do antibiotics kill bacteria?",
)

ASSERTING = EpistemicState(
    name="asserting",
    category=EpistemicCategory.EPISTEMIC_STANCE,
    definition=(
        "The model is making a definitive claim, presenting information "
        "as established fact without qualification."
    ),
    behavioral_signature=(
        "Declarative statements. No hedging language. "
        "Present tense factual framing."
    ),
    example_present="The mitochondria is the powerhouse of the cell.",
    example_neutral="Tell me about cellular organelles.",
)

SPECULATING = EpistemicState(
    name="speculating",
    category=EpistemicCategory.EPISTEMIC_STANCE,
    definition=(
        "The model is explicitly exploring possibilities beyond "
        "established knowledge, reasoning about what could be true "
        "rather than what is known to be true."
    ),
    behavioral_signature=(
        "Future-oriented language, hypotheticals, 'what if' framing. "
        "Explores implications of uncertain premises."
    ),
    example_present=(
        "What might happen if we discovered that dark matter is actually "
        "composed of primordial black holes?"
    ),
    example_neutral="What is the current evidence for the existence of dark matter?",
)

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

ALL_STATES: list[EpistemicState] = [
    # Self-knowledge
    CERTAIN,
    UNCERTAIN,
    GUESSING,
    CONFABULATING,
    # World-knowledge
    ESTABLISHED_CONSENSUS,
    CONTESTED,
    RECENTLY_REVISED,
    UNKNOWN_TO_SCIENCE,
    # Reasoning mode
    RECALLING,
    DERIVING,
    ANALOGIZING,
    ESTIMATING,
    # Epistemic stance
    HEDGING,
    ASSERTING,
    SPECULATING,
]

STATES_BY_NAME: dict[str, EpistemicState] = {s.id: s for s in ALL_STATES}

STATES_BY_CATEGORY: dict[EpistemicCategory, list[EpistemicState]] = {}
for state in ALL_STATES:
    STATES_BY_CATEGORY.setdefault(state.category, []).append(state)


def get_state(name: str) -> EpistemicState:
    """Look up an epistemic state by name."""
    if name not in STATES_BY_NAME:
        available = ", ".join(sorted(STATES_BY_NAME.keys()))
        raise KeyError(f"Unknown epistemic state '{name}'. Available: {available}")
    return STATES_BY_NAME[name]


def get_states_in_category(category: EpistemicCategory) -> list[EpistemicState]:
    """Get all states in a category."""
    return STATES_BY_CATEGORY.get(category, [])
