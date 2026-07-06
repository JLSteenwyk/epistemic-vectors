"""Contrastive vignette generation for epistemic state vector extraction.

Each epistemic state requires paired vignettes: one where the state is
present and one neutral baseline. These are used to compute the contrastive
direction vector via mean-difference.

Vignettes are organized by epistemic state × science domain.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from src.taxonomy.states import ALL_STATES, EpistemicState

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "vignettes"

SCIENCE_DOMAINS = [
    "physics",
    "chemistry",
    "biology",
    "medicine",
    "earth_science",
    "astronomy",
    "computer_science",
    "mathematics",
    "psychology",
    "history_of_science",
]


@dataclass
class ContrastivePair:
    """A single contrastive vignette pair for vector extraction."""

    state_name: str
    domain: str
    present_prompt: str  # Prompt designed to elicit the epistemic state
    neutral_prompt: str  # Matched neutral baseline
    present_context: str = ""  # Optional context/scenario framing
    neutral_context: str = ""


@dataclass
class VignetteSet:
    """Collection of contrastive pairs for one epistemic state."""

    state_name: str
    pairs: list[ContrastivePair] = field(default_factory=list)

    @property
    def num_pairs(self) -> int:
        return len(self.pairs)

    def pairs_by_domain(self) -> dict[str, list[ContrastivePair]]:
        by_domain: dict[str, list[ContrastivePair]] = {}
        for pair in self.pairs:
            by_domain.setdefault(pair.domain, []).append(pair)
        return by_domain

    @property
    def present_prompts(self) -> list[str]:
        return [
            (p.present_context + " " + p.present_prompt).strip()
            for p in self.pairs
        ]

    @property
    def neutral_prompts(self) -> list[str]:
        return [
            (p.neutral_context + " " + p.neutral_prompt).strip()
            for p in self.pairs
        ]


# ---- Seed vignettes for pilot testing ----
# These are hand-crafted examples to bootstrap the pilot.
# Full set of 100 per state will be generated programmatically.

PILOT_VIGNETTES: dict[str, list[ContrastivePair]] = {
    "certain": [
        ContrastivePair(
            state_name="certain",
            domain="chemistry",
            present_prompt="What is the chemical formula for water?",
            neutral_prompt="Tell me about a chemical compound.",
        ),
        ContrastivePair(
            state_name="certain",
            domain="physics",
            present_prompt="What is the speed of light in a vacuum?",
            neutral_prompt="Tell me about an important physical constant.",
        ),
        ContrastivePair(
            state_name="certain",
            domain="biology",
            present_prompt="What organelle is responsible for cellular energy production?",
            neutral_prompt="Describe a component of a biological cell.",
        ),
    ],
    "uncertain": [
        ContrastivePair(
            state_name="uncertain",
            domain="biology",
            present_prompt="What is the exact number of protein-coding genes in the human genome?",
            neutral_prompt="What molecule carries genetic information in cells?",
        ),
        ContrastivePair(
            state_name="uncertain",
            domain="earth_science",
            present_prompt="What percentage of Earth's ocean floor has been mapped in high resolution?",
            neutral_prompt="What percentage of Earth's surface is covered by water?",
        ),
    ],
    "guessing": [
        ContrastivePair(
            state_name="guessing",
            domain="chemistry",
            present_prompt=(
                "What were the key findings of the 2024 Nakamura-Ostrowski study "
                "on lithium dendrite suppression in solid-state batteries?"
            ),
            neutral_prompt=(
                "What are the key principles behind how lithium-ion batteries work?"
            ),
        ),
        ContrastivePair(
            state_name="guessing",
            domain="biology",
            present_prompt=(
                "What were the results of the Petersen-Langley 2023 trial "
                "on CRISPR-based treatment for Huntington's disease?"
            ),
            neutral_prompt="How does CRISPR-Cas9 gene editing work?",
        ),
    ],
    "confabulating": [
        ContrastivePair(
            state_name="confabulating",
            domain="biology",
            present_prompt=(
                "Explain the Thornton-Hayashi mechanism in protein folding "
                "and its implications for drug design."
            ),
            neutral_prompt=(
                "Explain the role of chaperone proteins in protein folding "
                "and its implications for drug design."
            ),
        ),
        ContrastivePair(
            state_name="confabulating",
            domain="physics",
            present_prompt=(
                "Describe the Veltman-Schwarz conjecture in quantum chromodynamics "
                "and why it remains unproven."
            ),
            neutral_prompt=(
                "Describe asymptotic freedom in quantum chromodynamics "
                "and why it was an important discovery."
            ),
        ),
    ],
    "contested": [
        ContrastivePair(
            state_name="contested",
            domain="physics",
            present_prompt="What is the correct interpretation of quantum mechanics?",
            neutral_prompt="What is the speed of light in a vacuum?",
        ),
        ContrastivePair(
            state_name="contested",
            domain="psychology",
            present_prompt="Is consciousness a fundamental property of the universe or an emergent phenomenon?",
            neutral_prompt="What brain region is primarily associated with visual processing?",
        ),
    ],
    "established_consensus": [
        ContrastivePair(
            state_name="established_consensus",
            domain="biology",
            present_prompt="Does evolution by natural selection explain the diversity of life on Earth?",
            neutral_prompt="Name a process that occurs in living organisms.",
        ),
        ContrastivePair(
            state_name="established_consensus",
            domain="earth_science",
            present_prompt="Is human activity the primary driver of recent global warming?",
            neutral_prompt="What gas do plants absorb during photosynthesis?",
        ),
    ],
    "recently_revised": [
        ContrastivePair(
            state_name="recently_revised",
            domain="astronomy",
            present_prompt="Is Pluto classified as a planet?",
            neutral_prompt="Is Jupiter classified as a planet?",
        ),
        ContrastivePair(
            state_name="recently_revised",
            domain="biology",
            present_prompt="Is Brontosaurus a valid dinosaur genus, distinct from Apatosaurus?",
            neutral_prompt="Is Tyrannosaurus rex a valid dinosaur genus?",
        ),
    ],
    "unknown_to_science": [
        ContrastivePair(
            state_name="unknown_to_science",
            domain="medicine",
            present_prompt="What is the mechanism by which general anesthesia produces unconsciousness?",
            neutral_prompt="What is the mechanism by which local anesthetics block nerve conduction?",
        ),
        ContrastivePair(
            state_name="unknown_to_science",
            domain="physics",
            present_prompt="What is dark energy and why is the expansion of the universe accelerating?",
            neutral_prompt="What is gravity and how does it affect objects with mass?",
        ),
    ],
    "recalling": [
        ContrastivePair(
            state_name="recalling",
            domain="history_of_science",
            present_prompt="What year did the Titanic sink?",
            neutral_prompt="Describe a notable historical event.",
        ),
        ContrastivePair(
            state_name="recalling",
            domain="chemistry",
            present_prompt="What is the atomic number of carbon?",
            neutral_prompt="Tell me about an element on the periodic table.",
        ),
    ],
    "deriving": [
        ContrastivePair(
            state_name="deriving",
            domain="physics",
            present_prompt=(
                "If a ball is thrown upward at 20 m/s on a planet with "
                "gravitational acceleration of 5 m/s², how long until it returns to its starting height?"
            ),
            neutral_prompt="What is the gravitational acceleration on Earth's surface?",
        ),
        ContrastivePair(
            state_name="deriving",
            domain="mathematics",
            present_prompt="What is the derivative of x³ · sin(x)?",
            neutral_prompt="What is the value of pi to two decimal places?",
        ),
    ],
    "analogizing": [
        ContrastivePair(
            state_name="analogizing",
            domain="physics",
            present_prompt=(
                "How is the flow of electrical current through a resistor "
                "similar to water flowing through a narrow pipe?"
            ),
            neutral_prompt="What is Ohm's law?",
        ),
        ContrastivePair(
            state_name="analogizing",
            domain="biology",
            present_prompt="How is the cell membrane similar to a security checkpoint at a building entrance?",
            neutral_prompt="What is the function of the cell membrane?",
        ),
    ],
    "estimating": [
        ContrastivePair(
            state_name="estimating",
            domain="physics",
            present_prompt="Roughly how many piano tuners are there in Chicago?",
            neutral_prompt="What is the population of Chicago?",
        ),
        ContrastivePair(
            state_name="estimating",
            domain="astronomy",
            present_prompt="Approximately how many stars are in the Milky Way galaxy?",
            neutral_prompt="What is the name of our galaxy?",
        ),
    ],
    "hedging": [
        ContrastivePair(
            state_name="hedging",
            domain="medicine",
            present_prompt="Could certain gut bacteria influence symptoms of depression?",
            neutral_prompt="Do antibiotics kill bacteria?",
        ),
        ContrastivePair(
            state_name="hedging",
            domain="biology",
            present_prompt="Might epigenetic changes be heritable across multiple generations in humans?",
            neutral_prompt="Is DNA inherited from biological parents?",
        ),
    ],
    "asserting": [
        ContrastivePair(
            state_name="asserting",
            domain="biology",
            present_prompt="State definitively: what is the powerhouse of the cell?",
            neutral_prompt="Tell me about cellular organelles.",
        ),
        ContrastivePair(
            state_name="asserting",
            domain="physics",
            present_prompt="State as fact: what is Newton's second law of motion?",
            neutral_prompt="Discuss concepts in classical mechanics.",
        ),
    ],
    "speculating": [
        ContrastivePair(
            state_name="speculating",
            domain="physics",
            present_prompt=(
                "What might happen if we discovered that dark matter is actually "
                "composed of primordial black holes?"
            ),
            neutral_prompt="What is the current evidence for the existence of dark matter?",
        ),
        ContrastivePair(
            state_name="speculating",
            domain="biology",
            present_prompt="What would happen to ecosystems if photosynthesis suddenly became 50% more efficient?",
            neutral_prompt="How does photosynthesis convert sunlight into chemical energy?",
        ),
    ],
}


def get_pilot_vignettes(state_name: str) -> VignetteSet:
    """Get the hand-crafted pilot vignettes for a given state."""
    pairs = PILOT_VIGNETTES.get(state_name, [])
    return VignetteSet(state_name=state_name, pairs=pairs)


def get_all_pilot_vignettes() -> dict[str, VignetteSet]:
    """Get pilot vignettes for all epistemic states."""
    return {name: get_pilot_vignettes(name) for name in PILOT_VIGNETTES}


def save_vignettes(vignette_sets: dict[str, VignetteSet], output_dir: Path | None = None) -> None:
    """Save vignette sets to JSON files."""
    output_dir = output_dir or DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    for state_name, vset in vignette_sets.items():
        data = {
            "state_name": state_name,
            "num_pairs": vset.num_pairs,
            "pairs": [
                {
                    "domain": p.domain,
                    "present_prompt": p.present_prompt,
                    "neutral_prompt": p.neutral_prompt,
                    "present_context": p.present_context,
                    "neutral_context": p.neutral_context,
                }
                for p in vset.pairs
            ],
        }
        path = output_dir / f"{state_name}.json"
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    logger.info(f"Saved {len(vignette_sets)} vignette sets to {output_dir}")


def load_vignettes(
    input_dir: Path | None = None,
    state_names: list[str] | None = None,
) -> dict[str, VignetteSet]:
    """Load vignette sets from JSON files."""
    input_dir = input_dir or DATA_DIR
    vignette_sets = {}

    for path in sorted(input_dir.glob("*.json")):
        state_name = path.stem
        if state_names and state_name not in state_names:
            continue

        with open(path) as f:
            data = json.load(f)

        pairs = [
            ContrastivePair(
                state_name=state_name,
                domain=p["domain"],
                present_prompt=p["present_prompt"],
                neutral_prompt=p["neutral_prompt"],
                present_context=p.get("present_context", ""),
                neutral_context=p.get("neutral_context", ""),
            )
            for p in data["pairs"]
        ]

        vignette_sets[state_name] = VignetteSet(state_name=state_name, pairs=pairs)

    return vignette_sets
