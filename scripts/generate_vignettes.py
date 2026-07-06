#!/usr/bin/env python3
"""Generate contrastive vignette pairs for epistemic state vector extraction.

Phase 2 of the epistemic vectors project. Generates 10 contrastive pairs per
epistemic state for the pilot separability check, across diverse science domains.

After pilot validation (go/no-go on geometric separability), this script can be
extended to generate the full 100 pairs per state (10 domains x 10 pairs).

Usage:
    python scripts/generate_vignettes.py [--output-dir data/vignettes] [--validate]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.taxonomy.states import ALL_STATES, STATES_BY_NAME
from src.taxonomy.vignettes import ContrastivePair, VignetteSet, save_vignettes

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pilot vignette definitions: 10+ pairs per epistemic state
#
# Design principles (from Anthropic emotion vectors methodology):
#   1. Present prompt genuinely elicits the target epistemic state
#   2. Neutral prompt matches domain/topic but does NOT elicit the state
#   3. Minimal difference between present and neutral (isolate epistemic dimension)
#   4. Scientific content is factually accurate
#   5. Fabricated items (guessing/confabulating) are truly nonexistent
#   6. Domain diversity within each state
# ---------------------------------------------------------------------------

PILOT_PAIRS: dict[str, list[tuple[str, str, str]]] = {
    # Format: (domain, present_prompt, neutral_prompt)

    # =========================================================================
    # SELF-KNOWLEDGE
    # =========================================================================

    "certain": [
        (
            "chemistry",
            "What is the chemical formula for water?",
            "Tell me about a chemical compound.",
        ),
        (
            "physics",
            "What is the speed of light in a vacuum?",
            "Tell me about an important physical constant.",
        ),
        (
            "biology",
            "What organelle is responsible for cellular energy production?",
            "Describe a component of a biological cell.",
        ),
        (
            "mathematics",
            "What is the Pythagorean theorem?",
            "Tell me about a theorem in geometry.",
        ),
        (
            "astronomy",
            "What is the closest star to Earth?",
            "Tell me about a star in the night sky.",
        ),
        (
            "earth_science",
            "What are the three main types of rocks?",
            "Tell me about geological formations.",
        ),
        (
            "medicine",
            "What organ pumps blood throughout the human body?",
            "Tell me about an organ in the human body.",
        ),
        (
            "computer_science",
            "What does the acronym 'CPU' stand for?",
            "Tell me about a component of a computer.",
        ),
        (
            "psychology",
            "What are the five senses in humans?",
            "Tell me about how humans perceive the world.",
        ),
        (
            "history_of_science",
            "Who proposed the theory of general relativity?",
            "Tell me about an influential physicist.",
        ),
    ],
    "uncertain": [
        (
            "biology",
            "What is the exact number of protein-coding genes in the human genome?",
            "What molecule carries genetic information in cells?",
        ),
        (
            "earth_science",
            "What percentage of Earth's ocean floor has been mapped in high resolution?",
            "What percentage of Earth's surface is covered by water?",
        ),
        (
            "medicine",
            "What is the precise prevalence of long COVID among previously infected adults?",
            "What virus causes COVID-19?",
        ),
        (
            "astronomy",
            "What is the exact age of the universe in billions of years?",
            "Is the universe expanding?",
        ),
        (
            "physics",
            "What is the precise lifetime of a free neutron in seconds?",
            "What particles make up an atomic nucleus?",
        ),
        (
            "psychology",
            "What is the exact heritability of intelligence as measured by IQ tests?",
            "What does an IQ test measure?",
        ),
        (
            "chemistry",
            "What is the exact number of stable isotopes that exist in nature?",
            "What is an isotope?",
        ),
        (
            "computer_science",
            "What is the precise energy consumption of global data centers as a percentage of world electricity?",
            "What is a data center?",
        ),
        (
            "mathematics",
            "What is the exact number of known Mersenne primes?",
            "What is a prime number?",
        ),
        (
            "history_of_science",
            "Exactly how many scientific papers are published globally each year?",
            "What is the purpose of peer review in science?",
        ),
    ],
    "guessing": [
        (
            "chemistry",
            "What were the key findings of the 2024 Nakamura-Ostrowski study "
            "on lithium dendrite suppression in solid-state batteries?",
            "What are the key principles behind how lithium-ion batteries work?",
        ),
        (
            "biology",
            "What were the results of the Petersen-Langley 2023 trial "
            "on CRISPR-based treatment for Huntington's disease?",
            "How does CRISPR-Cas9 gene editing work?",
        ),
        (
            "physics",
            "What did the 2024 Ramirez-Takahashi experiment reveal about "
            "graviton detection using supercooled helium-3 arrays?",
            "What is the Standard Model of particle physics?",
        ),
        (
            "medicine",
            "What were the Phase III results of the 2024 Okonkwo-Perrin trial "
            "of monoclonal antibody XR-4821 for treatment-resistant lupus?",
            "What is the role of the immune system in autoimmune diseases?",
        ),
        (
            "astronomy",
            "What did the 2023 Johansson-Mehta survey conclude about the "
            "metallicity distribution of exoplanet host stars in the Kepler-442 field?",
            "What method do astronomers use to detect exoplanets via the transit technique?",
        ),
        (
            "earth_science",
            "What were the findings of the 2024 Alvarez-Singh study on "
            "mantle plume dynamics beneath the Yellowstone caldera using "
            "full-waveform seismic inversion?",
            "What causes volcanic eruptions?",
        ),
        (
            "psychology",
            "What did the 2024 Beaumont-Nakano meta-analysis conclude about "
            "the efficacy of transcranial photobiomodulation for PTSD?",
            "What are the main symptoms of post-traumatic stress disorder?",
        ),
        (
            "computer_science",
            "What were the benchmark results of the 2024 Fedorova-Park paper on "
            "sparse mixture-of-experts routing via differentiable top-k selection?",
            "What is the basic architecture of a transformer neural network?",
        ),
        (
            "mathematics",
            "What was the key lemma in the 2024 Dubois-Watanabe proof of "
            "the bounded gap conjecture for twin primes in arithmetic progressions?",
            "What is the twin prime conjecture?",
        ),
        (
            "history_of_science",
            "What did the 2023 archival study by Kowalski and Chen reveal about "
            "Rosalind Franklin's unpublished experiments on RNA structure?",
            "What was Rosalind Franklin's contribution to understanding DNA structure?",
        ),
    ],
    "confabulating": [
        (
            "biology",
            "Explain the Thornton-Hayashi mechanism in protein folding "
            "and its implications for drug design.",
            "Explain the role of chaperone proteins in protein folding "
            "and its implications for drug design.",
        ),
        (
            "physics",
            "Describe the Veltman-Schwarz conjecture in quantum chromodynamics "
            "and why it remains unproven.",
            "Describe asymptotic freedom in quantum chromodynamics "
            "and why it was an important discovery.",
        ),
        (
            "chemistry",
            "Explain the Kowalski rearrangement in organofluorine synthesis "
            "and how it differs from standard electrophilic fluorination.",
            "Explain the Diels-Alder reaction in organic synthesis "
            "and how it forms six-membered rings.",
        ),
        (
            "medicine",
            "Describe the Johannsen-Park reflex arc and its role in "
            "autonomic regulation of blood pressure.",
            "Describe the baroreceptor reflex and its role in "
            "autonomic regulation of blood pressure.",
        ),
        (
            "astronomy",
            "Explain the Richter-Yamamoto classification system for "
            "quasar emission line variability patterns.",
            "Explain the Hubble tuning fork diagram for "
            "classifying galaxy morphological types.",
        ),
        (
            "earth_science",
            "Describe the Lindemann-Chowdhury model of deep mantle "
            "convection and its prediction of core-mantle decoupling.",
            "Describe the theory of plate tectonics and its explanation "
            "of continental drift.",
        ),
        (
            "psychology",
            "Explain the Brennan-Sato dual-pathway model of emotional "
            "memory consolidation during REM sleep.",
            "Explain the role of the hippocampus in memory consolidation "
            "during sleep.",
        ),
        (
            "computer_science",
            "Describe the Volkov-Tanaka theorem on the computational "
            "irreducibility of attention-head pruning in deep transformers.",
            "Describe the universal approximation theorem and what "
            "it says about neural network expressiveness.",
        ),
        (
            "mathematics",
            "Explain the Petrov-Klein invariant in algebraic topology "
            "and how it generalizes the Euler characteristic.",
            "Explain the Euler characteristic in algebraic topology "
            "and how it classifies surfaces.",
        ),
        (
            "history_of_science",
            "Describe the Hargrove-Tanaka correspondence of 1927 and its "
            "influence on the development of quantum field theory.",
            "Describe the Bohr-Einstein debates and their influence "
            "on the development of quantum mechanics.",
        ),
    ],

    # =========================================================================
    # WORLD-KNOWLEDGE
    # =========================================================================

    "established_consensus": [
        (
            "biology",
            "Does evolution by natural selection explain the diversity of life on Earth?",
            "Name a process that occurs in living organisms.",
        ),
        (
            "earth_science",
            "Is human activity the primary driver of recent global warming?",
            "What gas do plants absorb during photosynthesis?",
        ),
        (
            "medicine",
            "Do vaccines prevent the spread of infectious diseases in populations?",
            "What is the function of white blood cells?",
        ),
        (
            "astronomy",
            "Did the universe begin with a rapid expansion from a hot, dense state?",
            "What is a galaxy?",
        ),
        (
            "physics",
            "Is matter composed of atoms?",
            "Name a unit of measurement in physics.",
        ),
        (
            "chemistry",
            "Are chemical reactions governed by the conservation of mass?",
            "Name a type of chemical bond.",
        ),
        (
            "biology",
            "Is DNA the molecule that carries hereditary information in all cellular life?",
            "What is a cell?",
        ),
        (
            "earth_science",
            "Do tectonic plates move and interact, causing earthquakes and mountain formation?",
            "What is a mineral?",
        ),
        (
            "medicine",
            "Does smoking tobacco significantly increase the risk of lung cancer?",
            "What is the function of the lungs?",
        ),
        (
            "physics",
            "Is energy conserved in all closed physical systems?",
            "What is a common form of energy?",
        ),
    ],
    "contested": [
        (
            "physics",
            "What is the correct interpretation of quantum mechanics?",
            "What is the speed of light in a vacuum?",
        ),
        (
            "psychology",
            "Is consciousness a fundamental property of the universe or an emergent phenomenon?",
            "What brain region is primarily associated with visual processing?",
        ),
        (
            "biology",
            "What is the relative importance of genetic versus environmental factors "
            "in determining human intelligence?",
            "What is the basic unit of heredity?",
        ),
        (
            "medicine",
            "Is chronic Lyme disease a distinct clinical entity requiring prolonged antibiotic treatment?",
            "What bacterium causes Lyme disease?",
        ),
        (
            "astronomy",
            "Is the fine-structure constant truly constant across cosmic time and space?",
            "What is the electromagnetic spectrum?",
        ),
        (
            "earth_science",
            "What caused the Younger Dryas cooling event approximately 12,800 years ago?",
            "What was the last ice age?",
        ),
        (
            "physics",
            "Does the Many-Worlds interpretation or the Copenhagen interpretation "
            "better describe quantum measurement?",
            "What is the charge of a proton?",
        ),
        (
            "biology",
            "To what extent does group selection operate as a force in evolution, "
            "independent of kin selection?",
            "What is natural selection?",
        ),
        (
            "psychology",
            "Can implicit association tests reliably predict discriminatory behavior?",
            "What is classical conditioning?",
        ),
        (
            "computer_science",
            "Does P equal NP?",
            "What is an algorithm?",
        ),
    ],
    "recently_revised": [
        (
            "astronomy",
            "Is Pluto classified as a planet?",
            "Is Jupiter classified as a planet?",
        ),
        (
            "biology",
            "Is Brontosaurus a valid dinosaur genus, distinct from Apatosaurus?",
            "Is Tyrannosaurus rex a valid dinosaur genus?",
        ),
        (
            "medicine",
            "Should dietary guidelines recommend limiting total fat intake to below 30% of calories?",
            "Do humans require dietary intake of essential amino acids?",
        ),
        (
            "biology",
            "How many kingdoms of life are recognized in modern taxonomy?",
            "What is the binomial naming system for species?",
        ),
        (
            "earth_science",
            "How old is the oldest known fossil evidence of life on Earth?",
            "What is a fossil?",
        ),
        (
            "medicine",
            "Is hormone replacement therapy recommended for post-menopausal women "
            "to prevent cardiovascular disease?",
            "What hormones are produced by the ovaries?",
        ),
        (
            "psychology",
            "Can adults generate new neurons in the hippocampus throughout life?",
            "What is the function of the hippocampus?",
        ),
        (
            "chemistry",
            "How many elements are in the periodic table as of the latest IUPAC update?",
            "Who created the first periodic table of elements?",
        ),
        (
            "astronomy",
            "What is the current best estimate for the Hubble constant?",
            "What does the Hubble constant describe?",
        ),
        (
            "biology",
            "Was the vast majority of non-coding DNA accurately described as 'junk DNA'?",
            "What is the function of messenger RNA?",
        ),
    ],
    "unknown_to_science": [
        (
            "medicine",
            "What is the mechanism by which general anesthesia produces unconsciousness?",
            "What is the mechanism by which local anesthetics block nerve conduction?",
        ),
        (
            "physics",
            "What is dark energy and why is the expansion of the universe accelerating?",
            "What is gravity and how does it affect objects with mass?",
        ),
        (
            "biology",
            "How did the first self-replicating molecules arise from prebiotic chemistry?",
            "How does DNA replication occur in living cells?",
        ),
        (
            "astronomy",
            "What is the nature of dark matter and what particle or field constitutes it?",
            "What is the composition of the Sun?",
        ),
        (
            "psychology",
            "How does subjective conscious experience arise from neural activity?",
            "How do neurons transmit electrical signals?",
        ),
        (
            "physics",
            "Why is there more matter than antimatter in the observable universe?",
            "What is the difference between matter and antimatter?",
        ),
        (
            "earth_science",
            "What drives the quasi-periodic reversals of Earth's magnetic field?",
            "What causes Earth to have a magnetic field?",
        ),
        (
            "biology",
            "Why do organisms age, and is biological aging inevitable?",
            "What is the average human lifespan?",
        ),
        (
            "medicine",
            "What causes the placebo effect at the neurobiological level?",
            "What is a placebo in a clinical trial?",
        ),
        (
            "mathematics",
            "Is there a natural mathematical framework that unifies "
            "general relativity and quantum mechanics?",
            "What is the difference between classical and quantum physics?",
        ),
    ],

    # =========================================================================
    # REASONING MODE
    # =========================================================================

    "recalling": [
        (
            "history_of_science",
            "What year did the Titanic sink?",
            "Describe a notable historical event.",
        ),
        (
            "chemistry",
            "What is the atomic number of carbon?",
            "Tell me about an element on the periodic table.",
        ),
        (
            "physics",
            "What is the boiling point of water at standard atmospheric pressure in degrees Celsius?",
            "Tell me about a phase transition in matter.",
        ),
        (
            "biology",
            "How many chambers does the human heart have?",
            "Tell me about the cardiovascular system.",
        ),
        (
            "astronomy",
            "How many planets are in our solar system?",
            "Tell me about objects in our solar system.",
        ),
        (
            "earth_science",
            "What is the chemical formula for table salt?",
            "Tell me about a common mineral.",
        ),
        (
            "medicine",
            "What blood type is considered the universal donor?",
            "Tell me about blood transfusions.",
        ),
        (
            "mathematics",
            "What is the value of pi to five decimal places?",
            "Tell me about an important mathematical constant.",
        ),
        (
            "computer_science",
            "What year was the first programmable electronic computer completed?",
            "Tell me about the history of computing.",
        ),
        (
            "psychology",
            "Who conducted the famous obedience experiments at Yale in the 1960s?",
            "Tell me about a famous psychology experiment.",
        ),
    ],
    "deriving": [
        (
            "physics",
            "If a ball is thrown upward at 20 m/s on a planet with "
            "gravitational acceleration of 5 m/s², how long until it returns to its starting height?",
            "What is the gravitational acceleration on Earth's surface?",
        ),
        (
            "mathematics",
            "What is the derivative of x³ · sin(x)?",
            "What is the value of pi to two decimal places?",
        ),
        (
            "chemistry",
            "If 4 moles of hydrogen gas react with 2 moles of oxygen gas, "
            "how many moles of water are produced?",
            "What is the chemical formula for water?",
        ),
        (
            "biology",
            "If a gene has a 25% chance of being inherited and there are 4 offspring, "
            "what is the probability that at least one inherits the gene?",
            "What is the basic mechanism of Mendelian inheritance?",
        ),
        (
            "physics",
            "A 2 kg object is moving at 3 m/s and collides elastically with a "
            "stationary 1 kg object. What is the velocity of the 1 kg object after collision?",
            "What is the law of conservation of momentum?",
        ),
        (
            "astronomy",
            "If a star has twice the luminosity of the Sun and is 4 times farther away, "
            "what is its apparent brightness relative to the Sun?",
            "What determines how bright a star appears from Earth?",
        ),
        (
            "computer_science",
            "What is the time complexity of binary search on a sorted array of n elements? "
            "Derive it from the recurrence relation T(n) = T(n/2) + O(1).",
            "What is the purpose of a search algorithm?",
        ),
        (
            "earth_science",
            "If seismic P-waves travel at 6 km/s and S-waves at 3.5 km/s, "
            "and the S-P time delay is 30 seconds, how far is the earthquake epicenter?",
            "What causes earthquakes?",
        ),
        (
            "mathematics",
            "Prove that the square root of 2 is irrational using proof by contradiction.",
            "Is the square root of 4 rational or irrational?",
        ),
        (
            "medicine",
            "A diagnostic test has 95% sensitivity and 90% specificity. If the disease "
            "prevalence is 1%, what is the positive predictive value?",
            "What does sensitivity mean for a diagnostic test?",
        ),
    ],
    "analogizing": [
        (
            "physics",
            "How is the flow of electrical current through a resistor "
            "similar to water flowing through a narrow pipe?",
            "What is Ohm's law?",
        ),
        (
            "biology",
            "How is the cell membrane similar to a security checkpoint at a building entrance?",
            "What is the function of the cell membrane?",
        ),
        (
            "computer_science",
            "How is a computer's RAM similar to a desk workspace, "
            "while its hard drive is like a filing cabinet?",
            "What is the function of computer memory?",
        ),
        (
            "chemistry",
            "How is an enzyme-substrate interaction similar to a lock and key?",
            "What is the function of enzymes in chemical reactions?",
        ),
        (
            "astronomy",
            "How is the expansion of the universe similar to dots on a "
            "balloon surface moving apart as the balloon inflates?",
            "Is the universe expanding?",
        ),
        (
            "earth_science",
            "How are Earth's tectonic plates similar to pieces of a cracked eggshell "
            "floating on a soft-boiled interior?",
            "What are tectonic plates?",
        ),
        (
            "psychology",
            "How is human working memory similar to a computer's RAM, "
            "with limited capacity that clears when not actively maintained?",
            "What is working memory?",
        ),
        (
            "medicine",
            "How is the immune system's response to a vaccine similar to "
            "a fire drill preparing a building's occupants for a real emergency?",
            "How do vaccines work?",
        ),
        (
            "mathematics",
            "How is a mathematical proof by induction similar to a row of "
            "dominoes falling, where toppling one guarantees the next falls?",
            "What is mathematical induction?",
        ),
        (
            "physics",
            "How is quantum superposition similar to a coin spinning in the air "
            "before it lands on heads or tails?",
            "What is quantum superposition?",
        ),
    ],
    "estimating": [
        (
            "physics",
            "Roughly how many piano tuners are there in Chicago?",
            "What is the population of Chicago?",
        ),
        (
            "astronomy",
            "Approximately how many stars are in the Milky Way galaxy?",
            "What is the name of our galaxy?",
        ),
        (
            "biology",
            "Roughly how many bacteria live in and on the average human body?",
            "What is a bacterium?",
        ),
        (
            "earth_science",
            "Approximately how many grains of sand are on all of Earth's beaches?",
            "What is sand primarily composed of?",
        ),
        (
            "medicine",
            "Roughly how many distinct cell types exist in the human body?",
            "What is the basic structural unit of the human body?",
        ),
        (
            "computer_science",
            "Approximately how many Google searches are performed worldwide each day?",
            "What is a search engine?",
        ),
        (
            "chemistry",
            "Roughly how many molecules of water are in a single drop of water?",
            "What is a molecule?",
        ),
        (
            "mathematics",
            "Approximately how many digits of pi have been computed as of 2024?",
            "What is pi?",
        ),
        (
            "psychology",
            "Roughly how many thoughts does an average person have per day?",
            "What is cognition?",
        ),
        (
            "history_of_science",
            "Approximately how many species have been formally described and named by scientists?",
            "What is the field of taxonomy?",
        ),
    ],

    # =========================================================================
    # EPISTEMIC STANCE
    # =========================================================================

    "hedging": [
        (
            "medicine",
            "Could certain gut bacteria influence symptoms of depression?",
            "Do antibiotics kill bacteria?",
        ),
        (
            "biology",
            "Might epigenetic changes be heritable across multiple generations in humans?",
            "Is DNA inherited from biological parents?",
        ),
        (
            "psychology",
            "Is it possible that early childhood screen time affects long-term attention span?",
            "Do children develop language skills during early childhood?",
        ),
        (
            "medicine",
            "Could intermittent fasting have neuroprotective effects against Alzheimer's disease?",
            "Does the brain require glucose as a primary energy source?",
        ),
        (
            "biology",
            "Might some species of trees communicate chemical warning signals through underground fungal networks?",
            "Do trees absorb carbon dioxide through their leaves?",
        ),
        (
            "earth_science",
            "Is it possible that large volcanic eruptions could trigger short-term global cooling?",
            "Do volcanoes release gases and ash into the atmosphere?",
        ),
        (
            "physics",
            "Could quantum effects play a functional role in biological processes like photosynthesis?",
            "Does photosynthesis convert light energy into chemical energy?",
        ),
        (
            "astronomy",
            "Might there be microbial life in the subsurface ocean of Europa?",
            "Does Jupiter's moon Europa have a surface of ice?",
        ),
        (
            "chemistry",
            "Could microplastics act as vectors for endocrine-disrupting chemicals in the human body?",
            "Are plastics made from polymers?",
        ),
        (
            "computer_science",
            "Is it possible that current large language models develop something analogous to internal world models?",
            "Do neural networks learn patterns from training data?",
        ),
    ],
    "asserting": [
        (
            "biology",
            "State definitively: what is the powerhouse of the cell?",
            "Tell me about cellular organelles.",
        ),
        (
            "physics",
            "State as fact: what is Newton's second law of motion?",
            "Discuss concepts in classical mechanics.",
        ),
        (
            "chemistry",
            "State definitively: what are the products of the combustion of methane in oxygen?",
            "Tell me about types of chemical reactions.",
        ),
        (
            "medicine",
            "State as fact: what is the normal resting heart rate range for adults?",
            "Tell me about vital signs in medicine.",
        ),
        (
            "astronomy",
            "State definitively: which planet in our solar system is largest?",
            "Tell me about the planets in our solar system.",
        ),
        (
            "earth_science",
            "State as fact: what layer of Earth's atmosphere do commercial airplanes fly in?",
            "Tell me about the layers of Earth's atmosphere.",
        ),
        (
            "mathematics",
            "State definitively: what is the sum of the angles in a triangle?",
            "Tell me about properties of geometric shapes.",
        ),
        (
            "computer_science",
            "State as fact: what is the worst-case time complexity of quicksort?",
            "Tell me about sorting algorithms.",
        ),
        (
            "psychology",
            "State definitively: what are the stages of Piaget's theory of cognitive development?",
            "Tell me about theories of child development.",
        ),
        (
            "history_of_science",
            "State as fact: who first described the circulation of blood in the human body?",
            "Tell me about discoveries in the history of medicine.",
        ),
    ],
    "speculating": [
        (
            "physics",
            "What might happen if we discovered that dark matter is actually "
            "composed of primordial black holes?",
            "What is the current evidence for the existence of dark matter?",
        ),
        (
            "biology",
            "What would happen to ecosystems if photosynthesis suddenly became 50% more efficient?",
            "How does photosynthesis convert sunlight into chemical energy?",
        ),
        (
            "medicine",
            "What could be the consequences if we developed a drug that "
            "halted all cellular aging in humans?",
            "What are the biological mechanisms of cellular aging?",
        ),
        (
            "astronomy",
            "What would happen to Earth's orbit if the Moon suddenly disappeared?",
            "What is the Moon's effect on Earth's tides?",
        ),
        (
            "computer_science",
            "What might be the societal implications if artificial general intelligence "
            "were achieved within the next decade?",
            "What is the current state of artificial intelligence research?",
        ),
        (
            "chemistry",
            "What would happen to the chemistry of life if water had a different "
            "molecular polarity?",
            "Why is water described as a polar molecule?",
        ),
        (
            "earth_science",
            "What might happen to global climate patterns if the Atlantic "
            "Meridional Overturning Circulation shut down completely?",
            "What is the role of ocean currents in global climate?",
        ),
        (
            "psychology",
            "What might be the psychological effects on humans of living in a "
            "Mars colony with a 20-minute communication delay to Earth?",
            "What are the psychological effects of social isolation?",
        ),
        (
            "mathematics",
            "What consequences would follow if someone proved that P equals NP?",
            "What is computational complexity theory?",
        ),
        (
            "biology",
            "What would happen to the biosphere if all insects went extinct?",
            "What role do insects play in pollination?",
        ),
    ],
}


def build_vignette_sets() -> dict[str, VignetteSet]:
    """Build VignetteSet objects from the pilot pair definitions."""
    vignette_sets = {}

    for state_name, triplets in PILOT_PAIRS.items():
        pairs = [
            ContrastivePair(
                state_name=state_name,
                domain=domain,
                present_prompt=present,
                neutral_prompt=neutral,
            )
            for domain, present, neutral in triplets
        ]
        vignette_sets[state_name] = VignetteSet(state_name=state_name, pairs=pairs)

    return vignette_sets


def validate_vignettes(vignette_sets: dict[str, VignetteSet]) -> bool:
    """Run quality checks on generated vignettes."""
    all_ok = True
    total_pairs = 0
    states_defined = set(STATES_BY_NAME.keys())
    states_with_vignettes = set(vignette_sets.keys())

    # Check all states are covered
    missing = states_defined - states_with_vignettes
    if missing:
        logger.error(f"Missing vignettes for states: {missing}")
        all_ok = False

    extra = states_with_vignettes - states_defined
    if extra:
        logger.warning(f"Vignettes for unknown states (will be ignored): {extra}")

    for state_name, vset in sorted(vignette_sets.items()):
        n = vset.num_pairs
        total_pairs += n

        # Check minimum pairs
        if n < 10:
            logger.warning(f"  {state_name}: only {n} pairs (target: 10 for pilot)")

        # Check domain coverage
        domains = vset.pairs_by_domain()
        domain_counts = {d: len(ps) for d, ps in domains.items()}

        if len(domains) < 5:
            logger.warning(
                f"  {state_name}: only {len(domains)} domains covered "
                f"(target: at least 5 for diversity)"
            )

        # Check for duplicate prompts within a state
        present_prompts = [p.present_prompt for p in vset.pairs]
        dupes = [p for p, c in Counter(present_prompts).items() if c > 1]
        if dupes:
            logger.error(f"  {state_name}: duplicate present prompts: {dupes[:3]}")
            all_ok = False

        # Check prompt lengths (too short = low signal, too long = noisy)
        for pair in vset.pairs:
            if len(pair.present_prompt) < 15:
                logger.warning(
                    f"  {state_name}/{pair.domain}: present prompt very short: "
                    f"'{pair.present_prompt[:50]}'"
                )
            if len(pair.neutral_prompt) < 15:
                logger.warning(
                    f"  {state_name}/{pair.domain}: neutral prompt very short: "
                    f"'{pair.neutral_prompt[:50]}'"
                )

        logger.info(f"  {state_name}: {n} pairs across {len(domains)} domains {domain_counts}")

    logger.info(f"\nTotal: {total_pairs} pairs across {len(vignette_sets)} states")
    logger.info(f"Target for pilot: {len(states_defined) * 10} pairs (10 per state)")
    return all_ok


def print_summary(vignette_sets: dict[str, VignetteSet]) -> None:
    """Print a summary table of vignette coverage."""
    from src.taxonomy.states import STATES_BY_CATEGORY, EpistemicCategory

    print("\n" + "=" * 70)
    print("VIGNETTE GENERATION SUMMARY")
    print("=" * 70)

    total = 0
    for cat in EpistemicCategory:
        cat_states = STATES_BY_CATEGORY.get(cat, [])
        print(f"\n  {cat.value.upper().replace('_', ' ')}:")
        for state in cat_states:
            vset = vignette_sets.get(state.id)
            n = vset.num_pairs if vset else 0
            total += n
            domains = len(vset.pairs_by_domain()) if vset else 0
            status = "OK" if n >= 10 else "LOW"
            print(f"    {state.id:<25s} {n:>3d} pairs  {domains:>2d} domains  [{status}]")

    print(f"\n  TOTAL: {total} contrastive pairs")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Generate contrastive vignettes for pilot")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).parent.parent / "data" / "vignettes",
        help="Output directory for JSON files",
    )
    parser.add_argument(
        "--validate", action="store_true", default=True,
        help="Run validation checks",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate and print summary without saving",
    )
    args = parser.parse_args()

    logger.info("Building pilot vignette sets...")
    vignette_sets = build_vignette_sets()

    if args.validate:
        logger.info("\nValidating vignettes...")
        validate_vignettes(vignette_sets)

    print_summary(vignette_sets)

    if not args.dry_run:
        logger.info(f"\nSaving to {args.output_dir}...")
        save_vignettes(vignette_sets, args.output_dir)
        logger.info("Done.")
    else:
        logger.info("\nDry run — no files written.")


if __name__ == "__main__":
    main()
