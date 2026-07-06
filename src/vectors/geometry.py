"""Geometric analysis of epistemic state vector spaces.

Analyzes the structure of extracted epistemic vectors: dimensionality,
clustering by category, cosine similarities, and the key test of whether
"I don't know" and "nobody knows" are geometrically separable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

from src.taxonomy.states import ALL_STATES, EpistemicCategory, STATES_BY_CATEGORY
from src.vectors.extraction import EpistemicVector

logger = logging.getLogger(__name__)


@dataclass
class GeometryAnalysis:
    """Results of geometric analysis on the epistemic vector space."""

    cosine_sim_matrix: np.ndarray  # (num_states, num_states)
    state_names: list[str]
    pca_explained_variance: np.ndarray
    pca_components: np.ndarray  # (num_components, hidden_dim)
    pca_projections: np.ndarray  # (num_states, num_components)
    category_labels: list[str]


def compute_cosine_similarity_matrix(
    vectors: dict[str, EpistemicVector],
) -> tuple[np.ndarray, list[str]]:
    """Compute pairwise cosine similarities between all epistemic state vectors.

    Args:
        vectors: Dict mapping state_name to EpistemicVector (at a single layer).

    Returns:
        Tuple of (similarity_matrix, state_names).
    """
    state_names = sorted(vectors.keys())
    directions = np.stack([vectors[name].direction for name in state_names])
    sim_matrix = cosine_similarity(directions)
    return sim_matrix, state_names


def test_personal_vs_world_separation(
    vectors: dict[str, EpistemicVector],
) -> dict[str, float]:
    """Test the key hypothesis: personal uncertainty vs. world uncertainty are separable.

    Computes cosine similarity between "uncertain" (I don't know) and
    "contested" (nobody knows), and compares to within-category similarities.

    Args:
        vectors: Dict mapping state_name to EpistemicVector.

    Returns:
        Dict with key similarity metrics.
    """
    results = {}

    # Core test: uncertain vs contested
    if "uncertain" in vectors and "contested" in vectors:
        sim = float(cosine_similarity(
            vectors["uncertain"].direction.reshape(1, -1),
            vectors["contested"].direction.reshape(1, -1),
        )[0, 0])
        results["uncertain_vs_contested"] = sim
        logger.info(f"Core test — uncertain vs contested cosine sim: {sim:.4f}")

    # Within self-knowledge similarities
    self_knowledge_states = ["certain", "uncertain", "guessing", "confabulating"]
    self_vecs = [vectors[s].direction for s in self_knowledge_states if s in vectors]
    if len(self_vecs) >= 2:
        sims = cosine_similarity(np.stack(self_vecs))
        # Mean off-diagonal
        mask = ~np.eye(len(self_vecs), dtype=bool)
        results["within_self_knowledge_mean"] = float(sims[mask].mean())

    # Within world-knowledge similarities
    world_knowledge_states = [
        "established_consensus", "contested", "recently_revised", "unknown_to_science",
    ]
    world_vecs = [vectors[s].direction for s in world_knowledge_states if s in vectors]
    if len(world_vecs) >= 2:
        sims = cosine_similarity(np.stack(world_vecs))
        mask = ~np.eye(len(world_vecs), dtype=bool)
        results["within_world_knowledge_mean"] = float(sims[mask].mean())

    # Cross-category: self-knowledge vs world-knowledge
    if self_vecs and world_vecs:
        cross_sims = cosine_similarity(np.stack(self_vecs), np.stack(world_vecs))
        results["cross_self_world_mean"] = float(cross_sims.mean())

    return results


def run_pca(
    vectors: dict[str, EpistemicVector],
    n_components: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Run PCA on the set of epistemic state vectors.

    Args:
        vectors: Dict mapping state_name to EpistemicVector.
        n_components: Number of components. None = min(num_states, 15).

    Returns:
        Tuple of (projections, explained_variance_ratio, components, state_names).
    """
    state_names = sorted(vectors.keys())
    directions = np.stack([vectors[name].direction for name in state_names])

    if n_components is None:
        n_components = min(len(state_names), 15)

    pca = PCA(n_components=n_components)
    projections = pca.fit_transform(directions)

    logger.info(
        f"PCA: {n_components} components explain "
        f"{pca.explained_variance_ratio_.sum():.1%} of variance"
    )
    for i, var in enumerate(pca.explained_variance_ratio_[:5]):
        logger.info(f"  PC{i+1}: {var:.1%}")

    return projections, pca.explained_variance_ratio_, pca.components_, state_names


def analyze_category_clustering(
    projections: np.ndarray,
    state_names: list[str],
) -> dict[str, float]:
    """Measure how well PCA projections cluster by epistemic category.

    Uses silhouette-like metric: mean within-category distance vs.
    mean between-category distance.

    Args:
        projections: PCA-projected vectors, shape (num_states, n_components).
        state_names: Names corresponding to rows of projections.

    Returns:
        Dict with clustering quality metrics per category.
    """
    from sklearn.metrics import silhouette_score

    name_to_state = {s.id: s for s in ALL_STATES}
    labels = []
    valid_indices = []

    for i, name in enumerate(state_names):
        if name in name_to_state:
            labels.append(name_to_state[name].category.value)
            valid_indices.append(i)

    if len(set(labels)) < 2:
        return {"silhouette_score": float("nan")}

    valid_projections = projections[valid_indices]
    score = silhouette_score(valid_projections, labels)

    return {"silhouette_score": float(score)}


def compute_full_analysis(
    vectors: dict[str, EpistemicVector],
) -> GeometryAnalysis:
    """Run the complete geometric analysis pipeline.

    Args:
        vectors: Dict mapping state_name to EpistemicVector (single layer).

    Returns:
        GeometryAnalysis with all computed metrics.
    """
    sim_matrix, state_names = compute_cosine_similarity_matrix(vectors)
    projections, explained_var, components, _ = run_pca(vectors)

    name_to_state = {s.id: s for s in ALL_STATES}
    category_labels = [
        name_to_state[n].category.value if n in name_to_state else "unknown"
        for n in state_names
    ]

    return GeometryAnalysis(
        cosine_sim_matrix=sim_matrix,
        state_names=state_names,
        pca_explained_variance=explained_var,
        pca_components=components,
        pca_projections=projections,
        category_labels=category_labels,
    )


def compute_layer_discriminability(
    vectors_by_layer: dict[int, dict[str, EpistemicVector]],
) -> dict[int, float]:
    """Compute discriminability score per layer.

    Uses the mean norm of contrastive vectors as a proxy for how strongly
    epistemic states are encoded at each layer.

    Args:
        vectors_by_layer: Dict of layer -> (state_name -> EpistemicVector).

    Returns:
        Dict mapping layer index to mean vector norm.
    """
    scores = {}
    for layer, state_vectors in vectors_by_layer.items():
        norms = [v.norm for v in state_vectors.values()]
        scores[layer] = float(np.mean(norms))
    return scores
