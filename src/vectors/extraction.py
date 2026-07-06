"""Contrastive vector extraction for epistemic states.

Implements the mean-difference method: for each epistemic state, compute
the direction vector as the difference between mean activations on
state-present vignettes and neutral baselines.

This mirrors the methodology from Anthropic's emotion vectors paper,
adapted for epistemic state concepts.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class EpistemicVector:
    """An extracted epistemic state direction vector."""

    state_name: str
    layer: int
    vector: np.ndarray  # shape (hidden_dim,)
    norm: float
    num_pairs: int  # number of contrastive pairs used
    model_name: str

    @property
    def direction(self) -> np.ndarray:
        """Unit-normalized direction vector."""
        n = np.linalg.norm(self.vector)
        return self.vector / (n + 1e-10)


def compute_contrastive_vector(
    activations_present: np.ndarray,
    activations_neutral: np.ndarray,
    normalize: bool = True,
) -> tuple[np.ndarray, float]:
    """Compute the contrastive direction vector from paired activations.

    Args:
        activations_present: Shape (num_pairs, hidden_dim). Activations from
            vignettes where the epistemic state is present.
        activations_neutral: Shape (num_pairs, hidden_dim). Activations from
            matched neutral baselines.
        normalize: If True, return unit-normalized vector.

    Returns:
        Tuple of (vector, norm). Vector is shape (hidden_dim,).
    """
    assert activations_present.shape == activations_neutral.shape, (
        f"Shape mismatch: {activations_present.shape} vs {activations_neutral.shape}"
    )

    mean_present = activations_present.mean(axis=0)
    mean_neutral = activations_neutral.mean(axis=0)
    diff = mean_present - mean_neutral

    norm = float(np.linalg.norm(diff))

    if normalize and norm > 1e-10:
        diff = diff / norm

    return diff, norm


def extract_epistemic_vectors(
    activations_present: dict[int, np.ndarray],
    activations_neutral: dict[int, np.ndarray],
    state_name: str,
    model_name: str,
    normalize: bool = True,
    layers: list[int] | None = None,
) -> dict[int, EpistemicVector]:
    """Extract epistemic state vectors at all specified layers.

    Args:
        activations_present: Dict mapping layer -> (num_pairs, hidden_dim) arrays
            from state-present vignettes.
        activations_neutral: Dict mapping layer -> (num_pairs, hidden_dim) arrays
            from neutral baselines.
        state_name: Name of the epistemic state.
        model_name: Name of the model used.
        normalize: Whether to L2-normalize vectors.
        layers: Specific layers to extract. None = all available.

    Returns:
        Dict mapping layer index to EpistemicVector.
    """
    target_layers = layers or sorted(
        set(activations_present.keys()) & set(activations_neutral.keys())
    )

    vectors = {}
    for l in target_layers:
        if l not in activations_present or l not in activations_neutral:
            logger.warning(f"Layer {l} missing from activations, skipping")
            continue

        vec, norm = compute_contrastive_vector(
            activations_present[l],
            activations_neutral[l],
            normalize=normalize,
        )

        vectors[l] = EpistemicVector(
            state_name=state_name,
            layer=l,
            vector=vec,
            norm=norm,
            num_pairs=activations_present[l].shape[0],
            model_name=model_name,
        )

    logger.info(
        f"Extracted '{state_name}' vectors at {len(vectors)} layers "
        f"(mean norm: {np.mean([v.norm for v in vectors.values()]):.4f})"
    )
    return vectors


def compute_activation_projection(
    activations: np.ndarray,
    vector: EpistemicVector,
) -> np.ndarray:
    """Project activations onto an epistemic state direction.

    Measures how strongly the epistemic state is represented in given activations.

    Args:
        activations: Shape (num_samples, hidden_dim) or (hidden_dim,).
        vector: The epistemic state vector to project onto.

    Returns:
        Scalar projections. Shape (num_samples,) or scalar.
    """
    direction = vector.direction
    if activations.ndim == 1:
        return float(np.dot(activations, direction))
    return activations @ direction


def find_best_layer(
    vectors: dict[int, EpistemicVector],
    activations_present: dict[int, np.ndarray],
    activations_neutral: dict[int, np.ndarray],
) -> int:
    """Find the layer where the epistemic state is most discriminable.

    Uses the difference in mean projections between state-present and neutral
    activations, normalized by pooled standard deviation (Cohen's d).

    Args:
        vectors: Per-layer epistemic vectors.
        activations_present: Per-layer state-present activations.
        activations_neutral: Per-layer neutral activations.

    Returns:
        Layer index with highest discriminability.
    """
    best_layer = -1
    best_d = -float("inf")

    for l, vec in vectors.items():
        proj_present = compute_activation_projection(activations_present[l], vec)
        proj_neutral = compute_activation_projection(activations_neutral[l], vec)

        mean_diff = proj_present.mean() - proj_neutral.mean()
        pooled_std = np.sqrt(
            (proj_present.var() + proj_neutral.var()) / 2
        )

        d = mean_diff / (pooled_std + 1e-10)

        if d > best_d:
            best_d = d
            best_layer = l

    logger.info(f"Best layer for '{vectors[best_layer].state_name}': {best_layer} (d={best_d:.3f})")
    return best_layer


def save_vectors(
    vectors: dict[str, dict[int, EpistemicVector]],
    output_dir: Path,
) -> None:
    """Save all extracted vectors to disk.

    Args:
        vectors: Nested dict of state_name -> layer -> EpistemicVector.
        output_dir: Directory to save to.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for state_name, layer_vectors in vectors.items():
        state_data = {}
        for layer, vec in layer_vectors.items():
            state_data[f"layer_{layer}"] = vec.vector
            state_data[f"layer_{layer}_norm"] = np.array([vec.norm])

        np.savez_compressed(
            output_dir / f"{state_name}.npz",
            **state_data,
            _model_name=np.array([list(layer_vectors.values())[0].model_name]),
            _num_pairs=np.array([list(layer_vectors.values())[0].num_pairs]),
        )

    logger.info(f"Saved {len(vectors)} epistemic state vectors to {output_dir}")


def load_vectors(
    input_dir: Path,
    state_names: list[str] | None = None,
) -> dict[str, dict[int, EpistemicVector]]:
    """Load vectors from disk.

    Args:
        input_dir: Directory containing .npz files.
        state_names: Specific states to load. None = all available.

    Returns:
        Nested dict of state_name -> layer -> EpistemicVector.
    """
    input_dir = Path(input_dir)
    vectors = {}

    npz_files = sorted(input_dir.glob("*.npz"))
    for npz_path in npz_files:
        state_name = npz_path.stem
        if state_names and state_name not in state_names:
            continue

        data = np.load(npz_path, allow_pickle=True)
        model_name = str(data["_model_name"][0])
        num_pairs = int(data["_num_pairs"][0])

        layer_vectors = {}
        for key in data.files:
            if key.startswith("layer_") and not key.endswith("_norm"):
                layer = int(key.split("_")[1])
                vec = data[key]
                norm = float(data[f"{key}_norm"][0])
                layer_vectors[layer] = EpistemicVector(
                    state_name=state_name,
                    layer=layer,
                    vector=vec,
                    norm=norm,
                    num_pairs=num_pairs,
                    model_name=model_name,
                )

        vectors[state_name] = layer_vectors

    return vectors
