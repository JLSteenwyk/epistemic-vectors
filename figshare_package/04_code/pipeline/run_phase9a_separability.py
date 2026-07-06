#!/usr/bin/env python3
"""Phase 9a: "I don't know" vs "nobody knows" separability analysis.

The central novel claim of the paper: personal epistemic uncertainty and
world-knowledge uncertainty are geometrically separable internal representations.

Computes:
  1. Full 15x15 pairwise cosine similarity matrix per model
  2. Within-category vs between-category distance comparison
  3. Permutation test for category separability (10,000 permutations)
  4. UMAP visualization of 15 state vectors colored by category
  5. Cross-model consistency of separability

No GPU required — works entirely from saved vector NPZ files.

Usage:
    python scripts/run_phase9a_separability.py
    python scripts/run_phase9a_separability.py --models gemma2 llama31
    python scripts/run_phase9a_separability.py --n-permutations 50000
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from scipy.spatial.distance import cosine as cosine_distance
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.taxonomy.states import ALL_STATES, EpistemicCategory, STATES_BY_CATEGORY
from src.vectors.extraction import load_vectors

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    force=True,
    stream=sys.stderr,
)
logger = logging.getLogger(__name__)

ALL_MODELS = ["qwen25_1_5b"]
VECTORS_DIR = Path("data/vectors")
OUTPUT_DIR = Path("paper/figures/phase9a_separability")

# Category colors
CATEGORY_COLORS = {
    "self_knowledge": "#e41a1c",
    "world_knowledge": "#377eb8",
    "reasoning_mode": "#4daf4a",
    "epistemic_stance": "#984ea3",
}

CATEGORY_LABELS = {
    "self_knowledge": "Self-Knowledge",
    "world_knowledge": "World-Knowledge",
    "reasoning_mode": "Reasoning Mode",
    "epistemic_stance": "Epistemic Stance",
}

# Map state names to categories
STATE_TO_CATEGORY = {}
for cat, states in STATES_BY_CATEGORY.items():
    for s in states:
        STATE_TO_CATEGORY[s.id] = cat.value


def get_best_layer_vectors(model_short: str) -> dict[str, np.ndarray] | None:
    """Load vectors and return unit directions at best layer per state."""
    vdir = VECTORS_DIR / model_short
    if not vdir.exists():
        return None

    vectors = load_vectors(vdir)
    directions = {}
    for state_name, layer_vecs in vectors.items():
        # Best layer = highest norm
        best_layer = max(layer_vecs.keys(), key=lambda l: layer_vecs[l].norm)
        directions[state_name] = layer_vecs[best_layer].direction
    return directions


def compute_similarity_matrix(directions: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    """Compute 15x15 cosine similarity matrix."""
    state_names = sorted(directions.keys())
    vecs = np.stack([directions[s] for s in state_names])
    sim = cosine_similarity(vecs)
    return sim, state_names


def within_vs_between_distances(
    sim_matrix: np.ndarray,
    state_names: list[str],
) -> dict:
    """Compare within-category vs between-category cosine similarities."""
    n = len(state_names)
    categories = [STATE_TO_CATEGORY.get(s, "unknown") for s in state_names]

    within_sims = []
    between_sims = []

    for i in range(n):
        for j in range(i + 1, n):
            sim = sim_matrix[i, j]
            if categories[i] == categories[j]:
                within_sims.append(sim)
            else:
                between_sims.append(sim)

    within_sims = np.array(within_sims)
    between_sims = np.array(between_sims)

    # Per-category within similarities
    per_category = {}
    unique_cats = sorted(set(categories))
    for cat in unique_cats:
        cat_indices = [i for i, c in enumerate(categories) if c == cat]
        cat_sims = []
        for i in range(len(cat_indices)):
            for j in range(i + 1, len(cat_indices)):
                cat_sims.append(sim_matrix[cat_indices[i], cat_indices[j]])
        if cat_sims:
            per_category[cat] = {
                "mean": float(np.mean(cat_sims)),
                "std": float(np.std(cat_sims)),
                "n_pairs": len(cat_sims),
            }

    return {
        "within_mean": float(within_sims.mean()),
        "within_std": float(within_sims.std()),
        "between_mean": float(between_sims.mean()),
        "between_std": float(between_sims.std()),
        "gap": float(within_sims.mean() - between_sims.mean()),
        "per_category": per_category,
    }


def permutation_test_separability(
    sim_matrix: np.ndarray,
    state_names: list[str],
    n_permutations: int = 10000,
    seed: int = 42,
) -> dict:
    """Permutation test: is within-category similarity significantly > between-category?

    Null hypothesis: category labels are unrelated to vector geometry.
    Shuffles category labels and recomputes the within-between gap.
    """
    rng = np.random.RandomState(seed)
    n = len(state_names)
    categories = np.array([STATE_TO_CATEGORY.get(s, "unknown") for s in state_names])

    # Observed gap
    obs = within_vs_between_distances(sim_matrix, state_names)
    observed_gap = obs["gap"]

    # Permutation distribution
    perm_gaps = []
    for _ in range(n_permutations):
        perm_cats = rng.permutation(categories)
        within_sims = []
        between_sims = []
        for i in range(n):
            for j in range(i + 1, n):
                if perm_cats[i] == perm_cats[j]:
                    within_sims.append(sim_matrix[i, j])
                else:
                    between_sims.append(sim_matrix[i, j])
        perm_gap = np.mean(within_sims) - np.mean(between_sims)
        perm_gaps.append(perm_gap)

    perm_gaps = np.array(perm_gaps)
    p_value = float((perm_gaps >= observed_gap).sum() + 1) / (n_permutations + 1)

    return {
        "observed_gap": float(observed_gap),
        "null_mean": float(perm_gaps.mean()),
        "null_std": float(perm_gaps.std()),
        "p_value": p_value,
        "n_permutations": n_permutations,
        "effect_size_z": float((observed_gap - perm_gaps.mean()) / (perm_gaps.std() + 1e-10)),
    }


def silhouette_analysis(
    directions: dict[str, np.ndarray],
) -> dict:
    """Compute silhouette score for category clustering."""
    state_names = sorted(directions.keys())
    vecs = np.stack([directions[s] for s in state_names])
    categories = [STATE_TO_CATEGORY.get(s, "unknown") for s in state_names]

    if len(set(categories)) < 2:
        return {"silhouette": float("nan")}

    score = silhouette_score(vecs, categories, metric="cosine")
    return {"silhouette": float(score)}


def key_pairwise_similarities(
    sim_matrix: np.ndarray,
    state_names: list[str],
) -> dict:
    """Extract the specific pairwise similarities most relevant to the paper's claims."""
    idx = {s: i for i, s in enumerate(state_names)}

    pairs_of_interest = [
        # Central claim: personal vs world uncertainty
        ("uncertain", "contested"),
        ("uncertain", "unknown_to_science"),
        ("guessing", "contested"),
        ("confabulating", "unknown_to_science"),
        # Within self-knowledge
        ("certain", "uncertain"),
        ("guessing", "confabulating"),
        ("certain", "confabulating"),
        # Within world-knowledge
        ("established_consensus", "contested"),
        ("contested", "unknown_to_science"),
        # Cross-category controls
        ("certain", "established_consensus"),
        ("uncertain", "hedging"),
        ("confabulating", "asserting"),
    ]

    results = {}
    for s1, s2 in pairs_of_interest:
        if s1 in idx and s2 in idx:
            results[f"{s1}_vs_{s2}"] = float(sim_matrix[idx[s1], idx[s2]])

    return results


def unsigned_separability_test(
    sim_matrix: np.ndarray,
    state_names: list[str],
    n_permutations: int = 10000,
    seed: int = 42,
) -> dict:
    """Test separability using ABSOLUTE cosine similarity (relatedness).

    The original test fails because categories like self-knowledge contain
    opposing states (certain ↔ uncertain). Using |cosine| captures whether
    states are related (aligned or anti-aligned) vs unrelated (orthogonal).
    """
    rng = np.random.RandomState(seed)
    n = len(state_names)
    categories = np.array([STATE_TO_CATEGORY.get(s, "unknown") for s in state_names])
    abs_sim = np.abs(sim_matrix)

    def _gap(cats):
        within, between = [], []
        for i in range(n):
            for j in range(i + 1, n):
                if cats[i] == cats[j]:
                    within.append(abs_sim[i, j])
                else:
                    between.append(abs_sim[i, j])
        return np.mean(within) - np.mean(between)

    observed_gap = _gap(categories)
    perm_gaps = [_gap(rng.permutation(categories)) for _ in range(n_permutations)]
    perm_gaps = np.array(perm_gaps)
    p_value = float((perm_gaps >= observed_gap).sum() + 1) / (n_permutations + 1)

    return {
        "observed_gap": float(observed_gap),
        "p_value": p_value,
        "null_mean": float(perm_gaps.mean()),
        "null_std": float(perm_gaps.std()),
        "effect_size_z": float((observed_gap - perm_gaps.mean()) / (perm_gaps.std() + 1e-10)),
    }


def uncertainty_source_separability(
    sim_matrix: np.ndarray,
    state_names: list[str],
    n_permutations: int = 10000,
    seed: int = 42,
) -> dict:
    """Test the specific claim: self-uncertainty vs world-uncertainty.

    Takes only the uncertainty-flavored states from each category and tests
    whether the two groups are separable. This is a cleaner test of
    "I don't know" vs "nobody knows" than the full 4-category scheme.

    Self-uncertainty: uncertain, guessing, confabulating
    World-uncertainty: contested, unknown_to_science, recently_revised
    """
    rng = np.random.RandomState(seed)

    self_states = ["uncertain", "guessing", "confabulating"]
    world_states = ["contested", "unknown_to_science", "recently_revised"]
    target_states = self_states + world_states

    # Filter to states present in the matrix
    idx_map = {s: i for i, s in enumerate(state_names)}
    available_self = [s for s in self_states if s in idx_map]
    available_world = [s for s in world_states if s in idx_map]

    if len(available_self) < 2 or len(available_world) < 2:
        return {"error": "Not enough states available for test"}

    subset_names = available_self + available_world
    subset_indices = [idx_map[s] for s in subset_names]
    subset_sim = sim_matrix[np.ix_(subset_indices, subset_indices)]
    n = len(subset_names)
    labels = np.array(["self"] * len(available_self) + ["world"] * len(available_world))

    def _gap(labs):
        within, between = [], []
        for i in range(n):
            for j in range(i + 1, n):
                if labs[i] == labs[j]:
                    within.append(subset_sim[i, j])
                else:
                    between.append(subset_sim[i, j])
        return np.mean(within) - np.mean(between)

    observed_gap = _gap(labels)
    perm_gaps = [_gap(rng.permutation(labels)) for _ in range(n_permutations)]
    perm_gaps = np.array(perm_gaps)
    p_value = float((perm_gaps >= observed_gap).sum() + 1) / (n_permutations + 1)

    # Also compute mean within-group and cross-group similarities
    within_self, within_world, cross = [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            if labels[i] == "self" and labels[j] == "self":
                within_self.append(subset_sim[i, j])
            elif labels[i] == "world" and labels[j] == "world":
                within_world.append(subset_sim[i, j])
            else:
                cross.append(subset_sim[i, j])

    return {
        "self_states": available_self,
        "world_states": available_world,
        "within_self_mean": float(np.mean(within_self)),
        "within_world_mean": float(np.mean(within_world)),
        "cross_mean": float(np.mean(cross)),
        "observed_gap": float(observed_gap),
        "p_value": p_value,
        "null_mean": float(perm_gaps.mean()),
        "effect_size_z": float((observed_gap - perm_gaps.mean()) / (perm_gaps.std() + 1e-10)),
    }


def data_driven_clustering(
    directions: dict[str, np.ndarray],
    max_k: int = 6,
) -> dict:
    """Find natural clusters via k-means with silhouette selection.

    Reports optimal k and cluster assignments, which can be compared
    against the a priori taxonomy to see where they agree/disagree.
    """
    from sklearn.cluster import KMeans

    state_names = sorted(directions.keys())
    vecs = np.stack([directions[s] for s in state_names])

    results = {}
    best_k, best_sil = 2, -1.0

    for k in range(2, min(max_k + 1, len(state_names))):
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = km.fit_predict(vecs)
        sil = float(silhouette_score(vecs, labels, metric="cosine"))
        clusters = {}
        for i, name in enumerate(state_names):
            clusters.setdefault(int(labels[i]), []).append(name)
        results[k] = {"silhouette": sil, "clusters": clusters}
        if sil > best_sil:
            best_sil = sil
            best_k = k

    return {
        "best_k": best_k,
        "best_silhouette": best_sil,
        "per_k": results,
    }


def confidence_axis_analysis(
    sim_matrix: np.ndarray,
    state_names: list[str],
) -> dict:
    """Analyze whether the dominant structure is a confidence axis.

    Tests the hypothesis that the primary geometric structure is
    'confident' vs 'uncertain' rather than the 4-category taxonomy.
    """
    idx = {s: i for i, s in enumerate(state_names)}

    confident_states = ["certain", "asserting", "recalling", "established_consensus"]
    uncertain_states = ["uncertain", "guessing", "confabulating", "contested",
                        "unknown_to_science", "hedging", "speculating"]

    avail_conf = [s for s in confident_states if s in idx]
    avail_unc = [s for s in uncertain_states if s in idx]

    if len(avail_conf) < 2 or len(avail_unc) < 2:
        return {"error": "Not enough states available"}

    # Within confident
    conf_sims = []
    for i, s1 in enumerate(avail_conf):
        for s2 in avail_conf[i + 1:]:
            conf_sims.append(sim_matrix[idx[s1], idx[s2]])

    # Within uncertain
    unc_sims = []
    for i, s1 in enumerate(avail_unc):
        for s2 in avail_unc[i + 1:]:
            unc_sims.append(sim_matrix[idx[s1], idx[s2]])

    # Cross
    cross_sims = []
    for s1 in avail_conf:
        for s2 in avail_unc:
            cross_sims.append(sim_matrix[idx[s1], idx[s2]])

    return {
        "confident_states": avail_conf,
        "uncertain_states": avail_unc,
        "within_confident_mean": float(np.mean(conf_sims)),
        "within_uncertain_mean": float(np.mean(unc_sims)),
        "cross_mean": float(np.mean(cross_sims)),
        "gap": float(
            (np.mean(conf_sims) + np.mean(unc_sims)) / 2 - np.mean(cross_sims)
        ),
    }


def run_umap(directions: dict[str, np.ndarray], seed: int = 42) -> np.ndarray | None:
    """Run UMAP on state vectors. Returns 2D projections or None if umap unavailable."""
    try:
        import umap
    except ImportError:
        logger.warning("umap-learn not installed, falling back to PCA for 2D projection")
        return None

    state_names = sorted(directions.keys())
    vecs = np.stack([directions[s] for s in state_names])

    reducer = umap.UMAP(
        n_components=2,
        metric="cosine",
        n_neighbors=min(5, len(state_names) - 1),
        min_dist=0.3,
        random_state=seed,
    )
    embedding = reducer.fit_transform(vecs)
    return embedding


def run_pca_2d(directions: dict[str, np.ndarray]) -> np.ndarray:
    """Fallback: PCA for 2D projection."""
    from sklearn.decomposition import PCA
    state_names = sorted(directions.keys())
    vecs = np.stack([directions[s] for s in state_names])
    pca = PCA(n_components=2)
    return pca.fit_transform(vecs)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_similarity_heatmap(
    sim_matrix: np.ndarray,
    state_names: list[str],
    model_short: str,
    output_dir: Path,
) -> None:
    """15x15 cosine similarity heatmap with category grouping."""
    # Sort by category for visual clarity
    categories = [STATE_TO_CATEGORY.get(s, "unknown") for s in state_names]
    cat_order = ["self_knowledge", "world_knowledge", "reasoning_mode", "epistemic_stance"]
    sorted_indices = sorted(range(len(state_names)),
                            key=lambda i: (cat_order.index(categories[i])
                                           if categories[i] in cat_order else 99,
                                           state_names[i]))

    sorted_names = [state_names[i] for i in sorted_indices]
    sorted_cats = [categories[i] for i in sorted_indices]
    sorted_sim = sim_matrix[np.ix_(sorted_indices, sorted_indices)]

    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(sorted_sim, cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")

    ax.set_xticks(range(len(sorted_names)))
    ax.set_yticks(range(len(sorted_names)))
    ax.set_xticklabels(sorted_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(sorted_names, fontsize=8)

    # Add category color bars
    for i, cat in enumerate(sorted_cats):
        color = CATEGORY_COLORS.get(cat, "gray")
        ax.add_patch(plt.Rectangle((-0.5, i - 0.5), -0.3, 1, color=color, clip_on=False))
        ax.add_patch(plt.Rectangle((i - 0.5, -0.5), 1, -0.3, color=color, clip_on=False))

    # Category boundaries
    boundaries = []
    prev_cat = sorted_cats[0]
    for i, cat in enumerate(sorted_cats):
        if cat != prev_cat:
            boundaries.append(i - 0.5)
            prev_cat = cat
    for b in boundaries:
        ax.axhline(y=b, color="black", linewidth=1.5, alpha=0.5)
        ax.axvline(x=b, color="black", linewidth=1.5, alpha=0.5)

    # Annotate values
    for i in range(len(sorted_names)):
        for j in range(len(sorted_names)):
            val = sorted_sim[i, j]
            color = "white" if abs(val) > 0.6 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=5.5, color=color)

    plt.colorbar(im, ax=ax, label="Cosine similarity", shrink=0.8)
    ax.set_title(f"Epistemic Vector Cosine Similarities — {model_short}", fontsize=13)
    plt.tight_layout()

    fig.savefig(output_dir / f"similarity_matrix_{model_short}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"  Saved similarity heatmap for {model_short}")


def plot_embedding(
    embedding: np.ndarray,
    state_names: list[str],
    model_short: str,
    method: str,
    output_dir: Path,
) -> None:
    """2D scatter plot of state vectors colored by category."""
    categories = [STATE_TO_CATEGORY.get(s, "unknown") for s in state_names]

    fig, ax = plt.subplots(figsize=(9, 7))

    for cat in ["self_knowledge", "world_knowledge", "reasoning_mode", "epistemic_stance"]:
        mask = [c == cat for c in categories]
        idxs = [i for i, m in enumerate(mask) if m]
        if idxs:
            ax.scatter(
                embedding[idxs, 0], embedding[idxs, 1],
                c=CATEGORY_COLORS[cat], label=CATEGORY_LABELS[cat],
                s=100, edgecolors="white", linewidths=0.5, zorder=3,
            )

    # Label each point
    for i, name in enumerate(state_names):
        ax.annotate(
            name.replace("_", "\n"),
            (embedding[i, 0], embedding[i, 1]),
            fontsize=7, ha="center", va="bottom",
            xytext=(0, 6), textcoords="offset points",
        )

    ax.set_title(f"Epistemic State Vectors ({method}) — {model_short}", fontsize=13)
    ax.legend(fontsize=10, loc="best")
    ax.grid(True, alpha=0.2)
    ax.set_xlabel(f"{method} dim 1", fontsize=10)
    ax.set_ylabel(f"{method} dim 2", fontsize=10)

    plt.tight_layout()
    fig.savefig(output_dir / f"embedding_{method.lower()}_{model_short}.png",
                dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_cross_model_comparison(all_results: dict, output_dir: Path) -> None:
    """Compare key metrics across all models."""
    models = sorted(all_results.keys())

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. Within vs between gap per model
    ax = axes[0]
    gaps = [all_results[m]["distances"]["gap"] for m in models]
    p_vals = [all_results[m]["permutation"]["p_value"] for m in models]
    colors = ["#2ca02c" if p < 0.05 else "#d62728" for p in p_vals]
    bars = ax.bar(range(len(models)), gaps, color=colors, edgecolor="white")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylabel("Within - Between category similarity", fontsize=11)
    ax.set_title("Category separability gap", fontsize=12)
    for i, (g, p) in enumerate(zip(gaps, p_vals)):
        ax.text(i, g + 0.005, f"p={p:.4f}", ha="center", fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    # 2. Key pairwise: uncertain vs contested across models
    ax = axes[1]
    unc_cont = [all_results[m]["key_pairs"].get("uncertain_vs_contested", float("nan"))
                for m in models]
    unc_unk = [all_results[m]["key_pairs"].get("uncertain_vs_unknown_to_science", float("nan"))
               for m in models]
    x = np.arange(len(models))
    w = 0.35
    ax.bar(x - w/2, unc_cont, w, label="uncertain vs contested", color="#377eb8")
    ax.bar(x + w/2, unc_unk, w, label="uncertain vs unknown_to_science", color="#ff7f00")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylabel("Cosine similarity", fontsize=11)
    ax.set_title('"I don\'t know" vs "nobody knows"', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    ax.axhline(y=0, color="black", linewidth=0.5)

    # 3. Silhouette scores
    ax = axes[2]
    sils = [all_results[m]["silhouette"]["silhouette"] for m in models]
    ax.bar(range(len(models)), sils, color="#984ea3", edgecolor="white")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylabel("Silhouette score (cosine)", fontsize=11)
    ax.set_title("Category clustering quality", fontsize=12)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_dir / "cross_model_separability.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved cross-model comparison plot")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Phase 9a: Separability analysis")
    parser.add_argument("--models", nargs="+", default=ALL_MODELS)
    parser.add_argument("--n-permutations", type=int, default=10000)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for model in args.models:
        logger.info(f"\n{'='*60}")
        logger.info(f"Model: {model}")
        logger.info(f"{'='*60}")

        directions = get_best_layer_vectors(model)
        if directions is None:
            logger.warning(f"No vectors found for {model}, skipping")
            continue

        logger.info(f"Loaded {len(directions)} state vectors")

        # 1. Full similarity matrix
        sim_matrix, state_names = compute_similarity_matrix(directions)
        logger.info(f"Computed {len(state_names)}x{len(state_names)} similarity matrix")

        # 2. Within vs between distances
        distances = within_vs_between_distances(sim_matrix, state_names)
        logger.info(
            f"Within-category mean: {distances['within_mean']:.4f}, "
            f"Between-category mean: {distances['between_mean']:.4f}, "
            f"Gap: {distances['gap']:.4f}"
        )

        # 3. Permutation test
        logger.info(f"Running permutation test ({args.n_permutations} permutations)...")
        perm = permutation_test_separability(
            sim_matrix, state_names, n_permutations=args.n_permutations
        )
        logger.info(
            f"Permutation test: observed gap={perm['observed_gap']:.4f}, "
            f"p={perm['p_value']:.6f}, z={perm['effect_size_z']:.2f}"
        )

        # 4. Silhouette score
        sil = silhouette_analysis(directions)
        logger.info(f"Silhouette score: {sil['silhouette']:.4f}")

        # 5. Key pairwise similarities
        key_pairs = key_pairwise_similarities(sim_matrix, state_names)
        for pair_name, sim_val in sorted(key_pairs.items()):
            logger.info(f"  {pair_name}: {sim_val:.4f}")

        # 6. UMAP / PCA embedding
        embedding = run_umap(directions)
        method = "UMAP"
        if embedding is None:
            embedding = run_pca_2d(directions)
            method = "PCA"

        # 6. Unsigned (absolute) separability test
        logger.info("Running unsigned (absolute cosine) separability test...")
        unsigned = unsigned_separability_test(
            sim_matrix, state_names, n_permutations=args.n_permutations
        )
        logger.info(
            f"Unsigned separability: gap={unsigned['observed_gap']:.4f}, "
            f"p={unsigned['p_value']:.6f}"
        )

        # 7. Self-uncertainty vs world-uncertainty test
        logger.info("Running self vs world uncertainty separability...")
        unc_source = uncertainty_source_separability(
            sim_matrix, state_names, n_permutations=args.n_permutations
        )
        if "error" not in unc_source:
            logger.info(
                f"Uncertainty source: within_self={unc_source['within_self_mean']:.4f}, "
                f"within_world={unc_source['within_world_mean']:.4f}, "
                f"cross={unc_source['cross_mean']:.4f}, p={unc_source['p_value']:.6f}"
            )

        # 8. Data-driven clustering
        logger.info("Running data-driven clustering (k=2..6)...")
        clustering = data_driven_clustering(directions)
        logger.info(
            f"Optimal k={clustering['best_k']} "
            f"(silhouette={clustering['best_silhouette']:.4f})"
        )

        # 9. Confidence axis analysis
        conf_axis = confidence_axis_analysis(sim_matrix, state_names)
        if "error" not in conf_axis:
            logger.info(
                f"Confidence axis: within_conf={conf_axis['within_confident_mean']:.4f}, "
                f"within_unc={conf_axis['within_uncertain_mean']:.4f}, "
                f"cross={conf_axis['cross_mean']:.4f}"
            )

        # Store results
        all_results[model] = {
            "sim_matrix": sim_matrix.tolist(),
            "state_names": state_names,
            "distances": distances,
            "permutation": perm,
            "silhouette": sil,
            "key_pairs": key_pairs,
            "unsigned_separability": unsigned,
            "uncertainty_source": unc_source,
            "data_driven_clustering": clustering,
            "confidence_axis": conf_axis,
        }

        # Plots
        plot_similarity_heatmap(sim_matrix, state_names, model, args.output_dir)
        sorted_names = sorted(directions.keys())
        plot_embedding(embedding, sorted_names, model, method, args.output_dir)

    # Cross-model comparison
    if len(all_results) > 1:
        plot_cross_model_comparison(all_results, args.output_dir)

    # Save full report
    # Remove numpy arrays for JSON
    json_results = {}
    for model, res in all_results.items():
        json_results[model] = {
            "state_names": res["state_names"],
            "distances": res["distances"],
            "permutation": res["permutation"],
            "silhouette": res["silhouette"],
            "key_pairs": res["key_pairs"],
            "sim_matrix": res["sim_matrix"],
            "unsigned_separability": res.get("unsigned_separability"),
            "uncertainty_source": res.get("uncertainty_source"),
            "data_driven_clustering": res.get("data_driven_clustering"),
            "confidence_axis": res.get("confidence_axis"),
        }

    report_path = args.output_dir / "phase9a_separability_report.json"
    with open(report_path, "w") as f:
        json.dump(json_results, f, indent=2)
    logger.info(f"\nSaved report: {report_path}")

    # Print summary
    print("\n" + "=" * 70)
    print("PHASE 9a: SEPARABILITY ANALYSIS SUMMARY")
    print("=" * 70)

    for model in sorted(all_results.keys()):
        r = all_results[model]
        print(f"\n{model}:")
        print(f"  --- Original 4-category test (signed cosine) ---")
        print(f"  Within-cat similarity:  {r['distances']['within_mean']:.4f}")
        print(f"  Between-cat similarity: {r['distances']['between_mean']:.4f}")
        print(f"  Gap:                    {r['distances']['gap']:.4f}")
        print(f"  Permutation p-value:    {r['permutation']['p_value']:.6f}")
        print(f"  Silhouette score:       {r['silhouette']['silhouette']:.4f}")

        uns = r.get("unsigned_separability", {})
        if uns:
            print(f"  --- Unsigned (|cosine|) 4-category test ---")
            print(f"  Gap:                    {uns['observed_gap']:.4f}")
            print(f"  Permutation p-value:    {uns['p_value']:.6f}")
            print(f"  Effect size (z):        {uns['effect_size_z']:.2f}")

        unc = r.get("uncertainty_source", {})
        if unc and "error" not in unc:
            print(f"  --- Self vs World uncertainty ---")
            print(f"  Within self-unc:        {unc['within_self_mean']:.4f}")
            print(f"  Within world-unc:       {unc['within_world_mean']:.4f}")
            print(f"  Cross (self x world):   {unc['cross_mean']:.4f}")
            print(f"  Gap:                    {unc['observed_gap']:.4f}")
            print(f"  Permutation p-value:    {unc['p_value']:.6f}")

        clust = r.get("data_driven_clustering", {})
        if clust:
            print(f"  --- Data-driven clustering ---")
            print(f"  Best k:                 {clust['best_k']}")
            print(f"  Silhouette:             {clust['best_silhouette']:.4f}")
            best_clusters = clust["per_k"][clust["best_k"]]["clusters"]
            for ci, members in sorted(best_clusters.items(), key=lambda x: int(x[0])):
                print(f"    Cluster {ci}: {', '.join(members)}")

        conf = r.get("confidence_axis", {})
        if conf and "error" not in conf:
            print(f"  --- Confidence axis ---")
            print(f"  Within confident:       {conf['within_confident_mean']:.4f}")
            print(f"  Within uncertain:       {conf['within_uncertain_mean']:.4f}")
            print(f"  Cross (conf x unc):     {conf['cross_mean']:.4f}")
            print(f"  Gap:                    {conf['gap']:.4f}")

        print(f"  --- Key pairs ---")
        print(f"  uncertain vs contested:         {r['key_pairs'].get('uncertain_vs_contested', 'N/A')}")
        print(f"  uncertain vs unknown_to_science: {r['key_pairs'].get('uncertain_vs_unknown_to_science', 'N/A')}")
        print(f"  certain vs uncertain:            {r['key_pairs'].get('certain_vs_uncertain', 'N/A')}")
        print(f"  guessing vs confabulating:       {r['key_pairs'].get('guessing_vs_confabulating', 'N/A')}")

    # Cross-model summaries
    if len(all_results) > 1:
        print(f"\n--- CROSS-MODEL SUMMARY ---")
        # Original test
        gaps = [all_results[m]["distances"]["gap"] for m in all_results]
        p_vals = [all_results[m]["permutation"]["p_value"] for m in all_results]
        sig_count = sum(1 for p in p_vals if p < 0.05)
        print(f"  4-cat signed: {sig_count}/{len(all_results)} significant (p<0.05)")

        # Unsigned test
        uns_pvals = [all_results[m].get("unsigned_separability", {}).get("p_value", 1.0)
                     for m in all_results]
        sig_uns = sum(1 for p in uns_pvals if p < 0.05)
        print(f"  4-cat unsigned: {sig_uns}/{len(all_results)} significant (p<0.05)")

        # Uncertainty source test
        unc_pvals = [all_results[m].get("uncertainty_source", {}).get("p_value", 1.0)
                     for m in all_results]
        sig_unc = sum(1 for p in unc_pvals if p < 0.05)
        print(f"  Self vs world unc: {sig_unc}/{len(all_results)} significant (p<0.05)")

    print("=" * 70)


if __name__ == "__main__":
    main()
