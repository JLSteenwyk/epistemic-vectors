#!/usr/bin/env python3
"""Distinct-states t-SNE 3D + spinnable interactive HTML.

Restricts the cluster analysis to the 9 epistemic states that occupy
reliably distinct geometric space (mean k-NN purity ≥ 0.90 AND
min ≥ 0.85 across all five models, from state_collapsibility_report.json).

Outputs:
  - data/qa_cache/distinct_clusters_{model}.npz with 3D t-SNE coords + labels
  - paper/figures/distinct_clusters/distinct_clusters_{model}.html
    (Plotly interactive — drag to rotate)
  - paper/figures/distinct_clusters/distinct_clusters_summary.json

Usage:
    python scripts/run_distinct_clusters.py
"""

from __future__ import annotations

import functools
import json
import logging
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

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
VECTOR_DIR = BASE_DIR / "data" / "vectors"
FIG_DIR = BASE_DIR / "paper" / "figures" / "distinct_clusters"

MODELS = ["qwen25_1_5b"]
MODEL_LABELS = {"gemma2": "Gemma 2", "llama31": "Llama 3.1", "olmo3": "OLMo 3",
                "qwen25": "Qwen 2.5", "qwen25_1_5b": "Qwen 2.5 1.5B", "mistral": "Mistral"}
MODEL_NUM_LAYERS = {"gemma2": 42, "llama31": 32, "olmo3": 32, "qwen25": 28, "qwen25_1_5b": 28, "mistral": 32}

# 9 states with reliable cluster separation (mean k-NN purity ≥ 0.90 across all 5 models)
DISTINCT_STATES = [
    "uncertain", "guessing", "confabulating",
    "established_consensus",
    "deriving", "analogizing", "estimating",
    "hedging", "speculating",
]

# Color palette tied to category
CATEGORIES = {
    "self_knowledge": ["uncertain", "guessing", "confabulating"],
    "world_knowledge": ["established_consensus"],
    "reasoning_mode": ["deriving", "analogizing", "estimating"],
    "epistemic_stance": ["hedging", "speculating"],
}
# Paul Tol's "muted" palette — 9 perceptually-distinct, color-blind safe colors.
# Mapped so warm/dark hues = self-uncertainty, cool hues = reasoning/world,
# greens = grounded knowledge.
STATE_COLOR = {
    "uncertain":             "#DDCC77",  # sand
    "guessing":              "#CC6677",  # rose
    "confabulating":         "#882255",  # wine (dark red)
    "established_consensus": "#117733",  # forest green
    "deriving":              "#332288",  # indigo
    "analogizing":           "#88CCEE",  # sky blue
    "estimating":            "#44AA99",  # teal
    "hedging":               "#999933",  # olive
    "speculating":           "#AA4499",  # magenta-purple
}
SHORT = {
    "uncertain": "Uncertain", "guessing": "Guessing", "confabulating": "Confabulating",
    "established_consensus": "Estab. consensus",
    "deriving": "Deriving", "analogizing": "Analogizing", "estimating": "Estimating",
    "hedging": "Hedging", "speculating": "Speculating",
}


def deep_layer(model_short):
    return int(round(0.70 * MODEL_NUM_LAYERS[model_short]))


def load_present_vignettes(model_short, layer, states):
    rows, labels = [], []
    for s in states:
        path = VECTOR_DIR / f"{model_short}_{s}_present.h5"
        if not path.exists():
            continue
        with h5py.File(path, "r") as f:
            key = f"layer_{layer}"
            if key not in f:
                continue
            acts = np.array(f[key]["activations"])
        rows.append(acts)
        labels.extend([s] * acts.shape[0])
    return np.vstack(rows), np.array(labels)


def pca_3d(X):
    Xc = X - X.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:3].T


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score
    import plotly.graph_objects as go

    summary = {}

    for m in MODELS:
        layer = deep_layer(m)
        logger.info(f"\n{'='*60}\n{m}: layer {layer}\n{'='*60}")
        X, labels = load_present_vignettes(m, layer, DISTINCT_STATES)
        logger.info(f"  shape {X.shape} ({len(set(labels.tolist()))} states)")

        # 3D PCA init for t-SNE
        coords_pca = pca_3d(X)
        tsne = TSNE(
            n_components=3, init=coords_pca,
            perplexity=30, learning_rate="auto",
            random_state=42, max_iter=1500, verbose=0,
        )
        coords = tsne.fit_transform(X)

        # silhouette
        state_to_int = {s: i for i, s in enumerate(sorted(set(labels.tolist())))}
        y = np.array([state_to_int[s] for s in labels])
        sil = float(silhouette_score(coords, y))
        sil_full = float(silhouette_score(X, y, metric="cosine",
                                          sample_size=min(1000, len(y)),
                                          random_state=42))
        logger.info(f"  silhouette (full-D cos) = {sil_full:.3f}, (3D t-SNE) = {sil:.3f}")

        # Save numpy
        npz_path = FIG_DIR / f"distinct_clusters_{m}.npz"
        np.savez_compressed(npz_path, coords=coords, labels=labels)

        # Plotly interactive HTML (spinnable in browser)
        fig = go.Figure()
        for s in DISTINCT_STATES:
            mask = labels == s
            if not mask.any():
                continue
            fig.add_trace(go.Scatter3d(
                x=coords[mask, 0], y=coords[mask, 1], z=coords[mask, 2],
                mode="markers",
                marker=dict(size=4, color=STATE_COLOR[s],
                            line=dict(color="black", width=0.3),
                            opacity=0.85),
                name=SHORT[s],
            ))
        # Add an auto-rotate camera animation via JS (Plotly built-in)
        fig.update_layout(
            title=dict(
                text=(f"{MODEL_LABELS[m]} — distinct epistemic states at layer {layer} "
                      f"(t-SNE 3D; silhouette = {sil:+.2f})"),
                x=0.5, xanchor="center",
            ),
            scene=dict(
                xaxis_title="t-SNE 1",
                yaxis_title="t-SNE 2",
                zaxis_title="t-SNE 3",
                aspectmode="cube",
                camera=dict(eye=dict(x=1.5, y=1.5, z=1.2)),
            ),
            legend=dict(itemsizing="constant"),
            margin=dict(l=0, r=0, t=40, b=0),
            width=900, height=700,
        )

        # Add a "spin" button that rotates the camera
        # Build keyframes around the z-axis at multiple angles
        n_frames = 60
        frames = []
        radius = 2.4
        for k in range(n_frames):
            theta = 2 * np.pi * k / n_frames
            frames.append(go.Frame(
                layout=dict(scene_camera=dict(
                    eye=dict(x=radius * np.cos(theta),
                             y=radius * np.sin(theta),
                             z=1.2)
                )),
                name=str(k),
            ))
        fig.frames = frames
        fig.update_layout(
            updatemenus=[dict(
                type="buttons",
                showactive=False,
                x=0.05, y=0.05,
                xanchor="left", yanchor="bottom",
                buttons=[
                    dict(label="Spin",
                         method="animate",
                         args=[None, dict(frame=dict(duration=80, redraw=True),
                                          fromcurrent=True,
                                          transition=dict(duration=0),
                                          mode="immediate")]),
                    dict(label="Stop",
                         method="animate",
                         args=[[None], dict(frame=dict(duration=0, redraw=False),
                                            mode="immediate",
                                            transition=dict(duration=0))]),
                ],
            )],
        )

        html_path = FIG_DIR / f"distinct_clusters_{m}.html"
        fig.write_html(html_path, include_plotlyjs="cdn", auto_play=False)
        logger.info(f"  wrote {html_path}")

        summary[m] = {
            "layer": int(layer),
            "n": int(X.shape[0]),
            "silhouette_full_cosine": sil_full,
            "silhouette_tsne3d": sil,
            "states": DISTINCT_STATES,
        }

    with open(FIG_DIR / "distinct_clusters_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"\nSaved summary to {FIG_DIR / 'distinct_clusters_summary.json'}")
    print("\nOpen HTML files in a browser to spin the 3D clusters:")
    for m in MODELS:
        print(f"  {FIG_DIR / f'distinct_clusters_{m}.html'}")
    print("\nDone.")


if __name__ == "__main__":
    main()
