#!/usr/bin/env python3
"""Twitter-ready spinning 3D cluster animations with a reveal intro.

Phases:
  1. Intro reveal (~1.7 s): clusters fade + grow into place one-by-one, in
     category order (self-knowledge → world → reasoning → stance). Camera
     does a slow drift for subtle motion.
  2. Spin (~6 s): eased full revolution.

Minimal aesthetic — pure white background, no panes/grid/outlines, just
title + horizontal legend. SPARKIT-derived 9-color palette.

Source data: paper/figures/distinct_clusters/distinct_clusters_{model}.npz
Output: paper/figures/distinct_clusters/spin_{model}.gif and
        paper/figures/distinct_clusters/spin_all_models.gif
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

BASE = Path(__file__).resolve().parent.parent
SRC_DIR = BASE / "paper" / "figures" / "distinct_clusters"
OUT_DIR = BASE / "paper" / "figures" / "distinct_clusters"

MODELS = ["qwen25_1_5b"]
MODEL_LABELS = {
    "gemma2": "Gemma 2 9B", "llama31": "Llama 3.1 8B", "olmo3": "OLMo 3 7B",
    "qwen25": "Qwen 2.5 7B", "qwen25_1_5b": "Qwen 2.5 1.5B", "mistral": "Mistral 7B v0.3",
}
# Order chosen so reveal flows by category:
# self-knowledge → world → reasoning → stance
DISTINCT_STATES = [
    "uncertain", "guessing", "confabulating",
    "established_consensus",
    "deriving", "analogizing", "estimating",
    "hedging", "speculating",
]
STATE_COLOR = {
    "uncertain":             "#fcd34d",
    "guessing":              "#e87a09",
    "confabulating":         "#7f1d1d",
    "established_consensus": "#10b981",
    "deriving":              "#047857",
    "analogizing":           "#34d399",
    "estimating":            "#06b6d4",
    "hedging":               "#6366f1",
    "speculating":           "#ec4899",
}
SHORT = {
    "uncertain": "Uncertain", "guessing": "Guessing", "confabulating": "Confabulating",
    "established_consensus": "Estab. consensus",
    "deriving": "Deriving", "analogizing": "Analogizing", "estimating": "Estimating",
    "hedging": "Hedging", "speculating": "Speculating",
}
INK = "#0f172a"

# Epistemic-state category groupings (used for grouped legends)
CATEGORY_GROUPS = [
    ("SELF-KNOWLEDGE", ["uncertain", "guessing", "confabulating"]),
    ("WORLD-KNOWLEDGE", ["established_consensus"]),
    ("REASONING MODE", ["deriving", "analogizing", "estimating"]),
    ("EPISTEMIC STANCE", ["hedging", "speculating"]),
]
CATEGORY_COLOR = {
    "SELF-KNOWLEDGE": "#b45309",   # warm amber (self-uncertainty)
    "WORLD-KNOWLEDGE": "#047857",  # deep emerald (verified knowledge)
    "REASONING MODE": "#06b6d4",   # cyan (computation)
    "EPISTEMIC STANCE": "#9333ea", # purple (stance)
}


def _draw_grouped_legend_horizontal(fig, *, bottom=0.0, height=0.10,
                                    dot_size=80, state_fontsize=10,
                                    cat_fontsize=9.5):
    """Draw a horizontal grouped legend across the bottom of the figure.

    Category headers sit above their member dots; states are grouped tightly.
    """
    ax = fig.add_axes([0.02, bottom, 0.96, height])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    total_items = sum(len(g[1]) for g in CATEGORY_GROUPS)
    group_gap = 0.04
    n_gaps = len(CATEGORY_GROUPS) - 1
    slot_w = (1.0 - group_gap * n_gaps) / total_items

    x = 0.0
    for cat_name, states in CATEGORY_GROUPS:
        group_w = slot_w * len(states)
        cx = x + group_w / 2
        # Category header — small caps, accent-colored
        ax.text(cx, 0.93, cat_name, ha="center", va="top",
                fontsize=cat_fontsize, fontweight="bold",
                color=CATEGORY_COLOR[cat_name], family="DejaVu Sans")
        # Underline accent
        ax.plot([x + 0.012, x + group_w - 0.012], [0.75, 0.75],
                color=CATEGORY_COLOR[cat_name], linewidth=1.3, solid_capstyle="round")
        # Dots + labels
        for j, s in enumerate(states):
            item_x = x + (j + 0.5) * slot_w
            ax.scatter(item_x, 0.45, c=STATE_COLOR[s], s=dot_size,
                       edgecolors="none", clip_on=False)
            ax.text(item_x, 0.18, SHORT[s], ha="center", va="top",
                    fontsize=state_fontsize, color=INK, family="DejaVu Sans")
        x += group_w + group_gap


def _draw_grouped_legend_vertical(fig, *, left=0.72, right=0.99,
                                  top=0.85, bottom=0.10,
                                  dot_size=80, state_fontsize=10,
                                  cat_fontsize=9.5):
    """Draw a vertical grouped legend (for single-model 1:1 layout)."""
    ax = fig.add_axes([left, bottom, right - left, top - bottom])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Compute vertical positions: each category gets a header line + n_items lines + gap
    cat_header_h = 0.07
    item_h = 0.075
    gap_h = 0.04
    total_h = sum(cat_header_h + len(s) * item_h for _, s in CATEGORY_GROUPS) \
              + gap_h * (len(CATEGORY_GROUPS) - 1)
    y = 1.0
    for cat_name, states in CATEGORY_GROUPS:
        # Header
        ax.text(0.0, y, cat_name, ha="left", va="top",
                fontsize=cat_fontsize, fontweight="bold",
                color=CATEGORY_COLOR[cat_name], family="DejaVu Sans")
        # Underline
        ax.plot([0.0, 0.55], [y - cat_header_h + 0.012, y - cat_header_h + 0.012],
                color=CATEGORY_COLOR[cat_name], linewidth=1.3, solid_capstyle="round")
        y -= cat_header_h
        for s in states:
            ax.scatter(0.05, y - item_h / 2 + 0.015, c=STATE_COLOR[s],
                       s=dot_size, edgecolors="none", clip_on=False)
            ax.text(0.13, y - item_h / 2 + 0.012, SHORT[s], ha="left", va="center",
                    fontsize=state_fontsize, color=INK, family="DejaVu Sans")
            y -= item_h
        y -= gap_h

# Timing
FPS = 24
N_INTRO = 40           # ~1.7 s of intro reveal
N_SPIN = 144           # ~6 s eased revolution
N_FRAMES = N_INTRO + N_SPIN
FADE_FRAMES = 10       # frames over which each cluster fades+grows in
TARGET_ALPHA = 0.92


def _ease(t: float) -> float:
    """Cosine smoothstep — slow at the start and end of the revolution."""
    return 0.5 - 0.5 * np.cos(2 * np.pi * t)


def _ease_out_cubic(p: float) -> float:
    return 1.0 - (1.0 - p) ** 3


def _strip(ax, zoom=7.5):
    """Pure transparent 3D axes — no panes, no grid, no ticks, no labels."""
    ax.set_facecolor("none")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_visible(False)
        try:
            axis.line.set_visible(False)
        except Exception:
            pass
    ax.grid(False)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_xlabel(""); ax.set_ylabel(""); ax.set_zlabel("")
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass
    ax.dist = zoom


def _cluster_factor(state_idx: int, frame: int, n_states: int = 9) -> float:
    """Return [0, 1] appearance factor for `state_idx` at given frame.

    Each state begins fading in at evenly-spaced slots across the intro,
    with each fade taking FADE_FRAMES. Returns 1.0 once spin phase starts.
    """
    if frame >= N_INTRO:
        return 1.0
    if n_states == 1:
        stride = 0
    else:
        stride = max(1.0, (N_INTRO - FADE_FRAMES) / (n_states - 1))
    start = state_idx * stride
    if frame < start:
        return 0.0
    if frame >= start + FADE_FRAMES:
        return 1.0
    return _ease_out_cubic((frame - start) / FADE_FRAMES)


def _build_scatters(ax, coords, labels, target_size):
    """Build one scatter per state, return list of (state, scatter, n_pts)."""
    out = []
    for s in DISTINCT_STATES:
        mask = labels == s
        if not mask.any():
            out.append((s, None, 0))
            continue
        sc = ax.scatter(coords[mask, 0], coords[mask, 1], coords[mask, 2],
                        c=STATE_COLOR[s], s=target_size, edgecolors="none",
                        alpha=TARGET_ALPHA, depthshade=True)
        out.append((s, sc, int(mask.sum())))
    return out


def _apply_appearance(scatters, frame, target_size):
    """Set per-state alpha and size based on the intro schedule."""
    for idx, (_state, sc, n_pts) in enumerate(scatters):
        if sc is None or n_pts == 0:
            continue
        f = _cluster_factor(idx, frame)
        # Alpha fades in
        sc.set_alpha(TARGET_ALPHA * f)
        # Size grows from 35% → 100% with subtle overshoot
        overshoot = 1.0 + 0.08 * np.sin(np.pi * f)
        size = target_size * (0.35 + 0.65 * f) * overshoot
        sc.set_sizes(np.full(n_pts, size))


def _camera_for_frame(i):
    """Camera (elev, azim) at frame i.

    Intro: slow 30° drift while clusters appear (-90 → -60).
    Spin: eased revolution starting from -60.
    """
    if i < N_INTRO:
        p = i / max(1, N_INTRO - 1)
        eased = _ease_out_cubic(p)
        return 22.0, -90.0 + 30.0 * eased
    spin_t = (i - N_INTRO) / max(1, N_SPIN)
    azim = 360.0 * _ease(spin_t) - 60.0
    elev = 22.0 + 3.0 * np.sin(2 * np.pi * spin_t)
    return elev, azim


def render_single(model, dpi=95):
    """Square 1:1 — ideal for Twitter card / Instagram post."""
    npz_path = SRC_DIR / f"distinct_clusters_{model}.npz"
    data = np.load(npz_path, allow_pickle=True)
    coords = data["coords"]
    labels = data["labels"]

    fig = plt.figure(figsize=(8.0, 8.0), dpi=dpi, facecolor="white")
    # Bigger panel, more zoom to match hero aesthetic
    ax = fig.add_axes([0.02, 0.05, 0.68, 0.86], projection="3d")
    _strip(ax, zoom=6.0)

    target_size = 36
    scatters = _build_scatters(ax, coords, labels, target_size)

    # Title at the very top, model label lowered toward the data
    fig.text(0.5, 0.975, "The Geometry of Knowing",
             ha="center", va="top", fontsize=22, fontweight="bold",
             color=INK, family="DejaVu Sans")
    fig.text(0.36, 0.86, MODEL_LABELS[model], ha="center", va="bottom",
             fontsize=16, fontweight="bold", color=INK,
             family="DejaVu Sans")

    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", markersize=11,
                   markerfacecolor=STATE_COLOR[s], markeredgecolor="none",
                   label=SHORT[s])
        for s in DISTINCT_STATES
    ]
    fig.legend(handles=handles, loc="center right",
               bbox_to_anchor=(0.985, 0.50), fontsize=11,
               frameon=False, handletextpad=0.5, labelspacing=1.0)

    def update(i):
        _apply_appearance(scatters, i, target_size)
        elev, azim = _camera_for_frame(i)
        ax.view_init(elev=elev, azim=azim)
        return [s for _, s, _ in scatters if s is not None]

    anim = FuncAnimation(fig, update, frames=N_FRAMES,
                         interval=1000.0 / FPS, blit=False)
    out = OUT_DIR / f"spin_{model}.gif"
    anim.save(out, writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print(f"  wrote {out} ({out.stat().st_size / 1024:.0f} KB)")
    return out


def render_combined(dpi=80):
    """16:9 landscape — Twitter in-stream GIF.

    All 5 models reveal and spin in sync.
    """
    fig = plt.figure(figsize=(16.0, 9.0), dpi=dpi, facecolor="white")

    fig.text(0.5, 0.955, "The Geometry of Knowing",
             ha="center", va="top", fontsize=24, fontweight="bold",
             color=INK, family="DejaVu Sans")

    target_size = 16
    per_axis_scatters = []
    axes = []
    n = len(MODELS)
    pad_left = 0.02
    pad_right = 0.02
    gap = 0.005
    width = (1.0 - pad_left - pad_right - gap * (n - 1)) / n
    bottom = 0.18
    height = 0.62
    for i, m in enumerate(MODELS):
        left = pad_left + i * (width + gap)
        fig.text(left + width / 2, bottom + height + 0.045,
                 MODEL_LABELS[m], ha="center", va="bottom",
                 fontsize=14, fontweight="bold", color=INK)
        ax = fig.add_axes([left, bottom, width, height], projection="3d")
        _strip(ax)
        d = np.load(SRC_DIR / f"distinct_clusters_{m}.npz", allow_pickle=True)
        coords, labels = d["coords"], d["labels"]
        scatters = _build_scatters(ax, coords, labels, target_size)
        per_axis_scatters.append(scatters)
        axes.append(ax)

    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", markersize=12,
                   markerfacecolor=STATE_COLOR[s], markeredgecolor="none",
                   label=SHORT[s])
        for s in DISTINCT_STATES
    ]
    fig.legend(handles=handles, loc="lower center",
               bbox_to_anchor=(0.5, 0.02), fontsize=12,
               frameon=False, ncol=9, handletextpad=0.5,
               columnspacing=1.8)

    def update(i):
        elev, azim = _camera_for_frame(i)
        for ax, scatters in zip(axes, per_axis_scatters):
            _apply_appearance(scatters, i, target_size)
            ax.view_init(elev=elev, azim=azim)
        flat = []
        for scs in per_axis_scatters:
            flat.extend(s for _, s, _ in scs if s is not None)
        return flat

    anim = FuncAnimation(fig, update, frames=N_FRAMES,
                         interval=1000.0 / FPS, blit=False)
    out = OUT_DIR / "spin_all_models.gif"
    anim.save(out, writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print(f"  wrote {out} ({out.stat().st_size / 1024:.0f} KB)")
    return out


def render_combined_hero(hero_model="qwen25_1_5b", dpi=85):
    """16:9 hero layout — one large panel on the left, 2x2 grid on the right.

    Title spans the very top, model labels sit just above their panels.
    Panels are sized to fill the canvas (minimal white space).
    """
    fig = plt.figure(figsize=(16.0, 9.0), dpi=dpi, facecolor="white")

    # Title at the very top, above all model labels and panels
    fig.text(0.5, 0.975, "The Geometry of Knowing",
             ha="center", va="top", fontsize=24, fontweight="bold",
             color=INK, family="DejaVu Sans")

    target_size_hero = 36
    target_size_small = 14

    per_axis_scatters = []
    axes = []
    target_sizes = []

    # Vertical band for panels (model labels sit just above panel top)
    panels_bottom = 0.07
    panels_top = 0.90

    # --- Hero panel (left, ~58% width to give ~30% more area than before) ---
    hero_left = 0.005
    hero_width = 0.58
    hero_bottom = panels_bottom
    hero_height = panels_top - panels_bottom
    # Model label lowered into the upper part of the panel to sit close to data
    fig.text(hero_left + hero_width / 2, panels_top - 0.105,
             MODEL_LABELS[hero_model], ha="center", va="bottom",
             fontsize=20, fontweight="bold", color=INK)
    ax_hero = fig.add_axes([hero_left, hero_bottom, hero_width, hero_height],
                           projection="3d")
    _strip(ax_hero, zoom=6.0)
    d = np.load(SRC_DIR / f"distinct_clusters_{hero_model}.npz", allow_pickle=True)
    scatters_hero = _build_scatters(ax_hero, d["coords"], d["labels"],
                                    target_size_hero)
    per_axis_scatters.append(scatters_hero)
    axes.append(ax_hero)
    target_sizes.append(target_size_hero)

    # --- 2x2 grid on the right (panels enlarged, labels tight) ---
    # All non-hero models, in canonical order
    grid_order = [m for m in MODELS if m != hero_model]

    grid_left = 0.595
    grid_right = 0.998
    grid_bottom = panels_bottom
    grid_top = panels_top
    col_gap = 0.006
    row_gap = 0.045   # tighter — labels sit close to their panel
    cell_w = (grid_right - grid_left - col_gap) / 2
    cell_h = (grid_top - grid_bottom - row_gap) / 2

    for k, m in enumerate(grid_order):
        col = k % 2
        row = k // 2
        left = grid_left + col * (cell_w + col_gap)
        bottom = grid_top - cell_h - row * (cell_h + row_gap)
        fig.text(left + cell_w / 2, bottom + cell_h - 0.060,
                 MODEL_LABELS[m], ha="center", va="bottom",
                 fontsize=13, fontweight="bold", color=INK)
        ax = fig.add_axes([left, bottom, cell_w, cell_h], projection="3d")
        _strip(ax, zoom=6.3)
        d = np.load(SRC_DIR / f"distinct_clusters_{m}.npz", allow_pickle=True)
        scatters = _build_scatters(ax, d["coords"], d["labels"],
                                   target_size_small)
        per_axis_scatters.append(scatters)
        axes.append(ax)
        target_sizes.append(target_size_small)

    # Horizontal flat legend at the bottom
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", markersize=12,
                   markerfacecolor=STATE_COLOR[s], markeredgecolor="none",
                   label=SHORT[s])
        for s in DISTINCT_STATES
    ]
    fig.legend(handles=handles, loc="lower center",
               bbox_to_anchor=(0.5, 0.02), fontsize=12,
               frameon=False, ncol=9, handletextpad=0.5,
               columnspacing=1.8)

    def update(i):
        elev, azim = _camera_for_frame(i)
        for ax, scatters, tsize in zip(axes, per_axis_scatters, target_sizes):
            _apply_appearance(scatters, i, tsize)
            ax.view_init(elev=elev, azim=azim)
        flat = []
        for scs in per_axis_scatters:
            flat.extend(s for _, s, _ in scs if s is not None)
        return flat

    anim = FuncAnimation(fig, update, frames=N_FRAMES,
                         interval=1000.0 / FPS, blit=False)
    out = OUT_DIR / "spin_all_models_hero.gif"
    anim.save(out, writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print(f"  wrote {out} ({out.stat().st_size / 1024:.0f} KB)")
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["qwen25_1_5b", "combined"]
    for t in targets:
        if t == "combined":
            print("Rendering combined 1x5 panel ...")
            render_combined()
        elif t == "hero":
            print("Rendering combined hero layout ...")
            render_combined_hero()
        else:
            print(f"Rendering {t} (1:1) ...")
            render_single(t)
    print("Done.")


if __name__ == "__main__":
    main()
