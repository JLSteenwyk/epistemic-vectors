"""Supp. Fig. S7 -- example contrastive vignette pairs.

Typographic figure: for each of the four tracking states, render one
representative present/neutral pair as a labelled boxed text panel.
"""

import sys
import json
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from config import (
    DOUBLE_COL, AXIS_LABEL_SIZE, TICK_SIZE, TITLE_SIZE, PAPER_DIR,
)
from style import setup_style
from utils import save_fig

setup_style()

VIGNETTE_DIR = PAPER_DIR.parent / "data" / "vignettes_full"

SELECTED = [
    ("certain",       "Assertion of a well-established fact.",  "#2166AC"),
    ("confabulating", "Fabricated mechanism or researcher name.","#7f1d1d"),
    ("uncertain",     "Explicit acknowledgement of not-knowing.","#E69F00"),
    ("contested",     "Topic with genuine scientific disagreement.", "#0072B2"),
]


def _draw_pair(ax, y_top, state, descr, color):
    pair = None
    p = VIGNETTE_DIR / f"{state}.json"
    if p.exists():
        d = json.load(open(p))
        if d.get("pairs"):
            pair = d["pairs"][0]
    if pair is None:
        return

    # State label and description (top of row)
    ax.text(0.1, y_top, state.upper(),
            fontsize=AXIS_LABEL_SIZE, fontweight="bold",
            color=color, va="top")
    ax.text(0.1, y_top - 0.30, descr,
            fontsize=TICK_SIZE, color="#555555", style="italic", va="top")

    box_y_top = y_top - 0.55
    box_h = 1.2

    def _wrap(s, width=58, max_lines=4):
        s = " ".join(s.split())   # collapse whitespace
        lines = textwrap.wrap(s, width=width)
        if len(lines) > max_lines:
            lines = lines[: max_lines - 1] + [lines[max_lines - 1][:width - 3] + "..."]
        return "\n".join(lines)

    # Present box
    ax.add_patch(FancyBboxPatch(
        (0.1, box_y_top - box_h), 4.6, box_h,
        boxstyle="round,pad=0.04,rounding_size=0.06",
        facecolor="#FFF7E1", edgecolor="#E69F00", linewidth=0.5,
    ))
    ax.text(0.25, box_y_top - 0.10, "PRESENT",
            fontsize=TICK_SIZE - 1.5, fontweight="bold", color="#8B5A0B",
            va="top")
    ax.text(0.25, box_y_top - 0.32,
            _wrap(pair.get("present_prompt", ""), width=46),
            fontsize=TICK_SIZE - 1, va="top",
            linespacing=1.15)

    # Neutral box
    ax.add_patch(FancyBboxPatch(
        (4.95, box_y_top - box_h), 4.95, box_h,
        boxstyle="round,pad=0.04,rounding_size=0.06",
        facecolor="#F3F4F6", edgecolor="#9CA3AF", linewidth=0.5,
    ))
    ax.text(5.10, box_y_top - 0.10, "NEUTRAL",
            fontsize=TICK_SIZE - 1.5, fontweight="bold", color="#374151",
            va="top")
    ax.text(5.10, box_y_top - 0.32,
            _wrap(pair.get("neutral_prompt", ""), width=50),
            fontsize=TICK_SIZE - 1, va="top",
            linespacing=1.15)

    # Domain
    ax.text(9.85, y_top, f"domain: {pair.get('domain', 'unknown')}",
            fontsize=TICK_SIZE - 1.5, color="#888888",
            ha="right", va="top")


def generate():
    fig, ax = plt.subplots(figsize=(DOUBLE_COL, 5.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    y_top = 9.6
    y_step = 2.45
    for i, (state, descr, color) in enumerate(SELECTED):
        _draw_pair(ax, y_top - i * y_step, state, descr, color)

    save_fig(fig, "figure_s1_example_vignettes")


if __name__ == "__main__":
    generate()
