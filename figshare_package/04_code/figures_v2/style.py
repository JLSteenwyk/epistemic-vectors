"""Nature-style matplotlib defaults.

Apply `setup_style()` once at the top of every figure script.
Implements the rules from writing_guides/scientific_figures.md sections 2-3.
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from config import (
    AXIS_LABEL_SIZE,
    TICK_SIZE,
    LEGEND_SIZE,
    DPI_PNG,
)


def setup_style():
    """Apply Nature/NCS publication defaults."""
    plt.rcParams.update({
        # Fonts
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "axes.labelsize": AXIS_LABEL_SIZE,
        "axes.titlesize": AXIS_LABEL_SIZE + 1,
        "xtick.labelsize": TICK_SIZE,
        "ytick.labelsize": TICK_SIZE,
        "legend.fontsize": LEGEND_SIZE,
        "legend.title_fontsize": AXIS_LABEL_SIZE,
        # Output
        "figure.dpi": 150,
        "savefig.dpi": DPI_PNG,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.12,
        "savefig.facecolor": "white",
        "savefig.edgecolor": "none",
        # Spines: bottom+left only, thin
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.5,
        # Ticks: outward, no minors
        "xtick.bottom": True,
        "ytick.left": True,
        "xtick.top": False,
        "ytick.right": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.minor.size": 0,
        "ytick.minor.size": 0,
        # Lines / markers
        "lines.linewidth": 1.0,
        "lines.markersize": 3.5,
        # Legend
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.5,
        # Misc
        "pdf.fonttype": 42,   # TrueType -- editable in Illustrator
        "ps.fonttype": 42,
    })
