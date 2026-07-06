"""Shared configuration for The geometry of knowing publication figures.

Implements the conventions from writing_guides/scientific_figures.md.
"""

from pathlib import Path
from pypubfigs.palettes import friendly_pal

# ----- Paths -----
ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = ROOT / "paper"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results" if (ROOT / "results").exists() else PAPER_DIR / "figures"

# Where this re-rendering pipeline writes its output:
OUTPUT_DIR = PAPER_DIR / "figures_v2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Source dirs for input data (npz / json) used by the figure scripts:
DISTINCT_DIR = PAPER_DIR / "figures" / "distinct_clusters"

# ----- Nature column widths (inches) -----
SINGLE_COL = 3.5
ONE_HALF_COL = 4.7
DOUBLE_COL = 7.2

# ----- Font sizes (Nature style) -----
PANEL_LABEL_SIZE = 10
TITLE_SIZE = 9
AXIS_LABEL_SIZE = 8
TICK_SIZE = 7
LEGEND_SIZE = 7
VALUE_LABEL_SIZE = 6

# ----- Output DPI -----
DPI_PNG = 600

# ----- Models (5) -----
MODELS = ["qwen25_1_5b"]
MODEL_LABELS = {
    "gemma2": "Gemma 2",
    "llama31": "Llama 3.1",
    "olmo3": "OLMo 3",
    "qwen25": "Qwen 2.5", "qwen25_1_5b": "Qwen 2.5 1.5B",
    "mistral": "Mistral",
}
MODEL_LAYERS = {"gemma2": 29, "llama31": 22, "olmo3": 22, "qwen25": 20, "qwen25_1_5b": 21, "mistral": 22}

# ----- Palette: colorblind-safe (Paul Tol bright_seven) -----
# Semantic mapping: each model gets a fixed color across every panel in the paper.
BRIGHT = friendly_pal("bright_seven")     # 7 perceptually distinct
VIBRANT = friendly_pal("vibrant_seven")
CONTRAST = friendly_pal("contrast_three")

C_GEMMA2  = BRIGHT[0]   # #4477AA blue
C_LLAMA31 = BRIGHT[6]   # #EE6677 red-pink
C_OLMO3   = BRIGHT[1]   # #228833 green
C_QWEN25  = BRIGHT[2]   # #AA3377 magenta
C_MISTRAL = BRIGHT[5]   # #CCBB44 olive-gold

MODEL_COLOR = {
    "gemma2":  C_GEMMA2,
    "llama31": C_LLAMA31,
    "olmo3":   C_OLMO3,
    "qwen25":  C_QWEN25,
    "qwen25_1_5b": C_QWEN25,
    "mistral": C_MISTRAL,
}

# ----- State category palette (kept consistent with the existing taxonomy figs) -----
CAT_SELF   = "#E69F00"  # warm orange   = self-knowledge
CAT_WORLD  = "#0072B2"  # deep blue     = world-knowledge
CAT_REASON = "#009E73"  # green         = reasoning mode
CAT_STANCE = "#CC79A7"  # rose          = epistemic stance

# ----- 9-state palette for the t-SNE/cluster plots (GIF aesthetic) -----
# Derived from the SPARKIT/extended palette in render_spinning_clusters.py.
# Categorical, perceptually distinct, colorblind-aware (8 of 9 fully safe;
# confabulating uses a deep crimson reserved for that state specifically).
STATE_COLOR = {
    "uncertain":             "#fcd34d",  # light amber
    "guessing":              "#e87a09",  # signature orange
    "confabulating":         "#7f1d1d",  # deep crimson
    "established_consensus": "#10b981",  # emerald
    "deriving":              "#047857",  # forest green
    "analogizing":           "#34d399",  # light green
    "estimating":            "#06b6d4",  # cyan
    "hedging":               "#6366f1",  # indigo
    "speculating":           "#ec4899",  # magenta
}

STATE_SHORT = {
    "uncertain":             "Uncertain",
    "guessing":              "Guessing",
    "confabulating":         "Confabulating",
    "established_consensus": "Estab. consensus",
    "deriving":              "Deriving",
    "analogizing":           "Analogizing",
    "estimating":            "Estimating",
    "hedging":               "Hedging",
    "speculating":           "Speculating",
}

# ----- Tracking states (the 4 used for Q/A correctness analyses) -----
TRACK_STATES = ["certain", "uncertain", "guessing", "confabulating"]
TRACK_SHORT = {
    "certain": "Certain",
    "uncertain": "Uncertain",
    "guessing": "Guessing",
    "confabulating": "Confabulating",
}

# ----- Generic accents -----
COLOR_CHANCE     = "#888888"      # grey reference lines
COLOR_TEXT       = "#333333"      # text on near-bars / value labels
COLOR_DIVERGE_LO = "#2166AC"      # diverging heatmap negative
COLOR_DIVERGE_HI = "#B2182B"      # diverging heatmap positive
