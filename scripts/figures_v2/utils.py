"""Shared helpers for The geometry of knowing figures."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

from config import OUTPUT_DIR, PANEL_LABEL_SIZE, DPI_PNG, COLOR_CHANCE


def load_json(path):
    with open(path) as f:
        return json.load(f)


def save_fig(fig, name):
    """Save as PDF (vector) + 600 dpi PNG, white background.

    Convention: paper/figures_v2/<name>.{pdf,png}
    """
    out = Path(OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    pdf = out / f"{name}.pdf"
    png = out / f"{name}.png"
    fig.savefig(pdf, facecolor="white", edgecolor="none")
    fig.savefig(png, dpi=DPI_PNG, facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  wrote {pdf.name}, {png.name}")


def panel_label(ax, label, x=-0.16, y=1.06):
    """Bold lowercase Roman, top-left of panel, no parentheses."""
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontsize=PANEL_LABEL_SIZE,
        fontweight="bold",
        va="top", ha="left",
    )


def chance_line(ax, y, horizontal=True, label=None):
    """Dashed grey reference line."""
    if horizontal:
        ax.axhline(y, color=COLOR_CHANCE, linestyle="--", linewidth=0.6, zorder=0)
    else:
        ax.axvline(y, color=COLOR_CHANCE, linestyle="--", linewidth=0.6, zorder=0)


def value_label(ax, x, y, val, fmt="{:.2f}", dy=0.015, fontsize=6, color="#333333", rotation=0):
    """Number above a bar."""
    ax.text(x, y + dy, fmt.format(val), ha="center", va="bottom",
            fontsize=fontsize, color=color, rotation=rotation)


def legend_below(ax, *args, ncol=None, y=-0.22, fontsize=None, **kw):
    """Default legend placement: outside, below the panel, centered.

    Implements scientific_figures.md rule 14c. Caller must reserve
    gridspec `bottom` margin (usually +0.10 over the no-legend default)
    so the legend has its own real estate.
    """
    from config import LEGEND_SIZE
    if fontsize is None:
        fontsize = LEGEND_SIZE
    if ncol is None:
        # auto-pick: one row if it fits, two rows otherwise
        handles = kw.get("handles")
        if handles is None and args:
            handles = args[0]
        n = len(handles) if handles is not None else len(ax.get_legend_handles_labels()[0])
        ncol = n if n <= 4 else (n + 1) // 2
    kw.setdefault("frameon", False)
    kw.setdefault("handlelength", 0.9)
    kw.setdefault("handletextpad", 0.3)
    kw.setdefault("columnspacing", 0.8)
    return ax.legend(*args, loc="upper center",
                     bbox_to_anchor=(0.5, y),
                     ncol=ncol, fontsize=fontsize, **kw)


def fig_legend_below(fig, handles, labels=None, y=0.02, ncol=None,
                     fontsize=None, **kw):
    """Shared legend below a multi-panel figure.

    Anchors at the bottom of the figure; the caller must reserve gridspec
    `bottom` margin so the figure's data panels don't overlap it.
    """
    from config import LEGEND_SIZE
    if fontsize is None:
        fontsize = LEGEND_SIZE
    if ncol is None:
        ncol = len(handles) if len(handles) <= 6 else (len(handles) + 1) // 2
    kw.setdefault("frameon", False)
    kw.setdefault("handlelength", 0.9)
    kw.setdefault("handletextpad", 0.3)
    kw.setdefault("columnspacing", 0.8)
    if labels is None:
        return fig.legend(handles=handles, loc="lower center",
                          bbox_to_anchor=(0.5, y),
                          ncol=ncol, fontsize=fontsize, **kw)
    return fig.legend(handles=handles, labels=labels, loc="lower center",
                      bbox_to_anchor=(0.5, y),
                      ncol=ncol, fontsize=fontsize, **kw)


def add_ci_errorbar(ax, x, y, ci_lo, ci_hi, color="#333333", **kw):
    yerr_lo = y - ci_lo
    yerr_hi = ci_hi - y
    ax.errorbar(x, y, yerr=[[yerr_lo], [yerr_hi]],
                fmt="none", ecolor=color, capsize=3,
                capthick=0.6, linewidth=0.6, **kw)
