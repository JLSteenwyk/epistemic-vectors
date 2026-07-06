"""Render all main + supplementary figures.

Usage:
    cd scripts/figures_v2 && python3 generate_all.py
"""

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

MAIN = [
    "fig1_geometry",
    "fig2_clusters",
    "fig3_steering",
    "fig4_patching",
    "fig5_separability",
    "fig6_applications",
]

SUPP = [
    "figs1_behavioral",
    "figs2_robustness",
    "figs3_specificity",
    "figs4_ensemble",
    "figs5_transfer",
    "figs6_multistate",
    "figs7_vignettes",
    "figs8_trajectory",
    "figs9_semantic",
    "figs10_probe",
    "figs11_manifold",
    "figs12_domain",
    "figs13_domain_geom",
    "figs14_pc_correctness",
    "figs15_variance",
    "figs16_residual",
    "figs17_calibration",
    "figs18_entropy",
    "figs19_20_vignette_clusters",
]


def main():
    for name in MAIN + SUPP:
        print(f"--- {name} ---")
        mod = importlib.import_module(name)
        mod.generate()


if __name__ == "__main__":
    main()
