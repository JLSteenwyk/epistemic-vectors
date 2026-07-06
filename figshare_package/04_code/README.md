# 04_code — pipeline and figure code

Two subfolders. The **figures_v2/** scripts rebuild every display item in
the manuscript by reading JSON reports from `../02_source_data/`. The
**pipeline/** scripts produce those JSON reports from the raw
vignettes (`../01_vignettes/`) and extracted vectors (the separately
uploaded `03_extracted_vectors/` archive).

## Directory layout

```
04_code/
├── figures_v2/          26 figure scripts + shared modules + orchestrator
│   ├── config.py             semantic colour + model constants
│   ├── style.py              Nature-column widths, Type-42 font setup
│   ├── utils.py              save_fig, panel_label, legend_below, load_json
│   ├── generate_all.py       runs every fig{N}_*.py in order
│   ├── fig1_geometry.py      Fig. 1
│   ├── fig2_clusters.py      Fig. 2
│   ├── fig3_steering.py      Fig. 3
│   ├── fig4_patching.py      Fig. 4
│   ├── fig5_separability.py  Fig. 5
│   ├── fig6_applications.py  Fig. 6
│   └── figs{1..20}_*.py      Supplementary Figs. S1–S20
├── pipeline/            experimental scripts (produce 02_source_data/*.json)
│   ├── generate_vignettes.py
│   ├── run_activation_patching.py
│   ├── run_calibration.py
│   ├── run_confab_detection.py
│   ├── run_cross_model_transfer.py
│   ├── run_domain_geometry.py
│   ├── run_domain_tracking.py
│   ├── run_geometric_manifold.py
│   ├── run_letter_entropy.py
│   ├── run_multi_state_steering.py
│   ├── run_partial_correlation.py
│   ├── run_phase{4,5,8c,8d,9a,9b,9c,9d,10b}*.py
│   ├── run_probe_baseline.py
│   ├── run_residual_subspace.py
│   ├── run_semantic_control.py
│   └── ... (30+ scripts total)
├── configs/             YAML configs for models + experiments
│   ├── models.yaml           Hugging Face IDs, dtypes, layer counts
│   └── experiments.yaml      shared hyperparameters
└── pyproject.toml       Python dependency manifest
```

## Installation

From the deposit root:

```bash
pip install -e 04_code/
```

This installs the `epistemic_vectors` package plus the runtime
dependencies pinned in `pyproject.toml` (numpy, scipy, scikit-learn,
matplotlib, torch, transformers, nnsight, h5py, pandas, statsmodels,
adjustText, pypubfigs).

Additional dependencies for figure rendering:

- **LaTeX-safe fonts** — figures use `Liberation Sans` / `Arial`; matplotlib
  ships with reasonable fallbacks on most systems.
- **PDF Type-42 embedding** — already the default via `style.setup_style()`.

## Rebuilding every figure

```bash
cd 04_code/figures_v2
python3 generate_all.py
```

Outputs land in `04_code/figures_v2/output/` as PDF (vector) plus 600 dpi
PNG for every main and supplementary figure. Runtime: about 5 minutes on
a modern laptop; no GPU required for the figure step.

To rebuild a single figure:

```bash
python3 fig4_patching.py   # writes figure4_patching.{pdf,png}
```

## Regenerating a JSON report from raw data

Each pipeline script has a docstring identifying its inputs, outputs, and
expected runtime. General template:

```bash
cd 04_code/pipeline
python3 run_activation_patching.py --model gemma2 --model llama31 --model olmo3
```

Common flags:

- `--model {gemma2,llama31,olmo3,qwen25,mistral}` — repeatable.
- `--layer LAYER` — layer index or `auto` (use best-Cohen's-d layer).
- `--n N` — number of items (default: full 1,910-question benchmark).
- `--out PATH` — override output JSON path.
- `--seed SEED` — RNG seed (default: 0).

## Full end-to-end reproduction

Time-expensive steps in order (assuming 2× RTX 6000 Ada or equivalent):

1. Download each model from Hugging Face (see `configs/models.yaml`).
2. Extract activations for all 15 states × 2 conditions × 100 vignettes
   at every layer, per model. `run_pilot.py` for a small dry run,
   `run_phase4.py` for the full extract. **~4 h per model.**
3. Fit contrastive vectors + evaluate behavioural tracking:
   `run_phase4.py`. **~30 min per model.**
4. Steering: `run_multi_state_steering.py`. **~1 h per model.**
5. Activation patching: `run_activation_patching.py`. **~1 h per model.**
6. Analyses (calibration, ensemble, transfer, semantic control,
   robustness, geometric manifold, variance partition, residual, letter
   entropy, probe baseline, per-domain tracking, domain geometry): each
   `run_*.py` script; **~10 min–1 h per model.**
7. Figures: `generate_all.py` (5 min, no GPU).

Total: ~15 h per model on 2× RTX 6000 Ada; ~75 h for the full five-model
sweep. All intermediate JSONs are checkpointed to
`02_source_data/<phase>/` so partial runs are recoverable.

## Coding conventions

- All figure scripts follow the standard in
  `writing_guides/scientific_figures.md` (Nature column widths, Type-42
  fonts, colourblind-safe palettes, legends below the plot).
- Figure scripts must not call the pipeline — they read pre-computed
  JSONs only. This keeps figure regeneration cheap and reproducible.
- Pipeline scripts write self-describing JSONs (keys named for what they
  contain, not for how they were computed).
- Randomness: every stochastic step exposes a `--seed` flag; default is
  always `0`.

## Questions?

The corresponding author for this deposit is [HUMAN: name and email]. For
issues with the pipeline scripts specifically, please open an issue on
the GitHub mirror ([HUMAN: repo URL]) rather than emailing directly, so
that fixes are visible to other users.
