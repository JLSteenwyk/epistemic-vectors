# 02_source_data — figure source data (JSON reports)

Every number in the manuscript comes from one of the JSON files here.
Each subfolder corresponds to one analysis phase from the paper. A figure
script in `04_code/figures_v2/` reads one or more of these JSONs and
renders the corresponding display item — the scripts perform no
re-analysis and type no statistics by hand.

## Schema conventions

Reports fall into two shapes.

### 1. Multi-model report (single file)

A single top-level JSON with one sub-key per model
(`gemma2`, `llama31`, `olmo3`, `qwen25`, `mistral`). Each model sub-object
carries the statistics needed to render its panel. Example
(`geometric_manifold/geometric_manifold_report.json`):

```json
{
  "gemma2": {
    "states_present": ["certain", "uncertain", ...],
    "variance_ratio": [0.31, 0.19, ...],
    "cumulative_variance": [0.31, 0.50, ...],
    "coords_3d": [[...], [...], ...],
    "analogies": [{"A":"certain", "B":"uncertain", "C":"recalling", "D":"estimating", "cos":0.83, "p":0.002}, ...],
    "reconstruction_cos": {"certain": 0.87, ...},
    "mean_reconstruction_cos": 0.83
  },
  "llama31": { ... },
  "olmo3":   { ... },
  "qwen25":  { ... },
  "mistral": { ... }
}
```

### 2. Per-model report (one file per model)

For analyses that are expensive to run separately per model (activation
patching, steering, transfer), the subfolder contains one JSON per model
with a consistent name pattern:

```
02_source_data/activation_patching/
├── activation_patching_gemma2.json
├── activation_patching_llama31.json
├── activation_patching_mistral.json
├── activation_patching_olmo3.json
└── activation_patching_qwen25.json
```

Each file's top-level keys describe its own contents; see the docstring
of the corresponding script in `04_code/pipeline/` for the field
dictionary.

### Statistical tests

Reports that carry a hypothesis test typically expose the statistic, the
combined p-value, and the null distribution when it fits in memory (e.g.
`phase9a_revised_report.json` carries a `test_1_meta_analysis`,
`test_2_loso_classification`, and `test_3_pair_bootstrap` sub-object).
Rounding conventions used in the paper: AUC to 2 significant figures,
percentages to 1 decimal place, cosines to 2 decimal places.

## Subfolder index

Follows the analysis phases of the source pipeline. Each row cites the
paper-side script that consumes it.

| Subfolder | Consumed by | Manuscript reference |
|-|-|-|
| `activation_patching/`         | `fig4_patching.py`         | Fig. 4 |
| `calibration/`                 | `figs17_calibration.py`, `fig6_applications.py` | Fig. 6, Supp. Fig. S12 |
| `confab_detection/`            | `fig6_applications.py`     | Fig. 6a,b |
| `confidence_axis_permutation/` | (inline in results.tex)    | Results §2 |
| `cross_model_transfer/`        | `figs5_transfer.py`        | Supp. Fig. S19 |
| `difficulty_stratification/`   | `figs14_pc_correctness.py` | Supp. Fig. S9 |
| `distinct_clusters/`           | `fig2_clusters.py`         | Fig. 5 |
| `domain_geometry/`             | `figs13_domain_geom.py`    | Supp. Fig. S8 |
| `domain_tracking/`             | `figs12_domain.py`         | Supp. Fig. S7 |
| `geometric_manifold/`          | `figs11_manifold.py`       | Supp. Fig. S3 |
| `letter_entropy/`              | `figs18_entropy.py`        | Supp. Fig. S13 |
| `partial_correlation/`         | `figs4_ensemble.py`        | Supp. Fig. S20 |
| `phase10b_robustness/`         | `figs2_robustness.py`      | Supp. Fig. S6 |
| `phase4/`                      | `figs1_behavioral.py`, `fig6_applications.py` | Fig. 6, Supp. Fig. S2 |
| `phase5_stability/`            | `figs2_robustness.py`      | Supp. Fig. S6 (bootstrap CIs) |
| `phase8c_specificity/`         | `figs3_specificity.py`, `fig3_steering.py` | Fig. 3c, Supp. Fig. S5 |
| `phase8d_world_steering/`      | (Discussion, quantitative) | Discussion §2 |
| `phase9a_revised/`             | `fig1_geometry.py`, `figs14_pc_correctness.py` | Fig. 1 |
| `phase9a_separability/`        | `fig5_separability.py`     | Fig. 2 |
| `phase9b_transfer/`            | `figs5_transfer.py`        | Supp. Fig. S19 |
| `phase9c_emergence/`           | `figs8_trajectory.py`      | Supp. Fig. S16 |
| `phase9d_ensemble/`            | `figs4_ensemble.py`        | Supp. Fig. S20 |
| `probe_baseline/`              | `figs10_probe.py`          | Supp. Fig. S18 |
| `residual_subspace/`           | `figs16_residual.py`       | Supp. Fig. S11 |
| `semantic_control/`            | `figs9_semantic.py`        | Supp. Fig. S17 |
| `state_collapsibility/`        | `figs19_20_vignette_clusters.py` | Supp. Figs. S14, S15 |
| `steering/`                    | `fig3_steering.py`         | Fig. 3a,b |
| `trajectory/`                  | `figs8_trajectory.py`      | Supp. Fig. S16 |
| `variance_partition/`          | `figs15_variance.py`       | Supp. Fig. S10 |
| `vignette_clusters/`           | `fig2_clusters.py`, `figs19_20_vignette_clusters.py` | Fig. 5, Supp. Figs. S14–S15 |

## How to load

```python
import json
from pathlib import Path

# multi-model report
with open("02_source_data/geometric_manifold/geometric_manifold_report.json") as fh:
    manifold = json.load(fh)
print(manifold["gemma2"]["mean_reconstruction_cos"])

# per-model report
per_model = {}
for f in Path("02_source_data/activation_patching").glob("*.json"):
    key = f.stem.replace("activation_patching_", "")   # "gemma2", "llama31", ...
    with open(f) as fh:
        per_model[key] = json.load(fh)
```

## Regenerating any JSON report

Every report is produced by a single script under `04_code/pipeline/`.
Naming convention: `run_<phase>.py` produces
`<phase>/<phase>_report.json` (with a few historical variants — see the
script's docstring for exact output path). Each script accepts a `--model`
flag and reads its inputs from `../data/vectors/` (the separately-uploaded
`03_extracted_vectors/` archive after unpacking).
