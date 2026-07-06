# Quickstart — 30-second orientation

You are looking at the data + code deposit for the paper "The geometry of
knowing: epistemic state representations in large language models."

## I want to…

**…understand what this archive is.** Read `README.md`.

**…know what each folder contains.** Read `MANIFEST.md`. Or:

- `01_vignettes/` — the 1,500 prompt pairs used to extract every direction
  vector. Small (< 1 MB). Start here if you want to inspect the raw inputs.
- `02_source_data/` — one JSON per analysis (54 files, 30 subfolders).
  Every number in the manuscript is in here. Small (~64 MB).
- `03_extracted_vectors/` — the 4.5 GB HDF5 archive of raw model
  activations. Uploaded as a separate FigShare item; download only if you
  need to re-run the pipeline.
- `04_code/` — figure scripts + pipeline scripts + configs. Start here if
  you want to reproduce anything.

**…reproduce a specific figure.** Look up the figure in the table at the
bottom of `MANIFEST.md`, find the script in `04_code/figures_v2/`, then:

```bash
pip install -e 04_code/
cd 04_code/figures_v2 && python3 fig4_patching.py   # example: Fig. 4
```

**…reproduce every figure.** `pip install -e 04_code/ && cd 04_code/figures_v2 && python3 generate_all.py`. ~5 min on a laptop, no GPU needed.

**…rerun the underlying analyses (not just re-render).** Read
`04_code/README.md` — you will need the 4.5 GB vector archive and a GPU
box; end-to-end reproduction takes ~15 h per model.

**…know the licence.** Read `LICENCE.md`. Code is MIT, data is CC-BY-4.0.
Model weights and benchmark items are governed by their upstream
licences and are not redistributed here.

**…cite this archive.** See the "Citation" section of `README.md`.

## Layout at a glance

```
figshare_package/
├── README.md          overview + reproduction
├── QUICKSTART.md      this file
├── MANIFEST.md        file inventory + figure ↔ data mapping
├── LICENCE.md         MIT (code) + CC-BY-4.0 (data)
├── CHECKSUMS.txt      SHA-256 for every inline file
├── package.sh         helper: build the upload artefacts
├── 01_vignettes/      README + 30 JSONs (15 states × 2 sets)
├── 02_source_data/    README + 54 JSONs across 30 subfolders
├── 04_code/           README + figures_v2/ + pipeline/ + configs/
└── 03_extracted_vectors_MANIFEST.md   note on the 4.5 GB companion archive
```
