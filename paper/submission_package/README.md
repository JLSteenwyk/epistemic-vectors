# Submission package — Geometry of Knowing (Nature Computational Science)

Self-contained bundle for uploading the manuscript to Overleaf and
submitting to *Nature Computational Science*.

## Contents

```
submission_package/
├── README.md                    (this file)
├── COMPLETION_PROMPT.md         goal + hard formatting constraints
├── COMPLETION_STATUS.md         dated per-phase checklist
├── main.tex                     manuscript root
├── references.bib               20 BibTeX entries (all cited, all resolve)
├── sections/
│   ├── abstract.tex               130 words (NCS cap: 150)
│   ├── introduction.tex           433 words
│   ├── results.tex                3,182 words
│   ├── discussion.tex             569 words
│   ├── methods.tex                (unlimited word budget in NCS)
│   ├── back_matter.tex            data/code availability, ethics, CRediT template
│   ├── figures.tex                6 main figure captions
│   └── supplementary_figures.tex  20 supplementary figure captions (S1–S20)
├── figures_v2/                  26 figures × PDF + PNG = 52 files
├── cover_letter.md              NCS-formatted cover letter draft
└── suggested_reviewers.md       reviewers organised by expertise
```

Main text (Intro + Results + Discussion): **4,184 / 5,000 words**.
Display items: **6 main figures, 0 tables** (at NCS ceiling).

## Overleaf upload

1. Create a new Overleaf project and upload the contents of this directory
   (drag-and-drop the top-level files and both `sections/` and
   `figures_v2/` folders).
2. Set the compiler to **pdfLaTeX** and the main document to **main.tex**.
3. Compile. `main.tex` produces one PDF containing the manuscript, main
   figures (Fig. 1–6), and supplementary figures (Fig. S1–S20) in that
   order.
4. Fix human-only `[HUMAN: …]` placeholders in `sections/back_matter.tex`
   (title, authors, affiliations, ORCIDs, funding, CRediT, competing
   interests, Zenodo/GitHub URLs).

## What is left before submission

Everything remaining is a human step (see `COMPLETION_STATUS.md` for the
full checklist):

1. Fill `[HUMAN: …]` items in `sections/back_matter.tex` and
   `cover_letter.md`.
2. Compile in Overleaf; visually spot-check figures render at 300+ dpi
   with Type-42 embedded fonts (defaults are already correct in the
   figure pipeline).
3. Mint a Zenodo DOI for the data/code archive; paste into
   `back_matter.tex` and `cover_letter.md`.
4. Post an arXiv preprint (cs.CL, cs.LG); paste DOI similarly.
5. Fill the Nature Portfolio Reporting Summary PDF (NCS official
   template; download from the submission portal).
6. Internal-consistency spot-check: each number in the running text
   should match the corresponding JSON report the figure script reads
   (`../figures/*/*.json` in the source repo — not included in this
   package because the reports are large).

## Source location

The figures in `figures_v2/` are the rendered outputs of the pipeline in
`../scripts/figures_v2/` in the source repo. Regenerate any figure with:

```
cd ../scripts/figures_v2
python3 generate_all.py
```

See `../writing_guides/scientific_figures.md` for the figure standard.
