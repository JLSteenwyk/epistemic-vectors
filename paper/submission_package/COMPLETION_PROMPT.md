# Completion prompt — Geometry of Knowing → Nature Computational Science submission

Paste this as the task prompt for a future session. It assumes the repo at
`/mnt/ca1e2e99-718e-417c-9ba6-62421455971a/LLM_MECH_INTERP`.

---

## Goal
Finish taking the "Geometry of Knowing" manuscript to a submission-ready Nature
Computational Science (NCS) Article package. The experimental pipeline, the
LaTeX manuscript body (abstract, introduction, results, discussion, methods),
`references.bib`, all six main figures, and all twenty supplementary figures
are done. What remains is front/back matter, a full voice/AI-tell polish pass,
a cross-reference and internal-consistency audit, assembly, and the cover
letter.

## Repo layout (what already exists)
- `paper/main.tex` — NCS-style skeleton (11pt, 1in margins, `naturemag.bst`,
  superscript numbered citations). Loads `sections/{abstract,introduction,
  results,discussion,methods,figures}.tex`.
- `paper/sections/supplementary_figures.tex` — the 20 supplementary figure blocks. Included in `main.tex` after the main-figure section under `\section*{Supplementary Figures}` with `\thefigure` renumbered to the S-prefix. There is no standalone SI document; everything compiles from `main.tex`.
- `paper/references.bib` — 20 entries.
- `paper/figures_v2/` — 26 figures rendered as PDF + 600 dpi PNG (Figure 1–6
  main; Figure S1–S20 supplementary). Legends below plot per project
  preference.
- `scripts/figures_v2/` — figure pipeline. Rebuild with
  `cd scripts/figures_v2 && python3 generate_all.py`. Never hand-edit a
  figure; regenerate it.
- `writing_guides/` — `steenwyk_rokas_style.md`, `humanizer.md`,
  `stop-slop.md`, `scientific_figures.md`.
- `SCALE_UP_PLAN.md` — phase-by-phase status of the experimental work
  (Phases 1–10 mostly done; residual items are experimental, not needed for
  the NCS submission).

## Tasks

### Phase C — front/back matter (add to `main.tex` + a new `sections/back_matter.tex`)
Items needing the human (ask, do not invent): final title (currently "The
geometry of knowing: epistemic state representations in large language
models"), author list, affiliations, ORCIDs, corresponding author,
funding/grant numbers, competing interests, CRediT author contributions.

Items that can be drafted now:
- Data Availability Statement (code on GitHub under an OSI licence; vignette
  corpora + extracted vectors + evaluation outputs deposited on Zenodo; the
  1,910 science multiple-choice items are from the public MMLU-Pro subset; add
  the archive DOI once minted).
- Code Availability Statement.
- Acknowledgements skeleton.
- Ethics statement ("not applicable; no human or animal subjects").
- Reporting Summary placeholder (NCS requires the Nature Portfolio Reporting
  Summary PDF at submission).

### Phase D — voice, humanizer, and stop-slop pass
The manuscript deliberately uses first-person plural ("we") and em-dashes,
which diverges from `steenwyk_rokas_style.md`'s three OVERRIDE rules. Keep
"we" and em-dashes; apply Steenwyk–Rokas *structure* only (grand framing →
"however" turn → "To address this, we…" pivot → "we anticipate" closings;
problem/solution framing; medium-to-long sentences; measured forward-looking
close). Then run:
- `humanizer.md` — remove AI-writing patterns.
- `stop-slop.md` — remove filler intensifiers ("surprisingly", "notably",
  "importantly"), "not only … but also", "in this work we show that",
  redundant "recent"s, doubled "however"s, and vague "something fundamental"
  style claims. Replace with concrete substance.

Do the pass in this order: abstract → introduction → results → discussion →
methods → figure captions → supplementary. Keep the abstract ≤ 150 words
(NCS hard cap, single paragraph, no headings).

### Phase E — audits
- **Cross-reference audit.** Every `\ref{}` and `\cite{}` resolves. Figures
  and tables cited in numerical order. Supplementary figures cited from the
  main text in numerical order. No orphaned bib entries. Run
  `pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex`
  in Overleaf (local machine has no TeX) and check the log for `undefined
  reference`, `citation undefined`, and `multiply defined` warnings.
- **Internal-consistency pass.** Every number in the running text matches its
  figure/supplementary-figure caption and the underlying JSON/CSV report the
  figure script reads. For each main-text statistic, grep the corresponding
  report file under `paper/figures/` and confirm the number. When a statistic
  is a bootstrap mean, use the same rounding convention (2 s.f. for AUC,
  1 d.p. for percentages, 2 d.p. for cosines) throughout.
- **Word count.** Main text (introduction + results + discussion) ≤ 5,000
  words. Methods is not counted against that budget but should be tight.
- **Display-item count.** ≤ 6 display items in the main text; the rest move
  to supplementary. Current count: 6 main figures (at ceiling — do not add).

### Phase F — assembly and submission package
- Assemble `main.tex` → single `manuscript.pdf` (Overleaf) containing the
  manuscript, the six main figures, and the twenty supplementary figures.
- Regenerate any figure that changed with
  `cd scripts/figures_v2 && python3 generate_all.py`; NCS wants PDF or
  high-resolution TIFF (≥ 300 dpi) with editable Type-42 fonts (already the
  default in `style.py`).
- Draft a cover letter emphasising fit for NCS (computational method +
  mechanistic insight into a widely deployed class of models; a
  representation-level result with concrete downstream applications;
  colourblind-safe, reproducible figures; five open-weights model families).
- Suggest 4–6 academic editors / reviewers spanning mechanistic
  interpretability (Marks, Burns, Nanda, Tegmark), NLP/uncertainty
  (Kadavath, Kuhn), and applied ML/AI-safety adjacent (Bowman, Steinhardt).
- Post an arXiv preprint (cs.CL, cs.LG); add the DOI to the manuscript and
  cover letter once minted.

## Hard formatting constraints (do not violate)

### NCS house style
- Abstract ≤ 150 words, single paragraph, no headings, no citations.
- No Significance Statement.
- Numbered superscript citations, `naturemag.bst` style ("1." not "[1]").
- Section order in main text: Introduction, Results, Discussion, Methods.
  (Methods after Discussion, not before.)
- Main text ≤ 5,000 words; ≤ 6 main display items.
- Figure captions ≤ 350 words each; bold panel labels (a, b, c, …).

### Writing — apply the guides in `writing_guides/`, with these project overrides
- `steenwyk_rokas_style.md`: apply structure and rhetorical moves. Do **not**
  apply the three OVERRIDE rules verbatim — this manuscript uses first-person
  "we" and em-dashes deliberately. Verify with
  `grep -nP "[—–]" paper/sections/*.tex` (expect matches; that is fine) and
  no need to grep for "we".
- `humanizer.md` and `stop-slop.md` apply in full to every prose section.
- Never write "this study demonstrates for the first time" or "to the best of
  our knowledge"; state the finding.
- No colons in mid-sentence hedging ("we find:"); colons only for
  enumerations and figure/table captions.

### Figures — regenerate, never hand-edit
The standard is encoded in `writing_guides/scientific_figures.md` and
`scripts/figures_v2/style.py`. Requirements:
- Rebuild with `cd scripts/figures_v2 && python3 generate_all.py`. Outputs
  PDF + 600 dpi PNG to `paper/figures_v2/`.
- Column widths: `SINGLE_COL = 3.5"`, `ONE_HALF = 4.7"`, `DOUBLE_COL = 7.2"`.
- Font sizes: panel labels 10 pt, titles 9 pt, axis labels 8 pt, ticks 7 pt,
  legends 7 pt. Sans-serif (Liberation Sans / Arial), Type-42 embedded.
- Colourblind-safe palettes only. Model colours come from `config.MODEL_COLOR`
  (pypubfigs `vibrant_seven`/`bright_seven`); state categories from
  `CAT_SELF/CAT_WORLD/CAT_REASON/CAT_STANCE`. Heatmaps use `RdBu_r` or
  `cividis` — never `RdYlGn`.
- 3D scatter panels use the GIF aesthetic (white panes, no grid, no ticks,
  no axis lines) — see `fig2_clusters.py` and `figs19_20_vignette_clusters.py`.
- Legends go **below** the plot (`utils.legend_below` or `fig_legend_below`),
  never covering the data. See `feedback_figure_legends` memory and
  `scientific_figures.md` §14c.
- Every number in a figure comes from the corresponding JSON/CSV report under
  `paper/figures/*/`. Never type a statistic by hand into a caption.

## Workflow
- Track progress with a short TODO list in `paper/COMPLETION_STATUS.md`
  (create on first use; check boxes with dated notes).
- Commit in small, logical increments to the local git repo. Do not push
  without asking (no remote is configured for this project as of
  2026-07-04).
- Do not commit large binaries (model weights, activation caches, extracted
  vectors); the `.gitignore` already excludes `venv/`, `data/`, and
  `paper/figures/` (the underlying JSON reports live there and are large).
- The user brings the manuscript to Overleaf for compilation; there is no
  local TeX. Do not attempt `pdflatex` — instead, verify LaTeX syntax by
  reading and, if in doubt, ask.
