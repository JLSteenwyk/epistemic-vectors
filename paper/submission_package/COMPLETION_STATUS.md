# Completion status — Geometry of Knowing → Nature Computational Science

Updated: 2026-07-04

Tracks the phases defined in `COMPLETION_PROMPT.md`. Check boxes with dated notes as items resolve.

## Phase C — front/back matter
- [x] Draft `sections/back_matter.tex` — data availability, code availability, ethics, acknowledgements skeleton, reporting-summary placeholder (2026-07-04)
- [x] Wire back matter into `main.tex` (2026-07-04)
- [ ] Human-only: final title
- [ ] Human-only: authors, affiliations, ORCIDs
- [ ] Human-only: corresponding author designation
- [ ] Human-only: funding / grant numbers
- [ ] Human-only: competing interests statement
- [ ] Human-only: CRediT author contributions
- [ ] Human-only: Zenodo DOI for data + vectors archive (mint at submission)
- [ ] Human-only: preprint (arXiv) DOI (post at submission)

## Phase D — voice, humanizer, stop-slop pass
- [x] Abstract — normalised US→UK spelling (`behaviour`), "poorly understood" → "unknown" (2026-07-04)
- [x] Introduction — cut "surprisingly", "not only … but also", second "Recent", "variously described as", "obvious risks", "conceptually important respect", "we found that", "something fundamental" (2026-07-04)
- [x] Results — minor cleanup ("driven mainly by" → "driven by") (2026-07-04)
- [x] Discussion — cleaned "not only" phrasing (2026-07-04)
- [x] Methods — removed duplicate `[repository URL]` block (now lives in back matter) (2026-07-04)
- [x] Figure captions (`sections/figures.tex`) — already clean, no changes needed (2026-07-04)
- [x] Supplementary figure blocks (`sections/supplementary_figures.tex`) — grep pass, no AI-tell vocabulary found (2026-07-04); consolidated into `main.tex` as `\section*{Supplementary Figures}` (2026-07-05)

## Phase E — audits
- [x] Cross-reference audit — 20/20 `\cite{}` keys resolved to `references.bib`; all `Fig.~N` and `Supplementary Fig.~N` numbering consistent with figure files present in `figures_v2/` (2026-07-04)
- [ ] Internal-consistency pass — deferred (requires spot-checking each stat against its JSON report; do at Overleaf-compile time)
- [x] Word count: 4,184 words (intro + results + discussion; 5,000 cap) ✓ (2026-07-04)
- [x] Word count: abstract 130 words (150 cap) ✓ (2026-07-04)
- [x] Display-item count: 6 main figures, 0 tables (at ceiling) ✓ (2026-07-04)
- [ ] Rounding conventions — deferred to internal-consistency pass

## Phase G — FigShare deposit
- [x] `figshare_package/` scaffolded at repo root (2026-07-04)
- [x] Vignettes (both template-based and Claude-regenerated) included
- [x] All 54 figure-source JSON reports included (30 subfolders in `02_source_data/`)
- [x] Full code snapshot (`figures_v2/` + 30+ pipeline scripts + configs + pyproject.toml)
- [x] README, MANIFEST (with figure↔data mapping), LICENCE (MIT + CC-BY-4.0), and `package.sh`
- [x] Sample `figshare_deposit.zip` built (58 MB, 300 files)
- [ ] Human-only: run `package.sh` to also produce `03_extracted_vectors.tar.gz` (~4.5 GB, requires ~10 GB free disk)
- [ ] Human-only: upload both files to FigShare as linked items; mint DOI
- [ ] Human-only: paste FigShare DOI back into `paper/sections/back_matter.tex` and `paper/cover_letter.md`

## Phase F — assembly and submission package
- [ ] Compile single `manuscript.pdf` in Overleaf (human step; supplementary figures now appear at the end of the same document)
- [ ] Verify figure TIFF/PDF are Type-42, ≥ 300 dpi, colourblind-safe (defaults enforced in `scripts/figures_v2/style.py`; visual verify at compile time)
- [x] Cover letter draft (NCS-specific) — `paper/cover_letter.md` (2026-07-04)
- [x] Suggested academic editors (2–3) — deferred to human with template guidance in `paper/suggested_reviewers.md` (2026-07-04)
- [x] Suggested reviewers (4–6) — `paper/suggested_reviewers.md`, organised by expertise (2026-07-04)
- [ ] arXiv preprint (cs.CL, cs.LG) — human step (post at submission or acceptance)
- [ ] Nature Portfolio Reporting Summary PDF — human step (fill official NCS template)
