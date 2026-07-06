# Scientific Figures: A Practical Guide

Distilled from the figure pipeline used for the ESM-2/ESM-3 sparse-autoencoder
paper (`INTERPRETABILITY/scripts/publication_figures/`). The goal is figures
that read at a glance in print, hold up at 600 dpi on screen, and look like
they were made by someone who has produced figures for Nature-tier journals
before — because the constraints they enforce (small panels, dense
information, colorblind-safe palettes, vector output) are good defaults for
any venue.

---

## 1. Pick the canvas first

Nature column widths are the right defaults whether or not you submit there.
Designing for a fixed final width forces decisions about font size, panel
density, and which encodings can survive a 2× shrink.

| Width        | Inches | mm  | Use                                 |
|--------------|--------|-----|-------------------------------------|
| Single col   | 3.5    | 89  | Standalone single panel, simple bar |
| 1.5 col      | 4.7    | 120 | 2–3 panels in one row               |
| Double col   | 7.2    | 183 | Multi-panel figures (default for results figures) |

Pick the width before you draw anything. Then size the panels and font so
the final printed figure (which may be ~6 inches wide) is still readable.

---

## 2. Font hierarchy

Four sizes, no more. The hierarchy below is what `INTERPRETABILITY/config.py`
uses and what most Nature-style figures use:

- **Panel label**: 10 pt bold, lowercase Roman (`a, b, c …`)
- **Panel title**: 9 pt
- **Axis label**: 8 pt
- **Tick label / legend**: 7 pt

Sans-serif throughout — Arial / Helvetica / Liberation Sans. Never use the
matplotlib default (DejaVu) for a publication figure; the rendering is
slightly wider and looks home-made.

```python
plt.rcParams.update({
    "font.family":     "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica"],
    "axes.labelsize":  8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
})
```

---

## 3. Minimal axis chrome

Strip everything that isn't load-bearing. Defaults to use:

- Spines: bottom + left only (top + right off)
- Axis line width: 0.5 pt
- Ticks: outward, bottom/left only, 0.5 pt width, 3 pt long, no minor ticks
- No background grid in print figures (a faint horizontal grid is acceptable
  for many-condition plots like heatmaps)
- No box around the legend (`frameon=False`)

Visual noise competes with the data. A reader's eye should land on the bars
or curves, not on the frame.

---

## 4. Color is a semantic channel, not decoration

Three rules.

**4a. Use a colorblind-safe palette.** Defaults that work:

- `friendly_pal("contrast_three")` — `#004488` blue, `#BB5566` rose,
  `#DDAA33` gold. Best for 2–3 category comparisons (ESM-3 vs ESM-2).
- `friendly_pal("bright_seven")` and `friendly_pal("vibrant_seven")` —
  multi-category. Drawn from Paul Tol's palettes; checked under all common
  forms of color blindness.

Never use rainbow / jet for ordered data. Never use red+green as the only
distinguishing channel. Never sample arbitrary RGB.

**4b. One color = one meaning, throughout the figure.** If ESM-3 is dark
blue in panel a, it must be dark blue in panel d. The reader is learning a
private color key as they read; rotating it forces them to re-learn each
panel. Keep a `config.py` that defines colors by *meaning*, not by *index*:

```python
C_ESM3 = "#004488"   # not BRIGHT[0]
C_ESM2 = "#BB5566"
```

**4c. If you need two dimensions, color one and *texture* the other.** Hatch
patterns (`hatch="///"`) carry an extra dimension without spending another
color. Fig 1b of the SAE paper does this for *which scoring model* (solid =
Claude, hatched = GPT) on top of color encoding *which protein model*.

---

## 5. Baselines and reference lines belong on the panel

Every effect needs a context. If you show an AUROC, show what random looks
like. If you show convergence above a threshold, draw the threshold.

Concretely:

- **Chance / null line** as a dashed grey (`color="#888888", linestyle="--",
  linewidth=0.6, zorder=0`).
- **Negative controls plotted alongside the real condition**: random
  projections, shuffled features, PCA-matched dimensionality. The reader
  should not have to flip to a supplement to see what the floor is.
- **Threshold lines** annotated with their value (e.g., `r > 0.3`) directly
  on the axis, not buried in the legend.

The bar that proves your method works is the random-projection bar next to
it.

---

## 6. Value labels on bars

Put the number on top of each bar. The reader should not have to mentally
project up to the y-axis to recover values that are central to the claim.
Use 6–7 pt grey text (`fontsize=6, color="#333333"`). Rotate vertically
(`rotation=90`) only when the bars are dense.

This convention pays off most for tables-disguised-as-bar-charts —
panel-comparison plots where each bar is one data point and the y-position
matters as much as the value.

---

## 7. Error bars

Always specify what they represent. Acceptable defaults:

- **Bootstrap 95% CI** (bias-corrected and accelerated where the
  distribution is skewed) for finite-sample point estimates of correlations,
  AUROC, etc.
- **SEM** if the underlying distribution is approximately Gaussian and the
  reader expects it (rare in interpretability).
- **Min / max range** if n ≤ 5.

Use `capsize=3, capthick=0.6, linewidth=0.6` for hairline carat-style bars.
Avoid thick capped error bars — they fight the data.

Match the error bar to the statistical test you actually ran. Don't bootstrap
a CI and report a parametric p-value, or vice versa.

---

## 8. Multi-panel composition

Use `GridSpec` with explicit margins and ratios. Don't rely on
`tight_layout` — it makes spacing inconsistent across figures of the same
paper.

A reusable pattern from `fig1_interpretability.py`:

```python
gs = gridspec.GridSpec(
    3, 2,
    figure=fig,
    height_ratios=[0.8, 2.0, 2.0],   # schematic narrower than data panels
    hspace=0.45, wspace=0.38,
    left=0.08, right=0.97, top=0.96, bottom=0.06,
)
```

Conventions:

- **One panel = one claim.** If a panel needs a comma-separated headline,
  it should probably be two panels.
- **Reading order** is row-major: a (top-left) → … → final panel
  (bottom-right). Lay panels out so the *narrative* matches the reading
  order. Schematic / pipeline cartoon usually goes top-left or full-width
  on row 0.
- **Panel labels** are bold lowercase Roman (`a`, `b`, `c`), top-left of
  each panel, slightly outside the axes (`x=-0.12, y=1.12, transform=
  ax.transAxes`). 10 pt. No parentheses.

---

## 9. Schematics and pipeline cartoons

A small schematic panel makes a paper look polished and gives the reader
something to point at when they explain the method to a colleague. Keep it:

- **Boxy and orthogonal** (no rotated text, no isometric 3D), drawn with
  `FancyBboxPatch` so corners stay consistent.
- **Color-keyed to the rest of the figure** — if ESM-2 is rose in your bar
  charts, the ESM-2 box is rose.
- **Three to five steps maximum.** A pipeline cartoon with eight boxes is
  a flowchart, not a figure panel.
- **Arrows thin and grey** (`linewidth=0.7, color="#888888"`), no thick
  black diagrammatic arrows.

If the schematic needs more than four boxes, it probably belongs in a
methods-section diagram, not on the first results figure.

---

## 10. Export pipeline

Save both vector and raster. Always.

```python
fig.savefig("fig1.pdf", facecolor="white", edgecolor="none")
fig.savefig("fig1.png", dpi=600, facecolor="white", edgecolor="none")
```

- **PDF** is what the journal wants. Vector, embeds fonts, scales clean.
- **600 dpi PNG** is what slides, posters, Twitter, and the supplementary
  preview want. Don't ship 150-dpi raster from a notebook screenshot.
- `bbox_inches="tight", pad_inches=0.15` — trim whitespace consistently.
- Explicit white background — Jupyter's default transparent background
  will turn black on a dark slide.

A `save_fig(fig, name)` helper that emits both formats and prints the
filenames is worth writing once and using for every figure.

---

## 11. Heatmaps and 2D color encodings

- Use a perceptually uniform colormap (`viridis`, `cividis`,
  `friendly_pal("viridis_eight")`). Never jet.
- For diverging data (positive vs. negative effect), use a true diverging
  map (`coolwarm`, `RdBu_r`) centered at zero. Use `vmin = -vmax`.
- Share the color scale across related heatmaps (e.g., three model
  conditions side by side). Use one shared colorbar, not three.
- Annotate the colorbar with what it measures and its units / range.

---

## 12. Log scales

Use a log y-axis when comparing values spanning more than ~1.5 orders of
magnitude (GO enrichment counts: 67 vs 3.1, in the SAE paper). Mark the log
axis explicitly so the reader doesn't read it as linear. Never use a log
axis to hide that an effect is small in absolute terms.

---

## 13. The figure legend

Write the legend before you write the rest of the manuscript paragraph —
the legend forces you to commit to what each panel claims. A good legend
has:

1. **A bold title statement** that lands the headline finding in one
   clause. (`Sparse autoencoders extract interpretable features from
   protein language models.`) Not just "Figure 1." A reader reading only
   the legends should be able to reconstruct the paper.
2. **A short lead** that defines the experimental setup once, so panels
   don't have to repeat it (model versions, dataset size, layer, n).
3. **Panel-by-panel descriptions in alphabetical order**, each beginning
   with the panel letter in bold.
4. **Embedded numbers** — every number the reader needs to verify the
   claim. Sample sizes, n, p-values, effect sizes. Do not make the reader
   hunt in the results paragraph for what the bar height represents.
5. **What error bars and reference lines mean**, every time.

Example structure (from the SAE paper):

> **Figure 1 | Sparse autoencoders extract interpretable features from
> protein language models.** [Lead sentence with model/dataset details and
> n.] **a,** [Schematic description.] **b,** [Panel description with
> embedded numbers, e.g. "ESM-3: $r = 0.79$ (Claude), $r = 0.75$ (GPT)."]
> Error bars show 95% bias-corrected and accelerated bootstrap CIs from
> protein-level resampling (2,000 iterations).

---

## 14. Text overlap is a failure, not a cosmetic issue

Overlapping text is the single most common way an otherwise-good figure
looks unprofessional. A reviewer who can't read a tick label moves on; a
reader who sees labels stacked on top of each other infers the rest of
the figure wasn't checked either. Treat overlap as a hard bug, not a
polish item.

The matplotlib defaults will produce overlap whenever the data is dense
enough to need labelling at all. The fixes are mechanical, but you have
to apply them deliberately — `tight_layout` and `bbox_inches="tight"`
do not solve text overlap, they just trim whitespace around it.

**14a. Diagnose before you fix.** Before adjusting anything, identify
which of these is happening:

- Adjacent **tick labels** colliding with each other (too many bars, no
  rotation, or rotation but font still too big).
- A **legend** overlapping the data inside the panel.
- **Two legends** placed at the same anchor and drawn on top of each
  other (the classic `ax.add_artist(leg1); ax.legend(...)` bug).
- **Scatter point labels** stacked on top of each other in dense regions
  of a PCA or t-SNE panel.
- **Value labels above bars** colliding with the top of the axes (need
  more headroom in `ylim`).
- **Panel titles** running into the panel above, or into the figure
  title.
- **Axis labels** colliding with the next panel's tick labels (gridspec
  `hspace` / `wspace` too small).
- **Annotation arrows** terminating inside busy data regions.
- **Stacked-bar segment labels** in segments smaller than the label text.

Each has its own fix. Generic "increase the figure size" is rarely the
right answer — it just makes the same overlap larger.

**14b. Tick-label overlap.** If x-ticks won't fit horizontally at the
column width, rotate them. Standard rotations: 30° for short labels,
45° for longer ones, 55° for the longest. Always pair rotation with
`ha="right"` so the label anchors at its end, not its centre:

```python
ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=TICK_SIZE)
```

If labels still don't fit at 55°, the answer is shorter labels, not
smaller font. Abbreviate (`Confab.`, `Est. cons.`, `Phys`) and define
the abbreviations once in the legend.

**14c. Legends go *outside* the panel by default, preferably *below* the
plot.** This is the rule, not the optimization.

Putting the legend inside the axes is almost always wrong. The data
area is the most visually busy region of the figure; dropping a box of
labels on top of it forces the reader to mentally subtract the legend
from the data. Even when the legend doesn't directly cover a curve, it
crowds the eye and steals a corner that could be carrying data.

**Default placement is below the panel, centered, frameless:**

```python
ax.legend(loc="upper center",
          bbox_to_anchor=(0.5, -0.18),    # 18% below the bottom axis
          ncol=N_categories,              # one row if it fits
          frameon=False,
          handlelength=0.9, handletextpad=0.3, columnspacing=0.8)
```

Then expand the gridspec `bottom` margin (e.g. `bottom=0.20` instead
of `bottom=0.10`) so the legend has its own real estate. Do not rely
on `tight_layout` or `bbox_inches="tight"` to reflow around an
outside-anchor legend — set the margins explicitly.

**For shared legends across panels in a multi-panel figure**, use
`fig.legend(...)` anchored below the figure:

```python
fig.legend(handles=h, loc="upper center",
           bbox_to_anchor=(0.5, 0.05),
           ncol=N, frameon=False)
```

or give the legend its own reserved grid cell (a right column for
tall legends, a bottom row for wide ones). Either way, the legend
must not share real estate with any data panel.

**Above the plot is the acceptable fallback** when below is impossible
— e.g. a row of small panels with a long figure caption underneath, or
a figure with a tall column legend on one side already. Anchor at
`bbox_to_anchor=(0.5, 1.20)` and raise `top` accordingly.

**Inside the axes is the last resort.** Use it only when:
- The figure is a single panel with no shared legend, *and*
- The legend has ≤ 3 entries, *and*
- One corner is documentably empty of data (verify visually at final
  print size).

When you do use an in-axes legend, place it with `borderaxespad=0.3`
so it doesn't kiss the spine, and `frameon=False` so it doesn't
draw an extra box:
```python
ax.legend(loc="upper right", borderaxespad=0.3, frameon=False)
```
Default to outside-below otherwise.

**14d. Two legends on one axes.** When a single panel needs two legends
(e.g. one for model colour, one for solid-vs-hatch), they must be placed
at *different* anchors. The classic bug is:

```python
leg1 = ax.legend(handles=h1, loc="upper left")
ax.add_artist(leg1)
ax.legend(handles=h2, loc="upper left")     # WRONG -- overlaps leg1
```

Always pick two different `loc`s, or use `bbox_to_anchor` for at least
one of them. Better still: redesign the encoding so one legend
suffices.

**14e. Scatter-point label crowding (PCA / t-SNE / state vectors).** Do
**not** annotate every point in a dense scatter — the labels will pile
up. Three working patterns:

1. **Label only the cardinal points** that matter for the narrative.
   In an epistemic-state PCA, label `certain`, `confabulating`,
   `established_consensus`, `hedging` — not all 15. Use the legend or
   colour for the rest.
2. **Use `adjustText`** (installable via `pip install adjustText`) to
   push overlapping labels apart with leader lines:
   ```python
   from adjustText import adjust_text
   texts = [ax.text(x[i], y[i], labels[i]) for i in range(n)]
   adjust_text(texts, ax=ax,
               arrowprops=dict(arrowstyle="-", color="0.6", lw=0.2))
   ```
3. **Use a callout panel** that lists the labels with marker swatches
   to the side, and leave the scatter unlabelled.

In 3D scatter plots, none of these work well — there is no clean way to
label individual points without overlap. Show the scatter, defer
identification to a 2D companion panel or the legend.

**14f. Value labels above bars.** Reserve headroom by raising `ylim`
explicitly. If your bars reach 0.90 and you're writing values above them,
set `ax.set_ylim(0, 1.05)`, not `(0, 1.0)`. For value labels in vertical
bars, offset by a fraction of the y-range, not a fixed scalar:

```python
ymax = ax.get_ylim()[1]
ax.text(x, h + 0.015 * ymax, f"{h:.2f}",
        ha="center", va="bottom", fontsize=6)
```

For grouped bars where adjacent value labels collide horizontally,
either drop alternating labels, rotate the labels vertically
(`rotation=90`), or accept that this panel is too dense for a value
label on every bar.

**14g. Panel title vs panel above.** If `pad=4` on a title makes it
touch the top of its axes, the gridspec `hspace` is too small. Default
to `hspace=0.45` for figures with titles on every panel; tighten only
after you've confirmed nothing overlaps.

**14h. Axis labels colliding across panels.** When two panels share a
row and the right panel's y-tick labels overlap the left panel's right
spine, the fix is `wspace`, not font reduction. Default `wspace=0.30`
for unrelated panels, `wspace=0.04` and `sharey=True` (hide left
ticks on the right panel) for panels showing the same y-axis.

**14i. Annotations and arrows.** If an annotation arrow has to cross
through data to reach its target, the annotation is in the wrong place.
Put the text in an empty corner of the panel and run the arrow there.
Use `connectionstyle="arc3,rad=0.2"` to curve around dense regions if
necessary:

```python
ax.annotate("collapse",
            xy=(x_target, y_target),
            xytext=(x_text, y_text),
            arrowprops=dict(arrowstyle="->", lw=0.5,
                            connectionstyle="arc3,rad=0.2"))
```

**14j. Stacked-bar segment labels.** Only label segments wider than the
label text. A common rule: skip the in-segment label whenever the
segment is < 5% of the total, and let the legend carry it.

**14k. Last resort: open the saved PDF in Illustrator.** Manual nudges
to a handful of labels are sometimes the right call for a final figure.
Don't do this until the matplotlib code produces something 90% of the
way there — manual nudges have to be re-applied every time the data
updates. But also don't ship overlap because nobody wants to open
Illustrator.

---

## 15. Patterns to avoid

These look immediately AI-generated, lazy, or amateur:

- **Default matplotlib palette** (`tab10`). It is fine for exploratory
  plots, never for a paper.
- **`plt.title("Figure showing...")`** language inside the figure. Titles
  describe the panel; the legend describes the figure.
- **Title-case axis labels.** Sentence case: "Median Pearson r", not
  "Median Pearson R".
- **Three-letter "Fig. 1A"** in cross-references — Nature uses lowercase
  letters (`Fig. 1a`).
- **3D bar charts, pie charts, exploded pie charts.** Never.
- **Drop shadows, gradient fills, glowing edges.** Slide-deck aesthetics
  do not survive print.
- **Dark backgrounds.** Black-background plots look striking on Twitter
  and unreadable on a printed journal page or projector.
- **Rainbow / jet / hsv colormaps.** Not perceptually uniform; not
  colorblind safe.
- **Animated GIFs *as the only version*** of a figure. Make a static
  poster frame too.
- **Inline color keys repeated in every panel.** Define the color
  semantics once (in the legend or a single legend panel) and let the
  reader carry them.
- **`tight_layout` with no margin control.** Spacing varies across runs
  and looks inconsistent across figures.
- **Font fallback to DejaVu Sans.** Print rendering looks home-made.
- **In-axes legend on a multi-panel figure.** Default is outside-below
  (rule 14c). Inside-the-axes is the last-resort fallback for tiny
  single-panel figures only.
- **Two legends on one axes, both at `loc="upper right"`.** They draw on
  top of each other. Use different anchors — or better, one external
  legend below the plot.
- **Annotating every point in a dense scatter.** Label cardinal points
  only, or use `adjustText`.
- **Value labels on bars without raising `ylim`.** The numbers collide
  with the top spine.
- **Rotated tick labels without `ha="right"`.** They anchor by the
  centre and drift off-position.

---

## 16. The 30-second sanity check

Before declaring a figure done, look at it at the final printed size (use
a ruler if you have to) and ask:

1. Can I read every axis tick and legend label?
2. **Is any text overlapping any other text or any data?** Tick labels,
   point labels, value labels, legends, annotations, panel titles.
3. Is every claim in the legend backed by something visible in the panel?
4. Is the floor of the effect (random baseline / chance line) visible
   on the same panel?
5. Does any color appear with two meanings across panels?
6. Does every panel have a single takeaway, or are some doing double
   duty?
7. If I converted this to grayscale, could I still distinguish all
   conditions?

If any answer is no, the figure isn't done.

---

## Reference implementation

See `INTERPRETABILITY/scripts/publication_figures/`:

- `config.py` — column widths, semantic color names, font sizes, DPI.
- `style.py` — `setup_style()` with the rcParams that enforce the
  conventions above.
- `utils.py` — `save_fig()` (PDF + 600 dpi PNG), `panel_label()`.
- `fig1_interpretability.py` — gridspec layout, schematic + 2×2 grid,
  baseline strategy, value labels on bars, dashed chance line.
- `manuscript/figure_legends.tex` — legend voice: bold title statement,
  alphabetical panel descriptions, embedded numbers and CIs.

These four scripts together encode about 90% of the rules in this guide
as runnable code. Start from them.
