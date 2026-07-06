# Epistemic State Vectors: Nature MI Scale-Up Plan

**Target:** Nature Machine Intelligence
**Status:** Phases 1-6a/c, 5, 7b/c, 8a/b/c/d, 9a/b/c/d, 10b(partial) complete. Key findings below.

---

## Phase 5: Scale Up Vignettes (10 -> 100 pairs per state)

Currently 10 contrastive pairs per state. Need 100 for stable vector estimates and bootstrap CIs.

- [x] Run `scale_vignettes.py` for all 15 states (10 domains x 10 pairs = 100)
- [x] Quality-check expanded vignettes (manual spot-check per state)
- [x] Re-extract vectors for Gemma 2 9B with 100-pair vignettes
- [x] Re-extract vectors for Llama 3.1 8B with 100-pair vignettes
- [x] Re-extract vectors for OLMo 3 7B with 100-pair vignettes
- [x] Compare 10-pair vs 100-pair vector stability (cosine similarity between them)
- [x] Compute bootstrap 95% CIs on vector directions (1000 resamples)
  - **FINDING:** All models show high stability (cosine >0.95). Llama 3.1 most stable (0.991).
    10→100 pairs yields meaningful improvement (subset cosine ~0.91 to full).

---

## Phase 6: Add Models

### 6a. Same-scale additional families
- [x] Add Qwen 2.5 7B (`Qwen/Qwen2.5-7B`) — new architecture family
- [x] Add Mistral 7B v0.3 (`mistralai/Mistral-7B-v0.3`) — new architecture family
- [x] Add model configs to `configs/models.yaml`
- [x] Extract vectors (100 pairs) for Qwen 2.5 7B + Phase 3 complete
- [x] Extract vectors (100 pairs) for Mistral 7B v0.3 + Phase 3 complete
- [x] Run Phase 4 (behavioral validation) for each new model
  - **FINDING:** Qwen has fully inverted polarity (all 4 tracking states flipped).
    Mistral has certain flipped. See polarity analysis below.

### 6b. Size scaling
- [x] Add Llama 3.1 70B (`meta-llama/Llama-3.1-70B`) — config added, quantized AWQ/GPTQ 4-bit
- [ ] Verify 70B fits on 2x RTX 6000 Ada (48GB each) with quantization
- [ ] Extract vectors and run full pipeline on 70B
- [ ] Compare epistemic tracking strength (correlation magnitudes) vs model size

### 6c. Base vs. instruct comparison
- [x] Run full pipeline on Llama 3.1 8B Instruct (`meta-llama/Llama-3.1-8B-Instruct`)
- [x] Compare vector geometry: are instruct epistemic vectors sharper or distorted?
- [x] Compare behavioral validation: does RLHF improve or degrade epistemic tracking?
- [x] Compare calibration: internal vs expressed ECE for base vs instruct
  - **FINDING (2026-04-07):** RLHF has mixed effects on epistemic tracking:
    - Accuracy nearly identical (base 0.643 vs instruct 0.647)
    - Certain: unchanged (r=+0.154 → +0.155)
    - Uncertain: improved (r=-0.491 → -0.559, stronger tracking)
    - Guessing: severely degraded (r=-0.440 → -0.040, nearly abolished)
    - Confabulating: degraded (r=-0.544 → -0.407)
    - Internal calibration: much worse (ECE 0.21 → 0.56)
    - Expressed calibration: slightly better (ECE 0.10 → 0.08)
    RLHF appears to disrupt the guessing representation (possibly trained out via
    preference optimization) while preserving/strengthening uncertain tracking.

### 6d. Generational comparison
- [ ] Add Gemma 3 12B (if available on HF) or Gemma 3 4B
- [ ] Compare Gemma 2 vs Gemma 3 epistemic representations

**Model summary table:**

| Model | Params | Family | Role | Status |
|-------|--------|--------|------|--------|
| Gemma 2 9B | 9B | Google | Pilot | Done |
| Llama 3.1 8B | 8B | Meta | Pilot | Done |
| OLMo 3 7B | 7B | AI2 | Pilot | Done |
| Qwen 2.5 7B | 7B | Alibaba | Scale-up: family | Done (polarity inverted) |
| Mistral 7B v0.3 | 7B | Mistral | Scale-up: family | Done (certain flipped) |
| Llama 3.1 70B | 70B | Meta | Scale-up: size | TODO |
| Llama 3.1 8B Instruct | 8B | Meta | Scale-up: base vs instruct | Done |
| Gemma 3 12B | 12B | Google | Scale-up: generational | TODO |

---

## Phase 7: Resolve OLMo Anomalies

OLMo 3 shows flipped signs for uncertain (r=+0.19) and guessing (r=+0.18), and null correlation for certain (r=0.004). Must explain before submission.

### 7a. Polarity check
- [ ] Re-extract OLMo vectors with swapped contrastive pairs (neutral - present)
- [ ] Check if sign flip resolves the anomaly
- [ ] If yes: investigate extraction pipeline for polarity assumptions

### 7b. Layer selection analysis
- [x] Run full layer discriminability (Cohen's d) for OLMo across all 32 layers
- [x] Compare optimal layer per state across all models
- [x] Check if OLMo encodes epistemic states at different depths than Gemma/Llama
  - **FINDING:** All 3 models peak at the final layer. Gemma 2 has 5-10x higher discriminability.
- [ ] Re-run Phase 4 using OLMo's optimal layers instead of current selection

### 7c. Representation structure
- [x] Cluster OLMo's 15 state vectors — do uncertain/guessing cluster with "careful reasoning"?
- [x] Compare cluster structure across all models
- [x] If OLMo genuinely differs: document as architectural finding
  - **KEY FINDING:** OLMo clusters confabulating with "confident" states (certain, asserting, recalling).
    Guessing/uncertain cluster with "reasoning" states (analogizing, deriving, estimating).
    This explains the anomalous Phase 4 correlations: OLMo's uncertain/guessing capture
    "careful reasoning" (→ positive correctness correlation) rather than "not-knowing."

---

## Phase 8: Steering Experiments (Causal Evidence)

This is the single most important addition for Nature MI.

### 8a. Confabulating vector steering (headline experiment)
- [x] Implement steering pipeline (extend `src/vectors/steering.py`)
- [x] **BUG FIXED (2026-04-05):** Steering QA evaluation compared letters to full-text answers → all zeros.
      Fix: convert `q.correct_answer` to letter format in `load_science_questions()`.
- [x] **BUG FIXED (2026-04-06):** `EpistemicVector.direction` double-normalized: divided already-unit
      vector by stored original norm. Gemma 2 got 27x weaker steering than Llama. Fix: normalize by
      actual L2 norm of vector instead. Alpha range recalibrated to [-0.5..+0.5].
- [x] Steer with confabulating vector at alpha = [-0.5, -0.2, -0.1, -0.05, -0.02, 0, 0.02, 0.05, 0.1, 0.2, 0.5]
- [x] Plot dose-response curve (alpha vs correctness)
- [x] Run on 3 pilot models (Gemma 2, Llama 3.1, OLMo 3)
- [x] Include 10 random-direction controls (same norm) per model
  - **FINDING:** All 3 models show strong dose-response. Amplifying confabulation at +0.5 drops
    accuracy to 9-17%, well below random controls (~18-20%). Non-monotonic sweet spot: small positive
    alphas improve Llama/Gemma (+4pp), while small negative alphas improve OLMo (+2.6pp, confirming
    polarity inversion). Confabulating and certain vectors produce similar curves, reinforcing
    confidence-axis finding from Phase 9a.
- [ ] Measure per alpha: output perplexity, refusal rate
- [ ] Implement LLM judge for confabulation detection (cf. Ardoin et al.)

### 8b. Certain vector steering
- [x] Steer with certain vector at same alpha range on 3 pilot models
- [x] Key question: does +certain make model more accurate, or just more confidently wrong?
  - **FINDING:** +certain at small alpha (+0.02 to +0.05) gives marginal accuracy improvement for
    Llama (+4pp) and Gemma (+0.5pp). Suppressing certainty is highly destructive (Llama drops to
    9-13% at alpha -0.1 to -0.5). The certain vector behaves very similarly to confabulating,
    consistent with both lying on the same confidence axis.
- [ ] Measure: hedging frequency, calibration shift

### 8c. Cross-state specificity
- [x] Steer with guessing vector — does it increase guessing specifically, or bleed into confabulating?
- [x] Steer with uncertain vector — does it induce hedging language?
- [x] Compute specificity matrix: for each steering vector, measure activation change on all 15 states
- [x] Show that steering is state-specific (diagonal-dominant), not generic disruption
  - **FINDING (2026-04-07):** Steering IS state-specific, not generic disruption. 15×15 specificity
    matrix shows diagonal dominance across all 3 pilot models:
    - Gemma 2: dominance ratio 1.83×, 14/15 rows dominant
    - Llama 3.1: dominance ratio 2.63×, 14/15 rows dominant
    - OLMo 3: dominance ratio 1.32×, 8/15 rows dominant
    Most specific states: estimating (8.7×, Gemma), deriving (4.8×, Llama), asserting (3.0×, OLMo).
    Least specific: analogizing and guessing — consistent with these being generic low-confidence states
    that overlap the confidence axis. All steering states reduce accuracy at α=0.1 (baseline 77% →
    44-56%), but the projection specificity matrix shows this is NOT uniform disruption.

### 8d. World-knowledge steering (novel)
- [x] Steer with contested vector — does the model start hedging on established facts?
- [x] Steer with established_consensus vector — does the model stop hedging on contested topics?
- [x] This directly tests the "I don't know" vs "nobody knows" distinction causally
  - **FINDING (2026-04-07):** World-knowledge and self-knowledge vectors produce DIFFERENT
    behavioral signatures, supporting the self-vs-world distinction:
    - World vectors (contested, unknown) increase entropy more than self vectors on Llama
      (Δentropy +0.28 vs +0.21), suggesting they induce hedging/uncertainty in output
    - Self vectors (confabulating) increase entropy more on Gemma (+0.63 vs +0.03 for world)
    - Contested vector consistently increases entropy across all 3 models
    - Certain vector DECREASES entropy on Llama (-0.29) while all world vectors increase it
    - Pattern varies by model but world vs self vectors have distinguishable effects

---

## Phase 9: Key Novel Analyses

### 9a. "I don't know" vs "nobody knows" separability
The central novel claim. Phase 3 pilot showed uncertain vs contested cosine sim = 0.54 (marginal).

- [x] Re-test with 100-pair vectors (should be more stable)
- [x] Compute full pairwise cosine similarity matrix (15x15 states)
- [x] Permutation test for separability (10,000 permutations)
- [x] Visualize with PCA of 15 state vectors per model
- [x] Run across all 5 models

**KEY FINDINGS (2026-04-05):**

1. **4-category taxonomy FAILS:** 0/5 models reach p<0.05 (signed or unsigned cosine).
   Self-knowledge category is incoherent (mean sim = 0.06) because "certain" opposes
   "uncertain/guessing/confabulating". The taxonomy conflates polarity with category.

2. **Dominant structure is a confidence axis:** Data-driven clustering (k=2) finds
   {certain, asserting, established_consensus, recalling} vs everything else.
   Confidence axis gap = 0.62-0.90 across all models. Silhouette 0.48-0.63 (good).
   This groups states from DIFFERENT a priori categories together.

3. **Self-vs-world uncertainty is SUGGESTIVE but underpowered:** Testing only the
   uncertainty states (uncertain/guessing/confabulating vs contested/unknown/revised),
   all 5 models show p≈0.10. The test has only C(6,3)=20 possible partitions,
   so p<0.05 is nearly impossible to achieve. The observed partition consistently
   ranks in the top 10%.

4. **OLMo is genuinely different:** k=6 optimal (fragmented), confirms architectural
   anomaly from Phase 7. All other models converge on similar structure.

- [x] **REVISED CLAIM (2026-04-08):** Three complementary tests now properly power the analysis:
  1. **Cross-model meta-analysis (Fisher's method): p=0.011.** All 5 models show the same
     direction of effect. Significant at p<0.05.
  2. **Pair-level bootstrap: p<0.0001 across all 5 models.** 95% CIs on the within-vs-between
     similarity gap are well above zero (gap 0.05-0.17 depending on model).
  3. **Leave-one-state-out classification: 4/6 correct in 4/5 models.** Reveals nuanced structure:
     guessing, contested, unknown_to_science always correctly classified.
     Uncertain and confabulating consistently misclassified as "world" — they are geometrically
     closer to world-uncertainty states than to guessing. This suggests the model's self-uncertainty
     is partly derived from its detection of world-level epistemic status.
  **Revised framing:** "A confidence axis with significant but asymmetric self-vs-world
  sub-structure. Self-uncertainty (uncertain, confabulating) is partially entangled with
  world-uncertainty detection, while guessing is geometrically distinct."

### 9b. Cross-domain transfer
- [x] Split 10 science domains into train (5) and test (5)
- [x] Extract vectors using train-domain vignettes only
- [x] Evaluate on test-domain QA questions
- [x] Repeat with 5 different train/test splits
- [x] Report mean transfer accuracy and variance
- [x] This addresses Ardoin et al.'s main weakness (category-specific features)
  - **FINDING (2026-04-07):** Epistemic vectors transfer strongly across domains.
    Vectors trained on 5/10 domains retain 80-112% of tracking correlation on full QA benchmark:
    - Gemma 2: certain 100%, uncertain 85%, guessing 112%, confabulating 99%
    - Llama 3.1: certain 100%, uncertain 101%, guessing 99%, confabulating 80%
    - OLMo 3: certain 99%, uncertain 99%, guessing 96%, confabulating 102%
    Cosine similarity (subset vs full vectors): 0.97-1.00 across all models.
    Signs consistent across splits for all models except Gemma uncertain (1/5 flipped).
    This strongly argues against domain-specific features — vectors capture genuine
    epistemic state information.

### 9c. Layer emergence curves
- [x] For each model, plot Cohen's d per state across all layers
- [x] Identify emergence order: do self-knowledge states emerge before/after world-knowledge?
- [x] Compare emergence patterns across models
- [x] Test hypothesis: confabulating emerges at same depth across architectures?
  - **FINDING (2026-04-07):** Two distinct emergence regimes across all 5 models:
    1. **Surface states** (certain, asserting, established_consensus, recalling) peak at layer 0
       with very high Cohen's d (98-177 for Gemma). These capture text-level lexical cues.
    2. **Deep states** (confabulating, uncertain, guessing, contested) emerge in mid-layers
       (22-45% depth) with moderate d (5-11). These require genuine model computation.
    Confabulating consistently emerges at ~25-40% depth across architectures.
    Cross-model comparison shows the same two-regime pattern in all 5 models.

### 9d. Logprob + vector ensemble
- [x] For each model, train logistic regression: P(correct) ~ logprob_conf + confab_projection
- [x] Compare AUC/accuracy vs logprob-only and vector-only baselines
- [x] If ensemble wins: epistemic vectors carry complementary information to logprobs
- [x] Cross-validate (5-fold) to avoid overfitting
  - **FINDING (2026-04-07):** Ensemble improves over logprob-only for Llama (+0.027 AUC,
    0.868→0.895) and OLMo (+0.014 AUC, 0.880→0.894). Gemma shows no improvement
    (0.920→0.910) — Gemma's logprobs are already very well-calibrated. The uncertain
    projection is the strongest vector feature (weight -1.14 for Llama), suggesting
    uncertainty tracking provides genuinely complementary signal to surface confidence.

---

## Phase 10: Additional Analyses (Should-have)

### 10a. Token-level temporal dynamics
- [ ] For a subset of QA questions, extract activations at every generated token
- [ ] Plot confabulating vector projection across token positions
- [ ] When does the model "decide" it's confabulating — early or late in generation?
- [ ] Compare to Ardoin et al.'s finding that confabulation is "preservative"

### 10b. Robustness checks
- [x] Sensitivity to vignette phrasing: regenerate vignettes with different templates, re-extract vectors
  - **FINDING (2026-04-07):** Used Claude API to generate 100 independent contrastive pairs per
    state with different phrasing/topics. Compared cosine similarity to template-based vectors.
    "Deep" epistemic states are highly robust (mean cosine 0.96 Gemma, 0.88 Llama):
    confabulating 0.90, contested 0.93, hedging 0.95, deriving 0.95, speculating 0.93.
    "Surface" states (certain, recalling, established_consensus) are template-sensitive (<0.65),
    confirming they capture lexical cues at layer 0 rather than deep epistemic representations.
    This validates the core claims while explaining the limitations.
- [ ] Compare vectors from different random seeds
- [ ] Test on non-science QA (TruthfulQA, GPQA) for generalization beyond science

---

## Phase 11: Paper Writing

### Figures needed
- [ ] Fig 1: Taxonomy diagram (15 states, 4 categories)
- [ ] Fig 2: Vector geometry — cosine similarity heatmap + UMAP, all models
- [ ] Fig 3: Layer emergence curves, all models
- [ ] Fig 4: Behavioral validation — correlation bar plots, all models
- [ ] Fig 5: Steering dose-response curves (confabulating, certain)
- [ ] Fig 6: Cross-state steering specificity matrix
- [ ] Fig 7: "I don't know" vs "nobody knows" separability
- [ ] Fig 8: Calibration comparison (internal vs expressed vs ensemble)
- [ ] Supplementary: cross-domain transfer, base vs instruct, all pairwise similarities

### Manuscript sections
- [ ] Abstract
- [ ] Introduction (epistemic states as the missing piece after emotion vectors)
- [ ] Related work (position vs Ardoin et al., RepE, ITI, Geometry of Truth)
- [ ] Methods (taxonomy, contrastive extraction, evaluation)
- [ ] Results
- [ ] Discussion (OLMo anomaly, calibration interpretation, limitations)
- [ ] Conclusion

### Supplementary materials
- [ ] Full 15x15 cosine similarity matrices per model
- [ ] All layer discriminability curves
- [ ] Per-domain breakdown of tracking correlations
- [ ] Vignette examples for all 15 states
- [ ] Statistical details (bootstrap CIs, permutation tests, multiple comparison corrections)

---

## Execution Order

```
Phase 5  (vignettes)     ━━━━━━━━━━━━━━━━━━
Phase 6a (new families)        ━━━━━━━━━━━━━━━━━━━━━━
Phase 7  (OLMo)                ━━━━━━━━━━
Phase 6b (70B)                       ━━━━━━━━━━━━━━
Phase 6c (instruct)                  ━━━━━━━━━━━━━━
Phase 6d (Gemma 3)                   ━━━━━━━━━━━━━━
Phase 8  (steering)                        ━━━━━━━━━━━━━━━━━━
Phase 9  (novel analyses)                        ━━━━━━━━━━━━━━━━━━
Phase 10 (robustness)                                  ━━━━━━━━━━━━
Phase 11 (paper)                                             ━━━━━━━━━━━━━━
```

Start with Phase 5 (vignette scaling) since all downstream analyses benefit from more stable vectors. Phases 6a and 7 can run in parallel. Steering (Phase 8) should start once at least 2 new models are ready. Paper writing can begin once steering results are in.
