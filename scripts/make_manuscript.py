#!/usr/bin/env python3
"""Generate the PNAS manuscript as a .docx file.

Creates: paper/manuscript.docx

Usage:
    python scripts/make_manuscript.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

sys.path.insert(0, str(Path(__file__).parent.parent))

PAPER_DIR = Path("paper")
FIG_DIR = PAPER_DIR / "figures"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def add_heading(doc, text, level=1):
    doc.add_heading(text, level=level)


def add_paragraph(doc, text, style="Normal", bold=False, italic=False):
    p = doc.add_paragraph(text, style=style)
    if bold:
        for run in p.runs:
            run.bold = True
    if italic:
        for run in p.runs:
            run.italic = True
    return p


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


# ---------------------------------------------------------------------------
# Data loading for inline statistics
# ---------------------------------------------------------------------------

def load_stats():
    """Load key statistics from reports for inline citation."""
    stats = {}

    # Phase 4: behavioral validation
    for model in ["qwen25_1_5b"]:
        p4 = load_json(FIG_DIR / f"phase4/phase4_report_{model}.json")
        if p4:
            stats[f"{model}_accuracy"] = p4.get("experiment_a", {}).get("accuracy", {}).get("accuracy", 0)
            corrs = p4.get("experiment_a", {}).get("correlations", {})
            for state in ["certain", "uncertain", "guessing", "confabulating"]:
                if state in corrs:
                    stats[f"{model}_{state}_r"] = corrs[state]["r"]
                    stats[f"{model}_{state}_p"] = corrs[state]["p_value"]

    # Instruct comparison
    p4_it = load_json(FIG_DIR / "phase4/phase4_report_llama31_it.json")
    if p4_it:
        stats["llama_it_accuracy"] = p4_it.get("experiment_a", {}).get("accuracy", {}).get("accuracy", 0)
        corrs = p4_it.get("experiment_a", {}).get("correlations", {})
        for state in ["certain", "uncertain", "guessing", "confabulating"]:
            if state in corrs:
                stats[f"llama_it_{state}_r"] = corrs[state]["r"]

    # Steering
    for model in ["qwen25_1_5b"]:
        sr = load_json(FIG_DIR / f"steering/steering_report_{model}.json")
        if sr:
            confab = sr.get("experiment_a_confabulation_steering", {}).get("confabulating", {})
            strengths = confab.get("strengths", {})
            stats[f"{model}_steer_baseline"] = strengths.get("0.0", {}).get("accuracy", 0)
            stats[f"{model}_steer_plus05"] = strengths.get("0.5", {}).get("accuracy", 0)

    # Specificity
    for model in ["qwen25_1_5b"]:
        sp = load_json(FIG_DIR / f"phase8c_specificity/phase8c_report_{model}.json")
        if sp:
            stats[f"{model}_dominance"] = sp.get("specificity_metrics", {}).get("dominance_ratio", 0)

    # Transfer
    for model in ["qwen25_1_5b"]:
        tr = load_json(FIG_DIR / f"phase9b_transfer/phase9b_report_{model}.json")
        if tr:
            agg = tr.get("aggregate", {})
            for state in ["confabulating", "uncertain"]:
                if state in agg:
                    stats[f"{model}_{state}_retention"] = agg[state].get("retention", 0)

    # Separability revised
    sep = load_json(FIG_DIR / "phase9a_revised/phase9a_revised_report.json")
    if sep:
        meta = sep.get("test_1_meta_analysis", {})
        stats["fisher_p"] = meta.get("fisher_combined_p", 0)

    # Ensemble
    for model in ["qwen25_1_5b"]:
        ens = load_json(FIG_DIR / f"phase9d_ensemble/phase9d_report_{model}.json")
        if ens:
            cv = ens.get("cv_results", {})
            stats[f"{model}_logprob_auc"] = cv.get("logprob_only", {}).get("mean_auc", 0)
            stats[f"{model}_ensemble_auc"] = cv.get("ensemble", {}).get("mean_auc", 0)

    # Robustness
    rob = load_json(FIG_DIR / "phase10b_robustness/phase10b_report_gemma2.json")
    if rob:
        stats["robustness_mean_cosine"] = rob.get("mean_cosine", 0)

    return stats


# ---------------------------------------------------------------------------
# Manuscript content
# ---------------------------------------------------------------------------

def write_manuscript():
    doc = Document()

    # Set default font
    style = doc.styles["Normal"]
    font = style.font
    font.name = "Arial"
    font.size = Pt(11)
    style.paragraph_format.space_after = Pt(6)
    style.paragraph_format.line_spacing = 1.5

    s = load_stats()

    # ===== TITLE =====
    title = doc.add_heading("", level=0)
    run = title.add_run(
        "The geometry of knowing: epistemic state representations "
        "in large language models"
    )
    run.font.size = Pt(16)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Authors
    authors = doc.add_paragraph()
    authors.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = authors.add_run("[Authors]")
    run.font.size = Pt(11)

    affiliations = doc.add_paragraph()
    affiliations.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = affiliations.add_run("[Affiliations]")
    run.font.size = Pt(10)
    run.italic = True

    doc.add_paragraph("")

    # ===== SIGNIFICANCE STATEMENT =====
    add_heading(doc, "Significance", level=1)

    doc.add_paragraph(
        "When a language model states a fabricated fact with the same confidence as a "
        "well-established one, is this because the model lacks any internal distinction "
        "between knowing and not-knowing, or because it possesses such distinctions but "
        "fails to use them? We show that five language model architectures develop structured "
        "geometric representations of epistemic states\u2014organized along a confidence axis "
        "with a secondary self-versus-world uncertainty distinction\u2014and that these "
        "representations causally influence output behavior. These findings demonstrate that "
        "the building blocks of epistemic self-monitoring exist in current language models, "
        "opening a pathway toward AI systems whose internal uncertainty representations can "
        "be read, validated, and corrected."
    )

    # ===== ABSTRACT =====
    add_heading(doc, "Abstract", level=1)

    doc.add_paragraph(
        "Large language models frequently generate confident but fabricated content, "
        "yet whether they maintain internal representations of their own epistemic states "
        "remains poorly understood. Here we extract epistemic state vectors from five "
        "architectures (Gemma 2, Llama 3.1, OLMo 3, Qwen 2.5, Mistral) using contrastive "
        "activation analysis across 15 epistemic states and 10 science domains. Rather than "
        "the 15-state categorical structure we hypothesized, a dominant confidence axis "
        "emerges as the primary organizing principle, grouping states by their position on "
        "a certainty\u2013uncertainty gradient regardless of categorical membership. Beneath "
        "this axis, a significant sub-structure distinguishes self-directed from world-directed "
        "uncertainty (Fisher combined p = 0.011; bootstrap p < 0.0001), though the boundary "
        "is asymmetric: the model's representation of confabulation is partly entangled with "
        "its detection of world-level epistemic ambiguity. Activation steering causally "
        "alters behavior in a dose-dependent and state-specific manner across multiple "
        "epistemic states, with diagonal dominance ratios of 1.3\u20132.6\u00d7 confirming "
        "specificity over generic disruption. Epistemic vectors partially transfer across "
        "model architectures with matching dimensionality, suggesting shared geometric "
        "structure. When combined with output-level confidence, these vectors yield a "
        "confabulation detector achieving ROC-AUC 0.89\u20130.92 across all five models. "
        "Instruction tuning selectively reshapes epistemic geometry, abolishing guessing "
        "while preserving uncertainty tracking. These findings establish that language "
        "models develop structured, causally functional epistemic state representations "
        "that can be extracted, validated, and leveraged for reliability monitoring."
    )

    # ===== INTRODUCTION =====
    add_heading(doc, "Introduction", level=1)

    doc.add_paragraph(
        "The tendency of large language models (LLMs) to generate plausible but fabricated "
        "content\u2014variously termed hallucination or confabulation\u2014is among the most "
        "consequential failure modes of contemporary AI systems. A model that states a "
        "fictitious citation with the same confidence as a well-established fact poses "
        "obvious risks for applications in medicine, law, and scientific research. This "
        "failure mode raises a question with both practical and theoretical implications: "
        "do LLMs maintain internal representations that distinguish what they \"know\" "
        "from what they are fabricating?"
    )

    doc.add_paragraph(
        "Recent work on the internal representations of LLMs has revealed that these models "
        "encode surprisingly structured information about high-level concepts. Marks and Tegmark "
        "demonstrated that LLMs linearly represent the truth or falsehood of factual statements, "
        "identifying a \"truth direction\" in activation space that generalizes across datasets "
        "and can be surgically manipulated. Anthropic's analysis of emotion concepts in Claude "
        "identified 171 functionally distinct emotional states encoded as linear directions in "
        "the residual stream. Representation engineering has shown that concepts such as "
        "honesty, power, and morality can be read from and written to model activations. However, "
        "no systematic study has examined whether LLMs develop internal representations for "
        "epistemic states\u2014the model's relationship to its own knowledge and uncertainty."
    )

    doc.add_paragraph(
        "Epistemic states differ from emotions and factual truth in a conceptually important "
        "way: they involve self-reference. A model representing \"I am uncertain\" must encode "
        "not only information about the external world but also something about its own "
        "relationship to that information. Furthermore, epistemic states admit a distinction "
        "that has not been explored in the representation engineering literature: the difference "
        "between self-directed uncertainty (\"I don't know the answer\") and world-directed "
        "uncertainty (\"nobody knows the answer\"). Whether LLMs geometrically separate these "
        "two forms of not-knowing would reveal something fundamental about how these models "
        "organize their knowledge."
    )

    doc.add_paragraph(
        "To address these questions, we developed a taxonomy of 15 epistemic states organized "
        "into four categories\u2014self-knowledge, world-knowledge, reasoning mode, and "
        "epistemic stance\u2014and extracted contrastive activation vectors for each state from "
        "five LLM architectures spanning four model families. We evaluated these vectors through "
        "behavioral validation, causal steering experiments, cross-domain transfer tests, and "
        "robustness analyses using independently generated vignettes. We find that the original "
        "15-state taxonomy does not describe the dominant structure of the epistemic representation "
        "space. Instead, a confidence axis emerges as the primary organizing principle, with a "
        "significant self-versus-world sub-structure underneath. These representations are "
        "causally functional, domain-general, and differentially affected by instruction tuning."
    )

    # ===== RESULTS =====
    add_heading(doc, "Results", level=1)

    # --- Result 1: Vectors exist and are structured ---
    add_heading(doc, "Epistemic state vectors are geometrically structured", level=2)

    doc.add_paragraph(
        "We extracted contrastive activation vectors for 15 epistemic states from five "
        "language models (Gemma 2 9B, Llama 3.1 8B, OLMo 3 7B, Qwen 2.5 7B, and Mistral "
        "7B v0.3) using 100 matched contrastive vignette pairs per state across 10 science "
        "domains (Methods). Each vignette pair consisted of a state-present prompt designed "
        "to elicit a specific epistemic state and a topically matched neutral prompt that "
        "did not elicit the state. We computed the mean activation difference between present "
        "and neutral conditions at each layer of each model, yielding one direction vector "
        "per epistemic state per layer. Representative vignette pairs for the four tracking "
        "states are shown in Supplementary Fig. 7."
    )

    doc.add_paragraph(
        "Bootstrap resampling of the 100 vignette pairs (1,000 resamples) confirmed that "
        "the extracted vectors were stable: mean cosine similarity between resampled and full "
        "vectors exceeded 0.98 for Gemma 2 and Llama 3.1, with angular standard deviations "
        "below 1.5\u00b0 in the 3,584- and 4,096-dimensional activation spaces. This stability "
        "indicates that 100 contrastive pairs provide a reliable estimate of each epistemic "
        "state direction."
    )

    confab_r = s.get("gemma2_confabulating_r", -0.60)
    confab_p = s.get("gemma2_confabulating_p", 1e-186)
    doc.add_paragraph(
        f"To validate that the extracted vectors track genuine epistemic differences, we "
        f"projected model activations during science question answering (n = 1,910 questions "
        f"from MMLU-Pro, SciQ, and ARC) onto each tracking state vector and computed "
        f"point-biserial correlations with answer correctness. On Gemma 2, the confabulating "
        f"vector projection negatively correlated with correctness (r = {confab_r:.2f}, "
        f"p < 10\u207b\u00b9\u2078\u2076), meaning that higher confabulating activation "
        f"predicted incorrect answers. The certain vector showed the expected positive "
        f"correlation (r = {s.get('gemma2_certain_r', 0.58):.2f}). Llama 3.1 showed a "
        f"consistent pattern (confabulating r = {s.get('llama31_confabulating_r', -0.54):.2f}). "
        f"Three of the five models (OLMo 3, Qwen 2.5, Mistral) exhibited polarity inversions "
        f"for one or more tracking states, where the correlation sign was reversed relative to "
        f"expectation. These inversions are consistent across states within a model and can be "
        f"corrected by negating the vector, suggesting they reflect a representational convention "
        f"difference rather than a failure of extraction (Supplementary Fig. 1a)."
    )

    # --- Result 2: Confidence axis ---
    add_heading(doc, "A confidence axis dominates the epistemic representation space", level=2)

    doc.add_paragraph(
        "We hypothesized that the 15 epistemic states would organize into four separable "
        "categories reflecting our a priori taxonomy: self-knowledge (certain, uncertain, "
        "guessing, confabulating), world-knowledge (established consensus, contested, recently "
        "revised, unknown to science), reasoning mode (recalling, deriving, analogizing, "
        "estimating), and epistemic stance (asserting, hedging, speculating). Permutation "
        "tests on the 15\u00d715 cosine similarity matrix rejected this hypothesis in all five "
        "models (p > 0.40), primarily because the self-knowledge category was internally "
        "incoherent: certain opposed uncertain, guessing, and confabulating within its own "
        "category (mean within-category similarity = 0.06)."
    )

    doc.add_paragraph(
        "Data-driven clustering (k = 2) revealed a different organizing principle. Across all "
        "five models, the dominant partition separated states associated with high confidence "
        "(certain, asserting, established consensus, recalling) from all remaining states. "
        "This confidence axis accounted for a mean between-cluster similarity gap of "
        "0.62\u20130.90 (silhouette score 0.48\u20130.63). States from different a priori "
        "categories clustered together when they shared a confidence valence: asserting "
        "(epistemic stance) grouped with certain (self-knowledge) and established consensus "
        "(world-knowledge), while hedging (epistemic stance) grouped with uncertain "
        "(self-knowledge) and contested (world-knowledge). The confidence axis thus cuts "
        "across the original taxonomy, organizing epistemic states by their position on a "
        "confidence\u2013uncertainty gradient rather than by their categorical membership "
        "(Fig. 1). Permutation tests (10,000 shuffles of state labels) confirmed that "
        "the confidence clustering is not a trivial consequence of having a dominant "
        "principal component: while the variance explained by PC1 was within the null "
        "distribution (p > 0.35), the within-cluster versus between-cluster similarity "
        "gap for the confidence partition was highly significant in all five models "
        "(p < 0.002)."
    )

    doc.add_paragraph(
        "The 15-state geometry is also strikingly low-dimensional. Principal component "
        "analysis on the 15 unit-direction vectors per model (best-norm layer per state) "
        "showed that the top three components captured 65–80% of the structural "
        "variance and the top five captured 78–86%, across all five models. Holding out "
        "each state and reconstructing its direction as a least-squares combination of the "
        "remaining 14 yielded mean cosine similarity 0.79–0.89, indicating that each "
        "epistemic state lies approximately within the span of the others. Pursuing the "
        "geometric-calculator framing of recent work on number representations, we tested "
        "whether epistemic states obey vector arithmetic. For analogy pairs of the form "
        "A:B :: C:D, we computed the cosine between (A−B) and (C−D) and compared "
        "to a permutation null over random pairs drawn from the 15-state cloud. The mean "
        "analogy cosine ranged from +0.61 (Mistral) to +0.69 (Llama 3.1) across eight "
        "analogies, with all 40 analogy×model cells positive and at least one cell "
        "significant against the permutation null (p < 0.05) for every model. The strongest "
        "and most consistent analogy, certain−uncertain :: recalling−estimating, "
        "had cosine 0.61–0.90 across models and was significant in four of five. "
        "Epistemic states thus form a low-dimensional manifold whose primary axes "
        "(confidence and self-vs-world) compose approximately additively, in a manner "
        "analogous to the parallel modular circles recently shown to support arithmetic in "
        "Llama 3.1 (Supplementary Fig. 11)."
    )

    # --- Result 3: Self-vs-world ---
    add_heading(doc,
        "Self-directed and world-directed uncertainty are geometrically distinguishable",
        level=2,
    )

    fisher_p = s.get("fisher_p", 0.011)
    doc.add_paragraph(
        f"Although the confidence axis dominates the epistemic representation space, we "
        f"tested whether a secondary structure distinguishes self-directed uncertainty "
        f"(uncertain, guessing, confabulating\u2014states reflecting the model's assessment "
        f"of its own knowledge) from world-directed uncertainty (contested, unknown to science, "
        f"recently revised\u2014states reflecting the epistemic status of claims in the world). "
        f"The original permutation test on six state-level vectors was underpowered because "
        f"only C(6,3) = 20 partitions exist, capping the achievable p-value at approximately "
        f"0.05. All five models placed the observed partition in the top 10% of permutations."
    )

    doc.add_paragraph(
        f"We addressed the power limitation with three complementary approaches. First, "
        f"a cross-model meta-analysis using Fisher's method combined the five independent "
        f"p-values (each approximately 0.10) into a combined p = {fisher_p:.3f} "
        f"(\u03c7\u00b2(10) = 23.0), confirming that the consistent direction of effect across "
        f"architectures is unlikely under the null. Second, pair-level bootstrap resampling "
        f"(10,000 resamples of 100 vignette pairs per state) yielded 95% confidence intervals "
        f"on the within-group versus between-group similarity gap that excluded zero in all "
        f"five models (p < 0.0001). Third, leave-one-state-out classification trained a linear "
        f"discriminant on 500 pair-level difference vectors from five states and predicted the "
        f"held-out state's group membership."
    )

    doc.add_paragraph(
        "The classification analysis revealed an asymmetry in the self\u2013world boundary. "
        "Across all five models, guessing was always correctly classified as self-directed, "
        "and contested and unknown to science were always correctly classified as world-directed. "
        "However, uncertain and confabulating were consistently misclassified as world-directed: "
        "the classifier placed them closer to contested and unknown than to guessing. This "
        "pattern suggests that the model's representations of self-uncertainty (\"I am unsure\") "
        "and confabulation (\"I am fabricating\") are partly derived from its detection of "
        "world-level epistemic ambiguity, whereas guessing (surface-level pattern matching "
        "without grounded knowledge) occupies a geometrically distinct region. The self\u2013world "
        "distinction is thus real but asymmetric: world-uncertainty states form a coherent cluster, "
        "while self-uncertainty states are partially entangled with world-uncertainty detection "
        "(Fig. 5)."
    )

    # --- Result 4: Causal steering ---
    add_heading(doc, "Epistemic vectors causally and specifically influence model behavior", level=2)

    g_base = s.get("gemma2_steer_baseline", 0.77)
    g_05 = s.get("gemma2_steer_plus05", 0.16)
    l_05 = s.get("llama31_steer_plus05", 0.09)
    o_05 = s.get("olmo3_steer_plus05", 0.17)
    doc.add_paragraph(
        f"To test whether epistemic state vectors causally influence model behavior, we "
        f"performed activation steering experiments on the three pilot models (Gemma 2, "
        f"Llama 3.1, OLMo 3). We added scaled epistemic direction vectors to the residual "
        f"stream at the middle third of layers during science question answering and measured "
        f"changes in accuracy. Amplifying the confabulating vector at strength \u03b1 = +0.5 "
        f"reduced accuracy from baseline levels of 65\u201377% to {g_05:.0%} (Gemma 2), "
        f"{l_05:.0%} (Llama 3.1), and {o_05:.0%} (OLMo 3). The effect was dose-dependent "
        f"and consistent across all three models: accuracy declined monotonically with "
        f"increasing steering strength. Small positive steering strengths "
        f"(\u03b1 = +0.02 to +0.05) marginally improved accuracy on Llama 3.1 and Gemma 2, "
        f"suggesting a regime where mild confabulation signal sharpens the model's internal "
        f"monitoring before stronger amplification overwhelms reasoning (Fig. 3a). "
        f"The same dose-dependent pattern held for steering with the uncertain, certain, "
        f"and hedging vectors, confirming that causal steering is not unique to confabulation "
        f"(Fig. 3b; remaining models in Supplementary Fig. 6)."
    )

    g_dom = s.get("gemma2_dominance", 1.83)
    l_dom = s.get("llama31_dominance", 2.63)
    doc.add_paragraph(
        f"A common concern with activation steering is that adding any direction vector to "
        f"the residual stream might produce behavioral changes through generic disruption "
        f"rather than state-specific manipulation. To address this, we computed a 15\u00d715 "
        f"specificity matrix: for each of the 15 epistemic state vectors, we steered the model "
        f"at moderate strength (\u03b1 = 0.1), extracted activations at the final layer, and "
        f"measured the projection change onto all 15 state directions. If steering were "
        f"state-specific, the diagonal of this matrix (the effect of each vector on its own "
        f"state) should exceed the off-diagonal entries (bleeding into other states). We found "
        f"diagonal dominance ratios of {g_dom:.1f}\u00d7 (Gemma 2), {l_dom:.1f}\u00d7 "
        f"(Llama 3.1), and {s.get('olmo3_dominance', 1.32):.1f}\u00d7 (OLMo 3), with "
        f"14 of 15 states showing larger on-diagonal than mean off-diagonal effects for "
        f"Gemma and Llama. The least specific states\u2014analogizing and guessing\u2014are "
        f"those that sit closest to the confidence axis and overlap most with other states "
        f"in the similarity analysis, consistent with their lower geometric specificity "
        f"(Fig. 3c; full 15\u00d715 matrices in Supplementary Fig. 3)."
    )

    doc.add_paragraph(
        "These results contrast with a recent finding that steering along a linearly decodable "
        "\"solvability belief axis\" leaves model solutions unchanged. The discrepancy likely "
        "stems from methodological differences: we extract vectors from epistemically loaded "
        "contrastive vignettes and steer at middle-to-late layers, whereas the solvability "
        "belief axis was identified by probing pre-generative assessment representations. "
        "The success of epistemic steering here suggests that the causal pathway from epistemic "
        "representation to behavioral output depends on where in the network the representation "
        "is extracted and manipulated."
    )

    # --- Result 5: Robustness ---
    add_heading(doc, "Epistemic vectors are domain-general and robust to vignette construction", level=2)

    doc.add_paragraph(
        "A concern with contrastive vector extraction is that the resulting directions might "
        "encode features specific to the vignette construction rather than genuine epistemic "
        "state information. We addressed this through three robustness analyses."
    )

    doc.add_paragraph(
        "First, we tested cross-domain transfer by extracting vectors from vignettes in five "
        "of the ten science domains and evaluating their behavioral tracking on the full "
        "question-answering benchmark (which spans all domains). Across five predetermined "
        "domain splits and three models, vectors trained on half the domains retained "
        "80\u2013112% of their tracking correlation relative to the full 100-pair vectors. "
        "Cosine similarity between subset and full vectors exceeded 0.97 for all models and "
        "tracking states. This indicates that the epistemic information captured by these "
        "vectors generalizes across science disciplines (Supplementary Fig. 3a). To assess "
        "domain generalization on the QA side as well, we stratified the 576 MMLU-Pro questions "
        "into six science subjects (biology, chemistry, health, mathematics, physics, "
        "engineering; n = 96 each) and recomputed point-biserial correlations between each "
        "tracking-state projection and correctness within each subject. Aggregated across "
        "subjects the sign-aligned correlations are strong (mean |r| = 0.31–0.44 across "
        "states), and the qualitative direction is preserved in every cell for Gemma 2, Mistral, "
        "and Qwen 2.5. Per-subject effect sizes vary substantially with n = 96 cell size: "
        "biology yields the strongest tracking across models (mean |r| = 0.23–0.32) while "
        "chemistry yields the weakest (mean |r| = 0.08–0.11). Llama 3.1 and OLMo 3 show a few "
        "near-zero or sign-flipped subjects, consistent with a noisy per-subject estimate at "
        "n = 96 rather than a domain-specific failure of the representation, since both "
        "models retain strong tracking on the full benchmark (Supplementary Fig. 12)."
    )

    doc.add_paragraph(
        "We further examined where the science domains themselves sit in the epistemic "
        "geometry. For each model, we computed the centroid of QA activations for each "
        "MMLU-Pro subject at a representative deep layer and projected the centroid onto "
        "the same PC1–PC2 basis derived from the 15-state vector cloud, as well as onto "
        "the two named axes (confidence: certain − uncertain; self/world: "
        "average(certain, uncertain) − average(established consensus, contested)). "
        "Domains form a tight cluster within the epistemic basis, occupying a region of "
        "the space that is approximately 30–50× narrower than the spread of the "
        "epistemic state directions themselves. The fact that domains do not project onto "
        "any individual state direction indicates that the model represents “this is "
        "about biology” in a subspace largely orthogonal to its epistemic representations, "
        "consistent with the cross-domain transfer result. Within the tight domain cluster, "
        "however, consistent substructure is visible across models: biology and health "
        "typically sit higher on the confidence axis than the quantitative subjects "
        "(chemistry, mathematics, physics, engineering), and the qualitative pattern is "
        "preserved in three of five models (Gemma 2, Mistral, Llama 3.1; "
        "Supplementary Figs. 13–14)."
    )

    doc.add_paragraph(
        "We quantified this orthogonality by partitioning MMLU-Pro activation "
        "variance into a 14-dim epistemic subspace, a 6-dim subject-identity "
        "subspace, and a residual. The two subspaces were approximately but not "
        "fully orthogonal across all models (mean principal angles 72°–79°). The "
        "subject subspace captured more variance than the epistemic subspace "
        "(24–43% vs 6–22%) with only 3–17% shared, and a 47–70% residual lay "
        "outside both. The picture is approximately Goodfire-like — largely "
        "parallel codes with modest non-orthogonal overlap (Supplementary Fig. 15)."
    )

    doc.add_paragraph(
        "We further examined the 47–70% residual subspace lying outside both "
        "epistemic and subject directions. Across all five models the residual "
        "variance was diffuse (top ten residual PCs captured only 19–39% of it) and "
        "correlations of the top five residual PCs with surface features (question "
        "length, logprob confidence) were modest (max |r| 0.26–0.40), while "
        "correlations with correctness were uniformly weak (max |r| 0.14–0.25). The "
        "residual subspace thus encodes question-specific content rather than another "
        "systematic epistemic axis (Supplementary Fig. 16)."
    )

    doc.add_paragraph(
        "We then asked whether the confabulating projection functions as a calibrated "
        "wrong-answer probability rather than a rank-only score. Using 5-fold Platt "
        "scaling, all five models achieved Expected Calibration Error 0.026–0.053 — "
        "below the 0.06 well-calibrated threshold and comparable to calibrated "
        "logprob (ECE 0.028–0.046). Combining vector and logprob achieved the best "
        "Brier score in 4/5 models (0.095–0.137 vs 0.117–0.211 vector alone), "
        "confirming complementary information (Supplementary Fig. 17)."
    )

    doc.add_paragraph(
        "As a baseline against sampling-based uncertainty quantification we computed "
        "Shannon entropy of the output distribution over candidate answer letters — "
        "the multiple-choice analog of semantic entropy. Letter entropy detected "
        "errors with AUC 0.87–0.93, essentially identical to and nearly redundant "
        "with logprob confidence (Pearson r 0.95–0.99). The confabulating projection "
        "carried different information (entropy–confab r 0.21–0.79); combining them "
        "produced modest AUC gains on Llama 3.1 and Qwen 2.5. Free-form semantic "
        "entropy (Farquhar et al., 2024) is left to future work "
        "(Supplementary Fig. 18)."
    )

    doc.add_paragraph(
        "We then asked whether individual contrastive vignettes cluster by state "
        "rather than only their mean summaries. State-present activations of 1,500 "
        "vignettes at a deep layer (70% depth) gave positive cosine silhouette scores "
        "across all models (0.08–0.20; chance ≈ 0). 3D t-SNE silhouettes ranged from "
        "−0.01 to +0.32 across all 15 states, rising to 0.18–0.59 when restricted to "
        "the 9 reliably-distinct states (those with mean k-NN purity ≥ 0.90; the "
        "redundant pairs certain↔recalling and contested↔recently-revised collapse). "
        "Mean-difference directions thus read out genuine state-specific structure "
        "(Fig. 2; Supplementary Figs. 19–20)."
    )

    doc.add_paragraph(
        "As a stronger causal test than steering, we performed targeted activation "
        "patching: replacing the confabulating projection at mid-layers with the "
        "median right-answer scalar on wrong questions (and vice versa as control). "
        "OLMo 3 rescued 32% of wrong answers and Qwen 2.5 rescued 18% (with 0% "
        "disruption on right answers — perfectly asymmetric). Gemma 2 showed strong "
        "asymmetric disruption (51% vs 3% answer change) without high rescue, "
        "indicating the direction is engaged on the answer pathway but is not its "
        "sole determinant. Llama 3.1 and Mistral showed weak or inverted effects, "
        "consistent with their weaker baseline tracking (Fig. 4)."
    )

    doc.add_paragraph(
        "Second, we generated an entirely independent set of 100 contrastive vignette pairs "
        "per state using a separate language model (Claude Sonnet 4), with instructions to "
        "use different phrasing, topics, and prompt structures than the original template-based "
        "vignettes. We extracted vectors from these Claude-generated vignettes and compared "
        "them to the original vectors. For the epistemic states that emerge in middle-to-deep "
        "layers\u2014confabulating (cosine 0.90), contested (0.93), hedging (0.95), deriving "
        "(0.95), uncertain (0.86)\u2014the vectors from independently generated vignettes were "
        "highly similar to the original template-based vectors. States that peak at the "
        "embedding layer (certain, recalling, established consensus) showed lower agreement "
        "(cosine 0.31\u20130.62), confirming that these capture surface-level lexical cues "
        "rather than deep epistemic representations (Supplementary Fig. 3b)."
    )

    doc.add_paragraph(
        "Third, layer-by-layer discriminability analysis (Cohen's d between state-present and "
        "neutral activations) revealed two distinct emergence regimes across all five models. "
        "States such as certain, asserting, established consensus, and recalling showed peak "
        "discriminability at the embedding layer (layer 0), with Cohen's d values of "
        "32\u2013177. In contrast, states such as confabulating, uncertain, guessing, and "
        "contested emerged in the middle layers (25\u201340% of network depth), with moderate "
        "but stable Cohen's d values of 5\u201311. The states that drive the paper's central "
        "claims\u2014confabulating, uncertain, contested\u2014belong exclusively to the "
        "deep-emerging category, requiring genuine model computation rather than surface-level "
        "text matching (Supplementary Fig. 3c). Projecting held-out question-answering "
        "activations onto these vectors at every layer yields within-layer trajectories whose "
        "discriminability between correct and wrong answers (Cohen's d between groups) grows "
        "with depth before stabilizing in the final third of the network, tracking the same "
        "emergence profile seen in vignette-level extraction (Supplementary Fig. 8)."
    )

    doc.add_paragraph(
        "To confirm that the confabulating vector captures more than surface-level text "
        "properties, we computed partial correlations between its best-layer projection and "
        "answer correctness while controlling for question length, word count, average word "
        "length, and rare-word fraction. On Gemma 2, the raw correlation with correctness "
        "(r = \u22120.60) dropped only to r = \u22120.54 after partialing out these surface "
        "features, and the vector projection at the embedding layer showed essentially zero "
        "correlation with correctness (r = \u22120.01). A similar pattern held for Llama 3.1 "
        "(raw r = \u22120.54; partial r = \u22120.46) and Mistral (raw r = \u22120.40; "
        "partial r = \u22120.35). The confabulating signal is thus neither reducible to "
        "token-level statistics nor present at layer 0 but emerges through middle-layer "
        "computation (Supplementary Fig. 9)."
    )

    doc.add_paragraph(
        "For additional context, we compared the four-feature contrastive projection "
        "representation to a fully supervised linear probe trained to predict correctness "
        "directly from all hidden-state units at a representative deep layer (5-fold "
        "cross-validation, logistic regression with L\u2082 regularization). The supervised "
        "probe, which has access to roughly 1,000\u00d7 more parameters, achieves AUC "
        "0.86\u20130.92, a modest 0.04\u20130.12 AUC above the four-feature contrastive "
        "vectors (AUC 0.80\u20130.87). The taxonomy-based vectors thus capture most of the "
        "linearly decodable correctness signal available in the residual stream while "
        "remaining interpretable as named epistemic states; the gap quantifies the "
        "additional correctness-relevant information that lies outside our four-state "
        "taxonomy (Supplementary Fig. 10)."
    )

    doc.add_paragraph(
        "Fourth, we tested whether epistemic vectors transfer across model architectures "
        "by projecting one model's question-answering activations onto another model's "
        "direction vectors. Within the three models sharing 4,096-dimensional hidden states "
        "(Llama 3.1, OLMo 3, Mistral), cross-model transfer retained 40\u2013232% of "
        "within-model tracking correlation, with several pairs exceeding 100% retention. "
        "Transfer was notably asymmetric: OLMo 3 vectors applied to Llama 3.1 activations "
        "yielded stronger correlations than Llama 3.1's own vectors, suggesting that OLMo 3 "
        "extracts a more transferable epistemic signal. Within the 3,584-dimensional group "
        "(Gemma 2, Qwen 2.5), retention averaged 47\u201355%. These results indicate that "
        "epistemic geometry is partially shared across architectures trained on different "
        "data, though the degree of transfer varies by model pair (Supplementary Fig. 5)."
    )

    # --- Result 6: RLHF ---
    add_heading(doc,
        "Reinforcement learning from human feedback selectively reshapes epistemic geometry",
        level=2,
    )

    doc.add_paragraph(
        f"To examine how instruction tuning affects epistemic representations, we compared "
        f"vectors extracted from Llama 3.1 8B (base) and Llama 3.1 8B Instruct. Overall "
        f"question-answering accuracy was nearly identical (base: "
        f"{s.get('llama31_accuracy', 0.643):.1%}; instruct: "
        f"{s.get('llama_it_accuracy', 0.647):.1%}), but the epistemic tracking correlations "
        f"diverged substantially."
    )

    doc.add_paragraph(
        f"Instruction tuning preserved or strengthened the uncertain tracking correlation "
        f"(base r = {s.get('llama31_uncertain_r', -0.49):.2f}; instruct "
        f"r = {s.get('llama_it_uncertain_r', -0.56):.2f}) and left certain tracking unchanged "
        f"(base r = {s.get('llama31_certain_r', 0.15):.2f}; instruct "
        f"r = {s.get('llama_it_certain_r', 0.16):.2f}). However, the guessing correlation "
        f"was nearly abolished (base r = {s.get('llama31_guessing_r', -0.44):.2f}; instruct "
        f"r = {s.get('llama_it_guessing_r', -0.04):.2f}), and confabulating tracking was "
        f"substantially degraded (base r = {s.get('llama31_confabulating_r', -0.54):.2f}; "
        f"instruct r = {s.get('llama_it_confabulating_r', -0.41):.2f}). Internal calibration, "
        f"measured as the expected calibration error (ECE) of vector-derived confidence estimates, "
        f"worsened from 0.21 to 0.56, even as expressed calibration (from logprob-derived "
        f"confidence) improved slightly."
    )

    doc.add_paragraph(
        "These results suggest that RLHF selectively disrupts certain epistemic representations "
        "while preserving others. The near-total loss of guessing tracking is consistent with "
        "preference optimization training the model to avoid tentative, pattern-matching responses "
        "in favor of either committed answers or explicit refusals. That uncertainty tracking "
        "is preserved\u2014and even strengthened\u2014suggests the RLHF process may reinforce "
        "representations associated with hedging and qualification, which human raters presumably "
        "reward when the model is genuinely uncertain. The selective nature of this reshaping "
        "has implications for the deployment of epistemic probes on instruction-tuned models: "
        "not all epistemic vectors extracted from base models will transfer to their "
        "instruction-tuned counterparts (Fig. 6c–d)."
    )

    # --- Result 7: Ensemble ---
    add_heading(doc, "Epistemic vectors carry complementary information to logprob confidence", level=2)

    doc.add_paragraph(
        f"We tested whether internal epistemic state projections carry information about answer "
        f"correctness beyond what is available from surface-level logprob confidence. We trained "
        f"logistic regression models to predict question-answering correctness using three "
        f"feature sets\u2014logprob confidence alone, epistemic vector projections alone, and "
        f"the ensemble\u2014evaluated via 5-fold stratified cross-validation. On Llama 3.1, "
        f"the ensemble (AUC = {s.get('llama31_ensemble_auc', 0.895):.3f}) outperformed "
        f"logprob-only (AUC = {s.get('llama31_logprob_auc', 0.868):.3f}) by +0.027 AUC, "
        f"with the uncertain projection carrying the largest complementary weight "
        f"(\u03b2 = \u22121.14). On OLMo 3, the ensemble improved by +0.014 AUC. "
        f"Gemma 2, whose logprob confidence was already well-calibrated "
        f"(AUC = {s.get('gemma2_logprob_auc', 0.920):.3f}), showed no ensemble benefit. "
        f"To rule out the possibility that epistemic vectors merely recapitulate output-level "
        f"confidence, we computed partial correlations between each vector projection and "
        f"answer correctness, controlling for logprob confidence. Across five models and "
        f"four tracking states, 18 of 20 partial correlations remained significant after "
        f"Benjamini\u2013Hochberg FDR correction. On Llama 3.1, the confabulating vector "
        f"explained an additional 5.6% of variance in correctness beyond logprob confidence "
        f"alone (\u0394R\u00b2 = 0.056; partial r = \u22120.31, p < 10\u207b\u2074\u00b3). "
        f"Qwen 2.5 showed the largest complementary effects (\u0394R\u00b2 up to 0.074). "
        f"The two non-significant cases were both the certain vector, which peaks at early "
        f"layers and captures surface-level cues that overlap with logprob confidence. "
        f"These results indicate that epistemic vectors\u2014particularly the uncertain "
        f"and confabulating projections\u2014capture information about model reliability that "
        f"is not reducible to output-layer confidence scores (Supplementary Fig. 4). "
        f"The practical value of this complementary information is clearest for "
        f"overconfident errors\u2014questions where the model assigns high logprob "
        f"confidence but answers incorrectly. Among such cases, the confabulating "
        f"vector alone achieved AUC = 0.81 on Llama 3.1 and 0.80 on Qwen 2.5 "
        f"for detecting the error, despite logprob confidence providing no signal "
        f"by construction. Framed as a "
        f"confabulation detector, the ensemble achieved ROC-AUC 0.89\u20130.92 and best "
        f"F1 0.75\u20130.80 across five models, consistently outperforming both logprob-only "
        f"and vector-only baselines (Fig. 6a–b)."
    )

    # ===== DISCUSSION =====
    add_heading(doc, "Discussion", level=1)

    doc.add_paragraph(
        "We set out to determine whether large language models develop structured internal "
        "representations for epistemic states. The answer is yes, but the structure is not what "
        "our initial taxonomy predicted. Rather than 15 separable epistemic concepts, the "
        "dominant organization is a confidence axis that groups states by their position on a "
        "certainty\u2013uncertainty gradient, cutting across our a priori categories. Beneath "
        "this axis, a significant sub-structure distinguishes self-directed from world-directed "
        "uncertainty, though the boundary is asymmetric: the model's representations of \"I am "
        "uncertain\" and \"I am confabulating\" are partly entangled with its detection of "
        "world-level epistemic ambiguity."
    )

    doc.add_paragraph(
        "The causal steering results are among the most direct demonstrations that internal "
        "representations of model uncertainty influence output behavior. Amplifying the "
        "confabulating vector degrades performance in a dose-dependent manner consistent across "
        "three architectures, and the specificity matrix confirms that this effect is "
        "state-specific rather than generic disruption. This "
        "finding stands in contrast to work on solvability belief probes, where steering along "
        "the identified direction failed to change model behavior. We submit that the discrepancy "
        "reflects differences in extraction methodology and intervention site: our contrastive "
        "vignette approach identifies directions that are more tightly coupled to the causal "
        "pathway from representation to generation."
    )

    doc.add_paragraph(
        "The observation that uncertain and confabulating representations are partially "
        "entangled with world-uncertainty detection has practical implications. It suggests that "
        "attempts to build confabulation detectors from internal representations should account "
        "for the model's assessment of topic-level epistemic status, not only its self-assessment "
        "of answer reliability. A model may activate \"confabulating\" representations partly "
        "because it detects that the topic is one where knowledge is contested or unknown, "
        "rather than solely because it lacks the specific answer."
    )

    doc.add_paragraph(
        "The finding that RLHF selectively disrupts epistemic representations has implications "
        "for the deployment of internal probes on production models. The near-total loss of "
        "guessing tracking in the instruction-tuned model suggests that preference optimization "
        "can eliminate specific epistemic representations, possibly because human raters penalize "
        "tentative responses. This selective disruption means that epistemic probes calibrated "
        "on base models cannot be assumed to transfer to their instruction-tuned counterparts "
        "without re-validation."
    )

    doc.add_paragraph(
        "Several limitations warrant discussion. Our analysis is restricted to models in the "
        "7\u20139 billion parameter range; whether the same epistemic geometry holds at larger "
        "scales remains an open question. The contrastive vignettes, while validated through "
        "bootstrap stability analysis, cross-domain transfer, and independent regeneration, "
        "were generated through a template-based approach that constrains lexical diversity. "
        "The \"surface\" states (certain, recalling, established consensus) that peak at the "
        "embedding layer and show low robustness to vignette rephrasing likely capture text-level "
        "features rather than deep epistemic representations, and results involving these states "
        "should be interpreted with caution. Finally, our evaluation focuses on science "
        "question-answering; generalization to other domains and task formats warrants "
        "further study."
    )

    doc.add_paragraph(
        "We anticipate that the framework developed here\u2014extracting, validating, and "
        "manipulating epistemic state vectors\u2014will be useful for building more "
        "epistemically transparent AI systems. The confidence axis and self\u2013world "
        "sub-structure identified in this work provide a geometric foundation for understanding "
        "how language models relate to their own knowledge, and the causal effectiveness of "
        "epistemic steering suggests a pathway toward models that can be made more or less "
        "cautious about specific categories of uncertainty."
    )

    # ===== METHODS =====
    add_heading(doc, "Methods", level=1)

    add_heading(doc, "Models", level=2)
    doc.add_paragraph(
        "We analyzed five dense, text-only language models spanning four organizational "
        "families: Gemma 2 9B (Google), Llama 3.1 8B (Meta), OLMo 3 7B (Allen Institute "
        "for AI), Qwen 2.5 7B (Alibaba), and Mistral 7B v0.3 (Mistral AI). All models "
        "were loaded in bfloat16 precision. Activation extraction and steering used the "
        "nnsight library for layer-level tracing; activation patching used PyTorch "
        "forward hooks on the residual stream of the underlying HuggingFace transformers "
        "models. For the base-versus-instruct comparison, we additionally analyzed "
        "Llama 3.1 8B Instruct. We deliberately selected models in the 7\u20139B parameter "
        "range to enable full activation extraction across all layers on available hardware "
        "(2\u00d7 NVIDIA RTX 6000 Ada, 48 GB each)."
    )

    add_heading(doc, "Epistemic state taxonomy", level=2)
    doc.add_paragraph(
        "We defined 15 epistemic states organized into four categories. Self-knowledge states "
        "(certain, uncertain, guessing, confabulating) reflect the model's assessment of its "
        "own epistemic position. World-knowledge states (established consensus, contested, "
        "recently revised, unknown to science) reflect the epistemic status of claims in the "
        "broader scientific community. Reasoning mode states (recalling, deriving, analogizing, "
        "estimating) characterize how the model arrives at its answer. Epistemic stance states "
        "(asserting, hedging, speculating) describe the model's communicative posture toward "
        "its claims. Operational definitions of each state are encoded directly in the "
        "contrastive vignette templates released with the code."
    )

    add_heading(doc, "Contrastive vignette design", level=2)
    doc.add_paragraph(
        "For each epistemic state, we generated 100 contrastive vignette pairs (10 domains "
        "\u00d7 10 pairs per domain) using a template-based approach grounded in 100 "
        "hand-curated scientific topics, each annotated with 18 structured fields (factual "
        "questions, precise values, genuine controversies, fictitious mechanisms, estimation "
        "tasks, and others). Template functions converted each topic into a state-present "
        "prompt designed to elicit the target epistemic state and a matched neutral prompt "
        "from the same domain that did not elicit the state. The 10 science domains were: "
        "physics, chemistry, biology, medicine, earth science, astronomy, computer science, "
        "mathematics, psychology, and history of science. All vignette prompts were unique, "
        "and all fictitious content (for guessing and confabulating states) used plausible "
        "but non-existent author names, mechanisms, and study results."
    )

    add_heading(doc, "Vector extraction", level=2)
    doc.add_paragraph(
        "We extracted residual stream activations at the final token position for both "
        "state-present and neutral prompts at every layer of each model. The contrastive "
        "direction vector for each state at each layer was computed as the difference between "
        "the mean present and mean neutral activation vectors, normalized to unit length. "
        "The best layer for each state was selected as the layer with the highest Cohen's d "
        "between projected present and neutral activations among the middle third of layers."
    )

    add_heading(doc, "Behavioral validation", level=2)
    doc.add_paragraph(
        "We evaluated epistemic tracking on 1,910 science multiple-choice questions drawn "
        "from MMLU-Pro (science subjects), SciQ, and ARC-Challenge. For each question, we "
        "extracted activations at the final token position, projected them onto each tracking "
        "state vector (certain, uncertain, guessing, confabulating), and computed "
        "point-biserial correlations between the projection value and answer correctness "
        "(determined by comparing the model's highest-logprob choice to the ground-truth answer)."
    )

    add_heading(doc, "Activation steering", level=2)
    doc.add_paragraph(
        "We steered models by adding a scaled epistemic direction vector to the residual "
        "stream at all layers in the middle third of the network during the forward pass. "
        "The steering intervention was: h'_l = h_l + \u03b1 \u00b7 ||h_l|| \u00b7 d, "
        "where h_l is the activation at layer l, d is the unit direction vector, \u03b1 is "
        "the steering strength, and ||h_l|| is the mean activation norm (which scales the "
        "perturbation relative to the activation magnitude). We evaluated steering strengths "
        "\u03b1 \u2208 {\u22120.5, \u22120.2, \u22120.1, \u22120.05, \u22120.02, 0, +0.02, "
        "+0.05, +0.1, +0.2, +0.5}. For each steering condition, we measured accuracy on "
        "194 science questions using steered logprob ranking. As controls, we generated 10 "
        "random direction vectors with matching dimensionality and computed accuracy under "
        "the same steering protocol."
    )

    add_heading(doc, "Statistical analyses", level=2)
    doc.add_paragraph(
        "Bootstrap confidence intervals on vector directions were computed from 1,000 "
        "resamples of the 100 vignette pairs per state. The self-versus-world separability "
        "test used three complementary approaches: (1) Fisher's method for combining "
        "p-values across five models; (2) pair-level bootstrap resampling (10,000 resamples) "
        "of the within-group versus between-group cosine similarity gap; (3) leave-one-state-out "
        "classification using linear discriminant analysis on pair-level difference vectors. "
        "Cross-domain transfer was evaluated using five predetermined splits of the 10 "
        "science domains into training (5) and evaluation (5) sets. Vignette robustness "
        "was assessed by generating 100 independent contrastive pairs per state using "
        "Claude Sonnet 4 and computing cosine similarity between the resulting vectors "
        "and the original template-based vectors."
    )

    add_heading(doc, "Partial correlation and difficulty stratification", level=2)
    doc.add_paragraph(
        "To assess whether tracking-state projections carry information beyond surface "
        "confidence, partial correlations were computed between each projection and "
        "correctness controlling for logprob confidence using ordinary least squares "
        "residualization followed by Pearson correlation. The 20 (state × model) "
        "p-values were corrected for multiple comparisons by Benjamini–Hochberg FDR "
        "(α = 0.05). Overconfident-error analysis stratified questions by logprob "
        "tercile and reported ROC-AUC of each tracking projection on the highest-confidence "
        "tercile. A confidence-axis permutation test shuffled the 15 state labels 10,000 "
        "times and compared the observed within- versus between-cluster cosine similarity "
        "gap of the data-driven k = 2 partition against the null."
    )

    add_heading(doc, "Within-layer trajectory and semantic content control", level=2)
    doc.add_paragraph(
        "Within-layer trajectories were computed by projecting held-out QA activations at "
        "each layer onto each tracking state's vector (at the same layer) and reporting "
        "the per-layer Cohen's d between correctly and incorrectly answered questions. "
        "Semantic content control computed per-question surface features (character length, "
        "word count, average word length, rare-word fraction) and used the same "
        "residualization procedure as partial correlation to obtain confabulating-vector "
        "correlations with correctness after partialling out these features."
    )

    add_heading(doc, "Linear probe baseline", level=2)
    doc.add_paragraph(
        "A supervised logistic regression probe was trained directly to predict correctness "
        "from raw residual stream activations at a representative deep layer "
        "(L₂ regularization C = 0.01; 5-fold stratified cross-validation; "
        "StandardScaler fit on training folds only). The probe (≈3,584–4,096 "
        "parameters) was compared to the four-feature contrastive projection model and "
        "to logprob alone."
    )

    add_heading(doc, "Geometric manifold and compositional algebra", level=2)
    doc.add_paragraph(
        "For each model the 15 unit-length contrastive state directions (best-norm layer "
        "per state) were stacked and PCA was applied to the row-centered matrix. "
        "Compositional algebra used eight a priori analogy templates of the form "
        "A:B :: C:D and computed the cosine similarity between the difference vectors "
        "(A − B) and (C − D); the null distribution was 2,000 random "
        "(X, Y) pairs drawn from the 15-state cloud. Held-out reconstruction projected "
        "each state's unit direction onto the orthonormal basis of the remaining 14 "
        "states (least-squares fit) and reported cosine similarity to the true direction."
    )

    add_heading(doc, "Per-domain QA tracking and domain geometry", level=2)
    doc.add_paragraph(
        "Per-domain analyses used the 576 MMLU-Pro questions whose subject labels are "
        "available (96 per subject across biology, chemistry, health, mathematics, physics, "
        "and engineering). Per-subject point-biserial correlations were computed between "
        "each sign-aligned tracking projection and correctness with bootstrap "
        "95% confidence intervals from 500 resamples. Domain geometric positions were "
        "computed by taking the centroid of held-out QA activations per subject at a "
        "representative deep layer, unit-normalising, subtracting the state-cloud mean, "
        "and projecting into the PC1–PC3 basis of the 15-state vector cloud and "
        "onto two named axes (confidence axis: certain − uncertain; self/world axis: "
        "mean(certain, uncertain) − mean(established consensus, contested))."
    )

    add_heading(doc, "Variance partition and residual subspace", level=2)
    doc.add_paragraph(
        "QA activation variance was partitioned by constructing an orthonormal basis "
        "B_E for the 15 contrastive state directions (rank 14 after row-centering) and "
        "an orthonormal basis B_S for the six MMLU-Pro subject mean-shift vectors "
        "(rank 6). The variance captured by each subspace was computed as the mean "
        "squared projection of centered activations onto its basis, and shared variance "
        "was V_E + V_S − V_(E∪S) using the joint orthonormal basis. Principal "
        "angles between B_E and B_S were obtained from the singular values of B_E B_Sᵀ. "
        "The residual subspace (orthogonal complement of E∪S) was characterized by "
        "PCA on residual activations, and the top five residual components were correlated "
        "with surface and output features."
    )

    add_heading(doc, "Calibration and letter-token entropy", level=2)
    doc.add_paragraph(
        "Calibration of vector-based wrongness probabilities used 5-fold cross-validated "
        "Platt scaling: a logistic regression was fit on each out-of-fold projection score "
        "to the wrong-answer indicator, and reliability was evaluated by 10-bin Expected "
        "Calibration Error and Brier score. Letter-token entropy was computed from a single "
        "forward pass per question by taking the model's logits at the answer-letter "
        "position, restricting to the candidate letters' single-token IDs, renormalising, "
        "and computing Shannon entropy in nats."
    )

    add_heading(doc, "Vignette clustering and state collapsibility", level=2)
    doc.add_paragraph(
        "Per-vignette clusters were extracted by collecting state-present activations for "
        "all 1,500 vignettes (100 × 15 states) at a representative deep layer (70% of "
        "network depth) per model. 3D PCA and 3D t-SNE (perplexity 30, initialized from "
        "the 3D PCA coordinates, max_iter 1500) were applied. Cluster quality was reported "
        "as cosine silhouette in the full hidden dimension and Euclidean silhouette in the "
        "3D embeddings. State collapsibility was assessed by (i) hierarchical clustering "
        "with average linkage on the 15 state-mean cosine distances, identifying pairs "
        "merging below distance 0.30; (ii) 5-fold stratified k-NN classification "
        "(k = 5, cosine metric) of the 1,500 vignettes with the resulting confusion matrix "
        "averaged across models. States with mean k-NN purity ≥ 0.90 and minimum "
        "purity ≥ 0.85 across all five models were retained for the distinct-states "
        "analysis."
    )

    add_heading(doc, "Activation patching", level=2)
    doc.add_paragraph(
        "Activation patching used forward-hook interventions on the residual stream at "
        "mid-third layers. For each high-confidence wrong answer (n = 100 per model), the "
        "final-token hidden state h at each target layer was modified as "
        "h′ = h − (h · d̂) d̂ + s d̂, where d̂ is the "
        "sign-aligned unit confabulating direction at the best-norm layer and s is the "
        "median projection observed on high-confidence correct answers. The intervention "
        "replaces the component along d̂ with the right-answer scalar while leaving "
        "all orthogonal directions intact. The reverse intervention (s = median of "
        "high-confidence wrong-answer projections) was applied to right answers as a "
        "control. We report the fraction of patched answers that changed at all and the "
        "fraction that became correct (rescue rate) or incorrect (disruption rate)."
    )

    add_heading(doc, "Confabulation detection and ensemble correctness", level=2)
    doc.add_paragraph(
        "Confabulation detection used four estimators of the wrong-answer indicator: "
        "(i) 1 − logprob confidence, (ii) the sign-aligned confabulating projection, "
        "(iii) a four-feature logistic regression combining all tracking projections "
        "(certain, uncertain, guessing, confabulating), and (iv) a five-feature ensemble "
        "adding logprob confidence. All estimators were evaluated by 5-fold cross-validated "
        "ROC-AUC and best-F1 on the 1,910-question benchmark. Cross-model transfer "
        "(Supplementary Fig. 5) applied the source model's tracking vectors to the target "
        "model's QA activations at the same relative-depth layer, requiring matched "
        "hidden-state dimension (4,096 group: Llama 3.1, OLMo 3, Mistral; 3,584 group: "
        "Gemma 2, Qwen 2.5)."
    )

    # ===== DATA AVAILABILITY =====
    add_heading(doc, "Data availability", level=1)
    doc.add_paragraph(
        "All extracted vectors, vignette pairs, and experimental results are available at "
        "[repository URL]. Code for vector extraction, steering experiments, and all analyses "
        "is available at [repository URL]."
    )

    # ===== FIGURE LEGENDS =====
    add_heading(doc, "Figure legends", level=1)

    doc.add_paragraph(
        "Figure 1. Epistemic state geometry. "
        "(a) Schematic of the contrastive vector extraction pipeline. For each of 15 "
        "epistemic states we construct 100 matched present/neutral vignette pairs, "
        "extract residual-stream activations at the final token at every layer, and "
        "compute the unit-length mean-difference direction. "
        "(b) Cosine similarity matrix of the 15 epistemic state vectors for Gemma 2 9B "
        "at the best-discriminability layer, ordered by a priori category. "
        "(c) Two-dimensional PCA projections of the 15 state vectors for all five "
        "models, coloured by taxonomic category. The dominant axis consistently "
        "separates high-confidence states from low-confidence states across "
        "architectures."
    )

    doc.add_paragraph(
        "Figure 2. Distinct epistemic states form 3D clusters across architectures. "
        "Per-vignette 3D t-SNE embeddings (perplexity 30, initialised from 3D PCA) of "
        "the nine reliably-distinct epistemic states across all five models, "
        "extracted at 70% of network depth. Points are individual state-present "
        "vignettes (100 per state); colours encode state. Models reach silhouette "
        "scores of +0.18 to +0.59 in this restricted set, sharply higher than the "
        "all-15-state embedding (Supplementary Fig. 20), confirming that the "
        "9-state subset isolates the directions that occupy reliably distinct "
        "geometric regions in residual-stream activation space."
    )

    doc.add_paragraph(
        "Figure 3. Causal steering. "
        "(a) Dose-response curves for confabulating vector steering across three pilot models "
        "(Gemma 2, Llama 3.1, OLMo 3). Accuracy declines monotonically with increasing "
        "steering strength; dotted line indicates chance level. "
        "(b) Multi-state steering on Gemma 2: dose-response curves for four epistemic state "
        "vectors (confabulating, uncertain, certain, hedging), demonstrating that causal "
        "steering generalizes across states. "
        "(c) Diagonal dominance ratios from the 15\u00d715 specificity matrix for each model. "
        "Ratios above 1.0 (dashed line) indicate that steering with each state's vector "
        "preferentially affects its own state projection over other states."
    )

    doc.add_paragraph(
        "Figure 4. Activation patching of the confabulating direction. "
        "(a) Wrong-answer patching: for each high-confidence wrong answer we replaced "
        "its projection onto the confabulating direction at mid-layers with the median "
        "projection of high-confidence correct answers. Grey bars show the fraction of "
        "patched questions whose predicted answer changed at all; blue bars show the "
        "fraction that became correct (rescued). "
        "(b) Right-answer patching (control): the reverse intervention applied to "
        "correct answers (replacing the projection with the median wrong-answer scalar). "
        "OLMo 3 and Qwen 2.5 show substantial selective rescue (32% and 18%); Gemma 2 "
        "shows strong asymmetric disruption (51% answer change on wrong vs 3% on right) "
        "without high rescue; Llama 3.1 and Mistral show weak or inverted patterns. "
        "n = 100 patches per model per condition."
    )

    doc.add_paragraph(
        "Figure 5. Self-versus-world uncertainty separability. "
        "(a) Pair-level bootstrap 95% confidence intervals on the within-group versus "
        "between-group similarity gap for all five models. All intervals exclude zero. "
        "(b) Leave-one-state-out classification results. Colour indicates pair-level accuracy; "
        "\u2713/\u2717 indicates whether the majority-vote prediction matched the true group. "
        "Uncertain and confabulating are consistently assigned to the world-uncertainty group. "
        "(c) Meta-analysis: \u2212log\u2081\u2080(p) for each model's separability test "
        "and Fisher combined p-value."
    )

    doc.add_paragraph(
        "Figure 6. Applications: confabulation detection and instruction-tuning effects. "
        "(a) ROC-AUC and (b) best F1 for four detection approaches across all five "
        "models: logprob confidence, confabulating vector projection alone, combined "
        "multi-vector score, and the logistic regression ensemble combining logprob "
        "with all four tracking state projections. The ensemble consistently achieves "
        "the highest performance. "
        "(c) Tracking correlations for Llama 3.1 8B base versus instruct across the "
        "four tracking states. Guessing tracking is nearly abolished in the instruct "
        "model while uncertain tracking is preserved or strengthened. "
        "(d) Internal versus expressed Expected Calibration Error for the same model pair: "
        "internal calibration worsens substantially after instruction tuning."
    )

    add_heading(doc, "Supplementary figure legends", level=1)

    doc.add_paragraph(
        "Supplementary Figure 1. Behavioral validation across models. "
        "(a) Tracking correlations (Pearson r with answer correctness) for four epistemic "
        "states across all five models. "
        "(b) Internal versus expressed expected calibration error (ECE) for all five models."
    )

    doc.add_paragraph(
        "Supplementary Figure 2. Robustness analyses. "
        "(a) Cross-domain transfer: absolute tracking correlation (|r|) for vectors extracted "
        "from five of ten domains, evaluated on the full benchmark. "
        "(b) Cosine similarity between vectors extracted from template-based vignettes and "
        "independently generated Claude vignettes. "
        "(c) Layer emergence curves: mean Cohen\u2019s d across all 15 states as a function "
        "of network depth for all five models."
    )

    doc.add_paragraph(
        "Supplementary Figure 3. Steering specificity matrices. "
        "Full 15\u00d715 normalised specificity matrices for (a) Gemma 2, (b) Llama 3.1, "
        "and (c) OLMo 3. Each row shows the change in projection onto all 15 state "
        "directions when steering with one state\u2019s vector (\u03b1 = 0.1), normalised "
        "by the diagonal (self-state) effect. Gold boxes mark the diagonal. Diagonal "
        "dominance is visible as stronger colour along the diagonal compared to off-diagonal "
        "entries."
    )

    doc.add_paragraph(
        "Supplementary Figure 4. Ensemble correctness prediction. "
        "(a) AUC for predicting answer correctness using logprob confidence alone, "
        "epistemic vector projections alone, or the ensemble. Numbers above ensemble bars "
        "show the AUC gain over logprob-only. "
        "(b) Logistic regression coefficients (\u03b2) for each feature in the ensemble model. "
        "The uncertain projection carries the largest complementary weight, particularly "
        "for Llama 3.1."
    )

    doc.add_paragraph(
        "Supplementary Figure 5. Cross-model vector transfer. "
        "(a) Transfer matrix for the 4,096-dimensional model group (Llama 3.1, OLMo 3, "
        "Mistral). Each cell shows the mean absolute tracking correlation when projecting "
        "the target model\u2019s QA activations onto the source model\u2019s epistemic vectors. "
        "Bold diagonal entries are within-model baselines. "
        "(b) Transfer retention (cross-model |r| / within-model |r|) for all same-dimension "
        "model pairs. Dashed line marks 100% retention."
    )

    doc.add_paragraph(
        "Supplementary Figure 6. Multi-state steering dose-response. "
        "Accuracy as a function of steering strength for the uncertain, certain, and hedging "
        "vectors on (a) Gemma 2, (b) Llama 3.1, and (c) OLMo 3. All three states produce "
        "dose-dependent accuracy changes, confirming that causal steering generalizes beyond "
        "the confabulating vector shown in Figure 2."
    )

    doc.add_paragraph(
        "Supplementary Figure 7. Example contrastive vignette pairs. "
        "Representative state-present and topically matched neutral vignettes used to extract "
        "contrastive vectors for the four tracking states (certain, uncertain, guessing, "
        "confabulating). Each pair is drawn from one of the ten science domains and illustrates "
        "the lexical and structural balance between present and neutral prompts."
    )

    doc.add_paragraph(
        "Supplementary Figure 8. Within-layer trajectory of epistemic projections. "
        "For each model and each tracking state, held-out question-answering activations are "
        "projected onto the state vector at every layer. Curves show the mean projection for "
        "correctly and incorrectly answered questions, with Cohen's d between the two "
        "distributions plotted beneath. Discriminability grows with depth before stabilizing "
        "in the final third of the network, mirroring the emergence profile observed in "
        "vignette-level extraction (Supplementary Fig. 3c)."
    )

    doc.add_paragraph(
        "Supplementary Figure 9. Semantic-content control. "
        "(a) Raw point-biserial correlation between the confabulating vector projection and "
        "answer correctness, best layer per model. "
        "(b) Partial correlation controlling for surface features of the question (character "
        "length, word count, average word length, rare-word fraction). "
        "(c) Partial correlation additionally controlling for logprob confidence. "
        "(d) Correlation between the confabulating projection computed at layer 0 (embedding) "
        "and correctness. The near-zero layer-0 correlation for Gemma 2 and the small drop from "
        "raw to surface-partialled correlations indicate that the signal emerges through "
        "middle-layer computation rather than surface text features."
    )

    doc.add_paragraph(
        "Supplementary Figure 10. Supervised-probe baseline. "
        "Cross-validated AUC (5-fold, logistic regression) for five correctness-prediction "
        "conditions per model: (i) four contrastive projections, (ii) a supervised probe on "
        "all hidden-state units at a representative deep layer, (iii) logprob confidence alone, "
        "(iv) contrastive projections combined with logprob confidence, and (v) the full "
        "supervised probe combined with logprob confidence. The supervised probe, which has "
        "access to roughly 1,000\u00d7 more parameters than the four-feature contrastive "
        "vector, achieves 0.04\u20130.12 AUC above the contrastive baseline, quantifying "
        "the residual correctness-relevant information that lies outside the four-state "
        "taxonomy."
    )

    doc.add_paragraph(
        "Supplementary Figure 11. Geometric manifold structure of epistemic states. "
        "(a) Cumulative variance explained by the top principal components of the 15 "
        "unit-direction epistemic state vectors per model. Across all five models the top three "
        "components capture 65\u201380% of the structure. "
        "(b) Three-dimensional embedding of the 15 states in PC1\u2013PC3 of Gemma 2, coloured "
        "by a priori category. Confidence-positive states (certain, asserting, established "
        "consensus, recalling) cluster together opposite the uncertainty states. "
        "(c) Compositional algebra heat-map. Each cell shows the cosine between two analogy "
        "difference vectors, cos(A\u2212B, C\u2212D), for eight analogy pairs (columns) and "
        "five models (rows). Asterisks mark p < 0.05 against a permutation null over random "
        "state pairs. All 40 cells are positive. "
        "(d) Mean analogy cosine and mean held-out reconstruction cosine per model, "
        "summarising the linearity and span properties of the manifold."
    )

    doc.add_paragraph(
        "Supplementary Figure 12. Domain generalization of epistemic tracking. "
        "Per-subject point-biserial correlation between each tracking-state projection (best-layer, "
        "sign-aligned to the expected epistemic direction) and answer correctness, for the six "
        "labeled MMLU-Pro science subjects (n = 96 questions each). The right-most column "
        "(“All”) shows the correlation on the full 1,908-question benchmark. "
        "Red indicates the vector tracks correctness in the expected direction (higher "
        "confabulating projection → lower accuracy, etc.); blue indicates the opposite. "
        "Tracking direction is preserved across subjects for Gemma 2, Mistral and Qwen 2.5 in "
        "every cell; OLMo 3 and Llama 3.1 show isolated near-zero or sign-flipped subjects "
        "consistent with sampling noise at n = 96."
    )

    doc.add_paragraph(
        "Supplementary Figure 13. Scientific domains in epistemic geometric space. "
        "(a) Gemma 2 — the 15 epistemic state direction vectors (circles, coloured by "
        "a priori category) and the centroids of held-out QA activations for the six "
        "MMLU-Pro subjects (×, coloured by subject) projected onto the PC1–PC2 basis "
        "of the state cloud. Domains form a tight cluster in a region of the space "
        "distinct from the epistemic state directions. "
        "(b) The six domain centroids projected onto the named confidence axis "
        "(certain − uncertain) and self/world axis "
        "(average(certain, uncertain) − average(established consensus, contested)) "
        "for each of the five models. Although the absolute orientation differs across "
        "models, biology and health typically occupy a higher position on the confidence "
        "axis than the quantitative subjects (chemistry, math, physics, engineering)."
    )

    doc.add_paragraph(
        "Supplementary Figure 14. MMLU-Pro questions in epistemic PC space, coloured by "
        "correctness. Each panel shows all 576 MMLU-Pro science questions plotted as "
        "individual points in the PC1–PC3 basis derived from that model's own 15-state "
        "epistemic vector cloud, with blue for correctly answered and red for incorrectly "
        "answered items. Per-model correct / wrong counts: Gemma 2 (196 / 380), "
        "Llama 3.1 (107 / 469), OLMo 3 (149 / 427), Qwen 2.5 (129 / 447), "
        "Mistral (142 / 434). Visible separation along PC1 in Gemma 2, Mistral and "
        "Qwen 2.5 indicates that correctness has a linear signature in the epistemic "
        "geometry, consistent with the strong sign-aligned tracking correlations "
        "reported in Supplementary Fig. 12."
    )

    doc.add_paragraph(
        "Supplementary Figure 15. Variance partition of QA activations into epistemic "
        "and subject subspaces. "
        "(a) For each model we partitioned the variance of MMLU-Pro question-answering "
        "activations (at a representative deep layer, centered on the grand mean) into "
        "four components: variance captured uniquely by the 14-dimensional epistemic-state "
        "subspace (orthonormal span of the 15 contrastive state directions), variance "
        "captured uniquely by the 6-dimensional subject-identity subspace (span of the "
        "six MMLU-Pro subject mean-shift vectors), variance shared by their non-orthogonal "
        "overlap, and residual variance lying outside both subspaces. The subject subspace "
        "captures more variance than the epistemic subspace in every model (24–43% versus "
        "6–22%), reflecting that subject identity is a larger geometric feature of QA "
        "activations than epistemic state; the residual subspace (47–70% of variance) "
        "likely encodes question-specific content. "
        "(b) Principal angles between the two subspaces (six per model, one per dimension "
        "of the subject subspace) cluster between 45° and 90° with means of 72°–79°, "
        "indicating that the epistemic and subject subspaces are approximately but not "
        "perfectly orthogonal."
    )

    doc.add_paragraph(
        "Supplementary Figure 16. Geometry of the residual subspace. "
        "(a) Cumulative variance captured by the top ten principal components of the "
        "residual subspace (the orthogonal complement of the joint epistemic + subject "
        "span) for each model. The diffuse curves indicate that the residual subspace "
        "has no single dominant axis. "
        "(b) Maximum |r| over the top five residual PCs against five potential "
        "confounders (answer correctness, logprob confidence, question character length, "
        "word count, answer letter index). Correlations are modest throughout and "
        "strongest for surface features (question length, word count) rather than "
        "correctness — consistent with the residual subspace encoding question-specific "
        "content rather than an additional epistemic axis."
    )

    doc.add_paragraph(
        "Supplementary Figure 17. Calibration of vector-based wrongness probabilities. "
        "(a) Reliability diagrams for each model: predicted probability of an incorrect "
        "answer versus observed wrong-rate in ten equal-width bins, for three estimators "
        "(vector projection, logprob confidence, and the combined logistic regression "
        "ensemble) using 5-fold cross-validated Platt scaling. Diagonal = perfect "
        "calibration; ECE shown in legend. "
        "(b) Expected Calibration Error and Brier score per model and estimator. The "
        "vector-based estimator achieves ECE < 0.06 in all five models, comparable to "
        "the logprob baseline; the combined ensemble achieves the lowest Brier score in "
        "four of five models."
    )

    doc.add_paragraph(
        "Supplementary Figure 18. Letter-token entropy versus confabulating projection. "
        "(a) ROC-AUC for predicting incorrect answers using letter-token entropy alone, "
        "logprob confidence alone, confabulating projection alone, and two ensembles "
        "(entropy + confab; entropy + logp + confab). Letter entropy and logprob "
        "confidence yield essentially identical AUC across all five models, reflecting "
        "their near-redundancy when the candidate space is already the discrete answer "
        "letters. "
        "(b) Pearson correlation between letter entropy and (1) logprob confidence, "
        "(2) confabulating projection, and (3) the wrong-answer indicator. The "
        "entropy–logprob correlation is consistently ≥ 0.95, while the entropy–confab "
        "correlation is intermediate (0.21–0.79), explaining why the confabulating "
        "projection contributes modestly to ensembles whereas logprob does not."
    )

    doc.add_paragraph(
        "Supplementary Figure 19. Per-vignette epistemic activations in 3D PCA. "
        "Each panel shows the 1,500 state-present vignette activations "
        "(100 vignettes × 15 states) from one model, extracted at a representative "
        "deep layer (70% of network depth) and projected into the first three "
        "principal components of that point cloud, coloured by epistemic state. "
        "PC1–PC3 capture 24–38% of variance; full-dimensional silhouette scores "
        "(cosine distance) are +0.08 to +0.20, confirming positive state-specific "
        "clustering structure that PCA's variance-maximizing projection only "
        "partially preserves (PCA-3 silhouettes near zero). The cleaner cluster "
        "structure becomes visible in the nonlinear embedding of "
        "Supplementary Fig. 20."
    )

    doc.add_paragraph(
        "Supplementary Figure 20. Per-vignette epistemic activations in 3D t-SNE. "
        "Same 1,500 vignette activations as in Supplementary Fig. 19, embedded by "
        "t-distributed stochastic neighbour embedding (perplexity 30, initialized "
        "from the 3D PCA coordinates). 3D silhouette scores: Gemma 2 −0.01, "
        "Llama 3.1 +0.17, OLMo 3 +0.32, Qwen 2.5 +0.21, Mistral +0.23. The "
        "compact state-specific clusters visible in four of five models "
        "demonstrate that the contrastive mean-difference vectors used elsewhere "
        "in the paper are reading out genuine state-specific structure rather "
        "than a single noisy direction."
    )

    # (Former Supplementary Figures 21 and 22 promoted to main Figures 2 and 4.)

    # Save
    output_path = PAPER_DIR / "manuscript.docx"
    doc.save(output_path)
    print(f"Saved manuscript to {output_path}")
    return output_path


if __name__ == "__main__":
    write_manuscript()
