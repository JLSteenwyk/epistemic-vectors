# Cover letter — Nature Computational Science

**To:** The Editors, *Nature Computational Science*
**From:** [HUMAN: corresponding author name and affiliation]
**Date:** [HUMAN: submission date]

---

Dear Editors,

We are pleased to submit our Article, "The geometry of knowing: epistemic
state representations in large language models," for consideration at
*Nature Computational Science*.

Large language models increasingly inform medical, legal, and scientific
decisions, yet they routinely fabricate content with the same confidence
they place on well-established facts. Whether these models maintain
internal representations that distinguish what they know from what they
are inventing has been an open question with direct implications for the
safe deployment of language models at scale.

Our study answers this question in the affirmative and, in doing so,
delivers three contributions that we believe fit the interests of your
readership. First, we present the first systematic geometric analysis of
epistemic-state representations across five open-weights language models
from four architectural families (Gemma 2 9B, Llama 3.1 8B, OLMo 3 7B,
Qwen 2.5 7B, and Mistral 7B v0.3), based on a 15-state taxonomy validated
by 1,500 contrastive vignette pairs and 1,910 science multiple-choice
items. Second, we show that the taxonomy is superseded by a simpler
low-dimensional structure that recurs across all five models: a dominant
confidence axis with a secondary, asymmetric self-versus-world sub-axis
(Fisher combined $p = 0.011$). Third, we demonstrate that these
representations are not epiphenomenal. Activation steering, targeted
patching along the confabulating direction, and ensemble scoring with
logprob confidence yield a confabulation detector achieving ROC-AUC of
0.89--0.92 and, in two of five models, rescue up to 32% of previously
confabulated answers without disrupting correct ones.

We anticipate that this work will be of broad interest to your readership
for three reasons. It provides a mechanistic, representation-level account
of a failure mode that has become a central concern for both foundational
research and real-world deployment. It illustrates how modest,
architecture-general computational methods (contrastive activation
extraction, low-dimensional projection, causal patching) can extract
generalisable structure from very different model families. And it opens
a practical path toward audit and correction of LLM epistemic state at
inference time, with implications for calibration, oversight, and
alignment.

The manuscript is 4,184 words in the main text (Introduction, Results,
Discussion), 130 words in the Abstract, and includes 6 main-text display
items and 20 supplementary figures. All code, extracted vectors, and
evaluation outputs will be publicly released at Zenodo (DOI to be minted
at acceptance) and on GitHub under an OSI-approved licence.

This work has not been published elsewhere and is not under consideration
at another journal. All authors have approved the submission and declare
[HUMAN: no competing interests / the following competing interests: ...].

We propose the following as academic editors and suggested reviewers, with
a brief note on the fit of each. We indicate at the bottom of the list
individuals who should be excluded from review because of a recent
collaborative relationship with the corresponding author.

We are grateful for your consideration.

Sincerely,

[HUMAN: corresponding author signature block]
