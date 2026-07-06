# Writing Style Guide: Jacob L. Steenwyk and Antonis Rokas

Based on detailed analysis of three published papers:
- Steenwyk et al. (2020) "ClipKIT" -- PLoS Biology
- Steenwyk et al. (2023) "Incongruence in the phylogenomics era" -- Nature Reviews Genetics
- Shen, Hittinger & Rokas (2017) "Contentious relationships in phylogenomic studies" -- Nature Ecology & Evolution

---

## 1. Sentence Structure

### Length and complexity
Steenwyk and Rokas favor **medium-to-long sentences** (typically 25-45 words), often with embedded clauses and parenthetical qualifications. Short, punchy sentences are rare but are deployed strategically for emphasis, usually at the start or end of a paragraph.

**Characteristic long sentence with embedded clauses:**
> "Phylogenomic studies have resolved countless branches of the tree of life, but remain strongly contradictory on certain, contentious relationships." (Shen et al. 2017, abstract)

> "Despite these successes, phylogenomic studies can sometimes support conflicting tree topologies, which suggests that certain branches of the tree of life are challenging to resolve, even with genome-scale data." (Steenwyk et al. 2023)

**Occasional short sentence for emphasis:**
> "Incongruence is an umbrella term that describes the inference of conflicting tree topologies." (Steenwyk et al. 2023)

### Rhythm pattern
The dominant rhythm is: **long establishing sentence -> medium qualifying sentence -> long evidence/detail sentence**. They rarely stack multiple short sentences in sequence. The prose reads as continuous, flowing argumentation rather than staccato points.

### Sentence openers
Sentences frequently begin with:
- **Concessive/contrastive clauses**: "However," "Although," "Despite," "In contrast,"
- **Temporal/procedural markers**: "Next," "To do so," "To address this," "Finally,"
- **Result clauses**: "We found that," "Examination of," "These results suggest that"
- **Noun phrase subjects** (no filler): "Phylogenomic studies have...", "The genomics revolution has...", "Coalescence-based species tree approaches..."

They almost never begin sentences with "It is" or "There are" -- they prefer concrete subjects.

---

## 2. Paragraph Structure

### Opening sentences
Paragraphs nearly always open with a **topic sentence that frames the problem, question, or goal** before delivering results or details. The first sentence of a paragraph anchors the reader's expectation.

**Problem-first openings:**
> "Current state-of-the-art MSA trimming strategies focus on the removal of highly divergent sites." (Steenwyk et al. 2020)

> "How are we then to interpret inferred relationships that rest on the presence of tiny amounts of data in phylogenomic studies?" (Shen et al. 2017)

> "Errors in multiple sequence alignment can result in inaccurate phylogenetic inferences and incongruence." (Steenwyk et al. 2023)

### Internal structure
Paragraphs follow a predictable architecture:
1. **Framing sentence** (states the issue or goal)
2. **Background/context** (1-2 sentences establishing what is known)
3. **Specific finding or argument** (the core contribution)
4. **Evidence or qualification** (data, citations, or caveats)

### Paragraph length
Paragraphs tend to be **moderately long** (5-10 sentences in review/discussion sections, 3-6 in results sections). Very short paragraphs (1-2 sentences) are avoided.

### Transitions between paragraphs
New paragraphs often begin by contrasting with or extending the previous paragraph's conclusion:
> "However, different phylogenomic analyses can sometimes strongly support branches that contradict one another." (Shen et al. 2017 -- follows a paragraph about high support values)

> "To address this need, we developed ClipKIT..." (Steenwyk et al. 2020 -- follows a paragraph about the problem)

---

## 3. Voice and Tone

### Active vs. passive
The writing uses a **mix of active and passive voice**, but leans active. The first person plural ("we") is used freely and without apology for describing the authors' own actions. Passive is used for general methodological descriptions or when the agent is unimportant.

**Active (dominant in results and discussion):**
> "We found that resolution in some of these 17 branches rests on a single gene or a few sites." (Shen et al. 2017)

> "We tested the accuracy and support of phylogenetic inferences using ClipKIT and other alignment trimming software." (Steenwyk et al. 2020)

> "We submit that quantifying the distribution of phylogenetic signal in phylogenomic data is essential." (Shen et al. 2017)

**Passive (used for methods and general statements):**
> "MSAs were trimmed using popular alignment trimming software." (Steenwyk et al. 2020)

> "Branch support for each internode was evaluated with 100 rapid bootstrapping replicates." (Shen et al. 2017)

### Level of formality
The tone is **formal but not stiff**. They avoid colloquialisms entirely but are not afraid of vivid, even dramatic phrasing when warranted:
> "tiny subsets of very large data matrices drive the resolution of specific internodes" (Shen et al. 2017)

> "The history of life abounds with examples of ancient evolutionary radiations." (Shen et al. 2017)

> "the quest to build the tree of life" (Steenwyk et al. 2020)

### Person
Always **first person plural "we"** for the authors' own work. Never "I" or "the authors." Third person is used for other researchers' work:
> "We found that the 14 strategies examined occupied distinct regions of feature space." (Steenwyk et al. 2020)

---

## 4. How They Describe Methods and Tools

### Problem-first pattern
They consistently **lead with the problem**, then present the solution. The problem is typically framed in 1-3 sentences, and the tool/method is introduced as a response to that problem.

**Canonical example:**
> "A previous analysis suggested that MSA trimming strategies often decreased the accuracy of phylogenetic inference, highlighting the need for new strategies. To address this need, we developed ClipKIT, an alignment trimming software that focuses on identifying and retaining parsimony-informative sites." (Steenwyk et al. 2020)

### Naming conventions
Software tools are introduced with their full name and a concise descriptor in the same sentence:
> "ClipKIT, an alignment trimming software" (Steenwyk et al. 2020)

> "the ASTRAL software" (Shen et al. 2017)

> "the CONSEL software (v. 0.20)" (Shen et al. 2017)

### Level of algorithmic detail
In methods papers, they provide **moderate algorithmic detail** -- enough to understand the logic but not full pseudocode in the main text (pseudocode may appear separately). They favor plain-English descriptions of what an algorithm does, supplemented by explicit parameter values:
> "Parsimony-informative sites are defined as sites that contain at least 2 character states that occur in at least 2 taxa." (Steenwyk et al. 2020)

> "Outlier genes were defined as those whose absolute DGLS values were greater than the upper whisker or smaller than the lower whisker of a boxplot." (Shen et al. 2017)

### Use of analogies
Analogies are **rare**. The writing is direct and literal. They rely on precise technical language rather than metaphor. The closest they come to figurative language is phrases like "the quest to build the tree of life" or "the stream of heredity makes phylogeny" (a quotation from Simpson).

---

## 5. How They Cite Literature

### Citation style
They heavily favor **parenthetical citations** over narrative citations. The ratio is approximately 8:1 parenthetical to narrative.

**Parenthetical (dominant):**
> "...which can give rise to convergent evolution that misleads phylogenetic inference17,32-35" (Shen et al. 2017)

> "...a recent study reported that doing so can worsen inference, underscoring the need for alternative alignment trimming strategies [7]." (Steenwyk et al. 2020)

> "...phylogenomics was later expanded to include phylogenetic inference using genome-scale data7." (Steenwyk et al. 2023)

**Narrative (used sparingly, typically for seminal/foundational work):**
> "George Gaylord Simpson1" -- used in an epigraph (Steenwyk et al. 2023)

### Citation density
Sentences frequently carry **2-5 citations**, sometimes more. Citation clusters are common, especially in review articles and introductions. Individual claims are backed by multiple references:
> "Phylogenetic approaches that use genome-scale data, or phylogenomics, have become the gold standard for understanding the evolution of lineages in the tree of life, a prerequisite for understanding the evolution of biological features2-5." (Steenwyk et al. 2023)

### How they reference their own prior work
They cite their own previous work in the same parenthetical style as others' work -- no special treatment. When building on prior findings, they use constructions like:
> "Previous work [4] identified 2 types of 'aberrant sites'" (Steenwyk et al. 2020)

> "...have previously been shown to be phylogenetically informative [8]" (Steenwyk et al. 2020)

---

## 6. Transitions Between Sections and Ideas

### Characteristic transition words/phrases
The following transitions appear repeatedly across all three papers:

**Contrast/concession:**
- "However," (extremely frequent -- appears dozens of times per paper)
- "In contrast,"
- "Although"
- "Despite"
- "Nonetheless" (rare but present)

**Addition/extension:**
- "Furthermore,"
- "Moreover,"
- "In addition,"
- "Similarly,"
- "Importantly,"

**Consequence/result:**
- "Thus,"
- "Therefore,"
- "These results suggest that"
- "Taken together,"
- "This suggests that"

**Enumeration/sequence:**
- "First," ... "Next," ... "Finally,"
- "To do so,"
- "Specifically,"
- "More specifically,"
- "Briefly,"

**Problem-to-solution bridge (their signature transition):**
- "To address this [critical/poorly understood] [question/need], we..."
- "To test whether..."
- "To examine..."
- "To investigate..."
- "To further illustrate how..."

### Section transitions
When moving between major sections, they often use a **bridge sentence** that connects the previous section's conclusion to the next section's topic:
> "Quantifying and visualizing the distribution of phylogenetic signal at the level of sites or genes would also be helpful for the identification of any sites or genes that might be exerting a disproportionate amount of influence on the resolution of a given contentious branch." (Shen et al. 2017 -- bridges from results into discussion)

---

## 7. Word Choice Patterns

### Favored words and phrases
These words and phrases appear with distinctive frequency:

- **"robust/robustly"** -- used to describe strong support, reliable methods, or dependable results
  > "ClipKIT-trimmed alignments are accurate, robust, and time saving." (Steenwyk et al. 2020)
  > "robustly placed the family Ascoideaceae" (Shen et al. 2017)

- **"contentious"** -- their go-to word for disputed phylogenetic relationships
  > "contentious branches," "contentious relationships," "contentious ones"

- **"ameliorate/amelioration"** -- used instead of "fix," "solve," or "reduce"
  > "long-branch attraction artefacts can sometimes be ameliorated by including taxa" (Steenwyk et al. 2023)
  > "ameliorate the contribution of hybridization to incongruence" (Steenwyk et al. 2023)

- **"exert/exerted"** -- for describing influence
  > "tiny amounts of data exert decisive influence" (Shen et al. 2017)
  > "exerting a disproportionate amount of influence" (Shen et al. 2017)

- **"stem from"** -- for describing origins/causes
  > "which can stem from erroneous inference of homology" (Steenwyk et al. 2020)
  > "Alignment errors can stem from errors in orthologue inference" (Steenwyk et al. 2023)

- **"irrespective of"** -- used instead of "regardless of"
  > "Irrespective of the underlying biological or analytical factors at play" (Shen et al. 2017)
  > "irrespective of how contentious they are" (Shen et al. 2017)

- **"genome-scale"** -- strongly preferred over "genomic-scale" or "genome-wide"
  > "genome-scale data," "genome-scale data matrices," "genome-scale approaches"

- **"phylogenomic data matrix/matrices"** -- their standard term (not "dataset" or "data set")

- **"the tree of life" / "ToL"** -- used as a framing device, often in opening/closing passages

- **"give rise to"** -- for describing causal processes
  > "can give rise to convergent evolution" (Shen et al. 2017)
  > "can give rise to gene histories that differ" (Shen et al. 2017)

- **"decisive"** -- used for strong effects
  > "exert decisive influence" (Shen et al. 2017)

- **"on par with"** -- for comparisons of equal performance
  > "was on par with no trimming" (Steenwyk et al. 2020)

- **"spurring"** -- for describing how findings drive further work
  > "spurring the development of models" (Steenwyk et al. 2023)

### Words they avoid
- They avoid casual language: no "a lot," "big," "basically," "pretty much"
- They avoid "we believe" -- instead they use "we submit," "it is our view," "we would argue"
- They avoid "prove" or "proven" -- instead using "suggest," "support," "indicate"
- They avoid first-person singular "I"
- They rarely use "significant" in a colloquial sense -- when used, it refers to statistical significance

---

## 8. How They Handle Criticism and Counterarguments

### Diplomatic hedging
They are measured and diplomatic when discussing limitations or alternative interpretations. They acknowledge uncertainty without undermining their own work:

> "There are two potential explanations for why this is so." (Shen et al. 2017 -- presents both possibilities evenhandedly)

> "Another, not mutually exclusive, explanation is that..." (Shen et al. 2017 -- classic hedge)

> "Of course, this does not mean that these branches will never be fully resolved, but rather that we are unable to do so with our current methodology and sampling of genes and taxa." (Shen et al. 2017)

### "We acknowledge" construction
They use explicit acknowledgment of limitations:
> "Although ClipKIT strategies performed well across empirical genome-scale and simulated datasets, we acknowledge that testing every possible evolutionary scenario is impossible." (Steenwyk et al. 2020)

### Framing disagreements as open questions
Rather than saying other approaches are wrong, they frame conflicts as unresolved:
> "Determining which approach is more appropriate for a phylogenomic data set is difficult." (Steenwyk et al. 2023)

> "Much of the controversy has centred around whether site-homogeneous (with gene partitioning) or site-heterogeneous models of sequence evolution are most appropriate." (Steenwyk et al. 2023)

### "We would argue" / "We submit" / "It is our view"
These are their preferred constructions for stating opinions:
> "It is our view that the branches of the ToL that exhibit this behaviour...should effectively be considered unresolved." (Shen et al. 2017)

> "we would argue that dissecting the distribution of support for each of the main alternative hypotheses is essential" (Shen et al. 2017)

---

## 9. Opening and Closing Patterns

### Introduction structure
Introductions follow a consistent pattern across all three papers:

1. **Grand framing statement** about the importance of the field (1-2 sentences)
2. **What the genomics revolution has enabled** (1-2 sentences)
3. **The "however" turn** -- what remains problematic (the gap)
4. **Concrete examples** of the problem (often with specific numbers: gene counts, taxa, amino acid sites)
5. **Statement of purpose** -- what the current paper does to address the gap

**Grand framing examples:**
> "A well-resolved tree of life (ToL) is essential for understanding life's history and the evolution of phenotypic diversity." (Shen et al. 2017)

> "Multiple sequence alignment (MSA) of a set of homologous sequences is an essential step of molecular phylogenetics, the science of inferring evolutionary relationships from molecular sequence data." (Steenwyk et al. 2020)

> "Phylogenetics aims to reconstruct the evolutionary histories of organisms, genes, traits or other biological features by examining the distribution of inherited characters." (Steenwyk et al. 2023)

**The "however" turn (present in every paper):**
> "However, different phylogenomic analyses can sometimes strongly support branches that contradict one another." (Shen et al. 2017)

> "Despite the overwhelming popularity of MSA trimming strategies, a recent study revealed that trimming often decreases, rather than increases, the accuracy of phylogenetic inference." (Steenwyk et al. 2020)

> "Despite these successes, phylogenomic studies can sometimes support conflicting tree topologies." (Steenwyk et al. 2023)

### Conclusion/Discussion structure
Conclusions tend to:
1. **Summarize the main finding** in one broad sentence
2. **Acknowledge remaining challenges**
3. **End with a forward-looking statement** that is optimistic but measured

**Forward-looking closings:**
> "We anticipate that ClipKIT will be useful for phylogenomic inference and the quest to build the tree of life." (Steenwyk et al. 2020)

> "These advances, together with ongoing work that tackles some of the greatest challenges in the field, will continue to improve our mapping and understanding of, as Simpson eloquently put it, 'The stream of heredity [that] makes phylogeny.'" (Steenwyk et al. 2023)

> "Clear demarcation of such unresolved branches would provide a more accurate account of the phylogenetic hypotheses supported by the available data." (Shen et al. 2017)

---

## 10. Distinctive Quirks

### Quantitative precision in prose
They routinely embed **precise numbers, percentages, and counts** directly in narrative sentences rather than relegating them to tables:
> "14.4% of the 6040_C12 gene alignment, 11.0% of Pro_ENSG00000158321 and 47.9% of BUSCOfEOG7W9S51 had high DSLS values (>0.5)" (Shen et al. 2017)

> "a 1,233-gene, 96-taxon phylogenomic data matrix (609,899 amino acid sites)" (Shen et al. 2017)

> "nearly 140,000 alignments" (Steenwyk et al. 2020)

### The "For example" deep dive
They frequently use extended, highly specific examples that include precise dataset dimensions (number of genes, taxa, sites). These examples are not brief illustrations; they are miniature case studies embedded in prose:
> "For example, concatenation analysis of a 1,233-gene, 96-taxon phylogenomic data matrix (609,899 amino acid sites) provided absolute clade support for the family Ascoideaceae as the closest relative of the families Phaffomycetaceae + Saccharomycodaceae + Saccharomycetaceae; in contrast, concatenation analysis of a 1,559-gene, 38-taxon phylogenomic data matrix (364,126 amino acid sites) robustly placed the family Ascoideaceae as sister to a broader clade..." (Shen et al. 2017)

### Parallel structure in lists
When listing multiple factors, methods, or findings, they use clean parallel constructions:
> "Biological factors, such as incomplete lineage sorting, horizontal gene transfer, hybridization, introgression, recombination and convergent molecular evolution, can lead to gene phylogenies that differ from the species tree." (Steenwyk et al. 2023)

### The "Remarkably" / "Interestingly" / "Importantly" signal words
These adverbs are used sparingly but deliberately to flag key findings:
> "Remarkably, we found that removal of the gene with the highest absolute DGLS value switched the ML tree's support from T1 to T2 in 3 branches." (Shen et al. 2017)

> "Interestingly, the neoavian and Ascoideaceae branches were sensitive both to the removal of the gene with the highest absolute DGLS value and to that of the site with the highest absolute DSLS value from every gene." (Shen et al. 2017)

> "Importantly, comparison of the proportions of strong, weak and all sites supporting T1 showed that this hypothesis received its highest support in all eight data matrices from the strong sites." (Shen et al. 2017)

### The "we anticipate" forward look
A signature closing move is the "we anticipate" statement -- modest, forward-looking, and practical:
> "We anticipate that ClipKIT will be useful for phylogenomic inference and the quest to build the tree of life." (Steenwyk et al. 2020)

> "We anticipate that this information will be helpful for alignment diagnostics, fine-tuning of trimming parameters, and other reasons." (Steenwyk et al. 2020)

### Semicolons connecting related examples
They use semicolons to connect closely related but distinct pieces of evidence or examples within a single sentence, often to show contrast:
> "the first step to understanding why different phylogenomic data matrices (or different analyses of the same data matrix) yield contradictory topologies is the precise quantification of the phylogenetic signal; identification of the genes or sites that gave rise to such conflict." (Shen et al. 2017)

### Epigraphs
The review article (Steenwyk et al. 2023) opens with a quotation from a historical figure (George Gaylord Simpson), demonstrating a taste for grounding contemporary work in intellectual history. This is a distinctive stylistic choice for a scientific review.

### Software development language
When describing computational tools, they use software engineering terminology naturally:
> "continuous integration (CI) pipeline," "97% code coverage," "highly modular, extensible, and reusable code" (Steenwyk et al. 2020)

This reflects a value system that treats software quality as a publishable contribution, not just infrastructure.

---

## Summary: The Steenwyk-Rokas Voice in a Nutshell

The Steenwyk-Rokas writing style is **precise, measured, and architecturally deliberate**. Prose is built around a consistent problem-solution framework: every section establishes what is known, identifies a gap or challenge, and then presents the authors' contribution. Sentences are medium-to-long, rich with embedded clauses and parenthetical data. The tone is formally academic but not dry -- they permit themselves phrases like "the quest to build the tree of life" and "the history of life abounds." They are generous with quantitative detail, embedding precise numbers into flowing narrative. They hedge diplomatically ("it is our view," "we would argue," "we submit") and avoid overclaiming. Citations are overwhelmingly parenthetical and appear in dense clusters. The word "however" is their most important structural tool, appearing at paragraph boundaries to pivot from established knowledge to open problems. Their most recognizable vocabulary includes "robust," "contentious," "ameliorate," "stem from," "genome-scale," "give rise to," and "irrespective of."

To write like Steenwyk and Rokas: open with a grand framing sentence about the importance of the topic; pivot with "However" to the unsolved problem; describe your contribution with "To address this [need/question], we..."; present results with precise quantitative detail; acknowledge limitations diplomatically; and close with a forward-looking "We anticipate" statement anchored to the broader field.
