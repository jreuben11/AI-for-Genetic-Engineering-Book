# Chapter 511 - AI Scientists in Biology

- [What the systems do](#what-the-systems-do)
- [What they have found](#what-they-have-found)
- [Accuracy, and where it fails](#accuracy-and-where-it-fails)
- [Whether they can choose what to work on](#whether-they-can-choose-what-to-work-on)
- [The epistemics](#the-epistemics)

An AI scientist is a system that chooses what to investigate, investigates it, and reports a finding. The agentic components exist and have been benchmarked (Ch. 464 to Ch. 468); the question this chapter addresses is narrower and harder to answer than whether the components work: what has such a system actually discovered, how would anyone know, and what kind of knowledge is a machine-generated biological claim.

## What the systems do

The deployed architecture is consistent across systems. A planner maintains an objective; data-analysis agents write and run code against supplied datasets; literature agents read papers; a shared state carries findings between them across cycles; and a report is produced with claims linked to their supporting code or citations.

`Kosmos` (Mitchener et al., arXiv:2511.02824, Edison Scientific with academic collaborators) is the most thoroughly reported instance and its scale is documented precisely: runs of up to 12 hours and 200 agent rollouts, averaging 42,000 lines of executed code across 166 data-analysis rollouts and 1,500 full-length papers across 36 literature rollouts, producing three to four reports per run in which every statement and figure is cited to the originating notebook or primary source. The design's stated innovation is a structured world model that keeps the system coherent across hundreds of rollouts, which the authors identify as the limitation of prior agents — depth of findings bounded by how many actions a system can take before losing the thread.

Other systems occupy adjacent positions. Google's Co-Scientist generates and ranks hypotheses with real-world validation reported across several domains (arXiv:2608.26701). Closed-loop robot scientists couple the reasoning to physical execution (bioRxiv 10.64898/2026.09.11.751076; `GENIE` for autonomous microscopy, bioRxiv 10.64898/2026.10.12.758370). Domain-specific systems target drug discovery (`El Agente Fármaco`, arXiv:2611.03832), rare cell-state discovery with verification gating (bioRxiv 10.64898/2026.12.03.770868), and anomaly detection over public datasets at scale (bioRxiv 10.64898/2026.12.17.774882). `DiscoveryAgent` addresses the control problem — balancing autonomous investigation against a scientist's ability to inspect and redirect it (arXiv:2611.21950).

## What they have found

`Kosmos`'s seven reported case studies are the most useful evidence available because they are stratified by what kind of claim each is, and the stratification matters more than the count.

**Reproducing known results with access.** Reproducing an unpublished finding on cooling-induced neuroprotection, identifying nucleotide-salvage pathway activation as the dominant altered pathway with effect sizes and directions nearly identical to the human study.

**Reproducing known results without access.** Independently concluding from connectomics data that neuronal degree and synapse counts are best described by log-normal rather than power-law or random distributions, and identifying power-law scaling between those metrics — reproducing a preprint not accessed at runtime.

**Adding support to an existing result.** Corroborating thermal annealing humidity as a controlling factor in perovskite solar-cell performance and additionally finding a previously unreported linear decrease in short-circuit current density with rising solvent partial pressure, subsequently validated by the human researchers.

**Developing a method.** Constructing a segmented-regression approach to locate the timing of events along a disease continuum, applying it to Alzheimer's proteomics to find a breakpoint for extracellular-matrix protein decline along a tau-accumulation pseudotime axis, with bootstrap and sliding-window validation and replication in an independent transcriptomic dataset. Separately, devising a mechanistic ranking score for prioritizing causal mechanisms from GWAS data without being asked to.

**Finding something the original researchers did not.** In aging transcriptomics, an age-related downregulation of phospholipid flippases in vulnerable entorhinal cortex neurons alongside upregulation of phosphatidylserine-sensing phagocytic genes in microglia, suggesting a mechanism for targeted removal of vulnerable neurons, validated in both mouse and human datasets.

The last category is the one the phrase "independently discovered" should be reserved for, and there is one clear instance in seven, obtained from a dataset the humans had already analysed. That is a real result and it is not the claim that these systems make discoveries at scale.

## Accuracy, and where it fails

The accuracy figures are the chapter's most transferable finding. Independent expert evaluators assessed 102 statements from `Kosmos` reports without access to the system's own citations: 79.4% accurate overall, broken down as 85.5% for statements grounded in data analysis, 82.1% for statements grounded in literature review, and **57.9% for interpretation statements**.

The gradient is the result. Execution and retrieval are reliable; synthesis is close to a coin flip. The authors attribute this to the system conflating statistical significance with scientific value — which is the failure mode Ch. 471 is about, appearing in a system that has no mechanism for the judgement that chapter describes. A report in which four of five analytical statements are correct and two of five interpretations are wrong requires a reader who can tell which is which, so the human verification step is not a formality.

Efficiency claims should be read with that in mind. The internal estimate of about 4.1 expert-months of research per run comes from tallying papers and notebooks at assumed human rates; collaborating groups independently estimated that a 20-cycle run achieved findings equivalent to about 6.14 months of their own lab's time, with both the equivalent time and the count of valuable findings scaling linearly with cycles. These are estimates of substituted effort, not of substituted judgement, and the 57.9% interpretation accuracy is what determines how much judgement must be re-supplied.

The acknowledged constraints are specific and worth keeping in view: difficulty with raw data such as images and sequencing files, a 5 GB dataset limit, no autonomous access to external public data, stochasticity between runs, no intermediate points at which a scientist can redirect the work, and the human evaluation of novelty and significance remaining the throughput bottleneck.

## Whether they can choose what to work on

Autonomy at the level of problem selection is distinct from autonomy at the level of execution, and the second is largely solved while the first is barely posed. A position paper argues directly that agentic AI scientists are not built for autonomous scientific discovery — that they function well as co-scientists and that the architecture does not support the thing the name claims (arXiv:2605.08956). Empirical work on how human scientists search the research landscape frames the missing capability as a choice problem: what should an AI scientist choose to work on, given that exploration strategy rather than execution speed determines impact (arXiv:2612.17801).

A related measurement bears on the interpretation failure above. Expert scientists weigh findings that differ in both statistical reliability and epistemic relevance; asking whether language models know what compelling scientific evidence looks like tests exactly the capability that the 57.9% figure suggests is missing (arXiv:2610.41015). If a system cannot rank evidence by how much it should move a belief, it cannot choose what to investigate next on any principle other than what is computable from the data in front of it — which is why these systems produce many findings of which some are valuable, rather than few findings selected for value.

## The epistemics

A machine-generated biological claim differs from a human one in ways that change how it should be handled.

**Traceability is better.** Every statement linked to the notebook that produced it or the paper that supports it is a stronger provenance guarantee than a conventional methods section, and it is checkable mechanically. This is a genuine epistemic improvement and the clearest argument for the format.

**Multiplicity is worse.** A system that executes 42,000 lines of analysis over one dataset and reports the findings that survive has performed an enormous, unreported multiple comparison. The selection happened; the correction did not. Nothing about agentic analysis changes the statistics of Ch. 471 — if anything the degrees of freedom are larger, because the analysis plan was generated adaptively from the data.

**Prospective design is absent.** The strongest evidence design available is pre-registration followed by measurement (Ch. 471). An agent that explores a fixed dataset is doing retrospective analysis by construction, however many hypotheses it generates. A closed-loop robot scientist escapes this, and that is the architectural reason to care about physical execution rather than merely a convenience.

**Validation is the rate limit.** Every one of `Kosmos`'s case studies was validated by humans re-running analyses, comparing to original studies, or testing in independent datasets. The system compresses the generation of candidate findings and does not compress their validation, so the field's throughput becomes bounded by wet-lab and expert-review capacity — which is the same bottleneck Ch. 513 identifies as structural.

**Reproducibility is a new kind of problem.** Run-to-run stochasticity means two runs on the same data produce different reports. In software this is a bug; in a discovery system it is closer to two labs reaching different conclusions, except that the variation is not attributable to any decision anyone made. Reporting the operating point — model, seed, cycles, tool versions — is the minimum, and it is the same requirement the virtual-cell stability result imposes (Ch. 508).

The defensible summary is that these systems are productive analysts with poor scientific taste, and that the measured gap between their execution accuracy and their interpretation accuracy is the quantitative form of that statement. Whether taste is a capability that scales with the same methods that produced the execution accuracy is the open question, and nothing in the current evidence answers it.
