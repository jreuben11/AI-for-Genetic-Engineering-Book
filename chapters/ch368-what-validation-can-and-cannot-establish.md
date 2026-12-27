# Chapter 368 - What Validation Can and Cannot Establish

- [The division of labour](#the-division-of-labour)
- [Translational-potential prediction](#translational-potential-prediction)
- [The model-organism gap](#the-model-organism-gap)
- [What a target package should carry before capital is committed](#what-a-target-package-should-carry-before-capital-is-committed)
- [Honest framing of a computational contribution](#honest-framing-of-a-computational-contribution)

## The division of labour

Computational target discovery ranks thousands of candidate proteins by aggregated evidence weight in hours rather than the months a manual review of the same literature would take. That is the measured contribution, and it is real: breadth, speed and consistency across a space no team reads in full.

What decides whether a target is right remains human genetics and bench experiments. The reason is not that models are poor but that the models' features are entirely downstream of those experiments. A knowledge-graph model trained on Open Targets, GO, Reactome and the literature cannot produce evidence; it reweights evidence. When a target-prioritization output is novel, it is novel in the sense that no human had combined those particular pieces of existing evidence — which is valuable, and is not the same as new evidence.

The operative consequence: prioritization output has value proportional to downstream validation throughput. An organization that can run 20 CRISPR validation arms per year is served by a method evaluated at top-20 precision, not by one reporting top-200 precision of 14% (Ch. 364).

## Translational-potential prediction

A distinct and harder prediction task: given a target–indication pair, will efficacy in the model system transfer to humans? Approaches in use:

- **Cross-species conservation of the mechanism.** Binding-site identity between human and the efficacy species, pathway conservation, and whether the species' phenotype depends on the same downstream node. Sequence identity over the whole protein is close to useless here; identity at the ligand-contacting residues and conservation of the regulatory architecture are what matter.
- **Expression-based model fidelity.** Correlating the model system's transcriptome with human diseased tissue. The Human Cell Atlas and disease-specific single-cell atlases make this computable. Low correlation is strong negative evidence; high correlation is weak positive evidence, because transcriptional similarity does not establish that the causal mechanism is shared.
- **Human-evidence-conditioned forecasting.** Models trained to predict phase transitions from the evidence profile, of which GATher is one and PRIORITI-class LLM-rationale methods are another. These are at AUC 0.7–0.8 for efficacy outcomes under temporal holdout. An AUC of 0.8 is a useful triage signal and not a decision rule: at a 10% base rate of success, a classifier at AUC 0.8 operating at 50% sensitivity has a positive predictive value in the region of 20–30%, which changes resource allocation and does not settle a nomination.

## The model-organism gap

The systematic reasons preclinical efficacy does not transfer, in rough order of magnitude of contribution:

**The disease model is not the disease.** Most models reproduce a phenotype, not an aetiology. Transgenic APP/PS1 mice overproduce Aβ from a promoter at non-physiological levels; they are models of amyloid overproduction, which is what BACE1 inhibitors are good at reversing, and are not models of sporadic Alzheimer's disease. Xenografts of immortalized lines in immunodeficient mice lack the immune compartment, the stroma and the clonal heterogeneity that determine clinical response. Collagen-induced arthritis is an acute, synchronized, antigen-driven inflammation; rheumatoid arthritis is chronic and asynchronous.

**Timing.** Preclinical dosing almost always begins at or before disease induction. Patients present years into the process. A target on the initiation pathway and a target on the progression pathway are different targets, and prophylactic efficacy in a model is evidence for the former.

**Species pharmacology.** Different receptor affinity, different metabolism, different target expression, different compensatory pathways. Mouse and human immune systems differ in neutrophil fraction, TLR repertoire, Fcγ receptor complement, and NK biology; the TGN1412 anti-CD28 superagonist case — cytokine storm in all six first-in-human volunteers at 1/500 of the dose that was safe in cynomolgus macaques — traced to loss of CD28 expression on macaque effector memory T cells, a species difference in a single cell population.

**Endpoint mismatch.** Tumour volume reduction in a flank xenograft and overall survival in metastatic disease are different quantities. HbA1c and cardiovascular mortality are different quantities. The further the preclinical endpoint from the registrable one, the more inferential steps are unsupported.

**Publication and design bias.** The preclinical literature is overwhelmingly positive, under-powered, rarely randomized and rarely blinded. Systematic reviews of animal stroke studies found that randomization and blinding were reported in a minority of publications and that effect sizes were substantially larger in studies lacking them; the ARRIVE guidelines exist because of this, and adherence remains partial. Treat any single-laboratory preclinical efficacy result as a hypothesis.

## What a target package should carry before capital is committed

Restating Ch. 362's list as an evidential checklist, with the quality bar for each item:

| Element | Minimum acceptable evidence | Common substitute that is not acceptable |
|---|---|---|
| Causal direction | allelic series, or *cis*-MR with colocalization, or human LOF phenotype | GWAS association, correlation with disease severity |
| Required modulation depth | graded depletion experiment identifying the threshold | binary knockout phenotype |
| Perturbation fidelity | ≥2 orthogonal modalities with a rescue arm | single shRNA, single sgRNA set |
| Human relevance of the model | shared causal mechanism argued step by step | transcriptional similarity, phenotypic similarity |
| Tractability | experimental ligand, or ensemble pocket prediction with stated $p_{\text{open}}$ | apo-structure druggability score |
| Safety hypothesis | human LOF phenotypes, organ expression at protein level, named anti-targets | "no essentiality in DepMap" |
| Target-engagement biomarker | measurable in humans, on the causal path | downstream pharmacodynamic marker of uncertain causality |
| Falsification experiment | named, costed, executable before Phase III | none |

The last row is the one that most distinguishes programmes that fail cheaply from programmes that fail expensively. A hypothesis whose first genuine test is a Phase III readout has been constructed, not validated.

## Honest framing of a computational contribution

When a programme's target came from a computational prioritization, the write-up should state four things, because they are what a reader needs to assess the claim and are routinely omitted:

1. **The candidate space.** How many genes were scored, and on what features.
2. **The evidence the model reweighted.** Which experiments produced those features, with citations. A target "found by AI" whose features are a 2019 GWAS and a 2021 CRISPR screen was found by those studies and ranked by the model.
3. **The counterfactual.** Whether the target would have been reached by the degree-ranked baseline, the Open Targets association score, or a domain expert reading the same primary literature. These baselines are strong and are rarely reported.
4. **The validation that followed.** Which orthogonal experiments were run after the ranking, and what they showed. This is the step that converts a ranking into a target, and it is the step for which the model gets no credit.

Stated this way, the contribution is accurate and still substantial: systematic coverage of a space nobody reads exhaustively, consistent application of criteria that human review applies unevenly, and explicit scoring that can be audited. Stated as discovery, it invites the question of which experiment was replaced, and the answer is usually none.
