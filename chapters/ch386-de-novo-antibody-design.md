# Chapter 386 - De Novo Antibody Design

- [The task](#the-task)
- [Two algorithmic families](#two-algorithmic-families)
- [Sequence-level and unified frameworks](#sequence-level-and-unified-frameworks)
- [Origin-1 as a worked example](#origin-1-as-a-worked-example)
- [What distinguishes the pipelines](#what-distinguishes-the-pipelines)
- [What the methods do not yet do](#what-the-methods-do-not-yet-do)

Epitope-conditioned generation replaces library screening: instead of selecting a binder from a repertoire and discovering where it binds, specify the epitope and generate CDRs predicted to engage it. The methods below are the ones with experimental validation as of late 2026. Ch. 387 treats what those validations actually establish.

## The task

Given an antigen structure, a set of epitope residues, and an antibody framework with specified CDR lengths, produce CDR sequences whose folded complex binds the specified epitope. The output is a panel of 10–10³ sequences, of which a small fraction will bind.

Every pipeline has the same three stages, and the division of labour between them differs more than the generative architectures do:

1. **Generation** — propose CDR backbones and/or sequences conditioned on the antigen and epitope.
2. **Scoring** — rank the proposals with a co-folding model and filters.
3. **Selection** — pick the panel that goes to the wet lab.

The large-scale benchmark in Ch. 387 found that selection and filtering choices were "often as important as [the generative] models in determining the final success rate", which is the single most useful empirical statement available about this field.

## Two algorithmic families

**Hallucination (gradient-based optimization through a structure predictor).** Initialize a sequence, predict the complex, define a loss on interface confidence, backpropagate to the sequence logits, iterate. The structure predictor is both generator and oracle.

- **BindCraft2** — AlphaFold2-Multimer hallucination on the CDRs, ProteinMPNN redesign, AF2-Multimer refold, nine acceptance gates, ranked by ipDAE.
- **Germinal** (Vázquez Torres et al., bioRxiv 2025.09.19.677421) — AF2-Multimer hallucination with an IgLM sequence-likelihood term, AbMPNN redesign, an 11-term filter on a Protenix cofold, ranked by ipTM. OpenGerminal is an open reimplementation.
- **mBER** — AF2-Multimer hallucination with an ESM2 prior, gated on ipTM ≥ 0.75 and pLDDT ≥ 0.70.
- **ESMFold2 design models** — hallucination through the model's own trunk with a pLM pseudo-perplexity term.

Hallucination is compute-hungry: reported campaigns consume 10³–10⁴ GPU-hours, and the published ESMFold2 campaigns used 1,800–7,700. The failure mode is adversarial exploitation of the oracle — gradient descent finds sequences the predictor is confident about rather than sequences that bind, which is why every hallucination pipeline adds a language-model prior or an inverse-folding redesign step to pull outputs back toward plausible sequence space.

**Diffusion / flow matching.** Generate CDR backbone (and sometimes sequence) by a learned denoising process conditioned on the antigen and epitope, then design or refine the sequence.

- **IgDiff** (Exscientia, arXiv:2405.07622) — SE(3) diffusion on antibody variable domains, extended from a general protein backbone diffusion framework to multiple chains. The first antibody-specific backbone diffusion model with experimental follow-up.
- **RFantibody / RFdiffusion for antibodies** (Bennett et al., *Nature* 2025, doi:10.1038/s41586-025-09721-5) — RFdiffusion backbone generation with an antibody-specific fine-tune, ProteinMPNN sequence design, RoseTTAFold2 filtering. AbGround's survey of the field puts its reported VHH hit rates at 0–2% across tested targets.
- **BoltzGen** — all-atom diffusion of the CDR backbone on a fixed framework, inverse folding for sequence, Boltz-2 cofold scoring, with a flexible binding-site specification language. Open-source.
- **RFD4-Proteina** — all-atom flow matching of CDR backbone and sequence jointly.
- **AbsciDiff** (within Origin-1) — diffusion fine-tuned from Boltz-1 for epitope-conditioned antibody design, with antibody- and docking-specific feature masking and template support.

Diffusion models generate much larger pools for the same compute (median ~24,500 designs per target for BoltzGen in the controlled benchmark, against 10²–10³ for hallucination methods) and produce sequences closer to the natural distribution, which shows up as better expression — 2% of BoltzGen designs captured below 50 RU on SPR against 21–26% for hallucination methods.

## Sequence-level and unified frameworks

**IgCraft** — a generative framework over paired antibody sequence space, unifying several design tasks (unconditional generation, CDR infilling, inverse folding, humanization) in a single model rather than a task-specific one.

**JAM / JAM-2** (Nabla Bio) — joint atomic modelling of antibody–antigen complexes, reported for VHH and scFv formats with drug-like property constraints.

**Chai-2** (Chai Discovery, bioRxiv 2025.07.05.663018) — reported zero-shot antibody and nanobody design with double-digit per-design hit rates from panels small enough to fit a 24-well plate. The claim is the most prominent in the field and the one most in need of the caveats in Ch. 387, specifically the avidity confound: the controlled benchmark's reanalysis found that approximately half of the targets reported in both Chai-2 and BoltzGen's low-homology set appear confounded by Fc- or GST-tag-driven dimerization of the soluble analyte.

**Origin-1** (Absci, bioRxiv 2026.01.14.699389) — the most thoroughly documented pipeline, and the only one validated against epitopes with *no* prior complex structure. Architecture: AbsciDiff (epitope-conditioned all-atom structure generation) → IgDesign2 (paired CDR sequence design, integrating paired language-model representations with geometric encoding) → AbsciBind (a co-folding-based scoring protocol built because standard folding-model confidence metrics perform poorly on antibody–antigen complexes).

**OFAntibody** (arXiv:2610.09548) — a unified framework extending epitope-conditioned design beyond monospecific antibodies to bispecific formats.

**sdAbs-LLM** and related compact generative LLMs — single-domain antibody generation with agentic evaluation loops, at much smaller parameter counts.

**Latent-X3** (Latent Labs) and **Promera-2** (Divergence Labs) — commercial pipelines; Promera-2 was the top performer on target coverage in the controlled benchmark of Ch. 387.

## Origin-1 as a worked example

The design problem Origin-1 set itself is the strictest published: ten human targets with **no antibody–antigen or protein–protein complex structures in the PDB**, and ≤60% sequence identity (by MMseqs2) to any protein with a solved complex. "Zero-prior epitopes" means the model had to select plausible binding-site residues itself, from surface geometry and chemistry, rather than being handed them from a known interface.

Procedure:

- **Epitope selection.** Manual, from literature and surface analysis: solvent-accessible regions with curvature (knobs and holes), hydrophobic patches surrounded by hydrophilic residues, structured rather than disordered regions. For IL36RA, the epitope was derived by mapping a small-molecule antagonist pocket from the homolog IL36γ (PDB 6P9E) onto IL36RA by structural homology.
- **Design specification.** Four clinical frameworks (trastuzumab, relatlimab, dupilumab, sotrovimab) with diverse germlines; HCDR3, LCDR1 and LCDR3 lengths sampled from empirical distributions; epitope residues subsampled to 45–90% of the identified set at inference, representing uncertainty in epitope identification and encouraging diverse binding modes. 3,360 design specifications per target.
- **Search.** Three stages — wide structure search, deep structure search, sequence search — concentrating compute on the most promising specifications.
- **Validation cascade.** SPR primary screen → BLI confirmation → analytical SEC complexation → developability panel (SEC-HPLC, NR-CGE, nanoDSF, DLS, HIC-HPLC, polyreactivity ELISA, AC-SINS) → cryo-EM → functional assay. Designs were counter-screened against two unrelated proteins (TL1A, PRLR) for polyspecificity, and each antigen against unintended designs for stickiness.

Results, with the denominators:

- **Fewer than 100 designs tested per target.** Hits on 4 of 10 targets: COL6A3 (3 SPR hits), AZGP1 (4), CHI3L2 (1), IL36RA (1). No hits on FOLR1, FOLR2, CLEC4A, AMBP, ALCAM or KLK1.
- **Cryo-EM confirmed atomic accuracy** on three complexes: COL6A3 (DockQ 0.83, interface RMSD 0.96 Å), AZGP1 (DockQ 0.91, interface RMSD 0.49 Å), IL36RA (DockQ 0.87, interface RMSD 0.78 Å), at 3.0–3.3 Å resolution. Per-CDR all-atom RMSDs were 0.37–1.49 Å.
- **Affinity maturation rescued weak hits.** The CHI3L2 and IL36RA primary hits bound at K_D > 2 μM and failed BLI confirmation. One round of single-mutant libraries scored by AbsciBind improved affinity 4-fold (CHI3L2) and 68-fold (IL36RA); a second round combining beneficial singles produced 14 sub-nanomolar IL36RA binders and 3 sub-nanomolar COL6A3 binders.
- **Function.** The IL36RA parent was non-functional; affinity-matured variants antagonized IL36RA in a HEK-Blue reporter with potency tracking affinity, best EC₅₀ 12.3 nM, confirmed in mouse cells via a CT-26/CCL2 assay after establishing human/mouse cross-reactivity (>90% epitope identity across the orthologues).
- **Humanness.** AbsciGen sequences scored significantly higher on OASis percentile than RFantibody sequences, attributed to IgDesign2's fine-tuning on antibody–antigen complexes where ProteinMPNN has none.

The authors state plainly that their zero-shot hit rate — at most 4 from ~100 designs per target — was **lower than rates reported by others**, and locate the reason in the difficulty of the design challenge (zero-prior epitopes) and the stringency of the hit definition (multiple orthogonal assays plus specificity counter-screens). That trade-off between reported hit rate and what a hit means is the subject of Ch. 387.

## What distinguishes the pipelines

Not the generative architecture. In the controlled benchmark, hallucination and diffusion methods both appear at the top and the bottom of the ranking. What correlates with success:

- **Oracle quality.** The scoring model used for selection. Origin-1 built AbsciBind specifically because off-the-shelf folding confidence fails on antibody–antigen complexes; Germinal uses Protenix-v1; BoltzGen uses Boltz-2. The benchmark found Mol-1 ipTM calibration varied by method — 73% binding in the top ipTM bin for BindCraft2 against 30% for ESMFold2 — meaning the same confidence number means different things depending on which generator produced the design.
- **Filter stringency, and whether it is right.** BindCraft2 achieved 22/24 hits on LAG-3 among designs where *none* passed its own nine acceptance gates. Filters calibrated on one target class discard binders on another.
- **Framework and CDR-length handling.** Methods differ in whether lengths are fixed, sampled, or generated, and the benchmark showed panel selection skews framework usage heavily relative to the design pool.
- **Epitope specification.** Providing the epitope raises hit rates substantially. Origin-1's zero-prior setting is the hardest configuration and is the one that matters for novel targets.

## What the methods do not yet do

- **Epitope-diverse panels.** The controlled benchmark found epitope diversity low among both selected panels and binders. A panel of 24 designs that all bind the same face is not a discovery campaign.
- **Affinity.** Median apparent K_D of 310 nM across 178 binders in the benchmark; only 4 of 17 targets yielded a hit below 10 nM. De novo design currently produces starting points requiring maturation, not candidates.
- **Specificity by design.** Most pipelines score for binding, not against binding to anything else. Origin-1's counter-screening is the exception, and it is a wet-lab step rather than a computational one.
- **Developability jointly.** Expression, aggregation and polyreactivity are assessed after design in most pipelines. BoltzProt-1 and p-IgGen are explicit attempts to fold developability into generation.
- **Formats beyond VHH and IgG.** OFAntibody reaching bispecifics is recent; the constant regions, linkers and chain pairing of Ch. 383 are outside almost every model's scope.
