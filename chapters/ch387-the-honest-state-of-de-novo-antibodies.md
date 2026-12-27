# Chapter 387 - The Honest State of De Novo Antibodies

- [Why published hit rates are not comparable](#why-published-hit-rates-are-not-comparable)
- [The controlled benchmark](#the-controlled-benchmark)
- [Independent reassessment of published binders](#independent-reassessment-of-published-binders)
- [Structural accuracy does not imply function](#structural-accuracy-does-not-imply-function)
- [What a reported success rate must specify](#what-a-reported-success-rate-must-specify)
- [The defensible summary](#the-defensible-summary)

## Why published hit rates are not comparable

Reported per-design hit rates in de novo antibody design span roughly 0% to 20%, and the spread is dominated by methodology rather than by method quality. The confounds, as enumerated by the first controlled experimental comparison (Sledzieski et al., Divergence Labs and Benchling, bioRxiv 2026.12.17.774732):

1. **Targets, formats and frameworks.** Methods are validated on different, typically small target sets, in different formats (VHH versus scFv versus IgG), with different frameworks and different treatment of CDR lengths.
2. **Computational budget.** Hit rate rises with design-pool size, and budgets vary by orders of magnitude — the ESMFold2 campaigns reported 1,800–7,700 GPU-hours. Accounting for compute is not common practice.
3. **Experimental technique and budget.** Direct SPR/BLI on every design, a pooled prescreen followed by BLI on survivors, and pooled screening alone give very different effective panel sizes and therefore different denominators.
4. **Hit calling.** The rule used to classify an ambiguous sensorgram changes the reported rate, and vendors apply such rules inconsistently.
5. **Avidity.** Many commercial antigen reagents are Fc- or GST-tagged, and both tags dimerize. Used as the soluble analyte, a dimeric antigen over a surface of captured binders produces avidity-enhanced apparent binding that is not monovalent affinity. The benchmark's reanalysis found that **approximately half of the targets reported in Chai-2 and in BoltzGen's low-homology set appear confounded by avidity**. Natively oligomerizing targets produce the same artefact.

A reported hit rate that does not specify targets, epitope novelty, attempts per target, assay, hit-calling rule and reagent valency cannot be compared with any other reported hit rate.

## The controlled benchmark

Six open-source methods designing nanobodies against 17 therapeutic targets (TGF-α, IGF-1, IL-13, GM-CSF, FGF-1, IL-20, IL-1β, IL-18, IFN-α2, IL7RA, PD-L1, CD33, mesothelin, TrkA, LAG-3, CSF1R, DLL4), with the confounds controlled: 15 shared VHH frameworks drawn from clinical nanobody therapeutics with fixed CDR lengths, 192 H100 GPU-hours per method per target, 24 designs tested per method per target, one vendor (GenScript), one assay (SPR on a Carterra LSA at a single 1,000 nM antigen concentration), one hit-calling rule, and targets screened to avoid avidity risk.

Of **2,445 designs, 178 bound**, with a median apparent K_D of **310 nM**.

| Method | Sample success | Target success |
|---|---|---|
| BindCraft2 | 56/405 (13.8%) | 12/17 |
| Promera-2 | 55/408 (13.5%) | 15/17 |
| ESMFold2 | 29/408 (7.1%) | 9/17 |
| mBER | 24/408 (5.9%) | 4/17 |
| Germinal | 5/408 (1.2%); 5/152 (3.3%) among gate-passing | 3/17 |
| BoltzGen | 9/408 (2.2%) | 1/17 |

Binders occurred in 44 of 102 method–target pairs (43.1%), covering all 17 targets and all six methods.

Findings that change how results should be read:

**Success concentrates on a few targets.** Per-target rates ranged from 0.7% (TGF-α, TrkA) to 21.5% (LAG-3). Within methods: 22 of BindCraft2's 56 binders were against LAG-3, 17 of Promera-2's 55 against PD-L1, 15 of mBER's 24 against IGF-1. A two-target validation can therefore report almost any hit rate depending on which two targets are chosen.

**Affinities are modest.** Only 4 of 17 targets yielded a hit with apparent K_D below 10 nM. Germinal's five binders were all above 1 μM. Most binders would need maturation before being therapeutic starting points.

**Epitope diversity is low.** No epitope was specified to any method, and the selected panels and the binders covered relatively few epitopes.

**Filters can be wrong.** BindCraft2 hit 22/24 on LAG-3 among designs where *none* passed its own nine-term acceptance gate. Germinal's 11-term gate passed no tested design at all, so its panels were backfilled by ipTM.

**Vendor reproducibility is imperfect.** Repeating the PD-L1 measurements at a second vendor gave Pearson correlation 0.50 on endpoint responses across 120 shared designs; an optimized cutoff reproduced 14 of 17 binder calls (Jaccard 0.70).

The benchmark's own limitations, stated by its authors: single-concentration affinity estimates, no specificity testing against unrelated antigens, second-vendor replication on one target only, no measurement of expression yield or stability, Germinal runs under-resourced on several targets, comparison of full pipelines rather than generative models alone, and no closed-source methods included (licensing).

## Independent reassessment of published binders

AbGround (Zhang et al., Shanghai Jiao Tong University and Spiritein, bioRxiv 2026.11.30.770269) took the complementary approach: re-measure previously published designs.

**Of 124 published AI-designed VHHs selected for reassessment, 46 (37.1%) yielded a fitted K_D under common assay conditions.** Among those 46, **21 also showed nonspecific signals in the initial single-concentration screen**, in some cases with the nonspecific response exceeding the on-target response even where curve fitting returned a nanomolar estimate. Several were flagged for higher-order species or insufficient purity.

Agreement with published affinities was mixed: of 46 paired measurements, 18 were within threefold of the reported K_D and 14 differed by more than tenfold in either direction. One CCL2-directed VHH reported at 0.25 nM fitted at 217 nM in the reassessment (with higher-order species detected, which complicates the comparison). Recovery differed by target within a single method: all four published BoltzGen designs against IL-7Rα yielded fitted affinities; none of three against InsulinR did.

The denominator includes designs where purification or reagent availability precluded a quantitative result, so 37.1% is a lower bound on reproducibility rather than a falsification rate. The authors' framing is the right one: **reporting which samples could be evaluated is itself part of the result.**

AbGround's prospective arm is equally informative. Against IL-7Rα, 221 computationally shortlisted candidates across 12 structure-generation × sequence-design combinations: 219 (99.1%) gave soluble purified protein, **9 (4.1%) showed quantifiable binding** at K_D 8.8–37.6 nM. Eight of the nine came from two workflows pairing BoltzGen backbones with ProteinMPNN (4/20) or SolubleMPNN (4/20); the native BoltzGen workflow yielded none of 20. Against PD-L1, **none of 105 shortlisted candidates yielded a reportable K_D**.

Two further results:

- **Kinetics differ from references.** Across 173 published kinetic records for PD-L1 and IL-7Rα (157 AI-designed, 16 patent-derived), AI-designed binders showed a lower median association rate and a higher median dissociation rate than patent-derived molecules, with overlapping distributions. Equal K_D can conceal very different k_on/k_off, with different implications for target engagement duration. Formats, assay conditions and prior optimization differ across the pooled records, so this is suggestive rather than attributable to design origin.
- **Most compute goes to selection, not generation.** In the IL-7Rα campaign, backbone generation and sequence design accounted for 12.4% of estimated computational expenditure; screening and structural verification accounted for 87.6%.

## Structural accuracy does not imply function

A designed molecule can match its computational model closely and still be a poor binder. The de novo LGR5 VHH campaign (bioRxiv 2025.12.02.691880) is the clearest documented case where the structural prediction was essentially correct and the functional outcome was not: a 3.19 Å cryo-EM structure confirmed the designed VHH bound the intended R-spondin-binding epitope in a single pose, with the apo VHH matching the model at 0.5 Å overall RMSD and each CDR below 2 Å (CDR-H3 deviating most, 1.51 Å) — while the three purified leads had K_D values between roughly 100 nM and 1 μM, obtained only after three rounds of yeast-surface-display screening. The authors' conclusion is the general lesson: computational models can produce designs that are "structurally sound yet functionally inadequate", and metrics such as ipTM were insufficient for prioritizing functional interfaces.

The corollary runs the other way too. Origin-1's cryo-EM structures (DockQ 0.83–0.91, interface RMSD 0.49–0.96 Å; Ch. 386) demonstrate that epitope-conditioned all-atom generation can place CDRs with genuine atomic accuracy. Both facts hold: the models can be right about structure, and being right about structure is not sufficient.

## What a reported success rate must specify

To mean anything, a de novo antibody design result must state:

1. **Targets**, named, with their class and size, and whether they were selected for tractability.
2. **Epitope novelty.** Whether the epitope was taken from a solved complex, inferred by homology, or selected without structural precedent. Origin-1's "zero-prior" criterion — no antibody or protein complex structure for the target, ≤60% identity to any protein with one — is the current strict standard.
3. **Attempts per target**, as designs *generated*, designs *selected*, and designs *experimentally tested*, separately.
4. **Compute budget**, in GPU-hours per target.
5. **Format and framework**, with CDR-length treatment.
6. **Assay**, including the reagent, its tag, its valency, the analyte orientation, and the concentrations used. Single-concentration fits give apparent affinities.
7. **Hit-calling rule**, stated as a threshold on a measured quantity.
8. **Specificity**, as counter-screens against unrelated antigens and against unintended designs.
9. **Biophysical characterization**: expression yield, purity and oligomeric state by SEC, thermal stability, polyreactivity.
10. **Negative results**, including targets attempted with no hits. Origin-1 names its six failed targets; most reports do not.
11. **Raw data released** — sequences and sensorgrams — so that hit calls can be reanalysed. The controlled benchmark released all 2,445 sequences and their sensorgrams for exactly this reason.

## The defensible summary

As of late 2026:

- **Nanobody design against a specified epitope works**, at per-design hit rates of roughly 1–14% depending on method and target, with strong per-target variance and most binders at 10 nM–1 μM apparent affinity.
- **Full-length paired-chain antibody design against epitopes with no structural precedent works at lower rates** — Origin-1's ≤4 hits per ~100 designs on 4 of 10 targets — and the hits can be matured to sub-nanomolar functional antagonists in two rounds.
- **The models can be structurally accurate at atomic resolution**, confirmed by cryo-EM in multiple independent reports.
- **Reproducibility across laboratories is the weakest link.** Thirty-seven percent of published designs yielded a fitted K_D on independent re-testing, and nearly half of those showed nonspecific signal.
- **Published hit rates are not comparable**, and roughly half the targets in two prominent reports appear avidity-confounded.
- **Selection, not generation, consumes most of the compute and determines most of the outcome.**

What this supports: using these methods as a hit-finding strategy alongside immunization and display, with the expectation of micromolar-to-nanomolar starting points requiring maturation, and with a validation cascade that includes specificity counter-screens and orthogonal assays as a matter of course.

What it does not support: replacing display-based discovery, expecting therapeutic-grade affinity or developability from zero-shot output, or treating a reported hit rate as a property of a method rather than of a method–target–assay–budget combination.
