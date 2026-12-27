# Chapter 43 - Somatic Variant Calling

- [Why the germline model does not transfer](#why-the-germline-model-does-not-transfer)
- [Tumour-normal design](#tumour-normal-design)
- [Mutect2 and Strelka2 as baselines](#mutect2-and-strelka2-as-baselines)
  - [Mutect2](#mutect2)
  - [Strelka2](#strelka2)
- [DeepSomatic](#deepsomatic)
  - [Reported accuracy](#reported-accuracy)
  - [Three benchmarks, none adequate](#three-benchmarks-none-adequate)
  - [CASTLE](#castle)
  - [Assembly-based truth: HG008 and DeepSomatic v1.11](#assembly-based-truth-hg008-and-deepsomatic-v111)
- [ClairS](#clairs)
- [SomatiX](#somatix)
- [The open problem: robust low-VAF detection](#the-open-problem-robust-low-vaf-detection)
- [Commands](#commands)

## Why the germline model does not transfer

A germline caller exploits ploidy: on a diploid autosome the alternate allele fraction must be near 0, 0.5 or 1, and the entire inference of Ch. 38 and Ch. 39 is a three-way classification over that discrete set. A somatic variant has no such constraint. Its expected allele fraction is

$$\mathrm{VAF} = \frac{\rho\, m}{\rho\, C_T + 2(1-\rho)}$$

where $\rho$ is tumor purity (the fraction of sequenced cells that are tumor), $C_T$ is the tumor's local total copy number, and $m$ is the mutation's multiplicity (how many of the $C_T$ copies carry it). A clonal heterozygous mutation in a diploid region of a 70%-pure tumor sits at 0.35; the same mutation in a subclone present in a third of tumor cells sits at 0.12; in a region with a copy-number gain it can sit anywhere. VAF is a continuous nuisance parameter, and that single fact invalidates the germline formulation. Estimating $\rho$ and $C_T$ themselves is Ch. 52.

Four further asymmetries follow:

**Classification target.** The question is not which genotype but which *category*: sequencing error, germline variant, or somatic variant. Germline heterozygous sites vastly outnumber somatic mutations (millions against thousands), so the dominant error mode is calling a germline variant somatic, which is why the matched normal is the primary instrument rather than an accessory.

**Contamination in both directions.** Tumor-in-normal (TIN) contamination makes a true somatic mutation appear in the normal and be discarded; normal-in-tumor contamination (low purity) pushes VAF down toward the error floor. Both must be modelled, not assumed away.

**Damage artifacts with specific signatures.** Formalin fixation deaminates cytosine, producing C>T and G>A changes at low VAF concentrated on one read orientation; oxidation of guanine to 8-oxoG produces G>T and C>A changes with a characteristic F1R2/F2R1 imbalance. Both mimic genuine low-VAF somatic mutations in every respect except read orientation, which is why orientation-aware filtering is a named component of every short-read somatic pipeline.

**Labelled data is two orders of magnitude scarcer.** Germline callers train on seven GIAB samples carrying millions of labelled variants each. Until recently the only public high-quality somatic benchmark was SEQC2's HCC1395/HCC1395BL breast cancer tumor-normal cell line pair, carrying 41,072 labelled SNVs and indels in total, and each individual cancer contains only on the order of tens of thousands of mutations. Cancers also differ in mutational signature, so a model trained on one tumor's mutational spectrum has not seen another's. This scarcity, not architecture, is the field's binding constraint, and it determines the shape of every method below.

## Tumour-normal design

The matched normal removes germline variation. A panel of normals (PoN), built from unrelated normal samples processed identically, removes recurrent technical artifacts that any single normal would miss. A population allele-frequency resource (gnomAD, 1000 Genomes, or CoLoRSdb for long reads) supplies a germline prior where no matched normal exists.

Coverage allocation is asymmetric in practice. ClairS's benchmarking design mirrors clinical reality: tumor coverage is increased a flow cell at a time to buy discovery power while normal coverage stays at a single flow cell for cost, since the normal's only job is to exclude germline alleles and that requires far less depth than detecting a subclone. DeepSomatic benchmarks at 60x tumor / 35x normal for its purity experiments, and 100x tumor / 50x normal for Illumina.

The design fails in identifiable situations, all of which are about the normal rather than the tumor. An adjacent-tissue normal contains tumor cells. A blood normal is the tumor in haematological malignancy. A blood normal in any cancer carries clonal haematopoiesis, so it carries real somatic variants of its own. And in a tumor region with loss of heterozygosity, a germline heterozygous site becomes homozygous in the tumor, which reads as a somatic event unless LOH is modelled; both DeepSomatic and the CASTLE benchmark construction explicitly excise LOH regions from the normal cell lines before training and evaluating.

## Mutect2 and Strelka2 as baselines

### Mutect2

Mutect2 reuses HaplotypeCaller's machinery wholesale: active region determination, local De Bruijn reassembly, and the pair-HMM read-haplotype likelihoods of Ch. 38. What changes is the genotyping. Instead of assigning one of three genotypes, Mutect2 treats the allele fraction $f$ as a nuisance parameter and marginalizes it out,

$$\mathcal{L}_{\text{var}} = \int_0^1 \prod_{i=1}^{n}\Big[f\,P(r_i \mid a) + (1-f)\,P(r_i \mid \text{ref})\Big]\,\pi(f)\,df,$$

with $\pi(f)$ a flat or Beta prior, and reports

$$\mathrm{TLOD} = \log_{10}\frac{\mathcal{L}_{\text{var}}}{\mathcal{L}_{f=0}}$$

as the tumor log-odds. A corresponding NLOD quantifies the evidence that the normal is homozygous reference. Because $f$ is integrated rather than fixed, a mutation at 3% and one at 40% are both detectable by the same statistic, which is the design's point.

`FilterMutectCalls` then applies a cascade, each element of which is a separately fitted model:

| Filter | Model | Fitted from |
|---|---|---|
| contamination | fraction of foreign reads | `CalculateContamination` on allele fractions at common SNPs |
| orientation bias | beta-binomial mixture over F1R2/F2R1 counts | `LearnReadOrientationModel` on the tumor itself |
| germline | posterior germline probability from population AF | gnomAD AF + estimated ploidy |
| panel of normals | recurrence across unrelated normals | the PoN VCF |
| strand bias, clustered events, base quality, mapping quality, read position, fragment length | heuristics | fixed thresholds |

The final threshold is not a fixed TLOD cutoff but is chosen to optimize an expected-utility objective over the whole callset, trading expected false positives against expected false negatives at a user-specified ratio.

Mutect2's failure modes are instructive because they are inherited rather than introduced. The $f$-marginalization still assumes reads are conditionally independent given $f$, so correlated artifacts defeat it exactly as they defeat HaplotypeCaller. More subtly, the local assembly prunes graph edges supported by fewer than two reads: at 2% VAF and 100x depth a subclonal haplotype is supported by two reads, so the evidence for the variant is at or below the pruning threshold and the haplotype carrying it may never be assembled. The caller's statistical sensitivity to low VAF exceeds its assembler's.

### Strelka2

Strelka2 (Kim et al., 2018) takes a different route: tiered haplotype modelling with candidate indel realignment, a somatic model that handles tumor and normal sample noise explicitly with a continuous allele frequency, and **empirical variant scoring**. The final site quality comes from a random forest trained on labelled data rather than from hand-set filter thresholds. Strelka2 therefore prefigures the learned somatic callers below: it replaced the filter cascade with a supervised classifier years before anyone replaced the likelihood model with one.

Strelka2 remains the strongest short-read indel baseline. On DeepSomatic's own 304,663-variant high-confidence set across five cell lines, ClairS achieved higher SNV F1 while Strelka2 achieved higher indel F1, and on the SEQC2 HCC1395 chromosome 1 benchmark Strelka2 reached SNV F1 0.9521 and indel F1 0.7935.

## DeepSomatic

Park, Cook et al. (Nature Biotechnology, 2025) adapt DeepVariant to the somatic problem with three modifications.

**Encoding.** `make_examples` builds a single tensor containing reads from *both* samples, with normal reads placed on top and tumor reads below, represented in six channels of read and alignment features (base, base quality, mapping quality and so on) as in Ch. 39. Placing both samples in one tensor is what lets a convolution compare them: the discriminating pattern for a somatic variant is a column of alternate bases in the lower block with no corresponding column in the upper block, which is a local 2-D feature.

**Candidate generation.** Any allele observed in the tumor and not observed in the normal above a threshold becomes a somatic candidate.

**Classification.** `call_variants` replaces DeepVariant's genotyping task with a three-way classification: reference/sequencing error, germline variant, or somatic variant. `postprocess_variants` tags each candidate accordingly and, in tumor-only mode, applies a panel of normals.

Training held out chromosome 1 for validation throughout, using chromosomes 2-20 for training and 21-22 for tuning, on GRCh38.

### Reported accuracy

On the SEQC2 HCC1395 benchmark, chromosome 1, with technology-specific models trained on HCC1395 alone:

| Technology | DeepSomatic SNV / indel F1 | ClairS SNV / indel F1 | Strelka2 SNV / indel F1 |
|---|---|---|---|
| Illumina | 0.9829 / 0.8944 | 0.9692 / - | 0.9521 / 0.7935 |
| PacBio HiFi | 0.9536 / 0.8151 | 0.9310 / 0.4550 | - |
| ONT R10.4.1 | 0.8677 / 0.7102 | 0.8633 / 0.6122 | - |

The indel margin is the substantive result, and it is largest on PacBio (0.8151 against 0.4550). DeepSomatic's multi-cancer models, trained on all five cell line pairs plus synthetic purity and TIN variants, outperform ClairS and Strelka2 for all five cell lines and all three technologies on both the orthogonal-technology benchmark and the held-out chromosome 1 test set. Adding four cell lines beyond SEQC2 added 263,591 high-confidence benchmark variants, a 6.5-fold increase, and reduced total errors (false positives plus false negatives) across the three technologies by 38.7% for SNVs and 95.2% for indels. The indel figure is explained rather than left as a headline: the HCC1395-only Illumina model had learned read-trimming conventions specific to the SEQC2 data and generated false positives on differently trimmed reads, and the multi-cancer model learned to be invariant to this. It is a data-coverage result, not an architectural one.

Comparing platforms using the orthogonal-technology benchmark, the PacBio multi-cancer model's average F1 across five samples exceeded the Illumina model's by 0.012 for SNVs and 0.0354 for indels, while ONT lagged both, particularly for indels, consistent with the homopolymer analysis of Ch. 40.

**Tumor-only mode** replaces the normal with a population allele-frequency channel (DeepVariant 1000 Genomes calls for Illumina, CoLoRSdb for PacBio and ONT, both filtered to AF > 0.05), reusing DeepVariant's allele-frequency channel mechanism, and filters with a PoN built from dbSNP, gnomAD and 1000 Genomes in postprocessing. The tumor-only models outperform ClairS_TO across all technologies for both SNVs and indels on HCC1395 chromosome 1, and achieve recall within roughly 0.02 of the matched tumor-normal models while falling short on precision. The asymmetry is exactly what the design predicts: a population AF channel tells the model which alleles are *common* germline variants, and says nothing about an individual's rare private germline variants, which therefore survive as false somatic calls.

**FFPE and exome modes** are retrained variants. On FFPE WGS, DeepSomatic's FFPE model reached SNV F1 0.8803 against Strelka2's 0.7894 and ClairS's 0.8072, and indel F1 0.8000 against Strelka2's 0.7894. The WES evaluations rest on a benchmark of 152 variants, where DeepSomatic made 45 errors against ClairS's 72 and Strelka2's 230 on FFPE WES, and 26 against 82 and 218 on WES; with 152 variants these are anecdotes with error bars, and should be read as such.

### Three benchmarks, none adequate

The paper is unusually candid about evaluation circularity, and the structure of its solution is worth copying. Because four of the five cell lines have no independent truth set, and because the benchmark variants for those lines were generated using an earlier generation of DeepSomatic itself, three evaluation schemes were used:

1. **Chromosome 1 test set**, held out from training but derived from the HCC1395 models, and therefore biased toward DeepSomatic.
2. **Orthogonal tools benchmark**, a consensus of Strelka2 plus ClairS PacBio plus ClairS ONT (SNVs called by two of three; indels called by Strelka2 and at least one ClairS model), on the premise that a better caller agrees more with a consensus of existing methods.
3. **Orthogonal technology benchmark**, in which the model for a given technology is evaluated against the intersection of calls from the *other two* technologies.

The authors state that none of these is ideal, which is correct: the first is circular, the second rewards agreement with the tools being beaten, and the third is biased against any variant only one technology can detect, which at low VAF is most of them.

### CASTLE

The published version of the work releases **CASTLE** (Cancer Standards Long-read Evaluation), the dataset built to address the training-data scarcity. It comprises six matched tumor-normal cell line pairs: HCC1954/HCC1954BL, HCC1937/HCC1937BL, H1437/BL1437, H2009/BL2009, Hs578T/Hs578Bst and HCC1395/HCC1395BL, each whole-genome sequenced with Illumina, PacBio HiFi and Oxford Nanopore, released openly with benchmark variant sets. Depending on the pair, the data also include PacBio IsoSeq, Hi-C (Omni-C), Pore-C, and methylation calls for the Nanopore and PacBio data; COLO829/COLO829BL is distributed alongside but is not one of the CASTLE cell lines. Draft assemblies of the normal cell lines are available, with telomere-to-telomere versions in progress.

The benchmark variant sets are constructed differently for the two variant classes, and the difference matters when reading results. The **SV** benchmark is a Minda-built ensemble over seven callers (Severus, nanomonsv, SAVANA, Sniffles2, SvABA, GRIDSS, Manta), with a call counted confident when at least two of three technologies and at least four of eleven callers support it. The **SNV** benchmark is evaluated against an orthogonal benchmark of Strelka2 for short reads and ClairS for long reads. Both are caller-consensus constructions, with all the limitations Ch. 42 sets out, and the SV ensemble shares its underlying sequencing with the Severus paper's five-cell-line panel. "CASTLE panel" and "CASTLE" denote the same resource: the panel is the panel of cell lines, not a targeted sequencing assay.

### Assembly-based truth: HG008 and DeepSomatic v1.11

The December 2026 DeepSomatic v1.11 release marks the shift away from caller-consensus truth. HG008 is a NIST somatic benchmark constructed from near-complete telomere-to-telomere assemblies of a matched tumor (HG008-T, a pancreatic ductal adenocarcinoma cell line) and normal (HG008-N). Because the truth comes from donor-specific assemblies rather than from callers, it can label somatic variants in homopolymers and tandem repeats, and somatic variants that overlap germline variants, which earlier truth sets largely could not: 71% of HG008's truth indels lie in homopolymers of 10 bp or longer, against 10% in SEQC2.

Training on it changes the measured accuracy substantially. Evaluated with Aardvark v0.10.5 on held-out chromosome 1, averaged over six cell lines, against the HG008-T draft benchmark v0.4 plus the SEQC2 and CASTLE truth sets, v1.11 improves on v1.10 by 18 to 21 F1 points for tumor-only SNVs and 16 to 34 points for tumor-only indels averaged across purities, and by 2 to 8 points for tumor-normal SNVs and 5 to 12 for tumor-normal indels. For Illumina WGS across all purities, tumor-only SNV F1 reached 0.703 (+21.0) and indel F1 0.493 (+33.9), with tumor-normal at 0.883 (+4.0) and 0.798 (+12.4). Recall for indels overlapping germline variants rose from 2-3% to 46% on Illumina and 56% on PacBio, and from 1% to 9% on ONT.

Three accompanying changes are methodologically significant. Synthetic training data now mixes normal reads into tumor reads to simulate 12.5%, 25%, 50% and 75% purity, so the model is trained at the purities it will encounter. The two separate short-read and long-read panels of normals were replaced by one germline-focused PoN built from gnomAD v4.1, 1000 Genomes v3 and CoLoRSdb v1.1.0, with biallelic normalization and with ClinVar somatic, oncogenic and pathogenic alleles removed, since filtering out the mutations one is looking for is a failure mode a germline PoN invites. New flags `--pon_min_af` (default $10^{-4}$) and `--somatic_min_prob_ratio` expose the resulting tradeoffs. End-to-end wall time fell by 11% to 58%.

The tradeoffs are reported rather than buried: at 100% purity, tumor-normal SNV F1 is 0.1 to 0.4 points *lower* than v1.10, and ONT indel F1 is 0.9 points lower. The SEQC2 and CASTLE truth sets were filtered to remove long homopolymers and tandem repeats because their coverage of those regions is limited, which is a direct admission that the previous generation of benchmarks could not measure what this one improves.

## ClairS

ClairS (Zheng et al., 2023) was the first long-read somatic small-variant caller, and its central contribution is a solution to the data problem by synthesis rather than collection.

**Training data synthesis.** The observation is that germline variants unique to one individual behave like somatic variants when that individual's reads are mixed with another's. Two unrelated GIAB samples with known germline truth (HG001 and HG002 for ONT, HG003 and HG004 for Illumina, used in both tumor/normal orderings) are split into 4x-coverage chunks and recombined by sampling without replacement, so any purity, coverage and normal-contamination level can be synthesized. Four categories are then defined by set operations: with sample B as tumor and A as normal, *Somatic* is $(T - N_A) \cap (G_B - G_A)$, *Germline* is $T \cap N_A \cap G_A \cap G_B$, and *Artifact* is $T - N_A - G_A - G_B$, where $T$ and $N$ are variants called from the synthetic tumor and normal and $G_A, G_B$ the known germline truth sets. After exclusions (germline variants within 33 bp of each other are dropped so the model cannot infer somatic status from co-occurrence with adjacent germline variants, which alone improved precision by roughly 1%), 12,489,342 training examples remain, three orders of magnitude more than SEQC2 provides.

Bamsurgeon-style spike-in, the short-read solution, does not work for nanopore for two reasons the authors state: a spiked-in base change also alters the raw signal of adjacent bases, and bases cannot be authentically converted back to signal; and spike-in does not respect the fact that a somatic variant usually occupies a single haplotype.

**Workflow.** Three steps. Clair3 calls germline variants in both samples; high-quality heterozygous variants shared by both are used by LongPhase to phase and haplotag the *tumor* reads only (phasing the normal doubled runtime with no accuracy gain). A pileup network and a full-alignment network then each classify candidates into Somatic, Germline or Artifact, and a somatic call requires both to agree. A post-processing step searches for ancestral haplotype support, removing somatic calls for which no maternal or paternal haplotype of origin can be found.

**Inputs and networks.** The pileup input is 1,122 integers (33 positions x 34 features), adding 16 features to Clair3's 18: strand-split counts of each nucleotide with mapping quality below 20 and with base quality below 30, whose removal cost roughly 2% precision. The full-alignment input is 30,030 integers, 7 channels x 33 positions x 130 rows (at most 76 tumor reads, 52 normal reads, and 2 spacer rows), with one channel dedicated to tumor/normal/phasing membership, grouping reads into haplotype-unknown, haplotype 1 and haplotype 2. The pileup network uses two bidirectional GRU layers (2,309,507 parameters, down from Clair3's Bi-LSTM at 2,532,995); the full-alignment network is a ResNet. Separate networks are trained for SNVs and indels, on the grounds that somatic variants have no ploidy constraint so SNV and indel presence at one position are independent events; this alone gave a 1.5% SNV recall increase and allows separate quality cutoffs per variant type.

Unlike Clair3, where pileup calling handles the easy cases and full-alignment the hard ones, ClairS treats the two networks as equals: full-alignment calling is strongest at mid-range VAF, but pileup calling requires less evidence to reach the same conclusion and becomes increasingly the more sensitive of the two below VAF 0.1, which is the regime clinical use cares most about.

**Reported accuracy.** On ONT Q20+ HCC1395/HCC1395BL at 50x tumor / 25x normal, at quality cutoff 15, ClairS reached 93.01% precision, 86.86% recall and 89.83% F1 for SNVs at VAF $\geq 0.05$. Restricting to VAF $\geq 0.2$ raises this to 96.63% precision and 94.65% recall for SNVs, and 77.35% / 73.22% for indels. At 25x tumor the figures are 95.03% / 78.71% / 86.11%, and increasing tumor coverage from 50x to 75x produced no improvement, which locates the coverage saturation point for ONT somatic SNV calling at around 50x. On six independently sequenced SEQC2 Illumina replicates, ClairS achieved F1 scores of 97.88%, 97.82%, 97.46%, 97.53%, 97.03% and 96.41%, against Strelka2's 96.16%, 96.18%, 97.03%, 97.35%, 96.32% and 95.47% and Mutect2's 95.21%, 95.75%, 95.33%, 96.24%, 96.46% and 94.35%. Somatic indel F1 on ONT remained around 60%, which the authors attribute to chemistry and basecalling rather than to the caller. ClairS is the small-variant caller in ONT's somatic workflow.

DeepSomatic's critique is the natural one: training on simulated data means training under the simulation's assumptions, and a synthetic tumor built by mixing two normal genomes contains no copy-number alteration, no mutational-signature structure, no FFPE damage and no genuine subclonal phylogeny. ClairS's response, implicitly, is that 12.5 million imperfect examples beat 41,072 perfect ones. The v1.11 results above suggest both were right about the other's weakness: real assembly-derived truth (HG008) plus synthetic purity mixtures is the combination that moved the numbers.

## SomatiX

SomatiX (Liu, *Bioinformatics*, 2026) is the most recent entrant and makes the opposite architectural bet to DeepSomatic: small, explicitly featurized, and fast.

The representation is an **allele-aware pileup** over a 61 bp window, with features computed separately for the tumor and the normal and consumed by separate CNN-plus-dense branches: reference sequence context; base fractions, coverage, base quality and mapping quality for each of four allele-strand groups (REF and ALT x forward and reverse); mismatch rate; and total coverage at the candidate site. The output is a four-way classification (reference, heterozygous germline, homozygous germline, somatic), a finer partition than DeepSomatic's three. Candidates require at least 3 ALT reads, VAF $\geq 0.05$, mapping quality $\geq 20$ and base quality $\geq 10$. The model has roughly 0.38 million trainable parameters, an order of magnitude below DeepSomatic and ClairS.

Reported results on held-out chromosome 1 with those candidate thresholds: mean F1 0.986 for ONT and 0.988 for PacBio. Against DeepSomatic and ClairS, SomatiX outperformed both on ONT F1 across most conditions with the largest gains at VAF 0.05-0.20, and was comparable to DeepSomatic and generally above ClairS on PacBio. Runtime on HCC1395 chromosome 1 was 4.5x faster than DeepSomatic and 3.8x faster than ClairS on ONT, and 4.7x / 2.8x on PacBio, with peak memory of 34.0 GiB (ONT) and 18.7 GiB (PacBio) against 46.6-63.9 GiB for the comparators.

The paper's most useful result is the one that contradicts its own headline. On HG008 as an independent test, **SomatiX and DeepSomatic both had lower overall F1 than ClairS**, driven by low precision at VAF 0.05-0.20. The author attributes this partly to an incomplete low-VAF truth set and states that the question remains unresolved. Two models that beat ClairS on cell-line benchmarks lose to it on an assembly-derived benchmark, in exactly the VAF band where they claimed their advantage, and nobody can currently say whether the extra calls are false positives or unlabelled true positives.

## The open problem: robust low-VAF detection

The difficulty is first statistical and only then methodological. At allele fraction $v$ and depth $d$, the number of alternate reads is approximately Poisson with mean $vd$, while the number of error-derived alternate reads at a given base substitution is approximately Poisson with mean $d\varepsilon/3$ for per-base error rate $\varepsilon$. The signal-to-noise ratio at a single site is therefore

$$\frac{vd}{\sqrt{d\varepsilon/3}} = v\sqrt{\frac{3d}{\varepsilon}},$$

which is independent of any model. At $v = 0.01$ and $d = 100$ the expected alternate count is 1. For Illumina at $\varepsilon \approx 10^{-3}$ the expected error count at that site is about 0.03, so two alternate reads are informative. For ONT simplex at $\varepsilon \approx 10^{-2}$ the expected error count is about 0.3 and two alternate reads are not. No network closes a gap of that kind, which is why ONT somatic calling below VAF 0.05 is not currently a solved problem and short-read calling below 0.01 is not either. Across three billion positions, a per-site false-positive probability of $10^{-6}$ still yields thousands of false calls genome-wide, so the multiple-testing burden, not the per-site statistic, sets the practical floor.

Three routes lower the floor, each with a different cost.

**Molecular consensus.** Unique molecular identifiers (duplex UMI protocols) or ONT duplex basecalling (Ch. 40) require both strands of an original molecule to agree, which suppresses the single-strand damage and polymerase errors that dominate $\varepsilon$ and reaches detection limits of $10^{-4}$ to $10^{-5}$. The cost is many reads per informative molecule, which is affordable only over a targeted panel, where the position set is predefined and the multiple-testing burden collapses by six orders of magnitude. This is why circulating tumor DNA assays are panels and not genomes, and it is a different inference problem from genome-wide discovery.

**Phasing.** A genuine subclonal mutation descends from one ancestral haplotype; a context-driven error occurs on both. The likelihood ratio of Ch. 40 formalizes this, and ClairS's ancestral-haplotype post-filter implements it, removing a considerable fraction of false positives in the authors' experiments. The limitation is coverage of phase: a mutation with no nearby heterozygous germline variant cannot be assigned to a haplotype, and in those regions the filter is inert.

**Training at the right purity.** DeepSomatic v1.11's synthetic 12.5-75% purity mixtures are the current best practice, and they produced the largest reported gains of any change in that release. A model trained only at high purity has never seen the VAF distribution it will be asked to classify.

The truth-set problem is more corrosive than any of these, because it makes progress unmeasurable rather than merely difficult. Low-VAF benchmark variants are, in every cell-line resource including CASTLE, defined by agreement among callers or among technologies. A caller that genuinely detects variants the consensus missed is scored as imprecise, and a caller that reproduces the consensus's blind spots is scored as precise. Severus's manual review of its COLO829 false positives found 60% of them to be real subclonal variants with read support (Ch. 42); SomatiX's HG008 precision deficit at VAF 0.05-0.20 is ambiguous for the same reason; and the orthogonal-technology scheme cannot resolve it, since the intersection of two technologies' calls is biased against exactly the variants that only the most sensitive technology can see.

Assembly-derived truth (HG008) breaks the circularity for clonal and germline-overlapping variants, and it is the reason the v1.11 gains are credible where cell-line benchmark gains are not. It cannot break it for subclonal variants, because an assembly asserts two haplotypes and a subclone is not one of them. Until a somatic benchmark exists whose low-VAF variants were established orthogonally, by deep targeted resequencing of specific loci rather than by consensus, the reported precision of every caller below VAF 0.05 should be read as a measurement of agreement with its benchmark's construction method.

Ch. 47 treats benchmarking methodology in general; what is specific here is that no somatic benchmark currently resolves the low-VAF band.

## Commands

```bash
# DeepSomatic, matched tumor-normal, Illumina WGS.
# model_type: WGS | WES | PACBIO | ONT | FFPE_WGS | FFPE_WES
#             | TUMOR_ONLY_WGS | TUMOR_ONLY_WES | PACBIO_TUMOR_ONLY | ONT_TUMOR_ONLY
docker run -v "$PWD":/data google/deepsomatic:1.11.0 \
  run_deepsomatic \
    --model_type=WGS \
    --ref=/data/GRCh38.fa \
    --reads_normal=/data/HCC1395BL.bam \
    --reads_tumor=/data/HCC1395.bam \
    --sample_name_normal=HCC1395BL \
    --sample_name_tumor=HCC1395 \
    --output_vcf=/data/HCC1395.ds.vcf.gz \
    --num_shards=32 \
    --regions=chr1 \
    --intermediate_results_dir=/data/ds_tmp

# Tumor-only: population AF channel plus a germline-focused PoN
docker run -v "$PWD":/data google/deepsomatic:1.11.0 \
  run_deepsomatic \
    --model_type=TUMOR_ONLY_WGS \
    --ref=/data/GRCh38.fa --reads_tumor=/data/HCC1395.bam \
    --sample_name_tumor=HCC1395 \
    --output_vcf=/data/HCC1395.to.vcf.gz \
    --pon_filtering=/data/PoN_germline_v1.11.vcf.gz \
    --pon_min_af=1e-4 --num_shards=32

# ClairS, ONT tumor-normal
run_clairs \
  --tumor_bam_fn HCC1395.ont.bam \
  --normal_bam_fn HCC1395BL.ont.bam \
  --ref_fn GRCh38.fa \
  --threads 32 \
  --platform ont_r10_dorado_sup_5khz \
  --output_dir clairs_out \
  --enable_indel_calling \
  --qual 15

# Mutect2 baseline, with the full filter cascade
gatk Mutect2 -R GRCh38.fa \
  -I HCC1395.bam -I HCC1395BL.bam -normal HCC1395BL \
  --germline-resource af-only-gnomad.hg38.vcf.gz \
  --panel-of-normals pon.vcf.gz \
  --f1r2-tar-gz f1r2.tar.gz \
  -O unfiltered.vcf.gz

gatk LearnReadOrientationModel -I f1r2.tar.gz -O orientation.tar.gz
gatk GetPileupSummaries -I HCC1395.bam -V small_exac_common_3.hg38.vcf.gz \
  -L small_exac_common_3.hg38.vcf.gz -O tumor.pileups.table
gatk CalculateContamination -I tumor.pileups.table \
  -O contamination.table --tumor-segmentation segments.table
gatk FilterMutectCalls -R GRCh38.fa -V unfiltered.vcf.gz \
  --contamination-table contamination.table \
  --tumor-segmentation segments.table \
  --ob-priors orientation.tar.gz \
  -O HCC1395.m2.filtered.vcf.gz

# Strelka2 baseline
configureStrelkaSomaticWorkflow.py \
  --normalBam HCC1395BL.bam --tumorBam HCC1395.bam \
  --referenceFasta GRCh38.fa --runDir strelka_out
strelka_out/runWorkflow.py -m local -j 32

# Evaluation. som.py is the somatic counterpart of hap.py.
docker run -v "$PWD":/data pkrusche/hap.py:latest \
  /opt/hap.py/bin/som.py \
    /data/sSNV.MSDUKT.superSet.v1.2.1.vcf.gz \
    /data/HCC1395.ds.vcf.gz \
    -N --restrict-regions /data/high-confidence_sSNV_in_HC_regions_v1.2.bed \
    --feature-table generic -o /data/somcmp
```

The `-N` flag suppresses normalization, and the restriction to high-confidence regions is not optional: an unrestricted somatic comparison measures the truth set's region definition rather than the caller.
