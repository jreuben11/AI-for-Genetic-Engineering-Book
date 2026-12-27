# Chapter 49 - The Cancer Genome

- [Classes of somatic alteration](#classes-of-somatic-alteration)
- [Driver and passenger](#driver-and-passenger)
- [Tumour mutational burden](#tumour-mutational-burden)
- [The catalogues](#the-catalogues)
  - [COSMIC](#cosmic)
  - [TCGA](#tcga)
  - [PCAWG](#pcawg)
  - [GENIE](#genie)
  - [Choosing among them](#choosing-among-them)

A cancer genome is the germline genome of one individual plus the accumulated somatic alterations of a single cell lineage, filtered through selection. Interpreting it requires a taxonomy of those alterations, an operational definition of which ones were selected, and an account of what each public cohort was built to answer. Somatic point-mutation calling is (Ch. 43), structural-variant calling (Ch. 42) and copy number (Ch. 45); what follows takes a callset as given.

## Classes of somatic alteration

The classes are defined by the mechanism that produces them and by the representation required to describe them, not by size alone.

**Single base substitutions (SBS).** One reference base replaced by one alternate base. The analysis unit is almost never the substitution itself but the substitution in its trinucleotide context, pyrimidine-normalised, giving 96 channels (Ch. 50). SBS dominate numerically in most adult solid tumours.

**Doublet base substitutions (DBS).** Two adjacent bases substituted in the same event. Distinguishing a genuine DBS from two independent adjacent SBS requires read-level phasing: if both changes appear on the same reads at the same allele fraction, one event is the parsimonious explanation. Callers that emit per-base records fragment DBS into SBS pairs, which inflates the SBS catalogue and silently removes the DBS channel, so DBS analysis requires either a caller with multi-nucleotide variant support or a post-hoc phasing pass.

**Multi-nucleotide variants (MNV).** Three or more substituted bases within a short window on one haplotype. Rare, but consequential for annotation: two adjacent substitutions in one codon produce an amino acid change that neither substitution produces alone, so a VEP annotation (Ch. 48) computed per base is wrong for every MNV in a coding exon.

**Small insertions and deletions.** Classified for signature purposes by size, by the identity of the inserted or deleted base for 1 bp events, by the length of the repeat tract they sit in, and by the microhomology at the breakpoints of larger deletions (Ch. 50). Indel calling in homopolymers and short tandem repeats is the weakest part of any short-read pipeline (Ch. 44), and indel signatures inherit that weakness directly.

**Structural variants.** Deletions, tandem duplications, inversions, and inter-chromosomal translocations, defined by their breakpoint junctions. Complex rearrangement processes (chromothripsis, chromoplexy, breakage-fusion-bridge, extrachromosomal DNA) are reconstructed from sets of junctions plus copy number, and are the subject of (Ch. 54).

**Copy number alterations and aneuploidy.** Segmental and whole-chromosome gains and losses, allele-specific. Whole-genome doubling is a single event that changes the baseline against which every subsequent copy number is interpreted, and a tumour's ploidy is therefore a parameter of the analysis rather than a result (Ch. 52).

**Retrotransposition.** Somatic L1 insertions, L1-mediated transductions of flanking unique sequence, and processed pseudogene insertions. Common in oesophageal, colorectal and lung tumours, essentially absent in others. Standard SV callers miss them because the inserted sequence is repetitive by construction.

**Localised hypermutation.** Kataegis, clusters of strand-coordinated C>T and C>G mutations at TpC sites within kilobases of a rearrangement breakpoint, attributed to APOBEC activity on single-stranded DNA exposed during repair. Omikli, diffuse clusters of two or three APOBEC-induced mutations arising from mismatch-repair-associated single-stranded patches, is a distinct and more widespread process (Mas-Ponte and Supek, *Nat. Genet.* 2020). Clustered mutations violate the independence assumption of every background rate model of (Ch. 51), which is why they are extracted and modelled separately rather than left in the catalogue.

**Mitochondrial and telomeric changes.** Somatic mtDNA variants at heteroplasmic fractions set by a bottleneck unrelated to nuclear clonality, and telomere length changes driven by *TERT* activation or by alternative lengthening. Both require their own read-level methods and neither is comparable to nuclear VAF.

Cohort-scale proportions follow from the PCAWG consensus callset: 43,778,859 SNVs, 2,418,247 indels and 288,416 structural variants across 2,583 whitelisted donors (ICGC/TCGA PCAWG Consortium, *Nature* 2020), which is a cohort mean near 17,000 substitutions, 940 indels and 112 SVs per genome. The mean is a poor summary: median non-synonymous frequency varies more than 1,000-fold across cancer types, from roughly 0.1/Mb in paediatric tumours to above 100/Mb in melanoma and lung cancer, and within melanoma and lung spans 0.1 to 100/Mb (Lawrence et al., *Nature* 2013).

## Driver and passenger

A driver mutation confers a selective advantage on the cell carrying it. A passenger does not. The definition is about fitness effects in a cell lineage, which no assay measures directly, so every practical criterion is a proxy, and the proxies disagree.

Three operational definitions are in use, and conflating them is the most common error in cancer genome interpretation.

**Statistical.** A mutation is a driver if it falls in a gene or element mutated more often than the local background rate predicts. This is a statement about the gene in the cohort, not about the mutation in the patient, and it is the subject of (Ch. 51).

**Functional.** A mutation is a driver if it changes protein or regulatory function in the direction that selection would favour: activating in an oncogene, inactivating in a tumour suppressor. Assayable by saturation mutagenesis and predictable, imperfectly, by variant effect models (Ch. 121).

**Clinical.** A mutation is a driver if a therapy, prognosis or diagnosis attaches to it. This is a statement about the evidence base, and it is (Ch. 56).

Several structural facts constrain all three.

Selection acts on mutations, not genes. *BRAF* V600E is a driver; a *BRAF* nonsense mutation is not, and in a tumour-suppressor context the relationship inverts. Gene-level recurrence tests therefore lose power exactly where the signal is sharpest, which motivates the hotspot methods of (Ch. 51).

Driver status is cell-type dependent. The same activating *KRAS* allele is a strong driver in pancreatic epithelium and is tolerated in normal oesophageal epithelium at clone sizes that never progress.

Drivers are few. Across PCAWG, 5,913 oncogenic point mutations were identified in a panel of 453 driver genes, and the consortium's per-tumour average was 4.6 driver mutations. dNdScv on 7,664 tumours gives a consistent figure of typically around four coding drivers per tumour, ranging from one to ten across tumour types (Martincorena et al., *Cell* 2017). Everything else in a catalogue of tens of thousands of mutations is a passenger.

Negative selection is nearly absent in cancer coding sequence. Martincorena et al. estimate that fewer than one coding substitution per tumour is removed by negative selection (0.55 per patient, CI95% 0.31-1.16), under 1% of coding mutations, and that only about 0.14% of genes show dN/dS at or below 0.75. The practical consequence is that the neutral expectation used as a null in driver discovery is an unusually good approximation in cancer and a poor one in germline population genetics, where purifying selection dominates.

The passenger pool is not inert for inference. Passengers carry the mutational process signal (Ch. 50), they carry the clonal structure signal (Ch. 52), and they supply the synonymous counts that calibrate the background rate (Ch. 51). A pipeline that aggressively filters to "clinically relevant" variants destroys all three.

## Tumour mutational burden

TMB is the count of somatic mutations per megabase of sequenced, callable territory. It is a single number standing in for the amount of neoantigen-generating variation available to the immune system, and it is the most widely deployed and most poorly standardised quantity in clinical cancer genomics.

The FDA approved pembrolizumab in June 2020 for unresectable or metastatic TMB-H solid tumours, defined as at least 10 mutations per megabase as determined by an FDA-approved test, with FoundationOne CDx as the companion diagnostic. The supporting evidence is the TMB-H cohort of KEYNOTE-158 (NCT02628067): 102 patients, 13% of the trial population, objective response rate 29% (95% CI 21-39).

The quantity in that indication is panel TMB, not exome TMB, and the two are not interchangeable. The Friends of Cancer Research TMB Harmonization Project compared eleven panels against a uniform whole-exome reference (VAF at least 0.05, depth at least 25, at least 3 supporting reads) and reported Spearman correlations of 0.79 to 0.88 across 32 cancer types, with regression slopes of 0.87 to 1.47; eight of eleven laboratories had slopes above 1, overestimating TMB relative to the exome reference. At a reference exome TMB of 10 mut/Mb, prediction intervals ranged from ±4.7 to ±12.3 mut/Mb across laboratories, straddling the approval threshold in both directions (Merino et al., *J. Immunother. Cancer* 2020).

The sources of divergence are specific and each one is a design decision:

| Source | Effect on TMB | Detail |
|---|---|---|
| Panel footprint | Variance, not bias | Coding territory 0.80-1.72 Mb across the eleven panels, 324-607 genes; a 1 Mb panel estimates a rate from tens of events |
| Gene content | Upward bias | Panels are enriched for cancer genes, which are mutated above background by construction |
| Synonymous inclusion | Upward bias | Eight of eleven panels counted synonymous variants |
| Germline filtering | Upward bias, ancestry-dependent | Tumour-only panels subtract germline by population allele frequency, which under-removes variants rare in the reference panels and therefore inflates TMB more in under-represented ancestries |
| VAF and depth thresholds | Both | A low VAF floor admits subclonal and artefactual calls; a high floor discards genuine subclonal burden |
| Purity | Downward bias | Low purity pushes true mutations below the VAF floor |

Two biological confounders dominate the rest. Mismatch-repair deficiency and *POLE* or *POLD1* exonuclease-domain mutation produce TMB far above any threshold, and in those tumours TMB is a redundant readout of a defect better measured directly (Ch. 50). Conversely, a high-TMB tumour whose mutations are clonally homogeneous and a high-TMB tumour whose mutations are mostly subclonal present very different neoantigen repertoires to T cells, and a scalar count cannot distinguish them.

Computing TMB from a MAF is simple and the details are where the discrepancies live:

```python
import pandas as pd

NONSYN = {
    "Missense_Mutation", "Nonsense_Mutation", "Nonstop_Mutation",
    "Frame_Shift_Del", "Frame_Shift_Ins", "In_Frame_Del", "In_Frame_Ins",
    "Splice_Site", "Translation_Start_Site",
}

def tmb(maf: pd.DataFrame,
        callable_mb: float,
        min_vaf: float = 0.05,
        min_alt_reads: int = 3,
        min_depth: int = 25,
        max_gnomad_af: float = 1e-4,
        include_synonymous: bool = False) -> pd.Series:
    """Per-sample TMB in mutations/Mb. callable_mb is the territory with
    depth >= min_depth, not the panel's nominal size."""
    depth = maf["t_ref_count"] + maf["t_alt_count"]
    vaf = maf["t_alt_count"] / depth.clip(lower=1)

    keep = (
        depth.ge(min_depth)
        & maf["t_alt_count"].ge(min_alt_reads)
        & vaf.ge(min_vaf)
        & maf["gnomAD_AF"].fillna(0.0).le(max_gnomad_af)
    )
    classes = NONSYN | ({"Silent"} if include_synonymous else set())
    keep &= maf["Variant_Classification"].isin(classes)

    counts = maf.loc[keep].groupby("Tumor_Sample_Barcode").size()
    return (counts / callable_mb).rename("tmb_per_mb")
```

The `callable_mb` argument is the one most often got wrong. Using the panel's nominal footprint rather than the per-sample territory that actually reached the depth threshold makes TMB depend on coverage uniformity, and a sample with 30% of its footprint under-covered reports a TMB about 30% low.

## The catalogues

Four resources are cited interchangeably and are not interchangeable. Each has a design that determines the questions it answers.

### COSMIC

COSMIC is a curated aggregation of the published and submitted somatic mutation literature plus reprocessed cohorts, not a cohort. Release v105 (17 November 2026) holds 5,949,855 coding mutations over 1,572,581 samples. It supplies three derived products: the Cancer Gene Census (593 Tier 1 and 177 Tier 2 genes at v105), the Hallmarks of Cancer annotations, and the Cancer Mutation Census, which at v105 tiers coding mutations into 2,204 Tier 1, 400 Tier 2, 59,940 Tier 3 and 5,806,140 Tier 4 on GRCh37. Mutational Signatures v3.6 (May 2026) is hosted alongside it.

What it supports: looking up whether a specific variant has been observed before, in what tumour types, and with what curated interpretation; gene-level driver annotation; signature reference profiles.

What it cannot support: any frequency or rate estimate. A mutation's COSMIC count is the number of times it was reported, which depends on how often its gene was sequenced, how interesting it was, and which panels include it. Treating a COSMIC count as a population frequency produces a strong bias toward genes that were already believed to be drivers, and using COSMIC recurrence as evidence of recurrence is circular. Access is free for academic use under registration and requires a commercial licence otherwise, which matters for pipelines shipped to industry.

### TCGA

TCGA sequenced roughly 11,000 patients across 33 cancer types, predominantly whole exome with matched normal (usually blood), plus RNA-seq, methylation arrays and SNP arrays on the same specimens. The canonical mutation callset is MC3 (Ellrott et al., *Cell Systems* 2018): 10,510 tumour-normal pairs processed through seven callers (MuTect, VarScan2, Indelocator, Pindel, SomaticSniper, RADIA, MuSE), merged by allele (Pindel calls by proximity), with artefact filters for oxoG, strand bias, contamination (ContEst above 4% removed the sample), a panel of normals, and common-in-ExAC. The controlled-access MAF carries 22,485,627 variants; the open-access MAF carries 3,600,963 variants over 10,295 tumours after removing single-caller calls and all non-exonic positions; 2,907,335 high-confidence mutations remain after filtering.

What it supports: multi-omic integration on identical specimens, which no other cohort of this size offers; coding driver discovery; subtype discovery.

What it cannot support: non-coding driver discovery or signature extraction at genome scale, because the assay is exome capture. Structural variant analysis beyond what SNP arrays give. Clonal reconstruction at any depth, because exome coverage over a sparse mutation set yields too few informative variants (Ch. 52). Treatment-response questions, because most specimens are treatment-naive primary resections. The open-access MAF's germline-protective filters remove true somatic calls in low-normal-depth regions, so it is not a complete somatic callset, and controlled access through dbGaP is required for the full one.

### PCAWG

PCAWG is the whole-genome counterpart: 2,778 samples from 2,658 donors across 38 tumour types, with mean normal coverage 39x and bimodal tumour coverage at modes of 38x and 60x. Somatic calls are a consensus of three independent pipelines under a two-plus rule, a call retained when at least two of three pipelines agree. The whitelisted analysis set is 2,583 donors.

What it supports: everything that requires the non-coding genome. Mutational signature extraction at the depth the method needs, structural variant and complex-event reconstruction, non-coding driver screens, clonal reconstruction, retrotransposition, telomere and mitochondrial analysis.

What it cannot support: rare-tumour or subtype-specific conclusions, because per-type cohorts run from tens to a few hundred donors. Low-coverage detection of subclones below roughly 10% cellular fraction at 38x. Treatment-response analysis, again because the cohort is dominated by primary untreated tumours; a large fraction of specimens is FFPE-era material whose deamination artefacts were filtered at the cost of sensitivity for genuine C>T. Access is controlled through ICGC DACO and dbGaP, with jurisdiction-specific restrictions that prevent some donors' data from leaving approved compute environments at all, which forces the analysis to the data rather than the reverse.

### GENIE

AACR Project GENIE is a registry of clinical-grade targeted panel sequencing contributed by participating cancer centres, released twice yearly. Release 19.0-public (January 2026) carries 271,837 sequenced samples from 227,696 patients. Seventeen of nineteen contributing centres at the 2024 data guide performed tumour-only sequencing; MSK-IMPACT and a few others are tumour-normal. Germline variants are filtered out of every release, by gnomAD allele frequency above 0.0005, a whitelist of loci where somatic events are known to occur, the Chang et al. hotspot list, and clonal-haematopoiesis-associated positions, with the data guide acknowledging residual risk of inadvertent germline release. Access requires agreement to terms through Synapse or cBioPortal, with no redistribution.

What it supports: prevalence of specific actionable alterations in real clinical populations, at a sample size no research cohort reaches; rare-alteration discovery by sheer N; real-world treatment context through the Biopharma Collaborative sub-cohorts, which add curated outcomes for defined disease cohorts.

What it cannot support: anything requiring uniform ascertainment. Panels range from a few dozen to several hundred genes with different footprints and different reported alteration types, so an alteration's apparent frequency is confounded with which centres sequence that gene. Mutational signature analysis is effectively impossible on panel footprints. TMB is not standardised across contributing assays. The population is enriched for advanced and metastatic disease at tertiary centres, which is a different population from TCGA's resected primaries in both biology and treatment history, and some contributing cohorts are trial-selected. Germline analysis is barred by design, and the germline filters themselves remove true somatic mutations at CHIP-associated and hotspot-adjacent positions.

### Choosing among them

| Cohort | Assay | Matched normal | Coverage | Access | Primary ascertainment |
|---|---|---|---|---|---|
| COSMIC v105 | Aggregated, heterogeneous | Varies by source | Varies | Free academic, commercial licence | Publication and submission bias toward known genes |
| TCGA MC3 | WES (+ arrays, RNA) | Yes, blood or normal tissue | ~100x tumour exome | Open MAF plus dbGaP controlled | Treatment-naive primary resections, 33 types |
| PCAWG | WGS | Yes | 38x/60x tumour, 39x normal | ICGC DACO, jurisdiction-limited | Primary tumours, 38 types, ICGC donor selection |
| GENIE 19.0 | Targeted panels, mostly tumour-only | Mostly no | Several hundred x, panel-restricted | Terms-of-use, Synapse/cBioPortal | Clinically sequenced, advanced/metastatic enriched |
| Hartwig | WGS | Yes, blood | 106x tumour, 38x normal median | Controlled, data request | Metastatic, fresh-frozen biopsy, purity >20% |

The Hartwig Medical Foundation cohort is the complement to PCAWG on the axis that matters most for therapy: 2,520 tumour-normal genomes from 2,399 patients with metastatic solid tumours, fresh-frozen core needle biopsies with more than 30% tumour cellularity by histology, samples below 20% PURPLE-estimated purity excluded (Priestley et al., *Nature* 2019). Compared with PCAWG, SNV load was mostly not significantly different, while indels, MNVs and SVs were significantly higher across nearly all cancer types, with prostate showing more than a fourfold increase in MNVs, indels and SVs; after adjusting for depth and pipeline differences most classes became comparable, with prostate retaining roughly twice the TMB. The fresh-frozen and purity requirements are the cohort's defining ascertainment: tumours that cannot be biopsied to that standard are absent.

Two pooling errors recur. Combining panel and exome callsets to estimate any rate per megabase compares quantities measured over different and gene-biased territories. Combining cohorts with different matched-normal availability conflates somatic calls with germline leakage, in a direction that varies with the ancestry composition of each cohort, since population-frequency germline filtering is least effective for ancestries under-represented in gnomAD (Ch. 48).
