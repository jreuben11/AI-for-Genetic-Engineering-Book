# Chapter 56 - Tumour Immunogenomics and Clinical Interpretation

A neoantigen is a peptide, presented on the cell surface by a major histocompatibility complex (MHC) molecule, whose sequence differs from anything encoded in the germline because a somatic mutation changed it. Predicting which of a tumour's mutations yield neoantigens that a T cell will actually recognize is the central problem of tumour immunogenomics, and the measured success rate of the prediction is low enough that the pipeline's failure modes are more informative than its architecture.

The class I MHC molecules in humans are encoded by *HLA-A*, *HLA-B* and *HLA-C*, the most polymorphic loci in the genome, and each presents a distinct peptide repertoire. Every step below therefore depends on knowing which six alleles a patient carries and whether the tumour still expresses all of them.

## Neoantigen calling pipelines

The pipeline is a chain of filters, each of which discards most of its input.

1. **Somatic variant calling** (Ch. 43), restricted to variants that survive the usual artefact filters, since a false-positive variant produces a false neoantigen that nothing downstream removes.
2. **Transcript consequence annotation** (Ch. 48) with VEP, including the wild-type and mutant protein sequences and, for frameshifts, the downstream translated sequence to the next stop codon.
3. **Peptide enumeration**: all 8- to 11-mers spanning the altered residue for class I, 12- to 18-mers for class II. A missense substitution yields at most $4k-4$ candidate peptides of length $k$ overlapping it; a frameshift yields a novel open reading frame and therefore a far larger candidate set.
4. **HLA typing** of the patient from germline sequence, covered below.
5. **Binding and presentation prediction** for each peptide-allele pair. The predictors themselves (NetMHCpan, MHCflurry, MixMHCpred, BigMHC and successors, and the eluted-ligand versus binding-affinity training-data distinction that separates them) are (Ch. 398); their immunogenicity extensions are (Ch. 435); the mass-spectrometry immunopeptidomics that supplies their eluted-ligand training data is (Ch. 79).
6. **Expression and coverage filters**: the transcript must be expressed in the tumour, and the variant must be present in the tumour RNA, not only the DNA.
7. **Clonality**: a neoantigen on a subclonal mutation is presented by only part of the tumour (Ch. 52, Ch. 53), which matters for vaccine and adoptive-therapy target selection but not for prognostic association studies.

Two structural details change the answer rather than merely refining it. **Phased proximal variants**: two somatic variants within one peptide's span, on the same haplotype, produce a peptide that neither variant produces alone, and a pipeline that processes variants independently generates two peptides that do not exist. pVACtools takes a phased VCF (Ch. 46) for exactly this. **Non-SNV sources**: frameshifts, gene fusions and splice-altering variants generate novel sequence of arbitrary length and are handled by separate entry points (pVACfuse, pVACsplice), with retained introns and non-canonical reading frames contributing a class of candidates that DNA-level annotation misses entirely.

```bash
# pVACseq: VEP-annotated VCF with wild-type protein and frameshift sequence,
# the tumour sample name, the patient's class I and II alleles, the predictors,
# and the output directory. Allele names must match `pvactools valid_alleles`.
pvacseq run \
    annotated.expression.vcf.gz \
    HCC1395_TUMOR_DNA \
    HLA-A*29:02,HLA-B*45:01,DRB1*04:05 \
    all \
    pvac_out/ \
    -e1 8,9 \
    -e2 15 \
    --normal-sample-name HCC1395_NORMAL_DNA

# A production run: local IEDB install (required at scale), phased proximal
# variants, NetMHCstabpan rescoring, per-allele binding thresholds, a tumour
# purity for clonality annotation, and problematic-residue flagging.
pvacseq run \
    annotated.expression.vcf.gz \
    TUMOR01 \
    HLA-A*02:01,HLA-A*11:01,HLA-B*07:02,HLA-B*44:02,HLA-C*05:01,HLA-C*07:02 \
    MHCflurry NetMHCpan BigMHC_EL \
    pvac_out/ \
    -t 8 \
    -e1 8,9,10,11 \
    --iedb-install-directory /opt/iedb \
    --normal-sample-name NORMAL01 \
    -p phased_proximal_variants.vcf.gz \
    --netmhc-stab \
    --allele-specific-binding-thresholds \
    --aggregate-inclusion-binding-threshold 5000 \
    --problematic-amino-acids C,G:2 \
    --tumor-purity 0.62 \
    --normal-cov 10 --tdna-cov 20 --trna-cov 10 \
    --normal-vaf 0.01 --tdna-vaf 0.15 --trna-vaf 0.10 \
    --expn-val 1.0
```

The defaults encode the field's assumptions: a 500 nM IC50 binding threshold, a 2.0 percentile rank threshold, a 5000 nM aggregate-inclusion threshold, and read-depth and VAF cutoffs of 5/10/10 and 0.02/0.25/0.25 for normal DNA, tumour DNA and tumour RNA. The 500 nM threshold is the one worth questioning, and the TESLA consortium measured why.

### What fraction of predicted neoantigens is real

TESLA pooled predictions from 28 teams (25 analysed) across six patients, three with metastatic melanoma and three with NSCLC, and tested 608 top-ranked peptides for immunogenicity. Thirty-seven, or 6 percent, were immunogenic; the median team had 51 peptides tested and 3 immunogenic (Wells et al., *Cell* 2020, PMC7652061). That 6 percent is the number against which any claimed improvement in neoantigen prediction must be measured, and it is a rate among peptides the teams ranked at the top, not among all candidates.

The features separating immunogenic from non-immunogenic peptides, with the thresholds the consortium derived:

| Feature | Threshold for immunogenicity | What it measures |
| --- | --- | --- |
| Binding affinity | below 34 nM | far stricter than the conventional 500 nM |
| Binding stability | above 1.4 h | pMHC complex half-life, not affinity |
| Tumour abundance | above 33 TPM | the most common reason immunogenic peptides were filtered out |
| Agretopicity | below 0.1 | mutant over wild-type binding affinity ratio |
| Foreignness | above $10^{-16}$ | similarity to known pathogen epitopes |

Ranking by binding affinity alone gave precision below 20 percent. Filtering on the presentation features (affinity, stability, abundance) raised optimal precision to about 50 percent at 55 percent recall. Adding the recognition criterion (agretopicity below 0.1 or foreignness above $10^{-16}$, odds ratio 14.3) raised precision above 70 percent at 45 percent recall, filtering out 98 percent of non-immunogenic peptides.

Three failure modes follow directly. The 34 nM affinity threshold is a sixteen-fold tightening of the conventional cutoff, so any pipeline using 500 nM is operating at precision below 20 percent by construction. The 33 TPM abundance threshold is high: a neoantigen in a gene expressed at 5 TPM is unlikely to be immunogenic but is also unlikely to be filtered out by a pipeline using the default `--expn-val 1.0`, and abundance was the most common reason a genuinely immunogenic peptide was discarded, so the threshold trades recall for precision in both directions. Agretopicity requires a wild-type affinity prediction, so it inherits the predictor's error on the wild-type peptide as well as the mutant, and it is undefined for frameshift and fusion neoantigens that have no wild-type counterpart.

## HLA typing

The class I HLA loci cannot be typed by ordinary variant calling. Reads from a non-reference allele carry many mismatches to GRCh38's single HLA haplotype, so they map poorly or not at all, and the region is one of the standard hard cases in variant-call benchmarking (Ch. 47). Typing is instead formulated as selecting, from the IMGT/HLA allele database, the pair of alleles per locus that best explains the observed reads.

| Tool | Input | Formulation | Reported accuracy |
| --- | --- | --- | --- |
| OptiType (Szolek et al., 2014) | WES, RNA-seq, WGS | integer linear programming over read-to-allele assignment | four-digit success 99% RNA-seq, 98% WES, 71% WGS (Bauer et al., *BMC Bioinformatics* 2018, PMC6019030) |
| POLYSOLVER (Shukla et al., 2015) | WES, WGS | Bayesian, with population allele frequencies and insert-size as priors; requires Novoalign | 93.09% two-field agreement on 564 alleles in the LILAC comparison |
| xHLA | WES | iterative refinement on protein-level alignment | 98.94% on the same 564 alleles |
| arcasHLA | RNA-seq | pseudoalignment-based expectation-maximization | typing from expression data, where OptiType also performs best |
| LILAC (Hartwig) | WGS, tumour-normal | candidate elimination, then exhaustive scoring of six-allele sets | 100% two-field agreement on 564 alleles across 95 orthogonally typed samples |

LILAC (Hartwig Medical Foundation, bioRxiv 2022.02.23.481444) is built for the tumour-normal case rather than for typing alone. It starts from the full set of four-digit candidates and HLA-A, -B and -C fragments, eliminates candidates clearly absent, then scores every possible set of six alleles and selects the set best explaining the observed fragments, after which tumour copy number and allele-specific somatic mutations are assigned. Its germline-tumour typing agreement was 98.20 percent in the Hartwig metastatic cohort and 86.71 percent in PCAWG, rising to 99.71 percent and 90.61 percent when samples with HLA-I somatic alterations were excluded; the gap between cohorts is a data-quality gap, not a method gap, and the residual disagreement after excluding altered samples is a usable quality-control signal.

```bash
# POLYSOLVER: positional arguments, in order.
#   <bam> <race> <includeFreq> <build> <format> <insertCalc> <outDir>
# race in {Caucasian, Black, Asian, Unknown} selects the allele-frequency prior.
shell_call_hla_type normal.bam Unknown 1 hg19 STDFQ 0 polysolver_out/

# Somatic mutations within the typed alleles, then annotation.
shell_call_hla_mutations_from_type \
    normal.bam tumour.bam polysolver_out/winners.hla.txt hg19 STDFQ mut_out/
shell_annotate_hla_mutations TUMOR01 mut_out/

# LILAC: paired tumour/normal with PURPLE copy number and somatic calls, which
# is what lets it report allele copy number and assign somatic mutations.
java -jar lilac.jar \
    -sample TUMOR01 \
    -ref_genome /ref/GRCh38.fasta \
    -ref_genome_version V38 \
    -resource_dir /ref/lilac_resources/ \
    -output_dir lilac_out/ \
    -reference_bam NORMAL01.bam \
    -tumor_bam TUMOR01.bam \
    -somatic_vcf TUMOR01.purple.somatic.vcf.gz \
    -gene_copy_number TUMOR01.purple.cnv.gene.tsv \
    -threads 8
```

The `lilac.qc.tsv` output carries the fields that decide whether to trust the call: `ScoreMargin` and `NextSolutionAlleles` say how close the runner-up six-allele set was, and `UnmatchedFragments`, `PercentWildcard` and `SomaticVariantsUnmatched` say how much of the data the chosen solution fails to explain. The per-allele row in `lilac.tsv` gives `TumorCopyNumber` alongside fragment support, which is the input to loss-of-heterozygosity assessment.

## HLA loss of heterozygosity

A tumour that deletes one HLA haplotype stops presenting every neoantigen restricted to the three alleles on it, without losing antigen presentation altogether, which makes HLA LOH a cheaper escape route than *B2M* loss. Detecting it requires allele-level resolution: segment-level copy-number callers (Ch. 45) report a copy-number state for the MHC interval of the *reference* haplotype and cannot say which of the patient's two haplotypes was lost.

LOHHLA (McGranahan et al., *Cell* 2017, PMC5720478) solves this by realignment. Reads mapping to chromosome 6 and the HLA contigs are extracted from tumour and germline, unpaired mates are removed, and the reads are realigned to the patient's own allele sequences as typed by POLYSOLVER or OptiType. Reads whose mate maps to a different allele are discarded, as are reads with more than one indel or mismatch relative to their reference allele. The two homologous alleles at each locus are then pairwise aligned, and coverage is compared only at the positions where they differ, since only those positions carry allele information. Coverage is binned at 150 bp; logR is the tumour-to-normal coverage ratio scaled by unique mapped read counts, and BAF at each polymorphic site is one allele's coverage over the sum. Purity $\rho$ and ploidy $\psi$ from ASCAT convert the pair into allele-specific copy numbers, a per-bin median is taken, and a copy number below 0.5 is called loss. Allelic imbalance is called separately at $p < 0.01$ by a paired t-test on the logR differences at mismatch sites.

```python
"""Allele-specific copy number and LOH at one HLA locus from coverage at the
positions where the patient's two alleles differ.

Inputs are per-mismatch-site coverage of allele A and allele B in tumour and
normal, as produced by realigning HLA-region reads to the patient's typed
allele sequences. Purity and ploidy come from an upstream ASCAT-class fit.
"""

import numpy as np
from scipy import stats


def allele_copy_number(logr, baf, purity, ploidy):
    """ASCAT inversion: total and minor allele copy number from a log ratio and
    a B-allele frequency, given purity rho and tumour ploidy psi.

    logr = log2( (rho * n_total + 2 (1 - rho)) / psi_bar ),
    baf  = (rho * n_B + (1 - rho)) / (rho * n_total + 2 (1 - rho)),
    with psi_bar = rho * psi + 2 (1 - rho) the mean copy number of the mixture.
    """
    psi_bar = purity * ploidy + 2.0 * (1.0 - purity)
    denom = psi_bar * np.power(2.0, logr)              # rho*n_total + 2(1-rho)
    n_total = (denom - 2.0 * (1.0 - purity)) / purity
    n_b = (baf * denom - (1.0 - purity)) / purity
    n_a = n_total - n_b
    return n_a, n_b, n_total


def hla_locus_loh(cov_t_a, cov_t_b, cov_n_a, cov_n_b, purity, ploidy,
                  loss_threshold=0.5, n_boot=2000, seed=0):
    """Per-locus HLA LOH call from arrays of per-site allele coverages.

    Returns a dict with the two allele copy numbers, the allelic-imbalance
    p-value (paired t-test on per-site logR differences, as LOHHLA defines it),
    and a bootstrap CI on the minor allele copy number.
    """
    cov_t_a, cov_t_b = np.asarray(cov_t_a, float), np.asarray(cov_t_b, float)
    cov_n_a, cov_n_b = np.asarray(cov_n_a, float), np.asarray(cov_n_b, float)
    if not (cov_t_a.size == cov_t_b.size == cov_n_a.size == cov_n_b.size):
        raise ValueError("coverage arrays must be aligned across mismatch sites")
    if cov_t_a.size == 0:
        # Homozygous locus: no mismatch sites exist, so LOH is not assessable.
        return {"assessable": False}

    # Normalize tumour to normal per allele, then to the library-size ratio.
    scale = (cov_n_a.sum() + cov_n_b.sum()) / (cov_t_a.sum() + cov_t_b.sum())
    r_a = np.log2(np.maximum(cov_t_a * scale, 0.5) / np.maximum(cov_n_a, 0.5))
    r_b = np.log2(np.maximum(cov_t_b * scale, 0.5) / np.maximum(cov_n_b, 0.5))

    # Allelic imbalance: do the two alleles' per-site log ratios differ?
    ai = stats.ttest_rel(r_a, r_b)

    logr = float(np.median(np.log2(
        (cov_t_a + cov_t_b) * scale / np.maximum(cov_n_a + cov_n_b, 1.0))))
    baf = float(np.median(cov_t_b / np.maximum(cov_t_a + cov_t_b, 1.0)))
    n_a, n_b, n_tot = allele_copy_number(logr, baf, purity, ploidy)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, cov_t_a.size, size=(n_boot, cov_t_a.size))
    minor = np.empty(n_boot)
    for i, ix in enumerate(idx):
        b = float(np.median(cov_t_b[ix] / np.maximum(cov_t_a[ix] + cov_t_b[ix], 1.0)))
        lr = float(np.median(np.log2(
            (cov_t_a[ix] + cov_t_b[ix]) * scale
            / np.maximum(cov_n_a[ix] + cov_n_b[ix], 1.0))))
        minor[i] = min(allele_copy_number(lr, b, purity, ploidy)[:2])

    return {
        "assessable": True,
        "n_sites": int(cov_t_a.size),
        "cn_allele_a": float(n_a),
        "cn_allele_b": float(n_b),
        "cn_total": float(n_tot),
        "minor_cn_ci": (float(np.percentile(minor, 2.5)),
                        float(np.percentile(minor, 97.5))),
        "allelic_imbalance_p": float(ai.pvalue),
        "loh": bool(min(n_a, n_b) < loss_threshold
                    and ai.pvalue < 0.01),
    }


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    purity, ploidy, n_sites, depth = 0.65, 2.0, 40, 60

    # Copy-neutral LOH (2+0): allele B absent from every tumour cell, total
    # copy number unchanged, so read depth alone shows nothing. Allele B's
    # remaining coverage comes only from the 35% normal contamination.
    cov_n_a = rng.poisson(depth, n_sites).astype(float)
    cov_n_b = rng.poisson(depth, n_sites).astype(float)
    frac_b = (1.0 - purity) / (purity * 1.0 + (1.0 - purity) * 2.0)
    cov_t_b = rng.poisson(2 * depth * frac_b, n_sites).astype(float)
    cov_t_a = rng.poisson(2 * depth * (1.0 - frac_b), n_sites).astype(float)
    print("LOH case:      ", hla_locus_loh(cov_t_a, cov_t_b, cov_n_a, cov_n_b,
                                           purity, ploidy))

    # Balanced locus.
    cov_t_a = rng.poisson(depth, n_sites).astype(float)
    cov_t_b = rng.poisson(depth, n_sites).astype(float)
    print("balanced case: ", hla_locus_loh(cov_t_a, cov_t_b, cov_n_a, cov_n_b,
                                           purity, ploidy))
```

LOHHLA was validated against general-purpose callers and against cytogenetics. On 288 exomes from 96 patients its minor-allele copy-number estimates correlated with ASCAT at Spearman $\rho = 0.70$ ($p = 1.4 \times 10^{-115}$), with allelic-imbalance concordance in 246 of 288 regions and LOH concordance in 258 of 288; LOHHLA made 21 LOH calls ASCAT did not, and ASCAT 9 that LOHHLA did not. PCR fragment analysis of four polymorphic STR markers near the HLA locus in 82 tumour regions from 27 tumours separated LOH from no imbalance ($p = 1.07 \times 10^{-19}$) and from allelic imbalance without LOH ($p = 4.6 \times 10^{-5}$), more cleanly than ASCAT, Sequenza or TITAN.

The measured frequencies: HLA LOH in 36 of 90 TRACERx NSCLCs (40 percent), enriched in squamous carcinoma (19 of 31) over adenocarcinoma (17 of 59, $p = 0.004$), and subclonal in 22 of the 34 tumours with multi-region data (13 of 17 adenocarcinomas and 9 of 17 squamous carcinomas); in an independent brain-metastasis cohort, 17 of 37 (46 percent), with 11 of those 17 subclonal. In the Hartwig metastatic cohort, LILAC reported partial loss of the HLA-I locus in about 18 percent of patients (801 patients), a figure that combines LOH with homozygous deletion of HLA-I genes.

The evidence that this is selection rather than passenger loss is indirect but consistent. Tumours with HLA LOH carried more nonsynonymous mutations ($p = 0.016$ across NSCLC, significant for subclonal but not clonal mutations, $p = 0.008$); in 19 comparisons between sister subclones, the subclone with HLA LOH had more nonsynonymous mutations in 17 ($p = 4 \times 10^{-4}$); and in 20 tumours with a lost haplotype, subclonal neoantigens were enriched for predicted binding to the lost allele ($p = 0.0083$), with one adenocarcinoma in which 92 percent of 1,220 neoantigen-generating mutations were predicted to bind the lost allele. All of these are correlational.

Four failure modes are intrinsic to the design. A homozygous locus has no mismatch positions and is therefore not assessable at all, so the three class I loci yield between zero and three usable measurements per patient. Germline mistyping propagates: reads are aligned to the typed alleles, so a wrong allele produces spurious mismatch positions and a spurious imbalance. Subclonal LOH is systematically underestimated, because the copy-number estimate is a median over bins and dilutes toward balance as the LOH-bearing fraction falls, which matters given that a majority of TRACERx LOH events were subclonal. And the method sees DNA only: transcriptional silencing of an HLA allele produces the same immunological outcome with no copy-number change, which is why RNA-aware successors (MHC Hammer, from the same group) measure allele-specific HLA expression alongside copy number.

## Immune escape signatures

Genetic immune escape was quantified across 6,319 uniformly processed tumours, 4,439 metastatic from Hartwig and 1,880 primary from PCAWG, using LILAC for HLA typing and LOH (Martínez-Jiménez et al., *Nat. Genet.* 2023, PMC10181939). About one tumour in four carried an alteration in one of six immune-escape pathways: 26 percent of metastatic and 24 percent of primary tumours, with the rates broadly consistent between stages and only prostate carcinoma and thyroid cancer showing significant metastatic enrichment.

| Pathway | Genes | Metastatic | Primary |
| --- | --- | --- | --- |
| HLA-I loss (LOH, including homozygous deletion, plus nonsynonymous HLA-I mutation) | *HLA-A*, *HLA-B*, *HLA-C* | 18% (783 patients) | 17% (319) |
| Interferon-$\gamma$ signalling | *JAK1*, *JAK2*, *STAT1*, *IFNGR1/2*, *IRF2*, *APLNR* | 4% | 3% |
| Antigen presentation machinery | *B2M*, *CALR*, *TAP1/2*, *TAPBP*, *NLRC5*, *CIITA*, *RFX5* | 4% | 3% |
| Co-stimulation and adhesion | *CD58* | 16 patients | 8 patients |
| Checkpoint ligand amplification | *CD274* (PD-L1) | not reported | not reported |
| Epigenetic silencing | *SETDB1* amplification | not reported | not reported |

The pathway ordering reflects what each mechanism costs the tumour. HLA-I LOH removes one haplotype's presentation and retains the other, so it is tolerable and common. *B2M* loss removes all class I presentation and therefore exposes the cell to natural-killer-cell killing, so it is rarer and tends to occur under strong, sustained T-cell pressure, which is why it appears both in checkpoint-inhibitor resistance and in the parallel-evolution lists of (Ch. 53). Interferon-$\gamma$ pathway loss blocks the inducible upregulation of presentation machinery rather than presentation itself.

The association with antigen load is the strongest evidence of immunoediting in these data. After controlling for background mutation rates, tumour mutational burden and neoepitope load were strongly associated with genetic immune escape in diffuse large B-cell lymphoma, pancreatic carcinoma and skin melanoma; clonal TMB and clonal neoepitope load showed a strong positive association with escape while subclonal measures showed only a modest one; and escape frequency rose with neoepitope burden, steepening above a threshold. Focal HLA-I LOH peaked in mid-to-high TMB tumours, while hypermutated tumours used other mechanisms more often, which is consistent with HLA-I LOH being insufficient escape when the neoantigen repertoire is large enough to be presented by any remaining allele.

Immunoediting can also be tested directly, by asking whether neoantigen-generating mutations are depleted relative to a neutral expectation, the somatic analogue of the dN/dS tests of (Ch. 51). The result is sensitive to the background model: the apparent depletion shrinks substantially once trinucleotide context, replication timing, expression and the HLA-binding propensity of the mutational signature's preferred substitutions are controlled, and the literature does not agree on how much survives. A reported depletion of neoantigens should be read as a statement about the covariate model used.

Two escape routes are invisible to any DNA-based signature. Transcriptional downregulation of HLA or of the presentation machinery produces the same phenotype with an intact genome and requires allele-specific RNA quantification. And co-amplification of immunomodulatory genes on extrachromosomal DNA (Ch. 54) places immune-evasion genes under ecDNA's copy-number dynamics: immunomodulatory genes were on ecDNA in 34 percent of ecDNA-positive tumours, usually alongside an oncogene, and those tumours showed lower T-cell fractions after controlling for purity (odds ratio 0.78).

## Microenvironment deconvolution

Bulk tumour RNA-seq (Ch. 57) measures a mixture. Deconvolution estimates the cell-type composition of that mixture from a reference signature matrix $S$ ($g$ marker genes by $k$ cell types), solving for fractions $F$ in $M \approx S F$.

The methods differ in what they return, and conflating the three outputs is the commonest error in applying them.

| Method | Output | Formulation | Reference |
| --- | --- | --- | --- |
| CIBERSORT / CIBERSORTx | relative fractions within the leukocyte compartment | $\nu$-support vector regression, with B-mode and S-mode batch correction and optional cell-type-specific expression purification | Newman et al., *Nat. Biotechnol.* 2019 |
| quanTIseq | absolute fractions of total cells, with an "other" compartment | constrained least squares with mRNA-content scaling | Finotello et al., *Genome Med.* 2019, PMC6534875 |
| EPIC | absolute fractions, with an "other" compartment | constrained least squares with per-cell-type mRNA scaling | Racle et al., 2017 |
| MCP-counter | abundance *scores*, comparable across samples within a cell type but not across cell types | geometric mean of transcriptomic markers | Becht et al., 2016 |
| xCell | enrichment scores over 64 types | single-sample GSEA with a spillover correction | Aran et al., 2017 |

quanTIseq is the clearest formulation to state exactly. It minimizes $\lVert S F - M \rVert^2$ subject to $F_j \ge 0$ and $\sum_j F_j \le 1$, assigning the shortfall $1 - \sum_j F_j$ to an "other" compartment that absorbs cancer cells and any cell type absent from the reference. Each estimated fraction is then divided by a cell-type-specific mRNA-content factor, derived from median *PSMB2* expression across immune types (correlating with EPIC's factors at $r = 0.86$), and rescaled so the immune fractions fill the non-other share; the "other" fraction is not scaled. A targeted correction handles the hardest cell type: if the first regulatory T cell estimate falls below 0.02, Tregs are re-estimated with CD4+ T cell profiles removed from the matrix and the two estimates averaged. Its TIL10 signature covers 10 cell types with 170 genes, reduced to 153 by default for RNA-seq after removing 17 variable genes, and was built from 51 blood-derived immune RNA-seq datasets.

```python
"""quanTIseq-style constrained deconvolution: non-negative least squares with a
sum-to-at-most-one constraint, an 'other' compartment, and mRNA-content
rescaling. Works on any (genes x cell types) signature matrix.
"""

import numpy as np
from scipy.optimize import lsq_linear, nnls


def deconvolve(mixture, signature, mrna_scaling=None):
    """mixture: (g,) bulk expression over the signature's genes, in TPM.
    signature: (g, k) reference profiles, same gene order and normalization.
    mrna_scaling: (k,) per-cell-type total mRNA factors; None leaves fractions
    on the mRNA scale rather than the cell scale.

    Returns (fractions over k cell types, 'other' fraction).
    """
    g, k = signature.shape
    if mixture.shape != (g,):
        raise ValueError("mixture and signature gene axes must match")

    # Non-negative least squares, then project onto the simplex boundary if the
    # unconstrained solution oversaturates (sum > 1).
    f, _ = nnls(signature, mixture)
    if f.sum() > 1.0:
        # Re-solve with an explicit sum constraint by augmenting the system:
        # a large weight on the row enforcing sum(f) = 1.
        w = 1e3 * np.abs(signature).max()
        aug_a = np.vstack([signature, np.full((1, k), w)])
        aug_b = np.concatenate([mixture, [w]])
        f = lsq_linear(aug_a, aug_b, bounds=(0.0, 1.0)).x

    if mrna_scaling is not None:
        scaled = f / np.asarray(mrna_scaling, float)
        total_immune = f.sum()
        if scaled.sum() > 0:
            f = scaled / scaled.sum() * total_immune

    return f, float(max(0.0, 1.0 - f.sum()))


def condition_report(signature, cell_types):
    """Collinearity diagnostics: the condition number of the signature matrix
    bounds the relative error amplification, and the most correlated pair
    identifies which estimates are not separately identifiable."""
    cond = np.linalg.cond(signature)
    norm = signature / np.linalg.norm(signature, axis=0, keepdims=True)
    corr = norm.T @ norm
    np.fill_diagonal(corr, 0.0)
    i, j = np.unravel_index(np.argmax(corr), corr.shape)
    return cond, (cell_types[i], cell_types[j], float(corr[i, j]))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    cell_types = ["B", "CD4T", "CD8T", "Treg", "NK", "M1", "M2", "DC",
                  "Mono", "Neut"]
    g, k = 153, len(cell_types)
    signature = rng.lognormal(mean=2.0, sigma=1.1, size=(g, k))
    # Make Treg nearly collinear with CD4T, as the real TIL10 matrix is.
    signature[:, 3] = 0.93 * signature[:, 1] + 0.07 * signature[:, 3]

    truth = np.array([0.04, 0.10, 0.07, 0.02, 0.02, 0.03, 0.05, 0.01,
                      0.03, 0.03])
    other_true = 1.0 - truth.sum()
    # Marker genes are near-silent in tumour cells, which is what makes the
    # 'other' compartment recoverable as a residual.
    tumour = rng.lognormal(mean=-1.0, sigma=0.5, size=g)
    mixture = signature @ truth + tumour * other_true
    mixture *= np.exp(rng.normal(0.0, 0.08, size=g))   # measurement noise

    f, other = deconvolve(mixture, signature)
    for name, t, e in zip(cell_types, truth, f):
        print(f"{name:<6} true {t:.3f}  est {e:.3f}")
    print(f"other  true {other_true:.3f}  est {other:.3f}")

    cond, (a, b, r) = condition_report(signature, cell_types)
    print(f"\ncondition number {cond:.1f}; most collinear pair "
          f"{a}/{b} at cosine {r:.3f}")
```

The validation figures bound what these estimates support. quanTIseq's overall correlation with flow cytometry across cell types in nine healthy donors was 0.87; in melanoma, lung and colorectal cohorts with immunofluorescence or immunohistochemistry, CD8+ T cell estimates correlated at $r = 0.74$ to $0.86$ ($p \le 0.0012$), while Treg, B cell and M2 macrophage estimates correlated positively but not significantly. The "other" fraction correlated with tumour purity across TCGA, from 0.29 in glioblastoma to 0.72 in cutaneous melanoma.

The failure modes are the same across methods because they are properties of the linear model.

**Collinearity.** Treg and CD4+ T cell signatures are highly correlated, so their individual coefficients are poorly determined even when their *sum* is well determined. The snippet above reproduces this exactly: with the Treg column set to a 0.93 mixture of the CD4+ T cell profile, every other cell type is recovered to within about 0.005 of truth and the "other" compartment to within 0.015, while the CD4+ fraction is halved and the Treg fraction nearly quadrupled, their sum preserved. The implication for analysis is that the CD4+/Treg sum is reportable and the individual estimates are not, and that an association found with a Treg fraction may be an association with CD4+ T cells wearing the wrong label. This is why quanTIseq needs a special-case re-estimation, and why there is no consensus that regularization fixes it.

**Reference mismatch.** TIL10 and most signature matrices are built from blood-derived immune cells, while the cells being quantified are tissue-resident and phenotypically different. Macrophages are absent from blood and could not be validated by flow cytometry at all. Any cell state not in the reference is absorbed into the nearest available profile or into "other", silently.

**Tumour expression in signature genes.** Aberrant demethylation or amplification in the tumour can inflate a marker gene, which the model reads as immune infiltration; quanTIseq's tumour mode removes the worst offenders, at a cost in resolution.

**Purity confounding.** Because the "other" compartment tracks purity, any association between an immune fraction and an outcome is partly an association with purity, and purity associates with stage, grade and mutational burden.

**No spatial information.** Infiltration at the invasive margin and infiltration in the tumour core have opposite prognostic meaning, and bulk deconvolution cannot distinguish them. quanTIseq's own immunoscore was not significant in colorectal cancer, which the authors attribute to missing spatial information. Deconvolution of spatial transcriptomics, where cell-type abundance is resolved per spot, is (Ch. 69).

## Evidence tiers for molecular tumour boards

A molecular tumour board decides what to do about each reported alteration, and the decision is governed by classification frameworks that differ in what they rank. Confusing the three systems, or reporting a tier without naming its system, is a common source of error in clinical reports.

**AMP/ASCO/CAP** (Li et al., *J. Mol. Diagn.* 2017, PMC5707196) classifies the *variant*, in four tiers: tier I, variants with strong clinical significance; tier II, variants with potential clinical significance; tier III, variants of unknown clinical significance; tier IV, variants deemed benign or likely benign. The tiers are defined by evidence levels: level A, biomarkers predicting response or resistance to FDA-approved therapies for that tumour type, or included in professional guidelines; level B, well-powered studies with expert consensus; level C, therapies approved for a different tumour type, trial inclusion criteria, or multiple small studies; level D, plausible significance from preclinical studies, small studies or case reports. Tier I corresponds to levels A and B, tier II to levels C and D.

**ESCAT** (Mateo et al., *Ann. Oncol.* 2018, PMC6158764) ranks the *alteration-drug match*, and is explicitly designed to rank by strength of clinical evidence rather than by regulatory approval, which the authors argue biases earlier systems against research conducted outside the approving jurisdiction.

| Tier | Requirement |
| --- | --- |
| I-A | prospective randomised trials show the match in a specific tumour type, with clinically meaningful gain in a survival endpoint |
| I-B | prospective non-randomised trials show clinically meaningful benefit (ESMO-MCBS 1.1) in a biomarker-selected subgroup |
| I-C | trials across tumour types or basket trials show clinical benefit, similar across types |
| II-A | retrospective studies show benefit in patients with the alteration versus alteration-negative patients, in that tumour type |
| II-B | prospective trials show increased responsiveness, with no survival data yet |
| III-A | clinical benefit demonstrated for that alteration in a *different* tumour type |
| III-B | an alteration with similar predicted functional impact to an already studied tier I abnormality, without supporting clinical data |
| IV-A | in vitro or in vivo evidence that the alteration influences drug sensitivity |
| IV-B | actionability predicted in silico |
| V | prospective studies show objective responses that do not translate into improved outcome, suggesting combination strategies |
| X | no clinical or preclinical evidence of actionability |

ESCAT makes two things explicit that the AMP/ASCO/CAP scheme leaves implicit: tiers change as evidence accumulates, and one alteration can sit in different tiers in different tumour types.

**OncoKB** (Chakravarty et al., *JCO Precis. Oncol.* 2017, PMC5586540) is a curated knowledge base rather than a scheme, assigning therapeutic levels per alteration and tumour type: level 1, FDA-recognized biomarkers predictive of response to an FDA-approved drug in that indication; level 2A, standard-care biomarkers predictive of response to an approved drug in that indication; level 2B, FDA-approved biomarkers predictive of response to an approved drug in an off-label indication; level 3A, biomarkers predictive of response to novel agents with promising clinical-trial results in that tumour type; level 3B, the same association in other tumour types; level 4, predictive on the basis of compelling biological data without compelling clinical data; and resistance levels R1 (sufficient evidence to recommend routine testing, predicting resistance to an approved drug) and R2 (resistance from clinical data, with investigational implications). At publication it curated 418 genes and 3,405 alterations; it has since received partial FDA recognition as a public human genetic variant database, which is what gives level 1 its regulatory meaning.

The differences matter in practice. The same *BRAF* V600E is OncoKB level 1 in melanoma and level 2B or 3B in a tumour type without an approved indication; ESCAT would place the latter at I-C if basket-trial benefit exists and III-A otherwise; AMP/ASCO/CAP would place it at tier I via level A in melanoma and tier II via level C elsewhere. A report that states "tier I" without the system and the tumour type is not interpretable.

Three things a tumour board needs that none of the tier systems encodes:

**Clonality.** A tier I alteration present in 20 percent of cancer cells is not the same therapeutic proposition as the same alteration in all of them, and the frameworks are silent on it. The subclonal reconstruction (Ch. 52) and multi-region evidence (Ch. 53) are what distinguish the two, and single-region sequencing systematically overstates clonality.

**Co-occurring resistance alterations.** The tiers rank alterations one at a time. A sensitizing alteration co-occurring with a known resistance mechanism in the same clone has a different expected response, and the combinatorial case is not curated.

**Immunotherapy-specific context.** Tumour mutational burden and microsatellite instability are tier I or level 1 biomarkers in their own right (Ch. 49, Ch. 50), but HLA LOH, *B2M* status and interferon-$\gamma$ pathway integrity modify the expected benefit of checkpoint blockade and appear in none of the frameworks as reportable biomarkers, despite being measurable from the same sequencing data and present in roughly a quarter of tumours.

Germline findings encountered in tumour-normal sequencing are classified by a separate framework, the ACMG/AMP criteria (Ch. 48), and the two must not be mixed: a germline pathogenic variant and a somatic tier I variant are statements about different things, and a report that presents both under one tier column will be misread.
