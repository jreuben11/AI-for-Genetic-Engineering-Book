# Chapter 51 - Driver Discovery

- [The structure of the inference](#the-structure-of-the-inference)
- [The background rate problem](#the-background-rate-problem)
  - [What a covariate set can and cannot fix](#what-a-covariate-set-can-and-cannot-fix)
  - [Learned background models](#learned-background-models)
- [Burden and recurrence](#burden-and-recurrence)
- [Hotspots](#hotspots)
- [dN/dS in somatic tissue](#dnds-in-somatic-tissue)
- [Non-coding drivers and the false-positive history](#non-coding-drivers-and-the-false-positive-history)
- [Combining methods and curating the result](#combining-methods-and-curating-the-result)
- [Commands](#commands)

Driver discovery asks which genes or genomic elements carry more mutations, or more damaging mutations, than a neutral process would produce. Every method is a comparison against a background expectation, so the quality of a driver list is the quality of its background model, and the field's false-positive history is almost entirely a history of background models that were wrong in a specific, predictable way.

## The structure of the inference

Let $n_g$ be the observed count of mutations of some class in element $g$ and $\mathbb{E}[n_g]$ the expectation under neutrality. All methods compute a $p$-value for $n_g > \mathbb{E}[n_g]$ and differ in three choices: what counts as a mutation class, how $\mathbb{E}[n_g]$ is computed, and what structure within the element is exploited.

Three families follow from the third choice.

**Burden.** Aggregate over the whole element and test total excess. Maximum power when drivers are spread across the element, which is the tumour-suppressor case: inactivating mutations anywhere in *TP53* or *APC* serve the same selective purpose.

**Clustering.** Test whether mutations concentrate at particular positions, residues or three-dimensional neighbourhoods beyond what the background predicts. Maximum power for oncogenes, where selection favours specific gain-of-function alleles.

**Selection.** Compare the rate of mutations that change function against the rate of those that do not, inside the same element, so that the element's local mutation rate cancels. This is dN/dS, and its appeal is that it needs no external rate model for the numerator and denominator separately.

A fourth axis, functional impact, cuts across all three: methods such as OncodriveFML weight each mutation by a predicted deleteriousness score and test for excess predicted impact rather than excess count. This buys power and imports the biases of the predictor, which in practice means a bias toward conserved, well-studied genes (Ch. 121).

## The background rate problem

The somatic mutation rate is not constant along the genome, and the three dominant covariates were established before any of the methods that correct for them.

Lawrence et al. (*Nature* 2013) measured the effect sizes directly. The average somatic mutation rate is about 2.9-fold higher in the lowest-expressed percentile of genes than in the highest, and about 2.9-fold higher in the latest-replicating percentile than in the earliest (2.1-fold comparing deciles). Chromatin accessibility tracks both. The mechanisms are transcription-coupled repair, which removes lesions preferentially from expressed genes, and the differing fidelity and repair access of early versus late replication.

The consequence of ignoring these is not a subtle loss of calibration. Running a gene-level recurrence test on 178 lung squamous tumour-normal pairs without covariate correction yields 450 significant genes at $q < 0.1$. Of those, 101 encode olfactory receptors; more than a fifth of the 83 genes encoding proteins longer than 4,000 amino acids are flagged, as is a sixth of the 73 genes spanning more than 1 Mb; *TTN*, *MUC16* and *CSMD3* appear. After MutSigCV's covariate correction the list is 11 genes. The 439 discarded genes share a profile: long, lowly expressed in the tissue of origin, late-replicating, in closed chromatin. They are not mutated more often than neutrality predicts; neutrality was mis-specified.

MutSigCV's mechanism is to borrow strength from genes with similar covariate values. For each gene it forms a *bagel*, the set of genes nearest in covariate space, pools their silent and non-coding mutation counts to estimate a local background rate, and computes significance by convolving three independent $p$-values: mutational burden, clustering within the gene, and conservation of the mutated positions.

### What a covariate set can and cannot fix

| Covariate | Direction | Measured effect | Role |
|---|---|---|---|
| Expression in the tissue of origin | Lower expression, higher rate | 2.9-fold lowest vs highest percentile | Transcription-coupled repair |
| Replication timing | Later, higher rate | 2.9-fold latest vs earliest percentile | Replication fidelity and repair access |
| Chromatin state (HiC compartment, histone marks, DNase) | Closed, higher rate | Correlated with both of the above | Proxy for repair accessibility |
| Gene length and sequence composition | Mechanical | Exact under the site-rate model | Enters the expectation directly, not as a regression covariate |
| Trinucleotide context composition | Signature-dependent | Up to 10-fold per-channel rate differences | Interacts with the active mutational processes in that sample |

Covariates are measured in cell lines or reference tissues, not in the tumour, so the correction is a proxy for the correction actually wanted. Replication timing in a tumour differs from replication timing in the matched normal reference, and expression in the tumour differs from expression in the tissue of origin. Residual mis-specification is therefore structural, which is why recurrence methods are conservative by design and why a method that corrects covariates well can still mis-call elements whose local rate is set by something outside the covariate set, such as APOBEC hairpin accessibility or mutational process heterogeneity between samples in the same cohort.

### Learned background models

Dig (Sherman et al., *Nat. Biotechnol.* 2022) replaces the covariate regression with a learned map from epigenetic tracks to local mutation rate. A convolutional network embeds a $735 \times 100$ input matrix, each column the average track value over a 100 bp window, into a 16-dimensional vector, and a Gaussian process maps that embedding to the mean and variance of the SNV count in the corresponding 10 kb region. Of the 735 tracks, 723 are $-\log_{10} p$ values for chromatin marker peaks across 111 Roadmap Epigenomics tissues, 10 are replication timing from ENCODE cell lines, and 2 are nucleotide and GC content. Mutations are then distributed within a region by a 192-context sequence model, and the count over an arbitrary position set is negative binomial with $\alpha = \mu^2/\sigma^2$ and $\theta = \sigma^2/\mu$, with a cohort scaling constant estimated from synonymous mutations. The Gaussian process variance is what makes this work for small elements: the uncertainty of the rate prediction enters the test rather than being assumed away.

Reported calibration: median 77.3% of variance in 10 kb SNV counts explained (mean 70.6%, range 22.7-92.3%), rising to a median 94.6% at 1 Mb. On 10 kb SNV counts Dig reached 92.3% against 85.3% for NBR; on non-synonymous SNVs, 39.5% against 35.7% for dNdScv and 17.8% for MutSigCV; on enhancers and non-coding RNAs, 49.0% against 47.5% for DriverPower and 26.4% for LARVA. The drop from 94.6% at megabase scale to 39.5% for non-synonymous counts quantifies the problem: most of the explainable variance is large-scale, and the residual at the scale of a gene's non-synonymous sites is where driver signal has to be found.

## Burden and recurrence

The canonical formulation, per gene $g$ and sample $i$, is

$$\mathbb{E}[n_g] = \sum_i \sum_{c \in \text{sites}(g)} \mu_{i,\,\text{ctx}(c)} \cdot f(\text{covariates}_g),$$

with $\mu_{i,\text{ctx}}$ the sample-specific rate for the mutation's trinucleotide context, estimated from that sample's genome-wide or exome-wide spectrum, and $f$ the covariate adjustment. The test is Poisson or binomial on $n_g$ against this expectation.

The sample-specific context rate is load-bearing. A cohort containing both MSI and microsatellite-stable tumours has two very different context spectra, and a pooled rate over-predicts C>T at CpG in the MSS samples and under-predicts it in the MSI samples. Hypermutators are the acute version: one POLE-mutant tumour contributes so many mutations that any gene appears recurrently mutated in a small cohort, which is why every production pipeline either caps per-sample contribution or removes hypermutators and analyses them separately.

MutPanning (Dietlein et al., *Nat. Genet.* 2020) attacks the residual mis-specification differently: rather than only counting mutations, it asks whether the nucleotide contexts of a gene's non-synonymous mutations are *unusual* for the mutational processes active in the cohort. A driver mutation is selected for its protein consequence, so its context is drawn from the distribution of positions that produce that consequence rather than from the distribution the mutational process prefers. This gives power precisely where context-aware burden tests lose it, in genes whose mutations sit in contexts the dominant signature favours.

## Hotspots

Gene-level burden tests dilute a signal concentrated at one residue across the gene's whole site set. Chang et al. (*Nat. Biotechnol.* 2016) test at amino acid resolution over 11,119 tumours and 2,007,694 coding substitutions, identifying 470 significant hotspots ($q < 0.01$) in 275 genes, of which 243 are novel, with 54.8% of tumours carrying at least one.

The statistical construction matters because the naive version fails. Each codon's background probability is $p = r(c, g)\,\mu(g)$, with $\mu(g)$ the gene's mutation rate and $r(c,g)$ the codon's relative mutability within the gene, built from trinucleotide mutability $m_t = C_t / F_t$, the count of mutations at the central position of trinucleotide $t$ divided by its occurrence count in the coding genome. Two corrections then make it usable: positions at or above the 99th percentile of mutation counts within the gene are excluded before estimating $\mu(g)$, so that a dominant hotspot does not inflate its own background and mask lower-frequency warmspots in the same gene; and per-codon probabilities are floored at the 20th percentile across the dataset, limiting false positives in rarely mutated genes where $\mu(g)$ is estimated from almost nothing. $p$-values are corrected per gene by Benjamini-Yekutieli, which assumes arbitrary dependence between tests, appropriate because codons in a gene share $\mu(g)$.

Two extensions are standard. Three-dimensional hotspot detection (HotMAPS) tests for clustering in structural neighbourhoods rather than in sequence, which recovers interface and allosteric-site selection that sequence-adjacent tests miss, at the cost of requiring a structure and of inheriting its coverage gaps (Ch. 81). Linear clustering methods (OncodriveCLUSTL) test for excess mutation density in sequence windows with a background from the cohort's own context model, which is more sensitive than per-residue testing for genes where selection favours a short region rather than one residue.

Hotspot tests fail symmetrically to burden tests: they have essentially no power for tumour suppressors, where selection favours any inactivating event, and they are the method most sensitive to mutational process artefacts, since an APOBEC hairpin or a UV dipyrimidine site produces a genuine recurrent position with no selection behind it.

## dN/dS in somatic tissue

The ratio of non-synonymous to synonymous substitution rates, each normalised by the number of sites at which such a substitution could occur, is 1 under neutrality, above 1 under positive selection, below 1 under purifying selection. The appeal for somatic data is that the local mutation rate enters both numerator and denominator and cancels, so no external rate model is required for the ratio itself.

Transplanting dN/dS from species comparison to somatic tissue requires three modifications, all present in dNdScv (Martincorena et al., *Cell* 2017).

**A 192-rate substitution model.** The rate parameters cover all 6 substitution types, all 16 combinations of immediate 5' and 3' bases, and transcribed versus non-transcribed strand separately. Without context, a gene's CpG density determines its apparent dN/dS, because CpG>TpG is roughly an order of magnitude faster than other changes and CpG sites fall non-uniformly across codon positions.

**Per-gene rate regularisation.** Synonymous counts in a single gene are too few to estimate that gene's rate: a typical gene accrues single-digit synonymous mutations across a cohort. dNdScv models per-gene rate variation as Gamma-distributed, fit by negative binomial regression on synonymous counts with covariates given by the first 20 principal components of 169 chromatin marks from Roadmap Epigenomics. The Gamma prior lets sparse genes borrow strength from the global model while the negative binomial absorbs the overdispersion that a Poisson model would attribute to selection.

**Separate treatment of mutation classes.** Missense, nonsense and essential splice-site mutations are tested as separate classes and in combination, because an oncogene shows missense excess with no truncating excess and a tumour suppressor shows the reverse.

Results on 7,664 tumours: 179 genes under positive selection at 5% FDR, 54% of them in the Cancer Gene Census, with restricted hypothesis testing on known cancer genes adding 24 more. Global dN/dS for missense and truncating mutations is close to but slightly above 1 across tumour types, which is the signature of a few driver genes against a neutral majority. Coding drivers per tumour average around four, ranging from one to ten across tumour types, and restricted to 369 known cancer genes the range runs from under 1 per tumour (sarcoma, thyroid, testicular, mesothelioma) to 3-4 (bladder, endometrial, colorectal); the authors estimate about half of driver mutations fall in genes not yet identified. Negative selection removes fewer than one coding substitution per tumour (0.55 per patient, CI95% 0.31-1.16), under 1% of coding mutations, with only about 0.14% of genes showing dN/dS at or below 0.75 (CI95% 0.02%-0.51%).

That last result is the one with the widest consequences. Nearly complete absence of purifying selection in cancer coding sequence means the neutral null is unusually accurate, that essentially every non-driver coding mutation is retained, and that immunoediting, if it occurs, does not leave a detectable genome-wide dN/dS depletion at this power.

The site-rate computation that underlies any dN/dS estimate is mechanical: enumerate every possible single-nucleotide change at every coding position, classify its consequence under the codon table, and sum the context-specific rates by class.

```python
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

BASES = "ACGT"
_AA = "KNKNTTTTRSRSIIMIQHQHPPPPRRRRLLLLEDEDAAAAGGGGVVVV*Y*YSSSS*CWCLFLF"
CODON_TABLE = {a + b + c: _AA[i * 16 + j * 4 + k]
               for i, a in enumerate(BASES)
               for j, b in enumerate(BASES)
               for k, c in enumerate(BASES)}


def site_rates(cds: str, flank5: str, flank3: str, rates: dict) -> dict:
    """Sum per-site mutation rates of a CDS by consequence class under a
    192-channel model. `rates` is keyed '<5'><ref><3'>><alt>', strand-specific.
    `flank5`/`flank3` are the genomic bases abutting the CDS."""
    seq = flank5 + cds + flank3
    out = defaultdict(float)
    for pos in range(len(cds)):
        tri = seq[pos:pos + 3]
        codon_start = (pos // 3) * 3
        codon = cds[codon_start:codon_start + 3]
        if len(codon) < 3 or any(b not in BASES for b in tri + codon):
            continue
        offset = pos - codon_start
        for alt in BASES:
            if alt == cds[pos]:
                continue
            r = rates.get(f"{tri}>{alt}", 0.0)
            if r == 0.0:
                continue
            mutant = codon[:offset] + alt + codon[offset + 1:]
            ref_aa, alt_aa = CODON_TABLE[codon], CODON_TABLE[mutant]
            if ref_aa == alt_aa:
                cls = "syn"
            elif alt_aa == "*":
                cls = "non"
            elif ref_aa == "*":
                cls = "readthrough"
            else:
                cls = "mis"
            out[cls] += r
    return dict(out)


def omega_mle(obs_n, exp_n, obs_s, exp_s, theta=None):
    """MLE of dN/dS with the gene rate profiled out, and an LRT against
    omega = 1. theta=None gives Poisson; a finite theta gives the negative
    binomial whose dispersion was fitted on synonymous counts."""
    def nll(log_omega):
        w = np.exp(log_omega)
        lam = (obs_s + obs_n) / (exp_s + w * exp_n)
        ll = 0.0
        for obs, mu in ((obs_n, lam * w * exp_n), (obs_s, lam * exp_s)):
            if theta is None:
                ll += obs * np.log(mu + 1e-300) - mu
            else:
                p = theta / (theta + mu)
                ll += theta * np.log(p + 1e-300) + obs * np.log(1 - p + 1e-300)
        return -ll

    res = minimize_scalar(nll, bounds=(-8.0, 8.0), method="bounded")
    lrt = 2.0 * (nll(0.0) - res.fun)
    return float(np.exp(res.x)), float(chi2.sf(max(lrt, 0.0), df=1))
```

Summing `site_rates` over all classes for a CDS of length $L$ gives exactly $3L$ under a uniform rate model, which is the check that the enumeration is complete. Profiling out the per-gene rate $\lambda$ rather than estimating it is what makes the synonymous count the denominator: the likelihood depends on $\lambda$ only through $\lambda(\text{exp}_s + \omega\,\text{exp}_n)$, so the MLE at fixed $\omega$ is available in closed form and the search is one-dimensional.

Where somatic dN/dS fails: it cannot see copy-number-mediated or structural inactivation, so a tumour suppressor inactivated chiefly by deletion scores near 1; indels need a separate model because their site counts and context dependence do not fit the substitution framework (dNdScv estimates an indel excess ratio separately); and in normal tissue, where the same machinery has been applied to clonal expansions in skin, oesophagus and blood, the detectable signal is positive selection on a handful of genes within clones whose sizes the method does not observe, so a dN/dS above 1 says selection occurred without saying when or in how large a clone.

## Non-coding drivers and the false-positive history

Non-coding driver detection is the hardest case for every reason above at once: the background rate varies more, there is no synonymous class to calibrate against, element definitions are uncertain, and mutational process artefacts produce recurrent positions that look exactly like selected ones.

The *TERT* promoter is the one unambiguous success: recurrent C>T substitutions at two positions create *de novo* ETS binding sites and reactivate telomerase, with the mutation appearing across many tumour types. Almost everything else reported between 2013 and 2018 did not replicate.

The systematic PCAWG analysis (Rheinbay et al., *Nature* 2020) quantifies the gap. Before filtering, the screen produced 1,294 significant cohort-element hits over 520 unique candidate elements; after artefact filtering and FDR re-control, 705 hits in 179 elements remained, of which 602 hits in 143 protein-coding genes and 103 hits in non-coding elements. The non-coding candidates that survived are few: the *TERT* promoter (significant in 14 cohorts), the *TOB1* and *NFKBIZ* 3' UTRs, *ALB*, *RMRP*, and the miR-142 precursor. A genome-wide screen over 2 kb windows returned 67 significant windows, of which 22 overlapped known protein-coding drivers, 28 were transcription-associated indel hotspots, and 17 had no obvious cancer connection. Only 12 single-nucleotide positions in the entire genome were mutated in more than 1% of patients. The estimated excess mutation burden in cancer-gene promoters is 96 mutations in total across the cohort, 73 of them in *TERT*.

The artefact taxonomy that produced the earlier false positives is specific and each entry is now a standard filter:

| Artefact | Mechanism | Elements it produced |
|---|---|---|
| APOBEC hairpin substrates | APOBEC3A deaminates cytosine in the loop of a DNA stem-loop at rates far above the local average | *GPR126*, *PLEKHS1*, *TBC1D12*, *LEPROTL1* promoters and UTRs |
| UV dipyrimidine hyperrecurrence | CPD formation at specific dipyrimidines, modulated by transcription-factor occupancy blocking repair | *RPL13A* promoter in melanoma |
| AID off-target activity | Somatic hypermutation machinery mistargeted to non-immunoglobulin loci | *PIM1* and other loci in lymphoid tumours |
| Transcription-associated indels | 2-5 bp indel excess in highly transcribed genes, no selection | *ALB*, *NEAT1*, *MALAT1*, *MIR122* |
| Mapping artefacts | Paralogous or repetitive sequence producing spurious calls | *WDR74* |
| Coverage non-uniformity | GC-rich promoters are under-covered, which biases both detection and the inferred rate | *TERT* promoter itself, in the conservative direction |
| Late-replicating fragile sites | SV breakpoint clustering unrelated to selection | recurrent breakpoint regions treated as passengers |

Two structural lessons generalise. First, a recurrent position is evidence of a high local mutation rate before it is evidence of selection, and the two are only distinguishable with a rate model fine enough to capture hairpin and nucleosome-scale effects, which no covariate regression at kilobase resolution has. Second, no single method's calibration can be trusted: the PCAWG analysis combined 13 discovery algorithms (ActiveDriverWGS, DriverPower, dNdScv, the MutSig family, NBR, OncodriveFML among them), excluded those whose $p$-value distributions deviated strongly from the uniform null, combined the rest by Brown's method for dependent $p$-values, and applied Benjamini-Hochberg with $Q < 0.1$. Benchmarking against 603 Cancer Gene Census genes showed the combination outperformed every individual algorithm.

Dig's non-coding results illustrate what a better-calibrated background recovers once the artefacts are controlled: cryptic splice SNVs in tumour suppressors at 648 observed against 550 expected ($p = 2.38 \times 10^{-5}$), *TP53* promoter indels at 7 observed against 0.54 expected ($p = 9.4 \times 10^{-7}$), and *ELF3* 5' UTR SNVs at 6 observed against 0.96 expected in PCAWG, replicated in Hartwig at 10 against 1.5. These are counts in single digits, which is the honest scale of non-coding driver discovery at current cohort sizes.

## Combining methods and curating the result

No single test is both sensitive and specific across gene classes, so the production answer is an ensemble. intOGen (Martínez-Jiménez et al., *Nat. Rev. Cancer* 2020) runs seven complementary methods on each cohort, dNdScv, OncodriveFML, cBaSE, OncodriveCLUSTL, a trinucleotide-aware reimplementation of HotMAPS, smRegions and MutPanning, with sample-level preprocessing to remove problematic samples before the methods run and post-processing to filter candidates attributable to known confounders, then merges the per-method candidate lists by a weighted vote. The release described covers 28,076 tumours from 66 cancer types grouped into 221 cohorts of 10 to 973 samples each, and reports 568 driver genes: roughly three quarters already annotated in the Cancer Gene Census, 152 not in it, and more than 80% of the gene-malignancy associations unannotated there, including 75 CGC genes newly linked to breast adenocarcinoma.

The Cancer Gene Census is the curated counterpart and is a different kind of object: an expert-reviewed list, not a statistical output. At COSMIC v105 it holds 593 Tier 1 and 177 Tier 2 genes. Tier 1 requires two kinds of evidence, somatic mutation patterns characteristic of a driver and documented molecular function linked to a cancer hallmark, each present in at least two independent sources. Tier 2 covers genes with convincing involvement in cancer development that do not meet the Tier 1 evidence bar, and the tier is a statement about evidence quantity rather than importance. Each gene carries structured annotation: somatic or germline, tumour types, mutation types (missense, nonsense, frameshift, amplification, translocation), translocation partners, and, for a subset, Hallmarks of Cancer annotations, which covered 352 of the 579 Tier 1 genes at v98 with up to 22 structured fields each.

A curated list is the right benchmark for method evaluation and the wrong one for discovery. It is incomplete by construction, since a gene enters only after enough literature exists, and its composition reflects which genes were studied as much as which are drivers. Benchmarking a new method by overlap with the CGC therefore rewards methods that rediscover the known and penalises exactly the discoveries the method exists to make, while a method evaluated only on simulated data inherits the simulation's background model, which is usually the method's own. Both failure modes appear in the literature; the defensible evaluations use held-out cohorts and check $p$-value calibration against the uniform null on sets of elements where no selection is expected.

## Commands

```r
# dNdScv. Input is a five-column table: sampleID, chr, pos, ref, alt,
# listing only independent events (one row per mutation, not per sample-gene).
library(dndscv)

muts <- read.delim("cohort_muts.tsv", stringsAsFactors = FALSE)

out <- dndscv(
  muts,
  refdb = "hg38",                     # "hg19" default; buildref() for others
  sm = "192r_3w",                     # 192 rates, strand-specific
  cv = "hg19",                        # reference covariates; NULL disables them
  maxcovs = 20,                       # first 20 covariate columns used
  kc = "cgc81",                       # known cancer genes, excluded from the
                                      #   indel background model
  max_muts_per_gene_per_sample = 3,   # caps a hypermutated locus in one sample
  max_coding_muts_per_sample = 3000,  # drops hypermutators; analyse separately
  use_indel_sites = TRUE,             # unique indel sites, not indel counts
  constrain_wnon_wspl = TRUE,         # wnon == wspl, higher power
  outp = 3                            # global dN/dS, dNdSloc and dNdScv
)

out$globaldnds                        # wmis, wnon, wspl, wall with CIs
head(out$sel_cv[out$sel_cv$qglobal_cv < 0.1, ])
out$nbreg$theta                       # fitted negative binomial dispersion
out$exclsamples                       # samples dropped as hypermutators

# Targeted panel data: restrict the gene set, or the background regression
# is fitted on genes that were never sequenced.
panel <- readLines("panel_genes.txt")
out_panel <- dndscv(muts, gene_list = panel, refdb = "hg38", cv = NULL)
```

```bash
# OncodriveFML: functional-impact bias over a BED of elements.
oncodrivefml -i cohort_muts.tsv -e cds.regions.gz \
             --sequencing wgs --signature complement \
             -c oncodrivefml_v2.conf -o oncodrivefml_out

# OncodriveCLUSTL: linear clustering within elements.
oncodriveclustl -i cohort_muts.tsv -r cds.regions.gz \
                -g hg38 -sim region_restricted -n 1000 \
                -kmer 3 -c 16 -o clustl_out

# Dig: learned background, then test an element set.
DigPreprocess.py preprocess_element_model \
    dig_results.h5 element_annotation.bed GRCh38.fa \
    --f-mut cohort_muts.annot.txt.gz --f-nonc-bed elements.bed
DigDriver.py elementDriver cohort_muts.annot.txt.gz dig_results.h5 \
    noncoding --f-bed elements.bed --outdir dig_out --outpfx cohort
```
