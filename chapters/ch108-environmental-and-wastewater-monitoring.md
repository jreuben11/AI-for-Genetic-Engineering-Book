# Chapter 108 - Environmental and Wastewater Monitoring

- [What a wastewater measurement actually is](#what-a-wastewater-measurement-actually-is)
- [Normalisation, and what it does not fix](#normalisation-and-what-it-does-not-fix)
- [From concentration to incidence](#from-concentration-to-incidence)
- [Lineage deconvolution as constrained regression](#lineage-deconvolution-as-constrained-regression)
- [Identifiability: why the point estimate is not the answer](#identifiability-why-the-point-estimate-is-not-the-answer)
- [What the solver does with a lineage it has never seen](#what-the-solver-does-with-a-lineage-it-has-never-seen)
- [Tools, benchmarks, and the moving barcode](#tools-benchmarks-and-the-moving-barcode)
- [Poliovirus: the programme that works](#poliovirus-the-programme-that-works)
- [Agnostic detection: the depth arithmetic](#agnostic-detection-the-depth-arithmetic)
- [What a read that matches nothing is](#what-a-read-that-matches-nothing-is)
- [Learned representations, assessed on what they were trained to do](#learned-representations-assessed-on-what-they-were-trained-to-do)
- [Designing for the unknown](#designing-for-the-unknown)
- [Where these systems fail](#where-these-systems-fail)

Clinical genomic surveillance measures the people who present for testing (Ch. 102), and whether someone presents depends on symptom severity, insurance, trust, test availability and whether testing is mandated that month — all varying over exactly the timescales an epidemic signal varies on. Wastewater measures a catchment's plumbing. Nobody decides to be sampled, so that ascertainment process does not operate and asymptomatic shedding enters on the same terms as symptomatic. One 24-hour composite from a plant inlet covers everyone connected to it, and the marginal cost of adding a person to the denominator is zero.

That property is why wastewater surveillance survived the collapse of clinical testing after 2022, and why the CDC National Wastewater Surveillance System and WastewaterSCAN now run dozens of assays across hundreds of US sites. Its cost is that the measurement sits several transformations away from the quantity of interest.

Metagenomic assembly, binning and classifier internals are Part X (Ch. 84, Ch. 85); the tools below are invoked, not re-derived. Environmental DNA for biodiversity, primer design and reference-database gaps are Ch. 101, whose multi-scale occupancy decomposition — site occupancy, capture given occupancy, detection given capture — transfers directly here, with the catchment as the site and the composite as the biological sample. Lineage nomenclature is Ch. 103, phylodynamics Ch. 104, transmission reconstruction Ch. 105, resistance genotype-to-phenotype Ch. 107.

## What a wastewater measurement actually is

The quantity reported is copies of a target per litre of influent or per gram of dry settled solids. Between an infected person and that number sit: a shedding rate varying by orders of magnitude between individuals and across one infection; transit through a sewer at ambient temperature, during which RNA degrades and adsorbs to solids; dilution by stormwater, infiltration and industrial discharge; a concentration step whose recovery fraction depends on the matrix; extraction that co-elutes humic acids and surfactants; and reverse transcription and amplification that those inhibitors suppress. Each step has efficiency below one, and the efficiencies vary between samples at the same site on different days.

Absolute quantification is therefore unreliable without an internal standard — a spiked surrogate virus or synthetic construct carried from the concentration step — and even then the standard corrects only the steps downstream of where it was spiked. Liquid/solid partitioning is target-specific too, so solids and influent measurements of the same catchment are not interchangeable and do not normalise alike.

## Normalisation, and what it does not fix

Normalisation divides out sample-to-sample variation unrelated to human shedding. Flow normalisation multiplies concentration by influent flow to recover a daily mass load, correcting dilution but requiring metered flow, which many sites instead model. Faecal-marker normalisation divides the target by a co-shed, co-processed marker assumed stable per capita — usually pepper mild mottle virus (PMMoV), a diet-derived plant virus abundant in human stool, or crAssphage, a gut bacteriophage.

The published evidence that this helps is mixed and, in influent, frequently negative. Dhiyebi et al. (*Front. Public Health* 2023, 10.3389/fpubh.2023.1186525) assessed three Ontario sites and report that "normalization with PMMoV did not improve the correlations at Warden" and that it "significantly reduced the correlations at Humber AMF and Kitchener"; their 2021 Pearson coefficients against clinical cases fall from 0.854 to 0.702 at Humber AMF and from 0.620 to 0.167 at Kitchener. Flow normalisation "correlations were not significantly different from the raw correlations", and "crAssphage normalization did not improve correlations to clinical cases". The paper is internally inconsistent on the crAssphage significance test — Table 2 marks Kitchener's raw correlation as significantly better while the abstract calls them not significantly different — but the direction is the same in both.

Metagenomic sequencing adds a distortion PCR does not have. Sequencing returns a fixed number of reads, so a taxon's read fraction depends on every other taxon in the library, and in wastewater RNA libraries ribosomal RNA usually dominates — Justen et al. (2026, medRxiv `10.64898/2026.03.05.26345726`) report a median rRNA fraction of 61.1% across 1,206 samples, range 1.2-99.5% — so ribodepletion efficiency alone moves every viral relative abundance. Justen et al. (2026, medRxiv `10.64898/2026.07.14.26356442`) evaluated seven denominators against a total-read baseline on 1,425 CASPER samples from 25 US sites and found tobamovirus-genus counts best: median Spearman R against wastewater PCR for SARS-CoV-2 rose from 0.38 to 0.72, and against clinical encounters for norovirus from 0.30 to 0.73. Across 316 site × pathogen × comparator combinations, 246 (78%) improved and 62 (20%) degraded, the median gain roughly five times the median loss. Aggregating at genus matters because ToBRFV alone was about ten-fold more abundant than PMMoV and individual species showed seasonal trends. The same paper found PMMoV normalisation of PCR data had near-zero median effect.


## From concentration to incidence

Concentration is not prevalence. A measurement on day *i* is a convolution of past infection incidence with a shedding load distribution (SLD): the expected quantity shed per infected person as a function of time since infection. Huisman et al. (*Environ. Health Perspect.* 2022, 130(5):057011) state it directly — "the observed wastewater measurements are a convolution of the daily infection incidence with the SLD" — and invert it by expectation-maximisation deconvolution to recover incidence, then the effective reproductive number. Their main SLD combines a gamma incubation period (mean 5.3 d, SD 3.2 d) with a post-onset gastrointestinal shedding distribution (mean 6.7 d, SD 7.0 d), and they are explicit about what is not known: "little is known about shedding prior to symptom onset", so "as a first approximation, we assumed individuals do not shed prior to symptom onset". The factor converting genome copies to infections is "difficult to measure"; they fix it by assuming the lowest observed value is one infection, giving 1×10¹² gc per infection in Zurich.

Every term in that inversion is uncertain, and the uncertainty is structural rather than statistical. The SLD is a population average over a between-individual shedding distribution spanning orders of magnitude, so a catchment with three high shedders is not distinguishable from one with three hundred low shedders. Correlations with case counts are therefore informative about *trend* and close to uninformative about *level*, and even the trend correlation is inflated by seasonality: the unnormalised baselines in Justen et al. (2026) range from a median Spearman R of 0.30 for year-round norovirus to 0.87 for sharply seasonal influenza B, because a correlation over a series with a winter peak and a summer floor is largely measuring the peak.

The cleanest quantification of population-scale detection sensitivity comes from mpox. Adams et al. (*MMWR* 2024;73(2):37-43) analysed 3,492 samples from 89 sites in 26 counties, found monkeypox virus DNA in 95 (3%), and report that weekly testing "had a sensitivity of 32% for detecting one or more persons shedding Monkeypox virus", with the right interpretation: "When Monkeypox virus was detected in wastewater on a single day or week, there was most likely (but not always) at least one case present in the county." Specificity was high, single-case sensitivity poor, and both rest on a shedding duration (25 days, varied 5-60) that was assumed rather than measured.

## Lineage deconvolution as constrained regression

Amplicon sequencing of a wastewater sample yields, per genomic site, an alternate-allele frequency and a read depth. The sample contains a mixture of lineages, so those frequencies are mixtures. Given a matrix **B** of lineage-defining mutations — rows mutations, columns lineages, **B**[m,l] = 1 if lineage *l* carries mutation *m* — and the observed frequency vector **y**, the mixture proportions **x** satisfy **Bx** ≈ **y**, subject to **x** ≥ 0 and Σ**x** = 1.

Freyja (Karthikeyan et al., *Nature* 2022, 10.1038/s41586-022-05049-6) is the reference implementation. Its barcode matrix comes from the UShER global phylogeny via `matUtils`, and it "recovers relative lineage abundance by solving a depth-weighted least absolute deviation regression problem" in which "each lineage abundance value is non-negative and overall lineage abundance sums to one", the depth weighting present "to adjust for large differences in depth across amplicons". L1 rather than L2 is the right default: amplicon sequencing produces occasional sites with grossly wrong frequencies from primer-site mutations and index hopping, and squared error lets one such site dominate.

The implementation below solves the same problem by projected gradient on the simplex under a Huber loss, quadratic near zero and L1 in the tail, with no convex-programming dependency.

```python
"""Constrained lineage deconvolution from wastewater mutation frequencies."""
import numpy as np


def project_simplex(v):
    """Euclidean projection onto {x >= 0, sum(x) = 1} (Duchi et al., ICML 2008)."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, v.size + 1) > (css - 1))[0][-1]
    theta = (css[rho] - 1) / (rho + 1.0)
    return np.maximum(v - theta, 0.0)


def demix(B, y, depth, iters=20000, huber_delta=0.05):
    """Depth-weighted robust regression of mutation frequencies on a barcode matrix.

    B      (M, L) 0/1 barcode matrix: B[m, l] = 1 iff lineage l carries mutation m
    y      (M,)   observed alternate-allele frequency at each barcode site
    depth  (M,)   read depth at each site; depth 0 contributes nothing to the fit

    Minimises a Huber loss over the probability simplex by projected gradient
    with a fixed step from the Lipschitz constant. The Huber tail keeps a
    handful of aberrant sites -- primer-site mutations, index hopping -- from
    dragging the whole fit, which is why Freyja uses L1 rather than L2.
    """
    w = np.log1p(depth)
    w = w / w.sum()
    x = np.full(B.shape[1], 1.0 / B.shape[1])
    step = 1.0 / (np.linalg.norm(B * w[:, None], 2) ** 2 * B.shape[1])
    for _ in range(iters):
        r = B @ x - y
        scale = np.where(np.abs(r) <= huber_delta, 1.0,
                         huber_delta / np.maximum(np.abs(r), 1e-12))
        x = project_simplex(x - step * (B.T @ (w * scale * r)))
    return x


def weighted_resid(B, x, y, depth):
    """The depth-weighted L1 residual Freyja reports as `resid`."""
    w = np.log1p(depth)
    w = w / w.sum()
    return float(np.sum(w * np.abs(B @ x - y)))
```

## Identifiability: why the point estimate is not the answer

The conditioning that governs this problem is not that of **B**. Because Σ**x** = 1 is a hard constraint, the only feasible moves between candidate solutions are vectors summing to zero, so what matters is **B** restricted to the tangent space of the simplex. A pair of lineages whose barcode columns differ at few sites generates a near-null direction there: the data constrain their *sum* and say almost nothing about their *split*.

```python
def identifiability(B, depth):
    """Singular spectrum of the barcode matrix restricted to the simplex.

    Returns (singular values descending, tangent directions in lineage
    coordinates). The last column is the least-constrained direction: moving
    the solution along it barely changes the fit, so the proportions it mixes
    are not separately estimable from this barcode set at these depths.
    """
    L = B.shape[1]
    Q, _ = np.linalg.qr(np.eye(L) - np.ones((L, L)) / L)   # basis of {sum(v)=0}
    V = Q[:, :L - 1]
    w = np.log1p(depth)
    w = w / w.sum()
    _, s, Vt = np.linalg.svd((B * np.sqrt(w)[:, None]) @ V, full_matrices=False)
    return s, V @ Vt.T
```

A four-lineage example with the structure real barcodes have. BA.4 and BA.5 are both BA.2 descendants; across these 14 sites they are distinguished by one private site each, and everything else they share.

```python
LINEAGES = ["BA.2", "BA.4", "BA.5", "XBB.1.5"]
B = np.array([                      # BA.2 BA.4 BA.5 XBB
    [1, 1, 1, 0],   # T19I          # shared stem
    [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1],
    [0, 1, 1, 0],   # L452R         # BA.4 and BA.5 together
    [0, 1, 1, 0],   # F486V
    [1, 1, 1, 0],   # R493Q
    [0, 1, 1, 0],   # del69_70
    [0, 0, 0, 1],   # L452M         # XBB only
    [0, 0, 0, 1],   # F486P
    [0, 1, 0, 0],   # BA.4 private
    [0, 0, 1, 0],   # BA.5 private
], dtype=float)

rng = np.random.default_rng(7)
truth = np.array([0.10, 0.25, 0.55, 0.10])
depth_full = np.full(14, 420.0)
y = np.clip(B @ truth + rng.normal(0, 0.02, 14), 0, 1)

print(np.round(demix(B, y, depth_full), 3))
# [0.091 0.261 0.541 0.107]  -- recovers the truth
s, dirs = identifiability(B, depth_full)
print(np.round(s, 4), round(s[0] / s[-1], 2))
# [0.6058 0.312  0.2673] 2.27  -- well conditioned
print(np.round(dirs[:, -1], 3))
# [-0.  0.707 -0.707  0.]  -- weakest direction trades BA.4 against BA.5
```

Both private sites happen to sit on one amplicon of the tiling scheme. Amplicon dropout from a primer-site mutation or low template is routine, and when that amplicon drops the two lineages become formally indistinguishable:

```python
depth_drop = depth_full.copy()
depth_drop[[12, 13]] = 0.0          # the amplicon carrying both private sites

s, dirs = identifiability(B, depth_drop)
print(np.round(s, 4), f"{s[0] / max(s[-1], 1e-18):.3g}")
# [0.628 0.3251 0.] 1.56e+16  -- smallest singular value is exactly zero

for seed in range(3):
    yy = np.clip(B @ truth + np.random.default_rng(seed).normal(0, 0.02, 14), 0, 1)
    print(np.round(demix(B, yy, depth_drop), 3))
# [0.093 0.403 0.403 0.1  ]
# [0.098 0.401 0.401 0.099]
# [0.1   0.4   0.4   0.101]
```

The estimate is stable across noise realisations and wrong. The true split was 0.25/0.55; the solver returns 0.40/0.40 every time. Their *sum*, 0.80, is recovered exactly, because the sum is what the data determine. The 0.40/0.40 split is the solver's symmetric tie-break along a direction of zero curvature — a property of the initialisation and the step rule, not of the sample. Every point on the segment from (0.10, 0.00, 0.80, 0.10) to (0.10, 0.80, 0.00, 0.10) fits identically well. Reproducibility across runs, across noise levels, and even across laboratories is not evidence of identifiability, because a deterministic solver resolves a flat direction the same way every time.

Freyja handles this operationally rather than statistically: with `--depthcutoff`, sites below the coverage threshold are dropped and lineages left sharing identical barcodes are collapsed and reported as `[lineage]-like(num)`, the grouping written to `[output]_collapsed_lineages.yml`. That output is the primary one, not a degraded fallback, because it states which lineages the sample can distinguish. In full dropout the degeneracy is exact; in the far more common partial case — the discriminating amplicon at depth 15 rather than 0 — no threshold trips, conditioning degrades continuously, and the point estimate keeps its two decimal places.

## What the solver does with a lineage it has never seen

The barcode matrix contains designated lineages. A recombinant, or a lineage whose designation postdates the barcode build, has no column. The optimisation still returns a point on the simplex, because the constraint set is non-empty regardless of whether the model is correct, and the returned point is the mixture of *known* lineages that best approximates the novel genome's mutation profile.

```python
# A BA.2-derived genome carrying F486V but lacking L452R: no column exists for it.
novel = np.array([1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0], dtype=float)
y2 = np.clip(0.4 * B[:, 2] + 0.6 * novel + rng.normal(0, 0.02, 14), 0, 1)

x2 = demix(B, y2, depth_full)
print({k: round(float(v), 3) for k, v in zip(LINEAGES, x2)})
# {'BA.2': 0.277, 'BA.4': 0.277, 'BA.5': 0.439, 'XBB.1.5': 0.007}
print(round(weighted_resid(B, x2, y2, depth_full), 4))          # 0.0985
print(round(weighted_resid(B, demix(B, y, depth_full), y, depth_full), 4))  # 0.0089
```

The true composition was 40% BA.5 and 60% of something not in the matrix. The output reports three lineages at plausible proportions and flags nothing. Deconvolution output is therefore not a lineage census: it is a projection of the sample onto the span of the designated lineages, and a novel agent's signal is redistributed across whichever known lineages approximate it. The only internal signal is the residual, which rises here by a factor of eleven, and which Freyja reports as the `resid` field of the demix TSV alongside `summarized`, `lineages`, `abundances` and `coverage`. Tracking residual per site and alerting on departures from that site's baseline is the available novelty detector; a point estimate read without it cannot distinguish a well-characterised mixture from a badly misspecified model.

Sutcliffe et al. (*Microb. Genom.* 2024, 10(5):001249) tested this with a synthetic lineage built by adding 50 non-lineage-defining mutations to the Wuhan reference. Most tools assigned it to "Other", Freyja placed it near the root as a deep-branching B lineage, and "Pipes and VLQ produced some false-positive Delta or BA.1 calls"; its presence "increases the error in relative abundance estimates of other lineages". For recombinants, "several tools split recombinant calls between the parental Delta and Omicron lineages". Their conclusion that the results "highlight the challenges associated with handling novel lineages in mixed wastewater samples" understates the finding: the failure mode is silent.

## Tools, benchmarks, and the moving barcode

Freyja, Alcov, Gromstole, LCS, VLQ, VirPool, Kallisto and Salmon pseudoalignment against a lineage reference, and the V-pipe LolliPop module all solve variations of the same regression. Gromstole and Alcov attack the shared-mutation problem directly, the former with a curated list of lineage-specific mutations and the latter by avoiding "'Double-counting' of shared-mutations". lineagespot (Pechlivanis et al., *Sci. Rep.* 2022, 10.1038/s41598-022-06625-6) instead scores per-lineage rule satisfaction from VCFs, and its authors note the hazard: reads satisfying only part of a rule set can produce an incorrect assignment, mitigated with explicit rule-coverage indicators.

Most tools agree on simple mixtures and diverge on real ones. Sutcliffe et al. report that "while many tools identified lineages present down to 1 % frequency, results were more reliable above a 5 % threshold", and that coverage, read length and amplicon dropout "did not significantly affect lineage calling or relative abundance estimates" — true of their dropout design and not in general, since the demonstration above shows the effect depends entirely on whether the dropped amplicon carries discriminating sites. On a Twist synthetic-control dilution series, Moon et al. (medRxiv `10.1101/2024.02.15.24302811`) found Freyja closest to truth, "the lowest distance (0.02) from the expected vector", with error "dominated by false positive lineage identifications rather than false negatives", and noted that "the abundance of Omicron and its sub lineages are often overestimated by most of the deconvolution tools" because "the presence or absence of a single significant lineage-defining mutation can cause misidentification of sub-lineages".

The sharpest number comes from a simulation and empirical comparison (*PeerJ* 2023, 11:e14596) in which Kallisto had the lowest relative RMSE on simulated mixtures (0.20 ± 0.127 Illumina, 0.18 ± 0.140 Nanopore) ahead of Freyja (0.31 ± 0.194 and 0.39 ± 0.159), but on empirical ARTIC v4 data "Freyja ARTICv4 had a mean of 2.2 variants while Kallisto ARTICv4 had a mean of 10.1 variants" — two tools regressing the same data on near-identical references, reporting mixtures differing five-fold in complexity. Its verdict is that "an ultimately conclusive assessment of the accuracy of the methods is elusive". A registered protocol covering eighteen tools exists (Munteanu et al., arXiv:2309.16994) but the public preprint states its plan in the future tense and reports no results.

Underneath all of this the barcode matrix changes. Designation is continuous (Ch. 103): columns are added, recombinant X-prefixed lineages designated, and the mutation set attached to an existing name revised as the phylogeny is rebuilt. The same BAM demixed before and after a `freyja update` yields different proportions over different lineage sets, so a series assembled across barcode versions superimposes two processes. Pinning the version per run and re-demixing the archive when it advances is the only route to a comparable series, and means a site's published history is rewritten each time. Freyja now ships barcodes for MPX, H5Nx, H5Nx-cattle, H1N1, H3N2, influenza B/Victoria, measles, RSV-A and -B, DENV1-4 and *M. tuberculosis* via `--pathogen`, so the churn applies to all of them.

```bash
# Amplicon pipeline: nf-core/viralrecon for alignment, trimming and calling.
nextflow run nf-core/viralrecon \
  --input samplesheet.csv --outdir results \
  --platform illumina --protocol amplicon \
  --genome 'MN908947.3' --primer_set artic --primer_set_version 4 \
  --skip_assembly -profile docker

# Freyja: per-site frequency and depth, then the constrained regression.
freyja update --outdir barcodes/            # pin and record the version
freyja variants results/variants/ivar/sample.sorted.bam \
  --variants sample.variants.tsv --depths sample.depth \
  --ref MN908947.3.fasta
freyja demix sample.variants.tsv sample.depth \
  --output sample.demix.tsv --barcodes barcodes/usher_barcodes.feather \
  --confirmedonly --depthcutoff 10 --eps 0.01
freyja aggregate demix/ --output site_series.tsv

# lineagespot scores rule satisfaction per lineage instead of solving for
# proportions; disagreement between the two is informative, not noise.
Rscript -e 'res <- lineagespot::lineagespot(
  vcf_folder = "vcf/", gff3_path = "NC_045512.2_annot.gff3",
  ref_folder = "ref/"); write.csv(res$lineage.report, "lineagespot.csv")'
```

## Poliovirus: the programme that works

Environmental poliovirus surveillance predates all of this by decades and is the only case where sewage sampling has a settled operational role. Hovi et al. (*Epidemiol. Infect.* 2012, 140(1):1) record that "both Finland and Israel have used ENV as the main approach to PV surveillance for decades", Israel sampling more than 25 sites monthly from 1989, and report from a Helsinki trial that "PV circulation could have been detected if about 100 individuals were infected with PV" from a single 400 ml specimen. Cessation of transmission, they conclude, "may be monitored with ENV with greater sensitivity than with AFP surveillance", because acute flaccid paralysis surveillance sees only the fraction of infections that paralyse.

Four features make it work, all design choices rather than properties of sewage. The target is specific and the assay fixed, with the poliovirus-selective L20B cell line used "to avoid masking by other cytopathic viruses", then intratypic differentiation and sequencing. Concentration is standardised, "up to 100-fold". The action threshold is defined in advance: a vaccine-derived or wild isolate triggers a defined response. And the programme knows the ratio it is inverting — CDC's 2022 New York report cites that "one in 1,900 poliovirus type 2 infections among unvaccinated persons is expected to result in paralysis" (*MMWR* 2022, 10.15585/mmwr.mm7133e2), so one paralytic case implies a large silent denominator.

The New York episode also shows what an archive is for. After that Rockland County case, 21 of 260 wastewater samples (8%) were positive across Rockland and Orange counties, 20 genetically linked to the patient's virus, with related Sabin-like type 2 polioviruses found up to 25 days before onset and 41 days after. The pre-onset samples had been collected for SARS-CoV-2 monitoring: nobody was looking for poliovirus, but the samples existed and were testable retrospectively.

## Agnostic detection: the depth arithmetic

Targeted assays cannot detect an agent nobody has designed a primer for. Untargeted sequencing can in principle, and whether it can in practice is an arithmetic question with a specific answer. Grimm et al. (2025, medRxiv `10.1101/2023.12.22.23300450`, published in *Lancet Microbe*) define RA(x%) as "the expected relative abundance of a pathogen in W-MGS data" when the corresponding public-health indicator equals x%, with RA(x%) ≈ B·x% for small x, fitted from paired sequencing and epidemiological data. The headline result is the spread: "a local SARS-CoV-2 weekly incidence of 1% corresponds to predicted SARS-CoV-2 relative abundance ranging from 3·8 × 10⁻¹⁰ to 2·4 × 10⁻⁷ across studies" — three orders of magnitude between protocols for the same virus at the same incidence. Hybridisation capture shifts it up: their Rothman capture estimate is RA(1%) = 4.1×10⁻⁶ (90% CrI 1.1×10⁻⁶ to 1.7×10⁻⁵).

Given RA, required depth follows. Detection is operationally "a given cumulative number of reads from the pathogen (the detection threshold)", 100 in their main analysis and 10-1000 in sensitivity analyses, with the depth scaling proportionally in the threshold.

```python
"""Sequencing depth required for agnostic detection at a given relative abundance."""
import math


def p_detect_poisson(total_reads, rel_abundance, threshold):
    """P(at least `threshold` pathogen reads) when counts are Poisson(N*r)."""
    lam = total_reads * rel_abundance
    if lam <= 0.0:
        return 0.0
    terms = [-lam + j * math.log(lam) - math.lgamma(j + 1.0) for j in range(threshold)]
    m = max(terms)
    cdf = math.exp(m) * sum(math.exp(t - m) for t in terms)
    return max(0.0, 1.0 - min(1.0, cdf))


def p_detect_nbinom(total_reads, rel_abundance, threshold, dispersion):
    """Same, with a Gamma(shape=`dispersion`) prior on the relative abundance.

    The marginal count is negative binomial with mean N*r and variance
    N*r*(1 + N*r/dispersion). Over-dispersion is the empirical case: recovery,
    library duplication and catchment loading all vary between samples, so a
    Poisson calculation understates the depth a programme must buy to hit a
    stated detection probability.
    """
    lam = total_reads * rel_abundance
    if lam <= 0.0:
        return 0.0
    k, p = dispersion, dispersion / (dispersion + lam)
    terms = [math.lgamma(j + k) - math.lgamma(k) - math.lgamma(j + 1.0)
             + k * math.log(p) + j * math.log1p(-p) for j in range(threshold)]
    m = max(terms)
    cdf = math.exp(m) * sum(math.exp(t - m) for t in terms)
    return max(0.0, 1.0 - min(1.0, cdf))


def required_depth(rel_abundance, threshold=100, power=0.95, dispersion=None):
    """Smallest total read count giving P(detect) >= `power`, by bisection."""
    f = (lambda n: p_detect_poisson(n, rel_abundance, threshold)) if dispersion is None \
        else (lambda n: p_detect_nbinom(n, rel_abundance, threshold, dispersion))
    lo = hi = threshold / rel_abundance
    while f(hi) < power:
        hi *= 2.0
        if hi > 1e18:
            return math.inf
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) >= power:
            hi = mid
        else:
            lo = mid
    return hi


for ra in (1e-5, 1e-6, 1e-7, 1e-8):
    pois = required_depth(ra, threshold=100, power=0.95)
    nb = required_depth(ra, threshold=100, power=0.95, dispersion=1.0)
    print(f"RA={ra:.0e}  Poisson {pois:.2e}  NB(k=1) {nb:.2e}  ratio {nb / pois:.1f}")
# RA=1e-05  Poisson 1.17e+07  NB(k=1) 1.95e+08  ratio 16.7
# RA=1e-06  Poisson 1.17e+08  NB(k=1) 1.95e+09  ratio 16.7
# RA=1e-07  Poisson 1.17e+09  NB(k=1) 1.95e+10  ratio 16.7
# RA=1e-08  Poisson 1.17e+10  NB(k=1) 1.95e+11  ratio 16.7
```

The Poisson column is the floor. It matches the order of magnitude Grimm et al. derive for untargeted SARS-CoV-2 detection at 1% cumulative incidence with a 100-read threshold — 1.7×10⁹ reads for Rothman, 4.3×10⁸ for Crits-Christoph and 2.6×10¹¹ for Spurbeck — where the three-order spread is the RA spread, not a difference in arithmetic. Capture collapses it: 2.4×10⁷ reads for Rothman and 6.0×10² for Crits-Christoph. Over-dispersion, the real regime, multiplies the requirement by roughly an order of magnitude at these thresholds, flat in RA because both mean and variance scale with N·r.

Their costs combine a fixed per-sample processing cost with a per-read sequencing cost, minimised over MiSeq, NextSeq and NovaSeq pricing. At a 1% target cumulative incidence and a 100-read threshold, untargeted SARS-CoV-2 detection costs $271,000, $144,000 and $11.8 million per year across the three studies; at 0.01% it costs $7.87 million, $1.98 million and over $1 billion, against $287,000 and $69,100 with enrichment. Their abstract's conclusion that a respiratory panel lowered "yearly costs by 24-to 29-fold" comes with the limitation stated in the same paper: capture panels "may reduce sensitivity to unknown or unexpected pathogens". Enrichment buys sensitivity for things resembling the probe set, and is the wrong instrument for the agent the system exists to catch.

Deep untargeted sequencing at the implied scale now exists. Justen et al. (2026) sequenced 1,206 samples from 27 sites covering 13 million people at roughly one billion read pairs each — 1.2 trillion read pairs, 357 terabases. Among non-ribosomal reads, "sequences that could not be classified by Kraken dominate (median 28.9%)", and "vertebrate-infecting viruses represent approximately 0.01% of all reads", so a billion read pairs yields on the order of 10⁵ vertebrate-virus reads across hundreds of taxa. Their position is that "the limitation lies in depth, not in untargeted approaches themselves", while conceding that "genome coverage for most pathogens remains partial, limiting strain-level characterization" and that "computational infrastructure must scale to hundreds of terabases". Concordance was real but variable: Spearman R of 0.24-0.92 against wastewater PCR, 0.65-0.84 against clinical testing in Boston.

## What a read that matches nothing is

The depth calculation gives the probability of generating reads from an agent that is present. Whether a detection can be acted on is the harder half.

Unmatched sequence is the baseline state of wastewater, not an anomaly. The 28.9% Kraken-unclassified fraction above is typical; METAGENE-1's pretraining corpus of 1.5 trillion base pairs of US wastewater classifies as 55% bacteria, 2% eukaryote, 2% virus and "41% of reads have no hits and are unclassified or of unknown origin" (Liu et al., arXiv:2501.02045). Even in the human microbiome, Modha et al. (*mSystems* 2022, 10.1128/msystems.01468-21) found "651,529 (2.29%) contigs did not match any currently known sequences" and concluded that "the majority of UCs represent currently unknown microbial genomes" — uncharacterised commensals, not pathogens.

The base rate therefore runs overwhelmingly against any unmatched read being a novel human pathogen. Against a per-sample background of 10⁸ unclassified reads, an alerting rule must clear a false-positive rate of order 10⁻⁸ per read to yield a manageable number of alerts, and no read-level classifier approaches that. Two structural responses exist. The first is to alert on *growth* rather than novelty. The Nucleic Acid Observatory proposal (Nucleic Acid Observatory Consortium, arXiv:2108.02678) pairs reference-based mapping for known threats with "a reference-free strategy that looks for signatures from arbitrary sequences that have begun to exponentially increase in frequency at a given location", because k-mers from a spreading agent "will increase in frequency as a group". Growth converts a one-sample classification problem, where the base rate is hopeless, into a time-series problem whose null is a site's own history — and inherits every compositional problem above, since exponential growth in relative abundance and a drift in rRNA fraction are the same observation.

The second is to require genome-wide evidence. Breadth of coverage — an even spread of reads across a reference rather than a pile on one conserved region — is the standard specificity control, and Parker et al. (2026, medRxiv `10.64898/2026.09.22.26363641`) show what it costs in deployment: in Lagos canal samples, *Vibrio cholerae* was detected in 26 samples under a relaxed k-mer threshold, seven under a balanced threshold, three under a strict one, and "only one sample was confirmed by breadth-of-coverage analyses". *Burkholderia pseudomallei* passed relaxed thresholds with high read counts and nothing above that, "consistent with low abundance, reads concentrated in limited genomic regions and/or conserved sequences shared with related environmental taxa". Their judgement is the operationally correct one: "low-abundance detections may therefore reflect true positives, but could also represent database artefacts or method-specific misclassification", and "residual false-positives cannot be excluded".

Even an unambiguous detection may not attribute to a host. Tisza et al. (medRxiv `10.1101/2024.05.10.24307179`) used Twist panel capture and found H5N1 "detected in 9 of 10 cities", at 19 of 23 sites in 46 of 163 samples. The source was undetermined: "a variant analysis suggests avian or bovine origin but other potential sources, especially humans, could not be excluded", resting on a glutamic acid rather than lysine at PB2 position 627, and the signal "has not correlated with influenza-related hospitalizations". Dairy discharge, bird droppings in the storm system and human infection all enter the same pipe. The same gap governs resistance: Parker et al. detected 281 unique resistance genes including *mcr* and could not place most of them, since "the taxonomic origin of 55% of sequences could not be predicted", with plasmid context resolved for 7%. A resistance gene in a metagenome has no host and, as Ch. 107 develops, predicts no phenotype even when the host is known.

## Learned representations, assessed on what they were trained to do

Sequence models are now applied here, and the published evaluations mostly measure agreement with the reference-based pipelines they are meant to supersede. METAGENE-1, a 7B decoder pretrained on 1.69 trillion base pairs of wastewater reads with a 1,024-token BPE vocabulary, reports a macro-average MCC of 92.96 on a four-dataset pathogen-detection benchmark against 87.92 for DNABERT-2 and 82.43 for a 2.5B Nucleotide Transformer. The label construction bounds the claim: pathogen reads are those where "Kraken 2 identifies at least one hit on a k-mer associated with a human-infecting virus" *and* the read aligns to a GenBank human-infecting virus genome. The benchmark measures how well the model reproduces a reference-based classifier on reads that reference-based methods already classified — a useful efficiency result that cannot speak to novel agents, since by construction no positive is novel. Its anomaly-detection experiment separates wastewater reads from human, mouse and random sequences by length-normalised cross entropy, which discriminates sequencing sources rather than new agents within wastewater.

The reference-free comparison that does address novelty is more sobering. Popov et al. (2026, medRxiv `10.64898/2026.05.03.722517`) evaluated coverage-based, k-mer, clustering and genomic-language-model pipelines for detecting a spreading organism between two metagenomic datasets, using pre- and post-2020 nasopharyngeal RNA-seq for SARS-CoV-2 and a spike-in of divergent Egovirales reads chosen because they postdate the language model's training data. The coverage-based pipeline was most sensitive, reaching 100% SARS-CoV-2 coverage breadth with nucleotide selectivity above 68% at 10,000 spiked reads, at "20 days of user CPU time" for 2 billion read pairs. The k-mer pipeline was ten-fold cheaper at 79.5% selectivity but reached "0% coverage when target reads accounted for less than 1% of the total dataset". The ViraLM pipeline achieved full coverage breadth at every spike level with selectivity peaking at 6.89% and falling to 0.07%, which they attribute to isometric partitioning of the latent space: "the appearance of target sequences in a cell causes all sequences in that cell to be labeled positive". A reference-free VQ-VAE applied to wastewater reads reports silhouette scores of 0.44 against unlabelled k-means clusters (Chinda, Azumah and Venkateswara, arXiv:2512.03158) — clustering geometry, not lineage recovery, with no comparison against Freyja on abundance error. Cluster separation in an embedding space is not evidence that the clusters are lineages.

## Designing for the unknown

Target-agnostic and panel-based designs trade along one axis: the panel multiplies sensitivity for everything it covers and provides nothing for what it does not. The gap is orders of magnitude in RA and therefore in cost, so a capture-only programme is cheap and structurally blind, while an untargeted-only one is sensitive in principle and, at affordable depths, insensitive to any single respiratory agent. The tiered design Parker et al. propose — periodic untargeted baseline surveys to establish what circulates, then routine targeted assays and amplicon sequencing on the locally relevant subset — puts depth where the prior is strongest while keeping a channel open for what the panel misses.

Archived samples do the work real-time alerting cannot. Both the New York poliovirus investigation and the Italian retrospective rest on samples banked for another purpose: La Rosa et al. (*Sci. Total Environ.* 2020, 750:141711) found SARS-CoV-2 RNA in archived Italian influent, the earliest confirmed positive dating "back to 18 December 2019 in Milan and Turin", from 40 samples spanning October 2019 to February 2020. Their confirmation discipline is the model for any retrospective claim: only samples positive by both nested and real-time RT-PCR counted, with inter-assay agreement of just "65.0% (26/40 paired results)", all amplicons sequenced, and the acknowledgement that "most of the positive samples (23/26) were below the analytical LOQ". Claims of much earlier detection lacking that discipline have not held. A freezer archive with an extraction-grade chain of custody is the cheapest component of a surveillance system and the one most often omitted.

Site selection is the other lever. The plant inlet maximises people per sample and minimises resolution; upstream manholes and individual buildings trade coverage for attribution, which is why Karthikeyan et al. ran 131 samplers across 360 campus buildings alongside a 2.3-million-person county plant. Travel hubs concentrate importation rather than local prevalence, which helps early detection and makes the denominator meaningless.

```nextflow
nextflow.enable.dsl = 2

// Two tiers over the same extract: deep untargeted for discovery, capture for
// sensitivity on the known panel. The barcode and database versions are
// parameters because a series demixed against different versions is not a
// series (Ch. 103); see Ch. 18 for provenance conventions.
params.barcode_version = 'usher_2026-12-01'
params.kraken_db       = '/refs/k2_standard_20261201'
params.depth_target    = 1_000_000_000

process PROFILE {
    tag "${sample}"
    input:  tuple val(sample), path(r1), path(r2)
    output: tuple val(sample), path("${sample}.k2report"), path("${sample}.bracken")
    script:
    """
    kraken2 --db ${params.kraken_db} --paired --threads ${task.cpus} \
            --report ${sample}.k2report --output /dev/null ${r1} ${r2}
    bracken -d ${params.kraken_db} -i ${sample}.k2report \
            -o ${sample}.bracken -r 150 -l S -t 10
    """
}

process BREADTH {
    // Breadth of coverage, not read count, is the specificity control: reads
    // piled on one conserved region are the signature of a database artefact.
    tag "${sample}"
    input:  tuple val(sample), path(r1), path(r2), path(panel)
    output: tuple val(sample), path("${sample}.breadth.tsv")
    script:
    """
    minimap2 -ax sr -t ${task.cpus} ${panel} ${r1} ${r2} \
      | samtools sort -@ ${task.cpus} -o aln.bam && samtools index aln.bam
    samtools coverage aln.bam \
      | awk 'NR==1 || (\$5 >= 1000 && \$6 >= 90)' > ${sample}.breadth.tsv
    """
}

process DEMIX {
    tag "${sample}"
    input:  tuple val(sample), path(bam), path(ref), path(barcodes)
    output: tuple val(sample), path("${sample}.demix.tsv")
    script:
    """
    freyja variants ${bam} --variants v.tsv --depths d.tsv --ref ${ref}
    freyja demix v.tsv d.tsv --barcodes ${barcodes} --confirmedonly \
                 --depthcutoff 10 --eps 0.01 --output ${sample}.demix.tsv
    sed -i '1i # barcode_version=${params.barcode_version}' ${sample}.demix.tsv
    """
}

process GROWTH {
    // Site-relative anomaly detection: a taxon's trajectory against that site's
    // own history, on tobamovirus-normalised abundance rather than total-read
    // relative abundance, which moves with the rRNA fraction.
    input:  path profiles
    output: path "growth_flags.tsv"
    script:
    """
    kmer_growth.py --profiles ${profiles} --normaliser Tobamovirus \
                   --window 8 --min-sites 2 --fdr 0.01 --out growth_flags.tsv
    """
}

workflow {
    reads = Channel.fromFilePairs(params.reads, flat: true)
    prof  = PROFILE(reads)
    BREADTH(reads.combine(Channel.fromPath(params.panel)))
    DEMIX(Channel.fromPath(params.bams).map { b ->
        tuple(b.simpleName, b, file(params.ref), file(params.barcodes)) })
    GROWTH(prof.map { s, k, b -> b }.collect())
}
```

```bash
# Where a programme lacks local compute, CZ ID runs equivalent profiling and
# AMR workflows on uploaded reads; sample provenance still has to be recorded
# locally, because the platform's database versions also move.
czid metagenomics upload-samples -p 'WW-Sentinel-2027' \
  --sequencing-platform Illumina --metadata-csv ww_metadata.csv \
  ./fastq_batch_2027_01/
czid amr upload-samples -p 'WW-Sentinel-2027' \
  --metadata-csv ww_metadata.csv ./fastq_batch_2027_01/
```

## Where these systems fail

A system's detection limit is set by its weakest step, and that step is almost never the sequencer. Grab sampling instead of 24-hour composite collection, as Parker et al. note, "provides a representation of shedding at a single timepoint... introducing variability in pathogen abundance per sample and limiting detection sensitivity". Concentration efficiency, extraction yield under inhibition, and the fraction of a degraded genome long enough to assign dominate the limit; depth added to a sample whose target was lost at concentration buys nothing, and a simulation finding that coverage and read length barely affect lineage calling is a statement about which half of the pipeline was modelled.

The denominator is usually wrong. Catchment boundaries are drawn by sewer topology, not census tract; combined sewers admit stormwater and change the catchment with the weather; hospital and industrial inputs inject material whose population attribution is undefined; residents commute out while workers commute in, so daytime and nighttime populations differ and only one is in the register. Karthikeyan et al. name their own version — "many students living off-campus did not contribute to campus wastewater" — alongside "precise geolocation of all clinical samples was not possible", which blunts both sides of any wastewater-versus-clinical comparison.

Lead-time claims are the most over-read result here, and the Karthikeyan paper is the case to read carefully. Its abstract reports detection of variants "up to 2 weeks before detection through clinical genomic surveillance", and the Results support that for lineage *frequency trajectories*: Alpha and Delta rose in wastewater "up to 14 days before", Mu appeared "nearly 4 weeks before its first detection through clinical genomic surveillance on campus", and the Discussion cites "the detection of Omicron at just over 1% abundance 11 days ahead of the first local clinical observation". But the same Results section, analysing 20 exact and 103 near-exact sequence matches between campus wastewater and clinical samples, reports that the authors "did not observe any overall bias towards earlier or later detection in wastewater", while "more than half of the clinical-wastewater sequence pairs demonstrate earlier detection in wastewater". Both statements are in the paper, and they do not conflict once the comparison is specified: first appearance of a *rising lineage* in an aggregate population signal precedes its appearance in a sparse clinical sample, because wastewater integrates over everyone while clinical sequencing samples a fraction of those who sought testing; matched *individual* shedding events show no systematic advantage. A lead time quoted without saying which comparison produced it is uninterpretable, and the gap scales with clinical sequencing intensity. Epsilon, as the paper notes, "was circulating at the start of wastewater collection, and thus could not be detected early" — the lead times are conditioned on catching a lineage during its growth phase.

Environmental detections have no ground truth. A clinical genome has a patient; a wastewater detection has a catchment and a confidence score. With no confirmatory test and no second specimen, a true low-abundance detection separates from a database artefact only by demanding more evidence from the same reads — hence the weight on breadth thresholds and multi-method concordance, and hence the awkwardness of pipeline discordance, which picking the tool that agrees with expectation does not resolve.

The structural problem is validation. An agnostic system's sensitivity can be measured against agents that have already appeared, because their sequences exist and their RA can be fitted. It cannot be measured against the agent the system is built to catch, because that agent's shedding rate, tissue tropism, environmental persistence, recovery through the concentration protocol and genomic distance from anything in the reference set are all unknown and jointly determine the detection limit. Spike-in experiments with a divergent known virus, as in the Egovirales and synthetic-lineage designs above, bound the computational half of the problem while assuming the wet-lab half away. A programme can state the depth it buys, the RA it would need, the breadth threshold it applies and the false-positive rate of its growth test on historical data; it cannot state its probability of catching the next thing, and a figure offered for that is an extrapolation from the viruses that happened to be in the training window.
