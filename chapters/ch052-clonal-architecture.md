# Chapter 52 - Clonal Architecture

- [From allele fraction to cancer cell fraction](#from-allele-fraction-to-cancer-cell-fraction)
- [Purity and ploidy](#purity-and-ploidy)
  - [ASCAT](#ascat)
  - [Battenberg](#battenberg)
  - [FACETS](#facets)
  - [The purity-ploidy degeneracy](#the-purity-ploidy-degeneracy)
- [Clustering cancer cell fractions](#clustering-cancer-cell-fractions)
  - [The methods in use](#the-methods-in-use)
- [What bulk cannot resolve](#what-bulk-cannot-resolve)
  - [Resolution is set by depth and purity jointly](#resolution-is-set-by-depth-and-purity-jointly)
  - [Identifiability is up to partitions, not populations](#identifiability-is-up-to-partitions-not-populations)
  - [Subclonal copy number and subclonal mutation are confounded](#subclonal-copy-number-and-subclonal-mutation-are-confounded)
  - [The subclonal tail is not evidence of a subclone](#the-subclonal-tail-is-not-evidence-of-a-subclone)
- [Commands](#commands)

A tumour is a population of cells related by descent, and bulk sequencing measures that population only through the allele fractions of its mutations. Subclonal reconstruction is the inverse problem: recover the number of cell populations, each one's size, and which mutations each carries, from allele fractions, local copy number and purity. The forward map is a mixture, so the inverse problem is a deconvolution, and which features of the population that deconvolution identifies is a question about the mixture rather than about the algorithm. Building a phylogeny from the recovered clusters is (Ch. 53); the copy-number measurement itself is (Ch. 45).

## From allele fraction to cancer cell fraction

For a mutation at a locus with tumour total copy number $c_T$, normal copy number $c_N$ (2 on autosomes, 1 on male sex chromosomes), multiplicity $m$ (the number of the $c_T$ copies carrying the mutation), purity $\rho$ and cancer cell fraction $\phi$ (the fraction of *tumour* cells carrying it),

$$\mathrm{VAF} = \frac{\rho\, \phi\, m}{\rho\, c_T + (1-\rho)\, c_N}.$$

Inverting for $\phi$,

$$\phi = \mathrm{VAF} \cdot \frac{\rho\, c_T + (1-\rho)\, c_N}{\rho\, m},$$

which is the quantity every clustering method works in, because it is comparable across loci of different copy number and across samples of different purity, which VAF is not.

Three of the four quantities on the right are inferred rather than measured. $c_T$ comes from segmentation, $\rho$ from the purity estimator, and $m$ from inverting the same equation under an assumption. Only VAF is observed, and it is observed with binomial noise: at depth $d$ the standard error of an allele fraction near 0.2 is about $\sqrt{0.16/d}$, or 0.04 at $d = 100$, which maps to a CCF standard error near 0.11 at $\rho = 0.7$ in a diploid region.

Multiplicity is the worst-behaved of the three. The data constrain the product $\phi\, m$, not $\phi$ and $m$ separately, so a clonal mutation present on two of two copies and a mutation at $\phi = 0.5$ on one copy produce the same allele fraction. The standard resolution is to estimate $m$ pointwise by inverting the equation at $\phi = 1$ and rounding into $[1, c_{\text{major}}]$, then cluster with $m$ fixed. That is correct for clonal mutations and wrong for subclonal mutations in gained regions, which it pushes toward $m = 1$ and therefore toward an over-estimated CCF. Methods that instead place a prior over genotype states and marginalise (PyClone and its descendants) propagate the ambiguity into the posterior, which is more honest and does not remove it.

## Purity and ploidy

Purity and ploidy are not nuisance parameters that can be set aside: every CCF in the tumour is proportional to the purity estimate, so a 10% purity error is a 10% error in every cancer cell fraction and can move a cluster across the clonal/subclonal boundary.

### ASCAT

ASCAT (Van Loo et al., *PNAS* 2010) takes logR (read depth or array intensity ratio) and B-allele frequency at germline heterozygous SNPs, segments them jointly with allele-specific piecewise constant fitting (ASPCF), and then searches a two-dimensional grid of purity $\rho$ and ploidy $\psi$ for the pair that makes the implied allele-specific copy numbers closest to integers across the genome. The goodness-of-fit surface is the method's output as much as the point estimate: a well-determined tumour has one sharp optimum, and an ill-determined one has several.

ASCAT 3 (v3.2.0 at the time of writing) extends this to sequencing data: `ascat.prepareHTS` derives logR and BAF from tumour and normal BAM or CRAM with alleleCounter, logR correction covers GC content and optionally replication timing through spline-based linear models, and `gamma` must be set to 1 for HTS data (the array default compensates for intensity compression that sequencing does not have). The ASPCF penalty default is 70, raised from 25, with 25 recommended for targeted sequencing because of data sparsity. Final ploidy is taken from the fitted profile rather than from the grid search.

### Battenberg

ASCAT assigns one integer allele-specific state per segment, which is wrong whenever a copy-number change is subclonal. Battenberg (Nik-Zainal et al., *Cell* 2012) tests each segment for clonality and fits the subclonal ones as a two-state mixture.

Germline heterozygous SNPs are phased with Impute2 against the 1000 Genomes panel in 5 Mb windows, giving haplotype blocks of roughly 300 kb; within a block, a copy-number aberration separates the two haplotype frequency bands, and recombination between blocks switches which band is which. Piecewise constant fitting with breakpoint penalty 3 locates the switch points, which chains the blocks into chromosome-scale phasing and makes the haplotype frequency a far less noisy statistic than per-SNP BAF.

For a clonal segment the expected haplotype frequency is

$$\mathrm{hf} = \frac{1 - \rho + \rho\, n_B}{2(1-\rho) + \rho\,(n_A + n_B)}.$$

Observed haplotype frequencies are compared against the nearest clonal states by a two-sided $t$-test at $\alpha = 0.05$, and a segment is declared subclonal only when it also deviates by at least 0.01 from those states. A subclonal segment is then modelled as three populations, normal cells at $1 - \rho$, aberrant tumour cells at $\rho\tau$ and non-aberrant tumour cells at $\rho(1-\tau)$, under the assumption that the aberration arose once and changed exactly one copy of one allele. That assumption restricts the four candidate integer state pairs to two, with total copy number from logR selecting between them, and the haplotype frequency then solves for $\tau$. Confidence intervals come from 1,000 bootstrap resamples of the allele counts.

### FACETS

FACETS (Shen and Seshan, *Nucleic Acids Res.* 2016) is designed for capture-based sequencing, where BAF is distorted by reference mapping bias. It replaces BAF with the log odds ratio of variant allele counts between tumour and normal at heterozygous sites, which cancels that bias, and uses the squared logOR because the data are unphased. Segmentation extends circular binary segmentation to a bivariate Hotelling $T^2$ statistic built from Mann-Whitney statistics on logR and logOR, with a scaling factor inversely proportional to the heterozygous rate that up-weights the sparser allelic information; SNP-dense regions are subsampled within 150-250 bp intervals to break the serial correlation in read counts that otherwise causes hypersegmentation, and GC bias is removed by LOESS over 1 kb windows.

The aneuploidy problem appears as an unknown location shift of logR, and FACETS estimates that shift (`dipLogR`) from allelically balanced segments by deciding whether they represent a 1+1 or a 2+2 state. Integer copy numbers and cellular fraction are then fitted by EM over a Gaussian and non-central $\chi^2$ mixture with the copy-number states as missing data. Clonal segments are assigned cellular fraction equal to purity, and subclonal clusters are added when a segment's fitted cellular fraction is at least 0.05 below the clonal fit, to a default maximum of five clusters.

On a TCGA lung adenocarcinoma exome cohort, purity and ploidy were highly concordant with ABSOLUTE, with FACETS identifying about 6% additional aneuploid tumours through LOH patterns that logR alone does not reveal. Integer copy number concordance held for samples with ploidy differences under 0.5, purity above 30%, and segments over 10 Mb, which is a precise statement of where the method's agreement with others breaks down.

### The purity-ploidy degeneracy

The fundamental ambiguity is that logR measures copy number relative to the sample's average, so $(\rho, \psi)$ and a fit at roughly $(\rho', 2\psi)$ can both place every segment near an integer. The canonical confusion is between a 70%-pure diploid tumour with one-copy losses and a 40%-pure tetraploid tumour with two-copy losses: both predict the same relative depths. Three things break it, imperfectly. Allelic imbalance distinguishes 2+0 from 1+1 at the same total copy number, and is the main reason allele-specific methods beat depth-only methods. Subclonal segments' fractional levels are inconsistent with the wrong baseline. And the mutation multiplicity distribution should be consistent with the copy-number fit, since a tetraploid genome has mutations at $m = 2$ that a diploid one does not. Where none of these resolves the fit, the goodness-of-fit surface has two comparable optima, and the honest output is both. FACETS flags this condition explicitly ("could be polyclonal 1 copy loss" when the only lower-level segments are 2+1 and 2+0, which is the whole-genome-doubled reading, against 1+0 from 1+1 at two cellular fractions, which is the diploid reading). Whole-genome doubling status is wrong in roughly the fraction of cases where the surface is flat, and because WGD is the reference event for mutation timing (Ch. 53), that error propagates.

## Clustering cancer cell fractions

Given per-mutation read counts, copy number and purity, the model is a mixture over cancer cell fractions. For mutation $i$ in sample $s$ with $b_{is}$ variant reads out of $d_{is}$,

$$b_{is} \sim \text{Binomial}\big(d_{is},\; \xi_{is}(\phi_{z_i,s})\big), \qquad
\xi_{is}(\phi) = \frac{\rho_s \phi m_{is}}{\rho_s c_{T,is} + (1-\rho_s) c_{N,is}},$$

with $z_i$ the cluster assignment and $\phi_{k,s}$ the CCF of cluster $k$ in sample $s$. A Dirichlet process prior on the cluster weights avoids fixing the number of clusters; a beta-binomial emission replaces the binomial where read counts are overdispersed, which they usually are.

A blocked Gibbs sampler for the truncated stick-breaking representation alternates three conditionally independent steps and vectorises cleanly:

```python
import jax
import jax.numpy as jnp
from functools import partial
from jax.scipy.special import gammaln

jax.config.update("jax_enable_x64", True)


def binom_logpmf(k, n, p):
    p = jnp.clip(p, 1e-9, 1 - 1e-9)
    return (gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
            + k * jnp.log(p) + (n - k) * jnp.log1p(-p))


def expected_vaf(phi, mult, cn_tumour, cn_normal, purity):
    """VAF of a mutation carried at multiplicity `mult` by a fraction `phi`
    of tumour cells in a sample of the given purity."""
    return (purity * phi * mult) / jnp.maximum(
        purity * cn_tumour + (1.0 - purity) * cn_normal, 1e-9)


def estimate_multiplicity(alt, depth, cn_tumour, cn_normal, cn_major, purity):
    """Point estimate of multiplicity: invert the VAF equation at phi = 1 and
    round into [1, cn_major]. This is the step that breaks the phi-m
    degeneracy, and it is biased for any mutation whose true CCF is low in a
    gained region."""
    vaf = alt / jnp.maximum(depth, 1.0)
    m = vaf * (purity * cn_tumour + (1.0 - purity) * cn_normal) / purity
    return jnp.clip(jnp.round(m), 1.0, jnp.maximum(cn_major, 1.0))


@partial(jax.jit, static_argnames=("n_iter", "k_max", "n_grid"))
def dp_gibbs(key, alt, depth, mult, cn_tumour, cn_normal, purity,
             n_iter=2000, k_max=20, n_grid=101, alpha=1.0):
    """Blocked Gibbs sampler for a truncated stick-breaking Dirichlet process
    mixture over cancer cell fractions, with CCFs on a grid. Returns the
    assignment vector and the cluster CCFs at every iteration."""
    n = alt.shape[0]
    grid = jnp.linspace(1.0 / n_grid, 1.0, n_grid)

    def loglik_at(phi):
        return binom_logpmf(
            alt, depth,
            expected_vaf(phi, mult, cn_tumour, cn_normal, purity))

    LL = jax.vmap(loglik_at)(grid)                      # (G, N)

    def step(carry, _):
        key, g_idx, log_w = carry
        key, k1, k2, k3 = jax.random.split(key, 4)

        # 1. assignments, conditionally independent given weights and CCFs
        logits = log_w[:, None] + LL[g_idx, :]          # (K, N)
        z = jax.random.categorical(k1, logits.T, axis=-1)

        # 2. cluster CCFs from the grid posterior of their members
        onehot = jax.nn.one_hot(z, k_max)               # (N, K)
        g_idx = jax.random.categorical(k2, (LL @ onehot).T, axis=-1)

        # 3. stick-breaking weights
        counts = onehot.sum(axis=0)
        tail = jnp.cumsum(counts[::-1])[::-1] - counts
        v = jax.random.beta(k3, 1.0 + counts, alpha + tail).at[-1].set(1.0)
        log_w = jnp.log(jnp.clip(v, 1e-12, 1.0)) + jnp.concatenate(
            [jnp.zeros(1),
             jnp.cumsum(jnp.log(jnp.clip(1 - v, 1e-12, 1.0)))[:-1]])

        return (key, g_idx, log_w), (z, grid[g_idx])

    key, sub = jax.random.split(key)
    g0 = jax.random.randint(sub, (k_max,), 0, n_grid)
    w0 = jnp.full((k_max,), -jnp.log(k_max))
    _, trace = jax.lax.scan(step, (key, g0, w0), None, length=n_iter)
    return trace
```

The CCF grid is what makes the sampler fast: the per-mutation log-likelihood at every grid point is computed once into an array `LL` of shape (grid, mutations), after which each Gibbs sweep is two categorical draws and a Beta draw, all vectorised. PyClone-VI makes the same discretisation for the same reason and reports that 100 grid points give CCFs accurate to 0.01.

Three practical points. The sampler's output is a trace, and the quantity to summarise is the posterior co-clustering matrix (the fraction of post-burn-in iterations in which mutations $i$ and $j$ share a cluster), not the assignment at any single iteration, because label switching makes individual assignments meaningless across iterations. A truncation at $K$ clusters is an approximation to the Dirichlet process whose error is negligible when the occupied count stays well below $K$, which must be checked rather than assumed. And the concentration $\alpha$ controls how readily the sampler opens new clusters, so it should be given a prior (Battenberg uses Gamma(0.01, 0.01)) rather than fixed, unless the cluster count is being deliberately regularised.

### The methods in use

| Method | Model | Inference | Copy number handling | Notes |
|---|---|---|---|---|
| SciClone (Miller et al., *PLoS Comput. Biol.* 2014) | Beta (default), binomial or Gaussian mixture | Variational Bayes, k-means init, 10 clusters by default | Restricted to copy-neutral LOH-free regions | Prunes clusters with fewer than 3 variants or under 0.5%; needs roughly 200+ variants; subclones separated by under about 7% VAF not resolved |
| PyClone | Dirichlet process over genotype-aware binomial/beta-binomial | MCMC | Genotype states with prior weights, multiplicity marginalised | $O(n^2)$ memory; impractical at whole-genome mutation counts |
| PyClone-VI (Gillis and Roth, *BMC Bioinformatics* 2020) | Finite mixture, Dirichlet and categorical priors, CCF on a grid | Mean-field variational inference, multiple restarts | As PyClone, through local hyperparameters | $O(n)$ memory, nearly two orders of magnitude faster than PyClone; set $K$ larger than needed and let inference use what the data support |
| DPClust / Battenberg (Nik-Zainal et al., *Cell* 2012) | Dirichlet process, stick-breaking, binomial | Gibbs sampling | Subclonal allele-specific copy number fitted first | Weights corrected for detection sensitivity at each subclonal fraction, estimated by a fitted three-parameter logistic |

The runtime difference is not cosmetic. On the DREAM challenge data, total observed runtimes were 5,960 s for PyClone-VI, 38,400 s for QuantumClone, 74,300 s for PyClone and 156,000 s for PhyloWGS. On synthetic data PyClone and PyClone-VI are statistically indistinguishable in accuracy (mean V-measure difference 0.011 favouring PyClone, mean CCF error difference 0.00036 favouring PyClone-VI), so the variational approximation costs essentially nothing here.

The sensitivity correction in DPClust is the component most often omitted and most consequential. Low-CCF clusters are detected with probability well below 1, so the observed CCF distribution is truncated from below, and uncorrected cluster weights systematically under-state the mutation content of small subclones. Correcting requires an explicit detection model, which requires knowing the caller's sensitivity as a function of VAF and depth (Ch. 43).

## What bulk cannot resolve

### Resolution is set by depth and purity jointly

Two populations are separable only if their CCFs differ by more than the sampling noise in the CCF estimate, which scales as $\sqrt{\mathrm{VAF}(1-\mathrm{VAF})/d}$ divided by $\rho$. The practical consequence is measurable. Simulating 300 mutations in each of two subclones, diploid, purity 0.8, and running the sampler above:

| True CCFs | 30x | 60x | 120x | 300x |
|---|---|---|---|---|
| 0.60 / 0.40 | merged (515 of 600 at 0.49) | separated (0.62 / 0.42) | separated (0.60 / 0.39) | separated (0.60 / 0.41) |
| 0.50 / 0.40 | merged (0.45) | merged (0.45) | partly separated (0.49 / 0.38) | separated (0.51 / 0.41) |
| 0.45 / 0.40 | merged (0.43) | merged (0.43) | merged (0.43) | mostly merged (0.44 with a small 0.36) |

A 0.05 CCF separation is not recoverable at any depth a clinical experiment will run, and a 0.10 separation requires better than 100x in a 80%-pure diploid tumour. Reported subclone counts are therefore a function of depth and purity before they are a function of biology, and comparing subclone counts across cohorts sequenced to different depths measures the sequencing, not the tumours.

The SMC-Het benchmark quantifies the same effect in the parameter that matters: NRPCC, the number of reads per clonal copy, which is depth scaled by purity and ploidy. Across 31 containerised submissions plus five reference methods over 51 simulated tumour phylogenies and 12,061 runs, the authors recommend an NRPCC of at least 32 and advise optimising NRPCC rather than raw read depth (Salcedo et al., *Nat. Biotechnol.* 2024). Algorithm choice explained 19-35% of score variance per subchallenge against about 15% for tumour identity, and among the top five algorithms NRPCC alone explained 19.8% of the variance in one subchallenge's score. Subclone number was systematically under-predicted as tree depth increased ($\beta = -1.18$, $p = 1.60 \times 10^{-41}$), and subclonal copy-number alterations reduced clonality accuracy ($B = -0.21$, $p = 1.14 \times 10^{-6}$). Clonal SNV assignment was the comparatively easy task: 14 of 20 algorithms achieved median specificity and sensitivity above 80%.

### Identifiability is up to partitions, not populations

The mixture is identifiable only up to the partition of mutations into groups whose CCF vectors are distinguishable. Two biologically distinct cell populations with the same CCF in every sequenced sample are one cluster as far as the likelihood is concerned, and no amount of depth changes this, because the data contain no statistic that separates them. Three corollaries:

**Sample count bounds resolvable structure.** With one sample, CCFs are points on a line, and populations can be ordered but siblings at equal size cannot be distinguished from a single population. With $m$ samples they are points in $[0,1]^m$, and two populations are separable if they differ in any coordinate, which is why multi-region and longitudinal sampling buys structure rather than only precision (Ch. 53).

**Clusters are not clones.** A cluster is a set of mutations sharing a CCF. Interpreting it as a cell population further assumes that mutations at the same frequency arose in the same lineage, which neutral evolution violates by construction: independent lineages drift to similar sizes.

**The clustering does not determine the tree.** The pigeonhole constraint, that a parent cluster's CCF must be at least the sum of its children's CCFs in every sample, restricts which trees are consistent with a clustering but generally leaves several, and the number grows combinatorially with cluster count (Ch. 53).

### Subclonal copy number and subclonal mutation are confounded

A mutation at CCF 0.5 on one copy in a diploid region, and a clonal mutation in a region whose copy-number gain is present in half the tumour cells, produce indistinguishable allele fractions at that locus. Separating them requires the copy-number inference to have already resolved the segment's subclonality, which means the error in Battenberg or FACETS at that segment is injected directly into the CCF of every mutation it contains. This is why SMC-Het found subclonal CNAs degrade clonality accuracy, and why the order of operations (copy number first, then CCF, with copy-number uncertainty not propagated) is the weakest link in standard pipelines.

### The subclonal tail is not evidence of a subclone

The cumulative count of mutations above allele frequency $f$ under neutral exponential growth is

$$M(f) \propto \frac{1}{f} - \frac{1}{f_{\max}},$$

so a neutrally growing tumour produces a continuous power-law tail of low-frequency mutations, not discrete clusters. Any clustering method applied to such a tail will return clusters, because the model it fits has clusters in it. Williams et al. (*Nat. Genet.* 2016) proposed testing for neutrality by the fit of this linear relation, with $R^2 > 0.98$ as the criterion, and Tarabichi et al. (*Nat. Genet.* 2018) showed the test does not work: in branching-process simulations $R^2 > 0.98$ was neither necessary nor sufficient for neutrality, non-neutral tumours were classified as neutral 53.5% of the time, and the ROC AUC over 1,919 neutral and 1,919 non-neutral simulated tumours was 0.42, below chance. The copy-number confound compounds it: in whole-genome-doubled tumours, 37% of the dataset analysed, clonal mutations acquired after doubling peak at or below VAF 0.25, inside the very window the test fits. Applying dN/dS (Ch. 51) to the subclonal mutations of tumours classified as neutral detected significant positive selection, so the VAF distribution had missed selection that was present.

The practical reading is conservative in both directions. A detected subclone is a hypothesis that requires either a driver assignment, a multi-region or longitudinal confirmation, or a CCF separation comfortably above the resolution limit of the data. An absence of detected subclones is not evidence of clonal homogeneity, since the resolution limit above shows what that absence is compatible with.

## Commands

```bash
# 1. Allele-specific copy number and purity, ASCAT 3, from BAMs.
Rscript -e '
library(ASCAT)
ascat.prepareHTS(
  tumourseqfile = "tumour.bam", normalseqfile = "normal.bam",
  tumourname = "T1", normalname = "N1",
  allelecounter_exe = "alleleCounter",
  alleles.prefix = "G1000_alleles_hg38_chr",
  loci.prefix    = "G1000_loci_hg38_chr",
  gender = "XY", genomeVersion = "hg38", nthreads = 8,
  tumourLogR_file = "T1_LogR.txt", tumourBAF_file = "T1_BAF.txt",
  normalLogR_file = "N1_LogR.txt", normalBAF_file = "N1_BAF.txt")
ascat.bc <- ascat.loadData("T1_LogR.txt", "T1_BAF.txt",
                           "N1_LogR.txt", "N1_BAF.txt",
                           gender = "XY", genomeVersion = "hg38")
ascat.bc <- ascat.correctLogR(ascat.bc, GCcontentfile = "GC_G1000_hg38.txt",
                              replictimingfile = "RT_G1000_hg38.txt")
ascat.bc <- ascat.aspcf(ascat.bc, penalty = 70)   # 25 for targeted panels
out <- ascat.runASCAT(ascat.bc, gamma = 1)        # gamma = 1 for HTS
cat(out$purity, out$ploidy, "\n")
print(ascat.metrics(ascat.bc, out))'

# 2. FACETS, for capture-based sequencing.
#    -r is the minimum depth in the NORMAL (first BAM), 0 for the tumour.
snp-pileup -g -q15 -Q20 -P100 -r25,0 \
           00-common_all.vcf.gz T1_N1.csv.gz normal.bam tumour.bam
Rscript -e '
library(facets)
set.seed(1)
rcmat <- readSnpMatrix("T1_N1.csv.gz")
xx <- preProcSample(rcmat, gbuild = "hg38")
oo <- procSample(xx, cval = 150)       # 25-100 exome, 100-400 WGS
print(oo$dipLogR); print(oo$flags)     # flags warns on an unstable baseline
fit <- emcncf(oo)
cat(fit$purity, fit$ploidy, "\n")
head(fit$cncf[, c("chrom","start","end","tcn.em","lcn.em","cf.em")])'

# 3. Subclonal reconstruction with PyClone-VI.
#    Input: mutation_id sample_id ref_counts alt_counts major_cn minor_cn
#           normal_cn [tumour_content] [error_rate], one row per mutation
#           per sample; a mutation missing from any sample is dropped.
pyclone-vi fit -i cohort.tsv -o cohort.h5 \
               -c 40 -d beta-binomial -r 20 -g 100
pyclone-vi write-results-file -i cohort.h5 -o cohort_clusters.tsv
# -> mutation_id, sample_id, cluster_id, cellular_prevalence,
#    cellular_prevalence_std, cluster_assignment_prob
```

Setting `-c` (maximum clusters) too low truncates the mixture and merges populations; setting it far above the data's resolution costs runtime and nothing else, since the variational fit empties the surplus components. The `cluster_assignment_prob` column is the one to filter on before any downstream use: a mutation assigned at probability 0.4 contributes noise to every tree built from the clustering.
