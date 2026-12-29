# Chapter 531 - Imaging Genetics and Shape GWAS

- [Heritability of anatomical phenotypes](#heritability-of-anatomical-phenotypes)
- [The dimensionality problem](#the-dimensionality-problem)
- [Vertex-wise and voxel-wise association](#vertex-wise-and-voxel-wise-association)
- [Multivariate tests](#multivariate-tests)
- [Global-to-local segmentation of shape](#global-to-local-segmentation-of-shape)
- [Multiple testing over correlated phenotypes](#multiple-testing-over-correlated-phenotypes)
- [Replication](#replication)
- [Mendelian randomization on anatomical traits](#mendelian-randomization-on-anatomical-traits)
- [Why the effects are small](#why-the-effects-are-small)
- [From locus to mechanism](#from-locus-to-mechanism)

A shape GWAS asks which common variants associate with the form of a structure rather than with its size. The statistical problem it creates is not the one standard GWAS machinery was built for: the phenotype is a vector of thousands of correlated coordinates, the biological signal is distributed across them, and the univariate reflex — one test per coordinate, Bonferroni over coordinates — throws away most of the power before the first variant is tested.

## Heritability of anatomical phenotypes

Anatomical measures are heritable at the level reported in Ch. 530, with meaningful variation across modality and across structure. White matter microstructure carries the higher end of brain SNP heritability, reported at 20–60% (Elliott et al., *Nature* 2018). Subcortical shape phenotypes sit lower: across 16 regions represented as 128-dimensional learned embeddings, mean per-region SNP heritability ranged from 0.068 in the right thalamus to 0.187 in the left caudate, with individual embedding dimensions spanning 0.007 to 0.306 (Islam, Zhao et al., 2026, bioRxiv 10.64898/2026.11.30.770290).

Three facts about these estimates shape everything downstream. Heritability is bounded above by measurement reliability (Ch. 529), so a low estimate for a hard-to-segment structure is ambiguous between weak genetics and noisy measurement. Heritability of a shape phenotype depends on how size was handled, because size is the most heritable component of form and removing it removes heritability along with it (Ch. 517). And a per-dimension heritability says nothing about whether the dimensions share a genetic basis, which is the question multivariate testing exists to answer.

## The dimensionality problem

A landmark configuration with *k* landmarks in three dimensions has 3*k* − 7 shape dimensions after Procrustes superimposition (Ch. 515); a cortical surface has on the order of 10⁵ vertices; a segmented volume has 10⁵–10⁶ voxels inside the structure. Against roughly 10⁷ imputed variants, the naive test count runs from 10¹² to 10¹³. The first voxelwise GWAS required approximately 1.4 × 10¹⁰ tests, and subsequent methods improved the computational feasibility rather than the multiplicity (reviewed in Islam, Zhao et al., 2026).

Four strategies exist, and they trade different things.

**Reduce the phenotype first.** Principal components, spherical harmonics, or a learned embedding, then a GWAS per retained component. This is the default and it has the failure mode of Ch. 530: variance-ranked components rank nuisance ahead of biology when nuisance contributes more variance than the structure does.

**Test every coordinate.** Vertex-wise or voxel-wise association, with a multiplicity correction appropriate to a smooth random field rather than to independent tests.

**Combine coordinates into one statistic per variant.** A multivariate omnibus test, which is where most of the recent gains have come from.

**Segment the shape into parts and test each part.** The global-to-local approach, which makes the phenotype hierarchical rather than flat.

## Vertex-wise and voxel-wise association

Testing at the native resolution of the image preserves localization: a significant result names a place on the structure. The costs are the multiplicity above, and the fact that neighbouring vertices are not independent, so the effective number of tests is far below the nominal one and a Bonferroni correction over vertices is badly conservative. Random-field theory and permutation give the correct threshold; permutation is the safer choice when the smoothness is non-stationary, which on anatomical surfaces it generally is.

Vertex-wise testing also localizes the confounds. A registration error concentrated in one sulcus produces a vertex-wise association at that sulcus, and the result looks anatomically specific precisely because the error was.

## Multivariate tests

The multivariate omnibus statistic is the method that changed the discovery rate. Rather than testing a variant against each coordinate and taking the minimum *p*-value, it combines the per-coordinate test statistics into a single statistic per variant, accounting for their correlation, so that a variant with coordinated sub-threshold effects across many coordinates reaches significance where no single coordinate would.

The scale of the gain is substantial. Applying the Multivariate Omnibus Statistical Test (MOSTest) vertex-wise to cortical surface area and cortical thickness in 35,657 UK Biobank participants identified 780 unique loci — 695 for surface area and 539 for thickness, with overlap — replicated in 8,060 children from the ABCD Study (Shadrin et al., *NeuroImage* 2021, doi 10.1016/j.neuroimage.2021.118603). The authors report this as a more than eight-fold increase in genetic discovery over univariate GWAS of region-of-interest data, and characterize the vertex-wise multivariate analysis as tripling the effective sample size relative to conventional univariate GWAS.

The same decomposition appears in subcortical shape. Using identical 128-dimensional region embeddings and the identical discovery cohort of 22,878 participants, a univariate minimum-*p* baseline yielded 60 aggregate loci while joint multivariate testing yielded 276 (Islam, Zhao et al., 2026). Because the phenotype and cohort were held fixed, that contrast isolates the contribution of the test from the contribution of the phenotype — the richer phenotype supplied 60 loci against prior scalar work, and multivariate testing supplied the rest.

```python
import numpy as np
from scipy import stats

def mostest_statistic(Z, C_inv):
    """Multivariate omnibus statistic for one variant.

    Z : (n_pheno,) per-phenotype association z-scores for this variant.
    C_inv : (n_pheno, n_pheno) inverse of the phenotype correlation matrix,
            estimated from permuted (null) genotypes so that it reflects
            phenotype correlation alone and not genetic signal.

    Returns the Mahalanobis statistic Z' C^-1 Z, which under the null is
    chi-square with n_pheno degrees of freedom only if C is exact; in
    practice the null is calibrated by permutation (see mostest_calibrate).
    """
    Z = np.asarray(Z, dtype=float)
    return float(Z @ C_inv @ Z)

def null_correlation(Z_perm, regularize=1e-3):
    """Phenotype correlation from permuted-genotype z-scores.

    Z_perm : (n_perm_variants, n_pheno). Using observed z-scores here would
    absorb genetic covariance into C and deflate the statistic exactly where
    the signal is, which is why the null run is not optional. Regularization
    is required because n_pheno routinely exceeds the number of permutations
    for high-resolution phenotypes, leaving C singular.
    """
    C = np.corrcoef(Z_perm, rowvar=False)
    p = C.shape[0]
    C = (1 - regularize) * C + regularize * np.eye(p)
    return np.linalg.inv(C)

def mostest_calibrate(stats_null, stats_obs):
    """Map observed statistics to p-values through the permuted null.

    The parametric chi-square tail is wrong for a regularized C and for
    phenotypes whose correlation is estimated from finite data, so the
    distribution of the statistic under permuted genotypes supplies the
    reference. Fitting a gamma to the null tail extrapolates past the
    smallest permutation p-value, which genome-wide thresholds require.
    """
    s = np.sort(np.asarray(stats_null, dtype=float))
    shape, loc, scale = stats.gamma.fit(s, floc=0.0)
    return stats.gamma.sf(np.asarray(stats_obs, dtype=float),
                          shape, loc=loc, scale=scale)
```

A multivariate statistic buys discovery and gives up two things. It is non-directional, so there is no signed effect estimate and no instrument for Mendelian randomization — the subcortical embedding study declined MR on exactly this ground, noting additionally that its embedding dimensions are unlabelled representation axes (Islam, Zhao et al., 2026). And it does not say which coordinate drove the signal, so localization requires a separate post-hoc step on the same data, with the selection bias that implies.

## Global-to-local segmentation of shape

The alternative to a flat vector is a hierarchy. The craniofacial GWAS of White et al. (*Nat. Genet.* 2021; preprint bioRxiv 10.1101/2020.05.12.090555) mapped 3D facial surface scans to a dense mesh of homologous vertices, then partitioned the face by hierarchical spectral clustering into 63 segments running from the whole face down to small local regions. Within each segment it ran generalized Procrustes analysis, PCA with parallel analysis to choose dimensionality, and canonical correlation analysis to derive a single trait per segment, then tested variants against those traits.

The design makes the multiplicity tractable and the result interpretable at once: a locus is reported with the segment it acts on, and a locus acting on the whole face is distinguishable from one acting on the nose alone. It is also a statement about biology — that facial variation is hierarchically modular — which is an assumption the segmentation imposes and the modularity literature of Ch. 534 tests independently.

## Multiple testing over correlated phenotypes

Three thresholds appear in this literature and they are not interchangeable. The genome-wide threshold *p* ≤ 5 × 10⁻⁸ corrects for variants within one phenotype. A study-wide threshold corrects additionally for the number of phenotypes: White et al. used *p* ≤ 6.25 × 10⁻¹⁰ alongside the genome-wide threshold, with 17,612 and 11,319 variants passing each. The UK Biobank brain resource applied a Bonferroni correction over IDPs on top of the standard GWAS threshold, giving −log₁₀(*P*) ≥ 11.1 against the usual 7.5, and described it as probably conservative (Smith et al., 2020, bioRxiv 10.1101/2020.07.27.223545).

Probably conservative is the right description, because thousands of anatomical phenotypes are not thousands of independent tests. A regional volume and the total volume containing it share most of their variance. Estimating the effective number of independent phenotypes from the eigenvalue spectrum of the phenotype correlation matrix is the usual fix, and it is sensitive to how the spectrum's tail is truncated. Reporting both a genome-wide and a study-wide count, as White et al. do, is more informative than choosing one.

## Replication

The field's replication practices are better than its effect sizes would suggest, because the replication question is posed per locus rather than per association. UK Biobank's brain resource split 39,691 participants into discovery (22,138) and replication (11,086) and defined a cluster as replicating if at least one of its phenotype-variant pairs reached nominal significance in the replication cohort, giving 692 replicating clusters of 1,282 (Smith et al., 2020). That is a lenient criterion — nominal significance, any pair in the cluster — and it should be read as such.

Stricter designs report lower numbers. The subcortical embedding study replicated 123 of 276 loci (44.6%) at Bonferroni-corrected significance and 207 (75.0%) at nominal significance in 12,359 independent participants, with allelic direction concordant at 241 of 276 loci (87.3%) in a genetically heterogeneous cohort outside the White British cluster (Islam, Zhao et al., 2026). The authors are careful that the heterogeneous cohort was defined by exclusion from one ancestry cluster rather than by ancestry, so directional concordance there does not establish transferability to any specific ancestry.

Learned phenotypes carry a replication axis that hand-defined ones do not: the training run. Retraining the subcortical encoder twice from independent initializations recovered 203 of 276 loci (73.6%) in both runs and 242 (87.7%) in at least one, with 84.7% recovery among loci with stronger discovery evidence. The unit of inference is therefore the locus, not the embedding axis, and a paper that interprets individual axes is interpreting something that does not survive retraining.

White et al. handled replication by a symmetric identification-and-verification design: identify in one dataset, verify in the other, repeat with the roles exchanged, and combine with Stouffer's method. Of 218 lead variants, 203 showed consistent effects across the two directions. That design costs power relative to a single meta-analysis and buys an internal consistency check that a single-pass discovery cannot provide.

## Mendelian randomization on anatomical traits

Mendelian randomization uses variants as instruments to test whether an exposure causally affects an outcome, and applying it with an anatomical phenotype on either side runs into four problems that the methodological review by Taschler, Smith and Nichols sets out (2022, bioRxiv 10.1101/2022.03.17.484732).

**Sample size.** MR needs instruments, instruments come from GWAS, and the imaging cohort is the small part of a biobank — the authors note an imaging cohort of roughly 45,000 against a full UK Biobank of about 500,000. Few and weak instruments bias the estimate toward the null through regression dilution, whichever side the IDP sits on.

**Height in the causal chain.** An anatomical phenotype is a high-level trait, far removed from the direct effects of a variant. Compared with a protein level, a variant is a weaker instrument for a brain measure and more exposed to pleiotropic bias, so the exclusion restriction is more likely to be violated.

**Collider bias from the standard confound adjustment.** This is the uncomfortable one. Head size and head motion are routinely regressed out of IDPs, both are heritable, and conditioning on a heritable covariate associated with the instruments can create a spurious variant-outcome association. Deconfounding that is correct for association testing can therefore add bias in MR rather than remove it, and the routinely deconfounded summary statistics that make imaging MR possible are the ones that carry the risk.

**Time.** Feedback loops and time-varying exposures are generally ignored in MR, and a developmental-then-degenerative anatomical trajectory is the case where ignoring them is least defensible.

The authors' own exploratory analysis across hundreds of IDPs is instructive about the yield: of their three worked examples, only the effect of systolic blood pressure on mean diffusivity in the external capsule survived sensitivity analysis as robust, with the bone-density example inconclusive in both directions and the cognition example showing highly variable estimates. Their recommendation is to use MR to identify the existence and direction of a causal pathway rather than to estimate its magnitude, and to treat it as one strand in a triangulation rather than as proof.

## Why the effects are small

Per-locus effects on anatomy are small for reasons that are structural rather than incidental, and each reason points somewhere different.

The trait is polygenic and the architecture is the usual one for a complex trait: many variants of small effect, with the estimated proportion of causal variants higher for shape-rich phenotypes than for scalar volumes in 12 of 16 subcortical regions (Islam, Zhao et al., 2026). Nothing about anatomy makes it less polygenic than height.

The phenotype is a projection. A variant acting on one aspect of form shows a small effect on any measure that mixes that aspect with others, and the multivariate gains above are largely the recovery of effects that were real and diluted rather than absent.

The measurement is noisy, and measurement error attenuates an effect estimate toward zero in direct proportion to unreliability (Ch. 529).

The adults being measured are decades past the development that produced the form. A regulatory variant acting in a narrow embryonic window is observed through sixty years of growth, ageing, environment and compensation, and canalization (Ch. 535) actively suppresses what it did.

The practical consequence for Ch. 539 is that a polygenic predictor of anatomical form will explain little. Whole-genome polygenic scores for the subcortical region embeddings predicted 1.2–5.6% of variance in an independent cohort, which the authors state supports polygenic predictability while remaining insufficient for individual-level prediction (Islam, Zhao et al., 2026). That is the current ceiling for predicting a shape from a genome in the best-powered cohort that exists.

## From locus to mechanism

A lead variant names a genomic interval, not a gene, and the gap between the two is where most over-claiming in this literature happens. The cardiac field-of-view study supplies the cautionary instance: a locus they had labelled by proximity to *GJA1* colocalized instead with a long non-coding RNA, with *GJA1* itself 660 kb away, and only two of their loci met the prespecified colocalization threshold against tissue cis-eQTLs — both in aortic rather than cardiac tissue (Pandey and Narasimhan, 2026, bioRxiv 10.64898/2026.09.01.26361959). Nearest-gene annotation is a hypothesis.

Three lines of evidence that do not rest on gene assignment are available and worth demanding. Excess association of the lead variants in independent summary statistics for related traits, tested against size-matched random variant sets, establishes that the loci carry relevant signal without naming which gene carries it. Spatial maps of the effect on the anatomy itself establish that the phenotype is locally structured rather than a global image shift. And selective genetic correlation with a prespecified trait panel establishes what the phenotype shares architecture with.

For developmental loci specifically, colocalization against bulk adult tissue eQTLs is underpowered more or less by construction, since a transcription factor acting in an embryonic window need not have a detectable adult cis-eQTL in the tissue the structure became. The resources that would close this are developmental-stage regulatory maps, and the model-organism route to the same question is Ch. 533.
