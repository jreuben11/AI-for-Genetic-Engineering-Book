# Chapter 530 - Imaging-Derived Phenotypes at Biobank Scale

- [The cohorts](#the-cohorts)
- [What a pipeline emits](#what-a-pipeline-emits)
- [Confounds](#confounds)
- [Quality control without manual review](#quality-control-without-manual-review)
- [Normative modelling](#normative-modelling)
- [Heritability of anatomical measures](#heritability-of-anatomical-measures)
- [Learned phenotypes inherit the field of view](#learned-phenotypes-inherit-the-field-of-view)
- [Effect sizes and what replicates](#effect-sizes-and-what-replicates)
- [The gap between an IDP and a shape](#the-gap-between-an-idp-and-a-shape)

An imaging-derived phenotype (IDP) is a scalar extracted automatically from a medical image: a volume, a thickness, a diffusion index, an intensity ratio. Biobank-scale anatomical genetics runs almost entirely on IDPs, because a scalar per participant is what a genome-wide association pipeline consumes. The scalar is also where most of the anatomy is lost, and the consequences of that loss run through the whole of Track I.

## The cohorts

UK Biobank is a prospective cohort of approximately half a million UK adults, recruited between 2006 and 2010 at ages 40 to 69. An imaging enhancement launched in 2014 set out to acquire multimodal brain MRI from 100,000 participants with repeat scans in 60,000, alongside cardiac, abdominal and musculoskeletal imaging (Miller et al., *Nat. Neurosci.* 2016; Littlejohns et al., *Nat. Commun.* 2020). Scale arrived in releases rather than at once, and the published association studies track those releases: Elliott et al. (*Nature* 2018) analysed 3,144 brain IDPs in a discovery sample of 8,428; the same group's expanded resource used the early-2020 release of 39,691 imaged participants, split into a discovery sample of 22,138 and a replication sample of 11,086, with the phenotype count increased to 3,935 (Smith et al., 2020, bioRxiv 10.1101/2020.07.27.223545, published in *Nat. Neurosci.* 2021).

Comparable cohorts exist at smaller scale or with different emphasis — ABCD for adolescent neurodevelopment, ENIGMA as a meta-analytic consortium rather than a single cohort, the German National Cohort and the China Kadoorie Biobank for imaging in other populations. Nothing at UK Biobank's combination of imaging depth, genotyping and follow-up has been replicated elsewhere, which is why most of the anatomical genetics literature is effectively a literature about one cohort of one ancestry stratum, with the generalization problem that implies (Ch. 505).

## What a pipeline emits

An IDP pipeline is a fixed sequence: quality control, registration to a template, tissue classification, structural segmentation or surface reconstruction, then feature extraction. The output is a table with one row per participant and one column per measure. The expanded UK Biobank brain release added subnuclei volumes in amygdala, brainstem, hippocampus and thalamus, Brodmann-area surface metrics, and FreeSurfer-derived white-grey intensity contrasts to the earlier volumetric, diffusion and functional measures (Smith et al., 2020).

Three properties of such a table matter downstream. It is wide and correlated — thousands of columns, many of them near-duplicates of each other, since a regional volume and the total volume it belongs to share most of their variance. It is produced by a pipeline that was versioned, so IDPs from two releases are not interchangeable. And each column is a decision about what to measure, made before anyone knew what the genetics would look like; a pipeline built to quantify left-ventricular ejection fraction discards, by construction, the morphological variation it was never built to capture.

## Confounds

Anatomical measures are confounded by almost everything recorded about a participant. The confounds divide into four families.

**Demographic.** Age and sex dominate nearly every anatomical measure, and their effects are nonlinear, so `age` and `age²` both enter the model as a matter of course.

**Size.** Head size for brain IDPs, body size for cardiac and abdominal ones. This is the hardest family, because organ size genuinely scales with body size (Ch. 517), so adjusting for size removes real biology along with the nuisance. Over-adjustment and under-adjustment are both defensible positions and they give different loci.

**Acquisition.** Scanner, assessment centre, head position in the coil, table position, acquisition date, and the slow drift of a scanner's calibration over years of operation. Assessment centre is the awkward one, because it is geographically structured and therefore correlated with population structure; a genetic association with scanner site is a real statistical finding about nothing.

**Processing.** Segmentation failures, motion artefact, registration quality. These are partly captured by pipeline QC measures, which are themselves released as IDPs and used as covariates.

UK Biobank's brain imaging confound set is the reference treatment (Alfaro-Almagro et al., *NeuroImage* 2021), and the expanded association resource attributes part of its improvement to that expanded confound set rather than to sample size alone (Smith et al., 2020). Residual confounding is nonetheless assumed rather than excluded: the covariates are the measured ones.

```python
import numpy as np

def crossfit_deconfound(Y, X, n_folds=5, rng=None):
    """Residualise phenotypes Y (n, p) on confounds X (n, k) by cross-fitting.

    Fitting the confound model on the same rows it is applied to leaks the
    model's own fit into the residual, which biases downstream heritability
    and association estimates. Cross-fitting fits the coefficients on k-1
    folds and applies them to the held-out fold, so no participant's
    phenotype is adjusted with a model that saw it.
    """
    rng = np.random.default_rng(0 if rng is None else rng)
    n = Y.shape[0]
    X = np.column_stack([np.ones(n), X])
    folds = np.array_split(rng.permutation(n), n_folds)
    R = np.empty_like(Y, dtype=float)
    for held in folds:
        train = np.setdiff1d(np.arange(n), held)
        beta, *_ = np.linalg.lstsq(X[train], Y[train], rcond=None)
        R[held] = Y[held] - X[held] @ beta
    return R

def confound_decodability(Z, target, n_features=1024, n_folds=5, rng=None):
    """Cross-validated R^2 for predicting `target` from representation Z,
    under a linear probe and a random-Fourier-feature probe.

    The two numbers are reported together because a linear probe can read
    clean while substantial nonlinear nuisance information survives; the
    linear probe alone is not evidence that a confound has been removed.
    """
    rng = np.random.default_rng(0 if rng is None else rng)
    n, d = Z.shape
    Zs = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
    W = rng.normal(0.0, 1.0 / np.sqrt(d), size=(d, n_features))
    b = rng.uniform(0, 2 * np.pi, size=n_features)
    Phi = np.sqrt(2.0 / n_features) * np.cos(Zs @ W + b)

    def ridge_r2(F, y, lam=1.0):
        folds = np.array_split(rng.permutation(n), n_folds)
        pred = np.empty(n)
        F = np.column_stack([np.ones(n), F])
        for held in folds:
            tr = np.setdiff1d(np.arange(n), held)
            A = F[tr].T @ F[tr] + lam * np.eye(F.shape[1])
            w = np.linalg.solve(A, F[tr].T @ y[tr])
            pred[held] = F[held] @ w
        ss_res = float(((y - pred) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        return 1.0 - ss_res / ss_tot

    y = np.asarray(target, dtype=float)
    return {"linear": ridge_r2(Zs, y), "nonlinear": ridge_r2(Phi, y)}
```

## Quality control without manual review

Visual inspection of 40,000 scans is not available, so quality control is itself automated and itself a phenotype. The practical scheme has three layers. Acquisition-level checks reject scans that failed outright. Pipeline-level checks detect registration and segmentation failures by their geometric signature — an implausible Jacobian determinant, a label volume far outside the cohort distribution, a surface that self-intersects (Ch. 529). Outlier detection on the IDP table itself flags participants whose measures are jointly improbable, using a robust Mahalanobis distance rather than per-column thresholds, because a plausible volume and a plausible thickness can be jointly impossible.

The loop closes by treating QC measures as covariates rather than as exclusion criteria wherever possible. Excluding on a QC measure that correlates with the phenotype of interest induces collider bias; including it as a covariate does not, and keeps the sample. The UK Biobank brain pipeline releases its QC measures as IDPs for exactly this use, and they appear among the 3,935 phenotypes scanned for association (Smith et al., 2020).

## Normative modelling

A normative model turns an absolute measure into a position within a reference distribution, conditional on age, sex and site — the anatomical analogue of a paediatric growth chart. Rather than asking whether a hippocampal volume is large, it asks what centile that volume occupies among people of the same age and sex scanned under comparable conditions.

The reference implementation at scale aggregated 123,984 MRI scans from 101,457 participants across more than 100 primary studies, spanning 115 days post-conception to 100 years, and fitted generalized additive models for location, scale and shape (GAMLSS) so that the mean, variance and skew of each measure all vary with age (Bethlehem, Seidlitz et al., *Nature* 2022). Three results bear on phenotype construction. Centile scores were stable within individuals across longitudinal assessments, with median interquartile range under 0.05 centile points. They were robust to technical differences between studies, with jack-knife and leave-one-study-out analysis indicating that around 100 scans suffice for a stable site estimate. And across two twin studies, centiling raised narrow-sense heritability by an average of 11.8 percentage points over the non-centiled phenotype.

That last figure is the reason normative modelling belongs in a genetics chapter rather than a clinical one. Centiling is a form of confound adjustment that removes age- and site-driven variance from the phenotype before it reaches the association model, and the heritability gain measures how much of the non-genetic variance it removed. The authors are explicit that the charts are not yet suitable for diagnosing individual patients, which is the correct reading of a reference distribution estimated from research cohorts.

## Heritability of anatomical measures

Anatomical IDPs are heritable, modestly and unevenly. Across the 3,935 UK Biobank brain phenotypes, restricting to those whose estimate exceeded its own standard error, LD-score-regression heritability ranged from 0.01 to 0.41, with the highest values in regional and tissue volumes, cortical grey-white intensity contrast, and the intra-cellular volume fraction diffusion measure (Smith et al., 2020). Task-fMRI activation was the one IDP category of seventeen with no replicating association at all.

Two readings follow. Volumes and other size-like measures are the most heritable brain IDPs, which is partly a statement about biology and partly a statement about measurement: a volume is the measure a segmentation pipeline estimates most reliably, and heritability is bounded above by reliability (Ch. 529). And an IDP with heritability near 0.4 still leaves most of its variance unexplained by common variants, so the genetic signal available for anatomical design (Ch. 539) is a minority share of a measure that is itself a projection of the anatomy.

## Learned phenotypes inherit the field of view

The obvious response to the poverty of hand-defined IDPs is to learn the phenotype. A self-supervised model trained to reconstruct masked image content yields a compact latent code without labels, and that code can be scanned for associations directly. The failure mode is specific and worth stating in full, because it is not detected by any standard GWAS diagnostic.

Pandey and Narasimhan trained a video masked-autoencoder on long-axis cardiac cine-MRI from 69,932 UK Biobank participants, reduced the 2,304-dimensional embedding to 20 principal axes, and ran a genome-wide association study of each (2026, bioRxiv 10.64898/2026.09.01.26361959). Eighteen of 20 axes were significantly heritable with well-behaved LD-score intercepts — one axis had an intercept of 0.995 — which is everything conventional quality control asks for. The biological audit said something else. The leading axis was genetically correlated with body-mass index at *r*<sub>g</sub> = −0.735 and its top locus was *FTO*, an adiposity locus; a second axis mapped to the *WNT16*/*LRP5* stature and bone locus; imaging centre was decodable from the embedding at *R*² = 0.55 while ejection fraction was decodable at only *R*² = 0.37. The heart occupies roughly 25–35% of the cine field of view, and the encoder had learned the rest of the thorax.

The remedy had to be applied before dimensionality reduction, not at the association stage. Cropping to the beating heart by thresholding the per-pixel temporal standard deviation discarded 65–75% of the thoracic field of view but left body-mass index linearly decodable at |*r*| ≈ 0.63 on the leading axis; residualising the cropped embedding on age, age², sex, body-mass index, height and imaging centre before PCA brought nonlinear decodability of body-mass index, height and site down to *R*² = 0.18, 0.09 and 0.005. Adjusting for the same covariates only in the association model collapsed the *FTO* association (log₁₀ *P* 16.3 to 3.2) but recovered 1 of 11 prespecified cardiac candidate loci against 11 of 11 for correction before compression. Nuisance variance that contributes strongly to the embedding influences the principal-component basis itself, so association-stage adjustment cleans axes that no longer contain the cardiac directions.

The correction has a measured cost: ejection-fraction decodability was retained at 88% but left-ventricular mass at 25%, with retention falling monotonically in each phenotype's correlation with body size. That is the size-adjustment dilemma of the confound section, quantified. What survived was defensible — against independent cardiac summary statistics the corrected loci showed 8.1-fold excess association for ejection fraction and 5.0-fold for atrial fibrillation, while heel bone-mineral density enrichment fell from 24.0-fold to 2.3-fold — and at sample size matched to a 36-trait expert-IDP GWAS, 19 of 33 loci had no genome-wide-significant expert association in the window.

A nuisance-decodability audit, under both a linear and a nonlinear probe, is therefore a required step for any learned anatomical phenotype, and genomic control is not a substitute for it.

## Effect sizes and what replicates

The association magnitudes at this scale are small enough to change how any single finding should be read. Correlating 17,580 IDPs across seven MRI modalities against 309 mental-health phenotypes in 8,415 UK Biobank participants, split into discovery and validation subsets of roughly 4,200 each, the median absolute correlation was |*r*| = 0.018, the top 1% exceeded 0.108, and the largest reached 0.430 (Li, Khalife and Oestreich, 2026, bioRxiv 10.64898/2026.09.09.750514). Of discovery associations reaching *p* < 0.05, 9.0% were also significant in validation; of the 101 surviving FDR correction, 6.9% were. Effect-size estimates agreed almost not at all between subsets (*r* = 0.056), and 46.9% of associations flipped sign, close to the 50% expected when true effects sit at zero and sampling noise sets the sign.

Replication fell as effect size rose, from 11% at |*r*| = 0.03 to 2% beyond |*r*| = 0.20 — the winner's curse, and the reason stricter correction replicated worse than lenient correction. These figures extend to an older adult population the brain-wide association pattern Marek et al. (*Nature* 2022) established in ABCD, where the median univariate effect was |*r*| = 0.01 and split-half replication reached 25% at *n* = 1,964; the later subsets are more than twice that size with lower replication still. The authors are explicit that univariate estimates are a lower bound, since multivariate brain-behaviour relationships are larger and more replicable, which is the argument of Ch. 531.

These are brain-behaviour correlations, not genetic associations, and the genetic effects on IDPs replicate considerably better — 692 of 1,282 association clusters replicated at nominal significance in the expanded UK Biobank resource (Smith et al., 2020). The transferable lesson is about the phenotype end: when an anatomical measure explains half a percent of the variance in anything, statistical significance at biobank scale carries almost no information about practical magnitude.

## The gap between an IDP and a shape

A regional volume compresses a three-dimensional structure into one number, and two anatomies with the same volume and different form are indistinguishable to it. Everything the volume discards — where the structure is locally thicker, how its surface curves, which subregion carries the variation — is exactly the content that a design problem over anatomy (Ch. 538, Ch. 539) needs.

The empirical case that the discarded content is genetically informative is now direct. Aggregating voxel-level contrastive embeddings within 16 subcortical regions and running multivariate association testing on the resulting 128-dimensional region embeddings in 22,878 UK Biobank participants identified 276 aggregate loci, of which 176 (63.8%) did not overlap loci from a large subcortical-volume meta-analysis or a subcortical shape GWAS, and 135 (48.9%) were region-specific (Islam, Zhao et al., 2026, bioRxiv 10.64898/2026.11.30.770290). The same embeddings predicted their own region's volume out of sample at *r*² = 0.69–0.79 and reached genetic correlations of |*r*<sub>g</sub>| = 0.71 with prior volume GWAS and 0.88 with shape GWAS, so the embedding contains the volume and more. Their own univariate baseline over the identical phenotypes and cohort gave 60 loci against 276 for multivariate testing, which separates the contribution of the richer phenotype from the contribution of the test.

The ordering this establishes — scalar, then shape descriptor, then dense representation — is a statement about information content, not about correctness. A dense representation is harder to interpret, more exposed to the confounding described above, and dependent on a training run: across two independently retrained encoders, 203 of 276 loci (73.6%) were recovered by both and 242 (87.7%) by at least one, so the stable unit of inference is the locus and not the axis. The shape-space machinery that makes a dense anatomical phenotype interpretable rather than merely high-dimensional is the subject of Ch. 515 and Ch. 520, and the measurement error that bounds all of it is Ch. 529.
