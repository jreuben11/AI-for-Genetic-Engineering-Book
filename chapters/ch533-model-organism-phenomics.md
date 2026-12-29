# Chapter 533 - Model-Organism Phenomics

- [Why the model organism](#why-the-model-organism)
- [The IMPC and its archive](#the-impc-and-its-archive)
- [Harmonizing a multi-centre image archive](#harmonizing-a-multi-centre-image-archive)
- [Atlas-based phenotyping](#atlas-based-phenotyping)
- [Deep phenotyping in a distributed organ](#deep-phenotyping-in-a-distributed-organ)
- [Power and the pattern test](#power-and-the-pattern-test)
- [Clutch and litter are the confound](#clutch-and-litter-are-the-confound)
- [Normal variation and genetic background](#normal-variation-and-genetic-background)
- [Access and licensing](#access-and-licensing)

The human studies of Ch. 530 to Ch. 532 observe natural variation in adults decades after development and cannot intervene. A model organism inverts all three constraints: the genotype is engineered rather than sampled, the embryo can be imaged at the stage where the structure forms, and the environment is controlled. What it gives up is the species.

## Why the model organism

Three things follow from controlled genetics that no human cohort supplies.

**Large effects at small sample size.** A homozygous knockout is a perturbation of a size that natural variation rarely produces, so a phenotype is detectable in a handful of animals rather than tens of thousands. The flip side is that a knockout phenotype is not evidence about the common variation that Ch. 531 maps, because the allelic series is different.

**Developmental timing.** Mouse embryos can be imaged at the stage when the structure is forming, which is where a regulatory variant acts and where the adult human phenotype offers no information at all.

**A causal test for a locus.** The locus-to-mechanism problem of Ch. 531 is answerable in a model organism by engineering the allele, which is why *BMP3* in dogs rests partly on a zebrafish knockdown (Ch. 532).

## The IMPC and its archive

The International Mouse Phenotyping Consortium generates single-gene knockout lines under standardized operating procedures defined in the International Mouse Phenotyping Resource of Standardised Screens, and phenotypes them through a fixed pipeline across a dozen centres. Its founding results established the scale: high-throughput discovery of developmental phenotypes across the first large tranche of lines (Dickinson et al., *Nature* 2016) and disease-model discovery from 3,328 gene knockouts (Meehan et al., *Nat. Genet.* 2017).

For anatomy the relevant products are imaging. Embryonic micro-computed tomography and optical projection tomography concentrate on embryonic days E9.5, E14.5–15.5 and E18.5, with less coverage of adults and of mid-gestation E10–E11, where events such as fusion of the craniofacial prominences occur (Devine, Vidal-García et al., 2021, bioRxiv 10.1101/2021.11.11.468142). Whole-body dorsoventral radiography sits in the Early Adult pipeline at phenotyping week 14, under parameter `IMPC_XRY_034_001`.

The imaging archive is large and, as released, not analysable. IMPC Data Release 24 holds 104,819 whole-body radiographs acquired between February 2012 and June 2025 across ten contributing centres and 6,306 single-gene knockout lines, 82.1% of them from mutant animals and 17.9% from controls, with the sexes evenly split (Steinkamp, Maier et al., 2026, bioRxiv 10.64898/2026.10.07.757287).

## Harmonizing a multi-centre image archive

The heterogeneity in that archive is the kind that a consortium's standardized phenotyping protocol does not reach, because it sits in the file rather than in the experiment. The FERDINAND framework documents it: original files arrive as DICOM (57.1%), PNG (31.5%), JPEG (7.7%) and BMP (3.8%); 27 distinct image geometries appear; eight distinct X-ray system manufacturer and model combinations are represented; 5.2% of originals are colour-coded rather than greyscale; and head orientation varies broadly across the archive.

The consequences for quantitative analysis are concrete. Pixel-spacing metadata, which absolute millimetre-scale morphometry requires, are recoverable reliably from DICOM headers and from a subset of PNG files but not from JPEG, which typically carries only display-oriented dots-per-inch; 88.5% of files are in an eligible format and complete row- and column-spacing metadata are available for 83.9% of the resource. Absolute spatial calibration is therefore centre- and format-dependent and has to be verified per analysed subset. Orientation normalization is not cosmetic: landmark-based analysis is geometry-sensitive and the pre-rotation angular distribution is broad.

FERDINAND's response is centre-aware preprocessing — a common baseline of Gaussian blur, edge enhancement and contrast-limited adaptive histogram equalization, with per-centre branches cropping text-labelled margins, inverting white-background images, removing metallic markers and normalizing brightness — followed by automated exposure screening, orientation standardization to a nose-right convention, and clustering-assisted visual curation in which image embeddings are Leiden-clustered so that off-target image subpopulations can be excluded cluster by cluster rather than image by image. The curation accounting is 982 images excluded (0.9%), 1,620 retained but overexposed and not rotated (1.5%), and 102,217 fully processed (97.5%).

What that harmonization buys is measured rather than asserted. Trained against a DeepLabCut pipeline on 360 expert-annotated radiographs with 17 landmarks under five-fold cross-validation, the gain in final detection metrics at full training size was modest, while the gain in data efficiency was substantial: processed images supported better performance at reduced training-set sizes, so fewer expert annotations were needed for a given landmark quality. The authors' own caution is the right one to carry: bone lengths from 2D radiographs are subject to projection-dependent shortening and should be read as imaging-based proxies rather than anatomical ground truth, interpretable in relative terms when images are produced, processed and analysed under the same conditions.

## Atlas-based phenotyping

The standardization problem at the level of measurement, rather than file format, is that phenotypic data are collected under laboratory-specific protocols and produce self-contained datasets that cannot be pooled. MusMorph addresses this by putting every specimen into a common coordinate system: an open atlas-based pipeline combining image registration, deep learning and morphometrics, applied to 10,056 micro-CT-scanned mice at E10.5, E11.5, E14.5, E15.5, E18.5 and adulthood, with 40% embryos and 60% adults.

The construction is worth stating because it is the template for anatomical standardization generally. A population-average atlas per stage is built from 25 wildtype scans by group-wise registration: all 25 × 24 pairwise multi-resolution affine registrations optimizing cross-correlation, averaged per specimen to produce an affine template, then four iterative rounds of non-linear deformation to an evolving template at increasing resolution. Landmarks are placed once on each atlas surface and propagated to every specimen through the inverted composite transformations, which is what makes the configuration homologous across 10,056 animals without 10,056 landmarking sessions. The released products are the atlases, a rigidly aligned preprocessed scan per specimen, dense anatomical landmarks, segmentations where available, deformation fields on request, and the scripts.

Landmark counts are specific: each embryo carries 22 sparse homologous landmarks within a larger dense configuration, with three additional sparse landmarks for E15.5 and E18.5, and adults carry 93 sparse cranial, 12 endocast and 19 mandibular landmarks, each as the leading rows of the array so a sparse analysis is a row subset. Homologous dense patches across embryo stages permit joint superimposition of multiple stages into one shape space, which is what an ontogenetic analysis needs.

The stated error sources are instructive. Staining artefacts are the drawback of contrast-enhanced CT, and the largest registration errors came from poor contrast and background noise, particularly at E15.5, where variable stain penetrance underrepresents anatomy and background noise can masquerade as anatomy and mislead the registration even under a mask. That is segmentation and registration error propagating into a shape measurement, which is the subject of Ch. 529 and the reason it is a prerequisite rather than a footnote.

## Deep phenotyping in a distributed organ

The zebrafish axial skeleton is the clearest demonstration that depth of phenotyping, rather than sample size, can be the binding constraint. FishCuT couples supervised region-growing segmentation with connectivity analysis to segment 24 vertebrae into 72 skeletal compartments — neural arch, centrum, and haemal arch with pleural ribs per vertebra — and computes tissue mineral density, volume, thickness, surface area, centrum length, and within-specimen variation in density and thickness for each, giving roughly 600 phenotypic measures per fish in under five minutes of analysis, about a hundred times faster than manual segmentation (Hur, Gistelinck et al., *eLife* 2017; preprint bioRxiv 10.1101/105569).

Two validation figures establish that the measures are usable. Against manual segmentation the Dice similarity coefficient was 0.932 ± 0.001, above the 0.7 conventionally taken to indicate excellent agreement. And the median absolute Pearson correlation among measures across 34 fish was 0.34, so the ~600 measures are not 600 copies of body size.

A third finding bears directly on throughput. Scanning at medium (21 µm) and high (10.5 µm) isotropic resolution gave highly correlated measurements and similar *p*-values for wildtype versus *bmp1a*⁻ᐟ⁻ comparisons, despite partial volume effects at the coarser resolution. Higher sensitivity in discriminating mutant populations therefore need not cost scan resolution, and whole-column imaging at medium resolution takes about as long as a few vertebrae at high resolution.

## Power and the pattern test

The statistical move that makes 600 measures tractable is to test the *pattern* across anatomical sites rather than each site separately. FishCuT computes each element-by-outcome combination as a function of vertebra number and applies the global test, a regression-based test designed for datasets where many features are measured on the same subjects, to ask whether the across-vertebra pattern differs between groups.

Monte Carlo simulation puts numbers on the gain. Constructing multivariate normal wildtype and simulated-mutant distributions from parameters estimated in 16 wildtype siblings, and assuming the characteristic effect size of *d* = 4 observed for total tissue mineral density in *bmp1a*⁻ᐟ⁻ mutants, power above 0.8 was reached at *n* = 3, 4 and 5 fish per group for α = 0.05, 0.01 and 0.001. Across effect sizes the global test's power exceeded both a *t*-test of one prespecified vertebra and a *t*-test of quantities averaged across vertebrae, with the relative advantage largest at small effect sizes, while simulated specificity tracked the nominal α. The authors identify two profile shapes where the advantage over averaging holds — an effect uniformly elevated across vertebrae, and one linearly graded across them — and note that two of their three characterized mutants showed at least one measure that was non-uniform across vertebrae.

The pattern test also preserves localization, which averaging destroys. In *bmp1a*⁻ᐟ⁻ mutants, centrum volume (*p* = 0.007), thickness in all three elements (centrum *p* = 0.0007, haemal *p* = 0.048, neural *p* = 0.005) and density in all three (*p* = 0.003, 0.006, 0.006) were elevated, but haemal-arch density was elevated differentially in precaudal vertebrae, with only vertebrae 2, 3, 4 and 7 significantly associated with genotype. By contrast *plod2*⁻ᐟ⁻ mutants showed high density in the centrum only. Both are over-mineralization phenotypes consistent with brittle bone disease; they are distinguishable only because the test did not average over sites.

```python
import numpy as np
from scipy import stats

def _pattern_statistic(Y, labels, shrink):
    """Shrunk Mahalanobis distance between group mean profiles."""
    A, B = Y[labels == 0], Y[labels == 1]
    R = np.vstack([A - A.mean(0), B - B.mean(0)])   # within-group residuals
    sd = R.std(0, ddof=1) + 1e-12
    Rs = R / sd
    k = Y.shape[1]
    C = (Rs.T @ Rs) / max(len(Rs) - 2, 1)
    C = (1 - shrink) * C + shrink * np.eye(k)       # k > n, so C is singular
    d = (B.mean(0) - A.mean(0)) / sd
    return float(d @ np.linalg.solve(C, d))

def pattern_test(y_a, y_b, n_perm=400, shrink=0.5, rng=None):
    """Permutation test for a difference in the across-site profile.

    y_a, y_b : (n_animals, n_sites), one measure profiled along an anatomical
    axis -- vertebrae, limb segments, cranial regions.

    The covariance is re-estimated inside every permutation. Estimating it
    once from the observed grouping and reusing it invalidates the test: the
    observed difference vector is orthogonal to residuals that had the true
    group means removed, so the inverse covariance inflates it relative to
    permuted differences, and the type I error rises far above nominal.
    """
    rng = np.random.default_rng(0 if rng is None else rng)
    A = np.asarray(y_a, dtype=float); B = np.asarray(y_b, dtype=float)
    Y = np.vstack([A, B])
    g = np.r_[np.zeros(len(A), int), np.ones(len(B), int)]
    obs = _pattern_statistic(Y, g, shrink)
    null = np.array([_pattern_statistic(Y, rng.permutation(g), shrink)
                     for _ in range(n_perm)])
    return {"statistic": obs,
            "p": float((1 + (null >= obs).sum()) / (1 + n_perm))}

def comparator_pvalues(y_a, y_b, prespecified_site=1):
    """The three procedures a profile test is measured against."""
    A = np.asarray(y_a, dtype=float); B = np.asarray(y_b, dtype=float)
    _, p_site = stats.ttest_ind(B, A, axis=0)
    _, p_one = stats.ttest_ind(B[:, prespecified_site], A[:, prespecified_site])
    _, p_avg = stats.ttest_ind(B.mean(1), A.mean(1))
    return {"bonferroni_min": float(np.minimum(p_site * A.shape[1], 1.0).min()),
            "one_site": float(p_one),
            "site_average": float(p_avg)}

def power_comparison(n_per_group, n_sites, effect, rho=0.6, n_sim=200,
                     alpha=0.05, rng=None):
    """Power of all four procedures over a correlated profile.

    `effect` is the per-site shift in standard-deviation units, scalar for a
    uniform profile or a vector for a graded or localized one; `rho` is the
    equicorrelation between sites, which is high in real anatomy. Which
    procedure wins depends on the profile, not on the sample size: averaging
    is strongest for a uniform shift and weakest for a localized one, a
    prespecified single site collapses unless the effect is at that site, and
    the profile test is the only one that holds up across all three shapes.
    """
    rng = np.random.default_rng(0 if rng is None else rng)
    C = rho * np.ones((n_sites, n_sites)) + (1 - rho) * np.eye(n_sites)
    L = np.linalg.cholesky(C)
    eff = np.broadcast_to(np.asarray(effect, dtype=float), (n_sites,))
    hits = {"pattern": 0, "bonferroni_min": 0, "one_site": 0, "site_average": 0}
    for _ in range(n_sim):
        a = rng.normal(size=(n_per_group, n_sites)) @ L.T
        b = rng.normal(size=(n_per_group, n_sites)) @ L.T + eff
        hits["pattern"] += pattern_test(a, b, rng=rng)["p"] < alpha
        for key, p in comparator_pvalues(a, b).items():
            hits[key] += p < alpha
    return {k: v / n_sim for k, v in hits.items()}
```

Run at four animals per group over 16 correlated sites (ρ = 0.6), that comparison reproduces the published ordering and qualifies it. Under the null all four procedures hold their nominal size. For a uniform shift of one standard deviation the average wins (power 0.345 against 0.255 for the profile test), because averaging is the matched filter for a uniform effect. For a profile graded from 0 to 2 standard deviations the ordering inverts (0.46 for the profile test, 0.40 for the Bonferroni-corrected minimum, 0.345 for the average, 0.035 for a prespecified single site), and for an effect confined to 4 of 16 sites it inverts further (0.57, 0.425, 0.105, 0.03). The profile test is the only procedure that is near-best under all three shapes, and the prespecified single site — the comparator in much of the skeletal literature — fails whenever the effect is not where the site is.

## Clutch and litter are the confound

Model organisms are grown in groups — clutches for zebrafish and frogs, litters for rodents — and the group is a confounder of the same severity as the scanner site of Ch. 530. Animals of different genotypes raised in the same clutch tend to look more like each other than like animals of the same genotype in another clutch.

The experimental design that controls it is also what limits it. A zebrafish case-control experiment divides one clutch into an injected group, an uninjected control group and a mock-injected control group, grows them on the same 96-well plate, and compares each injected animal to controls from its own clutch. Because a plate holds at most 96 embryos, genotypes are distributed across plates, so within-clutch comparison is sound and *between*-genotype comparison across clutches is confounded — which is exactly the comparison needed to ask whether two mutants produce the same morphological change, and therefore whether two genes act in the same pathway.

Valdarrago et al. formulate this as multi-source domain adaptation with partial label overlap and address it with a conditional latent diffusion model, conditioning the reverse denoising process on clutch, age and genotype jointly so that the effects of the three label sets are disentangled, then reconstructing every image in the style of a chosen reference clutch (2025, bioRxiv 10.1101/2025.06.04.657966). The relabelling scheme is the part that makes the evaluation honest: each clutch's mutants receive a clutch-unique label, and each clutch's controls are split into shared controls carrying the common label and held-out controls carrying a clutch-unique label, so the model learns clutch and age effects from the shared controls while the held-out controls become an unsupervised test of whether clutch was removed.

Applied to 3,146 zebrafish larvae across 30 genotypes including three control types, two ages (3 and 5 days post-fertilization) and 22 clutches, the adjustment changed what the data say. Binary classification of controls against mutants reached AUROC 0.96 on adjusted images against 0.64 on the originals, and the mutants resolved into two morphologically distinct groups that were not apparent before adjustment — with *GPR89* mutants, whose classification was strongest and whose feature attribution concentrated in the head region, matching prior experimental findings of effects on larval head and brain size, and *PDZK1* mutants scoring lowest and showing the greatest similarity to their controls, also consistent with prior results.

On the comparison against the Safe Self-Refinement transformer domain-adaptation baseline, the paper reports that the model outperformed it on both groupings, with clutch-grouping adjusted Rand index of 0.01 against 0.17 (lower is better, since removing clutch effect should stop genotypes grouping by clutch). For mutant grouping the text pairs "98.19% increase in ARI" with the values "(0.03 compared to 0.53)", which reverses the value ordering used in the clutch clause of the same sentence; as printed, which figure belongs to which method is ambiguous, and the inconsistency is the paper's own. The direction of the claim — that the model clusters held-out controls better — is stated unambiguously in the surrounding text and in the clustering figure.

## Normal variation and genetic background

A knockout screen characterizes the effect of removing a gene, not the effect of varying it, and the two are different questions. Lines with normal, non-pathological levels of variation — recombinant inbred strains and outbred strains with high heterozygosity — have been poorly characterized by comparison, which matters because that variation is what drives disease susceptibility and course in humans (Devine et al., 2021).

Three sources of normal variation are available and under-exploited. The Diversity Outbred population supports mapping at high resolution: facial shape and allometry QTL intervals in Diversity Outbred mice were found enriched for known skeletal and facial development genes (Katz et al., *PLoS ONE* 2020, doi 10.1371/journal.pone.0233377). Classical laboratory strains exhibit naturally occurring craniofacial differences among themselves. And artificial selection produces extremes within wildtype genotypes: the Longshanks lines selected for increased tibia length also altered skull shape, through parallel changes in developmental mechanisms (Unger, Devine et al., *eLife* 2021, doi 10.7554/eLife.67612), which is a direct demonstration of the integration that Ch. 534 quantifies comparatively.

Genetic background is not a nuisance in this system but a variable with its own effects. Mutations interact with background strain through epistasis to produce different phenotypes, so the same allele gives a different form on a different background. The practical consequence is that mutants must be compared against wildtype littermates from the same sample wherever possible, and MusMorph preserves this by giving wildtype specimens the same gene symbol as their heterozygote and homozygote littermates; where litter information is absent, as in the IMPC datasets, wildtype genotype is equated to background strain.

Matching controls has a second subtlety that the zebrafish literature states most clearly: developmental progress in zebrafish tracks standard length more closely than age, so interpreting a mutant phenotype depends on whether mutants are compared against age-matched wildtype siblings, which may differ in developmental progress, or against non-sibling wildtypes matched by standard length, which may mask a genuine effect of the mutation on developmental rate. There is no choice that is correct for both questions, and the choice has to be stated.

## Access and licensing

The data-access picture is better than in most of this book and still requires attention per resource.

MusMorph is released on FaceBase (doi 10.25550/3-HXMC) with code on GitHub, exported at any level of the project hierarchy through a BDBag built by DERIVA after creating a free account. Raw IMPC embryo images are freely accessible in NRRD format at `mousephenotype.org/data/embryo`; the raw Calgary images behind the non-IMPC stages are available on request in AIM or TIFF.

IMPC radiographs moved repository during the lifetime of the tooling built on them: archived in the IMPC Core Data Archive behind an OMERO-backed image API before October 2026, and in the EMBL-EBI BioImage Archive after. Any pipeline that hard-codes an access route to a consortium archive should be expected to need that route changed, which is an argument for the metadata-plus-local-archive design FERDINAND uses rather than live API access at analysis time. The FERDINAND preprint itself is posted under CC-BY-NC 4.0, with source code openly available on GitHub.

For FaceBase and the 3D facial cohorts discussed in Ch. 532, access terms vary by dataset within the consortium, and the human cohorts carry consent terms that the mouse data do not. The licence has to be read per deposit rather than per repository.
