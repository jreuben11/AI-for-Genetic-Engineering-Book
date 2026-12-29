# Chapter 444 - Genotype-to-Phenotype at Organism Scale

- [Polygenic architecture](#polygenic-architecture)
- [Fine-mapping non-coding associations](#fine-mapping-non-coding-associations)
- [Mechanistic interpretation via regulatory models](#mechanistic-interpretation-via-regulatory-models)
- [Polygenic scores and their portability](#polygenic-scores-and-their-portability)
- [Cross-species comparative genomics](#cross-species-comparative-genomics)
- [Morphometrics as a phenotype representation](#morphometrics-as-a-phenotype-representation)
- [What is predictable and what is not](#what-is-predictable-and-what-is-not)

Above the cell, the prediction problem changes character. The input is a whole genome rather than one perturbation, the effects are small and numerous rather than large and localized, and the data come from population cohorts rather than from designed experiments. The methods are statistical genetics; the engineering relevance is that a design target at organism scale — a trait, a disease risk, a morphology — is specified in this coordinate system.

## Polygenic architecture

Most organism-level traits are polygenic: thousands of variants each contributing a small effect, concentrated in non-coding regions, with a long tail that does not resolve. Three quantitative facts set the problem.

**Effect sizes are small.** For height, the most-studied complex trait, the largest common-variant effects are a few millimetres; genome-wide significant loci number in the thousands and jointly explain a minority of the heritability estimated from relatives.

**Most signal is regulatory.** Genome-wide association study (GWAS) hits are enriched in enhancers and in cell-type-specific accessible chromatin, not in coding sequence. The mechanism of a typical association is a change in expression of some gene in some cell type, which is why regulatory sequence models (Track A) are the tool for mechanistic interpretation.

**Omnigenic structure.** The observation that associated variants are spread across nearly the whole genome, with enrichment near core genes but substantial signal far from them, motivates the omnigenic model: trait variation propagates through interconnected regulatory networks so that almost any expressed gene contributes a little. If this is right, the mechanistic interpretation of a single locus is of limited value for prediction, and the architecture itself is the obstacle rather than the measurement.

## Fine-mapping non-coding associations

An association signal covers a linkage-disequilibrium block containing many correlated variants; fine-mapping assigns posterior probabilities over which are causal.

```python
import numpy as np

def susie_like_pip(z: np.ndarray, R: np.ndarray, L: int = 10, n_iter: int = 100,
                   prior_var: float = 0.1):
    """Sum of single effects: iterative variable selection under LD.

    z: (p,) marginal GWAS z-scores for variants in a locus
    R: (p, p) LD correlation matrix from a matched reference panel
    Returns per-variant posterior inclusion probabilities (PIPs).

    The method's premise is that a locus holds a small number L of causal
    effects; each iteration fits one single-effect posterior against the
    residual of the others. The LD panel must match the GWAS ancestry, or
    the credible sets are wrong in a way no diagnostic reveals.
    """
    p = z.size
    mu = np.zeros((L, p))
    alpha = np.full((L, p), 1.0 / p)
    for _ in range(n_iter):
        for l in range(L):
            others = np.sum(alpha * mu, axis=0) - alpha[l] * mu[l]
            z_res = z - R @ others
            # Single-effect Bayes factors under a normal prior
            lbf = 0.5 * np.log(1.0 / (1.0 + prior_var)) + \
                  0.5 * z_res ** 2 * prior_var / (1.0 + prior_var)
            w = np.exp(lbf - lbf.max())
            alpha[l] = w / w.sum()
            mu[l] = z_res * prior_var / (1.0 + prior_var)
    return 1.0 - np.prod(1.0 - alpha, axis=0)

def credible_set(pip: np.ndarray, level: float = 0.95):
    order = np.argsort(-pip)
    c = np.cumsum(pip[order])
    k = int(np.searchsorted(c, level * pip.sum())) + 1
    return order[:k]
```

The reference-panel caveat is the practical trap. Fine-mapping requires an LD matrix matched to the GWAS cohort's ancestry; using a mismatched panel produces credible sets that are confidently wrong, and the diagnostics for this are weak. This is one concrete channel by which dataset representation affects result validity rather than merely result applicability (Ch. 505).

## Mechanistic interpretation via regulatory models

Given a fine-mapped non-coding variant, the mechanistic question is which gene, in which cell type, by how much. Three evidence sources combine.

**Expression QTL colocalization.** Test whether the GWAS signal and an eQTL signal at the same locus share a causal variant. Colocalization methods (coloc, and multi-trait extensions) compare the posterior of shared versus distinct causal variants. Tissue coverage is the limitation: GTEx covers many tissues in bulk, few cell types, and a variant acting in a rare cell type is invisible to it.

**Sequence-to-function models.** A regulatory model predicting accessibility or expression from sequence can score a variant *in silico* by predicting both alleles and taking the difference (Track A). The method's appeal is that it needs no QTL data for the relevant cell type; its limitation is calibration — models predict large effects for variants with no measured effect and vice versa, and their variant-effect performance is substantially worse than their reference-sequence performance. DART-Eval and related benchmarks (Ch. 472) measure exactly this gap.

**Experimental validation.** Massively parallel reporter assays test variant effects on regulatory activity in a defined context at scale, and CRISPRi of the element tests its effect on the endogenous gene (Ch. 427, Ch. 440). These are the measurements against which computational predictions are scored, and the agreement is moderate.

## Polygenic scores and their portability

A polygenic score sums allele dosages weighted by estimated effect sizes. Its predictive accuracy within the ancestry it was trained on is modest but real for several traits; its accuracy drops substantially when transferred to other ancestries, by amounts that are well documented and that track genetic distance from the training cohort. The causes are known and are mostly not biological: differences in LD structure mean the tag variants carrying signal in one population tag different causal variants in another; allele frequencies differ, so a variant informative in one population is monomorphic in another; and the training cohorts are overwhelmingly European-ancestry.

This is the most direct, measurable instance of dataset representation producing unequal model performance, and it is not fixed by method development — it is fixed by cohort composition (Ch. 505).

```python
def prs(dosages, weights, variant_ids, score_variants, score_weights):
    """Compute a polygenic score with explicit coverage reporting.

    A PRS applied to a cohort whose genotyping array or imputation panel
    lacks score variants silently drops them; reporting coverage is the
    minimum diagnostic, and coverage differs systematically by ancestry.
    """
    import numpy as np
    idx = {v: i for i, v in enumerate(variant_ids)}
    present = [(idx[v], w) for v, w in zip(score_variants, score_weights) if v in idx]
    cols = np.array([i for i, _ in present])
    w = np.array([x for _, x in present])
    coverage = len(present) / len(score_variants)
    return {"score": dosages[:, cols] @ w,
            "variant_coverage": coverage,
            "n_missing": len(score_variants) - len(present)}
```

## Cross-species comparative genomics

Comparing genomes across species supplies two things no single-species cohort can. Constraint: positions conserved across tens or hundreds of millions of years of evolution are under purifying selection, so a variant there is more likely to be functional — Zoonomia-scale alignments of hundreds of mammals give per-base constraint estimates that improve variant prioritization directly. And phenotypic contrast: species differing in a trait of interest, with their genomes, provide a natural experiment with effect sizes far larger than any within-species cohort.

The limitation of the second is confounding at scale. Species differ in everything simultaneously, and the number of independent evolutionary events is the effective sample size, not the number of species — phylogenetic non-independence means a trait that arose once in a clade of fifty species is one observation. Phylogenetically corrected methods (phylogenetic generalized least squares, and phylogenetic ANOVA) are mandatory, and even corrected, the resolution is coarse.

## Morphometrics as a phenotype representation

For morphological traits the phenotype is a shape, and representing it is the first modelling decision. Landmark-based geometric morphometrics — a set of homologous anatomical points, aligned by generalized Procrustes analysis (Ch. 515) to remove translation, rotation and scale, with the residual coordinates as shape variables — is the standard, and it has properties that make it a good target for genotype-to-phenotype work: the coordinate system is low-dimensional, interpretable, comparable across specimens, and principal components of it correspond to recognizable shape axes.

Three properties bound its use. Landmarks must be homologous, which constrains comparison across distant taxa (Ch. 534) — joint centres and shaft landmarks transfer across vertebrate classes while processes whose height differs do not, so a comparison across classes is restricted to the subset that transfers. Procrustes alignment removes size by construction, so size must be reintroduced as a separate variable (centroid size, Ch. 517) if it is of interest, and a result about size must never be reported as a result about shape. And landmark placement carries measurement error that is not uniform across landmarks, so an analysis's effective resolution is set by its least reliable landmark (Ch. 516); validating a landmarking method on held-out manually placed landmarks, rather than on surface-fit quality, is the test that matters, because surface fit does not predict landmark accuracy. Association testing against shape coordinates is covered in Ch. 531.

```python
import numpy as np

def procrustes_align(configs: np.ndarray, n_iter: int = 10):
    """Generalised Procrustes alignment of (n_specimens, n_landmarks, 3).

    Returns aligned configurations, the mean shape, and centroid sizes.
    Centroid size is removed from shape and returned separately: a claim
    about shape must be made on the aligned coordinates, not on raw ones.
    """
    X = configs - configs.mean(axis=1, keepdims=True)
    csize = np.linalg.norm(X.reshape(X.shape[0], -1), axis=1)
    X = X / csize[:, None, None]
    mean = X[0]
    for _ in range(n_iter):
        for i in range(X.shape[0]):
            U, _, Vt = np.linalg.svd(X[i].T @ mean)
            R = U @ Vt
            if np.linalg.det(R) < 0:                 # no reflections
                U[:, -1] *= -1; R = U @ Vt
            X[i] = X[i] @ R
        mean = X.mean(axis=0)
        mean /= np.linalg.norm(mean)
    return X, mean, csize

def shape_pcs(aligned: np.ndarray, k: int = 10):
    flat = aligned.reshape(aligned.shape[0], -1)
    flat = flat - flat.mean(axis=0)
    U, S, Vt = np.linalg.svd(flat, full_matrices=False)
    return U[:, :k] * S[:k], Vt[:k], (S ** 2 / (S ** 2).sum())[:k]
```

## What is predictable and what is not

Within-cohort trait prediction for well-powered traits: modest and real. Cross-ancestry transfer: degraded by known amounts. Mechanistic attribution of an individual locus: possible with converging evidence, unreliable from computation alone. Prediction of a trait for an individual genome from first principles: not available and not close.

For engineering, the binding implication is that a design specified at organism scale cannot be optimized against a predictive genotype-to-phenotype model, because the model's accuracy is far below the effect sizes a design would need. Designs at this scale proceed by targeting loci with large, known, mechanistically characterized effects — the small set where a single variant produces a large phenotypic change — rather than by optimizing a polygenic prediction. That is a severe restriction on the design space and it is the current state of the art.
