# Chapter 535 - Development and the Origins of Shape Variation

- [Three sources of variation](#three-sources-of-variation)
- [Canalization as a mean-reverting process](#canalization-as-a-mean-reverting-process)
- [Estimating canalization from longitudinal shape](#estimating-canalization-from-longitudinal-shape)
- [What human cranial development canalizes](#what-human-cranial-development-canalizes)
- [Fluctuating asymmetry](#fluctuating-asymmetry)
- [Quantifying developmental noise directly](#quantifying-developmental-noise-directly)
- [Morphogen dosage and nonlinear maps](#morphogen-dosage-and-nonlinear-maps)
- [Staging by shape](#staging-by-shape)
- [Growth fields from time series](#growth-fields-from-time-series)
- [The developmental G and P matrices](#the-developmental-g-and-p-matrices)

Where the preceding chapters measure the variation that exists, this one asks how development produced it. The question matters for design because a programme that actively corrects perturbations is a programme that will correct a designed change, and because the variance a design has to work against is not all of the same kind.

## Three sources of variation

Phenotypic variation is conventionally partitioned into genotypic variation, environmental variation and their interaction. Developmental noise is the third source: the difference in phenotypic outcome that remains when genotype and environment are both fixed, arising from stochasticity in the cellular and molecular processes of development (Kiskowski, Glimm et al., 2018, bioRxiv 10.1101/334961).

Its contribution is systematically underestimated, for a reason that is itself the subject of this chapter: organisms contain mechanisms that stabilize phenotypes and reduce variation, so what is measured in an adult is noise that survived correction rather than noise that occurred. Separating the three requires either fixing genotype and environment, which only a model system permits (Ch. 533), or a developmental model under which the noise component can be simulated.

Morphogenesis simulation (Ch. 288) supplies the forward models these questions need and is not restated here. What follows is the measurement side: how canalization, noise and growth are quantified from shape data.

## Canalization as a mean-reverting process

Waddington's epigenetic landscape, in which development descends a canalized valley toward a target trajectory, has a direct statistical counterpart in the Ornstein–Uhlenbeck process:

d*x*<sub>*t*</sub> = −θ(*x*<sub>*t*</sub> − μ) d*t* + σ d*W*<sub>*t*</sub>

The mean-reversion rate θ is the strength of canalization — the fraction of a deviation from the target that is corrected per unit time — and σ is the rate at which new perturbation arrives. Mitteroecker and Stansfield formalize targeted growth this way as an extended autoregressive model and show that θ and the amount of canalized variance can be estimated, or at least approximated, from longitudinal measurements even though the target trajectories are never observed (2020, bioRxiv 10.1101/2020.10.07.329433).

That last point is what makes the model useful. The target trajectory — Waddington's chreod — cannot be measured, and it is not even established whether it is encoded in the genetic-developmental system or emerges as an epiphenomenon of interacting tissues. The estimator works from the covariance between a trait's current value and its subsequent change: if large individuals grow less and small individuals grow more, that covariance is negative, and its magnitude measures correction.

Two confounds bias it, both upward.

**Variation in developmental timing.** Variation in the onset of a growth spurt makes trajectories diverge and then converge, which produces a rise and subsequent fall in cross-sectional variance that mimics targeted growth exactly. A very early or very late pubertal spurt resembles catch-up growth and is not. The remedy is to sample individuals at homologous developmental stages rather than at the same chronological ages — which is why staging by shape, below, is a prerequisite rather than a convenience.

**Measurement error.** Error in the measurement at time *t* appears with opposite sign in the subsequent change, producing a spurious negative covariance and therefore a spurious canalization signal. Where repeated measurements are available the error variance can be subtracted from the covariance to recover a more realistic estimate.

A third inference does not survive scrutiny at all. Several earlier studies of targeted growth compared coefficients of variation across age groups, and the authors show why that fails: for frontal sinus size the coefficient of variation fell from 4.0 at age 2 to 1.0 at age 6 while the canalization estimate was slightly *negative*, because the mean grew faster than the standard deviation. A falling coefficient of variation is not evidence of canalization.

## Estimating canalization from longitudinal shape

The multivariate extension replaces the scalar θ with a *p* × *p* matrix Θ. Its diagonal elements say how each variable's current value affects its own subsequent change, conditional on the others; the off-diagonals say how one variable's perturbation is compensated by a change in another — a quantity with no counterpart in Waddington's landscape, since the landscape is a picture of one trajectory rather than of coupled parts.

Estimating Θ directly requires inverting the covariance of the trait values, so it needs a sample size greatly exceeding the number of variables, which shape data never provide. The practical route is the singular value decomposition of the cross-covariance matrix Cov(*x*<sub>*t*</sub>, *x*<sub>*t*+1</sub> − *x*<sub>*t*</sub>), whose singular values are less affected by sample size and which is two-block partial least squares in the form already used in Ch. 534. Its first pair of singular vectors is the shape feature with the greatest canalized variance.

Interpreting the result turns on comparing the two singular vectors, because the singular values are always positive. Where the left and right vectors are near-opposite — *u*′*v* ≈ −1 — the feature is canalized, since a deviation in one direction is followed by change in the other. Where they are near-orthogonal, *u*′*v* ≈ 0, one feature is being compensated by a different one.

```python
import numpy as np

def canalization_strength(x_t, x_next, error_var=0.0):
    """Univariate canalization: the fraction of a deviation corrected per step.

    x_t, x_next : (n_individuals,) the same trait in the same individuals at
    consecutive stages. Returns theta from the autoregressive form, and the
    canalized variance.

    error_var is the variance of measurement error, estimated from repeated
    measurements. Subtracting it is not optional: error at time t enters the
    change with the opposite sign, so it manufactures the negative covariance
    that canalization is read from, and an uncorrected estimate of a noisy
    trait reports correction that did not happen.
    """
    x_t = np.asarray(x_t, dtype=float)
    d = np.asarray(x_next, dtype=float) - x_t
    cov = float(np.cov(x_t, d)[0, 1]) + error_var   # error contributes -error_var
    var = float(np.var(x_t, ddof=1)) - error_var
    theta = -cov / var if var > 0 else np.nan
    return {"theta": theta, "canalized_variance": -1.5 * cov,
             "cross_sectional_variance": float(np.var(x_t, ddof=1))}

def canalized_shape_features(X_t, X_next, n_components=4):
    """Shape features ordered by canalized variance, via the cross-covariance SVD.

    X_t, X_next : (n_individuals, n_coords) Procrustes shape coordinates at
    consecutive stages. Equivalent to two-block partial least squares between
    shape and its subsequent change, and preferred over estimating the full
    Theta matrix, which needs n >> n_coords.

    `alignment` is u'v for each pair: near -1 means the feature corrects its
    own deviations (canalization); near 0 means the deviation is compensated
    by a change in some other feature; positive means early differences are
    amplified rather than corrected.
    """
    A = np.asarray(X_t, dtype=float); B = np.asarray(X_next, dtype=float)
    A = A - A.mean(0)
    D = (B - np.asarray(X_t, dtype=float)); D = D - D.mean(0)
    n = len(A)
    C = (A.T @ D) / (n - 1)
    U, S, Vt = np.linalg.svd(C, full_matrices=False)
    k = min(n_components, len(S))
    align = [float(U[:, i] @ Vt[i]) for i in range(k)]
    return {"features": U[:, :k].T, "change_directions": Vt[:k],
            "singular_values": S[:k],
            "squared_covariance_fraction": (S[:k] ** 2) / float((S ** 2).sum()),
            "alignment": align,
            "scores_shape": A @ U[:, :k],
            "scores_change": D @ Vt[:k].T}

def timing_confound_warning(x_by_stage):
    """Flag the divergence-then-convergence signature of timing variation.

    x_by_stage : (n_individuals, n_stages). Variation in the onset of a growth
    spurt makes trajectories diverge and then reconverge, producing a rise and
    fall in cross-sectional variance that is indistinguishable from targeted
    growth in cross-sectional data. Where this fires, the canalization
    estimate above is not interpretable until individuals are aligned on
    homologous developmental stages rather than on age.
    """
    V = np.var(np.asarray(x_by_stage, dtype=float), axis=0, ddof=1)
    peak = int(np.argmax(V))
    interior_peak = 0 < peak < len(V) - 1
    return {"variance_by_stage": V, "peak_stage": peak,
            "timing_confound_plausible": bool(
                interior_peak and V[peak] > 1.2 * min(V[0], V[-1]))}
```

## What human cranial development canalizes

The application is to a longitudinal sample of 26 untreated individuals — 13 girls and 13 boys — from the Denver Growth Study, an X-ray study carried out in the United States between 1931 and 1966, giving 500 lateral radiographs from birth to early adulthood with 18 digitized landmarks, six of them semilandmarks slid along the frontal bone outline to minimize bending energy.

**Size is strongly canalized early.** Cranial centroid size showed strong canalization during the first five years, almost halving cross-sectional variance between ages 2 and 5, with the estimated strength of canalization around 0.5 at ages 2–3 and approaching zero by about 6 years. Variance then increased continually, with a small canalization peak during puberty attributable to variation in the timing of growth spurts; removing average sexual dimorphism barely changed the estimates.

**Some structures are not canalized at all.** Frontal sinus size showed no canalization and a slightly positive canalized variance, meaning early individual differences were amplified. Its coefficient of variation in the oldest age group was 0.51 against 0.03 for craniofacial size. The authors' explanation is mechanistic: the sinuses enlarge only by osteoclast activity and their exact size has little functional consequence, so there is nothing to correct toward.

**Shape decomposes into features with opposite dynamics.** Total craniofacial shape variance decreased slightly from 3 to 5 years and then rose by about 30% to age 17, but the total conceals the decomposition. The first partial-least-squares dimension between shape at age 2 and its change to age 3, accounting for 50.3% of the total squared covariance, captured cranial base flexion together with relative maxilla size — jointly the determinants of pharyngeal size — with a score correlation of 0.59 and a slope of 0.23, and its cross-sectional variance decreased throughout postnatal development. The second dimension, 14.9% of squared covariance, was relative facial height, correlation 0.70 and slope 0.35, canalized through the first seven years and amplified during puberty. The fourth dimension, the relative orientation of the face and posterior cranial base, showed no canalization at all and increased in variance until it became the most variable component of facial shape.

The pattern across those features supports a functional rather than a genetic account. The structures canalized hardest are the ones determining the dimensions of the upper airway, which matter for respiration; the feature left uncanalized is facial orientation, which does not. The proposed mechanism is the absence of a functional matrix: the braincase, orbits and jaws develop in tight interaction with the brain, eyes, tongue and teeth, which coordinates their growth automatically, whereas the pharynx has no encapsulated tissue to grow around and is therefore both unusually variable in infancy and in need of active correction later.

For design this is the most directly relevant result in the chapter, and it cuts in a specific direction. A perturbation to a canalized feature will be partly corrected by the organism, at a measured rate; a perturbation to an uncanalized feature will persist and may be amplified. Which features are which is empirical, varies along the structure, and changes with age.

The genetic reading of the same data is worth separating. Quantitative-genetic studies find that most of the variance reduction during postnatal growth is attributable to environmental and maternal effects, while additive genetic variance reduces less or increases — which implies that variation in the target trajectories themselves has a strong genetic component. The genotype sets where development is heading; the correction machinery removes deviations from it.

## Fluctuating asymmetry

A bilaterally symmetric organism provides an internal replicate: both sides share a genome and an environment, so left–right differences estimate developmental noise directly. Fluctuating asymmetry — small, random, zero-mean left–right differences — is the standard measure of developmental instability, and its appeal is that it requires no genetic design at all.

Three cautions govern its use and the literature on it is littered with results that ignored them.

**The decomposition.** A left–right difference distribution with a nonzero mean is directional asymmetry, a developmental programme rather than noise; a bimodal one is antisymmetry. Only the zero-mean unimodal residual is fluctuating asymmetry, and the three have to be separated before anything is interpreted.

**Measurement error.** Fluctuating asymmetry is a small difference between two similar numbers, so measurement error contributes to it at the same scale as the signal. Repeated measurement of both sides, and a variance component for error in the analysis, are prerequisites. A study without replicated landmarking cannot distinguish developmental instability from digitizing noise.

**Shape-specific subtleties.** For landmark configurations the symmetric and asymmetric components must be separated under the relevant symmetry group — matching symmetry for paired separate structures, object symmetry for a structure with an internal plane of symmetry — and Procrustes superimposition itself redistributes variance between them.

The relationship between fluctuating asymmetry and the canalization of the previous section is not identity. Canalization corrects deviations from a target; developmental stability resists their occurrence. The two could be dissociated and in general are measured separately: canalization from longitudinal correction, instability from within-individual asymmetry.

## Quantifying developmental noise directly

The alternative to using an internal replicate is to simulate the developmental process with its genetic and environmental parameters held fixed and measure how much the outcome varies. Kiskowski et al. do this for leopard gecko (*Eublepharis macularius*) head colour patterns, and the framework generalizes to any trait produced by a self-organizing mechanism.

The patterning model is local activation with long-range inhibition, the general class containing Turing reaction–diffusion systems, implemented in two forms — linear reaction dynamics and FitzHugh–Nagumo kinetics — so that the conclusions reflect the class rather than one member. Three constructs carry the argument. A *LALI-type* is a parameter set, standing for the combined effect of genotype and environment. The *phenotype cloud* of a LALI-type is the distribution of outcomes it produces across runs that differ only in stochastic initial conditions, which is developmental noise made explicit. And the *neutral region* of a phenotype is the set of LALI-types likely to produce it, which is the many-to-one direction of the same map.

The phenotype space was two-dimensional — fractional area and eccentricity of the spot pattern — and phenotype clouds were built from 1,000 simulations per LALI-type.

The headline result is a comparison rather than a number: across the range of parameters that reproduce the eight observed gecko patterns, the component of variation due to genotype and environment exceeds that due to developmental noise, while the effect of noise remains substantial. The test is geometric — the phenotype clouds of the eight LALI-types did not all overlap, so noise alone cannot account for the differences among the eight animals. Where clouds do overlap, two animals that look different may be developmental clones.

Three further consequences bear on design directly.

Morphometric distance misleads about relatedness. Small changes in parameter space can produce large changes in appearance and large changes in parameter space can produce none, so two phenotypes that look very different may be closely related in the underlying mechanism and vice versa. A design method that treats distance in shape space as proportional to the change required in the programme is making an assumption this result contradicts.

Neutral regions differ in size, so some phenotypes can be held while parameters drift, and phenotype clouds differ in size, so some regions of parameter space are intrinsically more variable than others. If variability itself is under selection, selection acts on regions of parameter space rather than on phenotypes.

And expanding the parameters just beyond the region that reproduces the observed animals generates what the authors call preternatural patterns — forms not seen on these geckos that the mechanism can produce. That is a forward model proposing reachable novel morphology, which is the structure Ch. 539 needs, at the one scale where it currently works.

## Morphogen dosage and nonlinear maps

The route from a morphogen gradient to a geometry is the step where a dose becomes a shape, and it is nonlinear in ways that matter for predicting the effect of a dosage change.

Gradients scale with tissue size, and the mechanism is feedback rather than a fixed length scale: position-dependent feedback drives both the scaling and the robustness of morphogen gradients (bioRxiv 10.64898/2026.02.12.705497), and gene regulatory networks downstream of a gradient mediate pattern scaling in growing tissues even where the gradient itself does not scale (bioRxiv 10.64898/2026.07.08.737218). A design that changes a gradient parameter is therefore intervening in a controlled system, not setting a dial.

Readouts are not step functions. Cell-fate boundaries form transition zones of mixed or graded fate whose width has determinants beyond the noise in the gradient (bioRxiv 10.64898/2026.02.06.704367), so the sharpness of a boundary is itself a property to be predicted rather than assumed.

Geometry feeds back on patterning. Robust organ shape during growth requires both local morphogen signalling and global curvature feedback (bioRxiv 10.64898/2026.04.02.716206) — the shape being built influences the signal that builds it, which is why an open-loop forward model from gradient to form will diverge.

And developmental tempo and patterning are separable. In ectotherms, temperature alters developmental speed and biochemical rates together, and the scaling of tempo reveals patterning that is reaction-dominated rather than diffusion-dominated (bioRxiv 10.64898/2026.10.06.757014), which is a constraint on which mechanistic models are admissible.

The practical consequence for a genotype-to-form inverse problem (Ch. 539) is that dosage-to-shape is non-monotone in places, feedback-regulated throughout, and coupled to the geometry it produces. Linearizing it around a wildtype is valid locally and the locality is not known in advance.

## Staging by shape

Comparing shape across individuals requires that they be at the same developmental point, and chronological age is a poor proxy. This is the timing confound of the canalization section, and it is also a measurement problem in its own right: an embryo at a nominal day is at a stage that varies with temperature, maternal condition and genotype, so a mutant that develops slowly will be misread as having a shape phenotype.

Three staging approaches are in use. Discrete morphological criteria — Carnegie stages in human embryos, Theiler in mouse, Hamburger–Hamilton in chick — are defined by the presence and form of landmark structures and are the standard. Size-based staging substitutes a continuous measure, and for zebrafish standard length tracks developmental progress more closely than age does (Ch. 533), which makes it the better matching variable and raises the problem that a mutation affecting growth rate will then be partly adjusted away. Shape-based staging places a specimen on a continuous developmental trajectory estimated from a reference series, which is the most precise and the most circular — a shape phenotype staged by shape has had part of itself removed.

There is no choice that is correct for all questions. Staging by age preserves effects on developmental rate and confounds them with effects on form; staging by shape or size isolates effects on form and absorbs effects on rate. The decision has to be reported, and where a mutant is suspected of altering developmental tempo, both analyses should be run.

## Growth fields from time series

A growth field is the spatially varying rate of local expansion and deformation that carries one stage into the next, and it is the quantity closest to what a developmental programme actually controls. Estimated from a registration between consecutive stages (Ch. 523), its Jacobian determinant gives local volumetric growth and its deviatoric part gives local anisotropy — whether a region grew isotropically or elongated along an axis.

Two properties make it the right object for this chapter. It is local, so it answers where growth differs between a mutant and a control rather than only whether the final forms differ. And it is additive along a trajectory in a way shapes are not: composing the fields between successive stages reconstructs the whole, which is what allows a mutant trajectory to be compared to a control one segment by segment rather than only at the endpoint.

The mechanical literature supplies a caution that the geometric treatment omits. Growth and remodelling are distinct: growth adds material and remodelling changes the reference configuration, and in slender structures their interaction determines whether a deformation is retained or erased — mechanical instabilities tend to erase shape in simple elastic buckling, while growth and remodelling together can confer shape memory (arXiv:2607.23907). A growth field inferred purely from image registration measures the composition of the two and cannot separate them, which matters for Ch. 538, where the distinction between a form that is grown and a form that is remodelled into is the difference between two design routes.

## The developmental G and P matrices

The quantitative-genetic summary of all of this is a pair of covariance matrices. **P** is the phenotypic covariance among traits, measurable from any population sample. **G** is the additive genetic covariance, measurable only from a design with known relatedness, and it is what determines the population's response to selection and therefore the directions in morphospace along which a lineage can move.

Three points connect them to this chapter's measurements.

**P is not G, and the difference is developmental.** The environmental and developmental-noise contributions that separate them are exactly the quantities canalization and fluctuating asymmetry measure. Where the two matrices are proportional — Cheverud's conjecture, which holds in some systems and not others — **P** substitutes for **G** and comparative work becomes feasible at scale; where they are not, a **P**-based inference about evolvability is unfounded.

**G is shaped by development, not merely filtered by it.** The integration measured in Ch. 534 is the covariance structure of **G** expressed as a geometry, and the lines of least resistance along which the avian beak evolves are its leading eigenvectors. Development determines which perturbations covary and therefore which directions in morphospace carry genetic variance.

**Both change with age.** Craniofacial **P** halves and then grows again across childhood, and the additive genetic component does not track the total. A **G** or **P** matrix is a statement about a population at a developmental stage, and the comparative literature that treats an adult matrix as the organism's matrix is making a simplification the longitudinal data do not support.

For the design programme, the matrices give the honest version of what cross-species variance offers (Ch. 534): a lineage moves most easily along the leading directions of its own **G**, a designed change is a move in an arbitrary direction, and the distance between those two facts is the part of the problem that regulatory handles (Ch. 510) are hypothesized to solve and that nothing yet demonstrates at the scale of a vertebrate skeleton.
