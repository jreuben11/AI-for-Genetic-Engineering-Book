# Chapter 516 - Geometric Morphometrics in Practice

- [Landmarks and what makes them homologous](#landmarks-and-what-makes-them-homologous)
- [Semilandmarks and sliding](#semilandmarks-and-sliding)
  - [Whether to slide](#whether-to-slide)
  - [What density does not buy](#what-density-does-not-buy)
- [Missing landmarks](#missing-landmarks)
- [Measurement error](#measurement-error)
- [Procrustes ANOVA](#procrustes-anova)
- [Automated landmarking](#automated-landmarking)
- [Shape coordinates as machine-learning input](#shape-coordinates-as-machine-learning-input)
- [A minimal protocol](#a-minimal-protocol)

The geometry of Ch. 515 assumes the points are already placed and already correspond. In a real study that assumption is where most of the work goes and where most of the error enters. Four decisions determine whether the coordinates mean anything: which landmarks, how to cover the surface between them, what to do about the ones that are absent, and how much of the apparent variation is the operator.

## Landmarks and what makes them homologous

Bookstein's typology (*Morphometric Tools for Landmark Data*, 1991) grades landmarks by the evidence that a point on one specimen is the same point on another.

| Type | Definition | Example | Localization |
|---|---|---|---|
| I | Junction of tissues or structures | Intersection of three cranial sutures | Constrained in all directions by local anatomy |
| II | Extremum of curvature with a local biomechanical or developmental reading | Tip of a tooth cusp or process | Good along the normal, weaker along the ridge |
| III | Extremum defined relative to something distant | Point furthest from the occiput | Constrained in one direction only |

The grade predicts error structure. Type III points carry real information about one coordinate and arbitrary values in the others, yet a Procrustes analysis weights all coordinates equally. The type also predicts how far a scheme travels. Type I points survive wherever the tissues do, while extremal points on processes disappear when the process is reduced, which is the reason cross-class comparisons are limited to a small shared set (Ch. 444, Ch. 534).

A scheme has three requirements: every landmark present and identifiable on every specimen, coverage of the regions the hypothesis concerns, and enough points that the shape space is stable. The third can be checked. Watanabe's LaSEC procedure (*PLoS ONE* 2018) subsamples landmarks at random and measures the Procrustes fit between the ordination from the subsample and that from the full set. A subsample fit of 0.95 took 15 of 19 landmarks for wasp wings, about half of 78 for crocodylian skulls, and 14% to 25% of the points for two datasets dense with semilandmarks. A curve that has not levelled off at the full set shows undersampling. A curve that has levelled off shows only that further random subsets of the *same* set are redundant, and cannot detect a region no landmark covers.

## Semilandmarks and sliding

Smooth regions such as cranial vaults, articular surfaces and shafts have no discrete points. **Semilandmarks** sample a curve or surface between true landmarks. Their position along the surface is a convention of the sampling, and only their position normal to it is an observation. If the arbitrary tangential component is left in, it enters the covariance as biological variation.

**Sliding** estimates the tangential component instead of measuring it (Bookstein, *Med. Image Anal.* 1997; Gunz and Mitteroecker, *Hystrix* 2013). Each semilandmark moves along its tangent directions until the configuration minimizes one of two criteria against a reference: the bending energy of the thin-plate spline from the reference, or the Procrustes distance to it.

The bending energy is a quadratic form in the coordinates. For a reference $R\in\mathbb{R}^{k\times m}$ let $K_{ij}=U(\lVert R_i-R_j\rVert)$, where $U(r)=r^2\log r^2$ in the plane and $U(r)=-r$ in space, and let $P=[\mathbf 1\; R]$. Then

$$L=\begin{pmatrix}K&P\\P^\top&0\end{pmatrix},\qquad B = \big(L^{-1}\big)_{1:k,\,1:k},\qquad E(Y)=\mathrm{tr}(Y^\top B\,Y)$$

$B$ annihilates affine maps, so uniform stretching costs nothing and only local bending is penalized. With $y=\mathrm{vec}(Y)$, a matrix $U$ whose columns are the allowed tangent directions, and $B_m=I_m\otimes B$, the minimizer over $y+Ut$ is linear:

$$t^\star = -(U^\top B_m U)^{-1}\,U^\top B_m\, y$$

Replacing $B_m$ by the identity and $y$ by $y-r$ gives Procrustes-distance sliding, in which each point moves independently to the foot of the perpendicular from its reference position. The coupling through $B$ is the entire difference: under bending energy, neighbouring points slide together and keep their order, while under Procrustes distance they may cross.

The same formula estimates missing landmarks. A missing point has no observed coordinate, so it may move in all $m$ directions: give it $m$ columns in $U$ and the solution is the thin-plate spline interpolation from the landmarks present.

```python
import numpy as np

def bending_matrix(R):
    """k x k bending-energy matrix of the thin-plate spline at reference R."""
    k, m = R.shape
    D = np.linalg.norm(R[:, None] - R[None], axis=-1)
    K = D ** 2 * np.log(np.where(D > 0, D, 1.0) ** 2) if m == 2 else -D
    P = np.hstack([np.ones((k, 1)), R])
    L = np.block([[K, P], [P.T, np.zeros((m + 1, m + 1))]])
    return np.linalg.inv(L)[:k, :k]

def slide(Y, R, tangents, missing=(), criterion="bending"):
    """Slide semilandmarks of Y against reference R.
    tangents: {index: (m, q) array of unit tangent directions}, q = 1 for a
    curve and 2 for a surface. missing: indices free to move in every direction.
    Coordinates of missing points in Y are ignored."""
    k, m = Y.shape
    Y = Y.copy(); Y[list(missing)] = R[list(missing)]
    dirs = {**tangents, **{i: np.eye(m) for i in missing}}
    cols = []
    for i, T in dirs.items():
        for d in np.atleast_2d(T.T):
            c = np.zeros((k, m)); c[i] = d
            cols.append(c.ravel(order="F"))               # vec by columns
    U = np.stack(cols, 1)
    if criterion == "bending":
        W = np.kron(np.eye(m), bending_matrix(R)); y = Y.ravel(order="F")
    else:
        W = np.eye(k * m); y = (Y - R).ravel(order="F")
    t = -np.linalg.solve(U.T @ W @ U, U.T @ W @ y)
    return (Y.ravel(order="F") + U @ t).reshape(k, m, order="F")

# A curve sampled at positions s; the specimen's sampling is off along the curve.
s = np.linspace(0, 1, 15)
R = np.stack([s, 0.3 * np.sin(np.pi * s)], 1)
rng = np.random.default_rng(1)
s_bad = s.copy(); s_bad[1:-1] += rng.uniform(-0.025, 0.025, 13)
curve = lambda s: np.stack([s, 0.45 * np.sin(np.pi * s)], 1)   # a taller specimen
true, Y = curve(s), curve(s_bad)
tan = np.stack([np.ones(15), 0.45 * np.pi * np.cos(np.pi * s_bad)], 1)
tan /= np.linalg.norm(tan, axis=1, keepdims=True)
T = {i: tan[i][:, None] for i in range(1, 14)}
err = lambda A: np.linalg.norm(A - true, axis=1)[1:-1].mean()
print("distance to homologue: placed %.4f, slid by bending %.4f, by Procrustes %.4f"
      % (err(Y), err(slide(Y, R, T)), err(slide(Y, R, T, criterion="procrustes"))))

Ym = true.copy(); Ym[7] = np.nan
print("missing apex: estimated", slide(Ym, R, {}, missing=[7])[7].round(3), "true", true[7])
```

In practice each iteration re-estimates tangents, slides, projects the points back to the surface, and recomputes the consensus as the next reference.

### Whether to slide

Bending-energy sliding is a default in most pipelines, and until recently the choice could not be tested, since real specimens offer no ground truth for correspondence. Maga (bioRxiv 2026.08.28.747867) built 500 synthetic mouse skulls whose vertices correspond by construction and measured the distance from each semilandmark to its true homologue. The results are conditional on the quality of the starting correspondence.

- For points transferred by landmark-free registration, bending-energy sliding was neutral to slightly adverse at 250 points and reduced error at 1,000, improving 82% of specimens.
- With a well-spread set of anatomical anchors the benefit vanished at 20 to 27 landmarks and became a small, consistent harm at 34.
- Coverage counted, not number: 27 anchors clustered in one region left correspondence poor, and sliding helped again.
- Procrustes-distance sliding moved points about 0.2 mm further from their homologues in every specimen at every density, because it draws each specimen toward the mean and so removes the differences under study.

The study covers a single population of one species, and its author cautions that the balance may differ across wide phylogenetic ranges. On 496 real skulls it also separates two questions that are usually merged. Dense points reduced surface reconstruction error in at least 95% of specimens, whichever transfer method placed them. The gain had saturated by 250 points where correspondence was weak and continued to 1,000 where anchors made it strong. Density is worth what the correspondence behind it is worth.

### What density does not buy

More points describe a surface better without adding biological information in proportion. Cardini (*Zoomorphology* 2020) makes the argument in its strongest form: a claim that high-density configurations are superior because they capture more shape is circular when capture is judged against the high-density configuration itself. Neighbouring semilandmarks are strongly correlated, partly by anatomy and partly because sliding makes them so, and the second source inflates apparent integration between regions. The number of points should be set by the surface complexity relevant to the hypothesis. Statistical trouble from having more variables than specimens is treated in Ch. 520.

## Missing landmarks

Broken fossils and damaged preparations leave three options: drop the specimen, drop the landmark, or estimate the point. Arbour and Brown (*Methods Ecol. Evol.* 2014) removed landmarks from five complete datasets of fishes, primates and theropods, and found that estimation generally preserved the original shape patterns better than excluding incomplete specimens, even at small sample sizes. The most fragmentary specimens had the largest influence, and no estimator won throughout.

Estimators differ in what they borrow:

- **Reflection**, for bilateral structures with one side present. It uses the specimen itself and assumes only symmetry.
- **Thin-plate spline**, as above. It uses one reference and assumes the smoothest deformation.
- **Regression** of the missing coordinates on the observed ones across complete specimens. It uses population covariance and needs more specimens than the regression has predictors.

Each fills the gap with an expectation, so imputed points are less variable than real ones and closer to whatever supplied the expectation. A taxon represented by several damaged specimens, all completed from one reference species, will appear more similar to that species than it is. Imputation should be done within the smallest defensible group, and analyses repeated with the imputed specimens removed.

## Measurement error

Digitizing error is the variance component a study controls and often omits. Its size is not negligible. In a design where three trained operators each placed 15 facial landmarks on the same 20 MRI scans, inter-operator differences explained 15% of total shape variance. In the larger study of 906 people divided between those operators, operator explained 7% of shape variance at the bone landmarks and sex 1%; at the soft-tissue nose landmarks the order reversed, 2% against 5% (Daboul et al., *PLoS ONE* 2018).

Random and systematic components need separate treatment, since repeatability indices based on ANOVA mean squares combine them (Collyer and Adams, *Evol. Biol.* 2024). Random error lowers power (Ch. 514). Systematic error, a consistent displacement by one operator, one session or one scanner, creates group differences wherever group and operator are associated.

The design that protects against both is inexpensive:

1. Digitize all specimens in random order, blind to group.
2. Repeat a random subset in a separate session, and have every operator digitize a common subset.
3. Never divide groups between operators or sessions.
4. Report variance components for specimen, operator and replicate, and the reliability.

## Procrustes ANOVA

Partitioning shape variance uses the sum of squared Procrustes distances as its sum of squares. For the replicate design with $n$ specimens each digitized $r$ times and aligned together,

$$SS_{\text{total}} = \sum_{i,j}\lVert v_{ij}-\bar v\rVert^2 = \underbrace{r\sum_i \lVert \bar v_{i}-\bar v\rVert^2}_{\text{specimen}} + \underbrace{\sum_{i,j}\lVert v_{ij}-\bar v_i\rVert^2}_{\text{error}}$$

and the between-specimen variance component is $(MS_{\text{specimen}}-MS_{\text{error}})/r$. For bilateral structures the design of Klingenberg and McIntyre (*Evolution* 1998) crosses individual with side. The individual effect is symmetric variation, the side effect is directional asymmetry, the interaction is fluctuating asymmetry, used as a measure of developmental instability (Ch. 535), and replicates supply the error against which the interaction is tested. Fluctuating asymmetry is small, so without replicates it cannot be told from digitizing error.

The classical test multiplies the usual degrees of freedom by the shape dimension and refers the ratio to an $F$ distribution. That is valid only if variation is isotropic, the same at every landmark, in every direction and without correlation. Biological variation never is, and the multiplied degrees of freedom make the test anti-conservative. The $F$ ratio remains a good statistic; its null distribution should come from permutation (Ch. 520).

```python
def variance_components(V, specimen):
    """One-way Procrustes ANOVA on tangent coordinates V (N, p) for a balanced
    replicate design. Returns the reliability of one and of r digitizations."""
    ids = np.unique(specimen); n, N = len(ids), len(V); r = N // n
    means = np.stack([V[specimen == i].mean(0) for i in ids])
    ss_spec = r * ((means - V.mean(0)) ** 2).sum()
    ss_err = sum(((V[specimen == i] - m) ** 2).sum() for i, m in zip(ids, means))
    ms_spec, ms_err = ss_spec / (n - 1), ss_err / (N - n)
    s2 = max((ms_spec - ms_err) / r, 0.0)
    return {"R2_specimen": ss_spec / (ss_spec + ss_err),
            "reliability_1": s2 / (s2 + ms_err),
            "reliability_r": s2 / (s2 + ms_err / r)}

n, r, p = 40, 2, 53
G = rng.normal(size=(n, p)) @ np.diag(1 / np.sqrt(np.arange(1, p + 1)))
V = np.repeat(G, r, 0) + 0.15 * rng.normal(size=(n * r, p))
print({k: round(float(v), 3) for k, v in
       variance_components(V, np.repeat(np.arange(n), r)).items()})
```

Reliability is quoted here for the whole configuration. It should also be computed per landmark, on inter-landmark distances or before superimposition in a fixed scanner frame, because alignment spreads one bad landmark over the others (Ch. 515).

## Automated landmarking

Manual digitization limits sample size, and three families of automation have replaced much of it.

**Atlas registration** places landmarks on a template once and carries them to each specimen by volumetric registration (Ch. 522, Ch. 523). It inherits the regularizer's smoothness, so specimens are pulled toward the template.

**Point-cloud transfer** reduces surfaces to points and aligns them by a rigid step followed by coherent point drift (Ch. 526), as in ALPACA. A single template biases the result toward itself. Taking the median over several templates reduced error in both datasets on which it was tested: with seven templates on inbred mouse skulls, mean error fell from 0.294 to 0.200 mm, against an intra-observer error of 0.163 mm (Zhang et al., *PLoS ONE* 2022).

**Learned detection** regresses heatmaps or corrects the output of a registration. On 4,805 mouse skull scans, a network trained on manual landmarks reduced the error of registration-based landmarks by about 39%, from 0.23 mm, and left the mean shape statistically indistinguishable from the manual mean (Devine et al., *Evol. Biol.* 2020). The variance did not recover: optimized configurations remained 29% to 37% less variable than manual ones, depending on the registration used. The abstract describes both the mean and the variance-covariance structure as indistinguishable from manual estimates; the reported variances support this only for the mean.

That last figure is the general lesson. Automated landmarks have lower variance than manual ones for two reasons, the absence of operator noise and shrinkage toward the template, and the first is a gain while the second removes signal. Mean landmark error does not distinguish them. The check that does is a biological one: whether a known effect, such as a genotype, sex or allometric contrast, is recovered at the same magnitude and direction from both sets.

## Shape coordinates as machine-learning input

GPA is fitted to the sample, so aligning training and test specimens together lets each influence the other's coordinates. Courtenay (arXiv:2601.18448) isolates this in simulation by comparing joint alignment with alignment of test specimens to the training consensus. The mean change in regression error from the leak was $-0.0117$, with a bootstrap interval of $[-0.053, 0.057]$ that spans zero: a small effect in a consistent direction, largest when landmarks are many and specimens few. The remedy costs nothing: compute the consensus, the principal components and any sliding on the training set alone, then align each test specimen to the frozen reference. The same applies to every fitted step (Ch. 14).

The study's more useful result is a boundary where linear prediction becomes unstable, at about $p\approx n/3+3$ landmarks for $n$ planar specimens, with a fitted slope of 0.22 in three dimensions. The paper attributes the slopes to the geometry of shape space. They also follow from ordinary least squares alone. With 70% of specimens used for training, as in the study, the fit becomes exactly determined when the shape dimension equals the training sample size: $2p-4=0.7n$ gives $p=0.35n+2$, and $3p-7=0.7n$ gives $p=0.23n+2.3$. That is the interpolation threshold of any unregularized regression, and ridge penalties or fewer principal components move it.

## A minimal protocol

1. State the hypothesis and derive the scheme from it. List each landmark with its type and a definition another operator could apply.
2. Pilot on ten specimens with two replicates. Remove landmarks whose error rivals their variance.
3. Place anatomical anchors with wide coverage before adding semilandmarks. Slide by bending energy where anchors are sparse, and do not slide toward the mean.
4. Digitize in random order, blind, with a replicated subset.
5. Align, sort specimens by distance to the mean, and inspect the extremes for swapped or misplaced points.
6. Report reliability beside every effect size.
7. Archive raw coordinates and meshes, not only aligned coordinates, which are tied to one sample and cannot be reanalysed.
