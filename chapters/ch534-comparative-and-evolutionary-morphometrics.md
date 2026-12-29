# Chapter 534 - Comparative and Evolutionary Morphometrics

- [Morphospace and disparity](#morphospace-and-disparity)
- [Species are not independent samples](#species-are-not-independent-samples)
- [Brownian motion on a space that is not shape space](#brownian-motion-on-a-space-that-is-not-shape-space)
- [A shape-aware diffusion](#a-shape-aware-diffusion)
- [High dimension and the covariance problem](#high-dimension-and-the-covariance-problem)
- [Homology across distant taxa](#homology-across-distant-taxa)
- [What landmark-free methods give up](#what-landmark-free-methods-give-up)
- [Integration and modularity](#integration-and-modularity)
- [Fossils and incomplete specimens](#fossils-and-incomplete-specimens)
- [Cross-species variance as a design resource](#cross-species-variance-as-a-design-resource)

Comparative morphometrics asks what the distribution of forms across species implies about the processes that produced them, and supplies the only dataset in which anatomical variation spans more than one body plan. For a design programme (Ch. 510) it is also the only empirical answer to which forms are reachable, since every form a lineage occupies was reached by a developmental programme that worked.

## Morphospace and disparity

A morphospace is a shape space (Ch. 515) with species placed in it, and disparity is how much of it a group occupies. The measurement choices matter more than the term suggests. Disparity can be the variance of a group's scores, the volume of a convex hull around them, or the determinant of their covariance matrix; the hull is sensitive to single outliers and the covariance determinant is not, which is why the canine appendicular study of Ch. 532 used the square root of the covariance determinant as a linear measure of relative morphospace volume (Roberts, Binfield et al., 2026, bioRxiv 10.64898/2026.03.22.713490).

Disparity measures also depend on how many specimens each group has, so a group sampled once has zero disparity by construction and a group sampled a hundred times has more than a group sampled ten times from the same distribution. Rarefaction or an explicit sample-size correction is required before two groups' disparities are compared, and reporting a disparity without one is the commonest avoidable error in this literature.

## Species are not independent samples

Species share ancestry, so their trait values are correlated by descent and the effective sample size for any comparative test is smaller than the number of species. Phylogenetic comparative methods correct for this by modelling trait evolution along the tree, and the model families carry over from univariate work: Brownian motion as the null, Ornstein–Uhlenbeck for evolution toward an optimum, and the Early Burst model for decelerating divergence (Stroustrup, Pedersen et al., 2025, bioRxiv 10.1101/2025.04.03.646616).

The assumptions they rest on are checkable and sometimes false. All of them assume a bifurcating tree, so reticulate histories involving hybridization violate them, and the consequences for inference under reticulate scenarios have been evaluated directly (2026, arXiv:2603.25986). The `phylogenetic_signal_check` of Ch. 510 is the minimal diagnostic: if shape distance correlates with phylogenetic distance, species are not independent and a test that treats them as such is anticonservative.

```python
import numpy as np

def phylogenetic_contrasts(shape, tree_children, branch_lengths):
    """Felsenstein independent contrasts for a multivariate shape array.

    shape : (n_tips, n_coords) Procrustes-aligned coordinates, tips indexed 0..n-1.
    tree_children : {internal_node: (child_a, child_b)}, internal nodes indexed
        from n_tips upward, root last.
    branch_lengths : {node: length of the branch above it}.

    Returns (n_tips - 1, n_coords) contrasts, each standardized by the square
    root of its expected variance. Under Brownian motion the contrasts are
    independent and identically distributed, which is what makes them usable
    in an ordinary regression or variance calculation.
    """
    shape = np.asarray(shape, dtype=float)
    n_tips = shape.shape[0]
    states = {i: shape[i] for i in range(n_tips)}
    extra = {i: 0.0 for i in range(n_tips)}          # variance added by averaging
    contrasts = []
    for node in sorted(tree_children):
        a, b = tree_children[node]
        va = branch_lengths[a] + extra[a]
        vb = branch_lengths[b] + extra[b]
        contrasts.append((states[a] - states[b]) / np.sqrt(va + vb))
        states[node] = (states[a] / va + states[b] / vb) / (1 / va + 1 / vb)
        extra[node] = (va * vb) / (va + vb)
    return np.array(contrasts)

def relative_eigenvalue_variance(cov):
    """Integration index: dispersion of the eigenvalue spectrum, scaled to [0, 1].

    Zero when variance is spread evenly across dimensions (no integration);
    one when a single dimension carries all of it (complete integration).
    Scaling by the maximum attainable value makes it comparable between
    datasets with different numbers of dimensions, which the raw eigenvalue
    variance is not.
    """
    lam = np.linalg.eigvalsh(np.asarray(cov, dtype=float))
    lam = np.clip(lam, 0.0, None)
    p = len(lam)
    if p < 2 or lam.sum() == 0:
        return 0.0
    lam = lam / lam.mean()
    v = float(((lam - 1.0) ** 2).sum() / p)
    return v / (p - 1)                                # max is p-1 at full integration

def disparity(scores, group_labels, n_boot=0, rng=None):
    """Morphospace occupation per group, with a sample-size caution.

    Reported as the square root of the generalized variance, which is linear
    in shape units and far less outlier-sensitive than a convex hull. Groups
    with different sample sizes are not comparable without rarefaction: pass
    n_boot to subsample every group down to the smallest group's size.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(group_labels)
    groups = np.unique(labels)

    def gv(X):
        if len(X) <= X.shape[1]:
            return float(np.sqrt(np.trace(np.cov(X, rowvar=False))))  # degenerate
        sign, logdet = np.linalg.slogdet(np.cov(X, rowvar=False))
        return float(np.exp(logdet / (2 * X.shape[1]))) if sign > 0 else 0.0

    out = {str(g): {"n": int((labels == g).sum()), "disparity": gv(scores[labels == g])}
           for g in groups}
    if n_boot:
        rng = np.random.default_rng(0 if rng is None else rng)
        k = min(v["n"] for v in out.values())
        for g in groups:
            X = scores[labels == g]
            vals = [gv(X[rng.choice(len(X), k, replace=False)]) for _ in range(n_boot)]
            out[str(g)]["disparity_rarefied"] = float(np.median(vals))
            out[str(g)]["rarefied_to_n"] = k
    return out
```

## Brownian motion on a space that is not shape space

The standard practice in phylogenetic analysis of shape is to Procrustes-align the landmarks, optionally run a phylogenetic principal component analysis, and then apply the same univariate stochastic models to the resulting coordinates. Stroustrup et al. identify a specific defect in this: the state space of those models includes configurations that are not shapes.

Letting each landmark evolve as an independent Brownian motion produces, after enough time, a point cloud whose outline crosses itself and whose landmarks overlap — a configuration no organism can have. Fitting an empirical covariance matrix to a landmark dataset and running Brownian motion with that covariance, as Polly (2004) proposed, keeps shapes plausible over short timescales and does not fix the problem, because a fixed covariance still permits landmarks to cross; Polly's own paper notes the restriction to times small relative to the distance between landmarks.

This is not a pedantic objection. An ancestral-state reconstruction produces a shape and an uncertainty region around it, and the authors show that 95% confidence ellipses computed by the standard approach permit landmarks to overlap, while the posterior from a shape-aware model does not. An uncertainty region that includes impossible shapes overstates uncertainty in a particular direction, and a reader cannot tell by how much.

## A shape-aware diffusion

The alternative is a diffusion whose state space is the set of shapes. Stroustrup et al. use the stochastic shape process of Arnaudon et al. (2019): a grid of noise fields with Gaussian kernels of amplitude α and width σ drives each landmark through a Stratonovich stochastic differential equation whose covariance at each step depends on the current distances between landmarks. The solution induces a stochastic flow of diffeomorphisms, and that is the property that does the work — a diffeomorphism is invertible at every time, so two distinct points can never map to the same point, so landmarks cannot cross for arbitrarily long periods and a closed non-self-intersecting curve stays closed and non-self-intersecting.

The parameters are interpretable rather than nuisance: α is the evolutionary rate and σ is the spatial autocorrelation among landmarks, which the authors show correlates strongly with the eigenvalue-dispersion measure of morphological integration (Watanabe, *Evolution* 2022). An integration parameter estimated inside the evolutionary model, rather than computed from residual covariance afterwards, is the methodological gain.

Inference is where the cost sits. Transition densities for this process are not available in closed form, so the modified Felsenstein algorithm requires solving the Kolmogorov backward equation on every edge, which Backward Filtering Forward Guiding handles by filtering backward under a tractable approximation to obtain guiding functions, forward-simulating a guided process that resembles the true conditioned process, and correcting the discrepancy with a Metropolis–Hastings step. Applied to 30 *Morpho* butterfly species with 20 forewing landmarks in two dimensions, the analysis gave a posterior mean of 0.013 for α (95% highest posterior density 0.008–0.017) and 0.728 for σ (0.598–0.849) — and took approximately five days and five hours on a single core, with the backward filtering step inverting an *nd* × *nd* matrix ζ/δ times, for a running time of O(ζ/δ · (*n·d*)³) in the number of landmarks, their dimension, total tree length and step size.

One limitation applies to the whole field rather than to this method. The model describes translation, rotation and scaling, but the data have already been Procrustes-aligned, which minimizes exactly those; the authors find both parameters slightly underestimated on aligned data relative to unaligned, and state plainly that failing to account for alignment is a drawback shared by all current stochastic methods. Joint alignment and evolutionary inference is the open problem.

## High dimension and the covariance problem

The reason univariate comparative models transfer badly to shape is dimensional. Reliable inference of an evolutionary covariance matrix needs data from many more species than traits, because the matrix has *p*² elements for *p* traits and the branches must carry enough evolution for them to be identifiable (Stroustrup et al., 2025). Shape has *p* in the hundreds and *n* in the dozens, so the matrix is not estimable and the analysis is in the *p* > *n* regime from the start.

Four responses exist and each gives up something different.

**Reduce the dimension.** Take the leading principal components and treat them as independently evolving variables. This is the common practice and carries two known defects: the linear transformation introduces biases into comparative inference (Revell, *Evolution* 2009; Uyeda, Caetano and Pennell, *Syst. Biol.* 2015), and treating principal components as the units of evolution rather than the original characters has no biological justification.

**Avoid the matrix.** Distance-based methods for phylogenetic regression (Adams, 2014) sidestep estimating the covariance by working from pairwise distances, at the cost of testing a weaker hypothesis.

**Estimate it with a penalty.** Pairwise composite likelihood (Goolsby, 2016) and penalized estimation (Clavel et al., 2019) make the matrix estimable by shrinking it, which is the standard high-dimensional remedy and leaves the shrinkage target as a modelling choice.

**Parameterize the correlation instead of estimating it.** The shape diffusion of the previous section does this: the covariance of each step is a function of the current distances between landmarks through two kernel parameters, so the parameter count stays fixed as the number of landmarks grows. Adding landmarks therefore adds data without adding parameters, which is why the method does not have a *p* > *n* problem at all — and the same deformation dynamics describe the shape at any landmark density, so the result does not depend on how densely the curve was sampled.

The fourth is the only one of the four that removes the problem rather than managing it, and it does so by assuming that spatial proximity governs evolutionary correlation. That assumption is a biological claim — adjacent parts covary because development couples them — and it is the claim the integration literature tests.

## Homology across distant taxa

This is the hardest problem in the chapter, and it is not statistical. A landmark is defined by anatomical homology — the same structure in both specimens — and the number of structures identifiable as the same shrinks as taxa diverge. Within a genus, dozens of homologous points are available; across placental mammal orders, far fewer, even within a homologous structure. The consequence is that the more interesting the comparison, the less of the shape it can capture, and the weaker the biological inference drawn from it.

The problem compounds in three ways. A reduced landmark set samples a smaller fraction of the surface, so real differences go unmeasured. The landmarks that remain are those that happen to be conserved, which biases the analysis toward the conserved parts of the form. And the choice of scheme pre-selects where variation is allowed to appear, so a study that places landmarks on sutures measures the relative positions of cranial elements and nothing about the vault between them.

Landmark-free representations (Ch. 518) exist to remove the homology requirement, substituting a dense correspondence estimated by registration for a sparse one asserted by an anatomist. The substitution is real but partial: a registration still establishes a correspondence, and whether that correspondence is anatomically meaningful between a dolphin and a bat is the same question in a different place.

## What landmark-free methods give up

The most direct evaluation applies both approaches to the same specimens: 322 crania of crown and stem placental mammals across 180 families, 207 extant and 115 extinct, landmarked manually with 66 three-dimensional landmarks and 69 semilandmark curves resampled to 754 points on the left side of the skull, and analysed landmark-free by Deterministic Atlas Analysis in Deformetrica at kernel widths of 40, 20 and 10 mm giving 45, 270 and 1,782 control points (Mulqueeney, Ezard and Goswami, 2024, bioRxiv 10.1101/2024.04.24.590959).

Three results are worth separating.

**A modality artefact that looks like biology.** On the aligned-only data, the landmark-free analysis separated specimens with closed surfaces from those with open surfaces along the first principal component — micro-CT scans at one end and surface scans at the other. This is an artefact of mesh topology, not shape, and it does not appear in the landmark analysis, which only ever reads the landmark coordinates. Standardizing by closing the meshes with Poisson reconstruction removed it and raised the mean two-block partial least squares correlation with the landmark results from 0.558 (SD 0.0655) to 0.884 (SD 0.00462), *t*(2.02) = 8.618, *p* < 0.05. The lesson generalizes to every dense anatomical representation: a method that reads the whole surface reads whatever else is on it.

**A large speed advantage.** Processing all 322 meshes landmark-free took about 120 hours including mesh standardization, with the atlas analysis itself under 8 hours, against roughly 750 hours of expert time for manual landmarking, not counting error checking. The gain grows with specimen and landmark count.

**Better clade discrimination, with one informative exception.** Across the first four principal components the taxonomic orders were more distinctly separated by the landmark-free analysis, with clearer within-clade clustering, and the effect strengthened with more control points — which the authors attribute to the denser surface sampling, since the regions where the landmark-free heatmaps show the most displacement are precisely those with few homologous landmarks, such as the cranial vault. The exception is cetaceans, which the landmark analysis separates more sharply. The explanation is specific: the manual scheme places landmarks on sutures between cranial elements and therefore measures the relative positions and proportions of elements, while the atlas analysis cannot parcellate the mesh into elements and so misses the altered element positions and the absent midline convergence of the parietals that define the cetacean vault.

Three further limitations are stated and matter for anyone adopting the approach. Landmark methods have established treatments for incomplete specimens — missing-data estimation, landmark interpolation — and landmark-free methods do not, so specimens with missing regions can occupy extreme morphospace positions, as one fossil specimen did at the highest control-point count. Landmark-free methods include features that landmark schemes deliberately exclude, so horns and teeth pulled specimens into distinct morphospace regions, an effect that diminished with more control points. And the inability to parcellate the mesh into anatomical elements hinders exactly the integration and modularity analyses of the next section, so the method's main weakness falls on the question the comparative data are best placed to answer.

## Integration and modularity

Integration is the tendency of parts to covary; modularity is the partition of a structure into parts that covary within themselves more than between. Both are properties of a covariance matrix, both are measurable, and both are central to design because they say whether one part of a form can be altered without the rest following.

Three measurement approaches are in use. Eigenvalue dispersion indices quantify integration as how unevenly variance is distributed across shape dimensions, with a relative version scaled against the maximum attainable value so that datasets of different dimensionality are comparable (Watanabe, *Evolution* 2022). Two-block partial least squares quantifies covariation between a pair of hypothesized modules and is the measure the canine appendicular study used to establish that limb elements remain highly integrated even where one breed's disparity is two orders of magnitude above the rest. And integration estimated inside an evolutionary model, as the σ parameter of the shape diffusion above, ties the measurement to the process rather than to the residual.

Two empirical results frame what integration does to evolvability. The avian beak, whose innovation accompanied a radiation of more than 11,000 species, remains morphologically integrated, and the integration channels evolution along lines of least resistance rather than preventing it (bioRxiv 10.64898/2026.05.04.722668) — integration as a direction, not a brake. And evolutionary integration measured through time reflects a mosaic of constraint and adaptation rather than one regime (bioRxiv 10.64898/2026.12.15.774215), so a single integration value for a clade is an average over histories.

One methodological caution runs through all of it: Procrustes superimposition and semilandmark sliding both alter measured modularity and integration, which has been investigated directly with simulated data (Zelditch and Swiderski, *Evol. Biol.* 2023). An integration estimate is a statement about a processing pipeline as much as about an organism, and the pipeline has to be reported with it.

The human craniofacial result of Ch. 532 belongs here as the strongest genetic evidence on the same question. Derived alleles at midface loci increase chin prominence and derived alleles at chin loci reduce midfacial projection, which is integration demonstrated through shared genetic architecture rather than inferred from covariance, and which supports reading the human chin as a byproduct of facial retraction within a covarying developmental field.

## Fossils and incomplete specimens

Fossils supply the only direct observations of ancestral form and arrive damaged, distorted and partial. Three problems follow.

Missing landmarks have to be estimated, and the estimation uses the covariance structure of the complete specimens, which means a reconstructed fossil is partly a prediction from the modern distribution and will be biased toward it. A disparity or rate estimate computed over reconstructed fossils inherits that bias in the direction of underestimating how different the fossils were.

Taphonomic distortion is a deformation of the specimen that the method cannot distinguish from a biological one, and retrodeformation methods assume a symmetry the organism may not have had.

And the character-evolution model chosen for fossil data materially changes the macroevolutionary conclusion drawn from it (bioRxiv 10.1101/2024.12.23.630137), so a rate or a mode reported without the model it was estimated under is uninterpretable.

The gain from including fossils is nonetheless large, and the mammal dataset above includes 115 extinct species among its 322 — an ancestral-state reconstruction constrained by observed ancestors is a different inference from one extrapolated from living tips alone.

## Cross-species variance as a design resource

For the programme of Ch. 510, the comparative distribution of forms answers a question no within-species dataset can: which regions of morphospace are occupied by organisms that develop and function. Three readings of that distribution bear on design, in decreasing order of confidence.

**Occupied means reachable.** Every form a lineage holds was produced by a developmental programme, so the occupied region is a lower bound on what development can build. This is the firmest inference available and it is purely existential — it says a form is reachable from *that* lineage's programme, not from any other.

**Unoccupied is ambiguous.** An empty region of morphospace may be developmentally unreachable, functionally non-viable, or simply unsampled by evolution's finite exploration, and the three cannot be distinguished from the distribution alone. Reporting an empty region as a constraint is the standard overclaim.

**Interpolation is not warranted.** Species are not independent draws, so a generative model fitted to cross-species shapes without phylogenetic structure will interpolate through unoccupied morphospace and report the result as plausible — the point made concretely in Ch. 510 and quantified by the phylogenetic-regularization approach to generating skull morphology from few scans per species. The generative modelling that follows from this is Ch. 536, and the correct statistical structure there is the one that shares information across species while retaining their differences rather than averaging them.

The design-relevant conclusion is that cross-species variance tells a designer where to aim and almost nothing about how to get there. Which regulatory changes move a lineage along a morphospace axis is a developmental question (Ch. 535), and whether a target form is reachable by a programme that is not the one that produced it is the open problem of Ch. 539.
