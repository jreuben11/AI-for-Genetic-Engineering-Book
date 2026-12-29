# Chapter 578 - Organoids and Gastruloids as Computational Objects

- [What the systems reproduce](#what-the-systems-reproduce)
- [What they do not reproduce](#what-they-do-not-reproduce)
- [Quantifying self-organization in three dimensions](#quantifying-self-organization-in-three-dimensions)
- [Inference from morphology alone](#inference-from-morphology-alone)
- [Comparison against primary tissue](#comparison-against-primary-tissue)
- [What the data constrain](#what-the-data-constrain)

Organoid informatics as a measurement discipline — segmentation, feature extraction, variance decomposition — is developed in Ch. 293. What that chapter leaves open is the developmental question: when a stem-cell aggregate organizes itself into something with an axis, germ layers and a sequence of fates, which properties of the resulting structure are under the kind of control that makes them worth modelling, and which are set by the plate?

The answer is not uniform across properties of the same structure, and this is the single most useful fact about these systems. In mouse gastruloids under tightly controlled conditions, gene expression patterns along the anteroposterior axis are reproducible to within one or two cell diameters while the overall shape of the same structures is not (Merle et al., 2023, arXiv:2303.17522). A model fitted to pattern boundary positions is fitting a controlled quantity; a model fitted to outline shape in the same dataset is fitting culture conditions.

## What the systems reproduce

Gastruloids are aggregates of pluripotent stem cells that break symmetry and elongate, producing a posterior-trunk-like arrangement of germ-layer markers without imposed gradients or boundary conditions. The salient property for modelling is that this happens with no external coordinate system: unlike a fly embryo with maternal inputs or a frog embryo with a fixed egg, the aggregate has no pre-existing axis to read from.

Merle and colleagues quantified what emerges anyway. Under the original protocol, 97% of aggregates elongated along a single axis. Growth curves of midline length, volume and total cell count converged across individuals, with an effective doubling time of 26.4 ± 1.7 h at 300 seeded cells. Volume and cell count were linearly related with a slope conserved across time points and seeding numbers, which fixes the effective cell diameter at 13.5 ± 0.8 µm after 72 h — the length unit everything else is measured in.

Immunofluorescence profiles of SOX2, CDX2, BRA and FOXC1 at 120 h clustered tightly around their means. Variability in the plateau regions, where a gene is above 90% of its maximum, was about 20%, and the authors estimate that all sources of measurement error together account for under 10% of total variance, making the reported figures upper bounds on biological variability. Converting intensity fluctuations into positional error by propagation gives 2–4% of structure length in the boundary regions, which at 13.5 µm per cell is one to two cell diameters. The SOX2 half-maximal boundary position alone has a standard deviation of 2.4%.

Two further properties matter for anyone building a forward model. First, patterns scale: manipulating the seeded cell number gives a 2.3-fold range of lengths, and normalizing by mean length collapses the average profiles, with length explaining 96–97% of boundary-position variance for SOX2, CDX2 and BRA. Second, absolute size does not self-regulate — it tracks the seeding number, departing from the size regulation of the mouse embryo. The aggregate controls proportion, not magnitude.

## What they do not reproduce

The same study reports that gastruloid shape is not consistently reproducible, and that length at 120 h varies more than pattern boundary positions do. The division is between quantities produced by self-organization and quantities set by the external environment; only the former are tightly controlled.

Batch structure is the second limit, and it is specific. Same-day replicate plates are substantially more self-similar than experiments run on different days, so the mean expression profile differs more across days than across plates — a pattern the authors note is absent in developing embryos. Internal replicates regularly achieve reproducibility in absolute fluorescence units better than 5% of total variance, which means the system can in principle produce a defined absolute concentration of a gene product at a defined position, but that the day-to-day term is never zero. Any comparison of two lines or two conditions run in different batches is confounded by construction, which is the same conclusion reached from kidney organoid data (Ch. 293) by a different route.

```python
# Positional error from a one-dimensional expression profile. The question a
# developmental measurement has to answer is not "how variable is expression"
# but "how precisely could a cell infer its position from this gene", because
# the second is what patterning models predict. Expression variability is
# converted to positional variability through the local slope of the mean
# profile, then reported in cell diameters, which is the only unit in which
# "precise" has a meaning.
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def _smooth(y, window):
    """Moving average along the last axis, reflecting at the edges so that the
    boundary regions -- where the informative slope lives -- are not flattened."""
    k = jnp.ones(window) / window
    pad = window // 2
    yp = jnp.pad(y, [(0, 0)] * (y.ndim - 1) + [(pad, pad)], mode="reflect")
    return jnp.apply_along_axis(lambda v: jnp.convolve(v, k, mode="valid"), -1, yp)[
        ..., : y.shape[-1]
    ]


def positional_error(profiles, length_um, cell_diameter_um=13.5, smooth=5):
    """profiles: (n_structures, n_bins) intensity sampled on a common relative
    axis x/L in [0, 1]. length_um: mean structure length. Returns the mean
    profile, the relative expression variability sigma_I/I, the positional
    error in units of x/L, and that error in cell diameters.

    The propagation sigma_x = sigma_I / |dI/dx| is a local linearization: it is
    valid where the mean profile is monotone and steep, and diverges in the
    plateaus, which is why plateau values are reported as expression noise and
    only the transition regions as positional precision."""
    mean = _smooth(profiles.mean(axis=0), smooth)
    sd = _smooth(profiles.std(axis=0, ddof=1), smooth)

    x = jnp.linspace(0.0, 1.0, profiles.shape[-1])
    dx = x[1] - x[0]
    slope = jnp.gradient(mean, dx)

    # Guard the plateaus: where the slope is below a fraction of its own
    # maximum, position is not inferable and the error is reported as inf
    # rather than as a large finite number that would survive an average.
    floor = 0.05 * jnp.abs(slope).max()
    sigma_rel = jnp.where(jnp.abs(slope) > floor, sd / jnp.abs(slope), jnp.inf)

    return {
        "mean": mean,
        "cv": sd / jnp.clip(mean, 1e-12),
        "sigma_x_over_L": sigma_rel,
        "sigma_x_in_cells": sigma_rel * length_um / cell_diameter_um,
        "plateau_cv": jnp.nanmean(
            jnp.where(mean > 0.9 * mean.max(), sd / jnp.clip(mean, 1e-12), jnp.nan)
        ),
    }


def boundary_position(profiles):
    """Half-maximal crossing of each individual profile, by linear interpolation
    on the sub-bin index. The spread of these crossings is the directly measured
    counterpart of the propagated error above; the two should agree at the mean
    boundary, and disagreement indicates the linearization has failed."""
    lo = jnp.quantile(profiles, 0.10, axis=-1, keepdims=True)
    hi = jnp.quantile(profiles, 0.90, axis=-1, keepdims=True)
    target = 0.5 * (lo + hi)

    above = profiles >= target
    # First index where the profile crosses the half-maximal level.
    idx = jnp.argmax(above[:, 1:] != above[:, :-1], axis=-1)
    n = profiles.shape[-1]

    def interp(row, j, t):
        y0, y1 = row[j], row[j + 1]
        frac = jnp.where(jnp.abs(y1 - y0) > 1e-12, (t - y0) / (y1 - y0), 0.5)
        return (j + frac) / (n - 1)

    xb = jax.vmap(interp)(profiles, idx, target[:, 0])
    return xb, jnp.std(xb, ddof=1)
```

## Quantifying self-organization in three dimensions

Measuring a pattern requires a coordinate system, and that is where in vitro systems differ from embryos. An embryo has stereotypical landmarks — node, notochord, primitive streak, neural tube — that let individual specimens be aligned into a shared frame. Gastruloids have none that are consistent, which is why the registration machinery of Ch. 521 through Ch. 529 does not transfer directly: there is no population atlas to register to, because the thing being measured is the variation that an atlas averages out.

SpinePy addresses this by extracting each structure's own axis (Savill et al., 2025, bioRxiv 10.1101/2025.09.10.674634). From a binary mask or a triangulated surface it derives candidate axis coordinates — by topological skeletonization, taking the longest geodesic path, or by fitting a nonlinear principal curve to interior seed points from a Voronoi tessellation — orders them with a minimum spanning tree, smooths them with a Savitzky–Golay filter, extends them to the poles along the local tangent, and fits a B-spline. The result is a normalized curvilinear coordinate from 0 at the posterior to 1 at the anterior, with pole orientation set by a marker such as Brachyury or by annotation, propagated backward from the final frame in time-lapse data.

Three implementation details generalize to any such pipeline. Orthogonal slicing planes along a curved axis intersect each other where curvature is high, so the planes must be optimized against a loss combining distance to neighbouring intersections and distance to the surface. Projecting a point to its nearest axis coordinate fails at sharp bends, where the nearest spline point is not the one whose radial vector reaches the surface through that point; minimizing the sum of the distance to the axis and the residual distance to the surface resolves it. And the choice of axis extraction method is data-dependent rather than universal — skeletonization handles complex shapes better, while the principal-curve fit is more consistent across time points, which matters when the reference frame itself must not jitter.

Validated against synthetic structures with known ground truth, density profiles recovered by volumetric slicing matched the simulated profiles with normalized RMSE below 0.05 at the highest density tested and degrading as density fell, and imposed anteroposterior gradients were recovered with Pearson correlation above 0.98 against the theoretical profile. Anterior and posterior radii agreed with manual annotation to within the annotator-to-annotator error. Applied to gastruloids seeded at different cell numbers, dimensionality reduction and clustering of the resulting three-dimensional patterning maps separated distinct patterning classes, and logistic regression showed those classes were better explained by measured volume than by the seeded cell number — volume varies substantially even when the seeding number is held fixed. This cuts against treating the seeded number as a design variable with a predictable patterning consequence.

## Inference from morphology alone

Where a forward model of morphogenesis exists, shape becomes a measurement of the parameters that produced it. Yang and colleagues inferred cell-cycle time, luminal osmotic pressure and developmental stage in pancreatic organoids from single images (arXiv:2609.27668). Lumen architecture is not well summarized by radius, lumen count or lumen area ratio, since distinct architectures can share identical values of all three. They instead encode each structure with SampEuler, a descriptor built from the Euler characteristic transform: sweeping a half-plane across a weighted cubical complex in each of 100 sampled directions yields an Euler characteristic curve per direction, and the empirical distribution over directions is, in the limit, a complete shape invariant up to rotation and reflection. Two structures are compared by the Wasserstein distance between these distributions.

A ridge regression from the vectorized descriptor recovers the classical morphometrics with $R^2$ of 0.991 for radius, 0.892 for lumen count and 0.740 for lumen area ratio, establishing that the descriptor contains at least what the hand-engineered features contain. Inference runs by approximate Bayesian computation with rejection, accepting the closest 1% of 60,000 simulated frames; rejection was chosen over sequential Monte Carlo or Bayesian optimization precisely because one simulation library can be reused across all observations, which matters when the phase-field simulator is the bottleneck.

The result worth carrying forward is the trade-off the posteriors expose. A young organoid with a short cell-cycle time closely resembles an older one with a longer cycle, so from a single snapshot the two parameters are only jointly constrained; nearest-neighbour matching on a grid recovered the correct cell at one grid step for 57%, 52% and 57% of test images for cell-cycle time, osmotic pressure and developmental time respectively. Using full developmental trajectories rather than snapshots resolves much of the ambiguity. This is a concrete instance of the practical identifiability problem treated generally in Ch. 583, and the remedy — measure the trajectory, not the endpoint — is the same one.

## Comparison against primary tissue

Fidelity to the real tissue is not a scalar, and treating it as one produces rankings that do not survive a change of question. Fredericks and colleagues annotated single-cell and single-nucleus data from 11 published human cardiac organoid protocols against the adult Heart Cell Atlas and evaluated five properties separately: cell-type coverage, maturity, transcriptional identity, assignment to an adult reference, and cardiomyocyte chamber identity (2026, bioRxiv 10.64898/2026.11.29.770044).

Models contained between three and seven of the seven reference populations, most four to six. Cardiomyocytes were the most consistently represented population and, by CytoTRACE2 potency and by transcriptomic entropy, among the more mature; endothelial, fibroblast, mesothelial, mural and neural populations were generally less mature. This relocates the maturation problem: the field's focus on cardiomyocyte immaturity understates the deficit in exactly the supporting populations that multicellular models exist to study.

Rankings did not transfer across properties. The Abilez model ranked first for endothelial and mesothelial identity but fifth for cardiomyocytes and sixth for mural cells. Across cell types pooled, identity and maturity were strongly correlated ($r = -0.87$, $p = 0.009$ for scRNA-seq), but within individual cell types the association largely vanished — $r = -0.05$ for cardiomyocytes, $-0.17$ for fibroblasts, $-0.07$ for mural cells, with none significant. The pooled correlation is therefore a between-cell-type effect, and reading it as "more mature means more faithful" at the protocol level is a straightforward ecological fallacy. Broader cell-type coverage likewise did not coincide with greater maturity or identity of the constituent populations.

Two findings bear on protocol design. Cells unassigned by the adult reference were not simply mis-specified: a substantial fraction mapped to fetal cardiac populations when the fetal atlas was used instead, with a smaller fraction showing recurrent extra-cardiac identities across independently generated datasets. And cardiomyocytes in protocols without explicit atrial patterning showed a recurring ventricular bias, consistent with the role of retinoic acid signalling in cardiac anteroposterior patterning, while atrial- and ventricular-directed protocols produced the intended composition. A model of a specialized region such as the atrioventricular canal maps poorly onto an atrial–ventricular classification by design, so a low chamber-identity score there is not evidence of poor fidelity.

The reference choice is itself a modelling decision. The adult atlas was used as a fixed endpoint because matching each protocol to a nominally corresponding fetal stage would introduce a moving reference — culture duration does not correspond to an equivalent developmental state across protocols. The cost is that similarity to the adult heart is the wrong target for a model intended to reproduce a fetal state, and the authors are explicit that rankings are properties of particular datasets at particular culture stages rather than of the protocols.

## What the data constrain

Taken together, these measurements license a narrow set of claims. Relative position along an emergent axis, and the proportions of the pattern laid down on it, are controlled to roughly single-cell precision and scale with system size, so they support quantitative forward modelling. Absolute size, outline shape and the batch mean are not controlled, so they do not. Cell-type composition and transcriptional identity relative to primary tissue are protocol-specific and property-specific, so a single fidelity score is uninformative and a per-population, per-property evaluation is the minimum. And parameters of a mechanistic model can be recovered from morphology, but from trajectories far more sharply than from snapshots, with compensating parameters confounded in the single-image case.
