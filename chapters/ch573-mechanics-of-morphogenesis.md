# Chapter 573 - Mechanics of Morphogenesis

- [Choosing a description](#choosing-a-description)
- [Where motion comes from](#where-motion-comes-from)
- [Convergent extension](#convergent-extension)
- [Fluidity and what it is read from](#fluidity-and-what-it-is-read-from)
- [Inferring forces from images](#inferring-forces-from-images)
- [Differentiable mechanics](#differentiable-mechanics)
- [Coupling mechanics to signalling](#coupling-mechanics-to-signalling)
- [What transfers between tissues](#what-transfers-between-tissues)

An embryo changes shape because its cells exert forces and its tissues yield to them. A mechanical account of morphogenesis has to supply both halves: where the stress comes from and how the material responds. Neither is visible in a time-lapse, which shows only motion, and much of the difficulty of the field lies in separating them. Reaction-diffusion, positional information and the rigidity transition of the vertex model are in Ch. 288, the simulation frameworks are in Ch. 285, and general continuum mechanics is in Ch. 586.

## Choosing a description

| Formulation | State | Natural questions | Weakness |
|---|---|---|---|
| Vertex | junction network of a confluent sheet | neighbour exchange, packing, junctional tension | gaps, protrusions and free boundaries need extensions |
| Cellular Potts | lattice domains per cell | sorting, mesenchyme, irregular shapes | time and temperature lack direct physical units |
| Centre-based or subcellular element | points or point clusters | migration, large cell numbers | cell shape implicit |
| Continuum | velocity, stress and orientation fields | embryo-scale flow, buckling, folding | cell events appear only through constitutive laws |

Cell-based models earn their cost when discrete events set the outcome, as when a boundary has to stay straight through many rearrangements. Continuum models are preferable when the observable is a smooth flow across thousands of cells and the parameters must be few enough to fit.

In a vertex model the energy most used in development is

$$E = \sum_c \frac{K}{2}(A_c - A_0)^2 + \sum_c \frac{\Gamma}{2} P_c^2 + \sum_{\langle ij\rangle} \Lambda_{ij}\,\ell_{ij}, \qquad \eta\,\dot x_i = -\frac{\partial E}{\partial x_i} + f_i^{\text{act}} ,$$

with areas $A_c$, perimeters $P_c$, junction lengths $\ell_{ij}$, contractility $\Gamma$ and line tensions $\Lambda_{ij}$. Three topological events act on the network: a T1 transition exchanges neighbours when a junction shrinks to zero, a T2 transition removes a cell, and division adds one. The rules for these events (length thresholds, reopening distance, whether an energy increase is permitted) are part of the model and change its results, although they are often reported only in a supplement.

## Where motion comes from

Myosin motors make cells contract. In the continuum description this enters as an active stress, commonly taken proportional to the local motor density and orientation, $\sigma^{\text{act}}_{ij} \propto m_{ij}$. On developmental timescales of many minutes, elastic stresses relax and the response is approximately viscous.

Streichan et al. (eLife, 2018, PMC5843464) tested this on the whole *Drosophila* embryo. The myosin tensor was measured by light-sheet microscopy over the surface, and the flow was predicted from

$$\nu_1 \nabla^2 v + \nu_2 \nabla(\nabla\cdot v) = -\,\nabla\cdot m ,$$

using shear and bulk viscosities and one time-dependent amplitude. The prediction reached close to 90% accuracy. Two qualifications belong with that figure. Ventral furrow formation needed a modified model with a cut in the ventral region, and the amplitude at each time was fitted, so the test concerns the spatial pattern of flow and not its speed. The physical lesson is that viscosity makes the response nonlocal: a motor anomaly at one place alters velocity across the embryo, so correlating local myosin with local strain rate is the wrong test of a mechanical hypothesis.

Active stress theory in general, including instabilities and defects, is covered in Ch. 592.

## Convergent extension

Convergent extension narrows a tissue along one axis and lengthens it along the other. The total deformation of a region decomposes exactly into the part carried by cell elongation and the part carried by topological change:

$$\underbrace{\tilde V_{ij}}_{\text{tissue shear}} = \underbrace{\frac{D\tilde Q_{ij}}{Dt}}_{\text{cell elongation}} + \underbrace{T_{ij}}_{\text{T1}} + \underbrace{C_{ij}}_{\text{divisions}} + \underbrace{E_{ij}}_{\text{extrusions}} + \underbrace{D_{ij}}_{\text{correlations}} .$$

Etournay et al. (eLife, 2015, PMC4574473) tracked every cell in the *Drosophila* pupal wing and closed this budget, showing how hinge contraction, together with attachment of the wing margin to the cuticle, generates the tension that reshapes the blade. The decomposition is kinematic. It identifies which cell behaviours carried the deformation and does not say which of them were causes, because a T1 driven by a neighbour's pull and one driven by the junction's own contraction contribute identically.

Separating the two requires tensions. Brauns et al. (eLife, 2024, PMC11658770) used force balance to split cell deformation in the germ band into a change of the tension configuration (active) and an isogonal deformation that leaves tensions unchanged (passive). In the lateral ectoderm the tension part accounts for the intercalations, and isogonal strain along the extension axis is absent, which is evidence that the force is generated internally. Rearrangements proceed through positive feedback, in which the junction under highest tension strengthens until it collapses. The invaginating ventral furrow stretches the lateral ectoderm isogonally beforehand. In a *snail* mutant, which has no furrow, that strain is almost absent and the tension ratio at which junctions collapse shifts to the value of 2 that the model predicts without it. The mutant is what makes the attribution persuasive: the decomposition said in advance which component should vanish.

## Fluidity and what it is read from

Tissues flow when cells can change neighbours. In the zebrafish body axis, Mongera et al. (Nature, 2018, PMC6148385) measured stresses with deformable droplets and found a yield stress that rises from the posterior progenitor zone into the presomitic mesoderm. The transition follows a fall in extracellular space and requires N-cadherin. Cell-scale stresses fluctuate over about a minute and permit rearrangement, while supracellular stresses that persist beyond half an hour steer the flow. At an earlier stage the zebrafish blastoderm loses more than an order of magnitude of viscosity within minutes, and Petridou et al. (Cell, 2021, PMC8055543) showed that this follows from a small drop in the connectivity of the cell-contact network through a rigidity percolation threshold. Both tissues have gaps between cells, and the control variable is density or connectivity.

In a sheet with no gaps the candidate variable is cell shape. The threshold of about 3.81 in the ratio of perimeter to root area (Ch. 288) is derived for an isotropic, disordered tissue at rest. Developing tissue is stretched. Wang et al. (PNAS, 2020, arXiv:2005.07283) showed that a single threshold fails in the *Drosophila* germ band, where rapid rearrangement began at shape indices from 3.83 to 3.90 in different embryos. Correcting for alignment $Q$ and packing disorder, measured by the mean number $z$ of cells meeting at a vertex, gives

$$\bar p_{\text{crit}} = 3.818 + \frac{z-3}{3.85} + 4(0.43)\,Q^2 ,$$

whose constants all come from vertex-model simulation. With no parameter fitted to the embryo, this predicted the onset in wild type and in *snail twist* mutants. It failed in *bcd nos tsl* embryos, which lack polarised myosin: their geometry reached the predicted fluid region and rapid rearrangement did not follow. The authors note that rearrangement rate reflects both fluidity and driving force, so the measurement cannot separate a tissue that has softened from one that is pushed harder.

Shape can also miss a change in fluidity entirely. Bera et al. (arXiv:2603.05548) weakened E-cadherin adhesion in cultured MDCK monolayers. Diffusivity rose more than sixfold while shape index, density, traction and junctional recoil hardly changed. A standard vertex model allowed only a 1.2-fold change over the same range of shapes. Adding viscous drag between adjacent cells, which adhesion also controls, reproduced the data. An energy function contains no information about dissipation, so a model calibrated on static packing leaves its own timescale undetermined.

## Inferring forces from images

Force inference reads tensions from geometry. At mechanical equilibrium the forces at each vertex sum to zero, and the angles between junctions fix the ratios of their tensions. The general problem, including traction and stress microscopy, is covered in Ch. 595. Three properties matter for its use on embryos.

**The result is relative.** One image fixes tensions up to a common factor and pressures up to a common offset. Comparisons between images need an external calibration or an assumption that the mean tension is unchanged, and it is usually the mean that a developmental hypothesis concerns.

**The problem sits at the margin of solvability.** A large sheet with threefold vertices has $V$ vertices, $3V/2$ junctions and $V/2$ cells. Force balance supplies $2V$ equations for $2V$ unknowns if pressures are included. Any error in vertex position is then amplified, unless pressures are assumed equal, junction curvature is measured, or a prior is imposed.

The next example makes this concrete. A Voronoi tessellation is in exact force balance when each junction carries a tension equal to the distance between the seeds on either side, because the three seed-to-seed vectors around a vertex form a closed triangle perpendicular to the junctions. That provides a tissue with known tensions and equal pressures, to which segmentation noise can be added.

```python
import numpy as np
from scipy.spatial import Voronoi

def balanced_tissue(n=12, jitter=0.22, seed=0):
    """Voronoi tissue. With equal cell pressures, tension = seed spacing balances every vertex."""
    rng = np.random.default_rng(seed)
    i, j = np.meshgrid(np.arange(n), np.arange(n))
    seeds = np.c_[(i + 0.5 * (j % 2)).ravel(), (j * np.sqrt(3) / 2).ravel()]
    vor = Voronoi(seeds + jitter * rng.uniform(-1, 1, seeds.shape))
    lo, hi = seeds.min(0) + 0.8, seeds.max(0) - 0.8
    inner = np.all((vor.vertices > lo) & (vor.vertices < hi), axis=1)
    edges = [(v, c) for v, c in zip(vor.ridge_vertices, vor.ridge_points)
             if min(v) >= 0 and (inner[v[0]] or inner[v[1]])]
    ends, cells = map(np.array, zip(*edges))
    tension = np.linalg.norm(vor.points[cells[:, 0]] - vor.points[cells[:, 1]], axis=1)
    return vor.vertices, vor.points, ends, cells, inner, tension / tension.mean()

def force_matrix(verts, centres, ends, cells, inner):
    """Rows: x and y force on each inner vertex. Columns: edge tensions, then cell pressures."""
    row = {v: k for k, v in enumerate(np.flatnonzero(inner))}
    col = {c: k for k, c in enumerate(np.unique(cells))}
    a = np.zeros((2 * len(row), len(ends) + len(col)))
    for e, ((v0, v1), pair) in enumerate(zip(ends, cells)):
        d = verts[v1] - verts[v0]
        normal = np.array([-d[1], d[0]]) / 2        # pressure force on each end of the edge
        side = np.sign(normal @ (centres[pair[1]] - centres[pair[0]]))
        for v, sign in ((v0, 1), (v1, -1)):
            if v in row:
                r = slice(2 * row[v], 2 * row[v] + 2)
                a[r, e] = sign * d / np.linalg.norm(d)
                a[r, len(ends) + col[pair[0]]] += side * normal
                a[r, len(ends) + col[pair[1]]] -= side * normal
    return a

def infer(a, n_edges, prior_sd):
    """MAP tensions: prior mean 1 for tension and 0 for pressure, residual weight by evidence."""
    mean = np.r_[np.ones(n_edges), np.zeros(a.shape[1] - n_edges)]
    resid, cov = -a @ mean, prior_sd**2 * a @ a.T
    def neg_log_evidence(s2):
        m = cov + s2 * np.eye(len(a))
        return np.linalg.slogdet(m)[1] + resid @ np.linalg.solve(m, resid)
    s2 = min(np.logspace(-8, 0, 25), key=neg_log_evidence)
    x = mean + prior_sd**2 * a.T @ np.linalg.solve(cov + s2 * np.eye(len(a)), resid)
    return x[:n_edges]

verts, centres, ends, cells, inner, truth = balanced_tissue()
n_edges, mean_length = len(ends), 1 / np.sqrt(3)
exact = force_matrix(verts, centres, ends, cells, inner)
print("unknown tensions", n_edges, "pressures", exact.shape[1] - n_edges, "equations", len(exact))
print("largest residual force at truth", np.abs(exact[:, :n_edges] @ truth).max().round(12))
print("noise  tension-only  +pressure  +pressure, prior")
for noise in (0.0, 0.01, 0.03, 0.1):
    scores = []
    for seed in range(10):
        shift = noise * mean_length * np.random.default_rng(seed).standard_normal(verts.shape)
        a = force_matrix(verts + shift, centres, ends, cells, inner)
        est = [infer(a[:, :n_edges], n_edges, 10.0), infer(a, n_edges, 10.0), infer(a, n_edges, 0.2)]
        scores.append([np.corrcoef(t, truth)[0, 1] for t in est])
    print(f"{noise:.2f} ", *(f"{s:12.2f}" for s in np.mean(scores, axis=0)))
```

| Vertex noise (fraction of junction length) | Tension only | Tension and pressure, weak prior | Tension and pressure, tight prior |
|---|---|---|---|
| 0 | 1.00 | 0.99 | 0.99 |
| 0.01 | 0.99 | 0.53 | 0.94 |
| 0.03 | 0.88 | 0.22 | 0.89 |
| 0.10 | 0.44 | 0.13 | 0.61 |

Entries are correlations with the true tensions over ten noise draws. Admitting unknown pressures at 1% noise halves the correlation, and a Gaussian prior centred on equal tensions restores most of it. The tension-only column does well here because its assumption is true by construction. In a real tissue with pressure differences the same estimator would return a stable wrong answer, and the noise level would give no warning.

**Validation is thinner than usage.** Kong et al. (Scientific Reports, 2019, PMC6787039) compared Bayesian inference with laser ablation in fly and quail tissue. On synthetic data the correlation exceeded 0.9. Against recoil velocity of single junctions it was 0.59 over 31 cuts, and agreement improved on averaging to tissue scale, which supports reading inferred stress as a coarse map and not junction by junction. Ichbiah et al. (Nature Methods, 2023, PMC10703677) extended inference to three dimensions by treating early embryos as heterogeneous foams, with validation on simulated embryos of 2 to 11 cells.

Learned estimators replace the balance equations with a network trained on simulated tissue. StressNET (Aldecoa Rodrigo et al., bioRxiv 10.64898/2026.09.14.751456), a graph network trained on vertex-model output, reached a mean correlation of 0.81 with recoil velocity in zebrafish neuromasts against 0.55 for a force-balance method. That comparison rests on 15 of 37 ablations, retained by the stability of their recoil fit, a filter under which the network's score rose as the threshold tightened. Against junctional myosin in *Xenopus* epithelium, over 126 images, median correlations were 0.39 and 0.18, rising to 0.59 on held-out images after fine-tuning on 88. Fine-tuning on myosin makes the output an estimate of myosin, which is a cause of tension and not a measurement of it.

## Differentiable mechanics

A vertex model that can be differentiated allows parameters to be fitted by gradient descent instead of search. VertAX (Pasqui et al., arXiv:2604.06896), written in JAX, treats the problem as two nested optimisations: an inner relaxation to mechanical equilibrium and an outer fit of parameters to the relaxed shape. Automatic differentiation through the relaxation, implicit differentiation at the equilibrium and equilibrium propagation recovered known cell shape factors equally well (median correlation 0.95 to 0.97 on synthetic tissues of 20 cells) and differed mainly in time and memory. Other findings from the same study limit what gradients can buy:

- Two of ten synthetic tissues were recovered by none of the estimators. In the fluid regime many shapes share one parameter set, so the inverse has no unique answer.
- Junctional tensions are ill-conditioned when fitted by matching vertex positions, because equilibrium amplifies small geometric errors along soft modes. Stopping the relaxation early, or weighting the cost by the mechanical Hessian, compensates.
- No gradient decides whether a T1 should occur. Topology changes discretely, and results depended on the starting point.
- Designs of a target shear modulus held on the tissue they were optimised on and failed on others. None of 16 stayed within 5% of target on an independently prepared tissue with the same parameters. A disordered material remembers how it was made.

The tests used 6 to 80 cells in two dimensions at quasi-static equilibrium. When the tissue proliferates, division makes the output stochastic and gradient methods give way to simulation-based inference. Amini et al. (bioRxiv 10.64898/2026.10.29.762786) showed that the usual economies are not equivalent there: a coarser time step preserved packing statistics at 2 to 6% of the cost, while stopping the simulation before proliferation and relaxation were complete produced confident, wrong posteriors. Inference for such simulators is developed in Ch. 583.

## Coupling mechanics to signalling

Mechanics and patterning influence each other in both directions. Transcription factors set where myosin accumulates, flows carry morphogens and the cells that read them, and stretch alters signalling. A minimal closed loop has a chemical variable $c$ that makes cells contract and a stretch that activates $c$:

$$\tau_c\,\dot c = -c + \alpha\,(a - \bar a), \qquad \tau_a\,\dot a_0 = -(a_0 - \bar a) - \beta c, \qquad \eta\,\dot u = K\,\partial_x(a - a_0),$$

where $a$ is cell area with resting value $\bar a$, $a_0$ its current preferred value and $u$ the displacement. Delay in the loop makes it oscillate at finite wavelength.

Boocock et al. (Nature Physics, 2021, 10.1038/s41567-020-01037-7) built a theory of this kind for waves of ERK activity in epithelial monolayers, coupling active cell tension to mechanosensitive ERK signalling. Parameters came from separate experiments on optogenetic activation and imposed stretch. The wavelength and period optimal for migration were predicted at about 20 cells and five hours, and the authors report a good fit to observed waves. Drugs that clamp ERK at either extreme abolished the density waves, so ERK is part of the instability and not a downstream reporter. That design is worth copying. Each link was measured in isolation, the loop was closed in the model, and the emergent wave was the test.

The alternative, in which a coupled model is fitted directly to the pattern it is meant to explain, cannot distinguish a mechanical instability from a chemical one of the same wavelength (Ch. 288). Independent manipulation of force and chemistry is the only route to that distinction.

## What transfers between tissues

A fitted mechanical parameter carries less than its name suggests.

- **Ratios transfer more readily than magnitudes.** Most inference fixes tension relative to the mean and time relative to an unknown friction. Absolute values require droplets, aspiration, ablation with a known drag, or an indentation measurement (Ch. 593).
- **Friction coefficients absorb their surroundings.** The value of $\eta$ fitted to a sheet on a stiff gel includes the gel, and the same cells against a vitelline membrane or yolk will have another.
- **Effective viscosity depends on timescale and amplitude.** A coefficient fitted over 30 minutes of flow combines junctional turnover, rearrangement and division, and says little about a fold that forms in five.
- **Parameters depend on the event rules.** Changing the T1 threshold or the time step shifts the fitted line tension without any change in biology.
- **Preparation history matters.** Tissues with equal parameters and different packings differ in stiffness.

The claims that have survived a change of tissue or genotype are dimensionless and geometric, such as the alignment-corrected shape criterion, or structural, such as the statement that a flow is driven from within. A mechanical model earns transfer by predicting a mutant that removes one source of force while its other parameters stay where the wild type put them.
