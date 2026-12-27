# Chapter 226 - Reaction Paths and Barriers

- [Chain-of-states methods](#chain-of-states-methods)
- [Committor analysis](#committor-analysis)
- [Sampling methods](#sampling-methods)
- [Reactive datasets](#reactive-datasets)
- [Multidimensional free-energy surfaces](#multidimensional-free-energy-surfaces)
- [Generalized reaction potentials](#generalized-reaction-potentials)

Finding a transition state means locating a first-order saddle on the potential energy surface — a maximum along one direction and a minimum along all others. In a 3N-dimensional space with $N \sim 10^5$, this is done by chain-of-states methods that discretize a path between known endpoints and relax it, or by sampling methods that harvest reactive trajectories without committing to a coordinate.

## Chain-of-states methods

**Nudged elastic band** represents the path as a chain of images connected by springs. Each image feels the true force perpendicular to the path and the spring force parallel to it, so the chain neither slides into the endpoints nor cuts corners:

$$\mathbf{F}_i = \mathbf{F}_i^{\perp} + \mathbf{F}_i^{\text{spring},\parallel}$$

Plain NEB converges to a path that straddles the saddle without any image sitting on it. **Climbing-image NEB** promotes the highest image, removing its spring forces and inverting the parallel component of the true force so that it maximizes along the path and minimizes perpendicular to it, converging to the saddle itself. CI-NEB is the default for a potential-energy barrier.

**The string method** replaces springs with periodic reparameterization: evolve images under the true perpendicular force, then redistribute them along the path at equal arclength. The growing string variant builds the path outward from both endpoints, which avoids wasting optimization on a bad initial guess.

For enzymes, the relevant variant works in free energy rather than potential energy: the **adaptive string method** evolves the string on the free-energy surface defined by a set of collective variables, with the perpendicular force obtained from restrained sampling (Zinovjev and Tuñón, *J. Phys. Chem. A* 2017, 121:9764). The machine-learned Kemp eliminase work of Ch. 225 used umbrella sampling instead, which is the more common choice when the collective variables are known in advance.

The limitation shared by all chain-of-states methods is that they require both endpoints and converge to a path in the space of the coordinates provided. A saddle reachable only by a mechanism not represented in the initial chain will not be found, which is why these methods test hypotheses rather than discover mechanisms.

## Committor analysis

The committor $p_B(\mathbf{x})$ is the probability that a trajectory launched from $\mathbf{x}$ with random Maxwell-Boltzmann velocities reaches $B$ before $A$. It is the exact reaction coordinate by construction: the transition state ensemble is the $p_B = 0.5$ isosurface.

Estimating it is expensive — tens to hundreds of short trajectories per configuration — and its use is diagnostic. Given a proposed collective variable $s$, compute $p_B$ for configurations at the putative barrier top in $s$. If the resulting histogram peaks at 0.5, $s$ captures the reaction coordinate; if it is bimodal at 0 and 1, configurations at the top of the free-energy profile in $s$ are not transition states, and the barrier in $s$ is a projection artefact.

This is the only rigorous test of a reaction coordinate, and it is reported far less often than free-energy profiles are published.

```python
"""Committor analysis as a reaction-coordinate test.

A bimodal committor histogram at the putative barrier top means the collective
variable is not the reaction coordinate, and the free-energy barrier along it
is a projection artefact.
"""
import numpy as np


def committor_estimate(launch_configurations, run_trajectory, n_shots=50, rng=None):
    """run_trajectory(config, seed) -> 'A', 'B' or None (neither basin reached).

    Returns per-configuration p_B and the fraction of inconclusive shots.
    """
    rng = np.random.default_rng() if rng is None else rng
    p_b, inconclusive = [], []
    for cfg in launch_configurations:
        outcomes = [run_trajectory(cfg, int(rng.integers(2**31))) for _ in range(n_shots)]
        reached = [o for o in outcomes if o in ("A", "B")]
        p_b.append(sum(o == "B" for o in reached) / len(reached) if reached else np.nan)
        inconclusive.append(1.0 - len(reached) / n_shots)
    return np.array(p_b), np.array(inconclusive)


def committor_histogram_test(p_b, bins=10):
    """Peaked at 0.5 -> good coordinate. Bimodal at 0 and 1 -> projection artefact.

    Reports the fraction of launches in the central bin against the two extremes.
    """
    p = np.asarray(p_b, float)
    p = p[~np.isnan(p)]
    hist, edges = np.histogram(p, bins=bins, range=(0.0, 1.0), density=True)
    centre = hist[bins // 2 - 1: bins // 2 + 1].mean()
    extremes = (hist[0] + hist[-1]) / 2.0
    return {
        "mean_p_b": float(p.mean()),
        "central_density": float(centre),
        "extreme_density": float(extremes),
        "verdict": "coordinate captures the barrier" if centre > extremes
                   else "bimodal: barrier is a projection artefact",
        "histogram": hist.tolist(),
        "edges": edges.tolist(),
    }
```

## Sampling methods

**Transition path sampling** harvests an ensemble of reactive trajectories by shooting: take an existing reactive path, perturb the velocities at a randomly chosen point, integrate forward and backward, and accept the new path if it still connects the basins. The result is an unbiased sample of reactive paths requiring no reaction coordinate, only basin definitions. It is the correct method when the mechanism is unknown, and committor analysis on the harvested paths identifies which degrees of freedom control the crossing.

**Metadynamics for reactions** biases along chosen collective variables — bond distances, coordination numbers, differences of bond orders — and recovers the free-energy surface from the deposited bias. On-the-fly probability enhanced sampling (OPES) and its flooding variant extract rates rather than barrier heights alone. The requirement is a collective variable that distinguishes reactant from product and does not omit a slow orthogonal degree of freedom; the omitted-coordinate failure produces hysteresis between forward and backward profiles.

**Learned collective variables** address exactly that. Graph neural networks trained on reactive trajectory data produce CVs that outperform hand-chosen bond-distance combinations, and transition-path-sampling-based active learning of machine-learned potentials combines the two: harvest paths, train the potential on them, use the potential to harvest more (arXiv:2605.03737).

## Reactive datasets

Training a reactive potential requires configurations along reaction paths, which no equilibrium dataset contains.

**Transition1x** is the reference organic reactive dataset: about 9.6 million DFT energy and force calculations over roughly 10,000 organic reactions — 11,961 attempted, 10,073 converged — at $\omega$B97x/6-31G(d), harvested from the intermediate iterations of IDPP, NEB and CI-NEB calculations rather than only the converged paths (Schreiner et al., arXiv:2207.12858). Harvesting the optimization trajectory is the design insight: the discarded intermediate geometries are off-path reactive configurations, which is precisely the coverage a reactive potential needs and which converged paths do not provide.

Cross-dataset transfer is reported for PaiNN: trained on Transition1x and tested on QM9x gives 0.074 eV energy MAE and 0.038 eV/Å force MAE.

**Generative transition-state prediction** sidesteps path optimization. OA-ReactDiff is an object-aware SE(3)-equivariant diffusion model that generates the transition state given reactant and product for elementary reactions (Duan et al., arXiv:2304.06174; *Nat. Comput. Sci.* 2023). React-OT replaces the stochastic sampling with a deterministic optimal-transport map, giving single-shot transition-state generation (Duan et al., *Nat. Mach. Intell.* 2025, doi 10.1038/s42256-025-01010-0); its headline accuracy claims were not verifiable for this chapter. Distance-geometry flow matching is a more recent entry (arXiv:2511.17229).

The caveat for this entire class is uniform and important: every model above is trained on small gas-phase organic reactions, and none has been shown to transfer to enzymatic transition states. An enzymatic TS sits in a charged, polarized, solvated environment with a protein-imposed geometry, which is outside the training distribution in every dimension. ZymPro is the first enzyme-specific entry in this direction (arXiv:2612.34323), with figures unverified.

## Multidimensional free-energy surfaces

Many enzyme mechanisms are genuinely two-dimensional: a proton transfer coupled to a bond formation, or a nucleophilic attack coupled to leaving-group departure. Projecting onto one coordinate produces a barrier whose height depends on where in the orthogonal coordinate the path crosses, and a concerted-versus-stepwise distinction that only a two-dimensional surface can resolve.

The cost scales badly — a 2D surface at 40 × 40 windows is 1,600 umbrella calculations — which is the practical reason ML potentials matter for mechanism rather than only for speed. The PETase result in Ch. 225, finding two steps through tetrahedral intermediates against concerted QM/MM pictures, is an example of a mechanistic conclusion that required sampling a surface rather than optimizing a path.

```python
"""Two-dimensional free-energy surface from umbrella sampling, with a check for
hysteresis along each coordinate.

Hysteresis between forward and reverse profiles along one coordinate indicates
a slow orthogonal degree of freedom the CV set omits.
"""
import numpy as np


def wham_2d(samples, centres, force_constants, kT=0.593, bins=(60, 60), max_iter=20000, tol=1e-8):
    """samples: list of (n_i, 2) arrays per window. centres: (n_windows, 2).
    force_constants: (n_windows, 2) in kcal/mol per unit^2."""
    allx = np.concatenate(samples)
    edges = [np.linspace(allx[:, d].min(), allx[:, d].max(), bins[d] + 1) for d in (0, 1)]
    grid = np.meshgrid(*[0.5 * (e[:-1] + e[1:]) for e in edges], indexing="ij")
    flat = np.stack([g.ravel() for g in grid], axis=1)

    hist = np.stack([
        np.histogram2d(s[:, 0], s[:, 1], bins=edges)[0].ravel() for s in samples
    ]).astype(float)
    n_k = hist.sum(axis=1)

    bias = np.stack([
        0.5 * (k[0] * (flat[:, 0] - c[0]) ** 2 + k[1] * (flat[:, 1] - c[1]) ** 2)
        for c, k in zip(centres, force_constants)
    ])

    f_k = np.zeros(len(samples))
    p = np.zeros(flat.shape[0])
    for _ in range(max_iter):
        denom = np.sum(n_k[:, None] * np.exp((f_k[:, None] - bias) / kT), axis=0)
        p = hist.sum(axis=0) / np.where(denom > 0, denom, np.inf)
        new = -kT * np.log(np.sum(p[None, :] * np.exp(-bias / kT), axis=1))
        new -= new[0]
        if np.max(np.abs(new - f_k)) < tol:
            f_k = new
            break
        f_k = new

    with np.errstate(divide="ignore", invalid="ignore"):
        pmf = -kT * np.log(p)
    pmf = pmf.reshape(bins) - np.nanmin(pmf)
    return [0.5 * (e[:-1] + e[1:]) for e in edges], pmf


def hysteresis_along_coordinate(pmf_forward, pmf_reverse):
    """Maximum discrepancy between profiles obtained pulling in each direction."""
    a = np.asarray(pmf_forward, float)
    b = np.asarray(pmf_reverse, float)
    a, b = a - np.nanmin(a), b - np.nanmin(b)
    return float(np.nanmax(np.abs(a - b)))
```

## Generalized reaction potentials

The direction of travel is a single potential covering reactive chemistry broadly enough that a new mechanism needs no new training. The whole-system work of Ch. 225 is the strongest demonstration so far, achieving a force $R^2$ of 0.9998 against the reference level on chorismate mutase clusters and running reactions at 54,000 atoms.

What remains unresolved is the boundary between covered and uncovered chemistry, and the failure mode documented in Ch. 225 — distorted bonding rather than a large energy error — means that boundary cannot be detected from the energy. Committee uncertainty on forces is the available in-flight detector, and a reactive campaign without one is not instrumented.
