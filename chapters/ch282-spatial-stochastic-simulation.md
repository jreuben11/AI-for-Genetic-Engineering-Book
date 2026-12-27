# Chapter 282 - Spatial Stochastic Simulation

- [The RDME and its discretization constraint](#the-rdme-and-its-discretization-constraint)
- [Algorithms](#algorithms)
- [Particle methods](#particle-methods)
- [Crowding and localization](#crowding-and-localization)
- [GPU and distributed implementation](#gpu-and-distributed-implementation)
- [Validating a spatial stochastic simulation](#validating-a-spatial-stochastic-simulation)

The methods introduced in Ch. 250 — the reaction–diffusion master equation and particle-based Brownian dynamics — are the computational substrate of every spatially resolved whole-cell model. This chapter is their implementation: the discretization constraints that determine whether a simulation means anything, the algorithms that make them tractable, and the GPU and distributed strategies that put a whole cell within reach.

## The RDME and its discretization constraint

Space is divided into voxels of side $h$. Diffusion is a first-order hop to each of the six neighbours at rate $D/h^2$; reactions fire within a voxel with propensities scaled by the voxel volume. The resulting system is a chemical master equation over an extended state space, simulated by the same machinery.

The voxel size is constrained from both directions and the window can be empty.

**Lower bound.** As $h \to 0$ the probability of two molecules occupying the same voxel falls faster than the bimolecular propensity $\propto h^{-3}$ rises, and in three dimensions bimolecular reactions vanish in the limit (Isaacson). The practical floor is that $h$ must exceed the Smoluchowski reaction radius by a factor of several.

**Upper bound.** $h$ must be small enough that a voxel is well-mixed on the reaction timescale, which requires $h \ll \sqrt{D/k}$ for the fastest relevant reaction, and small enough to resolve the geometry the model is about.

**Time step.** For a fixed-step implementation, the step must satisfy a displacement condition: the root-mean-square displacement $\sqrt{2 D \Delta t}$ of the fastest tracked species within one step must stay below the voxel width, or a molecule hops past its neighbour and the diffusion operator is wrong. The autotroph model of Ch. 280 sets this explicitly — a 20 nm voxel with an 8 µs step, with the step chosen so the RMS displacement of the fastest tracked enzyme stays sub-voxel.

```python
import numpy as np

AVOGADRO = 6.02214076e23


def rdme_discretization_window(reaction_radius_nm, D_max_um2_s, k_fast_per_s,
                               feature_nm, safety=3.0):
    """Admissible voxel sizes and the implied time step.

    Returns the lower bound (bimolecular reactions are lost below it), the upper
    bounds from well-mixedness and geometry, and the step satisfying the
    sub-voxel displacement condition at the chosen h.
    """
    h_lo = safety * reaction_radius_nm                       # nm
    h_mix = 1e3 * np.sqrt(D_max_um2_s / k_fast_per_s)        # um -> nm
    h_geom = feature_nm / 2.0
    h_hi = min(h_mix, h_geom)
    if h_lo >= h_hi:
        raise ValueError(
            f"No admissible voxel size: lower bound {h_lo:.1f} nm exceeds upper "
            f"bound {h_hi:.1f} nm (mixing {h_mix:.1f}, geometry {h_geom:.1f}). "
            "The system is reaction-limited at molecular scale: use a particle method."
        )
    h = np.sqrt(h_lo * h_hi)                                  # geometric mean
    dt = (h * 1e-3) ** 2 / (2.0 * D_max_um2_s) * 1e-6         # s, sub-voxel RMS
    return {"h_nm": float(h), "h_bounds_nm": (float(h_lo), float(h_hi)),
            "dt_s": float(dt)}


def voxel_propensity(k_macro_M_s, h_nm, order=2):
    """Convert a macroscopic rate constant to a per-voxel stochastic propensity.
    Second order: k_stoch = k_macro / (N_A * V_voxel); the volume enters, so the
    propensity is voxel-size dependent and must be recomputed if h changes."""
    V_litres = (h_nm * 1e-7) ** 3 * 1e-3 * 1e3   # nm^3 -> cm^3 -> L
    if order == 1:
        return k_macro_M_s
    return k_macro_M_s / (AVOGADRO * V_litres) ** (order - 1)
```

Raising the exception rather than returning a compromise voxel size is the point: when the window is empty, the RDME is not applicable and no choice of $h$ makes it so.

## Algorithms

**Next-subvolume method.** The standard RDME accelerator: a priority queue over subvolumes, each with its own next-event time, with only the affected subvolumes' times recomputed after an event. Reduces per-event cost from linear in the number of voxels to logarithmic, which is what makes a $10^5$-voxel lattice tractable.

**Operator splitting on the lattice.** Alternate a diffusion sub-step with a reaction sub-step (Ch. 267). This is how GPU implementations achieve throughput: diffusion becomes a stencil operation over the whole lattice, which is perfectly parallel, and reactions become an independent per-voxel stochastic update, which is also perfectly parallel. Lattice Microbes is built this way. The cost is the splitting error, which is $O(\Delta t^2)$ for Lie and $O(\Delta t^3)$ for Strang splitting and is largest where reaction and diffusion are strongly coupled.

**Convergent RDME variants.** Formulations that add the missing short-range kinetics explicitly, so that the bimolecular rate converges as $h \to 0$ rather than vanishing. These remove the lower bound at the cost of additional per-voxel work, and they matter when the geometry demands a voxel finer than the reaction radius permits.

**Hybrid partitioning.** Abundant species as a continuous field solved by PDE, scarce species as particles or lattice occupancies. The partition must be dynamic, and species crossing the threshold are the error source (Ch. 267).

## Particle methods

**Brownian dynamics** (Smoldyn, ReaDDy) propagates each molecule by $\Delta x \sim \mathcal{N}(0, 2D\Delta t)$ and reacts pairs within a binding radius calibrated so that the macroscopic rate is reproduced. The calibration depends on $\Delta t$: the binding radius that gives the correct rate at one step size gives the wrong rate at another, so the step and the radius are not independent parameters. Cost scales with molecule count and with the neighbour search, which is where the implementation effort goes — cell lists or a spatial hash, rebuilt at a frequency tied to the displacement per step.

**Green's-function reaction dynamics** (eGFRD) is exact for the Smoluchowski model: it decomposes the system into protective domains containing one or two particles, within which the Green's function is known analytically, and takes exact jumps to the next domain-exit or reaction event. Cost per event is independent of the time step, so at low density it vastly outperforms Brownian dynamics; at high density the domains shrink and the method degrades, which is the opposite scaling.

**Mesh-based particle methods** (MCell) ray-march particles against triangulated surfaces, which is what makes membrane geometry and surface reactions tractable. For a model whose question is about a membrane — receptor clustering, synaptic transmission, a transporter's local environment — this is the correct representation and a voxel lattice is not.

| Method | Cost driver | Best regime |
|---|---|---|
| RDME (next-subvolume) | Events, voxels | Many species, whole-cell, moderate copy numbers |
| RDME (split, GPU) | Lattice size × steps | Whole-cell with geometry, high throughput |
| Brownian dynamics | Particles × steps | Moderate density, single-molecule trajectories needed |
| eGFRD | Events | Low density, exact kinetics required |
| MCell | Particles × surface complexity | Membrane and surface geometry dominant |

## Crowding and localization

Crowding enters spatial simulation in three distinguishable ways, and conflating them is a common error.

**As a reduced diffusion coefficient.** The cheapest treatment: use *in vivo*-measured or crowding-corrected coefficients (Ch. 278) and otherwise simulate in dilute geometry. Adequate when crowding is homogeneous and the question is not about crowding.

**As excluded volume from explicit structures.** Representing ribosomes, the nucleoid and large complexes as occupied voxels or as particles, so that other species are geometrically excluded. This is what the whole-cell models do, and it captures the spatial *heterogeneity* of crowding — a nucleoid that excludes ribosomes produces a different distribution than a uniform correction.

**As explicit crowder particles.** Full representation, required only when the question is about crowding's effect on a specific association equilibrium.

Localization effects follow from the same geometry. A carboxysome concentrates RuBisCO and its substrate, so the local reaction rate differs from the cell average; a thylakoid separates the light reactions from the cytosolic Calvin–Benson enzymes, so the coupling between them is diffusion-limited. Both are properties of the segmented geometry rather than of the kinetics, which is why cryo-ET resolution bounds what a spatial model can say.

## GPU and distributed implementation

The split RDME maps onto a GPU naturally: diffusion is a stencil, reactions are per-voxel. The engineering constraints that determine throughput:

**Memory layout.** Species-major versus voxel-major changes coalescing behaviour by a large factor. Occupancy per voxel is typically bounded to a small maximum so that the lattice can be a dense array rather than a list per voxel, which trades memory for access pattern and imposes a hard cap on local concentration that must be checked against the model.

**Random number generation.** One stream per voxel or per thread, with a counter-based generator so that streams are reproducible and independent without storing state.

**Boundary handling.** Site types (cytosol, membrane, extracellular) are per-voxel attributes consulted on every hop, so the lookup is in the inner loop.

**Multi-GPU partitioning.** Domain decomposition with halo exchange. The *syn3A* cell-cycle simulation of Ch. 280 took a different and simpler route — partitioning by *process* rather than by space, with one GPU on DNA replication and one on everything else — which avoids halo exchange entirely at the cost of load imbalance.

The realistic throughput figures from those models: roughly 80 wall-clock hours on one A100 for two simulated hours of a 64³-voxel cell with 15 spatially resolved gene products, and six days on two GPUs for one 105-minute cell cycle of a minimal cell. Spatial stochastic whole-cell simulation is a days-to-weeks activity per condition, which bounds replicate counts to single digits and makes experimental design — which conditions, which comparisons — the binding constraint rather than the physics.

## Validating a spatial stochastic simulation

**Convergence in the discretization.** Halve $h$ (within the admissible window) and halve $\Delta t$; the statistics of interest should converge. If they do not, the result is a property of the discretization.

**The well-mixed limit.** With diffusion made fast, the spatial simulation must reproduce the matched well-mixed CME. This is the single most effective correctness test, it is cheap, and it catches propensity-conversion errors — the factor relating macroscopic rate constants to per-voxel propensities is volume-dependent and is the most common implementation bug.

**A matched non-spatial control.** Beyond correctness, running the equivalently parameterized well-mixed model is what licenses any claim that space matters. The autotroph result of Ch. 280 — that spatial RNA-polymerase diffusion amplifies transcriptional noise which post-translational regulation then buffers — exists only because both models were run with the same parameters up to the diffusion correction.

**Conservation.** Total molecule counts of conserved moieties, tracked over the trajectory.

**Replicate adequacy.** With three replicates, report the replicate values rather than a standard error, and restrict claims to effects larger than the between-replicate spread.
