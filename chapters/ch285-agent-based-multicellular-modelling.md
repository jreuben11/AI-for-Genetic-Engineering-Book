# Chapter 285 - Agent-Based Multicellular Modelling

- [The formalism families](#the-formalism-families)
- [PhysiCell over BioFVM](#physicell-over-biofvm)
- [CompuCell3D and Morpheus](#compucell3d-and-morpheus)
- [What the data constrain](#what-the-data-constrain)
- [Choosing a formalism](#choosing-a-formalism)

An agent-based multicellular model gives every cell its own state and its own update rule, and lets tissue-scale behaviour come out of local interaction rather than out of a constitutive law written at the tissue scale (Ch. 587). The step from the single-cell models of Part XXXIII to a tissue is not a step in complexity of the cell: most agent-based tissue models carry a far cruder cell than a whole-cell model does. It is a step in what the model is for. A whole-cell model asks what one cell does given its genome; a tissue model asks what geometry, mechanics and diffusive coupling do to a population whose individual behaviour is already stipulated.

That reframing sets the identifiability problem for the whole of Part XXXIV. The mechanical parameters of a cell-based model — adhesion energies, repulsion stiffnesses, friction coefficients — are rarely measured in the tissue being modelled. They are chosen so that the simulated tissue looks like the imaged one. A model fit that way can reproduce the target morphology and still be wrong about which mechanism produced it, because several mechanical parameterizations and often several formalisms produce the same coarse morphology. What the imaging data constrain is usually a few aggregate observables (cell counts over time, layer thickness, a front velocity, a sorting index); what the model carries is tens of parameters. The chapters that follow name, for each class of tissue model, which of its parameters the usual data can pin down.

## The formalism families

Cell-based models differ in how a cell occupies space, and that choice propagates into everything else: what a force means, what division does, what the computational cost is.

**Lattice-based, cellular Potts (CPM/GGH).** A cell is a set of lattice sites sharing an index. Dynamics are a Metropolis walk over site-index copy attempts under a Hamiltonian with adhesion terms $J(\tau_\sigma,\tau_{\sigma'})$ between cell types and volume/surface constraints:

$$H = \sum_{\langle i,j\rangle} J\!\left(\tau_{\sigma(i)},\tau_{\sigma(j)}\right)\left[1-\delta_{\sigma(i)\sigma(j)}\right] + \lambda_V\sum_\sigma \left(V_\sigma - V_\sigma^{\text{target}}\right)^2$$

Cell shape is free, so the formalism handles deformation, engulfment and sorting naturally. The cost is that the Metropolis temperature and the lattice spacing both enter the physics: fluctuation amplitude is not a measured quantity, and membrane fluctuations at a 0.25 µm lattice are not the same model as at 1 µm. CompuCell3D is the reference implementation.

**Center-based.** A cell is a point with a radius; interaction is a pairwise potential truncated at a few radii, and motion is overdamped. This is the cheapest formalism that still represents individual cells in continuous space, and it is what PhysiCell uses. Cell shape is not represented at all, so anything that depends on shape — apical constriction, columnar epithelium, lumen formation — is outside it without extension.

**Vertex and apical-surface models.** A cell is a polygon (2D) or polyhedron (3D) whose vertices are the degrees of freedom, shared between neighbours, with energy terms for area, perimeter and line tension. Built for confluent epithelia, where there is no free space and cell-cell junctions are the mechanical object. Topological transitions (T1 neighbour exchange, T2 extrusion) have to be handled explicitly and their thresholds are model parameters with no direct measurement. Chapter 288 uses this family for jamming.

**Subcellular element models (SEM).** A cell is a cloud of elements, each a point interacting with elements inside the same cell through an intracellular potential and with elements of other cells through an adhesive-repulsive one. For element $\alpha_i$ in cell $\alpha$,

$$\frac{d\mathbf{Y}^\alpha_i}{dt} = -\nabla_{\alpha_i}\!\!\sum_{\beta_j \in I} V_{\text{ele}}\!\left(\mathbf{Y}^\alpha_i - \mathbf{Y}^\beta_j\right) - \nabla_{\alpha_i} V_{\text{ext}}\!\left(\mathbf{Y}^\alpha_i\right)$$

with $I$ the neighbours inside a cutoff and $V_{\text{ext}}$ external adhesion such as a basement membrane. Shape and rheology emerge rather than being imposed, which is the point: Sandersius and Newman used SEM to get cell rheology (Ch. 593) out of element mechanics. The cost is that one biological cell is tens to hundreds of force sites, which is why Chapter 287 is about making this class run at all.

**Off-lattice spheroid and ellipsoid models.** Intermediate between center-based and SEM: a cell is a deformable spheroid or ellipsoid with a few shape degrees of freedom. `ya||a` (Germann, Marin-Riera and Sharpe) is the GPU-native example.

## PhysiCell over BioFVM

PhysiCell is the center-based framework that most multicellular work in this track builds on, and its architecture is worth reading as a design rather than as a tool. It separates three things that earlier frameworks fused.

*Diffusive transport* is BioFVM: a finite-volume solver for several diffusing substrates on a regular mesh, with cells acting as point sources and sinks. Substrate transport is solved with operator splitting (Ch. 267) on its own time step, typically 0.01 min.

*Mechanics* is the center-based potential on its own time step, typically 0.1 min, with cell-cell forces found through an interaction-distance neighbour list.

*Phenotype* is a per-cell state machine on a much longer step, typically 6 min: cycle phase, volume targets, death model, secretion and uptake rates, motility bias. The three-step hierarchy is the model's multiscale structure, and it is the place where numerical choices leak into predictions: the phenotype step size sets how finely a cell can respond to its environment, and a 6-min step is a smoothing filter on any signalling faster than that.

What made PhysiCell broadly usable was not the solver but the *cell behaviour grammar* (Johnson et al.): a declarative table of rules of the form `<signal> increases/decreases <behavior> with half-max h and Hill exponent n`, drawn from a dictionary of available signals (substrate concentrations, contact with a given cell type, pressure, damage) and behaviours (secretion rate, migration speed, cycle entry, apoptosis rate). A model becomes a CSV of rules plus an XML configuration, with no C++. This is what makes PhysiCell models machine-writable; the model-building agents of Ch. 292 depend on a declarative interface of this kind, in their case MorpheusML.

```python
# Center-based mechanics step, PhysiCell-style potentials, JAX with a uniform
# bin grid. Overdamped: dx/dt = sum of pairwise forces / drag. The adhesion and
# repulsion forms are the ones PhysiCell uses: both vanish smoothly at their
# own cutoff, repulsion at contact (R_i + R_j), adhesion at an interaction
# distance set by a multiple of the radius.
import jax
import jax.numpy as jnp
from functools import partial


def _pair_force(dx, Ri, Rj, c_cca, c_ccr, adh_mult):
    """Force on cell i from cell j. dx = x_i - x_j."""
    d = jnp.sqrt(jnp.sum(dx * dx) + 1e-12)
    u = dx / d
    Rsum = Ri + Rj
    Radh = adh_mult * Rsum

    # Repulsion: (1 - d/Rsum)^2, outward, only while overlapping.
    rep = c_ccr * jnp.square(jnp.maximum(0.0, 1.0 - d / Rsum))
    # Adhesion: (1 - d/Radh)^2, inward, out to the interaction distance.
    adh = c_cca * jnp.square(jnp.maximum(0.0, 1.0 - d / Radh))
    return u * (rep - adh)


@partial(jax.jit, static_argnames=("n_bins", "max_per_bin"))
def mechanics_step(x, R, params, box, n_bins, max_per_bin, dt):
    """One explicit Euler mechanics step for N cells in a cubic box.

    x: (N, 3) centres. R: (N,) radii. box: side length. Bins are cubic with
    side >= the largest interaction distance, so a cell interacts only with
    its own bin and the 26 neighbours.
    """
    c_cca, c_ccr, adh_mult, drag = params
    N = x.shape[0]
    h = box / n_bins

    # --- bin assignment: (n_bins^3, max_per_bin) table of cell indices ---
    ijk = jnp.clip((x / h).astype(jnp.int32), 0, n_bins - 1)
    flat = (ijk[:, 0] * n_bins + ijk[:, 1]) * n_bins + ijk[:, 2]
    order = jnp.argsort(flat)
    sorted_bin = flat[order]
    # rank of each cell within its bin
    rank = jnp.arange(N) - jnp.searchsorted(sorted_bin, sorted_bin, side="left")
    table = jnp.full((n_bins**3, max_per_bin), N, dtype=jnp.int32)  # N = empty
    keep = rank < max_per_bin
    table = table.at[sorted_bin, jnp.minimum(rank, max_per_bin - 1)].set(
        jnp.where(keep, order, N)
    )

    # padded position/radius arrays so index N is a harmless far-away ghost
    xp = jnp.concatenate([x, jnp.full((1, 3), 1e6)])
    Rp = jnp.concatenate([R, jnp.zeros(1)])

    offs = jnp.stack(
        jnp.meshgrid(*[jnp.arange(-1, 2)] * 3, indexing="ij"), axis=-1
    ).reshape(-1, 3)  # (27, 3)

    def force_on(i):
        ci = jnp.clip((xp[i] / h).astype(jnp.int32), 0, n_bins - 1)
        nb = jnp.clip(ci + offs, 0, n_bins - 1)             # (27, 3)
        nbf = (nb[:, 0] * n_bins + nb[:, 1]) * n_bins + nb[:, 2]
        cand = table[nbf].reshape(-1)                        # (27*max_per_bin,)

        def one(j):
            same = j == i
            f = _pair_force(
                xp[i] - xp[j], Rp[i], Rp[j], c_cca, c_ccr, adh_mult
            )
            return jnp.where(same, 0.0, 1.0) * f

        return jnp.sum(jax.vmap(one)(cand), axis=0)

    F = jax.vmap(force_on)(jnp.arange(N))
    return x + dt * F / drag
```

The explicit Euler step is what PhysiCell itself uses, and it is stable only because the potentials are soft and the step is small relative to $\text{drag}/c_{ccr}$. Raising the repulsion stiffness without shrinking `dt` produces cells that fly apart, which is a numerical artefact that is easy to mistake for a mechanical instability in the tissue.

## CompuCell3D and Morpheus

CompuCell3D is the long-standing CPM platform: a C++ core with a Python steppable interface, SBML (Ch. 268) import for intracellular reaction networks through libRoadRunner, and a plugin architecture for Hamiltonian terms. Models are written as CC3DML plus Python, which means a CompuCell3D model is a program and its behaviour depends on the order in which steppables run.

Morpheus takes the opposite position: an entire model — domain, time, cell types, CPM dynamics, ODEs, PDEs, and the output analysis — is one declarative XML file (MorpheusML) validated against a schema. Nothing is compiled, nothing is scripted. The file can be reopened in a GUI with interactive model graphs and parameter dialogues, and SBML modules can be imported into it. The practical consequence is that a Morpheus model is inspectable without reading code, and that every revision of a model is a short validated file. That property is why Chapter 292's autonomous agents work with Morpheus rather than with a scripted framework.

Both support CPM with a reaction-diffusion field and an intracellular network, so the choice between them is mostly about whether a model should be a document or a program. A document is easier to audit, diff and generate; a program is easier to extend with mechanics the framework does not have.

```rust
// CPM copy attempt for one site, as the inner loop of a Metropolis sweep.
// Rust because this is called ~V times per Monte Carlo step and dominates
// CompuCell3D-class runtimes. Only the adhesion and volume terms are shown;
// surface, chemotaxis and other plugins add their own delta to dh.
#[inline]
fn delta_h(
    labels: &[u32],          // lattice, flat index
    types: &[u8],            // cell index -> type
    volumes: &[i32],         // cell index -> current volume
    target_v: &[i32],        // cell index -> target volume
    j_table: &[f64],         // type x type adhesion matrix, n_types wide
    n_types: usize,
    lambda_v: f64,
    site: usize,             // target site (the one that may change)
    source_label: u32,       // label attempting to copy in
    neighbours: &[usize],    // precomputed neighbour offsets of `site`
) -> f64 {
    let target_label = labels[site];
    if target_label == source_label {
        return f64::INFINITY; // no-op copy; caller skips
    }

    // --- adhesion: energy of `site` before and after, summed over neighbours
    let t_old = types[target_label as usize] as usize;
    let t_new = types[source_label as usize] as usize;
    let mut d_adh = 0.0;
    for &nb in neighbours {
        let nl = labels[nb];
        let tn = types[nl as usize] as usize;
        // contact contributes only between *different* labels
        let before = if nl != target_label { j_table[t_old * n_types + tn] } else { 0.0 };
        let after = if nl != source_label { j_table[t_new * n_types + tn] } else { 0.0 };
        d_adh += after - before;
    }

    // --- volume constraint: source gains one site, target loses one
    let mut d_vol = 0.0;
    if source_label != 0 {
        let s = source_label as usize;
        let dv_before = (volumes[s] - target_v[s]) as f64;
        d_vol += lambda_v * ((dv_before + 1.0).powi(2) - dv_before.powi(2));
    }
    if target_label != 0 {
        let t = target_label as usize;
        let dv_before = (volumes[t] - target_v[t]) as f64;
        d_vol += lambda_v * ((dv_before - 1.0).powi(2) - dv_before.powi(2));
    }

    d_adh + d_vol
}

/// Metropolis acceptance at fluctuation amplitude `temperature`.
#[inline]
fn accept(dh: f64, temperature: f64, uniform: f64) -> bool {
    dh <= 0.0 || uniform < (-dh / temperature).exp()
}
```

Label 0 is medium, which has no volume constraint and unbounded volume; forgetting that special case is the standard CPM implementation bug, and it shows up as medium being slowly squeezed out of the domain.

## What the data constrain

Three parameters recur across every formalism and none of them is measured in most published models.

*Adhesion.* In CPM it is an energy per unit contact area between type pairs; in center-based models a coefficient on an attractive potential; in vertex models a line tension. These are not the same quantity and there is no conversion between them. What imaging constrains is a sorting outcome or a contact-angle distribution, which fixes at most the *ordering* and rough ratios of the $J$ values, not their absolute scale — and in CPM the absolute scale only matters relative to the fluctuation temperature, so one of the two is redundant.

*Fluctuation amplitude.* The CPM temperature has no biological referent. It is usually tuned until cell boundaries fluctuate as much as they appear to in imaging, which conflates real membrane dynamics with lattice discretization. A model whose conclusion depends on the temperature is reporting a property of the Monte Carlo scheme.

*Cutoff and interaction distance.* The center-based adhesion multiplier (`adh_mult` above) sets how far a cell feels its neighbours, and it changes both the effective tissue stiffness and the cost of the neighbour search. It is commonly set to a round number.

Beyond these, phenotype parameters fare better: cycle phase durations, death rates, secretion and uptake rates and oxygen consumption can be measured, and when they are, they anchor the model. The usual pattern in a fitted tissue model is therefore a well-constrained phenotype layer sitting on a mechanics layer that the data do not identify, and conclusions should be read with that split in mind. Uncertainty quantification for PhysiCell exists (UQ-PhysiCell) and makes the split visible rather than removing it; a parameter with a flat marginal posterior is being reported as unidentified, not as unimportant.

## Choosing a formalism

The honest answer is that for coarse tissue-scale outcomes the choice often does not matter, and that this is an empirical finding rather than an assumption. Osborne, Fletcher, Pitt-Francis, Maini and Gavaghan compared five cell-based paradigms across four exemplar simulations — adhesion; proliferation, death and differentiation; short-range signalling; long-range signalling — and found tissue-level behaviour qualitatively the same outside a few edge cases where a paradigm produced artefacts. A 2026 community benchmark initiative went further and ran shared unit tests across BioDynaMo, Chaste, PhysiCell, TiSim and CompuTiX: a point-sink diffusion problem in a 60 µm box, a single cell pushed by a force, two cells overlapping and relaxing, a four-phase 18-hour cell cycle, and growth of a 2D monolayer against the Brú data. Agreement was close where the physics is unambiguous and the differences were traceable to numerics and to model assumptions rather than to bugs: steady-state midpoint concentrations averaged 9.415 µM across tools with Chaste highest at 9.56 µM and CompuTiX lowest at 9.13 µM, attributable to the diffusion schemes; the single-cell push gave the same 10 µm/s instantaneous velocity in every tool; the two-cell relaxation diverged because the contact models differ, with TiSim reaching 0.62 cell diameters of overlap under a sustained external force; cell-cycle growth curves were qualitatively similar, with TiSim's dumbbell-shaped M phase the most divergent. Most of these comparisons remain qualitative, and the initiative presents itself as a minimal first step rather than a validation suite.

Read together, those results say that formalism choice should be driven by what the question needs represented, not by a belief that one formalism is more faithful.

- If cell shape, engulfment or deformation under confinement carries the mechanism: CPM or SEM.
- If the tissue is a confluent epithelium whose junctions are the mechanism: vertex.
- If the mechanism is division, death, signalling and chemotaxis in a population of $10^4$–$10^6$ cells, and shape is incidental: center-based, because it is one to two orders of magnitude cheaper per cell.
- If the mechanism is intracellular and the tissue is context: center-based with a logical or ODE model inside each agent (Ch. 286).
- If the mechanism is cell rheology itself: SEM, and budget for Chapter 287.

Robustness of a conclusion to the choice of paradigm remains the unanswered question that Fletcher and Osborne raise as their seventh challenge (Ch. 286), and it matters most exactly where these models are starting to be used for clinical prediction.

Running any of these formalisms at whole-embryo scale, with initial and boundary conditions taken from imaging rather than assumed, is treated in Ch. 575.
