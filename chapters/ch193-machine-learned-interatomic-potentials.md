# Chapter 193 - Machine-Learned Interatomic Potentials

- [The decomposition and its constraints](#the-decomposition-and-its-constraints)
- [Descriptor-based potentials](#descriptor-based-potentials)
- [Message passing and equivariance](#message-passing-and-equivariance)
- [Training](#training)
- [Validating a fit](#validating-a-fit)

A machine-learned interatomic potential (MLIP) fits the Born–Oppenheimer potential-energy surface directly, replacing a quantum calculation costing $O(N^3)$–$O(N^7)$ (Ch. 192) with a function evaluation that is linear in the number of atoms. The target accuracy — roughly 1 meV atom⁻¹ in energy and 50 meV Å⁻¹ in force against the reference — is now routinely met in-distribution, and the interesting questions are about transferability (Ch. 195) rather than about fitting.

## The decomposition and its constraints

Every MLIP writes the total energy as a sum of atomic contributions depending on a local environment within a cutoff $r_c$:

$$E = \sum_{i=1}^{N} E_i\big(\{\mathbf{r}_{ij} : r_{ij} < r_c\}\big), \qquad \mathbf{F}_i = -\frac{\partial E}{\partial \mathbf{r}_i}$$

This yields linear scaling and trivial parallelism, and it imposes the model's one structural limitation: anything beyond $r_c$ is invisible. Long-range electrostatics, charge transfer between distant fragments, and dispersion past the cutoff must be added explicitly (Ch. 194), not learned.

The physical symmetries are hard constraints, not regularizers:

- **Translation invariance** — use relative vectors only.
- **Permutation invariance** of identical atoms — sum or otherwise symmetrize over neighbours.
- **Rotation**: the energy is invariant, forces are equivariant (rotating the input rotates the forces), and the stress is a rank-2 equivariant tensor.
- **Energy conservation**: obtaining forces as the analytic gradient of the predicted energy guarantees a conservative field. Models that predict forces from a separate head are not conservative, and the error shows up as steady energy drift in NVE dynamics and as a spurious thermostat load in NVT. The speed gain is real; so is the failure, and it is invisible to force RMSE on a held-out set.
- **Smoothness at the cutoff**: the energy and its derivative must go to zero at $r_c$, or atoms crossing the boundary produce force discontinuities and the integrator heats. A polynomial or cosine envelope does this.

## Descriptor-based potentials

The first generation maps each environment to a fixed invariant vector, then regresses.

**Behler–Parrinello atom-centred symmetry functions** (Behler and Parrinello 2007, Phys. Rev. Lett. 98:146401) use radial and angular sums as hand-designed invariants, fed to a per-element neural network. Still the clearest construction to implement, and the basis of the ANI family.

```python
import numpy as np

def cutoff_fn(r, rc):
    """Smooth cosine cutoff; zero value and zero derivative at rc."""
    return np.where(r < rc, 0.5 * (np.cos(np.pi * r / rc) + 1.0), 0.0)

def acsf_g2(positions, cell_free_neighbors, i, etas, rs, rc=5.0):
    """Radial symmetry functions G2 for atom i: Gaussians of interatomic distance,
    damped by the cutoff. Returns one value per (eta, Rs) pair."""
    rij = np.linalg.norm(positions[cell_free_neighbors] - positions[i], axis=1)
    fc = cutoff_fn(rij, rc)
    return np.array([
        np.sum(np.exp(-eta * (rij - r0) ** 2) * fc)
        for eta in etas for r0 in rs
    ])

def acsf_g4(positions, nbrs, i, etas, zetas, lambdas, rc=5.0):
    """Angular symmetry functions G4: sums over neighbour triplets, capturing
    the angular distribution that radial functions cannot distinguish."""
    d = positions[nbrs] - positions[i]
    r = np.linalg.norm(d, axis=1)
    keep = r < rc
    d, r, nb = d[keep], r[keep], np.asarray(nbrs)[keep]
    fc = cutoff_fn(r, rc)
    out = []
    cos_t = (d @ d.T) / np.outer(r, r)
    np.clip(cos_t, -1.0, 1.0, out=cos_t)
    rjk = np.linalg.norm(positions[nb][:, None] - positions[nb][None, :], axis=-1)
    fcjk = cutoff_fn(rjk, rc)
    triu = np.triu_indices(len(nb), k=1)
    for eta in etas:
        for zeta in zetas:
            for lam in lambdas:
                ang = (1.0 + lam * cos_t) ** zeta
                rad = np.exp(-eta * (r[:, None] ** 2 + r[None, :] ** 2 + rjk ** 2))
                term = ang * rad * np.outer(fc, fc) * fcjk
                out.append(2.0 ** (1.0 - zeta) * term[triu].sum() * 2.0)
    return np.array(out)
```

The $O(N_{\text{nbr}}^2)$ triplet sum is the cost, and the descriptor set must be chosen per system — the main practical weakness.

**SOAP and GAP** (Bartók et al. 2010, Phys. Rev. Lett. 104:136403; Bartók, Kondor and Csányi 2013, Phys. Rev. B 87:184115) replace hand-designed functions with the overlap of smoothed atomic densities expanded in spherical harmonics and radial basis functions, giving a systematically convergeable descriptor, and regress with a Gaussian process. GP regression supplies a native uncertainty (Ch. 195) and is data-efficient in the small-data regime, but prediction cost grows with the number of representative environments, so large GAP models are slow.

**Atomic cluster expansion** (Drautz 2019, Phys. Rev. B 99:014104) is the unifying formalism. Expand the atomic energy in a complete basis of body-ordered terms, built by taking products of one-particle basis functions and symmetrizing:

$$E_i = \sum_{\nu} c_\nu B_{i,\nu}, \qquad B_{i,\nu} \text{ of body order } \nu+1$$

The key trick is that products of *density-like* sums $A_{i,nlm} = \sum_j \phi_{nlm}(\mathbf{r}_{ij})$ generate all body orders at a cost independent of body order — the expensive combinatorial sum over $\nu$-tuples of neighbours never happens. ACE is linear in its coefficients, so fitting is a least-squares problem with closed-form solution and no training instability, and the basis is systematically improvable. Linear ACE and its nonlinear variants remain competitive with deep models on single-system fits, often at a fraction of the inference cost.

**Moment tensor potentials** (Shapeev 2016, Multiscale Model. Simul. 14:1153) are the equivalent construction in a Cartesian tensor basis, with a comparable accuracy/cost profile and an active-learning scheme based on D-optimality of the linear design matrix.

## Message passing and equivariance

The second generation learns the representation. Atoms are nodes, neighbours within $r_c$ are edges, and features are updated by message passing (Ch. 158 for the molecular-graph version). The design question is what the features transform as.

**Invariant** models (SchNet, Schütt et al. 2018, J. Chem. Phys. 148:241722) carry scalar features and continuous-filter convolutions over distances. Distances alone cannot distinguish all environments, so angular information enters either through explicit triplet terms (DimeNet, Gasteiger et al. 2020) at $O(N_{\text{nbr}}^2)$ cost, or not at all.

**Equivariant** models carry features that are irreducible representations of $O(3)$: a feature $h^{(l)}$ of degree $l$ has $2l+1$ components and rotates by the Wigner $D$-matrix $D^{(l)}(R)$. Degree 0 is a scalar, 1 a vector, 2 a symmetric traceless matrix. Interactions combine features through the tensor product with Clebsch–Gordan coefficients:

$$\left(h^{(l_1)} \otimes h^{(l_2)}\right)^{(l_3)}_{m_3} = \sum_{m_1 m_2} C^{l_3 m_3}_{l_1 m_1\, l_2 m_2}\, h^{(l_1)}_{m_1} h^{(l_2)}_{m_2}$$

which is the only bilinear map that preserves equivariance, and the selection rule $|l_1 - l_2| \le l_3 \le l_1+l_2$ determines which paths exist.

Why it helps: angular information is carried in the features themselves rather than reconstructed from triplets, so a two-body message already encodes direction. Reported consequences are large data efficiency gains — NequIP (Batzner et al. 2022, Nat. Commun. 13:2453) reports matching the accuracy of invariant models with up to three orders of magnitude fewer training configurations on several benchmark systems — and this result is the reason equivariance became the default.

**PaiNN** (Schütt, Unke and Gastegger 2021, ICML) is the economical version: scalar and vector ($l \le 1$) features only, with simple products rather than general tensor products. Much cheaper than full $O(3)$ machinery and sufficient for many molecular tasks.

**Allegro** (Musaelian et al. 2023, Nat. Commun. 14:579) removes message passing entirely, keeping equivariant features on edges within a single cutoff. The receptive field no longer grows with depth, so the model is strictly local, which makes spatial decomposition across many GPUs exact and enables simulations at very large atom counts.

**MACE** (Batatia et al. 2022, NeurIPS) merges the two lines: it uses the ACE product-basis trick inside an equivariant message-passing layer, so each layer's message has body order 4 or higher rather than 2. Because one layer already captures many-body correlation, two layers suffice where invariant models need five or six, and the receptive field stays small. This combination of accuracy, speed, and shallow depth is why MACE became the dominant architecture for foundation potentials (Ch. 194).

```python
# The MACE construction in outline, with e3nn-jax. The product basis is the point:
# raising body order by taking symmetric powers of the atomic basis, not by
# summing over neighbour tuples.
import e3nn_jax as e3nn
import jax, jax.numpy as jnp

def atomic_basis(vectors, node_feats, lmax, n_radial, radial_mlp):
    """A_{i,klm}: pooled two-body basis. vectors: [n_edge, 3] relative positions.
    Equivariance comes from the spherical harmonics; learning from the radial part."""
    r = jnp.linalg.norm(vectors, axis=-1, keepdims=True)
    ylm = e3nn.spherical_harmonics(range(lmax + 1), vectors, normalize=True)
    radial = radial_mlp(e3nn.bessel(r[:, 0], n_radial))          # [n_edge, n_channels]
    return ylm, radial

def product_basis(A, correlation):
    """B_{i,eta}: symmetric tensor powers of A up to the given correlation order.
    Body order = correlation + 1. Cost is independent of body order because the
    neighbour sum has already been done in A."""
    out, cur = [A], A
    for _ in range(correlation - 1):
        cur = e3nn.tensor_product(cur, A)        # contract with Clebsch-Gordan
        out.append(cur)
    return e3nn.concatenate(out)                 # keep only the l=0..lmax paths
```

Production implementations (`mace-torch`, `nequip`, `e3nn`) precompute the symmetrized contraction as a fixed sparse tensor rather than nesting tensor products at runtime, and `cuEquivariance` provides fused kernels for it; the tensor product is the inference bottleneck and most of the engineering effort in recent releases has gone into it.

## Training

```python
import jax, jax.numpy as jnp, optax

def loss_fn(params, apply, batch, w_e=1.0, w_f=100.0, w_s=1.0):
    """Energy, force and stress loss. Forces are the gradient of the predicted
    energy, which is what makes the field conservative."""
    def energy(pos, cell, z):
        return apply(params, pos, cell, z)

    def per_structure(s):
        e, grad = jax.value_and_grad(energy)(s["pos"], s["cell"], s["z"])
        f_pred = -grad
        n = s["pos"].shape[0]
        # Energy error is per atom: otherwise large structures dominate.
        le = ((e - s["e_ref"]) / n) ** 2
        lf = jnp.mean((f_pred - s["f_ref"]) ** 2)
        # Virial stress from the cell gradient, when the reference provides it.
        ls = jnp.where(
            s["has_stress"],
            jnp.mean((jax.grad(energy, argnums=1)(s["pos"], s["cell"], s["z"])
                      - s["s_ref"]) ** 2),
            0.0,
        )
        return w_e * le + w_f * lf + w_s * ls

    return jnp.mean(jax.vmap(per_structure)(batch))
```

Decisions that determine whether the fit is usable:

- **Isolated-atom energies.** Subtract per-element reference energies computed at the training level before fitting, so the model learns interaction energy rather than a large element-dependent offset. Fitting them by linear regression on the training set instead is the single most consequential shortcut, and it breaks fine-tuning and dynamics stability (Ch. 194).
- **Force weighting.** Forces carry $3N$ labels per structure against one energy, and a weight around 100:1 in favour of forces (in consistent units) is the usual starting point. Under-weighting forces gives good energies and unusable dynamics.
- **Loss schedule.** Train with high force weight, then increase the energy weight near the end — standard in MACE and NequIP recipes, and worth more than architecture tuning.
- **Per-atom normalization** of the energy target and standardization of force magnitudes by the dataset's RMS.
- **Float32 vs float64.** Float32 is fine for training; long MD trajectories and tight geometry optimizations need float64 in the force evaluation, or energy conservation degrades.
- **Stress labels** are required for any model used at constant pressure. A model trained on energies and forces only will give wrong cell parameters.

Exponential moving averages of the weights, and a loss on the energy's second derivative where phonons matter, are both cheap and routinely worth including.

## Validating a fit

Held-out energy and force RMSE are necessary and far from sufficient. Nothing in them predicts whether dynamics is stable, and a model can have excellent force errors and still have a hole in the repulsive wall that a hot trajectory falls into (Ch. 195).

Minimum checks before use:

1. **Short-range repulsion.** Compress a dimer of every element pair to 0.5 Å and verify the energy rises monotonically. Pretrained models are commonly patched with a ZBL-style repulsive term for exactly this.
2. **Energy conservation.** Run NVE for 100 ps and plot the total energy; drift above a few meV atom⁻¹ ns⁻¹ means the model, the timestep, or the cutoff smoothness is wrong.
3. **Known observables.** For a solid: lattice constant, bulk modulus, phonon spectrum (imaginary modes at a known-stable structure indicate a flaw). For a molecular liquid: density and radial distribution function. For a molecule: a torsion scan against the reference (Ch. 190).
4. **Stability under temperature.** Run above the intended production temperature and check that nothing dissociates or collapses.
5. **Force error on a trajectory generated by the model**, not only on the reference distribution — the distribution shift between the two is the gap that held-out metrics miss.
