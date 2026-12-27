# Chapter 168 - Physics-Based Free Energy

- [Statistical mechanics of binding](#statistical-mechanics-of-binding)
  - [The thermodynamic cycle](#the-thermodynamic-cycle)
- [Relative FEP in practice](#relative-fep-in-practice)
  - [Perturbation maps](#perturbation-maps)
  - [Estimators](#estimators)
  - [Soft-core potentials and the endpoint problem](#soft-core-potentials-and-the-endpoint-problem)
  - [Charge-changing perturbations](#charge-changing-perturbations)
  - [Software](#software)
- [Endpoint methods: MMPBSA and ensemble variants](#endpoint-methods-mmpbsa-and-ensemble-variants)
- [Accuracy, honestly](#accuracy-honestly)
- [FEP without a crystal structure](#fep-without-a-crystal-structure)
- [Where FEP belongs](#where-fep-belongs)

Alchemical free energy calculation is the reference against which every learned affinity model is measured (Ch. 167). It computes binding free energy from statistical mechanics by simulating an unphysical path between two chemical states, and in favourable conditions reaches ~1 kcal mol⁻¹ accuracy — enough to rank analogues in a series. This chapter covers the theory, the two production methods, the convergence problems, and the honest accuracy figures.

## Statistical mechanics of binding

The binding free energy is a ratio of partition functions. The quantity that is actually computable is a *free energy difference* between two states connected by a reversible path, from the free energy perturbation identity:

$$\Delta G_{A \to B} = -k_BT \ln \left\langle e^{-\beta (U_B - U_A)} \right\rangle_A,$$

where $\beta = 1/k_BT$ and the average is over the equilibrium ensemble of state $A$. Equivalently, thermodynamic integration:

$$\Delta G_{A \to B} = \int_0^1 \left\langle \frac{\partial U(\lambda)}{\partial \lambda} \right\rangle_\lambda \, d\lambda,$$

over a coupling parameter $\lambda$ interpolating the Hamiltonian from $A$ to $B$.

The exponential average converges only when the two states' energy distributions overlap substantially, which they do not for any chemically interesting transformation in one step. Production methods therefore split the path into 10–30 intermediate $\lambda$ windows, each simulated separately, and combine them.

### The thermodynamic cycle

Absolute binding free energy is computed from a cycle, because decoupling a ligand from solvent and from the protein–solvent complex are both tractable while binding directly is not:

$$\Delta G_{\text{bind}} = \Delta G_{\text{decouple, solvent}} - \Delta G_{\text{decouple, complex}} + \Delta G_{\text{restraint}}$$

Relative binding free energy between ligands $L_1$ and $L_2$ uses a different cycle in which the ligand is mutated in place:

$$\Delta\Delta G_{\text{bind}} = \Delta G_{\text{bind}}(L_2) - \Delta G_{\text{bind}}(L_1) = \Delta G_{L_1 \to L_2}^{\text{complex}} - \Delta G_{L_1 \to L_2}^{\text{solvent}}.$$

Relative FEP is the production workhorse because the mutation is small — a methyl to an ethyl, a hydrogen to a fluorine — so the perturbation is well-converged, and because the quantity a project wants is which analogue is better, not an absolute number.

Absolute binding FEP (ABFE) has become practical more recently and is used for hit triage across unrelated chemotypes, where no common core exists to mutate through. It needs no reference compound and no atom mapping, which is the whole of its appeal, and it is harder for three reasons: the perturbation is the entire ligand rather than a substituent, the restraints that hold the decoupled ligand in the site carry the $\Delta G_{\text{restraint}}$ term of the cycle above, which is an analytic standard-state correction and an error source of its own, and the protein must relax to its apo state within the simulation — a reorganization that relative FEP never asks for, because both endpoints are bound.

## Relative FEP in practice

### Perturbation maps

A relative FEP campaign is a graph: nodes are ligands, edges are perturbations, and the free energies are obtained by least-squares fitting node values to edge estimates. Map construction matters:

- **Edges must be chemically small.** A perturbation changing more than ~10 heavy atoms, or altering net charge, or changing the core scaffold, will not converge.
- **The map must contain cycles.** A cycle's free energies must sum to zero; the *cycle closure error* is the only internal consistency check FEP has, and a map without cycles has no error estimate at all.
- **At least one node should have a measured affinity** to anchor the relative values.

```python
import numpy as np
import networkx as nx

def solve_perturbation_map(edges, anchors=None):
    """edges: list of (i, j, ddG_ij, sigma_ij). Weighted least squares for node dG.
    Returns node free energies and the cycle-closure residuals."""
    nodes = sorted({n for i, j, *_ in edges for n in (i, j)})
    idx = {n: k for k, n in enumerate(nodes)}
    A = np.zeros((len(edges), len(nodes)))
    b = np.zeros(len(edges))
    w = np.zeros(len(edges))
    for e, (i, j, ddg, sig) in enumerate(edges):
        A[e, idx[j]] = 1.0
        A[e, idx[i]] = -1.0
        b[e], w[e] = ddg, 1.0 / max(sig, 1e-3) ** 2
    if anchors:
        for n, val in anchors.items():                 # pin measured nodes
            row = np.zeros(len(nodes)); row[idx[n]] = 1.0
            A = np.vstack([A, row]); b = np.append(b, val); w = np.append(w, 1e4)
    else:
        row = np.ones(len(nodes))                      # gauge fix: sum = 0
        A = np.vstack([A, row]); b = np.append(b, 0.0); w = np.append(w, 1e4)
    W = np.sqrt(w)[:, None]
    dG, *_ = np.linalg.lstsq(A * W, b * W.ravel(), rcond=None)

    g = nx.Graph([(i, j) for i, j, *_ in edges])
    cycles = nx.cycle_basis(g)
    ddg_map = {(i, j): d for i, j, d, _ in edges}
    residuals = []
    for cyc in cycles:
        tot = 0.0
        for a, b_ in zip(cyc, cyc[1:] + cyc[:1]):
            tot += ddg_map.get((a, b_), -ddg_map.get((b_, a), 0.0))
        residuals.append(tot)
    return dict(zip(nodes, dG)), residuals
```

Cycle-closure residuals above ~1 kcal mol⁻¹ mean something in that cycle did not converge; residuals near zero mean the calculation is self-consistent, which is necessary and not sufficient for correctness.

### Estimators

Within one edge, combine the $\lambda$ windows with:

- **BAR** (Bennett acceptance ratio): optimal for two states, uses forward and reverse work values. Standard for window-to-window combination.
- **MBAR**: the multistate generalization, using samples from all windows simultaneously. Lower variance, and the default in modern codes (`pymbar`).
- **Exponential averaging** (plain FEP): biased and high-variance; do not use when BAR data are available.

### Soft-core potentials and the endpoint problem

Annihilating an atom with a plain Lennard-Jones potential produces a singularity as $\lambda \to 0$: particles overlap and the energy diverges. Soft-core potentials modify the LJ form to stay finite,

$$U_{\text{sc}}(r;\lambda) = 4\epsilon\lambda^n \left[ \frac{1}{\left(\alpha(1-\lambda)^2 + (r/\sigma)^6\right)^2} - \frac{1}{\alpha(1-\lambda)^2 + (r/\sigma)^6} \right],$$

and are mandatory. Electrostatics are decoupled before sterics, in separate $\lambda$ stages, because turning off charges on an atom that still has volume is well-behaved and the reverse is not.

### Charge-changing perturbations

A perturbation that changes net charge introduces a finite-size artefact under Ewald summation with a neutralizing background. Corrections (Rocklin, or the co-alchemical-ion approach) exist and are applied in production codes, but charge-changing edges carry systematically larger errors and should be avoided in map design where possible.

### Software

- **FEP+** (Schrödinger): the commercial standard, OPLS4 force field, automated map construction, REST2 enhanced sampling on the perturbed region. Most published benchmark figures are FEP+.
- **OpenFE / `openfe`**: open-source, OpenMM-based, OpenFF force fields, with the Open Free Energy consortium's reference protocols. The benchmark against which Boltz-2's $r = 0.62$ was compared.
- **Amber TI**, **GROMACS** with `free-energy` code paths, **NAMD** with alchemical transformations, **Flare FEP** (Cresset), **PMX** for setup.

```python
# OpenFE: a relative hydration/binding transformation from a ligand network.
from openfe import LigandAtomMapper, SmallMoleculeComponent
from openfe.setup.ligand_network_planning import generate_lomap_network
from openfe.protocols.openmm_rfe import RelativeHybridTopologyProtocol

ligands = [SmallMoleculeComponent.from_sdf_file(p) for p in sdf_paths]
network = generate_lomap_network(ligands, mappers=[LigandAtomMapper()],
                                 scorer=None)   # LOMAP picks chemically small edges

settings = RelativeHybridTopologyProtocol.default_settings()
settings.simulation_settings.production_length = "5 ns"
settings.lambda_settings.lambda_windows = 11
settings.simulation_settings.n_replicas = 11    # Hamiltonian replica exchange
protocol = RelativeHybridTopologyProtocol(settings)
```

## Endpoint methods: MMPBSA and ensemble variants

MM/PBSA and MM/GBSA estimate binding free energy from a single simulated ensemble of the complex, decomposing it as molecular-mechanics interaction energy plus a continuum-solvation term plus (optionally) a configurational-entropy estimate:

$$\Delta G_{\text{bind}} \approx \Delta E_{\text{MM}} + \Delta G_{\text{solv,polar}}^{\text{PB/GB}} + \Delta G_{\text{solv,nonpolar}} - T\Delta S.$$

Cheaper than alchemical methods by one to two orders of magnitude and considerably less accurate: the absolute values are meaningless, the entropy term is unreliable enough that it is usually omitted, and the results depend strongly on the interior dielectric constant, which is tuned per system.

The defensible version addresses the variance rather than the bias. **ESMACS** (enhanced sampling of molecular dynamics with approximation of continuum solvent) replaces one long trajectory with an ensemble of independent short replicas and reports a statistically meaningful uncertainty. The UCL group's fine-grained protocol uses 25 replicas × 10 ns = 250 ns per compound; their coarse-grained protocol, for high-throughput use, runs 10 replicas with a shorter solvent buffer. **TIES** (thermodynamic integration with enhanced sampling) is the alchemical sibling. The point of the ensemble is reproducibility: single-trajectory MMPBSA results are not reproducible between runs, and the irreproducibility is larger than the differences being measured.

This matters for how to read Ch. 167's comparison. The UCL evaluation benchmarked Boltz-2 against ESMACS rather than against experiment, which is a comparison between two approximate methods — but ESMACS run from different structural inputs (docked versus co-folded) correlated with itself at $r \approx 0.45$–$0.60$, while Boltz-2's top-100 predictions correlated with ESMACS at ≈ 0. A method that disagrees with a reproducible approximate method at chance level is not agreeing with experiment either.

## Accuracy, honestly

**Relative FEP on a congeneric series with a good structure**: RMSE ~1.0–1.5 kcal mol⁻¹, Spearman $\rho$ typically 0.6–0.8 within series. This is the figure quoted as "FEP-level accuracy" and it is a statement about the favourable case: a validated force field, a crystal structure of the actual target with a ligand of the actual series, perturbations under 10 heavy atoms, no charge changes, no protonation ambiguity, no binding-site water reorganization, and 5+ ns per window.

**Where it degrades, and by how much:**

- **Buried water reorganization.** If a perturbation displaces a conserved water, the simulation must sample its departure, which standard MD does not do on a 5 ns timescale. Grand-canonical Monte Carlo water sampling or explicit hybrid schemes are required; without them, errors of several kcal mol⁻¹.
- **Protonation state changes on binding.** If a ligand or residue titrates on binding, the single-protonation-state calculation is answering a different question. Constant-pH methods exist and are not routine.
- **Protein conformational change.** A perturbation that requires a side-chain or loop rearrangement needs that rearrangement sampled. REST2/replica exchange on the perturbed region helps; large rearrangements do not converge.
- **Force-field error.** The ceiling. OPLS4, OpenFF 2.x and GAFF2 differ on torsional profiles for drug-like chemistry, and a systematically wrong ligand torsion shows up directly as a wrong $\Delta\Delta G$. For unusual chemistry (boronates, hypervalent sulfur, metal coordination), parameters may not exist.
- **Charge-changing and scaffold-hopping edges.** Larger errors, sometimes much larger.
- **Absolute binding FEP**: ~1–1.5 kcal mol⁻¹ in careful hands on well-behaved systems, with the restraint treatment and the standard-state correction as additional error sources, and cost an order of magnitude above relative FEP.

**Cost.** Relative FEP: roughly 10–100 GPU-hours per edge, so a 30-ligand map with 45 edges is $10^3$ GPU-hours — days on a modest cluster, and a real budget line. ABFE: $10^2$–$10^3$ GPU-hours per ligand.

**Convergence diagnostics** that should accompany any FEP number:

1. Cycle-closure error across the map's cycles.
2. Forward/reverse hysteresis per edge.
3. Overlap matrix from MBAR: adjacent $\lambda$ windows must have sufficient phase-space overlap (the standard check is the MBAR overlap matrix's sub-diagonal; values below ~0.03 indicate a gap needing more windows).
4. Replica-exchange acceptance rates and round-trip times, where replica exchange is used.
5. Time-series of $\partial U/\partial \lambda$ with equilibration detection and statistical-inefficiency subsampling (`pymbar.timeseries`).
6. Independent repeats, which is the only honest uncertainty estimate.

```python
from pymbar import MBAR, timeseries
import numpy as np

def mbar_from_windows(u_kln, n_k):
    """u_kln[k, l, n]: reduced potential of sample n from window k evaluated at l."""
    # Discard equilibration and subsample to uncorrelated samples per window.
    N_k = np.zeros(len(n_k), dtype=int)
    u_kn_sub = np.zeros_like(u_kln)
    for k in range(len(n_k)):
        t0, g, _ = timeseries.detect_equilibration(u_kln[k, k, :n_k[k]])
        indices = timeseries.subsample_correlated_data(
            u_kln[k, k, t0:n_k[k]], g=g)
        N_k[k] = len(indices)
        u_kn_sub[k, :, :N_k[k]] = u_kln[k, :, t0:n_k[k]][:, indices]
    mbar = MBAR(u_kn_sub, N_k)
    res = mbar.compute_free_energy_differences()
    overlap = mbar.compute_overlap()["matrix"]
    return res["Delta_f"], res["dDelta_f"], overlap
```

## FEP without a crystal structure

The cycle requires a bound pose. When none exists, the options are to dock or co-fold one and accept the pose uncertainty, which propagates into the free energy as a systematic error that convergence diagnostics will not catch — a well-converged calculation on a wrong pose gives a confident wrong answer.

**Boltz-ABFE** (arXiv:2508.19385, Valence/Recursion) attacks exactly this: absolute binding free energy initiated from co-folded structures rather than crystal structures, to test how much structural accuracy FEP needs. This is the right experiment, and the result to look for in any such study is the degradation relative to crystal-structure-initiated ABFE, since that is what a prospective campaign on a novel target would incur.

The UCL comparison supplies one data point: ESMACS calculations initiated from docked structures gave consistently more favourable binding free energies than those initiated from Boltz-2 structures for the same compounds — i.e. the input structure materially changes the answer.

## Where FEP belongs

- **Lead optimization within a series**, with a structure. This is the design case, and the method's accuracy is sufficient for it.
- **Triaging the top 10–50 of a virtual screen** before synthesis, where the cost per compound is justified by the synthesis cost avoided.
- **Validating a learned affinity model** on a project's own series, which is how the learned models should be deployed (Ch. 167).
- **Resolving a specific SAR question** — why does this substituent lose 10-fold? — where the decomposition into components is as useful as the number.

Not for: screening, novel targets with no structure, scaffold hopping, charge-changing comparisons, or any system whose binding-site waters are known to reorganize, unless the protocol explicitly handles it.

The state of the field is that FEP works, is slow, needs expertise, and has not been displaced. The learned models of Ch. 167 occupy a different point on the cost–accuracy frontier rather than replacing this one.
