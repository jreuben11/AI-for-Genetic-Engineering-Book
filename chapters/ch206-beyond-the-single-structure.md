# Chapter 206 - Beyond the Single Structure

- [The ensemble, formally](#the-ensemble-formally)
  - [Macrostates and free energy](#macrostates-and-free-energy)
  - [Ensemble averages and what a simulation estimates](#ensemble-averages-and-what-a-simulation-estimates)
  - [Reweighting](#reweighting)
- [Why a single structure fails, concretely](#why-a-single-structure-fails-concretely)
- [The post-AlphaFold problem](#the-post-alphafold-problem)
- [What experiments actually report](#what-experiments-actually-report)
  - [Multiconformer models as the structural ensemble readout](#multiconformer-models-as-the-structural-ensemble-readout)
- [Reading the literature in this area](#reading-the-literature-in-this-area)

A deposited structure is a model fitted to data averaged over roughly 10^15 copies of a molecule and, in crystallography, over the seconds-to-hours of an exposure. What it reports is the mean of a distribution, plus whatever heterogeneity the refinement model was allowed to express. Function, however, is a property of the distribution: an allosteric effector shifts populations, a cryptic pocket exists in a few percent of configurations, a transporter alternates between inward- and outward-facing states, and an enzyme's rate depends on the free-energy difference between a ground state and a transition state that no structure contains.

This Part treats the conformational ensemble as the object of prediction. Doing so requires statistical mechanics, which the rest of the book does not assume, so the machinery is built here and used from Part XXV onward without re-derivation.

## The ensemble, formally

A biomolecule with $N$ atoms has configuration $\mathbf{x} \in \mathbb{R}^{3N}$. At thermal equilibrium with a bath at temperature $T$, in the canonical (NVT) ensemble, the probability density over configurations is

$$p(\mathbf{x}) = \frac{1}{Z} e^{-\beta U(\mathbf{x})}, \qquad Z = \int e^{-\beta U(\mathbf{x})} \, d\mathbf{x}, \qquad \beta = \frac{1}{k_B T}$$

$U$ is the potential energy, $Z$ the configurational partition function, and $\beta^{-1} = k_B T \approx 0.593$ kcal/mol at 298 K. The exponential is the whole of the difficulty: a 1.4 kcal/mol energy gap at room temperature is a factor of ten in population, so an energy function accurate to "a few kcal/mol" is wrong about populations by orders of magnitude.

Momenta factor out of any configurational average because the kinetic term is quadratic and independent of $\mathbf{x}$. This is why structural ensembles can be discussed without velocities, and why a generative model that emits coordinates is in principle emitting samples from $p(\mathbf{x})$ — if it has learned $Z$-normalized structure, which is a strong claim examined in Ch. 210.

### Macrostates and free energy

Experiments and intuition work with *macrostates*: sets of configurations grouped by some criterion — folded versus unfolded, DFG-in versus DFG-out, pocket open versus closed. Define an indicator $\mathbb{1}_A(\mathbf{x})$ for macrostate $A$. Its population is

$$p_A = \frac{1}{Z}\int \mathbb{1}_A(\mathbf{x}) e^{-\beta U(\mathbf{x})} d\mathbf{x}$$

and the free energy difference between two macrostates follows directly:

$$\Delta G_{A \to B} = -k_B T \ln \frac{p_B}{p_A}$$

This relation is the bridge between every prediction in Part XXIV and every measurement in Part XXV. A predicted ensemble yields $p_A$ by counting; a calorimetry or stability experiment yields $\Delta G$; the two are the same quantity. Note what it does *not* contain: time. Populations are thermodynamics. Rates require the barrier between $A$ and $B$ and are treated separately (Ch. 217).

Projecting onto a continuous collective variable $s(\mathbf{x})$ gives the potential of mean force

$$F(s) = -k_B T \ln \int \delta(s(\mathbf{x}) - s)\, e^{-\beta U(\mathbf{x})}\, d\mathbf{x} + \text{const}$$

which is what metadynamics, umbrella sampling and every free-energy surface in the following chapters estimate. $F(s)$ depends on the choice of $s$; a barrier in a poorly chosen coordinate can be an artefact of projection, and a barrier absent from $F(s)$ may still exist in the full space. This is the single most common misreading of a published free-energy landscape.

### Ensemble averages and what a simulation estimates

Any observable $O$ has equilibrium expectation $\langle O \rangle = \int O(\mathbf{x}) p(\mathbf{x}) d\mathbf{x}$. Molecular dynamics replaces this with a time average over a trajectory, which equals the ensemble average only if the trajectory is ergodic over the relevant timescale — the assumption that fails in practice and that Ch. 207 is about diagnosing.

Two averages differ in a way that matters for comparing against experiment. For a quantity that is itself nonlinear in coordinates, such as a distance-dependent NMR observable, $\langle O(\mathbf{x}) \rangle \neq O(\langle \mathbf{x} \rangle)$. Computing an observable from a mean structure is not the same as computing the mean observable, and the gap grows with heterogeneity. Any comparison between a predicted ensemble and an experiment therefore requires a *forward model* mapping the ensemble to the measured quantity, and errors in the forward model are indistinguishable from errors in the ensemble (Ch. 246).

### Reweighting

If configurations are drawn from a tractable distribution $q(\mathbf{x})$ rather than from $p$, equilibrium averages are recovered by importance weights $w(\mathbf{x}) \propto e^{-\beta U(\mathbf{x})}/q(\mathbf{x})$. The estimator is unbiased in the limit of infinite samples, but its variance is controlled by the overlap between $q$ and $p$, summarized by Kish's effective sample size

$$\text{ESS} = \frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2}$$

A relative ESS of a few percent means that almost all of the statistical weight sits on a handful of samples. This number is the honest accuracy report for any method that claims to sample a Boltzmann distribution, and Ch. 212 gives the figures: single-digit percent for backbone-conditioned and non-transferable generators, and 15.29 ± 9.27% for the fully transferable variant on unseen dipeptides.

Reweighting requires a tractable $q$ — a model with an explicit likelihood. Generative models that emit structures without one (AlphaFlow, BioEmu, most diffusion ensembles) cannot be reweighted and therefore cannot be corrected toward the Boltzmann distribution. That distinction, between a Boltzmann *generator* and a Boltzmann *emulator*, organizes the rest of this Part.

```python
import numpy as np

KT_KCAL = 0.001987204259 * 298.15  # k_B T in kcal/mol at 298.15 K

def macrostate_free_energies(labels, weights=None, kT=KT_KCAL):
    """Free energies (kcal/mol) of discrete macrostates, relative to the most populated."""
    labels = np.asarray(labels)
    w = np.ones(len(labels)) if weights is None else np.asarray(weights, dtype=float)
    states = np.unique(labels)
    pops = np.array([w[labels == s].sum() for s in states])
    pops /= pops.sum()
    g = -kT * np.log(np.clip(pops, 1e-300, None))
    return dict(zip(states.tolist(), (g - g.min()).tolist())), dict(zip(states.tolist(), pops.tolist()))

def effective_sample_size(log_weights):
    """Kish ESS as a fraction of the number of samples, from unnormalized log weights."""
    lw = np.asarray(log_weights, dtype=float)
    lw = lw - lw.max()
    w = np.exp(lw)
    return (w.sum() ** 2) / (np.square(w).sum() * len(w))
```

## Why a single structure fails, concretely

Four failure classes recur, and each motivates a later chapter.

**Populations rather than geometries carry the signal.** Kinase inhibitor selectivity often depends on the relative stability of DFG-in and DFG-out states rather than on either geometry. Both are in the PDB; the ratio is not, and a mutation that flips the ratio changes nothing visible in either structure (Ch. 208).

**The functional state is rare.** Cryptic pockets are absent from the apo structure by definition, and the holo structure shows the pocket only once a ligand has paid to open it. Roughly 29.4% of 10,806 human structures were predicted to have a cryptic pocket with no ground-state pocket (Meller et al., *Nat. Commun.* 2023), which, if even approximately right, means the ground-state structure misstates druggability for a large fraction of the proteome (Ch. 213).

**The molecule has no single native state.** Intrinsically disordered regions (Ch. 237) and fold-switching proteins occupy distinct, comparably populated folds. Prediction of the alternative fold of a fold switcher succeeded in about 35% of 92 cases whose alternative conformation was in the training set, and in 1 of 7 cases outside it (Lee and Porter, arXiv:2601.01740); CFold, an AF2 architecture retrained on a conformational split, reached 57%.

**Interfaces and assemblies reorganize.** Rigid-body docking into a consensus structure fails when the interface itself rearranges, and combining independently refined rigid bodies produces models with chemically impossible features — in a yeast spliceosome multi-body refinement a helix appeared broken at a body boundary (Nakane and Scheres, *eLife* 2018).

## The post-AlphaFold problem

AF2-class predictors are trained on the PDB and emit a single high-confidence model per sequence. The failure is not accuracy but variance: the model reproduces the mode of the training distribution, which is the crystallized state, and pLDDT measures confidence in that model, not the free energy of the state. AF-Cluster made this explicit on KaiB, where the thermodynamically *disfavoured* fold-switched state scored the higher pLDDT, and where the number of models recovered for each state tracked sequence abundance in the MSA rather than Boltzmann weight (Wayment-Steele et al., *Nature* 2024).

Three responses follow, and they occupy the rest of Part XXIV. Perturb the input so that one predictor emits several states (MSA subsampling and clustering, Ch. 208). Retrain or fine-tune the predictor as a generative model over ensembles (AlphaFlow, BioEmu, Gibbs, Ch. 208-209). Or keep physics in the loop and use the predictor only to seed it (Ch. 207, Ch. 211).

## What experiments actually report

Every claim that a predicted ensemble is "validated" rests on a comparison to one of a handful of observables, each with a specific and limited window. Mismatching the window is how a method comes to be described as validated when it has not been tested on the motion in question.

| Observable | Reports | Timescale window | Principal confound |
|---|---|---|---|
| Crystallographic B-factor | Atomic mean-square displacement $\langle u^2\rangle$ | None (time-averaged) | Conflates vibration, static disorder, lattice contacts, model error |
| Multiconformer occupancy (qFit) | Discrete alternate rotamer populations | None | Resolution-limited; detection collapses past ~1.8-2.0 Å |
| NMR order parameter $S^2$ | Amplitude of bond-vector reorientation faster than tumbling | ps-ns ($\tau_c \approx$ 1-20 ns) | Blind to slow exchange entirely |
| Relaxation dispersion, CPMG, CEST, $R_{1\rho}$ | Populations and rates of minor states | µs-ms | Requires a chemical-shift difference between states |
| Residual dipolar coupling | Orientational order integrated to ~ms | ps-ms | Alignment-medium dependence |
| HDX-MS | Free energy of local opening, solvent accessibility | ms-hours | Peptide-level resolution; EX1/EX2 regime changes the interpretation |
| SAXS/SANS | Size and shape distribution moments | None | Forward model and aggregation artefacts |
| Room-temperature crystallography | Alternate conformers suppressed by cryocooling | None | Radiation damage (excluded by XFEL controls) |
| Single-molecule FRET | Distance distribution and interconversion rates | µs-s | Dye photophysics and linker dynamics |

Two entries deserve expansion because they are the most frequently misused.

**$S^2$ is a ps-ns amplitude, not a flexibility score.** Under the Lipari-Szabo model-free formalism, the autocorrelation of a bond vector is factorized into overall tumbling and an internal part with amplitude $S^2$ and correlation time $\tau_e$, fitted from $^{15}$N $R_1$, $R_2$ and heteronuclear NOE. $S^2 = 1$ is rigid, 0 isotropic. A model matching $S^2$ residue-by-residue has matched fast local librations and says nothing about whether a µs-ms domain motion exists. Separate experiments — CPMG, CEST, $R_{1\rho}$ — report that regime, and they are the ones that bear on allostery.

**Cryocooling remodels the ensemble; it does not uniformly freeze it.** In a multitemperature series on cyclophilin A spanning 100-310 K, some residues lose rotameric states on cooling and a smaller set *gains* states only below 180 K, with a damage-free XFEL control excluding radiation damage as the explanation (Keedy et al., *eLife* 2015; the residue-by-residue classification, Ch. 241). A cryo structure is therefore not a conservative, low-information version of the room-temperature one but a differently biased sample, which matters whenever a predicted ensemble is validated against cryo occupancies.

### Multiconformer models as the structural ensemble readout

Automated multiconformer refinement is the one crystallographic readout that reports discrete alternate states rather than an amplitude. qFit samples backbone and side-chain perturbations about each idealized rotamer and selects a sparse density-explaining subset by quadratic programming, raising multiconformer content from 2.9% of residues in the deposited models of a 144-structure 1.2-1.5 Å set to 40.7% without widening the $R$-gap (Riley et al., *eLife* 2024; the algorithm, its validation and its limits, Ch. 241). Detection collapses beyond about 1.8-2.0 Å, so for most of the PDB the readout is unavailable and the absence of alternate conformers in a deposited model says nothing about whether the protein has them.

The consequence for ensemble validation is that the alternative readout at those resolutions is the B-factor, and any RMSF-versus-B-factor correlation inherits the B-factor's ambiguity. It should not be the headline validation of an ensemble predictor.

```python
import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis import align, rms

def rmsf_per_residue(topology, trajectory, selection="name CA"):
    """Per-residue RMSF (Angstrom) after removing global translation and rotation.

    Superposition is required: RMSF of an unaligned trajectory measures the
    molecule's diffusion through the box, not its internal fluctuation.
    """
    u = mda.Universe(topology, trajectory)
    align.AlignTraj(u, u, select=selection, in_memory=True).run()
    atoms = u.select_atoms(selection)
    rmsf = rms.RMSF(atoms).run()
    return atoms.resids, rmsf.results.rmsf

def b_factor_from_rmsf(rmsf):
    """Isotropic B from RMSF: B = 8 pi^2 <u^2> / 3, with RMSF in Angstrom."""
    return 8.0 * np.pi**2 * np.square(rmsf) / 3.0

def order_parameter_s2(vectors):
    """Lipari-Szabo S^2 from unit bond vectors, (n_frames, 3), in the molecular frame.

    S^2 = (3 * sum_{i,j} <u_i u_j>^2 - 1) / 2
    """
    u = np.asarray(vectors, dtype=float)
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    m = np.einsum("ti,tj->ij", u, u) / len(u)
    return 0.5 * (3.0 * np.square(m).sum() - 1.0)
```

The `order_parameter_s2` form assumes the trajectory has already been superposed so that overall tumbling is removed; applying it to an unaligned trajectory yields the product of internal and global order and systematically underestimates $S^2$.

## Reading the literature in this area

Three recurring overstatements are worth naming before the method chapters.

A method that reproduces RMSF has reproduced an amplitude, not a landscape. RMSF is dominated by terminal and loop flexibility and correlates across almost any reasonable model.

A method that samples a state has not established its population. Finding a conformation and assigning it a Boltzmann weight are separate claims with separate evidence, and the second requires either an explicit likelihood (Ch. 212) or a physics-based reweighting or Markov state model step (Ch. 211).

A method validated against ATLAS-scale molecular dynamics has been validated against 100 ns replicates of a classical force field. It inherits that force field's errors and is silent about anything slower. AlphaFlow's authors state this directly: their evaluation is bounded by ATLAS timescales and they do not assess slower conformational changes (Jing et al., arXiv:2402.04845).
