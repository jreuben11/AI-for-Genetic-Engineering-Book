# Chapter 191 - Enhanced Sampling and Free Energy

- [Collective variables](#collective-variables)
- [Umbrella sampling](#umbrella-sampling)
- [Metadynamics](#metadynamics)
- [Replica exchange](#replica-exchange)
- [Markov state models](#markov-state-models)
- [Adaptive sampling and weighted ensemble](#adaptive-sampling-and-weighted-ensemble)
- [Reweighting](#reweighting)
- [Choosing a method](#choosing-a-method)

Unbiased molecular dynamics samples the Boltzmann distribution, and that is the problem: the events of interest — binding, unbinding, conformational switching, folding — are separated by free-energy barriers, so the system spends almost all its time in one basin. A barrier of $\Delta G^\ddagger$ costs a factor $e^{\Delta G^\ddagger / k_BT}$ in waiting time, which for 10 kcal mol⁻¹ at 298 K is $10^7$. Enhanced sampling buys that factor back by biasing the dynamics and correcting for the bias.

## Collective variables

Almost every method needs a low-dimensional coordinate $s(\mathbf{x})$ along which to bias. The free energy along it is

$$F(s) = -k_BT \ln \int \delta\!\left(s(\mathbf{x}) - s\right) e^{-\beta U(\mathbf{x})}\, d\mathbf{x} = -k_BT \ln P(s) + \text{const}.$$

A good collective variable (CV) separates the states *and* captures the slow degrees of freedom connecting them. A CV that separates the states but omits a slow orthogonal motion gives a converged-looking profile that is wrong, which is the dominant failure mode in the whole field: the simulation equilibrates along the CV and not along the coordinate that actually limits the transition.

Hand-built CVs: distances, angles, dihedrals, coordination numbers, RMSD to a reference, radius of gyration, number of native contacts, path CVs (progress along and distance from a reference pathway).

Learned CVs:

- **Time-lagged independent component analysis (tICA)** finds the linear combinations of features with the slowest autocorrelation. The standard first move, and often sufficient.
- **VAMPnets** and deep tICA learn nonlinear slow coordinates with a variational objective on the transfer operator.
- **Autoencoder CVs** compress configuration space; they find the high-variance directions, which are not necessarily the slow ones — a known confusion.
- **Spectral gap optimization (SGOOP)**, **RAVE** and the harmonic-linear-discriminant family optimize a CV for the kinetic separation rather than for reconstruction.

```python
import numpy as np

def tica(features, lag, n_components=2):
    """Time-lagged independent component analysis: the slowest linear coordinates.
    features: [T, d] time series. Solves the generalized eigenproblem C_tau v = C_0 v L."""
    X = features - features.mean(axis=0)
    X0, Xt = X[:-lag], X[lag:]
    C0 = (X0.T @ X0 + Xt.T @ Xt) / (2 * len(X0))          # symmetrized instantaneous
    Ct = (X0.T @ Xt + Xt.T @ X0) / (2 * len(X0))          # symmetrized time-lagged
    # Whiten with C0, then diagonalize.
    w, V = np.linalg.eigh(C0)
    keep = w > 1e-10
    W = V[:, keep] / np.sqrt(w[keep])
    evals, evecs = np.linalg.eigh(W.T @ Ct @ W)
    order = np.argsort(-evals)
    comps = W @ evecs[:, order[:n_components]]
    timescales = -lag / np.log(np.clip(evals[order[:n_components]], 1e-12, 1 - 1e-12))
    return comps, evals[order[:n_components]], timescales
```

The implied timescales are the diagnostic: if they are not approximately constant as the lag time increases, the model is not Markovian in that space and the CVs are inadequate.

## Umbrella sampling

Add a harmonic restraint centred at $s_i$ in each of a series of windows, run each independently, and recombine:

$$U_i^{\text{bias}}(\mathbf{x}) = \tfrac{1}{2} k \left(s(\mathbf{x}) - s_i\right)^2$$

The windows must overlap in their $s$ histograms, and recombination uses WHAM or (better) MBAR. The method is simple, embarrassingly parallel, and exact in the limit of converged windows. It needs the CV chosen in advance and the path known.

```python
import numpy as np

def wham_1d(hists, centres, k, bin_centres, T=300.0, n_iter=10_000, tol=1e-10):
    """Weighted histogram analysis. hists[i]: counts in window i; k: force constant
    in kcal/mol/unit^2; returns the PMF in kcal/mol."""
    kT = 0.0019872041 * T
    hists = np.asarray(hists, dtype=float)
    N = hists.sum(axis=1)
    bias = 0.5 * k * (bin_centres[None, :] - np.asarray(centres)[:, None]) ** 2
    expb = np.exp(-bias / kT)
    f = np.zeros(len(centres))
    for _ in range(n_iter):
        denom = (N[:, None] * np.exp(f[:, None] / kT) * expb).sum(axis=0)
        p = hists.sum(axis=0) / np.maximum(denom, 1e-300)
        f_new = -kT * np.log(np.maximum((expb * p[None, :]).sum(axis=1), 1e-300))
        f_new -= f_new[0]
        if np.max(np.abs(f_new - f)) < tol:
            f = f_new
            break
        f = f_new
    pmf = -kT * np.log(np.maximum(p, 1e-300))
    return pmf - pmf.min()
```

Check window overlap before trusting the result: adjacent histograms should share at least ~10% of their area, and a gap means a missing window, not a barrier.

## Metadynamics

Deposit Gaussian bias at the system's current CV position, so it is pushed out of basins it has already visited:

$$V(s,t) = \sum_{t' < t} W \exp\left(-\frac{(s - s(t'))^2}{2\sigma^2}\right)$$

In the long-time limit the accumulated bias converges to $-F(s)$, so the free-energy surface is read off the bias itself. The attraction is that the path need not be known.

**Well-tempered metadynamics** is the version to use: the deposition height decays as the local bias accumulates,

$$W(t) = W_0 \exp\left(-\frac{V(s(t), t)}{k_B \Delta T}\right), \qquad F(s) = -\frac{T + \Delta T}{\Delta T} V(s, t\to\infty),$$

which makes the bias converge rather than oscillate and bounds the exploration to a specified energy range through the bias factor $\gamma = (T+\Delta T)/T$. Plain metadynamics does not converge and its apparent convergence is the bias oscillating about the right answer.

Variants: **multiple-walker** metadynamics shares one bias across parallel replicas; **parallel-bias** metadynamics biases several CVs independently rather than on a joint grid, avoiding the curse of dimensionality; **OPES** (on-the-fly probability enhanced sampling) reformulates the bias as a target-distribution reweighting, converges faster and has fewer parameters, and is the better default for new work.

```python
# Well-tempered metadynamics with PLUMED, driven from OpenMM.
plumed_script = """
# Distance between ligand and pocket centre of mass as the CV.
lig: COM ATOMS=4521-4560
poc: COM ATOMS=102,340,567,891
d:   DISTANCE ATOMS=lig,poc

metad: METAD ARG=d PACE=500 HEIGHT=1.2 SIGMA=0.05 ...
  BIASFACTOR=15 TEMP=300 GRID_MIN=0.0 GRID_MAX=3.0 GRID_BIN=300
  CALC_RCT FILE=HILLS

# Wall to stop the ligand diffusing into bulk, with the bias corrected for it.
uwall: UPPER_WALLS ARG=d AT=2.5 KAPPA=500.0
PRINT ARG=d,metad.bias,metad.rct STRIDE=500 FILE=COLVAR
"""
```

The `UPPER_WALLS` term is not optional for a binding calculation: without it the ligand explores the whole solvent box and the bias is spent flattening a featureless region. The standard-state correction for the restrained volume must then be applied to the resulting binding free energy.

## Replica exchange

Run $N$ replicas at different temperatures (or with different Hamiltonians) and periodically attempt swaps, accepted with

$$P_{\text{acc}} = \min\left(1, \exp\left[(\beta_i - \beta_j)(U_j - U_i)\right]\right).$$

High-temperature replicas cross barriers; swaps transport that mobility down to the replica of interest. No CV is needed, which is the method's main virtue.

The cost scales badly: the number of replicas needed for a target acceptance rate grows as $\sqrt{N_{\text{atoms}}}$, because the potential-energy distributions narrow as the system grows. A solvated protein needs tens to hundreds of replicas, most of the compute going into heating water.

**REST2** (replica exchange with solute tempering) fixes this by scaling only the solute's interactions, so the replicas differ in the Hamiltonian over a small region rather than in global temperature. The replica count becomes independent of solvent size, and REST2 on the perturbed region is standard in production FEP (Ch. 168).

Diagnostics: swap acceptance should be 20–40% between neighbours, and each replica should make round trips through the full temperature ladder. A replica that never reaches the top is not benefiting from the method.

## Markov state models

Instead of biasing, run many short unbiased trajectories, discretize configuration space, and estimate the transition matrix $T_{ij}(\tau) = P(\text{state } j \text{ at } t+\tau \mid \text{state } i \text{ at } t)$. Its eigenvalues give the implied timescales, its stationary eigenvector the equilibrium populations, and the whole object reconstructs long-time kinetics from short simulations.

The pipeline: featurize (distances, dihedrals, contacts) → tICA → cluster (k-means, typically $10^2$–$10^3$ microstates) → estimate $T(\tau)$ with a reversibility constraint → validate → coarse-grain to macrostates (PCCA+).

```python
import numpy as np

def implied_timescales(dtrajs, lags, n_states, n_timescales=5):
    """Implied timescales versus lag time: the MSM's central validation.
    Convergence to a plateau indicates Markovianity at that lag."""
    out = {}
    for lag in lags:
        C = np.zeros((n_states, n_states))
        for d in dtrajs:
            for a, b in zip(d[:-lag], d[lag:]):
                C[a, b] += 1.0
        C = 0.5 * (C + C.T)                                  # enforce detailed balance
        row = C.sum(axis=1, keepdims=True)
        T = C / np.maximum(row, 1e-12)
        evals = np.sort(np.abs(np.linalg.eigvals(T)))[::-1]
        evals = np.clip(evals[1 : n_timescales + 1], 1e-12, 1 - 1e-12)
        out[lag] = -lag / np.log(evals)
    return out
```

Validation is mandatory and consists of: implied timescales flat in lag time; a Chapman–Kolmogorov test ($T(k\tau) \approx T(\tau)^k$ within error); and enough statistics per state that the transition counts are not dominated by single observations. An MSM built without these is a clustering of a trajectory, not a kinetic model.

## Adaptive sampling and weighted ensemble

**Adaptive sampling** runs short trajectories, builds an MSM, and launches the next round from the least-sampled or highest-uncertainty states. It converges to a global kinetic picture without bias and parallelizes perfectly, which is why distributed-computing projects use it.

**Weighted ensemble** partitions the coordinate into bins and maintains a target number of weighted trajectories per bin, splitting walkers that advance and merging those that fall back. Because weights are tracked exactly, the resulting rates and free energies are unbiased with no reweighting needed, and it reaches rare events (unbinding, in particular) at a cost far below brute force.

## Reweighting

Any biased simulation needs the bias removed to recover equilibrium averages:

$$\langle A \rangle = \frac{\left\langle A\, e^{\beta V(s)} \right\rangle_{\text{biased}}}{\left\langle e^{\beta V(s)} \right\rangle_{\text{biased}}}$$

The exponential reweighting is dominated by rare high-weight frames, so effective sample size collapses when the bias is large. Report it:

$$N_{\text{eff}} = \frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2}$$

An $N_{\text{eff}}$ of 50 from a $10^6$-frame trajectory means the reweighted average rests on 50 independent observations, whatever its apparent precision.

For well-tempered metadynamics the time-dependent bias requires the $c(t)$ reweighting factor (PLUMED's `CALC_RCT`); for umbrella sampling and replica exchange, MBAR is the correct estimator (Ch. 168).

## Choosing a method

| Situation | Method |
|---|---|
| Known 1–2D path, want a PMF | umbrella sampling with MBAR |
| Unknown path, want a free-energy surface | well-tempered metadynamics or OPES |
| Conformational sampling with no good CV | REST2, or adaptive sampling with an MSM |
| Rates and mechanism | MSM from many short trajectories, or weighted ensemble |
| Residence time / $k_{\text{off}}$ (Ch. 171) | weighted ensemble, τ-RAMD for ranking, infrequent metadynamics for rates |
| Relative binding affinity within a series | alchemical FEP (Ch. 168), not this chapter's methods |
| Absolute binding affinity | ABFE with restraints, or a PMF along an unbinding path with the standard-state correction |

Two closing cautions. **Convergence in the CV is not convergence**: a flat profile along $s$ with an unsampled orthogonal slow mode is a confident wrong answer, and the check is to run from independent starting structures and compare. **Infrequent metadynamics gives rates** only if the bias never enters the transition state, which must be verified by the Kolmogorov–Smirnov test on the acceleration-factor distribution rather than assumed.
