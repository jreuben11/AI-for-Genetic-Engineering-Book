# Chapter 207 - Sampling Conformational Space with Physics

- [Markov state models](#markov-state-models)
  - [Building the state decomposition](#building-the-state-decomposition)
  - [Validating an MSM](#validating-an-msm)
- [Adaptive sampling](#adaptive-sampling)
- [How much simulation is enough](#how-much-simulation-is-enough)
  - [Enhanced sampling as the alternative](#enhanced-sampling-as-the-alternative)

Molecular dynamics integrates Newton's equations on a force field (Ch. 190) and, given infinite time, samples $p(\mathbf{x}) \propto e^{-\beta U}$. The practical problem is that the slowest process of interest is usually the one that determines function, and it is usually slower than any single trajectory affordable. A 1 µs trajectory of a kinase does not observe a DFG flip; a 100 ns trajectory of a protein with a 10 µs loop closure observes one basin and reports it as the ensemble.

Two strategies address this without modifying the Hamiltonian. Run many short trajectories from well-chosen starting points and stitch their statistics together with a Markov state model. Or bias the dynamics along a collective variable and reweight — the subject of Ch. 191 and, for reactions, Ch. 226. This chapter covers the first, together with the convergence diagnostics that decide when a population claim is admissible.

## Markov state models

An MSM discretizes configuration space into $n$ states and estimates the matrix of conditional transition probabilities at lag $\tau$:

$$T_{ij}(\tau) = P\left(\mathbf{x}(t+\tau) \in S_j \mid \mathbf{x}(t) \in S_i\right)$$

The stationary distribution $\pi$ satisfies $\pi^\top T = \pi^\top$ and is the discretized Boltzmann distribution; macrostate free energies follow from $\pi$ by the relation in Ch. 206. Eigenvalues $\lambda_i(\tau)$ of $T$ give implied timescales

$$t_i(\tau) = -\frac{\tau}{\ln \lambda_i(\tau)}$$

The first eigenvalue is 1 (stationarity); the remaining ones are the relaxation timescales of the slow processes, and their eigenvectors say which states exchange on each.

The critical property is that an MSM built from many short trajectories recovers long-timescale statistics, provided each trajectory is longer than the lag time and the state decomposition is fine enough that the Markov assumption holds at that lag. This is what makes distributed and adaptive sampling work: no single trajectory has to cross the barrier in one go, only enough trajectories have to cross it somewhere.

### Building the state decomposition

The standard pipeline is featurize, reduce, cluster, estimate, coarse-grain. Each step has a published failure mode.

*Featurization* turns coordinates into internal degrees of freedom: backbone and side-chain torsions, inverse or exponentiated pairwise distances, contact indicators. Cartesian coordinates are a poor choice because superposition injects artefacts. Feature choice is not arbitrary and can be scored objectively by the VAMP-2 score, which measures how much slow kinetic variance a featurization retains.

*Reduction* projects onto slow coordinates. Time-lagged independent component analysis (TICA; Pérez-Hernández et al. 2013, Schwantes and Pande 2013) solves the generalized eigenproblem for the linear combinations of mean-free features with maximal autocorrelation at lag $\tau$. TICA is the variational approach to conformational dynamics (VAC; Noé and Nüske 2013) restricted to linear functions and to reversible, equilibrium dynamics. VAMP (Wu and Noé, *J. Nonlinear Sci.* 2020) drops reversibility and supplies the VAMP-1, VAMP-2 and VAMP-E scores used for hyperparameter and feature selection. VAMPnets (Mardt et al., *Nat. Commun.* 2018) learn featurization and a soft state assignment end-to-end by maximizing the VAMP-2 score, replacing the whole reduce-and-cluster stage with a neural network.

*Clustering* is usually k-means on the leading TICA components, into a few hundred to a few thousand microstates. Too few microstates and the Markov assumption fails at any accessible lag; too many and transition counts become too sparse to estimate.

*Estimation* is maximum-likelihood or Bayesian estimation of $T(\tau)$, with a reversibility constraint where equilibrium is assumed. Bayesian estimation supplies the error bars that make the validation tests below meaningful.

*Coarse-graining* with PCCA+ merges microstates into metastable macrostates by the sign structure of the leading eigenvectors. Transition path theory then gives committors and reactive fluxes between macrostates, which is where mechanism, as opposed to population, appears.

```python
import numpy as np
from deeptime.decomposition import TICA, vamp_score_cv
from deeptime.clustering import KMeans
from deeptime.markov import TransitionCountEstimator
from deeptime.markov.msm import MaximumLikelihoodMSM, BayesianMSM

def build_msm(features, lag=50, n_components=4, n_states=200, seed=0):
    """features: list of (n_frames, n_features) arrays, one per trajectory."""
    tica = TICA(lagtime=lag, dim=n_components).fit_fetch(features)
    ys = [tica.transform(f) for f in features]
    km = KMeans(n_clusters=n_states, fixed_seed=seed, n_jobs=-1).fit_fetch(np.concatenate(ys))
    dtrajs = [km.transform(y) for y in ys]
    counts = TransitionCountEstimator(lagtime=lag, count_mode="effective").fit_fetch(dtrajs)
    msm = MaximumLikelihoodMSM(reversible=True).fit_fetch(counts.submodel_largest())
    bmsm = BayesianMSM(n_samples=100).fit_fetch(counts.submodel_largest())
    return tica, km, dtrajs, msm, bmsm

def implied_timescales(dtrajs, lags, n_its=4):
    """Implied timescales versus lag. A plateau is necessary, not sufficient, for Markovianity."""
    out = {}
    for lag in lags:
        counts = TransitionCountEstimator(lagtime=lag, count_mode="effective").fit_fetch(dtrajs)
        msm = MaximumLikelihoodMSM(reversible=True).fit_fetch(counts.submodel_largest())
        out[lag] = msm.timescales(k=n_its)
    return out

def select_features(feature_sets, lag=50, dim=4):
    """Rank candidate featurizations by cross-validated VAMP-2 score."""
    return {
        name: float(np.mean(vamp_score_cv(TICA(lagtime=lag, dim=dim), trajs, blocksplit=True, n=5)))
        for name, trajs in feature_sets.items()
    }
```

### Validating an MSM

Two tests gate every population claim made from an MSM.

**Implied timescale convergence.** Plot $t_i(\tau)$ against $\tau$. If the model is Markovian at lag $\tau$, the timescales are independent of $\tau$ beyond that point. A rising, unconverged curve means the discretization is too coarse — states are being lumped across a barrier, and the model underestimates the slow timescale. A plateau is necessary but not sufficient: a model that has never visited a basin has no timescale to report for it.

**Chapman-Kolmogorov test.** Compare the $k$-step propagation $T(\tau)^k$ against the directly estimated $T(k\tau)$, on PCCA+ macrostates, with Bayesian error bars (Prinz et al., *J. Chem. Phys.* 2011). Agreement within error is the strongest available internal evidence that the model propagates correctly. Disagreement localized to one macrostate usually means that macrostate is not metastable and should be split.

Neither test detects a basin that was never sampled. For that, the only honest instruments are independent replicates started from different configurations and a comparison of the resulting stationary distributions, which is the sampling-exhaustiveness logic formalized for integrative modelling in Ch. 240.

## Adaptive sampling

Uniform sampling spends most of its time in the deepest basin. Adaptive sampling runs in rounds: simulate, build a model, choose new starting configurations by a criterion, simulate again. The criteria differ in what they optimize.

*Least-counts* reseeds from the microstates with the fewest visits, which drives exploration toward the frontier of the discovered state space. It finds new states quickly and estimates their populations badly, because it deliberately oversamples rare regions.

*Uncertainty-based* criteria reseed where the Bayesian MSM's posterior over a target quantity — a timescale, a mean first-passage time, a population — has the widest spread. This optimizes the precision of that quantity rather than coverage.

*Bandit formulations* treat each microstate as an arm with an unknown payoff in new-state discovery and apply an explore-exploit rule, which removes the hand-tuning of how aggressively to chase the frontier.

The common and essential point: adaptive sampling produces trajectory data that is *not* drawn from the equilibrium distribution. The starting configurations were chosen by a non-equilibrium criterion, so raw frame counts are meaningless as populations. The MSM is what restores equilibrium statistics, by estimating transition probabilities — which are local and insensitive to how the initial conditions were chosen — and solving for $\pi$. Reporting frame-count populations from an adaptive campaign is a common and serious error.

```python
import numpy as np

def least_counts_seeds(dtrajs, n_states, n_seeds, frames_by_state=None, rng=None):
    """Pick n_seeds restart frames from the least-visited discovered microstates."""
    rng = np.random.default_rng() if rng is None else rng
    counts = np.bincount(np.concatenate(dtrajs), minlength=n_states).astype(float)
    discovered = np.flatnonzero(counts > 0)
    order = discovered[np.argsort(counts[discovered])]
    chosen = order[:n_seeds] if len(order) >= n_seeds else rng.choice(order, n_seeds, replace=True)
    if frames_by_state is None:
        return chosen
    return [frames_by_state[s][rng.integers(len(frames_by_state[s]))] for s in chosen]

def population_uncertainty(bayesian_msm, macrostate_sets):
    """Posterior sd of macrostate populations, for uncertainty-driven reseeding."""
    samples = np.array([m.stationary_distribution for m in bayesian_msm.samples])
    return {k: float(samples[:, list(idx)].sum(axis=1).std()) for k, idx in macrostate_sets.items()}
```

## How much simulation is enough

There is no general answer, but there are defensible bounds and a reporting standard.

The quantity that matters is not aggregate simulation time but the number of independent transitions observed across the barrier of interest. A free-energy difference estimated from $n$ observed crossings has a statistical error scaling as $n^{-1/2}$, so ten crossings give roughly 30% error in the rate and a few tenths of a kcal/mol in $\Delta G$ at best. Aggregate microseconds with zero crossings give no information about the barrier at all, however impressive the number.

Three statements should accompany any population claim from simulation: the number of independent trajectories and their individual lengths, the number of observed transitions between the macrostates being compared, and the implied-timescale and Chapman-Kolmogorov diagnostics at the chosen lag. A reported $\Delta G$ without these is not interpretable.

For reference magnitudes on the cost side, BioEmu's authors contrast their own sub-GPU-hour inference against 2,000 to more than 100,000 GPU-hours for the molecular dynamics used as reference for the same systems (Lewis et al., *Science* 2025) — four to five orders of magnitude, which is the economic pressure behind the whole of Ch. 208-212.

### Enhanced sampling as the alternative

Where a good collective variable exists, biasing is far cheaper than brute force. Umbrella sampling, metadynamics, replica exchange and their variants are covered in Ch. 191; their use for reaction barriers is Ch. 226. The relevant interaction with this chapter is hybrid: AF2RAVE learns a collective variable from short unbiased trajectories seeded by a structure predictor and then runs well-tempered metadynamics on it (Ch. 208), and BioEmu-seeded short simulations feed an MSM to recover populations the generative model does not provide (Ch. 211). In both cases the generative model supplies starting configurations and the physics supplies the weights.

A note on the bias-transfer shortcut, since it recurs: AF2RAVE froze the wild-type metadynamics bias and reused it as a static bias for DDR1 mutants (Vani et al., *J. Chem. Inf. Model.* 2024). This is legitimate only if the mutation does not change the geometry of the barrier in the biased coordinate, which the authors note was assumed and not validated. The same caveat applies to any campaign that reuses a collective variable or bias across variants.
