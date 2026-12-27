# Chapter 211 - Hybrid Generative-Physics Workflows

- [The seeding pattern](#the-seeding-pattern)
- [Reweighting generated ensembles](#reweighting-generated-ensembles)
- [Conditioning physics on structure prediction](#conditioning-physics-on-structure-prediction)
- [When the hybrid is worth it](#when-the-hybrid-is-worth-it)

A generative model supplies configurations cheaply and weights unreliably. Physics supplies weights rigorously and configurations expensively. The productive composition uses each for what it does: generate to discover the state space, simulate to measure it.

## The seeding pattern

The workflow has five steps and each has a decision that changes the outcome.

1. Generate a few hundred to a few thousand backbones with an emulator (Ch. 209) or a perturbed predictor (Ch. 208).
2. Add side chains, if the generator is backbone-only. This is where the plasmepsin II and GlyT1 failures in Ch. 210 originate: a packer samples rotamers conditioned on a fixed backbone and will not produce the flipped tryptophan or tyrosine that gates the functional change.
3. Select seeds. Cluster in a slow-coordinate space — slow feature analysis or TICA on contacts — and pick one structure per cluster, so that the simulation budget covers the discovered basins rather than concentrating on the most-generated one.
4. Run short unbiased MD from each seed. The individual length must exceed the MSM lag time; the aggregate must be enough to observe transitions between the basins being compared.
5. Build an MSM and read populations from its stationary distribution (Ch. 207).

Step 5 is the point of the exercise. The MSM estimates transition probabilities, which are local and insensitive to how the starting configurations were chosen, and solves for $\pi$. This is what converts a biased sample of configurations into a statistically defensible set of populations, and it is why free energies from a seeded campaign are admissible where free energies from raw generative sample frequencies are not.

The measured outcome of this pattern, from the audit in Ch. 210 (bioRxiv 10.64898/2026.01.07.698041): 50 seeds × 100 ns = 5 µs of MD from BioEmu backbones captured the DFG-in to DFG-out transition in apo BRAF and CDK2, which 8 µs over 80 reduced-MSA AF2 seeds did not. Where the functional change is governed by a side chain, the ordering reverses, and reduced-MSA AF2 seeding won on GlyT1 and plasmepsin II. Neither seeding source dominates; the diagnostic is whether the conformational change is a backbone rearrangement or a rotamer event.

```python
"""Seed selection from a generated ensemble, in a slow-coordinate space.

Clustering in Cartesian or RMSD space concentrates seeds on the dominant basin.
Clustering on contact features reduced by TICA spreads them over the slow
degrees of freedom, which is what the simulation budget should cover.
"""
import numpy as np
from deeptime.decomposition import TICA
from deeptime.clustering import KMeans


def contact_features(coords: np.ndarray, cutoff: float = 10.0, min_sep: int = 3) -> np.ndarray:
    """Exponentiated CA-CA distances for residue pairs separated in sequence.
    coords: (n_structures, n_residues, 3)."""
    n = coords.shape[1]
    i, j = np.triu_indices(n, k=min_sep)
    d = np.linalg.norm(coords[:, i, :] - coords[:, j, :], axis=-1)
    return np.exp(-d / cutoff)


def choose_seeds(coords: np.ndarray, n_seeds: int = 50, lag: int = 1, dim: int = 4, seed: int = 0):
    """Return indices of representative structures, one per cluster centre.

    lag=1 is correct for an unordered generated ensemble: there is no time axis,
    so TICA degenerates to a PCA-like projection weighted by feature covariance.
    Use a real lag only when the input is an ordered trajectory.
    """
    feats = contact_features(coords)
    y = TICA(lagtime=lag, dim=dim).fit_fetch(feats).transform(feats)
    km = KMeans(n_clusters=n_seeds, fixed_seed=seed, n_jobs=-1).fit_fetch(y)
    centres = km.cluster_centers
    return [int(np.argmin(np.linalg.norm(y - c, axis=1))) for c in centres], y
```

The `lag=1` note is a real trap. TICA is defined on time-lagged correlations; applied to an unordered set of generated structures there is no meaningful lag, and the projection it returns is a covariance-weighted linear map rather than a kinetic one. It is still a reasonable basis for spreading seeds, but it should not be described as a slow-mode decomposition of the generated ensemble.

## Reweighting generated ensembles

Where the generator has no likelihood, three correction routes exist, in increasing rigour and cost.

*Energy-based rescoring* evaluates $U(\mathbf{x})$ on each generated structure with a force field and reweights by $e^{-\beta U}$. This is wrong, and the reason is instructive: the correct weight is $e^{-\beta U}/q(\mathbf{x})$, and discarding the unknown $q$ means the result is not an equilibrium average of anything. It also fails numerically, because generated structures carry small clashes that dominate $U$ and the weights collapse onto a handful of samples. Energy minimization before rescoring removes the clashes and also removes the entropic information, biasing toward narrow basins.

*Experimental reweighting* applies maximum-entropy or Bayesian reweighting against a measured observable (Ch. 246). This does not require $q$, because it reweights relative to the generated ensemble as a prior rather than relative to the Boltzmann distribution. It is well posed and it is what cryo-EM-restrained generation does — Bayesian reweighting of a BioEmu ensemble against cryo-EM maps for GlyT1 in the audit above, and test-time supervision of Boltz-2 on cryo-EM density (arXiv:2605.09832). The result is an ensemble consistent with that experiment, not an equilibrium ensemble, and the distinction is the whole subject of Ch. 246.

*Seeded MSM*, as above. The only route that yields a defensible equilibrium population without an experimental restraint.

Post-hoc physics rectification of generated ensembles is an active line (bioRxiv 10.64898/2026.03.24.714034) and addresses the population bias documented in Ch. 210 directly; it sits between the first and third routes in cost and makes assumptions that should be read before use.

## Conditioning physics on structure prediction

The complementary direction uses the predictor inside the simulation rather than before it.

AF2RAVE (Ch. 208) uses reduced-MSA AF2 to find the states and a learned collective variable plus well-tempered metadynamics to weight them, reproducing the DFG-preference sign flip across DDR1 mutants that AF2 output frequencies get wrong. The lesson is generic: the predictor is a state-discovery device and the enhanced sampling is the measurement.

Test-time supervision fits the predictor to experimental density at inference rather than retraining it, which turns a structure predictor into a restrained ensemble generator (Ch. 244). The interpretive caution is the same as for any restrained ensemble: the result reproduces the restraint by construction, so the restraint cannot also validate it.

## When the hybrid is worth it

Against pure generation, the hybrid costs microseconds of MD and buys populations whose error bars mean something. Against pure MD, it costs a generative pass and buys coverage of basins that uniform seeding would not reach within the budget.

It is worth it when the question is a free-energy difference between states that are all discoverable — relative stability of two kinase conformations, the cost of opening a cryptic pocket, the population shift caused by a mutation. It is not worth it when the states are not discoverable by the generator, because no amount of downstream simulation recovers a basin that no seed was near. Fold switchers and side-chain-gated changes are the documented cases.

The honest reporting standard for a hybrid result is the union of both methods' standards: which generator and version, how seeds were selected, the number and length of trajectories, the number of observed transitions between the compared macrostates, and the MSM validation (implied timescales, Chapman-Kolmogorov). A free energy quoted without the transition count is a number without an error bar.
