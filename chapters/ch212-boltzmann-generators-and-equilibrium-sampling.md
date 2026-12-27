# Chapter 212 - Boltzmann Generators and Equilibrium Sampling

- [The original construction](#the-original-construction)
- [Flow matching and equivariance](#flow-matching-and-equivariance)
- [Transferability and its price](#transferability-and-its-price)
- [Trajectory generators as asymptotically exact samplers](#trajectory-generators-as-asymptotically-exact-samplers)
- [Benchmarking against trajectory models](#benchmarking-against-trajectory-models)
- [Sampling versus likelihood, as a design axis](#sampling-versus-likelihood-as-a-design-axis)

A Boltzmann generator is a model with a tractable likelihood $q(\mathbf{x})$, which is what makes its samples correctable. Draw $\mathbf{x} \sim q$, compute $U(\mathbf{x})$, and the importance weight $w \propto e^{-\beta U(\mathbf{x})}/q(\mathbf{x})$ turns any sample into an asymptotically unbiased equilibrium estimator. No reaction coordinate is required and samples are i.i.d. rather than serially correlated. The cost of the likelihood is architectural: the model must be a normalizing flow or something else with an exact change-of-variables, which constrains expressiveness relative to a diffusion model.

The distinction from the emulators of Ch. 209 is not a matter of degree. An emulator cannot be reweighted at all, so its calibration is a fixed property to be audited. A generator's calibration is a tunable: poor overlap with the target shows up as a low effective sample size, and more samples improve the estimate.

## The original construction

Boltzmann generators train an invertible network between a latent Gaussian and configuration space with a mixture of two losses (Noé et al., *Science* 2019, doi 10.1126/science.aaw1147; arXiv:1812.01729). The energy-based loss is the reverse KL divergence to the Boltzmann density, which requires only $U$ and no samples and therefore teaches the model where the low-energy regions are. The example-based loss is maximum likelihood on available MD samples, which teaches it the regions the simulation visited. Training on reverse KL alone mode-collapses, because reverse KL is zero-forcing: a model that covers one basin perfectly and ignores another incurs little penalty. Training on forward KL alone cannot discover anything the samples did not contain. The mixture is the method.

Two estimators follow from the likelihood. Importance reweighting gives equilibrium expectations and the Kish effective sample size (Ch. 206) reports their reliability. Where two thermodynamic states are being compared, the Bennett acceptance ratio and its multistate generalization take the same weights and extract a free-energy difference with lower variance than one-sided exponential averaging — the connection to the alchemical machinery of Ch. 222.

## Flow matching and equivariance

Training normalizing flows by maximum likelihood is expensive because it requires the Jacobian determinant at every step. Flow matching regresses a vector field against a known conditional probability path instead, making training simulation-free, and the likelihood is recovered at inference by integrating the divergence.

Equivariant flow matching builds the symmetry in: an E($n$)-equivariant continuous normalizing flow with optimal-transport couplings between prior and target respects the permutation symmetry of identical particles and the rotational symmetry of the physics (Klein et al., NeurIPS 2023, arXiv:2306.15030). Without equivariance the model spends capacity learning that a rotated configuration has the same energy.

## Transferability and its price

The practically important question is whether a generator trained on some molecules works on others. Transferable Boltzmann Generators (Klein and Noé, NeurIPS 2024, arXiv:2406.14426) address this by encoding atom types and topology fully, making most particles distinguishable — the "TBG + full" variant.

The reported effective sample sizes are the honest statement of where this field stands. On alanine dipeptide over five runs, with a classical force field, a backbone-conditioned Boltzmann generator reaches relative ESS 1.56 ± 0.30% and TBG + full reaches 6.03 ± 1.34%; with semi-empirical GFN2-xTB energies, 0.50 ± 0.13% and 1.03 ± 0.17%. On eight unseen dipeptides, TBG gives ESS 0.48 ± 0.59% with 13 ± 18% of configurations correct, TBG + backbone 0.58 ± 1.04% and 17 ± 21%, and TBG + full **15.29 ± 9.27%** (range 4.08-31.93%) with **98 ± 2%** correct configurations (94-100%). TBG + full always found all metastable states of the unseen test peptides.

Read that table carefully. A relative ESS of 15% on a dipeptide is a genuine achievement and it means that 1,000 samples carry the statistical weight of 150. The methods it replaces run for microseconds on a molecule with three torsional degrees of freedom. The authors state the limitation directly: scaling beyond dipeptides is unaddressed, and coarse-graining destroys the explicit energy, converting a Boltzmann *generator* into a Boltzmann *emulator* with no reweighting available.

```python
import numpy as np

KT_KCAL = 0.001987204259 * 298.15


def importance_weights(log_q, energies_kcal, kT=KT_KCAL):
    """Unnormalized log weights for samples drawn from a model with tractable log-density."""
    return -np.asarray(energies_kcal, dtype=float) / kT - np.asarray(log_q, dtype=float)


def reweighted_mean(observable, log_weights):
    lw = np.asarray(log_weights, dtype=float)
    w = np.exp(lw - lw.max())
    w /= w.sum()
    return float(np.sum(w * np.asarray(observable, dtype=float)))


def relative_ess(log_weights):
    lw = np.asarray(log_weights, dtype=float)
    w = np.exp(lw - lw.max())
    return float(w.sum() ** 2 / (np.square(w).sum() * len(w)))


def bar_free_energy(work_forward, work_reverse, kT=KT_KCAL, tol=1e-10, max_iter=500):
    """Bennett acceptance ratio. Works in units of kT internally; returns kcal/mol.

    work_forward: W(0->1) for samples from state 0; work_reverse: W(1->0) for samples from 1.
    """
    wf = np.asarray(work_forward, dtype=float) / kT
    wr = np.asarray(work_reverse, dtype=float) / kT
    nf, nr = len(wf), len(wr)
    m = np.log(nf / nr)
    df = 0.0
    for _ in range(max_iter):
        a = -np.logaddexp(0.0, m + wf - df).sum()
        b = -np.logaddexp(0.0, -m - wr + df).sum()
        new = df + (np.log(nr) + b) - (np.log(nf) + a)
        if abs(new - df) < tol:
            df = new
            break
        df = new
    return float(df * kT)
```

`bar_free_energy` is the estimator any alchemical or reweighted comparison should use in preference to exponential averaging, which converges from one side and is dominated by rare samples in the tail — the same pathology that a low ESS reports.

## Trajectory generators as asymptotically exact samplers

Timewarp takes a different route to exactness: it learns a conditional flow $p_\theta(\mathbf{x}_{t+\tau} \mid \mathbf{x}_t)$ and uses it as a *proposal* in a Metropolis-Hastings chain on the augmented Boltzmann distribution, with Gibbs resampling of auxiliary velocities (Klein et al., NeurIPS 2023, arXiv:2302.01170). The acceptance test supplies exactness, so the learned model need not be calibrated — only good enough to propose acceptable moves.

Architecturally it is RealNVP affine coupling layers whose scale and translate functions are permutation-equivariant "atom transformers" using RBF-distance kernel attention at several lengthscales in place of dot-product attention; translation invariance by mean subtraction, rotation invariance by augmentation.

Training data: OpenMM implicit solvent, amber-14, 310 K, 0.5 fs integrator, with $\tau = 0.5$ ns for alanine dipeptide and dipeptides and 50 ps for tetrapeptides; one AD, about 200 dipeptides, about 1,400 tetrapeptides, tested on 100 dipeptides and 30 tetrapeptides.

Results split sharply by mode. In MCMC mode, ESS per second improves over MD by about 7× for alanine dipeptide and a median of about 5× for dipeptides (QW 5×, HT 33×); on tetrapeptides only about a third of peptides speed up at all. Acceptance rates are about 2% for AD, 0.03-2% for dipeptides and typically below 1% — the asymptotic exactness is paid for in rejections, and the rate is sensitive to $\tau$. In unbiased exploration mode, dropping the MH test, median speedup rises to about 600× for dipeptides and about 50× for tetrapeptides, but the samples are then biased: free energies are less accurate and potential energies run slightly high.

Documented failures: MCMC misses metastable states on about ten tetrapeptides; transition states are poorly sampled, because the proposal is trained on frame pairs at lag $\tau$ and barrier-top configurations are rare in that distribution; occasional L-to-D chirality flips occur and are caught by an explicit check.

## Benchmarking against trajectory models

MDGen reports a cross-method comparison on backbone torsion Jensen-Shannon divergence for tetrapeptides: MDGen 0.130, Timewarp 0.325, ITO 0.564, against 0.145 for a 10 ns MD replicate (Jing et al., NeurIPS 2024, arXiv:2409.17808). A model indistinguishable from an independent replicate of the reference simulation is at the dataset's ceiling, and MDGen's 0.130 is below the replicate value — which says more about the variance of 10 ns replicates than about the model exceeding MD.

## Sampling versus likelihood, as a design axis

| Property | Boltzmann generator | MH-corrected trajectory model | Emulator |
|---|---|---|---|
| Tractable $q(\mathbf{x})$ | Yes | Not required | No |
| Asymptotically unbiased | By reweighting | By acceptance test | No |
| Reliability statistic | Relative ESS | Acceptance rate | None intrinsic |
| Correctable with more samples | Yes | Yes | No |
| Demonstrated scale | Dipeptides | Tetrapeptides | Whole proteins, complexes |
| Requires explicit $U$ | Yes | Yes | No |

The trade is stark and currently unresolved. Exactness is available on molecules with a handful of torsions; protein-scale generation is available without it. The methods that bridge the gap in practice are the hybrids of Ch. 211, where the exactness lives in a Markov state model built from physics rather than in the generative model itself.

Scaling work continues — scalable generative sampling of molecular equilibrium ensembles (arXiv:2611.35022) among others — and the figure to extract from any new entry is the one the field reports honestly: relative ESS, or acceptance rate, on a system larger than a tetrapeptide.
