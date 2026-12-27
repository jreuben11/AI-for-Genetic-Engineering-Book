# Chapter 253 - Fitting, Identifiability, and Validation

- [Two kinds of non-identifiability](#two-kinds-of-non-identifiability)
- [Testing structural identifiability](#testing-structural-identifiability)
- [Profile likelihood](#profile-likelihood)
- [Prediction, not parameters](#prediction-not-parameters)
- [Designing experiments that identify](#designing-experiments-that-identify)
- [The standard of evidence](#the-standard-of-evidence)

A parameter estimate without an identifiability analysis is a number with no error bar and often no meaning. This chapter is the quality standard for everything in Part XXIX and, by extension, for the hybrid models of Part XXXII, where the same pathologies appear in a form that is harder to detect.

## Two kinds of non-identifiability

**Structural non-identifiability** is a property of the model and observation function alone, independent of data quality or quantity. Two parameter vectors $\theta_1 \neq \theta_2$ produce identical output trajectories for all inputs and all times. The classic case: a model observing only $y = c \cdot x$ where $x$ is produced at rate $k$ cannot identify $c$ and $k$ separately, only the product. No amount of data fixes this; the model must be reparameterized.

**Practical non-identifiability** is a property of the model *and the data*. The parameter is structurally identifiable but the available measurements do not constrain it within finite bounds at the chosen confidence level. More or better data fixes this, and the analysis says what data.

The distinction matters because the remedies differ: reparameterize versus measure. Conflating them leads to the common failure of collecting more data for a structurally non-identifiable model, which cannot help.

## Testing structural identifiability

The output and its time derivatives generate the observable information. For $\dot{x} = f(x,\theta,u)$, $y = h(x,\theta)$, the successive Lie derivatives

$$L^0_f h = h, \qquad L^{k+1}_f h = \frac{\partial L^k_f h}{\partial x} f$$

stacked up to order $n-1$ give the observability–identifiability matrix

$$\mathcal{O} = \frac{\partial}{\partial (x_0, \theta)} \begin{pmatrix} L^0_f h \\ L^1_f h \\ \vdots \\ L^{n_x + n_\theta - 1}_f h\end{pmatrix}.$$

Full column rank at a generic point implies local structural identifiability of $(x_0, \theta)$ jointly; rank deficiency of $d$ implies a $d$-dimensional manifold of indistinguishable parameter vectors, and the null space identifies which combinations are unconstrained. Tools: STRIKE-GOLDD (Villaverde et al., *PLoS Computational Biology* 2016) for the Lie-derivative route including unknown inputs, SIAN (Hong et al., *Bioinformatics* 2019) for a probabilistic differential-algebra test that distinguishes global from local identifiability, DAISY and GenSSI for the differential-algebra and generating-series approaches.

Automatic differentiation makes the rank test cheap enough to run on every model before fitting:

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

def identifiability_rank(f, h, x0, theta, n_lie=None, tol=1e-8):
    """Rank of the observability-identifiability matrix at (x0, theta).
    f(x, theta) -> dx/dt ;  h(x, theta) -> observables."""
    nx, nt = x0.size, theta.size
    n_lie = n_lie if n_lie is not None else nx + nt

    # L^{k+1}_f h = (d/dx L^k_f h) . f, obtained as a JVP of the previous
    # derivative in the direction f(x, theta).
    funcs = [lambda x, th: h(x, th)]
    for _ in range(n_lie - 1):
        prev = funcs[-1]
        def nxt(x, th, prev=prev):
            _, d = jax.jvp(lambda xx: prev(xx, th), (x,), (f(x, th),))
            return d
        funcs.append(nxt)

    rows = []
    for g in funcs:
        Jx = jax.jacfwd(lambda x: g(x, theta))(x0)
        Jt = jax.jacfwd(lambda th: g(x0, th))(theta)
        rows.append(jnp.concatenate([jnp.atleast_2d(Jx), jnp.atleast_2d(Jt)], axis=1))
    O = jnp.concatenate(rows, axis=0)
    s = jnp.linalg.svd(O, compute_uv=False)
    rank = int(jnp.sum(s > tol * s[0]))
    _, _, Vt = jnp.linalg.svd(O, full_matrices=True)
    null_space = Vt[rank:]                     # unconstrained directions
    return rank, nx + nt, null_space

# Example: dA/dt = -k1*A, dB/dt = k1*A - k2*B, observe y = c*B.
def f(x, th):
    k1, k2, c = th
    return jnp.array([-k1 * x[0], k1 * x[0] - k2 * x[1]])

def h(x, th):
    return jnp.array([th[2] * x[1]])

x0 = jnp.array([1.0, 0.0])
theta = jnp.array([0.7, 0.3, 2.0])
rank, dim, null = identifiability_rank(f, h, x0, theta)
print(rank, dim)
print(jnp.round(null, 3))   # null direction mixes A(0) and c: only c*A(0) is identifiable
```

The null-space rows name the problem. A null direction supported on $\{c, A_0\}$ with opposite signs says only the product is identifiable, which tells you to fit $cA_0$ as one parameter.

The rank test is local and generic: it holds at the evaluation point, and a parameter vector sitting on a measure-zero degenerate set (a rate constant at exactly zero, two rates exactly equal) can show spurious rank deficiency. Evaluate at two or three random points in the plausible region and take the maximum rank.

## Profile likelihood

For practical identifiability the instrument is the profile likelihood. For parameter $\theta_i$, fix it on a grid and re-optimize all others:

$$\mathrm{PL}(\theta_i) = \min_{\theta_{j \neq i}} \mathrm{NLL}(\theta).$$

The likelihood-based confidence interval at level $\alpha$ is $\{\theta_i : 2[\mathrm{PL}(\theta_i) - \mathrm{NLL}(\hat{\theta})] < \chi^2_{1,\alpha}\}$ — threshold 3.84 at 95% for a pointwise interval, $\chi^2_{n_\theta,\alpha}$ for a simultaneous one (Raue et al., *Bioinformatics* 2009). Three shapes and their readings:

- **Parabolic, closing on both sides**: identifiable. The interval is the result.
- **Flat over a range**: structurally non-identifiable. The re-optimized parameters along the flat direction trace the indistinguishability manifold, and plotting them against $\theta_i$ reveals the functional relation to reparameterize away.
- **Closing on one side only**: practically non-identifiable. The parameter has a bound, not an estimate. Report the bound.

Profiles are expensive — one optimization per grid point per parameter — and are the single highest-value expenditure in the fitting workflow. Warm-start each grid point from the neighbouring solution, which also keeps the profile on a continuous branch rather than jumping between optima.

Bayesian posteriors give the same information when sampling has converged, and the marginal posterior of a non-identifiable parameter is the prior reshaped by the likelihood along identifiable directions. The failure mode is specific: an improper or very broad prior on a non-identifiable parameter gives a sampler that never mixes, and a well-chosen prior gives a tight posterior that is reporting the prior. Always run prior sensitivity on parameters whose posterior is tight and whose profile is flat.

## Prediction, not parameters

The quantity of interest is usually a prediction, not a parameter, and predictions can be identifiable when parameters are not. A model with an unconstrained $k_{\mathrm{cat}}/K_M$ split may predict the time course exactly, because only the ratio enters.

The **prediction profile likelihood** (Kreutz, Raue and Timmer) computes, for a prediction $z = g(\theta)$,

$$\mathrm{PPL}(z) = \min_{\theta: g(\theta) = z} \mathrm{NLL}(\theta),$$

and applies the same $\chi^2$ threshold. This is the correct uncertainty band for a model prediction and it is not obtainable by propagating parameter intervals, which ignores the correlations that make the prediction tight.

Report predictions with PPL bands. A model whose parameter intervals span orders of magnitude and whose prediction bands are narrow is useful; the reverse — tight parameters from a regularized fit, wide or unreported prediction bands — is the signature of a model that has been over-constrained by priors.

## Designing experiments that identify

Once the profiles are in hand, they say what to measure. The formal machinery: the Fisher information matrix

$$\mathcal{F}(\theta, \xi) = \sum_k \frac{1}{\sigma_k^2}\, \frac{\partial y_k}{\partial \theta}^\top \frac{\partial y_k}{\partial \theta}$$

over design $\xi$ (sampling times, inputs, which species to observe, perturbation doses). D-optimality maximizes $\det \mathcal{F}$, A-optimality minimizes $\mathrm{tr}\,\mathcal{F}^{-1}$, E-optimality maximizes the smallest eigenvalue — E is the one to use when the goal is to fix a specific non-identifiable direction, because that direction *is* the small eigenvalue.

For nonlinear models $\mathcal{F}$ depends on $\theta$, so the design is only optimal at the current estimate. Robust designs maximize the criterion over a parameter ensemble or in expectation under the posterior; sequential design alternates measurement and re-optimization and is what is actually done.

Three design levers in order of typical effect size for biochemical models:

1. **Which species to observe.** Adding an observable usually beats adding time points on an existing one by a wide margin, because it adds rows to $\mathcal{O}$ rather than reducing noise on existing rows.
2. **Perturbation.** A dose-response or a knockdown breaks correlations that a single trajectory cannot. Perturbations that move the system between dynamical regimes are the informative ones.
3. **Sampling schedule.** Concentrate points where the sensitivity trajectories differ, which is around transients, not at steady state. Evenly spaced sampling over a long trajectory spends most of its budget on the plateau.

## The standard of evidence

A kinetic or signalling model offered as support for a mechanistic claim should carry the following; anything missing is a gap the reader has to fill by assumption.

- **The model in an exchange format.** SBML with the parameter values used, deposited in BioModels, plus a PEtab problem if parameters were estimated. A model described only in a figure and a supplementary table is not reproducible, and the measured reusability of published models without these artefacts is poor (Ch. 268).
- **Structural identifiability result**, with the tool and the reparameterization applied.
- **Profile likelihoods** for every parameter whose value is interpreted, with the threshold stated and intervals reported as intervals, including one-sided ones.
- **Prediction bands** via PPL for every prediction that supports a conclusion.
- **Held-out validation on a perturbation**, not on withheld time points from a fitted trajectory. State what was held out and whether the model was re-fit.
- **Error model** stated and its parameters estimated, not assumed.
- **Multi-start convergence evidence**: the waterfall plot, or the fraction of starts reaching the reported optimum.
- **Where each fixed parameter came from**, with its assay conditions. "Taken from the literature" is not a provenance; BRENDA entry, organism, temperature and pH is.
- **Sensitivity analysis** that is global if parameters are uncertain over orders of magnitude, local only if they are not.

The honest negative result is worth stating explicitly: a model that fits, whose parameters are mostly practically non-identifiable, and whose predictions have wide bands, has established that the data are consistent with the proposed mechanism and nothing more. That is a legitimate and useful conclusion. Reporting the same model as having "determined" rate constants is the error, and it propagates — those values get mined into databases, reused as fixed parameters in the next model, and acquire a false provenance (Ch. 247).
