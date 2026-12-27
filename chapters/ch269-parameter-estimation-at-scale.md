# Chapter 269 - Parameter Estimation at Scale

- [Gradients](#gradients)
- [The landscape problem, and multiple shooting](#the-landscape-problem-and-multiple-shooting)
- [Global search](#global-search)
- [Bayesian inference](#bayesian-inference)
- [Likelihood-free and simulation-based inference](#likelihood-free-and-simulation-based-inference)
- [Identifiability, again](#identifiability-again)

Ch. 252 covered fitting a signalling model and Ch. 253 the identifiability analysis that must accompany it. This chapter is the computational problem: hundreds of parameters, stiff dynamics, a loss landscape that defeats naive optimization, and the methods that make inference possible when the likelihood is not available at all.

## Gradients

Everything scales through the gradient. For $L(\theta) = \sum_k \lVert y_k - h(x(t_k,\theta))\rVert^2_{\Sigma}$ with $\dot{x} = f(x,\theta)$:

**Forward sensitivities.** Integrate the $n_x \times n_\theta$ sensitivity system $\dot{s}_j = \partial_x f\, s_j + \partial_{\theta_j} f$ alongside the state. Cost scales with $n_\theta$; gives sensitivities at every time point, which the Fisher information of Ch. 253 needs. Use below roughly 20 parameters, or whenever the FIM is wanted.

**Adjoint sensitivities.** Integrate the adjoint $\dot{\lambda} = -(\partial_x f)^\top \lambda$ backwards with jumps at data points, then recover $\nabla_\theta L$ by quadrature. Cost scales with $n_x$ and is independent of $n_\theta$. This is what makes a 500-parameter model tractable.

Two correctness traps. The **continuous adjoint** solves the adjoint ODE and gives the gradient of the exact solution, which differs from the gradient of the numerical solution; with loose tolerances the mismatch breaks line searches. The **discrete adjoint** differentiates the solver's actual steps and is consistent with what the optimizer sees. And reconstructing the forward trajectory by integrating backwards from the final state (`BacksolveAdjoint` and equivalents) is numerically unstable for stiff systems, because the backwards problem's stiffness has the opposite sign — use checkpointed recursive adjoints instead, which trade memory for stability.

AMICI implements forward and adjoint sensitivities for SBML models with CVODES/IDAS and is the production tool for this in the SBML ecosystem; `diffrax` provides the equivalent inside JAX with `RecursiveCheckpointAdjoint` as the default and correct choice.

## The landscape problem, and multiple shooting

Fitting by integrating from $t_0$ to $t_{\mathrm{end}}$ and comparing to all data — *single shooting* — has a pathology that is independent of the optimizer. Sensitivity to the initial condition grows like $e^{\lambda t}$ for the system's largest Lyapunov exponent, so over a long horizon the loss becomes an extremely rough function of the parameters: a small parameter change moves the late trajectory enormously, and the gradient at the start of training points nowhere useful.

**Multiple shooting** splits $[t_0, t_{\mathrm{end}}]$ into $M$ intervals, introduces the state at each knot as an optimization variable $\hat{x}_m$, integrates each interval independently, and enforces continuity as constraints:

$$\min_{\theta, \{\hat{x}_m\}} \sum_k \lVert y_k - h(x_k)\rVert^2_\Sigma \quad \text{s.t.}\quad \phi(t_{m+1}; t_m, \hat{x}_m, \theta) - \hat{x}_{m+1} = 0.$$

The problem is larger — $n_\theta + M n_x$ variables — and far better conditioned, because no integration runs long enough for sensitivities to blow up, and the knot variables let early intervals fit their data without being dragged by later ones. Implementations either solve the constrained problem directly (SQP, interior point) or relax the constraints into a penalty term, which is simpler and introduces a penalty weight that must be annealed upward or the trajectory never becomes continuous.

**Curriculum strategies** make this more robust still: begin with many short intervals, fit, then progressively merge intervals and extend the horizon, carrying the solution forward. This has been shown to improve the robustness of training for neural and universal differential equations specifically (*Curriculum Multiple Shooting for Robust Training of Neural and Universal Differential Equations*, Crick Institute and ETH Zürich, 2026), where the problem is worse because the learned component can produce arbitrarily stiff intermediate dynamics during training.

```python
import jax
import jax.numpy as jnp
import diffrax as dfx
import optax
from functools import partial

jax.config.update("jax_enable_x64", True)

def make_segment_solver(rhs, rtol=1e-8, atol=1e-10):
    @partial(jax.jit, static_argnums=())
    def solve(y0, t0, t1, theta, ts_obs):
        sol = dfx.diffeqsolve(
            dfx.ODETerm(rhs), dfx.Kvaerno5(), t0=t0, t1=t1, dt0=(t1 - t0) / 100,
            y0=y0, args=theta,
            saveat=dfx.SaveAt(ts=ts_obs, t1=True),
            stepsize_controller=dfx.PIDController(rtol=rtol, atol=atol),
            adjoint=dfx.RecursiveCheckpointAdjoint(checkpoints=64),
            max_steps=10**6)
        return sol.ys[:-1], sol.ys[-1]        # observations, endpoint
    return solve


def multiple_shooting_loss(params, knots, obs_ts, obs_y, sigma, solve, w_cont):
    """params: (theta, x_hat) where x_hat is (M, n_x) of knot states.
    knots: (M+1,) interval boundaries. obs_ts/obs_y: lists per interval."""
    theta, x_hat = params
    data_term = 0.0
    cont_term = 0.0
    for m in range(len(knots) - 1):
        ys, y_end = solve(x_hat[m], knots[m], knots[m + 1], theta, obs_ts[m])
        if obs_y[m].size:
            data_term += 0.5 * jnp.sum(((obs_y[m] - ys) / sigma) ** 2)
        if m + 1 < x_hat.shape[0]:
            cont_term += 0.5 * jnp.sum((y_end - x_hat[m + 1]) ** 2)
    return data_term + w_cont * cont_term, (data_term, cont_term)


def fit_curriculum(rhs, theta0, y_data, t_data, sigma, n_x,
                   schedule=(16, 8, 4, 2, 1), steps=1500, lr=2e-2):
    """Progressively merge shooting intervals; carry theta and knot states forward.
    Continuity weight is annealed up within each stage."""
    solve = make_segment_solver(rhs)
    t0, t1 = float(t_data[0]), float(t_data[-1])
    theta = theta0

    for stage, M in enumerate(schedule):
        knots = jnp.linspace(t0, t1, M + 1)
        # Knot states initialized from data where available, else from the
        # previous stage's trajectory.
        idx = jnp.searchsorted(t_data, knots[:-1])
        x_hat = y_data[jnp.clip(idx, 0, len(t_data) - 1)][:, :n_x]

        obs_ts, obs_y = [], []
        for m in range(M):
            mask = (t_data >= knots[m]) & (t_data < knots[m + 1])
            obs_ts.append(t_data[mask]); obs_y.append(y_data[mask])

        params = (theta, x_hat)
        opt = optax.adam(lr)
        state = opt.init(params)
        grad_fn = jax.value_and_grad(multiple_shooting_loss, has_aux=True)

        for i in range(steps):
            w = 1.0 * (10.0 ** (3.0 * i / steps))      # anneal continuity weight
            (loss, (dat, con)), g = grad_fn(params, knots, obs_ts, obs_y,
                                            sigma, solve, w)
            upd, state = opt.update(g, state)
            params = optax.apply_updates(params, upd)
        theta, _ = params
        print(f"stage {stage} M={M}: data={float(dat):.3f} cont={float(con):.3e}")

    return theta
```

The continuity residual at the end of the last stage ($M=1$) is the diagnostic: if it is not at solver tolerance, the fit is to a discontinuous trajectory and the parameters are not the parameters of the ODE. Report it.

## Global search

The empirical result from the benchmark collections (Ch. 252) is that **multi-start local optimization with exact gradients outperforms metaheuristics** on these problems. Practical configuration:

- Sample starts by Latin hypercube in log-parameter space over the physiologically plausible box.
- Refine each with an interior-point or trust-region-reflective method using adjoint gradients.
- Plot the waterfall: sorted final objective values. A flat plateau reached by many starts is convergence evidence; a staircase means the optimizer is stopping in local minima and the reported optimum is not credible.
- Hybrid global methods — enhanced scatter search (eSS, in MEIGO) combining a population-based global phase with local refinement — are the best of the metaheuristics and are worth trying when multi-start's waterfall shows no plateau.

Scaling: fit in log space, estimate error-model parameters jointly, and use hierarchical optimization for parameters that enter linearly. Observable scalings and offsets can be profiled out analytically — for a Gaussian error model the optimal scaling is available in closed form given the trajectory — which removes them from the search space entirely and typically reduces dimension by one or two parameters per observable at no cost in fit quality.

## Bayesian inference

Posteriors give what optimization does not: the full uncertainty structure, including the correlations that make predictions tight when parameters are loose (Ch. 253).

**Gradient-based samplers.** HMC and NUTS need the gradient of the log posterior, which the adjoint supplies; Stan, Turing.jl and pyPESTO's samplers are the implementations. Mixing is the problem: non-identifiable directions produce long, curved ridges and funnel geometries that NUTS traverses slowly. Reparameterizing to the identifiable combinations found in Ch. 253 fixes this directly and is more effective than any sampler tuning.

**Parallel tempering** runs chains at a ladder of inverse temperatures with swaps, which is the practical default for multimodal biochemical posteriors — and these are routinely multimodal, because distinct mechanisms can fit the same data.

**Convergence.** $\hat{R}$ below 1.01 across chains, effective sample size in the hundreds per parameter, and divergent-transition counts of zero. A chain that has not converged on a non-identifiable parameter is indistinguishable from a wide posterior, which is why the profile likelihood remains worth computing even when sampling: it is a deterministic check on what the data constrain.

## Likelihood-free and simulation-based inference

When the model is stochastic (Ch. 250), spatial (Ch. 282) or agent-based (Ch. 285), the likelihood is an intractable integral over trajectories and none of the above applies.

**ABC.** Simulate, compute summary statistics, accept when $\rho(s_{\mathrm{sim}}, s_{\mathrm{obs}}) < \epsilon$. ABC-SMC anneals $\epsilon$ downward through a sequence of populations with importance reweighting, which is far more efficient than rejection ABC. The binding constraint is the summary statistics: ABC targets the posterior given $s$, not given the data, and information discarded by $s$ is unrecoverable. Hand-chosen summaries (mean, variance, autocorrelation, period, Fano factor) are standard and lossy in unquantified ways.

**Neural simulation-based inference** replaces the summaries and the rejection with learned density estimation. Three variants, all available in the `sbi` package:

- **NPE** (neural posterior estimation) trains a conditional density estimator $q_\phi(\theta \mid x)$ on simulated pairs; inference is one forward pass, so it is *amortized* over datasets.
- **NLE** learns the likelihood $q_\phi(x \mid \theta)$ and samples the posterior with MCMC, which allows changing the prior after training.
- **NRE** learns the likelihood ratio by classification, which is often the most robust of the three.

Sequential variants (SNPE/SNLE/SNRE) focus simulation budget near the observed data over rounds, at the cost of amortization.

```python
import torch
from sbi.inference import NPE
from sbi.utils import BoxUniform

prior = BoxUniform(low=torch.log(torch.tensor([1e-3, 1e-3, 1e-2])),
                   high=torch.log(torch.tensor([1e2, 1e2, 1e1])))

def simulator(log_theta):
    """Stochastic gene-expression model -> summary vector. Vectorized over a batch."""
    theta = torch.exp(log_theta)
    traj = run_ssa_batch(theta)                  # (batch, time, species)
    protein = traj[..., -1]
    return torch.stack([
        protein.mean(-1),
        protein.var(-1) / protein.mean(-1).clamp_min(1e-9),     # Fano
        autocorr_at_lag(protein, lag=5),
        protein.max(-1).values - protein.min(-1).values,
    ], dim=-1)

inference = NPE(prior=prior, density_estimator="nsf")
log_theta = prior.sample((20_000,))
x = simulator(log_theta)
estimator = inference.append_simulations(log_theta, x).train()
posterior = inference.build_posterior(estimator)
samples = posterior.sample((10_000,), x=x_observed)
```

Three cautions specific to this family.

**Misspecification fails silently.** An amortized posterior trained on simulations from a model class that does not contain the data-generating process returns a confident, wrong posterior with no warning. Run posterior predictive checks — simulate from posterior samples and compare to the observation — and simulation-based calibration, which checks that the posterior's credible intervals have their nominal coverage on simulated data.

**Summaries still matter for NPE.** Feeding raw high-dimensional output lets the network learn its own summaries, which is the main advantage over ABC, but it needs far more simulations. An embedding network trained jointly is the middle ground.

**Non-identifiability appears as a broad posterior**, which is correct behaviour and is easy to mistake for insufficient training. Distinguish them by the convergence of the posterior as the simulation budget grows: a non-identifiable direction stays broad, an undertrained estimator sharpens.

## Identifiability, again

Every method above returns something whether or not the data determine the parameters. Optimization returns a point, sampling returns a posterior shaped by the prior, SBI returns a density. None of them reports non-identifiability as an error.

The checks from Ch. 253 are therefore not an optional epilogue but part of the estimation procedure:

1. Structural identifiability before fitting; reparameterize if the rank test fails.
2. Profile likelihoods after fitting, for every parameter whose value is interpreted.
3. Prediction profile likelihoods for every prediction that supports a claim.
4. Prior sensitivity for every tight posterior.
5. Posterior predictive and calibration checks for simulation-based inference.

The practical scaling note is that profiles cost roughly $n_\theta \times n_{\mathrm{grid}}$ local optimizations, which at 500 parameters is prohibitive. Profile the parameters that are interpreted and the predictions that are reported, not all of them — and state which were profiled, because an unprofiled parameter reported with an interval derived from the Hessian has a symmetric interval that the likelihood does not support.
