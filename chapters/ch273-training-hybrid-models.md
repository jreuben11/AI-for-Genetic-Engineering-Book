# Chapter 273 - Training Hybrid Models

- [Multi-start is mandatory](#multi-start-is-mandatory)
- [Parameterization](#parameterization)
- [The objective](#the-objective)
- [Regularization is the dominant hyperparameter](#regularization-is-the-dominant-hyperparameter)
- [Solvers and gradients](#solvers-and-gradients)
- [Model selection and early stopping](#model-selection-and-early-stopping)
- [Two-stage and warm-start strategies](#two-stage-and-warm-start-strategies)
- [Multiple shooting](#multiple-shooting)
- [Synthetic data from the mechanistic simulator](#synthetic-data-from-the-mechanistic-simulator)
- [Transfer across systems](#transfer-across-systems)
- [A pipeline](#a-pipeline)

Fitting a hybrid model is harder than fitting either of its components. The objective landscape is multimodal, the learned term can make the system stiff during training, and the standard machine-learning practice of reporting one run from one initialization is invalid when the mechanistic parameters are supposed to mean something. The pipeline below is assembled from what has been measured to work.

## Multi-start is mandatory

The single most consequential finding in the systems-biology hybrid literature is that single-start training does not work. Philipps, Schmid and Hasenauer (bioRxiv 2024.11.29.626122) compared three strategies on an oscillatory glycolysis model under favourable data (46 observations per observable, 5% noise): standard single-start, an adapted single-start adding maximum-likelihood estimation with noise estimation, parameter bounds and scaling, and early stopping, and full multi-start over both mechanistic parameters and hyperparameters. Standard single-start frequently failed to produce a successful fit at all; the adapted version improved matters without guaranteeing success; multi-start achieved better training *and* test error than both.

The harder result is what multi-start revealed. Even with 10,000 starts under favourable data, only a fraction of runs reached a good test metric, and neither the training objective nor the mechanistic parameters showed convergence across starts. The landscape is multimodal, and the parameter vectors that serve as adequate initializations lie on a problem-specific manifold that cannot be characterized in advance. Multi-start samples from that manifold; single-start does not.

Independent work on reaction-network hybrids uses the same protocol — Loman and Baker (arXiv:2510.14140) run 100 to 400 starts with Latin hypercube sampling of mechanistic parameters, Adam for $10^4$–$10^5$ iterations followed by L-BFGS to convergence, with mechanistic parameters on the log scale.

Sample the hyperparameters as well as the parameters. Learning rate, regularization strength, network size and whether inputs are normalized all enter the landscape's shape, so a multi-start that fixes them is exploring one landscape rather than the family.

## Parameterization

**Mechanistic parameters on the log scale.** Biochemical parameters span orders of magnitude; a linear-space optimizer spends its budget on the large ones.

**Bounded parameters by a scaled tanh.** When bounds are known and the optimizer does not support them, transform:

$$\theta^{(i)} = b_l^{(i)} + \frac{\tanh(\rho^{(i)} - a) + 1}{2}\left(b_u^{(i)} - b_l^{(i)}\right),$$

with $a$ chosen so that $\theta^{(i)} = 1$ at $\rho^{(i)} = 0$. Between the bounds this approximates a logarithmic scale, so it combines bound enforcement with log-space conditioning — which is why it is preferable to clipping, and why it allows unconstrained optimizers such as BFGS to be used on a bounded problem.

**Non-negative outputs and conserved emission** belong in the architecture (Ch. 271), not in the loss.

## The objective

Use maximum likelihood with the noise parameters estimated jointly:

$$J(\hat{\theta} \mid D) = \frac{1}{2}\sum_{k=1}^{n_t}\sum_{s=1}^{n_s}\left(\log(2\pi\sigma_s^2) + \frac{(y_s(t_k) - \bar{y}_s(t_k;\hat{\theta}))^2}{\sigma_s^2}\right) + \lambda \frac{\lVert \theta_{\mathrm{NN}}\rVert_2^2}{n_{\mathrm{NN}}}.$$

Three design choices in that expression.

**Estimated per-observable noise removes output weighting.** Observables on different scales would otherwise need hand-chosen weights; estimating $\sigma_s$ makes the weighting a consequence of the data. In the glycolysis study the estimated noise was informative across all settings, deviating at most 50% from the true value even where the fit was poor.

**The regularization penalty is normalized by the number of network parameters,** so $\lambda$ means the same thing across network sizes and can be sampled on a fixed range in the multi-start.

**Regularization applies to the network only,** not to the mechanistic parameters, whose values are supposed to be inferred rather than shrunk.

## Regularization is the dominant hyperparameter

Across the 20 noise-and-sparsity settings, the weight-decay strength $\lambda$ had the strongest effect of any hyperparameter on whether a run succeeded. Successful fits were **more than four times as likely with $1 < \lambda < 10$ than with no regularization**. Broken down by noise level, the best ranges were $1 < \lambda < 10$ at 5% and 10% noise and $0.1 < \lambda < 1$ at 20% and 35%; the only setting where an unregularized run won was the very sparsest (8 points per observable), where exactly one successful fit was obtained.

Regularization also improved the recovery of the mechanistic parameters, measured as the sum of squared errors in log space against the known values, most markedly in the easier data settings. In harder settings its contribution was to prevent exploding dynamics and to favour recovery of weak oscillations over divergence.

What it did not do: make the mechanistic parameters reliably correct, or make the learned function recoverable (Ch. 274, Ch. 276).

## Solvers and gradients

**Stiff solvers are a requirement.** The retained mechanistic part is usually stiff, and the learned part can make it stiffer at arbitrary points during training, because a network whose output grows produces a fast term that did not exist at initialization. Use an implicit method (Kvaerno5, Rodas5, CVODE/IDA) with per-species absolute tolerances.

**Solver failure during training is normal, not exceptional.** Mid-optimization parameter vectors produce systems that cannot be integrated within the step budget. Handle this explicitly: cap `max_steps`, catch the failure, and return a large finite loss with zero gradient for that start rather than propagating NaNs, which otherwise poison the optimizer state and silently kill the run.

**Adjoint, with checkpointing.** Gradient cost independent of parameter count matters when the network contributes hundreds of parameters. Reconstructing the forward solution by backwards integration is unstable for stiff systems; use recursive checkpointing (Ch. 269).

**Adam then quasi-Newton.** Both the studies cited above use first-order optimization to get into a basin and then BFGS or L-BFGS to converge within it. Adam alone does not converge tightly enough for profile likelihoods to be meaningful; BFGS alone cannot escape the initialization.

## Model selection and early stopping

Training loss is not a reliable indicator of a successful fit or of predictive performance — demonstrated directly in the glycolysis study, where models with better predictions existed at every noise and sparsity setting but could not be identified by training objective. Consequences:

- **Split the data and select on validation.** The studies use splits from 4:3 at eight points per observable up to 1:1 at higher densities, with early stopping on validation loss. With 16 points the split was 7:8.
- **Select the final model across starts by validation, not training, loss.**
- **Where ground truth or a test regime exists, report test error separately.** For real data there is no test set, so state that the reported performance is validation performance.
- **Compare against the mechanistic model by an information criterion.** The likelihood improvement from a hybrid is typically large and the parameter count is typically much larger; both AIC and BIC can and do select the mechanistic model (Ch. 270).

## Two-stage and warm-start strategies

When the mechanistic model is consistent and the learned component is an augmentation rather than a replacement, fit the mechanistic model alone first and initialize the hybrid's mechanistic parameters from that optimum. This balances the two contributions by construction: the mechanistic part starts at its best achievable fit, and the network has to earn its contribution from the residual. It was the strategy used for the state-augmentation scenario in the STAT5 study, where no mechanistic term was missing and the question was whether additional processes were needed.

The alternative balance mechanisms are regularization (above) and architectural constraints (Ch. 271). Constraints dominate where they are available: imposing mass conservation on the learned export reaction made regularization largely irrelevant in that scenario, because the constraint had already removed the flexibility that regularization exists to control.

## Multiple shooting

The trajectory-length pathology of Ch. 269 is worse for hybrids, because during training the learned term can make intermediate dynamics arbitrarily stiff and the sensitivity blow-up is correspondingly severe. Multiple shooting with a curriculum — many short intervals first, progressively merged — has been shown to improve the robustness of training for neural and universal differential equations specifically (*Curriculum Multiple Shooting for Robust Training of Neural and Universal Differential Equations*, arXiv:2608.05777). The implementation is in Ch. 269; the hybrid-specific point is that the knot states must respect the same positivity and conservation constraints as the model, or the optimizer will place them outside the physical region and fit a trajectory that does not exist.

## Synthetic data from the mechanistic simulator

Two uses, with different standing.

**Pretraining the learned term.** Initialize the network by regressing it on the mechanistic term it is replacing, evaluated on simulated trajectories. This starts the hybrid from the mechanistic model's behaviour rather than from noise, which removes the early-training phase in which the network's random output destabilizes the solver. It biases the result toward the assumed form, which is acceptable when the assumed form is a plausible starting guess and not when the point is to test it.

**Augmenting the training distribution.** Simulating regimes the experiment does not cover, to constrain the network where data are absent, is only valid if the mechanistic model is trusted in those regimes — in which case the network is not needed there. Use it to enforce asymptotic behaviour (the rate saturates at high substrate, goes to zero at zero substrate) rather than to supply pseudo-observations, and prefer encoding that behaviour as a constraint.

## Transfer across systems

A learned rate function is a function of its inputs, so it transfers to another model that uses the same reaction with the same inputs — a different strain, a different condition, a different compartment — provided the input range overlaps. This is the main practical payoff of localizing the learned component to one term: the term is reusable in a way that a whole learned vector field is not.

The caution is the usual one about domain. A learned function evaluated outside the state range of its training data extrapolates by whatever the architecture implies, and a monotone-constrained network extrapolates monotonically while an unconstrained one may not. Record the state range the function was constrained over, and reject or flag queries outside it.

## A pipeline

```python
import jax
import jax.numpy as jnp
import equinox as eqx
import optax
import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

jax.config.update("jax_enable_x64", True)


def bounded(rho, lo, hi):
    """Scaled tanh transform: bounds enforced, log-like spacing between them,
    theta = 1 at rho = 0."""
    a = jnp.arctanh(2.0 * (1.0 - lo) / (hi - lo) - 1.0)
    return lo + 0.5 * (jnp.tanh(rho - a) + 1.0) * (hi - lo)


def nll(model, log_sigma, ts, obs, simulate):
    """Maximum likelihood with per-observable noise estimated jointly."""
    pred = simulate(model, ts)
    sigma = jnp.exp(log_sigma)
    return 0.5 * jnp.sum(jnp.log(2 * jnp.pi * sigma ** 2)
                         + ((obs - pred) / sigma) ** 2)


def objective(model, log_sigma, ts, obs, simulate, lam):
    net_leaves = jax.tree_util.tree_leaves(eqx.filter(model.rate, eqx.is_array))
    n_nn = sum(x.size for x in net_leaves)
    penalty = sum(jnp.sum(x ** 2) for x in net_leaves) / n_nn
    return nll(model, log_sigma, ts, obs, simulate) + lam * penalty


def safe_objective(*args, cap=1e12):
    """Solver failures are routine mid-training; return a finite loss rather than
    letting NaNs enter the optimizer state."""
    val = objective(*args)
    return jnp.where(jnp.isfinite(val), jnp.minimum(val, cap), cap)


def one_start(key, build_model, hyper, train, valid, simulate,
              adam_steps=500, lbfgs_steps=2500):
    """Adam to find a basin, then L-BFGS to converge; early stopping on validation."""
    model = build_model(key, hyper)
    log_sigma = jnp.log(jnp.full(train[1].shape[-1], 0.1 * float(jnp.std(train[1]))))
    params = (model, log_sigma)

    opt = optax.adam(hyper["lr"])
    state = opt.init(eqx.filter(params, eqx.is_array))
    best = (jnp.inf, params)

    def loss_fn(p, data):
        m, ls = p
        return safe_objective(m, ls, data[0], data[1], simulate, hyper["lam"])

    for i in range(adam_steps):
        loss, grads = eqx.filter_value_and_grad(loss_fn)(params, train)
        upd, state = opt.update(grads, state, eqx.filter(params, eqx.is_array))
        params = eqx.apply_updates(params, upd)
        if i % 25 == 0:
            v = loss_fn(params, valid)
            if v < best[0]:
                best = (v, params)

    # L-BFGS through scipy on the flattened arrays.
    flat, unflatten = jax.flatten_util.ravel_pytree(eqx.filter(params, eqx.is_array))
    static = eqx.filter(params, lambda x: not eqx.is_array(x))

    def scipy_obj(z):
        p = eqx.combine(unflatten(jnp.asarray(z)), static)
        v, g = eqx.filter_value_and_grad(loss_fn)(p, train)
        gf, _ = jax.flatten_util.ravel_pytree(eqx.filter(g, eqx.is_array))
        return float(v), np.asarray(gf, dtype=np.float64)

    res = minimize(scipy_obj, np.asarray(flat, dtype=np.float64), jac=True,
                   method="L-BFGS-B", options={"maxiter": lbfgs_steps})
    final = eqx.combine(unflatten(jnp.asarray(res.x)), static)
    v_final = loss_fn(final, valid)
    return (v_final, final) if v_final < best[0] else best


def multistart(key, build_model, train, valid, simulate, n_starts=2000):
    """Sample mechanistic initialisations AND hyperparameters: both shape the
    landscape, so fixing the hyperparameters explores only one of them."""
    sampler = qmc.LatinHypercube(d=3, seed=0)
    draws = sampler.random(n_starts)
    results = []
    for i, d in enumerate(draws):
        hyper = {
            "lam": float(10 ** (-2.0 + 3.0 * d[0])),       # 1e-2 .. 1e1
            "lr": float(10 ** (-3.0 + 1.5 * d[1])),        # 1e-3 .. ~3e-2
            "width": int(8 + 24 * d[2]),
        }
        results.append(one_start(jax.random.fold_in(key, i), build_model,
                                 hyper, train, valid, simulate))
    results.sort(key=lambda r: float(r[0]))
    return results


def waterfall(results, top=None):
    """Sorted validation objectives. A plateau reached by many starts is the
    convergence evidence; a staircase means the reported optimum is one lucky run."""
    vals = np.array([float(r[0]) for r in results[:top]])
    plateau = float(np.mean(vals < vals.min() + 1.0))
    return vals, plateau
```

The `plateau` fraction is the number to report alongside the best fit. In the glycolysis study it was small even at 10,000 starts under good data, which is the honest characterization of how hard these problems are and the reason a single reported run carries no information about the optimum.
