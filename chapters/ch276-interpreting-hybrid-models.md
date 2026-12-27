# Chapter 276 - Interpreting Hybrid Models

- [Four kinds of identifiability](#four-kinds-of-identifiability)
- [Structural functional non-identifiability](#structural-functional-non-identifiability)
- [Practical parametric identifiability](#practical-parametric-identifiability)
- [Practical functional identifiability by ensemble](#practical-functional-identifiability-by-ensemble)
- [The three measures are not correlated](#the-three-measures-are-not-correlated)
- [The trade-off that justifies hybrids](#the-trade-off-that-justifies-hybrids)
- [Extrapolation](#extrapolation)
- [Conditions for a mechanistic claim](#conditions-for-a-mechanistic-claim)

A trained hybrid model contains a function that was fitted rather than derived. Whether that function says anything about the system depends on whether the data determined it, and the standard parameter-identifiability machinery of Ch. 253 does not answer that question, because the object of interest is a function and its weights are not unique even when it is.

## Four kinds of identifiability

Loman and Baker (arXiv:2510.14140) decompose the problem along two independent axes. **Parametric versus functional** separates the mechanistic parameters from the learned function. **Structural versus practical** separates ambiguity inherent in the model formulation from ambiguity arising under finite noisy observation. All four cells are distinct and all four need checking.

| | Structural | Practical |
|---|---|---|
| **Parametric** | Differential algebra, Lie-derivative rank (Ch. 253) | Profile likelihood, extended over network weights |
| **Functional** | Analysis of what the learned function can absorb | Ensemble variability across independent fits |

Applying conventional parameter-identifiability analysis to network weights is uninformative: distinct parameterizations represent the same function, so the weights are non-identifiable even when the function is uniquely determined. Identifiability of the learned component must be assessed at the level of the function.

## Structural functional non-identifiability

The simplest instructive case is a self-activation loop in which the activation rate is learned and the decay rate is mechanistic:

$$\frac{dX}{dt} = A(X) - dX.$$

Only the combination $A(X) - dX$ is determined by the trajectory. For any $d^\ast$, setting

$$A^\ast(X) = A(X) + (d^\ast - d)X$$

reproduces the dynamics exactly. The learned activation function and the mechanistic decay parameter are **jointly structurally non-identifiable**, and no quantity of noise-free data separates them. The learned function has absorbed part of the mechanism, which is the characteristic hybrid pathology: the network does not merely fill a gap, it competes with the retained terms for the same explanatory work.

Constraints on the learned function repair this to differing degrees, and the analysis is worth following because it shows which constraints are worth imposing.

**Saturation.** Requiring $A^{\ast\prime}(X) \to 0$ as $X \to \infty$. Since $A^{\ast\prime}(X) = A'(X) + (d^\ast - d)$ and $A'(X) \to 0$, the constraint forces $d^\ast = d$, recovering both the decay rate and the activation function uniquely. The non-identifiability is **eliminated**.

**Monotonicity.** Requiring $A^{\ast\prime}(X) \geq 0$ for all $X \geq 0$, together with $A' \to 0$, implies only $d^\ast \geq d$. The family of indistinguishable solutions is **restricted, not removed**.

**Non-negativity.** Requiring $A^\ast(X) \geq 0$ gives $d^\ast \geq d - A(X)/X$ for $X > 0$. If imposed globally this bounds $d^\ast$; in practice the network is constrained only over the range of $X$ the data explore, so with limited state coverage the effective restriction is **substantially weaker than the global one**.

Two general lessons. Constraints that pin asymptotic behaviour are far more powerful than constraints that only bound or order, because they fix the function where the data cannot reach. And any constraint's effect is limited to the state range the data cover — a global mathematical property becomes a local one when enforced by fitting.

## Practical parametric identifiability

The profile likelihood extends naturally: for mechanistic parameter $p_i$, fix it and re-optimize *everything else including the network weights*,

$$l_i(p_i \mid \hat{X}) = \sup_{p_{-i},\, \theta} \ell(p_i, p_{-i}, \theta \mid \hat{X}),$$

with the normalized profile crossing $-1.92$ bounding an approximate 95% interval. The interpretation of the profile shape is unchanged from Ch. 253: flat means structural non-identifiability, closing on one side only means practical non-identifiability, and closing on both sides means the parameter is identified.

The cost is the difference. Each grid point now requires re-optimizing a network as well, in a landscape that Ch. 273 established is multimodal and needs multi-start. Profiles for hybrid models are substantially more expensive than for ODE models, and that is why they are usually skipped — which is also why published hybrid models routinely report mechanistic parameter values that are not supported.

The empirical consequence of skipping them is documented. In the STAT5 hybrid of Philipps et al., good fits to real data were accompanied by mechanistic parameter estimates that did not match the published values for the same model; the fits had found different local optima, with non-identifiability introduced by the network as the proposed cause.

## Practical functional identifiability by ensemble

There is no profile analogue for a function. The available diagnostic is variability across independently fitted models.

The procedure: fit the hybrid from many random initializations (100–200 retained fits in the Loman and Baker analyses), discard runs that are optimization failures rather than alternative explanations, and examine the spread of the recovered functions over the state range the data cover. Quantify it as the mean pairwise $L^2$ distance between ensemble members, evaluated on a fixed grid.

Filtering matters and so does how it is done. On synthetic data, retaining only fits whose log-likelihood exceeds that of the ground-truth parameters cleanly separates failed optimizations from well-fitting alternatives. On real data the ground truth is unavailable and the threshold must be set relative to the best likelihood achieved across runs — a choice that is a hyperparameter of the diagnostic and should be reported.

**Small ensemble variability does not establish functional identifiability.** The authors state this explicitly and it is the key caveat: alternative well-fitting functions may be inaccessible to the chosen architecture or to the optimizer, so an agreeing ensemble may be reporting a shared inductive bias rather than a constraint from the data. Large variability is direct evidence of non-identifiability; small variability is weak evidence of identifiability. Vary the architecture and the optimizer across the ensemble, not only the seed, and the evidence improves.

```python
import jax
import jax.numpy as jnp
import numpy as np


def functional_ensemble_distance(models, grid, extract_fn):
    """Mean pairwise L2 distance between the learned functions of an ensemble,
    evaluated on a fixed grid over the state range the data covered.

    extract_fn(model) -> callable giving the learned scalar function.
    Returns (mean pairwise distance, per-grid-point spread).
    """
    curves = np.stack([np.asarray(jax.vmap(extract_fn(m))(grid)) for m in models])
    n = len(curves)
    dx = float(grid[1] - grid[0])
    dists = []
    for i in range(n):
        for j in range(i + 1, n):
            dists.append(np.sqrt(np.sum((curves[i] - curves[j]) ** 2) * dx))
    return float(np.mean(dists)), curves.std(axis=0)


def filter_optimisation_failures(results, threshold_mode="best", margin=1.0,
                                 truth_ll=None):
    """Keep well-fitting solutions; drop runs that failed to optimise.

    'truth' mode uses the ground-truth log-likelihood and is only available on
    synthetic data. 'best' mode thresholds relative to the best run achieved,
    which is what real data allows; `margin` is then a declared hyperparameter
    of the diagnostic, not a property of the model.
    """
    lls = np.array([r["loglik"] for r in results])
    if threshold_mode == "truth":
        if truth_ll is None:
            raise ValueError("truth mode requires the ground-truth log-likelihood")
        keep = lls > truth_ll
    else:
        keep = lls > lls.max() - margin
    return [r for r, k in zip(results, keep) if k], float(keep.mean())


def profile_mechanistic(fit_fn, p_index, grid, data, warm_start=None):
    """Profile likelihood for one mechanistic parameter, re-optimising the network
    at every grid point. Warm-starting from the neighbouring solution keeps the
    profile on one continuous branch instead of jumping between optima."""
    out = []
    prev = warm_start
    for value in grid:
        res = fit_fn(data, fixed={p_index: float(value)}, init=prev)
        out.append(res["nll"])
        prev = res["params"]
    out = np.asarray(out)
    normalised = -(out - out.min())
    inside = normalised > -1.92
    if inside.any():
        lo, hi = float(grid[inside][0]), float(grid[inside][-1])
        closed = bool(inside[0] is np.False_ and inside[-1] is np.False_)
    else:
        lo = hi = float("nan"); closed = False
    return {"profile": normalised, "ci": (lo, hi), "closed": closed}
```

The `closed` flag is the result that matters. An interval that does not close on one side is a bound, not an estimate, and reporting it as an estimate with a symmetric error bar is the error that identifiability analysis exists to prevent.

## The three measures are not correlated

A natural assumption is that parametric identifiability, functional identifiability and predictive performance improve together as data improve. Sometimes they do: in an extended self-activation loop, all three improved in a coordinated way across a data-quality axis running from sparse high-noise to dense low-noise observations, and the parameterized Hill-function model and the hybrid behaved almost identically across the whole range — meaning that knowing the exact Hill form contributed very little information over those observation regimes.

In a three-stage insect population model, with learned density-dependent larval mortality, the behaviour was the opposite. Comparing three levels of prior knowledge — the mortality function fully specified, its form known with parameters estimated, and the form replaced by a universal approximator — all three measures deteriorated substantially from specified to parameterized to hybrid, and the correlation between parametric and functional identifiability was lost: parameter identifiability improved more slowly with data quality than functional identifiability and prediction did.

The conclusions to carry: **the identifiability cost of replacing a prescribed functional form with a learned one is model-dependent**, and **functional identifiability, parametric identifiability and predictive performance must each be assessed, because none substitutes for the others**. A hybrid model with excellent prediction can have an unidentifiable learned function, and a hybrid with an identifiable learned function can predict poorly.

## The trade-off that justifies hybrids

Across several of the examples, generalizing a mechanistic model to a hybrid had strikingly little effect on identifiability, and constraints of the kind in the second section negated almost the entire identifiability penalty. Where that holds, the hybrid is close to free.

What it buys is robustness to misspecification. A tightly constrained but misspecified model yields precise and *biased* mechanistic inference: confident parameter values that are wrong because the structure is wrong. A hybrid, by not committing to the uncertain functional form, avoids that bias at the cost of some identifiability. That is the honest statement of the hybrid case — not that it discovers mechanisms, but that it declines to assert one it does not have, and the cost of declining is sometimes small enough to be worth paying.

It does not eliminate misspecification. The retained mechanistic structure is still assumed, and a wrong stoichiometry or a wrong compartment is as wrong inside a hybrid as outside one (Ch. 270).

## Extrapolation

The learned function outside the state range covered by the data behaves as its architecture dictates, and nothing else. An unconstrained multilayer perceptron with tanh activations saturates to a constant; with ReLU it continues linearly; a monotone-constrained network extrapolates monotonically. These are different predictions and none of them is evidence.

Three practical consequences. Record and report the state range over which the learned function was constrained, because it bounds every claim about the function. Impose asymptotic constraints where the biology implies them — saturation, vanishing at zero substrate, non-negativity — since these are the constraints that both aid identifiability and define extrapolation. And when a hybrid is used to predict a new regime, state which directions the mechanism constrains and which the network covers; the prediction is supported in the former and not the latter.

## Conditions for a mechanistic claim

A hybrid model supports a claim about a previously unknown mechanism only when all of the following hold. Anything less supports a claim about fit.

1. **Structural functional identifiability** has been analysed, and where the learned function can absorb a mechanistic term, constraints have been imposed that remove or bound the ambiguity.
2. **Practical parametric identifiability** has been assessed by profile likelihood with the network re-optimized, and the intervals for every interpreted parameter are closed.
3. **Practical functional identifiability** has been assessed by an ensemble that varies architecture and optimizer as well as seed, with the filtering threshold reported and the ensemble variability quantified.
4. **The learned function's inputs varied** over the claimed range in the data. The glycolysis failure in Ch. 274 — symbolic regression not recovering the true mechanism even with regularization — was attributed to the network's inputs sharing similar oscillatory dynamics, so that many functions of them agree along the trajectory.
5. **A recovered symbolic form has been confirmed out of sample**, and its coefficients refit inside the full mechanistic model rather than read off the regression (Ch. 274).
6. **Model comparison has been performed** against the mechanistic alternative by an information criterion, not only by likelihood. The STAT5 augmentation improved the negative log-likelihood from 138.22 to 86.88 and lost on AIC (479.76 against 294.44) and BIC (766.0 against 311.28) on 48 data points, because it carried 153 estimated parameters against 9.
7. **Physical plausibility of the learned component has been checked** over the whole simulated trajectory, not only at the fit. The same study's state-augmentation scenario produced augmentation species with negative concentrations despite a good fit, which invalidates the mechanistic reading whatever the likelihood says.

The honest default conclusion for a hybrid model, absent this analysis, is the same as for an unidentified kinetic model: the data are consistent with the retained mechanism plus some function of the stated inputs, the fit does not determine which function, and the predictions are supported inside the measured regime. That is a useful result. Reporting it as a discovered mechanism is not.
