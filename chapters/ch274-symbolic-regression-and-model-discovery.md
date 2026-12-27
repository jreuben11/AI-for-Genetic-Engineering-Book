# Chapter 274 - Symbolic Regression and Model Discovery

- [Sparse identification](#sparse-identification)
- [The weak formulation](#the-weak-formulation)
- [Genetic-programming symbolic regression](#genetic-programming-symbolic-regression)
- [Extracting equations from a learned component](#extracting-equations-from-a-learned-component)
- [Model selection under noise](#model-selection-under-noise)
- [What a recovered equation establishes](#what-a-recovered-equation-establishes)

Given time-series data, recover the governing equations. The methods work, in the sense that they return equations; the question is what a returned equation establishes. For the hybrid models of Ch. 271 the immediate application is extracting a closed form from the learned component, and the measured results there set the realistic expectation.

## Sparse identification

SINDy (Brunton, Proctor and Kutz, *PNAS* 2016) poses discovery as sparse regression. Build a library of candidate functions evaluated on the data, $\Theta(X) = [1, X, X^2, \sin X, \dots]$, and solve

$$\dot{X} \approx \Theta(X)\,\Xi$$

for a sparse coefficient matrix $\Xi$, by sequentially thresholded least squares or by a sparsity-promoting penalty. Each non-zero column of $\Xi$ names the terms in one state's equation.

Three requirements, each a failure mode when unmet.

**The library must contain the true terms.** SINDy selects from the basis; it cannot discover a function outside it. Michaelis–Menten kinetics is rational, $v = V_{\max}S/(K_M + S)$, and no polynomial library of any order represents it compactly — a truncated Taylor expansion fits locally and extrapolates wrongly, which is the standard failure of naive SINDy on biochemical data. Either include rational terms explicitly or use the implicit formulation below.

**All relevant states must be measured.** An unmeasured species means the true dynamics are not a function of the measured state, and SINDy will fit whatever closure the data suggest.

**Derivatives must be estimated.** This is the binding constraint, because differentiating noisy data amplifies the noise by $1/\Delta t$ per order. Finite differences on 5% noise are unusable. Total-variation-regularized differentiation, spline or Savitzky–Golay smoothing, and Kalman smoothing all help and all introduce a smoothing parameter that trades bias against variance in a way that changes which terms are selected.

## The weak formulation

The derivative problem is removed, not mitigated, by integrating against test functions. Multiply the governing equation by a compactly supported test function $\varphi$ and integrate by parts:

$$-\int \dot{\varphi}(t)\, x(t)\, dt = \int \varphi(t)\, \Theta(x(t))\,\Xi\, dt.$$

The derivative now falls on $\varphi$, which is known analytically. Noise is averaged by the integral rather than amplified by the difference. Weak SINDy (Messenger and Bortz) is the resulting method, and on noisy data it is not a refinement but the difference between working and not working — reported noise tolerances improve by one to two orders of magnitude relative to differentiating the data.

```python
import numpy as np
from numpy.polynomial.legendre import leggauss


def bump(s, p=8):
    """C^infinity compactly supported test function on [-1, 1] and its derivative."""
    inside = np.abs(s) < 1.0
    phi = np.zeros_like(s)
    dphi = np.zeros_like(s)
    si = s[inside]
    phi[inside] = (1.0 - si ** 2) ** p
    dphi[inside] = -2.0 * p * si * (1.0 - si ** 2) ** (p - 1)
    return phi, dphi


def weak_features(t, X, library, n_tests=200, half_width=None, n_quad=40, seed=0):
    """Weak-form design matrix.

    Returns (G, b) with G[j, k] = int phi_j(t) theta_k(x(t)) dt and
    b[j, i] = -int phi_j'(t) x_i(t) dt, so that G @ Xi ~= b with no numerical
    differentiation of the data anywhere.
    """
    rng = np.random.default_rng(seed)
    t = np.asarray(t, float)
    T = t[-1] - t[0]
    hw = half_width if half_width is not None else 0.05 * T
    centres = rng.uniform(t[0] + hw, t[-1] - hw, size=n_tests)

    nodes, weights = leggauss(n_quad)
    n_lib = library(X[:1]).shape[1]
    G = np.empty((n_tests, n_lib))
    b = np.empty((n_tests, X.shape[1]))

    for j, c in enumerate(centres):
        tq = c + hw * nodes                       # quadrature points in the window
        wq = hw * weights
        # Interpolate the data onto the quadrature points: linear is adequate
        # because the test function is smooth and the integral averages error.
        Xq = np.stack([np.interp(tq, t, X[:, i]) for i in range(X.shape[1])], axis=1)
        s = (tq - c) / hw
        phi, dphi = bump(s)
        G[j] = (wq * phi) @ library(Xq)
        b[j] = -((wq * dphi / hw) @ Xq)
    return G, b


def stlsq(G, b, threshold=0.05, n_iter=20, ridge=1e-8):
    """Sequentially thresholded least squares with a small ridge for conditioning."""
    n_lib = G.shape[1]
    Xi = np.linalg.solve(G.T @ G + ridge * np.eye(n_lib), G.T @ b)
    for _ in range(n_iter):
        small = np.abs(Xi) < threshold
        Xi[small] = 0.0
        for i in range(b.shape[1]):
            keep = ~small[:, i]
            if keep.sum() == 0:
                continue
            Gk = G[:, keep]
            Xi[keep, i] = np.linalg.solve(Gk.T @ Gk + ridge * np.eye(keep.sum()),
                                           Gk.T @ b[:, i])
    return Xi


def pareto_sweep(G, b, thresholds):
    """Accuracy-complexity front over the sparsity threshold. The selected model is
    read off the knee, not off the lowest residual."""
    out = []
    for th in thresholds:
        Xi = stlsq(G, b, threshold=th)
        resid = np.linalg.norm(G @ Xi - b) / np.linalg.norm(b)
        out.append((th, int(np.count_nonzero(Xi)), resid, Xi))
    return out


def rational_library(X):
    """Polynomial plus saturating terms: Michaelis-Menten forms are rational and
    are not representable by a polynomial basis at any practical order."""
    cols = [np.ones(len(X))]
    for i in range(X.shape[1]):
        cols.append(X[:, i])
    for i in range(X.shape[1]):
        for j in range(i, X.shape[1]):
            cols.append(X[:, i] * X[:, j])
    for i in range(X.shape[1]):
        for K in (0.1, 1.0, 10.0):                # candidate half-saturation values
            cols.append(X[:, i] / (K + X[:, i]))
    return np.stack(cols, axis=1)
```

Fixing candidate $K_M$ values in the library is a workable stopgap; the principled treatment is the implicit formulation.

**SINDy-PI** (Kaheman, Kutz and Brunton) handles implicit dynamics of the form $\Theta(X, \dot{X})\,\Xi = 0$, which covers rational rate laws directly: multiplying $v(K_M + S) = V_{\max}S$ through gives a polynomial relation among $v$, $S$ and their product. This is the variant to reach for in biochemistry, and it is more sensitive to noise than the explicit form because the implicit null-space problem is less well conditioned.

**E-SINDy** bootstraps over data subsamples and library subsets, returning an inclusion probability per term rather than a single model. Terms selected in a small fraction of bootstrap replicates are not findings, and the ensemble is the only cheap way to see that.

**Constrained SINDy** imposes known structure — conservation relations as linear equality constraints on $\Xi$, or a fixed stoichiometric matrix with only the rate expressions unknown. The reactive formulation restricts discovery to the space of chemical reaction networks, which removes most of the library's dimensionally impossible terms before fitting.

## Genetic-programming symbolic regression

Where SINDy searches coefficients over a fixed basis, genetic-programming symbolic regression searches expression trees over operators and operands. `PySR` (Cranmer, arXiv:2305.01582) is the current practical tool: multi-population evolutionary search with simulated annealing and a Julia backend, returning a Pareto front of expressions by accuracy against complexity.

Two features matter more than search quality.

**Dimensional constraints.** Declaring units on variables and on the output restricts the search to dimensionally consistent expressions, which eliminates most of the space and is the single largest practical improvement available. AI Feynman (Udrescu and Tegmark) built a whole pipeline on this plus symmetry detection and separability testing.

**Operator choice as a prior.** Including `exp` and `log` makes the search able to find exponential kinetics and also able to fit anything; restricting to $\{+, -, \times, \div\}$ plus powers covers mass-action and rational kinetics and keeps the front interpretable.

```python
from pysr import PySRRegressor

model = PySRRegressor(
    niterations=200,
    binary_operators=["+", "-", "*", "/"],
    unary_operators=["square", "cube"],
    constraints={"/": (-1, 4)},            # bound denominator complexity
    complexity_of_operators={"/": 2},
    maxsize=20,
    model_selection="best",                # knee of the Pareto front
    loss="loss(prediction, target) = (prediction - target)^2",
    # Dimensional analysis: only dimensionally consistent expressions survive.
    X_units=["mol/L", "mol/L"],
    y_units="mol/L/s",
    turbo=True,
)
model.fit(states, rates)
print(model.equations_[["complexity", "loss", "equation"]])
```

Report the front, not the single best expression. The expression at the lowest loss is usually overfitted and the knee is the defensible selection, and showing the front lets a reader see whether a simpler expression was nearly as good.

## Extracting equations from a learned component

The natural pairing with hybrid models: train a UDE, then run symbolic regression on the learned function to obtain a closed form. The measured outcomes are mixed in an instructive way.

In the glycolysis hybrid of Philipps et al., where the network replaced ATP usage and degradation and took all seven state variables as input, **symbolic regression of the trained network did not recover the true mechanism**, with or without regularization. The authors attribute this to non-identifiability: the network's inputs share similar oscillatory dynamics, so many functions of those inputs produce the same contribution along the observed trajectory.

In the STAT5 nuclear-export scenario, where a mass-conservation constraint restricted the network to modify only two species, symbolic regression recovered $3.96 \times 10^{-4} x_6^6 + 0.8$ against a true functional form of $6.17 \times 10^{-2} x_6^6$. Read carefully, this is a partial success with a specific failure: the method **correctly identified $x_6$ (nuclear pApA) as the sole relevant input out of all species in a model with 117 free parameters**, and recovered the correct monomial; it got the coefficient wrong by two orders of magnitude and introduced an additive constant that dominates the expression over the data's range.

The pattern generalizes. Symbolic regression on a learned term is good at identifying *which* variables matter and the *form* of the dependence, and unreliable about coefficients, because a constant or a scaling absorbs whatever the rest of the model has shifted. Report the recovered structure as a hypothesis about dependence and refit the coefficients inside the full mechanistic model before interpreting them.

The precondition for any of this working is that the learned function is identifiable, which is Ch. 276. Running symbolic regression on a non-identifiable learned term returns one member of an equivalence class, and it will not say so.

## Model selection under noise

The search is stochastic and the selection is a decision. Four things to do.

**Run the search several times and compare.** Different seeds return different expressions; if they disagree on structure, the data do not determine it. Report the agreement rate across runs, the symbolic analogue of E-SINDy's inclusion probability.

**Select on held-out trajectories, not on residual.** A discovered equation that fits the training trajectory and fails on a different initial condition has fitted the trajectory, not the dynamics.

**Compare with an information criterion.** Treat each Pareto-front member as a model with its parameter count, and compute AIC or BIC; this makes the complexity trade-off explicit rather than visual.

**Check extrapolation and asymptotics.** A recovered rate law should saturate where the real one saturates, vanish at zero substrate, and stay non-negative. Expressions violating these are wrong regardless of fit.

## What a recovered equation establishes

A parsimonious, dimensionally consistent equation that fits held-out data is a good *description* in the chosen basis. It is not a mechanism, for three reasons that are structural rather than circumstantial.

**Rate laws are many-to-one with mechanisms.** Michaelis–Menten form arises from rapid equilibrium and from quasi-steady state with different parameter meanings (Ch. 247); Hill-form cooperativity arises from MWC, from KNF, from multisite modification and from molecular titration (Ch. 252). Recovering the form distinguishes none of them.

**The basis determines the answer.** The equation returned is the simplest one expressible in the operators supplied. A different operator set returns a different equation fitting the same data equally well.

**Fit to a trajectory is weak evidence about structure.** The space of functions agreeing on one trajectory is large, which is the same observation as functional non-identifiability.

The route from a recovered equation to mechanistic evidence runs through prediction: the equation implies behaviour outside the measured regime, that behaviour is testable, and a confirmed out-of-regime prediction is evidence in a way that the fit is not. Discovery methods generate the hypothesis; the experiment that distinguishes it from its competitors is still required, and designing that experiment is the model-discrimination problem of Ch. 252.
