# Chapter 605 - Verification, Validation, and Uncertainty Quantification

- [Three distinct questions](#three-distinct-questions)
- [Code verification by manufactured solutions](#code-verification-by-manufactured-solutions)
- [Validation and its comparators](#validation-and-its-comparators)
- [Propagating and apportioning uncertainty](#propagating-and-apportioning-uncertainty)
- [The credibility framework](#the-credibility-framework)
- [What a validated context of use permits](#what-a-validated-context-of-use-permits)

## Three distinct questions

The three activities answer questions that are often conflated, and conflating them is how a model acquires more credibility than it has earned.

*Verification* asks whether the equations are solved correctly. It is a mathematics question with no reference to reality, and it divides into code verification — does the implementation converge to the solution of the equations it claims to discretize, at the rate the discretization promises — and calculation verification, also called solution verification, which estimates the discretization error of one particular simulation.

*Validation* asks whether the equations describe reality, by comparing the computed result against experiment. It is meaningful only for a stated quantity under stated conditions, and it never establishes that a model is correct in general.

*Uncertainty quantification* asks how much the result moves when the inputs move, and separates the sources: aleatory uncertainty from genuine variability that more data will not remove, and epistemic uncertainty from ignorance that more data will.

A model can be perfectly verified and completely wrong. It can be validated against one experiment and useless for the question it is then applied to. Both failures are common in biomechanics, and the framework in the second half of this chapter exists to make the applicability condition explicit rather than implicit.

## Code verification by manufactured solutions

The obstacle to code verification is that nonlinear problems have no analytical solutions to compare against. The method of manufactured solutions removes the obstacle by reversing the problem: choose a solution, substitute it into the governing equations, and whatever is left over is the forcing term that makes it exact. Then solve the forced problem numerically and measure the error against the chosen solution.

The chosen solution need not be physical. It should be smooth, should exercise every term in the equation, and should not be accidentally annihilated by any of them — a linear function is a poor choice for a second-order operator because it kills the diffusive term.

```python
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

PI = jnp.pi


def u_exact(x):
    """The manufactured solution: smooth, nonzero, satisfying u(0) = u(1) = 0."""
    return jnp.sin(PI * x)


def conductivity(u):
    """Solution-dependent conductivity, so the problem is genuinely nonlinear."""
    return 1.0 + u**2


def forcing(x):
    """f = -d/dx( k(u_e) du_e/dx ), differentiated by hand for u_e = sin(pi x)."""
    s, c = jnp.sin(PI * x), jnp.cos(PI * x)
    return PI**2 * s * (1.0 + s**2) - 2.0 * PI**2 * s * c**2


def residual(u_interior, x, h):
    """Second-order conservative finite volumes with harmonic-free midpoint k."""
    u = jnp.concatenate([jnp.zeros(1), u_interior, jnp.zeros(1)])
    k_half = conductivity(0.5 * (u[1:] + u[:-1]))
    flux = k_half * (u[1:] - u[:-1]) / h
    return -(flux[1:] - flux[:-1]) / h - forcing(x[1:-1])


def solve(n, n_newton=40):
    x = jnp.linspace(0.0, 1.0, n + 1)
    h = float(x[1] - x[0])
    u = jnp.zeros(n - 1)
    for _ in range(n_newton):
        r = residual(u, x, h)
        J = jax.jacobian(residual)(u, x, h)
        u = u - jnp.linalg.solve(J, r)
    return x, jnp.concatenate([jnp.zeros(1), u, jnp.zeros(1)]), h


errors = {}
for n in (20, 40, 80, 160):
    x, u, h = solve(n)
    errors[n] = float(jnp.sqrt(jnp.trapezoid((u - u_exact(x)) ** 2, x)))
    print(f"n = {n:4d}   h = {h:.5f}   L2 error = {errors[n]:.3e}")

grids = sorted(errors)
for coarse, fine in zip(grids, grids[1:]):
    order = np.log(errors[coarse] / errors[fine]) / np.log(2.0)
    print(f"  observed order of accuracy, {coarse} -> {fine}: {order:.3f}")


def grid_convergence_index(f_fine, f_medium, f_coarse, r=2.0, safety=1.25):
    """Roache's GCI: an error band on the fine-grid functional, expressed as a
    fractional uncertainty. The observed order comes from the three values
    themselves, so it detects a code that is not converging at its design rate."""
    p = np.log(abs((f_coarse - f_medium) / (f_medium - f_fine))) / np.log(r)
    gci = safety * abs((f_fine - f_medium) / f_fine) / (r**p - 1.0)
    return p, gci


peaks = [float(solve(n)[1].max()) for n in (160, 80, 40)]
p_obs, gci = grid_convergence_index(*peaks)
print(f"peak u: fine {peaks[0]:.8f}  medium {peaks[1]:.8f}  coarse {peaks[2]:.8f}")
print(f"observed order from the functional: {p_obs:.3f}   GCI on the fine grid: {100 * gci:.4f}%")
```

The observed order is 2.000 to 2.001 across every grid pair, which is what a second-order conservative discretization of this equation should give, and the grid-convergence index on the peak value is 0.0054%. Both numbers matter, and they matter differently.

The observed order is the code-verification result. A second-order scheme that converges at first order has a bug — a mis-signed boundary term, a flux evaluated at the wrong location — and the order of convergence is the only diagnostic that finds such bugs reliably, because the solution still looks plausible. Agreement between a computed field and a measurement cannot find them, because a first-order code converges too, just more slowly.

The grid-convergence index is the calculation-verification result. It converts the difference between grids into an error band on the quantity of interest, using the observed order rather than the theoretical one, so a solution in the asymptotic range gets a tight band and one outside it gets a wide band or a nonsensical order. Reporting a biomechanical result without it is reporting a number whose discretization error is unknown, and in soft-tissue problems with contact, near-incompressibility and large deformation the asymptotic range may not have been reached at all at affordable resolution.

## Validation and its comparators

Validation compares a computed quantity against a measured one, and the comparison's value is set by three things that have nothing to do with the solver.

*What is compared.* A model that predicts a field and is compared against a scalar has been weakly tested. A model compared against the quantity it was calibrated on has not been tested at all. The strongest form is a blind prediction: the modellers receive the inputs, submit their prediction, and only then see the measurement. Blind-prediction challenges in biomechanics have repeatedly shown spread between groups larger than any single group's reported uncertainty, which is the clearest available evidence that reported uncertainties are incomplete.

*Against what measurement.* Experimental uncertainty bounds how well a model can agree. A validation metric that ignores the experiment's own error either declares agreement that the data cannot support or demands agreement the data cannot distinguish. Validation metrics that compare distributions rather than means — the area metric between the model's and the experiment's cumulative distribution functions is the standard choice — handle this correctly and are rarer in the literature than a plot with error bars.

*Under what conditions.* Agreement at one loading condition says nothing about another. A constitutive model validated in uniaxial tension and applied to shear is being extrapolated, which is the subject of Ch. 607.

Beyond these sits *model-form error*: the discrepancy that remains when every parameter is at its best value, because the governing equations omit something. It is not reducible by calibration, and calibrating a model with substantial model-form error pushes the error into the parameters, which then take values that compensate for the missing physics and lose their physical meaning. A fitted stiffness that absorbs a neglected viscoelasticity is not a stiffness. The explicit treatment is to model the discrepancy as its own term with its own prior — the Kennedy-O'Hagan structure — which keeps the parameters interpretable at the cost of making them less identifiable.

## Propagating and apportioning uncertainty

Once inputs have distributions, the question is what the output's distribution is and which inputs drive it. Monte Carlo sampling is unbiased, assumption-free and converges as $N^{-1/2}$, which is unaffordable when one solve takes hours.

*Polynomial chaos* expands the response in polynomials orthogonal to the input distributions — Legendre for uniform inputs, Hermite for Gaussian — so that moments and variance decompositions follow from the coefficients in closed form rather than from sampling. For a response $Y = \sum_\alpha c_\alpha \Psi_\alpha(\boldsymbol{\xi})$ in orthonormal basis functions, the mean is $c_{\mathbf 0}$ and the variance is $\sum_{\alpha \neq \mathbf 0} c_\alpha^2$. Grouping the coefficients by which inputs their basis function depends on gives the Sobol' sensitivity indices directly.

```python
import itertools
import numpy as np

A_ISH, B_ISH = 7.0, 0.1


def ishigami(x1, x2, x3, a=A_ISH, b=B_ISH):
    """A standard test response with analytically known Sobol' indices: strongly
    nonlinear, non-monotonic, and with a third input that acts only through its
    interaction with the first."""
    return np.sin(x1) + a * np.sin(x2) ** 2 + b * x3**4 * np.sin(x1)


def analytic_indices(a=A_ISH, b=B_ISH):
    p4, p8 = np.pi**4, np.pi**8
    v1 = b * p4 / 5.0 + b**2 * p8 / 50.0 + 0.5
    v2 = a**2 / 8.0
    v13 = 8.0 * b**2 * p8 / 225.0
    total = v1 + v2 + v13
    return np.array([v1, v2, 0.0]) / total, v13 / total, total


def legendre_pce(f, n_dim=3, order=12, scale=np.pi):
    """Coefficients by tensor-product Gauss-Legendre quadrature, inputs uniform
    on [-scale, scale]. Orthonormal basis: sqrt(2n+1) P_n on [-1, 1]."""
    nodes, weights = np.polynomial.legendre.leggauss(order + 1)
    weights = weights / 2.0                       # uniform density on [-1, 1]
    grid = np.array(np.meshgrid(*([nodes] * n_dim), indexing="ij")).reshape(n_dim, -1)
    w = np.array(np.meshgrid(*([weights] * n_dim), indexing="ij")).reshape(n_dim, -1).prod(0)
    y = f(*[scale * g for g in grid])

    def basis(multi_index):
        out = np.ones_like(w)
        for d, n in enumerate(multi_index):
            c = np.zeros(n + 1)
            c[n] = 1.0
            out = out * np.sqrt(2 * n + 1) * np.polynomial.legendre.legval(grid[d], c)
        return out

    multi = [m for m in itertools.product(range(order + 1), repeat=n_dim)
             if sum(m) <= order]
    return {m: float((y * basis(m) * w).sum()) for m in multi}


coef = legendre_pce(ishigami)
variance = sum(c**2 for m, c in coef.items() if sum(m) > 0)


def sobol(dims):
    """Variance share of the basis functions depending on exactly these inputs."""
    return sum(c**2 for m, c in coef.items()
               if {d for d in range(3) if m[d] > 0} == set(dims)) / variance


first_analytic, s13_analytic, var_analytic = analytic_indices()
print(f"total variance   PCE {variance:.5f}   analytic {var_analytic:.5f}")
print(f"first-order      PCE {np.round([sobol([0]), sobol([1]), sobol([2])], 6)}")
print(f"first-order analytic {np.round(first_analytic, 6)}")
print(f"S_13             PCE {sobol([0, 2]):.6f}   analytic {s13_analytic:.6f}")
print("sum of all indices:",
      round(sum(sobol(list(s)) for r in (1, 2, 3)
                for s in itertools.combinations(range(3), r)), 8))
```

The expansion reproduces the analytic total variance and every index to six decimal places, and the indices sum to exactly one. That agreement is itself a verification: the uncertainty-quantification machinery is code like any other and needs its own verification before its output about another model's uncertainty means anything.

The third input's first-order index is zero while its interaction index with the first input is 0.244. A screening method that ranks inputs by main effect alone would discard that input, and discarding it would remove a quarter of the output variance. Biomechanical models are full of such inputs — a wall thickness that matters only in combination with a pressure, a fibre angle that matters only under a particular loading — and this is the argument for a variance-based global method over one-at-a-time sensitivity.

Polynomial chaos has its own limits. The coefficient count grows combinatorially in dimension and order, so beyond a handful of inputs the expansion needs sparsity, and a discontinuous or near-discontinuous response — a contact that opens, a valve that closes, a buckling instability — produces a Gibbs-like failure that no amount of order fixes.

*Gaussian-process surrogates* avoid the basis-function problem, interpolate exactly through the training solves, and return a predictive variance that can be used to decide where to solve next, which makes them the natural choice for expensive solvers and small training budgets. Their cost is cubic in training-set size and their predictive variance depends on a kernel whose length scale is itself fitted.

*Multifidelity* methods exploit the fact that a cheap model correlated with the expensive one carries most of the information. Control variates and multilevel Monte Carlo combine many coarse solves with few fine ones and achieve a target variance at a fraction of the cost, with the variance reduction set by the correlation between fidelities — which should be measured and reported, because an uncorrelated low-fidelity model adds cost without reducing variance. Where the low-fidelity model is a coarse mesh, this is the one UQ strategy that composes cleanly with the calculation verification above, because the fidelity hierarchy and the grid-convergence study are the same sequence of grids.

## The credibility framework

The regulatory response to all of the above is not a demand for more verification but a demand that the *amount* of evidence be matched to what is riding on the model. ASME V&V 40-2018 established the structure, building on V&V 10 for computational solid mechanics and V&V 20 for fluid dynamics and heat transfer: state the *question of interest*, define the *context of use* — the specific role the model plays in answering it — assess *model risk*, then choose credibility goals proportionate to that risk and generate evidence against them.

Model risk is the combination of two factors. *Model influence* is the weight the model's output carries in the decision relative to other evidence; it is highest when the model is the sole support. *Decision consequence* is the severity and probability of harm from an incorrect decision. A model that is one input among several to a low-stakes decision needs little; a model that is the sole evidence for a safety claim needs a great deal.

FDA's final guidance *Assessing the Credibility of Computational Modeling and Simulation in Medical Device Submissions*, issued 17 November 2023 after a draft of 23 December 2021, operationalizes this for device submissions as a nine-step process: state the question of interest, define the context of use, determine model risk, identify credibility evidence, define credibility factors and goals, perform a prospective adequacy assessment, generate the evidence, perform a post-study adequacy assessment, and prepare a credibility assessment report. Its central practical contribution is the list of eight categories of credibility evidence, which widens what counts beyond the verification-and-validation pair: code verification results, model calibration evidence, bench test validation results, in vivo validation results, population-based validation results, emergent model behaviour, model plausibility evidence, and calculation verification or uncertainty quantification using context-of-use simulations. *Emergent model behaviour* — the model reproducing a phenomenon it was not built or fitted to reproduce — is the category that most closely matches how mechanistic modellers actually persuade each other, and it had no formal standing before.

The same vocabulary has now converged across domains. ICH M15, *General Principles for Model-Informed Drug Development*, reached Step 4 on 29 January 2026 and defines question of interest, context of use, model influence, consequence of wrong decision, model risk and model impact as its assessment elements, with model risk rated low, medium or high as the combination of influence and consequence, and with the explicit caution that model risk is a property of answering a specific question rather than of modelling as such. FDA's draft guidance on artificial intelligence to support regulatory decision-making for drug and biological products, issued January 2025 and still at draft status as of September 2026, uses a seven-step credibility assessment with the same model-risk decomposition, and its own footnotes attribute the high-level concepts to ASME V&V 40 and point to the 2023 device guidance for decision consequence. IEC 63719 is in development as a harmonized international credibility standard.

A position paper surveying this landscape argues that the framework as practised stops short in two ways. First, credibility is assessed on the executable model while the error lives in the pipeline: "the credibility of in silico evidence should be assessed at the level of the full computational pipeline", covering data provenance, preprocessing, implementation and post-processing — which is the conclusion Ch. 604 reaches from the error budget. Second, it distinguishes a *regulatory* risk from model risk and holds that it "should be proactively managed", and finds that "International harmonisation of standards and guidance is urgently needed to enable predictable regulatory pathways" (Horner, Amar, Frangi, De Cunha Maluf-Burgman, Marchal and Pappalardo, *Brief. Bioinform.* 27(4), 2026, bbag442).

## What a validated context of use permits

The framework's most consequential idea is also the most frequently ignored in practice: credibility attaches to a context of use, not to a model. A model validated to predict peak wall stress in abdominal aortic aneurysms between 5 and 7 cm, under resting pressure, in the population the validation data came from, is credible for that. Applying it to a 4 cm aneurysm, to a hypertensive crisis, or to a different population is extrapolation, and the credibility evidence does not travel with it.

This is why the first two steps are the question of interest and the context of use, and why they come before any computation. A paper that reports verification and validation without stating the context of use has not stated what its evidence is evidence for, and the reader cannot tell whether their intended application falls inside it. In biomechanics the context of use is routinely wider in the discussion section than in the methods, and the gap between the two is where unearned credibility accumulates.
