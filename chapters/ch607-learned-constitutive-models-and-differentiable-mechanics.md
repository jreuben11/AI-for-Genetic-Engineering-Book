# Chapter 607 - Learned Constitutive Models and Differentiable Mechanics

- [Why the constitutive law is where learning enters](#why-the-constitutive-law-is-where-learning-enters)
- [What the law must satisfy](#what-the-law-must-satisfy)
- [Architectures](#architectures)
- [Training on what is actually measured](#training-on-what-is-actually-measured)
- [Differentiating through a nonlinear solve](#differentiating-through-a-nonlinear-solve)
- [Extrapolation is the binding constraint](#extrapolation-is-the-binding-constraint)
- [What a learned law changes and what it does not](#what-a-learned-law-changes-and-what-it-does-not)

## Why the constitutive law is where learning enters

Of the ingredients in a mechanics problem, most are not in doubt. Balance of momentum is a conservation law. The kinematics of the deformation gradient are definitions. Boundary conditions are modelling choices about the surroundings. The constitutive law — the map from deformation to stress — is the only part that encodes what the material actually is, and for biological tissue it is the part nobody can derive.

The classical response is to pick a functional form from a catalogue (Ch. 587) and fit its parameters. That embeds two separate commitments: a hypothesis about functional form, which is rarely tested, and a set of parameter values, which are. Learned constitutive models attack the first commitment by letting the functional form be discovered from data, while retaining the physical requirements that any admissible law must satisfy.

## What the law must satisfy

A neural network trained to map strain to stress with no constraints will violate things that are not negotiable, and the violations are not cosmetic: they break the solver and they break the physics.

*Thermodynamic consistency*. For an elastic material the stress must derive from a stored-energy potential, $\mathbf{P} = \partial W/\partial \mathbf{F}$. A network that outputs stress directly has no potential behind it, so a closed deformation cycle can extract net work from the material, which is a perpetual motion machine and which a time-stepping solver will happily exploit. The fix is structural: learn $W$ as a scalar and obtain stress by differentiating it, which autodiff makes free.

*Objectivity and material symmetry*. $W$ must be invariant under superposed rigid rotations, which is guaranteed by making it a function of $\mathbf{C} = \mathbf{F}^{\top}\mathbf{F}$ rather than $\mathbf{F}$, and must respect the material's symmetry group, which for isotropy means dependence through the invariants $I_1, I_2, I_3$ and for transverse isotropy or orthotropy means the additional invariants formed with the structural tensors.

*Normalization*. $W = 0$ and $\mathbf{P} = \mathbf{0}$ in the undeformed state. Omitting this gives a material that is pre-stressed in its own reference configuration, which then fights every boundary condition.

*Growth conditions*. $W \to \infty$ as $\det\mathbf{F} \to 0^+$, so that no finite load can invert an element.

*Polyconvexity*, the condition that $W$ be a convex function of $(\mathbf{F}, \mathrm{cof}\,\mathbf{F}, \det\mathbf{F})$ jointly, is the one that is genuinely optional. It is sufficient for existence of minimizers and it tends to produce better-behaved Newton iterations, which is why most physics-augmented architectures enforce it. The standard construction composes a convex nondecreasing function with a polyconvex argument: since $I_1$ and $I_2$ are themselves polyconvex in $\mathbf{F}$, a sum of convex nondecreasing functions of $I_1 - 3$ and $I_2 - 3$ with non-negative weights is polyconvex by construction, which is what input-convex neural networks with non-negative weights and convex nondecreasing activations implement.

The cost is representational. A systematic study of this trade-off derives local ellipticity guarantees for two Mooney-Rivlin-type potentials that violate the usual sufficient conditions for polyconvexity, then compares physics-augmented architectures on analytical and homogenization data. For a rank-one laminate the restrictive monotonicity and convexity constraints limited approximation accuracy; for a hexagonal fibre composite the limitation was instead the incomplete polyconvex invariant basis, which equally affects non-polyconvex models built on the same invariants; for a composite with randomly distributed inclusions there was no comparable limitation. In finite-element simulations the reduced stress accuracy of the polyconvex formulations produced only moderate deviations in structural response, while the non-polyconvex formulation "enabled stable simulations, including numerically challenging cases, demonstrating that polyconvexity was not necessary for numerical robustness in these particular examples". The authors' summary is that the findings "highlight practical limitations of specific polyconvex formulations rather than intrinsic limitations of polyconvexity itself" (Klein, Ortigosa, Roth, Kalina, Martínez-Frutos, Kästner and Weeger, 2026, arXiv:2605.31392). Polyconvexity is therefore a defensible default and not a requirement, and which sufficient condition is used to enforce it matters as much as whether it is enforced.

## Architectures

*Constitutive artificial neural networks* build $W$ from a fixed library of candidate terms in the invariants — linear, quadratic, exponential and logarithmic functions of $I_1 - 3$ and $I_2 - 3$ — with non-negative weights. Because every term is a recognizable classical model component, a trained network can be read off as a closed-form strain-energy function, which is the property that distinguishes this family from a generic network. Kolmogorov-Arnold parameterizations pursue the same goal of a closed-form result from heterogeneous experiments (arXiv:2611.26528, 2026).

*Input-convex neural networks* are the general-purpose version: a feedforward network with non-negative weights on all but the first layer and convex nondecreasing activations is convex in its inputs by construction, so feeding it polyconvex invariants gives a polyconvex potential with far more expressive capacity than a fixed library. The trade is interpretability: the result is a function, not a formula.

*Sparse discovery* adds an $L_1$ or $L_0$ penalty so that most library terms are driven to zero and a compact, interpretable model survives. EUCLID-type methods do this directly from full-field displacement data and reaction forces, without ever applying a homogeneous test. Sparse constitutive networks pursue compactness explicitly (arXiv:2611.30378, 2026), and statistical model distillation extends the idea to inelastic laws with quantified uncertainty (arXiv:2612.02550, 2026).

*Probabilistic formulations* return a distribution over laws rather than one law. This matters for tissue because the law differs between specimens and few specimens can be tested: hierarchical Bayesian physics-augmented networks infer a population of hyperelastic laws from scarce, noisy data, separating specimen-to-specimen variability from measurement uncertainty (arXiv:2611.17892, 2026) — which is the structure the soft-tissue literature needs, because specimens vary more than repeat tests on one specimen do.

## Training on what is actually measured

The classical workflow cuts standardized specimens and runs homogeneous uniaxial, biaxial and shear tests. For tissue this is often impossible: the specimen is small, irregular, anisotropic and inhomogeneous, and cutting it changes it by releasing residual stress.

Full-field methods replace homogeneous tests with an inhomogeneous one. Load a specimen of whatever shape, measure the displacement field by digital image correlation or imaging, and use the fact that the field must satisfy equilibrium everywhere. Each material point then sees a different deformation state, so a single experiment samples a region of deformation space rather than a curve through it, and the reaction force supplies the absolute stress scale that a displacement field alone cannot. The inverse problem is then solved either by minimizing the equilibrium residual directly, or by differentiating through a finite-element solve.

Differentiable finite elements make the second route practical. Hyperelastic constitutive discovery with differentiable finite elements and structure-preserving networks (arXiv:2603.26517, 2026) and region-specific multiaxial characterization of human brain tissue by a differentiable finite-element framework (arXiv:2612.21848, 2026) are both instances, and neural operators have been applied to the constitutive inverse problem as an alternative to iterative optimization altogether (arXiv:2607.15049, 2026). The geometric half of the problem can be identified jointly: a fully differentiable framework for inverse identification of both geometry and material parameters addresses the stress-free-configuration problem of Ch. 604 in the same optimization (arXiv:2609.18109, 2026).

## Differentiating through a nonlinear solve

A finite-element solve finds $\mathbf{u}^*$ such that $\mathbf{r}(\mathbf{u}^*, \boldsymbol{\theta}) = \mathbf{0}$, by Newton iteration. The gradient of a loss $\mathcal{L}(\mathbf{u}^*(\boldsymbol{\theta}))$ with respect to the material parameters $\boldsymbol{\theta}$ can be obtained two ways.

Unrolling differentiates every Newton iteration, which is correct but stores the whole iteration history and costs memory proportional to iteration count. The implicit function theorem avoids this entirely: differentiating the residual identity gives

$$\frac{\partial \mathbf{r}}{\partial \mathbf{u}}\frac{d\mathbf{u}^*}{d\boldsymbol{\theta}} + \frac{\partial \mathbf{r}}{\partial \boldsymbol{\theta}} = \mathbf{0} \quad\Longrightarrow\quad \frac{d\mathcal{L}}{d\boldsymbol{\theta}} = -\left(\frac{\partial \mathcal{L}}{\partial \mathbf{u}}\mathbf{K}^{-1}\right)\frac{\partial \mathbf{r}}{\partial \boldsymbol{\theta}}$$

where $\mathbf{K} = \partial\mathbf{r}/\partial\mathbf{u}$ is the tangent stiffness that Newton already assembled and factorized at the solution. One extra linear solve with the transposed tangent — the adjoint solve — yields the gradient with respect to every parameter at once, independent of their number, and the iteration history is never stored. This is why differentiable mechanics scales to spatially varying parameter fields where finite differences cannot.

The practical conditions are easy to miss. The gradient is exact only at a converged solution: a loosely converged Newton solve gives a gradient that is wrong by more than the solution is. And $\mathbf{K}$ must be nonsingular, so the method fails exactly at limit points and bifurcations — the buckling and snap-through events where the mechanics is most interesting.

## Extrapolation is the binding constraint

A learned law is an interpolant. Where the training data goes, it is as good as the data; beyond, it is whatever its basis functions do, and the basis functions were chosen for admissibility rather than for asymptotic behaviour. The experiment below fits a physics-augmented potential to uniaxial data from a known law, then asks it about other deformation modes at the same stretches.

```python
import jax
import jax.numpy as jnp
from functools import partial

jax.config.update("jax_enable_x64", True)

# Ground truth: a three-term Ogden law in the principal stretches. The chosen
# parameters are synthetic, not a fit to any material; the point is that an
# Ogden form is not exactly representable in a finite I1/I2 basis, so the model
# below cannot recover it by luck.
MU_OGDEN = jnp.array([0.62, 1.2e-3, -1.0e-2])
ALPHA_OGDEN = jnp.array([1.3, 5.0, -2.0])


def W_ogden(l1, l2, l3):
    return jnp.sum(MU_OGDEN / ALPHA_OGDEN
                   * (l1**ALPHA_OGDEN + l2**ALPHA_OGDEN + l3**ALPHA_OGDEN - 3.0))


# Isochoric deformation modes, parameterized by one stretch each.
def uniaxial(l):    return (l, l**-0.5, l**-0.5)
def pure_shear(l):  return (l, jnp.ones_like(l), 1.0 / l)
def equibiaxial(l): return (l, l, l**-2.0)


def nominal_stress(W, mode, l, n_indep):
    """Substituting incompressibility leaves W a function of one stretch, so the
    nominal stress follows by differentiation: dW/dl equals n_indep * P, where
    n_indep is the number of stretched directions sharing the load."""
    return jax.grad(lambda x: W(*mode(x)))(l) / n_indep


def reduced_invariants(l1, l2, l3):
    i1 = l1**2 + l2**2 + l3**2 - 3.0
    i2 = (l1 * l2) ** 2 + (l2 * l3) ** 2 + (l3 * l1) ** 2 - 3.0
    return i1, i2


def basis(x):
    """Each term is convex and nondecreasing on x >= 0 and vanishes at x = 0, so
    a non-negatively weighted sum is polyconvex and normalized by construction."""
    softplus = jax.nn.softplus
    return jnp.stack([x, x**2, x**3, softplus(x) - softplus(0.0), jnp.exp(0.5 * x) - 1.0])


def W_model(params, l1, l2, l3):
    a1, a2 = jax.nn.softplus(params["a1"]), jax.nn.softplus(params["a2"])
    i1, i2 = reduced_invariants(l1, l2, l3)
    return jnp.sum(a1 * basis(i1)) + jnp.sum(a2 * basis(i2))


lam_train = jnp.linspace(1.02, 2.0, 25)
y_train = jax.vmap(partial(nominal_stress, W_ogden, uniaxial, n_indep=1))(lam_train)


def loss(params):
    pred = jax.vmap(lambda l: nominal_stress(partial(W_model, params), uniaxial, l, 1))
    return jnp.mean((pred(lam_train) - y_train) ** 2) / jnp.mean(y_train**2)


def fit(params, steps=4000, lr=0.05, b1=0.9, b2=0.999):
    grad = jax.jit(jax.grad(loss))
    m = jax.tree.map(jnp.zeros_like, params)
    v = jax.tree.map(jnp.zeros_like, params)
    for step in range(1, steps + 1):
        g = grad(params)
        m = jax.tree.map(lambda a, b: b1 * a + (1 - b1) * b, m, g)
        v = jax.tree.map(lambda a, b: b2 * a + (1 - b2) * b * b, v, g)
        mh = jax.tree.map(lambda a: a / (1 - b1**step), m)
        vh = jax.tree.map(lambda a: a / (1 - b2**step), v)
        params = jax.tree.map(lambda a, b, c: a - lr * b / (jnp.sqrt(c) + 1e-9),
                              params, mh, vh)
    return params


params = fit({"a1": -2.0 * jnp.ones(5), "a2": -2.0 * jnp.ones(5)})
print(f"training loss (relative MSE): {float(loss(params)):.2e}")


def report(name, mode, n_indep, lo, hi):
    l = jnp.linspace(lo, hi, 40)
    truth = jax.vmap(partial(nominal_stress, W_ogden, mode, n_indep=n_indep))(l)
    pred = jax.vmap(lambda x: nominal_stress(partial(W_model, params), mode, x, n_indep))(l)
    err = float(jnp.sqrt(jnp.mean((pred - truth) ** 2) / jnp.mean(truth**2)))
    i1, i2 = jax.vmap(lambda a: reduced_invariants(*mode(a)))(l)
    print(f"{name:28s} rel. error {err:7.3f}   "
          f"I1-3 <= {float(i1.max()):5.2f}   I2-3 <= {float(i2.max()):5.2f}")


report("uniaxial, 1.02-2.0 (train)", uniaxial, 1, 1.02, 2.0)
report("uniaxial, 2.0-3.5", uniaxial, 1, 2.0, 3.5)
report("pure shear, 1.02-2.0", pure_shear, 1, 1.02, 2.0)
report("equibiaxial, 1.02-2.0", equibiaxial, 2, 1.02, 2.0)
```

The model fits its training curve to 4% relative error. Pushed along the same deformation path to stretch 3.5 it is wrong by a factor of three. Asked about pure shear *at stretches it has already seen*, it is wrong by 63%. Asked about equibiaxial tension at those same stretches, it is wrong by a factor of 33, and at $\lambda = 2$ specifically it overpredicts the stress by two orders of magnitude.

The invariant coverage printed alongside explains all four numbers and is the actionable part. Uniaxial stretches from 1.02 to 2.0 reach $I_1 - 3 \le 2.00$ and $I_2 - 3 \le 1.25$. Pure shear over the same stretches reaches $I_2 - 3 \le 2.25$, not quite twice as far, and the error is moderate. Equibiaxial over the same stretches reaches $I_2 - 3 \le 13.50$, more than ten times as far, and the error is catastrophic. Uniaxial pushed to 3.5 reaches $I_1 - 3 \le 9.82$, about five times as far, with error in between. The errors rank by distance in invariant space and not at all by stretch.

The lesson generalizes past this architecture. *Stretch range is the wrong way to describe a training set.* A law is interpolating when the invariants it is evaluated at lie inside the convex hull of those it was trained on, and extrapolating otherwise, and the deformation mode determines where in invariant space a given stretch lands. This is why a tissue law fitted to uniaxial data — which is most of the published tissue data — cannot be trusted in the biaxial states that physiological loading actually produces, and why biaxial testing is not an optional refinement. It is also why reporting the invariant hull of the training data, which almost no paper does, would let a reader tell at a glance whether a law is being used inside its evidence.

Two mitigations exist and neither is a solution. Constraining the basis to terms with controlled growth bounds how badly extrapolation can fail, at the cost of representational capacity — the trade-off the polyconvexity study above quantifies. Probabilistic formulations do not fix the extrapolation but do flag it, because posterior variance grows where data is absent, which converts a confidently wrong prediction into an uncertain one. That is a real improvement in a design loop, where an uncertain prediction can trigger an experiment and a confident wrong one cannot.

## What a learned law changes and what it does not

Learned constitutive models remove the functional-form commitment and make full-field data usable, which are both substantial. They do not remove non-identifiability: if two parameter combinations produce the same stress on the data available, a network has the same problem as a closed form, now spread over more parameters and harder to diagnose. They do not remove the residual-stress problem, because the reference configuration is still unknown (Ch. 604). And they do not remove the measurement ceiling — a law fitted to data with 10% stress uncertainty is a law known to 10%, however flexible its parameterization.

What they add that closed forms cannot is a gradient. A differentiable law inside a differentiable solver makes the whole forward model differentiable with respect to geometry, material and load, which is what turns a simulation into an inverse-design tool rather than a forward predictor. The surrogates of Ch. 608 are the other route to the same capability, and they trade the exactness of the gradient for speed.
