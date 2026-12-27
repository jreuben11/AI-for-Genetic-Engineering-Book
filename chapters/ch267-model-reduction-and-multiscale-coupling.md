# Chapter 267 - Model Reduction and Multiscale Coupling

- [Timescale separation](#timescale-separation)
- [Lumping](#lumping)
- [Sensitivity-based and projection-based reduction](#sensitivity-based-and-projection-based-reduction)
- [Surrogates](#surrogates)
- [Coupling patterns](#coupling-patterns)
- [Interface correctness](#interface-correctness)
- [Choosing a reduction](#choosing-a-reduction)

Two inverse operations. Reduction removes detail that does not affect the output of interest, producing a cheaper model with a stated error. Coupling joins models at different scales or in different formalisms, producing a model that is more expensive than either and whose error comes from the interface rather than from either component.

## Timescale separation

The dominant reduction in biochemistry. Write the system in the singularly perturbed form

$$\dot{x} = f(x, y), \qquad \varepsilon \dot{y} = g(x, y),$$

with $\varepsilon$ the ratio of fast to slow timescales. Tikhonov's theorem: if the fast subsystem's equilibrium $y = h(x)$ (solving $g(x,h(x)) = 0$) is asymptotically stable uniformly in $x$, then as $\varepsilon \to 0$ the solution converges to that of the reduced system $\dot{x} = f(x, h(x))$ after an initial layer of duration $O(\varepsilon)$.

Three practical points this makes precise.

**The initial layer is lost.** The reduced model cannot represent the fast transient. If the question concerns the first milliseconds, the reduction is invalid for that question regardless of how small $\varepsilon$ is.

**Stability of the fast subsystem is a condition, not a formality.** Applying QSSA to a fast subsystem that is itself bistable or oscillatory produces a reduced model that silently selects one branch. Check the fast Jacobian's eigenvalues along the slow trajectory.

**The small parameter must be identified, not assumed.** Michaelis–Menten's validity condition is $e_T/(K_M + s_T) \ll 1$, not $e_T \ll s_T$ (Ch. 247), and this distinction decides whether a signalling cascade's reduction is sound.

**Computational singular perturbation** and **intrinsic low-dimensional manifolds** automate the identification: diagonalize the Jacobian, separate eigenmodes by timescale, and project onto the slow subspace, iteratively refining the manifold. These find the separation when it is not obvious from the structure, at the cost of a Jacobian eigendecomposition along the trajectory, and they return the reduced system in a basis that is a linear combination of species rather than a subset — which is accurate and hard to interpret.

## Lumping

Replace $n$ species by $m < n$ pseudo-species through $\hat{x} = M x$ with $M \in \mathbb{R}^{m \times n}$. The reduction is **exact** if there exists $\hat{f}$ with $M f(x) = \hat{f}(Mx)$ for all $x$, which requires the dynamics to be invariant on the lumping's level sets. Exact lumpings exist for monomolecular networks and essentially nowhere else, so practice uses *proper* lumping — $M$ has one non-zero per column, so each species belongs to exactly one group — and accepts an error.

The natural lumpings in biochemistry: combine phospho-forms that are kinetically equivalent, combine isozymes, combine a metabolite pool across compartments when transport is fast. Each is a hypothesis that the lumped members are indistinguishable to the retained dynamics, testable by simulating both and comparing the retained output.

## Sensitivity-based and projection-based reduction

**Sensitivity pruning.** Compute global sensitivities (Ch. 248) of the output of interest to each reaction's rate constant, remove reactions below a threshold, re-fit the remainder, and verify against the full model across the parameter range of interest. This is the most commonly used reduction and the most commonly misapplied: pruning on local sensitivities at one parameter point removes reactions that matter elsewhere in parameter space, so the reduced model is valid only in a neighbourhood that is rarely stated.

**Balanced truncation.** For a linear system, compute the controllability and observability Gramians, balance them so that states are equally controllable and observable, and truncate the states with small Hankel singular values. The error is bounded: $\lVert G - \hat{G} \rVert_\infty \leq 2\sum_{k>m}\sigma_k$. This is the only reduction in the chapter with an a priori error bound, and it applies to the linearization — which is useful for a circuit operating near a setpoint (Ch. 266) and not for a switch or an oscillator.

**Proper orthogonal decomposition.** Collect snapshots of the full system's trajectories, take the leading left singular vectors as a reduced basis, and Galerkin-project. Accuracy depends on whether the snapshots span the regime the reduced model will be used in; POD extrapolates badly by construction. For nonlinear systems the projected residual still requires evaluating the full nonlinearity, so POD must be paired with hyper-reduction (DEIM) to actually be cheaper.

## Surrogates

When the model is a simulator rather than a system of equations — a whole-cell model (Ch. 283), an agent-based tissue model (Ch. 285) — reduction means learning an input–output map.

Design considerations that determine whether a surrogate is usable:

- **Training domain.** The surrogate is valid on the convex hull of its training inputs and nowhere else. State the domain, and reject queries outside it rather than extrapolating.
- **Output choice.** Surrogating a summary statistic (final yield, period, fraction of cells in a state) is far easier than surrogating a full trajectory, and is usually what the application needs.
- **Uncertainty.** A Gaussian-process surrogate gives calibrated uncertainty and scales to a few thousand training points; a neural surrogate scales further and needs an explicit uncertainty mechanism (ensembles, or a quantile head) or it will be confidently wrong at the domain edge.
- **Active learning.** Place new simulation runs where the surrogate's predictive variance is highest, which for an expensive simulator reduces the run count by a large factor compared to a space-filling design.

Operator-learning surrogates for repeated PDE solves are Ch. 272.

## Coupling patterns

**Operator splitting.** Given $\dot{u} = (A + B)u$ with $A$ and $B$ separately easy, alternate the solves. Lie splitting ($e^{hB}e^{hA}$) is first-order; Strang splitting ($e^{(h/2)A}e^{hB}e^{(h/2)A}$) is second-order and costs essentially the same, since consecutive half-steps of $A$ merge across iterations. The splitting error is $O(h^2[A,B])$ for Lie and $O(h^3)$ for Strang, so it vanishes when the operators commute and is largest where reaction and transport are strongly coupled — exactly at a reaction front.

```python
import numpy as np

def strang_rd(u0, D, react, dx, dt, n_steps):
    """Strang-split reaction-diffusion on a periodic 1-D grid.
    Diffusion exactly in Fourier space, reaction by RK4 in physical space."""
    n = u0.shape[-1]
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    decay_half = np.exp(-D[:, None] * k[None, :] ** 2 * (dt / 2.0))

    def diffuse_half(u):
        return np.real(np.fft.ifft(np.fft.fft(u, axis=-1) * decay_half, axis=-1))

    def react_full(u):
        k1 = react(u)
        k2 = react(u + 0.5 * dt * k1)
        k3 = react(u + 0.5 * dt * k2)
        k4 = react(u + dt * k3)
        return u + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    u = u0.copy()
    for _ in range(n_steps):
        u = diffuse_half(u)
        u = react_full(u)
        u = diffuse_half(u)
    return u


# Order verification: halving dt must reduce the error fourfold for Strang.
D = np.array([1.0, 20.0])
def gray_scott(u, F=0.037, K=0.06):
    a, b = u
    return np.array([-a * b * b + F * (1.0 - a),
                     a * b * b - (F + K) * b])

n, L = 256, 2.5
dx = L / n
x = np.linspace(0, L, n, endpoint=False)
u0 = np.stack([1.0 - 0.5 * np.exp(-((x - L / 2) ** 2) / 0.01),
               0.25 * np.exp(-((x - L / 2) ** 2) / 0.01)])

ref = strang_rd(u0, D, gray_scott, dx, 1 / 256, 256 * 2)
errs = []
for m in (8, 16, 32, 64):
    u = strang_rd(u0, D, gray_scott, dx, 1 / m, m * 2)
    errs.append(np.max(np.abs(u - ref)))
print("errors:", np.array(errs))
print("order estimates:", np.log2(np.array(errs[:-1]) / np.array(errs[1:])))
```

Running the order check is the point. A splitting implemented with the half-steps in the wrong place, or with the reaction solved to insufficient accuracy, silently degrades to first order, and the convergence table is the only way to see it. Report it for any coupled solver.

**Monolithic coupling.** Assemble one system and integrate it with one solver. Correct by construction, and only possible when both components are differential equations with compatible state representations. For stiff-plus-nonstiff systems, IMEX schemes treat the stiff part implicitly and the rest explicitly within one integrator, which is the right middle ground.

**Closure-based coupling (HMM-style).** A coarse solver advances the macroscopic state and, whenever it needs a constitutive relation it does not have, calls a microscopic simulator initialized consistently with the current macro state, runs it briefly, and extracts the needed quantity. The reinitialization — lifting a coarse state to a consistent fine state — is the hard part and the main error source, because many fine states map to the same coarse state and the choice matters. Equation-free coarse projective integration applies the same pattern with the macro model unavailable in closed form: simulate the fine model briefly, estimate the coarse time derivative, take a long explicit step, lift and repeat.

**Formalism-crossing couplings** in this track:

| Coupling | Pattern | Main error source |
|---|---|---|
| ODE ↔ stochastic (Ch. 250) | Dynamic partition by abundance | Species crossing the partition threshold |
| ODE ↔ FBA (dFBA, Ch. 264) | Outer ODE, inner LP per step | LP degeneracy causing flux discontinuities |
| Boolean ↔ agent-based (Ch. 286) | Per-cell Boolean state, shared environment | Boolean update rate vs. agent timestep |
| Kinetic ↔ spatial (Ch. 282) | Reaction operator plus transport operator | Splitting error at fronts; voxel size (Ch. 250) |
| Process composition (Ch. 263) | Typed ports over shared stores | Update reconciliation policy |

## Interface correctness

Most multiscale model failures are interface bugs, not physics errors. The checks that catch them:

**Units and types at the boundary.** Declare them and check them programmatically. A metabolic process emitting mmol gDW$^{-1}$ h$^{-1}$ into a store a growth process reads as mM is the archetypal failure, and it produces a plausible-looking wrong answer rather than a crash. Typed schemas (Ch. 263) make this a load-time error.

**Conservation across the coupling.** Total mass, charge or molecule count should be conserved across the interface to solver tolerance. Instrument it and assert on it during development: a slow drift in a conserved total is the signature of a coupling that double-counts or drops a flux.

**Timestep convergence.** Halve the coupling interval and check that the answer converges at the expected order. If it does not converge, the coupling is wrong; if it converges at a lower order than designed, there is a bug in the splitting.

**Single-component validation.** Each component must reproduce its standalone behaviour when the other is held at a constant, consistent state. This separates coupling bugs from component bugs and is cheap.

**Stability of the coupled system.** The coupling can destabilize two stable components — an explicit exchange between two stiff subsystems has its own stability limit on the coupling interval, independent of each solver's internal step. Reducing the internal tolerances will not fix it; reducing the coupling interval will.

## Choosing a reduction

| Goal | Method | Error statement |
|---|---|---|
| Remove fast equilibrated species | QSSA / tQSSA, with the validity condition checked | $O(\varepsilon)$ after the initial layer |
| Remove fast modes without structural insight | CSP / ILDM | Controlled by the mode-splitting threshold |
| Merge kinetically equivalent species | Proper lumping | Verified empirically against the retained output |
| Reduce a linearized model near a setpoint | Balanced truncation | A priori $\mathcal{H}_\infty$ bound |
| Replace an expensive simulator | GP or neural surrogate with active learning | Predictive variance, inside the training domain only |
| Reduce by discarding reactions | Global sensitivity pruning | Only on the parameter range tested |

State the error, state the domain, and keep the full model runnable so the reduction can be re-verified when the question changes. A reduction is valid for a question, not for a system, and the commonest failure is reusing a reduction derived for one output to predict another.
