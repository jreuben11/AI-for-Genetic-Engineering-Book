# Chapter 248 - Kinetic Modelling of Pathways

- [Assembling the system](#assembling-the-system)
- [Rate law selection](#rate-law-selection)
- [Ensemble modelling](#ensemble-modelling)
- [Metabolic control analysis](#metabolic-control-analysis)
- [Sensitivity beyond the local limit](#sensitivity-beyond-the-local-limit)
- [Interface with the other formalisms](#interface-with-the-other-formalisms)

A pathway kinetic model is a system of ODEs over metabolite concentrations with rate laws from Ch. 247. It predicts transients, control distribution and the response to enzyme-level perturbation — things constraint-based models (Ch. 264) cannot predict — at the cost of requiring parameters that are mostly unmeasured. The engineering question is how to get useful answers from a model whose parameters are unknown by one to two orders of magnitude.

## Assembling the system

With stoichiometric matrix $S \in \mathbb{R}^{m \times n}$ and rate vector $v(x, p)$,

$$\dot{x} = S\, v(x, p).$$

$S$ is generally rank-deficient: $\mathrm{rank}(S) = r < m$. The left null space spans the conserved moieties (total adenylate, total NAD, total enzyme in a modification cycle), so the system has $m - r$ algebraic conservation relations. Integrating the full $m$-dimensional system lets numerical drift violate them. Partition rows into $r$ independent and $m-r$ dependent species,

$$x = \begin{pmatrix} x_{\mathrm{ind}} \\ x_{\mathrm{dep}} \end{pmatrix}, \qquad S = L\, S_{\mathrm{red}}, \qquad x_{\mathrm{dep}} = T + L_0 x_{\mathrm{ind}},$$

integrate only $\dot{x}_{\mathrm{ind}} = S_{\mathrm{red}} v$, and recover the rest algebraically. libRoadRunner and COPASI do this automatically; a hand-rolled model usually does not, and the symptom is a slow drift in total cofactor over long simulations.

**Boundary conditions.** External metabolites are held fixed (chemostat feed, infinite sink) or driven by a measured trace. Which species are boundary is a modelling decision that determines whether the model has a steady state at all. A model with all species internal and no fixed pools has only the trivial equilibrium.

**Stiffness.** Biochemical networks span enzymatic turnovers at $10^{-1}$–$10^{2}\ \mathrm{s^{-1}}$ and binding events at $10^{6}$–$10^{9}\ \mathrm{M^{-1}s^{-1}}$. Condition numbers of $10^{6}$ and above are routine. Explicit solvers are unusable; use an implicit stiff solver (Kvaerno5, Rodas, CVODE/IDA) with absolute tolerances set per species, because concentrations span nanomolar to millimolar and a single `atol` either wastes work on abundant species or ignores scarce ones entirely.

## Rate law selection

Three regimes, in decreasing order of evidence:

1. **Mechanistically characterized reaction.** Use the measured mechanism with its measured parameters, with Haldane relations imposed.
2. **Known stoichiometry and regulation, unknown mechanism.** Use a modular or convenience rate law (Ch. 247) with allosteric modifiers appended multiplicatively. This is the common case in central carbon metabolism.
3. **Reaction known only from annotation.** Use reversible mass action or a convenience law with default $K_M$; recognize that this reaction is now a free parameter block, not a constraint.

The number of kinetic parameters grows roughly as the number of substrates plus products plus modifiers per reaction, so a 50-reaction model carries several hundred parameters against, typically, a handful of measured time courses in tens of metabolites. The model is underdetermined by construction. Two responses are legitimate — ensemble modelling and targeted identifiability analysis — and one is not, which is to fit a single parameter vector by global optimization and report its predictions as the model's.

## Ensemble modelling

The ensemble approach samples parameter vectors consistent with everything that *is* known, then asks which predictions are shared across the ensemble.

The standard construction fixes a reference steady state from fluxomics and metabolomics, which pins $v^{\mathrm{ref}}$ and $x^{\mathrm{ref}}$; that leaves, for each reaction, the *saturation state* (which substrate-binding sites are occupied at the reference) as the free quantity. Sampling saturations in $[0,1]$ and back-calculating $V_{\max}$ and $K_M$ from the reference flux and concentration produces a parameter set that reproduces the reference state exactly. Each sample is then checked for local stability by the sign of the Jacobian eigenvalues, and unstable samples are rejected.

The ORACLE framework and its Python implementation SKiMpy formalize this: thermodynamic feasibility first (Ch. 249), then flux and concentration sampling, then saturation sampling, then stability screening. Yield is the problem — in large networks the fraction of samples that are locally stable can fall below $10^{-3}$, which makes naive rejection sampling intractable.

Generative models address exactly that bottleneck. REKINDLE (Choudhury et al., *Nature Machine Intelligence* 4, 2022) trains a GAN on the parameter vectors that survive screening and then generates new ones at high acceptance, cutting the cost of producing large stable ensembles by orders of magnitude relative to rejection sampling. RENAISSANCE (Choudhury et al., *Nature Catalysis* 2024) replaces the discriminator with an evolutionary search over a generator's weights, scored directly on whether emitted models are stable and consistent with observed physiology; applied to *E. coli*, it produced ensembles that reproduced measured bioreactor dynamics and remained stable under genetic and environmental perturbation.

The caution this literature does not always state: a generative model trained on accepted samples reproduces the *acceptance region*, which is a statement about stability and reference-state consistency, not about the true parameters. An ensemble that is unanimous about a prediction is unanimous given those constraints; if the constraints omit a regulatory interaction, the unanimity is an artefact. Ensemble agreement is a necessary condition for a robust prediction, not evidence of correctness.

## Metabolic control analysis

MCA quantifies how steady-state flux and concentration respond to infinitesimal changes in enzyme activity. Define the scaled elasticity of reaction $j$ to metabolite $i$,

$$\varepsilon^j_i = \frac{\partial \ln v_j}{\partial \ln x_i},$$

which is a local property of the rate law, computable analytically or by autodiff. The flux control coefficient of enzyme $j$ on flux $k$,

$$C^{J_k}_j = \frac{\partial \ln J_k}{\partial \ln e_j},$$

is a systemic property. The two are linked by the control matrix equations: with $C^J$ the flux control matrix, $C^S$ the concentration control matrix, and $\varepsilon$ the elasticity matrix,

$$C^S = -\left(S_{\mathrm{red}} \varepsilon L\right)^{-1} S_{\mathrm{red}}, \qquad C^J = I + \varepsilon L\, C^S.$$

Two theorems follow. The **summation theorem**, $\sum_j C^{J}_j = 1$, says control is a shared and conserved quantity: there is no rate-limiting step in general, only a distribution. The **connectivity theorem**, $\sum_j C^{J}_j \varepsilon^j_i = 0$, ties systemic control to local kinetics.

The practical content for strain engineering (Ch. 446, Part LVI): overexpressing a single enzyme with a flux control coefficient of 0.1 raises flux by about 10% of the fractional enzyme increase, and control redistributes as soon as you do it, so sequential single-target engineering has diminishing returns that MCA predicts quantitatively. The coefficients are also strictly local — they describe the response to infinitesimal perturbation around one steady state, and a tenfold overexpression is not infinitesimal.

```python
import jax
import jax.numpy as jnp
import diffrax as dfx

jax.config.update("jax_enable_x64", True)

# Three-step linear pathway: Xo -> A -> B -> Xf, reversible MM, Xo/Xf fixed.
# Parameters: (Vmax, Km_sub, Km_prod, Keq) per reaction.
P = jnp.array([[1.0, 0.5, 0.5, 10.0],
               [1.0, 0.4, 0.6,  8.0],
               [1.0, 0.6, 0.4, 12.0]])
Xo, Xf = 5.0, 0.1
S_red = jnp.array([[ 1.0, -1.0,  0.0],      # dA/dt
                   [ 0.0,  1.0, -1.0]])     # dB/dt

def rates(x, e):
    A, B = x
    sub = jnp.array([Xo, A, B])
    prod = jnp.array([A, B, Xf])
    Vm, Ks, Kp, Keq = P[:, 0], P[:, 1], P[:, 2], P[:, 3]
    Vr = Vm * Kp / (Keq * Ks)                # Haldane
    return e * (Vm * sub / Ks - Vr * prod / Kp) / (1.0 + sub / Ks + prod / Kp)

def f(t, x, e):
    return S_red @ rates(x, e)

def steady_state(e, x0=jnp.array([1.0, 1.0])):
    sol = dfx.diffeqsolve(
        dfx.ODETerm(f), dfx.Kvaerno5(), t0=0.0, t1=1e4, dt0=1e-3, y0=x0, args=e,
        stepsize_controller=dfx.PIDController(rtol=1e-10, atol=1e-12),
        max_steps=10**6,
    )
    return sol.ys[-1]

e0 = jnp.ones(3)
x_ss = steady_state(e0)

# Flux control coefficients by autodiff through the steady-state solve.
def log_flux(log_e):
    e = jnp.exp(log_e)
    return jnp.log(rates(steady_state(e), e)[2])        # flux through step 3

C_J = jax.grad(log_flux)(jnp.log(e0))
print("flux control coefficients:", C_J, " sum:", C_J.sum())  # sums to 1.0

# Elasticities are local: differentiate the rate law, not the solve.
eps = jax.jacfwd(lambda x: jnp.log(rates(x, e0)))(x_ss) * x_ss
```

Differentiating through the steady-state solve is wasteful; the implicit-function route is to solve $S_{\mathrm{red}} \varepsilon L\, C^S = -S_{\mathrm{red}}$ directly from the elasticity matrix, which costs one $r \times r$ linear solve. Use autodiff through the solver as the cross-check on an analytic implementation, since the summation theorem gives a free correctness test.

## Sensitivity beyond the local limit

Local sensitivities are first derivatives at one point in parameter space. With parameters uncertain over orders of magnitude, that is the wrong object. Global sensitivity analysis — Sobol indices from a quasi-random design, or Morris screening when the budget is tight — attributes output variance to parameters across the plausible region. In kinetic models the result is almost always that a small number of parameters dominate and the rest are irrelevant to the output of interest, which is also the answer to "which parameter should I measure next".

Morris screening costs $O(k)$ model evaluations for $k$ parameters and reliably separates negligible from non-negligible; Sobol costs $O(k \cdot N)$ with $N$ in the thousands and additionally quantifies interaction. For a stiff 100-parameter model at seconds per simulation, Morris first, Sobol on the survivors.

## Interface with the other formalisms

Kinetic and constraint-based models answer different questions over the same stoichiometry, and the interfaces matter.

- **Reference flux from FBA.** Ensemble construction needs $v^{\mathrm{ref}}$; it is usually taken from ${}^{13}$C-MFA where available and from pFBA otherwise. An FBA-derived reference imports FBA's optimality assumption into the kinetic model.
- **Thermodynamic pre-filtering.** Reaction directions must be consistent with $\Delta_r G'$ before any rate law is assigned (Ch. 249), otherwise the ensemble contains models that run reactions backwards against their driving force.
- **Enzyme cost.** $V_{\max} = k_{\mathrm{cat}} e$ links kinetic models to proteome allocation (Ch. 251); the same $k_{\mathrm{cat}}$ uncertainty afflicts both.
- **Dynamic FBA** couples an extracellular ODE to an inner LP solved at each step (Ch. 264), which is the pragmatic hybrid when intracellular kinetics are unknown but exchange dynamics are the question.

A kinetic model earns its keep when the question is dynamic, when control distribution matters, or when regulation is the mechanism being tested. For yield and flux-distribution questions at steady state under a stated objective, the constraint-based model answers with far fewer assumptions and should be preferred.
