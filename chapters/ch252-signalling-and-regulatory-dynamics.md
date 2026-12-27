# Chapter 252 - Signalling and Regulatory Dynamics

- [Motifs and what each one does](#motifs-and-what-each-one-does)
- [Ultrasensitivity](#ultrasensitivity)
- [Bistability and oscillation](#bistability-and-oscillation)
- [Estimating parameters from time courses](#estimating-parameters-from-time-courses)
- [Model selection among topologies](#model-selection-among-topologies)
- [What a fitted signalling model supports](#what-a-fitted-signalling-model-supports)

Signalling networks compute. The vocabulary of that computation is a small set of motifs whose dynamical behaviour is understood analytically, and the engineering problem is to select motifs that produce a required input–output behaviour and to parameterize them from time-course data that usually cannot distinguish them.

## Motifs and what each one does

Network motifs are subgraphs over-represented relative to a degree-preserving random graph null (Milo, Alon and colleagues). Over-representation alone is weak evidence of function, but each motif's dynamics is a theorem.

**Negative autoregulation (NAR).** A repressor repressing its own promoter. Two consequences: the response time to steady state is shortened, because a strong promoter drives rapid accumulation until repression bites, decoupling the response time from the protein's dilution rate; and steady-state output becomes robust to promoter strength and to intrinsic noise. NAR is the most common transcription-factor motif in *E. coli* and the default choice for a part whose level must be reproducible.

**Positive autoregulation (PAR).** Slows the response and, with sufficient ultrasensitivity, creates bistability. PAR is the elementary memory element.

**Coherent feedforward loop (C1-FFL) with AND logic.** X activates Y and Z; Y activates Z. Z turns on only after Y accumulates past its threshold, so brief input pulses produce no output — a persistence detector with sign-sensitive delay: delay on the ON transition, none on the OFF transition. With OR logic the delay moves to the OFF transition.

**Incoherent feedforward loop (I1-FFL).** X activates Z and activates a repressor Y of Z. Output rises then falls: a pulse generator, which also accelerates the response relative to simple regulation and, in the appropriate parameter regime, responds to the fold change of the input rather than its absolute level. The conditions for that invariance, and the engineered realizations, are Ch. 330.

**Single-input module (SIM) and dense overlapping regulon (DOR).** A SIM with graded activation thresholds produces temporal ordering of the regulon — the mechanism behind flagellar and amino-acid biosynthesis assembly order. A DOR is a multi-input gate; its logic is not reducible to a motif and requires the full regulatory function.

For design, these are the standing results: NAR for precision, PAR for memory, C1-FFL for noise rejection on the input, I1-FFL for pulses and for fold-change detection, delayed negative feedback for oscillation.

## Ultrasensitivity

Most interesting dynamics requires an input–output relation steeper than hyperbolic. The local steepness is the logarithmic gain $n_{\mathrm{eff}} = d\ln(\text{output})/d\ln(\text{input})$, evaluated at half-maximal output; a Hill-like response with apparent coefficient $n$ has $n_{\mathrm{eff}} \approx n$. Five mechanisms produce $n_{\mathrm{eff}} > 1$ and they are experimentally distinguishable.

**Cooperative binding** (Ch. 247). Bounded by the number of sites.

**Zero-order ultrasensitivity** (Goldbeter and Koshland). In a covalent modification cycle where both the kinase and the phosphatase are saturated by their substrate, the fraction modified is

$$W^\ast = G(v_1, v_2, J_1, J_2), \qquad J_i = K_{M,i}/[S]_{\mathrm{tot}},$$

with $G$ the Goldbeter–Koshland function. As $J_1, J_2 \to 0$ the response approaches a step; $n_{\mathrm{eff}}$ scales roughly as $1/\sqrt{J}$, so $K_M$ at one per cent of substrate gives effective Hill coefficients near 10. The signature is dependence on *substrate* concentration: dilute the substrate and the ultrasensitivity disappears.

**Multistep and multisite modification.** $n$ phosphosites requiring full occupancy for activity, with distributive kinetics, gives $n_{\mathrm{eff}}$ approaching $n$. Processive kinetics gives none. The MAPK cascade's three tiers of dual-site modification compound to measured Hill coefficients of 4–5 at the terminal kinase.

**Molecular titration / sequestration.** An inhibitor binding its target stoichiometrically with high affinity buffers the free target at near zero until the inhibitor is saturated, then releases it sharply. The threshold is set by the inhibitor's total concentration, not by an affinity, and the sharpness by the ratio of affinity to concentration. This is the mechanism behind sigma-factor/anti-sigma pairs and the easiest ultrasensitive element to build synthetically, because the threshold is tunable by expression level.

**Substrate competition.** Two substrates competing for a shared enzyme produce inverse-ultrasensitive coupling; relevant mostly as an unintended effect in overloaded cells.

$$G(v_1, v_2, J_1, J_2) = \frac{2 v_1 J_2}{B + \sqrt{B^2 - 4(v_2 - v_1)v_1 J_2}}, \quad B = v_2 - v_1 + v_1 J_2 + v_2 J_1.$$

## Bistability and oscillation

Two structural theorems (Thomas conjectures, proved under conditions by Soulé and others) constrain which topologies can do what:

- A positive circuit in the interaction graph is **necessary** for multistationarity.
- A negative circuit is **necessary** for stable periodic behaviour.

Neither is sufficient. Positive feedback produces bistability only when combined with enough ultrasensitivity to make the nullclines intersect three times; negative feedback oscillates only with sufficient delay (or sufficient effective order) and sufficient loop gain.

**Bistability** appears as a pair of saddle-node bifurcations bounding a region of parameter space with two stable fixed points separated by a saddle. The experimental signature is hysteresis: the switching threshold on the ON trajectory exceeds that on the OFF trajectory, and the gap is the bistable region. A time course showing a sharp transition is *not* evidence of bistability — a steep monostable response does the same thing. Only a hysteresis measurement, or a bimodal population distribution at a fixed intermediate input, distinguishes them. This distinction is the single most common overclaim in the synthetic-circuit literature.

**Oscillation** by delayed negative feedback requires a phase lag exceeding a critical value, achieved by intermediate steps (the repressilator's three-node ring), by explicit transcriptional/translational delay (Hes1, p53–Mdm2), or by slow degradation. Pure delayed negative feedback oscillators have amplitude and frequency that are tightly coupled and sensitive to parameters.

Interlinking a positive feedback loop with the negative one decouples them: the positive loop provides a fast relaxation-oscillator switch while the negative loop sets the period, giving oscillations that remain robust and whose frequency can be tuned over a wide range at nearly constant amplitude (Tsai et al., *Science* 2008). Cell-cycle and circadian oscillators are built this way, and so are the robust synthetic oscillators. Design implication: if the requirement is a tunable clock, build the interlinked architecture, not the ring.

Numerical continuation is the right tool, and running it is cheaper than the parameter sweep people substitute for it. A pseudo-arclength continuation of the steady-state manifold traces the fold points directly:

```python
import jax
import jax.numpy as jnp
import jax.numpy.linalg as jla

jax.config.update("jax_enable_x64", True)

# Mutual-activation switch: x activates itself with Hill n, degraded linearly;
# s is the input.  dx/dt = b + a*x^n/(K^n + x^n) + s - g*x
A, K, N, G, B = 4.0, 1.0, 3.0, 1.0, 0.05

def F(x, s):
    return B + A * x**N / (K**N + x**N) + s - G * x

def continue_branch(x0, s0, ds=0.01, steps=600):
    """Pseudo-arclength continuation of F(x,s)=0 in the (x,s) plane."""
    u = jnp.array([x0, s0])
    f = lambda u: F(u[0], u[1])
    J = jax.jacfwd(f)
    # initial tangent: dx/ds from implicit function theorem
    g = J(u)
    tangent = jnp.array([-g[1], g[0]])
    tangent = tangent / jla.norm(tangent)
    out = [u]
    for _ in range(steps):
        pred = u + ds * tangent
        v = pred
        for _ in range(12):                         # Newton on [F; arclength]
            r = jnp.array([f(v), jnp.dot(v - u, tangent) - ds])
            Jv = J(v)
            M = jnp.array([[Jv[0], Jv[1]], [tangent[0], tangent[1]]])
            v = v - jla.solve(M, r)
        Jv = J(v)
        new_t = jnp.array([-Jv[1], Jv[0]])
        new_t = new_t / jla.norm(new_t)
        tangent = jnp.sign(jnp.dot(new_t, tangent)) * new_t
        u = v
        out.append(u)
    return jnp.stack(out)

branch = continue_branch(0.06, -0.05)
dFdx = jax.vmap(lambda u: jax.grad(lambda x: F(x, u[1]))(u[0]))(branch)
folds = jnp.where(jnp.diff(jnp.sign(dFdx)) != 0)[0]
print("fold points at s =", branch[folds, 1])   # the hysteresis window
```

The sign change of $\partial F/\partial x$ along the branch locates the folds exactly; the distance between them is the predicted hysteresis width, which is the quantity to compare against a measured hysteresis experiment. For systems beyond two dimensions, use AUTO-07p, MatCont, or `BifurcationKit.jl`; hand-rolled continuation stops being worth it once the Jacobian has to be deflated at branch points.

## Estimating parameters from time courses

The standard problem: observables $y(t_k) = h(x(t_k, \theta)) + \varepsilon$ with $\varepsilon$ normal or lognormal, unknown offsets and scalings per experiment, and 10–100 parameters against tens of data points.

**The pipeline in current use** is PEtab for problem specification (Schmiester et al., *PLoS Computational Biology* 2021) — a tabular format pairing an SBML model with measurement, condition, observable and parameter tables — AMICI for simulation and adjoint sensitivities, and pyPESTO for optimization, profile likelihoods and sampling. The benchmark collection of published models with their data (Hass et al., *Bioinformatics* 2019) is the reference set on which methods are compared; use it before claiming a new optimizer helps.

**Multi-start local optimization beats global search** on these problems, consistently. A few hundred to a few thousand starts from a Latin hypercube in log-parameter space, each refined by an interior-point or trust-region method with exact gradients, finds the global optimum more reliably per unit compute than evolutionary or particle-swarm methods. The diagnostic is the waterfall plot: sorted final objective values should show a flat plateau at the optimum reached by many starts. No plateau means the optimizer has not converged, not that the data are uninformative.

**Scale.** Fit in log space; biochemical parameters span orders of magnitude and a linear-space optimizer wastes its budget. Use adjoint sensitivities when parameters outnumber observables, forward sensitivities otherwise — the crossover is around 20 parameters.

**Error model.** Estimating noise parameters jointly with dynamics is standard and necessary; fixing $\sigma$ to a guess biases the fit toward whichever observable the guess favours. Lognormal errors are usually the better default for concentration data.

## Model selection among topologies

Multiple network topologies typically fit a given dataset. The selection problem is to decide whether the data discriminate at all.

For nested models, the likelihood-ratio test with $\Delta(2\,\mathrm{NLL}) \sim \chi^2_{\Delta k}$ applies. For non-nested models, AIC $= 2k + 2\,\mathrm{NLL}$ or BIC $= k \ln n + 2\,\mathrm{NLL}$; BIC's stronger complexity penalty is usually the right default given how few data points these problems have. Bayes factors from thermodynamic integration or nested sampling are the principled version and cost one to two orders of magnitude more compute.

Three practical findings dominate this literature.

- **Discrimination is usually weak.** Topologies differing by one edge commonly produce $\Delta \mathrm{AIC}$ of a few units on a typical dataset — enough to rank, not enough to conclude. Report the ranking with its uncertainty, not the winner.
- **Discriminating experiments can be designed.** The model-based optimal experimental design is to choose the perturbation and sampling times that maximize the predicted divergence between the candidate models' trajectories, or equivalently the expected information gain about the model index. This frequently identifies an experiment that is cheap and was not going to be done — a different input waveform, a knockdown of one node, or sampling at a different density.
- **Fit quality is not evidence of structure.** A model with enough parameters fits anything; a model that fits a time course and then fails to predict a held-out perturbation has been overfitted to the dynamics without capturing the topology. Hold out a perturbation, not a subset of time points from the same trajectory, because adjacent time points are not independent.

The following compares two topologies on the same data with multi-start fits and BIC. It is deliberately explicit about where the degeneracy appears.

```python
import jax, jax.numpy as jnp, diffrax as dfx, optax
from functools import partial

jax.config.update("jax_enable_x64", True)

def make_rhs(topology):
    """topology 'ffl': X -| via Y and -> Z (incoherent FFL).
       topology 'nfb': X -> Z, Z -| Z via Y (negative feedback)."""
    def rhs(t, state, p):
        y, z = state
        x = jnp.where(t > 1.0, 1.0, 0.0)            # step input
        ky, kz, dy, dz, Kd = p
        if topology == "ffl":
            dydt = ky * x - dy * y
            dzdt = kz * x * (Kd / (Kd + y)) - dz * z
        else:
            dydt = ky * z - dy * y
            dzdt = kz * x * (Kd / (Kd + y)) - dz * z
        return jnp.array([dydt, dzdt])
    return rhs

def simulate(p, topology, ts):
    sol = dfx.diffeqsolve(
        dfx.ODETerm(make_rhs(topology)), dfx.Kvaerno5(),
        t0=0.0, t1=float(ts[-1]), dt0=1e-3, y0=jnp.zeros(2), args=p,
        saveat=dfx.SaveAt(ts=ts),
        stepsize_controller=dfx.PIDController(rtol=1e-8, atol=1e-10),
        max_steps=10**6)
    return sol.ys[:, 1]                              # observable: Z

def nll(log_p, topology, ts, obs, sigma):
    pred = simulate(jnp.exp(log_p), topology, ts)
    return 0.5 * jnp.sum(((obs - pred) / sigma) ** 2)

def multistart(topology, ts, obs, sigma, n_starts=200, seed=0):
    key = jax.random.PRNGKey(seed)
    lo, hi = jnp.log(1e-2), jnp.log(1e2)
    starts = jax.random.uniform(key, (n_starts, 5), minval=lo, maxval=hi)
    opt = optax.adam(5e-2)
    def refine(lp):
        state = opt.init(lp)
        def body(carry, _):
            lp, state = carry
            g = jax.grad(nll)(lp, topology, ts, obs, sigma)
            upd, state = opt.update(g, state)
            return (optax.apply_updates(lp, upd), state), None
        (lp, _), _ = jax.lax.scan(body, (lp, state), None, length=2000)
        return lp, nll(lp, topology, ts, obs, sigma)
    return jax.vmap(refine)(starts)

ts = jnp.linspace(0.0, 20.0, 40)
p_true = jnp.array([2.0, 3.0, 0.5, 0.4, 1.0])
obs = simulate(p_true, "ffl", ts) * (1 + 0.05 * jax.random.normal(jax.random.PRNGKey(7), ts.shape))
for topo in ("ffl", "nfb"):
    lps, vals = multistart(topo, ts, obs, 0.05 * obs.mean())
    best = vals.min()
    bic = 5 * jnp.log(ts.size) + 2 * best
    plateau = jnp.mean(vals < best + 1.0)            # fraction of starts at the optimum
    print(f"{topo}: NLL={best:.2f} BIC={bic:.2f} plateau_frac={plateau:.2f}")
```

A plateau fraction near zero means the reported NLL is an artefact of one lucky start; the comparison is then between an optimum and a non-optimum, and the BIC difference means nothing.

## What a fitted signalling model supports

A model fitted to one time course, with a closed profile likelihood on the parameters that matter and a successful held-out perturbation prediction, supports claims about the dynamics in the regime measured. It does not establish the topology, because of the model-selection problem above; it does not extrapolate to perturbations of a different kind (a knockdown model fitted on inhibitor data frequently fails, because the inhibitor also had off-target effects the model absorbed into parameters); and it does not establish the mechanism of ultrasensitivity, because all five ultrasensitivity mechanisms above produce the same sigmoid. Claims at those levels need the experiments that discriminate — substrate dilution for zero-order, hysteresis for bistability, phospho-site mutants for multisite — and no amount of fitting substitutes for them.
