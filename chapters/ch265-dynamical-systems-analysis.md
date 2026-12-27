# Chapter 265 - Dynamical Systems Analysis

- [Fixed points and local stability](#fixed-points-and-local-stability)
- [Codimension-one bifurcations](#codimension-one-bifurcations)
- [Routes to oscillation and excitability](#routes-to-oscillation-and-excitability)
- [Doing the analysis](#doing-the-analysis)
- [Two-parameter structure](#two-parameter-structure)
- [What each analysis establishes](#what-each-analysis-establishes)

A time course shows one trajectory from one initial condition at one parameter value. A bifurcation diagram shows how the set of all long-term behaviours depends on a parameter. The second is a statement about the system; the first is a sample from it. Most claims in the modelling literature that a circuit "is bistable" or "oscillates" are made from time courses and are not supported by them.

## Fixed points and local stability

For $\dot{x} = f(x, p)$, equilibria solve $f(x^\ast, p) = 0$. Linearizing, $\dot{\xi} = J \xi$ with $J_{ij} = \partial f_i/\partial x_j$ at $x^\ast$, and stability follows from the eigenvalues of $J$:

- All $\mathrm{Re}\,\lambda < 0$: asymptotically stable.
- Any $\mathrm{Re}\,\lambda > 0$: unstable.
- Any $\mathrm{Re}\,\lambda = 0$: **non-hyperbolic**; the linearization determines nothing, and this is precisely where bifurcations occur.

In two dimensions the trace–determinant plane classifies everything: $\det J > 0$ and $\mathrm{tr}\,J < 0$ is stable (node if $\mathrm{tr}^2 > 4\det$, spiral otherwise), $\det J < 0$ is a saddle, $\mathrm{tr}\,J > 0$ with $\det J > 0$ is unstable. The two boundaries are the two codimension-one bifurcations: $\det J = 0$ is a fold and $\mathrm{tr}\,J = 0$ with $\det J > 0$ is a Hopf point.

For biochemical systems the Jacobian factorizes usefully as $J = S \, \frac{\partial v}{\partial x}$, so its structure is the stoichiometry times the elasticity matrix of Ch. 248 — stability is a property of the network's topology interacting with the rate laws' local slopes, and the elasticities are what a parameter change moves.

## Codimension-one bifurcations

**Saddle-node (fold).** A stable and an unstable equilibrium collide and annihilate. Normal form $\dot{u} = \mu - u^2$. Conditions: a simple zero eigenvalue, non-degeneracy ($\partial^2$ term non-zero), and transversality ($\partial f/\partial \mu \neq 0$ at the point). This is the switch: two folds bound a bistable region, and the interval between them is the hysteresis window.

**Transcritical.** Two equilibria exchange stability without annihilating. Normal form $\dot{u} = \mu u - u^2$. Ubiquitous in models with a trivial equilibrium that cannot disappear — an extinction state in a population model, a zero-expression state in a model with no basal transcription. A circuit with leaky expression has no trivial equilibrium and therefore a fold rather than a transcritical point, which is why leakiness changes the bifurcation structure qualitatively and not just quantitatively.

**Pitchfork.** Requires a symmetry; appears in the symmetric toggle switch and breaks to a fold plus a disconnected branch as soon as the symmetry is perturbed, which in a real circuit it always is. Treat a pitchfork found in a model as a warning that an unrealistic symmetry has been imposed.

**Hopf.** A complex-conjugate pair crosses the imaginary axis and a periodic orbit is born. The **first Lyapunov coefficient** $\ell_1$ decides which kind:

- $\ell_1 < 0$, **supercritical**: a stable limit cycle emerges for $\mu > \mu_c$, with amplitude growing as $\sqrt{\mu - \mu_c}$ and frequency approximately $\mathrm{Im}\,\lambda$ at onset. Oscillation appears smoothly.
- $\ell_1 > 0$, **subcritical**: an unstable cycle exists for $\mu < \mu_c$ and the equilibrium loses stability abruptly, with trajectories jumping to a distant attractor. Hysteresis in the onset of oscillation.

The distinction is experimentally testable — a supercritical Hopf gives small-amplitude oscillation near threshold, a subcritical one gives full-amplitude oscillation immediately — and it is invisible in a simulation at a single parameter value.

## Routes to oscillation and excitability

Two mechanisms produce oscillation, with different signatures.

**Hopf.** Frequency is finite at onset (set by the imaginary part of the crossing eigenvalues), amplitude grows from zero (supercritical). Period is relatively insensitive to the parameter near onset.

**SNIC** (saddle-node on an invariant circle). A fold occurs *on* a closed invariant curve; after the fold the circle becomes a limit cycle. Amplitude is finite at onset and the period diverges as $(\mu - \mu_c)^{-1/2}$, so frequency can be tuned continuously from zero. The trajectory slows dramatically near the ghost of the vanished saddle-node.

In neuroscience these are Type II and Type I excitability; the same distinction governs any biological oscillator whose frequency must be tunable. A design requiring frequency tuning over a wide range with constant amplitude points to a SNIC or to a relaxation oscillator, not to a Hopf.

**Excitability** is a stable equilibrium plus a threshold: small perturbations decay, perturbations beyond the threshold produce a large stereotyped excursion before returning. It arises near a SNIC (the saddle's stable manifold *is* the threshold) or in a slow–fast system where the fast variable's nullcline is N-shaped. Biologically this is the all-or-none response: competence induction, calcium spikes, action potentials.

**Slow–fast structure.** With $\varepsilon \dot{x} = f(x,y)$, $\dot{y} = g(x,y)$ and $\varepsilon \ll 1$, the trajectory tracks the critical manifold $f = 0$ and jumps at its folds. Relaxation oscillations follow immediately from an N-shaped critical manifold with the slow nullcline crossing its middle branch. The interesting degenerate case is the **canard**, where the trajectory follows the repelling middle branch for an $O(1)$ time; canard explosions make the oscillation amplitude grow from small to large over an exponentially narrow parameter interval, which in a model reads as an implausibly sharp threshold and in an experiment is not reproducible.

## Doing the analysis

```python
import numpy as np
from scipy.optimize import brentq, fsolve

# Relaxation oscillator: fast self-activating x with ultrasensitive feedback,
# slow inhibitor y.  eps sets the timescale separation.
EPS, A, K, N, B, G = 0.05, 1.0, 0.5, 4.0, 0.3, 0.6

def f_fast(x, y, s):
    return (s + A * x**N / (K**N + x**N) - B * x - y) / EPS

def f_slow(x, y):
    return G * (x - y)

def rhs(z, s):
    x, y = z
    return np.array([f_fast(x, y, s), f_slow(x, y)])

def jacobian(z, s, h=1e-7):
    z = np.asarray(z, float)
    J = np.empty((2, 2))
    for j in range(2):
        e = np.zeros(2); e[j] = h
        J[:, j] = (rhs(z + e, s) - rhs(z - e, s)) / (2 * h)
    return J

def classify(z, s):
    J = jacobian(z, s)
    tr, det = np.trace(J), np.linalg.det(J)
    lam = np.linalg.eigvals(J)
    if det < 0:
        kind = "saddle"
    elif tr < 0:
        kind = "stable " + ("spiral" if np.iscomplexobj(lam) and lam.imag.any() else "node")
    else:
        kind = "unstable " + ("spiral" if np.iscomplexobj(lam) and lam.imag.any() else "node")
    return kind, tr, det, lam

def equilibria(s, grid=None):
    """All equilibria: on the slow nullcline y = x, solve the fast balance."""
    grid = np.linspace(0.0, 3.0, 400) if grid is None else grid
    g = lambda x: s + A * x**N / (K**N + x**N) - B * x - x      # y = x substituted
    vals = np.array([g(x) for x in grid])
    roots = []
    for i in range(len(grid) - 1):
        if vals[i] == 0.0 or vals[i] * vals[i + 1] < 0:
            r = brentq(g, grid[i], grid[i + 1])
            if not any(abs(r - q) < 1e-6 for q in roots):
                roots.append(r)
    return [(r, r) for r in roots]

def sweep(s_values):
    """One-parameter sweep: equilibrium count, stability, and the Hopf/fold
    boundaries read off from the trace and determinant."""
    out = []
    for s in s_values:
        for z in equilibria(s):
            kind, tr, det, lam = classify(z, s)
            out.append((s, z[0], kind, tr, det))
    return out

rows = sweep(np.linspace(0.0, 0.6, 61))
# Fold points: where the equilibrium count changes.
counts = {}
for s, x, kind, tr, det in rows:
    counts[s] = counts.get(s, 0) + 1
folds = [s for s, c in sorted(counts.items()) if c == 3]
print("three equilibria (bistable window) for s in",
      (min(folds), max(folds)) if folds else "none")
# Hopf points: trace changes sign while determinant stays positive.
branch = [(s, tr, det) for s, x, kind, tr, det in rows if det > 0]
for (s1, t1, _), (s2, t2, _) in zip(branch, branch[1:]):
    if t1 * t2 < 0:
        print(f"Hopf between s={s1:.3f} and s={s2:.3f}")
```

Detecting folds by counting equilibria and Hopf points by trace sign change is adequate for a two-dimensional system scanned on a grid. Beyond that, use proper continuation software: AUTO-07p and MatCont compute equilibrium branches, continue fold and Hopf curves in two parameters, detect codimension-two points, compute Lyapunov coefficients, and continue periodic orbits by orthogonal collocation with Floquet multipliers for their stability. `BifurcationKit.jl` and PyDSTool provide the same capabilities with modern interfaces. Rolling your own stops being sensible as soon as periodic orbits or branch points are involved, because continuing a limit cycle requires a phase condition and a boundary-value solve, not a root find.

## Two-parameter structure

Codimension-two points organize the parameter plane and are what to look for when a model's behaviour seems erratic under parameter changes.

**Cusp.** Two fold curves meet tangentially. Inside the cusp there are three equilibria (bistability); outside, one. The cusp point is where the hysteresis window closes, and locating it answers "how much must I change this parameter to lose bistability" in one computation rather than a grid search.

**Bogdanov–Takens.** A fold and a Hopf curve meet at a double-zero eigenvalue, with a homoclinic curve emanating. Near a BT point the system exhibits bistability, oscillation and excitability in adjacent parameter regions — which is why circuits with both positive and negative feedback (Ch. 252) show all three behaviours under modest parameter variation, and why that variety is a structural consequence rather than a tuning accident.

**Bautin (generalized Hopf).** The first Lyapunov coefficient changes sign along a Hopf curve, so the Hopf switches between supercritical and subcritical, with a fold-of-cycles curve emanating. This is where an oscillator's onset changes from smooth to abrupt.

A two-parameter diagram showing the fold curves, the Hopf curve and the codimension-two points is the complete qualitative description of a planar model, and it is a few hours of continuation work. It replaces the thousands of simulations that a parameter sweep would require to find the same boundaries approximately.

## What each analysis establishes

| Claim | Minimum evidence |
|---|---|
| The system has two stable states | Two stable equilibria at the same parameter values, with a separating unstable one |
| The system is bistable in a parameter range | Two fold points bounding the range, i.e. a computed hysteresis window |
| The system oscillates | A stable limit cycle: a Hopf point with $\ell_1 < 0$, or a continued periodic branch with all Floquet multipliers inside the unit circle except the trivial one |
| Oscillation onset is abrupt | Subcritical Hopf ($\ell_1 > 0$) or a fold of cycles |
| The system is excitable | A stable equilibrium with a threshold: the stable manifold of a nearby saddle, or a fold on the critical manifold |
| Frequency is tunable at constant amplitude | SNIC or relaxation structure, shown by the period diverging at the bifurcation |

A damped oscillation in a time course is a stable spiral, not an oscillator. A sharp transition in a dose response is a steep monostable response unless hysteresis has been computed or measured. Sustained oscillation in a simulation can be a slowly decaying spiral integrated for too short a time, or a numerical artefact of a non-stiff solver on a stiff system — check by integrating ten times longer with a tighter tolerance before reporting it.

The bifurcation structure is also the robustness statement. The distance in parameter space from the operating point to the nearest bifurcation is how much the system can be perturbed before its qualitative behaviour changes, and for an engineered circuit that distance is the design margin (Ch. 266). It cannot be read off a time course at all.
