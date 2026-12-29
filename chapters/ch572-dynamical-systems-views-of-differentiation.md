# Chapter 572 - Dynamical Systems Views of Differentiation

- [States, basins and signals](#states-basins-and-signals)
- [The ways a decision can happen](#the-ways-a-decision-can-happen)
- [What a potential leaves out](#what-a-potential-leaves-out)
- [Occupancy is not a landscape](#occupancy-is-not-a-landscape)
- [Fitting a landscape](#fitting-a-landscape)
- [When the landscape itself moves](#when-the-landscape-itself-moves)
- [Signatures of an approaching bifurcation](#signatures-of-an-approaching-bifurcation)
- [Evidence that a fit has dynamical content](#evidence-that-a-fit-has-dynamical-content)

Waddington drew development as a ball rolling through branching valleys. Read as mathematics, the picture makes three commitments: cell types are attractors, signals change the shape of the surface, and a fate decision is a bifurcation or a passage near a saddle. Each can be false, and each can be tested. The general theory of fixed points and bifurcations is in Ch. 265, and the use of landscapes in reprogramming is in Ch. 442. What follows concerns fitting such models to developing cells and deciding what a successful fit entitles its author to say.

## States, basins and signals

Let $x$ be the state of a cell and $s(t)$ the signals it receives, with

$$dx = f(x, s(t))\,dt + \sigma(x)\,dW .$$

An attractor of $f(\cdot,s)$ at fixed $s$ is a cell state that persists under that signal. Its basin is the set of states that relax to it. Three classical embryological terms then have definitions that can be measured:

- **Competence**: the present state lies where some available signal would carry it into the target basin.
- **Specification**: the state lies in the target basin under neutral signals, so the fate is reached on withdrawal but could still be redirected.
- **Determination**: the state lies in the target basin for every signal of interest.

These definitions tie a landscape to operations: apply a signal, withdraw it at time $t$, and score the outcome. They also show why terminal gene expression cannot calibrate a model. The final states fix where the attractors are and say almost nothing about where the boundaries between basins lie, which is what a decision depends on.

## The ways a decision can happen

| Event | What happens | Normal form or diagnostic | Developmental reading |
|---|---|---|---|
| Fold (saddle-node) | an attractor meets a saddle and both vanish | $\dot x = \mu - x^2$ | loss of the progenitor state; irreversible exit |
| Pitchfork | one attractor splits into two around a saddle | $\dot x = \mu x - x^3$ | symmetric bifurcation of fate; needs an exact symmetry |
| Heteroclinic flip | no rest point is lost; the escape route from a saddle switches target | global, invisible to linearisation | same progenitor exit, different destination |
| Noise-driven escape | parameters fixed, cells cross a saddle | rate depends on barrier and noise | asynchronous commitment, constant signal |
| Hopf | a rest point gives way to a cycle | complex eigenvalues cross zero | segmentation clock, not a landscape |

The pitchfork is the usual drawing of a binary choice and the least likely of these to occur. It requires the two fates to be exactly equivalent under the signal; any asymmetry breaks it into a smooth branch plus a separate fold. Rand et al. (PNAS, 2021, arXiv:2105.13722) classified the generic alternatives for systems without sustained oscillation. For three attractors and two control parameters, the possible decisions form a short list built from folds and flips. Two members recur in practice. In a **binary choice**, a central progenitor state is separated from two outer fates by two saddles, and which fold is crossed decides the outcome. In a **binary flip**, one saddle guards the exit from the progenitor and a second lies between the two fates, so leaving and choosing are separate events.

The two structures make different predictions when a fate is destabilised. In a binary choice the cells return to the progenitor. In a binary flip they can pass directly to the other fate. Withdrawal experiments therefore distinguish them, whereas a branching trajectory drawn from a snapshot is compatible with either.

The same paper makes a point about networks that is easily missed: arrows between genes have little relation to the geometry of the flow. One wiring diagram can produce several geometries at different parameters, and one geometry can arise from many diagrams. Network models (Ch. 571) and geometric models are therefore complementary, and evidence for one is not evidence for the other.

## What a potential leaves out

For any system whose only attractors are rest points there is a function that decreases along every trajectory. Its existence is what makes the landscape more than a metaphor. The function does not determine the motion. The general form is

$$\dot x = -M(x)\,\nabla U(x),$$

with $M$ symmetric positive definite (an inverse metric). Height differences come from $U$; the direction in which a cell leaves a saddle, and hence its fate, depends on $M$ as well. The code below fixes the binary flip potential, locates its rest points, and asks which signal value switches the escape route as $M$ varies.

```python
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve

def grad_u(z, p):
    """U = x^4 + y^4 + x^3 - 2xy^2 - x^2 + p1 x + p2 y, the binary flip potential."""
    x, y = z
    return np.array([4*x**3 + 3*x**2 - 2*y**2 - 2*x + p[0], 4*y**3 - 4*x*y + p[1]])

def hess_u(z):
    x, y = z
    return np.array([[12*x**2 + 6*x - 2, -4*y], [-4*y, 12*y**2 - 4*x]])

def rest_points(p):
    found = {}
    for guess in np.stack(np.meshgrid(*[np.linspace(-1.6, 1.6, 17)] * 2), -1).reshape(-1, 2):
        z, _, ok, _ = fsolve(grad_u, guess, args=(p,), fprime=lambda z, p: hess_u(z), full_output=True)
        if ok == 1:
            found[tuple(np.round(z, 3) + 0.0)] = int(np.sum(np.linalg.eigvalsh(hess_u(z)) < 0))
    return found                                    # rest point -> number of unstable directions

def escape_route(p, mobility):
    """Fate of a cell pushed over the saddle next to the progenitor (leftmost) attractor."""
    points = rest_points(p)
    saddle = np.array(min((z for z, k in points.items() if k == 1), key=lambda z: z[0]))
    w, v = np.linalg.eig(-mobility @ hess_u(saddle))
    out = np.real(v[:, np.argmax(w.real)])
    out *= np.sign(out[0])                          # leave to the right, away from the progenitor
    end = solve_ivp(lambda t, z: -mobility @ grad_u(z, p), (0, 200), saddle + 1e-4 * out, rtol=1e-8).y[:, -1]
    return "upper" if end[1] > 0 else "lower"

def flip_signal(coupling, lo=-0.3, hi=0.3):
    """Value of p2 at which the escape route switches from the upper to the lower fate."""
    mobility = np.array([[1.0, coupling], [coupling, 1.0]])
    assert (escape_route((0.0, lo), mobility), escape_route((0.0, hi), mobility)) == ("upper", "lower")
    for _ in range(12):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if escape_route((0.0, mid), mobility) == "upper" else (lo, mid)
    return (lo + hi) / 2

print("rest points and unstable directions at p = 0:")
for z, k in rest_points((0.0, 0.0)).items():
    print("  ", tuple(float(c) for c in z), k)
for coupling in (-0.6, -0.3, 0.0, 0.3, 0.6):
    print(f"mobility coupling {coupling:+.1f}: flip at p2 = {flip_signal(coupling):+.3f}")
```

At zero signal the potential has a progenitor at $x=-1.18$, two fates at $(0.69,\pm0.83)$ and two saddles on the axis between them. The flip sits at $p_2=0$ for the isotropic case and moves to $\pm0.024$ for coupling $\pm0.6$, although every row shares one potential, the same rest points and the same barrier heights. A cell near the threshold is assigned to opposite fates by two models that no measurement of depth or occupancy can tell apart. Cells far from the threshold are insensitive to $M$, which is why a landscape can predict most conditions well and fail in the one that was designed to sit at the boundary.

Rotation is the second omission. A field with circulation, such as a cell-cycle or a segmentation clock, has no potential, and the standard remedy is to split the drift into a gradient part and a rotational remainder and to report the size of the remainder (Ch. 442). LADD (Liu et al., bioRxiv 10.64898/2026.11.05.764549) shows why the size alone is not interpretable. On *C. elegans* lineage data the ratio of observed to minimal action was 3.79, but ensembles simulated from the fitted model itself gave 2.07, leaving about a twofold genuine excess. In zebrafish the observed 8.7 fell below its own floor of 10.0, so the apparent excess was an artefact. The ratio also rose with the number of latent dimensions retained. A rotational or non-equilibrium fraction needs a null computed by the same pipeline from simulated data.

## Occupancy is not a landscape

The commonest construction is the quasi-potential $U_q(x) = -\ln p(x)$: count cells, take the logarithm, and call the dense regions valleys. For additive noise at stationarity this recovers $U$ up to scale. Coomer, Ham and Stumpf (Cell Systems, 2022, bioRxiv 10.1101/2020.12.21.423724) showed what happens when noise depends on state, as it does whenever expression is bursty or varies with cell size. Take $f(x)=x-x^3$, which has stable states at $\pm1$, with noise amplitude $\sigma(1+x^2)$. Under the Itô convention the apparent wells sit at

$$x_{\pm} = \pm\sqrt{\frac{1-2\sigma^2}{1+2\sigma^2}},$$

and for $\sigma > 1/\sqrt2$ they merge at zero, exactly where the deterministic system is unstable.

```python
import numpy as np

def fokker_planck_density(sigma, x):
    """Stationary density of dx = (x - x^3) dt + sigma (1 + x^2) dW, Ito."""
    drift, g2 = x - x**3, (sigma * (1 + x**2)) ** 2
    integrand = 2 * drift / g2
    expo = np.concatenate([[0], np.cumsum((integrand[1:] + integrand[:-1]) / 2 * np.diff(x))])
    p = np.exp(expo - expo.max()) / g2
    return p / np.sum(p * np.gradient(x))

def simulate(sigma, n_cells=20_000, t_end=40.0, dt=1e-3, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n_cells)
    for _ in range(int(t_end / dt)):
        x += (x - x**3) * dt + sigma * (1 + x**2) * np.sqrt(dt) * rng.standard_normal(n_cells)
    return x

def wells(p, x):
    i = np.flatnonzero((p[1:-1] > p[:-2]) & (p[1:-1] > p[2:])) + 1
    return np.round(x[i], 2)

x = np.linspace(-4, 4, 4001)
print("true stable states: -1, 1")
for sigma in (0.2, 0.5, 0.65, 0.8):
    p = fokker_planck_density(sigma, x)
    predicted = np.sqrt(max(0.0, (1 - 2 * sigma**2) / (1 + 2 * sigma**2)))
    cells = simulate(sigma, n_cells=4000, t_end=10.0, dt=2e-3)
    near_zero = np.mean(np.abs(cells) < 0.25)
    exact = np.sum((p * np.gradient(x))[np.abs(x) < 0.25])
    print(f"sigma {sigma}: apparent wells {wells(p, x)}, formula {predicted:.2f}, "
          f"cells within 0.25 of the barrier: simulated {near_zero:.2f}, exact {exact:.2f}")
```

The wells move from $\pm0.92$ at $\sigma=0.2$ to $\pm0.29$ at $\sigma=0.65$, and at $\sigma=0.8$ a single well appears at the unstable point, where a quarter of the cells are found. The drift is the same throughout. An intermediate population in an atlas may therefore be a barrier top with quiet noise and not a stable progenitor. Development adds a further difficulty: the population is not stationary, so a dense region can also be a slow passage, a synchronised cohort or the place where cells divide.

Density at successive times carries more information. For linear dynamics with additive noise, Guan et al. (JMLR, 2026, arXiv:2410.22729) proved that drift and diffusion are jointly identifiable from time-varying marginal distributions unless the initial distribution has a particular rotational symmetry, whereas equilibrium marginals determine only their ratio. The accompanying algorithm was tested on simulations of three to ten dimensions. The result is encouraging for perturb-and-follow designs, and it has not been extended to the nonlinear, state-dependent-noise case that development presents.

## Fitting a landscape

**Fixed geometry, fitted parameters.** Sáez et al. (Cell Systems, 2022, PMC8785827) modelled mouse embryonic stem cells choosing between anterior neural and mesodermal routes. They assumed a binary choice followed by a binary flip, mapped WNT and FGF signals to tilts of the surface, and fitted 20 parameters by approximate Bayesian computation to 343 cell-type proportions (seven signalling regimens, seven time points, seven populations). A held-out set of four conditions gave 196 more. Later predictions about persistence of the anterior neural state and destabilisation of caudal epiblast by FGF inhibition were confirmed. Two details matter as much as that success. Fitting required a memory term, in which exposure to the WNT activator beyond about 18 h keeps acting after its removal, and the first model still mispredicted pulsed signalling and had to be refitted. The data were also proportions, so the model describes how populations partition and does not test single-cell paths.

**Local patches.** Fontaine et al. (bioRxiv 10.1101/2025.05.28.656648) assembled a landscape for ventral neural tube fates from six local regions and fitted each dose of a hedgehog agonist by a particle filter. The fit exposed two routes to one progenitor type, and a model fitted to days 4 and 6 predicted day 5. The human organoid data were fitted with the same topology after a delay. That shows the topology is adequate for both species, not that one species predicts the other.

**Operator on data points.** Cislo et al. (bioRxiv 10.1101/2025.08.11.669575) solved the Fokker-Planck equation directly on the measured cells, in the native marker space. Interpolating between landscapes fitted at 10 and 500 nM predicted 100 nM with about 1% more error than a direct fit at that dose. Only the product of the metric and the diffusion coefficient was reproducible between fits; each varied individually.

**Learned potential.** Parameterized landscape neural networks (Howe and Mani, bioRxiv 10.1101/2024.09.21.614191) represent the static potential as a network tilted linearly by signals and train through a stochastic solver with a maximum mean discrepancy loss. On synthetic data they recovered the fold curve that the training signals crossed and placed spurious minima where no cells had been. Widening the sampling interval degraded held-out error, because cells in transit were missed. On the stem-cell data above, the control without WNT activation remained underfit.

**Transport between stages.** Optimal transport couples consecutive time points by the cheapest rearrangement of mass, corrected for growth. The coupling is a statement about ancestry under a minimal-displacement assumption, and a velocity field can be interpolated through it. No signal enters the calculation and nothing in it says what a cell would do under a different signal, so a transport map is an interpolation device and becomes a dynamical model only when a drift is fitted and tested off the observed conditions. The entropic form is equivalent to assuming Brownian motion with a chosen diffusion coefficient as the reference process. Trajectory methods more broadly are covered in Ch. 65, and their use as evidence of fate in Ch. 569.

## When the landscape itself moves

Every method above assumes that, given the signals, the surface is fixed. Development violates this in at least three ways. Signals from neighbours change with the state of the population. Chromatin and competence change with age, so the same signal acts on a different surface a day later. Growth and dilution change the effective decay of every component.

The static assumption has been seen to fail. When Cislo et al. applied their method to single-cell RNA data from a multi-day time course, the best static landscape misfitted days 6 and 8 systematically, and the authors conclude that the landscape must depend on time. The memory term of Sáez et al. has the same origin. The gap gene network (Ch. 571) gives the clearest warning, since holding the maternal input constant changed the inferred mechanism from an attracting manifold to a damped oscillator.

With explicit time dependence, attractors lose their privileged role. Verd, Crombach and Jaeger (BMC Systems Biology, 2014, PMC4109741) classified what trajectories can do when the phase portrait changes beneath them: **transitions** from one attractor to another, **pursuits** of an attractor that moves faster than the cell can follow, and **captures**, in which a boundary sweeps across a cell that has hardly moved, or a new attractor arises around it. In a capture the cell's fate changes with no change in its measured state. A snapshot before and after shows nothing, and only a withdrawal or transplantation experiment reveals it.

The practical test is to fit one landscape to early and late intervals separately and compare predictions on a shared condition. If the two disagree by more than the fitting error, the surface has moved and a single picture of it is a time average. The converse attribution also needs care: a drifting surface, a hidden variable and an omitted signal produce the same misfit.

## Signatures of an approaching bifurcation

Near a fold, relaxation slows, variance grows and correlations among genes rise. Mojtahedi et al. (PLoS Biology, 2016, PMC5189937) followed a blood progenitor line towards erythroid or myeloid commitment and measured an index that combines falling cell-to-cell correlation with rising gene-to-gene correlation. It peaked around day 3, roughly as the lineages began to separate, and some cells turned towards the fate opposite to the one instructed. The observation is consistent with destabilisation of the progenitor attractor. It is not specific to it: a mixture of two cell types also raises gene-to-gene correlation and lowers cell-to-cell correlation, so the index must be computed within a population shown to be unmixed. The stronger test of a fold is hysteresis, in which the signal is reduced after commitment and the state fails to return along the same path.

## Evidence that a fit has dynamical content

Agreement with data can be nearly uninformative if a model without dynamics agrees as well. Huang (arXiv:2611.36326) scored 18 methods on three lineage-traced datasets, 48 method-dataset pairs in all, against a random walk on the cell-similarity graph that knows nothing about direction or time. No method beat the walk. It was significantly better than 36 of the pairs and statistically tied with the other 12. In simulation, a method given the true dynamics would have gained 0.05 to 0.10 in area under the curve, so the benchmark could have detected success. On held-out time points four models did beat a no-change control, but only to the level of optimal transport interpolation. Similarity between a progenitor and its descendants explains most of what clonal agreement measures.

A fitted landscape has dynamical content to the extent that it passes tests that a static description cannot.

| Claim | Test | What passes without dynamics |
|---|---|---|
| These are attractors | perturb and observe return | dense clusters |
| This is the basin boundary | timed withdrawal of signal | branch point of a trajectory |
| The decision is a flip, not a choice | destabilise one fate, observe destination | either topology fits proportions |
| The model predicts dose | interpolate to an unseen dose | smooth regression on dose |
| The model predicts duration or order | unseen pulse or reversed sequence | little |
| The landscape is stationary | cross-interval refit | any time-averaged fit |

Unseen timing and order of signals are the most demanding rows, because regression has no natural way to produce path dependence. A model that has been tested only on held-out cells from conditions it was trained on should be described as a parameterisation of those conditions. A model that predicts the outcome of a new pulse sequence can be described as a landscape, for the signals and stages over which that was shown.
