# Chapter 180 - Multi-Objective Molecular Optimization

A drug candidate must be potent, selective, soluble, permeable, metabolically stable, non-cardiotoxic and makeable. These objectives conflict: lipophilicity buys potency and costs solubility and promiscuity; size buys contacts and costs permeability; a basic amine buys solubility and costs hERG margin. Single-objective optimization against potency produces compounds that fail for the other reasons, which is the mechanism behind most of the attrition that computational design is supposed to reduce.

## 1. Scalarization and its failure

The default is a weighted sum or product of desirability functions:

$$r(x) = \sum_k w_k\, d_k(y_k(x)) \quad \text{or} \quad r(x) = \prod_k d_k(y_k(x))^{w_k},$$

with $d_k$ mapping each property to $[0,1]$ — a sigmoid or trapezoid encoding the acceptable range. This is the multi-parameter optimization (MPO) score used throughout pharma, and the GuacaMol MPO benchmarks are instances of it.

Its properties, which matter:

- **A weighted sum permits compensation.** A compound can score well by being extremely potent and insoluble. Since solubility below a threshold makes a compound untestable, this is not a trade a project would accept.
- **A geometric mean (or any product) does not compensate**, because a zero in any factor zeroes the score. This is usually the right choice and is why the product form dominates in practice.
- **Weights are a decision disguised as a hyperparameter.** $w$ encodes the project's trade-off preferences, and projects rarely know them. Different weights give different optima and the ranking of candidates changes.
- **Scalarization returns one point.** The project wants to see the trade-off, choose a position on it, and change its mind later.

```python
import numpy as np

def desirability_trapezoid(y, lo_fail, lo_ok, hi_ok, hi_fail):
    """Piecewise-linear desirability: 0 outside [lo_fail, hi_fail], 1 in [lo_ok, hi_ok]."""
    y = np.asarray(y, dtype=float)
    d = np.zeros_like(y)
    rise = (y > lo_fail) & (y < lo_ok)
    d[rise] = (y[rise] - lo_fail) / (lo_ok - lo_fail)
    d[(y >= lo_ok) & (y <= hi_ok)] = 1.0
    fall = (y > hi_ok) & (y < hi_fail)
    d[fall] = (hi_fail - y[fall]) / (hi_fail - hi_ok)
    return d

def mpo_score(props, spec, mode="geometric"):
    """spec: {name: (lo_fail, lo_ok, hi_ok, hi_fail, weight)}"""
    ds, ws = [], []
    for name, (lf, lo, ho, hf, w) in spec.items():
        ds.append(desirability_trapezoid(props[name], lf, lo, ho, hf))
        ws.append(w)
    D, W = np.stack(ds), np.asarray(ws)
    if mode == "geometric":          # no compensation: a failed criterion fails the compound
        return np.exp((W[:, None] * np.log(np.maximum(D, 1e-9))).sum(0) / W.sum())
    return (W[:, None] * D).sum(0) / W.sum()

# A realistic oral small-molecule spec.
SPEC = {
    "pIC50":      (5.0, 7.0, 12.0, 13.0, 3.0),
    "logP":       (0.0, 1.5,  3.5,  5.0, 1.0),
    "logS":       (-6.5, -4.5, 0.0, 1.0, 1.0),
    "hERG_pIC50": (0.0, 0.0,  4.5,  5.5, 2.0),   # low is good: inverted range
    "clint":      (0.0, 0.0,  20.0, 50.0, 1.0),
    "tpsa":       (20.0, 40.0, 120.0, 140.0, 0.5),
}
```

## 2. Pareto methods

A solution $x$ **dominates** $x'$ if it is at least as good on every objective and strictly better on one. The **Pareto front** is the set of non-dominated solutions. Returning the front rather than a scalar optimum gives the project the trade-off curve.

```python
import numpy as np

def pareto_front(Y, maximize=None):
    """Y: [n, k] objective matrix. Returns a boolean mask of non-dominated rows."""
    Y = np.asarray(Y, dtype=float)
    if maximize is not None:
        Y = Y * np.where(np.asarray(maximize), 1.0, -1.0)
    n = len(Y)
    nd = np.ones(n, dtype=bool)
    for i in range(n):
        if not nd[i]:
            continue
        dominated_by_i = np.all(Y <= Y[i], axis=1) & np.any(Y < Y[i], axis=1)
        nd[dominated_by_i] = False
    return nd

def hypervolume_2d(Y, ref):
    """Exact 2D hypervolume (maximization) relative to a reference point."""
    P = Y[pareto_front(Y, maximize=[True, True])]
    P = P[np.argsort(-P[:, 0])]
    hv, prev_y = 0.0, ref[1]
    for x, y in P:
        if y > prev_y:
            hv += (x - ref[0]) * (y - prev_y)
            prev_y = y
    return float(hv)
```

**Hypervolume** — the volume dominated by the front relative to a reference point — is the standard scalar summary of front quality and the right metric for comparing multi-objective methods. It is exponential in objective count to compute exactly; for $k > 4$ use Monte Carlo estimation.

**Multi-objective Bayesian optimization** (qEHVI, qNEHVI, ParEGO) selects the batch maximizing expected hypervolume improvement, and is the correct method when the oracle is expensive and the objective count is small — which describes a lead-optimization campaign exactly.

**Multi-objective GFlowNets** sample proportionally to a scalarized reward with the scalarization weights themselves sampled, so the model learns a *conditional* policy over preference vectors and can produce the whole front from one trained model.

## 3. Steering generative models

### Guidance in diffusion and flow models

**Classifier guidance**: add the gradient of a property predictor to the denoising direction,

$$\tilde\epsilon_\theta(z_t, t) = \epsilon_\theta(z_t, t) - s\,\sigma_t \nabla_{z_t} \log p_\phi(y \mid z_t).$$

Requires a predictor trained on *noised* inputs, which few are, and in 3D the gradient distorts geometry — the dominant practical problem, since a gradient that improves a predicted score by moving atoms will happily move them into a strained conformation.

**Classifier-free guidance**: train conditionally and unconditionally, extrapolate between them. Needs property labels at training time and gives no handle on objectives discovered later.

**Importance-sampling guidance** avoids the gradient entirely: propagate $M$ particles, score them at intermediate steps with any black-box reward, resample by importance weights, continue. No differentiability requirement, no geometric distortion from gradient steps, and multiple objectives combine naturally in the weight. FLOWR.root uses exactly this (Ch. 175 §3), shifting mean predicted pIC₅₀ from 5.60 to 6.02 while keeping diversity stable and improving Lipinski compliance from 4.30 to 4.68 — a modest, honest effect size for an inference-time intervention.

```python
import jax, jax.numpy as jnp

def importance_guided_sample(key, model, params, pocket, reward_fn,
                             n_particles=16, n_steps=100, guide_from=0.3,
                             temperature=1.0):
    """Sequential Monte Carlo over the generative trajectory.
    reward_fn: any black-box scorer on a partially generated state."""
    key, sub = jax.random.split(key)
    states = model.init_particles(sub, n_particles, pocket)
    for i in range(n_steps):
        t = i / n_steps
        key, k_step, k_resample = jax.random.split(key, 3)
        states = model.step(params, states, t, pocket, k_step)
        if t >= guide_from and i % 5 == 0:
            logw = reward_fn(states) / temperature
            logw = logw - jax.scipy.special.logsumexp(logw)
            idx = jax.random.categorical(k_resample, logw, shape=(n_particles,))
            states = jax.tree.map(lambda a: a[idx], states)
    return states
```

### Exact energy-optimization alignment

Guidance is approximate: adding a gradient to a learned score does not sample the correct tilted distribution $p(x)\exp(r(x)/\beta)$. A line of work derives alignment procedures for target-aware diffusion that achieve the tilted distribution exactly, by formulating the problem as energy optimization over the diffusion's path measure rather than as a perturbation of the score. The practical payoff is that the aligned model samples correctly rather than approximately, so the quality–diversity trade-off is controlled by the temperature rather than by an uninterpretable guidance scale.

### RL and preference optimization

Policy-gradient methods (Ch. 174 §1) extend to multiple objectives by scalarizing the reward, with the usual caveats, or by training a preference-conditioned policy.

**Direct preference optimization** on molecules: build pairs $(x^+, x^-)$ where $x^+$ dominates $x^-$, and train the generator to prefer the former. Attractive because Pareto dominance supplies the preference labels for free, with no weights. Applied to pocket-aware diffusion (denoising policy optimization, arXiv:2605.17693) and to denoising generative models for SBDD via RL alignment (arXiv:2612.15018), whose motivation is that gradient guidance and plain DPO both distort the geometry — so the alignment must be formulated over the denoising trajectory rather than over the endpoint.

**Curriculum-scheduled multi-objective RL with physical-plausibility terms** (arXiv:2612.30414) makes the geometry an objective alongside the properties, scheduling the objectives so that the model learns chemistry before being pushed on affinity.

## 4. The objectives, and which are trustworthy

A multi-objective optimizer is only as good as its oracles, and they are not equally reliable:

| Objective | Oracle | Reliability | Hackability |
|---|---|---|---|
| Potency | docking score | enrichment only | **very high** (size bias, Ch. 173) |
| Potency | target QSAR on project data | good in domain | high off-domain |
| Potency | co-folding affinity head | classifier-grade zero-shot | high |
| Selectivity | multi-target panel model | moderate, cold-target weak | moderate |
| logP, TPSA, MW | computed descriptors | exact (they are definitions) | n/a |
| Solubility, permeability | ADMET QSAR | moderate (Ch. 161) | moderate |
| hERG | QSAR | moderate | moderate |
| Synthesizability | SA score | poor | **very high** |
| Synthesizability | retrosynthesis route search | good | low |
| Physical validity | strain energy, clashes | good | low |

The pattern: the objectives that are cheap to evaluate are the ones that are easy to hack, and the hard-to-hack objectives (route search, strain energy, physics) are expensive. A sound design puts at least one hard-to-hack objective in the loop, because it anchors the optimization — a molecule cannot satisfy a strain-energy constraint by exploiting a model error.

Computed descriptors are exact but are not the property: cLogP is a prediction of logP (Ch. 155 §4), while molecular weight and TPSA are definitions. Optimizing TPSA to a target value is optimizing a definition and is therefore unhackable and often uninformative.

## 5. Protocol

1. **Write the specification before optimizing.** For each property: the measurement, the acceptable range, whether it is a constraint or an objective, and the consequence of failing it. Most of what is treated as an objective is a constraint with a threshold, and constraints belong in a feasibility filter rather than in a weighted sum.
2. **Use a product-form MPO, not a sum**, so a failed criterion cannot be compensated.
3. **Return a front, not a point**, with hypervolume as the method-comparison metric.
4. **Include at least one unhackable objective**: route search, strain energy, or an independent physics score.
5. **Use uncertainty-aware objectives** where the oracle is learned — optimize a lower confidence bound, and penalize distance from the applicability domain (Ch. 163).
6. **Check the front for degeneracy.** Count distinct scaffolds on the front; a front of 50 near-identical compounds is one compound.
7. **Audit the winners manually.** The top compounds from any multi-objective run should be inspected by a chemist, and the failure modes they identify should become explicit objectives or filters.
8. **Report the oracle budget.** A front found with $10^6$ oracle calls is not comparable to one found with $10^4$, and the realistic budget is set by the most expensive oracle in the loop.

## 6. Dual-target and selectivity objectives

Selectivity is a multi-objective problem with a sign flip: maximize affinity for the target, minimize it for the anti-targets. Generative SBDD models conditioned on one pocket cannot express it, which is the finding of the 2026 selectivity analysis (arXiv:2610.24124, Ch. 175 §5).

The constructions that do:

- **Joint conditioning** on target and anti-target pockets, with opposing objectives. FLOWR.root's CK2α/CLK3 case study is an instance: jointly maximizing CK2α affinity while minimizing CLK3 affinity gave mean off-target CLK3 pIC₅₀ of 6.03 against 6.72 for single-target optimization, with on-target potency maintained, and the generated ligands exploited known selectivity mechanisms (hinge hydrogen bonding, lipophilic contact with H160). A 0.7 log-unit shift in off-target potency is a real but modest effect, and it is the kind of number this literature should report.
- **Fused Bayesian flow networks for dual-target design** (arXiv:2608.01007), where the objective is intentional polypharmacology rather than selectivity — both receptors wanted (Ch. 172 §5).
- **Geometric deep learning for polypharmacology and multi-target design** (arXiv:2607.20550) surveys the formulations.

In both the selectivity and the polypharmacology case, the objective is a *vector* of affinities with a specified shape, and the limiting factor is the affinity oracle's reliability (Ch. 167) rather than the optimizer.
