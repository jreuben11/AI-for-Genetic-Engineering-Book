# Chapter 180 - Multi-Objective Molecular Optimization

- [Scalarization and its failure](#scalarization-and-its-failure)
- [Pareto methods](#pareto-methods)
- [Steering generative models](#steering-generative-models)
  - [Guidance in diffusion and flow models](#guidance-in-diffusion-and-flow-models)
  - [Exact energy-optimization alignment](#exact-energy-optimization-alignment)
  - [RL and preference optimization](#rl-and-preference-optimization)
- [The objectives, and which are trustworthy](#the-objectives-and-which-are-trustworthy)
- [Protocol](#protocol)
- [Dual-target and selectivity objectives](#dual-target-and-selectivity-objectives)

A drug candidate must be potent, selective, soluble, permeable, metabolically stable, non-cardiotoxic and makeable. These objectives conflict: lipophilicity buys potency and costs solubility and promiscuity; size buys contacts and costs permeability; a basic amine buys solubility and costs hERG margin. Single-objective optimization against potency produces compounds that fail for the other reasons, which is the mechanism behind most of the attrition that computational design is supposed to reduce.

## Scalarization and its failure

The default is a weighted sum or product of desirability functions mapping each property to $[0,1]$ — the multi-parameter optimization score used throughout pharma, whose construction, the case for geometric over arithmetic aggregation, and the irreducible arbitrariness of its thresholds, weights and property set are set out in Ch. 381. The GuacaMol MPO benchmarks are instances of it.

What is specific to generative chemistry is that the scalarization is not a reporting convenience but the thing the model optimizes against, so every defect of the score becomes a defect of the samples. A weighted sum that permits compensation is satisfied by compounds that are extremely potent and untestably insoluble, and a generator finds them faster than a screening library would, because that is precisely what it is searching for. A scalarization also returns one point, while a project wants to see the trade-off, choose a position on it, and change its mind later.

## Pareto methods

A solution $x$ **dominates** $x'$ if it is at least as good on every objective and strictly better on one, and the **Pareto front** is the set of non-dominated solutions; the front, hypervolume as the scalar summary of its quality, and the dimensionality limit that forces hard thresholds to be demoted to constraints are developed in Ch. 459.

**Multi-objective Bayesian optimization** (qEHVI, qNEHVI, ParEGO) selects the batch maximizing expected hypervolume improvement, and is the correct outer loop when the oracle is expensive and the objective count is small — which describes a lead-optimization campaign exactly, with the generator supplying the candidate pool rather than performing the search. **Multi-objective GFlowNets** collapse the two by conditioning the policy on the preference vector, so one trained model covers the front.

## Steering generative models

### Guidance in diffusion and flow models

**Classifier guidance**: add the gradient of a property predictor to the denoising direction,

$$\tilde\epsilon_\theta(z_t, t) = \epsilon_\theta(z_t, t) - s\,\sigma_t \nabla_{z_t} \log p_\phi(y \mid z_t).$$

Requires a predictor trained on *noised* inputs, which few are, and in 3D the gradient distorts geometry — the dominant practical problem, since a gradient that improves a predicted score by moving atoms will happily move them into a strained conformation.

**Classifier-free guidance**: train conditionally and unconditionally, extrapolate between them. Needs property labels at training time and gives no handle on objectives discovered later.

**Importance-sampling guidance** avoids the gradient entirely: propagate $M$ particles, score them at intermediate steps with any black-box reward, resample by importance weights, continue. No differentiability requirement, no geometric distortion from gradient steps, and multiple objectives combine naturally in the weight. FLOWR.root uses exactly this (Ch. 175), shifting mean predicted pIC₅₀ from 5.60 to 6.02 while keeping diversity stable and improving Lipinski compliance from 4.30 to 4.68 — a modest, honest effect size for an inference-time intervention.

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

Policy-gradient methods (Ch. 174) extend to multiple objectives by scalarizing the reward, with the usual caveats, or by training a preference-conditioned policy.

**Direct preference optimization** on molecules: build pairs $(x^+, x^-)$ where $x^+$ dominates $x^-$, and train the generator to prefer the former. Attractive because Pareto dominance supplies the preference labels for free, with no weights. Applied to pocket-aware diffusion (denoising policy optimization, arXiv:2605.17693) and to denoising generative models for SBDD via RL alignment (arXiv:2612.15018), whose motivation is that gradient guidance and plain DPO both distort the geometry — so the alignment must be formulated over the denoising trajectory rather than over the endpoint.

**Curriculum-scheduled multi-objective RL with physical-plausibility terms** (arXiv:2612.30414) makes the geometry an objective alongside the properties, scheduling the objectives so that the model learns chemistry before being pushed on affinity.

## The objectives, and which are trustworthy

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

Computed descriptors are exact but are not the property: cLogP is a prediction of logP (Ch. 155), while molecular weight and TPSA are definitions. Optimizing TPSA to a target value is optimizing a definition and is therefore unhackable and often uninformative.

## Protocol

1. **Write the specification before optimizing.** For each property: the measurement, the acceptable range, whether it is a constraint or an objective, and the consequence of failing it. Most of what is treated as an objective is a constraint with a threshold, and constraints belong in a feasibility filter rather than in a weighted sum.
2. **Use a product-form MPO, not a sum**, so a failed criterion cannot be compensated.
3. **Return a front, not a point**, with hypervolume as the method-comparison metric.
4. **Include at least one unhackable objective**: route search, strain energy, or an independent physics score.
5. **Use uncertainty-aware objectives** where the oracle is learned — optimize a lower confidence bound, and penalize distance from the applicability domain (Ch. 163).
6. **Check the front for degeneracy.** Count distinct scaffolds on the front; a front of 50 near-identical compounds is one compound.
7. **Audit the winners manually.** The top compounds from any multi-objective run should be inspected by a chemist, and the failure modes they identify should become explicit objectives or filters.
8. **Report the oracle budget.** A front found with $10^6$ oracle calls is not comparable to one found with $10^4$, and the realistic budget is set by the most expensive oracle in the loop.

## Dual-target and selectivity objectives

Selectivity is a multi-objective problem with a sign flip: maximize affinity for the target, minimize it for the anti-targets. Generative SBDD models conditioned on one pocket cannot express it, which is the finding of the 2026 selectivity analysis (arXiv:2610.24124, Ch. 175).

The constructions that do:

- **Joint conditioning** on target and anti-target pockets, with opposing objectives. FLOWR.root's CK2α/CLK3 case study is an instance: jointly maximizing CK2α affinity while minimizing CLK3 affinity gave mean off-target CLK3 pIC₅₀ of 6.03 against 6.72 for single-target optimization, with on-target potency maintained, and the generated ligands exploited known selectivity mechanisms (hinge hydrogen bonding, lipophilic contact with H160). A 0.7 log-unit shift in off-target potency is a real but modest effect, and it is the kind of number this literature should report.
- **Fused Bayesian flow networks for dual-target design** (arXiv:2608.01007), where the objective is intentional polypharmacology rather than selectivity — both receptors wanted (Ch. 172).
- **Geometric deep learning for polypharmacology and multi-target design** (arXiv:2607.20550) surveys the formulations.

In both the selectivity and the polypharmacology case, the objective is a *vector* of affinities with a specified shape, and the limiting factor is the affinity oracle's reliability (Ch. 167) rather than the optimizer.
