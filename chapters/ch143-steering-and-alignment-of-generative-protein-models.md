# Chapter 143 - Steering and Alignment of Generative Protein Models

- [The problem](#the-problem)
- [Inference-time guidance](#inference-time-guidance)
- [Weight-space alignment](#weight-space-alignment)
- [Reward hacking](#reward-hacking)
- [Conditioning versus alignment](#conditioning-versus-alignment)

## The problem

A pretrained generator models the distribution of natural proteins. A design campaign wants proteins with a property — high affinity, high stability, solubility, a specific fold — and the subset with that property is a vanishing fraction of the pretrained distribution. Steering is the problem of moving probability mass toward that subset without leaving the manifold of sequences that fold at all.

Methods divide by when the steering is applied: at inference (guidance and search), by modifying the sampling trajectory (noise optimisation, particle methods), or by changing the weights (RL and preference optimisation).

## Inference-time guidance

**Classifier guidance** modifies the sampling velocity or score with the gradient of a property classifier evaluated on the partially-generated state:

$$\tilde{v}_\theta(x, t) = v_\theta(x, t) + \gamma \nabla_x \log p_\phi(y \mid x, t)$$

The classifier must be trained on *noisy* intermediate states, since it is evaluated on them. For discrete sequence spaces, Dirichlet flow matching (Stark et al., arXiv:2402.05841) derives guidance from a linear relation between the marginal flow and the score, with slightly negative probabilities projected back onto the simplex by normalisation (Ch. 139).

**Classifier-free guidance** trains the generator conditionally and unconditionally and extrapolates at sampling time: $\tilde{v} = v_{\mathrm{uncond}} + \gamma (v_{\mathrm{cond}} - v_{\mathrm{uncond}})$. Proteina (Geffner et al., ICLR 2025, arXiv:2503.00710) applies this to backbones along with **autoguidance**, which replaces the unconditional model with a deliberately degraded copy of the conditional one, so the difference points away from low-quality structures with no classifier and no labels (Ch. 139).

**Property guidance without retraining.** ProteinGuide (arXiv:2505.04823) conditions a pretrained sequence generative model on auxiliary information — experimental data, a predictor, a label — without any additional training of the generator, which is the practically important case because campaign objectives change faster than models can be retrained.

**Particle methods.** Feynman-Kac steering (arXiv:2511.09216) runs a population of sampling trajectories with resampling weighted by a reward, so computation is spent on trajectories that are heading somewhere useful. This is sequential Monte Carlo over the denoising process, and unlike gradient guidance it needs only a reward *value*, not a differentiable one — which admits docking scores, physics energies and structure-predictor confidences that have no usable gradient.

**Test-time alignment for discrete diffusion inverse folding** uses spectral feedback (arXiv:2609.30456) to steer generation toward desired attributes, and Pareto-complete inference-time alignment (ST-PARM, bioRxiv 10.64898/2026.03.17.712483) generates non-dominated candidates across competing objectives in a single pass rather than one run per weighting — the right formulation for protein engineering, where improving stability frequently costs activity.

```python
import numpy as np

def fk_steer(sample_step, reward_fn, x0_init, n_particles=64, n_steps=100,
             lam=2.0, rng=np.random.default_rng(0)):
    """Feynman-Kac / SMC steering over a denoising trajectory.
    reward_fn need not be differentiable: a docking score or a pLDDT works.
    lam controls how aggressively the population is pruned toward high reward."""
    X = [x0_init.copy() for _ in range(n_particles)]
    logw = np.zeros(n_particles)
    for t in range(n_steps):
        X = [sample_step(x, t) for x in X]
        r = np.array([reward_fn(x, t) for x in X])
        logw += lam * (r - r.max())                       # incremental weights
        w = np.exp(logw - logw.max()); w /= w.sum()
        ess = 1.0 / (w ** 2).sum()
        if ess < n_particles / 2:                         # resample when degenerate
            idx = rng.choice(n_particles, size=n_particles, p=w)
            X = [X[i].copy() for i in idx]
            logw = np.zeros(n_particles)
    return X, np.exp(logw - logw.max())
```

Resampling only when the effective sample size halves is what keeps diversity: resampling every step collapses the population onto one trajectory, which is reward hacking by another name.

## Weight-space alignment

**Reinforcement learning** treats the generator as a policy and the oracle as a reward. For diffusion and flow models each policy-gradient step requires rolling out a full denoising trajectory, which is why RL post-training of all-atom generators is expensive. SARP (arXiv:2612.33788) avoids the rollout by taking the reward at the endpoint rather than backpropagating through the denoising trajectory, and adds temporary supervision on high-reward designs located by reward-guided search; on five enzyme targets it reports 42.2 unique successes per 100 designs against 11.2 for the pretrained model. Its own analysis records growing gradient conflict between the search-supervision and reinforcement signals, which is what motivates scheduling the supervision rather than applying it throughout. For few-step generators, reward alignment can instead be formulated over the *initial noise* (arXiv:2611.06255) rather than the trajectory, which is better suited to deterministic samplers.

**Direct preference optimisation** avoids training a reward model by optimising directly on preference pairs:

$$\mathcal{L}_{\mathrm{DPO}} = -\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}\right)$$

with $y_w$ preferred over $y_l$. Preference pairs in protein design come from an oracle rather than from human raters, so the method is cheap to apply. Variants address specific failures: ProteinOPD for efficient preference alignment of pLMs (arXiv:2605.10189); multi-objective preference alignment for inverse folding, trading designability against developability (arXiv:2603.06748); symmetric self-play online preference optimisation (bioRxiv 10.64898/2026.03.26.714453), which uses two models rather than one to avoid a single model gaming its own multi-objective reward; FestDPO for few-step generators (arXiv:2609.34673); and Physio-DPO (arXiv:2601.00647), which aligns a protein LM against the energy landscape specifically to eliminate structural hallucinations — sequences with high model likelihood that do not fold.

**Unsupervised self-steering.** "Be Your Own Teacher" (arXiv:2606.18961) optimises a pLM against a reward derived from the model itself rather than from wet-lab data or curated preferences, which removes the dependency on an external oracle at the cost of inheriting the model's own biases.

## Reward hacking

Every method above optimises a model of the objective, and models of the objective are wrong in ways the optimiser will find. In protein design the characteristic signatures are:

**Confidence maximisation.** AlphaFold2's pLDDT and pAE can be maximised by sequences that are not better-folded but better-matched to the predictor's biases. Idealised repeat helices score extremely well and express poorly. Any campaign whose designs have pLDDT above the maximum observed for natural proteins in the same size class should be regarded as hacking the predictor rather than exceeding nature.

**Interface area maximisation.** Buried surface area as a proxy for affinity selects large flat hydrophobic interfaces, which aggregate.

**Off-manifold drift.** The analysis of preference optimisation in flow matching (arXiv:2608.20011) identifies manifold drift as a root cause of reward hacking: reward-driven updates modify the transport and push samples off the data manifold, where the reward model was never calibrated. This is the mechanistic account of why increasing guidance strength improves the score and degrades the designs.

**Oracle-specific exploitation.** Designs optimised against one structure predictor score worse under another. Model-disagreement across co-folding models (Ch. 130) is the cheapest detector.

Four controls, all partial:

```python
import numpy as np

def hacking_diagnostics(designs, natural_reference, oracle_scores, alt_oracle_scores,
                        likelihoods, nat_likelihoods):
    """Four signals that an optimised design set has gamed its oracle rather than
    satisfied the objective. None is conclusive alone; together they are reliable."""
    o = np.asarray(oracle_scores); a = np.asarray(alt_oracle_scores)
    return {
        # 1. Score exceeds anything natural: almost always extrapolation, not success.
        "frac_above_natural_max": float((o > np.max(natural_reference)).mean()),
        # 2. Oracles disagree: the gain is oracle-specific.
        "oracle_rank_corr": float(np.corrcoef(np.argsort(np.argsort(o)),
                                              np.argsort(np.argsort(a)))[0, 1]),
        # 3. Sequence likelihood collapses: the design has left the manifold.
        "likelihood_shift": float(np.mean(likelihoods) - np.mean(nat_likelihoods)),
        # 4. The set has collapsed onto one solution.
        "distinct_frac": float(len({d for d in designs}) / max(len(designs), 1)),
    }
```

**Keep a likelihood term in the objective.** Optimise reward minus a KL penalty to the pretrained model, or minus a naturalness penalty from an independent generative model. This is the single most effective control and is standard in language-model RLHF for the same reason.

**Bound the search radius.** Restrict edits to a Hamming radius of the starting sequence, or restrict mutable positions to an interface set. A local optimum within the model's support beats a global optimum outside it.

**Use uncertainty-aware acquisition.** Where the oracle provides uncertainty, optimise a lower confidence bound rather than the mean, which penalises exactly the off-distribution regions where the model is confident and wrong.

**Spend the oracle budget deliberately.** Foundation structure predictors are unreliable on particular targets, and external oracles can flag and correct those failures but are expensive (arXiv:2608.12192) — so the allocation of oracle calls across candidates is itself an optimisation problem, and uniform scoring of a large candidate set is rarely the best use of a fixed budget.

## Conditioning versus alignment

A comparison of steering strategies for protein design (arXiv:2511.21476) distinguishes two regimes, and the distinction is the practical takeaway. **Conditioning** — supplying the specification as an input the model was trained to accept (a fold class, a motif, a function keyword, a hotspot) — stays inside the training distribution and is reliable. **Alignment** — changing the model or its sampling to favour an objective it was not trained on — leaves the distribution and is where reward hacking lives.

The ordering that follows: condition if the model accepts the specification; guide at inference if it does not; align the weights only when neither suffices and a measured oracle exists. Reaching for DPO on a generator whose conditioning interface already expresses the objective is a way to spend compute acquiring a pathology.
