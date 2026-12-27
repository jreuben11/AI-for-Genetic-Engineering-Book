# Chapter 457 - Reinforcement Learning for Design

- [Policy-gradient sequence design](#policy-gradient-sequence-design)
- [Constrained RL for multi-objective targets](#constrained-rl-for-multi-objective-targets)
- [Reward model specification](#reward-model-specification)
- [Reward hacking, concretely](#reward-hacking-concretely)
- [When RL is the wrong tool](#when-rl-is-the-wrong-tool)

Reinforcement learning applies to design when the design is constructed through a sequence of decisions and the reward arrives at the end. That description fits sequence generation token by token, retrosynthetic route construction, and experimental protocol selection; it does not fit choosing a point from a candidate set, which is a bandit problem and belongs to Ch. 454. The distinction matters because the RL machinery's cost — sample complexity, instability, reward specification — is only worth paying when the sequential structure is real.

## Policy-gradient sequence design

The standard formulation: a policy π<sub>θ</sub> generates a sequence autoregressively; the reward *r*(**x**) is a learned oracle's prediction (plus constraints); the objective is 𝔼<sub>**x**∼π</sub>[*r*(**x**)] with a regularizer keeping π near a pretrained prior.

The KL-to-prior term is not optional in biological design. Without it, the policy collapses onto whatever sequence maximizes the oracle — typically a degenerate repeat, a homopolymer, or a sequence that is nowhere near anything natural — within a few hundred updates. The prior is a pretrained generative model (a protein language model, or an autoregressive model over natural sequences), and the KL penalty is what keeps generations in the region where the oracle has evidence.

```python
import jax, jax.numpy as jnp, optax

def kl_regularised_pg_loss(params, prior_params, policy_apply, reward_fn,
                           key, batch=64, length=20, beta=0.05, baseline=None):
    """REINFORCE with a KL-to-prior penalty and a variance-reducing baseline.

    beta controls how far the policy may move from the pretrained prior; it is
    the single most important hyperparameter, because without it the policy
    finds the oracle's exploit rather than a good design.
    """
    seqs, logp = policy_apply(params, key, batch, length)           # (B, L), (B,)
    logp_prior = policy_apply(prior_params, None, 0, 0, score=seqs) # (B,)
    r = reward_fn(seqs)                                             # (B,)
    b = baseline if baseline is not None else r.mean()
    advantage = r - b
    pg = -(advantage * logp).mean()
    kl = (logp - logp_prior).mean()
    return pg + beta * kl, {"reward": r.mean(), "kl": kl}
```

**Proximal policy optimization** replaces the raw policy gradient with a clipped surrogate and is the stable default; **GRPO**-style group-relative advantage estimation — normalizing reward within a sampled group rather than against a learned value function — removes the critic entirely, which is attractive here because value-function estimation on sequence spaces with a few hundred reward evaluations is itself unreliable.

An important special case appears in capsid design (Ch. 431): reinforcement-guided fine-tuning of a generative protein language model with viability and *diversity* objectives. Including diversity in the reward is the response to mode collapse — a policy optimizing a scalar reward concentrates, and for a library-based oracle a concentrated batch wastes the oracle's parallelism.

## Constrained RL for multi-objective targets

Real objectives are multiple and some are constraints rather than objectives: a guide must be efficacious *and* below an off-target threshold; a protein must bind *and* be soluble *and* be non-immunogenic. Three treatments:

**Scalarization.** *r* = Σ *w<sub>i</sub> r<sub>i</sub>*. Simple, and the weights are a statement about exchange rates between objectives that nobody can supply honestly. Covered in Ch. 459.

**Lagrangian constrained RL.** Maximize the primary reward subject to constraints, with multipliers updated by dual ascent so that a violated constraint's multiplier grows until the policy satisfies it. This encodes "off-target below threshold" correctly as a constraint rather than as a weighted term, and it is the right formulation when a constraint is genuinely a requirement.

```python
class LagrangianRL:
    """Dual ascent on constraint multipliers.

    A constraint ('predicted off-target burden <= tau') is not a weighted
    objective term: its multiplier should grow without bound until satisfied,
    which a fixed weight cannot do.
    """
    def __init__(self, thresholds, lr_dual=0.05, init=1.0):
        self.tau = jnp.array(thresholds)
        self.lmbda = jnp.full(len(thresholds), init)
        self.lr_dual = lr_dual

    def reward(self, r_primary, c_values):
        # c_values: (n_constraints,) measured/predicted constraint quantities
        return r_primary - jnp.sum(self.lmbda * jnp.clip(c_values - self.tau, 0.0, None))

    def dual_step(self, c_values):
        violation = jnp.clip(c_values - self.tau, 0.0, None)
        self.lmbda = jnp.clip(self.lmbda + self.lr_dual * violation, 0.0, None)
        return self.lmbda
```

**Hard filtering.** Enforce constraints outside the reward, by rejecting generations that violate them. Cheapest, and it is the right treatment for constraints that are cheap and exact — poly-T runs, GC bounds, restriction sites, enumerated near-match counts (Ch. 421). Keeping exact constraints out of the learned reward is a general principle: an exact constraint in a learned reward becomes approximate.

## Reward model specification

The reward is almost always a learned oracle, which makes reward specification the problem. Four failure modes, each with a signature.

**The oracle is wrong off-distribution.** Covered in Ch. 456. Signature: the policy's reward rises steadily while measured performance does not.

**The oracle is wrong on-distribution, because its evaluation was leaky.** This is the Ch. 423 failure imported into an optimizer. A guide-design policy rewarded by an off-target discriminator whose guide-disjoint correlation is near zero is optimizing noise with confidence; the policy will converge, the generations will look reasonable, and the reward signal carries no information. The check is the oracle's held-out performance under a biologically grouped split, computed before the policy is trained.

**The reward is a proxy whose correlation with the objective breaks at the extremes.** A growth-coupled assay saturates; a fluorescence reporter has a dynamic-range ceiling. The policy optimizes the proxy past the point where it tracks the objective.

**The reward has an exploitable degenerate maximum.** A learned classifier has adversarial examples; a generative-model likelihood is maximized by low-complexity sequences. The remedy is the prior KL plus the hard filters.

```python
def audit_oracle(oracle, X, y, groups, baselines: dict):
    """Preconditions for using a model as an RL reward. Run before training.

    1. Grouped-split performance: the oracle must generalise to unseen units.
    2. Beat the free baselines: if it does not, the reward adds nothing (Ch. 473).
    3. Calibration: an overconfident oracle makes any uncertainty penalty useless.
    """
    import numpy as np
    from sklearn.model_selection import GroupKFold
    preds = np.zeros_like(y, dtype=float)
    for tr, te in GroupKFold(5).split(X, y, groups):
        preds[te] = oracle.__class__().fit(X[tr], y[tr]).predict(X[te])
    rho = float(np.corrcoef(np.argsort(np.argsort(preds)),
                            np.argsort(np.argsort(y)))[0, 1])
    base = {k: float(np.corrcoef(np.argsort(np.argsort(v)),
                                 np.argsort(np.argsort(y)))[0, 1])
            for k, v in baselines.items()}
    return {"grouped_spearman": rho, "baselines": base,
             "usable_as_reward": rho > max(base.values()) + 0.05}
```

That last condition is the one to enforce: if the oracle does not beat the free baselines on a grouped split, there is no reward model, and the policy trained against it produces designs whose ranking is arbitrary.

## Reward hacking, concretely

The general phenomenon, with the biological instances.

A policy rewarded by a protein-structure-prediction confidence score (pLDDT) generates idealized helical bundles — maximally confident, trivially foldable, and functionally inert. A policy rewarded by a docking score generates molecules with many hydrophobic contacts and no synthesizability. A policy rewarded by a binding classifier generates sequences with the classifier's most discriminative motif repeated. A policy rewarded by a guide-activity model generates high-GC spacers, which the model scores highly and which are also maximally promiscuous (Ch. 421).

In each case the policy is correct and the reward is wrong. The mitigations, in order of effectiveness: keep exact constraints exact and outside the reward; constrain to a trust region or a prior; penalize ensemble disagreement; use several independent oracles conjunctively rather than one scalarized reward, since a design must fool all of them; and measure a sample of generations early, before the policy has run long enough to exploit.

The conjunctive-oracle point is worth emphasizing because it has a measured success: the Fit4Function multi-trait screen's 88.4% joint hit rate (Ch. 431) came from composing six individually imperfect models under a conjunction. The same composition used as an RL reward — require all constraints, do not average them — is substantially harder to hack than a weighted sum, because the exploit must be simultaneous.

## When RL is the wrong tool

**When the candidate set is enumerable.** Score and rank. An RL policy over an enumerable space is a worse search method with more failure modes.

**When the budget is small and the oracle is the wet lab.** RL needs thousands of reward evaluations; with a hundred, use Bayesian optimization.

**When the sequential structure is artificial.** Generating a 20-nt spacer "token by token" has no genuine sequential structure — the reward does not decompose along the sequence and there is no intermediate state worth modelling. A one-shot generator or an enumerate-and-rank approach is simpler and performs as well.

**When the policy's entire reward is a model fitted to the same data a simpler method would use directly.** The RL adds a sampling procedure, not information.

The cases where RL genuinely fits: retrosynthetic route search, where the state is a partial route and the action space depends on it; protocol and schedule optimization, where actions are taken over time with state transitions (Ch. 452's feed control); and generative design over long sequences where a prior exists, the design space is unenumerable, and the oracle is cheap enough to query thousands of times. In the third case the method is better described as prior-regularized reward-guided generation, which is how the capsid and molecule literature actually uses it.
