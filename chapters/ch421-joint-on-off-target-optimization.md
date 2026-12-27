# Chapter 421 - Joint On/Off-Target Optimization

- [The objectives are not independent](#the-objectives-are-not-independent)
- [Multi-task models](#multi-task-models)
- [Generative design: searching rather than filtering](#generative-design-searching-rather-than-filtering)
- [Reward hacking of learned oracles](#reward-hacking-of-learned-oracles)
- [What to report](#what-to-report)

Designing a guide requires maximizing cleavage at the intended site and minimizing it everywhere else. Treating these as two independent filters — rank by activity, then discard anything whose off-target score exceeds a threshold — is the standard practice and is defensible, but it discards two things: the correlation between the objectives, and the ability to search the space of spacers rather than only filter a fixed candidate list.

## The objectives are not independent

Determinants of cleavage are shared between on- and off-target sites, because they are the same reaction. The clearest shared determinant is GC content in the PAM-proximal region: high GC stabilizes the R-loop, raising on-target activity and simultaneously raising tolerance to PAM-distal mismatches, so the same motifs that make a guide efficient make it promiscuous. A single-objective activity optimizer therefore drifts toward the high-GC, high-promiscuity corner of the design space. This is not a subtle effect; it is why an activity-only filter followed by an off-target filter leaves a smaller feasible set than their marginal pass rates suggest.

The second coupling is structural rather than chemical: a spacer with many near-matches in the genome usually has them because it overlaps a repeat or a paralog family, and paralog-overlapping spacers are also the ones a user most often wants (targeting a gene family, or a transgene present in multiple copies). The objectives conflict by construction, not by accident.

## Multi-task models

The natural formulation is a shared sequence encoder with two heads: one regressing on-target activity, one predicting per-site or aggregate off-target propensity. Shared representation is justified by the shared mechanism, and multi-task training acts as a regularizer for the data-poor off-target head.

```python
import jax, jax.numpy as jnp, flax.linen as nn, optax

class JointGuideModel(nn.Module):
    """Shared encoder over the 30-mer target context; two heads."""
    @nn.compact
    def __call__(self, seq, train: bool = True):
        h = seq
        for w, k in ((64, 3), (96, 5), (128, 7)):
            h = nn.relu(nn.Conv(w, (k,), padding="SAME")(h))
            h = nn.LayerNorm()(h)
        h = h.mean(axis=1)                                    # (B, 128)
        trunk = nn.relu(nn.Dense(128)(h))
        trunk = nn.Dropout(0.2, deterministic=not train)(trunk)
        on = nn.Dense(1)(trunk).squeeze(-1)                   # activity (regression)
        off = nn.Dense(1)(trunk).squeeze(-1)                  # log burden (regression)
        return on, off

def joint_loss(params, apply_fn, batch, w_off=1.0, key=None):
    """Masked multi-task loss: most guides have one label, not both."""
    on, off = apply_fn(params, batch["seq"], train=True, rngs={"dropout": key})
    l_on = jnp.where(batch["m_on"], (on - batch["y_on"]) ** 2, 0.0).sum() / jnp.maximum(batch["m_on"].sum(), 1)
    l_off = jnp.where(batch["m_off"], (off - batch["y_off"]) ** 2, 0.0).sum() / jnp.maximum(batch["m_off"].sum(), 1)
    return l_on + w_off * l_off
```

The masking is the important detail. No public cohort carries both validated efficacy and validated genome-wide off-target labels for the same guides, so the two heads are trained on disjoint guide sets and the model never sees the joint distribution. Joint multi-objective certification therefore remains untested on real data — a data gap, not a methodological one, and the same gap that blocks the conformal programme of Ch. 423.

## Generative design: searching rather than filtering

Filtering enumerated spacers is limited to spacers that exist in the target window. When the design freedom is larger — choosing among many windows in a gene, designing a spacer for a synthetic target site, or designing paired guides for excision — the problem becomes generation under multi-objective constraints, in the form Ch. 459 treats generally.

CRISPGen (Malekpouri and Lotfi, *Computational Biology and Chemistry*, 2026) is the clearest recent instance of the architecture this suggests: a conditional latent diffusion model over spacer sequence, with dual critics — one for predicted efficacy, one for predicted off-target burden — supplying a reinforcement-learning signal that steers generation toward the Pareto region. The pattern (latent generative model + learned critics + policy optimization) is the same one used for molecules in Track C and proteins in Track B, and it imports the same vulnerability: the critics are the objective, so the optimizer optimizes the critics.

That vulnerability is measurable here, and the authors measured it themselves. CRISPGen's off-target discriminator was trained on a multi-assay corpus partitioned at the level of the individual (guide, site) pair rather than the guide; 99.9% of its validation rows carry an sgRNA that also appears in training. Retraining the same architecture with nothing changed but the split, validation Pearson *R* falls from 0.811 to 0.464, and the authors report a correction in preparation. A second inflation compounds the first: the pooled corpus mixes six assays whose labels are on incompatible scales (read counts, read fractions, Day21-ETP, indel rates), so a pooled correlation rewards separating assays as much as ranking sites, and the guide-disjoint pooled *R* of 0.464 exceeds the within-assay *R* of every constituent assay, the largest being 0.104 — Simpson's paradox. Normalizing within assay before pooling, or fitting one model per assay, leaves within-assay Spearman at 0.00-0.15.

This is the most instructive published result in the chapter, and it is instructive precisely because it is self-reported. A generative pipeline that emits candidate spacers by the million is only as good as the critic that ranks them, and a critic whose guide-disjoint within-assay correlation is near zero ranks nothing. The architecture is not refuted; its evaluation was, and the fix is a split and a metric, not a new model.

## Reward hacking of learned oracles

The general failure mode (Ch. 457) appears in a specific form here. A policy rewarded by `activity_model(s) - λ · offtarget_model(s)` will find spacers where the activity model is confidently wrong. Three mitigations are standard and partially effective:

1. **Trust regions.** Constrain generation to a neighbourhood of the training manifold — bounded edit distance from observed spacers, or a likelihood floor under a sequence prior. This directly limits extrapolation (Ch. 456).
2. **Ensemble disagreement as a penalty.** Subtract the predictive standard deviation across an ensemble; this penalizes regions where the oracle is uncertain rather than regions where it is wrong, which is a proxy, but a cheap one.
3. **Non-learned constraints as hard filters.** Poly-T runs, extreme GC, restriction sites in the cloning context, enumerated mm ≤ 2 site count — these are cheap, exact, and not gameable because they are not learned.

```python
def screen(spacers, activity_fn, ensemble_params, genome_index, lam=1.0, beta=0.5):
    """Score candidates with an uncertainty penalty and non-learned hard filters."""
    keep = []
    for s in spacers:
        if "TTTT" in s:                                   # Pol III terminator
            continue
        gc = sum(c in "GC" for c in s) / len(s)
        if not 0.30 <= gc <= 0.75:
            continue
        n_near = genome_index.count_sites(s, max_mm=2)    # free alignment statistic
        if n_near > 5:
            continue
        preds = jnp.stack([activity_fn(p, s) for p in ensemble_params])
        mu, sd = preds.mean(), preds.std()
        burden = jnp.log1p(genome_index.count_sites(s, max_mm=3))
        keep.append((s, float(mu - lam * burden - beta * sd)))
    return sorted(keep, key=lambda t: -t[1])
```

The hard filters cost nothing and remove most pathological generations. The uncertainty penalty is the part that needs an honest ensemble — members trained on different guide-disjoint folds, not different seeds on the same split, since seed variation does not probe the extrapolation the penalty is meant to catch.

## What to report

A joint-optimization result is reportable when it states, at minimum: the grouping key of every split (the canonical on-target guide, not an aligned string); within-assay as well as pooled correlation for any multi-assay corpus; the realized yield of the feasible set alongside its purity; and the performance of the free baselines — enumerated near-match count for burden, MIT/Hsu-Zhang or CFD for per-site ranking, Rule Set 2 for activity. A Pareto front drawn in the coordinates of two learned critics, with no measured point on it, describes the critics.
