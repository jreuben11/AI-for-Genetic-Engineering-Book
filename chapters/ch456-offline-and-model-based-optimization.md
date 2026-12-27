# Chapter 456 - Offline and Model-Based Optimization

- [Why naive optimization fails](#why-naive-optimization-fails)
- [Conservative objective models](#conservative-objective-models)
- [Trust regions and explicit distribution constraints](#trust-regions-and-explicit-distribution-constraints)
- [Ensembles and the disagreement penalty](#ensembles-and-the-disagreement-penalty)
- [The extrapolation problem, stated](#the-extrapolation-problem-stated)
- [Reporting](#reporting)

Offline model-based optimization is the problem of designing from a fixed dataset with no further evaluations. It is the honest description of a large fraction of real biological design: a published screen exists, a model is fitted to it, candidates are generated and ranked, and a handful are built. There is no round two until someone funds one.

The problem is not finding the surrogate's maximum. That is easy. The problem is that the surrogate's maximum is almost always a point where the surrogate is wrong.

## Why naive optimization fails

A model *f̂* fitted on a dataset 𝒟 is accurate on the distribution 𝒟 was drawn from. Maximizing *f̂* over the whole design space returns the point where *f̂* is largest, and because *f̂* is fitted rather than true, the point where it is largest is systematically the point where its error is most positive. The optimizer exploits model error by construction — this is the same adversarial relationship as reward hacking (Ch. 457) and the same mechanism as the winner's curse.

The effect is quantitatively large in sequence spaces, because the design space exceeds the training distribution's support by many orders of magnitude and a flexible model's behaviour far from data is determined by its inductive bias rather than by evidence.

```python
import numpy as np

def naive_vs_true(f_hat, f_true, pool):
    """Illustrates the failure: the surrogate's argmax is where its error is most positive."""
    p, t = f_hat(pool), f_true(pool)
    i = int(np.argmax(p))
    return {"surrogate_at_argmax": float(p[i]), "true_at_argmax": float(t[i]),
            "true_best_available": float(t.max()),
            "optimism_gap": float(p[i] - t[i]),
            "regret": float(t.max() - t[i])}
```

## Conservative objective models

The central remedy is to make the surrogate pessimistic off-distribution. COMs (conservative objective models; Trabucco et al., 2021) add a training term that explicitly pushes down the predicted value at adversarially found high-prediction points:

$$\mathcal{L} = \underbrace{\mathbb{E}_{\mathcal{D}}[(\hat f(x) - y)^2]}_{\text{fit}} + \alpha \left( \underbrace{\mathbb{E}_{x^- \sim \mu(\hat f)}[\hat f(x^-)]}_{\text{push down off-distribution}} - \underbrace{\mathbb{E}_{\mathcal{D}}[\hat f(x)]}_{\text{hold up on-distribution}} \right)$$

where μ(*f̂*) samples points that currently maximize *f̂*. The effect is that a point far from the data must be supported by evidence to retain a high prediction, so the optimizer's exploitation of model error becomes self-limiting.

```python
import jax, jax.numpy as jnp, optax

def com_loss(params, apply_fn, x_data, y_data, x_neg, alpha=0.5):
    """Conservative objective model loss.

    x_neg: points obtained by gradient ascent on the current model (in a
    continuous relaxation or embedding), i.e. exactly what the downstream
    optimiser would find. Penalising the model there removes the exploit.
    """
    pred = apply_fn(params, x_data)
    fit = jnp.mean((pred - y_data) ** 2)
    conservatism = jnp.mean(apply_fn(params, x_neg)) - jnp.mean(pred)
    return fit + alpha * conservatism

def find_adversarial(params, apply_fn, x0, steps=20, lr=0.05):
    """Gradient ascent on the surrogate to produce the negatives it will be
    penalised at. In a discrete space, run this in a continuous embedding or
    on the logits of a relaxed one-hot and project back."""
    def obj(x):
        return -jnp.mean(apply_fn(params, x))
    g = jax.grad(obj)
    x = x0
    for _ in range(steps):
        x = x - lr * g(x)
    return jax.lax.stop_gradient(x)
```

Related approaches reach the same place differently. **Model inversion with a learned prior** (MINs) trains an inverse map from value to design and samples designs conditioned on a high target value, where the prior keeps samples on-manifold. **Design-bench** standardized the evaluation of this family, including biological tasks (TF binding, GFP fluorescence, UTR activity), and its headline finding is the one that recurs throughout Track H: on several tasks the best offline method does not beat the best design already in the dataset, and reporting that comparison is mandatory.

## Trust regions and explicit distribution constraints

The simpler and often more effective family constrains the search rather than the model.

**Hamming-radius constraint.** Restrict candidates to within *k* mutations of a measured sequence. Trivially implementable, interpretable, and it bounds extrapolation directly.

**Likelihood floor under a sequence prior.** Require candidates to exceed a likelihood threshold under a generative model of natural sequences — a protein language model for proteins, a genomic model for regulatory sequence. This filters designs that are chemically implausible rather than merely unmeasured, which is a different and complementary constraint.

**Density-ratio weighting.** Estimate the ratio between the candidate distribution and the training distribution with a discriminator, and discount predictions by it.

```python
def constrain_candidates(candidates, measured, plm_logprob, max_hamming=4,
                         min_logprob_percentile=20.0):
    """Two independent off-distribution filters, cheap and complementary."""
    import numpy as np
    def min_hamming(s):
        return min(sum(a != b for a, b in zip(s, m)) for m in measured)
    lp = np.array([plm_logprob(s) for s in candidates])
    lp_floor = np.percentile([plm_logprob(m) for m in measured], min_logprob_percentile)
    keep = [i for i, s in enumerate(candidates)
            if min_hamming(s) <= max_hamming and lp[i] >= lp_floor]
    return keep
```

The relationship between these and conservative models: the trust region constrains the *optimizer*, the conservative model constrains the *surrogate*. They compose, and in practice a Hamming constraint plus an ensemble-disagreement penalty captures most of the available benefit at a fraction of the implementation cost of a full conservative objective.

## Ensembles and the disagreement penalty

The practical workhorse. Train *M* models on different splits of the data, predict with the mean, and penalize by the standard deviation:

score(**x**) = μ̂(**x**) − β · σ̂(**x**)

This is pessimistic UCB, it is a lower confidence bound, and it is the offline counterpart of Ch. 454's exploration bonus with the sign flipped — which is the correct relationship: online, uncertainty is an opportunity to learn; offline, it is a risk with no compensating information gain.

The members must differ in a way that probes extrapolation. Different random seeds on the same split give members that agree off-distribution because they share the same inductive bias and the same data. Different *data splits*, and ideally different model classes, give disagreement that tracks genuine epistemic uncertainty. Splitting on the biological unit — the guide, the lipid, the parent sequence cluster (Ch. 14) — is what makes member disagreement informative about generalization rather than about sampling noise.

```python
def lcb_score(ensemble, X, beta=1.0):
    """Lower confidence bound: the offline acquisition. Note the sign."""
    import numpy as np
    P = np.stack([m.predict(X) for m in ensemble])
    return P.mean(0) - beta * P.std(0)

def calibrate_beta(ensemble, X_held, y_held, betas=(0.0, 0.5, 1.0, 2.0, 4.0), top_k=20):
    """Choose beta by the realised quality of the top-k selection on held-out data.

    This is the only defensible way to set beta, and it requires a held-out set
    split on the biological unit. Tuning beta on the training set selects 0.
    """
    import numpy as np
    out = {}
    for b in betas:
        s = lcb_score(ensemble, X_held, beta=b)
        sel = np.argsort(-s)[:top_k]
        out[b] = {"mean_true_of_selected": float(y_held[sel].mean()),
                  "best_true_of_selected": float(y_held[sel].max())}
    return out
```

## The extrapolation problem, stated

The limit is not algorithmic. A model fitted on measured sequences can interpolate within the measured region and cannot know what happens outside it, and no amount of conservatism creates information. Offline optimization methods differ in how gracefully they fail, not in whether they extrapolate.

What that implies for practice is a reframing of the goal. Offline optimization should be asked to produce a *shortlist that is better than the dataset's best*, with the comparison made explicitly, and not to find the global optimum. For that narrower goal the methods work: a conservative model with a trust region reliably finds designs modestly better than the dataset's best, which is a useful amount when the dataset's best is the current state of the art.

The deeper constraint is that evolution's sampled manifold bounds what any model trained on natural or measured sequences can extrapolate from — a point this Part's methods inherit from their data and that Ch. 513 returns to. A design far from any measured sequence is a hypothesis, not a prediction, and the honest response is to measure a few of them and convert the offline problem into an online one, which is what every successful campaign in this book eventually does.

## Reporting

An offline-optimization result must report: the best design *in the dataset* by the same metric, which is the baseline that matters; the distance of the proposed designs from the dataset (Hamming, or density ratio), so a reader can see whether the method extrapolated or interpolated; the ensemble or conservatism mechanism and how its strength parameter was set, with the held-out protocol; and — if any proposed design was built — the measured value next to the predicted one, which is the only observation that distinguishes a working pipeline from a convincing one.
