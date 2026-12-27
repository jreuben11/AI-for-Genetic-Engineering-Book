# Chapter 448 - Combinatorial Pathway Optimization

- [The design space](#the-design-space)
- [What the measured response surface looks like](#what-the-measured-response-surface-looks-like)
- [Models and the two-stage structure](#models-and-the-two-stage-structure)
- [Exploration versus exploitation in strain recommendation](#exploration-versus-exploitation-in-strain-recommendation)
- [What the loop delivers, measured](#what-the-loop-delivers-measured)
- [Growth coupling and active learning over GEM scores](#growth-coupling-and-active-learning-over-gem-scores)
- [Reporting](#reporting)

A heterologous pathway has several genes; each can be driven by one of several promoters, placed in one or several copies, with one of several terminators and one of several enzyme homologues. The product of those choices is the design space, and the quantity to maximize — titer, rate or yield — is measurable only by building and growing the strain. This is a black-box optimization problem (Ch. 453) with an expensive, noisy, batched oracle, and it is the setting where machine learning has been applied longest in metabolic engineering.

## The design space

A typical space: five pathway genes, each with a choice from seven promoters, four terminators and copy numbers from one to three, gives 7⁵ × 4⁵ × 3⁵ ≈ 4.2 × 10⁹ designs. Real libraries are smaller because construction constrains them — a documented yeast p-coumaric acid study defined libraries of 3,024 designs (7 × 4 × 4 × 3 × 3 × 3 over expression-element choices), reduced to 672 per library after cassette construction failures.

That reduction is characteristic and important: the realized design space is not the designed one. Construction failure is not random with respect to design — GC-rich promoters, repeated terminators and high copy numbers fail together — so the measured library is a biased sample of the intended one, and a model fitted to it inherits the bias.

## What the measured response surface looks like

Three empirical regularities shape method choice.

**Most designs are non-producers.** The titer distribution is zero-inflated and heavily right-skewed; a large fraction of a combinatorial library produces nothing measurable. Modelling the full library and modelling only the producers are different problems, and papers that report both find different variable importances for each — which argues for a two-stage model (produce or not; how much, given production) rather than a single regression.

**Effects are non-additive.** Promoter strength for one gene interacts with promoter strength for the next, because the pathway has bottlenecks that move as the design changes. A purely additive model is a useful baseline and systematically wrong at the optimum.

**Measurement noise is comparable to the effects being chased.** Biological replicates of the same design differ by tens of percent. A model trained on single-replicate measurements fits noise, and a reported improvement of the same order as the replicate variance is not an improvement.

## Models and the two-stage structure

Gradient-boosted trees and ensemble regressors dominate, for the same reason as in Ch. 447: small data, categorical and ordinal features, strong interactions, and a need for feature attribution. The published p-coumaric acid work used multiple linear regression, support vector regression, kernel ridge regression and random forests in parallel, ranking candidate designs by how often each appeared in the top 1, 5 or 10 across models — a rank-aggregation approach that is more robust than trusting any single model's point prediction in this data regime.

```python
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold

class TwoStagePathwayModel:
    """P(produce) x E[titer | produce]. Fits the zero inflation explicitly.

    A single regressor on a zero-inflated response spends its capacity
    separating producers from non-producers and reports variable importances
    that mix the two mechanisms.
    """
    def __init__(self, lod=1e-3, seed=0):
        self.lod = lod
        self.clf = HistGradientBoostingClassifier(max_depth=4, random_state=seed)
        self.reg = HistGradientBoostingRegressor(max_depth=4, random_state=seed)

    def fit(self, X, y):
        produced = (y > self.lod).astype(int)
        self.clf.fit(X, produced)
        if produced.sum() > 10:
            self.reg.fit(X[produced == 1], np.log(y[produced == 1]))
        return self

    def predict(self, X):
        p = self.clf.predict_proba(X)[:, 1]
        mu = np.exp(self.reg.predict(X))
        return p * mu, p, mu                          # expected titer, P(produce), conditional

def rank_aggregate(models, candidates, top_k=10):
    """Count how often each candidate appears in each model's top-k.

    More robust than averaging predictions when models disagree about scale,
    which they do when fitted to tens of strains.
    """
    votes = np.zeros(len(candidates), dtype=int)
    for m in models:
        pred = m.predict(candidates)
        pred = pred[0] if isinstance(pred, tuple) else pred
        votes[np.argsort(-pred)[:top_k]] += 1
    return np.argsort(-votes)
```

## Exploration versus exploitation in strain recommendation

The loop is: build a batch, measure, fit, recommend the next batch. The recommendation must balance predicted performance against information gain, and the batch constraint means the balance is within-batch as well as across rounds — a batch of twelve near-identical high-predicted designs wastes eleven measurements.

Standard treatment: an upper-confidence-bound or expected-improvement acquisition (Ch. 454) with a diversity constraint, or explicit allocation of the batch between exploitation slots and exploration slots. The second is easier to explain to an experimental collaborator and performs comparably.

```python
def allocate_batch(model, candidates, n=24, frac_exploit=0.6, rng=None):
    """Split a build batch between predicted-best and most-informative designs."""
    rng = rng or np.random.default_rng(0)
    exp_titer, p_prod, _ = model.predict(candidates)
    n_exploit = int(n * frac_exploit)
    exploit = list(np.argsort(-exp_titer)[:n_exploit])
    # Exploration: designs where the produce/not classifier is least certain,
    # which is where a measurement most changes the model.
    entropy = -(p_prod * np.log(p_prod + 1e-9) + (1 - p_prod) * np.log(1 - p_prod + 1e-9))
    remaining = [i for i in np.argsort(-entropy) if i not in exploit]
    return exploit + remaining[: n - n_exploit]
```

## What the loop delivers, measured

The published figures are modest and worth stating plainly, because this is the application area where expectations most exceed results.

In the yeast p-coumaric acid campaign, two DBTL cycles raised production **68% over the best measured producer** of the initial library, reaching 0.52 ± 0.06 g/L at a yield of 0.03 g/g glucose. The detail that matters most for method design: **the first cycle's machine-learning-recommended designs improved production by only 1-6%**. The gain came from the second cycle, after feature attribution (permutation importance and SHAP) had identified C4H and PAL expression strength as the controlling variables and the design space was *expanded* with additional gene copies to act on them.

That is the general pattern. The value of the model in round one is small, because with tens of strains in a 10³-design space the model is barely better than the library's own best member. The value in round two is large, and it comes through *interpretation* rather than prediction — the model says which variable controls the response, and the human changes the design space to exploit it. An optimizer confined to the original space cannot do that.

The implication for how to run these campaigns: treat the model's feature attribution as the primary output of round one and its ranking as secondary, and plan for the design space to change between rounds. A pipeline that treats the design space as fixed and simply iterates acquisition discards the mechanism by which the published gains were actually obtained.

## Growth coupling and active learning over GEM scores

A complementary approach couples the combinatorial search to the constraint-based designs of Ch. 446 rather than to measured titer alone. ML4SD-style pipelines iterate growth-coupled design by combining high-throughput search over gene-deletion strategies with a learned model that predicts which strategies are worth evaluating, using the GEM's own score as the cheap oracle and reserving experiments for the shortlist. The structure is active learning where the expensive oracle is the wet lab and the cheap oracle is the model — a two-fidelity problem, and treating it as such (modelling the relationship between GEM score and measured titer rather than assuming it) is what distinguishes a useful pipeline from one that optimizes the GEM.

## Reporting

A combinatorial optimization result is interpretable when it states: the designed and realized design-space sizes, and the construction failure rate; the number of strains built, sequenced and confirmed, and the number of *unique confirmed designs*, which is what the model was fitted to and is usually much smaller than the number of strains; the replicate structure and the measured replicate variance, against which the improvement must be compared; the comparator for the improvement — parent strain, best measured producer, or library mean, which differ by a lot; and the per-cycle gain, separated, so that readers can see which cycle the improvement came from and whether the design space changed between them.
