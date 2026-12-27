# Chapter 455 - Active Learning and Experimental Design

- [Acquisition for learning](#acquisition-for-learning)
- [Uncertainty versus diversity, resolved](#uncertainty-versus-diversity-resolved)
- [Cost-aware design](#cost-aware-design)
- [Multi-fidelity](#multi-fidelity)
- [Measuring sample efficiency honestly](#measuring-sample-efficiency-honestly)
- [Stopping](#stopping)

Bayesian optimization finds the maximum. Active learning learns the function. The distinction is not pedantic: it changes the acquisition function, the stopping criterion, and what counts as success. A campaign whose deliverable is a model — a predictive oracle for later design, a dataset for a benchmark, a characterized part library — is an active-learning problem, and treating it as optimization produces a dataset concentrated near one optimum that trains a model useless everywhere else.

## Acquisition for learning

**Uncertainty sampling.** Select where the model's predictive variance is largest. Cheap, and in a sequence space it reliably selects the most *unusual* sequences, which are frequently unmeasurable or uninformative — the far corner of the space where variance is high because nothing is nearby and nothing ever will be.

**Diversity sampling.** Select to cover the input space: *k*-centre greedy, determinantal point processes, or maximum-mean-discrepancy matching to a target distribution. Covers the space, ignores the function.

**Expected model change / expected information gain.** Select the point whose observation most reduces uncertainty about the model parameters, or about predictions on a specified target set. BALD (Bayesian active learning by disagreement) maximizes the mutual information between the observation and the parameters, which in practice is the expected reduction in predictive entropy and is computable from an ensemble or a GP posterior.

The last is the right objective and the most important variant is **targeted** information gain: reduce uncertainty not about the parameters, but about predictions on a *specific* set of points the model will be asked about later. This is the formulation that matches a real purpose — a capsid-tropism model will be asked about a particular library; a guide-activity model about the guides targeting a particular gene — and it changes selection substantially, because reducing global uncertainty and reducing uncertainty on a target region recommend different experiments.

```python
import numpy as np

def bald_scores(ensemble_preds: np.ndarray) -> np.ndarray:
    """Mutual information between an observation and the model, from an ensemble.

    ensemble_preds: (M, N) predictive means from M members at N candidates.
    For regression with shared aleatoric noise, the epistemic disagreement is
    the member variance; that is the part a new observation can reduce.
    """
    return ensemble_preds.var(axis=0)

def targeted_information_gain(gp, candidates, target_set, n_fantasy=32, rng=None):
    """Expected reduction in predictive variance over `target_set` per candidate.

    The quantity to maximise when the model has a known downstream use: a
    measurement that resolves a far corner of the space is worthless if the
    model will never be queried there.
    """
    import torch
    base = gp.posterior(target_set).variance.sum().item()
    gains = []
    for i in range(candidates.shape[0]):
        x = candidates[i : i + 1]
        # Fantasise an observation at the posterior mean; variance reduction
        # under a GP does not depend on the observed value, so one fantasy
        # suffices for an exact answer in the noiseless-hyperparameter case.
        fm = gp.condition_on_observations(x, gp.posterior(x).mean)
        gains.append(base - fm.posterior(target_set).variance.sum().item())
    return np.array(gains)

def k_center_greedy(embeddings: np.ndarray, n: int, already: list[int] | None = None):
    """Coverage selection: minimise the maximum distance from any point to the set."""
    chosen = list(already or [])
    if not chosen:
        chosen = [int(np.argmax(np.linalg.norm(embeddings - embeddings.mean(0), axis=1)))]
    d = np.min(np.linalg.norm(embeddings[:, None] - embeddings[chosen][None], axis=-1), axis=1)
    while len(chosen) < n:
        i = int(np.argmax(d))
        chosen.append(i)
        d = np.minimum(d, np.linalg.norm(embeddings - embeddings[i], axis=1))
    return chosen
```

## Uncertainty versus diversity, resolved

The two are usually presented as alternatives and are better understood as addressing different failure modes. Pure uncertainty sampling in a batch setting selects *the same* uncertain region repeatedly, because the batch is selected before any observation reduces that uncertainty. Pure diversity sampling spends budget on regions the model already predicts well.

The combination that works, and is standard practice: select a candidate pool by uncertainty (top few hundred by predictive variance), then select the batch from that pool by diversity (*k*-centre or DPP in the embedding space). This is BatchBALD's approximation in cheaper form, and it is what most published biological active-learning pipelines do whether or not they describe it that way.

```python
def hybrid_batch(embeddings, uncertainty, batch_size, pool_multiple=10):
    """Uncertainty-filtered, diversity-selected batch: the practical default."""
    pool = np.argsort(-uncertainty)[: batch_size * pool_multiple]
    sel = k_center_greedy(embeddings[pool], batch_size)
    return pool[sel]
```

## Cost-aware design

Experiments differ in cost: a plate-based assay is cheap, an animal experiment is not; a strain sharing parts with an existing one is cheap to build, a *de novo* construct is not; a measurement at a new condition requires a new calibration. Ignoring this is the most common practical defect of an otherwise correct active-learning pipeline, and the remedy is to maximize information gain per unit cost rather than information gain.

```python
def cost_aware_selection(gains, costs, budget, min_count=None):
    """Knapsack over information gain per unit cost.

    Greedy by gain/cost ratio is within a factor of two of optimal for the
    0-1 knapsack and is adequate here, where the gain estimates carry more
    error than the approximation does.
    """
    order = np.argsort(-(gains / np.maximum(costs, 1e-9)))
    chosen, spent = [], 0.0
    for i in order:
        if spent + costs[i] <= budget:
            chosen.append(int(i)); spent += costs[i]
        if min_count and len(chosen) >= min_count and spent > 0.9 * budget:
            break
    return chosen, spent
```

Cost also has a *structural* component that a scalar does not capture: measuring a new cell type requires establishing the assay there, which is a fixed cost amortized over however many measurements follow. A design that uses two cell types pays twice; a design that uses one and measures more sequences pays once. Active-learning formulations over multi-fidelity or multi-context spaces handle this by treating the context as part of the design variable with its own setup cost.

## Multi-fidelity

Many biological design problems have a cheap, biased oracle and an expensive, accurate one: a computational prediction and a measurement; an *in-vitro* assay and a cell-based one; a cell line and a primary cell; a pooled screen and an arrayed validation. Multi-fidelity active learning models the relationship between fidelities — typically as a GP over (design, fidelity) with a kernel that is a product of a design kernel and a fidelity correlation — and selects both which design to measure and at which fidelity.

The condition for this to help is that the fidelities are correlated and the correlation is estimated rather than assumed. The usual failure is to treat the cheap oracle as noisy-but-unbiased when it is biased: a cell-free assay is not a noisy version of a cell-based one, it is a different measurement (Ch. 422), and a multi-fidelity model with a mis-specified fidelity relationship transfers the cheap oracle's bias into the expensive oracle's predictions with confidence.

## Measuring sample efficiency honestly

This is where most published active-learning results in biology are weakest, and the problems are specific.

**Random selection at the same budget is the baseline**, and it must be evaluated with the same model and the same evaluation set. A gain reported against "no active learning" that also changes the model is not attributable.

**Retrospective simulation on a fully measured dataset is not a demonstration.** Simulating active learning by revealing labels from a complete screen measures the method under conditions the real campaign will not have: the candidate pool is exactly the measured set, the labels are from one experimental batch so there is no between-round batch effect, and the designs are all constructible because they were all constructed. Retrospective simulation is a sanity check; a prospective campaign is the demonstration.

**The learning curve must be reported with error bars over seeds**, because active-learning curves have high variance at small budgets and single-seed curves routinely cross.

**The evaluation set must be fixed in advance and must not be the acquisition pool.** Evaluating on the remaining unlabelled pool penalizes a method for having labelled the informative points.

```python
def active_learning_curve(acquire_fn, model_cls, X, y, init_n, batch, rounds,
                          eval_idx, seeds=range(10)):
    """Learning curve with seeds, a fixed held-out evaluation set, and a
    random-selection comparator under the identical model and protocol."""
    import numpy as np
    results = {"active": [], "random": []}
    for mode in ("active", "random"):
        for s in seeds:
            rng = np.random.default_rng(s)
            pool = np.setdiff1d(np.arange(len(y)), eval_idx)
            lab = rng.choice(pool, init_n, replace=False)
            curve = []
            for _ in range(rounds):
                m = model_cls().fit(X[lab], y[lab])
                pred = m.predict(X[eval_idx])
                curve.append(float(np.corrcoef(pred, y[eval_idx])[0, 1]))
                rest = np.setdiff1d(pool, lab)
                nxt = (acquire_fn(m, X[rest], batch) if mode == "active"
                       else rng.choice(len(rest), batch, replace=False))
                lab = np.concatenate([lab, rest[nxt]])
            results[mode].append(curve)
    return {k: (np.mean(v, 0), np.std(v, 0)) for k, v in results.items()}
```

## Stopping

Optimization stops when the budget is spent or improvement stalls. Learning stops when the model is good enough for its purpose, which requires the purpose to be stated. Workable criteria: held-out predictive correlation reaches a threshold set by the assay's own replicate correlation — a model cannot usefully exceed the reliability of its labels (Ch. 15), so that is the natural ceiling; or the predictive variance over the target set falls below the level at which further reduction would not change the downstream decision.

The second is the better criterion and is almost never used, because it requires knowing what decision the model will inform. When that is known, it is also the criterion that says the campaign could have been much shorter — a model needs far less accuracy to rank a shortlist than to predict a value, and most design decisions only need the ranking.
