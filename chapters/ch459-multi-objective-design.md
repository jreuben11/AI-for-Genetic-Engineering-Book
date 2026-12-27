# Chapter 459 - Multi-Objective Design

- [Pareto fronts](#pareto-fronts)
- [Scalarization versus explicit front estimation](#scalarization-versus-explicit-front-estimation)
- [Conjunctive thresholds: the formulation that works](#conjunctive-thresholds-the-formulation-that-works)
- [Preference elicitation](#preference-elicitation)
- [The objectives, by design domain](#the-objectives-by-design-domain)
- [Staged filtering, which is what campaigns actually do](#staged-filtering-which-is-what-campaigns-actually-do)

Every design specification in this book is multiple. A therapeutic protein must bind its target, be stable, be soluble, be manufacturable at scale, and not provoke an immune response. A guide RNA must cut efficiently and not elsewhere. A capsid must assemble, reach a tissue, avoid others, evade pre-existing antibodies and be produced at yield. Single-objective design is a simplification that fails at the point where it matters, because the objectives trade against each other and the trade is where the design decision lies.

## Pareto fronts

A design **x** dominates **y** if it is at least as good on every objective and strictly better on at least one. The Pareto front is the set of non-dominated designs. It is the complete answer to a multi-objective problem in the sense that any rational decision-maker's optimum lies on it, and an incomplete answer in the sense that it does not say which point to pick.

```python
import numpy as np

def pareto_front(Y: np.ndarray, maximise=True):
    """Indices of non-dominated rows. Y: (n_designs, n_objectives)."""
    Y = Y if maximise else -Y
    n = Y.shape[0]
    keep = np.ones(n, dtype=bool)
    order = np.argsort(-Y[:, 0])
    Y, idx = Y[order], order
    for i in range(n):
        if not keep[i]:
            continue
        dominated = np.all(Y <= Y[i], axis=1) & np.any(Y < Y[i], axis=1)
        keep &= ~dominated
        keep[i] = True
    return idx[keep]

def hypervolume(front: np.ndarray, ref: np.ndarray) -> float:
    """Dominated hypervolume above a reference point, 2-D exact.

    The standard scalar summary of a front's quality. The reference point is a
    modelling choice that changes the ranking of fronts, so it must be fixed in
    advance and stated: usually the worst acceptable value on each objective.
    """
    f = front[np.argsort(-front[:, 0])]
    hv, prev_y = 0.0, ref[1]
    for x, y in f:
        if y > prev_y:
            hv += (x - ref[0]) * (y - prev_y)
            prev_y = y
    return float(hv)
```

Exact hypervolume is exponential in the number of objectives; beyond four, Monte Carlo estimation over the dominated region is the practical option and its sampling error must be reported alongside the estimate. Hypervolume's value as a reporting quantity is that it summarizes a campaign's progress without a weight vector: a programme whose front is advancing is improving whichever point is eventually selected, and that statement survives a later change of preferences in a way that a scalarized score does not.

The front's weakness is dimensionality. A design escapes domination by excelling on any single axis, so with a dozen objectives almost everything is non-dominated and the front stops discriminating. The usable compromise is to demote the objectives that have hard thresholds — minimum solubility, a safety margin, a genotoxicity flag — to constraints in a feasibility filter, and keep two to four genuine trade-offs as Pareto axes.

## Scalarization versus explicit front estimation

**Scalarization** reduces the problem to one objective: a weighted sum, a weighted product, Chebyshev scalarization (minimize the maximum weighted deviation from an ideal point), or a constrained formulation (maximize one subject to thresholds on the rest).

Weighted sums have a defect that matters in practice: they cannot reach concave regions of a Pareto front, whatever the weights. Biological objectives frequently have concave trade-offs — activity and specificity in nucleases, affinity and developability in antibodies — so the designs a weighted sum can find exclude part of the front by construction. Chebyshev scalarization reaches the whole front and is barely more complicated.

The deeper problem with scalarization is that the weights encode an exchange rate nobody can state. Asked how much activity is worth one unit of off-target risk, an experimentalist cannot answer, and the number a modeller picks determines the design.

**Explicit front estimation** returns the front and defers the choice. For a design problem this is almost always the right output, because the person who must choose can look at three designs and say which they want, and cannot state a weight vector. Multi-objective Bayesian optimization selects evaluations that most expand the dominated hypervolume, which targets the front directly: EHVI (expected hypervolume improvement), its batched variant qEHVI, qNEHVI for noisy observations, and ParEGO, which scalarizes with a weight vector resampled each round and so sweeps the front rather than committing to one exchange rate.

A generative alternative avoids the sweep. Multi-objective GFlowNets sample proportionally to a scalarized reward with the scalarization weights supplied as a conditioning input, so one trained model is a policy over preference vectors and the whole front is recovered by conditioning at sampling time rather than by retraining per weight.

```python
from botorch.acquisition.multi_objective import qExpectedHypervolumeImprovement
from botorch.utils.multi_objective.box_decompositions import NondominatedPartitioning
from botorch.sampling.normal import SobolQMCNormalSampler
import torch

def multi_objective_batch(model, Y_observed: torch.Tensor, candidates: torch.Tensor,
                          ref_point: list[float], q: int = 12):
    """qEHVI over a discrete candidate set: expand the front, do not pick a point.

    ref_point: the worst acceptable value per objective, fixed in advance.
    """
    part = NondominatedPartitioning(ref_point=torch.tensor(ref_point), Y=Y_observed)
    acqf = qExpectedHypervolumeImprovement(
        model=model, ref_point=ref_point, partitioning=part,
        sampler=SobolQMCNormalSampler(sample_shape=torch.Size([128])))
    with torch.no_grad():
        scores = acqf(candidates.unsqueeze(1))
    return torch.topk(scores, q).indices
```

## Conjunctive thresholds: the formulation that works

A third formulation deserves more weight than the literature gives it, because it has the strongest measured results in this field. Rather than optimizing a trade-off, specify a threshold per objective and select designs that exceed all of them.

The Fit4Function result (Ch. 431) is the measured case: 30,000 capsid variants selected as predicted to exceed the 50th percentile on all six traits, of which **88.4% met all six criteria**, against 2.6% in uniform sequence space and 7.0% in the production-fit space. Six individually moderate models composed into a precise joint filter.

Why this works, and when: the errors of the individual models are partly independent, so a false positive must survive several independent filters. The condition is that the thresholds are satisfiable jointly by a reasonable fraction of the space — if they are not, the conjunction returns nothing and the problem genuinely requires a trade-off.

```python
def conjunctive_screen(candidates, models, thresholds, return_margins=True):
    """Threshold conjunction over several predictors; selectivity from independence."""
    import numpy as np
    preds = {k: m.predict(candidates) for k, m in models.items()}
    ok = np.ones(len(candidates), dtype=bool)
    for k, t in thresholds.items():
        ok &= preds[k] >= t
    out = {"selected": np.where(ok)[0], "pass_rate": float(ok.mean())}
    if return_margins:
        # Min-margin ranks by the binding constraint, which is what the
        # conjunction selects on; a mean would hide a near-failure.
        M = np.stack([preds[k] - thresholds[k] for k in thresholds])
        out["min_margin"] = M.min(axis=0)
    return out
```

Ranking the survivors by *minimum* margin rather than by mean is the matching choice: a design that barely passes one threshold is at risk from that model's error, and the minimum margin is the design's distance from failure.

## Preference elicitation

When a trade-off is unavoidable, the weights must come from somewhere, and asking for them directly does not work. What does work is asking for comparisons.

**Pairwise comparison.** Show two designs with their objective values; ask which is preferred. A series of comparisons identifies a utility function — a Bradley-Terry or GP-based preference model over the objective space — without the expert ever stating a weight.

**Threshold elicitation.** Ask for the worst acceptable value on each objective. Experimentalists answer this readily ("below 60 °C melting temperature is useless to me"), it is more reliable than weight elicitation, and it feeds the conjunctive formulation directly.

**Front inspection.** Present the front, let the expert pick, and infer the implied weights for the next round. The simplest and the most common in practice.

```python
import numpy as np

def fit_preference_model(comparisons, Y):
    """Bradley-Terry over objective vectors: learn an implicit utility.

    comparisons: list of (winner_idx, loser_idx) over designs in Y.
    Returns weights w such that w . y approximates the expert's utility.
    """
    from scipy.optimize import minimize
    def nll(w):
        s = Y @ w
        return -sum(np.log(1.0 / (1.0 + np.exp(-(s[a] - s[b])))) for a, b in comparisons)
    w0 = np.ones(Y.shape[1]) / Y.shape[1]
    res = minimize(nll, w0, method="L-BFGS-B")
    return res.x / (np.abs(res.x).sum() + 1e-9)

def elicitation_queries(Y, front_idx, n=5, rng=None):
    """Select informative pairs: designs on the front that differ most in
    trade-off direction, which is where a preference is actually revealed."""
    rng = rng or np.random.default_rng(0)
    F = Y[front_idx]
    Fn = (F - F.min(0)) / (F.ptp(0) + 1e-9)
    pairs, used = [], set()
    d = np.linalg.norm(Fn[:, None] - Fn[None], axis=-1)
    for _ in range(n):
        i, j = np.unravel_index(np.argmax(d), d.shape)
        pairs.append((int(front_idx[i]), int(front_idx[j])))
        d[i, j] = d[j, i] = -1
    return pairs
```

## The objectives, by design domain

What a real specification contains, with the canonical chapter for each.

*Proteins and enzymes:* activity (Ch. 450), selectivity, thermostability, solubility and aggregation propensity, expression yield, immunogenicity (Ch. 435), and for therapeutics the developability panel — viscosity, polyreactivity, chemical liability motifs (deamidation, oxidation, isomerization sites).

*Guide RNAs:* on-target activity (Ch. 419), off-target burden (Ch. 420), the joint treatment of the two (Ch. 421), repair-outcome precision (Ch. 424), and for therapeutic programmes the absence of off-targets in cancer-associated genes.

*Capsids:* production fitness, target-tissue transduction, off-target-tissue detargeting, pre-existing-antibody evasion, cross-species transfer (Ch. 431, Ch. 432).

*Strains:* titer, rate, yield, genetic stability, product tolerance, and the cost per kilogram that integrates them (Ch. 452).

*Small molecules:* potency, selectivity, the ADMET panel, synthesizability (Track C, Track G).

Two properties of this list shape method choice. The objectives are measured by different assays at different costs and throughputs, so they are not all available for every design — which makes a complete Pareto front over all objectives unmeasurable and argues for staged filtering, cheap objectives first. And several are better specified as constraints than as objectives: nobody wants to maximize thermostability, they want it above a threshold.

## Staged filtering, which is what campaigns actually do

The practical architecture: order the objectives by the cost of evaluating them, apply the cheap ones as hard filters to a large candidate set, and reserve the expensive measurements for the survivors.

```python
def staged_filter(candidates, stages):
    """stages: ordered list of {'name', 'fn', 'threshold', 'cost_per_eval'}.

    Cheap exact filters first (motifs, GC, enumerated counts), then cheap
    learned models, then expensive assays. Report the funnel: the attrition
    per stage is the diagnostic that says whether the ordering was right.
    """
    funnel, current = [], list(candidates)
    for st in stages:
        before = len(current)
        scores = st["fn"](current)
        current = [c for c, s in zip(current, scores) if s >= st["threshold"]]
        funnel.append({"stage": st["name"], "in": before, "out": len(current),
                       "cost": before * st["cost_per_eval"]})
    return current, funnel
```

A funnel in which an expensive stage removes most candidates means the ordering is wrong — a cheap proxy for that stage should have been applied earlier. A funnel in which an early stage removes almost nothing means that filter is not doing work and its threshold is too loose. Reporting the funnel is how a campaign's design is audited, and it is cheap.
