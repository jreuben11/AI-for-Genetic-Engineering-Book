# Chapter 442 - Cell Fate and Differentiation

- [The landscape framing and what it buys](#the-landscape-framing-and-what-it-buys)
- [Reprogramming factor discovery](#reprogramming-factor-discovery)
- [In-silico design of differentiation protocols](#in-silico-design-of-differentiation-protocols)
- [Validating a predicted fate transition](#validating-a-predicted-fate-transition)
- [What would change this](#what-would-change-this)

Reprogramming one cell type into another is the most dramatic demonstrated capability in cellular engineering and one of the least computationally designed. Yamanaka's four factors, Wernig's conversion of fibroblasts to neurons, and the dozens of direct-conversion protocols that followed were found by candidate screening from TF expression data, not predicted. The computational question is whether factor sets can be designed rather than screened, and whether a predicted fate transition can be trusted enough to commit a wet-lab campaign to it.

## The landscape framing and what it buys

Waddington's epigenetic landscape — cell states as valleys in a potential surface, differentiation as descent, reprogramming as climbing between valleys — is the dominant metaphor and has a real mathematical content when taken seriously. A dynamical system ẋ = −∇U(x) + noise has attractors; cell types as attractor states (Ch. 6) implies that a cell type is defined by a self-sustaining regulatory configuration, not by a marker gene, and that a transition requires crossing a barrier rather than moving continuously.

The practical consequence is about transient versus sustained perturbation: converting a cell requires a perturbation large enough to cross the barrier, after which the new attractor sustains itself. That is why transient TF expression can produce a stable conversion, and why the required dose and duration are properties of the barrier rather than of the target state.

Fitting a landscape to data is possible in low dimensions. Several methods construct a potential from single-cell data by estimating a drift field (from RNA velocity, from pseudotime, or from a trained flow model) and integrating it; the integration requires the field to be a gradient, which a real regulatory system is not, so the resulting "potential" is an approximation whose error is the non-gradient (curl) component. Reporting that component is the honest diagnostic and is rarely done.

```python
import numpy as np

def helmholtz_split(drift, coords, k=30):
    """Decompose an estimated drift field into gradient and rotational parts.

    A landscape picture is only valid where the rotational part is small.
    drift: (n_cells, d) estimated velocity in a reduced space
    coords: (n_cells, d) cell positions in the same space
    Returns the fraction of field energy that is NOT gradient-like, estimated
    by how well the local field is explained by a fitted scalar potential.
    """
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k).fit(coords)
    _, idx = nn.kneighbors(coords)
    # Fit a local scalar field phi whose gradient best matches the drift,
    # by least squares on first differences within each neighbourhood.
    resid, total = 0.0, 0.0
    phi = np.zeros(len(coords))
    for i, nb in enumerate(idx):
        d = coords[nb] - coords[i]
        v = drift[nb] - drift[i]
        # local gradient of a quadratic phi: solve for g in d @ g ~ projected drift
        g, *_ = np.linalg.lstsq(d, (d * drift[nb]).sum(1), rcond=None)
        pred = d @ g
        resid += float(((d * drift[nb]).sum(1) - pred) ** 2 @ np.ones(len(nb)))
        total += float((((d * drift[nb]).sum(1)) ** 2).sum())
    return {"non_gradient_fraction": resid / (total + 1e-12)}
```

## Reprogramming factor discovery

Three computational approaches, with different evidence bases.

**Differential TF expression.** Rank transcription factors by their differential expression between source and target cell type, weighted by specificity. This is essentially how the original factor sets were found and remains the strongest baseline. Mogrify formalized it, combining differential expression with network influence computed over a regulatory network, and published predicted factor sets for many source-target pairs with some experimental validation.

**Network influence and control theory.** Treat the GRN as a controllable system and ask which minimal node set drives the system from one attractor to another. The framing is attractive and the inputs are the problem: the result depends entirely on the inferred network, which Ch. 441 establishes is unreliable, and the control-theoretic answer is sensitive to edges the network gets wrong.

**Perturbation-model-based search.** Use a perturbation-response model (Ch. 438) to search over factor combinations for the set whose predicted response moves the cell furthest toward the target state. This is the formulation that would scale, and it inherits the benchmark findings of Ch. 439 — combinatorial perturbation effects are non-additive and poorly predicted, and the factor sets that matter are combinations of three to six TFs, well outside the regime where models are validated.

```python
import numpy as np
from itertools import combinations

def rank_reprogramming_factors(src_expr, tgt_expr, tf_list, gene_names,
                               network_influence=None, top=40):
    """Differential-expression baseline with optional network weighting."""
    s = dict(zip(gene_names, src_expr))
    t = dict(zip(gene_names, tgt_expr))
    rows = []
    for tf in tf_list:
        if tf not in s:
            continue
        lfc = np.log2((t[tf] + 1e-3) / (s[tf] + 1e-3))
        # Specificity: a TF high in the target and low elsewhere is a better bet
        # than one high everywhere.
        infl = 1.0 if network_influence is None else network_influence.get(tf, 1.0)
        rows.append({"tf": tf, "lfc": float(lfc), "target_expr": float(t[tf]),
                     "score": float(lfc * np.log1p(t[tf]) * infl)})
    return sorted(rows, key=lambda r: -r["score"])[:top]

def search_factor_sets(candidates, predict_state, target_state, k_range=(2, 5), beam=50):
    """Beam search over factor combinations under a perturbation-response model.

    predict_state(set) -> predicted expression profile after overexpressing `set`.
    Scored by cosine similarity to the target profile; beam search because the
    combinatorial space is large and the model is expensive.
    """
    def score(fs):
        p = predict_state(fs)
        return float(p @ target_state /
                     (np.linalg.norm(p) * np.linalg.norm(target_state) + 1e-9))
    frontier = [((c,), score((c,))) for c in candidates]
    frontier.sort(key=lambda x: -x[1]); frontier = frontier[:beam]
    best = list(frontier)
    for k in range(k_range[0] + 1, k_range[1] + 1):
        nxt = []
        for fs, _ in frontier:
            for c in candidates:
                if c in fs:
                    continue
                new = tuple(sorted(fs + (c,)))
                nxt.append((new, score(new)))
        nxt = sorted(set(nxt), key=lambda x: -x[1])[:beam]
        best.extend(nxt); frontier = nxt
    return sorted(best, key=lambda x: -x[1])
```

## In-silico design of differentiation protocols

A differentiation protocol is a schedule: which signalling molecules, at what concentration, for how long, in what order. The design space is combinatorial over a continuous and sequential domain, which makes it a sequential-decision problem rather than a one-shot design problem — and therefore a natural target for reinforcement learning or Bayesian optimization over schedules (Ch. 454, Ch. 457), with the caveat that each trajectory evaluation takes days to weeks of culture.

The honest state: schedule optimization by active learning over small parameter sets has been demonstrated for specific differentiations, with gains in yield and purity. Protocol design from a predictive model of developmental dynamics has not, because the model does not exist at the needed fidelity (Ch. 443).

## Validating a predicted fate transition

This is where most computational claims in this area fail, and the criteria are well established in the experimental literature.

**Marker expression is insufficient.** A converted cell expressing target markers may be a partially reprogrammed intermediate; marker panels were the basis of several conversion claims that did not replicate.

**Transcriptome-wide similarity to the authentic cell type**, measured against a primary reference rather than a cultured one, and reported as a distance, not as a correlation — the delta-gap logic of Ch. 439 applies here too, since any two human cell types correlate highly in raw expression.

**Chromatin state.** Reprogramming must remodel accessibility and the source cell type's enhancer landscape; residual source-type accessibility is the signature of incomplete conversion and is detectable by ATAC-seq when expression looks converted.

**Function.** The decisive evidence: does the cell do what the target cell type does — fire action potentials, secrete insulin in response to glucose, engraft. Functional assays are the criterion that separates replicated conversions from unreplicated ones.

**Stability.** Does the state persist after the inducing factors are withdrawn. Under the attractor framing this is the question of whether the new state is actually an attractor or is being held by the perturbation.

```python
def conversion_metrics(converted, target_primary, source_primary, hvg_idx,
                       atac_converted=None, atac_source=None):
    """Quantitative conversion assessment beyond marker panels."""
    import numpy as np
    def dist(a, b):
        a, b = a[hvg_idx], b[hvg_idx]
        return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-9))
    out = {
        "rel_distance_to_target": dist(converted, target_primary),
        "rel_distance_to_source": dist(converted, source_primary),
    }
    # The informative quantity: distance to target relative to the
    # source-to-target distance. 0 = fully converted, 1 = unchanged.
    st = dist(source_primary, target_primary)
    out["fractional_conversion"] = 1.0 - out["rel_distance_to_target"] / (st + 1e-9)
    if atac_converted is not None:
        shared = (atac_converted > 0) & (atac_source > 0)
        out["residual_source_accessibility"] = float(shared.mean())
    return out
```

## What would change this

Factor-set design is bounded by the same thing as every other task in Part LV: no model predicts the effect of a combination of overexpressed transcription factors in a cell type it has not seen. The data that would change it are combinatorial TF-overexpression screens with transcriptional readout at scale — the ORF analogue of Perturb-seq — in several cell contexts. Those screens exist at small scale and are technically harder than knockdown screens, because overexpression constructs are large, their expression level is uncontrolled, and the relevant combinations are triples and quadruples. Until they exist, reprogramming factor discovery remains a well-informed screen rather than a design.
