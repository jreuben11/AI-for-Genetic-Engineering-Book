# Chapter 441 - Gene Regulatory Network Inference

- [What the task is, precisely](#what-the-task-is-precisely)
- [Method families](#method-families)
- [Benchmark pitfalls](#benchmark-pitfalls)
- [The gap between inferred and mechanistic networks](#the-gap-between-inferred-and-mechanistic-networks)
- [What to use it for](#what-to-use-it-for)

A gene regulatory network is a directed graph whose edges assert that one gene's product controls another's transcription. Inferring it from expression data is one of the oldest problems in computational biology and one of the least resolved: methods have improved, benchmarks have improved faster, and the gap between an inferred network and a mechanistic one has remained.

## What the task is, precisely

Three distinct questions get called GRN inference.

**Association.** Which gene pairs covary. Answerable from observational data, and the answer is a correlation structure, not a network.

**Direction and mediation.** Which gene's change precedes or causes another's. Requires interventions, time resolution, or strong assumptions.

**Mechanism.** Which transcription factor binds which cis-regulatory element to effect the change. Requires binding and accessibility data, and is a different measurement problem (Ch. 3).

Most published GRN methods answer the first and are evaluated against databases that encode the third. That mismatch accounts for much of the apparent difficulty.

## Method families

**Correlation and mutual information.** The first generation: compute pairwise association, prune indirect edges. ARACNe applies the data processing inequality — in a triangle, remove the weakest edge, on the reasoning that it is indirect. CLR normalizes mutual information against the background distribution per gene. GENIE3 and GRNBoost2 cast it as regression: for each target gene, fit a tree ensemble predicting it from all other genes, and read edge weights from feature importances. GRNBoost2's speed and GENIE3's benchmark performance made them the baselines that have proved hardest to beat.

```python
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from joblib import Parallel, delayed

def genie3(expr: np.ndarray, gene_names, regulators=None, n_jobs=8, n_trees=300):
    """Per-target tree-ensemble regression; feature importance as edge weight.

    expr: (n_cells, n_genes), log-normalised. `regulators` restricts the
    predictor set to e.g. annotated transcription factors, which both speeds
    the fit and removes most spurious target-target edges.
    """
    G = expr.shape[1]
    reg_idx = np.arange(G) if regulators is None else np.array(
        [gene_names.index(r) for r in regulators if r in gene_names])

    def one_target(j):
        pred = reg_idx[reg_idx != j]
        if pred.size == 0:
            return j, np.zeros(G)
        m = ExtraTreesRegressor(n_estimators=n_trees, max_features="sqrt",
                                random_state=0).fit(expr[:, pred], expr[:, j])
        w = np.zeros(G); w[pred] = m.feature_importances_
        return j, w

    out = Parallel(n_jobs=n_jobs)(delayed(one_target)(j) for j in range(G))
    W = np.zeros((G, G))
    for j, w in out:
        W[:, j] = w                                   # W[i, j]: i regulates j
    return W

def rank_edges(W, gene_names, top_k=100_000):
    i, j = np.unravel_index(np.argsort(-W, axis=None)[:top_k], W.shape)
    return [(gene_names[a], gene_names[b], float(W[a, b])) for a, b in zip(i, j)]
```

**Single-cell-specific methods.** SCENIC couples GENIE3/GRNBoost2 co-expression modules with cis-regulatory motif enrichment (RcisTarget), keeping only modules whose target genes are enriched for the regulator's binding motif, and scores per-cell regulon activity (AUCell). The motif-pruning step is what makes SCENIC more than a co-expression method: it imposes a mechanistic filter the expression data cannot supply. SCENIC+ extends this to joint scRNA/scATAC data, which brings in the accessibility evidence directly.

**Causal inference from interventions.** With perturbation data (Ch. 440), the direction question becomes answerable: if knocking down A changes B and knocking down B does not change A, the edge is directed. Methods in this family range from differential-expression-based edge calling to full causal-discovery algorithms (GIES, and interventional extensions of PC/FCI) that use intervention targets to orient edges. The theoretical gain over observational discovery is large and the practical gain is limited by screen power — most perturbations produce few confidently differentially expressed genes at genome-scale screen depth.

**Dynamical and ODE-based models.** Treating expression as a dynamical system ẋ = f(x, θ) and inferring a sparse interaction matrix. SCODE, dynGENIE3 and RNA-velocity-informed methods use pseudotime or spliced/unspliced ratios as a time proxy. The assumptions are strong — a shared trajectory, a correct velocity estimate — and RNA velocity's own reliability is contested, so conclusions inherit that uncertainty.

**Deep and attention-based methods.** Graph neural networks and attention over gene tokens (including the attention maps of single-cell foundation models, Ch. 437) have been proposed as GRN inference. Attention weights are not edges: they are a model's internal routing, optimized for a reconstruction objective, and their correspondence to regulation is an empirical claim that requires its own validation. Attribution-based diagnostics (Ch. 477) are the appropriate test and generally show weaker correspondence than the proposals assume.

## Benchmark pitfalls

The evaluation literature here is as important as the method literature, and the pitfalls are specific.

**The gold standard is not a gold standard.** Benchmarks score against curated databases (RegulonDB and DREAM5 for bacteria; TRRUST, DoRothEA, ChIP-Atlas for human), which are incomplete, biased toward well-studied regulators, and partly derived from the same expression data being used for inference. A method that recovers database edges may be recovering the literature's attention distribution.

**ChIP-seq binding is not regulation.** A bound site is necessary and not sufficient; the majority of TF binding events have no detectable transcriptional effect when tested. Scoring inferred networks against binding data penalizes methods for not predicting non-functional binding.

**Hub bias.** Both databases and co-expression methods concentrate edges on hubs. A method that predicts "everything is regulated by the top 50 TFs" scores well on AUPRC against a hub-heavy gold standard while encoding no specific knowledge. The control is to evaluate within-degree-stratified precision.

**Prevalence.** The edge set is sparse — a few tens of thousands of true edges among ~4 × 10⁸ ordered pairs — so AUROC is near-uninformative and AUPRC must be reported against the stated prevalence, as in Ch. 420's analogous case.

**BEELINE's finding.** The systematic evaluation by Pratapa et al. (*Nature Methods* 2020) across twelve methods on curated and synthetic single-cell data found that method performance was modest in absolute terms, inconsistent across datasets, and that simple methods were competitive — the same shape of result as Ch. 439's, arrived at independently and earlier.

```python
import numpy as np

def stratified_precision(pred_edges, true_edges, degrees, n_bins=5, k=10_000):
    """AUPRC-style precision stratified by target degree, to expose hub bias.

    A method whose precision comes entirely from high-degree targets has
    learned the degree distribution, not the regulation.
    """
    true = set(true_edges)
    top = pred_edges[:k]
    d = np.array([degrees.get(t, 0) for _, t, _ in top])
    edges_bins = np.quantile(d, np.linspace(0, 1, n_bins + 1))
    out = []
    for b in range(n_bins):
        sel = [e for e, dd in zip(top, d)
               if edges_bins[b] <= dd <= edges_bins[b + 1]]
        if not sel:
            continue
        hits = sum((s, t) in true for s, t, _ in sel)
        out.append({"degree_bin": b, "n": len(sel), "precision": hits / len(sel)})
    return out
```

## The gap between inferred and mechanistic networks

Three reasons the gap persists, each structural rather than methodological.

**Observational data underdetermine direction.** Expression covariance is consistent with many causal graphs; without interventions the equivalence class is large, and with the number of interventions a realistic screen provides it remains large (Ch. 478).

**Regulation is not pairwise.** A promoter integrates multiple TFs non-additively, with cofactors, chromatin context and 3D contacts. A pairwise edge list cannot represent an AND gate, and the cis-regulatory models of Track A — which predict expression from sequence and accessibility — represent the logic that a GRN edge list abstracts away. A sequence-to-expression model is a better mechanistic object than a network, and a worse communicable one.

**Networks are context-specific.** The same genes wire differently across cell types and states, so a single network inferred from a mixed population is an average over several, and a network inferred from one cell type does not transfer.

## What to use it for

GRN inference is useful for hypothesis generation and for coarse structure: identifying candidate master regulators of a cell state (which is what SCENIC's regulon activity delivers, and what reprogramming-factor discovery in Ch. 442 consumes), and summarizing a dataset's regulatory organization for human inspection. It is not reliable as a mechanistic model for intervention design — the perturbation-prediction models of Ch. 438 outperform GRN-based prediction, and both underperform the baselines of Ch. 439.

When a published network is the basis of a claim, the questions are: what data, observational or interventional; what gold standard, and does it come from the same literature; what is the AUPRC at the stated prevalence; is precision stratified by degree; and is the network cell-type specific or pooled.
