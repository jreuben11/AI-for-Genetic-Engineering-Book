# Chapter 255 - Network Inference from Data

- [What the data can identify](#what-the-data-can-identify)
- [Method families](#method-families)
- [The benchmark results](#the-benchmark-results)
- [Evaluation](#evaluation)
- [When inference is worth doing](#when-inference-is-worth-doing)

The task: given expression measurements, output a ranked list of directed regulatory edges. Several hundred methods exist. The benchmark results are consistent and unflattering, and understanding why is more useful than learning the methods.

## What the data can identify

**Observational steady-state data.** With samples drawn from one steady state, the joint distribution over genes identifies conditional independences and therefore, at best, a Markov equivalence class of DAGs — a set of graphs sharing skeleton and v-structures, within which edge directions are indistinguishable. Three structural problems compound this:

- Regulatory networks contain cycles. Feedback is the mechanism of most interesting behaviour (Ch. 252), and DAG-based methods cannot represent it.
- Two targets of a common regulator are correlated whether or not either regulates the other, and conditioning on the regulator requires having measured it and having it be the right node, not a proxy.
- Expression counts are compositional (Ch. 12). Library-size normalization induces negative dependence among genes, and cell-size or cell-cycle variation induces positive dependence across most of the transcriptome. A substantial fraction of the strongest correlations in any scRNA-seq dataset is technical.

**Time-course data.** Temporal ordering breaks direction symmetry in principle, via Granger-style arguments. In practice the sampling interval is almost always long relative to regulatory timescales, which makes the lagged dependence structure uninformative, and the number of time points is small relative to the number of parameters. Pseudotime (Ch. 65) is not time: it is a monotone reparameterization inferred from the same expression data, so a method using pseudotime-ordered single cells is using a derived quantity whose errors correlate with the signal it is meant to resolve.

**Interventional data.** A perturbation of gene $X$ followed by measurement identifies $X$'s causal descendants directly, which is a qualitatively stronger signal. Perturb-seq (Ch. 8) provides this at scale. The limits are that knockdown effects propagate, so descendants include indirect ones; that compensation and buffering hide direct effects; and that only perturbed genes get a causal column, so the network is identified only out of the perturbed set.

## Method families

**Correlation and partial correlation** (PPCOR, GeneNet). Undirected. Partial correlation controls for the measured genes and therefore inverts a covariance matrix that is rank-deficient when samples are fewer than genes, requiring shrinkage or graphical lasso regularization.

**Information-theoretic.** ARACNe estimates pairwise mutual information and prunes indirect edges with the data-processing inequality; CLR normalizes MI against the background distribution per gene; MRNET uses maximum-relevance/minimum-redundancy feature selection. PIDC applies partial information decomposition to triplets, separating unique from redundant and synergistic contributions, and is one of the stronger performers on single-cell data.

**Regression and tree ensembles.** GENIE3 fits, for each target gene, a random forest predicting it from all candidate regulators and ranks edges by feature importance; GRNBoost2 replaces the forest with gradient boosting for speed (the `arboreto` implementation parallelizes this with Dask). TIGRESS uses stability selection over LASSO. This family decomposes the global problem into $p$ independent regressions, which makes it embarrassingly parallel and also means it has no mechanism to enforce global consistency.

**Dynamical.** Inferelator, SCODE, SINCERITIES, GRISLI and SINGE fit linear or nonlinear ODEs, or lagged dependence, over pseudotemporally ordered cells. They impose dynamics, which is the right prior, and they depend on pseudotime, which is the weak input.

**Bayesian networks and causal structure learning.** PC and GES search over DAGs by conditional-independence testing or score maximization. NOTEARS recast structure learning as continuous optimization with the smooth acyclicity constraint $\mathrm{tr}(e^{W \circ W}) - d = 0$, which made gradient-based DAG learning possible and spawned a large literature. That literature has a documented evaluation problem: on standard simulated benchmarks, much of the reported performance is attributable to *varsortability* — in additive-noise simulations the marginal variance of a variable tends to increase along the causal order, so ordering variables by variance alone recovers the ground-truth order, and simply standardizing the data removes most of the apparent advantage (Reisach et al., *NeurIPS* 2021). Any continuous DAG-learning result on simulated data should report performance after standardization and against a sort-by-variance baseline.

**Interventional methods.** DCDI, IGSP and interventional variants of NOTEARS incorporate known interventions. Invariant causal prediction identifies the direct causes of a target as the variable set whose conditional distribution of the target is invariant across environments, with the useful property that it returns a confidence set and remains valid under hidden confounding, at the cost of returning the empty set when no invariance is detected.

**Deep generative and foundation-model approaches.** DeepSEM and successors learn a structural equation model with a VAE; attention maps from single-cell foundation models have been proposed as regulatory evidence. The latter claim requires care: attention weights are not causal quantities, and a model trained to reconstruct expression has every reason to attend to co-expressed genes.

## The benchmark results

**DREAM5** (Marbach et al.) evaluated 35 methods on *in silico*, *E. coli* and *S. cerevisiae* data. Findings that have held up: the community prediction formed by integrating methods outperformed every individual method; regression-based methods, GENIE3 foremost, were the best single family; performance was good on *in silico* and acceptable on *E. coli* but close to uninformative on yeast; and method rankings were not stable across the three datasets, so no method family dominated.

**BEELINE** (Pratapa et al., *Nature Methods* 2020) benchmarked 12 methods on over 400 simulated datasets from six synthetic networks and four curated Boolean models, plus five experimental scRNA-seq datasets. The reported results:

- On synthetic networks, 10 of 12 methods exceeded an AUPRC ratio of 2.0 relative to random on the simplest (linear) topology; **no method reached 2.0 on the trifurcating network**.
- On curated Boolean models, only four methods exceeded a ratio of 1 on the mCAD model, and SINCERITIES, SCRIBE and SINGE performed close to random on all four.
- On experimental data evaluated against cell-type-specific ChIP-seq networks, most methods' early precision ratio was near 1 — that is, random — and **no method exceeded 1.5**.
- Stability was poor: median Jaccard index of top-ranked edges across runs was 0.28–0.35 for the least stable methods and reached 0.62 for PPCOR and PIDC.
- Ensembling method outputs did not systematically beat the best single method per dataset.
- Methods not requiring pseudotime (GENIE3, GRNBoost2, PIDC) performed best on curated models, and shuffling pseudotime degraded the methods that use it.

**CausalBench** extended the comparison to large-scale interventional Perturb-seq data and reported a result in the same direction: current methods extract limited additional signal from interventional data relative to simple baselines, and performance does not improve as sharply with more interventional samples as the methods' motivation predicts.

The composite reading: on simulated data from the generative model a method assumes, that method does well. On real data evaluated against independent ground truth, the field's best methods are close to a correlation baseline, and the honest performance statement for a new method is its margin over GENIE3 and over plain correlation on the same split, not its absolute AUPRC.

## Evaluation

The ground truth problem is the largest confound. ChIP-seq networks certify binding, not regulation; a method that correctly recovers regulation will be scored wrong wherever binding and regulation diverge, which is often. Perturbation-derived ground truth certifies causal effect, including indirect. Curated regulons certify what has been published.

Minimum evaluation protocol:

1. **Early precision** at a cutoff equal to the number of edges in the ground truth, reported as a ratio to a random predictor with the same number of predicted edges, because AUPRC on a graph with density below 1% is dominated by the tail.
2. **A degree-matched random baseline**, not uniform random. Ground-truth networks have hub TFs; a predictor that ranks edges by target degree alone scores well against uniform random and has learned nothing.
3. **A correlation baseline and GENIE3**, run on the identical input and split.
4. **Stability** across bootstrap resamples or random seeds, reported as Jaccard overlap of top-$k$ edges.
5. **Restriction of the candidate regulator set to annotated TFs** if the method does this, applied identically to the baselines — this restriction alone accounts for a large share of apparent performance.

```python
import numpy as np
import pandas as pd
from arboreto.algo import grnboost2

def early_precision_ratio(pred_edges, true_edges, n_genes, k=None):
    """EPR: precision in the top-k predictions divided by the expected precision
    of a random predictor. pred_edges: list of (tf, target) in rank order."""
    true = set(true_edges)
    k = k or len(true)
    top = pred_edges[:k]
    hits = sum(1 for e in top if e in true)
    precision = hits / max(k, 1)
    possible = n_genes * (n_genes - 1)
    return precision / (len(true) / possible)

def degree_matched_null(true_edges, n_rep=100, seed=0):
    """Rank edges by target in-degree in the ground truth: the baseline a hub-aware
    predictor achieves with no expression information at all."""
    rng = np.random.default_rng(seed)
    indeg = pd.Series([t for _, t in true_edges]).value_counts()
    outdeg = pd.Series([s for s, _ in true_edges]).value_counts()
    scores = {(s, t): outdeg.get(s, 0) * indeg.get(t, 0)
              for s in outdeg.index for t in indeg.index if s != t}
    return [e for e, _ in sorted(scores.items(), key=lambda kv: -kv[1])]

# expr: cells x genes DataFrame; tf_names: list of annotated regulators
# net = grnboost2(expression_data=expr, tf_names=tf_names, seed=0)
# pred = list(net[["TF", "target"]].itertuples(index=False, name=None))
# print("GRNBoost2 EPR:", early_precision_ratio(pred, truth, expr.shape[1]))
# print("hub baseline EPR:", early_precision_ratio(degree_matched_null(truth),
#                                                  truth, expr.shape[1]))
```

If the hub baseline's EPR is within noise of the method's, the method has recovered the ground truth's degree distribution and not its edges.

## When inference is worth doing

Network inference earns its place in three settings, and not as a general-purpose map-making exercise.

**Hypothesis generation with downstream validation.** A ranked edge list that feeds a targeted perturbation experiment is useful at EPR well below 1.5, because the alternative is an unranked list. State the expected hit rate honestly.

**Differential network analysis.** Comparing networks inferred identically from two conditions is more robust than either network alone, because shared biases cancel. The inference errors that are condition-independent drop out of the difference.

**Inference with strong interventional data on a restricted gene set.** A genome-scale Perturb-seq screen over a few hundred regulators, analysed with methods that use the interventions, identifies direct effects within that set with real precision. This is the regime where the problem is well-posed.

What is not worth doing: inferring a genome-wide regulatory network from observational bulk or single-cell expression and treating the result as a mechanistic model, or feeding such a network into a downstream analysis whose conclusions depend on its edges being correct. The knowledge graphs of Ch. 256 are a better substrate for that purpose, because their edges at least carry provenance.
