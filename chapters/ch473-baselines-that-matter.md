# Chapter 473 - Baselines That Matter

- [The catalogue](#the-catalogue)
- [The measured cases](#the-measured-cases)
- [Why baselines win](#why-baselines-win)
- [The obligation](#the-obligation)

The most reproducible empirical finding in computational biology is that trivial baselines are competitive with published deep-learning models, in domain after domain, whenever someone implements the baselines carefully. This chapter catalogues the baselines, states the measured cases, and argues that reporting them is an obligation rather than a courtesy.

## The catalogue

**Nearest neighbour.** For each test example, find the most similar training example and copy its label. Similarity by sequence identity, by *k*-mer profile, by embedding distance, or by structural alignment. This is the no-model leak rule of Ch. 14 and the single most diagnostic baseline in the field: if it matches a published model, the benchmark measures retrieval.

**Mean or constant prediction.** Predict the training mean for every test point. Trivially weak in general, and the decisive baseline in effect-space tasks: predicting the mean training delta for every unseen perturbation achieves delta Pearson 0.267 on the Replogle K562 screen against GEARS's 0.076 (Ch. 439).

**PCA / linear model.** Project to a handful of principal components and fit a linear head, or fit a linear model on the raw features. The single-PCA control for single-cell foundation models, and the linear additive model for perturbation and for strain design, fall here.

**k-mer features plus gradient boosting.** For any sequence task, count *k*-mers and fit a tree ensemble. This is a strong baseline because it captures composition and local motif content, which is a large share of what sequence models learn, and it trains in seconds.

**Non-learned biophysical scores.** Domain-specific closed-form scores: the MIT/Hsu-Zhang position-weighted mismatch score and CFD for CRISPR off-targets; nucleotide-composition and folding free energy for guide activity; microhomology enumeration for repair outcomes; Hamming and alignment-derived counts for off-target burden; thermodynamic max-min driving force for pathway feasibility; molecular weight, logP and ligand efficiency for compound ranking.

**Free alignment statistics.** Quantities a pipeline already computes as a by-product. Counting enumerated near-match genomic sites predicts per-guide off-target burden at Spearman ρ = 0.964 [0.79, 1.00], and counting mismatch ≤ 3 sites at 0.939 [0.69, 1.00], against an audited trained pair-level oracle's 0.018 [−0.80, 0.66] (Ch. 423).

**Positional and structural confounds.** Whatever non-biological property correlates with the label. Gene position alone outperformed every language model compared on bacterial operon benchmarks, and intergenic distance matched or beat most published DNA language models on most eukaryotic long-range tasks (Ch. 14).

**Retrieval over measured outcomes.** For perturbation and design tasks, predict by averaging the measured responses of the nearest measured perturbations. Methods built on this alone report state-of-the-art results on unseen perturbations, cross-context transfer and zero-shot cell lines (Ch. 439).

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV

def kmer_counts(seqs, k=4, alphabet="ACGT"):
    """k-mer composition features: the baseline every sequence model must beat."""
    from itertools import product
    idx = {"".join(p): i for i, p in enumerate(product(alphabet, repeat=k))}
    X = np.zeros((len(seqs), len(idx)), dtype=np.float32)
    for r, s in enumerate(seqs):
        for i in range(len(s) - k + 1):
            j = idx.get(s[i:i + k])
            if j is not None:
                X[r, j] += 1.0
    return X / np.maximum(X.sum(1, keepdims=True), 1.0)

def baseline_panel(train_seqs, train_y, test_seqs, test_y, groups=None,
                   embeddings=None, domain_score=None):
    """Run the panel. Every row is cheap; omitting them is the omission."""
    res = {}
    res["constant_mean"] = float(np.corrcoef(
        np.full_like(test_y, train_y.mean()), test_y)[0, 1]) if test_y.std() else np.nan

    Xtr, Xte = kmer_counts(train_seqs), kmer_counts(test_seqs)
    gb = HistGradientBoostingRegressor(max_depth=6, random_state=0).fit(Xtr, train_y)
    res["kmer_gbt"] = float(np.corrcoef(gb.predict(Xte), test_y)[0, 1])

    lin = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(Xtr, train_y)
    res["kmer_ridge"] = float(np.corrcoef(lin.predict(Xte), test_y)[0, 1])

    # Nearest neighbour by k-mer cosine similarity.
    A = Xtr / (np.linalg.norm(Xtr, axis=1, keepdims=True) + 1e-9)
    B = Xte / (np.linalg.norm(Xte, axis=1, keepdims=True) + 1e-9)
    nn = train_y[np.argmax(B @ A.T, axis=1)]
    res["nearest_neighbour"] = float(np.corrcoef(nn, test_y)[0, 1])

    if embeddings is not None:
        Etr, Ete = embeddings
        p = PCA(n_components=1).fit(Etr)
        r1 = RidgeCV().fit(p.transform(Etr), train_y)
        res["single_pca"] = float(np.corrcoef(r1.predict(p.transform(Ete)), test_y)[0, 1])

    if domain_score is not None:
        res["domain_score"] = float(np.corrcoef(
            np.array([domain_score(s) for s in test_seqs]), test_y)[0, 1])
    return res
```

## The measured cases

Collected from across this book, because the pattern is the point.

| Domain | Model result | Baseline result | Chapter |
|---|---|---|---|
| CRISPR per-guide off-target burden | trained oracle ρ = 0.018 | enumerated site count ρ = 0.964 | Ch. 423 |
| CRISPR per-site off-target, pooled AUC | 181-feature oracle 0.762 | MIT/Hsu-Zhang (2013) 0.783 | Ch. 423 |
| Perturbation response, delta Pearson | GEARS 0.076 | mean training delta 0.267 | Ch. 439 |
| scFM zero-shot embeddings | at or below baseline | HVG + PCA | Ch. 437 |
| Unseen-cell perturbation generalization | deep models | linear additive in the top group | Ch. 439 |
| Bacterial operon prediction | every LM compared | gene position alone | Ch. 14 |
| Eukaryotic long-range DNA tasks | most published DNA LMs | intergenic distance | Ch. 14 |
| DNA benchmark tasks (24 of 86) | best published score | a no-model leak rule exceeded it | Ch. 14 |

The cases are not failures of deep learning as such. In several of them the deep model retains a genuine advantage on a narrower quantity — the audited CRISPR oracle beats MIT/Hsu-Zhang on *within-guide* site ranking (AUC 0.826 vs 0.800), which is the regime a triage tool operates in — and in others, such as the Genomic Benchmarks tasks, most of the reported improvement does clear the leak rule (Ch. 14). What the cases establish is that the advantage is specific and must be located, and that it is routinely claimed where it does not exist.

## Why baselines win

Four mechanisms, each with a remedy.

**Leakage.** The model memorizes training examples that recur in the test set, so the baseline that exploits the same leakage matches it. Remedy: grouped splits (Ch. 14).

**The metric is dominated by something trivial.** A global correlation dominated by the unperturbed baseline, an AUROC at 1% prevalence. Remedy: the metric that matches the decision (Ch. 439).

**The signal is genuinely low-dimensional.** Per-guide off-target burden is a count of near-matches; the mean perturbation response is shared across perturbations. A flexible model cannot beat a sufficient statistic. Remedy: none needed — use the statistic.

**Label noise caps everything.** Where replicate correlation is 0.6, no model exceeds 0.6, and a linear model reaches it. Remedy: measure the ceiling and report performance against it (Ch. 15).

The third and fourth are not problems. They are findings, and a paper that reports "the free statistic is sufficient" has contributed more than one reporting a model that matches it.

## The obligation

Three concrete requirements, each cheap.

**Report the panel.** The code above runs in minutes on any sequence task. A paper that does not report nearest neighbour, a linear model and the domain score has not established that its model learned anything.

**Implement the baselines as carefully as the method.** A baseline the authors tuned for an afternoon against a method they tuned for a year is not a comparison. Where a published baseline implementation exists, use it; where tuning is needed, tune both with the same budget and say what the budget was.

**Report where the advantage is, not that there is one.** Stratify: by effect size, by within- versus between-unit, by subset. The CRISPR oracle's advantage is real and confined to within-guide ranking; saying so is more useful than either "deep learning works" or "deep learning fails".

```python
def locate_advantage(model_pred, baseline_pred, y, strata: dict):
    """Where does the model beat the baseline? Stratified, not aggregate."""
    import numpy as np
    def rho(a, b):
        return float(np.corrcoef(np.argsort(np.argsort(a)),
                                 np.argsort(np.argsort(b)))[0, 1])
    out = {"overall": {"model": rho(model_pred, y), "baseline": rho(baseline_pred, y)}}
    for name, mask in strata.items():
        if mask.sum() < 10:
            continue
        out[name] = {"n": int(mask.sum()),
                     "model": rho(model_pred[mask], y[mask]),
                     "baseline": rho(baseline_pred[mask], y[mask])}
        out[name]["advantage"] = out[name]["model"] - out[name]["baseline"]
    return out
```

A model whose advantage appears in no stratum but appears overall is exploiting between-stratum structure — which is Simpson's paradox, and which was measured in the CRISPR case, where a guide-disjoint pooled Pearson *R* of 0.464 exceeded the within-assay *R* of every constituent assay, the largest being 0.104 (Ch. 421). A pooled correlation that exceeds every constituent correlation should be read as a warning rather than as a result.
