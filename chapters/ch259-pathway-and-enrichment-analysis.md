# Chapter 259 - Pathway and Enrichment Analysis

- [Over-representation analysis](#over-representation-analysis)
- [GSEA and threshold-free methods](#gsea-and-threshold-free-methods)
- [Topology-aware methods](#topology-aware-methods)
- [Gene-set sources and their problems](#gene-set-sources-and-their-problems)
- [What an enrichment result supports](#what-an-enrichment-result-supports)

Enrichment analysis converts a gene list or a ranked gene vector into statements about pathways. It is run on nearly every omics dataset produced, and it is run incorrectly on most of them. A survey of 186 open-access articles comprising 235 analyses found that 95% of over-representation analyses did not use or describe an appropriate background gene list — only 8 of 197 (4.1%) did — that 43% of analyses applied no multiple-testing correction, that 11 analyses drew conclusions with no statistical test at all, and that only 35 analyses (15%) avoided every one of these problems (Wijesooriya et al., *PLoS Computational Biology* 2022). The methods are not hard; the defaults are wrong.

## Over-representation analysis

Given a selected gene set $S$ (differentially expressed, say) of size $n$, a pathway $P$ of size $K$, a background universe of size $N$, and overlap $k = |S \cap P|$, the one-sided Fisher exact test gives

$$p = \sum_{i=k}^{\min(n,K)} \frac{\binom{K}{i}\binom{N-K}{n-i}}{\binom{N}{n}}.$$

**The background is the parameter that matters.** $N$ must be the set of genes that could have been selected: for RNA-seq, the genes that passed the expression filter and entered the differential test, not every gene in the annotation. Using the whole genome as background when only 12,000 genes were expressed inflates significance across the board, and it inflates it unevenly — pathways whose members are predominantly expressed in the tissue gain the most, so the top hits become whatever is expressed in that tissue. This single error accounts for a large share of published enrichment results that cannot be reproduced with the same data.

**ORA has no direction and no magnitude.** It takes a set, not a signed statistic. "Pathway X is enriched" never means "pathway X is activated". Splitting the selected genes into up and down and running ORA separately gives direction at the cost of halving power and requires saying which was done.

**The selection threshold is arbitrary and the result depends on it.** $p < 0.05$ and $|\log_2 \mathrm{FC}| > 1$ is a convention, not an inference. Report the sensitivity of the enrichment to the threshold, or use a threshold-free method.

**RNA-seq has detection-power bias.** Long and highly expressed genes have more power to reach significance, so the selected set is enriched for them, and any pathway over-represented in long genes is enriched spuriously. GOseq (Young et al., *Genome Biology* 2010) corrects this with a probability weighting function estimated from the length–selection relationship and a resampling or Wallenius non-central hypergeometric null.

```python
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from statsmodels.stats.multitest import multipletests

def ora(selected, gene_sets, background, min_size=10, max_size=500):
    """Over-representation analysis with an explicit background.
    selected, background: sets of gene identifiers (background must be the set
    of genes that could have been selected by the upstream test).
    gene_sets: {name: set of identifiers}."""
    selected = set(selected) & set(background)
    N, n = len(background), len(selected)
    rows = []
    for name, members in gene_sets.items():
        P = set(members) & set(background)     # restrict the set to testable genes
        K = len(P)
        if not (min_size <= K <= max_size):
            continue
        k = len(selected & P)
        if k == 0:
            continue
        p = hypergeom.sf(k - 1, N, K, n)
        rows.append({"set": name, "k": k, "K": K, "n": n, "N": N,
                     "fold": (k / n) / (K / N), "p": p})
    df = pd.DataFrame(rows).sort_values("p")
    if len(df):
        df["fdr"] = multipletests(df["p"], method="fdr_bh")[1]
    return df
```

The restriction `P = set(members) & set(background)` is the second thing usually omitted: a pathway's annotated size must be its size *within the testable universe*, or $K$ counts genes that could never have been selected.

## GSEA and threshold-free methods

GSEA ranks all genes by a statistic (signed $t$, log fold change, signed $-\log p$), walks the ranked list, and accumulates a running sum that increases on set members — weighted by $|r_i|^p$, with $p=1$ the default — and decreases on non-members. The enrichment score is the maximum deviation from zero, and the leading edge is the subset of members before that maximum.

**Permutation choice determines validity.** Phenotype permutation shuffles sample labels and recomputes the gene statistics, preserving the gene–gene correlation structure; it is the correct null and requires enough samples to permute (roughly seven per group as a practical floor). Gene-set permutation shuffles gene labels, which destroys correlation structure and therefore treats correlated genes as independent, inflating significance for coherent pathways — which is to say, for exactly the pathways one is looking for. Preranked GSEA, including the fast `fgsea` implementation with its multilevel tail estimation, uses gene permutation by necessity, so preranked results are anti-conservative for correlated sets and should be read as a ranking rather than as calibrated $p$-values.

**Competitive versus self-contained.** A competitive test asks whether the set is more enriched than other genes; a self-contained test asks whether the set is associated with the phenotype at all. They answer different questions and competitive tests are the ones inflated by inter-gene correlation. CAMERA (Wu and Smyth, *NAR* 2012) addresses this directly by estimating an inter-gene correlation and applying a variance inflation factor $1 + (m-1)\bar{\rho}$ to the test statistic, which for typical pathway correlations of $\bar{\rho} \approx 0.01$ and $m = 100$ genes inflates the variance twofold — a factor that fully explains the long tails of significant pathways reported by uncorrected competitive tests. ROAST provides the rotation-based self-contained alternative.

```python
import numpy as np

def gsea_preranked(ranks, members, weight=1.0, n_perm=10000, seed=0):
    """Running-sum enrichment score and a gene-permutation null.
    ranks: pd.Series of the gene-level statistic, sorted descending.
    Returns (ES, NES, p). The null is gene-label permutation, which ignores
    gene-gene correlation and is therefore anti-conservative for coherent sets."""
    rng = np.random.default_rng(seed)
    r = ranks.to_numpy()
    in_set = ranks.index.isin(members)
    m = in_set.sum()
    if m == 0:
        return np.nan, np.nan, np.nan

    def es(mask):
        hit = np.abs(r[mask]) ** weight
        p_hit = np.cumsum(np.where(mask, np.abs(r) ** weight, 0.0)) / hit.sum()
        p_miss = np.cumsum(np.where(mask, 0.0, 1.0)) / (len(r) - mask.sum())
        d = p_hit - p_miss
        return d[np.argmax(np.abs(d))]

    obs = es(in_set)
    null = np.empty(n_perm)
    idx = np.arange(len(r))
    for i in range(n_perm):
        pick = rng.choice(idx, size=m, replace=False)
        mask = np.zeros(len(r), dtype=bool)
        mask[pick] = True
        null[i] = es(mask)
    same_sign = null[np.sign(null) == np.sign(obs)]
    nes = obs / np.abs(same_sign).mean() if len(same_sign) else np.nan
    p = (np.sum(np.abs(same_sign) >= abs(obs)) + 1) / (len(same_sign) + 1)
    return obs, nes, p
```

**Single-sample scoring.** ssGSEA, GSVA and AUCell project each sample onto a pathway score, turning enrichment into a per-sample feature usable in downstream models. These scores are rank-based within sample and are therefore comparable across samples only to the extent that the rank distributions are; they are also strongly correlated with each other across related pathways, which matters when they are used as features (Ch. 258).

## Topology-aware methods

ORA and GSEA treat a pathway as an unordered set, discarding the structure that makes it a pathway. Topology-aware methods use it: SPIA (Tarca et al., *Bioinformatics* 2009) combines an over-representation $p$-value with a perturbation score propagated through the pathway's signed, directed topology, giving both significance and an inferred direction of activation. CePa weights genes by centrality; other methods score paths or use the topology to define the null.

The honest assessment from the benchmarking literature is that topology-aware methods do not consistently outperform ORA or GSEA on the standard evaluation — recovery of the known target pathway in disease datasets — despite using strictly more information. The reasons are informative: pathway topologies in databases are incomplete and context-free, the same gene appears with opposite signs in different pathways, and the propagation models are sensitive to the hand-chosen attenuation parameters. Topology methods are worth using when the pathway's structure is well curated and the direction of activation is the question; they are not a general upgrade.

## Gene-set sources and their problems

MSigDB organizes sets into collections: H (hallmark, 50 refined sets designed to reduce redundancy), C2:CP (curated canonical pathways: Reactome, KEGG, WikiPathways, BioCarta), C5 (GO), C7 (immunologic signatures) and others. Choosing a collection is choosing a hypothesis space; running all of them and reporting the significant hits is multiple testing across collections without accounting for it.

**Redundancy is structural.** GO's DAG means a significant child term makes its parents significant by the true path rule, so a results table of 200 significant GO terms contains far fewer than 200 independent findings. Canonical pathway collections overlap heavily — the same genes appear in Reactome's, KEGG's and WikiPathways' version of the same process, and in several nested sub-pathways of each. Consequences: the number of tests is not the number of sets, Benjamini–Hochberg's independence assumption is violated (its positive-dependence variant still applies under PRDS, which overlapping sets plausibly satisfy), and the top of the table is dominated by families of near-duplicate terms.

Remedies: report the leading-edge gene overlap between significant sets and cluster them; use a redundancy-reduced collection (hallmark) when the question is coarse; apply semantic-similarity reduction for GO; or use a conditional/elimination algorithm (`topGO`'s `elim` and `weight01`) that tests a term conditional on its significant children, which directly addresses the DAG dependence.

**Version drift.** Pathway and GO definitions change between releases, and a re-analysis against a newer version gives different results from the same data. Record the collection version in the methods.

## What an enrichment result supports

A properly conducted enrichment analysis establishes that the selected or top-ranked genes overlap a curated gene set more than the background predicts. That is a statement about annotation, and its interpretation is limited by three things the test cannot see.

**Annotation bias.** A gene is annotated to a pathway because someone studied it in that context. Pathways corresponding to well-funded biology are larger and better annotated, so they are enriched more often. The enrichment of "immune response" in a heterogeneous dataset is frequently a statement about annotation density.

**Direction and mechanism.** ORA gives neither; GSEA gives direction of the ranking statistic, which is direction of expression change, not direction of pathway activity — transcriptional upregulation of a pathway's components can be a compensatory response to its inhibition.

**Causality.** Enrichment is association with a selection, and the selection came from a comparison that may be confounded by cell composition, batch or treatment. A pathway enriched because the case samples have more immune infiltrate is reporting composition, which is why deconvolution or single-cell resolution should precede pathway interpretation of bulk data (Ch. 56 for deconvolution, Ch. 12 for single-cell representations).

The minimum reporting standard, from the survey that opens this chapter: state the background and justify it, state the test and the multiple-testing method, state the collection and its version, state the selection threshold and whether up and down genes were tested separately, and provide the full results table rather than the top ten. Anything less is not reproducible, and the measured base rate of compliance is 15%.
