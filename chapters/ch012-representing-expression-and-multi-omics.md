# Chapter 12 - Representing Expression and Multi-omics

## The count matrix

Expression data is a matrix of integer counts: genes (or peaks, or proteins) × samples (or cells). It looks like a feature matrix and behaves like something else, because three properties hold simultaneously and each breaks a standard assumption.

**Counts are compositional.** Sequencing depth is set by the instrument and the library, not by the sample's total RNA content. A count is therefore a draw from a multinomial over a fixed total, so the data carries relative abundance only. If one gene's true expression doubles while all others stay fixed, every other gene's measured proportion falls. Statements like "gene X is upregulated" are implicitly statements about a ratio, and they are invalid without an assumption that fixes the scale — either that most genes are unchanged (which every standard normalization assumes) or an external standard (spike-ins, cell counts).

**Counts are overdispersed.** Variance exceeds the mean, with a mean-variance relationship well fit by a negative binomial: $\mathrm{Var} = \mu + \alpha\mu^2$, where $\alpha$ is the dispersion. The $\mu^2$ term is biological and technical variability between replicates; the $\mu$ term is Poisson sampling. Dispersion is gene-specific and is estimated with shrinkage toward a fitted mean-dispersion trend, because per-gene estimates from three replicates are useless.

**Counts are heteroscedastic across the dynamic range.** Low-count genes are dominated by sampling noise, high-count genes by biological variance. Any transformation that equalizes this (variance stabilization) changes what a Euclidean distance between samples means, which matters because every clustering and dimensionality-reduction step downstream uses one.

## Normalization

The objective is to make counts comparable across samples by removing technical scale. The methods differ in what they assume.

**CPM / TPM / FPKM.** Divide by library size (CPM) and additionally by gene length (TPM, FPKM). TPM normalizes to a fixed total per sample so it is a proportion; FPKM does not sum to a constant and is not comparable across samples, which is why it should not be used for cross-sample comparison. All three are sensitive to a few very highly expressed genes absorbing the library — in a tissue dominated by one transcript, everything else is depressed.

**Median-of-ratios (DESeq2)** and **TMM (edgeR)** estimate a size factor robust to that problem: take the median (or a trimmed mean) of per-gene ratios to a reference, which is unaffected by a minority of genes changing a lot. These are the right defaults for bulk differential expression and they assume most genes are not differentially expressed.

```python
import numpy as np

def median_of_ratios(counts: np.ndarray) -> np.ndarray:
    """DESeq2 size factors. counts: (genes, samples).
    Geometric-mean reference; genes with any zero are excluded."""
    with np.errstate(divide="ignore"):
        log_counts = np.log(counts)
    ref = log_counts.mean(axis=1)                       # log geometric mean
    usable = np.isfinite(ref)
    ratios = log_counts[usable] - ref[usable, None]
    return np.exp(np.median(ratios, axis=0))

def tmm(counts: np.ndarray, ref_col: int | None = None,
        logratio_trim: float = 0.3, sum_trim: float = 0.05) -> np.ndarray:
    """edgeR trimmed mean of M-values."""
    lib = counts.sum(axis=0)
    if ref_col is None:
        p75 = np.percentile(counts / lib, 75, axis=0)
        ref_col = int(np.argmin(np.abs(p75 - p75.mean())))
    f = np.ones(counts.shape[1])
    ref = counts[:, ref_col] / lib[ref_col]
    for j in range(counts.shape[1]):
        obs = counts[:, j] / lib[j]
        keep = (counts[:, j] > 0) & (counts[:, ref_col] > 0)
        M = np.log2(obs[keep] / ref[keep])               # log fold change
        A = 0.5 * np.log2(obs[keep] * ref[keep])         # average abundance
        w = ((lib[j] - counts[keep, j]) / (lib[j] * counts[keep, j])
             + (lib[ref_col] - counts[keep, ref_col])
             / (lib[ref_col] * counts[keep, ref_col]))   # delta-method weights
        lo, hi = np.quantile(M, [logratio_trim, 1 - logratio_trim])
        slo, shi = np.quantile(A, [sum_trim, 1 - sum_trim])
        sel = (M >= lo) & (M <= hi) & (A >= slo) & (A <= shi)
        if sel.sum():
            f[j] = 2 ** (np.sum(M[sel] / w[sel]) / np.sum(1 / w[sel]))
    return f / np.exp(np.mean(np.log(f)))
```

**Log transform.** `log(x + 1)` is near-universal and is a variance-stabilizing approximation for the negative binomial. The pseudocount is not innocuous: it sets how much low counts are shrunk toward zero and therefore changes the geometry of the resulting space, and the common choice of 1 on CPM-scaled data implies a much larger effective prior than on raw counts.

**Pearson residuals (sctransform).** Fit a regularized negative-binomial GLM per gene with sequencing depth as the only covariate, and use the residuals as the representation. This removes the depth-dependence that log-CPM leaves behind and makes variance roughly uniform across the expression range, which is what makes highly-variable-gene selection meaningful. Residuals must be clipped, or a handful of extreme values dominate the subsequent PCA.

```python
def pearson_residuals(counts: np.ndarray, theta: float = 100.0,
                      clip: float | None = None) -> np.ndarray:
    """Analytic Pearson residuals under an NB model with depth as the only
    covariate (Lause, Berens & Kobak, Genome Biology 2021).
    counts: (genes, cells). Default clip is sqrt(n_cells)."""
    n_counts = counts.sum(axis=0, keepdims=True)         # (1, cells)
    gene_frac = counts.sum(axis=1, keepdims=True) / counts.sum()
    mu = gene_frac @ n_counts
    z = (counts - mu) / np.sqrt(mu + mu ** 2 / theta)
    c = clip if clip is not None else np.sqrt(counts.shape[1])
    return np.clip(z, -c, c)
```

**Compositional transforms.** The centred log-ratio replaces each count by its log ratio to the geometric mean of the sample, which maps the simplex to a space where Euclidean distance is meaningful. It is standard in microbiome analysis (Ch. 90) and for CITE-seq protein counts, and it is less used in RNA-seq largely by convention. Its problem is zeros: the log of zero is undefined, so a pseudocount or an imputation is required, and in sparse single-cell data that choice dominates the result.

```python
def clr(x: np.ndarray, axis: int = 0, pseudocount: float = 1.0) -> np.ndarray:
    """Centred log-ratio. Removes the compositional constraint; the zero
    handling is the weak point in sparse data."""
    lx = np.log(x + pseudocount)
    return lx - lx.mean(axis=axis, keepdims=True)
```

## Batch effects

A batch effect is systematic variation associated with a technical grouping — run, lane, library prep day, operator, 10x chemistry version, tissue donor, sequencing centre. In practice batch effects in expression data are routinely larger than the biological signal, and they are not additive shifts: they affect different genes differently, change variance as well as mean, and are frequently non-linear in expression level.

Three regimes:

**Batch confounded with condition.** Unfixable. If all treated samples ran in batch 1 and all controls in batch 2, no method separates them, and every method that claims to is making an assumption that cannot be checked from the data. The only remedy is experimental design: randomize or block condition across batches, which is cheap at design time and impossible afterward.

**Batch known and balanced.** Include it as a covariate in the model — a term in the DESeq2/limma design matrix, or ComBat / ComBat-seq for an explicit empirical-Bayes adjustment. For single cells, Harmony (iterative soft clustering with linear correction in PC space, fast), scVI/scANVI (a conditional generative model with batch as a covariate in the decoder), and scArches (reference mapping with architectural surgery) are the standard choices, benchmarked by scIB (Ch. 62).

**Batch unknown.** Estimate surrogate variables (SVA) or use RUV with control genes. These assume that unwanted variation is low-rank and separable from the design, which is often approximately true and sometimes removes real signal.

The core difficulty is that batch correction and biological signal preservation are in tension and the trade-off has no data-internal optimum: a method that removes all batch variance also removes any biology that covaries with batch. scIB scores this explicitly as a weighted combination of batch-mixing metrics and bio-conservation metrics, which is honest about there being a dial rather than a correct answer. Corrected values should also not be fed into a differential-expression test that assumes independent observations — the correction consumed degrees of freedom that the test does not know about, which inflates significance. The correct pattern is to correct for embedding and visualization, and to model batch as a covariate for inference.

## Pseudobulk versus single-cell

Given single-cell data and a question about differences between *samples* (patients, conditions, timepoints), the choice is between testing on cells and aggregating cells into per-sample-per-cell-type pseudobulk profiles first.

Aggregation is correct for sample-level questions, and this is now well established. Treating cells as replicates treats a sample's thousands of cells as thousands of independent observations, when they are nested within one donor; the resulting p-values are anticonservative by orders of magnitude, and the false-discovery rate of cell-level tests on multi-sample designs has been repeatedly demonstrated to be badly inflated. Pseudobulk — sum counts within each (sample, cell type) group, then apply a standard bulk negative-binomial test with sample as the unit — respects the hierarchy, and benchmarks consistently favour it. Mixed models with a random effect per sample are the principled alternative and are slower.

Single-cell resolution is required for questions that are *about* cells: identifying cell types, detecting compositional shifts in cell-type proportions, cell-cell variability, trajectories, and interactions between perturbation and cell state.

```python
import pandas as pd
import scipy.sparse as sp

def pseudobulk(X, obs: pd.DataFrame, sample_key: str, celltype_key: str,
               min_cells: int = 10):
    """Sum raw counts per (sample, cell type). X: (cells, genes) counts.
    Returns a counts matrix and a design frame for a bulk NB test."""
    groups = obs.groupby([sample_key, celltype_key], observed=True).indices
    rows, meta = [], []
    for (sample, ct), idx in groups.items():
        if len(idx) < min_cells:
            continue
        block = X[idx]
        rows.append(np.asarray(block.sum(axis=0)).ravel()
                    if sp.issparse(block) else block.sum(axis=0))
        meta.append({sample_key: sample, celltype_key: ct, "n_cells": len(idx)})
    return np.vstack(rows), pd.DataFrame(meta)
```

Note that pseudobulk must aggregate **raw counts**, not normalized or log-transformed values: summing log values is not the log of the sum, and feeding pre-normalized data to a count-based test invalidates its variance model.

## Feature selection and dimensionality

A count matrix has 20,000-30,000 genes, most uninformative for a given question. The standard pipeline selects 2,000-5,000 highly variable genes by variance in excess of the mean-variance trend, then reduces to 30-50 principal components, then builds a k-nearest-neighbour graph in PC space for clustering and embedding (Ch. 61).

Each step is a modelling decision that propagates. HVG selection depends on the normalization used, so log-CPM and Pearson residuals select different gene sets. The number of PCs sets the resolution of the kNN graph and hence the number of clusters recovered. And HVG selection performed before batch splitting leaks information across the split, which is the single most common leakage in single-cell ML (Ch. 14).

For scATAC-seq the equivalent pipeline differs because the matrix is near-binary and far sparser: term frequency-inverse document frequency weighting followed by singular value decomposition (latent semantic indexing), with the first component usually discarded because it tracks sequencing depth.

## Multi-omics and modality alignment

Combining modalities (RNA, ATAC, protein, methylation, spatial coordinates) splits into two problems depending on whether the same cells were measured.

**Paired (multimodal) data** — multiome RNA+ATAC, CITE-seq RNA+protein — gives a correspondence per cell, so the task is joint representation. Methods: MOFA+ (factor analysis across matrices with modality-specific loadings, interpretable, linear); totalVI and MultiVI (variational models with modality-specific likelihoods — negative binomial for RNA, Bernoulli or NB for ATAC, NB with background for protein); WNN (weighted nearest neighbours, which learns a per-cell weighting of each modality's contribution rather than a global one, which matters because modality informativeness varies by cell type).

The likelihood choice per modality is not cosmetic. Protein counts in CITE-seq have substantial ambient background that must be modelled explicitly as a two-component mixture or the background dominates low-expressing markers. ATAC counts are better modelled as binary accessibility than as counts, because the per-cell per-peak count is 0, 1 or 2 by construction (two alleles).

**Unpaired data** — separate RNA and ATAC experiments on the same tissue — requires inferring correspondence. The usual approach converts ATAC to a "gene activity" proxy by summing accessibility over each gene body and promoter, then integrates in that shared space (Seurat's anchor-based transfer); alternatives learn a shared latent space with adversarial or optimal-transport alignment (GLUE, Pamona, SCOT). All of them assume the two datasets share cell populations and that the proxy mapping is informative; the gene-activity proxy is crude — accessibility at a promoter correlates only moderately with expression — so unpaired integration is substantially less reliable than paired, and alignment quality should be verified against held-out paired data when any exists.

**Spatial** data adds coordinates as a modality, where the native structure is a neighbourhood graph rather than an independent sample (Ch. 67-71).

## Representations for models

For a learned model consuming expression, the practical options:

- **Normalized vector per cell or sample**, which is what a standard MLP or linear model takes. Simple, and discards gene identity relationships.
- **Learned latent embedding** from a VAE-type model (scVI), used as the input to downstream tasks. Handles the count likelihood and batch covariates properly, and is the usual choice for reference mapping.
- **Rank-based encoding**, used by single-cell foundation models (Geneformer ranks genes per cell and feeds the ordering as a token sequence). Rank encoding is scale-free, which neatly sidesteps normalization, and discards magnitude.
- **Gene-as-token sequence** with expression binned into value tokens (scGPT and similar), which allows attention over genes and makes the model's context the gene set.

The evidence on single-cell foundation models is mixed and worth stating plainly: across several independent evaluations, pretrained single-cell transformers have not consistently beaten well-tuned simpler baselines — scVI, or even logistic regression on PCs — for cell-type annotation and batch integration, with the margin depending heavily on evaluation protocol and on whether the test cells resemble the pretraining corpus. Their advantage is clearer for transfer to data-poor settings and for perturbation-response tasks where the pretraining corpus is large relative to the labelled set. The baselines are cheap; run them.

## The traps, condensed

Normalize raw counts, do not re-normalize processed data. Aggregate raw counts for pseudobulk. Never test cells as replicates for a sample-level question. Do feature selection inside the cross-validation fold, not before it. Check whether batch is confounded with condition before anything else, because no method fixes that. And treat the count matrix as compositional: a conclusion that depends on absolute abundance needs a spike-in or an external measurement, not a normalization.
