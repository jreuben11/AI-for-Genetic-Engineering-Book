# Chapter 61 - Normalization, Dimensionality Reduction, and Clustering

- [Normalization for sparse counts](#normalization-for-sparse-counts)
  - [scran pooling deconvolution](#scran-pooling-deconvolution)
  - [Regularized negative-binomial regression](#regularized-negative-binomial-regression)
- [Feature selection](#feature-selection)
- [PCA on the correct scale](#pca-on-the-correct-scale)
- [Building the kNN graph](#building-the-knn-graph)
- [Leiden clustering](#leiden-clustering)
  - [The resolution-selection problem](#the-resolution-selection-problem)
- [UMAP and t-SNE, and what their geometry supports](#umap-and-t-sne-and-what-their-geometry-supports)

The standard single-cell workflow is a chain of five transformations: size-factor normalization, variance stabilization, feature selection, principal component projection, and graph-based clustering, followed by a two-dimensional embedding for display. Each step assumes the output of the previous one has properties the previous step does not guarantee. PCA assumes additive homoscedastic noise, which raw counts do not have; the $k$-nearest-neighbour graph assumes Euclidean distances in the PC space are meaningful, which depends on the normalization; modularity-based clustering assumes communities exist at a single scale, which tissue does not respect; and UMAP assumes nothing about global geometry while being read as though it did. Understanding where each assumption breaks is what separates a defensible cell-type assignment from a picture.

## Normalization for sparse counts

Total-count scaling, $\tilde{x}_{gc} = 10^4 x_{gc} / \sum_g x_{gc}$ followed by $\log(1+\cdot)$, is the default in Seurat and scanpy and is wrong for the same reason it is wrong in bulk (Ch. 57), with an additional failure specific to single cells: library size is confounded with cell type. A plasma cell has an order of magnitude more mRNA than a resting lymphocyte, and dividing by total count removes the difference, which is sometimes the intended correction and sometimes the deletion of a real biological signal. Total-count scaling estimates relative abundance within a cell, not absolute content, and nothing in the data distinguishes "this cell has twice the RNA" from "this cell was sequenced twice as deeply".

The log transform introduces a second problem. $\log(1 + x/s_c)$ with a pseudocount of 1 applies a size-factor-dependent shrinkage: for a gene with a given relative abundance, the transformed value depends on $s_c$ even when the relative abundance is identical, which produces spurious variation correlated with depth and, after PCA, a first principal component that tracks library size (Lun, *bioRxiv* 2018, on log-transformation artifacts). Using a pseudocount of $1/s_c$ rather than 1 removes the first-order term of this bias, which is what `scuttle::logNormCounts` does by centring size factors at 1.

### scran pooling deconvolution

Size-factor estimators designed for bulk fail on single-cell data because most genes are zero in most cells: median-of-ratios drops any gene with a zero, and TMM's trimmed mean is computed over a set dominated by zeros. Pooling (Lun, Bach and Marioni, *Genome Biol.* 2016) sidesteps this by estimating size factors for sums of cells, where the zeros are filled in, and then solving for the individual factors.

Scale each count by its cell's library size, $Z_{gc} = Y_{gc}/t_c$, so $\mathbb{E}[Z_{gc}] = \theta_c \lambda_{g0} / t_c$ with $\theta_c$ the cell's true size factor and $\lambda_{g0}$ the gene's expected expression. For a pool $S_k$ of cells, $V_{gk} = \sum_{c \in S_k} Z_{gc}$ has expectation $\lambda_{g0}\sum_{c\in S_k}\theta_c t_c^{-1}$. Define the reference pseudo-cell as the mean across all $N$ cells, $U_g = N^{-1}\sum_c Z_{gc}$. The ratio

$$R_{gk} = \frac{V_{gk}}{U_g} \quad\text{has}\quad \mathbb{E}[R_{gk}] \approx \frac{1}{C}\sum_{c\in S_k}\frac{\theta_c}{t_c},$$

with $C$ a constant that can be set to 1, the approximation holding because $U_g$ has small variance for large $N$. The pool's size factor is the median of $R_{gk}$ across genes, which assumes most genes are not differentially expressed between the pool and the reference.

Each pool gives one linear equation in the unknowns $\theta_c/t_c$. To make the system well conditioned, cells within a cluster are ranked by total count and arranged in a ring: even ranks descending from largest to smallest library, then odd ranks ascending. A sliding window moves cell by cell around the ring, each window defining one pool and one equation, and the wrap-around ensures full-sized windows even at the extremes. Window sizes 20, 40, 60, 80 and 100 are used, so each $\theta_c$ appears in 300 pooled equations. Additional equations set each $\theta_c/t_c$ equal to its direct single-cell estimate with weight $10^{-6}$ against weight 1 for the pooled equations, which makes the system solvable without the single-cell estimates influencing the solution. Weighted least squares with a non-negativity constraint gives the factors; a cell whose estimate is zero is a failed library, not a size factor of zero. Pre-clustering (`quickCluster`) is required because the "most genes not DE" assumption fails across cell types, and cluster-specific factors are rescaled against a baseline cluster using median ratios of cluster pseudo-cells.

In simulations, DESeq's median-of-ratios and TMM overestimated small size factors and underestimated large ones, which the authors attribute to the removal of stochastic zeros; library-size scaling was accurate absent differential expression and failed in its presence; deconvolution remained the most accurate in all scenarios at higher coverage, with some inaccuracy under strong differential expression. On real data at 5% FDR with edgeR, deconvolution yielded the fewest differentially expressed genes of the four methods tested on brain data (3,632 against 5,073 for DESeq, 4,489 for TMM and 4,258 for library size), the interpretation being fewer composition-driven false positives rather than lost power.

### Regularized negative-binomial regression

The alternative to scaling-then-logging is to model the counts and work with residuals. sctransform (Hafemeister and Satija, *Genome Biol.* 2019) fits, per gene, a negative-binomial regression of counts on log total counts and reports Pearson residuals

$$z_{gc} = \frac{x_{gc} - \hat\mu_{gc}}{\sqrt{\hat\mu_{gc} + \hat\mu_{gc}^2/\theta_g}}$$

as the normalized expression. Fitting $\theta_g$ independently per gene overfits, especially for low-abundance genes where almost all counts are zero, so the parameters are smoothed against gene mean by kernel regression, which is the regularization in the name.

The second version (Choudhary and Satija, *Genome Biol.* 2022) tightened this after examining 59 datasets. The slope of log mean on $\log_{10}$ total UMI is fixed at $\ln 10$, following Lause et al., leaving only the intercept and $\theta_g$ to be estimated per gene and then smoothed. Genes with mean below 0.001, or with variance not exceeding the mean, are removed from regularization and assigned $\theta = \infty$, the Poisson limit. The minimum standard deviation for residuals is floored at the median non-zero count divided by five, bounding a single-UMI observation's residual at 5.

The empirical findings that motivate this are worth stating precisely because they contradict two common shortcuts. No single fixed $\theta$ (100, 10, or $\infty$) stabilized variance across all 59 datasets; each left a mean-dependent variance trend in some. Poisson is an acceptable approximation at shallow depth and not at depth: in a PBMC Smart-seq3 dataset with median 8,288 UMI per cell, 97.6% of genes averaging above 1 UMI per cell failed a Poisson goodness-of-fit test, and 93% in 10x v2 HEK293 cells, but after downsampling the PBMC data to 1,000 UMI per cell only 0.5% failed. And overdispersion genuinely varies with abundance, persisting beyond the low-abundance regime where it cannot be reliably estimated: in the HEK293 Smart-seq3 data, 1,577 genes (8.5%) were excluded from regularization, 66.64% of them averaging below 0.1 UMI per cell.

Analytic Pearson residuals (Lause, Berens and Kobak, *Genome Biol.* 2021) remove the regression entirely by using the closed-form independence model $\hat\mu_{gc} = (\sum_c x_{gc})(\sum_g x_{gc}) / \sum_{gc} x_{gc}$, with a fixed $\theta$ and residuals clipped at $\pm\sqrt{n}$ for $n$ cells. This is faster, has no fitting to overfit, and is what `scanpy.experimental.pp.normalize_pearson_residuals` implements. The disagreement with Choudhary and Satija is about whether a fixed $\theta$ suffices, and the resolution is empirical per dataset: the diagnostic is whether the residual variance still trends with mean abundance.

```python
import jax, jax.numpy as jnp
from jax.scipy.special import gammaln

jax.config.update("jax_enable_x64", True)

def nb_loglik(counts, mu, theta):
    return jnp.sum(
        gammaln(counts + theta) - gammaln(theta) - gammaln(counts + 1.0)
        + theta * jnp.log(theta / (theta + mu))
        + counts * jnp.log(mu / (theta + mu))
    )

def fit_intercept(counts, total, theta, n_step=30):
    """Damped Newton for b0 in log mu = b0 + log(total), theta held fixed.
    Fixing the coefficient on log(total) at 1 is sctransform v2's fixed slope:
    a slope of ln(10) on log10(total) is a slope of 1 on ln(total)."""
    b0 = jnp.log(jnp.maximum(counts.sum(), 0.5) / total.sum())

    def step(b0, _):
        mu = jnp.exp(b0) * total
        score = jnp.sum((counts - mu) * theta / (theta + mu))
        hess = -theta * jnp.sum(mu * (theta + counts) / (theta + mu) ** 2)
        return b0 - jnp.clip(score / jnp.minimum(hess, -1e-10), -1.0, 1.0), None

    b0, _ = jax.lax.scan(step, b0, None, length=n_step)
    return b0

def fit_gene(counts, total, log_theta_grid):
    """Profile maximum likelihood over a theta grid. Returns (b0, log_theta)."""
    def at(log_theta):
        theta = jnp.exp(log_theta)
        b0 = fit_intercept(counts, total, theta)
        return nb_loglik(counts, jnp.exp(b0) * total, theta), b0

    ll, b0s = jax.vmap(at)(log_theta_grid)
    k = jnp.argmax(ll)
    return b0s[k], log_theta_grid[k]

def kernel_smooth(x, y, bandwidth=0.1):
    """Gaussian kernel regression of y on x, evaluated at x. The bandwidth
    must stay narrow: the intercept is close to a linear function of log mean,
    so over-smoothing it biases mu and reintroduces a mean-variance trend in
    the residuals, which is the artifact the whole transform exists to remove."""
    d = (x[:, None] - x[None, :]) / bandwidth
    w = jnp.exp(-0.5 * d**2)
    return (w @ y) / jnp.sum(w, axis=1)

def sctransform_residuals(counts, clip=None, min_mean=1e-3, n_theta=40):
    """sctransform-v2-style regularized NB regression -> Pearson residuals.

    counts : int[n_genes, n_cells]
    Returns residuals[n_genes, n_cells].
    """
    counts = counts.astype(jnp.float64)
    totals = counts.sum(axis=0)
    gene_mean = counts.mean(axis=1)
    gene_var = counts.var(axis=1)

    grid = jnp.linspace(jnp.log(0.01), jnp.log(1e4), n_theta)
    b0, log_theta = jax.vmap(fit_gene, in_axes=(0, None, None))(counts, totals, grid)

    # Regularize: smooth both parameters against log10 gene mean.
    log_mean = jnp.log10(jnp.maximum(gene_mean, 1e-8))
    b0_s = kernel_smooth(log_mean, b0)
    log_theta_s = kernel_smooth(log_mean, log_theta)

    # v2 exclusions: near-zero mean, or variance not exceeding the mean.
    excluded = (gene_mean < min_mean) | (gene_var <= gene_mean)
    inv_theta = jnp.where(excluded, 0.0, jnp.exp(-log_theta_s))   # Poisson limit
    b0_f = jnp.where(excluded,
                     jnp.log(jnp.maximum(gene_mean, 1e-8) / totals.mean()),
                     b0_s)

    mu = jnp.exp(b0_f)[:, None] * totals[None, :]
    sd = jnp.sqrt(mu + inv_theta[:, None] * mu**2)
    # Residual standard-deviation floor: nzmedian / 5.
    nzmedian = jnp.nanmedian(jnp.where(counts > 0, counts, jnp.nan))
    sd = jnp.maximum(sd, jnp.nan_to_num(nzmedian, nan=1.0) / 5.0)

    z = (counts - mu) / sd
    bound = clip if clip is not None else jnp.sqrt(counts.shape[1])
    return jnp.clip(z, -bound, bound)
```

## Feature selection

Twenty thousand genes, most of them uninformative, dilute the distance metric. Standard practice selects 2,000 to 5,000 highly variable genes. Three estimators are in use and they do not agree. scran's `modelGeneVar` fits a mean-variance trend to the log-normalized data and ranks genes by the biological component, the residual above the trend, with a $p$-value from an $F$-test. Seurat's `vst` fits a loess of log variance on log mean to the raw counts, standardizes each gene by its predicted standard deviation with clipping at $\sqrt{n}$, and ranks by the variance of the standardized values. Pearson-residual variance ranks genes by the variance of their analytic residuals and is the natural choice if residuals are the normalization.

Selection is circular with respect to clustering: genes are selected for variability, clusters are found using them, and the clusters are then characterized by the differential expression of those same genes (Ch. 58 covers the test, Ch. 63 the annotation). The circularity does not usually invent clusters out of noise, because the selection is unsupervised with respect to the clustering, but it does inflate the apparent separation of whatever clusters exist, and the subsequent marker $p$-values are not valid. Selecting features on a batch-confounded dataset is worse: a gene variable only because of batch is selected and then drives the structure.

## PCA on the correct scale

PCA finds directions of maximum variance under a squared-error loss, which is the maximum-likelihood criterion for additive Gaussian noise of constant variance. Raw counts violate every part of that: noise is multiplicative, variance scales with the mean, and the distribution is discrete and zero-inflated at the observation level. Variance stabilization is therefore not cosmetic. Running PCA on raw or CPM counts yields components dominated by the handful of most highly expressed genes, because their variance is largest on the count scale regardless of information content.

After log-normalization or residual transformation, two choices remain. **Scaling genes to unit variance** before PCA equalizes contributions, which prevents a few genes from dominating and simultaneously amplifies noise in genes whose variance was low because they were barely detected; where Pearson residuals are the input, the residuals already have approximately unit variance under the null, so additional scaling is wrong. **Centring** is required for PCA to be PCA, but centring a sparse matrix destroys sparsity, which is why implementations use implicitly centred matrix-vector products inside a Krylov solver rather than materializing the centred matrix.

The decomposition itself is a truncated SVD, computed by randomized range finding (Halko et al., *SIAM Rev.* 2011) or implicitly restarted Lanczos bidiagonalization (IRLBA), both at cost $O(nnz \cdot k)$ per iteration rather than the $O(\min(n,p)^2\max(n,p))$ of a full SVD.

Choosing $k$ has no principled answer in general and three usable heuristics. The elbow of the singular-value scree plot is the common choice and is read with substantial subjectivity. The Marchenko-Pastur law gives the limiting spectral distribution of a pure-noise matrix, and components whose singular values exceed the upper edge $\sigma(1+\sqrt{p/n})$ are above what noise alone produces; the bound is calibrated for white noise and is anticonservative for real data, whose noise is not white. Resampling approaches (jackstraw, Chung and Storey, *Bioinformatics* 2015) permute a subset of genes within each cell and ask which components' loadings exceed the permuted null, which is slower and better calibrated. In practice 30 to 50 components are used, the result is insensitive to the choice within that range, and sensitivity to it outside that range is a sign that the signal is weak.

The diagnostic worth running every time: correlate each principal component with total counts and detected genes. A strong correlation on PC1 or PC2 means normalization failed, and no amount of downstream clustering repairs it.

## Building the kNN graph

Clustering operates on a graph, not on the PC coordinates directly. For each cell, find its $k$ nearest neighbours in PC space, add edges, and weight them.

Exact search is $O(n^2 d)$ and infeasible past a few tens of thousands of cells, so approximate nearest-neighbour indexes are used: Annoy (random projection forests), HNSW (hierarchical navigable small-world graphs) and pynndescent (nearest-neighbour descent). Recall of the approximate search is typically above 0.9 for default parameters, and the missing 10% of edges have little effect on cluster assignment while having substantial effect on which cells sit at cluster boundaries, so two runs with different random seeds differ in exactly the cells whose assignment was ambiguous.

The metric is Euclidean on principal components by default. Chari and Pachter (*PLoS Comput. Biol.* 2023) report that the $L_1$ metric has higher relative contrast than $L_2$ across datasets, meaning it better separates near from far in high dimension; the measurement is over five random subsets of 1,000 highly variable genes drawn from the top 2,000, with the comparison shown as log-ratio distributions rather than point values. Cosine distance on normalized expression is the common alternative and differs from Euclidean on scaled data only by the radial component.

Edge weighting matters as much as $k$. The shared-nearest-neighbour weight (Seurat's default) replaces the binary adjacency with the Jaccard index of the two cells' neighbour sets, which suppresses edges between cells that happen to be close without sharing a neighbourhood. scanpy's default follows UMAP's construction: a per-cell adaptive bandwidth $\sigma_c$ set so that the sum of exponential-kernel memberships equals $\log_2 k$, memberships $\exp(-(d_{cj} - \rho_c)/\sigma_c)$ with $\rho_c$ the distance to the nearest neighbour, and symmetrization by the probabilistic $t$-conorm $v_{cj} = v_{c|j} + v_{j|c} - v_{c|j}v_{j|c}$. The adaptive bandwidth is what makes the graph scale-free with respect to local density, so that a dense cluster and a sparse one both produce connected subgraphs rather than the dense one fragmenting.

$k$ controls the resolution of the graph independently of the clustering resolution parameter, and the two interact. Small $k$ (5-10) produces a fragmented graph in which Leiden finds many small communities at any resolution; large $k$ (50-100) smooths over genuine small populations. The scanpy default of 15 is a reasonable compromise for $10^4$-$10^5$ cells and should be increased for larger datasets, where the same $k$ spans a smaller fraction of each population.

## Leiden clustering

Community detection on the kNN graph replaced $k$-means and hierarchical clustering because it handles non-convex, variably sized and variably dense clusters, which cell types are.

Modularity, the historical objective, compares within-community edges to a degree-preserving null:

$$\mathcal{H}_{\mathrm{mod}} = \frac{1}{2m}\sum_c \left(e_c - \gamma\frac{K_c^2}{2m}\right),$$

with $e_c$ the edges inside community $c$, $K_c$ the sum of its nodes' degrees, $m$ the total edges, and $\gamma$ a resolution parameter. The constant Potts model replaces the degree-based null with a node-count-based one:

$$\mathcal{H}_{\mathrm{CPM}} = \sum_c \left[e_c - \gamma\binom{n_c}{2}\right],$$

so $\gamma$ acquires a direct interpretation as the edge density threshold separating communities.

**Leiden** (Traag, Waltman and van Eck, *Sci. Rep.* 2019) fixes a specific defect of Louvain. Louvain's local-moving phase can leave a community internally disconnected, because a node that acted as the only bridge between two halves of a community can later move away, and nothing in Louvain re-examines the community it left. The measured frequencies on first-iteration Louvain partitions are not marginal: about 23% badly connected communities on the Amazon network, 16% on DBLP, 14% on Web UK, with disconnected communities usually around 1% but above 5% on Web of Science. Iterating Louvain makes it worse, reaching 16% disconnected on DBLP and, after four iterations, 8% disconnected on Web UK and 25% badly connected on Amazon.

Leiden adds a refinement phase between local moving and aggregation: each community is partitioned into well-connected subcommunities, and aggregation operates on the refined partition, so a node that would disconnect a community cannot be merged away from it. The guarantees are tiered. After every iteration, communities are $\gamma$-separated (no two can profitably merge, which Louvain also guarantees) and $\gamma$-connected (internally connected, which Louvain does not). After a stable iteration, node optimality and subpartition $\gamma$-density hold. Asymptotically, uniform $\gamma$-density and subset optimality hold, the last being the strongest and implying the others. Leiden is also faster: 2 to 20 times on empirical networks in the first iteration, and 10 to 100 times on large benchmarks, where at $\mu = 0.9$ with $n = 10^7$ Louvain required almost 2.5 days against under 10 minutes for Leiden.

### The resolution-selection problem

The resolution parameter has no data-determined value. Raising it splits clusters, lowering it merges them, and the sequence of partitions it generates is a hierarchy with no distinguished level, because tissue genuinely has structure at several scales: T cells, CD4 T cells, naive CD4 T cells, and a transcriptional state within those are all defensible answers to "what cell type is this".

Modularity additionally has a **resolution limit**. Because the null term $\gamma K_c^2/2m$ depends on the total number of edges in the network, merging two small communities can increase modularity regardless of how weakly they are connected, provided they are small enough relative to the whole. Fortunato and Barthélemy (*PNAS* 2007) locate the threshold at modules whose number of internal links is of order $\sqrt{2L}$ or smaller, with $L$ the network's total links. A rare population in a million-cell atlas is far below that threshold and cannot be recovered at any single modularity resolution, which is a property of the objective and not of the optimizer. CPM is resolution-limit-free precisely because its null term involves $n_c$ rather than $m$, so the comparison it makes is local (Traag et al., *Phys. Rev. E* 2011), and is the better choice for atlas-scale data. Subclustering, running Leiden again within each coarse cluster, is the standard workaround under modularity and works because it reduces $m$ in the subproblem.

What can be done about resolution selection is limited to three practices, none of which identifies a correct value. **Stability analysis** runs Leiden across a resolution range and examines where cluster assignments are stable, visualized as a clustering tree (`clustree`); a range over which the partition does not change is evidence that the partition corresponds to something. **Bootstrap or subsample consistency** measures how reproducibly a cluster appears across resampled data, which penalizes clusters defined by a handful of cells. **Marker-based validation** checks that each cluster has genes specifically expressed in it, which is the operational criterion most analysts actually use.

The last of these introduces a real statistical error. Testing for differential expression between clusters derived from the same data is double dipping: the clustering maximized separation on those features, so the null distribution of the test statistic is not the one the test assumes, and $p$-values are anticonservative by orders of magnitude. The principled fix is **count splitting** by Poisson thinning (Neufeld et al., *Biostatistics* 2024, arXiv:2207.00554): split each count $x_{gc} \sim \mathrm{Poisson}(\lambda)$ into $x^{(1)}_{gc} \sim \mathrm{Binomial}(x_{gc}, \epsilon)$ and $x^{(2)}_{gc} = x_{gc} - x^{(1)}_{gc}$, which are independent under the Poisson assumption, cluster on the first and test on the second. The method's limitation is that independence requires the Poisson model to hold exactly; with overdispersion the split halves are correlated and the guarantee degrades, and a 2024 assessment of data fission and data thinning in post-clustering differential analysis reports practical limitations for real data (arXiv:2405.13591). Selective-inference approaches that condition on the clustering event are the alternative and are currently available for a narrower set of clustering procedures than are used in practice.

```python
import scanpy as sc

adata = sc.read_10x_h5("filtered_feature_bc_matrix.h5")
adata.var_names_make_unique()

# Normalization: analytic Pearson residuals, held separately from the
# log-normalized layer that marker visualization uses.
adata.layers["counts"] = adata.X.copy()
sc.experimental.pp.highly_variable_genes(
    adata, flavor="pearson_residuals", n_top_genes=3000, layer="counts"
)
sc.experimental.pp.normalize_pearson_residuals(adata, layer="counts", theta=100)

sc.pp.pca(adata, n_comps=50, svd_solver="arpack", mask_var="highly_variable")

# Diagnostic: a PC that tracks depth means normalization failed.
import numpy as np
depth = np.asarray(adata.layers["counts"].sum(axis=1)).ravel()
corr = [np.corrcoef(adata.obsm["X_pca"][:, i], np.log1p(depth))[0, 1] for i in range(5)]
print("PC-depth correlations:", np.round(corr, 3))

sc.pp.neighbors(
    adata, n_neighbors=15, n_pcs=50, metric="euclidean",
    method="umap", key_added="knn15",
)

# CPM is resolution-limit-free; prefer it to modularity at atlas scale.
# flavor="igraph" routes to igraph's community_leiden, which exposes
# objective_function; n_iterations=-1 runs Leiden to stability, which the
# subset-optimality guarantee requires (the default of 2 gives only
# gamma-connectivity).
for res in (0.2, 0.4, 0.6, 0.8, 1.0, 1.4, 2.0):
    sc.tl.leiden(
        adata, resolution=res, key_added=f"leiden_cpm_{res}",
        neighbors_key="knn15", flavor="igraph", directed=False,
        n_iterations=-1, objective_function="CPM",
    )

sc.tl.umap(adata, min_dist=0.3, spread=1.0, n_components=2,
           init_pos="spectral", neighbors_key="knn15", random_state=0)
sc.tl.tsne(adata, use_rep="X_pca", perplexity=30,
           early_exaggeration=12, random_state=0)
```

## UMAP and t-SNE, and what their geometry supports

Both methods optimize a two-dimensional layout so that pairs of points close in the high-dimensional neighbourhood graph are close in the plane. t-SNE (van der Maaten and Hinton, *JMLR* 2008) minimizes $\mathrm{KL}(P\|Q)$ between symmetrized Gaussian affinities $P$ at a given perplexity and Student-$t$ affinities $Q_{ij} \propto (1 + \|y_i - y_j\|^2)^{-1}$, with an early-exaggeration phase that multiplies $P$ by a factor (12 by default) to let clusters separate before fine structure is optimized. UMAP (McInnes et al., arXiv:1802.03426) minimizes the cross-entropy between fuzzy simplicial set memberships $v_{ij}$ and embedding memberships $w_{ij} = (1 + a\|y_i-y_j\|^{2b})^{-1}$, with $a, b$ fitted from `min_dist` and `spread`, and approximates the repulsive term by negative sampling.

The two differ less than their outputs suggest. Böhm, Berens and Kobak (*JMLR* 2022) show that neighbour embeddings lie on an attraction-repulsion spectrum parameterized by the relative weight of attractive and repulsive forces, that Laplacian eigenmaps, UMAP and t-SNE occupy different points on it, and that moving along the spectrum by changing the exaggeration parameter reproduces the characteristic appearance of each method. UMAP's more clustered appearance follows from its position on that spectrum, set largely by negative sampling, rather than from a different model of the data.

Three published critiques bound what the resulting picture means.

**Initialization, not optimization, determines global structure.** Kobak and Linderman (*Nat. Biotechnol.* 2021) show that the reported superiority of UMAP at preserving global structure disappears when both methods use informative initialization. With Laplacian-eigenmap initialization, UMAP's Pearson correlation between high-dimensional and embedded pairwise distances was 0.70, 0.57 and 0.30 on the Samusik, Wong and Han datasets, against 0.59, 0.66 and 0.28 for t-SNE with PCA initialization; with random initialization, UMAP fell to 0.41, 0.38 and 0.14 and t-SNE to 0.32, 0.36 and 0.18. Reproducibility of large-scale structure across subsamples showed the same pattern: 0.94, 0.98 and 0.49 for UMAP with Laplacian-eigenmap initialization and 0.95, 0.98 and 0.92 for t-SNE with PCA initialization, against 0.24, 0.21, 0.22 and 0.29, 0.33, 0.06 respectively with random initialization. Since scanpy and Seurat default to spectral and PCA initialization, the practical conclusion is that both tools are in the good regime and that a random-initialization embedding should not be interpreted globally at all.

**Distances in two dimensions are not interpretable.** Chari and Pachter (*PLoS Comput. Biol.* 2023) quantify the distortion. Neighbour Jaccard distance at 30 nearest neighbours between a 2D embedding and the ambient space averaged consistently above 0.7, and above 0.8 against the PCA space the embedding was computed from, for both t-SNE and UMAP and regardless of the initial PCA dimension. The correlation of cell-type neighbour rankings, derived from average inter-type distances across replicate embeddings, was at most 0.4 for PCA-preprocessed 2D embeddings, at least 33% below higher-dimensional PCA spaces, with some correlations reversed in sign. The ratio of maximum to minimum pairwise distance increased 4- to 200-fold relative to PCA or ambient space. Upwards of 2.5 million groups of 3 to 8 cells that were either uniformly near or uniformly far in ambient space showed the same dispersion in 2D, so the distinction was lost. The theoretical floor is a Johnson-Lindenstrauss bound: preserving pairwise distances among 10,000 cells within a 20% margin requires at least 1,842 dimensions.

Their constructive demonstration, "Picasso", fits cells to an arbitrary target shape (an elephant, a flower) while optimizing ambient distance preservation, and achieves inter-type distance correlations comparable to t-SNE and UMAP with better intra-type correlations on all three datasets tested. If an arbitrary shape scores as well on the fidelity metrics as the standard embeddings, the shape of a standard embedding is not evidence about the data.

**Parameter choices move clusters.** Changing perplexity or `n_neighbors` changes which clusters appear adjacent and whether they overlap, so inter-cluster placement reflects tuning as much as biology. Statistical approaches exist for detecting which cells are misplaced: scDEED (Xia et al., *Nat. Commun.* 2024) scores each cell by the agreement between its embedding neighbourhood and its pre-embedding neighbourhood against a permutation null and uses the count of dubious cells to select hyperparameters.

What the embedding does support: that cells assigned to one cluster form a contiguous region, which is a weak sanity check on the clustering; that a batch is or is not mixed, with the caveat that the same integration can look mixed or unmixed depending on the embedding (Chari and Pachter, 2023), so mixing must also be quantified in the PC or latent space (Ch. 62); and that a continuum rather than discrete groups is present, which is better tested with the methods of Ch. 65. What it does not support: that cluster A is more similar to B than to C, that a bridge between clusters is a transitional state, that the relative sizes of visual blobs reflect population sizes, or that the absence of visual separation means two cell types are similar. Every quantitative claim should be made on the kNN graph, the principal components or the latent space, with the embedding used only to display it.
