# Chapter 70 - Spatial Domains and Spatially Variable Genes

- [Domain detection](#domain-detection)
  - [BayesSpace: a Potts prior over labels](#bayesspace-a-potts-prior-over-labels)
  - [SpaGCN: histology as a third coordinate](#spagcn-histology-as-a-third-coordinate)
  - [STAGATE: learned attention over a spatial neighbour network](#stagate-learned-attention-over-a-spatial-neighbour-network)
  - [SEDR: separate expression and graph embeddings](#sedr-separate-expression-and-graph-embeddings)
  - [Splane: domains from composition, across slices](#splane-domains-from-composition-across-slices)
  - [The benchmark](#the-benchmark)
- [Spatially variable genes](#spatially-variable-genes)
  - [What the test actually asks](#what-the-test-actually-asks)
  - [SpatialDE: Gaussian-process variance decomposition](#spatialde-gaussian-process-variance-decomposition)
  - [SPARK and SPARK-X](#spark-and-spark-x)
  - [Moran's I and Geary's C](#morans-i-and-gearys-c)
  - [Multiple testing](#multiple-testing)
- [Running the tools](#running-the-tools)
- [Where this fails](#where-this-fails)

Two unsupervised questions follow directly from a spatial expression matrix with coordinates. *Domain detection* partitions locations into contiguous regions of coherent expression, recovering tissue architecture (cortical layers, tumour nests, germinal centres) without annotation. *Spatially variable gene* (SVG) detection tests each gene for dependence between its expression and position, returning a ranked list rather than a partition. The first is clustering with a spatial prior; the second is a per-gene hypothesis test with a spatial alternative.

Clustering expression alone (Ch. 61) produces domains that are speckled: adjacent spots of the same tissue layer land in different clusters because their count vectors differ by sampling noise, and the resulting map has no contiguity even though tissue does. Every method below adds spatial information, and they differ in where it enters: in the graph, in the attention weights, in the prior over labels, or in the input features.

## Domain detection

### BayesSpace: a Potts prior over labels

BayesSpace (Zhao et al., *Nat. Biotechnol.* 2021) is the most explicitly statistical of the group. Each location $i$ is represented by its top principal components $y_i$, modelled conditionally on cluster label $z_i = k$ and a location-specific scale $w_i$ as

$$y_i \mid z_i = k, w_i \sim N\!\left(\mu_k,\; \Lambda^{-1}/w_i\right), \qquad w_i \sim \text{Gamma}(\nu/2, \nu/2)$$

with $\nu = 4$. Marginalizing $w_i$ gives a multivariate $t$ likelihood, so outlying locations are downweighted rather than forcing a cluster. The precision $\Lambda$ is shared across clusters with a Wishart prior ($\alpha = 1$, $\beta = 0.01$), and $\mu_k \sim N(\mu_0, \Lambda_0^{-1})$ with $\Lambda_0 = 0.01 I$.

Spatial information enters as a Potts prior on the label field: the log prior is proportional to $\gamma$ divided by the number of neighbours, times the count of neighbour pairs sharing a label. Neighbours are lattice-adjacent, 4 for the square ST array and 6 for the hexagonal Visium array. Inference is MCMC: Gibbs updates for $\mu_k$, $\Lambda$ and $w_i$, Metropolis-Hastings for each $z_i$ using likelihood and spatial prior jointly, initialized from `mclust`. The number of clusters is set externally or read off the elbow of the pseudo-log-likelihood curve.

On DLPFC sample 151673, reported ARI against manual layer annotation was 0.55 for BayesSpace, 0.42 for SC3, 0.42 for `mclust` and 0.37 for stLearn, with BayesSpace highest across all 12 samples. BayesSpace also performs subspot resolution enhancement, covered in Ch. 69.

The Potts prior's $\gamma$ is a single global smoothness parameter. Tissue with both diffuse and sharp architecture is forced to one value, and raising $\gamma$ to clean up speckle simultaneously erodes genuinely small domains.

### SpaGCN: histology as a third coordinate

SpaGCN (Hu et al., *Nat. Methods* 2021) builds one undirected weighted graph over spots from expression, coordinates and histological pixel intensity, then runs graph convolution so each spot's representation aggregates its neighbourhood. Histology enters geometrically: the mean RGB intensity in a square of side $\beta$ pixels around each spot (default $\beta = 49$) is folded into a third coordinate, scaled by $\alpha$ so that $\alpha = 1$ puts histology on the same scale as the $(x, y)$ pixel coordinates and larger values weight it more. Edge weights decay with Euclidean distance in that three-dimensional space under a characteristic length $l$, which is not chosen by hand: `search_l` solves for the $l$ at which neighbourhoods contribute a target fraction $p$ of total expression (default $p = 0.5$), returning values around 124 pixel units on the tutorial Visium data. Clustering is Louvain initialization followed by DEC-style iterative self-training, with `search_res` bisecting the Louvain resolution to hit a requested cluster count.

SpaGCN's second output is domain-guided SVG detection, which is differential expression between a domain and its neighbouring domains rather than a spatial autocorrelation test. The published filter requires adjusted $p < 0.05$ together with in-group expressing fraction above 0.8, in-group to out-group fraction ratio above 1, and fold change above 1.5. Genes passing for a domain can be combined into *meta-genes*, logical combinations that mark a domain no single gene marks.

Putting histology into the distance metric is the design's strength and its exposure. Where the stain tracks the biology (cortical layers, necrotic cores) it adds real information unavailable in a 300-gene panel. Where it does not (fat, artefact, fold, uneven staining) it imposes structure that expression does not support, and $\alpha$ has no principled setting.

### STAGATE: learned attention over a spatial neighbour network

STAGATE (Dong and Zhang, *Nat. Commun.* 13, 2022) replaces fixed edge weights with learned ones. A spatial neighbour network links locations within Euclidean radius $r$ ($A_{ij} = 1$), undirected and with self-loops; for Visium $r$ is set to give the six nearest neighbours, otherwise to give 6-15 neighbours on average. A graph attention autoencoder with encoder 512 $\to$ 30 computes, for each edge, a score $e_{ij}$ as a sigmoid of a learned vector applied to the summed transformed embeddings of $i$ and $j$, softmax-normalized over each location's neighbours. The decoder mirrors the encoder with tied weights ($\bar{W} = W^\top$) and reuses the attention weights, and the loss is the sum of squared reconstruction errors on the top 3,000 highly variable genes. Training is Adam at learning rate $10^{-4}$, weight decay $10^{-4}$, ELU activations, 500 iterations.

An optional cell-type-aware pruning step, intended mainly for Visium, pre-clusters by Louvain at resolution 0.2 on PCA embeddings and removes edges between spots in different pre-clusters; attention is computed on both the original and pruned networks and combined as $(1-\alpha)\,\text{att}_{\text{spatial}} + \alpha\,\text{att}_{\text{aware}}$ with $\alpha = 0.5$ by default, and training runs 1,000 iterations.

Reported ARI on DLPFC section 151676: STAGATE 0.60, BayesSpace 0.44, SpaGCN 0.44, SEDR 0.42, SCANPY 0.29. On the largest real dataset tested (over 50,000 spots) STAGATE ran in about 40 minutes; on simulated Visium-like data, 50,000 spots took under 40 minutes and about 4 GB of GPU memory, with memory growing close to linearly in spot count, which the authors name as the bottleneck for larger arrays.

Learned attention does not escape the smoothing trade-off, it parameterizes it. The attention weights are driven by reconstruction, so a sharp boundary is preserved only when the two sides reconstruct better with low mutual attention, which requires enough expression contrast to overcome noise.

### SEDR: separate expression and graph embeddings

SEDR (Xu et al., *Genome Medicine* 16, 2024) keeps the two information sources in separate latent spaces and concatenates them. A masked deep autoencoder (two fully connected layers) encodes expression into $Z_f$, trained by replacing a random subset of locations' expression vectors with a learnable vector and reconstructing them, which is a self-supervised masking objective rather than plain reconstruction. A variational graph autoencoder then runs a two-layer GCN over the spatial $k$-nearest-neighbour graph with $Z_f$ as node features, outputting a mean and log-variance whose reparameterization gives $Z_g$, trained with adjacency cross-entropy plus a KL term against a Gaussian prior. The final representation is $Z = [Z_f, Z_g]$. Clustering uses Deep Embedded Clustering: $k$-means initializes the centres, soft assignments come from a Student's $t$ kernel, a sharpened auxiliary target is formed, and the model and centres are optimized jointly against the KL divergence between the two. A GCN decoder is used for clustering and a linear decoder for imputation, to avoid over-smoothing.

Across the 12 DLPFC sections SEDR's six metrics were significantly higher than the comparators except DeepST and STAGATE, against which its medians were higher but not significantly so, with the RNA-only Seurat baseline worst. Over a sweep of $k$, SEDR's lowest median ARI (0.532 at $k = 14$) exceeded STAGATE's best (0.50 at $k = 18$), which is the more useful statement: the method is less sensitive to the neighbourhood size than its competitors.

### Splane: domains from composition, across slices

Splane, the second SPACEL module (Xu et al., *Nat. Commun.* 14, 7603, 2023), takes cell-type composition rather than expression as input, using proportions from Spoint (Ch. 69). A 5-layer GCN with a Chebyshev filter ($K = 2$) over a $k$-nearest-neighbour graph ($k = 25$ for single-cell data, 6 for Visium) produces latent features under a cosine loss linking input and output layers plus a smoothness loss pulling each location toward its neighbours; a four-layer discriminator tries to predict which slice each location came from, and the GCN is trained adversarially against it, removing slice batch effects so that several sections can be clustered jointly. $k$-means on the latent features gives domains.

Joint analysis of 12 DLPFC slices gave average Jaccard index 0.61 and median ARI 0.61 against 0.53 and 0.57 for single-slice analysis, with other methods at 0.41-0.56 and 0.36-0.54. Boundary placement error ("shifting distance") was about 50-53 µm for Splane against 75-548 µm for comparators. On 33 MERFISH slices, Splane reached JI/ARI 0.44/0.43 against STACI 0.43/0.38, STAligner 0.33/0.25 and PRECAST 0.23/0.16.

Composition-based input makes domains interpretable as niches rather than as expression clusters, and inherits every error in the deconvolution that produced the composition.

### The benchmark

Yuan et al. (*Nat. Methods* 21, 712-722, 2024) benchmarked 13 spatial clustering methods over 34 real SRT datasets, 22 additional challenging datasets including breast cancer and liver, and 145 simulated datasets testing robustness to four factors, scoring accuracy (ARI and NMI), spatial continuity, marker-gene detection, scalability and robustness, with pre- and post-processing effects separated out. The headline conclusion is that no method dominates: "existing methods were complementary in terms of their performance and functionality", with per-scenario guidance given rather than a single recommendation. Two failures were general. Methods struggled with non-continuous spatial domains, which is the common case for immune infiltration and metastatic deposits, because every spatial prior in the family above rewards contiguity. And at scale, on large MERFISH data, several methods exceeded a 5-hour limit or ran out of memory.

| Method | Where spatial information enters | Input | Cluster count | Reported DLPFC figure |
|---|---|---|---|---|
| BayesSpace | Potts prior on labels, $\gamma$ | PCs of expression | External or pseudo-likelihood elbow | ARI 0.55 on 151673 (Zhao et al. 2021) |
| SpaGCN | Graph distance including histology, $\alpha$, $\beta$, $l$ | Expression + coords + H&E | Via Louvain resolution search | ARI 0.44 on 151676 (Dong and Zhang 2022) |
| STAGATE | Learned graph attention, radius $r$ | Top 3,000 HVGs | External (clustering on embedding) | ARI 0.60 on 151676 (Dong and Zhang 2022) |
| SEDR | Variational graph autoencoder, kNN graph | Expression, masked AE | External (DEC centres) | Min median ARI 0.532 over $k$ (Xu et al. 2024) |
| Splane | GCN + smoothness + slice adversary | Cell-type composition | External ($k$-means) | Median ARI 0.61, 12 slices jointly (Xu et al. 2023) |

## Spatially variable genes

### What the test actually asks

A gene is spatially variable if its expression is statistically dependent on position. In tissue where cell types are spatially organized, which is all tissue, every cell-type marker satisfies that definition. An SVG list from cortex is therefore dominated by layer markers, and an SVG list from a tumour section by immune and stromal markers, with no spatial pattern that is not explained by composition. Three distinct questions are routinely conflated:

1. Is expression position-dependent at all? (SpatialDE, SPARK, SPARK-X, Moran's I)
2. Is expression position-dependent beyond what cell-type composition explains? (requires conditioning on composition, which none of the standard tools do by default)
3. Is expression different between predefined domains? (SpaGCN's domain-guided DE, and ordinary differential expression with domain labels)

The first is the cheapest and the least informative. Treating its output as "genes with spatial function" is the single most common misreading in the literature.

### SpatialDE: Gaussian-process variance decomposition

SpatialDE (Svensson, Teichmann and Stegle, *Nat. Methods* 2018) fits, per gene, a Gaussian process regression that splits expression variance into a spatial and a non-spatial component:

$$y \sim N\!\left(\mu \mathbf{1},\; \sigma_s^2 (\Sigma + \delta I)\right), \qquad \Sigma_{ij} = \exp\!\left(-\frac{\lVert x_i - x_j \rVert^2}{2 l^2}\right)$$

with linear-trend and periodic covariances also implemented. The quantity reported as effect size is the fraction of spatial variance,

$$\text{FSV} = \frac{1}{1 + \delta},$$

the share of expression variance attributable to the spatial term. For fixed $\delta$, $\mu$ and $\sigma_s^2$ have closed-form maximum-likelihood solutions; $\delta$ is found by gradient-based optimization and $l$ by grid search. Significance compares the full model to the null $y \sim N(\mu\mathbf{1}, \sigma^2 I)$ by likelihood ratio, with $p$-values from a $\chi^2$ distribution with one degree of freedom, and FDR controlled by Storey-Tibshirani $q$-values. Automatic expression histology (AEH) is a companion model: a spatially regularized Gaussian mixture over genes, with $K$ latent spatial patterns $\mu_k \sim N(0, \Sigma)$ under the same kernel, binary gene-to-pattern assignments $z_{g,k}$ under a uniform prior, and variational inference, so that SVGs are grouped into shared patterns instead of listed individually.

Naive evaluation of the marginal likelihood is cubic in the number of locations. SpatialDE borrows algebraic reformulations from linear mixed models in statistical genetics: one eigendecomposition $\Sigma = U\Lambda U^\top$ per length scale reduces every subsequent likelihood evaluation over $\delta$ to $O(n)$ work, because $K^{-1} = U(\Lambda + \delta)^{-1}U^\top$ and $\log|K| = \sum_i \log(\lambda_i + \delta)$. The implementation below is that reformulation, batched over genes.

```python
from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def se_kernel(coords, length_scale):
    d2 = jnp.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=-1)
    return jnp.exp(-d2 / (2.0 * length_scale ** 2))


def _profile_ll(evals, Ut_y, Ut_1, delta, n):
    """Profile log-likelihood of y ~ N(mu 1, s2 (Sigma + delta I)) in the eigenbasis.

    mu and s2 are profiled out in closed form, so the only remaining work per
    (gene, delta) pair is O(n) rather than an O(n^3) solve.
    """
    inv = 1.0 / (evals + delta)
    mu = jnp.sum(Ut_1 * inv * Ut_y) / jnp.sum(Ut_1 * inv * Ut_1)
    r = Ut_y - mu * Ut_1
    s2 = jnp.sum(r * inv * r) / n
    logdet = jnp.sum(jnp.log(evals + delta))
    return -0.5 * (n * jnp.log(2 * jnp.pi * s2) + logdet + n)


@partial(jax.jit, static_argnames=("n_delta",))
def gp_svg_test(expr, coords, length_scales, n_delta: int = 32):
    """SpatialDE-style Gaussian-process test for spatially variable genes.

    expr:          (n_genes, n_spots) variance-stabilised expression.
    length_scales: (L,) candidate squared-exponential length scales.

    Returns (lrt, fsv, best_l). lrt = 2*(ll_alt - ll_null) is compared to chi2
    with 1 df; fsv = 1/(1+delta) is the fraction of spatial variance.
    """
    n = coords.shape[0]
    deltas = jnp.exp(jnp.linspace(-6.0, 6.0, n_delta))
    ones = jnp.ones(n)

    # null model: Sigma = 0, so K = I and mu = mean(y)
    yc = expr - expr.mean(axis=1, keepdims=True)
    s2_null = jnp.sum(yc ** 2, axis=1) / n
    ll_null = -0.5 * (n * jnp.log(2 * jnp.pi * s2_null) + n)

    def for_one_l(ls):
        evals, U = jnp.linalg.eigh(se_kernel(coords, ls))
        evals = jnp.clip(evals, 0.0, None)
        Ut_y = expr @ U                                  # (G, n)
        Ut_1 = U.T @ ones                                # (n,)
        return jax.vmap(
            lambda d: jax.vmap(
                lambda uy: _profile_ll(evals, uy, Ut_1, d, n))(Ut_y))(deltas)

    ll = jax.vmap(for_one_l)(length_scales)              # (L, D, G)
    flat = ll.reshape(-1, ll.shape[-1])
    best = jnp.argmax(flat, axis=0)
    ll_alt = flat[best, jnp.arange(flat.shape[1])]
    li, di = best // n_delta, best % n_delta
    return 2.0 * (ll_alt - ll_null), 1.0 / (1.0 + deltas[di]), length_scales[li]


key = jax.random.key(1)
k1, k2, k3 = jax.random.split(key, 3)
n_spots, n_genes = 400, 300
coords = jax.random.uniform(k1, (n_spots, 2)) * 20.0
K = se_kernel(coords, 3.0) + 1e-6 * jnp.eye(n_spots)
L = jnp.linalg.cholesky(K)
spatial = (L @ jax.random.normal(k2, (n_spots, 50))).T          # 50 true SVGs
noise = jax.random.normal(k3, (n_genes - 50, n_spots))
expr = jnp.concatenate([spatial + 0.5 * jax.random.normal(k2, spatial.shape), noise])

lrt, fsv, bl = gp_svg_test(expr, coords, jnp.array([1.0, 2.0, 4.0, 8.0, 16.0]))
from jax.scipy.stats import chi2
p = 1.0 - chi2.cdf(jnp.maximum(lrt, 0.0), 1)
print(f"true SVGs : median LRT {float(jnp.median(lrt[:50])):.1f}, "
      f"median FSV {float(jnp.median(fsv[:50])):.2f}, "
      f"median length scale {float(jnp.median(bl[:50])):.1f}")
print(f"null genes: median LRT {float(jnp.median(lrt[50:])):.2f}, "
      f"fraction p<0.05 {float(jnp.mean(p[50:] < 0.05)):.3f}")
# true SVGs : median LRT 462.5, median FSV 0.89, median length scale 4.0
# null genes: median LRT -0.03, fraction p<0.05 0.020
```

Two artefacts of the construction show up in that output. The likelihood ratio can be slightly negative for null genes, because the alternative over a finite $\delta$ grid does not strictly nest the null at $\delta \to \infty$, so clipping at zero before the $\chi^2$ lookup is required. And the realized type I error of 0.020 at a nominal 0.05 is conservative, matching the behaviour reported for SpatialDE at moderate sparsity: the $\chi^2_1$ reference is a boundary approximation (the null places $\sigma_s^2$ on the boundary of the parameter space, where the correct asymptotic reference is a 50:50 mixture of $\chi^2_0$ and $\chi^2_1$), and the grid search over $l$ adds a selection effect in the other direction.

### SPARK and SPARK-X

SPARK (Sun, Zhu and Zhou, *Nat. Methods* 2020) replaces the Gaussian likelihood with an overdispersed Poisson GLMM appropriate for counts: $y_i \sim \text{Poisson}(N_i \lambda_i)$ with $\log \lambda_i = x_i^\top\beta + b_i + \varepsilon_i$, where $N_i$ is a normalization factor (total counts by default), $b \sim \text{MVN}(0, \tau_1 K(s))$ is a spatial random effect and $\varepsilon_i \sim N(0, \tau_2)$ a nugget. Ten kernels are applied one at a time, five periodic with different periodicity parameters and five Gaussian with different smoothness, each giving a $p$-value from score statistics that follow a chi-square mixture, computed by the Satterthwaite method. The ten $p$-values are combined by the Cauchy combination rule with equal weight $1/10$, which is valid under arbitrary dependence between the $p$-values, and FDR is controlled by Benjamini-Yekutieli. The exact likelihood involves an intractable $n$-dimensional integral, approximated by penalized quasi-likelihood.

SPARK-X (Zhu, Sun and Zhou, *Genome Biology* 22, 2021) abandons the generative model for a covariance test and buys three orders of magnitude of speed with it. For one gene with expression $y$ over $n$ locations and coordinate matrix $S$ ($n \times d$), it forms the projection matrices

$$E = y(y^\top y)^{-1} y^\top, \qquad \Sigma = S(S^\top S)^{-1} S^\top,$$

centres both with $H = I - \mathbf{1}\mathbf{1}^\top/n$, and tests

$$T = \frac{1}{n}\operatorname{tr}(E_C \Sigma_C).$$

Under independence of expression and location, $T$ asymptotically follows a weighted mixture of chi-squares whose weights are products of the eigenvalues of $E_C$ and $\Sigma_C$, and the $p$-value comes from Davies' exact method. The trace rewrites in terms of scalar and $d \times d$ quantities ($y^\top y$, $y^\top H y$, $S^\top S$, $S^\top H S$, $y^\top H \Sigma H y$), so spatial quantities are computed once and gene-specific work exploits sparsity. Eleven covariance matrices are used, the untransformed coordinates plus five Gaussian and five cosine transforms, each giving a $p$-value, combined by the Cauchy rule, with higher power than any single transform.

Complexity is $O(nd^2 + p\,n'd)$ in time and $O(nd^2)$ in memory, linear in the number of locations, with $p$ genes and $n'$ the average number of non-zero locations per gene. The measured consequences are large. On a simulation with 10,000 genes and 20,000 locations, SPARK-X took about 1 minute and 0.32 GB against 1,125 minutes and 21.2 GB for the Gaussian SPARK variant and 770 minutes and 55.3 GB for SpatialDE. On Slide-seq (17,729 genes, 25,551 beads), 3 minutes against 56 hours and 47 hours. On HDST (19,913 genes, 177,455 spots), 3 minutes and 0.42 GB against estimates of 114 and 80 days requiring roughly 2,100 and 3,500 GB. SpatialDE detected no spatially expressed genes at all in the Slide-seq and Slide-seqV2 data, and at 1% FDR SPARK-X found 2,336 in Slide-seq against 212 for SPARK-G.

Calibration tracks sparsity. SPARK-X $p$-values were well calibrated across sparsity levels; SPARK failed to converge for all genes under high sparsity; SPARK-G was inflated under high sparsity; SpatialDE was conservative at moderate sparsity and inflated at high sparsity. Since sparsity is a function of platform and binning (a Stereo-seq bin-20 observation carries about 346 transcripts, Ch. 67), the calibration of an SVG test is a property of the dataset, not of the tool.

### Moran's I and Geary's C

The classical spatial autocorrelation statistics require only a weight matrix $W$ over locations. Moran's I is a cross-product statistic,

$$I = \frac{n}{S_0} \cdot \frac{\sum_{i}\sum_{j} w_{ij}(x_i - \bar{x})(x_j - \bar{x})}{\sum_i (x_i - \bar{x})^2}, \qquad S_0 = \sum_i \sum_j w_{ij},$$

with $E[I] = -1/(n-1)$ under the null of no autocorrelation, so $I$ near zero means no spatial structure and $I$ toward 1 means neighbours resemble each other. Geary's C is a squared-difference statistic,

$$C = \frac{(n-1)\sum_i \sum_j w_{ij}(x_i - x_j)^2}{2 S_0 \sum_i (x_i - \bar{x})^2}, \qquad E[C] = 1,$$

with $C < 1$ indicating positive autocorrelation. The two are not redundant: $I$ is a global covariance and responds to large-scale gradients, while $C$ is built from local differences and is more sensitive to short-range structure, so a gene with a fine-grained pattern can score low on $I$ and clearly below 1 on $C$.

Both have closed-form variances under a randomization null (Cliff and Ord). For Moran's I,

$$\text{Var}(I) = \frac{n\big((n^2 - 3n + 3)S_1 - nS_2 + 3S_0^2\big) - b_2\big((n^2-n)S_1 - 2nS_2 + 6S_0^2\big)}{(n-1)(n-2)(n-3)S_0^2} - \frac{1}{(n-1)^2}$$

with $S_1 = \tfrac12\sum_{ij}(w_{ij} + w_{ji})^2$, $S_2 = \sum_i\big(\sum_j w_{ij} + \sum_j w_{ji}\big)^2$ and $b_2$ the kurtosis of $x$. The kurtosis term is why the analytic test is unreliable on raw counts: a gene detected in 3% of spots has enormous kurtosis, and the formula's correction is a second-order adjustment to a normal-theory variance, not a replacement for it.

```python
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree


def knn_weights(coords: np.ndarray, k: int = 6,
                row_standardize: bool = True) -> sparse.csr_matrix:
    """Symmetric k-nearest-neighbour weight matrix with zero diagonal."""
    n = coords.shape[0]
    _, idx = cKDTree(coords).query(coords, k=k + 1)
    rows = np.repeat(np.arange(n), k)
    cols = idx[:, 1:].ravel()
    W = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    W = W.maximum(W.T)                       # symmetrise
    W.setdiag(0.0)
    W.eliminate_zeros()
    if row_standardize:
        deg = np.asarray(W.sum(axis=1)).ravel()
        W = sparse.diags(1.0 / np.maximum(deg, 1e-12)) @ W
    return sparse.csr_matrix(W)


def morans_i(x: np.ndarray, W: sparse.csr_matrix) -> np.ndarray:
    """Moran's I for each row of x (genes) over the weight graph W."""
    n = W.shape[0]
    S0 = W.sum()
    z = x - x.mean(axis=1, keepdims=True)
    num = np.einsum("gi,gi->g", z, z @ W.T)      # sum_ij w_ij z_i z_j
    den = np.einsum("gi,gi->g", z, z)
    return (n / S0) * num / den


def gearys_c(x: np.ndarray, W: sparse.csr_matrix) -> np.ndarray:
    """Geary's C for each row of x. E[C] = 1; C < 1 is positive autocorrelation."""
    n = W.shape[0]
    S0 = W.sum()
    z = x - x.mean(axis=1, keepdims=True)
    rs = np.asarray(W.sum(axis=1)).ravel()
    cs = np.asarray(W.sum(axis=0)).ravel()
    # sum_ij w_ij (z_i - z_j)^2 expanded to avoid forming the dense difference
    quad = (z ** 2 * (rs + cs)).sum(axis=1) - 2.0 * np.einsum("gi,gi->g", z, z @ W.T)
    den = np.einsum("gi,gi->g", z, z)
    return ((n - 1) / (2.0 * S0)) * quad / den


def morans_i_analytic_z(x: np.ndarray, W: sparse.csr_matrix) -> np.ndarray:
    """Standardised Moran's I under the randomisation null (Cliff and Ord)."""
    n = W.shape[0]
    S0 = W.sum()
    Wd = W + W.T
    S1 = 0.5 * (Wd.multiply(Wd)).sum()
    rs = np.asarray(W.sum(axis=1)).ravel()
    cs = np.asarray(W.sum(axis=0)).ravel()
    S2 = float(np.sum((rs + cs) ** 2))
    z = x - x.mean(axis=1, keepdims=True)
    m2 = (z ** 2).sum(axis=1)
    b2 = n * (z ** 4).sum(axis=1) / m2 ** 2            # kurtosis per gene
    E = -1.0 / (n - 1)
    A = n * ((n ** 2 - 3 * n + 3) * S1 - n * S2 + 3 * S0 ** 2)
    B = b2 * ((n ** 2 - n) * S1 - 2 * n * S2 + 6 * S0 ** 2)
    var = (A - B) / ((n - 1) * (n - 2) * (n - 3) * S0 ** 2) - E ** 2
    return (morans_i(x, W) - E) / np.sqrt(np.maximum(var, 1e-300))


def morans_i_permutation_p(x: np.ndarray, W: sparse.csr_matrix,
                           n_perm: int = 999, seed: int = 0) -> np.ndarray:
    """One-sided permutation p-values. Shuffling location labels preserves each
    gene's marginal distribution, so sparsity and skew do not distort the null."""
    rng = np.random.default_rng(seed)
    obs = morans_i(x, W)
    ge = np.zeros_like(obs)
    for _ in range(n_perm):
        perm = rng.permutation(W.shape[0])
        ge += morans_i(x[:, perm], W) >= obs
    return (ge + 1.0) / (n_perm + 1.0)


def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    q[order] = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.clip(q, 0.0, 1.0)


rng = np.random.default_rng(0)
n_spots, n_genes, n_svg = 1200, 400, 60
coords = rng.uniform(0, 30, size=(n_spots, 2))
W = knn_weights(coords, k=6)

d2 = ((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1)
Kse = np.exp(-d2 / (2 * 2.5 ** 2)) + 1e-6 * np.eye(n_spots)
field = (np.linalg.cholesky(Kse) @ rng.standard_normal((n_spots, n_svg))).T
expr = np.vstack([rng.poisson(np.exp(0.8 * field + 1.0)),
                  rng.poisson(np.full((n_genes - n_svg, n_spots), np.e))]).astype(float)
expr = np.log1p(expr / np.maximum(expr.sum(axis=0, keepdims=True), 1) * 1e4)

I, C = morans_i(expr, W), gearys_c(expr, W)
zI = morans_i_analytic_z(expr, W)
qI = bh_fdr(morans_i_permutation_p(expr, W, n_perm=199))
print(f"SVG   : median I {np.median(I[:n_svg]):.3f}  median C {np.median(C[:n_svg]):.3f}")
print(f"null  : median I {np.median(I[n_svg:]):.4f} median C {np.median(C[n_svg:]):.3f}")
print(f"analytic z, null genes: mean {zI[n_svg:].mean():.2f}  "
      f"frac |z|>1.96 {np.mean(np.abs(zI[n_svg:]) > 1.96):.3f}")
print(f"permutation q<0.05: {int((qI[:n_svg] < 0.05).sum())}/{n_svg} true, "
      f"{int((qI[n_svg:] < 0.05).sum())}/{n_genes - n_svg} null")
# SVG   : median I 0.469  median C 0.534
# null  : median I -0.0006 median C 1.000
# analytic z, null genes: mean -0.00  frac |z|>1.96 0.026
# permutation q<0.05: 60/60 true, 1/340 null
```

### Multiple testing

Spatial transcriptomics violates two assumptions of naive multiple testing at once.

$p$-values are dependent across genes, because genes covary through cell type: if a layer-specific cell type is spatially organized, all of its markers are significant together, so the number of rejections is far from a sum of independent Bernoulli trials. Benjamini-Hochberg controls FDR under positive regression dependency, which is the right assumption here since the dependency between co-expressed markers is positive, so BH remains appropriate. SPARK's choice of Benjamini-Yekutieli is conservative by a factor of $\sum_{i=1}^{m} 1/i \approx \ln m$, which at 20,000 genes is roughly 10, and that conservatism is why SPARK's reported discovery counts are low relative to SPARK-X at matched nominal FDR.

The null is also misspecified, and differently for each method. The $\chi^2_1$ reference in SpatialDE is a boundary approximation; the Cliff-Ord variance for Moran's I is a normal-theory formula with a kurtosis correction; SPARK's Satterthwaite approximation degrades under sparsity. Permutation of location labels is the one null that is correct by construction, because it preserves each gene's marginal count distribution exactly and only destroys the coordinate association; its cost is a floor of $1/(n_{\text{perm}}+1)$ on the smallest achievable $p$-value, which for 999 permutations is $10^{-3}$ and therefore cannot support an FDR threshold over 20,000 genes without a parametric tail fit.

Power scales with the number of locations, not with biological effect size. At Visium's 5,000 spots a modest spatial signal is marginally significant; at Stereo-seq or Visium HD resolution the same signal is significant at machine precision, along with almost everything else. Ranking by $p$-value becomes uninformative in that regime, and the effect-size measures, FSV from SpatialDE and Moran's I itself, are what distinguish genes. A reported SVG count without the number of locations and the FDR threshold is not comparable to any other reported SVG count.

## Running the tools

```bash
# SPARK-X: the practical choice above ~10,000 locations
Rscript -e '
library(SPARK)
counts <- readRDS("counts.rds")          # genes x spots, raw integers
info   <- readRDS("coords.rds")          # spots x 2, matching colnames(counts)
res <- sparkx(counts, as.matrix(info), numCores = 8, option = "mixture")
out <- res$res_mtest                     # combinedPval, adjustedPval
write.csv(out[order(out$adjustedPval), ], "sparkx_svg.csv")
'

# squidpy: Moran's I and Geary's C over a Delaunay or grid neighbour graph
python - <<'PY'
import scanpy as sc, squidpy as sq
a = sc.read_h5ad("visium.h5ad")
sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
sq.gr.spatial_neighbors(a, coord_type="grid", n_neighs=6)       # "generic" + delaunay=True off-grid
sq.gr.spatial_autocorr(a, mode="moran", genes=a.var_names, n_perms=1000,
                       n_jobs=8, seed=0)
sq.gr.spatial_autocorr(a, mode="geary", genes=a.var_names, n_perms=1000, n_jobs=8)
print(a.uns["moranI"].sort_values("pval_norm_fdr_bh").head(20))
PY

# STAGATE on a Visium section
python - <<'PY'
import scanpy as sc, STAGATE_pyG as STAGATE
a = sc.read_visium("outs/"); a.var_names_make_unique()
sc.pp.highly_variable_genes(a, flavor="seurat_v3", n_top_genes=3000)
sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
STAGATE.Cal_Spatial_Net(a, rad_cutoff=150)      # ~6 neighbours at 100 um pitch
STAGATE.Stats_Spatial_Net(a)
a = STAGATE.train_STAGATE(a, n_epochs=500, device="cuda:0")
sc.pp.neighbors(a, use_rep="STAGATE"); sc.tl.leiden(a, resolution=0.6)
PY
```

`rad_cutoff` in STAGATE and `n_neighs` in squidpy are the same decision expressed twice, and both change results more than any modelling choice downstream: `Stats_Spatial_Net` prints the realized average degree and is the check that the radius corresponds to the intended neighbourhood rather than to a value copied from a tutorial on a different platform.

## Where this fails

**Domain count is an input, not an output.** BayesSpace, STAGATE, SEDR and Splane all require $K$, and SpaGCN requires it indirectly through its resolution search. The pseudo-log-likelihood elbow and silhouette-style criteria disagree routinely, and ARI against a manual annotation, the metric every benchmark reports, is computed at the annotation's own $K$. Published ARI figures therefore measure performance given the correct cluster count, which is not available on new tissue.

**Contiguity priors erase the non-contiguous.** Every method in the table rewards spatially coherent labels. Immune infiltration, micro-metastases and scattered rare populations are spatially incoherent by nature, and the benchmark of Yuan et al. found exactly this failure across methods. A domain method that does well on cortical layers says nothing about its behaviour on a tumour.

**Composition confounds SVGs.** An SVG test answers question 1 above and is routinely reported as if it answered question 2. The remedy is to condition: regress out deconvolved cell-type proportions (Ch. 69) or segmented cell-type labels (Ch. 68) before testing, and report the residual spatial signal. Few published analyses do, and gene lists that survive the conditioning are markedly shorter than those that do not.

**Histology weighting has no principle.** SpaGCN's $\alpha$ sets the exchange rate between micrometres and RGB intensity. No value is correct across stains, scanners or tissue types, and results on fold artefacts, necrosis or uneven staining will follow the artefact.

**Batch across sections.** Running a domain method per section and comparing labels is not a comparison, since cluster indices and boundaries are section-specific. Splane's slice adversary and PRECAST, STAligner and STACI exist for this, and all of them trade off removing section effect against removing genuine between-section biology, the same trade as in single-cell atlas integration (Ch. 62).

**Over-smoothing in deep graph models.** Stacking graph convolutions drives node representations toward a common value, which produces visually clean domains with eroded boundaries. SEDR uses a linear decoder for imputation specifically to avoid this, and STAGATE's cell-type-aware pruning removes edges across pre-clusters for the same reason. Both are mitigations for an architectural defect, not solutions, and neither is checked by the ARI-against-annotation metric that selects these methods in benchmarks.
