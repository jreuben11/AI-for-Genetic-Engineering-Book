# Chapter 69 - Deconvolution and Resolution Enhancement

- [The platform effect](#the-platform-effect)
  - [RCTD](#rctd)
  - [cell2location](#cell2location)
  - [Implementation](#implementation)
- [Other model families](#other-model-families)
  - [CARD: spatial smoothing of proportions](#card-spatial-smoothing-of-proportions)
  - [Tangram: mapping rather than regression](#tangram-mapping-rather-than-regression)
  - [SPOTlight and SPACEL](#spotlight-and-spacel)
- [Single-cell-resolution deconvolution](#single-cell-resolution-deconvolution)
  - [Redeconve](#redeconve)
  - [scResolve](#scresolve)
  - [Resolution enhancement by subspot modelling](#resolution-enhancement-by-subspot-modelling)
- [Foundation-model deconvolution](#foundation-model-deconvolution)
- [The benchmark](#the-benchmark)
- [Running the tools](#running-the-tools)
- [Where deconvolution fails](#where-deconvolution-fails)

A sequencing-based capture feature (Ch. 67) measures the pooled transcriptome of whatever tissue overlapped it. A 55 µm Visium spot covers roughly 1-10 cells in human cortex and tens in denser tissue, so its count vector is a mixture. Deconvolution recovers the composition of that mixture from the count vector plus a single-cell reference of the same tissue (Ch. 60-63).

Two distinct quantities are called the answer, and conflating them is the most common error in applied work. *Proportions* $\beta_{sk} \ge 0$ with $\sum_k \beta_{sk} = 1$ say what fraction of the spot's expression each cell type accounts for. *Absolute abundances* $w_{sf} \ge 0$ say how many cells of type $f$ are at location $s$. The two differ because cell types differ in total RNA content by an order of magnitude: a proportion of 0.5 for a neuron and 0.5 for a microglial cell at the same spot does not mean one of each. Methods that estimate proportions (RCTD, CARD, SPOTlight, SPACEL) and methods that estimate abundances (cell2location) are not interchangeable, and converting between them requires per-type RNA content, which is itself estimated from the reference and inherits its biases.

## The platform effect

The reference and the spatial assay use different chemistry. Visium captures polyadenylated RNA from permeabilized tissue onto surface probes; droplet scRNA-seq captures it from dissociated cells in an emulsion; snRNA-seq captures only nuclear RNA and is depleted of mature cytoplasmic transcripts. The result is a gene-specific multiplicative discrepancy between reference and spatial measurement that is not a batch effect in the usual sense (Ch. 62) because it does not act on cells, it acts on genes.

Ignoring it biases proportions toward cell types whose markers happen to be efficiently captured by the spatial chemistry. Every serious method handles it explicitly, and the handling is what distinguishes the model families.

### RCTD

RCTD (Cable et al., *Nat. Biotechnol.* 2022; bioRxiv 2020.05.07.082750) models counts as Poisson with a log-normal mean, which marginalizes to a Poisson-lognormal. For pixel $i$ and gene $j$,

$$Y_{ij} \sim \text{Poisson}(\lambda_{ij}), \qquad \log \lambda_{ij} = \log N_i + \alpha_i + \gamma_j + \varepsilon_{ij} + \log\!\Big(\sum_{k=1}^{K} \beta_{ik}\, \mu_{kj}\Big)$$

with $\beta_{ik} \ge 0$ and $\sum_k \beta_{ik} = 1$. Here $\mu_{kj}$ is the reference mean expression of gene $j$ in type $k$, $N_i$ is the pixel's total UMI count, $\alpha_i$ is a fixed pixel effect, $\gamma_j \sim N(0, \sigma_\gamma^2)$ is the gene-specific platform random effect, and $\varepsilon_{ij} \sim N(0, \sigma_\varepsilon^2)$ is gene-and-pixel overdispersion. Both normal terms are replaced in the implementation by heavier-tailed Cauchy-Gaussian approximations, because real discrepancies have fat tails.

Fitting is three-stage maximum likelihood, not EM. First $\mu_{kj}$ is set to the average normalized expression per reference type, with genes filtered by expression level and fold change. Second, the spatial data are collapsed to a single pseudo-bulk profile $S_j$ and $\beta_0$, $\beta_k$, $\sigma_\gamma$ and then $\gamma_j$ are fitted to it. Third, with $\gamma_j$ plugged in, $\alpha_i$, $\beta_{ik}$ and $\sigma_\varepsilon$ are fitted per pixel by quadratic programming (`quadprog`, with modified DWLS code for the sequential QP).

RCTD also offers a doublet mode for near-single-cell platforms such as Slide-seq, restricting each pixel to at most two types. For each $k$ it computes the single-type log-likelihood $\ell(k)$, for each pair $\ell(k, \ell)$, and selects the model maximizing likelihood minus a penalty $V \cdot p$ in the number of types $p$, AIC-style, with $V = 25$ chosen from simulation; a threshold $\delta = 10$ labels calls confident or unconfident.

Reported results: platform effects between an snRNA-seq reference and scRNA-seq in cerebellum were recovered at $R^2 = 0.90$; cross-platform single-cell classification was 89.5% correct on $n = 3960$ cells; simulated singlets were classified correctly 92.8% $\pm$ 0.4% and doublets 82.8% $\pm$ 0.3% (s.e.); cell class identification on confident calls was 91.9% ($\pm$ 9.4% s.d. over 132 pairs) with 12.8% RMSE ($\pm$ 6.9%) in proportion estimation over 66 pairs; 86.9% of 11,626 cerebellar Slide-seq pixels were confidently classified.

### cell2location

cell2location (Kleshchevnikov et al., *Nat. Biotechnol.* 2022; bioRxiv 2020.11.15.378125) is a hierarchical negative-binomial generative model that estimates absolute abundance rather than proportion. For location $s$ and gene $g$,

$$d_{sg} \sim \text{NB}(\mu_{sg}, \alpha_g), \qquad \mu_{sg} = m_g \Big(\sum_{f} w_{sf}\, g_{fg}\Big) + l_s + s_g$$

where $w_{sf}$ is the abundance of reference cell type $f$ at $s$ (interpreted as a count of cells expressing signature $f$), $g_{fg}$ is the reference signature estimated from scRNA-seq by negative-binomial regression, $m_g$ is a gene-specific sensitivity scaling between technologies, $l_s$ and $s_g$ are location- and gene-specific additive shifts absorbing contaminating or free-floating RNA, and $\alpha_g$ is gene-specific overdispersion. $w$ is itself factorized into $R$ groups of co-located types (default $R = 50$), which can be read as tissue compartments.

The platform effect appears here as $m_g$, multiplicative on the signature, and the additive $s_g$ absorbs the part of the discrepancy that is not multiplicative, which is what distinguishes the parameterization from RCTD's purely multiplicative $e^{\gamma_j}$. The two are not identifiable without constraint: scaling all $w$ up and all $m_g$ down leaves $\mu$ unchanged. Identifiability comes from informative hyperpriors supplied by the user: $N_s$, the expected cells per location (from counting nuclei in the paired H&E image); $A_s$, the expected cell types per location; $Y_s$, the expected co-located groups per location; and a mean and variance for the hyperprior on $m_g$. Setting $N_s$ wrong rescales every abundance by a constant, which is why abundances from cell2location are comparable across locations within a section but not across sections processed with different $N_s$.

Inference is approximate variational, originally in `pymc3` with GPU acceleration, now in `pyro`. Reported runtime on the authors' simulation was 8.66 minutes against 14.8 hours for stereoscope on GPU. On Slide-seqV2 roughly 50% of beads contained more than one cell type. The mouse brain application mapped 59 reference types from 40,532 nuclei onto 14,968 Visium locations over 12,809 shared genes; the human lymph node application mapped 34 types from 73,260 cells onto 4,039 locations.

### Implementation

Both likelihoods are short to write directly. The Poisson fit below is the stage-2 solver, where the per-spot problem is convex in the unconstrained parameters after the softmax reparameterization and solves in a few thousand gradient steps per spot under `vmap`.

```python
from functools import partial
import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln

jax.config.update("jax_enable_x64", True)


def adam(loss_fn, params, steps: int, lr: float = 0.05):
    """Minimal Adam over a pytree of parameters. Returns params and final loss."""
    m = jax.tree.map(jnp.zeros_like, params)
    v = jax.tree.map(jnp.zeros_like, params)
    grad_fn = jax.value_and_grad(loss_fn)

    def step(carry, t):
        p, m, v = carry
        loss, g = grad_fn(p)
        m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b ** 2, v, g)
        bc1 = 1.0 - 0.9 ** (t + 1)
        bc2 = 1.0 - 0.999 ** (t + 1)
        p = jax.tree.map(lambda a, b, c: a - lr * (b / bc1) / (jnp.sqrt(c / bc2) + 1e-8),
                         p, m, v)
        return (p, m, v), loss

    (params, _, _), losses = jax.lax.scan(step, (params, m, v), jnp.arange(steps))
    return params, losses[-1]


@partial(jax.jit, static_argnames=("n_steps",))
def rctd_fit_spots(counts, mu, gamma, n_steps: int = 2000):
    """RCTD-style per-spot deconvolution with the platform effect held fixed.

        Y_sg ~ Poisson(N_s * exp(a_s) * exp(gamma_g) * sum_k beta_sk mu_kg)

    counts: (S, G) spot counts; mu: (K, G) reference means, rows summing to 1;
    gamma: (G,) log platform effect. a_s is a free per-spot log scale that
    absorbs any additive constant in gamma. Returns (S, K) proportions.
    """
    K = mu.shape[0]
    N = counts.sum(axis=1)
    eg = jnp.exp(gamma)

    def fit_one(y, n):
        def nll(p):
            beta = jax.nn.softmax(p["logit"])
            lam = n * jnp.exp(p["log_a"]) * eg * (beta @ mu)
            return jnp.sum(lam - y * jnp.log(lam + 1e-12))
        init = {"logit": jnp.zeros(K), "log_a": jnp.zeros(())}
        p, _ = adam(nll, init, n_steps, lr=0.1)
        return jax.nn.softmax(p["logit"])

    return jax.vmap(fit_one)(counts, N)


def nb_logpmf(y, mu, alpha):
    """NB with mean mu and gene-specific inverse overdispersion alpha."""
    return (gammaln(y + alpha) - gammaln(alpha) - gammaln(y + 1.0)
            + alpha * (jnp.log(alpha) - jnp.log(alpha + mu))
            + y * (jnp.log(mu) - jnp.log(alpha + mu)))


def cell2location_fit(counts, g_fg, n_cells: float = 8.0,
                      sd_cells: float = 0.5, n_steps: int = 4000):
    """MAP fit of the cell2location mean, returning absolute abundances.

        mu_sg = m_g * (sum_f w_sf g_fg) + l_s + s_g,   d_sg ~ NB(mu_sg, alpha_g)

    counts: (S, G); g_fg: (F, G) per-cell reference signatures.
    m_g and w are non-identifiable without a prior, so N_s (expected cells per
    location) enters as a log-normal prior on the per-location total.
    """
    S, G = counts.shape
    F = g_fg.shape[0]
    init = {"log_w": jnp.full((S, F), jnp.log(n_cells / F)),
            "log_m": jnp.zeros(G),
            "log_l": jnp.full(S, -2.0),
            "log_s": jnp.full(G, -5.0),
            "log_alpha": jnp.zeros(G)}

    def nll(p):
        w = jnp.exp(p["log_w"])
        mu = (jnp.exp(p["log_m"]) * (w @ g_fg)
              + jnp.exp(p["log_l"])[:, None] + jnp.exp(p["log_s"])[None, :])
        ll = jnp.sum(nb_logpmf(counts, mu + 1e-9, jnp.exp(p["log_alpha"])))
        tot = w.sum(axis=1)
        pr = jnp.sum((jnp.log(tot) - jnp.log(n_cells)) ** 2) / (2 * sd_cells ** 2)
        pr = pr + jnp.sum(p["log_m"] ** 2) / 2.0
        return -ll + pr

    p, _ = adam(nll, init, n_steps, lr=0.02)
    return jnp.exp(p["log_w"])


key = jax.random.key(0)
K, G, S, depth = 6, 400, 400, 1200.0
k1, k2, k3, k4 = jax.random.split(key, 4)
mu = jax.random.gamma(k1, 0.5, (K, G)) + 1e-3
mu = mu / mu.sum(axis=1, keepdims=True)
true_beta = jax.random.dirichlet(k2, 0.4 * jnp.ones(K), (S,))
true_gamma = 0.5 * jax.random.normal(k3, (G,))
counts = jax.random.poisson(
    k4, depth * jnp.exp(true_gamma) * (true_beta @ mu)).astype(jnp.float64)

rmse = lambda b: float(jnp.sqrt(jnp.mean((b - true_beta) ** 2)))
print(f"proportion RMSE, gamma ignored : {rmse(rctd_fit_spots(counts, mu, jnp.zeros(G))):.4f}")
print(f"proportion RMSE, gamma known   : {rmse(rctd_fit_spots(counts, mu, true_gamma)):.4f}")

# reference signature is per cell: at 8 cells and 1200 counts per spot, 150 each
w = cell2location_fit(counts[:100], 150.0 * mu * jnp.exp(true_gamma), n_cells=8.0)
prop = w / w.sum(axis=1, keepdims=True)
print(f"cell2location proportion RMSE  : "
      f"{float(jnp.sqrt(jnp.mean((prop - true_beta[:100]) ** 2))):.4f}")
print(f"cell2location total cells/spot : {float(jnp.mean(w.sum(axis=1))):.2f}")
# proportion RMSE, gamma ignored : 0.0210
# proportion RMSE, gamma known   : 0.0162
# cell2location proportion RMSE  : 0.0193
# cell2location total cells/spot : 7.67
```

Two properties of the platform effect show up immediately. Knowing $\gamma$ reduces proportion RMSE by roughly a quarter at a per-gene log-scale discrepancy of $\sigma_\gamma = 0.5$, so the correction is worth making. Estimating it is the hard part: $\gamma_j$ and the pooled composition $\beta_0$ enter the single pseudo-bulk profile only through $e^{\gamma_j}\sum_k \beta_{0k}\mu_{kj}$, which gives $G$ observations for $G + K$ parameters, so the normal prior on $\gamma$ is not a regularizer added for convenience, it is what makes the stage identified at all. Shrinking $\gamma$ too little lets it absorb composition; shrinking it too much leaves the bias in place. RCTD's $R^2 = 0.90$ for platform-effect recovery is conditional on $\sigma_\gamma$ being estimated well from the data.

The cell2location run recovers 7.67 cells per spot against a true 8 only because the prior was set to 8. With the prior at 20, every abundance scales accordingly and the proportions are unchanged, which is the identifiability statement made concrete.

## Other model families

### CARD: spatial smoothing of proportions

CARD (Ma and Zhou, *Nat. Biotechnol.* 2022) adds the constraint that neighbouring spots have similar composition. The observation model is non-negative matrix factorization with Gaussian error, $X = BV^\top + E$ with $E_{gi} \sim N(0, \sigma_e^2)$, $B$ the $G \times K$ reference basis and $V$ the $N \times K$ composition matrix constrained non-negative. The spatial prior is conditional autoregressive:

$$V_{ik} = b_k + \phi \sum_{j \neq i} \tilde{W}_{ij}(V_{jk} - b_k) + \epsilon_{ik}, \qquad \epsilon_{ik} \sim N(0, \sigma_{ik}^2)$$

with $\tilde{W}_{ij} = W_{ij}/W_{i+}$ the row-standardized weight matrix from a Gaussian kernel on inter-spot Euclidean distance, and the variance constraint $\sigma_{ik}^2 = \lambda_k / W_{i+}$ enforcing the symmetry $\tilde{W}_{ij}\sigma_{jk}^2 = \tilde{W}_{ji}\sigma_{ik}^2$ that makes the joint prior proper. Marginally, $V_k \sim \text{MVN}(b_k \mathbf{1}_N, (I_N - \phi\tilde{W})^{-1} M_k)$ with $M_k = \text{diag}(\sigma_{1k}^2, \dots, \sigma_{Nk}^2)$. The spatial autocorrelation parameter $\phi$ is estimated, so $\phi \to 0$ recovers unsmoothed NMF and the model degrades gracefully on tissue with no spatial structure. Inference is constrained maximum likelihood by multiplicative NMF updates that never form the covariance inverse, implemented in C++ behind Rcpp.

Reported median RMSE in the first simulation scenario: CARD 0.079, RCTD 0.086, stereoscope 0.096, SPOTlight 0.118, with CARD ahead by roughly 5-40% depending on scenario. CARD also imputes composition at unmeasured locations by the CAR conditional mean $V^*_k = b_k\mathbf{1}_{N^*} + \Sigma_{no}\Sigma_{oo}^{-1}(V_k - b_k\mathbf{1}_N)$ on a denser grid inside a concave hull of the tissue, using a 10-nearest-neighbour approximation to $\Sigma$; imputation accuracy was Pearson 0.44-0.56 in mouse olfactory bulb and 0.29-0.52 in PDAC across 1-20% masking. CARDfree drops the reference entirely and takes only a marker gene list, at the cost of requiring manual labelling of the resulting factors.

### Tangram: mapping rather than regression

Tangram (Biancalani et al., *Nat. Methods* 2021) does not fit proportions. It learns a mapping matrix $M$ of cells by voxels, parameterized as a softmax over voxels so each cell's assignment probabilities sum to 1, by minimizing

$$\Phi(M) = \text{KL}(m \,\|\, d) - \sum_k \cos\!\left((M^\top S)_{*,k},\, G_{*,k}\right) - \sum_j \cos\!\left((M^\top S)_{j,*},\, G_{j,*}\right)$$

where $S$ is the single-cell expression matrix, $G$ the spatial matrix, $m$ the predicted per-voxel cell density from column-averaged mapping probabilities and $d$ the expected density. The first cosine term matches each shared gene's spatial pattern, the second matches each voxel's expression profile; an entropy regularizer on $M$ is available but was not needed in the published applications. A variant adds a learned per-cell filter $f = \sigma(\tilde f)$ with a count term $|\sum_i f_i - n_{\text{target}}|$ and a binarizing regularizer $\sum_i (f_i - f_i^2)$, used when there are more reference profiles than spatial cells.

Annotations transfer as $A_{\text{transf}} = M^\top A$ for any cells-by-annotation matrix $A$, which is how Tangram performs deconvolution: in Visium mode it first assigns each voxel a discrete cell count taken from H&E segmentation, then deterministically maps cells within each voxel, with the within-voxel identity assignment random. Reported results: on MERFISH mouse motor area, 75% of 253 held-out genes reached spatial correlation above 40%; on Visium, the 90th quantile of training-gene correlation exceeded 62% and 50% of 29,816 test genes exceeded that threshold, with 98% of non-sparse genes (sparsity below 50%) predicted correctly, against roughly 80% of the Visium transcriptome being highly sparse. Runtime is about a hundred thousand cells in a few minutes on a single P100.

The deconvolution mode's dependence on an external cell count is the same dependence as cell2location's $N_s$, arrived at by a different route, and it inherits the segmentation error of Ch. 68.

### SPOTlight and SPACEL

SPOTlight (Elosua-Bayes et al., *Nucleic Acids Res.* 2021) is seeded NMF regression: non-negative matrix factorization is run on the reference with topic profiles initialized from cell-type marker genes rather than at random, so that factors correspond to types without post-hoc labelling, and each spot is then fitted onto the resulting topic profile matrix by non-negative least squares, with low-weight contributions filtered out. It is fast and has no spatial or platform model, which is why it ranks mid-field in independent benchmarks.

SPACEL (Xu et al., *Nat. Commun.* 14, 7603, 2023) is a three-module toolkit. Spoint deconvolves: pseudo-spots are simulated from scRNA-seq with the number of cells per spot drawn from $N(10, 5^2)$, a VAE with hidden layers 128-64-128 produces latent features, a three-layer 512-unit ReLU network with softmax output predicts proportions, and a maximum mean discrepancy loss aligns hidden features between simulated and real spots, which is domain adaptation standing in for an explicit platform model. On 32 simulated datasets Spoint reported average PCC 0.73, SSIM 0.69, RMSE 0.05, JSD 0.41 and accuracy score 0.93 against 0.24-0.82 for ten comparators; on the 12-slice DLPFC data with 56 cell types, average accuracy score 0.60 against 0.30-0.48. Splane performs cross-slice domain identification from composition rather than expression (Ch. 70) and Scube does 3D slice alignment.

## Single-cell-resolution deconvolution

### Redeconve

Redeconve (Zhou et al., *Nat. Commun.* 14, 2023, doi 10.1038/s41467-023-43600-9) removes the clustering step. Instead of deconvolving against $K$ cell-type averages, it deconvolves against every individual reference cell, solving per spot

$$\min_{\beta \ge 0} \ \sum_j \Big(y_j - \sum_i x_{ij}\beta_i\Big)^2 + c \sum_{i_1 \neq i_2} R_{i_1 i_2}(\beta_{i_1} - \beta_{i_2})^2$$

where $R_{i_1 i_2}$ is the Pearson correlation between reference cells $i_1$ and $i_2$ when positive and 0 otherwise. Cells of the same type have nearly collinear profiles, so unregularized regression gives unstable coefficients; the penalty couples correlated cells and stabilizes the solution while leaving residuals almost unchanged. Negatively correlated pairs are unpenalized. The default $c = c_0 \cdot n_{\text{genes}}/n_{\text{cells}}^2$ with $c_0 = 10^5$; an autoselection mode sweeps 0.01$\times$ to 100$\times$ the default and takes the value where the residual's slope with respect to $c$ is steepest. The problem is a quadratic program, solved by `solve.QP`.

Resolution is therefore in cell *states* rather than types: 249 states from 9 types in breast cancer, 1,000 states from 14 types in mouse cerebellum, 159 from 17 in lymph node. Reported results: mean cosine similarity 0.868 on lymph node reconstruction; on Xenium breast cancer, better cell-type proportions than deconvolution-based comparators on more than 60% of spots and than mapping-based comparators on more than 70%; on PDAC, first rank for 13 of 20 cell types and top three for all 20; an L0 norm (types per spot) of 4 to 32 on lymph node where most comparators assigned nearly all types to every spot. Reference sets were subsampled to about 1,000 cells, which is the practical ceiling: the QP is over $n_{\text{cells}}$ variables per spot.

### scResolve

scResolve (bioRxiv 2023.12.18.572269; *Cell Rep. Methods* 2024) takes a different route, going through the image. XFuse infers per-pixel expression from spot-level counts plus the paired histology, SCS segments nuclei from the stain and assigns subcellular positions with a transformer, and pixel expression is summed within each segmented boundary to give per-cell profiles. On 500 simulated cells it recovered 491 at their original locations with 467 (95.11%) assigned the correct type against 14.29% for random assignment, average expression correlation 0.98, and spot-composition MSE 0.066 and PCC 0.95 against 0.85 and 0.46 for stereoscope, the best comparator. On simulated rare types at 2.5% abundance it reported MSE 0.13 and PCC 0.97 against stereoscope's 1.50 and 0.47, with stereoscope and cell2location each recovering only one of two rare types. On human breast cancer it gave 2.73-fold epithelial enrichment in tumour regions against 1.77-fold for raw spots, and in IPF the spatial correlation between primary and secondary senescent cell density was PCC 0.89 against 0.10 at spot level.

That last pair of numbers is also the warning. Recovered single cells inherit the smoothness of the super-resolved expression field, and a correlation that rises from 0.10 to 0.89 after super-resolution is partly a measurement of the interpolation. Resolution enhancement adds no transcripts; it redistributes the ones measured according to a model of where they should be. Cross-validation against held-out spots (as CARD does for imputation) bounds how much of the gain is real, and reporting enhanced results without it is not interpretable.

### Resolution enhancement by subspot modelling

BayesSpace (Zhao et al., *Nat. Biotechnol.* 2021) splits each Visium spot into 6 subspots and each ST spot into 9, treats subspot expression as latent, initializes it at the spot's principal components and updates it by Metropolis-Hastings with zero-sum Gaussian jitter so that the spot total is preserved, under a weak Gaussian prior keeping subspot values near the spot value. Gene-level values at subspot resolution come from a regression (linear or XGBoost) trained to predict measured spot expression from spot PCs, applied to enhanced subspot PCs. Its clustering model is covered in Ch. 70. The constraint-preserving jitter is the honest part of the construction: it makes explicit that no information is created, only reapportioned under a spatial smoothness assumption.

Visium HD (Ch. 67), with 2 µm capture squares, removes much of the motivation for subspot enhancement on new data while leaving it relevant for the large body of archival 55 µm Visium.

## Foundation-model deconvolution

UniCell Deconvolve (Charytonowicz et al., *Nat. Commun.* 2023) replaces the reference with a trained network. UCDBase takes normalized expression over 28,867 genes and outputs fractions over 840 cell types through four dense layers of 8192, 4096, 2048 and 1024 ELU units and a 840-way softmax, 281,397,066 parameters in total, with a belief-propagation step projecting predictions onto the Cell Ontology so that fractions roll up consistently to parent types. Training used over 28 million annotated single cells from 898 studies, converted into 10 million synthetic mixtures: for each mixture the total cell count was drawn uniformly from 1 to 10,000 and the number of types from 1 to 32, random fractions summing to 1 were assigned, and the sampled cells averaged into one profile. The loss is a masked MSE ignoring types with zero true fraction. Inputs are scaled to 10,000 counts, log2-transformed, z-scored and min-max scaled, with 5% Gaussian noise and 20% random zeroing during training. Integrated-gradient attributions identify which genes drive each prediction.

Reported concordance correlation coefficients: PBMC 0.816 for UCDBase, comparable to cell2location; lung 0.883, retina 0.972 and PBMC 0.92 for UCDSelect, the transfer-learning variant that fits a bagged $\nu$-SVR ensemble on UCDBase intermediate features plus a user reference. On the DREAM bulk challenge UCDBase scored Pearson 0.68 over 96 mixtures, in the top half of submissions.

The spatial result is the one that matters here and it is negative: on downsampled mouse hippocampus Slide-seqV2, UCDSelect reached CCC 0.561 against 0.616 for stereoscope and 0.588 for Tangram, and on the 881-gene STARmap input UCDSelect reached only 0.64-0.658. A model trained on whole-transcriptome dissociated profiles loses its advantage when the input is sparse and spatially mixed, which is exactly the spatial regime. The reference-free property is real and useful for bulk and for tissue where no matched reference exists; it does not make the method the default for Visium.

## The benchmark

Li et al. (*Nat. Commun.* 14, 1548, 2023, doi 10.1038/s41467-023-37168-7) benchmarked **18** cellular deconvolution methods across **50 simulated and real-world datasets**, scoring by Pearson correlation, RMSE and Jensen-Shannon divergence, grouped into accuracy, robustness and usability. The methods were CARD, SPOTlight, DSTG, SpatialDWLS, SD2, NMFreg, stereoscope, Tangram, cell2location, STdeconvolve, Berglund, SpiceMix, RCTD, SpatialDecon, STRIDE, DestVI, SpaOTsc and novoSpaRc; fifteen require a matched scRNA-seq reference and three (Berglund, SpiceMix, STdeconvolve) are reference-free. Simulated data were built by binning seqFISH+ and MERFISH single-cell data into low-resolution spots (MERFISH contributing 12 samples); real data came from ST, Visium, Slide-seqV2 and Stereo-seq.

The verdict, as the Discussion states it, names **four** methods: "In general, CARD, Cell2location, Tangram, and RCTD were the best performing methods." The abstract names only three, dropping RCTD: "CARD, Cell2location, and Tangram are the best methods for conducting the cellular deconvolution task." The Discussion is where the paper states its conclusion, so the four-method set is the finding; the abstract's three is an internal inconsistency, not a demotion. Tangram and cell2location are described as succeeding in the most situations with the best performance; for robustness across resolutions, gene counts, spot counts and cell-type counts, the best group was CARD, cell2location, Tangram and SD2; for speed it was NMFreg, STRIDE and Tangram. The paper also records capabilities not captured by the three accuracy metrics: SpatialDecon and RCTD model platform effects explicitly, DestVI captures continuous within-type variation, and cell2location and SpiceMix resolve fine-grained subtypes. Performance varied across technologies, and every method category contained at least one strong performer, so category membership is not predictive.

Two qualifications are necessary before quoting the ranking. First, the paper does not state how the 50 datasets split between simulated and real, and its own figure legend refers to six technologies against seven named sources, so the dataset accounting is not internally consistent. Second, simulated spots built by binning image-based single-cell data have no platform effect between reference and spatial assay, because both come from the same measurement; a benchmark weighted toward such data systematically underweights the one modelling component that distinguishes RCTD, SpatialDecon and cell2location from plain regression.

| Method | Target | Likelihood | Platform effect | Spatial prior | Source for figures |
|---|---|---|---|---|---|
| NNLS / NMFreg | Proportion | Gaussian | None | None | Li et al. 2023 |
| SPOTlight | Proportion | Gaussian (NMF + NNLS) | None | None | Elosua-Bayes et al. 2021 |
| RCTD | Proportion | Poisson-lognormal | Gene random effect $\gamma_j$, normal prior | None | Cable et al. 2022 |
| cell2location | Abundance | Negative binomial | Multiplicative $m_g$ + additive $s_g$ | Co-location groups, $R{=}50$ | Kleshchevnikov et al. 2022 |
| CARD | Proportion | Gaussian (NMF) | None | CAR prior, $\phi$ estimated | Ma and Zhou 2022 |
| Tangram | Mapping | Cosine + KL, not a likelihood | None | Via density term $d$ | Biancalani et al. 2021 |
| SPACEL / Spoint | Proportion | MMD domain adaptation | Implicit, via adaptation | Separate module (Splane) | Xu et al. 2023 |
| Redeconve | Per-cell abundance | Gaussian + similarity penalty | None | None | Zhou et al. 2023 |
| scResolve | Per-cell profile | Via XFuse + SCS | Inherited from XFuse | Implicit in image model | bioRxiv 2023.12.18.572269 |
| UCDeconvolve | Proportion | Masked MSE, reference-free | Learned from corpus | None | Charytonowicz et al. 2023 |

## Running the tools

```bash
# cell2location: estimate reference signatures, then map
python - <<'PY'
import scanpy as sc
from cell2location.models import RegressionModel, Cell2location
from cell2location.utils.filtering import filter_genes

ref = sc.read_h5ad("reference_scrnaseq.h5ad")
ref = ref[:, filter_genes(ref, cell_count_cutoff=5,
                          cell_percentage_cutoff2=0.03, nonz_mean_cutoff=1.12)]
RegressionModel.setup_anndata(ref, batch_key="sample", labels_key="cell_type")
reg = RegressionModel(ref)
reg.train(max_epochs=250, use_gpu=True)
ref = reg.export_posterior(ref, sample_kwargs={"num_samples": 1000, "use_gpu": True})
sig = ref.varm["means_per_cluster_mu_fg"]

st = sc.read_visium("outs/")
st.var_names_make_unique()
shared = st.var_names.intersection(sig.index)
st, sig = st[:, shared], sig.loc[shared]
Cell2location.setup_anndata(st, batch_key=None)
# N_cells_per_location from nuclei counted in the paired H&E, not guessed
mod = Cell2location(st, cell_state_df=sig,
                    N_cells_per_location=8, detection_alpha=20)
mod.train(max_epochs=30000, batch_size=None, train_size=1, use_gpu=True)
st = mod.export_posterior(st, sample_kwargs={"num_samples": 1000,
                                             "batch_size": mod.adata.n_obs,
                                             "use_gpu": True})
st.obs[sig.columns] = st.obsm["q05_cell_abundance_w_sf"].values
st.write("visium_cell2location.h5ad")
PY
```

```r
# RCTD (spacexr): doublet mode for near-single-cell platforms
library(spacexr)
ref <- Reference(ref_counts, as.factor(ref_celltypes), ref_nUMI)
puck <- SpatialRNA(coords, sp_counts, colSums(sp_counts))
rctd <- create.RCTD(puck, ref, max_cores = 8,
                    UMI_min = 100, CELL_MIN_INSTANCE = 25)
rctd <- run.RCTD(rctd, doublet_mode = "doublet")   # "full" for Visium-sized spots
w <- normalize_weights(rctd@results$weights)

# CARD: spatial CAR prior, then imputation onto a denser grid
library(CARD)
obj <- createCARDObject(sc_count, sc_meta, spatial_count, spatial_location,
                        ct.varname = "cellType", ct.select = unique(sc_meta$cellType),
                        sample.varname = "sampleInfo", minCountGene = 100,
                        minCountSpot = 5)
obj <- CARD_deconvolution(obj)
obj <- CARD.imputation(obj, NumGrids = 2000, ineibor = 10)
```

`doublet_mode = "doublet"` is correct for Slide-seq and Stereo-seq bins approaching one cell and wrong for 55 µm Visium, where `full` mode should be used; running doublet mode on Visium forces every spot into at most two types and manufactures spurious homogeneity. `N_cells_per_location` in cell2location and `NumGrids` in CARD are the two parameters most often left at tutorial defaults, and both change the interpretation of the output rather than merely its precision.

## Where deconvolution fails

**Missing cell types.** Every reference-based method decomposes the spot onto the span of the reference profiles. A cell type absent from the reference has its expression distributed across whatever reference types best approximate it, with no indication that this happened. Residual diagnostics catch gross cases; a type that is a convex combination of reference types in expression space is undetectable. Reference-free methods (STdeconvolve, CARDfree, Berglund) avoid this and pay for it in interpretability, since their factors require manual labelling.

**Reference composition bias.** Dissociation kills cell types differentially (Ch. 60): neurons and adipocytes are under-recovered, immune cells over-recovered. The reference means $\mu_{kj}$ come from surviving cells, so types whose dissociation-surviving subpopulation is unrepresentative get a systematically wrong signature. snRNA-seq references avoid the survival bias and introduce a much larger platform effect, trading one problem for the other.

**Proportions read as counts.** The literature routinely plots RCTD or CARD proportions as if they were cell densities. For types differing several-fold in RNA content this is simply wrong, and the direction of the error is predictable: high-RNA types are overstated. cell2location's abundances are the correct quantity but are conditional on $N_s$.

**Smoothing priors hide boundaries.** CARD's CAR prior and Splane's smoothness loss improve average accuracy by borrowing strength across neighbours. At a sharp interface, such as the tumour-stroma boundary that is often the biological question, they blur it. $\phi$ is estimated globally, so a tissue with both smooth and sharp regions gets a single compromise. Reporting results at a boundary from a spatially smoothed deconvolution requires showing the unsmoothed fit alongside.

**Benchmark circularity.** Simulated spots built by summing single cells from the same reference used for deconvolution test the optimizer, not the model. The components that matter in practice, platform effect, missing types and reference composition bias, are all absent by construction. Of the comparisons above, those on Xenium or MERFISH ground truth with an independently generated reference are the only ones that bear on real performance, and they are a small minority.
