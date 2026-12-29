# Chapter 62 - Batch Correction and Atlas Integration

- [What integration methods produce](#what-integration-methods-produce)
- [Harmony: iterative soft clustering with linear correction](#harmony-iterative-soft-clustering-with-linear-correction)
- [Conditional variational autoencoders: scVI and scANVI](#conditional-variational-autoencoders-scvi-and-scanvi)
- [scArches: architectural surgery for reference mapping](#scarches-architectural-surgery-for-reference-mapping)
- [scIB and the trade-off no single score can show](#scib-and-the-trade-off-no-single-score-can-show)
- [When correction removes real biology](#when-correction-removes-real-biology)
- [Building and querying an atlas](#building-and-querying-an-atlas)

A batch effect in single-cell data is any systematic difference between groups of cells that is attributable to how they were collected rather than to what they are: dissociation protocol, chemistry version, sequencing run, donor, tissue handling time, laboratory. Integration is the attempt to produce a representation in which cells of the same biological type from different batches are neighbours and cells of different types are not. The structural difficulty is that batch and biology are almost always confounded. A donor is a batch and also a genotype; a protocol is a batch and also a selective filter on which cell types survive dissociation. No algorithm can separate variation that the experiment did not separate, and every integration method that appears to do so is imposing a prior about which differences are nuisance.

Normalization, PCA, kNN graph construction, Leiden clustering and UMAP are prerequisites here and are treated in Ch. 61; upstream quality control and doublet removal in Ch. 60. This chapter concerns what happens to the embedding afterwards.

## What integration methods produce

Methods differ in output type, and the output type determines what downstream analysis is legitimate.

| Output | Methods | Downstream use | Restriction |
|---|---|---|---|
| Corrected expression matrix | ComBat, Seurat v3 CCA, scGen, fastMNN (gene) | Differential expression, marker scoring, any per-gene analysis | Values are no longer counts; variance structure is distorted; DE tests that assume a count likelihood are invalid |
| Joint embedding | Harmony, scVI, scANVI, Scanorama, LIGER, totalVI | Clustering, visualization, label transfer, trajectory | No per-gene interpretation; cannot compute markers without going back to raw counts |
| Corrected kNN graph | BBKNN, Conos | Clustering, visualization, PAGA (Ch. 65) | No coordinates, no distances, no trajectory methods requiring a metric |

A corrected matrix is the most permissive and the most dangerous: feeding batch-corrected values into a negative binomial DE test double-counts the correction and inflates significance. The defensible pattern is to cluster on the integrated embedding and test differential expression on raw counts with batch as a covariate in the model.

## Harmony: iterative soft clustering with linear correction

Harmony (Korsunsky et al., *Nat. Methods* 2019) operates entirely in PCA space and alternates two steps: a soft clustering that is penalized for producing batch-pure clusters, and a per-cluster linear correction that removes the batch component of each cell's coordinates.

Let $Z \in \mathbb{R}^{d \times N}$ be the PCA embedding with L2-normalized columns, $\phi \in \{0,1\}^{B \times N}$ the one-hot batch design, $R \in [0,1]^{K \times N}$ soft cluster assignments with $\sum_k R_{ki} = 1$, and $Y \in \mathbb{R}^{d \times K}$ unit-norm centroids. With unit norms, squared Euclidean distance reduces to $2(1 - Y_k^\top Z_i)$, and the clustering objective is

$$\min_{R,Y} \sum_{i,k} R_{ki}\,2\!\left(1 - Y_k^\top Z_i\right) \;+\; \sigma \sum_{i,k} R_{ki} \log R_{ki} \;+\; \sigma \sum_{i,k} R_{ki} \, \theta_{b(i)} \log \frac{O_{kb(i)}}{E_{kb(i)}}$$

where $O_{kb} = \sum_{i: \phi_{bi}=1} R_{ki}$ is the mass of cluster $k$ contributed by batch $b$, $E_{kb} = \frac{N_b}{N}\sum_i R_{ki}$ is the mass expected if cluster membership were independent of batch, $\sigma$ (default 0.1) weights the entropy term that makes assignments soft, and $\theta_b$ weights the diversity penalty. The third term is a cross-entropy between the observed and expected batch composition of each cluster: a cluster drawn predominantly from one batch has $O > E$ for that batch and is penalized, which pushes cells to join clusters where their batch is under-represented. Harmony discounts $\theta_b$ for small batches so that a batch with few cells is not forced to populate every cluster.

The assignment update has a closed form, a softmax over the distance term multiplied by the diversity ratio:

$$R_{ki} \;\propto\; \left(\frac{E_{kb(i)}+1}{O_{kb(i)}+1}\right)^{\theta_{b(i)}} \exp\!\left(\tfrac{2}{\sigma} Y_k^\top Z_i\right)$$

with the $+1$ smoothing preventing divergence when a cluster is empty for some batch.

The correction step fits, for each cluster independently, a ridge-regularized linear model of the embedding on the batch design with an unpenalized intercept. With $\Phi^* = [\mathbf{1}; \phi] \in \mathbb{R}^{(B+1)\times N}$ and $\Lambda = \operatorname{diag}(0, \lambda, \dots, \lambda)$,

$$W_k = \left(\Phi^* \operatorname{diag}(R_k)\, \Phi^{*\top} + \Lambda\right)^{-1} \Phi^* \operatorname{diag}(R_k)\, Z^\top, \qquad \hat{Z}_i = Z_i - \sum_k R_{ki}\, W_k[1{:}B,\cdot]^\top \phi_i$$

The intercept absorbs cell-type-specific location and is left in; only the batch coefficients are subtracted. Because each cell's correction is a $R$-weighted mixture of cluster-specific linear maps, the global correction is nonlinear in the embedding even though each expert is linear. Correction is always applied to the original $Z$, never compounded on the previous $\hat{Z}$, so the procedure cannot drift.

```python
import jax, jax.numpy as jnp

def _unit(Z):                                     # columns to unit L2 norm
    return Z / (jnp.linalg.norm(Z, axis=0, keepdims=True) + 1e-12)

def _cluster(Zc, Y, R, phi, Nb, theta, sigma, n_iter=20):
    N = Zc.shape[1]
    for _ in range(n_iter):
        Y = _unit(Zc @ R.T)                               # (d, K)
        O = R @ phi.T                                     # (K, B) observed
        E = R.sum(1)[:, None] * (Nb / N)[None, :]         # (K, B) expected
        pen = ((E + 1.0) / (O + 1.0)) ** theta[None, :]   # (K, B)
        logits = (2.0 / sigma) * (Y.T @ Zc) + jnp.log(pen @ phi)
        R = jax.nn.softmax(logits, axis=0)
    return Y, R

def _correct(Z, R, phi, lam):
    d, N = Z.shape
    B = phi.shape[0]
    Phi = jnp.vstack([jnp.ones((1, N)), phi])             # (B+1, N)
    Lam = jnp.diag(jnp.concatenate([jnp.zeros(1), lam * jnp.ones(B)]))
    def expert(r):                                        # r: (N,) cluster weights
        A = (Phi * r) @ Phi.T + Lam
        W = jnp.linalg.solve(A, (Phi * r) @ Z.T)          # (B+1, d)
        return (W[1:].T @ phi) * r                        # (d, N)
    return Z - jax.vmap(expert)(R).sum(0)

def harmony(Z, batch, K=30, sigma=0.1, theta=2.0, lam=1.0, n_outer=10, seed=0):
    """Z: (d, N) PCA embedding. batch: (N,) integer batch labels."""
    d, N = Z.shape
    B = int(batch.max()) + 1
    phi = jax.nn.one_hot(batch, B).T                      # (B, N)
    Nb = phi.sum(1)
    theta_b = theta * (1.0 - jnp.exp(-((Nb / (K * 5.0)) ** 2)))   # small-batch discount
    key = jax.random.PRNGKey(seed)
    Y = _unit(Z[:, jax.random.choice(key, N, (K,), replace=False)])
    Zh = Z
    for _ in range(n_outer):
        Zc = _unit(Zh)
        R = jax.nn.softmax((2.0 / sigma) * (Y.T @ Zc), axis=0)
        Y, R = _cluster(Zc, Y, R, phi, Nb, theta_b, sigma)
        Zh = _correct(Z, R, phi, lam)
    return Zh, R
```

Harmony is fast because everything happens in $d \approx 20$ to $50$ dimensions with $K \approx 30$ clusters; the authors report roughly four minutes for 30,000 cells and 68 minutes for 500,000 cells at under 8 GB peak memory. Its failure mode follows directly from its objective. The diversity penalty assumes batch composition should be uniform across clusters. When it is not, because a cell type is genuinely present in one batch and absent from another, Harmony will attempt to populate that cluster from the batch that lacks the type, mixing it with whatever is nearest. In the scIB benchmark Harmony performed well on simulations and simpler real tasks but ranked outside the top third on the complex real tasks, which is consistent with a method whose prior on batch composition is right only when composition really is shared.

## Conditional variational autoencoders: scVI and scANVI

scVI (Lopez et al., *Nat. Methods* 2018) replaces the subtract-the-nuisance framing with a generative one. Expression is modelled as counts drawn from a negative binomial whose mean is a function of a latent cell state $z$ and the batch label $s$, so the batch enters the decoder as a covariate and the latent space is, by construction, the part of the variation not explained by batch.

For cell $i$ and gene $g$:

$$z_i \sim \mathcal{N}(0, I), \qquad \rho_{i} = f_\theta(z_i, s_i) \in \Delta^{G-1}, \qquad x_{ig} \sim \mathrm{NB}\!\left(\ell_i \rho_{ig},\, \theta_g\right)$$

The decoder ends in a softmax, so $\rho_i$ is a vector of expression frequencies and the library size $\ell_i$ (either the observed total or a latent log-normal variable with per-batch prior) carries depth. The per-gene inverse dispersion $\theta_g$ is a free parameter. scVI optionally adds a zero-inflation Bernoulli, giving a ZINB likelihood; with UMI data the zero inflation is usually unnecessary because the NB already accounts for the observed zero fraction, and scvi-tools defaults to plain NB.

Inference is amortized variational Bayes with encoder $q_\phi(z \mid x, s)$, and the ELBO is

$$\mathcal{L} = \mathbb{E}_{q_\phi(z\mid x,s)}\left[\log p_\theta(x \mid z, s)\right] - D_{\mathrm{KL}}\!\left(q_\phi(z\mid x,s)\,\|\,p(z)\right)$$

```python
import jax, jax.numpy as jnp, flax.linen as nn
from jax.scipy.special import gammaln

def nb_log_prob(x, mu, theta):
    """NB log-likelihood: mean mu, inverse dispersion theta (gene-specific)."""
    eps = 1e-8
    return (gammaln(x + theta) - gammaln(theta) - gammaln(x + 1.0)
            + theta * (jnp.log(theta + eps) - jnp.log(theta + mu + eps))
            + x * (jnp.log(mu + eps) - jnp.log(theta + mu + eps)))

class _MLP(nn.Module):
    n_out: int
    n_hidden: int = 128
    @nn.compact
    def __call__(self, h):
        for _ in range(2):
            h = nn.relu(nn.LayerNorm()(nn.Dense(self.n_hidden)(h)))
        return nn.Dense(self.n_out)(h)

class CondVAE(nn.Module):
    """scVI-style conditional VAE: batch one-hot conditions encoder and decoder."""
    n_genes: int
    n_batch: int
    n_latent: int = 10

    @nn.compact
    def __call__(self, x, batch, key):
        b = jax.nn.one_hot(batch, self.n_batch)
        enc = _MLP(2 * self.n_latent)(jnp.concatenate([jnp.log1p(x), b], -1))
        mu, logvar = jnp.split(enc, 2, axis=-1)
        logvar = jnp.clip(logvar, -10.0, 10.0)
        z = mu + jnp.exp(0.5 * logvar) * jax.random.normal(key, mu.shape)

        rho = nn.softmax(_MLP(self.n_genes)(jnp.concatenate([z, b], -1)), axis=-1)
        log_theta = self.param('log_theta', nn.initializers.zeros, (self.n_genes,))
        ell = x.sum(-1, keepdims=True)                     # observed library size
        recon = nb_log_prob(x, rho * ell, jnp.exp(log_theta)).sum(-1)
        kl = 0.5 * jnp.sum(jnp.exp(logvar) + mu**2 - 1.0 - logvar, axis=-1)
        return -(recon - kl).mean(), mu                    # loss, latent mean
```

The batch covariate enters the decoder, which is what makes the latent space batch-free: to reconstruct a cell, the decoder must be told which batch it came from, so $z$ does not need to encode that information. Conditioning the encoder as well is a practical choice that helps when batches differ in depth, but it is the decoder conditioning that does the work.

scANVI (Xu et al., *Mol. Syst. Biol.* 2021) makes the latent prior a mixture indexed by cell type. Per cell there are three latent variables: a cell type $c$ with multinomial prior, a within-type vector $u \sim \mathcal{N}(0,I)$, and $z \sim \mathcal{N}(\mu_\psi(u,c), \sigma_\psi(u,c))$. Cells with observed labels contribute a bound on $\log p(x, c \mid s)$; unlabelled cells contribute a bound on $\log p(x \mid s)$ with $c$ marginalized, and the total objective is the sum. The approximate posterior $q(c \mid z)$ doubles as the classifier, which is why scANVI performs integration and label transfer in one model. The mixture prior supplies exactly the information Harmony's diversity penalty lacks: differences between batches that correspond to labelled cell types are explained by $c$ rather than forced into the nuisance term. In scIB this is the measurable difference, and the authors' recommendation is to use scANVI or scGen whenever cell labels exist.

scANVI's stated limitation is that it does not discover new labels. A query population absent from the reference label set is assigned to its nearest existing component, with a posterior that may be confident. Detecting that a label is wrong requires a separate step.

## scArches: architectural surgery for reference mapping

Retraining an integration model every time a new dataset arrives is wasteful and, worse, changes the reference coordinates, so published analyses stop being comparable. scArches (Lotfollahi et al., *Nat. Biotechnol.* 2022) instead extends a trained conditional model with new batch dimensions and trains only those.

The mechanism: each new study label becomes an additional input dimension to the first layer of both encoder and decoder, with freshly initialized weights. Everything else in the reference network is frozen. The number of trainable parameters is $m \times (p + q)$ for $m$ new labels and first-layer widths $p$ and $q$, which the authors report as roughly four orders of magnitude fewer than de novo integration, with mapping of one million query cells in under an hour and up to 5-fold (scVI) and 8-fold (scANVI) speedups over de novo autoencoder integration. Freezing is not only an efficiency measure; it is a regularizer that forces the query to be explained in the reference's coordinate system rather than reshaping that system.

The constraints are consequential. The query must use the reference gene set, with absent genes zero-filled; the authors report integration holding up with 10% of 2,000 genes or 25% of 4,000 highly variable genes missing. Batch effects stronger than anything in the reference training data will not be removed, because no adaptor can represent a shift the frozen body cannot express. References built from a single study are explicitly advised against. Rare populations form distinct query clusters only above roughly 0.5% of cells. Label transfer accuracy across tissues was about 84% with a 50% uncertainty cutoff for calling a cell unknown, which is the realistic number for reference mapping and is far from the accuracy implied by a clean UMAP.

```bash
pip install "scvi-tools>=1.2" scanpy scib-metrics
```

```python
import scvi, scanpy as sc

# --- build the reference -------------------------------------------------
ref = sc.read_h5ad("hlca_core.h5ad")                     # counts in .X
sc.pp.highly_variable_genes(ref, n_top_genes=4000, flavor="seurat_v3",
                            batch_key="dataset", subset=True)
scvi.model.SCANVI.setup_anndata(ref, batch_key="dataset",
                                labels_key="cell_type", unlabeled_category="Unknown")
model = scvi.model.SCANVI(ref, n_latent=30, n_layers=2,
                          encode_covariates=True, deeply_inject_covariates=False,
                          use_layer_norm="both", use_batch_norm="none")
model.train(max_epochs=200, n_samples_per_label=100)
ref.obsm["X_scanvi"] = model.get_latent_representation()
model.save("hlca_scanvi/", save_anndata=False)

# --- map a query by architectural surgery --------------------------------
query = sc.read_h5ad("new_cohort.h5ad")
scvi.model.SCANVI.prepare_query_anndata(query, "hlca_scanvi/")   # aligns genes, zero-fills
qmodel = scvi.model.SCANVI.load_query_data(query, "hlca_scanvi/")
qmodel.train(max_epochs=100, plan_kwargs={"weight_decay": 0.0})  # adaptors only
query.obsm["X_scanvi"] = qmodel.get_latent_representation()
query.obs["pred"] = qmodel.predict()
query.obs["pred_prob"] = qmodel.predict(soft=True).max(axis=1)
```

Setting `weight_decay=0.0` on the query pass matters: weight decay applied to frozen reference weights would pull them toward zero and destroy the reference embedding.

## scIB and the trade-off no single score can show

scIB (Luecken et al., *Nat. Methods* 2022) is the benchmark the field settled on. It evaluated 16 methods in 68 method-and-preprocessing combinations over 590 attempted runs, across 13 integration tasks (2 simulation, 5 scRNA-seq, 6 scATAC-seq) built from 85 batches drawn from 23 publications and more than 1.2 million cells, scored on 14 metrics.

The metric design is the contribution. Five metrics measure batch removal: kBET, graph connectivity, batch ASW, graph iLISI and PCA regression. Nine measure bio-conservation, split into label-dependent (NMI, ARI, cell-type ASW, graph cLISI, isolated-label F1, isolated-label silhouette) and label-free (cell-cycle conservation, HVG conservation, trajectory conservation). The overall score is a 40/60 weighting of batch removal to bio-conservation.

That weighting is a value judgement, and it is the reason a single number is misleading. The two metric families are in direct opposition at the limit: an embedding that collapses all cells to one point scores perfectly on every batch metric and zero on every bio metric. scIB documents exactly this gradient. SAUCIE, LIGER, BBKNN and Seurat v3 sit toward batch removal; DESC and Conos toward bio-conservation; Scanorama, scVI and fastMNN (gene) balance them. The right reading of an scIB table is therefore the pair of sub-scores and the position on that axis, not the aggregate.

Findings that transfer:

- Highly variable gene selection generally helped, with higher overall scores in 74% of comparisons, better batch removal in 81% and better bio-conservation in 66%. The exceptions are the trajectory and cell-cycle metrics, which tended to favour full gene sets, so trajectory analysis (Ch. 65) should not inherit an HVG-restricted integration uncritically.
- Scaling raised batch removal in 79% of comparisons and lowered bio-conservation in 72%. LIGER, trVAE, scVI and scANVI cannot take scaled input at all, since their likelihoods are over counts.
- Methods designed for RNA often performed poorly on scATAC-seq, and within scATAC-seq, peak or window features beat gene-activity scores. LIGER and Harmony were the most consistent on peaks and windows (Ch. 64).
- With labels available, scANVI or scGen; without labels and at scale, scVI or Scanorama; for rare types or nuanced variation, Scanorama; for a quick overview under strong batch effects on a small dataset, BBKNN or Seurat v3.

## When correction removes real biology

This is not a hypothetical. scIB reports that several methods removed real biological signal along with batch effects, most visibly in cross-species integration, where LIGER, BBKNN and Seurat v3 RPCA eliminated species differences that are the object of study. scGen removes biological variation confounded with batch whenever that variation is not captured by the supplied cell labels, which is a direct consequence of its design: it learns a per-label latent difference vector between batches, so any within-label biology that differs between batches is, to the model, a batch effect.

The general statement: every method removes the component of variation that its nuisance model can express. Harmony removes whatever makes cluster composition batch-dependent. scVI removes whatever the decoder can reconstruct from the batch covariate. scGen removes the mean shift between batches within each label. In each case, biology that happens to take that form is removed too.

Three cases where this is predictable rather than accidental.

**Disease or treatment nested in batch.** If every patient sample is its own batch and the comparison is disease versus control, the disease signal is a batch signal and a strong correction will attenuate it. scArches is explicit that disease variation is preserved only when it was unseen during reference training; the COVID-19 analysis works because the reference is healthy. The design rule is to set the batch key to the technical nesting level (run, chemistry, site) and never to the variable under study, and to verify afterwards that the disease effect survives. Developmental stage nested in batch is the same case, and Ch. 567 covers the multiplexed designs that break that nesting.

**Genuine composition differences.** A batch that lacks a cell type because the tissue lacks it is not a batch effect. Methods that penalize non-uniform cluster composition will manufacture mixing. Diagnosing this requires looking at the cluster-by-batch composition table before and after, not at the UMAP.

**Cross-species and cross-tissue mapping.** Here the shared biology is the orthologous program and the unshared biology is the species or tissue specialization, which is exactly what integration is instructed to discard.

The practical check is adversarial: hold out a biological axis you know exists and is not what you asked the method to remove, then measure whether it survives. Cell cycle and trajectory conservation in scIB are instances of this strategy, and the kind of label-free metric worth adding to a project-specific evaluation.

```python
import scanpy as sc
from scib_metrics.benchmark import Benchmarker, BioConservation, BatchCorrection

bm = Benchmarker(
    adata,
    batch_key="dataset", label_key="cell_type",
    embedding_obsm_keys=["X_pca", "X_harmony", "X_scvi", "X_scanvi"],
    bio_conservation_metrics=BioConservation(isolated_labels=True, nmi_ari_kmeans=True,
                                            silhouette_label=True, clisi_knn=True),
    batch_correction_metrics=BatchCorrection(silhouette_batch=True, ilisi_knn=True,
                                            kbet_per_label=True, graph_connectivity=True,
                                            pcr_comparison=True),
    n_jobs=8,
)
bm.benchmark()
bm.get_results(min_max_scale=False).to_csv("scib_results.csv")   # read both columns
```

## Building and querying an atlas

An atlas is a reference embedding plus a label system plus a mapping procedure, and all three have to be versioned together. CZ CELLxGENE Discover is the current distribution point: as of 1 October 2024 it hosted over 1,550 datasets and 169.3 million cells, of which 93.6 million are unique, under a schema that mandates ontology term identifiers rather than free-text labels (Ch. 63). The Census API exposes the corpus as a queryable object rather than a download.

```python
import cellxgene_census

# LTS releases: 2023-05-15, 2023-07-25, 2023-12-15, 2024-07-01, 2025-01-30, 2025-11-08
with cellxgene_census.open_soma(census_version="2025-11-08") as census:
    adata = cellxgene_census.get_anndata(
        census, organism="Homo sapiens",
        obs_value_filter=("tissue_general == 'lung' and "
                          "is_primary_data == True and "
                          "disease == 'normal'"),
        obs_column_names=["cell_type", "assay", "donor_id", "dataset_id"],
    )
```

Pinning `census_version` to a dated LTS release is mandatory for reproducibility. The alternatives, `"stable"` (the most recent LTS) and `"latest"` (the weekly build, retained about a month), both move, and the corpus behind them changes.

Querying an atlas has three parts that are routinely conflated. Projection places query cells in reference coordinates. Label transfer assigns reference labels. Novelty detection decides whether a query cell has a label at all. Projection always succeeds, which is the trap: a cell type absent from the reference is projected onto its nearest reference state with no signal that anything is wrong. Hao et al. (*Cell* 2021) report exactly this for developing and differentiated neutrophils in a COVID-19 query mapped onto a PBMC reference. The usable signals are the classifier's posterior entropy, the distance from the query cell to its reference neighbours in latent space, and the reconstruction error of the query under the reference decoder. None is sufficient alone, and Symphony's authors (Kang et al., *Nat. Commun.* 2021) note that their Mahalanobis-based mapping metrics are least informative precisely when a novel population closely resembles an existing one, so reference mapping does not replace de novo analysis of the query.

The minimum reporting standard for an integrated analysis is the batch key used and why, the method and its output type, both scIB sub-scores rather than the aggregate, the composition table by cluster and batch, and the result of at least one held-out biological axis that the correction was not supposed to touch.
