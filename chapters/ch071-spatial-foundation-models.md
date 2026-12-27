# Chapter 71 - Spatial Foundation Models

- [Nicheformer: spatial data, no spatial coordinates](#nicheformer-spatial-data-no-spatial-coordinates)
- [CellPLM: cells as tokens, coordinates as positional encoding](#cellplm-cells-as-tokens-coordinates-as-positional-encoding)
- [SToFM: distance as an attention bias](#stofm-distance-as-an-attention-bias)
  - [Sub-slices and virtual cells](#sub-slices-and-virtual-cells)
  - [The pair-biased attention block](#the-pair-biased-attention-block)
  - [Objectives and corpus](#objectives-and-corpus)
  - [What was measured](#what-was-measured)
- [Tissue embedding fields: moving the choice to query time](#tissue-embedding-fields-moving-the-choice-to-query-time)
  - [Compositional readout](#compositional-readout)
  - [The encoder](#the-encoder)
  - [Evaluation](#evaluation)
- [From cell to niche to tissue](#from-cell-to-niche-to-tissue)
- [What has not been independently reproduced](#what-has-not-been-independently-reproduced)

A single-cell foundation model (Ch. 437) learns a representation of a dissociated cell. A spatial foundation model has to learn a representation of a cell *in a tissue*, which raises a question the dissociated setting never poses: what is the unit of representation? A transcript, a cell, a spot, a square bin, a neighbourhood, a tissue region and a whole section are all legitimate objects of inquiry, and the choice fixed at pretraining time determines which questions the frozen encoder can answer. Four designs span the available answers, and the differences between them are mostly differences in this choice rather than in architecture or corpus size.

Each design inherits the platform trade-off described in Ch. 67: image-based assays give single-cell or subcellular localization over a panel of a few hundred to a few thousand genes, sequencing-based assays give whole-transcriptome coverage at spot resolution. A model pretrained on image-based data has a small, assay-dependent gene vocabulary; one pretrained on spot data has coarse spatial support. Every model below resolves this differently, and the resolution is load-bearing for what transfers.

## Nicheformer: spatial data, no spatial coordinates

Nicheformer (Schaar, Tejada-Lapuerta et al., *Nat. Methods* 22:2525-2538, 2025) is a rank-tokenized transformer encoder pretrained jointly on dissociated and image-based spatial transcriptomes. The corpus, SpatialCorpus-110M, is 57.06 million dissociated cells (built on the CZ CellXGene Discover Census 2023-07-15 release, extended with 180 datasets from GEO, sfaira and the HCA data explorer) plus 53.83 million cells measured with MERFISH, Xenium, CosMx and in situ sequencing, across 73 tissues in human and mouse. The spatial half comprises 60 datasets, 15 solid organs, 158 individuals and over 10,600 tissue sections; the brain supplies 60.46% of spatial cells (n = 32,146,779) and the lung 9.95% (n = 3,199,548), 55.23% of the spatial cells carry no annotation, and 31.98% come from cancer samples.

Tokenization follows Geneformer: a cell is a sequence of gene tokens ordered by expression rank. Two modifications matter. First, the vocabulary is harmonized across species by orthology, giving 16,981 mouse-human orthologues plus 151 mouse-specific and 3,178 human-specific genes, for 20,310 gene tokens. Second, the rank normalizer is computed *per technology* rather than once over the whole corpus: dissociated assays form one group, and MERFISH, Xenium, CosMx and ISS each form their own, each with its own non-zero mean expression vector. Average per-gene counts differ substantially between image-based and dissociated platforms, and a single corpus-wide normalizer would push that difference straight into the ranks. Contextual tokens for modality, organism and assay are prepended. The encoder is 12 layers, 16 heads, feed-forward width 1,024, embedding dimension 512, context length 1,500 gene tokens, 49.3M parameters, trained on masked token prediction.

The design choice that defines Nicheformer is the absence of coordinates. Pretraining sees expression only; the model never receives a cell's position or its neighbours. The spatial content of the representation is whatever the gene-rank profile of a spatially-measured cell carries about its own niche. The authors state this deliberately: the aim was a representation supervised by expression alone so that dissociated and spatial cells live in one space, and they name the omission as a limitation and graph transformers as the fix. The consequence is that Nicheformer's spatial tasks are all *inference* tasks. Niche label, region label, local cell density and local cell-type composition are predicted from a single cell's expression, with linear probing or fine-tuning, and the point of the exercise is that the resulting predictor can then be applied to dissociated scRNA-seq to impute a spatial context that was never measured.

Two robustness results bound the method. Embeddings tolerate perturbation of up to roughly 20% of gene ranks by silhouette score, which stands in for the real-world problem of an incomplete or differently chosen probe panel. And pretraining on dissociated data alone gave lower F1 for annotating cells in a brain spatial dataset than joint pretraining, which is the paper's evidence that dissociated data cannot by itself resolve the variation present in spatial measurements. Performance degrades with the abundance of the cell or tissue type in the spatial corpus, so the brain's 60% share is not incidental to the reported results.

## CellPLM: cells as tokens, coordinates as positional encoding

CellPLM (Wen et al., ICLR 2024; bioRxiv 2023.10.03.560734) inverts the tokenization. Genes are not tokens; cells are. A cell's input embedding is the expression-weighted sum of learned per-gene embeddings, $E_i = \sum_j X_{ij} h_j$, computed with sparse operations, and a transformer then attends over the cells of one tissue sample. The modelled conditional is

$$p\big(X_{ij} \mid \{X_{uv}\}_{(u,v)\in M^{C}}\big), \quad (i,j) \in M$$

where $M$ is the masked set: a masked entry depends on unmasked genes in other cells, not only on its own cell. Cell count $N$ reaches tens of thousands per sample, so attention is Flowformer's linear-complexity variant. The latent space uses a Gaussian-mixture prior (16 components) rather than an isotropic Gaussian, on the argument that an isotropic prior removes batch effects at the cost of collapsing distinct functional groups of cells. Cell mask rate 0.75, gene mask rate 0.25, encoder 4 layers at width 1,024, latent dimension 512, 82,402,543 parameters.

Spatial position enters as a 2D sinusoidal positional encoding over cell centroids, added to the expression embedding. Dissociated cells receive a single shared learned placeholder vector in its place, which is what allows scRNA-seq and spatially resolved data to be modelled by the same encoder. The encoding normalizes and truncates coordinates to integers in $[0, 100)$ per field of view, so the spatial grid the model sees is at most 100 x 100 and is relative to the FOV rather than to physical distance. Two cells 5 µm apart in a small FOV and two cells 500 µm apart in a large one can receive the same relative encoding. This is the design's sharpest limitation and it is structural, not a matter of training.

Pretraining used 11.4 million cells: 4.7M from the Human Tumor Cell Atlas, 1.4M from the Human Cell Atlas and 2.6M from GEO, inner-joined to a common 13,500-gene set, plus 2.7M cells from a single CosMx NSCLC FFPE release measuring 1,000 genes. The spatial half of the corpus is therefore one tissue type on one platform with one panel, a narrowness worth holding against claims of general spatial transfer. Reported results: zero-shot Leiden clustering ARI 0.867 against PCA 0.843, scGPT 0.836, Geneformer 0.461; cell-type annotation F1 0.766 on MS and 0.749 on hPancreas; spatial imputation Pearson 0.318 on Lung2 and 0.328 on Liver2 after fine-tuning. The imputation result carries its own warning. Zero-shot the same model reaches 0.119 and 0.141, and trained from scratch on the downstream data it reaches 0.058 and 0.024 and "hardly converges", so almost all of the fine-tuned performance is attributable to pretraining and almost none of it is available without downstream labels. Inference is fast by construction, because a cell is one token: 0.85 s for 48,082 cells on an A100 40GB against 129.19 s for scGPT and 428.24 s for Geneformer.

## SToFM: distance as an attention bias

SToFM (Zhao et al., ICML 2025, PMLR 267; arXiv 2507.11588) keeps the cell as the unit but makes the geometry explicit. Rather than encoding each cell's absolute coordinate, it supplies the full pairwise intercellular distance matrix as an additive bias on the attention logits.

### Sub-slices and virtual cells

A section of tens of thousands of cells is first decomposed. Gene-scale information comes from a Geneformer-initialized cell encoder (vocabulary 25,426, 12 layers, width 512, context 2,048) continually pretrained on expression profiles drawn from spatial data, which is domain adaptation rather than a new encoder. Micro-scale information comes from partitioning the slice by coordinate into sub-slices of approximately 1,000 cells each; the SE(2) transformer operates within a sub-slice. Macro-scale information is reinjected by Leiden clustering the slice (resolution 1.0, typically yielding dozens of clusters) and representing each cluster as a *virtual cell* token appended to every sub-slice, so a local window retains a summary of the whole section. A node-type encoding distinguishes `[Cell]`, `[Virtual Cell]` and `[PAD]`.

The sub-slice size is the efficiency device and the limitation at once. Attention over 1,000 cells is cheap; attention over 50,000 is not. The ablation on sub-slice scale is informative: at scale 10 the cross-slice embryo macro-F1 is 0.4291, at 100 it is 0.4510, at 1,000 it is 0.4588 and at 2,000 it is 0.4554, so performance saturates around $10^3$ cells and the window is a hyperparameter rather than a receptive field that grows with the data.

### The pair-biased attention block

The SE(2) transformer is 4 layers, width 256, 8 heads, maximum sequence 2,048. Each layer computes multi-head attention in which the logit for a pair $(i, j)$ is the usual scaled dot product plus a learned function of the physical distance $d_{ij} = \|p_i - p_j\|_2$, expanded in a Gaussian radial basis and projected to a per-head scalar. Because the bias depends on $d_{ij}$ alone, and $d_{ij}$ is unchanged by any rigid motion of the section, the block's output is invariant to rotation and translation of the coordinate frame. That is the property worth having: a tissue section has no canonical orientation, and a model whose representation changes when a slide is mounted rotated by 40 degrees is learning the mounting.

```python
import jax, jax.numpy as jnp, flax.linen as nn

N_NODE_TYPES = 3            # [Cell], [Virtual Cell], [PAD]


class GaussianDistanceBias(nn.Module):
    """Pairwise physical distance -> per-head additive attention bias.

    Distances are affinely recentred per node-type pair before the radial
    basis expansion, so cell-cell and cell-virtual-cell pairs can use
    different length scales.
    """
    n_heads: int
    n_basis: int = 32
    d_max: float = 200.0                       # micrometres

    @nn.compact
    def __call__(self, coords, node_type):
        d = jnp.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        gamma = self.param('gamma', nn.initializers.ones,
                           (N_NODE_TYPES, N_NODE_TYPES))
        beta = self.param('beta', nn.initializers.zeros,
                          (N_NODE_TYPES, N_NODE_TYPES))
        d = gamma[node_type][:, node_type] * d + beta[node_type][:, node_type]

        centers = jnp.linspace(0.0, self.d_max, self.n_basis)
        width = self.param('width',
                           nn.initializers.constant(self.d_max / self.n_basis),
                           (self.n_basis,))
        rbf = jnp.exp(-0.5 * ((d[..., None] - centers)
                              / (jnp.abs(width) + 1e-3)) ** 2)
        bias = nn.Dense(self.n_heads, use_bias=False)(rbf)      # (N, N, H)
        return jnp.transpose(bias, (2, 0, 1))                   # (H, N, N)


class PairBiasedAttention(nn.Module):
    d_model: int
    n_heads: int

    @nn.compact
    def __call__(self, h, bias, valid):
        n_h, d_h = self.n_heads, self.d_model // self.n_heads
        qkv = nn.DenseGeneral((3, n_h, d_h), axis=-1, name='qkv')(h)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]               # (N, H, d_h)
        logits = jnp.einsum('ihd,jhd->hij', q, k) / jnp.sqrt(d_h) + bias
        logits += jnp.where(valid[None, None, :], 0.0, -1e9)
        att = jax.nn.softmax(logits, axis=-1)
        o = jnp.einsum('hij,jhd->ihd', att, v)
        return nn.DenseGeneral(self.d_model, axis=(-2, -1), name='out')(o)


class SE2Block(nn.Module):
    d_model: int = 256
    n_heads: int = 8

    @nn.compact
    def __call__(self, h, coords, node_type):
        valid = node_type != 2                                  # mask [PAD]
        bias = GaussianDistanceBias(self.n_heads)(coords, node_type)
        h = nn.LayerNorm()(h + PairBiasedAttention(self.d_model,
                                                   self.n_heads)(
            nn.LayerNorm()(h), bias, valid))
        y = nn.Dense(4 * self.d_model)(h)
        return nn.LayerNorm()(h + nn.Dense(self.d_model)(nn.gelu(y)))


def _rotate(coords, theta):
    c, s = jnp.cos(theta), jnp.sin(theta)
    return coords @ jnp.array([[c, -s], [s, c]])


# Invariance check: a rigid motion of the sub-slice leaves the output fixed.
key = jax.random.PRNGKey(0)
n, d = 64, 256
h0 = jax.random.normal(key, (n, d))
xy = jax.random.uniform(jax.random.PRNGKey(1), (n, 2)) * 150.0
ntype = jnp.concatenate([jnp.zeros(56, int), jnp.ones(8, int)])

block = SE2Block()
params = block.init(jax.random.PRNGKey(2), h0, xy, ntype)
a = block.apply(params, h0, xy, ntype)
b = block.apply(params, h0, _rotate(xy, 0.7) + jnp.array([900.0, -40.0]), ntype)
print(float(jnp.abs(a - b).max()))        # ~1e-6, i.e. numerical noise only
```

A distance-only bias is invariant to the full Euclidean group $E(2)$, reflections included, not merely to the special Euclidean group $SE(2)$ that the name promises. Pairwise distances do not distinguish a section from its mirror image. For tissue this is almost always harmless and occasionally not: handedness exists in biology (left-right asymmetry, chirality of some epithelial arrangements), and no model with a distance-only bias can represent it. Recovering chirality requires signed quantities, such as the ordering of triples or an oriented angular basis.

### Objectives and corpus

Two self-supervised losses are combined in a 1:1 ratio. Masked cell modelling reconstructs masked cells' expression; pairwise distance recovery predicts $d_{ij}$ from the pair of output embeddings, forcing geometry into the representation rather than leaving it in the bias alone. Training proceeds in stages: one epoch of domain adaptation for the cell encoder, then three epochs of multi-scale representation learning in which the cell encoder is frozen for the first two and jointly tuned in the third, with only 12 cells per sub-slice re-encoded to make backpropagation into the encoder affordable. Approximately 10 days each for the two phases on four A100s.

SToCorpus-88M contains 1,912 slices and 88,181,365 cells across six high-resolution technologies: MERFISH, Xenium, CosMx and SeekSpace at single-cell resolution, Stereo-seq and Slide-seqV2 where the spot diameter approaches a cell diameter. Sources are 10x Genomics (Xenium, 20 slices, 6,496,946 cells), CELLxGENE (MERFISH and Slide-seqV2, 762 slices, 23,531,670), nanoString (CosMx, 6 slices, 1,118,500), SODB (817 slices, 19,582,014), STOmicsDB (242 slices, 24,768,293), Vizgen (MERFISH, 32 slices, 12,344,989) and unreleased SeekSpace data (33 slices, 338,953). Low-resolution spot data was excluded from pretraining. The paper's own text reports the corpus as exceeding the largest prior spatial corpus by 1.5-fold in one place and 1.6-fold in another.

### What was measured

Evaluation is by head tuning on frozen embeddings, with full fine-tuning in an appendix. Cross-slice settings train on three slices and test on a fourth. The headline claims are improvements of 11.6% and 14.34% in macro-F1 over the best baseline on cross-slice tissue region semantic segmentation and cell-type annotation. The absolute numbers are more informative than the deltas: cross-slice embryo macro-F1 0.4588 for SToFM against 0.4155 for the domain-adapted cell encoder alone, and brain cell-type annotation macro-F1 0.4951 at accuracy 0.6349 under head tuning, rising to 0.5532 at 0.6987 under full fine-tuning. A cross-slice macro-F1 below 0.5 on a 16-class region task is a weak absolute result even where it is the best available one. Secondary tasks: zero-shot clustering on a mouse brain MERFISH slice gives ARI 0.953 for SToFM against 0.902 for CellPLM, 0.531 for Nicheformer and 0.393 for Geneformer; cross-slice mouse liver deconvolution (Ch. 69) Pearson 0.7546 against 0.7248, 0.6938 and 0.6906; cross-slice human skin Xenium imputation of 50 held-out genes from 327 inputs Pearson 0.4877 against 0.3985, 0.2829 and 0.3610. On imputation Nicheformer underperforms Geneformer despite being the spatially-pretrained model, which is the kind of inversion that makes single-benchmark rankings untrustworthy.

Ablations isolate each scale. Removing virtual cells costs 0.0297 cross-slice embryo macro-F1 (0.4588 to 0.4291); removing the micro scale, by shrinking sub-slices to one cell, costs 0.080 on within-slice embryo (0.801 to 0.721) and 0.034 cross-slice; removing the distance matrix entirely costs 0.080 within-slice and 0.046 cross-slice. Macro-scale information contributes most to the cross-slice setting specifically, which is consistent with the claim that global context is what makes representations comparable between sections. Reducing pretraining data to 12.5% drops within-slice embryo macro-F1 from 0.801 to 0.758, so data volume still buys something at this scale.

## Tissue embedding fields: moving the choice to query time

Laminar (Heidari et al., arXiv 2612.12003, December 2026) attacks the unit-of-representation problem directly rather than choosing a unit. An imaging-based spatial transcriptomics section is a gene-labelled point field,

$$\mathcal{X} = \{(p_i, g_i)\}_{i=1}^{N}, \quad p_i \in \mathbb{R}^2, \quad g_i \in \{1,\dots,G\}$$

with $N$ reaching $10^9$ transcripts on a single section. Pooling transcripts into cells before encoding discards the molecular geometry inside the cell and inherits segmentation error (Ch. 68); pooling into bins or neighbourhoods fixes a scale that the biological question may not share.

### Compositional readout

A *tissue embedding field* assigns every measured transcript a unit vector $z_i \in S^{d-1}$. For a region $A$, the regional state is the sum $S(A) = \sum_{i: p_i \in A} z_i$ with transcript count $n(A)$, and the regional embedding is its direction,

$$\Phi(A) = \frac{S(A)}{\|S(A)\|_2} \in S^{d-1}, \qquad R(A) = \frac{\|S(A)\|_2}{n(A)} \in [0,1]$$

where $R(A)$, the directional coherence, measures how aligned the transcript embeddings in $A$ are. Because $S(A \cup B) = S(A) + S(B)$ for disjoint $A$ and $B$, regional states compose additively and the field is a query-independent object: a section is encoded once, cached, and then a cell, a niche, a tissue compartment or the whole section is read out by summing and normalizing, with no re-encoding. The spatial unit of analysis moves from pretraining to query time. The construction carries the embedding-field idea from AlphaEarth Foundations in Earth observation over to tissue, with the difference that the field is supported on measured molecules rather than a raster.

### The encoder

Direct attention over transcripts is impossible: $10^7$ to $10^9$ transcripts imply $10^{14}$ to $10^{18}$ pairs on one section. Laminar separates short-range from long-range interaction. A graph neural network exchanges information among nearby transcripts. A quadtree spatial transformer then compresses progressively larger physical regions into a fixed number of summary tokens per occupied tile ($K = 4$), exchanging information between neighbouring tiles at each level, with 7 levels, a 16 µm leaf tile and a 1,024 µm crop. Each transcript retrieves multi-scale context by cross-attending to the three finest hierarchy levels. For fixed architecture the interaction count is linear in transcript count. The evaluated encoder is 95.1M parameters with a 1,024-dimensional field and a 45,104-row gene embedding table at $d_g = 128$.

Training is a joint-embedding predictive architecture matched to the readout. An exponential-moving-average target encoder computes the complete field of the section; regional targets are formed by the same sum-and-normalize operation used downstream, at multiple physical scales. The online encoder sees a spatially or gene-masked view and predicts those targets. A second objective predicts the relative transcript abundance of each gene within a tile and within its enclosing regions at two coarser scales, with normalized cross-entropy, supplying direct supervision from measured molecular composition; an isotropy penalty on the mean and second moment of the regional embeddings prevents collapse. Prediction heads are discarded after training.

Pretraining used 632 iST sections from 76 public studies across 13 organs, totalling 22.2 billion transcripts and 96.8 million cells. Cell counts describe the corpus but segmentations are never encoder inputs: the encoder receives only gene identity and coordinate. H&E images and all pathology, clinical and molecular labels were withheld. Development, training and evaluation consumed about 25,000 GPU hours.

### Evaluation

Seven frozen-transfer tasks span three physical scales over four held-out cohorts, none in the pretraining manifest. At cell scale: six-class cell type over 1.1M cells in 59 sections from 13 organs (public HEST-1k sections, Ch. 72), and imputation of 149-158 withheld genes for 146,056 cells in five lung sections. At multicellular scale: expert-annotated pathology regions over 231,546 cells in 20 lung-fibrosis sections, annotated breast niches over 11,579 cells in four breast-cancer sections, and recovery of the 339-gene profile of 935 held-out 200 µm tiles from surrounding tissue. At tissue-core scale: WHO grade (300 cores, 3 classes) and methylation subclass (298 cores, 5 classes) for meningioma tissue-microarray cores, the latter confirmed by an independent methylation array.

Methods are compared by per-task rank and by an Elo rating from paired fold-level comparisons. At a matched 30k-step budget the ratings are Laminar 1680, PTv3 1650, OctFormer 1648, Erwin 1645, scGPT-spatial 1630, SToFM-CE 1528, TERRA-112 1520, Nicheformer 1517 and raw counts 1500. The second result in that table is the more interesting one: replacing Laminar's neighbourhood attention with three other spatial transformers, each in its authors' implementation and within 3% of the parameter count, with objectives, data and step budget held fixed, still produces a field rated above every published method. The gain is attributable to the representation, not to the architecture. Laminar has the best mean rank and is the only method in the top three on all seven tasks, while models pretrained on cells or cell neighbourhoods typically perform best at the scale of their own unit and each rank 12th or lower on at least one task.

Ablations: replacing the transcript readout with tile tokens costs 0.109 cell-type accuracy and 0.116 WHO-grade accuracy; removing the abundance-prediction heads costs 0.067 and 0.183; replacing the hierarchy with a flat ViT costs 0.180 on WHO grade; removing the hierarchy entirely (graph only) costs 0.022 each on pathology region and region composition.

## From cell to niche to tissue

Cross-scale representation has three distinct meanings in this literature, and conflating them produces false comparisons.

| Model | Unit fixed at pretraining | Geometry enters as | Corpus | Scale range at inference |
|---|---|---|---|---|
| Nicheformer | cell (gene ranks) | nothing; spatial context is inferred from expression | 110.9M cells, 73 tissues, 4 iST platforms | one cell; niche properties are predicted labels |
| CellPLM | cell | 2D sinusoidal PE on FOV-relative integer coordinates | 11.4M cells (2.7M spatial, one platform, 1,000 genes) | cell, with cross-cell attention over a sample |
| SToFM | cell, within ~1,000-cell sub-slices | pairwise distance matrix as attention bias, plus clustered virtual cells | 88.2M cells, 1,912 slices, 6 platforms | cell and sub-slice; macro scale as summary tokens |
| Laminar | transcript | transcript coordinates in a quadtree hierarchy | 22.2B transcripts, 632 sections, 13 organs | any region, chosen at query time |

Only the last of these is multi-scale in the sense that the same frozen output answers queries at different scales. SToFM is multi-scale in the sense that information from three scales is fused into one cell-level vector. Nicheformer is multi-scale in the sense that a cell-level vector is trained to predict niche-level labels. These are different claims and they fail differently: a fused cell vector cannot be re-pooled into a niche vector, and a predicted niche label is not a niche representation.

A further distinction cuts across all four. Nicheformer, CellPLM and SToFM all consume a cell-by-gene matrix and therefore all inherit segmentation error (Ch. 68) as an input, not as a modelling choice. Laminar consumes transcripts and coordinates, so segmentation error enters only at readout, where a wrongly assigned transcript contributes its vector to the wrong sum, and the additive structure means the error is bounded by the mis-assigned fraction rather than propagated through an encoder. That is a genuine architectural advantage for the dominant error source in imaging-based spatial transcriptomics, and it is specific to transcript-supported fields.

## What has not been independently reproduced

The reported advantages of these models rest almost entirely on their own authors' evaluations, and the one harmonized third-party benchmark reaches a markedly more conditional conclusion. Chen, Zahedi et al. (arXiv 2607.17227) evaluated Nicheformer, CellPLM, scGPT-spatial, GenePT, scELMo and Novae under model-compatible preprocessing, shared metrics and matched Leiden workflows across scRNA-seq, spatial transcriptomics and Perturb-seq. No model dominated. Rankings shifted with modality, preprocessing, tokenization, biological prior, domain shift and metric choice. Expression-trained cell-level transformers (scGPT-spatial, CellPLM) best resolved transcriptional cell identities; spatial and graph-aware models (Novae) better preserved tissue architecture; language-derived gene embeddings were competitive on selected perturbation-response metrics. On the ATAA scRNA-seq dataset, where major aortic wall populations separate on well-differentiated transcriptional programmes, scGPT-spatial reached ARI 0.87 and CellPLM 0.82, while Nicheformer and GenePT-w reached 0.21 on the harder HS dendritic-cell dataset. Short domain-specific continual pretraining helped in some settings and degraded performance in others. These findings sit alongside the broader result that single-cell foundation models can underperform simpler baselines in zero-shot evaluation and degrade under platform shift (Kedzierska et al., *Genome Biol.* 26:101, 2025).

Concretely, for the four models above:

- Nicheformer's spatial downstream tasks are novel to the paper that introduced them, so no independent reimplementation of the niche-composition or spatial-density tasks exists. Its relative standing changes between its own evaluation (above Geneformer and scGPT), SToFM's (below CellPLM on every task, and below Geneformer on imputation) and Laminar's Elo table (1517, barely above raw counts at 1500). All three used different task suites.
- CellPLM's spatial-imputation transfer is reproduced in SToFM's evaluation, where it is the strongest baseline, but the result is confounded: CellPLM's only spatial pretraining data is a CosMx NSCLC panel, and the downstream imputation sets are Xenium skin and CosMx lung and liver.
- SToFM's claimed cross-slice gains have not been reproduced by anyone other than Laminar's authors, who evaluated a cell-encoder variant (SToFM-CE) and placed it at Elo 1528. Whether the full model would rank differently in that suite is untested. The published checkpoint is also tied to a Geneformer-initialized encoder, so its gene vocabulary and rank statistics are inherited rather than learned from spatial data.
- Laminar is a December 2026 preprint and its tissue-core tasks use an in-house meningioma cohort that is not released, so the two highest-level tasks in its benchmark cannot be independently rerun. Its own stated limits are 2D support only, context bounded by the encoded crop, long-range information compressed through the hierarchy, and frozen transfer only, with no task-specific post-training evaluated.

The practical consequence for a reader selecting a model: match the unit to the question, treat cross-paper rankings as uninformative unless the task suites coincide, and benchmark the frozen embedding against PCA on log-normalized counts, which several of these evaluations find competitive and which costs nothing to run.
