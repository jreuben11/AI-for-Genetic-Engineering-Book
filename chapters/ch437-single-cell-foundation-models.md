# Chapter 437 - Single-Cell Foundation Models

- [Tokenization: the design decision that distinguishes the models](#tokenization-the-design-decision-that-distinguishes-the-models)
- [Pretraining objectives](#pretraining-objectives)
- [Parameter scaling](#parameter-scaling)
- [What the representations are good for](#what-the-representations-are-good-for)
- [Practical guidance](#practical-guidance)

A single-cell foundation model is a transformer pretrained on tens of millions of unlabelled single-cell transcriptomes, intended to supply a general-purpose cell and gene representation that downstream tasks fine-tune. The architectural question is how to turn a sparse count vector over ~20,000 genes into a token sequence; the empirical question, addressed in Ch. 439, is whether the pretraining buys anything.

## Tokenization: the design decision that distinguishes the models

A cell is a vector of counts, not a sequence. Each model answers the resulting representation question differently, and the answer determines what the model can express.

**Geneformer** (Theodoris et al., *Nature* 2023) tokenizes a cell as a *rank-ordered gene list*: genes are ranked by expression normalized against their median expression across the corpus, and the top ~2,048 are the sequence. Magnitude is discarded entirely; only rank survives. Pretraining is masked gene prediction over ~30 million cells. The rank encoding makes the model invariant to sequencing depth and library size for free, which is a real advantage, and makes it structurally unable to represent the size of an expression change — a limitation that matters precisely for perturbation response.

**scGPT** (Cui et al., *Nature Methods* 2024) tokenizes each gene as a token with a learned gene embedding plus a binned expression-value embedding, with a generative attention-masking scheme that predicts unknown gene values from known ones. Expression magnitude is retained through binning. Pretrained on ~33 million cells. This encoding supports conditional generation of expression values and is the basis for its perturbation-prediction mode.

**scFoundation** (Hao et al., *Nature Methods* 2024) uses a read-depth-aware encoder-decoder over the full ~20,000-gene vector with continuous value embeddings, pretrained on ~50 million cells at 100M parameters. The explicit read-depth conditioning — the model is given both the input and target total counts — is a direct attack on the depth-confounding problem that other encodings handle by discarding magnitude.

**Universal Cell Embeddings (UCE)** (Rosen et al.) takes a different route: genes are represented by *protein-language-model embeddings of their products*, so a gene the model has never seen has a representation, and cells from species not in the training data can be embedded. This is the only one of these designs that addresses cross-species transfer architecturally rather than by fine-tuning.

**GeneCompass** adds cross-species pretraining over human and mouse with prior knowledge injected as gene-level features (regulatory network membership, promoter motifs, co-expression), testing whether explicit biological priors improve on pure self-supervision.

**CellVQ** and related vector-quantized approaches learn a discrete codebook of cell states, replacing the continuous embedding with a finite vocabulary. The motivation is interpretability and composability: a discrete code can be reasoned about and recombined in ways a continuous vector cannot.

```python
import jax, jax.numpy as jnp, flax.linen as nn

def rank_tokenize(counts: jnp.ndarray, median_expr: jnp.ndarray, k: int = 2048):
    """Geneformer-style rank encoding: depth-invariant, magnitude-free."""
    norm = counts / (median_expr + 1e-9)
    idx = jnp.argsort(-norm)[:k]
    return idx                                     # sequence of gene ids

def value_tokenize(counts: jnp.ndarray, n_bins: int = 51):
    """scGPT-style: (gene id, expression bin) pairs over non-zero genes."""
    nz = jnp.nonzero(counts, size=counts.shape[0])[0]
    v = jnp.log1p(counts[nz])
    edges = jnp.quantile(v, jnp.linspace(0, 1, n_bins))
    return nz, jnp.clip(jnp.searchsorted(edges, v), 0, n_bins - 1)

class CellTransformer(nn.Module):
    """Minimal gene-token transformer with additive value embeddings."""
    n_genes: int
    d_model: int = 512
    n_layers: int = 12
    n_heads: int = 8
    n_bins: int = 51

    @nn.compact
    def __call__(self, gene_ids, value_bins, mask, train: bool = True):
        h = (nn.Embed(self.n_genes, self.d_model)(gene_ids)
             + nn.Embed(self.n_bins, self.d_model)(value_bins))
        for _ in range(self.n_layers):
            a = nn.MultiHeadDotProductAttention(num_heads=self.n_heads)(
                nn.LayerNorm()(h), nn.LayerNorm()(h),
                mask=mask[:, None, None, :])
            h = h + a
            y = nn.LayerNorm()(h)
            h = h + nn.Dense(self.d_model)(nn.gelu(nn.Dense(4 * self.d_model)(y)))
        h = nn.LayerNorm()(h)
        return h, h.mean(axis=1)                    # per-gene states, cell embedding
```

Note what is absent from all of these encodings: there is no position. Genes have no natural order, so positional encodings are omitted or replaced by gene identity embeddings, which makes the transformer a set function over genes. That is the right inductive bias and it removes the mechanism by which language models exploit locality, which is part of why scaling behaves differently here.

## Pretraining objectives

Three objectives are in use. **Masked gene prediction** — mask a fraction of genes and predict their value or rank from the rest — is the dominant one and is a conditional-density-estimation objective over the gene-gene covariance structure. **Generative/autoregressive** prediction over an ordered gene sequence, as in scGPT's attention-masking scheme, extends this to conditional generation given an arbitrary known subset. **Contrastive** objectives align cells across batches or modalities and are typically used as an auxiliary loss for batch correction.

All three learn the correlation structure of expression. None of them involves an intervention, so nothing in pretraining distinguishes a correlational relationship from a causal one — the structural reason that pretrained representations help least on exactly the perturbation tasks they are advertised for (Ch. 478).

## Parameter scaling

Reported scaling results in this domain are weak compared with language. Model sizes span roughly 10M to a few hundred million parameters; scFoundation at 100M is among the larger. Published scaling curves show performance improving with corpus size and model size on reconstruction-type objectives, and flattening or non-monotone behaviour on downstream biological tasks. Several groups report that intermediate layers give better downstream representations than the final layer, which is the signature of a pretraining objective misaligned with the downstream task rather than of insufficient capacity — an evaluation of Geneformer, scBERT, scGPT and scFoundation as frozen feature extractors found that the useful depth is task-dependent and that final-layer embeddings are not the right default.

The plausible reason for weak scaling is data, not architecture. The ~30-50 million cells in these corpora are highly redundant: they are dominated by a few heavily studied tissues, they contain many near-duplicate cells from the same donors and experiments, and the effective number of distinct biological states is orders of magnitude smaller than the cell count. Scaling laws are a function of distinct information, not of sample count.

## What the representations are good for

Separating the claims by task:

**Cell-type annotation and integration.** Fine-tuned scFMs perform well, and so do much simpler methods. Highly-variable-gene selection plus PCA plus a nearest-neighbour classifier, or Harmony/scVI for integration, are competitive on most benchmarks. The honest statement is that scFMs are adequate here and not clearly better than established pipelines.

**Zero-shot embedding quality.** Evaluations of scFMs in a strictly zero-shot setting — no fine-tuning, embeddings used as-is — have repeatedly found them at or below simple baselines on clustering and batch-integration metrics. This is the single most replicated negative result in the area.

**Perturbation response.** Covered in Ch. 438 and Ch. 439. Pretrained embeddings supply modest or no gain over a linear model on the delta-space metrics that matter, and in VCBench's unseen-cell scenarios adding scFM cell embeddings produced selective gains — STATE benefited under both random and embedding-based splits, while CPA and BioLORD showed limited gains, indicating that whether a model can exploit an external cell representation is an architectural property rather than a property of the embedding.

**Gene-level and network tasks.** Gene embeddings carry recoverable functional signal — co-functional genes are nearby — and this is the least contested claim. Attribution-based diagnostics for scFMs, which ask whether a model's decisions rest on biologically meaningful genes rather than on spurious ones, are the right tool for substantiating it and have begun to be applied systematically.

**Transfer to new species.** UCE's protein-embedding gene representation is the only architecture that supports this natively, and it is the capability with the clearest argument for pretraining, because the alternative — training per species — is impossible for species with no atlas.

## Practical guidance

Use an scFM when the task needs a representation of genes rather than of cells, when the target species or tissue has little data and a cross-species architecture applies, or when a downstream model has an architecture that demonstrably exploits a cell embedding. Benchmark against PCA on highly variable genes before adopting one, evaluate intermediate layers rather than only the final one, and report the baseline. For perturbation prediction specifically, the pretrained representation is not the component that determines performance (Ch. 439), and effort spent on the training objective and the perturbation representation pays more.
