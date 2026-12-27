# Chapter 118 - Long-Context Architectures

- [The quadratic barrier and what sets the target length](#the-quadratic-barrier-and-what-sets-the-target-length)
- [Long convolutions and the Hyena operator](#long-convolutions-and-the-hyena-operator)
- [Selective state-space models](#selective-state-space-models)
- [Reverse-complement equivariance as architecture](#reverse-complement-equivariance-as-architecture)
- [Hybrid stacks and StripedHyena 2](#hybrid-stacks-and-stripedhyena-2)
- [Length extrapolation](#length-extrapolation)
- [Retrieval instead of context](#retrieval-instead-of-context)
- [Choosing](#choosing)

## The quadratic barrier and what sets the target length

Self-attention computes $\mathrm{softmax}(QK^\top/\sqrt{d})V$ with $Q, K, V \in \mathbb{R}^{L \times d}$. The $QK^\top$ product is $O(L^2 d)$ in time and, materialised, $O(L^2)$ in memory. FlashAttention removes the memory term by tiling and recomputation (Ch. 16) but not the time term. At $L = 2^{20}$ the attention matrix has $1.1 \times 10^{12}$ entries per head per layer; a 32-layer, 32-head model performs $\sim 10^{15}$ attention-related multiply-accumulates per forward pass per sequence. This is not a constant-factor problem.

The target length is set by biology, not convenience. Mammalian enhancers act over distances from a few kilobases to over a megabase; the median human gene spans ~24 kb with introns; topologically associating domains are $10^5$-$10^6$ bp; a bacterial genome is $10^6$-$10^7$ bp; a yeast chromosome is $2 \times 10^5$-$1.5 \times 10^6$ bp. A model that is to score a non-coding variant against the gene it regulates, or to generate a plausible chromosome (Ch. 153), needs $10^5$-$10^6$ tokens at single-nucleotide resolution. Three families of answer exist: make attention cheaper, replace attention, or retrieve instead of attending.

## Long convolutions and the Hyena operator

A convolution with a filter as long as the sequence has the same receptive field as attention. Computed directly it costs $O(L^2)$; computed through the FFT it costs $O(L \log L)$:

$$(h * u)[t] = \sum_{\tau} h[\tau] u[t - \tau] = \mathcal{F}^{-1}\left(\mathcal{F}(h) \odot \mathcal{F}(u)\right)[t]$$

The difficulty is parameterising a filter of length $10^6$ without $10^6$ parameters per channel. Hyena (Poli et al., ICML 2023) generates the filter implicitly from a small feedforward network evaluated on positional encodings, $h[\tau] = \mathrm{FFN}(\gamma(\tau)) \cdot \mathrm{decay}(\tau)$, with an explicit exponential decay window that makes the filter smooth and localises it. Expressivity lost to the fixed filter is recovered by multiplicative gating: the Hyena operator interleaves implicit long convolutions with element-wise products of input-dependent projections, giving a data-controlled operator that, stacked, approximates the content-based routing attention performs.

```python
import jax, jax.numpy as jnp
from jax.numpy.fft import rfft, irfft

def fft_conv(u, h):
    """Causal long convolution along the time axis. u: (L, D), h: (L, D)."""
    n = 2 * u.shape[0]
    y = irfft(rfft(u, n=n, axis=0) * rfft(h, n=n, axis=0), n=n, axis=0)
    return y[:u.shape[0]]

def hyena_filter(params, L, D, decay=1e-3):
    """Implicit filter: tiny MLP on positional features, times an exponential window."""
    t = jnp.arange(L)[:, None] / L
    feats = jnp.concatenate([t, jnp.sin(2 * jnp.pi * jnp.arange(1, 9) * t),
                                jnp.cos(2 * jnp.pi * jnp.arange(1, 9) * t)], axis=-1)
    h = jnp.tanh(feats @ params["w1"] + params["b1"]) @ params["w2"]   # (L, D)
    return h * jnp.exp(-decay * jnp.arange(L)[:, None])

def hyena_operator(params, u, order=2):
    """Interleaved gating and long convolution. u: (L, D)."""
    projs = [u @ params[f"p{i}"] for i in range(order + 1)]
    x = projs[0]
    for i in range(1, order + 1):
        h = hyena_filter(params[f"filt{i}"], u.shape[0], u.shape[1])
        x = projs[i] * fft_conv(x, h)
    return x @ params["out"]
```

HyenaDNA (Nguyen et al., NeurIPS 2023) applied this to the human reference at single-nucleotide resolution with contexts to 1 Mb, $500\times$ longer than the then-standard transformer gLM, at a fraction of the cost per token. Its weakness is the mirror of its strength: a fixed smooth filter is poorly suited to sharp, position-specific motifs, and HyenaDNA's comparative advantage is largest on long-range tasks and smallest on short-range ones such as splice-site detection.

## Selective state-space models

A linear state-space model maintains a hidden state $h_t \in \mathbb{R}^N$ per channel and recurses

$$h_t = \bar{A} h_{t-1} + \bar{B} x_t, \qquad y_t = C h_t + D x_t$$

with $\bar{A}, \bar{B}$ obtained by discretising a continuous system at step size $\Delta$. With $A$ time-invariant, the recurrence is a convolution and trains in $O(L \log L)$ through the FFT; this is S4, whose HiPPO initialisation of $A$ gives the state a principled memory of the input's history.

Mamba (Gu & Dao, COLM 2024) makes $\Delta$, $B$ and $C$ functions of the input. Selectivity lets the model decide, per position, whether to write a token into state or ignore it — the functional equivalent of attention deciding what to attend to. The cost is that the recurrence is no longer a convolution, so Mamba uses a hardware-aware parallel scan that keeps the state in SRAM and never materialises $h$ in HBM, recovering $O(L)$ training with high arithmetic intensity.

For genomics selectivity is the right inductive bias. Most of a megabase is repeat and spacer that a model should pass through without consuming state; a handful of positions — a motif, a splice junction, a start codon — should be written and retained. A time-invariant filter cannot make that distinction and a selective one can.

## Reverse-complement equivariance as architecture

Both strands of DNA carry the same information, so a model's output should transform predictably under $x \mapsto \bar{x}$ (reverse complement). The three available strategies cost different amounts:

1. **Augmentation.** Train on both strands and average at inference. Costs $2\times$ inference, gives only approximate equivariance, and wastes capacity representing the same function twice.
2. **Post-hoc conjoining.** Run the model on $x$ and $\bar{x}$ and average the outputs. Exactly invariant for sequence-level scores, still $2\times$ inference.
3. **Equivariant parameterisation.** Build the symmetry into the weights, so one forward pass is exactly equivariant.

Caduceus (Schiff et al., ICML 2024, arXiv:2403.03234) implements the third. Its MambaDNA block splits the channel dimension in half, reverse-complements one half, passes both halves through *the same* Mamba parameters, reverse-complements the second branch's output back, and concatenates along channels. Because the shared parameters see each strand's representation, the composed operator is provably RC-equivariant (the paper's Theorem 4.1) without doubling the channel dimension. Bi-directionality comes from BiMamba, which runs Mamba forward and on a length-reversed copy, flips the reversed output back and adds the two, sharing in- and out-projection weights so the parameter count does not double and the saving can be spent on depth.

Two variants result. **Caduceus-PS** (parameter sharing) stacks MambaDNA blocks with an RC-equivariant embedding and LM head and is pretrained with masked LM and no RC augmentation; downstream, the split hidden states are averaged for RC invariance. **Caduceus-Ph** (post-hoc conjoining) stacks BiMamba blocks, pretrains with masked LM plus RC augmentation, and averages the outputs over $x$ and $\bar{x}$ at inference.

Pretraining used HG38 with character-level tokenization, a 34,021-segment training split covering ~35 Gnt, at context lengths of 1K, 32K and 131K with 4-16 layers and hidden widths of 118-256. The parameter counts are the point of the paper: ~470K on Genomic Benchmarks against 436K for HyenaDNA and 264K for a CNN, and ~1.9M on the Nucleotide Transformer tasks against 1.6M for HyenaDNA, 117M for DNABERT-2, 500M for NT-v2 and 252M for Enformer. At ~1.9M parameters Caduceus-Ph beats attention-based models with two orders of magnitude more parameters on 8 of 18 NT tasks; on human-enhancer-Ensembl, Caduceus-PS reaches 0.900 against HyenaDNA's 0.849. On variant effect prediction stratified by distance to the transcription start site, Caduceus beats HyenaDNA consistently and Caduceus-PS exceeds NT-v2 (500M) particularly at long distances, outperforming even Enformer beyond 100 kb from the TSS. HyenaDNA remains stronger on splice-site tasks, consistent with the long-convolution filter's difficulty with sharp local signals.

Equivariance is therefore not a tidiness argument. Halving the function class the model must represent is equivalent to doubling the effective data, and the effect is largest exactly where data are thinnest — long-range, low-signal regulatory tasks.

## Hybrid stacks and StripedHyena 2

No single operator is best at every range. Attention performs exact content-based retrieval but is quadratic. Long convolutions and SSMs are subquadratic but compress history into fixed-size state, so exact recall of a specific distant token degrades. The resolution is to stripe them: most layers subquadratic, a minority attention.

StripedHyena interleaved Hyena operators with a minority of rotary attention layers. StripedHyena 2, the backbone of Evo 2 (Brixi et al., 2025, bioRxiv 2025.02.18.638918; Ch. 119), is a convolutional multi-hybrid combining three input-dependent convolution operators with self-attention in a striped layout:

- **Hyena-SE** (short explicit), inner filter length 7 — motif-scale, parameterised explicitly;
- **Hyena-MR** (medium regularised), inner filter length 128 — nucleosome- and exon-scale;
- **Hyena-LI** (long implicit) — the implicit long filter covering the full context;
- **Rotary self-attention** — exact long-range recall, applied in a minority of layers.

GELU appears only in the first layer. The design maps operator receptive field onto the length scales of genomic features: a 7-tap explicit filter is a motif detector, a 128-tap filter spans a nucleosome footprint, the implicit filter spans the chromosome, and attention supplies the exact retrieval that no fixed filter provides. The striped layout also matters for throughput: short explicit convolutions have far higher arithmetic intensity than attention, so a stack dominated by them trains at a much higher utilisation at long context.

## Length extrapolation

A property of SSM and long-convolution stacks with no attention analogue: they generalise to sequences far longer than those seen in training. Benchmarking Caduceus and Hawk against a 50M-parameter transformer on long-range genomics tasks (arXiv:2504.06304), state-space models handled contexts 10-100$\times$ longer than their training length without further training and processed 1M-token sequences on a single GPU, while the transformer baseline could not extrapolate past its training length at all. The mechanism is that a recurrence has no position-indexed parameters to run out of — the state update is the same at $t = 10^3$ and $t = 10^6$ — whereas attention with learned or interpolated positional embeddings is calibrated to a specific range. ALiBi and rotary with base-frequency scaling mitigate this for transformers but do not eliminate it; Evo 2's context extension still required an explicit midtraining stage with rotary base-frequency increases and positional interpolation at each context doubling (Ch. 119).

For practice: an SSM-based gLM pretrained at 131K can be applied to a 1 Mb locus with a quality penalty but without retraining, which is operationally useful when the alternative is training a new model.

## Retrieval instead of context

The fourth strategy denies the premise. If the reason to want a megabase of context is to capture evolutionary constraint, supplying homologous sequence directly is cheaper than making the model infer it from a long window of one genome.

RAGenome (Ch. 117) retrieves aligned homologs from a 100-vertebrate whole-genome alignment, removes the 73% of positions that are alignment gaps while preserving each surviving token's alignment column as its rotary position index, and selects 89 species under a token budget by round-robin across phylogenetic clades. Fusion is by cross-attention: 12 sliding-window local attention layers of window 512 handle the query, and 3 cross-attention layers let it attend to the retrieved set, each species tagged with a taxonomy embedding from its NCBI lineage. Context reaches 13,312 nt — short by Evo 2's standards, long by MSA-conditioned standards — and total training cost was ~16,000 GPU hours.

The outcome, quantified in Ch. 117's comparison table, is that retrieval wins decisively on variant effect prediction (AUROC 0.87 at 168M parameters against 0.80 for Evo 2 at 7B and 0.57 for NT-MS at 2.5B) and loses on gene finding, where learned grammar over long unaligned windows is what the task rewards. The constraint is that a whole-genome alignment must exist and be computed at inference, which rules out the method for designed sequence and for newly assembled genomes with no close relatives.

## Choosing

| Requirement | Architecture |
|---|---|
| Sub-kilobase classification, cheap | BPE transformer encoder (DNABERT-2) |
| Single-nucleotide variant scoring, conservation-dominated | Alignment-conditioned (GPN-MSA, RAGenome) |
| 10-100 kb regulatory tasks, small parameter budget | RC-equivariant SSM (Caduceus) |
| $10^5$-$10^6$ bp, generation required | Striped hybrid (StripedHyena 2 / Evo 2) |
| Cell-type-specific quantitative tracks | Supervised U-Net plus transformer (AlphaGenome, Ch. 120) |

The last row is a different problem class, not a different solution to the same one: a track predictor consumes functional measurements and cannot generate sequence, which is the distinction drawn at the end of Ch. 116.
