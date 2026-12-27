# Chapter 16 - Compute Infrastructure for Genomic ML

- [The memory budget](#the-memory-budget)
- [Subquadratic architectures](#subquadratic-architectures)
- [Sharding](#sharding)
- [Mixed precision, and a cautionary case](#mixed-precision-and-a-cautionary-case)
- [Activation checkpointing](#activation-checkpointing)
- [Attention kernels](#attention-kernels)
- [Streaming genome-scale data](#streaming-genome-scale-data)
- [Inference](#inference)
- [Practical sizing](#practical-sizing)

Genomic models differ from language models in one respect that drives every infrastructure decision: the sequences are much longer. A regulatory model needs hundreds of kilobases of receptive field to see enhancer-promoter contacts (Ch. 3), and a whole-genome model needs more. At single-nucleotide resolution (Ch. 10) that is 10⁵-10⁶ tokens per example, against 10³-10⁴ for typical text. Memory, not parameter count, is the binding constraint.

## The memory budget

Training memory has four components, and only one of them is what people usually estimate.

**Parameters, gradients and optimizer state.** For Adam in mixed precision: parameters in bf16 (2 bytes) plus an fp32 master copy (4), gradients (2-4), and two fp32 moment estimates (8). That is 16-18 bytes per parameter, so a 1B-parameter model needs roughly 16-18 GB before a single activation is stored. This is why ZeRO-style optimizer sharding exists.

**Activations.** Proportional to batch × length × width × depth, and this is the term that explodes with sequence length.

**Attention intermediates.** A naive attention implementation materializes an $L \times L$ score matrix per head per layer. At $L = 10^5$ that is 10¹⁰ entries per head — 20 GB in bf16 for one head of one layer. Any long-context model must avoid materializing it.

**Fragmentation and workspace.** Allocator overhead, collective buffers, kernel workspaces. Typically 10-20% and routinely the difference between fitting and not.

```python
def training_memory_gb(n_params: int, batch: int, seq_len: int, d_model: int,
                       n_layers: int, n_heads: int,
                       bytes_per_act: int = 2,
                       materialize_attention: bool = False,
                       remat: bool = False,
                       zero_stage: int = 0, n_devices: int = 1) -> dict:
    """First-order memory accounting. Use it before launching, not after OOM."""
    GB = 1024 ** 3
    # bf16 params + fp32 master + bf16 grads + fp32 Adam m,v
    per_param = 2 + 4 + 2 + 8
    state = n_params * per_param
    if zero_stage >= 1:       # optimizer state sharded
        state -= n_params * 8 * (1 - 1 / n_devices)
    if zero_stage >= 2:       # + gradients sharded
        state -= n_params * 2 * (1 - 1 / n_devices)
    if zero_stage >= 3:       # + parameters sharded
        state -= n_params * (2 + 4) * (1 - 1 / n_devices)

    # ~10 tensors of width d_model saved per transformer layer
    per_layer_act = batch * seq_len * d_model * bytes_per_act * 10
    acts = per_layer_act * (1 if remat else n_layers)

    attn = (batch * n_heads * seq_len * seq_len * bytes_per_act * n_layers
            if materialize_attention else 0)

    total = state + acts + attn
    return {"state_gb": state / GB, "activations_gb": acts / GB,
            "attention_gb": attn / GB,
            "total_gb": total / GB, "with_overhead_gb": total * 1.15 / GB}
```

Run this with $L = 131{,}072$, $d = 1024$, 24 layers, 16 heads and `materialize_attention=True` and the attention term alone is in the terabytes. That number is why FlashAttention-class kernels are not an optimization but a precondition.

## Subquadratic architectures

The other response to quadratic attention is to not use attention for the long axis. Genomic modelling adopted this earlier and more thoroughly than NLP did:

- **Dilated convolutions** (Basenji, Enformer's convolutional trunk) grow the receptive field geometrically with depth at linear cost, and are still the right choice up to ~100 kb.
- **Implicit long convolutions** (Hyena) parameterize a global filter with an MLP over positions and apply it by FFT, giving $O(L \log L)$ with a receptive field equal to the sequence. HyenaDNA used this to reach a million-token context at single-nucleotide resolution.
- **State-space models** (S4, Mamba) are linear in length with a constant-size recurrent state, which makes inference memory independent of context. Caduceus (arXiv:2403.03234) builds a bi-directional, reverse-complement-equivariant variant; InstaDeep's evaluation of state-space models in long-range genomics (arXiv:2504.06304) is the systematic comparison.
- **Hybrids** interleave a few attention layers among subquadratic ones, which recovers the in-context retrieval that pure SSMs lack. StripedHyena, the backbone of Evo and Evo 2, is the genomic instance.
- **Dense attention at long context** remains viable with enough engineering: Gene42 (arXiv:2503.16565) trained with dense attention to 192 kb at single-nucleotide resolution.

The architectural trade-off is specific: attention does associative recall across the sequence, which matters for a model that must relate a distal enhancer to a promoter by content rather than by position; convolution and SSM layers propagate information by position. Pure SSM genomic models have measurable weaknesses on tasks requiring content-addressed long-range lookup, which is the reason hybrids won.

## Sharding

Four axes of parallelism, which compose.

**Data parallel.** Replicate the model, split the batch, all-reduce gradients. Simple and the first thing to use. With ZeRO/FSDP the replication of optimizer state, gradients and parameters is progressively removed.

**Tensor parallel.** Split individual weight matrices across devices. Requires fast interconnect (NVLink within a node), because every layer involves a collective.

**Pipeline parallel.** Split layers across devices. Tolerates slower interconnect, introduces bubble overhead, and needs microbatching to fill the pipe.

**Sequence (context) parallel.** Split the sequence axis itself. This is the axis that matters for genomics and is comparatively rare in text workloads. For attention it requires ring attention — passing key/value blocks around a device ring so each device attends to the whole sequence while holding only its own slice — which makes context length scale with device count. For convolutional and SSM layers it requires halo exchange of boundary elements sized to the receptive field.

Current JAX expresses all of this through a device mesh with named axes:

```python
import jax
import jax.numpy as jnp
from functools import partial

# Mesh with three axes: data, sequence, and model (tensor) parallelism.
mesh = jax.make_mesh((2, 4, 2), ("data", "seq", "model"))
jax.set_mesh(mesh)

# Shard a long-sequence batch along batch and sequence.
#   tokens: (batch, seq_len)
tokens = jax.device_put(tokens, jax.P("data", "seq"))

# Shard weights along the model axis; a feed-forward block splits its
# hidden dimension so the up-projection is column-parallel and the
# down-projection is row-parallel, needing one reduce per block.
w_up   = jax.device_put(w_up,   jax.P(None, "model"))
w_down = jax.device_put(w_down, jax.P("model", None))

@jax.jit
def ffn(x, w_up, w_down):
    h = jax.nn.gelu(x @ w_up)                       # sharded on "model"
    y = h @ w_down                                   # reduces over "model"
    return jax.lax.with_sharding_constraint(y, jax.P("data", "seq", None))
```

For the halo exchange that a sequence-sharded convolution needs, the collective must be written explicitly, which is what `shard_map` is for:

```python
@partial(jax.shard_map, out_specs=jax.P("data", "seq", None))
def sharded_depthwise_conv(x_shard, kernel):
    """x_shard: (b, seq_len/N, d) on each device. Exchange `halo` positions
    with ring neighbours so every device's output is identical to the
    unsharded result at the block boundaries."""
    halo = kernel.shape[0] // 2
    left = jax.lax.ppermute(x_shard[:, -halo:, :], "seq",
                            [(i, (i + 1) % 4) for i in range(4)])
    right = jax.lax.ppermute(x_shard[:, :halo, :], "seq",
                             [(i, (i - 1) % 4) for i in range(4)])
    padded = jnp.concatenate([left, x_shard, right], axis=1)
    return jax.lax.conv_general_dilated(
        padded, kernel, window_strides=(1,), padding="VALID",
        dimension_numbers=("NWC", "WIO", "NWC"),
        feature_group_count=x_shard.shape[-1])
```

Getting the halo size wrong is a silent correctness bug: the model trains, the loss decreases, and the outputs differ from the unsharded computation at every block boundary. Test sharded implementations against a single-device reference on a small input, numerically, before trusting them.

In PyTorch the equivalents are FSDP2 and DTensor, with `torch.distributed.tensor.parallel` for tensor parallelism and ring-attention implementations in `ring-flash-attention` and in Megatron-style frameworks.

## Mixed precision, and a cautionary case

**bf16** is the safe default: the same exponent range as fp32, so no loss scaling is needed, with reduced mantissa. **fp16** has a narrower exponent range and requires dynamic loss scaling to avoid gradient underflow. **fp8** halves memory and bandwidth again and is now used in production training, with per-tensor or per-block scaling.

The critical and under-appreciated point is that **a number format specifies storage, not arithmetic**. The OCP FP8 specification defines encodings and explicitly excludes arithmetic on them from its scope. Tensor cores differ in how many bits they retain while accumulating FP8 products — measured at 13 fraction bits on Hopper and Ada against 25 on B200 and RTX PRO 6000 — and libraries differ in how partial sums are split and recombined. A checkpoint can therefore depend on the accumulation behaviour of the hardware it was trained on.

Evo 2 is the documented case (Ding & Qin, arXiv:2610.39415). Its 1B and 40B checkpoints carry a Hopper FP8 requirement; on two Blackwell (sm_120) GPUs both fail the developers' forward test while the 7B passes, and on an RTX 5070 Ti the 40B's next-base accuracy falls to 25.7% — indistinguishable from guessing over four bases. The authors localized the dependence to a single projection (the first of 21 in the 1B model) and showed that *greater* arithmetic accuracy breaks it: natively 99.996% of that projection's outputs are correctly rounded against about 30% on H100, and fp32 accumulation of the same operands also fails. Emulating only that one projection, with weights unchanged, raised the 40B's BRCA1 variant-classification AUROC from 0.434 to 0.869 on an RTX 5070 Ti and from 0.481 to 0.867 on an RTX PRO 6000, against 0.868 on H100.

The operational lessons: a released low-precision checkpoint should state its reference arithmetic; reproducing a published genomic model's numbers requires matching hardware and kernel versions, not just weights and code; and a downstream result that looks like a biological finding can be an artefact of accumulation width. Record the GPU architecture, the CUDA and library versions and the attention kernel implementation in the model card (Ch. 18).

## Activation checkpointing

Recompute activations in the backward pass instead of storing them, trading roughly 30% more compute for an order-of-magnitude memory reduction. It is what makes long-context training possible at all, and the policy — which intermediates to keep — matters more than whether it is on.

```python
from jax.ad_checkpoint import checkpoint, checkpoint_policies as cp

# Keep the cheap-to-store, expensive-to-recompute results (matmul outputs);
# recompute elementwise activations, which are cheap.
@partial(checkpoint, policy=cp.dots_with_no_batch_dims_saveable)
def transformer_block(x, params):
    h = attention(layer_norm(x), params["attn"])
    x = x + h
    return x + ffn(layer_norm(x), params["ffn"])

def trunk(x, all_params):
    # scan over layers: one copy of the layer program, O(1) compile time
    def step(carry, p):
        return transformer_block(carry, p), None
    y, _ = jax.lax.scan(step, x, all_params)
    return y
```

Using `lax.scan` over identical layers rather than a Python loop also matters at this scale: it keeps compile time and program size constant in depth, which otherwise becomes the bottleneck for deep long-context models.

## Attention kernels

FlashAttention and its successors compute exact attention without materializing the $L \times L$ matrix, by tiling the computation into blocks that fit in SRAM and maintaining a running softmax normalization across blocks (the online-softmax trick). The result is exact, with memory linear in $L$ rather than quadratic, and it is faster because attention at long context is bandwidth-bound rather than compute-bound.

Use the established implementations rather than writing one: `flash-attn` for PyTorch on CUDA, `jax.nn.dot_product_attention` with the cuDNN backend or `jax.experimental.pallas.ops` kernels in JAX, and the vendor libraries underneath both. Writing a custom attention kernel is justified only by a genuinely novel masking or sparsity pattern, and even then starting from a published kernel is the sane route.

For genomic models the relevant variants are those that handle very long contexts and structured masks: sliding-window and dilated-window attention for local-plus-sparse receptive fields, and ring attention for sequence-sharded exact attention across devices.

## Streaming genome-scale data

A training run that reads a 3 GB reference genome is trivial. One that reads tens of terabytes of reads, or a multi-terabyte single-cell corpus, is an I/O engineering problem, and the input pipeline is frequently the actual bottleneck.

Requirements for a corpus at this scale: chunked, compressed storage addressable by range without decompressing the whole file; cloud-native access so the data need not be copied to local disk; deterministic shuffling that does not require a global shuffle; and resumption from a checkpoint without replaying the epoch.

```python
import zarr
import tensorstore as ts
import numpy as np

# Zarr v3 over object storage: chunked, compressed, range-addressable.
store = zarr.storage.FsspecStore.from_url("s3://corpus/genomes.zarr")
root = zarr.open_group(store=store, mode="r")
seq = root["sequence"]      # (n_contigs, max_len) uint8, chunked

# TensorStore gives async reads with an explicit cache, which keeps the
# accelerator fed where a synchronous reader would stall it.
spec = {
    "driver": "zarr3",
    "kvstore": {"driver": "s3", "bucket": "corpus", "path": "genomes.zarr/sequence"},
    "context": {"cache_pool": {"total_bytes_limit": 8 * 1024 ** 3}},
}
arr = ts.open(spec).result()

def sample_window(arr, contig_lengths, window: int, rng: np.random.Generator):
    """Length-weighted sampling, so every genomic position is equally likely
    rather than every contig. Returns an awaitable TensorStore read."""
    p = contig_lengths / contig_lengths.sum()
    c = rng.choice(len(contig_lengths), p=p)
    start = rng.integers(0, max(1, contig_lengths[c] - window))
    return arr[c, start:start + window].read()
```

Formats in practice: **Zarr** (and VCF-Zarr for variant data) for n-dimensional arrays with cloud-native chunking, now the standard for large single-cell and genomic array data; **ArrayRecord** or **WebDataset** sharded tar files for record-oriented streaming; **AnnData/h5ad** for single-cell on local disk, with **SOMA/TileDB** for the out-of-core version (Ch. 13's Census API is built on it); **CRAM** for reads, which is reference-compressed and therefore requires the exact reference to decode (Ch. 27). Grain (JAX) and `torchdata`/`StatefulDataLoader` (PyTorch) provide deterministic, resumable iteration, which matters because a long training run will be preempted.

Two sampling subtleties specific to genomic corpora. Sampling windows uniformly over contigs oversamples short contigs, so weight by length. And deduplication must happen in the corpus, not in the sampler: near-duplicate genomic regions and near-duplicate genomes in a multi-species corpus are both abundant (Ch. 2), and they inflate effective epochs on repeated content while the loss curve looks healthy — the same homology problem as Ch. 14, appearing on the training side.

## Inference

Inference has a different profile. For long-context scoring — in-silico saturation mutagenesis over a locus, or variant scoring genome-wide — the workload is many forward passes over overlapping windows, which is embarrassingly parallel and throughput-bound, so batch across windows and shard across devices with no collectives. For autoregressive generation, memory is dominated by the KV cache, which is linear in context and in batch; this is where SSM backbones have a structural advantage, since their recurrent state is constant in length.

Structure prediction inverts the usual trade-off: AlphaFold-class models are dominated by the $O(N^3)$ triangle operations over the pair representation (Ch. 11), so inference on long chains and large complexes needs chunked evaluation of those updates and, in practice, more memory per sequence than training a sequence model of comparable parameter count.

## Practical sizing

Before writing a training script: compute the memory budget from the formula above; decide the longest context the task actually requires, since context is the most expensive axis; pick the architecture that reaches it subquadratically rather than buying hardware to do it quadratically; verify any sharded implementation numerically against a single-device reference; and pin the precision, kernel and hardware in the model card. The last of those costs nothing at the time and is the difference between a reproducible result and the Evo 2 situation.
