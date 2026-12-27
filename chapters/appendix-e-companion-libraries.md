# Appendix E - Companion Libraries

- [Layout](#layout)
- [gebook: chapter-to-module mapping](#gebook-chapter-to-module-mapping)
- [seqkernels: chapter-to-module mapping](#seqkernels-chapter-to-module-mapping)
- [The parity requirement](#the-parity-requirement)
- [Build](#build)
- [What belongs in which language](#what-belongs-in-which-language)
- [Pending](#pending)

The code in this book is organized as two installable artefacts rather than as a directory of scripts. `gebook` is a Python distribution of JAX reference implementations; `seqkernels` is a Rust crate that compiles to both a Rust library and a Python extension module, following the build in Ch. 17. The split follows the convention in `CONVENTIONS.md`: JAX for models, training and inference; Rust for sequence indexing, k-mer and alignment kernels, graph traversal and genome-scale inner loops.

The environment that pins both is the pixi project in Ch. 18, which fixes the Python, JAX and bioinformatics tool versions together, because a JAX version and a `samtools` version can each break a pipeline and neither is captured by the other's lockfile.

## Layout

```text
ge-book/
├── pixi.toml                  # environment, Ch. 18
├── gebook/                    # Python distribution, JAX
│   ├── encoding/              # sequence and expression encodings
│   ├── geometry/              # frames, SE(3), superposition, structural scores
│   ├── nn/                    # architecture blocks
│   ├── train/                 # determinism, sharding, run manifests
│   ├── hmm/                   # forward-backward, Viterbi, pair and copying HMMs
│   ├── counts/                # count GLMs, dispersion, normalization
│   ├── spatial/               # deconvolution, spatial statistics
│   ├── spectra/               # fragment series, spectral scoring
│   ├── popgen/                # summary statistics and simulation-based inference
│   ├── quantgen/              # genomic prediction
│   ├── dynamics/              # ODE fitting, identifiability, hybrid models
│   ├── stochastic/            # Gillespie and tau-leaping
│   ├── chem/                  # molecular representation and property models
│   ├── generative/            # flow matching, trans-dimensional and RL objectives
│   ├── design/                # multi-objective scoring, oracles, design loops
│   ├── uq/                    # calibration, conformal prediction, ensembles
│   ├── interpret/             # attribution, motif discovery, sparse autoencoders
│   ├── causal/                # interventional orientation, MR estimators
│   └── eval/                  # splits, leakage controls, baselines
├── seqkernels/                # Rust crate + PyO3 extension module
│   ├── Cargo.toml
│   └── src/
│       ├── kmer.rs            # two-bit packing, canonical k-mers, minimizers
│       ├── sketch.rs          # FracMinHash, hashing, cardinality
│       ├── align.rs           # banded affine SW, wavefront, X-drop, profiles
│       ├── index.rs           # rank/select, FM-index, fragment index
│       ├── graph.rs           # unitigs, superbubbles, GFA, junction graphs
│       ├── io.rs              # FASTQ/BAM/CRAM/GFA/AGP over noodles
│       ├── pileup.rs          # candidate encoding for variant callers
│       ├── sv.rs              # CIGAR spans, split and inline signatures
│       ├── phase.rs           # phasing DP, Li-Stephens copying
│       ├── quant.rs           # pseudoalignment, UMI deduplication
│       ├── popgen.rs          # packed genotypes, EHH, coalescent HMM
│       └── bind.rs            # PyO3 bridge, Ch. 17
└── tests/
    └── test_parity.py         # cross-implementation agreement
```

## gebook: chapter-to-module mapping

| Module | What it provides | Chapters |
|---|---|---|
| `encoding` | One-hot and k-mer encodings, codon tokenization, tokenizer frame shifts, expression and multi-omic representations | Ch. 10, Ch. 12, Ch. 419 |
| `geometry` | Distance geometry, chirality, residue frames, local-frame transforms, weighted superposition, TM-score, centre-of-mass removal | Ch. 11, Ch. 81, Ch. 129, Ch. 175 |
| `nn` | Transformer and FFN blocks, FFT convolution, Hyena operators, depthwise convolution, rotary embeddings, triangle multiplication | Ch. 16, Ch. 118, Ch. 129, Ch. 298 |
| `train` | Determinism controls, git and file-digest run manifests, memory budgeting, sharding, mixed precision, activation checkpointing | Ch. 16, Ch. 18 |
| `hmm` | Log-space forward-backward and Viterbi, pair-HMM genotype likelihoods, Li-Stephens copying posteriors, coalescent HMM emissions | Ch. 25, Ch. 38, Ch. 46, Ch. 97 |
| `counts` | Negative-binomial likelihoods, IRLS, Cox-Reid adjusted profile likelihood, dispersion trend fitting and shrinkage, sctransform residuals, EM quantification, Dirichlet-multinomial tests | Ch. 57, Ch. 58, Ch. 59, Ch. 61, Ch. 170 |
| `spatial` | Reference-based and reference-free deconvolution, Gaussian-process spatially variable gene tests, Moran's I and Geary's C, k-NN spatial weights, Harmony-style integration | Ch. 62, Ch. 69, Ch. 70, Ch. 71 |
| `spectra` | Theoretical fragment series, ion layout, spectral angle and cosine, missing-fragmentation ratios, glycan composition and mass | Ch. 76, Ch. 77, Ch. 82 |
| `popgen` | Site-frequency and LD summaries, Jukes-Cantor and Nei-Gojobori distances, Tajima's D, Fitch parsimony, GTR likelihood, pruning likelihood, normalizing-flow and MLP posteriors for simulation-based inference | Ch. 93, Ch. 96, Ch. 98 |
| `quantgen` | GBLUP, biparental panel construction, within-family prediction, neural genomic prediction | Ch. 111 |
| `dynamics` | ODE right-hand-side construction and Diffrax integration, multiple shooting, curriculum fitting, multistart with bounded parameters, identifiability rank and profile likelihood, hybrid and universal differential equations, gradient-normalized losses, PK and QSP structures, control-theoretic designs | Ch. 247, Ch. 248, Ch. 252, Ch. 253, Ch. 266, Ch. 269, Ch. 270, Ch. 271, Ch. 272, Ch. 273, Ch. 275, Ch. 276, Ch. 288, Ch. 289, Ch. 291, Ch. 300, Ch. 301 |
| `stochastic` | Propensity evaluation, tau-leaping, next-reaction method, mechanics steps for agent-based tissue models | Ch. 250, Ch. 285, Ch. 287 |
| `chem` | Pooled molecular representations, test-time augmentation, conformer handling, descriptor-based potentials, ACSF symmetry functions and atomic basis construction | Ch. 158, Ch. 159, Ch. 160, Ch. 193 |
| `generative` | Conditional flow matching, unbalanced Sinkhorn and atom cost matrices, jump rates for trans-dimensional sampling, REINVENT and trajectory-balance objectives, fragment vocabularies, genetic-algorithm steps | Ch. 173, Ch. 174, Ch. 175, Ch. 176 |
| `design` | Desirability functions, multi-parameter optimization scores, Pareto fronts and hypervolume, importance-guided sampling, predictive oracles, sequence design objectives and reliability checks | Ch. 148, Ch. 149, Ch. 180, Ch. 456, Ch. 457 |
| `uq` | Heteroscedastic and Gaussian negative log-likelihoods, deep ensembles, Gaussian-process predictions, split and Mondrian conformal prediction, variance recalibration, coverage reports, expected improvement | Ch. 161, Ch. 163, Ch. 475 |
| `interpret` | In-silico saturation mutagenesis, integrated gradients, dinucleotide-shuffled nulls, sparse-autoencoder losses, motif-to-database matching | Ch. 419, Ch. 477 |
| `causal` | Orientation from interventions, interventional power, Mendelian-randomization estimators, sparse-shift penalties | Ch. 478 |
| `eval` | Cluster-aware splitters, nearest-neighbour and k-mer leakage controls, mean-response baselines, calibration curves | Ch. 14, Ch. 473 |
| `editing` | Guide on-target and off-target encodings, paired-guide joint objectives, microhomology enumeration and MMEJ strength, base-editing allele spaces, pegRNA enumeration and primer-binding-site melting temperature | Ch. 419, Ch. 420, Ch. 421, Ch. 424, Ch. 425, Ch. 426 |
| `circuits` | Hill repression, repressilator and incoherent feed-forward dynamics, oscillation metrics and Hopf boundaries, antithetic integral feedback, protease-circuit truth tables, host load coupling | Ch. 308, Ch. 313, Ch. 330, Ch. 331, Ch. 333 |
| `omics_models` | Single-cell and metagenomic foundation-model components: rank and value tokenization, masked-token objectives, contig encoding, delta-aligned perturbation losses | Ch. 85, Ch. 88, Ch. 437, Ch. 438 |
| `variants` | Pileup encoding and training steps for learned callers, phased evidence, copy-number segmentation and Viterbi, mutational-signature NMF, clonal Gibbs sampling, clone-tree enumeration, limit-of-detection models | Ch. 39, Ch. 40, Ch. 45, Ch. 50, Ch. 52, Ch. 53, Ch. 55, Ch. 120, Ch. 121 |
| `vectors` | Capsid peptide encoding, multi-function screening, conjunctive ranking for tissue targeting | Ch. 431, Ch. 432 |
| `assays` | Tobit and hierarchical assay models, assay overlap graphs, masked heteroscedastic and forward-corrected losses | Ch. 15 |
| `neuro` | Deconvolution of calcium traces, autoregressive coefficient estimation, variational fitting, decoder objectives | Ch. 297, Ch. 300 |
| `ecology` | Primer degeneracy, amplifiability and mismatch profiles, site likelihoods for occupancy models | Ch. 101 |

## seqkernels: chapter-to-module mapping

| Module | What it provides | Chapters |
|---|---|---|
| `kmer` | Two-bit base codes, reverse complement on packed words, canonical k-mer iteration, minimizers, open syncmers, tetranucleotide composition | Ch. 17, Ch. 23, Ch. 28, Ch. 85, Ch. 92 |
| `sketch` | MurmurHash3 and SplitMix64, FracMinHash sketches, k-mer spectrum evaluation against read sets | Ch. 28, Ch. 32 |
| `align` | Banded Smith-Waterman with affine gaps, wavefront alignment, ungapped X-drop extension, two-hit triggering, profile-to-profile alignment, anchor chaining | Ch. 20, Ch. 21, Ch. 22, Ch. 95 |
| `index` | Bit-vector rank, FM-index construction and backward search, fragment-ion index, sparse hash indexes over contigs | Ch. 23, Ch. 75, Ch. 92 |
| `graph` | Unitig construction, range-minimum queries, topological order, superbubble detection, GFA segments, paths and walks, allele enumeration and support, junction graphs for complex rearrangements | Ch. 24, Ch. 34, Ch. 36, Ch. 54 |
| `io` | FASTQ summarization, region counting over indexed BAM, AGP parsing and object construction, format conversion | Ch. 17, Ch. 26, Ch. 27, Ch. 31 |
| `pileup` | Candidate generation, read walking and support counting, pileup tensor encoding for learned callers | Ch. 39 |
| `sv` | CIGAR span parsing, split-read and inline signatures, tandem-repeat read classification and repeat-length estimation | Ch. 42, Ch. 44 |
| `phase` | Phasing solver over read-fragment matrices, Li-Stephens column costs and forward recursion | Ch. 30, Ch. 46 |
| `quant` | Pseudoalignment against a transcript index, intron clustering, UMI graph construction and greedy cover | Ch. 57, Ch. 59, Ch. 60 |
| `popgen` | Packed genotype matrices, streaming moments, marginal association statistics, extended haplotype homozygosity and iHS, coalescent HMM, mutation-annotated tree operations, pseudohaploid calling with damage filters | Ch. 94, Ch. 96, Ch. 97, Ch. 99, Ch. 100 |
| `screen` | Barcode and UMI error correction, guide packing and mismatch scanning, CRISPR array detection, primer amplification with IUPAC masks | Ch. 26, Ch. 89, Ch. 101, Ch. 420 |
| `simd` | Pre-alignment filtering kernels and vector-extension variants | Ch. 19 |
| `bind` | PyO3 entry points, GIL release around compute, zero-copy NumPy views | Ch. 17 |

## The parity requirement

The two implementations overlap where a kernel is needed in both a pipeline and a training loop, and an overlap that is not tested drifts. Canonical k-mer counting is the clearest case: it appears in sketching (Ch. 28), assembly evaluation (Ch. 32), binning (Ch. 85) and as a baseline that several benchmark claims in this book are read against (Ch. 473). If the Rust and JAX definitions of "canonical" disagree, the baseline and the pipeline disagree silently.

The Rust side packs two bits per base and emits `min(forward, revcomp)` per window, skipping windows that contain a non-ACGT base:

```rust
#[inline]
pub fn code(b: u8) -> Option<u64> {
    match b {
        b'A' | b'a' => Some(0),
        b'C' | b'c' => Some(1),
        b'G' | b'g' => Some(2),
        b'T' | b't' => Some(3),
        _ => None,
    }
}

/// Reverse complement of a packed k-mer, two bits per base.
#[inline]
pub fn revcomp(mut x: u64, k: usize) -> u64 {
    let mut r = 0u64;
    for _ in 0..k {
        r = (r << 2) | (3 - (x & 3));
        x >>= 2;
    }
    r
}

/// Call `f` once per canonical k-mer, skipping windows with a non-ACGT base.
pub fn for_each_canonical<F: FnMut(u64)>(seq: &[u8], k: usize, mut f: F) {
    assert!(k > 0 && k <= 31, "k must be in 1..=31 for a u64 packing");
    let mask = (1u64 << (2 * k)) - 1;
    let mut fwd = 0u64;
    let mut run = 0usize;
    for &b in seq {
        match code(b) {
            Some(c) => {
                fwd = ((fwd << 2) | c) & mask;
                run += 1;
                if run >= k {
                    let rc = revcomp(fwd, k);
                    f(fwd.min(rc));
                }
            }
            None => {
                run = 0;
                fwd = 0;
            }
        }
    }
}
```

The JAX side computes the same thing over a window matrix, which is what makes it usable inside a jitted baseline:

```python
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

BASES = "ACGT"
_LUT = jnp.full((256,), 4, dtype=jnp.int32).at[
    jnp.array([ord(c) for c in BASES + BASES.lower()], dtype=jnp.int32)
].set(jnp.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=jnp.int32))


def codes(seq: str) -> jax.Array:
    """Map bases to 0..3, with 4 for anything else."""
    return _LUT[jnp.frombuffer(seq.encode(), dtype=jnp.uint8).astype(jnp.int32)]


def onehot(seq: str) -> jax.Array:
    """(L, 4) one-hot; a non-ACGT base is an all-zero row, not a uniform row.

    The distinction matters: a uniform row asserts equal evidence for every
    base, which is a different claim from no evidence (Ch. 10)."""
    c = codes(seq)
    return jnp.where((c < 4)[:, None], jax.nn.one_hot(jnp.clip(c, 0, 3), 4), 0.0)


@functools.partial(jax.jit, static_argnums=1)
def _pack(c: jax.Array, k: int) -> tuple[jax.Array, jax.Array]:
    """Pack length-k windows two bits per base; return codes and a validity mask."""
    idx = jnp.arange(c.shape[0] - k + 1)[:, None] + jnp.arange(k)[None, :]
    win = c[idx]                                   # (n, k)
    valid = jnp.all(win < 4, axis=1)
    shifts = 2 * (k - 1 - jnp.arange(k))
    packed = jnp.sum(jnp.where(win < 4, win, 0).astype(jnp.uint64)
                     << shifts.astype(jnp.uint64), axis=1)
    return packed, valid


def _revcomp(x: jax.Array, k: int) -> jax.Array:
    """Reverse complement of packed k-mers, by two-bit reversal and complement."""
    out = jnp.zeros_like(x)
    for i in range(k):
        base = (x >> jnp.uint64(2 * i)) & jnp.uint64(3)
        out = out | ((jnp.uint64(3) - base) << jnp.uint64(2 * (k - 1 - i)))
    return out


def canonical_kmers(seq: str, k: int) -> jax.Array:
    """Canonical (strand-invariant) packed k-mers, windows with an ambiguous
    base dropped. Canonical means min(forward, reverse complement)."""
    kmax = 31 if jax.config.jax_enable_x64 else 15
    if not 1 <= k <= kmax:
        raise ValueError(
            f"k must be in 1..={kmax}: JAX truncates uint64 to uint32 unless "
            "jax_enable_x64 is set, which silently corrupts packings above 32 bits"
        )
    packed, valid = _pack(codes(seq), k)
    canon = jnp.minimum(packed, _revcomp(packed, k))
    return canon[valid]


def kmer_counts(seq: str, k: int) -> jax.Array:
    """Dense canonical k-mer count vector of length 4**k."""
    return jnp.bincount(canonical_kmers(seq, k).astype(jnp.int32), length=4 ** k)
```

The width guard is not defensive decoration. JAX truncates `uint64` to `uint32` unless `jax_enable_x64` is set, with a warning rather than an error, so a packing for `k = 21` silently loses its high bits and produces k-mer identities that collide. Under `jax.config.update("jax_enable_x64", True)` the same call returns `uint64` values above `2**32`; without it, the guard refuses `k` above 15. The Rust kernel has no such failure mode, which is one reason the pipeline side owns the large-`k` work.

The test that binds them records the Rust output as data and asserts the JAX implementation reproduces it:

```python
import jax.numpy as jnp
from gebook.encoding import canonical_kmers, kmer_counts, onehot

SEQ = "ACGTTGCANACGGGTCATTGACCCGTNNACGT"
# Produced by `cargo run --example dump` over the same sequence and k.
RUST = [27, 56, 86, 86, 106, 106, 225, 248, 262, 270, 533, 533, 577, 692, 692, 720, 912]


def test_matches_rust_kernel():
    got = sorted(int(x) for x in canonical_kmers(SEQ, 5))
    assert got == RUST


def test_counts_sum_to_valid_windows():
    assert int(kmer_counts(SEQ, 5).sum()) == len(RUST)


def test_strand_invariance():
    rc = SEQ[::-1].translate(str.maketrans("ACGTN", "TGCAN"))
    assert sorted(int(x) for x in canonical_kmers(SEQ, 5)) == \
           sorted(int(x) for x in canonical_kmers(rc, 5))


def test_ambiguous_base_is_zero_row():
    assert float(onehot("ACGN")[3].sum()) == 0.0
    assert float(onehot("ACGN")[:3].sum()) == 3.0
```

The Rust side carries the properties the recorded vector cannot establish: that reverse complement is an involution on packed words, and that canonicalization is strand-invariant for any sequence rather than the one in the test.

```rust
use seqkernels::kmer::{for_each_canonical, revcomp};

#[test]
fn revcomp_is_an_involution() {
    for k in 1..=15usize {
        for x in 0..1000u64 {
            let m = x & ((1u64 << (2 * k)) - 1);
            assert_eq!(revcomp(revcomp(m, k), k), m);
        }
    }
}

#[test]
fn canonical_is_strand_invariant() {
    let seq = b"ACGTTGCANACGGGTCA";
    let rc: Vec<u8> = seq.iter().rev().map(|&b| match b {
        b'A' => b'T', b'C' => b'G', b'G' => b'C', b'T' => b'A', x => x }).collect();
    let mut a = Vec::new();
    let mut b = Vec::new();
    for_each_canonical(seq, 5, |x| a.push(x));
    for_each_canonical(&rc, 5, |x| b.push(x));
    a.sort_unstable();
    b.sort_unstable();
    assert_eq!(a, b);
}
```

Every kernel that appears on both sides needs a test of this shape. The ones that do in this book: canonical k-mers, minimizers, reverse complement, two-bit packing, and the pileup encoding shared between the Rust candidate generator and the JAX training step in Ch. 39.

## Build

`seqkernels` builds as a Rust library and as a Python extension module from the same source. The dependency set follows Ch. 17, which also gives the PyO3 entry points and the GIL-release pattern.

```toml
[package]
name = "seqkernels"
version = "0.1.0"
edition = "2021"

[lib]
name = "seqkernels"
# rlib for the Rust consumers, cdylib for the Python extension module.
crate-type = ["rlib", "cdylib"]

[dependencies]
noodles = { version = "0.100", features = ["fasta", "fastq", "sam", "bam", "cram", "vcf", "bgzf"] }
rayon = "1"
petgraph = "0.6"
pyo3 = { version = "0.23", features = ["extension-module", "abi3-py311"] }
numpy = "0.23"
bstr = "1"

[profile.release]
lto = "thin"
codegen-units = 1
```

`abi3-py311` is what makes one built wheel work across Python versions from 3.11, which matters because the pixi environment in Ch. 18 pins a Python version and a reader's cluster may not.

```toml
[build-system]
requires = ["maturin>=1.7"]
build-backend = "maturin"

[project]
name = "gebook"
requires-python = ">=3.11"
dependencies = ["jax>=0.4.38", "numpy>=2.0", "optax", "equinox", "diffrax"]

[project.optional-dependencies]
bio = ["anndata", "scanpy", "pysam", "biopython"]
chem = ["rdkit", "ase"]
sim = ["cobra", "numpyro", "botorch"]
dev = ["pytest", "maturin"]

[tool.maturin]
module-name = "seqkernels"
manifest-path = "seqkernels/Cargo.toml"
features = ["pyo3/extension-module"]
```

The optional groups exist because the heavy domain dependencies are not needed by most of the library and several of them conflict on transitive pins. A reader working through Track A installs `bio`; Track C installs `chem`; neither needs the other.

## What belongs in which language

The division is not stylistic. A kernel belongs in Rust when it is a tight loop over bytes or integers with irregular control flow: suffix-array traversal, graph walks, CIGAR parsing, bit-level packing. These vectorize badly, allocate per-record, and are the operations that dominate wall-clock time in a pipeline over thousands of samples (Ch. 17).

A kernel belongs in JAX when it is dense arithmetic over arrays that must be differentiated, batched with `vmap`, or sharded across devices. Writing an HMM forward pass in Rust costs nothing in correctness and everything in composability, because the gradient is then unavailable to the model that consumes it (Ch. 25, Ch. 46).

Two cases sit on the boundary and are resolved by what consumes the output. Pileup encoding is a byte-level loop that produces a training tensor, so the loop is Rust and the tensor crosses into JAX once per batch (Ch. 39). Packed genotype matrices are built in Rust and read as NumPy views without a copy, because the association statistics over them are dense and the matrix is too large to materialize twice (Ch. 100).

The cost of crossing the boundary is per-call, not per-element, so the rule that follows is to cross once per batch and never inside a loop. A `vmap` over a function that calls into Rust serializes on the GIL even with `allow_threads`, because the crossing itself is not parallel.

## Pending

Part XII (Ch. 102 to Ch. 108) contributes no new module. Its lineage assignment and resistance-catalogue work composes `seqkernels::align`, `seqkernels::graph` and `gebook.popgen` as they stand, and its typing schemes are reference data rather than kernels (Appendix D).
