# Chapter 10 - Encoding Biological Sequence

- [One-hot](#one-hot)
- [k-mer tokenization](#k-mer-tokenization)
- [Subword tokenization](#subword-tokenization)
- [Single-nucleotide and byte-level](#single-nucleotide-and-byte-level)
- [Codon-aware encoding](#codon-aware-encoding)
- [Reverse-complement equivariance](#reverse-complement-equivariance)
- [Auxiliary encodings](#auxiliary-encodings)
- [Choosing](#choosing)

A sequence model's tokenizer fixes three things before any training happens: the resolution at which the model can distinguish sequences, the length in tokens of a given genomic span, and the symmetry group the architecture can respect. Every downstream capability is bounded by these. DNA is not natural language — it has no words, no whitespace, no Zipfian token distribution, and it has a non-trivial symmetry (reverse complementarity) that text does not — so inherited NLP tokenization is a design choice to be justified, not a default.

## One-hot

The baseline. A sequence of length $L$ over $\{A,C,G,T\}$ becomes an $L \times 4$ binary matrix; ambiguous bases (`N`, and the full IUPAC set) become all-zero or uniform columns. Resolution is exact, the representation is differentiable in the input (which matters for in-silico saturation mutagenesis and for gradient-based sequence design), and a 1D convolution over it is exactly a PWM scan (Ch. 3) with a learned matrix. One-hot plus convolution was the architecture of the first generation of regulatory models (DeepSEA, Basset, DeepBind) and remains the right choice when the receptive field is short and the task is positional.

The cost is that sequence length equals token count, so a 100 kb locus is 100,000 positions, and attention over that is quadratic.

```python
import numpy as np
import jax, jax.numpy as jnp
from flax import linen as nn

CODE = np.zeros((256, 4), dtype=np.float32)
for i, b in enumerate("ACGT"):
    CODE[ord(b), i] = CODE[ord(b.lower()), i] = 1.0

def onehot(seq: str) -> np.ndarray:
    """(L, 4) float32; unknown bases are all-zero rows."""
    return CODE[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
```

## k-mer tokenization

Map each window of $k$ consecutive bases to one of $4^k$ tokens. Two variants, with very different properties.

**Non-overlapping** ($k$-mers at stride $k$) compresses length by $k$ and is a genuine tokenization. Its defect is frame sensitivity: shifting the sequence by one base produces an entirely different token sequence, so the model must learn each motif in $k$ distinct framings, and insertions or deletions shift every downstream token.

**Overlapping** ($k$-mers at stride 1) keeps positional resolution but makes adjacent tokens share $k-1$ bases. Under a masked-language-model objective this is a leak: a masked token is almost fully determined by its neighbours, so the pretraining task is trivially solvable without learning biology. DNABERT (Ji et al., *Bioinformatics* 2021) used overlapping 6-mers and DNABERT-2 (Zhou et al., 2023) replaced them with BPE explicitly on these grounds, reporting that the change improved efficiency and downstream performance simultaneously. Overlapping k-mers also inflate sequence length rather than reducing it, which defeats the point of tokenizing at all.

k-mer *features* — normalized frequency vectors over all $4^k$ k-mers, discarding order — are a different thing from k-mer tokenization, and they are the control every genomic foundation model must be measured against. Civale et al. (2026, arXiv:2610.15711) evaluated frozen representations from five DNA foundation models against normalized k-mer frequencies across 57 genomic classification datasets: simple k-mer features remained competitive with most of the models, with NTv3 the consistent exception, improving 46 of 57 datasets over 6-mer features with a mean ΔMCC of +0.072. The same work used exact 6-mer-preserving shuffles to show task-relevant order sensitivity, again most pronounced for NTv3. The methodological conclusion is that compositional features are an essential baseline, not an optional one (Ch. 14).

```python
from itertools import product

def kmer_vocab(k: int) -> dict[str, int]:
    return {"".join(t): i for i, t in enumerate(product("ACGT", repeat=k))}

def kmer_counts(seq: str, k: int, vocab: dict[str, int] | None = None) -> np.ndarray:
    """Order-free compositional feature vector. The baseline to beat."""
    vocab = vocab or kmer_vocab(k)
    v = np.zeros(len(vocab), dtype=np.float32)
    for i in range(len(seq) - k + 1):
        j = vocab.get(seq[i:i + k])
        if j is not None:
            v[j] += 1.0
    total = v.sum()
    return v / total if total else v

def canonical_kmer_counts(seq: str, k: int) -> np.ndarray:
    """Strand-symmetric: a k-mer and its reverse complement share a bin.
    Required whenever strand is arbitrary, as in metagenomic contigs."""
    comp = str.maketrans("ACGT", "TGCA")
    vocab, bins = kmer_vocab(k), {}
    for km, _ in vocab.items():
        rc = km.translate(comp)[::-1]
        bins[km] = min(km, rc)
    canon = {c: i for i, c in enumerate(sorted(set(bins.values())))}
    v = np.zeros(len(canon), dtype=np.float32)
    for i in range(len(seq) - k + 1):
        km = seq[i:i + k]
        if km in bins:
            v[canon[bins[km]]] += 1.0
    total = v.sum()
    return v / total if total else v
```

Canonical k-mers (binning a k-mer with its reverse complement) are the standard in metagenomic binning and sketching (Ch. 28, Ch. 85), where contig orientation is arbitrary.

## Subword tokenization

Byte-pair encoding learns a vocabulary by iteratively merging the most frequent adjacent pair. On DNA it produces variable-length tokens whose frequency reflects genomic composition — which means the learned vocabulary is dominated by repeat-derived strings, since repeats are by construction the most frequent substrings (Ch. 2). DNABERT-2 and several later models use BPE or SentencePiece, typically achieving 4-5× compression over single nucleotides.

BPE has one consequence that is decisive for variant effect prediction and is frequently overlooked: **tokenization is not stable under point mutation**. Changing one base can alter the merge sequence, so the reference and alternate sequences are tokenized into different numbers of tokens with different boundaries, and the model compares two representations that are not aligned. For a task whose entire content is the difference between two sequences differing at one position, this is a structural problem, not a nuisance.

```python
def tokenization_shift(tokenizer, seq: str, pos: int, alt: str) -> dict:
    """How far a single substitution perturbs a BPE tokenization."""
    mut = seq[:pos] + alt + seq[pos + 1:]
    a = tokenizer.encode(seq).tokens
    b = tokenizer.encode(mut).tokens
    shared = 0
    for x, y in zip(a, b):
        if x != y:
            break
        shared += 1
    return {"n_tokens": (len(a), len(b)),
            "identical_prefix": shared,
            "tokens_changed": max(len(a), len(b)) - shared}
```

The alternatives developed in response, as of late 2026, fall into three groups. **Learnable tokenization** makes segmentation part of the model: DNACHUNKER (KAIST/INOCRAS, arXiv:2601.03019) and LDARNet (arXiv:2606.04552) both argue that fixed schemes impose arbitrary boundaries and learn them instead; EvoLen (arXiv:2604.08698) conditions token length on evolutionary signal. **Biologically informed vocabularies** align tokens to known units: DNAMotifTokenizer (arXiv:2512.17126) and Motif-Vocab (arXiv:2609.28386) build vocabularies around transcription-factor motif identity rather than frequency. **Strand-symmetric tokenization** addresses the equivariance problem at the tokenizer rather than in the architecture: MirrorDNA (bioRxiv 10.64898/2026.11.04.764207) learns tokenizations under which a sequence and its reverse complement receive consistent treatment. None has displaced BPE or single-nucleotide tokenization as the field default, and the honest reading of the comparative literature is that tokenizer gains are task-dependent and smaller than architecture and data-scale effects.

## Single-nucleotide and byte-level

Treat each base as a token. Resolution is maximal, tokenization is stable under mutation, and indels shift positions without changing token identity. The cost is sequence length, which must be absorbed by the architecture: HyenaDNA used implicit long convolutions to reach a million-token context at single-nucleotide resolution; Caduceus (Schiff et al., 2024, arXiv:2403.03234) built a bi-directional, reverse-complement-equivariant Mamba variant; Evo and Evo 2 use StripedHyena hybrids, with Evo 2 trained on OpenGenome2 at roughly 9.3 trillion nucleotides and context in the hundreds of kilobases to one megabase. State-space and long-convolution architectures are attractive here precisely because they are subquadratic in length (Ch. 16).

Single-nucleotide tokenization is now the default for generative genomic models, because generation requires base-level control and because the variant-effect task requires base-level comparison. The counter-argument — that coarse tokens compress long contexts into feasible token budgets — is addressed by hybrid designs such as GENERator-v2 (bioRxiv 10.64898/2026.01.27.702015), which attempts to reconcile coarse tokenization with single-nucleotide resolution, and by HGDNA's overlapping-k-mer scheme for autoregressive models (arXiv:2611.29400).

## Codon-aware encoding

For coding sequence, the natural unit is the codon: a 64-token (or 61 plus stops) vocabulary at stride 3, aligned to the reading frame. This makes synonymous and non-synonymous substitutions structurally distinguishable, exposes codon-usage statistics directly, and reduces length by 3×. It is the right encoding for codon optimization, for expression prediction, and for any task where the reading frame is known.

Its hard requirement is that the frame must be known and correct. On genomic DNA, where introns interrupt the frame and UTRs have none, codon tokenization is not applicable; it is for CDS. Hybrid schemes that tokenize by codon inside annotated CDS and by nucleotide elsewhere introduce an annotation dependency into the model input, which is a provenance liability (the annotation version becomes part of the data).

```python
CODONS = {"".join(t): i for i, t in enumerate(product("TCAG", repeat=3))}

def codon_tokens(cds: str, frame: int = 0) -> list[int]:
    s = cds.upper().replace("U", "T")[frame:]
    return [CODONS[s[i:i + 3]] for i in range(0, len(s) - len(s) % 3, 3)
            if s[i:i + 3] in CODONS]

def relative_synonymous_codon_usage(cds: str, table: dict[str, str]) -> dict[str, float]:
    """RSCU: observed codon count over the count expected if synonymous codons
    were used equally. 1.0 means no bias. The standard codon-optimization target."""
    from collections import Counter, defaultdict
    counts = Counter(cds[i:i + 3] for i in range(0, len(cds) - len(cds) % 3, 3))
    by_aa = defaultdict(list)
    for codon, aa in table.items():
        by_aa[aa].append(codon)
    rscu = {}
    for aa, syn in by_aa.items():
        total = sum(counts[c] for c in syn)
        if total == 0:
            continue
        for c in syn:
            rscu[c] = counts[c] * len(syn) / total
    return rscu
```

For protein, the analogous question is nearly settled: a 20-token (plus special) per-residue vocabulary is used by every major protein language model, because the residue is the unit of mutation and of structure. Subword tokenization of protein sequence has been tried and offers little, since protein has no analogue of DNA's repeat-dominated composition.

## Reverse-complement equivariance

A double-stranded DNA molecule is physically identical to its reverse complement; the choice of which strand is stored in a FASTA file is arbitrary. For a strand-agnostic task — classifying an enhancer, calling accessibility, binning a contig — the correct behaviour is **invariance**: $f(x) = f(\mathrm{rc}(x))$. For a per-position task — predicting a per-base track — the correct behaviour is **equivariance**: $f(\mathrm{rc}(x)) = \mathrm{reverse}(f(x))$. For strand-specific tasks — predicting transcription from an annotated gene, where the strand is part of the question — neither holds, and imposing symmetry is wrong.

Three implementations, in increasing strength:

**Augmentation.** Train on both strands. Cheap, requires no architectural change, and gives only approximate symmetry — the trained model's outputs on a sequence and its reverse complement still differ, often enough to matter for variant scoring.

**Test-time averaging.** Evaluate both strands and average (or take the max). Guarantees exact invariance for the aggregate, doubles inference cost, and does nothing for what the representation learned.

**Architectural equivariance.** Tie weights so the symmetry is exact by construction. For a convolution over one-hot input, the reverse-complement of a filter is the filter reversed along both the position and the channel axis (the same `[::-1, ::-1]` operation as the PWM case in Ch. 3). Shrikumar et al. introduced reverse-complement parameter sharing for convolutional genomics models; Caduceus generalizes it to a state-space backbone.

```python
class RCConv1D(nn.Module):
    """Reverse-complement-equivariant 1D convolution. Each learned filter is
    applied together with its reverse complement, so channel pairs (2i, 2i+1)
    are exchanged under rc() of the input."""
    features: int
    kernel_size: int

    @nn.compact
    def __call__(self, x):                       # x: (B, L, 4)
        w = self.param("kernel", nn.initializers.lecun_normal(),
                       (self.kernel_size, x.shape[-1], self.features))
        b = self.param("bias", nn.initializers.zeros, (self.features,))
        w_rc = w[::-1, ::-1, :]                  # reverse position and complement
        w_full = jnp.concatenate([w, w_rc], axis=-1)
        b_full = jnp.concatenate([b, b], axis=-1)
        return jax.lax.conv_general_dilated(
            x, w_full, window_strides=(1,), padding="SAME",
            dimension_numbers=("NWC", "WIO", "NWC")) + b_full

def rc(x):
    """Reverse-complement a one-hot batch (B, L, 4) with ACGT channel order."""
    return x[:, ::-1, ::-1]

def check_equivariance(model, params, x, atol=1e-4):
    """f(rc(x)) must equal reverse(swap_channel_pairs(f(x)))."""
    y = model.apply(params, x)
    y_rc = model.apply(params, rc(x))
    n = y.shape[-1] // 2
    swapped = jnp.concatenate([y[..., n:], y[..., :n]], axis=-1)
    return jnp.allclose(y_rc, swapped[:, ::-1, :], atol=atol)
```

Note what tokenization does to this. Under single-nucleotide tokenization the reverse complement is a well-defined operation on the token sequence. Under BPE it is not: the tokenization of $\mathrm{rc}(x)$ has no systematic relation to the tokenization of $x$, so architectural equivariance is unavailable and only augmentation or test-time averaging remain. This is the main technical argument for single-nucleotide tokenization and the motivation for strand-equivariant tokenizers.

## Auxiliary encodings

Sequence is rarely the only input.

- **Positional information.** Absolute genomic coordinates are usually harmful as a feature (they let a model memorize loci and inflate held-out-locus scores), while relative position within the input window is necessary. Rotary and ALiBi-style relative schemes are standard; coordinate-aware schemes that encode alignment position rather than offset have been proposed for long-range modelling (bioRxiv 10.64898/2026.10.10.757278).
- **Conservation tracks** (phyloP, phastCons) as extra input channels, which inject evolutionary constraint that the model would otherwise have to learn. This is an effective feature and a leakage hazard: conservation is computed from alignments that may include the held-out species or locus.
- **Quality scores**, which should be inputs for read-level models (basecalling, variant calling) and are usually discarded.
- **Ambiguity codes and soft-masking.** Lowercase in a reference FASTA marks RepeatMasker-identified repeats. Whether to hard-mask (replace with `N`), soft-mask or ignore is a real modelling decision — masking repeats removes a large fraction of the regulatory sequence that transposable elements contribute (Ch. 2), while not masking lets repeat memorization dominate.

## Choosing

The decision reduces to three questions.

1. **What resolution does the task need?** Variant effects, base editing and generation need single-nucleotide. Contig classification and taxonomic assignment are fine with compositional features.
2. **What span must the model see?** Promoter-proximal tasks need hundreds of bases; enhancer-promoter and TAD-level tasks need hundreds of kilobases, which forces either coarse tokens or a subquadratic architecture (Ch. 16).
3. **Is the task strand-agnostic?** If so, build the symmetry in rather than hoping augmentation approximates it, and verify it with an explicit equivariance test on the trained model rather than assuming it.

The failure to ask the third question is the most common, and the easiest to detect: score a held-out set and its reverse complement and compare. A model that disagrees with itself on the same molecule is reporting its own tokenization, not biology.
