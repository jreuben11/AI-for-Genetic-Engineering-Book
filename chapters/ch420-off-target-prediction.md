# Chapter 420 - Off-Target Prediction

- [Candidate generation comes first](#candidate-generation-comes-first)
- [Site-level models](#site-level-models)
- [Aggregate and site-level risk: the Elevation formulation](#aggregate-and-site-level-risk-the-elevation-formulation)
- [Class imbalance and the metric that matters](#class-imbalance-and-the-metric-that-matters)
- [Genome-wide search as the limiting step for therapeutic review](#genome-wide-search-as-the-limiting-step-for-therapeutic-review)

Off-target prediction has two distinct outputs, and conflating them is the field's dominant error. *Site-level* prediction ranks candidate genomic sites for one guide: given (spacer, protospacer) with mismatches and possibly bulges, how likely is cleavage. *Guide-level* (aggregate) prediction ranks guides against each other by total off-target burden. They consume different features, are evaluated differently, and — as Ch. 423 shows — the second is supplied almost entirely by an alignment statistic.

## Candidate generation comes first

No model scores the whole genome. The pipeline is enumerate-then-score, and the enumeration bounds recall. Cas-OFFinder (Bae et al., 2014) performs an exhaustive PAM-constrained scan permitting a specified number of mismatches and DNA/RNA bulges; CRISPRitz and FlashFry use index-based acceleration; CHOPCHOP and CRISPOR wrap enumeration with scoring for interactive use. The practical parameters are mismatch budget (typically ≤4, sometimes ≤6 for therapeutic review), bulge budget (0-2), and PAM set (NGG plus the near-cognate NAG/NGA, which are cleaved at reduced efficiency and are a documented source of real off-targets).

Enumeration cost is the reason this step belongs in Rust (Ch. 17). A bit-parallel Hamming scan over both strands of a PAM-filtered 20-mer set is embarrassingly parallel and allocation-free:

```rust
// Pack a 20-mer into 40 bits, 2 bits per base; mismatch count by SIMD-friendly popcount.
#[inline]
fn pack(seq: &[u8]) -> u64 {
    let mut v = 0u64;
    for &b in seq {
        v = (v << 2) | match b { b'A' => 0, b'C' => 1, b'G' => 2, b'T' => 3, _ => return u64::MAX };
    }
    v
}

#[inline]
fn mismatches(a: u64, b: u64) -> u32 {
    // XOR, then OR the two bits of each 2-bit field so any difference counts once.
    let x = a ^ b;
    let folded = (x | (x >> 1)) & 0x5555_5555_5555_5555;
    folded.count_ones()
}

/// Scan one chromosome for NGG-adjacent 20-mers within `max_mm` of the spacer.
pub fn scan(chrom: &[u8], spacer: u64, max_mm: u32) -> Vec<(usize, u32)> {
    let mut hits = Vec::new();
    for i in 0..chrom.len().saturating_sub(23) {
        if chrom[i + 21] != b'G' || chrom[i + 22] != b'G' { continue; }   // NGG
        let p = pack(&chrom[i..i + 20]);
        if p == u64::MAX { continue; }                                    // non-ACGT window
        let mm = mismatches(p, spacer);
        if mm <= max_mm { hits.push((i, mm)); }
    }
    hits
}
```

On GRCh38 an mm ≤ 3 NGG scan yields on the order of a few hundred to a few thousand candidate sites per guide, with heavy right-tail variation across guides — the variation that *is* the aggregate signal.

## Site-level models

The input is a guide-target pair. Encodings differ chiefly in how they represent a mismatch and whether they admit bulges.

**Pairwise channel encoding.** The dominant scheme encodes each aligned position as the union or difference of the two one-hot base vectors, with a direction bit, producing a 7- or 8-channel × 24-position matrix that handles bulges by inserting a gap symbol. CRISPR-Net (Lin et al., *Advanced Science* 2020) uses this encoding with a recurrent-convolutional network — convolutional branches of several kernel widths feeding a BiLSTM — and was the first widely used model to score indel-containing (bulged) off-targets rather than mismatch-only ones. The recurrent layer is motivated by the directional R-loop propagation of Ch. 418: the effect of a mismatch at position *i* depends on whether the duplex has already failed upstream.

**Multi-view networks.** CRISPR-M and related architectures feed the same pair through parallel branches with different inductive biases — a per-position encoding, a mismatch-pattern encoding, and a sequence-identity encoding — and fuse them. The reported gain is concentrated on sgRNA-DNA pairs with bulges and on cross-cell-type transfer. Multi-view fusion is a sensible response to the fact that no single encoding is sufficient, but it multiplies the parameter count against a label set of a few thousand validated positives.

**Transformer and pretrained encoders.** BERT-style models tokenize the guide and target as overlapping *k*-mers and apply masked-language-model pretraining over genomic sequence before fine-tuning on paired cleavage labels. CRISPR-BERT and successors report gains on the standard files; those gains must be read against Ch. 423, because the published splits are grouped on a key finer than the guide.

**Physically informed models.** piCRISPR (Störtz, Mak and Minary, *AI in the Life Sciences* 2023) adds features that are neither sequence nor learned: nucleosome occupancy and chromatin state at the candidate site, and energetic descriptors of the guide-target duplex. The contribution is that these features are *context* features, available for any candidate site without a label, so they address the cell-type specificity of off-target activity directly rather than through a cell-type indicator variable.

A compact pairwise encoder, with the gap handling that bulge-aware scoring requires:

```python
import numpy as np

ALPHA = "ACGT-"
def encode_pair(guide: str, target: str) -> np.ndarray:
    """CRISPR-Net style 7-channel encoding of an aligned guide/target pair.

    Channels 0-3: union of guide and target one-hots (A,C,G,T).
    Channel 4:    mismatch indicator.
    Channel 5:    direction bit (1 if guide base lexicographically precedes target's).
    Channel 6:    gap/bulge indicator.
    Alignment may contain '-' on either side for DNA/RNA bulges.
    """
    assert len(guide) == len(target)
    L = len(guide)
    x = np.zeros((L, 7), dtype=np.float32)
    for i, (g, t) in enumerate(zip(guide, target)):
        for b in (g, t):
            if b != "-":
                x[i, ALPHA.index(b)] = 1.0
        if g != t:
            x[i, 4] = 1.0
            if "-" not in (g, t):
                x[i, 5] = 1.0 if ALPHA.index(g) < ALPHA.index(t) else 0.0
        if "-" in (g, t):
            x[i, 6] = 1.0
    return x
```

Note what this encoding deliberately omits: the *identity* of the guide. One-hot guide-identity channels let a model memorize guides it has seen and leave it with nothing transferable for guides it has not; in a controlled audit on CIRCLE-seq, removing them improved pooled ROC-AUC (0.762 → 0.790), average precision (0.034 → 0.045) and, decisively, per-guide burden fidelity (Spearman 0.018 → 0.867). Guide-identity features are what make leakage profitable.

## Aggregate and site-level risk: the Elevation formulation

Elevation (Listgarten et al., *Nature Biomedical Engineering* 2018) made the two-level structure explicit: a site-level model predicts the activity of each (guide, off-target) pair, and a separate aggregation model learns how to combine those per-site predictions into one guide-level risk number. Aggregation is not summation — the learned aggregator fits how per-site scores combine against guide-level ground truth, absorbing the fact that per-site scores are poorly calibrated and that the empirical relationship between many weak sites and one strong site is not additive.

The formulation is correct and remains the template. What has changed is the evidence about the first stage: on guide-disjoint splits, counting enumerated candidate sites attains Spearman ρ ≈ 0.96 with validated per-guide burden on the CIRCLE-seq cohort, and counting mm ≤ 3 sites ρ ≈ 0.94, while the audited trained pair-level oracle attains ρ ≈ 0.018 with a bootstrap interval spanning zero. Total burden is, to first order, a property of how many near-matches a spacer has in the genome: an alignment statistic. The learned model's one genuine advantage is *within*-guide ranking of sites — the regime a per-site triage tool operates in — where it edges MIT/Hsu-Zhang by a modest margin (within-guide AUC 0.826 vs. 0.800).

Design implication: use enumeration counts to choose among guides, and a learned per-site model to choose which of one guide's candidate sites to validate experimentally. Reversing those roles is the common mistake.

## Class imbalance and the metric that matters

Validated cleavage is rare. The CIRCLE-seq whole-dataset file contains 584,949 (guide, site) pairs with 7,371 validated events, a positive rate of 1.26%; GUIDE-seq panels are far smaller (tens of guides, tens of validated events). At that prevalence ROC-AUC is nearly uninformative — a model can reach 0.9 while its top-ranked predictions are mostly negatives. Average precision at the stated prevalence is the reportable quantity, and the leak-free average precision of trained pair-level models on CIRCLE-seq sits close to the mismatch-count baseline (0.034 vs. 0.026).

Handling imbalance by resampling changes the calibration of the output and therefore the meaning of any downstream threshold. If the pipeline needs calibrated probabilities — and any risk-aggregation or conformal step does (Ch. 423, Ch. 475) — train on the natural prevalence with a weighted loss and recalibrate on a held-out set rather than balancing the training set.

```python
import jax.numpy as jnp, optax

def focal_bce(logits, y, alpha=0.25, gamma=2.0):
    """Focal loss at natural prevalence; keeps the output a calibratable logit."""
    p = jax.nn.sigmoid(logits)
    ce = optax.sigmoid_binary_cross_entropy(logits, y)
    pt = jnp.where(y == 1, p, 1.0 - p)
    w = jnp.where(y == 1, alpha, 1.0 - alpha) * (1.0 - pt) ** gamma
    return (w * ce).mean()
```

## Genome-wide search as the limiting step for therapeutic review

For a clinical programme the question is not "rank these candidates" but "have we found all sites with activity above the limit of detection". That is a recall question about enumeration, and enumeration with a fixed mismatch budget provably misses sites that cleave: real validated off-targets with five or more mismatches, with bulges longer than the budget, and at non-canonical PAMs are all documented. The practice that follows is to use an unbiased experimental assay (Ch. 422) as the nomination step and the computational model only as a prioritizer for targeted deep sequencing of nominated sites, in the cell type of interest. Computational enumeration is an input to the safety case, not the safety case.
