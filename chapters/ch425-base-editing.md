# Chapter 425 - Base Editing

- [The two chemistries](#the-two-chemistries)
- [The editing window](#the-editing-window)
- [Bystander editing](#bystander-editing)
- [Models of efficiency and purity](#models-of-efficiency-and-purity)
- [Off-target effects, DNA and RNA](#off-target-effects-dna-and-rna)
- [Design summary](#design-summary)

Base editors install a point mutation without a double-strand break and without a donor template. A catalytically impaired Cas9 (nickase, D10A) is fused to a single-strand deaminase; the R-loop (Ch. 418) exposes the non-target strand as single-stranded DNA, the deaminase acts on it within a window, and the resulting mismatch is resolved by replication or repair toward the edited base. The absence of a DSB removes the indel spectrum, the large-deletion tail, and the HDR dependence — and introduces three new prediction problems: which position in the window gets edited, whether neighbouring bases of the same identity are edited too, and what happens off the DNA entirely.

## The two chemistries

**Cytosine base editors (CBE)** fuse a cytidine deaminase — rAPOBEC1 in BE3, or engineered variants (evoAPOBEC1, YE1, FERNY) in later constructs — to nCas9, plus one or two copies of uracil glycosylase inhibitor (UGI). The deaminase converts C to U; UGI blocks uracil N-glycosylase from excising it; nicking the unedited strand biases mismatch repair toward using the edited strand as template, giving C·G → T·A. Without UGI, base excision repair produces an abasic site and the outcome becomes a mix of substitution and indel.

**Adenine base editors (ABE)** fuse an evolved tRNA adenosine deaminase (TadA; TadA\*7.10 in ABE7.10, TadA-8e in ABE8e) to nCas9. TadA has no natural DNA substrate, so the DNA-active variants were obtained by directed evolution — a point worth noting because it means ABE's specificity profile is an artifact of that selection rather than of natural substrate preference. A converts to inosine, read as G, giving A·T → G·C. ABE8e is substantially faster than ABE7.10, which raises both efficiency and bystander editing.

Together CBE and ABE cover the four transition mutations. Transversions require glycosylase base editors (CGBE, which deliberately *includes* UNG to drive C→G) or prime editing (Ch. 426).

## The editing window

The deaminase reaches a contiguous stretch of the protospacer, conventionally numbered with position 1 at the PAM-distal end. For BE3-class CBEs the window is roughly positions 4-8; for ABE7.10 roughly 4-7; for ABE8e it is wider and shifted, and for high-precision variants (YE1, ABE8e-V106W) narrower. The window is a property of the linker length, the deaminase, and the Cas variant, and it moves when any of those change.

Window position is the primary design constraint: the target base must fall in it, which means the PAM must sit at a specific distance from the target base. For a given point mutation, often no NGG PAM places the target in the window — which is why PAM-relaxed variants (SpCas9-NG, SpRY, with NG and near-PAMless recognition) matter more for base editing than for cutting, despite their worse specificity.

## Bystander editing

If more than one base of the editable identity falls in the window, several are edited, producing a mixture of alleles. This is the dominant purity problem. The outcome is not a single edited allele but a distribution over 2^k combinations for k editable bases in the window, and the relative rates depend on position within the window and on sequence context — for rAPOBEC1, a strong preference for TC over GC and a general 5′-T preference; for TadA-8e, a preference for YA.

The practical consequences: silent bystanders are acceptable, missense bystanders may not be, and for a therapeutic edit the bystander profile must be measured, not predicted. Bystander-minimizing design has three levers — pick a PAM that places only the target base in the window, use a narrowed-window variant at the cost of efficiency, or accept the bystander if it is synonymous.

```python
WINDOWS = {                   # (start, end) inclusive, 1-indexed from PAM-distal end
    "BE3":      (4, 8),
    "BE4max":   (4, 8),
    "YE1":      (5, 7),
    "ABE7.10":  (4, 7),
    "ABE8e":    (4, 9),
}
TARGET_BASE = {"BE3": "C", "BE4max": "C", "YE1": "C",
               "ABE7.10": "A", "ABE8e": "A"}
PRODUCT     = {"C": "T", "A": "G"}

def bystanders(protospacer: str, editor: str, target_pos: int):
    """List editable positions in the window besides the intended one.

    protospacer: 20-nt, index 0 = PAM-distal position 1.
    target_pos: 1-indexed intended edit position.
    """
    lo, hi = WINDOWS[editor]
    b = TARGET_BASE[editor]
    assert lo <= target_pos <= hi, "target base is outside the editing window"
    assert protospacer[target_pos - 1] == b, "target base identity mismatch"
    return [p for p in range(lo, hi + 1)
            if p != target_pos and protospacer[p - 1] == b]

def allele_space(protospacer: str, editor: str, target_pos: int):
    """Enumerate the allele mixture produced by independent window editing."""
    from itertools import product as iproduct
    lo, hi = WINDOWS[editor]
    b = TARGET_BASE[editor]
    sites = [p for p in range(lo, hi + 1) if protospacer[p - 1] == b]
    out = []
    for mask in iproduct([0, 1], repeat=len(sites)):
        a = list(protospacer)
        for p, m in zip(sites, mask):
            if m:
                a[p - 1] = PRODUCT[b]
        out.append(("".join(a), dict(zip(sites, mask))))
    return out

def is_silent(cds: str, pos: int, new_base: str, frame_offset: int = 0) -> bool:
    """Whether a substitution at `pos` in a coding sequence is synonymous."""
    from Bio.Data.CodonTable import unambiguous_dna_by_id
    CODON = dict(unambiguous_dna_by_id[1].forward_table)  # NCBI table 1
    for stop in unambiguous_dna_by_id[1].stop_codons:
        CODON[stop] = "*"
    mut = cds[:pos] + new_base + cds[pos + 1:]
    c = (pos - frame_offset) // 3
    a, b = cds[frame_offset:][c * 3:c * 3 + 3], mut[frame_offset:][c * 3:c * 3 + 3]
    return CODON[a] == CODON[b]
```

## Models of efficiency and purity

The modelling task has the same shape as Ch. 424's: predict a distribution over alleles given local sequence and editor identity. Training data come from integrated synthetic target libraries, measured per editor — the DeepBaseEditor family (Kim et al.) spans several CBE and ABE constructs across tens of thousands of targets; BE-Hive (Arbab et al., *Cell* 2020) covers eleven editors and models both efficiency and the bystander outcome distribution jointly, and is the reference for bystander-aware design.

Architecture follows the same pattern as activity models: a convolutional or recurrent encoder over the one-hot protospacer plus PAM context, a head for overall editing efficiency, and a head producing per-position editing probabilities from which the allele distribution is assembled. The independence assumption in `allele_space` above — each editable position edited independently with its own probability — is a decent first approximation and measurably wrong at the tail, because a single deaminase encounter can process adjacent bases processively.

```python
import jax, jax.numpy as jnp, flax.linen as nn

class BaseEditorModel(nn.Module):
    """Per-position editing probability + overall efficiency, per editor."""
    n_editors: int
    win: int = 10                                   # positions modelled

    @nn.compact
    def __call__(self, seq, editor_id):             # seq: (B, 30, 4)
        h = seq
        for w, k in ((64, 3), (64, 5), (96, 7)):
            h = nn.relu(nn.Conv(w, (k,), padding="SAME")(h))
        emb = nn.Embed(self.n_editors, 16)(editor_id)
        pooled = jnp.concatenate([h.mean(axis=1), emb], axis=-1)
        trunk = nn.relu(nn.Dense(128)(pooled))
        eff = jax.nn.sigmoid(nn.Dense(1)(trunk)).squeeze(-1)        # fraction edited
        per_pos = jax.nn.sigmoid(nn.Dense(self.win)(trunk))         # P(edit | edited allele)
        return eff, per_pos

def allele_probs(per_pos, editable_mask):
    """Product-of-independent-Bernoulli allele distribution over the window."""
    import itertools
    idx = jnp.nonzero(editable_mask, size=editable_mask.shape[0])[0]
    probs, keys = [], []
    for mask in itertools.product([0, 1], repeat=int(editable_mask.sum())):
        p = 1.0
        for i, m in zip(idx[: len(mask)], mask):
            p *= per_pos[i] if m else (1.0 - per_pos[i])
        probs.append(p); keys.append(mask)
    return keys, jnp.array(probs)
```

Reported held-out correlations for efficiency sit in the same band as on-target activity models, and bystander-ratio prediction is better than efficiency prediction — because the ratio is a local-sequence property while efficiency folds in delivery and expression.

## Off-target effects, DNA and RNA

Base editors have two off-target channels, and the second was discovered late.

**Guide-dependent DNA off-targets** are the ordinary kind: deamination at mismatched protospacers. They are *more* permissive than cleavage off-targets in one respect — a base editor only needs the R-loop, not the cleavage conformational checkpoint, so sites that Cas9 binds but does not cut can still be edited. Off-target predictors trained on cleavage labels (Ch. 420) therefore under-predict base-editor off-targets systematically. The appropriate nomination assays differ too: cleavage-based assays like GUIDE-seq do not apply, and methods such as Digenome-seq adapted to the deaminase chemistry (EndoV-seq for ABE, modified Digenome for CBE) or orthogonal R-loop assays are used instead.

**Guide-independent effects** arise because the deaminase is active on any accessible single-stranded nucleic acid. CBEs produce genome-wide, guide-independent C→T mutations at low frequency, detectable only by whole-genome sequencing of clonal lineages or by orthogonal R-loop assays. Both CBEs and ABEs edit RNA — the transcriptome-wide A→I or C→U background is substantial for early constructs and was reduced by deaminase engineering (SECURE variants, ABE8e-V106W, TadA variants with reduced RNA affinity). RNA off-target activity is dose- and expression-dependent and is therefore a property of the delivery regime as much as the construct: transient RNP delivery produces far less than stable expression.

These two channels are invisible to sequence-based off-target models, because they have no guide dependence to model. They are measured, not predicted, and their measurement requires assays the guide-level design pipeline does not touch.

## Design summary

For a given point mutation: identify whether it is a transition reachable by CBE or ABE; enumerate PAMs (including relaxed variants) that place the target base inside the relevant window; for each, enumerate bystanders and classify them as silent, missense or nonsense in the local reading frame; score efficiency with an editor-specific model; and rank by predicted on-target purity rather than by efficiency alone. If no PAM gives an acceptable bystander profile, the mutation is a prime-editing target.
