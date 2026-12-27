# Chapter 424 - Repair Outcome Prediction

- [The experimental design that makes it learnable](#the-experimental-design-that-makes-it-learnable)
- [The two mechanistic components](#the-two-mechanistic-components)
- [inDelphi: a two-stage model over an enumerated support](#indelphi-a-two-stage-model-over-an-enumerated-support)
- [FORECasT and the mutational-signature view](#forecast-and-the-mutational-signature-view)
- [Designing for a specific product](#designing-for-a-specific-product)
- [Where it fails](#where-it-fails)

A nuclease makes a break; the cell writes the edit. Repair-outcome prediction asks for the full distribution over alleles at a cut site — which deletions, which insertions, at what frequency — rather than a scalar efficiency. The task is better posed than activity prediction (Ch. 419) because the experimental design can condition on the cut having occurred, and it is more tractable because much of the outcome is deterministic given local sequence.

## The experimental design that makes it learnable

Both canonical models were trained on libraries of synthetic target sites integrated at a single locus. Each library member carries a target sequence and a constant priming region; cells express Cas9 and a guide matching the constant region of every target, so every member is cut, and the amplicon reads out the repaired allele. inDelphi (Shen et al., *Nature* 2018) used ~2,000 such sites across several cell lines; FORECasT (Allen et al., *Nature Biotechnology* 2019) used ~41,000 targets in a mismatch-repair-deficient and -proficient background. The design removes accessibility, guide quality and dose as variables, leaving local sequence as nearly the only input. That is why outcome models generalize better than activity models, and also why they say nothing about whether a given guide cuts at all.

Labels are allele frequency distributions, typically restricted to indels within a window around the cut (±30 bp is common) and renormalized over detected alleles. Everything outside the amplicon — large deletions, translocations, chromosome-arm loss — is excluded by construction (Ch. 488). Published "precision" figures are conditional on that window.

## The two mechanistic components

**MMEJ deletions are enumerable.** Microhomology-mediated end joining anneals a microhomology pair flanking the break and deletes the intervening sequence plus one copy of the repeat. Given the local sequence and cut position, the set of MMEJ-compatible deletions is finite and computable: enumerate all pairs of identical substrings straddling the cut, and each pair names exactly one deletion product. The relative frequency is then a function of microhomology length, GC content and deletion length — longer and GC-richer microhomologies are favoured, longer deletions are disfavoured. This is the Bae et al. (2014) microhomology score, and it supplies the deletion half of inDelphi directly.

**Insertions are dominated by one templated event.** At many sites the most frequent single allele is a 1-bp insertion duplicating the nucleotide at position −4 relative to the PAM. The mechanism (Ch. 418) is staggered RuvC cleavage leaving a 1-nt 5′ overhang that is filled in before ligation. So a 1-bp insertion predictor is largely a function of the −4 base identity, with a secondary dependence on the −3 base. Insertions longer than 1 bp are rare and poorly predicted.

```python
import numpy as np
from itertools import product

def enumerate_mmej(seq: str, cut: int, min_mh: int = 1, max_del: int = 60):
    """All MMEJ-compatible deletion products at a blunt cut.

    Returns list of dicts: deletion length, microhomology length/sequence,
    and the resulting allele. `cut` indexes the position 5' of which the
    break falls (seq[:cut] | seq[cut:]).
    """
    out = []
    left, right = seq[:cut], seq[cut:]
    for i in range(len(left)):
        for j in range(len(right)):
            # longest common prefix of left[i:] and right[j:]
            L = 0
            while (i + L < len(left) and j + L < len(right)
                   and left[i + L] == right[j + L]):
                L += 1
            if L < min_mh:
                continue
            del_len = (cut - i) + j            # bases removed between MH copies
            if del_len == 0 or del_len > max_del:
                continue
            mh = left[i:i + L]
            out.append({
                "del_len": del_len,
                "mh_len": L,
                "mh": mh,
                "gc": sum(c in "GC" for c in mh) / L,
                "allele": left[:i + L] + right[j + L:],
            })
    # collapse duplicate products, keeping the longest microhomology
    best = {}
    for d in out:
        k = d["allele"]
        if k not in best or d["mh_len"] > best[k]["mh_len"]:
            best[k] = d
    return list(best.values())

def mh_strength(d: dict) -> float:
    """Bae-style microhomology strength: length and GC favoured, long deletions penalised."""
    L, gc = d["mh_len"], d["gc"]
    return ((1 - gc) * L + gc * 2 * L) * np.exp(-d["del_len"] / 20.0)
```

## inDelphi: a two-stage model over an enumerated support

inDelphi's structure is the one worth internalizing because it respects the mechanism. Stage one scores each enumerated MMEJ deletion with a small neural network over microhomology features (length, GC, deletion length), producing unnormalized deletion weights; a parallel term covers MMEJ-independent ("microhomology-less") deletions of each length. Stage two predicts the *total* insertion-to-deletion ratio from the local sequence, and a 1-bp insertion model distributes the insertion mass over the four bases given the −4 and −3 context. The final distribution is the softmax over the enumerated deletion support, scaled by the deletion fraction, concatenated with the insertion mass.

Two properties follow from this design. The support is sequence-determined and finite, so the model never predicts an allele that no mechanism produces — a hard constraint that a free-form sequence generator would have to learn. And the output is a calibrated distribution, which makes "precision" a well-defined derived quantity: the frequency of the single most common allele, which inDelphi showed varies from under 20% to over 90% across sites and is itself predictable. That is the practically useful output: it tells a designer which of several candidate cut sites will produce a usable dominant product.

```python
import jax, jax.numpy as jnp, flax.linen as nn

class DeletionScorer(nn.Module):
    """Scores one enumerated MMEJ deletion from microhomology features."""
    @nn.compact
    def __call__(self, f):                       # f: (N, 3) = [mh_len, gc, del_len]
        h = nn.relu(nn.Dense(16)(f))
        h = nn.relu(nn.Dense(16)(h))
        return nn.Dense(1)(h).squeeze(-1)        # (N,) unnormalised log-weight

class OutcomeModel(nn.Module):
    """inDelphi-style: enumerated deletion support + predicted indel ratio."""
    @nn.compact
    def __call__(self, del_feats, ctx_onehot):
        # Deletion distribution over the enumerated support.
        logits = DeletionScorer()(del_feats)
        p_del = jax.nn.softmax(logits)

        # Microhomology-less deletions: one logit per deletion length 1..max.
        mhless = nn.Dense(del_feats.shape[0])(ctx_onehot.reshape(-1))
        p_del = jax.nn.softmax(logits + mhless)

        # Insertion fraction and 1-bp base distribution from local context.
        h = nn.relu(nn.Dense(32)(ctx_onehot.reshape(-1)))
        frac_ins = jax.nn.sigmoid(nn.Dense(1)(h)).squeeze()
        p_ins1 = jax.nn.softmax(nn.Dense(4)(h))            # inserted base A/C/G/T
        return (1.0 - frac_ins) * p_del, frac_ins * p_ins1

def outcome_loss(p_del, p_ins, y_del, y_ins):
    """KL to the measured allele frequency distribution."""
    p = jnp.concatenate([p_del, p_ins]) + 1e-9
    y = jnp.concatenate([y_del, y_ins])
    return jnp.sum(y * (jnp.log(y + 1e-9) - jnp.log(p)))
```

## FORECasT and the mutational-signature view

FORECasT takes the complementary approach: rather than enumerating mechanistic products, it defines a fixed vocabulary of indel *classes* — parameterized by indel length, the position of the deleted segment relative to the cut, and the length of microhomology used — and fits a multinomial logistic model over that vocabulary with features describing each class at the given target. The vocabulary is sequence-independent, so one model covers all targets, and the per-class features re-import the local sequence. Reported accuracy is comparable to inDelphi's; the models agree on which sites are precise and disagree more on the tail.

FORECasT's MMR-deficient arm isolated a real covariate: mismatch repair shapes the outcome spectrum, most visibly for small indels, and an MMR-deficient background produces a measurably different distribution from the same cut. This matters directly for prime editing (Ch. 426), where MMR is the dominant determinant of whether the installed edit survives, and it means outcome models carry an implicit MMR-status assumption from their training cell line.

## Designing for a specific product

Three uses follow, in increasing order of difficulty.

**Choosing a frameshifting cut.** For gene knockout, pick the cut site whose predicted outcome distribution puts most mass on out-of-frame alleles. This is a straightforward expectation over the predicted distribution and is the most reliable application, because it tolerates error in the individual allele frequencies.

**Choosing a precise cut.** For applications needing one dominant allele — a defined deletion, a reproducible knockout line — rank candidate sites by predicted precision. inDelphi validated this prospectively, and it is the application where outcome prediction has clearest value over nothing.

**Template-free correction.** A pathogenic insertion or a frameshift can sometimes be corrected by choosing a cut whose dominant MMEJ product restores the reading frame — repair as the editor, with no donor. inDelphi reported such designs for a set of microduplication-driven pathogenic alleles. The approach is attractive because it avoids HDR entirely, and limited because it only works where the local microhomology structure happens to favour the needed product.

```python
def frameshift_fraction(alleles, freqs, ref_len):
    """Expected fraction of out-of-frame alleles under a predicted distribution."""
    return float(sum(f for a, f in zip(alleles, freqs) if (len(a) - ref_len) % 3 != 0))

def precision(freqs):
    """Frequency of the single most common predicted allele."""
    return float(max(freqs))
```

## Where it fails

Outcome models are among the better-behaved predictors in this Part, and their limits are specific. They are trained at one integrated locus, so chromatin effects on repair pathway choice are absent. They carry the MMR status and the POLQ expression of their training cell line, and primary cells differ. The deletion support excludes anything beyond the amplicon window, so the models are silent on exactly the outcomes that matter most for safety. Insertions longer than 1 bp and templated insertions from nearby sequence are predicted poorly. And transfer from Cas9 blunt cuts to Cas12a staggered cuts is not automatic: the break geometry differs, the re-cutting behaviour differs, and a Cas9-trained model applied to Cas12a data is extrapolating across the one variable the model is conditioned on.
