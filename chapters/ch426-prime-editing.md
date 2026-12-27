# Chapter 426 - Prime Editing

- [Mechanism and the design space it creates](#mechanism-and-the-design-space-it-creates)
- [Predictive models](#predictive-models)
- [Navigating the search space](#navigating-the-search-space)
- [Reported performance and its limits](#reported-performance-and-its-limits)

Prime editing writes an arbitrary short sequence at a target site without a double-strand break and without a donor template. It is the most general of the precise editing modalities and the hardest to design, because efficiency depends on a multi-step mechanism with several sequence-dependent steps and a design space that is combinatorial rather than enumerable.

## Mechanism and the design space it creates

The editor is a Cas9 H840A nickase fused to an engineered reverse transcriptase (M-MLV RT in PE2 onward). The guide is a prime editing guide RNA (pegRNA): a standard spacer and scaffold, extended at the 3′ end with a **primer binding site** (PBS) complementary to the nicked strand's 3′ end, and a **reverse transcription template** (RTT) encoding the desired edit plus homology to the downstream sequence.

The steps, each with its own sequence dependence:

1. **Nick.** Cas9 H840A nicks the PAM-containing strand 3 bp from the PAM, liberating a 3′ flap.
2. **Prime.** The liberated 3′ end anneals to the PBS. Annealing strength is a melting-temperature problem: too weak and priming fails, too strong and the pegRNA 3′ end is sequestered or the spacer is occluded. PBS length is typically 8-17 nt, tuned toward a target Tm.
3. **Reverse transcription.** RT extends the flap using the RTT, synthesizing the edited sequence plus downstream homology. RTT length is typically 10-34 nt; longer RTTs encode larger edits but lower efficiency.
4. **Flap resolution.** The cell must excise the original 5′ flap and ligate the new 3′ flap. This is a competition between the edited and unedited flaps, biased by 5′-flap endonuclease activity.
5. **Mismatch resolution.** The heteroduplex produced carries the edit on one strand. Mismatch repair (MMR), recognizing the edit as an error, reverts it at a rate depending on the edit's size and type.

Variants address specific steps. PE3 adds a second nicking guide on the non-edited strand, biasing repair toward retaining the edit at the cost of occasional indels from two concurrent nicks; PE3b uses a nick guide whose protospacer only exists *after* the edit, nicking only post-edit and sharply reducing indels. PE4 and PE5 co-express a dominant-negative MLH1 (MLH1dn) to transiently suppress MMR, which raises efficiency most for single-nucleotide edits — precisely the edits MMR recognizes best. twinPE and PASTE use paired pegRNAs writing complementary flaps, enabling large replacements and recombinase-mediated integration (Ch. 428).

The design space is the product of spacer choice (which nick site), PBS length, RTT length, edit position within the RTT, silent-mutation placement to evade MMR or to disrupt the PAM, nick-guide choice for PE3, and PE version. For a single intended edit this is tens of thousands of candidate pegRNAs, which is why exhaustive experimental optimization is infeasible and prediction is load-bearing.

## Predictive models

Two families exist.

**End-to-end sequence models.** DeepPE (Kim et al.) and the PRIDICT family (Mathis et al., *Nature Biotechnology* 2023; PRIDICT2.0 extending to larger edits and more cell types) encode the target sequence, the pegRNA features (PBS, RTT, edit type, edit position) and biophysical descriptors, and regress measured efficiency directly. PRIDICT uses a bidirectional recurrent encoder over the aligned target and edited sequences with an attention mechanism, trained on libraries of tens of thousands of pegRNA-target pairs measured in HEK293T and transferred to other lines. Easy-Prime uses gradient boosting over interpretable features and is the lightweight comparator. These models rank pegRNAs well within a target and transfer imperfectly across cell lines and across edit types.

**Mechanism-decomposed models.** Rather than one regression, fit a per-step pseudo-rate model: one term for nicking, one for PBS annealing, one for RT extension, one for flap resolution, one for MMR reversion, and compose them multiplicatively. OptiPrime is the recent instance of this design, decomposing efficiency into mechanism-aligned pseudo-rate parameters and predicting both efficiency and the mismatch-repair effect, with extensions to PE3 nicking-guide and twinPE outcome prediction.

The structural advantage of decomposition is transfer. A monolithic regressor fitted in HEK293T absorbs that cell line's MMR status into every parameter; a decomposed model localizes it to one factor, so moving to an MMR-deficient line or adding MLH1dn changes one term rather than invalidating the fit. The cost is that per-step rates are not separately observed, so the decomposition is identified only through its functional form and through designed experiments that vary one step at a time (PBS ladders at fixed RTT, MMR-proficient vs. deficient pairs).

```python
import jax, jax.numpy as jnp, flax.linen as nn

def pbs_tm(pbs: str) -> float:
    """Nearest-neighbour-free Tm proxy adequate for 8-17 nt PBS ranking."""
    gc = sum(c in "GC" for c in pbs)
    return 64.9 + 41.0 * (gc - 16.4) / len(pbs)

class MechanisticPrimeModel(nn.Module):
    """Multiplicative per-step pseudo-rates; log-space so the product is a sum."""
    @nn.compact
    def __call__(self, ctx, pbs_feat, rtt_feat, edit_feat, mmr_active):
        # ctx: (B, L, 4) target context one-hot
        h = ctx
        for w, k in ((64, 3), (64, 5)):
            h = nn.relu(nn.Conv(w, (k,), padding="SAME")(h))
        h = h.mean(axis=1)

        log_nick  = nn.Dense(1)(nn.relu(nn.Dense(32)(h))).squeeze(-1)
        log_prime = nn.Dense(1)(nn.relu(nn.Dense(32)(
            jnp.concatenate([h, pbs_feat], -1)))).squeeze(-1)
        log_rt    = nn.Dense(1)(nn.relu(nn.Dense(32)(
            jnp.concatenate([h, rtt_feat], -1)))).squeeze(-1)
        log_flap  = nn.Dense(1)(nn.relu(nn.Dense(32)(
            jnp.concatenate([h, edit_feat], -1)))).squeeze(-1)
        # MMR reversion: a loss term, gated by whether MMR is active in this condition.
        log_keep  = -jax.nn.softplus(nn.Dense(1)(nn.relu(nn.Dense(32)(
            jnp.concatenate([h, edit_feat], -1)))).squeeze(-1)) * mmr_active

        log_eff = log_nick + log_prime + log_rt + log_flap + log_keep
        return jax.nn.sigmoid(log_eff)           # predicted edited fraction
```

`mmr_active` is 1.0 for PE2/PE3 in an MMR-proficient line and 0.0 for PE4/PE5 or an MLH1-null background. Fitting both conditions jointly identifies `log_keep` separately from the rest, which a single-condition fit cannot do.

## Navigating the search space

Three strategies, in increasing cost.

**Grid over the two continuous axes.** For a fixed nick site, PBS length 8-17 × RTT length 10-34 is 250 designs; score all with a predictive model and take the top few. This is the standard practice and captures most of the available gain, because efficiency as a function of PBS and RTT length is smooth with a broad optimum.

**Silent-mutation search.** Adding silent mutations in the RTT can disrupt the PAM (preventing re-nicking of the edited allele) and can enlarge the edit so MMR recognizes it less efficiently. The search is over synonymous substitutions in the window, constrained by codon usage and by not creating new off-target protospacers. This is a small combinatorial search with a hard constraint, well suited to exhaustive enumeration.

**Joint pegRNA + nick-guide optimization.** For PE3, the nick guide position relative to the pegRNA nick trades efficiency against indel rate, with an optimum typically 40-90 nt away; PE3b removes the trade-off when a post-edit-only protospacer exists. Enumerate nick guides, classify each as PE3 or PE3b, and score indel risk alongside efficiency.

```python
from itertools import product as iproduct

def enumerate_pegrnas(target: str, nick_idx: int, edit, pbs_rng=(8, 18), rtt_rng=(10, 35)):
    """All (PBS, RTT) pairs for one nick site and one intended edit.

    target: genomic sequence; nick_idx: index of the nick on the PAM strand;
    edit: callable applying the intended change to a slice of `target`.
    """
    designs = []
    for pbs_len, rtt_len in iproduct(range(*pbs_rng), range(*rtt_rng)):
        pbs = revcomp(target[nick_idx - pbs_len:nick_idx])
        edited_down = edit(target[nick_idx:nick_idx + rtt_len])
        if len(edited_down) < 1:
            continue
        rtt = revcomp(edited_down)
        if "TTTT" in (rtt + pbs):              # Pol III terminator in the extension
            continue
        designs.append({"pbs": pbs, "rtt": rtt, "pbs_len": pbs_len,
                        "rtt_len": rtt_len, "pbs_tm": pbs_tm(pbs)})
    return designs

def classify_nick_guide(target: str, edited: str, guide: str) -> str:
    """PE3b if the nicking protospacer exists only in the edited allele."""
    in_ref, in_edit = guide in target, guide in edited
    if in_edit and not in_ref:
        return "PE3b"
    return "PE3" if in_ref else "invalid"

def revcomp(s: str) -> str:
    return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]
```

## Reported performance and its limits

Prime editing efficiency in cell lines ranges from near zero to above 50% depending on site, edit and version, with the distribution heavily right-skewed: most naive designs are poor, and the gain from optimization at a given site is often an order of magnitude. Predictive models capture a usable part of that: within-target ranking is good enough that the top model-ranked designs substantially outperform random designs, which is the claim that matters for design. Cross-target *absolute* prediction is weaker, and cross-cell-line transfer requires recalibration (Ch. 475).

Three limits are structural. Training libraries measure edits in integrated synthetic targets or in a handful of cell lines, so the MMR and flap-processing environment is fixed; a model's `log_keep`-equivalent term is a property of that environment. Large insertions and deletions beyond the trained RTT range are extrapolation. And efficiency in primary cells and *in vivo* is consistently lower than in HEK293T by amounts that depend on delivery, not design — so a model that ranks designs well still does not predict whether a programme is viable, which is a delivery question (Ch. 430).
