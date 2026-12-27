# Chapter 345 - Genomically Recoded Organisms

- [What recoding delivers](#what-recoding-delivers)
- [The reference organisms](#the-reference-organisms)
- [The fitness cost and what it is made of](#the-fitness-cost-and-what-it-is-made-of)
- [Recoded hosts as platforms](#recoded-hosts-as-platforms)
- [Limits](#limits)

## What recoding delivers

A genomically recoded organism (GRO) has had every instance of one or more codons removed from its genome and, critically, the machinery that decodes those codons deleted. The result is a codon with no meaning and no competing decoder — a *blank* codon.

Three consequences follow, and they are the reasons to pay recoding's fitness cost:

1. **Suppression efficiency approaches unity.** With the release factor or the cognate tRNA gone, the kinetic competition of Ch. 343 has no competitor, so per-site incorporation is near-complete and the exponential penalty for multiple sites disappears. This is what makes multi-site and polymer-scale incorporation possible (Ch. 346).
2. **Virus resistance.** A bacteriophage's genome uses the host's code. If the host no longer decodes a codon that the phage genome contains, phage proteins are truncated and the infection fails. Resistance is broad rather than phage-specific, because it does not depend on recognizing the phage.
3. **A genetic firewall.** A gene transferred out of the GRO into a wild organism is read with the wild code, so any engineered gene written with reassigned codons is mistranslated elsewhere. Transfer in the other direction fails for the same reason (Ch. 359).

## The reference organisms

**Syn61.** A four-megabase *E. coli* in which 18,214 codon occurrences were changed, removing the serine codons TCA and TCG and the stop codon TAG genome-wide, giving an organism with a 61-codon genome (Fredens et al., *Nature* 2019). Built from ~100-kb synthetic fragments integrated by REXER and chained by GENESIS, with sections combined by conjugative assembly (Ch. 318). Doubling time 90.1 min in LB with 2% glucose against 57.6 min for the parent MDS42 — about 1.6× slower.

**Syn61Δ3.** Deletion of the now-redundant decoding machinery: the serine tRNA genes *serU* and *serT* that read TCG and TCA, and release factor 1 (*prfA*) that reads TAG. This converts the recoding from statistical (codons absent) to absolute (codons undecodable), and it is the step that creates the blank codons. The deletions are viable only *because* the codons were first removed, so the order is forced.

**Recoded descendants with virus resistance and blocked transfer.** Derivatives of the Δ3 strain with the blank codons reassigned show resistance to viral infection and blocked horizontal gene transfer (Nyerges et al., *Nature* 2023), which is the demonstration that the firewall argument is more than theoretical. The mechanism for blocking transfer is that mobile genetic elements leaving the GRO carry reassigned codons and are mistranslated in recipients.

**Earlier and parallel efforts.** Genome-wide replacement of all 321 TAG stop codons with TAA in *E. coli* (the C321.ΔA lineage) followed by RF1 deletion preceded Syn61 and established the approach for a single stop codon. The difference is scale: 321 edits are achievable by multiplex editing (MAGE and conjugative assembly), while 18,214 are not, which is why Syn61 had to be *written* rather than edited (Ch. 315, Ch. 318).

## The fitness cost and what it is made of

The 1.6× slower doubling is the headline cost, and its causes are distributed across the 18,214 changes rather than localized.

| Cause | Mechanism | Detectable by |
|---|---|---|
| Altered mRNA structure near start codons | synonymous change shifts translation initiation rate (Ch. 311) | ribosome profiling; reporter assay at the affected gene |
| Changed elongation rate at recoded positions | different tRNA abundance for the substituted codon | ribosome profiling pause sites |
| Disrupted internal regulatory elements | a promoter, operator or terminator inside a coding sequence | RNA-seq; 5′-end mapping |
| Disrupted overlapping reading frames | the second frame's protein changes | annotation analysis before the design (Ch. 318) |
| Perturbed co-translational folding | rare-codon pauses that set folding checkpoints removed | aggregation; activity assays on specific proteins |
| tRNA pool imbalance after tRNA deletion | remaining serine tRNAs cover the full load | tRNA abundance measurement; growth-rate response to tRNA overexpression |

Because the cause is distributed, the repair strategy is laboratory evolution rather than rational correction: propagate the strain under selection for growth and sequence the adapted lineages, then back-port the beneficial mutations into a clean background. This recovers a substantial part of the fitness gap and identifies which of the above causes dominated, which is information the design process could not supply.

```python
import numpy as np

def recoding_burden_scan(ribo_profile_wt, ribo_profile_gro, gene_coords,
                         recoded_positions, z_threshold=3.0):
    """Localize recoding-induced translation defects from ribosome profiling.

    Identifies genes where the GRO shows pausing or reduced density relative
    to wild type, and reports whether recoded codons lie in the affected window.
    """
    out = []
    for name, (start, end) in gene_coords.items():
        wt = np.asarray(ribo_profile_wt[start:end], float)
        gro = np.asarray(ribo_profile_gro[start:end], float)
        if wt.sum() < 50 or gro.sum() < 50:
            continue
        wt_n = wt / wt.sum()
        gro_n = gro / gro.sum()
        diff = gro_n - wt_n
        z = (diff - diff.mean()) / (diff.std() + 1e-12)
        peaks = np.where(z > z_threshold)[0]
        recoded_here = [p for p in recoded_positions if start <= p < end]
        near = [int(p) for p in peaks
                if any(abs((start + p) - r) < 30 for r in recoded_here)]
        if len(peaks):
            out.append(dict(gene=name,
                            n_pause_sites=int(len(peaks)),
                            n_recoded_codons=len(recoded_here),
                            pauses_near_recoded=len(near),
                            density_ratio=float(gro.sum() / wt.sum())))
    return sorted(out, key=lambda d: -d["pauses_near_recoded"])

def evolution_repair_plan(defective_genes, n_lineages=8, generations=1000):
    """Expected coverage of a laboratory-evolution repair campaign."""
    return dict(candidate_targets=len(defective_genes),
                lineages=n_lineages, generations=generations,
                note=("sequence adapted lineages, identify recurrent mutations, "
                      "back-port into the unevolved background to separate "
                      "causal from hitchhiking changes"))
```

The `pauses_near_recoded` column is the diagnostic that separates recoding-caused defects from unrelated ones, and it is the quantity that tells a designer which of the Ch. 318 design rules to tighten in the next genome.

## Recoded hosts as platforms

The payoff is what the blank codons enable.

**Multi-site incorporation.** With RF1 deleted and TAG blank, amber suppression efficiency per site rises to near-complete, so proteins with many ncAA sites become accessible. This is the prerequisite for anything beyond decoration of a protein at one or two positions.

**Evolving the orthogonal translation system in place.** A recoded host with a blank codon provides a selection environment in which an orthogonal translation system's function is directly coupled to fitness: a reporter or an antibiotic-resistance gene containing blank codons is expressed only if the orthogonal pair works. This turns synthetase engineering from a screen into a selection.

The reach of that approach has been extended by drawing candidates from metagenomes rather than from cultured organisms: engineered orthogonal translation systems selected from metagenomic libraries expand the genetic code (bioRxiv 10.1101/2025.10.30.685624). The argument is one of supply — the number of mutually orthogonal pairs obtainable from sequenced archaeal genomes is small (Ch. 344), while metagenomic sequence covers vastly more diversity, and a recoded strain provides the selection that makes screening that diversity tractable.

**Host-modification-free alternatives.** Not every application can use a recoded host, since recoding is available in few organisms and costs fitness. Efficient genetic code expansion without host genome modification (bioRxiv 10.1101/2024.05.15.594368) addresses the same efficiency problem by other means, which is the relevant comparison: recoding is one route to high suppression efficiency, and engineering the competition (Ch. 343) is the other.

## Limits

**Few organisms.** Recoding requires writing a genome, so it exists for *E. coli* and, in the stop-codon-only form, for a small number of others. A recoded mammalian cell line does not exist and is not near.

**Reversion.** A blank codon stays blank only while the deleted machinery stays deleted. Horizontal acquisition of a tRNA or release factor restores decoding, and the measured frequency of that event is the firewall's escape rate (Ch. 359). Claiming containment requires measuring it, not asserting it.

**Codon supply.** Serine's six codons in two disjoint families made TCA/TCG removable; most amino acids have fewer synonyms and less favourable usage, so the number of additional codons recoverable by the same strategy is limited. Each further removal compounds the fitness cost.

**The cost compounds with use.** A recoded host is already 1.6× slower, and the orthogonal translation machinery it must express adds burden on top (Ch. 313, Ch. 342). An application requiring a recoded host, an orthogonal ribosome, two synthetase pairs and a product pathway is paying four burdens at once, and the growth-rate floor of Ch. 313 applies to their sum.
