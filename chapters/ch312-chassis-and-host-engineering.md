# Chapter 312 - Chassis and Host Engineering

## What a chassis has to provide

A chassis is the host whose metabolism, transcription and translation machinery the construct borrows. The design-relevant properties are: available transcription and translation machinery and their orthogonality to the construct's parts, plasmid or integration options and their copy number, growth rate and its sensitivity to load, endogenous regulators that cross-react with construct parts, protease and RNase complement, genetic stability, and transformation efficiency.

| Host | Why it is used | What breaks |
|---|---|---|
| *E. coli* K-12 (MG1655, DH10B) | best-characterized parts, fast growth, high transformation | native regulons cross-react; IS elements drive instability |
| *E. coli* BL21(DE3) | protease-deficient (*lon*, *ompT*), T7 system | T7 polymerase load is severe; not a K-12 part context |
| *E. coli* Marionette strains | 12 sensor inducible systems made mutually orthogonal in one strain | sensor cross-talk reappears at high inducer concentrations |
| *B. subtilis* | natural competence, secretion, sporulation as an output | different σ factor logic; parts do not port from *E. coli* |
| *S. cerevisiae* | eukaryotic processing, large-construct assembly by homologous recombination (Ch. 317) | slower; chromatin context; different terminator requirements |
| *P. putida* | solvent tolerance, redox-rich metabolism | sparse part library; different codon and GC context |
| *B. thetaiotaomicron* | gut colonization for living therapeutics (Ch. 355) | anaerobic handling; narrow part set; distinct promoter architecture |
| CHO / HEK293 | therapeutic protein and cell-therapy relevance (Ch. 349) | epigenetic silencing; copy-number heterogeneity; slow iteration |

Two of these entries encode the central practical fact: a part library is defined relative to a host, and porting a circuit across hosts is a re-characterization problem, not a transfer. Cello's shipping libraries are per-host for exactly this reason (Ch. 310).

## Genome reduction

Removing dispensable DNA is pursued for three distinct reasons that are often conflated:

1. **Stability.** Insertion sequences and prophages are the dominant source of spontaneous mutation in *E. coli*; a construct that imposes a fitness cost is inactivated most often by an IS element transposing into it. The MDS (multiple-deletion series) strains, derived from MG1655 by removing IS elements, cryptic prophages and other non-essential regions, reduce the genome by roughly 15% and measurably lower the frequency of this failure mode. This is the reason to use a reduced strain for circuit work (Ch. 356).
2. **Resource reallocation.** The hypothesis that deleting unused genes frees ribosomes and precursors for the construct. The evidence is mixed: reduced strains often grow comparably or slightly slower, and heterologous yield improvements are host- and product-specific rather than general.
3. **Understanding.** The minimal-genome programme (JCVI-syn1.0 through syn3A) as a test of which functions are necessary, which is the subject of Ch. 340 rather than of chassis selection.

Reduction has a hard floor set by deletion-refractory regions: essential genes embedded in regions that cannot be deleted, plus pervasive synthetic lethal interactions that make individually dispensable deletions jointly lethal. Work in the Sc2.0 lineage addresses this architecturally by relocating essential functions. A neo-chromosome III carrying all 14 essential genes relocated from synthetic chromosome III (Swidah and Monti, bioRxiv 10.64898/2026.04.20.719597) allows further minimization of synIII, with engineered linear and circular forms stable over 100 generations and a near wild-type phenotype, and with essential-gene expression refactored using orthogonal promoter–terminator pairs from *S. paradoxus* and *S. eubayanus* that largely recapitulate *S. cerevisiae* activity. Relocating the essential load made previously inaccessible regions deletable by SCRaMbLE (Ch. 320), with nanopore sequencing confirming deletions up to ~40 kb. The transferable principle: move the essential functions off the chromosome you want to minimize, rather than trying to delete around them.

## Integration versus plasmids

| Property | Plasmid | Chromosomal integration |
|---|---|---|
| Copy number | 1–700 depending on origin, varies with growth rate | 1–2, tracks replication |
| Cell-to-cell variance | high (partitioning noise) | low |
| Maintenance | selection marker required, or a toxin–antitoxin system | none |
| Construct size | limited by transformation and stability | larger; limited by integration method |
| Iteration speed | hours | days |
| Load | high at high copy; origin itself consumes resources | lower, and tunable only by promoter |

For a circuit intended to run for more than a few dozen generations, or in an animal or environment where antibiotic selection is not available, integration is not optional. The design consequence is that absolute expression levels drop by the copy-number ratio, so a circuit tuned on a medium-copy plasmid needs its thresholds re-matched after integration — one of the most common and least reported sources of "the circuit stopped working" (Ch. 314).

## Landing pads and serine integrases

A landing pad is a pre-installed recombination target at a characterized locus. Large serine integrases (Bxb1, φC31, TP901-1, φBT1, and the orthogonal sets curated for multiplexed use) catalyse unidirectional recombination between an *attB* and an *attP* site, producing *attL* and *attR* products that the integrase alone cannot reverse — reversal requires a recombination directionality factor. Unidirectionality is what makes integrases usable both for stable integration and for memory (Ch. 329).

Design points:

- **Orthogonality.** Each integrase recognizes its own *att* pair; mixing integrases in one cell requires verified non-cross-reacting sets. Central dinucleotide variants of a single integrase's *att* core give additional orthogonal pairs within one enzyme's specificity, at the cost of reduced efficiency for some variants.
- **Site selection.** An integration locus must be transcriptionally permissive, not disrupt an essential or fitness-relevant gene, be stable (away from repeats and IS elements), and ideally be insulated from neighbouring transcription.
- **Scars.** Integration leaves *attL*/*attR* between the payload and the genome; these are ~40–50 bp and can act as weak transcriptional elements and as recombination substrates if repeated.

Scoring candidate integration sites from genome annotation:

```python
import numpy as np
from collections import namedtuple

Site = namedtuple("Site", "chrom start end strand")

def score_integration_site(site, genes, essential, repeats, expression,
                           window=5000):
    """Higher is better. genes: list of (start, end, strand, locus_tag).
    essential: set of locus_tags. repeats: list of (start, end).
    expression: dict locus_tag -> normalized transcript level."""
    s, e = site.start, site.end
    penalties = {}

    overlapping = [g for g in genes if not (g[1] < s or g[0] > e)]
    penalties["disrupts_gene"] = -50.0 * len(overlapping)
    penalties["disrupts_essential"] = -1e6 * sum(
        1 for g in overlapping if g[3] in essential)

    near = [g for g in genes if abs((g[0] + g[1]) / 2 - (s + e) / 2) < window]
    penalties["essential_neighbour"] = -20.0 * sum(
        1 for g in near if g[3] in essential)

    penalties["repeat_proximity"] = -30.0 * sum(
        1 for r in repeats if not (r[1] < s - window or r[0] > e + window))

    # Transcriptionally permissive but not inside a highly expressed operon
    local_expr = np.mean([expression.get(g[3], 0.0) for g in near]) if near else 0.0
    penalties["permissive"] = 10.0 * np.tanh(local_expr) - 15.0 * max(0.0, local_expr - 3.0)

    # Convergent transcription on both flanks causes supercoiling conflicts
    left = [g for g in near if (g[0] + g[1]) / 2 < s]
    right = [g for g in near if (g[0] + g[1]) / 2 > e]
    if left and right and left[-1][2] == "+" and right[0][2] == "-":
        penalties["convergent_flanks"] = -25.0

    return sum(penalties.values()), penalties
```

The `permissive` term encodes the empirical trade-off: an integration site in a transcriptional desert silences the payload, and one inside a highly transcribed operon suffers read-through and supercoiling interference from its neighbours. The optimum is a moderately transcribed region, which is why characterized landing pads are curated rather than chosen by rule alone.

**Mammalian safe harbours.** The equivalent loci in human and mouse cells are AAVS1 (*PPP1R12C* intron 1), CLYBL, hROSA26, and the mouse *H11* and *Rosa26* loci. Each is defined by the same criteria plus a cancer-risk criterion: distance from oncogenes and from miRNA genes. None is silencing-free — payload expression at AAVS1 declines over weeks in some lines and differentiation states, which is the recurring failure mode of Ch. 349 rather than a property of the locus alone. Integration there is by nuclease-assisted homology-directed repair, by integrase after landing-pad installation, or by prime-editing-assisted site-specific integration.

## Measuring portability

Portability is an empirical quantity, and the measurement is cheap relative to the cost of discovering it late. The protocol: build the same reporter cassette with the same parts in each candidate host, measure in calibrated absolute units (Ch. 309), and report the full transfer function rather than a single level.

```python
import pandas as pd
import numpy as np

def portability_report(df):
    """df columns: host, part, inducer, mefl_per_cell, replicate.
    Returns per-part portability metrics across hosts."""
    out = []
    for part, g in df.groupby("part"):
        piv = g.pivot_table(index="inducer", columns="host",
                            values="mefl_per_cell", aggfunc="mean")
        dyn = piv.max() / piv.min()                 # per-host dynamic range
        ref = piv[piv.columns[0]]
        # rank correlation of the induction curve shape across hosts
        shape = {h: ref.corr(piv[h], method="spearman") for h in piv.columns}
        out.append(dict(
            part=part,
            level_spread_fold=float(piv.max().max() / piv.min().min()),
            dynamic_range_spread=float(dyn.max() / dyn.min()),
            min_shape_corr=float(min(shape.values())),
            hosts=list(piv.columns),
        ))
    return pd.DataFrame(out).sort_values("min_shape_corr")
```

`min_shape_corr` separates the two kinds of portability failure. A part whose induction curve keeps its shape but shifts in absolute level is rescuable by re-tuning the RBS or copy number. A part whose curve changes shape — different cooperativity, inverted response, or loss of induction — is interacting with host-specific machinery and has to be replaced. The second case is much more common when porting between genera than between *E. coli* strains, and is the reason that cross-genus part collections are built by re-mining native regulators in the target host rather than by importing a library.

## Orthogonal machinery as a chassis property

A host can be extended with machinery dedicated to the construct: T7 RNA polymerase and its orthogonal variants for transcription, orthogonal ribosomes with altered anti-Shine–Dalgarno sequences reading a matched RBS set, and orthogonal replication systems (Ch. 357). Each decouples one layer of the construct from host regulation, and each costs expression capacity for the machinery itself. T7 polymerase is the instructive case: a single-subunit polymerase transcribing ~8× faster than *E. coli* RNAP, which decouples construct transcription from host σ-factor regulation and also depletes NTPs and ribosomes so severely that uncontrolled T7 expression arrests growth. The standard mitigation is to express the polymerase from a tightly repressed, weak promoter and to use attenuated polymerase variants — in other words, to spend the orthogonality on control rather than on throughput. Ch. 342 treats orthogonality as a design principle in general.
