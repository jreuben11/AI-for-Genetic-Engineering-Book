# Chapter 147 - The Design Space of Regulatory DNA

- [The parts](#the-parts)
- [Combinatorics and sparsity](#combinatorics-and-sparsity)
- [What makes a sequence cell-type-specific](#what-makes-a-sequence-cell-type-specific)
- [Context dependence](#context-dependence)
- [Design objectives](#design-objectives)

## The parts

Regulatory DNA controls when, where and how much a gene is expressed. The designable parts, with the length scales that matter:

**Core promoter** (~50-100 bp around the transcription start site) positions RNA polymerase. In eukaryotes the elements are the TATA box (~-30), the initiator, downstream promoter element and CpG islands; in prokaryotes, the $\sigma$-factor-dependent -35 and -10 hexamers and the spacer between them, whose *length* is as important as its sequence. Core promoter choice sets maximum output and, in eukaryotes, which enhancers a promoter responds to.

**Enhancer** (~200-1000 bp, acting from $10^2$ to $10^6$ bp away) is a cluster of transcription factor binding sites that raises transcription of a target promoter. Enhancers carry cell-type specificity, because the factors they bind are expressed in particular cells.

**Silencer and insulator.** Silencers reduce transcription; insulators block enhancer-promoter communication, in vertebrates largely through CTCF-bound boundaries that constrain which enhancer can reach which promoter (Ch. 3).

**Ribosome binding site** (prokaryotes, ~20-30 bp) is the Shine-Dalgarno sequence and its spacing to the start codon, plus the local mRNA secondary structure that determines whether the ribosome can access it. RBS strength is the most predictable regulatory part in biology, because the mechanism — base pairing to 16S rRNA, modulated by folding free energy — is simple enough to compute (Ch. 311).

**Kozak context** (eukaryotes, ~10 bp around the start codon) sets translation initiation efficiency, with the purine at -3 and the G at +4 the dominant positions.

**Terminator** (~50-100 bp) ends transcription: intrinsic hairpin-plus-U-tract in prokaryotes, polyadenylation signal plus downstream element in eukaryotes. Terminator strength determines read-through into the next part, which is the commonest source of unintended coupling in a multi-gene construct.

**Insulation parts** separate adjacent parts so each behaves as characterised: spacers, ribozyme-based insulators that cleave the 5' UTR to a defined sequence, and synthetic insulators that block transcriptional read-through.

## Combinatorics and sparsity

A 200 bp enhancer has $4^{200} \approx 10^{120}$ possible sequences. The functional fraction is vanishing, and the measured sparsity is the quantity that determines how design must work.

The best direct measurement comes from the yeast random-promoter experiment: expression measured for over 30 million random 80 bp promoters in complex medium and over 20 million in defined medium, by a Sort-seq assay placing each sequence upstream of a YFP reporter on a low-copy plasmid, sorting into 18 expression bins and sequencing each. Random sequence is not uniformly dead — random 80-mers span a wide expression range, because a random sequence of that length contains some transcription factor binding sites by chance. What random sequence does not contain is *organised* regulatory logic, and that is what distinguishes natural and designed sequences from random ones.

Two quantitative findings from the same data shape design strategy. Mutation effects follow a power law with exponent about 2.25, so a small fraction of mutations causes most of the expression change — the landscape is dominated by a few decisive positions, which makes local search effective. And under simulated directional selection, sequences reach near-saturating extreme expression within about 3-4 mutations, so the distance from a random starting point to an extreme phenotype is short.

```python
import numpy as np
from itertools import product

def motif_occurrence_expectation(motif_len: int, seq_len: int, gc=0.5):
    """Expected count of a specific motif in random sequence, both strands.
    A 6-mer occurs ~0.1 times in a 200 bp element by chance; a 10-mer ~4e-4.
    This is why short motifs are not specific and long ones are rare."""
    p_at, p_gc = (1 - gc) / 2, gc / 2
    p_site = (max(p_at, p_gc)) ** motif_len          # upper bound for a composition-matched motif
    n_positions = 2 * (seq_len - motif_len + 1)
    return n_positions * p_site

def grammar_space(n_motifs: int, n_slots: int, n_spacings: int):
    """Size of the design space when a CRE is treated as an ordered arrangement of
    motifs from a library rather than as free sequence. Design in grammar space is
    tractable; design in sequence space is not."""
    return n_motifs ** n_slots * n_spacings ** (n_slots - 1)

# 400 known human motifs, 5 slots, 20 allowed spacings: ~1e16, vs 4**200 ~ 1e120.
```

Reducing sequence space to grammar space is the move that makes rational design possible, and it is what motif-based design methods do implicitly. The cost is that grammar space omits everything not expressible as motif identity, count, order and spacing — nucleosome positioning, local shape, flanking context — and the measured contribution of those is not small.

## What makes a sequence cell-type-specific

Specificity is the hard part, and the measured mechanism is informative. In the machine-guided CRE design campaign (Ch. 149), most of the specificity gain in synthetic sequences came from *repressing off-target cell types* rather than from raising on-target activity. A sequence active in one cell type and silent in others is not simply a sequence with strong on-target motifs; it is one that avoids providing binding sites for factors active elsewhere.

This has a direct design consequence: a single-objective oracle maximising on-target activity will not produce specificity. The objective must be differential — on-target activity minus the maximum off-target activity — which is what the MinGap metric measures and what every effective CRE design method optimises.

## Context dependence

A regulatory part's measured behaviour depends on its context, which is the main obstacle to composing characterised parts into predictable circuits (Ch. 152).

**Position and orientation.** An enhancer's effect depends on its distance from the promoter and, for some elements, orientation. A promoter's output depends on its chromosomal position (position effects) and on the chromatin state of the integration site.

**Adjacent parts.** Transcriptional read-through from an upstream unit changes a promoter's apparent strength; an RBS's strength depends on the mRNA structure formed with the upstream sequence, so the same RBS gives different outputs in front of different coding sequences.

**Host and state.** A promoter characterised in one strain, at one growth rate, in one medium behaves differently in another, because the transcription factor and $\sigma$-factor pools differ.

**Copy number and resource competition.** Strong parts on high-copy plasmids draw down shared polymerase and ribosome pools, coupling nominally independent units (Ch. 313).

The practical consequence for design: a part's characterisation is valid only in the context in which it was measured, and a designed element should be validated in the construct and cell type in which it will be used. The in-vivo validations in Ch. 149 — zebrafish and mouse embryo — exist precisely because activity in a transfected cell line does not establish activity in a tissue.

## Design objectives

A regulatory design specification is a set of quantitative targets rather than a single one:

| Objective | Measured as |
|---|---|
| On-target activity | Reporter output in the target cell type |
| Specificity | Gap to the highest off-target cell type (MinGap) |
| Dynamic range | Induced over uninduced output |
| Leakiness | Uninduced output over background |
| Portability | Output across hosts or integration sites |
| Size | Base pairs, bounded by delivery vector capacity |
| Orthogonality | Non-interaction with host regulation and with other parts |

Size is a hard constraint that is easy to overlook. AAV has a ~4.7 kb packaging limit including ITRs, promoter, transgene and polyA, so a 1 kb enhancer is a fifth of the payload. Compactness is therefore a first-class design objective for gene therapy applications, and it is one of the arguments for synthetic elements over natural ones: a designed 200 bp element matching a 2 kb natural enhancer's specificity is worth the design effort on size grounds alone (Ch. 430).
