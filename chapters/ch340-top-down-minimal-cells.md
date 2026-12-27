# Chapter 340 - Top-Down Minimal Cells

- [The programme and the result](#the-programme-and-the-result)
- [Why the first design failed](#why-the-first-design-failed)
- [What is in a minimal genome](#what-is-in-a-minimal-genome)
- [Division in a minimal cell](#division-in-a-minimal-cell)
- [The whole-cell model](#the-whole-cell-model)
- [Complementarity with the bottom-up programme](#complementarity-with-the-bottom-up-programme)

## The programme and the result

Start from an organism with a small genome and delete everything dispensable. The question is not "what is the smallest genome" but "which functions are necessary for autonomous life", and the answer is operational: a gene stays if removing it kills the cell or cripples it under the chosen conditions.

The reference result is JCVI-syn3.0 (Hutchison et al., *Science* 2016). Starting from JCVI-syn1.0 — a chemically synthesized *Mycoplasma mycoides* genome of 1,078,809 bp with 901 annotated protein and RNA genes — four design–build–test cycles produced a 531,560 bp genome with 473 genes, of which 438 are protein-coding and 35 are RNA. The construction route is the same at every cycle: build the designed genome in yeast by hierarchical assembly (Ch. 317), transplant it into a recipient *M. capricolum* cell, and measure whether it lives (Ch. 321).

The doubling time of syn3.0 is about 180 minutes in static liquid culture, against about 60 minutes for syn1.0. Minimization costs a factor of three in growth rate, and that cost is the practical argument for syn3A, a slightly larger derivative that recovers much of the growth rate by restoring a small number of genes — the version used for most subsequent work, because an organism that grows three times slower is three times slower to experiment on.

## Why the first design failed

The programme's methodological content is in what went wrong. The initial hypothesis-driven minimal genome (HMG), designed from the then-current literature on gene essentiality, was not viable. The reason is the distinction the project then formalized:

| Class | Transposon mutagenesis signature | Deletable? |
|---|---|---|
| Essential (e-gene) | no insertions tolerated | no |
| Non-essential (n-gene) | insertions tolerated throughout | yes |
| Quasi-essential (i-gene) | insertions tolerated but growth impaired, or tolerated only in part of the gene | individually yes, cumulatively no |

Quasi-essential genes are the trap. Each can be deleted singly with only a growth penalty, so a design that removes all of them simultaneously produces a cell too slow to propagate or outright dead. Global Tn5 mutagenesis classifies genes into these three categories, and the classification must be *redone after each cycle*, because removing one gene changes whether another is essential — the classic case being two genes providing redundant function, each individually non-essential and jointly essential.

This is the top-down version of the synthetic-lethal problem that bounds genome reduction in yeast (Ch. 312), and it is why minimization is iterative rather than a single design.

```python
import numpy as np
from scipy.stats import poisson

def classify_essentiality(insertion_counts, gene_lengths, total_insertions,
                          genome_length, growth_effect=None,
                          p_threshold=0.01, impaired_threshold=0.5):
    """Classify genes as essential, quasi-essential or non-essential from
    transposon insertion density.

    insertion_counts : insertions mapped within each gene
    growth_effect    : optional relative growth of the single-gene knockout
    """
    density = total_insertions / genome_length
    out = {}
    for g, (n_ins, L) in enumerate(zip(insertion_counts, gene_lengths)):
        expected = density * L
        p_depleted = poisson.cdf(n_ins, expected)
        if p_depleted < p_threshold:
            cls = "essential"
        elif growth_effect is not None and growth_effect[g] < impaired_threshold:
            cls = "quasi-essential"
        else:
            cls = "non-essential"
        out[g] = dict(observed=int(n_ins), expected=float(expected),
                      p_depleted=float(p_depleted), classification=cls)
    return out

def cumulative_deletion_risk(quasi_essential_growth_effects):
    """Multiplicative growth cost of deleting all quasi-essential genes.

    The independence assumption is wrong but informative: it gives the best
    case, and the measured outcome is always worse.
    """
    eff = np.asarray(quasi_essential_growth_effects, float)
    return dict(n_genes=len(eff),
                best_case_relative_growth=float(np.prod(eff)),
                worst_single=float(eff.min()),
                note="epistasis makes the true value lower; reclassify each cycle")
```

The `cumulative_deletion_risk` function makes the arithmetic explicit: twenty quasi-essential genes each costing 10% of growth rate give, at best, $0.9^{20} \approx 0.12$ of wild-type growth — and that is before any epistasis. A design that removes them all is a design for a cell that does not grow.

## What is in a minimal genome

The functional breakdown of syn3.0's 473 genes is the substantive answer to the question the programme asked:

| Category | Approximate share | Content |
|---|---|---|
| Expression of genome information | largest single block | transcription, translation, ribosome assembly, tRNA charging, RNA degradation |
| Preservation of genome information | substantial | DNA replication, repair, topology, chromosome partitioning |
| Cell membrane structure and function | substantial | lipid salvage, transporters, protein secretion and insertion |
| Cytosolic metabolism | smaller than expected | glycolysis, nucleotide and cofactor salvage; almost no biosynthesis |
| Unknown function | 149 genes | cannot be assigned a specific biological function |

Two conclusions follow. First, a minimal cell is overwhelmingly a machine for expressing and preserving its own genome; metabolism is thin because *Mycoplasma* is a host-associated organism that salvages rather than synthesizes, so the growth medium supplies what the genome does not. A minimal genome is therefore minimal *relative to a rich environment*, and the environment is part of the answer.

Second, the 149 genes of unknown function — nearly a third of the genome — are the programme's most consequential finding. These are genes that cannot be deleted and whose role is unidentified, in an organism that was deliberately reduced to the point where everything remaining is necessary. They are the clearest available statement that the catalogue of essential biological functions is incomplete.

## Division in a minimal cell

Minimization removed genes that turn out to be needed for normal division: syn3.0 cells are pleomorphic, producing irregular shapes and chains rather than dividing cleanly, even though they propagate as a population. Work on the genetic requirements for cell division in a genomically minimal cell (bioRxiv 10.1101/2020.10.07.326892) identified genes whose restoration recovers normal morphology, distinguishing genes essential for *population growth* from genes required for *regular division* — a distinction the original essentiality screen could not make, because the screen's endpoint was growth.

This is the same gap as in the bottom-up programme (Ch. 339): division machinery is the part that is hardest to get right and easiest to misclassify as dispensable, because a population can propagate without it.

## The whole-cell model

Because syn3A's gene set is small and its functions are enumerated, it is the only organism for which a whole-cell kinetic model covering essentially all genes is tractable. Such models integrate metabolism, gene expression, DNA replication and division over a cell cycle, with parameters drawn from proteomics, metabolomics and the literature. Their value is as a consistency check: a model that cannot reproduce the measured doubling time from the measured proteome has a gap, and the gap localizes to a pathway.

Spatially resolved extensions treat the cell as a volume rather than a well-mixed compartment, and have been used to construct virtual viruses inside a syn3A-based spatial minimal cell, linking gene expression and genome replication to particle formation (bioRxiv 10.64898/2026.09.22.753465). The reason this is interesting beyond virology: a virus is a minimal self-assembling programme running on a minimal host, so it is the smallest complete test of whether the host model is right.

## Complementarity with the bottom-up programme

The two approaches converge on the same list of capabilities from opposite directions, and each knows what the other does not.

| Question | Top-down answers | Bottom-up answers |
|---|---|---|
| Which functions are necessary? | directly, by deletion | only by what must be added |
| What is each function's mechanism? | not necessarily (149 unknowns) | by construction, everything is known |
| Can the system be modelled completely? | yes for syn3A, with gaps | yes by construction |
| Does it grow and divide autonomously? | yes | not yet (Ch. 339) |
| Does it evolve? | yes | selection on designed variants only |
| Is every component accounted for? | no | yes |

The productive exchange runs in both directions. Top-down supplies the bottom-up programme with a target gene list: syn3A's essential set is a specification for what a bottom-up cell must eventually encode, and its 149 unknowns are a warning that the specification is incomplete. Bottom-up supplies the top-down programme with mechanism: a function reconstituted from purified components is understood in a way that a non-deletable gene is not.

The honest statement of where the convergence stands: the smallest autonomous self-reproducing cell has 473 genes, 149 of whose functions are unknown, and divides irregularly; the most complete constructed cell has seven plasmids, cannot make ribosomes, and needs a pipette once per generation. Ch. 341 takes up what the field has agreed to call progress between those two points.
