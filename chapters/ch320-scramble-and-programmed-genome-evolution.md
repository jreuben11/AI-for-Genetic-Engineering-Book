# Chapter 320 - SCRaMbLE and Programmed Genome Evolution

- [The mechanism](#the-mechanism)
- [What SCRaMbLE is used for](#what-scramble-is-used-for)
- [Making SCRaMbLE usable: selection and reporters](#making-scramble-usable-selection-and-reporters)
- [Analysing outcomes](#analysing-outcomes)
- [Limits and costs](#limits-and-costs)
- [Beyond loxPsym](#beyond-loxpsym)

## The mechanism

SCRaMbLE (Synthetic Chromosome Rearrangement and Modification by LoxP-mediated Evolution) is a diversity generator built into the Sc2.0 genome design. A loxPsym site is placed 3 bp downstream of the stop codon of every non-essential gene. loxPsym is a symmetrical variant of loxP: its 8 bp spacer is palindromic, so Cre recombinase has no orientation preference, and recombination between two sites produces deletion, inversion, duplication or translocation with roughly equal probability depending on the relative orientation and position of the pair.

The consequences of symmetry are the design's whole point. An asymmetric loxP array gives only deletions between direct repeats and inversions between inverted repeats — a fixed, predictable operation. A symmetric array gives all four operations at every site pair, so a single induction samples a combinatorial space of structural variants. With $n$ loxPsym sites on a chromosome, the number of reachable single-recombination outcomes is $O(n^2)$, and iterated induction compounds it.

Induction is by a Cre fusion that is inactive until triggered:

| System | Trigger | Property |
|---|---|---|
| Cre-EBD (oestrogen binding domain) | β-oestradiol | standard Sc2.0 system; tight but leaky at high expression |
| L-SCRaMbLE (bioRxiv 10.1101/2022.12.12.519280) | red light, via a photosensitive cofactor | fast on/off, dose-controllable, no chemical carryover |
| Cre under a tightly repressed promoter | inducer | simplest; leak causes rearrangement during propagation |

Leak is the practical constraint. A strain whose Cre leaks rearranges during routine growth, so the "unrearranged" reference strain drifts, and comparisons against it are invalid. Tight control is a prerequisite for using SCRaMbLE as an experiment rather than as a source of noise.

## What SCRaMbLE is used for

**Minimization.** Deletions accumulate under selection for the retained function. The combination with CRISPR-mediated deletion has been used to trim a synthetic chromosome further than either method reaches alone, because SCRaMbLE samples deletions bounded by loxPsym sites while CRISPR deletes at arbitrary designed boundaries.

**Phenotype optimization.** Select SCRaMbLEd populations for a trait — thermotolerance, solvent tolerance, growth on an alternative carbon source, product titre — and the surviving genotypes carry rearrangements that confer it. This is directed evolution operating on genome architecture rather than on a single gene (Ch. 358). L-SCRaMbLE has been applied to optimize flux through heterologous pathways, where the relevant variation is relative gene copy number and ordering rather than coding sequence.

**Discovery.** The rearrangements that survive selection are hypotheses about which genes and dosages matter. SCRaMbLE has turned up biology that was not being looked for: a screen of SCRaMbLEd synthetic yeast genomes identified a role for ribosomal proteins in genetic code expansion (bioRxiv 10.1101/2025.08.31.673356), connecting genome architecture to noncanonical amino acid incorporation efficiency (Ch. 343) — a link that no targeted experiment would have proposed.

**Aneuploidy and ploidy studies.** SCRaMbLEing synthetic disomic strains (bioRxiv 10.1101/2022.09.01.506252) dissects which aneuploidy phenotypes follow from which chromosome content, and polyploid SCRaMbLE reveals how much rearrangement a genome tolerates when extra copies buffer loss.

## Making SCRaMbLE usable: selection and reporters

The yield problem: most SCRaMbLE products are neutral or deleterious, and the interesting ones are rare. Two solutions.

**Selection coupled to the trait.** Impose a condition only improved variants survive. This works when the trait is selectable and fails when it is not (titre of a non-essential product, for instance).

**Reporters for recombination itself.** ERICA (Elementary Random Integration Cassette; Swidah and Monti, bioRxiv 10.64898/2026.04.20.719597) is a loxPsym-flanked `URA3` cassette that integrates randomly and enables iterative selection, improving screening efficiency of SCRaMbLEd strains. The general pattern — place a counter-selectable marker between loxPsym sites so that recombination at that locus is detectable by loss of the marker — turns "did anything happen?" from a sequencing question into a plating question, which is what makes iterated rounds affordable.

**Iterative SCRaMbLE.** Repeated induction–selection cycles on synthetic genome modules and chromosomes (bioRxiv 10.1101/2024.12.06.627136) compound rearrangements beyond what one round reaches. Each round needs the marker state reset, which is why marker recycling and random-integration reporters are enabling rather than incidental.

## Analysing outcomes

SCRaMbLE products are structural variants, so short reads are the wrong instrument. Nanopore or PacBio whole-genome sequencing resolves complex rearrangements directly, including deletions on the scale of tens of kilobases.

```python
import pysam
from collections import defaultdict

def call_loxpsym_rearrangements(bam_path, loxpsym_positions, chrom,
                                min_mapq=20, flank=200):
    """Infer SCRaMbLE events from long-read alignments.

    loxpsym_positions: sorted list of designed loxPsym coordinates.
    Returns junctions between loxPsym sites supported by split reads,
    classified as deletion, inversion, duplication or translocation.
    """
    bam = pysam.AlignmentFile(bam_path, "rb")
    sites = list(loxpsym_positions)

    def nearest_site(pos):
        import bisect
        i = bisect.bisect_left(sites, pos)
        cands = [s for s in sites[max(0, i - 1):i + 2]]
        if not cands:
            return None
        best = min(cands, key=lambda s: abs(s - pos))
        return best if abs(best - pos) <= flank else None

    junctions = defaultdict(lambda: {"support": 0, "types": defaultdict(int)})
    for read in bam.fetch(chrom):
        if read.mapping_quality < min_mapq or read.is_secondary:
            continue
        sa = read.get_tag("SA") if read.has_tag("SA") else None
        if not sa:
            continue
        for seg in sa.rstrip(";").split(";"):
            rname, pos, strand, *_ = seg.split(",")
            pos = int(pos)
            a = nearest_site(read.reference_end)
            b = nearest_site(pos)
            if a is None or b is None:
                continue
            key = tuple(sorted((a, b)))
            junctions[key]["support"] += 1
            if rname != chrom:
                kind = "translocation"
            elif (strand == "-") != read.is_reverse:
                kind = "inversion"
            elif b > a:
                kind = "deletion"
            else:
                kind = "duplication"
            junctions[key]["types"][kind] += 1

    out = []
    for (a, b), v in junctions.items():
        kind = max(v["types"], key=v["types"].get)
        out.append(dict(site_a=a, site_b=b, span_bp=b - a,
                        support=v["support"], call=kind))
    return sorted(out, key=lambda d: -d["support"])
```

The `nearest_site` constraint is the diagnostic that distinguishes designed rearrangement from spontaneous structural variation: a junction whose breakpoints both sit at designed loxPsym sites is a Cre product, and one that does not is something else — a recombination event at a native repeat, or a genuine mutation. Reporting the fraction of junctions that are loxPsym-anchored is the honest quality metric for a SCRaMbLE experiment.

Copy-number estimation complements junction calling, because duplications and segmental amplifications dominate some selected phenotypes:

```python
import numpy as np

def segment_copy_number(depth_per_base, loxpsym_positions, ploidy=1):
    """Median-normalized copy number of each inter-loxPsym segment."""
    d = np.asarray(depth_per_base, float)
    baseline = np.median(d[d > 0])
    bounds = [0] + list(loxpsym_positions) + [len(d)]
    out = []
    for a, b in zip(bounds, bounds[1:]):
        if b - a < 50:
            continue
        cn = ploidy * np.median(d[a:b]) / baseline
        out.append(dict(start=a, end=b, copy_number=round(float(cn), 2),
                        call=("lost" if cn < 0.25 else
                              "amplified" if cn > 1.6 else "retained")))
    return out
```

## Limits and costs

**Site density is a fitness cost.** Every loxPsym site is an insertion into a 3′ region, and the bug class of loxPsym sites in essential-gene UTRs (Ch. 319) is a direct consequence of high density. Restricting site density is a design recommendation that emerged from the consortium's experience, and it trades reachable diversity for baseline fitness.

**Essential genes bound the deletion landscape.** SCRaMbLE cannot delete a segment containing an essential gene, so the reachable minimal genome is bounded by essential-gene distribution rather than by the recombination system. Relocating essential genes to a neochromosome lifts that bound and substantially expands the deletion landscape (Ch. 312, Ch. 319), which is the clearest example of an architectural change that increases what an embedded evolution operator can reach.

**Unpredictability is the point and the problem.** SCRaMbLE generates variants nobody designed, which is its value for discovery and its liability for engineering: a SCRaMbLEd production strain's genome must be resequenced and re-validated, and its rearrangements may be unstable if they left repeated loxPsym sites in recombinogenic configurations. A strain intended for long-term use is usually "locked" by removing or inactivating Cre after the desired rearrangement is fixed.

**Selection is the bottleneck, not diversity.** The reachable space is large; the screen is small. Published campaigns are limited by how many SCRaMbLEd colonies can be phenotyped, which is why coupling to growth-based selection and to sequencing-based pooled readouts is where the methodological effort goes.

## Beyond loxPsym

The same principle — embed a recombination substrate and an inducible recombinase — generalizes. Dre–*rox* provides a second orthogonal system, used on the tRNA neochromosome so that it can be rearranged independently of the loxPsym genome. Serine integrases (Ch. 428, Ch. 329) give unidirectional, orthogonal operations suited to defined edits rather than random diversification. The design choice between them is exactly the choice between search and specification: symmetric, bidirectional sites for exploring a space, unidirectional orthogonal sites for executing a plan.
