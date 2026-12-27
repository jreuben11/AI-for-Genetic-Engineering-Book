# Chapter 319 - Building Synthetic Chromosomes

- [The Sc2.0 programme](#the-sc20-programme)
- [Assembly strategy](#assembly-strategy)
- [The debugging cycle](#the-debugging-cycle)
- [Debugging with combinatorial genetic interactions](#debugging-with-combinatorial-genetic-interactions)
- [Neochromosomes](#neochromosomes)
- [Assembly limits the consortium documented](#assembly-limits-the-consortium-documented)
- [Mammalian and human synthetic chromosomes](#mammalian-and-human-synthetic-chromosomes)

## The Sc2.0 programme

Sc2.0 is the international consortium rewriting the *Saccharomyces cerevisiae* genome. Its design scheme, applied uniformly across chromosomes, is: remove repetitive DNA including subtelomeric repeats and transposons, streamline intergenic regions, relocate all tRNA genes to a dedicated neochromosome, reassign the `TAG` stop codon to `TAA`, insert loxPsym recombination sites downstream of non-essential genes to enable SCRaMbLE (Ch. 320), and embed PCRtags — synonymous recodings that let a PCR distinguish synthetic from wild-type sequence — as tracking markers during stepwise replacement.

Status as of the 2026 literature (Pretorius, *Yeast* 2026, 43(4):143–158): functional synthetic versions of all sixteen native chromosomes have been delivered, and six full synthetic chromosomes plus one synthetic chromosome arm have been combined into a single strain, roughly one-third of the haploid genome. The programme's first milestone was synIXR and semi-synVIL in 2011. The tRNA neochromosome (Schindler et al., 2023) is approximately 190 kb, uses Dre–*rox* sites as a recombination system orthogonal to the loxPsym sites in the rest of the genome, and had its introns removed to reduce complexity. Its tRNA array imposed a transcriptional burden severe enough to prompt spontaneous ploidy doubling — an unintended phenotype that is itself informative about tRNA gene dosage.

Consolidating all sixteen into one cell is the stated next grand challenge, pursued by hierarchical mating and by chromoduction (transfer of a whole chromosome between cells). The gap between "all sixteen exist" and "all sixteen in one cell" is the programme's central technical fact, and the reason it exists is that fitness defects compound: a chromosome that is individually viable can be lethal in combination with another through a synthetic interaction neither design anticipated.

## Assembly strategy

Chromosome construction proceeds bottom-up with *in vivo* replacement rather than *ex vivo* assembly of a whole chromosome.

1. **Building blocks.** 750 bp to 3 kb synthetic fragments, verified (Ch. 317).
2. **Minichunks.** 10–50 kb assembled from building blocks, usually in yeast by homologous recombination, carrying a selectable marker and homology to the target region.
3. **Stepwise replacement (SwAP-In).** Transform a minichunk, select for the marker, and the native segment is replaced by homologous recombination. Markers alternate (`URA3`/`LEU2`) so successive rounds can select and counter-select. PCRtags confirm which segments are synthetic.
4. **Consolidation.** Combine chromosomes between strains by mating and meiotic recombination, or by chromoduction.

The method's property that makes it work at chromosome scale is that it never requires the whole chromosome to exist outside a cell. Its property that makes it slow is that each round is a transformation plus selection plus verification, so a 1 Mb chromosome is tens of rounds.

A recent alternative reduces the round count substantially. Synonymous recoding of a chromosome to make its sequence distinguishable has been used to enable single-transformation assembly of yeast chromosomes carrying over 13,000 substitutions (bioRxiv 10.64898/2026.12.14.773977), with subsequent testing of the assembled chromosome — the recoding serving both as the design payload and as the mechanism that makes one-step assembly tractable.

## The debugging cycle

A synthetic chromosome's first assembled version is usually less fit than wild type. The cycle is: detect the defect, localize it, identify the causal design feature, repair it, and feed the finding back into the design rules.

**Detection.** Growth rate in several conditions, morphology, ploidy stability, and a transcriptome. The tRNA neochromosome's spontaneous ploidy doubling is the kind of phenotype that only a karyotype check finds.

**Localization.** Two complementary methods:

- *Segment swapping.* Replace synthetic segments with wild-type counterparts, or the reverse, and bisect until the defect localizes. PCRtags make the resulting strains genotypable by PCR. This is exact and slow.
- *CRISPR-based bug mapping.* The d-BUGS approach uses CRISPR to generate targeted wild-type/synthetic exchanges at candidate positions in parallel, converting a bisection search into a pooled screen. It has been used to trace defects to specific features, including loxPsym sites in the untranslated regions of essential genes.

**Identified bug classes**, which are the transferable result of the programme:

| Bug class | Mechanism | Design rule it produced |
|---|---|---|
| loxPsym in the 3′ UTR of an essential gene | disrupts transcript 3′ end formation or stability | keep recombination sites out of UTRs; verify UTR annotation |
| tRNA gene relocation | removes replication-fork barriers and recombination features from native context; changes dosage | relocate as a set with its own regulatory context; expect burden |
| Intron removal | some introns are functional (autoregulation, splicing-dependent expression) | retain introns in ribosomal protein genes unless tested |
| Repeat and subtelomere removal | removes adaptive recombination substrate | accept reduced adaptability as a design choice |
| Stop-codon swap | changes read-through and 3′ UTR context for some genes | check for read-through-dependent isoforms |
| Streamlined intergenic region | removes unannotated regulatory elements | preserve a minimum intergenic length; check for nearby TF sites |

**Chromosome repair.** Because a defect's causal feature is a designed change, repair means restoring the wild-type sequence at that feature while retaining the rest of the design. This requires that the design be *reversible at feature granularity*, which is why the markers and tags are part of the design rather than part of the process.

## Debugging with combinatorial genetic interactions

Combining debugged chromosomes exposes interactions invisible in any single chromosome: two individually tolerated changes that are jointly lethal or jointly costly. The consortium's consolidation work (bioRxiv 10.1101/2022.04.11.486913) established that these combinatorial interactions exist and must be mapped, not assumed absent. Laboratory evolution and polyploid SCRaMbLE (bioRxiv 10.1101/2022.07.22.501046) have been used to probe how plastic the genome is in the face of synthetic chromosome defects and rearrangements, with the finding that some defects are compensated by rearrangement rather than by reversion — the genome routes around the design rather than undoing it.

Practical consequence for anyone combining synthetic regions: budget for a debugging phase proportional to the *product* of the number of regions, not their sum, and assemble in an order that keeps the intermediate strains viable, which is why consolidation proceeds by hierarchical mating rather than by one-shot combination.

## Neochromosomes

A neochromosome is a designed chromosome with no wild-type counterpart. It needs a centromere, two telomeres, an origin complement sufficient for replication in S phase, and a payload. Three realized or proposed uses:

- **Function relocation.** The tRNA neochromosome carries the genome's tRNA complement, removing those genes from their native loci so the native chromosomes can be minimized and so tRNA dosage becomes an engineerable variable.
- **Essential-gene relocation.** Moving all essential genes off a chromosome allows that chromosome to be minimized past what deletion-refractory regions otherwise permit. A neo-chromosome III (Swidah and Monti, bioRxiv 10.64898/2026.04.20.719597) carrying all 14 essential genes relocated from synthetic chromosome III, with expression refactored using orthogonal promoter–terminator pairs from *S. paradoxus* and *S. eubayanus*, restored viability in essential-gene deletion libraries, was stable over 100 generations in both linear and circular forms with a near wild-type phenotype, and made previously inaccessible regions deletable by SCRaMbLE with rearrangements confirmed by nanopore sequencing, including deletions of up to ~40 kb (Ch. 312, Ch. 320).
- **Pan-genome neochromosomes.** Assembling sequences drawn from many strains onto one designed chromosome, so that the strain-specific gene content of a species becomes available in one genetic background. This turns pan-genome variation from a comparative-genomics observation into a constructible object.

Design constraints specific to neochromosomes:

```python
def neochromosome_design_check(features, length_kb, centromere, telomeres,
                               origins, min_origin_spacing_kb=40,
                               max_origin_spacing_kb=100):
    """Replication and segregation feasibility of a designed chromosome."""
    problems = []
    if centromere is None:
        problems.append("no centromere: will not segregate mitotically")
    if len(telomeres) != 2 and not features.get("circular"):
        problems.append("linear chromosome needs exactly two telomeres")

    pos = sorted(origins)
    gaps = [(b - a) / 1000.0 for a, b in zip(pos, pos[1:])]
    ends = [pos[0] / 1000.0, (length_kb * 1000 - pos[-1]) / 1000.0]
    for g in gaps + ends:
        if g > max_origin_spacing_kb:
            problems.append(f"replication gap {g:.0f} kb exceeds fork capacity")
    for g in gaps:
        if g < min_origin_spacing_kb:
            problems.append(f"origins {g:.0f} kb apart: interference likely")

    if length_kb < 100:
        problems.append("short chromosomes segregate poorly; add inert spacer")
    return problems
```

The short-chromosome problem is real and counterintuitive: below roughly 100 kb, yeast chromosomes mis-segregate at elevated rates, so a small neochromosome needs inert filler to reach a size that the spindle handles reliably. The tRNA neochromosome's ~190 kb is in a range where this is not limiting.

## Assembly limits the consortium documented

Three limits, each with a mechanism:

**Repeat compaction.** Large repeat arrays — rDNA, satellite-like regions, tandem gene families — cannot be assembled faithfully by homology-based methods, because the assembly machinery cannot distinguish copies. The programme's approach is precise compaction: design a defined, reduced copy number with sequence-divergent units so each copy is unique and assembly is deterministic. This succeeds at the cost of changing copy number, which for rDNA changes ribosome biogenesis capacity.

**Marker exhaustion.** Stepwise replacement consumes selectable markers. With a handful of auxotrophic markers and alternating counter-selection, the number of rounds is bounded, which is why minichunk size is pushed upward and why marker recycling (Cre-mediated excision, counter-selectable markers like `URA3` with 5-FOA) is mandatory rather than optional.

**Fitness floor during assembly.** Intermediates must be viable. A design whose final form is fit but whose intermediates are not cannot be built by stepwise replacement in the order chosen, which constrains the assembly order by the fitness landscape rather than by convenience.

## Mammalian and human synthetic chromosomes

Beyond yeast, the equivalent object is a human artificial chromosome (HAC): a construct carrying a functional centromere (built from alpha-satellite higher-order repeat arrays), telomeres, and origins, maintained episomally at low copy number. The difficulties are different in kind: mammalian centromere function is substantially epigenetic rather than sequence-determined, so a synthetic centromere's establishment is probabilistic; the required alpha-satellite arrays are megabase-scale and highly repetitive, making them the hardest possible assembly substrate; and maintenance over cell divisions in differentiated or primary cells is unreliable. These are the constraints the Synthetic Human Genome programme confronts (Ch. 321).
