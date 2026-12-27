# Chapter 2 - Genome Architecture

- [Chromosomes and coordinates](#chromosomes-and-coordinates)
- [The gene](#the-gene)
- [Non-coding sequence](#non-coding-sequence)
- [Ploidy, phase and the limits of a linear reference](#ploidy-phase-and-the-limits-of-a-linear-reference)
- [What an ML practitioner should take from this](#what-an-ml-practitioner-should-take-from-this)

## Chromosomes and coordinates

The human nuclear genome is partitioned into 22 autosomes plus X and Y, present in two copies per somatic cell. Each chromosome is one linear DNA duplex, from roughly 45 Mb (chr21) to 250 Mb (chr1). The telomere-to-telomere reference T2T-CHM13 is 3.05 Gb of nuclear sequence and adds approximately 200 Mb that the prior GRCh38 reference lacked, concentrated in centromeric satellite arrays, segmental duplications and the ribosomal DNA arrays (Nurk et al., *Science* 2022; preprint figures: 238 Mb non-syntenic, of which 182 Mb novel, including ~68 Mb of segmental duplication, ~180 Mb of centromeric satellite and ~10 Mb of rDNA). Mitochondria carry a separate 16,569 bp circular genome at high copy number per cell, which is why mitochondrial variants have allele fractions rather than genotypes (heteroplasmy).

Practically, a genomic position is a triple: assembly, chromosome, offset. The assembly is not optional metadata — GRCh37, GRCh38 and T2T-CHM13 coordinates differ, and silently mixing them is among the most common sources of error in real pipelines. Two conventions coexist and are routinely confused: BED is 0-based half-open, while GFF3, VCF and SAM are 1-based inclusive (Ch. 27). An interval also carries a strand, because genes are directional (Ch. 1).

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Interval:
    """0-based half-open, BED semantics."""
    chrom: str
    start: int
    end: int
    strand: str = "+"

    def __len__(self) -> int:
        return self.end - self.start

    def overlaps(self, other: "Interval") -> bool:
        return (self.chrom == other.chrom
                and self.start < other.end and other.start < self.end)

    def to_gff(self) -> tuple[str, int, int, str]:
        """1-based inclusive."""
        return self.chrom, self.start + 1, self.end, self.strand
```

## The gene

A protein-coding gene in a eukaryote is a transcription unit, not a contiguous coding sequence. Reading 5′→3′ on the sense strand: a promoter region, the transcription start site, a 5′ untranslated region, then alternating exons and introns, with the coding sequence beginning at a start codon somewhere in the first or a later exon and ending at a stop codon, followed by a 3′ UTR and a polyadenylation site.

- **Exons** are retained in the mature mRNA; **introns** are excised by the spliceosome (Ch. 4). Human introns are typically 1-10 kb and can exceed 1 Mb; exons average around 150 bp. Intron content dominates: the median protein-coding gene spans tens of kilobases to encode a few hundred codons.
- **UTRs** are transcribed and spliced but not translated. The 5′ UTR controls initiation efficiency and can contain upstream ORFs that suppress the main one; the 3′ UTR carries microRNA binding sites, RNA-binding-protein motifs and polyadenylation signals, so it governs transcript stability and localization. A model of expression that uses only coding sequence discards most of the regulatory payload in the transcript.
- **Alternative isoforms** mean a locus has a set of transcripts, not one. Reference annotations (GENCODE for human and mouse, RefSeq, Ensembl) assign each a stable identifier and a support level; roughly 20,000 human protein-coding genes expand to six figures of annotated transcripts, most weakly supported. Choosing which isoform is "the" gene model is an annotation decision that propagates into every quantification result (Ch. 57).

Gene density is uneven. Gene-rich, GC-rich, early-replicating regions alternate with gene-poor AT-rich regions on a megabase scale — the isochore structure — and this correlates with chromatin compartment (Ch. 3), mutation rate and recombination rate, which makes genomic position a confounder in essentially every genome-wide analysis.

## Non-coding sequence

Protein-coding exons are about 1.5% of the human genome. The common claim that 98% is non-coding is arithmetically right and rhetorically misleading, because "non-coding" is not "non-functional" and is also not "all functional." The breakdown is roughly:

**Regulatory DNA.** Promoters, enhancers, silencers and insulators (Ch. 3). ENCODE's candidate cis-regulatory element registry annotates on the order of a million candidate elements in the human genome, covering several percent of it. Candidate status is a biochemical signature — accessibility, histone marks, transcription-factor occupancy — not a demonstration of function, and the gap between biochemical activity and phenotypic consequence is the central methodological dispute in the field. Comparative genomics gives an independent estimate: mammalian sequence constraint covers roughly 5-10% of the genome depending on method and alignment depth, with Zoonomia-scale alignments pushing resolution to single bases (Ch. 95).

**Repeats and transposable elements.** Around half the human genome is recognizably derived from transposable elements by RepeatMasker-style annotation, and more by sensitive structure-aware methods, since ancient copies decay past recognition. The major classes:

| Class | Mechanism | Human content |
|---|---|---|
| LINE-1 (L1) | autonomous retrotransposon, target-primed reverse transcription | ~17% of the genome, ~500,000 copies, ~100 retrotransposition-competent |
| Alu (SINE) | non-autonomous, parasitizes L1 machinery, ~300 bp | ~10% of the genome, >1 million copies |
| SVA | composite, hominid-specific, active | ~0.2%, a few thousand copies |
| LTR / endogenous retroviruses | reverse transcription via an RNA intermediate, long terminal repeats | ~8% |
| DNA transposons | cut-and-paste; no autonomous human copies remain active | ~3% |

Transposable elements are not inert. They supply a large share of transcription-factor binding sites and have been repeatedly co-opted into regulatory elements and coding exons (exaptation); they drive non-allelic homologous recombination, and therefore structural variation (Ch. 42); active L1 and Alu insertions cause Mendelian disease and contribute somatic mutation in tumours (Ch. 49); and their presence in near-identical copies at high multiplicity is the direct cause of multi-mapping reads (Ch. 23) and of assembly ambiguity (Ch. 24).

**Satellite arrays and structural regions.** Tandem repeats of short units, arrayed into megabase blocks at centromeres (alpha satellite, 171 bp monomer, organized into higher-order repeats) and in pericentromeric and subtelomeric regions. These were absent from GRCh38 and are the bulk of what T2T added. Short tandem repeats and variable-number tandem repeats are scattered genome-wide, mutate orders of magnitude faster than point positions, and underlie repeat-expansion disorders (Ch. 44).

**Pseudogenes.** Gene copies that no longer produce functional protein. *Processed* pseudogenes arise by reverse transcription of an mRNA and reinsertion — they lack introns and carry a poly-A tract, and are the residue of L1 activity acting in trans. *Unprocessed* pseudogenes arise by duplication followed by degeneration. GENCODE annotates roughly 15,000 human pseudogenes, comparable in count to protein-coding genes. Some are transcribed and regulatory. Operationally they are a persistent nuisance: a processed pseudogene is a near-identical copy of a real transcript's exons at a different locus, so reads from the parent gene mismap to the pseudogene and vice versa, producing false variants in clinically relevant genes and spurious expression.

**Segmental duplications.** Blocks of >1 kb at >90% identity, covering roughly 5-7% of the human genome and strongly enriched pericentromerically and subtelomerically. They are the substrate for recurrent genomic disorders, they contain some of the most medically important and least tractable loci (the *SMN1*/*SMN2* pair, *CYP2D6*, *PMS2*, the *HLA* region's diversity), and they are precisely the regions where short-read calling fails and where a pangenome graph reference changes the answer (Ch. 35, Ch. 47).

**Telomeres.** Tandem `TTAGGG` repeats, several kilobases in human, bound by the shelterin complex, which prevents chromosome ends from being processed as double-strand breaks. They shorten each division in somatic cells because of the end-replication problem, and are maintained by telomerase in germline, stem and most cancer cells. Telomere length is measurable from long reads and from k-mer content, and is used as a cell-ageing readout.

**Centromeres.** The attachment point for the spindle. Human centromere identity is epigenetic, specified by nucleosomes containing the histone H3 variant CENP-A rather than by a consensus sequence — the alpha satellite array is permissive, not determinative. The arrays are highly variable in length between individuals and evolve rapidly, which is why they resisted assembly until HiFi plus ultralong ONT data (Ch. 29) and why centromeric variation is still largely uncatalogued.

**rDNA.** Ribosomal RNA genes in tandem arrays on the acrocentric short arms of chromosomes 13, 14, 15, 21 and 22, in hundreds of copies with copy number varying several-fold between individuals. Essential, highly transcribed, and absent from pre-T2T references.

## Ploidy, phase and the limits of a linear reference

A diploid genome is two haplotypes. A linear reference collapses them, and variant calls against it are per-position genotypes with no information about which alleles are on the same molecule. For anything where cis/trans matters — compound heterozygosity in recessive disease, allele-specific expression, haplotype-aware editing design — phase has to be recovered separately, by read-backed or statistical phasing (Ch. 46) or by assembling the haplotypes directly (Ch. 30).

The linear reference also imposes **reference bias**: reads carrying non-reference alleles align worse, so non-reference alleles are systematically under-called, with the effect concentrated in exactly the polymorphic and repetitive regions that matter most. This is the structural argument for pangenome graph references (Ch. 34-36), and the measured reduction in reference bias is the main empirical case for adopting them.

## What an ML practitioner should take from this

Three consequences recur throughout the book.

First, **the genome is not i.i.d. sequence**. It contains high-copy near-identical repeats, segmental duplications and paralogous gene families. Any random train/test split over genomic windows or over gene sequences puts near-copies on both sides, and the resulting benchmark measures memorization of homology (Ch. 14). Chromosome-level or clustered holdouts are the minimum defensible protocol.

Second, **functional elements are sparse, unevenly distributed and correlated with position**. GC content, replication timing, recombination rate, gene density and chromatin state covary, so a model can score well by learning compositional background rather than mechanism — a failure mode that has been demonstrated directly for genomic foundation models evaluated against k-mer-frequency baselines (Ch. 10).

Third, **the scale range is wide**. Promoter-proximal regulation operates over hundreds of base pairs, enhancer-promoter contacts over hundreds of kilobases, and chromatin compartments over megabases. A model's receptive field determines which of these it can represent at all, which is why long-context architecture is a first-class concern rather than an optimization (Ch. 16).
