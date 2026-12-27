# Chapter 428 - Large-Scale and Structural Editing

- [The enzyme classes](#the-enzyme-classes)
- [Computational target-site selection](#computational-target-site-selection)
- [Verification sequencing: the part that is routinely underdone](#verification-sequencing-the-part-that-is-routinely-underdone)
- [What limits the modality](#what-limits-the-modality)

Nucleases, base editors and prime editors write between one and a few dozen bases. Inserting a kilobase-scale cargo, replacing an exon, or deleting a megabase requires a different class of machinery: enzymes that perform strand exchange rather than template-directed synthesis. The computational problems are correspondingly different — target-site selection is a search over a genome for a motif the enzyme recognizes, and verification is a structural-variant calling problem rather than an amplicon problem.

## The enzyme classes

**Serine integrases** (Bxb1, phiC31, TP901-1, phiBT1 and the wider large serine recombinase family) catalyse unidirectional recombination between two ~40-50 bp sites, *attB* and *attP*, producing *attL* and *attR* with no requirement for host factors and no energy cofactor. The reaction does not reverse by itself: excision from *attL*/*attR* requires the phage's recombination directionality factor supplied in trans, which is both why the integration is stable and why the same enzyme pair serves as a switch when the directionality factor is put under control (Ch. 329). Cargo size is effectively unlimited — multi-kilobase and even >100 kb insertions are documented. Each enzyme recognizes its own *att* pair, so multiplexed use requires verified non-cross-reacting sets; varying the central dinucleotide of one enzyme's *att* core yields further orthogonal pairs within a single enzyme's specificity, at reduced efficiency for some variants. The constraint is that the genome must contain an *att* site, which it does not, so one must be installed first. This is the reason integrases pair naturally with prime editing. The installed site also persists: *attL* and *attR* sit between payload and genome, act as weak transcriptional elements in their own right, and are recombination substrates wherever the same pair occurs more than once in a genome.

**Tyrosine recombinases** (Cre/*lox*, Flp/*FRT*) are bidirectional, so the insertion reaction is reversible and excision competes. They are the workhorses of conditional mouse genetics and a poor choice for one-shot insertion. Engineered variants with altered site specificity (Brec1, evolved Cre variants targeting HIV LTRs) exist and are directed-evolution products.

**Transposases.** PiggyBac and Sleeping Beauty insert at TTAA or TA respectively, effectively semi-randomly; fusing them to dCas9 biases but does not restrict insertion. CRISPR-associated transposases (CAST systems — Tn7-like transposons recruited by Cas12k or Cas6/Cas7/Cas8 complexes) are genuinely RNA-guided and insert at a fixed distance downstream of the target, but efficiency in human cells has been low and off-target insertion substantial, in contrast to high efficiency in bacteria.

**Bridge recombinases.** IS110-family insertion sequences encode a non-coding bridge RNA with two independently programmable loops: one binds the donor sequence, one binds the target. Both are reprogrammable, which makes the system the first recombinase whose *target and donor specificity are both specified by a nucleic-acid guide*, enabling programmable insertion, excision and inversion. Demonstrated efficiencies in human cells remain well below what prime-editing-assisted integration achieves, and the technology is early; its significance is architectural — recombination with the programmability of CRISPR.

**Prime-editing-assisted integration.** PASTE (prime editing + Bxb1 integrase) and twinPE-based schemes use prime editing to write a ~46 bp *attB* site at a chosen genomic location, then supply an *attP*-containing donor and integrase to insert cargo. This decomposes the problem: prime editing provides programmable targeting at base resolution, the integrase provides unlimited cargo size and unidirectional ligation. Reported insertion efficiencies in cell lines span a wide range and fall substantially in primary cells, as prime editing does generally (Ch. 426).

**Paired-nuclease deletion.** Two cuts flanking a region, repaired by end joining, delete the intervening sequence. Simple and widely used; the cost is a high rate of unintended outcomes — inversions of the intervening segment at comparable frequency to deletion, partial deletions, and the large-scale lesions of Ch. 488 at each cut independently.

## Computational target-site selection

The selection problem differs by mechanism.

**For integrase-based insertion**, the choice is where to put the *att* site, which is a safe-harbour problem. Criteria: distance from any annotated TSS, from cancer-associated genes and from miRNA genes, absence of enhancer marks in the relevant cell type, topologically associating domain (Ch. 3) context such that the cargo's promoter is insulated from neighbouring genes and vice versa, and sustained expression of the cargo at that position. The curated loci — AAVS1/*PPP1R12C* intron 1, *CCR5*, *CLYBL* intron 2, the human *ROSA26*-like locus, and *Rosa26* and *H11* in mouse — were chosen empirically rather than computationally, and genome-wide searches for additional sites apply those criteria as filters. The search is cheap; the validation is not, because sustained expression must be measured over passage and differentiation. None of the curated loci is silencing-free: payload expression at AAVS1 declines over weeks in some lines and differentiation states, which is a property of the payload, its promoter and the cell state as much as of the locus (Ch. 349).

```python
def safe_harbour_filter(sites, annot, chromatin, cancer_genes, tad_map):
    """Filter candidate integration sites against standard safe-harbour criteria."""
    keep = []
    for s in sites:
        if annot.distance_to_nearest_tss(s) < 50_000:            continue
        if annot.distance_to_nearest_gene(s) < 50_000:           continue
        if annot.nearest_gene(s, k=10) & cancer_genes:           continue
        if annot.in_ultraconserved(s) or annot.in_lncrna(s):     continue
        if chromatin.h3k27ac(s) > chromatin.q(0.90):             continue   # active enhancer
        if annot.distance_to_centromere(s) < 300_000:            continue
        if annot.distance_to_telomere(s) < 300_000:              continue
        tad = tad_map.containing(s)
        if tad is None or tad.n_expressed_genes > 5:             continue
        keep.append({"site": s, "tad": tad.id,
                     "nearest_gene_kb": annot.distance_to_nearest_gene(s) / 1e3})
    return keep
```

**For bridge recombinases and CASTs**, the target is specified by the guide, so site selection is an off-target problem in the ordinary sense (Ch. 420) with the enzyme's own PAM-equivalent and guide-length constraints, plus the additional complication that insertion off-targets are structural and therefore undetectable by amplicon sequencing of the intended site.

**For paired-cut deletion**, the search is over pairs of guides flanking the region. Both must be efficient and specific individually, the inter-cut distance affects deletion efficiency (shorter is better, with a steep fall-off above a few kilobases), and the pair must not create a strong microhomology that biases toward inversion.

```python
from itertools import product

def design_deletion(left_window, right_window, genome, max_pairs=20):
    """Rank guide pairs for a defined deletion."""
    L = genome.guides_in(left_window)
    R = genome.guides_in(right_window)
    pairs = []
    for a, b in product(L, R):
        d = abs(b.cut - a.cut)
        if d < 100:                                          # too close: single lesion
            continue
        pairs.append({
            "left": a.guide, "right": b.guide, "span": d,
            # individual quality
            "act": min(predict_activity(a), predict_activity(b)),
            "burden": max(genome.count_sites(a.guide, 3), genome.count_sites(b.guide, 3)),
            # junction microhomology: long MH at the junction favours clean deletion,
            # but shared flanking repeats also favour inversion of the segment
            "junction_mh": longest_common_prefix(
                genome.seq(a.cut, a.cut + 20), genome.seq(b.cut, b.cut + 20)),
            "span_penalty": d / 1000.0,
        })
    return sorted(pairs, key=lambda p: -(p["act"] - 0.001 * p["burden"] - 0.05 * p["span_penalty"]))[:max_pairs]

def longest_common_prefix(a: str, b: str) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n
```

## Verification sequencing: the part that is routinely underdone

An insertion or a large deletion cannot be verified by amplicon sequencing across the intended junction, because that assay is blind to every failure mode that matters: insertion at an off-target site, tandem multi-copy insertion, partial cargo insertion, concatemer formation, vector backbone carry-over, inversion of the intervening segment, and chromosomal rearrangement initiated at the cut. The amplicon is positive whenever one allele is correct.

The verification stack, in increasing cost and completeness:

1. **Junction PCR at both ends** plus an internal cargo amplicon, with primers placed so that a tandem insertion gives a distinguishable product. Catches gross mis-assembly at the intended site, nothing else.
2. **Long-read sequencing of the locus** (targeted enrichment by Cas9-mediated cleavage followed by nanopore, or adaptive sampling — Ch. 25). A read spanning the whole insertion resolves copy number, orientation and backbone carry-over in one observation. This is the minimum for a cell line intended for further work.
3. **Whole-genome long-read sequencing** of clonal derivatives. Detects off-target insertion genome-wide and the structural lesions at the intended site. The only assay that supports a negative claim, and the sensitivity of that claim is bounded by the number of clones sequenced and the clonal fraction, not by coverage.
4. **Orthogonal insertion-site mapping** — LAM-PCR, S-EPTS/LM-PCR, or UDiTaS for nuclease-induced structural outcomes — which enriches for integration junctions and so reaches lower clonal frequencies than WGS at the same cost.

```nextflow
// Targeted long-read verification of an engineered locus.
process cas9_enrich {
    input:  tuple val(sample), path(hmw_dna), path(guides)
    output: tuple val(sample), path("${sample}.enriched.fastq.gz")
    script:
    """
    # Dephosphorylate ends, cleave at flanking guides, ligate adapters to new ends.
    nanopore_cas9_enrichment.sh --dna ${hmw_dna} --guides ${guides} \\
        --out ${sample}.enriched.fastq.gz
    """
}

process map_and_call_sv {
    input:  tuple val(sample), path(reads), path(ref), path(cargo)
    output: tuple val(sample), path("${sample}.sv.vcf"), path("${sample}.cargo.tsv")
    script:
    """
    cat ${ref} ${cargo} > combined.fa            # cargo as an extra contig
    minimap2 -ax map-ont -t ${task.cpus} combined.fa ${reads} \\
      | samtools sort -o ${sample}.bam && samtools index ${sample}.bam
    sniffles --input ${sample}.bam --reference combined.fa --vcf ${sample}.sv.vcf
    # Per-read cargo copy number and orientation from split-alignment structure.
    cargo_structure.py --bam ${sample}.bam --cargo-contig cargo \\
        --out ${sample}.cargo.tsv
    """
}
```

Adding the cargo as an extra contig in the alignment reference is the detail that makes the analysis tractable: split alignments between the genome and the cargo contig *are* the junctions, and their multiplicity per read gives copy number without assembly.

## What limits the modality

Efficiency in primary cells and *in vivo* is the binding constraint, as for prime editing. Cargo size interacts with delivery: a multi-kilobase donor cannot be packaged in AAV with the editor, so programmes combine modalities (mRNA/RNP editor plus AAV donor, or dual AAV), and each combination has its own dose and immunogenicity profile (Ch. 430). And the verification burden scales with cargo size and with the clinical stakes — for a therapeutic insertion the structural-variant analysis is a larger computational undertaking than the design was, and it is the part that determines whether the programme's safety claim is supportable (Ch. 488).
