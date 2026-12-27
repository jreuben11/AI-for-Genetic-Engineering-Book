# Chapter 42 - Structural Variants

- [Classes, and the signatures they leave in reads](#classes-and-the-signatures-they-leave-in-reads)
- [Signature-based callers](#signature-based-callers)
  - [Sniffles2](#sniffles2)
  - [cuteSV, SVIM, and the rest](#cutesv-svim-and-the-rest)
  - [Severus: somatic SVs and the breakpoint graph](#severus-somatic-svs-and-the-breakpoint-graph)
- [Assembly-based discovery](#assembly-based-discovery)
- [Graph-based discovery](#graph-based-discovery)
- [Why SV benchmarking remains unsettled](#why-sv-benchmarking-remains-unsettled)
- [What is actually unresolved](#what-is-actually-unresolved)

## Classes, and the signatures they leave in reads

A structural variant is conventionally a genomic difference of at least 50 bp. The threshold is arbitrary and the convention matters only because it partitions tooling: below it, callers model base-level alignment (Ch. 38-40); above it, they model the *geometry* of how a read aligns, or fails to align, to the reference.

High-quality haplotype-resolved assemblies place the count at roughly 25,000-35,000 SVs per human individual (Liao et al., HPRC draft pangenome, 2023; Logsdon et al., 2025). For calibration against the benchmarks discussed below, the GIAB HG002-Q100 v1.1 benchmark contains 28,188 SVs of at least 50 bp in 2.76 Gb of confident regions, while the 2020 HG002-SV v0.6 benchmark contained 9,705 in 2.66 Gb.

Each class produces a characteristic signature, and knowing which signature a class produces is the whole of signature-based calling.

**Deletion.** If shorter than the read, an inline `D` operation in the CIGAR. If longer, a split alignment whose two segments are adjacent in the read but separated in the reference, plus a drop in read depth proportional to the lost copy. The depth signal is the only one available when the deletion exceeds the read length on both sides, which is why short-read deletion calling was always depth-plus-discordant-pairs.

**Insertion.** An inline `I` operation if the inserted sequence fits inside the read. If not, the read's end is soft-clipped at the breakpoint and the inserted sequence is only partially observed, with no depth change at all. Sniffles2 records clipped-read events as additional support for a large insertion specifically to recover events that no single read fully spans.

**Tandem duplication.** A split alignment in which the second query segment maps *upstream* of the first in reference coordinates, so the reference position goes backwards while the query position advances, accompanied by a depth increase. Interspersed duplications produce a split to a distant locus instead, and distinguishing the two is SVIM's stated contribution.

**Inversion.** A split alignment with a strand flip between adjacent query segments, producing a reciprocal pair of breakpoints. The common failure mode is that reads spanning only one junction report a shorter inversion than the true event, or report an inversion that is actually one junction of a composite allele.

**Translocation.** A split alignment to another chromosome. VCF represents this as a breakend (`BND`) record, which encodes an adjacency rather than an allele, so a translocation has no `REF`/`ALT` sequence to compare and is excluded from most benchmarking by construction.

**Mobile element insertion.** An insertion whose novel sequence matches a transposable element consensus: Alu at roughly 300 bp, LINE-1 at up to roughly 6 kb and usually 5'-truncated, SVA at roughly 2 kb, plus a poly-A tail and a target-site duplication flanking the insertion point. Short-read discovery relies on discordant pairs where one mate maps to a repeat consensus (MELT), or on more elaborate evidence integration (xTea, PALMER). Long reads turn the problem into annotation: the insertion is called by an ordinary SV caller and the inserted sequence is classified against RepeatMasker consensus sequences afterwards. This is the SV class where long reads most cleanly dominate, because the discriminating information is the inserted sequence itself.

**Complex rearrangements.** DUP-TRP/INV-DUP, chromothripsis, chromoplexy, breakage-fusion-bridge. These are not a separate mechanism of read signature but a separate problem of *representation*, discussed below.

## Signature-based callers

Every long-read SV caller in production use shares one skeleton: extract signatures from split alignments and inline CIGAR events, cluster signatures by type, position and length, genotype clusters against local depth, filter. They differ in the clustering and the filtering.

Extraction is the part that belongs in compiled code, since it touches every alignment record in the genome.

```rust
use rust_htslib::bam::{record::Cigar, record::Record};

#[derive(Debug, Clone, Copy)]
pub struct Seg {
    pub tid: i32,
    pub pos: i64,      // 0-based reference start
    pub end: i64,      // reference end, exclusive
    pub rev: bool,
    pub qstart: usize, // query start in ORIGINAL read orientation
    pub qend: usize,
    pub mapq: u8,
}

#[derive(Debug)]
pub enum Signature {
    Del { tid: i32, pos: i64, len: i64 },
    Ins { tid: i32, pos: i64, len: i64 },
    Dup { tid: i32, pos: i64, end: i64 },
    Inv { tid: i32, pos: i64, end: i64 },
    Bnd { tid_a: i32, pos_a: i64, tid_b: i32, pos_b: i64, rev_b: bool },
}

/// Reference span and leading/trailing clip lengths of a CIGAR string.
fn cigar_spans(ops: &[(u32, char)]) -> (i64, usize, usize, usize) {
    let (mut rlen, mut qlen) = (0i64, 0usize);
    let mut lead = 0usize;
    let mut trail = 0usize;
    let mut seen_aligned = false;
    for &(l, op) in ops {
        match op {
            'M' | '=' | 'X' => { rlen += l as i64; qlen += l as usize; seen_aligned = true; }
            'I' => { qlen += l as usize; seen_aligned = true; }
            'D' | 'N' => { rlen += l as i64; }
            'S' | 'H' => {
                if seen_aligned { trail += l as usize } else { lead += l as usize }
            }
            _ => {}
        }
    }
    (rlen, qlen, lead, trail)
}

fn parse_cigar(s: &str) -> Vec<(u32, char)> {
    let mut out = Vec::new();
    let mut n: u32 = 0;
    for c in s.bytes() {
        if c.is_ascii_digit() { n = n * 10 + (c - b'0') as u32; }
        else { out.push((n, c as char)); n = 0; }
    }
    out
}

/// Primary alignment plus every SA-tag supplementary alignment, with query
/// coordinates normalized to the original (forward) read orientation.
pub fn segments(rec: &Record, tid_of: &dyn Fn(&str) -> Option<i32>) -> Vec<Seg> {
    let mut segs = Vec::new();

    let ops: Vec<(u32, char)> = rec.cigar().iter().map(|c| match *c {
        Cigar::Match(l) => (l, 'M'),   Cigar::Equal(l)    => (l, '='),
        Cigar::Diff(l)  => (l, 'X'),   Cigar::Ins(l)      => (l, 'I'),
        Cigar::Del(l)   => (l, 'D'),   Cigar::RefSkip(l)  => (l, 'N'),
        Cigar::SoftClip(l) => (l, 'S'), Cigar::HardClip(l) => (l, 'H'),
        Cigar::Pad(l)   => (l, 'P'),
    }).collect();
    let (rlen, qlen, lead, trail) = cigar_spans(&ops);
    let rev = rec.is_reverse();
    let qs = if rev { trail } else { lead };   // forward-orientation query start
    segs.push(Seg { tid: rec.tid(), pos: rec.pos(), end: rec.pos() + rlen,
                    rev, qstart: qs, qend: qs + qlen, mapq: rec.mapq() });

    if let Ok(rust_htslib::bam::record::Aux::String(sa)) = rec.aux(b"SA") {
        for entry in sa.split(';').filter(|e| !e.is_empty()) {
            let f: Vec<&str> = entry.split(',').collect();
            if f.len() < 5 { continue; }
            let Some(t) = tid_of(f[0]) else { continue };
            let pos: i64 = f[1].parse::<i64>().unwrap_or(1) - 1;  // SA is 1-based
            let srev = f[2] == "-";
            let sops = parse_cigar(f[3]);
            let (srlen, sqlen, slead, strail) = cigar_spans(&sops);
            let sqs = if srev { strail } else { slead };
            segs.push(Seg { tid: t, pos, end: pos + srlen, rev: srev,
                            qstart: sqs, qend: sqs + sqlen,
                            mapq: f[4].parse().unwrap_or(0) });
        }
    }
    segs.sort_by_key(|s| s.qstart);
    segs
}

/// Signatures from adjacent segment pairs in query order.
pub fn split_signatures(segs: &[Seg], min_len: i64, min_mapq: u8) -> Vec<Signature> {
    let mut out = Vec::new();
    for w in segs.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        if a.mapq < min_mapq || b.mapq < min_mapq { continue; }

        if a.tid != b.tid {
            out.push(Signature::Bnd { tid_a: a.tid, pos_a: a.end,
                                      tid_b: b.tid, pos_b: b.pos, rev_b: b.rev });
            continue;
        }
        if a.rev != b.rev {
            let (lo, hi) = (a.end.min(b.pos), a.end.max(b.pos));
            if hi - lo >= min_len {
                out.push(Signature::Inv { tid: a.tid, pos: lo, end: hi });
            }
            continue;
        }

        // Same chromosome, same strand: compare reference and query gaps.
        let q_gap = b.qstart as i64 - a.qend as i64;   // may be negative (overlap)
        let r_gap = b.pos - a.end;

        if r_gap < -min_len {
            // Reference coordinate moves backwards: duplicated segment.
            out.push(Signature::Dup { tid: a.tid, pos: b.pos, end: a.end });
        } else if r_gap - q_gap >= min_len {
            out.push(Signature::Del { tid: a.tid, pos: a.end, len: r_gap - q_gap });
        } else if q_gap - r_gap >= min_len {
            out.push(Signature::Ins { tid: a.tid, pos: a.end, len: q_gap - r_gap });
        }
    }
    out
}

/// Inline signatures from a single alignment's CIGAR.
pub fn inline_signatures(rec: &Record, min_len: i64) -> Vec<Signature> {
    let mut out = Vec::new();
    let mut rpos = rec.pos();
    for op in rec.cigar().iter() {
        match *op {
            Cigar::Match(l) | Cigar::Equal(l) | Cigar::Diff(l) => rpos += l as i64,
            Cigar::Del(l) => {
                if l as i64 >= min_len {
                    out.push(Signature::Del { tid: rec.tid(), pos: rpos, len: l as i64 });
                }
                rpos += l as i64;
            }
            Cigar::Ins(l) => {
                if l as i64 >= min_len {
                    out.push(Signature::Ins { tid: rec.tid(), pos: rpos, len: l as i64 });
                }
            }
            Cigar::RefSkip(l) => rpos += l as i64,
            _ => {}
        }
    }
    out
}
```

The strand normalization of query coordinates is the step most often got wrong: the SA tag reports CIGARs in the orientation of the supplementary alignment, so a reverse-strand segment's clip lengths are swapped relative to the original read, and without the correction the query-gap arithmetic produces spurious insertions and deletions at every strand-flipped junction.

### Sniffles2

Smolka et al. (2024) redesigned Sniffles around three ideas.

**Repeat-aware clustering.** Signatures are binned at 100 bp resolution per SV type. Neighbouring bins merge when the inner distance between them falls below a threshold derived from the standard deviation of indicated SV start positions in each bin, and whenever a merge occurs clustering restarts at the preceding bin so clusters grow in both directions. Inside annotated tandem repeats (Ch. 44) a relaxed criterion applies, keyed to the mean indicated SV length rather than positional variance, because alignment artifacts scatter a single SV across a repeat. A second phase merges insertion and deletion events originating from the same read within the same cluster (150 bp inner distance, or the cluster's own size inside tandem repeats). A third phase re-splits clusters by indicated SV length and re-merges, separating two SVs that share a start position but differ in length, with re-splitting disabled inside tandem repeats.

**Coverage-adaptive filtering.** Instead of a static minimum read support, Sniffles2 derives the threshold from global chromosomal and local coverage, so a low-coverage region is not held to the same evidence bar as a high-coverage one. Candidates are then filtered on absolute and relative breakpoint standard deviation, with the `PRECISE` flag set when the sum of start and length standard deviations is under 25 bp, and deletions and duplications additionally require a central coverage change consistent with the called type. Genotypes come from a binomial maximum-likelihood model with a genotype error parameter of 0.05 by default, and `GQ` from the likelihood ratio of the best to the second-best genotype.

**Insertion consensus by k-mer pseudo-alignment.** The best-supported read's insertion sequence seeds an anchor table of non-repetitive 6-mers (repeated k-mers go into a taboo set); other reads' insertion sequences are anchored to it; sequences between anchors are extracted and the consensus taken per position. This is far cheaper than a true multiple alignment and is why Sniffles2 can emit sequence-resolved insertions at genome scale.

**Population merging via SNF.** The `.snf` format stores a complete snapshot of one sample's structural variation and coverage: a JSON index plus gzip-compressed, coordinate-partitioned blocks, each holding *all* putative candidates, including those supported by a single read, plus 500 bp-resolution coverage. `sniffles --combine` then produces a fully genotyped cohort VCF without revisiting any BAM. This is the SV analogue of the GVCF scheme of Ch. 38 and solves the same N+1 problem: a sample added later requires only its own `.snf`. For a sample with no matching candidate in a group, the stored coverage decides whether the output genotype is `0/0` (sufficient depth, no evidence) or `./.` (insufficient depth), which is the distinction a VCF merge cannot make.

**Mosaic mode.** For 5-20% VAF SVs, the minimum support multiplier drops to 0.025, giving 2-4 supporting reads at 30-50x. To survive that threshold, candidates are filtered on the length-weighted mismatch count of their supporting reads, with the threshold estimated per dataset so that it tracks the sequencing error level, and the coverage-change filters for copy-number variants are disabled because somatic SVs do not produce reliably measurable depth changes. The authors are explicit about the resulting grey zone: in their multiple system atrophy brain data they observed a continuum of VAF between 20% and 30%, so some apparently mosaic SVs may be germline, and comparison against a matched tissue or a population remains preferable to a VAF threshold.

### cuteSV, SVIM, and the rest

cuteSV (Jiang et al., 2020) extracts signatures and applies type-specific clustering with a refinement step; it is fast and sensitive. SVIM (Heller and Vingron, 2019) clusters signatures into a graph and then classifies clusters into SV types, with explicit handling of interspersed versus tandem duplications. Sniffles2's comparative claim is that these and others require manual parameter adjustment where Sniffles2 adapts automatically, which is a real distinction and one reason published benchmark rankings are sensitive to who ran the tools.

Newer entrants attack the alignment problem rather than the clustering problem. SVDSS (Denti et al., 2023) finds sample-specific strings absent from the reference. Sawfish (Saunders et al., 2025) models local haplotypes. longcallD performs haplotype-aware multi-sequence realignment, which in the Qin and Li evaluation below gave the lowest error rate of nine callers, specifically because it resolves inconsistent read alignment in long low-complexity regions.

### Severus: somatic SVs and the breakpoint graph

Severus (Keskus et al., 2025) is the somatic counterpart and introduces a representation worth understanding on its own terms. Germline SNPs are called and phased in the matched normal, and reads in both tumor and normal are haplotagged. Junctions are extracted from split alignments and long indels, with preprocessing for indels inside tandem repeats and for reads mismapped to collapsed duplications in the reference. Junctions are clustered by position and orientation, requiring more than three supporting reads by default; those supported in the matched normal above a threshold are labelled germline and the remainder somatic.

The remaining junctions are then assembled into a **breakpoint graph**, in which nodes are genomic segments and edges are adjacencies, with simple junctions (plain indels, reciprocal inversions) filtered out first. Connected components containing two or more junctions are reported as complex SVs. This is the key move: a chromothripsis event is not a list of 300 independent breakends but one connected component, and Severus found a 337-junction cluster in HCC1954. Phasing validates the construction, with 75-85% of clustered SVs falling in *cis* within phase blocks, which is what one expects if the clustering genuinely groups junctions arising from one rearrangement on one haplotype. Copy-number and clonality inference over those segments is Ch. 45.

| Benchmark | Severus | Comparators |
|---|---|---|
| HG002 germline | F1 0.9698 | Sniffles2 0.9663, cuteSV 0.9422 |
| CHM1/CHM13 mock tumor | 0.9145 | Sniffles2 0.8758, nanomonsv 0.7456, SAVANA 0.4349; Illumina tools 0.01-0.4 |
| COLO829, PacBio | 0.79 | nanomonsv 0.76, SAVANA 0.53, Sniffles2 0.262 |
| COLO829, ONT | 0.74 | SAVANA 0.75, nanomonsv 0.69, Sniffles2 0.1967; GRIPSS (Illumina) 0.89 |
| Five-cell-line ensemble panel | 0.76-0.89 across PacBio and ONT | Manta strongest among Illumina callers |

Clinically, Severus recovered a known `NPM1::ALK` translocation in a positive control, reported no complex clusters in a negative control, and identified a cryptic `KMT2A::MLLT10` fusion in an undefined AML case that karyotyping and FISH had missed. Its reported limitations are instructive: five cell line pairs and three patients is a small evaluation; the ensemble truth set requires cross-technology and cross-caller agreement and so may exclude rare variants; sensitivity falls at low tumor depth (roughly 45% recall at approximately 13x haploid tumor depth); and ONT gave higher recall while PacBio gave higher precision, so the platform choice shifts the operating point rather than dominating.

## Assembly-based discovery

The alternative to inferring SVs from read geometry is to assemble the haplotypes and align them to the reference (Ch. 30 is canonical for the assemblers themselves). Verkko (Rautiainen et al., 2023) on the full-coverage HG002 dataset (105x HiFi, 85x ONT ultra-long) with trio phasing resolved 27 chromosomes into single scaffolds and produced 20 of 46 diploid chromosomes gapless at 99.9997% accuracy, with a full-coverage trio assembly QV of 55.77; downsampled to 35x HiFi plus 60x ONT-UL with Hi-C phasing alone, 9 chromosomes resolved into single scaffolds. `dipcall` then derives variants from the haplotype-to-reference alignment.

The advantage is representational. Phasing and alignment both occur within a single haplotype, so each allele is assembled and aligned once, consistently, at its full length. The HG002-Q100 truth set was built this way, which is also the reason it contains three times as many SVs as its read-based predecessor. Qin and Li's recommendation to developers follows directly: given accurate long reads at high coverage, assemble with a haplotype-resolved assembler and call from assembly-to-reference alignment, because these assemblers are more powerful than most SV callers at exactly the task that defeats them.

The limits are equally concrete. Assembly needs high coverage and high per-read accuracy, so it is unavailable at the shallow depths of Ch. 41; it costs substantial compute; it still fails in satellite arrays and rDNA; aligning an assembly to a reference reintroduces an alignment problem, merely at a coarser granularity; and it cannot express sub-clonal or mosaic variation at all, because an assembly asserts exactly two haplotypes. Cancer genomes, where sub-clonality is the phenomenon of interest, are the case where assembly-based discovery is least applicable.

## Graph-based discovery

Pangenome graphs (Ch. 34) make SVs first-class objects: an insertion or deletion present in the input assemblies becomes a bubble, and genotyping a new sample means assigning reads to paths through that bubble rather than discovering an event. Minigraph, Minigraph-Cactus and pggb build such graphs, and the consistency of allele representation across samples is the decisive advantage, because the multiple-sequence alignment that defines allele identity is performed once, during graph construction, rather than implicitly and inconsistently at every pairwise VCF merge.

Qin and Li state the comparison plainly: when haplotype-resolved assembly is possible, calling variants across samples with pangenome-based methods is preferable to traditional SV merging, since multi-sequence alignment across samples produces more consistent representations, though such methods still struggle with highly variable low-complexity regions.

The structural limitation is that a graph genotypes only the alleles it contains. A novel SV absent from every input assembly is invisible, so graph genotyping and read-based discovery are complements, not substitutes.

## Why SV benchmarking remains unsettled

This is not a transitional state awaiting more data. Four distinct problems compound, and the evidence that they remain open is recent.

**Breakpoints are genuinely ambiguous.** At a microhomology or inside a tandem repeat, shifting a breakpoint by one repeat unit yields an identical alternate sequence, so the position is not identifiable from the data even in principle. Comparison therefore requires a positional tolerance, and the tolerance determines the result: Sniffles2's own COLO829 evaluation allowed breakpoints up to 1 kb apart and reported matches within 300 bases, and translocation breakpoints were assessed within five bases. There is no principled value, and published F1 scores are not comparable across papers that chose different ones.

**Representation is not canonical.** The same event is an insertion in one callset and a duplication in another, which is why truvari ships a `--dup-to-ins` normalization. Haplotype resolution changes the count: Qin and Li's worked example is a 6 kb insertion present on both haplotypes of HG002 whose two copies differ by a single SNP, which HG002-Q100 reports as two heterozygous insertions and HG002-SV v0.6 reported as one homozygous insertion. Insertion counts between the two benchmarks differ accordingly, 7,362 against 5,444, with no biological change whatsoever. Deletions are affected the same way when two haplotypes carry overlapping deletions of similar length.

**The truth set is a method, and inherits that method's blind spots.** HG002-Q100 was derived from haplotype-resolved assembly and therefore cannot contain what assembly misses, nor anything sub-clonal. Ensemble truth sets built from caller agreement, as used for the cell line panels in Severus and DeepSomatic (Ch. 43), systematically exclude rare or unusual variants, which the Severus authors state directly, and they make evaluating any caller that contributed to the ensemble circular, which is why DeepSomatic needed three separate and individually inadequate evaluation schemes. Cell lines also evolve in culture: Sniffles2's COLO829 analysis found four benchmark SVs with zero alternate-allele reads in the data, and concluded that defining a benchmark for an ever-evolving cancer cell line is intrinsically difficult. Severus's manual review of its COLO829 false positives found 60% of them to be subclonal SVs with real read support, which means the measured precision was partly a property of the truth set, not the caller.

**Benchmarks cover deletions and insertions, and little else.** Sniffles2's authors report that they could evaluate inversions, duplications and translocations only through simulation, because the available benchmark sets cover insertions and deletions, and they call this unsatisfactory while noting it is the only route available. Since inversions and complex events are where callers disagree most, the published numbers are least informative exactly where they are most needed.

**Most SVs, and most errors, are in low-complexity regions.** Qin and Li (2025) identified 35.4 Mb of low-complexity regions in GRCh38 (after excluding alpha and HSAT2/3 centromeric satellites), covering 1.2% of the genome and containing 69.1% of HG002's confident SVs. Across nine long-read callers, 59.4-67.7% of calls overlap LCRs, and 77.3-91.3% of *erroneous* calls fall in them, with error rates rising with LCR length: some callers miss roughly half of SVs in LCRs of 2 kb or more, even though HiFi reads span most of them.

Their single most damaging observation is about the evaluation, not the callers. At one LCR where the true haplotype insertion lengths were +1650 and +1290, nine callers reported +1007/+1007, +1392/+1392, +1293/+1293, +1650/+1290, +1278/+1278, +1278/+1668, +963/+1191, +1650/+1290 and +1353/+2306. Only two recovered the correct lengths. Truvari counted all nine correct. The tolerance that breakpoint ambiguity makes necessary also absorbs allele-length errors of hundreds of base pairs, so reported SV F1 scores systematically overstate accuracy, and the authors say so: the error rate of most callers would probably be higher if precise allele matches were required.

Two further details from that study show how unsettled even the act of comparing callers is. Severus was excluded as an outlier because it called roughly 40% fewer SVs in LCRs than other callers under several settings; SVision-pro was excluded because it does not output SV alleles and is therefore incompatible with the evaluation tool; and the authors settled on a particular combination of truvari options (`bench --passonly --pick ac --dup-to-ins` followed by `refine --use-original-vcfs`) after exploring several, on the grounds that the resulting accuracy matched their manual inspection best. A benchmark whose verdict depends on flag selection validated by eye is a benchmark that has not converged.

Ch. 47 covers benchmarking methodology for small variants, where the comparison problem is tractable. The practical guidance that follows here is to stratify. Report SV accuracy separately inside and outside low-complexity regions and segmental duplications, state the comparison tolerance and the truvari invocation, and treat an unstratified genome-wide SV F1 as uninterpretable.

```bash
# Germline SV calling, with tandem-repeat annotation and phasing
sniffles --input HG002.haplotagged.bam \
         --reference GRCh38.fa \
         --tandem-repeats human_GRCh38_no_alt_analysis_set.trf.bed \
         --vcf HG002.sniffles.vcf.gz \
         --snf HG002.snf \
         --phase --threads 16

# Mosaic / low-frequency SVs in a bulk sample (5-20% VAF)
sniffles --input brain_region.bam --reference GRCh38.fa \
         --mosaic --mosaic-af-min 0.05 --mosaic-af-max 0.20 \
         --vcf brain_region.mosaic.vcf.gz --threads 16

# Cohort genotyping from .snf snapshots, no BAM revisited
sniffles --input cohort/*.snf --vcf cohort.sv.vcf.gz --threads 32

# cuteSV, with the parameter set the authors recommend for HiFi
cuteSV HG002.hifi.bam GRCh38.fa HG002.cutesv.vcf work/ \
  --max_cluster_bias_INS 1000 --diff_ratio_merging_INS 0.9 \
  --max_cluster_bias_DEL 1000 --diff_ratio_merging_DEL 0.5 \
  --genotype --threads 16

# Somatic SVs with a phased breakpoint graph
severus --target-bam tumor.haplotagged.bam \
        --control-bam normal.haplotagged.bam \
        --out-dir severus_out --threads 16 \
        --phasing-vcf normal.phased.vcf.gz \
        --vntr-bed human_GRCh38.trf.bed

# Assembly-based discovery from a haplotype-resolved assembly
run-dipcall -t 16 HG002 GRCh38.fa hap1.fa hap2.fa > dipcall.mak
make -j4 -f dipcall.mak

# Benchmarking. Stratify, and report the exact invocation.
truvari bench -b HG002-Q100.v1.1.vcf.gz -c HG002.sniffles.vcf.gz \
  -f GRCh38.fa --includebed HG002-Q100.v1.1.benchmark.bed \
  --passonly --pick ac --dup-to-ins -o bench_raw
truvari refine --use-original-vcfs --reference GRCh38.fa bench_raw

# Error attribution by region class, which is the only interpretable form
bedtools intersect -u -f 0.7 -a bench_raw/fp.vcf.gz -b hg38.lcr-v4.bed.gz \
  | wc -l
bedtools intersect -u -f 0.7 -a bench_raw/fp.vcf.gz -b hg38.segdup.bed.gz \
  | wc -l
```

## What is actually unresolved

Representation, not detection, is the binding constraint. Long reads at adequate coverage observe nearly every SV in a human genome; what the field cannot yet do is write down what it observed in a form that two tools, or two samples, agree on. The DUP-TRP/INV-DUP case makes this concrete: Sniffles2 detects one junction of the structure at nucleotide resolution but cannot resolve the second, which lies between inverted segmental duplications of 99.9% identity, and the authors state that even a fully resolved instance is too complex to report within the VCF standard, so it must be emitted as independent breakend records that lose the structure's meaning for the region. Severus's breakpoint graph is the most serious attempt to carry that structure through to the output, and it carries it in a format of its own because VCF has nowhere to put it.
