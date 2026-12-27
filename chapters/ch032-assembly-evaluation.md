# Chapter 32 - Assembly Evaluation

- [Contiguity says nothing about correctness](#contiguity-says-nothing-about-correctness)
  - [Structural error definitions](#structural-error-definitions)
- [Merqury: reference-free base accuracy and completeness](#merqury-reference-free-base-accuracy-and-completeness)
  - [The consensus QV estimator](#the-consensus-qv-estimator)
  - [k-mer completeness](#k-mer-completeness)
  - [Hap-mers, phase blocks and switch error](#hap-mers-phase-blocks-and-switch-error)
  - [Running it](#running-it)
  - [The inner loop](#the-inner-loop)
- [Gene-space completeness: BUSCO and compleasm](#gene-space-completeness-busco-and-compleasm)
- [Reference-free structural validation](#reference-free-structural-validation)
- [What a stated accuracy figure actually measures](#what-a-stated-accuracy-figure-actually-measures)
- [The minimum reportable set](#the-minimum-reportable-set)

Assembly metrics divide into two kinds that are routinely reported together and routinely confused: how long the pieces are, and whether they are right. The first is cheap, monotone, and gameable. The second is expensive, requires orthogonal evidence, and is the only one that constrains downstream conclusions.

## Contiguity says nothing about correctness

N50 is the length $L$ such that contigs of length $\ge L$ cover at least half the assembly. NG50 replaces "half the assembly" with "half the *reference* genome size", which fixes the defect that an assembly inflated by false duplications gets credit for its own inflation. NGx generalizes to any fraction x.

Neither metric is a function of correctness. Both are functions of the length distribution only. Consider the operation of joining two contigs: it strictly increases total contig length at the top of the distribution and therefore never decreases N50 or NG50, whether or not the two contigs are adjacent in the genome. Scaffolding, gap filling and misjoining all increase these numbers; breaking a chimera decreases them. An assembly pipeline optimized on NG50 is optimized toward making joins, correct or not.

This is not a theoretical concern. Howe et al. (*GigaScience*, 2021), curating 111 VGP and DToL assemblies, found that scaffold N50 improved several hundred fold in fragmented assemblies and **halved** in over-scaffolded ones, with an average of 67 breaks per Gb being applied. Curation moves N50 in both directions because automated scaffolding errs in both directions. Similarly, in Ch. 30's comparison, hifiasm's primary assembly for HG002 has contig N50 68.0 Mb against 57.6 Mb for its Hi-C phased assembly, and the primary assembly is a haplotype mosaic with 22.2% hamming error. The less correct output has the better contiguity, by construction: a primary assembly stays contiguous through a coverage dropout on one haplotype by switching to the other.

The correctness-aware contiguity metrics are NA50 and NGA50 (QUAST), computed on *aligned blocks* rather than contigs: contigs are broken at misassembly events, unaligned bases are removed, and N50/NG50 are computed on what remains. The gap between NG50 and NGA50 is the contiguity that misassemblies account for. The cost is that both require a reference, which imports reference bias (a genuine structural difference from the reference is scored as a misassembly) and is unavailable for a novel genome.

### Structural error definitions

QUAST's taxonomy is the de facto standard vocabulary and is worth stating precisely, because "misassembly" with no qualifier is meaningless. A misassembly is a breakpoint in a contig's alignment to the reference where the flanking alignments are inconsistent:

| Type | Condition on the two flanking alignments |
|---|---|
| Relocation | same chromosome, same strand, separated by more than `--extensive-mis-size` (default 1 kbp) on the reference, or overlapping by more than that |
| Translocation | different chromosomes |
| Inversion | opposite strands of the same chromosome |
| Local misassembly | same strand of the same chromosome, gap or overlap below 1 kbp but above the maximum indel length (85 bp) |
| Scaffold gap misassembly | flanks joined at the wrong distance across a gap of at least 10 consecutive N; local or extensive by size, controlled by `--scaffold-gap-max-size` (default 10 kbp); counted separately from the above |

The 1 kbp threshold is a convention, not a biological boundary, and it does not apply to inversions or translocations. Counts reported without the threshold used are not comparable. The separate accounting for scaffold gap misassemblies matters because a wrong *gap size* and a wrong *order* are different mistakes with different fixes, and lumping them conflates a measurement error with a structural one.

## Merqury: reference-free base accuracy and completeness

Merqury (Rhie et al., *Genome Biology*, 2020) evaluates an assembly against k-mers from the reads that produced it, requiring no reference.

### The consensus QV estimator

Let $K_{\text{total}}$ be the number of distinct k-mers in the assembly and $K_{\text{shared}}$ the number of those also present in the read set, so $K_{\text{asm}} = K_{\text{total}} - K_{\text{shared}}$ is the assembly-only set, taken as evidence of base errors. If the per-base error probability is $e$ and errors are independent and isolated, a given k-mer is error-free with probability $(1-e)^k$, so the observed fraction of shared k-mers estimates $(1-e)^k$ and

$$P = \left(\frac{K_{\text{shared}}}{K_{\text{total}}}\right)^{1/k} = \left(1 - \frac{K_{\text{asm}}}{K_{\text{total}}}\right)^{1/k},$$

$$E = 1 - P, \qquad QV = -10\log_{10} E.$$

The $1/k$ exponent is the whole content of the estimator: a single substitution destroys up to $k$ k-mers, so the k-mer error fraction must be deflated by $k$ to recover a per-base rate. The k-mer length itself is chosen so that a k-mer of that length is unlikely to occur by chance in a genome of size $G$ at tolerable collision rate $p$:

$$k = \log_4\!\left(\frac{G(1-p)}{p}\right),$$

which for $G = 3 \times 10^9$ and $p = 0.001$ gives $k \approx 21$.

### k-mer completeness

$$\text{Completeness} = \frac{|\{\text{reliable read k-mers}\} \cap \{\text{assembly k-mers}\}|}{|\{\text{reliable read k-mers}\}|}.$$

*Reliable* read k-mers are those above a multiplicity cutoff chosen as the first multiplicity at which the slope of the count histogram turns positive, which is the trough between the error peak near multiplicity 1 and the heterozygous/homozygous peaks. The cutoff exists because without it, sequencing-error k-mers (the vast majority of distinct k-mers in any read set) would dominate the denominator and completeness would be meaningless.

Completeness and QV are complementary and failure-separating: an assembly missing 5% of the genome can have QV 60 over what it does contain, and an assembly containing everything can have QV 35. Neither metric detects the other's failure.

### Hap-mers, phase blocks and switch error

Given parental hap-mers (Ch. 30), Merqury adds phasing evaluation. A hap-mer is a k-mer appearing exclusively, one or more times, on a single haplotype, derived as the parent-exclusive set filtered by the reliable cutoff and intersected with the child's read k-mers. A phase block is a continuous sequence containing at least two hap-mers from the same haplotype, with up to 100 hap-mer switches per 20 kbp tolerated as short-range noise within a block by default. Per-block switch error is the fraction of markers within a block assigned to the wrong haplotype. The short-range tolerance is a parameter, not a constant, and changing it changes both the block count and the switch error rate, which is why `trio/switch_error.sh` can be rerun with different settings without redoing the rest.

The blob plot (`trio/hap_blob.sh`) is the diagnostic worth reading before any number: each contig plotted by its maternal and paternal hap-mer counts. A correctly phased assembly puts every contig on one axis. Mosaic contigs sit on the diagonal. The primary/alternate and dual assemblies in Ch. 30 are visually obvious in this plot in a way that a single hamming error percentage is not.

### Running it

```bash
# choose k for the genome size
$MERQURY/best_k.sh 3100000000

# read k-mer database (Illumina from the same individual)
meryl k=21 count output HG002.illumina.k21.meryl HG002_R1.fastq.gz HG002_R2.fastq.gz

# both haplotypes at once, with hap-mers: QV, completeness, spectra, phasing
OMP_NUM_THREADS=24 $MERQURY/merqury.sh \
  HG002.illumina.k21.meryl \
  maternal_compress.k30.hapmer.meryl paternal_compress.k30.hapmer.meryl \
  HG002.hap1.fa HG002.hap2.fa HG002.merqury
```

Merqury computes statistics for each assembly and for the union, so a diploid assembly is evaluated in one run; evaluating haplotypes separately understates completeness, because a k-mer present only on hap2 counts as missing from hap1.

The spectra-cn plot is the primary output, and reading it is a skill. It stacks the read k-mer multiplicity histogram coloured by assembly copy number. Read k-mers absent from the assembly appear in the "0" colour: a black spike at the heterozygous peak means one haplotype is missing (a collapsed diploid assembly). k-mers at the heterozygous peak present twice in the assembly are false duplications. k-mers at the homozygous peak present once are a collapse. The quantitative metrics are summaries of this plot and lose information relative to it.

### The inner loop

Production uses meryl's sorted on-disk databases and merge-joins, because a human read set contains on the order of $10^{10}$ distinct k-mers including errors and an in-memory hash table at 16 bytes per entry would need hundreds of gigabytes. The algorithm itself is small, and the parts that must be fast are the rolling canonical encoder and the membership test:

```rust
use std::collections::{HashMap, HashSet};

#[inline]
fn code(b: u8) -> Option<u64> {
    match b {
        b'A' | b'a' => Some(0),
        b'C' | b'c' => Some(1),
        b'G' | b'g' => Some(2),
        b'T' | b't' => Some(3),
        _ => None, // N and anything else resets the window
    }
}

/// Stream canonical (min of forward and reverse-complement) k-mers.
/// 2-bit packed; k <= 32. The window resets at every non-ACGT base, so
/// no k-mer spanning an N is emitted.
pub fn for_each_canonical<F: FnMut(u64)>(seq: &[u8], k: usize, mut f: F) {
    assert!(k > 0 && k <= 32, "k must be in 1..=32");
    let shift = 2 * (k - 1);
    let mask: u64 = if k == 32 { u64::MAX } else { (1u64 << (2 * k)) - 1 };
    let (mut fw, mut rc, mut filled) = (0u64, 0u64, 0usize);
    for &b in seq {
        match code(b) {
            None => { fw = 0; rc = 0; filled = 0; }
            Some(c) => {
                fw = ((fw << 2) | c) & mask;
                rc = (rc >> 2) | ((3 - c) << shift);
                filled += 1;
                if filled >= k { f(fw.min(rc)); }
            }
        }
    }
}

pub struct ReadDb {
    counts: HashMap<u64, u32>,
    k: usize,
}

impl ReadDb {
    pub fn new(k: usize) -> Self { ReadDb { counts: HashMap::new(), k } }

    pub fn add_sequence(&mut self, seq: &[u8]) {
        let k = self.k;
        let counts = &mut self.counts;
        for_each_canonical(seq, k, |km| {
            *counts.entry(km).or_insert(0) += 1;
        });
    }

    #[inline]
    pub fn contains(&self, km: u64) -> bool { self.counts.contains_key(&km) }

    /// Merqury's reliable-k-mer cutoff: the first multiplicity at which the
    /// histogram slope turns positive (the trough after the error peak).
    pub fn reliable_cutoff(&self, max_mult: u32) -> u32 {
        let mut hist = vec![0u64; max_mult as usize + 2];
        for &c in self.counts.values() {
            hist[c.min(max_mult) as usize] += 1;
        }
        for m in 1..max_mult {
            if hist[(m + 1) as usize] > hist[m as usize] { return m; }
        }
        1
    }

    pub fn reliable_kmers(&self, cutoff: u32) -> impl Iterator<Item = u64> + '_ {
        self.counts.iter().filter(move |(_, &c)| c >= cutoff).map(|(&km, _)| km)
    }
}

#[derive(Debug)]
pub struct Eval {
    pub k_total: u64,
    pub k_shared: u64,
    pub error_rate: f64,
    pub qv: f64,
    pub completeness: f64,
}

/// Merqury-equivalent QV and k-mer completeness for one assembly.
/// QV uses read presence (any multiplicity); completeness uses the
/// reliable read set. Both are over *distinct* k-mers.
pub fn evaluate(contigs: &[Vec<u8>], reads: &ReadDb, k: usize, cutoff: u32) -> Eval {
    let mut asm: HashSet<u64> = HashSet::new();
    for c in contigs {
        for_each_canonical(c, k, |km| { asm.insert(km); });
    }
    let k_total = asm.len() as u64;
    let k_shared = asm.iter().filter(|&&km| reads.contains(km)).count() as u64;

    let p_correct = (k_shared as f64 / k_total as f64).powf(1.0 / k as f64);
    let error_rate = 1.0 - p_correct;
    // k_shared == k_total yields error_rate 0 and qv = +inf: report it as
    // "no assembly-only k-mers at this k and coverage", not as perfection.
    let qv = -10.0 * error_rate.log10();

    let (mut rel_total, mut rel_found) = (0u64, 0u64);
    for km in reads.reliable_kmers(cutoff) {
        rel_total += 1;
        if asm.contains(&km) { rel_found += 1; }
    }
    let completeness = 100.0 * rel_found as f64 / rel_total as f64;

    Eval { k_total, k_shared, error_rate, qv, completeness }
}
```

## Gene-space completeness: BUSCO and compleasm

BUSCO scores an assembly by how many near-universal single-copy orthologs from a lineage set it recovers, reported as complete-and-single-copy, complete-and-duplicated, fragmented and missing. Duplicated is the diagnostic that matters for diploid assemblies: a dual or unpurged assembly duplicates nearly every BUSCO, and a collapsed assembly duplicates almost none, so the duplication rate is a direct read on haplotype handling.

compleasm (Huang & Li, *Bioinformatics*, 2023) reimplements the same categories with miniprot (Ch. 37) in place of BUSCO's two rounds of MetaEuk, followed by HMMER3 orthology confirmation against the lineage score cutoffs.

```bash
python compleasm.py download primates -L /ref/busco_lineages
python compleasm.py run -a HG002.hap1.fa -o compleasm_hap1 -l primates -t 24 \
  -L /ref/busco_lineages
```

| | BUSCO (genome mode, MetaEuk) | compleasm (miniprot) |
|---|---|---|
| T2T-CHM13 complete | 95.7% (94.1 single, 1.6 dup) | 99.6% (98.9 single, 0.7 dup) |
| H. sapiens runtime, 40 threads | 6.7 h | 0.4 h |
| Speedup across 7 model genomes | - | 3.4-14.5x |

The 3.9 percentage point gap on T2T-CHM13 repays close reading. T2T-CHM13 is as complete as a human assembly gets; BUSCO scored it 95.7%. Of the 562 genes compleasm called complete and BUSCO did not, 557 are supported by the NCBI annotation, and BUSCO's own protein mode run on the annotated gene set gives 99.5%, close to compleasm. The missing 3.9% was never missing from the assembly. It was missing from MetaEuk's gene predictions, largely because MetaEuk's alignments are interrupted by frameshifts while miniprot aligns through them. A BUSCO score is a joint measurement of the assembly and the gene predictor, and attributing all of it to the assembly is a category error. The corollary for practice: BUSCO differences below a few percent between two assemblies of the same organism, scored with the same tool and lineage, are interpretable; absolute BUSCO scores are not.

compleasm reported higher completeness on 78 of 81 Metazoa HiFi assemblies (by 0 to 12%) and 20 of 22 Viridiplantae assemblies (by 0 to 7.5%), the exception being *Pycnococcus provasolii* where it scored 7.5% lower, attributed to high divergence from the lineage set. Protein-homology methods degrade when the lineage set is distant from the target, which is the same failure in the opposite direction.

For human and other well-annotated genomes, `paftools.js asmgene` is a sharper instrument, because it tests recovery of *multi-copy* genes specifically:

```bash
minimap2 -cxsplice:hq -t 24 HG002.hap1.fa cDNAs.fa > asm.paf
minimap2 -cxsplice:hq -t 24 GRCh38.fa       cDNAs.fa > ref.paf
paftools.js asmgene -a -i.99 ref.paf asm.paf      # -i.99 for multi-copy resolution
```

"Multi-copy genes missed" is the percentage of genes with multiple $\ge$99%-identity mapping positions in the reference that are not multi-copy in the assembly, which is a direct measure of segmental duplication collapse. For HG002, hifiasm's Hi-C assembly misses 18.23/26.51% of them and FALCON-Phase misses 40.13/39.25% (Cheng et al. 2022), a difference invisible in BUSCO, where all four assemblies score above 99%.

## Reference-free structural validation

QV and completeness are base-level and k-mer-based; neither detects a structural error. Coverage-based methods do, by testing the assembly against the reads' spatial distribution rather than their content.

HMM-Flagger (Asri et al.) models read depth along the assembly with a hidden Markov model, emissions by default a truncated exponential-Gaussian mixture (Gaussian and negative binomial also available), and labels blocks in four categories:

| Label | Meaning | Expected depth |
|---|---|---|
| `Err` | erroneous | near zero |
| `Dup` | falsely duplicated | ~half haploid |
| `Hap` | haploid, structurally correct | haploid |
| `Col` | collapsed | multiple of haploid |

```bash
samtools faidx asm.dip.fa
awk 'BEGIN{OFS="\t"}{print $1,0,$2}' asm.dip.fa.fai > whole_genome.bed
bam2cov --bam reads_to_dip.bam --output coverage.cov.gz --threads 16
hmm_flagger --input coverage.cov.gz --outputDir hmm_flagger_outputs \
  --labelNames Err,Dup,Hap,Col --threads 16
```

Reads must be aligned to the *diploid* assembly (both haplotypes at once), because aligning to one haplotype forces reads from the other onto it and destroys the depth signal the model reads. The output is `final_flagger_prediction.bed`, and an optional conservative filter uses a self-alignment of the diploid assembly to suppress calls in regions where the two haplotypes are indistinguishable.

The four labels map onto exactly the error classes that curation looks for (Ch. 31), and the depth signatures are the reason the classes are separable: `Dup` halves depth, `Col` multiplies it, `Err` zeroes it, and a misjoin between two correctly assembled sequences changes depth not at all. The last case is HMM-Flagger's blind spot, and it is why coverage methods and contact-map inspection are both required.

The other reference-free checks worth running are cheap and categorical rather than quantitative: the telomere census (`quartet TeloExplorer`, Ch. 31), which tests the T2T claim directly by counting chromosome ends carrying the telomeric repeat array; and the assembly graph itself, where an unresolved tangle is visible as a tangle and an assembler's confident linear output over it is not.

## What a stated accuracy figure actually measures

A QV is not a property of an assembly. It is a property of an assembly, a read set, a k, and an estimator. The following all change it, in some cases by orders of magnitude, without changing a single base of the assembly.

**The choice of k.** T2T-HG002 v1.1 is Merqury QV 68.9 at its reported default and **76.2 using 21-mers**. Same assembly, same reads, 7.3 orders of Phred apart, because larger k makes a shared k-mer harder to achieve and smaller k makes assembly-only k-mers rarer. A QV quoted without its k is uninterpretable.

**The estimator.** hifiasm reports HG002 QV around 52 from `yak qv` with 31-mers against the sample's own Illumina reads; Verkko reports 55.77 from Merqury; T2T-HG002 v1.1 reports 68.9 against a curated reference-grade set. These are three different measurements, not three points on one scale.

**Systematic error shared between reads and assembly is invisible.** The estimator defines an error as an assembly k-mer absent from the reads. If the reads contain a systematic error (HiFi homopolymer length bias, ONT base-calling error at an unusual DNA modification) and the assembly consensus faithfully reproduces it, the k-mer is shared and the error is scored as correct. This is the dominant blind spot and the reason polishing with the same technology that produced the draft can lower true accuracy while raising measured QV (Ch. 33). Merqury's standard mitigation is to use Illumina reads for the k-mer database and long reads for the assembly, so the error profiles are at least independent.

**Contamination in the reads inflates QV; contamination in the assembly deflates it.** $K_{\text{shared}}$ grows if the read set contains the same contaminant as the assembly. Screening both (Ch. 31) is a prerequisite, not a refinement.

**The isolated-error assumption fails exactly where errors are dense.** A single substitution destroys up to $k$ k-mers, which is what the $1/k$ exponent corrects for. Two substitutions within $k$ bases destroy fewer than $2k$, so the k-mer error fraction underestimates the base error count and QV is *overestimated* in error-dense regions. Those are satellite arrays and homopolymer-rich tracts: the regions a T2T claim is about.

**Distinct k-mers, not positions.** $K_{\text{total}}$ counts distinct k-mers. The same error repeated at every unit of a 3 Mbp satellite array contributes one assembly-only k-mer, not a million. Genome-wide QV is therefore systematically blind to repeat-localized systematic error.

**Region composition dominates.** Roughly 90% of a human assembly is unique sequence where QV 60 is attainable. A genome-wide QV is an average over that and over satellite, and the satellite error rate is nowhere near the headline. T2T-HG002 v1.1's useful statement is not its QV but its region accounting: 99.35% of the diploid genome with no detectable error, 3,172 low-confidence regions covering 38.8 Mb, about 86.3% of that being rDNA arrays flagged in their entirety, and 99.9% high-confidence coverage once rDNA is excluded. Naming the uncertain 0.65% is more useful than averaging over it.

**Gaps are free.** N bases emit no k-mers. An assembly can raise its QV by replacing difficult sequence with a gap, and a scaffold-heavy assembly with excellent QV is reporting accuracy over the sequence it chose to keep. Always report QV alongside gap count, gap bases and NG50/NGA50.

**Phasing metrics measure different things.** Hamming error measures mixing within contigs and ignores whole contigs placed in the wrong output file; switch error counts events and ignores how much sequence each event cost. A long haplotype swap mid-contig is low switch error and high hamming error; scattered flips are the reverse (Ch. 30).

## The minimum reportable set

| Axis | Metric | Reference needed | What it cannot see |
|---|---|---|---|
| Contiguity | contig NG50, scaffold NG50, gap count and bases | genome size only | any error |
| Contiguity, corrected | NGA50 | yes | real structural variation (scored as error) |
| Base accuracy | Merqury QV, with k and read technology stated | no | systematic error shared with reads; repeat-localized error; gaps |
| Sequence completeness | Merqury k-mer completeness, spectra-cn plot | no | whether present sequence is correctly placed |
| Gene completeness | compleasm single/duplicated/fragmented/missing | lineage set | assembly errors outside gene space; confounded with the gene predictor |
| Duplication collapse | `asmgene -i.99` multi-copy genes missed | yes, annotated | non-genic collapse |
| Structural error | HMM-Flagger `Err/Dup/Hap/Col` block bases | no | misjoins between correctly assembled sequences |
| Structural error | QUAST misassembly counts by type, with `-x` stated | yes | real structural variation |
| Phasing | hamming **and** switch error, blob plot | parental reads | unassigned sequence |
| T2T claim | telomeric repeat arrays per chromosome end | no | internal correctness |

Reporting fewer than these leaves a failure mode unmeasured, and every one of them has been the failure mode of a published assembly. An assembly described only by N50 and a QV has been described by its two most gameable numbers.
