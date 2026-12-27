# Chapter 26 - Quality Control and Preprocessing

- [The failure catalogue](#the-failure-catalogue)
- [Read-level metrics](#read-level-metrics)
  - [Quality scores and how to average them](#quality-scores-and-how-to-average-them)
  - [Length and yield](#length-and-yield)
  - [Duplication and overrepresentation](#duplication-and-overrepresentation)
- [Trimming](#trimming)
- [Duplicate marking](#duplicate-marking)
  - [Where duplicate marking fails](#where-duplicate-marking-fails)
- [UMI handling](#umi-handling)
  - [UMI failure modes](#umi-failure-modes)
- [Contamination screening](#contamination-screening)
- [Coverage uniformity](#coverage-uniformity)
- [Assembling the pipeline](#assembling-the-pipeline)

Quality control is hypothesis testing against a null model of what a correct library looks like. Every metric worth computing exists because some specific failure leaves a specific signature, and a metric that corresponds to no failure mode is decoration. The organising question is therefore not "what should I measure" but "what breaks, and what does it look like".

## The failure catalogue

| Failure | Signature | Detected by |
|---|---|---|
| Adapter read-through (insert shorter than read) | Adapter $k$-mers rising toward the 3' end; PE overlap exceeding insert | adapter content curve, overlap analysis |
| Index hopping (patterned flow cells) | Reads assigned to an index with no matching library; low-level cross-sample genotype sharing | unique dual indices, `Somalier` |
| Low library complexity | Duplicate rate rising steeply with depth; few distinct start positions | duplicate rate vs depth, `preseq` |
| PCR GC bias | Unimodal depth-versus-GC curve; dropout at GC extremes | GC-stratified depth |
| Cross-sample DNA contamination | Excess heterozygous sites at non-reference allele fractions away from 0.5 | `VerifyBamID2` |
| Cross-species contamination | Unexpected taxa in classified reads | `Kraken2`, `FastQ Screen` |
| Sample swap | Genotype concordance with the wrong pedigree member | `Somalier`, `NGSCheckMate` |
| Two-channel dark-cycle artefact | PolyG tails on NextSeq/NovaSeq | polyG trimming diagnostics |
| Degraded input | Short insert mode; high duplicate rate; 5'-end damage (C→T in aDNA/FFPE) | insert-size distribution, `mapDamage` |
| Pore or tile failure | Quality collapse localised to a channel or tile | per-tile and per-channel quality |
| Reference mismatch | High soft-clipping, bimodal MAPQ, elevated NM | alignment-level QC (Ch. 23) |
| Barcode bleed in multiplexed nanopore | Reads with mixed barcode evidence; chimeric reads | demultiplexer confidence, `--require_barcodes_both_ends` |

## Read-level metrics

### Quality scores and how to average them

The Phred score $Q = -10\log_{10} p$ is logarithmic in the error probability, so the arithmetic mean of Phred scores is not the Phred score of the mean error rate, and reporting the former systematically overstates read quality. The correct summary converts, averages, and converts back:

$$ \bar{Q} = -10 \log_{10}\left( \frac{1}{n}\sum_{i=1}^{n} 10^{-Q_i/10} \right). $$

A read with 99 bases at Q40 and one at Q5 has arithmetic mean Q39.65 but error-weighted mean Q24.9. The distinction matters most for long reads, where a single low-quality region dominates the read's actual error content, and it is why length-weighted read-identity distributions, not mean Q, are the reported statistic for nanopore (Ch. 25).

Modern instruments do not emit a continuous Q range. NovaSeq and later Illumina chemistries bin quality into four levels (plus the N bin), which compresses well (Ch. 28) but destroys the fine calibration that variant callers' quality-recalibration steps once relied on. Verify calibration before trusting it: compare the predicted error rate $10^{-Q/10}$ to the observed mismatch rate at positions in the mapped read, stratified by $Q$. Substantial deviation means the caller's error model is misspecified.

### Length and yield

For short reads the length distribution is a sanity check (all reads at the nominal length, or a bimodal distribution after trimming). For long reads it is the primary quality metric, and the correct summary is the length-weighted one. Read N50, the length $\ell$ such that reads of length $\ge \ell$ contribute half the total bases, is the statistic assemblers care about; mean read length is not, because assembly contiguity is driven by the bases in long reads rather than by the count of reads.

The same asymmetry applies to the mean. The mean length of a *read* and the mean length of the read containing a randomly chosen *base* differ by the length-weighting factor $\mathbb{E}[L^2]/\mathbb{E}[L]$. The Rust FASTQ scanner in Ch. 27 computes both, along with read N50, in one streaming pass.

### Duplication and overrepresentation

`fastp` estimates duplication by hashing whole reads, counting only reads identical at every base, with `--dup_calc_accuracy` trading memory (1 GB to 24 GB) for collision rate; its documentation reports about 0.01% of reads misidentified by hash collision at default settings, and duplication evaluation adding 10-20% to run time. Overrepresented-sequence analysis (`-p/--overrepresentation_analysis`, sampling 1 in 20 reads by default via `-P`) catches adapter dimers, rRNA carry-over and primer artefacts that pass every other filter.

Read-level duplicate estimation is a proxy. The authoritative duplicate call is made after alignment, under duplicate marking below, because two reads from distinct molecules can be sequence-identical, and two reads from one molecule can differ by a sequencing error.

## Trimming

Two distinct operations get conflated under "trimming".

**Adapter removal** is sequence identification. For paired-end libraries the reliable method is not matching a known adapter but detecting the overlap: when the insert is shorter than the read length, R1 and R2 overlap by $2\ell - |insert|$ bases, and whatever extends past the overlap is adapter by construction, whatever its sequence. `fastp` applies overlap analysis to PE data by default and treats known-adapter matching as a fallback; auto-detection for PE is off by default and enabled with `-2/--detect_adapter_for_pe`, which its documentation reports finds 0.1%-0.5% more adapters, with `--allow_gap_overlap_trimming` adding about 0.01% more. For single-end data, overlap is unavailable and known-sequence matching (`-a/--adapter_sequence`) is the only option, which is why SE adapter contamination is harder to remove cleanly.

**Quality trimming** is signal thresholding, and it is the more dangerous of the two. Sliding-window cutting (`-5/--cut_front`, `-3/--cut_tail`, `-r/--cut_right`, with `-W/--cut_window_size` default 4 and `-M/--cut_mean_quality` default 20) removes low-quality tails, but every base removed is information discarded on the basis of a quality score that may itself be miscalibrated. Aggressive quality trimming:

- biases RNA-seq quantification, because 3' bias in trimming interacts with 3' bias in library preparation;
- shortens reads non-uniformly, which distorts insert-size estimates and duplicate detection (`fastp`'s own documentation warns that cutting operations interfere with deduplication, because dedup keys on sequence identity);
- removes less error than modern aligners and variant callers already handle through soft-clipping and base-quality-aware likelihoods.

The defensible default for variant calling is to remove adapters and nothing else, and to let MAPQ and base-quality models handle the rest. Aggressive trimming is defensible for *de novo* assembly with error-intolerant assemblers and for $k$-mer-based methods, where a single wrong base destroys $k$ $k$-mers.

**PolyG trimming** is a chemistry artefact, not a quality issue. Two-channel SBS encodes G as "no signal in either channel", so a cluster that stops producing signal (phasing out, or a dead region of the flow cell) reads as a run of G. `fastp` enables polyG trimming automatically for NextSeq and NovaSeq data (`-g/--trim_poly_g`, minimum run `--poly_g_min_len` default 10). Untrimmed polyG tails map to G-rich regions of the genome and create false coverage peaks there.

```bash
# Variant-calling preset: adapters only, no quality cutting, PE overlap
# detection on, polyG on (NovaSeq), duplication estimated but not removed.
fastp \
  -i sample_R1.fastq.gz -I sample_R2.fastq.gz \
  -o trim_R1.fastq.gz   -O trim_R2.fastq.gz \
  --detect_adapter_for_pe \
  --disable_quality_filtering \
  --trim_poly_g --poly_g_min_len 10 \
  --overrepresentation_analysis \
  --length_required 50 \
  --json sample.fastp.json --html sample.fastp.html \
  --thread 8
```

## Duplicate marking

A duplicate is two or more reads derived from the same original molecule. Three mechanisms produce them, with different consequences.

- **PCR duplicates** arise during library amplification. They are not independent observations, so counting them inflates allele-fraction confidence and can turn a single early-cycle polymerase error into a false variant supported by many reads.
- **Optical duplicates** arise when one cluster is read as two adjacent clusters, or (on patterned flow cells) when a cluster seeds a neighbouring well. They are identified by proximity on the flow cell, which is why the read-name tile and coordinate fields matter.
- **Sequencing duplicates** on patterned flow cells (ExAmp chemistry) arise from a single library molecule seeding multiple wells; these are indistinguishable from optical duplicates by coordinate proximity and are handled by the same `--OPTICAL_DUPLICATE_PIXEL_DISTANCE` parameter at a larger setting (2500 rather than 100).

Picard `MarkDuplicates` keys on the unclipped 5' coordinate and strand of each read, plus the same for its mate, plus the library. Using the *unclipped* 5' position is what makes the key invariant to soft-clipping at the read's start. The highest-quality read in each duplicate set (by summed base quality) is kept unmarked. `samtools markdup` implements the same key with a faster single-pass implementation given coordinate-sorted, `fixmate`-annotated input.

```bash
samtools sort -n -@8 -o qname.bam aln.bam
samtools fixmate -m -@8 qname.bam fixed.bam
samtools sort -@8 -o pos.bam fixed.bam
samtools markdup -@8 --duplicate-count --json -f markdup.json \
  -d 2500 pos.bam marked.bam      # -d 2500 for patterned flow cells
```

### Where duplicate marking fails

Coordinate-based duplicate marking assumes that independent molecules start at distinct positions. That assumption fails outright for:

- **Amplicon and targeted panels.** Every molecule starts at the primer. Marking duplicates by coordinate removes nearly the whole library. Amplicon pipelines must either skip duplicate marking entirely or use UMIs.
- **Very deep coverage of a small target.** At coverage $c$ over a region of length $G$ with reads of length $\ell$, the expected number of reads sharing a start position is $c\ell/G$ per position; once this exceeds 1, coordinate collisions among independent molecules are the norm, not the exception.
- **RNA-seq.** Highly expressed transcripts generate many independent molecules with identical ends. Duplicate removal in RNA-seq systematically compresses the dynamic range of expression, and the standard advice is not to do it without UMIs.
- **Single-cell protocols.** Reads are already collapsed by cell barcode and UMI; coordinate duplicate marking on top double-counts the correction.

The duplicate rate itself is the useful output. It is a direct readout of library complexity: under the Lander-Waterman model, the expected number of distinct molecules observed after $n$ reads from a library of $N$ molecules is $N(1 - e^{-n/N})$, so the observed duplicate rate at the sequenced depth extrapolates to the yield of sequencing deeper. `preseq lc_extrap` fits this curve and answers the only question that matters operationally: whether another lane would produce new molecules or re-read the ones already seen.

## UMI handling

A unique molecular identifier is a random oligo ligated to each molecule before amplification, so that duplicates can be identified by tag rather than by coordinate. This solves the amplicon and RNA-seq cases above and enables consensus calling, which pushes the error floor below the per-base sequencing error rate.

The complication is that the UMI is sequenced too, and is therefore subject to the same errors as the insert. Collapsing by exact UMI match splits each molecule's read family into a large exact group plus a halo of one-error variants, inflating the molecule count. Collapsing by UMI similarity merges distinct molecules whose tags happen to be adjacent.

`UMI-tools`' **directional** method resolves this with an asymmetric rule: a directed edge $u \to v$ exists when $d_H(u,v) \le 1$ and $\mathrm{count}(u) \ge 2\,\mathrm{count}(v) - 1$. The counts encode the PCR model. A tag one edit away and at least twice as rare is an error on the abundant tag; a tag one edit away at comparable abundance is a second molecule. Connected components under this relation, explored from the most abundant node outward, are the molecules.

The naive implementation is $O(N^2)$ in the number of distinct UMIs at a position, which is prohibitive at the $10^6$-$10^8$ scale of deep targeted panels. `UMICollapse` (Liu, *PeerJ*, 2019) accelerates the neighbour query with $n$-gram blocking, BK-trees over Hamming distance, and $n$-gram-partitioned BK-trees, reporting around 3x over `UMI-tools` with multiple alignment positions (41.46 to 8.732 time units at 1.34 M unique UMIs; 889.42 to 271.31 at 118.7 M) and far more at a single position, where `UMI-tools` exceeded 1200 time units at 1.1 M UMIs while `UMICollapse` finished in 26.36.

The blocking idea is one line of reasoning: two strings at Hamming distance $\le 1$ must agree exactly on at least one of two halves, so candidate neighbours come from two hash lookups rather than from $N$ comparisons.

```rust
use std::collections::HashMap;

/// UMI-tools' `directional` collapse, with n-gram blocking in place of the
/// all-pairs scan. An edge u -> v exists when d_H(u, v) <= 1 and
/// count(u) >= 2*count(v) - 1.
pub struct Directional {
    k: usize,
}

impl Directional {
    pub fn new(umi_len: usize) -> Self {
        assert!(umi_len >= 2);
        Self { k: umi_len }
    }

    /// Returns one (representative UMI, summed read count) pair per molecule.
    pub fn collapse(&self, counts: &HashMap<Vec<u8>, u64>) -> Vec<(Vec<u8>, u64)> {
        let mut umis: Vec<(&Vec<u8>, u64)> = counts.iter().map(|(u, c)| (u, *c)).collect();
        // Descending count, then lexicographic, so the result is deterministic.
        umis.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        let n = umis.len();

        // Block on each half of the UMI.
        let mid = self.k / 2;
        let mut blocks: [HashMap<&[u8], Vec<usize>>; 2] = [HashMap::new(), HashMap::new()];
        for (i, (u, _)) in umis.iter().enumerate() {
            blocks[0].entry(&u[..mid]).or_default().push(i);
            blocks[1].entry(&u[mid..]).or_default().push(i);
        }

        let mut assigned = vec![usize::MAX; n];
        let mut stack: Vec<usize> = Vec::new();
        let mut out: Vec<(Vec<u8>, u64)> = Vec::new();

        for root in 0..n {
            if assigned[root] != usize::MAX {
                continue;
            }
            assigned[root] = root;
            let mut total = 0u64;
            stack.push(root);
            while let Some(u) = stack.pop() {
                total += umis[u].1;
                let (useq, ucount) = (umis[u].0, umis[u].1);
                for (h, key) in [(0usize, &useq[..mid]), (1, &useq[mid..])] {
                    let Some(cands) = blocks[h].get(key) else { continue };
                    for &v in cands {
                        if assigned[v] != usize::MAX {
                            continue;
                        }
                        // count(u) >= 2*count(v) - 1, without underflow at 0.
                        if ucount + 1 < 2 * umis[v].1 {
                            continue;
                        }
                        if hamming_le1(useq, umis[v].0) {
                            assigned[v] = root;
                            stack.push(v);
                        }
                    }
                }
            }
            out.push((umis[root].0.clone(), total));
        }
        out
    }
}

#[inline]
fn hamming_le1(a: &[u8], b: &[u8]) -> bool {
    debug_assert_eq!(a.len(), b.len());
    let mut diff = 0u32;
    for (x, y) in a.iter().zip(b) {
        if x != y {
            diff += 1;
            if diff > 1 {
                return false;
            }
        }
    }
    true
}
```

On 20 000 simulated 12-nt-UMI molecules amplified to 323 029 reads across 34 836 distinct observed UMIs, this returns results identical to an all-pairs implementation of the same rule, in 30.3 ms against 6262.7 ms, a 206x speedup on that input.

### UMI failure modes

**Collisions.** With a $k$-nt UMI there are $N = 4^k$ tags. Drawing $n$ molecules, the expected number of exact collisions is approximately $n^2/2N$, but the directional rule merges anything within Hamming distance 1, and a $k$-mer has $3k$ such neighbours, so the expected number of merged *distinct* molecules is bounded above by $3k \cdot n^2 / 2N$. For $k = 12$ ($N = 16\,777\,216$):

| Molecules at one locus | Exact-collision loss | Upper bound, $d_H \le 1$ merge loss |
|---|---|---|
| 1 000 | 0.003% | 0.11% |
| 10 000 | 0.030% | 1.07% |
| 20 000 | 0.060% | 2.15% |
| 100 000 | 0.298% | 10.73% |

The bound is loose because the count-asymmetry condition must also hold: in the simulation above, 20 000 true molecules collapsed to 19 705, a 1.5% loss against the 2.15% bound. The operational consequence is that UMI length must be chosen against the expected molecules per locus, and that deep targeted panels with a 8-nt UMI ($N = 65\,536$) undercount molecules severely.

**Chimeras.** Template switching during PCR joins a UMI from one molecule to an insert from another. These appear as a UMI family with internally inconsistent sequence and are why consensus callers (`fgbio CallMolecularConsensusReads`) report family-level disagreement rates rather than silently taking a majority vote.

**Index hopping.** On ExAmp patterned flow cells, free adapter in the pool can prime a different library's index. Unique dual indices make hopped reads unassignable rather than misassigned, which converts a silent error into a yield loss. UMIs do not fix index hopping; they are per-molecule, not per-sample.

**Duplex consensus.** Ligating UMIs so that both strands of a duplex carry recoverable tags (`fgbio GroupReadsByUmi --strategy=paired`) allows a consensus to be formed independently per strand and then across strands. An error present on one strand only is removed, and the damage artefacts that matter most are exactly of that kind: 8-oxoG causes G→T on one strand only, and formalin-induced deamination causes C→T on one strand only. Requiring agreement between independently formed strand consensuses is the mechanism behind duplex sequencing's error rate, which is orders of magnitude below the per-base sequencing error rate, at a read-count cost of roughly an order of magnitude.

## Contamination screening

Three different problems carry the name.

**Cross-species contamination** is identified by taxonomic classification of a read subsample (`Kraken2` against a standard database, or `FastQ Screen` against a handful of aligner indices). Interpretation requires care: database composition determines what can be found, low-level hits to common lab contaminants (*Mycoplasma*, *Cutibacterium*, PhiX spike-in, human from the operator) are near-universal, and a classifier that reports a taxon absent from its database reports nothing.

**Cross-sample human DNA contamination** needs a different instrument because the contaminant is the same species. `VerifyBamID2` (Zhang et al., *Genome Research*, 2020) models the observed reads as a $(1-\alpha):\alpha$ mixture of intended and contaminating reads and maximises a joint likelihood $L(\alpha, x_1, x_2)$ over the contamination rate and the ancestry coordinates $x_1, x_2$ of both samples in a reference PC space. Individual-specific allele frequencies enter as a linear function of PC coordinates,

$$ f_i(x) = \tfrac{1}{2}\,u_i^{(K)} D^{(K)} x^{\mathsf T} + \mu_i, $$

with $u^{(K)}, D^{(K)}$ from an SVD of the mean-centred reference genotype matrix (1000 Genomes or HGDP) and $\mu_i$ the pooled frequency; ancestry is fitted by Nelder-Mead with $K=4$ PCs by default, first under $x_1 = x_2$ and then allowing unequal ancestry, choosing between the two by AIC.

The ancestry term is the whole point. Against the original `verifyBamID` run with fixed population frequencies, relative deviation $|\hat\alpha/\alpha - 1|$ fell by 80% (range 73%-88%) and MSE by 92% (86%-97%). Using African frequencies on East Asian samples contaminated at 10% produced an average estimate of 2.9%: a mismatched frequency panel does not add noise, it adds a large downward bias. Marker count sets the floor: MSE of relative deviation at 1%, 2% and 5% contamination was 0.02/0.01/0.01 with 100 000 variants, 0.11/0.04/0.01 with 10 000, and 0.69/0.25/0.11 with 1 000.

```bash
VerifyBamID \
  --SVDPrefix resource/1000g.phase3.100k.b38.vcf.gz.dat \
  --Reference GRCh38_full_analysis_set_plus_decoy_hla.fa \
  --BamFile marked.bam --NumThread 4 --Output sample.verify
# FREEMIX in sample.verify.selfSM is the contamination estimate.
```

**Sample swaps and mislabelled relationships** are caught by genotype concordance across files from the same individual, which is a different computation again: `Somalier` extracts allele counts at a few thousand informative sites into a compact per-sample sketch and compares sketches pairwise, so a cohort's full relatedness matrix costs one pass per sample plus a cheap all-pairs step on the sketches. Run it across every file claimed to come from one individual (tumour and normal, RNA and DNA, trio members), because a swap inside a project is invisible to any single-sample metric.

The sequencing-depth asymmetry is worth stating: contamination detection needs breadth, not depth. `VerifyBamID2` on 4.3-5.1x 1000 Genomes BAMs with 100 000 markers took 20.5 min single-threaded (8.0 min with four threads) at 528 MB peak memory; on 31-32x InPSYght genomes the same marker set took 155.6 min single-threaded (96 min with four threads). Subsampling deep BAMs before contamination estimation costs nothing in accuracy and most of the run time.

## Coverage uniformity

Mean depth is almost uninformative, because the quantity that determines whether a variant is callable is the depth at the *worst* covered positions in the target.

```python
import numpy as np

def fold80(depths, weights=None):
    """Fold-80 base penalty: mean depth divided by the depth at which 80% of
    targeted bases are covered at least that deeply. 1.0 is perfectly even."""
    d = np.asarray(depths, dtype=np.float64)
    w = np.ones_like(d) if weights is None else np.asarray(weights, float)
    order = np.argsort(d)
    d, w = d[order], w[order]
    cw = np.cumsum(w) / w.sum()
    i = np.searchsorted(cw, 0.20, side="left")      # depth the top 80% exceed
    d80 = d[min(i, len(d) - 1)]
    mean = np.average(d, weights=w)
    return float(mean / d80) if d80 > 0 else float("inf")

def evenness(depths):
    """Coverage evenness score (Mokry et al. 2010): one minus the fraction of
    the mean that would have to be redistributed to make coverage uniform.
    Insensitive to the mean, unlike the coefficient of variation."""
    d = np.asarray(depths, dtype=np.float64)
    m = d.mean()
    if m == 0:
        return 0.0
    below = d[d <= m]
    return float(1.0 - (len(below) - below.sum() / m) / len(d))

def gc_bias(depths, gc, nbins=20):
    """Normalised depth as a function of local GC fraction. A flat curve means
    no GC bias; the PCR signature is unimodal, peaking near the polymerase's
    preferred GC and falling at both extremes."""
    d = np.asarray(depths, float)
    g = np.asarray(gc, float)
    edges = np.linspace(0.0, 1.0, nbins + 1)
    idx = np.clip(np.digitize(g, edges) - 1, 0, nbins - 1)
    out = np.full(nbins, np.nan)
    overall = d.mean()
    for b in range(nbins):
        sel = d[idx == b]
        if sel.size:
            out[b] = sel.mean() / overall
    return 0.5 * (edges[:-1] + edges[1:]), out
```

Fold-80 has a floor that is not 1.0. Poisson sampling alone, at mean depth 30 over 200 000 positions, gives Fold-80 1.199 and evenness 0.927 with no position below 10x; imposing a Gaussian GC-dependent rate centred at GC 0.45 with $\sigma = 0.16$ on the same simulation drops mean depth to 21.01, raises Fold-80 to 1.751, drops evenness to 0.815, and leaves 14.5% of positions below 10x, with the normalised GC-depth curve spanning 0.006 to 1.407 across the GC range. Reading Fold-80 without the Poisson floor for the target depth leads to chasing non-existent bias; the floor falls as $1 + O(c^{-1/2})$, so a Fold-80 of 1.2 is unremarkable at 30x and alarming at 300x.

`mosdepth` computes per-base and per-region depth in a single pass over a coordinate-sorted BAM/CRAM and emits the cumulative distribution directly, which is the input these metrics need:

```bash
mosdepth --by targets.bed --fast-mode --no-per-base \
         --thresholds 1,10,20,30 --threads 4 sample marked.cram
# sample.thresholds.bed.gz gives, per target, the bases at >=1x, >=10x, ...
# sample.mosdepth.region.dist.txt gives the cumulative coverage distribution.
```

Three shapes of non-uniformity have distinct causes and distinct remedies. PCR GC bias is unimodal in GC and is fixed upstream (PCR-free libraries, or a polymerase and cycling protocol with flatter GC response); it cannot be corrected computationally without assuming the bias model. Capture bias is probe-specific, spatially clustered on the target set, and reproducible across samples prepared with the same panel, which makes it correctable by a panel-of-normals ratio. Mappability-driven dropout is reference-determined, identical across all samples, and fixed only by changing the reference (Ch. 29) or by excluding the region.

## Assembling the pipeline

```nextflow
nextflow.enable.dsl = 2

process FASTP {
    tag   "${meta.id}"
    cpus  8
    input:  tuple val(meta), path(reads)
    output: tuple val(meta), path("*.trim.R{1,2}.fastq.gz"), emit: reads
            tuple val(meta), path("*.fastp.json"),           emit: json
    script:
    """
    fastp -i ${reads[0]} -I ${reads[1]} \\
        -o ${meta.id}.trim.R1.fastq.gz -O ${meta.id}.trim.R2.fastq.gz \\
        --detect_adapter_for_pe --disable_quality_filtering \\
        --trim_poly_g --overrepresentation_analysis \\
        --length_required 50 --thread ${task.cpus} \\
        --json ${meta.id}.fastp.json --html ${meta.id}.fastp.html
    """
}

process KRAKEN2 {
    tag   "${meta.id}"
    cpus  8
    input:  tuple val(meta), path(reads)
            path db
    output: tuple val(meta), path("*.kraken.report"), emit: report
    script:
    """
    seqtk sample -s42 ${reads[0]} 200000 > sub_1.fq
    seqtk sample -s42 ${reads[1]} 200000 > sub_2.fq
    kraken2 --db ${db} --threads ${task.cpus} --paired \\
        --report ${meta.id}.kraken.report sub_1.fq sub_2.fq > /dev/null
    """
}

process MARKDUP {
    tag   "${meta.id}"
    cpus  8
    input:  tuple val(meta), path(bam)
    output: tuple val(meta), path("*.marked.bam"), path("*.marked.bam.bai"), emit: bam
            tuple val(meta), path("*.markdup.json"),                         emit: metrics
    script:
    """
    samtools sort -n -@${task.cpus} ${bam} \\
      | samtools fixmate -m -@${task.cpus} - - \\
      | samtools sort -@${task.cpus} -o pos.bam -
    samtools markdup -@${task.cpus} -d 2500 --json \\
        -f ${meta.id}.markdup.json pos.bam ${meta.id}.marked.bam
    samtools index ${meta.id}.marked.bam
    """
}

process CONTAMINATION {
    tag   "${meta.id}"
    cpus  4
    input:  tuple val(meta), path(bam), path(bai)
            path svd_files          // <prefix>.{UD,mu,bed,V} staged together
            val  svd_prefix
            tuple path(fasta), path(fai)
    output: tuple val(meta), path("*.selfSM"), emit: freemix
    script:
    """
    VerifyBamID --SVDPrefix ${svd_prefix} \\
        --Reference ${fasta} --BamFile ${bam} \\
        --NumThread ${task.cpus} --Output ${meta.id}.verify
    """
}

process MOSDEPTH {
    tag   "${meta.id}"
    cpus  4
    input:  tuple val(meta), path(bam), path(bai)
            path targets
    output: tuple val(meta), path("*.mosdepth.*.dist.txt"), path("*.thresholds.bed.gz"),
            emit: coverage
    script:
    """
    mosdepth --by ${targets} --fast-mode --no-per-base \\
        --thresholds 1,10,20,30 --threads ${task.cpus} ${meta.id} ${bam}
    """
}

process MULTIQC {
    cpus 1
    input:  path report_files
    output: path "multiqc_report.html",       emit: report
            path "multiqc_data/*",            emit: data
    script:
    """
    multiqc --force --filename multiqc_report.html .
    """
}

workflow QC {
    take:
        samples            // channel: [ meta, [r1, r2] ]
        kraken_db          // path
        svd_files          // path, collected
        svd_prefix         // val
        reference          // [ fasta, fai ]
        targets            // path
        aligner_index      // path
    main:
        FASTP(samples)
        KRAKEN2(FASTP.out.reads, kraken_db)
        aligned = ALIGN(FASTP.out.reads, aligner_index)     // Ch. 23
        MARKDUP(aligned)
        CONTAMINATION(MARKDUP.out.bam, svd_files, svd_prefix, reference)
        MOSDEPTH(MARKDUP.out.bam, targets)

        MULTIQC(
            FASTP.out.json
              .mix(KRAKEN2.out.report)
              .mix(MARKDUP.out.metrics)
              .mix(CONTAMINATION.out.freemix)
              .mix(MOSDEPTH.out.coverage.map { [ it[0], [ it[1], it[2] ] ] })
              .map { it[1] }
              .flatten()
              .collect()
        )
    emit:
        bam    = MARKDUP.out.bam
        report = MULTIQC.out.report
}
```

The ordering constraints that the DAG encodes are not arbitrary: adapter removal precedes alignment because adapter sequence breaks alignment; duplicate marking follows alignment and `fixmate` because the key needs mate coordinates; contamination estimation follows duplicate marking because duplicates bias allele fractions; coverage uniformity is computed on the marked, not deduplicated, file because whether duplicates count toward depth depends on the downstream question.

Two gates belong at the end of QC, before any sample enters analysis. A `FREEMIX` above roughly 0.01-0.02 makes germline heterozygous calls unreliable and somatic calls at low variant allele fraction worthless. A `Somalier` relatedness matrix inconsistent with the stated pedigree invalidates everything downstream, and no amount of filtering repairs it. Failing a sample at this point is cheap; discovering the failure after variant calling, annotation and interpretation is not.
