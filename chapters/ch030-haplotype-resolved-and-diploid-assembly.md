# Chapter 30 - Haplotype-Resolved and Diploid Assembly

- [Output formats and what each one is](#output-formats-and-what-each-one-is)
  - [Phasing error metrics](#phasing-error-metrics)
- [hifiasm](#hifiasm)
  - [The phased assembly graph](#the-phased-assembly-graph)
  - [Trio binning on parental k-mers](#trio-binning-on-parental-k-mers)
  - [Hi-C phasing as max-cut](#hi-c-phasing-as-max-cut)
  - [Ultralong mode: the double graph](#ultralong-mode-the-double-graph)
- [Verkko](#verkko)
- [What the two approaches cost and deliver](#what-the-two-approaches-cost-and-deliver)
  - [Reported outcomes on HG002](#reported-outcomes-on-hg002)
- [Hybrid strategies and when to use what](#hybrid-strategies-and-when-to-use-what)
  - [Failure modes common to both](#failure-modes-common-to-both)

A diploid genome is two genomes. Collapsing them into one consensus discards every heterozygous site's phase, every allele-specific regulatory relationship, and the copy number of any locus where the two haplotypes differ. The practical target is a *haplotype-resolved* assembly: two sets of contigs, each contig drawn entirely from one haplotype, each set covering one complete parental genome. The reads available are individually too short to span the repeats that separate haplotype-distinguishing variants, too error-prone to resolve those variants, or both, and the methods below exist to bridge that gap.

## Output formats and what each one is

Four distinct output conventions are in circulation and conflating them makes benchmark comparisons meaningless.

**Primary/alternate.** One long "primary" assembly plus a dump of leftover blocks. The primary assembly switches haplotype at every phase block boundary, so it is a mosaic, not a haplotype. The alternate assembly is fragmented. For HG002 with HiFi alone, hifiasm's primary/alternate output has contig N50 68.0 Mbp and 0.4 Mbp respectively, with hamming error 22.20% on the primary (Cheng et al. 2022, Table 1). A primary assembly represents one *path*, not one haplotype.

**Dual.** A pair of non-redundant primary assemblies, each covering a complete haplotype's worth of sequence but each still haplotype-switching. hifiasm's HiFi-only dual output for HG002 gives N50 46.3/56.2 Mbp with hamming error 24.00/25.39%. Dual assembly is the right default when no phasing data exist: it is complete and contiguous, and it does not pretend to be phased.

**Fully phased (trio or Hi-C).** Every contig assigned to one haplotype. hifiasm with Hi-C on HG002 gives N50 57.6/44.9 Mbp at hamming error 0.89/0.99%; with trio binning, 57.2/53.1 Mbp at 0.80/0.75%.

**Partially phased ("bp").** hifiasm's HiFi-only default, which emits long phased blocks without a global haplotype assignment. The file prefix `bp` distinguishes these from `dip` (trio) and `hic` outputs.

### Phasing error metrics

Two metrics, with different failure semantics. Both are computed by `yak` or Merqury against parental k-mer sets.

*Hamming error rate* measures global mis-assignment. With $p_i$ and $m_i$ the counts of paternal- and maternal-specific 31-mers on contig $i$,

$$H = \frac{\sum_i \min\{p_i, m_i\}}{\sum_i (p_i + m_i)}.$$

A contig built entirely from the wrong parent contributes nothing to $H$ (its minority count is zero), so $H$ measures *mixing within contigs*, not misbinning of whole contigs. Hi-C phasing's inability to label partitions parentally shows up as whole chromosomes swapped between output files, which $H$ does not penalize and which is biologically harmless for most uses.

*Switch error rate* is the fraction of adjacent parental-specific k-mer pairs along a contig that come from different parents. A single switch costs one event in switch error and up to 50% of the contig in hamming error, so the two metrics diverge sharply: a long haplotype swap mid-contig is a low switch-error, high-hamming-error event, while scattered local flips are the reverse. Report both.

## hifiasm

### The phased assembly graph

hifiasm (Cheng et al., *Nat Methods*, 2021) first error-corrects HiFi reads with a haplotype-aware procedure that preserves heterozygous differences rather than smoothing them to consensus, then builds a string graph in which each node is a unitig and each edge an overlap (Ch. 24). The defining property is that unitigs are phase-pure: a correctly built hifiasm unitig does not switch haplotype internally. Nodes partition into heterozygous unitigs, which occur as bubble sides with roughly half the homozygous coverage, and homozygous unitigs at full coverage. Haplotype-resolved assembly then reduces to assigning a phase $\delta_t \in \{+1,-1\}$ to every heterozygous unitig and spelling contigs from same-phase unitigs, a procedure hifiasm calls graph binning.

The graph is emitted as GFA (Ch. 27). `prefix.r_utg.gfa` is the raw unitig graph retaining all haplotype information; `prefix.p_utg.gfa` has small bubbles popped (somatic mutations and noise, popped on coverage, influenced by `--hom-cov`); `prefix.*.p_ctg.gfa` are contig graphs. The `A` lines record which reads built each unitig, with an `HG:A:` tag carrying haplotype status (`p` paternal/hap1, `m` maternal/hap2, `a` non-binnable), which is what makes the phasing auditable.

| Output | Mode | Meaning |
|---|---|---|
| `*.r_utg.gfa` | always | raw unitig graph, all haplotypes retained |
| `*.p_utg.gfa` | always | unitig graph, small bubbles popped |
| `*.bp.hap{1,2}.p_ctg.gfa` | HiFi only (default) | partially phased haplotype contigs |
| `*.dip.hap{1,2}.p_ctg.gfa` | trio (`-1`, `-2`) | fully phased paternal / maternal |
| `*.hic.hap{1,2}.p_ctg.gfa` | Hi-C (`--h1`, `--h2`) | fully phased hap1 / hap2 |
| `*.p_ctg.gfa` + `*.a_ctg.gfa` | `--primary` or `-l0` | primary and alternate |
| `*.lowQ.bed` | always | low-quality regions |

### Trio binning on parental k-mers

Trio binning (Koren et al., *Nat Biotechnol*, 2018) inverts the usual order: partition the reads by haplotype first, then assemble each bin independently, so that each assembly problem is haploid. The partition comes from *hapmers*, k-mers present in exactly one parent's short-read data and absent from the other's, intersected with the child's own k-mers so that parental sequencing errors do not generate spurious markers.

Two toolchains produce these. For hifiasm, `yak`:

```bash
yak count -b37 -t 32 -o pat.yak paternal_R1.fastq.gz paternal_R2.fastq.gz
yak count -b37 -t 32 -o mat.yak maternal_R1.fastq.gz maternal_R2.fastq.gz

hifiasm -o HG002.trio -t 48 -1 pat.yak -2 mat.yak HG002.hifi.fastq.gz
```

`-b37` sets the Bloom filter size used to discard singleton k-mers, the dominant source of error k-mers in Illumina data. For Verkko and Merqury, `meryl`, with homopolymer compression to match the compressed space the assembler works in:

```bash
meryl count compress k=30 threads=32 memory=64 maternal/*.fastq.gz output maternal_compress.k30.meryl
meryl count compress k=30 threads=32 memory=64 paternal/*.fastq.gz output paternal_compress.k30.meryl
meryl count compress k=30 threads=32 memory=64    child/*.fastq.gz output    child_compress.k30.meryl

$MERQURY/trio/hapmers.sh \
  maternal_compress.k30.meryl \
  paternal_compress.k30.meryl \
     child_compress.k30.meryl
```

hifiasm does not bin reads. It bins graph nodes, labelling each unitig by the parental origin of the hapmers its constituent reads carry. This is strictly better than read binning: a read from a homozygous region carries no hapmer and cannot be binned, but the unitig it sits in can be placed by its neighbours in the graph. Read-level trio binning sends such reads to both bins or neither, which fragments both assemblies at every homozygous tract longer than a read.

The limits are structural. Hapmers require sequencing both parents, which is unavailable for most samples and impossible for many. Hapmer density tracks heterozygosity, so an inbred or low-heterozygosity sample yields few markers and long marker-free tracts. Markers vanish entirely in regions homozygous in the child, where no amount of parental data distinguishes the haplotypes because they are identical.

### Hi-C phasing as max-cut

Without parents, long-range phase must come from the sample itself. hifiasm's Hi-C mode indexes only *unique* 31-mers in the assembly graph, since in a diploid graph of roughly twice the haploid size most 31-mers have two copies and only the unique ones carry haplotype-specific alleles. Hi-C read pairs are mapped to those k-mers without base-level alignment; pairs matching fewer than two non-overlapping unique 31-mers are discarded as uninformative.

A mapping is *cis* when the Hi-C read lies in the same phase as the unitig, and *trans* when HiFi reads at the mapping position have trans overlaps with reads on another unitig, placing the Hi-C read on that unitig's opposite phase. With $x_{rt} \in \{+1,-1,0\}$ encoding cis, trans and absent for pair $r$ on unitig $t$, and $\varepsilon_r$ the probability that the pair spans the two homologous haplotypes rather than one,

$$\log L(\vec{\delta}) = C + \tfrac{1}{2}\sum_{s,t}\delta_s\delta_t\left(W_{st} - \overline{W}_{st}\right),$$

with $W_{st} = \sum_{r:\, x_{rs}x_{rt}=1} w_r$, $\overline{W}_{st} = \sum_{r:\, x_{rs}x_{rt}=-1} w_r$ and weight $w_r = \log\frac{1-\varepsilon_r}{\varepsilon_r}$. This is an Ising Hamiltonian, and maximizing it is a graph max-cut. Because $\varepsilon_r$ depends on the ligation insert size, hifiasm fits $\varepsilon(d)$ iteratively: initialize all pairs as cis, optimize, measure the trans fraction among pairs grouped by graph distance $d$, refit, repeat.

The HiFi-only dual mode uses the same machinery with a different observable. Let $U_{st}$ count *trans read overlaps* between unitigs $s$ and $t$, overlaps between reads from different haplotypes. Maximizing

$$F(\vec{\delta}) = -\sum_{s,t}\delta_s\delta_t U_{st}$$

maximizes similarity *across* the two output sets, equivalently minimizing redundancy within each, which is exactly the non-redundant dual assembly property.

Max-cut is NP-hard; hifiasm solves it by iterated local search with perturbation, 5,000 restarts by default. The inner loop is a gain computation over a node's incident edges, run millions of times, which is the kind of kernel that belongs in a systems language (Ch. 17):

```rust
/// Iterated local search for the Ising/max-cut unitig phasing objective
/// F(d) = -sum_{s<t} d_s d_t w_st, maximized over d in {-1,+1}^n.
///
/// `adj` must be symmetric: both (s -> t) and (t -> s) carry weight w_st.
/// w_st is net *trans* support, so a positive weight pushes the two unitigs
/// into opposite phases. That is hifiasm's U_st (trans read overlaps) in the
/// HiFi-only objective, and W_bar_st - W_st from the Hi-C log-likelihood,
/// whose sign convention is the reverse of this one.
pub struct PhaseSolver {
    adj: Vec<Vec<(u32, f64)>>,
    phase: Vec<i8>,
    best: Vec<i8>,
    best_score: f64,
    rng: u64,
}

impl PhaseSolver {
    pub fn new(adj: Vec<Vec<(u32, f64)>>, seed: u64) -> Self {
        let n = adj.len();
        PhaseSolver { adj, phase: vec![1i8; n], best: vec![1i8; n],
                      best_score: f64::NEG_INFINITY, rng: seed | 1 }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        // xorshift64*; deterministic given the seed.
        let mut x = self.rng;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        self.rng = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Change in F from flipping node t: F counts each edge once, and
    /// flipping t negates every term containing t.
    #[inline]
    fn gain(&self, t: usize) -> f64 {
        let dt = self.phase[t] as f64;
        let mut local = 0.0;
        for &(u, w) in &self.adj[t] {
            local += w * dt * (self.phase[u as usize] as f64);
        }
        2.0 * local // -(-local) - (-local) = +2*local
    }

    fn score(&self) -> f64 {
        let mut s = 0.0;
        for t in 0..self.adj.len() {
            let dt = self.phase[t] as f64;
            for &(u, w) in &self.adj[t] {
                if (u as usize) > t {
                    s -= w * dt * (self.phase[u as usize] as f64);
                }
            }
        }
        s
    }

    fn descend(&mut self) {
        loop {
            let mut improved = false;
            for t in 0..self.adj.len() {
                if self.gain(t) > 0.0 {
                    self.phase[t] = -self.phase[t];
                    improved = true;
                }
            }
            if !improved { break; }
        }
    }

    pub fn solve(&mut self, restarts: usize, perturb_frac: f64) -> &[i8] {
        let n = self.adj.len();
        for t in 0..n {
            self.phase[t] = if self.next_u64() & 1 == 0 { 1 } else { -1 };
        }
        for _ in 0..restarts {
            self.descend();
            let s = self.score();
            if s > self.best_score {
                self.best_score = s;
                self.best.copy_from_slice(&self.phase);
            }
            // Perturb the incumbent best rather than restarting blind.
            self.phase.copy_from_slice(&self.best);
            let k = ((n as f64) * perturb_frac).max(1.0) as usize;
            for _ in 0..k {
                let t = (self.next_u64() % (n as u64)) as usize;
                self.phase[t] = -self.phase[t];
            }
        }
        self.phase.copy_from_slice(&self.best);
        &self.best
    }
}
```

Hi-C phasing has three characteristic failure modes. It cannot assign parental labels, because maternal and paternal chromosomes are indistinguishable in the offspring's nuclei; the two output sets are haplotype 1 and haplotype 2 per chromosome, arbitrarily oriented. Contact frequency decays with genomic distance, so confidence drops across long homozygous tracts and in centromeres where contact maps are sparse and structurally atypical. And the formulation assumes diploidy: hifiasm's sterlet assembly has a noticeably elevated hamming error attributed to residual tetraploidy at several chromosome ends, where the bipartition assumption is simply false.

Increasing Hi-C coverage does not fix these. hifiasm's HG002 assemblies at 30x, 60x and 90x Hi-C have switch error 0.91/0.90, 0.89/0.88 and 0.86/0.89 percent respectively: roughly 30x of Hi-C saturates the signal, and the residual error is structural, not statistical.

### Ultralong mode: the double graph

hifiasm (UL) (Cheng et al., *Nat Methods*, 2024; arXiv 2306.03399) adds ONT ultra-long reads through a construction that avoids ever computing all-versus-all overlaps among the noisy reads. It builds **two** string graphs and merges them.

1. **Accurate backbone.** The HiFi string graph, as before, but with ultra-long-to-HiFi alignments used to address the *contained read* problem. A contained read is wholly covered by another read's overlap; string graph implementations delete contained reads, because edges encode prefix-to-suffix overlaps. Deleting them breaks the graph where a read is redundant for one haplotype and critical for the other. hifiasm (UL) builds the graph including contained reads, aligns ultra-long reads to it, and keeps a contained read only when ultra-long alignment paths must traverse it. The same alignments give per-edge support counts, which prevent the length-based edge-pruning heuristics of hifiasm and HiCanu from over-cutting real edges or retaining spurious ones.

2. **Integer encoding.** Each ultra-long read is aligned to the HiFi graph (linear alignments chained in graph space using minigraph's approach, Ch. 23), and reduced to the *sequence of node identifiers* on its alignment path. Bases are discarded. A 150 kbp read becomes a sequence of a few tens of integers.

3. **Integer graph.** A string graph over those integer sequences, with edges from *exact* integer-space overlaps. Base-level error has already been absorbed by the alignment to the accurate HiFi graph, so no inexact alignment is needed, and the all-versus-all step that dominates long-read assembly cost disappears. Aggressive graph cleaning is applied, justified by ultra-long reads being long enough to traverse most repeats.

4. **Merge.** Non-branching paths in the integer graph are integer contigs: paths through the original HiFi graph that untangle it. hifiasm (UL) removes from the HiFi graph every node appearing on an integer contig, then splices the integer contigs back in with edges to the remaining nodes. A homozygous node may appear multiple times in the final graph, which is how the construction represents a repeat traversed differently by the two haplotypes.

Phasing (trio or Hi-C) is applied to this merged graph with the same graph-binning machinery, so ultralong integration and phasing are orthogonal.

```bash
# Filter UL reads first: reads below ~50-100 kb add little beyond HiFi
seqkit seq -m 100000 ont_ul.fastq.gz > ont_ul.100k.fasta

# Hi-C phased, with UL
hifiasm -o HG002.ulhic -t 48 \
  --h1 hic_R1.fastq.gz --h2 hic_R2.fastq.gz \
  --hom-cov 60 --ul ont_ul.100k.fasta HG002.hifi.fastq.gz

# Trio phased, with UL
hifiasm -o HG002.ultrio -t 48 -1 pat.yak -2 mat.yak \
  --hom-cov 60 --ul ont_ul.100k.fasta HG002.hifi.fastq.gz
```

`--hom-cov` matters more than it looks. hifiasm infers homozygous coverage automatically, and when that inference is wrong (common in high-heterozygosity, aneuploid or contaminated samples) bubble popping and purge decisions go wrong systematically. Set it from the k-mer spectrum (Ch. 32) rather than trusting the default on any non-standard sample. Purge level `-l` (0 to 3, default 3 for non-trio and 0 for trio) and similarity threshold `-s` control haplotig purging; trio mode permits only levels 0 and 1, since purging is redundant when reads are already binned.

## Verkko

Verkko (Rautiainen et al., *Nat Biotechnol*, 2023; PMC10427740) descends directly from the manual CHM13 effort and uses a multiplex de Bruijn graph (Ch. 24) rather than a string graph.

**Graph construction (MBG).** HiFi reads are homopolymer-compressed and error-corrected following HiCanu's procedure; MBG additionally compresses microsatellites with 2-6 bp units internally. It builds a sparse de Bruijn graph using closed syncmers with initial $k = 1001$ by default, stores sequence on nodes, threads reads through the graph, and increases $k$ locally (up to 15,000 by default) to resolve nodes, which is the multiplex de Bruijn construction of Bankevich et al. Resolution runs at coverage threshold 2, then 1, removing tips and crosslinks. The result is the *LA graph* (long-accurate).

**Ultra-long alignment (GraphAligner).** Ultra-long reads are compressed identically and aligned to the LA graph. Verkko's GraphAligner changes seeding to maximal exact matches over an FM-index and uses a banded sparse Smith-Waterman formulation, aligning in both directions and keeping the better result, which improves alignment near bubbles where the greedy formulation commits early to the wrong side.

**ONT resolution.** Tips are joined into gap fills when at least 3 ultra-long reads support the join by default, with gap length from the median read-supported estimate. Unique nodes are identified from coverage and path consistency, then connected by *bridges* derived from ultra-long read paths. Tangles are resolved once their unique nodes and high-coverage elements are bridged, and multiplex resolution is rerun using the ultra-long paths. Tips are clipped and coverage estimates remove sequencing-error bubbles. The result is the *ULA graph*.

**Path finding (Rukki).** Rukki labels nodes maternal or paternal from haplotype-specific markers, seeds haplotype paths on nodes longer than 500 kbp, and extends them, scaffolding across bubbles, loop tangles and coverage breaks. The crucial consequence of this ordering: phasing is applied *after* LA and UL resolution, so a switch error introduced during graph construction is not corrected by Rukki.

**Consensus.** Final graph elements are mapped back to MBG nodes, HiFi reads are laid out on nodes, and consensus is called with a Canu module. Ultra-long reads contribute only where they filled gaps. Homopolymers are restored at this final stage, which is why homopolymer length is the residual error class in Verkko output (Ch. 33).

```bash
verkko -d asm \
  --hifi hifi/*.fastq.gz \
  --nano ont/*.fastq.gz \
  --hap-kmers paternal_compress.k30.hapmer.meryl \
              maternal_compress.k30.hapmer.meryl \
              trio \
  --screen-human-contaminants \
  --snakeopts "--cores 64"
```

`--screen-human-contaminants` is equivalent to `--screen rDNA rdna.fasta --screen mitochondria mito.fasta --screen EBV ebv.fasta` and exists because rDNA, mitochondria and EBV (from lymphoblastoid cell line transformation) otherwise appear as high-coverage tangles that distort coverage-based decisions genome-wide. Hi-C and Pore-C phasing use `--hic1`/`--hic2` and `--porec`; the 2023 paper predates these and describes Hi-C as requiring externally pre-binned haplotypes, which is how the published benchmarks ran Verkko with gfase.

## What the two approaches cost and deliver

| | hifiasm (UL) | Verkko |
|---|---|---|
| Graph formalism | double string graph (HiFi + integer UL) | multiplex de Bruijn (MBG) |
| UL integration | reduce reads to node-ID sequences, build second graph, merge | align reads to graph, bridge unique nodes, re-resolve |
| Phasing | graph binning on max-cut (Hi-C) or hapmers (trio), on merged graph | Rukki paths over hapmer-labelled nodes, after resolution |
| Polyploid | yes (graph binning with genetic map; experimental Hi-C) | no |
| Output | contigs, GFA | contigs, scaffolds, GFA |
| Cost (HPRC human, cloud) | 8-15x cheaper per sample | baseline |

The hifiasm (UL) benchmark covered 22 HPRC samples, 132 assembled haplotypes. On lower-coverage HPRC Year-1 data, hifiasm (UL) produced more contiguous assemblies and multiple telomere-to-telomere contigs where Verkko produced none, though Verkko produced chromosome-spanning *scaffolds* whose gaps complicate downstream use. On higher-coverage Year-2 data the two were broadly comparable in contiguity, T2T contig count and phasing accuracy, with one systematic difference: Verkko left sequence unassigned to either haplotype under Hi-C phasing, mostly from unpaired sex chromosomes of male samples but also from autosomes, which made Verkko assemblies miss more autosomal genes by asmgene. Verkko also duplicated regions on one haplotype while leaving them blank on the other for HG01099 and HG03710. Cloud cost for three Verkko samples was roughly $300 against roughly $18-42 for hifiasm (UL).

On *Arabidopsis thaliana* Col-0, hifiasm (UL) produced exactly five contigs of 500 kbp or longer, three of them telomere-to-telomere (chromosomes 1, 3, 5), with chromosomes 2 and 4 complete except for their short-arm rDNA arrays; Verkko produced one T2T contig (chromosome 5). hifiasm (UL)'s chromosome 2 contig integrated 294 kbp of mitochondrial DNA near the short-arm telomere, present in the data producers' own assembly but absent from the TAIR reference, which is a useful reminder that a difference from the reference is not automatically an assembly error.

### Reported outcomes on HG002

| Assembly | Data | Contiguity | Accuracy / phasing | Source |
|---|---|---|---|---|
| Verkko trio | 105x HiFi, 85x ONT-UL, parental Illumina | 27 chromosomes in single scaffolds; **20 of 46 diploid chromosomes gapless** | gapless chromosomes at 99.9997% accuracy; full-coverage trio QV 55.77 | Rautiainen et al. 2023 |
| Verkko, Hi-C only | 35x HiFi, 60x ONT-UL, Hi-C | 9 chromosomes in single scaffolds | n/r | Rautiainen et al. 2023 |
| hifiasm Hi-C | ~30x HiFi, ~30x Hi-C | N50 57.6 / 44.9 Mbp | QV 52.28 / 51.86; hamming 0.89 / 0.99%; switch 0.91 / 0.90% | Cheng et al. 2022 |
| hifiasm trio | ~30x HiFi, parental Illumina | N50 57.2 / 53.1 Mbp | QV 52.28 / 51.91; hamming 0.80 / 0.75%; switch 0.88 / 0.99% | Cheng et al. 2022 |
| hifiasm dual | ~30x HiFi only | N50 46.3 / 56.2 Mbp | hamming 24.00 / 25.39% | Cheng et al. 2022 |
| T2T-HG002 v1.1 | ~170x HiFi, ~209x ONT-UL, trio + Strand-seq + Hi-C | 6.0 Gbp diploid | Merqury QV 68.9 (Q76.2 at k=21); 99.35% error-free | Hansen, Dwarshuis et al. 2025 |

The "20 of 46" figure is the one worth internalizing, and so is its complement. On the best available human dataset, with trio phasing and no coverage constraint, an automated pipeline produced fully gapless assemblies for fewer than half the diploid chromosome copies. The remaining 26 required either scaffolding (Ch. 31) or manual intervention. T2T-HG002 v1.1, which is gapless, required three rounds of partly crowdsourced curation making 38,037 small corrections and 210 larger consensus patches totalling 14,182,804 bp on top of the Verkko output. Automated T2T assembly is a target, not yet a routine.

Also note the QV scale: hifiasm's HG002 QV around 52 is measured by `yak` with 31-mers against the sample's own Illumina reads, Verkko's 55.77 by Merqury, and T2T-HG002 v1.1's 68.9 against a curated reference-grade k-mer set. These are not interchangeable numbers, for reasons Ch. 32 makes explicit.

## Hybrid strategies and when to use what

The decision is driven by which phasing signal is available and what the genome's heterozygosity is.

**Trio available, high coverage, human-scale, T2T target.** Verkko or hifiasm (UL) with `--ul` and trio. Verkko's scaffolding and Rukki path finding currently produce more chromosome-spanning output; hifiasm (UL) produces more T2T *contigs* and costs an order of magnitude less.

**No trio, Hi-C available.** hifiasm with `--h1/--h2` (and `--ul` if ONT-UL exists). Expect arbitrary parental labelling per chromosome, unassigned sequence, and degraded phasing across long homozygous tracts.

**Neither, HiFi only.** hifiasm dual. Do not report it as haplotype-resolved: the hamming error on HG002 dual output is 24%, not 0.9%.

**Polyploid.** hifiasm (UL) with a genetic map from progeny (`-5`). The published autotetraploid potato assembly used this; the single-sample Hi-C alternative produced four haplotypes with worse phasing accuracy and an imbalance of about 20% in assembled size between haplotypes. Verkko does not support polyploid phasing, and Rukki expects exactly two haplotype labels.

**Low heterozygosity (inbred lines, selfed plants).** Phasing signal scales with heterozygosity. Below roughly 0.1% heterozygosity, hapmer density drops to the point where phasing is unreliable over most of the genome, and a collapsed haploid assembly with `-l0` is the honest output.

### Failure modes common to both

*Coverage dropout breaks phased assemblies but not primary assemblies.* A haplotype-resolved or dual assembly must break a contig when coverage drops on one of two homologous haplotypes. A primary assembly switches to the other haplotype instead and stays contiguous. This is why primary assemblies report higher N50 and why N50 comparisons across output types are invalid (Ch. 32).

*Segmental duplications collapse reads onto paralogs.* The *GTF2IRD2* locus in the Williams-Beuren region is the canonical demonstration: most HiFi reads from *GTF2IRD2* map to its paralog *GTF2IRD2B*, leaving a coverage gap. Primary/alternate output and FALCON-Phase both fail to resolve it; hifiasm's phased and dual assemblies traverse both haplotypes. Diagnose this class of error with multi-copy gene recovery (`paftools.js asmgene -i.99`), not with contiguity.

*Phasing applied after graph resolution cannot fix graph-level switches.* Verkko's documented ordering makes this explicit, but it applies to hifiasm too: graph binning assigns phases to unitigs, and a unitig that internally switched haplotype during construction is assigned one phase wholesale.

*Unassigned sequence is not an error metric but is a completeness problem.* Hi-C-phased Verkko assemblies leave sequence in neither haplotype file. Hamming and switch error ignore it entirely. Gene completeness and k-mer completeness (Ch. 32) are where it appears.
