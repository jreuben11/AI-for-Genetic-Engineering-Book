# Chapter 23 - Full-Text Indexes and Read Mapping

Read mapping is the operation that converts raw sequencing output into coordinates. Everything downstream, variant calling (Part V), expression quantification (Part VII), peak calling, and methylation analysis, consumes mapped reads, and every systematic error in mapping propagates as a systematic error in those analyses. The algorithmic content is two separable problems: an index that locates short exact matches in a reference in time independent of reference size, and a seed-chain-extend procedure that assembles those matches into an alignment.

Suffix arrays, the Burrows-Wheeler transform, the FM-index, minimizers and syncmers are developed here and cited from later chapters rather than restated.

## Suffix arrays

Let $T$ be a text of length $n$ terminated by a sentinel $\$$ smaller than every other symbol. The *suffix array* $\mathrm{SA}$ is the permutation of $0..n$ such that $T[\mathrm{SA}(0)..] < T[\mathrm{SA}(1)..] < \dots$ lexicographically. Every substring of $T$ occupies a contiguous interval of $\mathrm{SA}$, so pattern matching is binary search: $O(|P| \log n)$ with the plain array, and $O(|P| + \log n)$ with the LCP (longest common prefix) array, which stores $\mathrm{lcp}(i) = |\mathrm{lcp}(T[\mathrm{SA}(i-1)..], T[\mathrm{SA}(i)..])|$ and, with a range-minimum structure, turns the suffix array into a simulated suffix tree (Abouelhoda, Kurtz and Ohlebusch, 2004).

Suffix arrays replaced suffix trees in practice for memory reasons: a suffix tree needs roughly 10-20 bytes per character, a suffix array 4 or 8 bytes depending on whether $n$ exceeds $2^{32}$. Manber and Myers (1990) gave an $O(n \log n)$ construction; linear-time constructions followed, of which the induced-sorting family (SA-IS, Nong, Zhang and Chan, 2009) is the one used in production. SA-IS classifies suffixes as S-type or L-type by comparison with their successor, sorts the sparse set of leftmost-S suffixes recursively, and *induces* the order of all others in two linear scans. `libdivsufsort` and `libsais` are the standard implementations; `libsais` needs at least $12n$ bytes for 64-bit suffix arrays, which is the binding constraint beyond a few tens of gigabases.

## The Burrows-Wheeler transform

The BWT (Burrows and Wheeler, 1994) of $T$ is the string $B[i] = T[\mathrm{SA}(i) - 1]$, the character preceding each suffix in sorted order. It was invented for compression: characters preceding similar contexts tend to be equal, so $B$ groups into long runs. On redundant text this is dramatic. The number of runs $r$ in the BWT of 320 assembled human genomes (963 Gb on one strand, both strands indexed) gives an average run length of 395.6, and for 7.3 Tb of bacterial assemblies the average run length is 828.6 (Li, ropebwt3, 2024).

The BWT is invertible via the **LF mapping**. With $C(a) = |\{i : B[i] < a\}|$ and $\mathrm{rank}_B(a, k) = |\{i < k : B[i] = a\}|$, define

$$
\mathrm{LF}(i) = C(B[i]) + \mathrm{rank}_B(B[i], i).
$$

$\mathrm{LF}(i)$ is the suffix-array position of the suffix starting one character earlier in $T$, so $\mathrm{SA}(\mathrm{LF}(i)) = \mathrm{SA}(i) - 1$. Iterating LF from the sentinel row reconstructs $T$ backwards.

## The FM-index

Ferragina and Manzini (2000) observed that LF also runs pattern search. Given the suffix-array interval $[\mathrm{lo}, \mathrm{hi})$ of a pattern $P$, the interval of $aP$ is

$$
\mathrm{lo}(aP) = C(a) + \mathrm{rank}_B(a, \mathrm{lo}(P)), \qquad
\mathrm{hi}(aP) = C(a) + \mathrm{rank}_B(a, \mathrm{hi}(P)),
$$

so counting occurrences of $P$ takes $|P|$ rank queries, independent of $n$. This is **backward search**. Reporting positions requires $\mathrm{SA}$, which is too large to store, so the FM-index keeps $\mathrm{SA}$ at a sampled subset of text positions and recovers the rest by walking LF until a sample is reached, trading $O(\text{rate})$ time per reported occurrence for $O(n/\text{rate})$ space.

The whole structure, with checkpointed rank and text-position sampling:

```rust
use std::collections::VecDeque;

pub const SIGMA: usize = 5;      // $, A, C, G, T encoded 0..4
const BUCKET: usize = 64;        // rank checkpoint stride
const SA_RATE: usize = 32;       // suffix-array sampling stride

/// Rank over a bitmap, used to index the sampled suffix-array positions.
pub struct BitRank {
    bits: Vec<u64>,
    pre: Vec<u32>,
}

impl BitRank {
    fn new(n: usize) -> Self {
        let w = n / 64 + 1;
        BitRank { bits: vec![0; w], pre: vec![0; w + 1] }
    }
    fn set(&mut self, i: usize) {
        self.bits[i / 64] |= 1u64 << (i % 64);
    }
    fn build(&mut self) {
        let mut acc = 0u32;
        for w in 0..self.bits.len() {
            self.pre[w] = acc;
            acc += self.bits[w].count_ones();
        }
        self.pre[self.bits.len()] = acc;
    }
    #[inline]
    fn get(&self, i: usize) -> bool {
        (self.bits[i / 64] >> (i % 64)) & 1 == 1
    }
    /// Number of set bits strictly before position `i`.
    #[inline]
    fn rank(&self, i: usize) -> usize {
        let w = i / 64;
        self.pre[w] as usize
            + (self.bits[w] & ((1u64 << (i % 64)) - 1)).count_ones() as usize
    }
}

pub struct FmIndex {
    bwt: Vec<u8>,
    c: [usize; SIGMA + 1],
    occ: Vec<u32>,       // occ[b * SIGMA + a] = count of a in bwt[0 .. b * BUCKET]
    sampled: BitRank,    // is SA[i] a multiple of SA_RATE?
    sa_vals: Vec<u32>,   // SA[i] / SA_RATE for sampled i, in increasing i
    n: usize,
}

impl FmIndex {
    /// `bwt` holds symbols in 0..SIGMA; `sa` is the suffix array of the same text.
    pub fn new(bwt: Vec<u8>, sa: &[u32]) -> Self {
        let n = bwt.len();
        assert_eq!(n, sa.len());

        let mut counts = [0usize; SIGMA];
        for &b in &bwt {
            counts[b as usize] += 1;
        }
        let mut c = [0usize; SIGMA + 1];
        for a in 0..SIGMA {
            c[a + 1] = c[a] + counts[a];
        }

        let nck = n / BUCKET + 2;
        let mut occ = vec![0u32; nck * SIGMA];
        let mut run = [0u32; SIGMA];
        for b in 0..nck {
            occ[b * SIGMA..b * SIGMA + SIGMA].copy_from_slice(&run);
            let start = b * BUCKET;
            let end = (start + BUCKET).min(n);
            for i in start..end {
                run[bwt[i] as usize] += 1;
            }
        }

        let mut sampled = BitRank::new(n);
        let mut sa_vals = Vec::with_capacity(n / SA_RATE + 1);
        for i in 0..n {
            if sa[i] as usize % SA_RATE == 0 {
                sampled.set(i);
            }
        }
        sampled.build();
        for i in 0..n {
            if sampled.get(i) {
                sa_vals.push(sa[i] / SA_RATE as u32);
            }
        }

        FmIndex { bwt, c, occ, sampled, sa_vals, n }
    }

    /// Number of occurrences of symbol `a` in bwt[0 .. k].
    #[inline]
    pub fn rank(&self, a: u8, k: usize) -> usize {
        let b = k / BUCKET;
        let mut r = self.occ[b * SIGMA + a as usize] as usize;
        for i in (b * BUCKET)..k {
            r += usize::from(self.bwt[i] == a);
        }
        r
    }

    /// Extend the suffix-array interval `[lo, hi)` leftwards by symbol `a`.
    #[inline]
    pub fn extend(&self, (lo, hi): (usize, usize), a: u8) -> Option<(usize, usize)> {
        let base = self.c[a as usize];
        let nlo = base + self.rank(a, lo);
        let nhi = base + self.rank(a, hi);
        if nlo < nhi { Some((nlo, nhi)) } else { None }
    }

    /// Suffix-array interval of `pattern`, matched right to left.
    pub fn backward_search(&self, pattern: &[u8]) -> Option<(usize, usize)> {
        let mut iv = (0usize, self.n);
        for &a in pattern.iter().rev() {
            iv = self.extend(iv, a)?;
        }
        Some(iv)
    }

    /// Text position of suffix-array entry `i`, by LF-walking to a sample.
    pub fn locate(&self, mut i: usize) -> usize {
        let mut steps = 0usize;
        while !self.sampled.get(i) {
            let a = self.bwt[i];
            i = self.c[a as usize] + self.rank(a, i);
            steps += 1;
        }
        self.sa_vals[self.sampled.rank(i)] as usize * SA_RATE + steps
    }
}
```

The `rank` loop over at most `BUCKET` characters is where real implementations spend their effort. BWA's original index packs the BWT 2 bits per base with 16-byte count blocks every 128 bases; BWA-MEM2 (Vasimuddin, Misra, Li and Aluru, *IPDPS*, 2019) changed the bucket size to 32 (a power of two, so division and modulo become shifts and masks), stored bases one byte each so that an AVX2 byte compare yields a 32-bit mask counted with `popcnt`, and padded each entry to a full cache line for prefetching. The index grows substantially in exchange. With software prefetching of occurrence entries during SMEM extension and a batched layout that lets the banded Smith-Waterman step vectorize across *different reads*, BWA-MEM2 reported kernel speedups of about 2x (SMEM), 183x (suffix-array lookup) and 8x (banded SW), and end-to-end speedups over BWA-MEM of up to 3.5x single-threaded and up to 2.4x on a single socket on Intel Xeon Skylake.

For DNA, the **FMD-index** (Li, 2012) builds the BWT from both strands of every sequence. This makes the index self-reverse-complementary and supports extension of an exact match in *both* directions from a single structure, which is what super-maximal exact match (SMEM) finding needs.

## Compressed indexes for pangenomes

An FM-index's rank structure is $O(n)$ regardless of redundancy, so indexing 300 human genomes with a plain FM-index costs 300 times one genome. Run-length compression of the BWT changes this: the **r-index** (Gagie, Navarro and Prezza, 2018, 2020) supports count and locate in $O(r)$ space, where $r$ is the number of BWT runs, by sampling the suffix array at run boundaries (two values per run). The **move structure** (Nishimoto and Tabei, 2021) achieves constant-time LF in $O(r)$ space by representing the LF permutation as a set of intervals; Movi (Zakeri et al., 2024) implements it.

Construction is the bottleneck, not query. Prefix-free parsing (Boucher, Gagie, Kuhnle, Langmead, Manzini and Mun, 2019) underlies MONI and Movi but needs more memory than the input sequences. `ropebwt3` (Li, *Bioinformatics*, 2024) instead builds the BWT incrementally: compute the partial multi-string BWT of a batch with `libsais`, then merge it into a run-length-encoded B+-tree holding the accumulated BWT, giving $O(n \log r)$ time and $O(r \log r)$ space with no temporary disk and the ability to append new genomes. Measured on 100 haplotype-resolved human assemblies (about 600 Gb including both strands):

| Tool | Elapsed | Peak RAM | Working disk |
|---|---|---|---|
| grlBWT | 8.3 h | 84.8 GB | ~2 TB |
| ropebwt3 | 20.5 h | 83.0 GB | none |
| pfp-thresholds | <51.7 h | 788.1 GB | - |
| metagraph (lossless k-mer) | 16.9 h | 251.0 GB | - |

On 320 HPRC human assemblies ropebwt3 took 81.2 h at 99.2 GB (64.9 h at 170.5 GB with merge and partial construction overlapped), against 23.3 h and 270.4 GB for grlBWT. On 7.33 Tb of AllTheBacteria assemblies it took 25.6 days at 67.3 GB peak, producing a 14.66-trillion-symbol double-strand BWT whose final static index is 27.6 GB. Query throughput against the 100-genome human index, on 125 bp short reads: 1758.5 kb/s for SMEMs of 31 bp or longer at 10.6 GB, against 453.2 kb/s and 68.4 GB for MONI and 5894.0 kb/s at 47.6 GB for Movi's pseudo-matching length. The comparison is not like-for-like, and the paper says so: PML is not the longest exact match (it corresponded to the longest MEM for 195 of one million short reads and for none of the long reads, averaging 22-27% shorter).

The design trade-off ropebwt3 reports is worth stating because it recurs: the standard r-index imposes a fixed sampling rate of two suffix-array values per run, so for the bacterial BWT with 17.6 billion runs an r-index would exceed 200 GB, while an FM-index sampled at one position per 8,192 bp takes 17.5 GB. Run-based sampling is optimal only when $r \ll n/\text{rate}$.

## Minimizers

Indexing every $k$-mer of a 3 Gb genome is wasteful: consecutive $k$-mers overlap in $k-1$ positions, so the index is nearly $k$-fold redundant. A *sampling scheme* selects a subset of positions such that any two sequences sharing a long enough exact match select at least one position in common.

The **minimizer** (Schleimer, Wilkerson and Aiken, 2003, as winnowing; Roberts, Hayes, Hunt, Mount and Yorke, 2004, for bioinformatics) selects, from each window of $w$ consecutive $k$-mers, the one minimizing some order (typically a hash of the $k$-mer). Two properties follow:

- **Shared-window guarantee.** Two sequences with an exact match of length at least $w + k - 1$ select the same $k$-mer at least once, so no match of that length is missed.
- **Density.** The expected fraction of positions selected is $2/(w+1)$ under a random ordering, since a selection occurs when the window minimum changes, which happens when a new minimum enters at the right or the old minimum leaves at the left.

The $2/(w+1)$ density is not optimal; the lower bound is $1/w$, and a line of work on *universal hitting sets* (Orenstein, Pellow, Marçais, Shamir and Kingsford, 2016; Marçais, DeBlasio and Kingsford, 2018) and *forward*, *local* and *mod*-minimizers narrows the gap. The ordering choice also matters for repeats: a frequency-aware ordering that down-weights $k$-mers occurring many times in the reference is what Winnowmap (Jain, Rhie, Zhang, Chu, Walenz, Koren and Phillippy, 2020) introduced to stop centromeric repeats from monopolizing the minimizer set, and it is the same idea as vg Giraffe's weighted minimizers.

Extraction, with 2-bit packing, canonical $k$-mers, and a monotone deque giving $O(n)$ total work:

```rust
/// minimap2's invertible integer hash, restricted to the low 2k bits.
#[inline]
pub fn hash64(mut key: u64, mask: u64) -> u64 {
    key = (!key).wrapping_add(key << 21) & mask;
    key ^= key >> 24;
    key = key.wrapping_add(key << 3).wrapping_add(key << 8) & mask;
    key ^= key >> 14;
    key = key.wrapping_add(key << 2).wrapping_add(key << 4) & mask;
    key ^= key >> 28;
    key = key.wrapping_add(key << 31) & mask;
    key
}

/// Canonical (w, k) minimizers. Emits (hash, start position, is_forward).
/// Ambiguous bases reset the rolling k-mer. Palindromic k-mers (fwd == rev)
/// are skipped because their strand is undefined. Unlike minimap2, this
/// version emits one k-mer per window rather than all tied minima.
pub fn minimizers(seq: &[u8], k: usize, w: usize) -> Vec<(u64, usize, bool)> {
    assert!((1..=31).contains(&k) && w >= 1);
    let shift = 2 * (k - 1);
    let mask = (1u64 << (2 * k)) - 1;

    let (mut fwd, mut rev, mut span) = (0u64, 0u64, 0usize);
    let mut dq: VecDeque<(u64, usize, bool)> = VecDeque::new();
    let mut out = Vec::new();
    let mut last: Option<(u64, usize)> = None;

    for (i, &b) in seq.iter().enumerate() {
        let c: u64 = match b | 0x20 {
            b'a' => 0,
            b'c' => 1,
            b'g' => 2,
            b't' => 3,
            _ => 4,
        };
        if c > 3 {
            fwd = 0;
            rev = 0;
            span = 0;
            dq.clear();
            last = None;
            continue;
        }
        fwd = ((fwd << 2) | c) & mask;
        rev = (rev >> 2) | ((3 - c) << shift);
        span += 1;
        if span < k {
            continue;
        }
        if fwd == rev {
            continue;
        }

        let is_fwd = fwd < rev;
        let h = hash64(if is_fwd { fwd } else { rev }, mask);
        let pos = i + 1 - k;

        while dq.back().is_some_and(|&(hb, _, _)| hb >= h) {
            dq.pop_back();
        }
        dq.push_back((h, pos, is_fwd));
        while dq.front().is_some_and(|&(_, p, _)| p + w <= pos) {
            dq.pop_front();
        }

        if pos + 1 >= w {
            let (h0, p0, s0) = *dq.front().unwrap();
            if last != Some((h0, p0)) {
                out.push((h0, p0, s0));
                last = Some((h0, p0));
            }
        }
    }
    out
}
```

## Syncmers

A minimizer is selected by its *context*: whether a $k$-mer is chosen depends on the window it sits in, so the same $k$-mer is selected in one sequence and not in another if the surrounding bases differ. Syncmers (Edgar, *PeerJ*, 2021) remove this by making selection a function of the $k$-mer alone.

A $k$-mer $\kappa$ is a **closed syncmer** if its minimal $s$-mer ($s < k$) occupies the first or last position of $\kappa$, and an **open syncmer** if the minimal $s$-mer occupies the first position (or, in the parameterized form, a fixed offset $t$). Densities, with $c$ the number of $k$-mers per selected submer:

| Scheme | $c$ | Density |
|---|---|---|
| Minimizer, window $w$ | $(w+1)/2$ | $2/(w+1)$ |
| Closed syncmer, offset $s$ | $(k-s+1)/2$ | $2/(k-s+1)$ |
| Open syncmer, offset $s$ | $k-s+1$ | $1/(k-s+1)$ |

The closed-syncmer approximation degrades when $4^s$ is not much larger than $k$.

Context-freedom buys conservation under mutation. At minimap2-like parameters ($k = 15$, minimizer $w = 10$), minimizers had $c = 5.5$ with Cons90 (fraction of selected $k$-mers conserved at 90% identity) 0.301 and Cons80 0.060, while open syncmers with $s = 9$, $t = 3$ had $c = 7.0$ with Cons90 0.312 and Cons80 0.064: more conserved $k$-mers from a *sparser* selection. At Kraken-like parameters ($k = 31$, $w = 16$), minimizers gave $c = 8.5$ with Cons90 0.077 and open syncmers ($s = 21$, $t = 5$) gave $c = 11.0$ with Cons90 0.081. On whole-genome alignment of 19 bacterial pairs at $k = 15$, syncmers with $s = 5$ gave a higher aligned fraction on 15 pairs, tied on one, and lost by 0.1% on two. The gains are real but small, and the paper's claimed density reductions (27% and 29%) do not follow from its own compression figures (which imply about 21% and 23%).

The structural cost is that syncmers give no window guarantee: there is no bound on the gap between consecutive syncmers, so a read can in principle contain none. Minimizers guarantee one per window and syncmers guarantee conservation; schemes that want both (*strobemers*, Sahlin, 2021, which link several short subsequences selected at variable gaps) accept a more complex seed with a probabilistic match semantics.

```rust
/// Open syncmer test. `t = 0` is Edgar's original definition; `t = (k-s)/2`
/// maximizes the expected spacing between consecutive selections.
pub fn is_open_syncmer<F: Fn(&[u8]) -> u64>(kmer: &[u8], s: usize, t: usize, h: F) -> bool {
    debug_assert!(s <= kmer.len() && t <= kmer.len() - s);
    let mut best = u64::MAX;
    let mut arg = 0usize;
    for i in 0..=(kmer.len() - s) {
        let hv = h(&kmer[i..i + s]);
        if hv < best {
            best = hv;
            arg = i;
        }
    }
    arg == t
}
```

## Short-read mapping

**Bowtie2** (Langmead and Salzberg, 2012) extracts multiseeds (short substrings at a configurable interval) from the read and its reverse complement, looks each up in an FM-index, prioritizes the resulting reference positions by seed multiplicity, and extends the selected ones with a SIMD Smith-Waterman. The index is small (about 4 GB for GRCh38 including both the forward and mirror index) and the sensitivity-speed trade-off is exposed through preset profiles that change seed length, interval and the number of seed extension attempts.

**BWA-MEM** (Li, 2013) replaced fixed-length seeding with **super-maximal exact matches**: for each read position, the longest exact match covering it that is not contained in another such match. SMEMs are found by bidirectional extension in the FMD-index, which requires no seed-length parameter and adapts to local repeat structure. SMEMs are then chained collinearly, long SMEMs occurring too often are re-seeded at a shorter length, and surviving chains are extended with banded affine-gap Smith-Waterman under a Z-drop criterion.

The practical difference: Bowtie2's seeds are fixed length, so its sensitivity in divergent regions is set by the seed parameters; BWA-MEM's SMEMs shorten automatically where the read diverges, which is why BWA-MEM became the default for variant calling and why its soft-clipping behavior (retaining the aligned portion of a chimeric read) is what split-read SV callers (Ch. 42) depend on.

## Long-read mapping

Long reads invert the cost structure: the read is long enough that exact seeds are plentiful and the expensive part is deciding which seeds belong to the same alignment, then base-level alignment over tens of kilobases at 1-15% error.

**minimap2** (Li, *Bioinformatics*, 2018) is a minimizer index plus collinear chaining plus banded DP. Anchors are $(x, y, w)$ triples (reference end, query end, seed length) sorted by $x$, and the chain score is

$$
f(i) = \max\Bigl\{ \max_{j < i} \bigl[ f(j) + \alpha(j,i) - \beta(j,i) \bigr],\; w_i \Bigr\}
$$

with $\alpha(j,i) = \min\{\min\{y_i - y_j,\, x_i - x_j\},\, w_i\}$ the matching bases contributed, and gap cost $\beta(j,i) = \gamma_c\bigl((y_i - y_j) - (x_i - x_j)\bigr)$ where

$$
\gamma_c(\ell) = 0.01\,\bar{w}\,|\ell| + 0.5 \log_2 |\ell| \quad (\ell \neq 0),
$$

$\bar{w}$ the average seed length, and $\beta = \infty$ when $y_j \ge y_i$ or the gap exceeds $G$. The logarithmic term is a concave gap cost on the chain, which is what allows a chain to span a long indel without being split. Exact evaluation is $O(N^2)$; minimap2 starts at anchor $i-1$ and stops after $h = 50$ iterations without improvement, giving $O(hN)$ on average and, the paper reports, almost always the optimal chain. Subsequent work (mm2-fast, and the range-minimum-query formulation in minimap2's later releases) restores a provable bound.

Base-level alignment uses the two-piece affine gap cost of Ch. 20 with the Suzuki-Kasahara difference recurrence, a default 500 bp band, and **Z-drop** termination: the alignment breaks when $S(i',j') - S(i,j) > Z + e\,|(i - i') - (j - j')|$ for some earlier cell. Unlike BLAST's X-drop, a single long gap does not trigger a break, which is the point. When a global alignment is broken, minimap2 retries a local alignment of the two flanking subsequences with one reverse-complemented, which recovers short inversions. Anchors producing both a >10 bp insertion and a >10 bp deletion are filtered as misplaced.

Reported performance: on 33,088 simulated long genomic reads against GRCh38, 200 CPU seconds at 6.8 GB peak, "over 30 times faster" than BLASR, BWA-MEM, GraphMap and NGMLR collectively; on real ONT reads near 100 kb, BWA-MEM failed outright and minimap2 was over 70x faster than the tools that completed. On short reads (10 million simulated 150 bp pairs) it was 3-4x faster than Bowtie2 and BWA-MEM, more accurate than Bowtie2 and SNAP and less accurate than BWA-MEM. In spliced mode against mouse cDNA, 15.9 CPU minutes at 94.0% exact introns, against 631 minutes and 83.8% for GMAP, 2076 minutes and 87.9% for SpAln, and 33.9 minutes and 55.2% for STAR.

**Winnowmap2** (Jain, Rhie, Walenz et al., 2022) targets the regime minimap2's heuristics fail in: highly repetitive regions where the correct alignment is one of thousands of near-equal candidates. Weighted minimizers fix seeding, and a separate step suppresses alignments that minimap2 would report by chaining across repeat unit boundaries.

## Graph-aware mapping

A linear reference imposes *reference bias*: a read carrying a non-reference allele aligns worse than one carrying the reference allele, so heterozygous sites are under-called and highly divergent haplotypes (MHC, immunoglobulin loci) are mismapped. Mapping to a pangenome graph (Ch. 34, Ch. 36) removes this at the cost of a harder algorithmic problem, since sequence-to-graph alignment is NP-hard in general and the DP must branch at every graph fork.

**GraphAligner** (Rautiainen and Marschall, *Genome Biology*, 2020) aligns long reads to arbitrary graphs. Seeds are exact matches contained within a single node (so seeds crossing node boundaries are missed, which the authors argue is tolerable for long reads), and extension uses a bit-parallel banded sequence-to-graph DP computed in 64-row slices, extending Myers' bit-parallel edit distance (Ch. 20) to graphs. Merging bitvectors at nodes of in-degree at least two uses a method costing about 50 instructions per merge, against about 300 for the previous $O(\log w)$ approach. The band is score-based (a cell is kept if its score is within $b$ of the row minimum), so it widens at forks and narrows where paths score worse, and a "tangle effort" cap bounds the cells computed per slice in highly branching regions. The DP matrix is stored sparsely: corner scores explicitly at 4 bytes per cell, border cells as 2-bit score differences, middle cells not at all and recomputed when needed, for about 56 bytes per node. On a chr22 variation graph with simulated reads, GraphAligner mapped 96.6% of reads to the correct region in 19:30 CPU time at 3.6 GB, against vg map's 93.8% in 3:13:15 at 4.1 GB (plus 1:07:44 and 12.1 GB to build the index), so about 9.9x faster than `vg map` alone and 13.4x including indexing. For long-read error correction it reported a human PacBio error rate of 3.351% against FMLRC's 7.121% at about 12.7x less CPU time, though on *E. coli* its full-read error rate was worse than FMLRC's.

**vg Giraffe** (Sirén, Monlong, Chang, Novak, Eizenga, Markello, Paten, Garrison et al., *Science*, 2021) takes a different route: rather than aligning to the whole graph, it exploits the fact that a pangenome graph is derived from a known set of *haplotypes*. The GBWT stores those haplotype paths succinctly, and GBZ (Sirén and Paten, 2022) packages the GBWT with the graph topology in one format. Giraffe seeds with a minimizer index over the haplotype paths, clusters seeds using snarl-tree distances, extends clusters against haplotype paths with a gapless extender, and falls back to full DP only where that fails. Because the common case is a read matching some stored haplotype exactly, most reads never need graph DP at all, which is what makes short-read graph mapping competitive with linear mapping in speed.

The 2025 extension (Chang, Paten et al., preprint on Research Square, not peer reviewed as of late 2026) adds long-read support: a seed-chain-extend pipeline for HiFi and ONT R10, weighted minimizers that prioritize seeds with fewer graph hits and skip over-frequent minimizers, and a **zip code tree**, a structure for estimating graph distances between seeds during chaining from snarl-tree relationships. Reported qualitatively: accuracy similar to other mappers with the highest true-positive rate for HiFi reads on the HPRC-d46 graph, the fewest incorrectly mapped reads at MAPQ 60 (so better-calibrated mapping quality), about an order of magnitude faster than GraphAligner's fast mode, and comparable in speed to the best linear mappers, with runtime and memory rising with graph complexity. The preprint's numeric tables could not be verified, so no figures are quoted.

```bash
# Short reads, linear reference
bwa-mem2 index -p GRCh38 GRCh38.fa
bwa-mem2 mem -t 32 -R '@RG\tID:S1\tSM:S1\tPL:ILLUMINA' GRCh38 r1.fq.gz r2.fq.gz \
  | samtools sort -@ 8 -o S1.bam - && samtools index S1.bam

# Long reads, linear reference (HiFi and ONT presets differ in error model)
minimap2 -ax map-hifi -t 32 --MD -Y GRCh38.fa hifi.fq.gz | samtools sort -o hifi.bam -
minimap2 -ax lr:hq   -t 32 GRCh38.fa ont_r10.fq.gz   | samtools sort -o ont.bam -

# Short reads, pangenome graph, with haplotype sampling
vg giraffe -Z hprc-v1.1-mc-grch38.gbz -d hprc.dist -m hprc.min \
  -f r1.fq.gz -f r2.fq.gz -t 32 > S1.gam
vg stats -a S1.gam

# Long reads to a graph
GraphAligner -g graph.gfa -f hifi.fq.gz -a hifi.gam -x vg -t 32
```

## Mapping quality and where mapping fails

Mapping quality is defined as $\mathrm{MAPQ} = -10 \log_{10} \Pr[\text{the reported position is wrong}]$, estimated in practice from the margin between the best and second-best alignment scores. The estimate is a heuristic in every mapper, calibrated against simulated reads, and inherits two errors: it assumes the true location is in the reference (so a read from a sequence absent from the reference gets a confident wrong placement rather than MAPQ 0), and it assumes the score gap reflects a likelihood ratio, which fails when the scoring model is wrong for the data. The practical consequence is that MAPQ thresholds are a blunt instrument: filtering at MAPQ $\ge 20$ removes reads from segmental duplications wholesale, which is exactly why variant calling in those regions requires either long reads or a graph reference (Ch. 47).

Four failure modes recur:

**Repeat collapse.** A read from one copy of a multi-copy region maps to another copy, or distributes randomly among copies. Paralogous sequence variants are then read as heterozygous SNVs. The signature is excess heterozygosity and depth inflation, and it is the dominant source of false positives in segmental duplications.

**Reference bias at indels.** A read carrying a non-reference insertion must pay the gap penalty to align, and alignments near the read ends may be soft-clipped instead. This biases allele balance at indel sites toward the reference allele, and no amount of downstream filtering restores it; graph mapping and local reassembly (Ch. 38) are the two real answers.

**Seed loss at high divergence.** Minimizer and SMEM seeding both require an exact match of some minimum length. At 15% error, a 19-mer survives with probability $0.85^{19} \approx 0.046$, so the window guarantee becomes a statement about the *expected* number of surviving seeds and reads from divergent haplotypes lose seeds non-uniformly, biased toward regions of higher local divergence.

**Multi-mapping is not an error.** Reporting one of several equally good positions is correct behavior; treating the report as a location is the error. Tools that need the distribution (expression quantification over paralogs, repeat element analysis) must consume all alignments and model the assignment, which is why `salmon` and `kallisto` (Ch. 57) do not threshold on MAPQ at all.
