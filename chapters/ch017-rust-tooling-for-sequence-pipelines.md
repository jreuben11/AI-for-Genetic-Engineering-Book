# Chapter 17 - Rust Tooling for Sequence Pipelines

- [Why Rust in this stack](#why-rust-in-this-stack)
- [Zero-copy readers](#zero-copy-readers)
- [Packed k-mers](#packed-k-mers)
- [Minimizers](#minimizers)
- [Suffix arrays, BWT and the FM-index](#suffix-arrays-bwt-and-the-fm-index)
- [SIMD alignment](#simd-alignment)
- [Graphs](#graphs)
- [Parallelism](#parallelism)
- [Python bindings](#python-bindings)
- [The existing ecosystem](#the-existing-ecosystem)

## Why Rust in this stack

Genomic inner loops are the part of the pipeline where Python is not an option: matching billions of k-mers, backward-searching an FM-index, computing alignment matrices, traversing assembly graphs. These are tight loops over large arrays with irregular memory access, and they are the steps that dominate wall-clock time in real pipelines.

The existing solution is C and C++ — htslib, BWA, minimap2, samtools — and it works. Rust's case against it is specific rather than ideological: bounds-checked slicing with the check elided where provable, no undefined behaviour from aliasing, `Result`-based error propagation instead of return codes silently ignored, data-race freedom enforced at compile time (which makes `rayon`-style parallelism safe to apply to a loop you did not write), and Cargo, which removes the build-system tax that makes C bioinformatics tools hard to install. For a field where a silent off-by-one in a coordinate conversion produces plausible wrong answers rather than a crash, the safety properties pay for themselves.

The practical pattern is a Rust core with Python bindings: the inner loop in Rust, orchestration and modelling in Python.

```toml
[dependencies]
noodles = { version = "0.100", features = ["fasta", "fastq", "sam", "bam", "cram", "vcf", "bgzf"] }
rayon = "1"
petgraph = "0.6"
pyo3 = { version = "0.23", features = ["extension-module", "abi3-py311"] }
numpy = "0.23"
bstr = "1"
```

## Zero-copy readers

`noodles` is the Rust implementation of the bioinformatics file formats (Ch. 27) — FASTA, FASTQ, SAM/BAM/CRAM, VCF/BCF, GFF, BED, BGZF — with a consistent API, indexed access, and async variants. Its design avoids allocating per record where possible: records are reused buffers, and fields are returned as borrowed slices.

```rust
use std::fs::File;
use std::io::BufReader;
use noodles::fastq;

/// Stream a FASTQ, reusing one record buffer. The hot loop allocates nothing.
fn summarize_fastq(path: &str) -> std::io::Result<(u64, u64)> {
    let mut reader = File::open(path)
        .map(BufReader::new)
        .map(fastq::io::Reader::new)?;

    let mut record = fastq::Record::default();
    let (mut n_reads, mut n_bases) = (0u64, 0u64);

    // read_record returns the number of bytes read; 0 means EOF.
    while reader.read_record(&mut record)? != 0 {
        n_reads += 1;
        n_bases += record.sequence().len() as u64;
    }
    Ok((n_reads, n_bases))
}
```

`record.sequence()` and `record.quality_scores()` return `&[u8]`; `record.name()` returns `&BStr`, because read names are bytes and not guaranteed UTF-8 — a detail that matters, since forcing UTF-8 validation on every record is both a cost and a failure mode on real-world files.

For BAM, indexed region queries avoid decompressing the whole file:

```rust
use noodles::{bam, bgzf, sam::alignment::record::Flags};

fn count_region(bam_path: &str, region: &str) -> anyhow::Result<usize> {
    let mut reader = bam::io::indexed_reader::Builder::default()
        .build_from_path(bam_path)?;
    let header = reader.read_header()?;
    let region = region.parse()?;

    let mut n = 0;
    for result in reader.query(&header, &region)? {
        let record = result?;
        let flags = record.flags();
        if !flags.is_unmapped() && !flags.is_secondary() && !flags.is_duplicate() {
            n += 1;
        }
    }
    Ok(n)
}
```

BGZF is block-gzip: independently compressed 64 KB blocks with a virtual-offset index, which is what makes random access into a compressed file possible and what makes block-level parallel decompression possible. `noodles-bgzf` exposes a multithreaded reader, and decompression is frequently the bottleneck in BAM-heavy workloads, so using it is usually a larger win than optimizing the loop body.

## Packed k-mers

A k-mer up to k=32 fits in a `u64` at two bits per base. Packing turns k-mer handling from string manipulation into integer arithmetic, and lets the canonical form (Ch. 10) be computed with bit tricks rather than string reversal.

```rust
/// 2-bit encoding: A=0, C=1, G=2, T=3. Returns None for ambiguous bases.
#[inline]
fn base_code(b: u8) -> Option<u64> {
    match b {
        b'A' | b'a' => Some(0),
        b'C' | b'c' => Some(1),
        b'G' | b'g' => Some(2),
        b'T' | b't' | b'U' | b'u' => Some(3),
        _ => None,
    }
}

/// Reverse complement of a packed k-mer, in O(log k) word operations.
#[inline]
fn revcomp_kmer(mut kmer: u64, k: usize) -> u64 {
    // Complement: 2-bit code c -> 3 - c, i.e. bitwise NOT within each pair.
    kmer = !kmer;
    // Reverse the order of 2-bit groups by successive swaps.
    kmer = ((kmer >> 2) & 0x3333_3333_3333_3333) | ((kmer & 0x3333_3333_3333_3333) << 2);
    kmer = ((kmer >> 4) & 0x0F0F_0F0F_0F0F_0F0F) | ((kmer & 0x0F0F_0F0F_0F0F_0F0F) << 4);
    kmer = ((kmer >> 8) & 0x00FF_00FF_00FF_00FF) | ((kmer & 0x00FF_00FF_00FF_00FF) << 8);
    kmer = ((kmer >> 16) & 0x0000_FFFF_0000_FFFF) | ((kmer & 0x0000_FFFF_0000_FFFF) << 16);
    kmer = (kmer >> 32) | (kmer << 32);
    kmer >> (64 - 2 * k)
}

#[inline]
fn canonical(kmer: u64, k: usize) -> u64 {
    kmer.min(revcomp_kmer(kmer, k))
}

/// Rolling k-mer iterator. Maintains forward and reverse-complement codes
/// together so the canonical form costs one comparison per position.
pub struct Kmers<'a> {
    seq: &'a [u8],
    k: usize,
    pos: usize,
    fwd: u64,
    rev: u64,
    valid: usize,
    mask: u64,
}

impl<'a> Kmers<'a> {
    pub fn new(seq: &'a [u8], k: usize) -> Self {
        assert!(k > 0 && k <= 32);
        Self { seq, k, pos: 0, fwd: 0, rev: 0, valid: 0,
               mask: if k == 32 { u64::MAX } else { (1u64 << (2 * k)) - 1 } }
    }
}

impl<'a> Iterator for Kmers<'a> {
    type Item = (usize, u64, u64);   // (end position, forward, canonical)

    fn next(&mut self) -> Option<Self::Item> {
        while self.pos < self.seq.len() {
            let i = self.pos;
            self.pos += 1;
            match base_code(self.seq[i]) {
                Some(c) => {
                    self.fwd = ((self.fwd << 2) | c) & self.mask;
                    self.rev = (self.rev >> 2) | ((3 - c) << (2 * (self.k - 1)));
                    self.valid += 1;
                    if self.valid >= self.k {
                        return Some((i, self.fwd, self.fwd.min(self.rev)));
                    }
                }
                // An ambiguous base invalidates every k-mer spanning it.
                None => self.valid = 0,
            }
        }
        None
    }
}
```

The `valid` counter is the part that is usually got wrong: an `N` must invalidate the next $k-1$ k-mers, not just the one containing it.

## Minimizers

A minimizer is the smallest k-mer (under some ordering) in each window of $w$ consecutive k-mers. Minimizers sample a sequence sparsely while guaranteeing that two sequences sharing a long enough exact match share at least one minimizer — the property that makes seed-and-extend mapping work and that minimap2 is built on. The density bound, universal hitting sets and the ordering choices that control repeat behaviour are Ch. 23, along with a packed production extractor over canonical $k$-mers; what follows is the composable version that plugs into the iterator above. Computing minimizers requires a sliding-window minimum, which is $O(n)$ amortized with a monotonic deque, not $O(nw)$.

```rust
use std::collections::VecDeque;

/// (position, hash) of each minimizer. Window of w consecutive k-mers.
/// Hashing the k-mer rather than ordering it lexicographically avoids
/// over-selecting low-complexity k-mers such as poly-A.
pub fn minimizers(seq: &[u8], k: usize, w: usize) -> Vec<(usize, u64)> {
    let mut dq: VecDeque<(usize, u64)> = VecDeque::new();
    let mut out = Vec::new();
    let mut last: Option<usize> = None;

    for (i, _fwd, canon) in Kmers::new(seq, k) {
        let h = splitmix64(canon);

        // Drop candidates that can never be the minimum again.
        while dq.back().is_some_and(|&(_, hb)| hb >= h) {
            dq.pop_back();
        }
        dq.push_back((i, h));

        // Drop candidates that have fallen out of the window. The window
        // holds k-mers with end positions i-w+1 ..= i, so j + w <= i is out.
        while dq.front().is_some_and(|&(j, _)| j + w <= i) {
            dq.pop_front();
        }

        if i + 1 >= k + w - 1 {
            let &(pos, hash) = dq.front().unwrap();
            if last != Some(pos) {        // emit each minimizer once
                out.push((pos, hash));
                last = Some(pos);
            }
        }
    }
    out
}

/// Finalizer from SplitMix64: cheap, good avalanche, no state.
#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}
```

Hashing the k-mer before comparison is not cosmetic. Under lexicographic order, `AAAA…` is always the minimum, so low-complexity regions are over-sampled and the seed distribution is badly non-uniform. Hashing randomizes the order and makes the expected density $2/(w+1)$. **Syncmers** are the alternative: a k-mer is selected if its minimal s-mer is at a fixed offset, which makes selection a property of the k-mer alone rather than of its window, giving better conservation under mutation — relevant because a single substitution can displace a minimizer and break a seed chain.

## Suffix arrays, BWT and the FM-index

The FM-index gives $O(m)$ pattern counting in a text of length $n$ using space close to the compressed size of the text, which is what makes aligning billions of reads to a 3 Gb genome feasible (Ch. 23). Its components: the suffix array, the Burrows-Wheeler transform derived from it, a rank structure over the BWT, and the C array of cumulative character counts.

Suffix array construction should use SA-IS or libdivsufsort ($O(n)$ and fast) via the `suffix` or `divsufsort` crates, not a comparison sort. The index and search are short:

```rust
/// FM-index over an alphabet of ALPHA symbols, sentinel at rank 0.
pub struct FmIndex {
    bwt: Vec<u8>,
    /// c[ch] = number of symbols in the text strictly less than ch.
    c: [usize; 256],
    /// Sampled rank: occ[ch][b] = count of ch in bwt[..b * BLOCK].
    occ: Vec<Vec<u32>>,
    sa_sampled: Vec<u32>,
    sa_rate: usize,
    n: usize,
}

const BLOCK: usize = 64;

impl FmIndex {
    pub fn new(text: &[u8], sa: &[u32], sa_rate: usize) -> Self {
        let n = text.len();
        // BWT: the character preceding each suffix in SA order.
        let bwt: Vec<u8> = sa.iter()
            .map(|&i| if i == 0 { 0u8 } else { text[i as usize - 1] })
            .collect();

        let mut counts = [0usize; 256];
        for &b in &bwt { counts[b as usize] += 1; }
        let mut c = [0usize; 256];
        let mut total = 0;
        for ch in 0..256 {
            c[ch] = total;
            total += counts[ch];
        }

        let n_blocks = n / BLOCK + 1;
        let mut occ = vec![vec![0u32; n_blocks]; 256];
        let mut running = [0u32; 256];
        for b in 0..n_blocks {
            for ch in 0..256 { occ[ch][b] = running[ch]; }
            for i in b * BLOCK..((b + 1) * BLOCK).min(n) {
                running[bwt[i] as usize] += 1;
            }
        }

        let sa_sampled = sa.iter().step_by(sa_rate).copied().collect();
        Self { bwt, c, occ, sa_sampled, sa_rate, n }
    }

    /// Number of occurrences of `ch` in bwt[..i]. Block lookup plus a scan
    /// bounded by BLOCK, so O(1) with a small constant.
    #[inline]
    fn rank(&self, ch: u8, i: usize) -> usize {
        let b = i / BLOCK;
        let mut r = self.occ[ch as usize][b] as usize;
        for j in b * BLOCK..i {
            if self.bwt[j] == ch { r += 1; }
        }
        r
    }

    /// Backward search: the SA interval of `pattern`, or None.
    /// One character per iteration, right to left.
    pub fn backward_search(&self, pattern: &[u8]) -> Option<(usize, usize)> {
        let (mut lo, mut hi) = (0usize, self.n);
        for &ch in pattern.iter().rev() {
            lo = self.c[ch as usize] + self.rank(ch, lo);
            hi = self.c[ch as usize] + self.rank(ch, hi);
            if lo >= hi { return None; }
        }
        Some((lo, hi))
    }

    pub fn count(&self, pattern: &[u8]) -> usize {
        self.backward_search(pattern).map_or(0, |(lo, hi)| hi - lo)
    }
}
```

Two engineering points. The occurrence table dominates memory, which is why real implementations use a wavelet tree or bit-vector rank over a 2-bit-packed BWT rather than a `u32` per symbol per block; the `BLOCK` sampling here is the standard space-time trade. And the suffix array is sampled at `sa_rate`, so locating an occurrence requires walking backward via the LF mapping until a sampled entry is reached — count is cheap, locate is not, which is why mappers count seeds first and locate only the survivors.

## SIMD alignment

Smith-Waterman (Ch. 20) is a dynamic program whose anti-diagonals are independent, which makes it vectorizable. Two layouts: **striped** (Farrar), which interleaves the query across vector lanes and handles the lazy-F loop for gap propagation, and **diagonal/wavefront**, which processes anti-diagonals directly. Striped is what SSW, Parasail and KSW2 implement; the wavefront algorithm (WFA) is asymptotically better when the sequences are similar, with runtime proportional to the edit distance rather than the product of lengths.

The decision for a textbook and for production is the same: use `block-aligner`, `rust-bio`'s implementations, or bindings to KSW2/Parasail. Writing a correct striped implementation with gap handling is a week of work that reproduces a solved problem. Where custom vectorization is genuinely needed, portable SIMD is now reasonable:

```rust
#![feature(portable_simd)]
use std::simd::{u8x32, cmp::SimdPartialEq, num::SimdUint};

/// Count exact matches between two equal-length sequences, 32 bytes per step.
/// The pattern generalizes: load, compare lanewise, reduce.
pub fn count_matches(a: &[u8], b: &[u8]) -> usize {
    assert_eq!(a.len(), b.len());
    let mut total = 0usize;
    let chunks = a.len() / 32;
    for i in 0..chunks {
        let va = u8x32::from_slice(&a[i * 32..]);
        let vb = u8x32::from_slice(&b[i * 32..]);
        // Mask lanes are all-ones (0xFF) on match; count set lanes.
        total += va.simd_eq(vb).to_bitmask().count_ones() as usize;
    }
    total += a[chunks * 32..].iter().zip(&b[chunks * 32..])
        .filter(|(x, y)| x == y).count();
    total
}
```

Before reaching for intrinsics, check whether the loop is bandwidth-bound rather than compute-bound — most k-mer and pileup loops are, and in that regime a better memory layout (structure-of-arrays, 2-bit packing, cache-friendly block order) beats vectorization.

## Graphs

Assembly graphs, pangenome graphs and splice graphs (Ch. 24, Ch. 34) are the other data-structure-heavy half of the field. `petgraph` covers general graph algorithms; for de Bruijn graphs the node set is implicit in the k-mer set, so the usual representation is a hash set of canonical k-mers plus edge existence derived by extension, which avoids storing edges at all.

```rust
use std::collections::HashMap;

/// Unitig extraction from an implicit de Bruijn graph. Nodes are k-mers;
/// an edge exists when a (k-1)-suffix matches a (k-1)-prefix. Edges are
/// computed on demand from the k-mer set rather than stored.
pub struct DeBruijn {
    kmers: HashMap<u64, u32>,   // canonical k-mer -> count
    k: usize,
}

impl DeBruijn {
    /// Successors of a forward k-mer: four possible single-base extensions.
    fn successors(&self, kmer: u64) -> Vec<u64> {
        let mask = (1u64 << (2 * self.k)) - 1;
        (0..4u64)
            .map(|b| ((kmer << 2) | b) & mask)
            .filter(|&nxt| self.kmers.contains_key(&canonical(nxt, self.k)))
            .collect()
    }

    fn in_degree(&self, kmer: u64) -> usize {
        (0..4u64)
            .map(|b| (kmer >> 2) | (b << (2 * (self.k - 1))))
            .filter(|&prev| self.kmers.contains_key(&canonical(prev, self.k)))
            .count()
    }

    /// A k-mer starts a unitig unless it has exactly one predecessor that
    /// itself has exactly one successor.
    pub fn is_unitig_start(&self, kmer: u64) -> bool {
        self.in_degree(kmer) != 1 || self.successors(kmer).len() != 1
    }
}
```

For pangenome graphs, GFA is the interchange format and `gfa-rs` parses it; the indexed representations (GBZ, GBWT) are the ones that scale to population graphs, and their Rust implementations are the practical access path (Ch. 34).

## Parallelism

`rayon` converts a sequential iterator chain into a work-stealing parallel one, and the borrow checker guarantees the conversion is race-free. The usual pattern for per-record work is a chunked parallel map with a reduction:

```rust
use rayon::prelude::*;
use std::collections::HashMap;

/// Count canonical k-mers across many sequences, in parallel.
pub fn count_kmers(seqs: &[Vec<u8>], k: usize) -> HashMap<u64, u32> {
    seqs.par_iter()
        .fold(HashMap::new, |mut acc, seq| {
            for (_, _, canon) in Kmers::new(seq, k) {
                *acc.entry(canon).or_insert(0) += 1;
            }
            acc
        })
        .reduce(HashMap::new, |mut a, b| {
            for (kmer, n) in b { *a.entry(kmer).or_insert(0) += n; }
            a
        })
}
```

`fold` then `reduce` rather than a shared mutex-protected map: per-thread accumulation with a final merge avoids contention that would otherwise make the parallel version slower than the sequential one.

## Python bindings

PyO3 exposes Rust to Python with near-zero overhead, and `rust-numpy` shares arrays without copying. The interface should be designed so the boundary is crossed rarely with large payloads, not often with small ones — a per-k-mer callback into Python destroys the benefit entirely.

```rust
use pyo3::prelude::*;
use numpy::{PyArray1, PyReadonlyArray1, IntoPyArray};

#[pyfunction]
#[pyo3(signature = (seq, k, w))]
fn minimizer_positions(py: Python<'_>, seq: &[u8], k: usize, w: usize)
    -> PyResult<(Py<PyArray1<u64>>, Py<PyArray1<u64>>)> {
    // Release the GIL for the compute: other Python threads keep running.
    let mins = py.allow_threads(|| minimizers(seq, k, w));
    let (pos, hash): (Vec<u64>, Vec<u64>) =
        mins.into_iter().map(|(p, h)| (p as u64, h)).unzip();
    Ok((pos.into_pyarray(py).unbind(), hash.into_pyarray(py).unbind()))
}

#[pyfunction]
fn gc_content(py: Python<'_>, seq: PyReadonlyArray1<u8>) -> PyResult<f64> {
    let s = seq.as_slice()?;          // borrowed, no copy
    let gc = py.allow_threads(|| {
        s.iter().filter(|&&b| matches!(b, b'G' | b'C' | b'g' | b'c')).count()
    });
    Ok(gc as f64 / s.len() as f64)
}

#[pymodule]
fn seqkernels(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(minimizer_positions, m)?)?;
    m.add_function(wrap_pyfunction!(gc_content, m)?)?;
    Ok(())
}
```

`py.allow_threads` around the compute is what makes the extension usable from a multithreaded Python program, and `abi3-py311` in the Cargo features builds one wheel compatible across Python versions. `maturin` builds and publishes; `maturin develop` is the iteration loop.

## The existing ecosystem

Do not reimplement what exists. `noodles` for formats; `rust-bio` for classical algorithms (alignment, pattern matching, suffix structures, statistics); `rust-htslib` where htslib semantics are needed exactly; `needletail` for fast FASTA/FASTQ parsing; `block-aligner` and `bio-seq` for alignment and packed sequence types; `sourmash`'s Rust core for FracMinHash sketching (Ch. 28); `oxbow` for reading genomic formats into Arrow, which is the clean bridge into the dataframe and ML ecosystem. Several production tools are already Rust end to end, which is the useful existence proof that this is not a research exercise.

The division of labour that works: Rust owns parsing, indexing, k-mer and alignment kernels, and graph traversal; Python owns the model, the experiment, and the plot; the boundary is a NumPy array or an Arrow table, crossed a few times per dataset rather than a few million times per record.
