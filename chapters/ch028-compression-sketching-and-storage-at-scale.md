# Chapter 28 - Compression, Sketching, and Storage at Scale

- [Where the bits are](#where-the-bits-are)
- [Reference-based compression](#reference-based-compression)
  - [Alternatives and the lossy question](#alternatives-and-the-lossy-question)
- [Succinct data structures](#succinct-data-structures)
  - [The r-index and the move structure](#the-r-index-and-the-move-structure)
  - [Building a run-length index](#building-a-run-length-index)
  - [k-mer dictionaries](#k-mer-dictionaries)
- [MinHash and FracMinHash](#minhash-and-fracminhash)
  - [Bottom-*k* MinHash](#bottom-k-minhash)
  - [FracMinHash](#fracminhash)
  - [Where sketching fails](#where-sketching-fails)
- [k-mer databases](#k-mer-databases)
- [Tiered storage and cost models](#tiered-storage-and-cost-models)

Sequencing produces more data than it produces information. A 30x human genome is roughly 100 Gbase of reads describing a 3 Gbase genome that differs from the reference at about 5 million positions. The redundancy is enormous and structured, and four families of technique exploit it differently: exact compression removes it, sketching discards it deliberately, succinct structures index it in space proportional to its compressed size, and storage tiering prices it.

## Where the bits are

Take an aligned 30x human genome. Its entropy divides unevenly.

**Bases** are nearly free when a reference exists. The read sequence is the reference plus a handful of differences, so the information content is the alignment position plus the difference list, not the sequence. For a read of length $\ell$ at error rate $e$ against a reference the sample differs from at rate $d$, the difference list costs roughly $\ell(e+d)(\log_2 \ell + 2)$ bits rather than $2\ell$.

**Quality strings** are the bulk. One byte per base, high entropy, weakly predictable from neighbours. In a BAM of short reads, quality is typically the majority of the compressed file. This is why Illumina moved to 4-level quality binning: it reduces the per-base alphabet from ~40 symbols to 4 and makes the series run-length-compressible. On the first million NovaSeq records, quality compressed to 9.17 MB with CRAM 3.1's rANS with PACK and RLE transforms and to 7.21 MB with `fqzcomp` at `-s1` (Bonfield, 2022; the full codec comparison is in Ch. 27).

**Read names** are structured and repetitive (instrument, run, flow cell, lane, tile, x, y). Field-aware tokenisation exploits this: CRAM 3.1's `tok3` compressed ten blocks of 100 000 name-sorted NovaSeq read names to 0.88 MB against bzip2's 2.52 MB. For many analyses the names carry no information at all and the right compression ratio is infinite.

**Long reads invert the picture.** PacBio CLR and nanopore quality values are high-entropy and dominate the file, and their base error rate is high enough that the difference list is no longer short. Bonfield reports little change across CRAM versions and profiles on PacBio CLR for exactly this reason. HiFi and duplex nanopore partly restore the short-difference-list regime.

## Reference-based compression

CRAM's mechanism is to code each aligned base as a difference from the reference and to separate every field into its own compressed stream (the container, slice and block layout, the data-series keys and the codec table are in Ch. 27). Two pieces of that machinery are specifically compression machinery.

The **substitution matrix** `SM`, a mandatory five-byte entry in the compression header's preservation map, encodes for each reference base the ranking of the three possible substitutions. A substitution is then stored as a two-bit index into that ranking rather than as a base. Because transitions outnumber transversions roughly 2:1 in real data, the most common substitution gets the shortest code, and the matrix is fitted per file.

The **embedded reference**, addressed by the slice header's embedded-reference content id, writes the referenced bases into the slice. This converts CRAM from a format with an external dependency into a self-contained one, at a size cost. For archival the trade is worth taking: a CRAM whose reference cannot be retrieved byte-for-byte is not a compressed file, it is a lost file. The per-slice reference MD5 makes the failure loud rather than silent, which is the only mercy in the design.

### Alternatives and the lossy question

| Tool | Approach | Input | Reversible |
|---|---|---|---|
| CRAM 3.1 | reference delta + per-series codecs | aligned reads | yes (lossless profiles) |
| `zstd --long` over BAM | generic LZ + entropy coding | anything | yes |
| Genozip | field-aware domain codecs, VCF/FASTQ/BAM/SAM | reads and variants | yes and lossy modes |
| SPRING | read reordering + assembly-free consensus | unaligned short reads | yes and lossy modes |
| MBGC | multi-genome collection compression | assembled genomes | yes |
| Quality binning (8-bin, 4-bin, Illumina) | alphabet reduction | quality strings | no |
| Read-name discard | drop the series | read names | no |

The compressor that wins on assembled genome *collections* is a different class of tool: because genomes of the same species are nearly identical, cross-genome redundancy dwarfs within-genome redundancy. MiniPhy with MBGC compressed the 661k bacterial assembly collection from 805 GB to 20.7 GB, a 38.9x improvement at 31.3 kB per genome, and with XZ to 29.0 GB (27.8x, 43.8 kB per genome) (Břinda et al., *Nature Methods*, 2024). The ordering that enables this is phylogenetic compression, treated with the k-mer databases below.

Lossy compression is a decision about which downstream analyses remain possible, and it is irreversible. Quality binning to four levels is tolerable for germline SNV calling, where the caller's likelihood is dominated by depth, and damaging for low-allele-fraction somatic calling and for any method that recalibrates base qualities. Discarding read names breaks optical-duplicate detection (which needs tile and coordinate) and any UMI scheme that stores the UMI in the name. Discarding the raw nanopore signal forecloses recalling with a future model, which Ch. 25 shows is worth more than any storage saving: `fast`-to-`sup` recalling changes indel F1 by an order of magnitude and cannot be done from FASTQ.

## Succinct data structures

A succinct structure occupies space close to the information-theoretic minimum for the object while answering queries in time comparable to a non-compressed structure. The building block is rank/select on a bit vector $B$ of length $n$: $\mathrm{rank}_1(i)$ counts ones before position $i$, $\mathrm{select}_1(j)$ returns the position of the $j$th one. Both are answerable in $O(1)$ with $n + o(n)$ bits using a two-level block/superblock directory, which is the result everything else is built on.

The FM-index (Ch. 17 is canonical for its construction) stores a text in space proportional to its compressed size and counts occurrences of a pattern in time proportional to the pattern length, via backward search over the BWT using rank queries. Its space is $O(n)$ in the text length, which becomes the problem for pangenomes: 100 human haplotypes are 300 Gbase, almost all of it repeated.

### The r-index and the move structure

The run-length-encoded BWT has $r$ runs, and for a collection of near-identical genomes $r \ll n$: adding a haplotype adds runs only where it differs. The *r-index* (Gagie, Navarro and Prezza, 2018, 2020) stores the BWT in $O(r)$ space and still supports backward search, sampling the suffix array at run boundaries — two values per run — so that locate works without the $O(n/\text{rate})$ position array of the plain FM-index. This makes pangenome-scale full-text indexing feasible. SPUMONI applies it to matching-statistic computation, which is the structure Sigmoni uses for raw-signal classification (Ch. 25).

The $O(r)$-space win comes with a cache-locality loss: each LF step is a rank query on a compressed structure, which is a dependent chain of random memory accesses. The *move structure* (Nishimoto and Tabei, 2021) replaces the rank query with arithmetic. It stores one table row per BWT run holding the run character $c$, its length $\ell$, its BWT offset $p$, the LF-image $\pi$ of the run head, and the index $\xi$ of the run containing $\pi$. An LF step reads one row, jumps via $\pi$, and adds the within-run offset; a "fast-forward" corrects the case where the jump lands in a preceding run. Splitting runs bounds the number of fast-forwards, adding at most $rd - 1$ rows for a parameter $d$.

**Movi** (Zakeri et al., *iScience*, 2024) implements this. The measured trade is stark.

| Task | Structure | Index size | Time |
|---|---|---|---|
| PMLs, Zymo mock (67 GB FASTA, ~800K ONT reads) | SPUMONI (r-index) | 1.8 GB | 9:20:55 |
| | Movi-default | 8.5 GB | 0:18:40 |
| | Movi-constant | 14 GB | 0:24:01 |
| Count, 10M simulated 150 bp reads | r-index | 1 GB | 44:05 |
| | Movi-default | 3.2 GB | 2:43 |
| | Movi-constant | 11 GB | 2:48 |
| HPRC, 94 haplotypes | SPUMONI | 16 GB | |
| | Movi | 79 GB | |

Movi-default was 30x faster than SPUMONI on the PML task with an index 4.7x larger; its median inner-loop latency was 91 ns against SPUMONI's 2228 ns. Movi's index grew 1.2x from 5 to 94 HPRC haplotypes against SPUMONI's 1.86x, so the gap narrows as the collection becomes more redundant: the move table is already run-structured, while the r-index's auxiliary structures are not.

The pseudo-matching length these structures compute is not the longest exact match, and comparing a PML rate against a MEM rate overstates the speed advantage. On one million short reads the PML corresponded to the longest MEM for 195 of them and for none of the long reads, averaging 22-27% shorter (Li, ropebwt3, 2024). PML is adequate for classification, where only the presence of a long match matters, and not for seeding an alignment.

### Building a run-length index

Construction, not query, is the bottleneck. Prefix-free parsing (Boucher, Gagie, Kuhnle, Langmead, Manzini and Mun, 2019) underlies MONI and Movi but needs more memory than the input sequences, which bounds the collection size a given machine can index at all. `ropebwt3` (Li, *Bioinformatics*, 2024) builds the BWT incrementally instead: compute the partial multi-string BWT of a batch with `libsais`, then merge it into a run-length-encoded B+-tree holding the accumulated BWT, giving $O(n \log r)$ time and $O(r \log r)$ space with no temporary disk and the ability to append genomes to a finished index. On 100 haplotype-resolved human assemblies (about 600 Gb including both strands):

| Tool | Elapsed | Peak RAM | Working disk |
|---|---|---|---|
| grlBWT | 8.3 h | 84.8 GB | ~2 TB |
| ropebwt3 | 20.5 h | 83.0 GB | none |
| pfp-thresholds | <51.7 h | 788.1 GB | - |
| metagraph (lossless k-mer) | 16.9 h | 251.0 GB | - |

On 320 HPRC human assemblies ropebwt3 took 81.2 h at 99.2 GB (64.9 h at 170.5 GB with merge and partial construction overlapped), against 23.3 h and 270.4 GB for grlBWT. On 7.33 Tb of AllTheBacteria assemblies it took 25.6 days at 67.3 GB peak, producing a 14.66-trillion-symbol double-strand BWT whose final static index is 27.6 GB. Query throughput against the 100-genome human index on 125 bp short reads was 1758.5 kb/s for SMEMs of 31 bp or longer at 10.6 GB, against 453.2 kb/s and 68.4 GB for MONI and 5894.0 kb/s at 47.6 GB for Movi's pseudo-matching length.

Run-based sampling is not universally the right choice, and the bacterial case shows where it inverts. The standard r-index samples two suffix-array values per run, so for a BWT with 17.6 billion runs it would exceed 200 GB, while an FM-index sampling one position per 8,192 bp of text takes 17.5 GB (Li, 2024). Sampling by run wins only when $r \ll n/\text{rate}$, which holds for a redundant collection of one species and fails for a diverse one.

### k-mer dictionaries

A membership-and-rank dictionary over a fixed k-mer set is the other recurring primitive. **SSHash** (Pibiri, *Bioinformatics*, 2022) exploits the fact that a de Bruijn graph's k-mers come as maximal stitched unitigs: consecutive k-mers overlap in $k-1$ characters, so storing the unitig strings at 2 bits per base and locating each *super-k-mer* (a maximal run of k-mers sharing one minimizer) by absolute offset costs far less than storing k-mers individually. A minimal perfect hash maps minimizers to buckets; buckets exceeding $2^\ell$ super-k-mers ($\ell = 6$) get their own MPHFs in a *skew index*, which covers the 1.86% of k-mers in the 0.016% of buckets that are oversized at a cost below 0.21 bits per k-mer. Canonical parsing takes the minimum of a k-mer's and its reverse complement's minimizer, so one bucket answers either strand.

Measured on the human genome at $k=31$: 8.28 bits per k-mer with 1338 ns positive-lookup latency for the regular parsing at $m=20$, and 9.39 bits per k-mer with 990 ns for the canonical parsing at $m=19$. Across cod, kestrel and a bacterial collection, canonical parsing cost 1.0-1.5 additional bits per k-mer and gained 1.4-2.0x lookup speed. SSHash's space is 2-2.5x smaller than Blight and 3-5x smaller than Pufferfish; dBG-FM at $s=128$ is smaller still (3.48 bits per k-mer on cod) and much slower to query.

## MinHash and FracMinHash

Exact set comparison over k-mer sets is $O(n)$ in genome size per pair and $O(n N^2)$ for a collection. Sketching replaces the sets with small summaries whose comparison is $O(s)$, and the design question is which summary preserves which statistic.

### Bottom-$k$ MinHash

Hash every k-mer with $h: \Sigma^k \to [0, H]$ and keep the $s$ smallest hash values. For two sets $A$, $B$, the fraction of the union's $s$ smallest hashes that lie in both is an unbiased estimator of the Jaccard index $J = |A \cap B| / |A \cup B|$, with variance $J(1-J)/s$. **Mash** (Ondov et al., 2016) built genome distance estimation on this with $s \approx 1000$, converting Jaccard to a per-base mutation rate under a Poisson model of k-mer survival: if each base mutates independently with probability $p$, a given k-mer survives with probability $(1-p)^k$, giving

$$ D = -\frac{1}{k}\ln\!\left(\frac{2J}{1+J}\right). $$

The $2J/(1+J)$ factor converts Jaccard to the fraction of shared k-mers, because $J$ counts the intersection against the union and the survival model is about the intersection against one set.

Bottom-$k$'s defect is size asymmetry. The $s$ smallest hashes of the union of a 5 Mb bacterial genome and a 3 Gb human genome are almost all from the human genome, so the estimated Jaccard of a plasmid against a metagenome is near zero whether or not the plasmid is fully present. Jaccard is the wrong statistic for asymmetric comparisons, and a fixed-size sketch cannot express the right one.

### FracMinHash

FracMinHash keeps every hash below a threshold: $\mathrm{FRAC}_s(A) = \{h(a) : a \in A,\ h(a) < sH\}$ for scale factor $s$, equivalently "keep one in every $1/s$ of hash space". Sketch size is now proportional to set size, which is the property bottom-$k$ gives up, and sketches of different genomes cover the *same* region of hash space, so intersections are directly comparable. `sourmash` uses this with the `scaled` parameter $1/s$.

The estimators follow. $|{\rm FRAC}_s(A)| / s$ estimates $|A|$; the intersection of two sketches, divided by one sketch's size, estimates containment $C(A, B) = |A \cap B| / |A|$. The containment estimator is biased, by a factor $1 - (1-s)^{|A|}$: with probability $(1-s)^{|A|}$ the sketch of $A$ is empty. Dividing by that factor gives the debiased $\hat C_{\rm frac}$, which requires $|A|$ (known, or estimated by HyperLogLog). The factor is within rounding of one for any realistic $|A|$ and $s$, and matters only for very small sets.

From containment, ANI follows by inverting the same Poisson survival model:

$$ \hat p = 1 - \hat C_{\rm frac}(A,B)^{1/k}, \qquad \widehat{\rm ANI} = 1 - \hat p. $$

Hera, Pierce-Ward and Koslicki (*Genome Research*, 2023) derive confidence intervals for $\hat p$ by matching the observed containment to its expectation and variance under the mutation process, with bounds the unique solutions involving $\Phi^{-1}$; their simulations at $s = 0.1$ gave 95% intervals with about 95% empirical coverage. No tractable interval exists for the Jaccard-derived estimate, which is a further argument for containment.

```rust
use std::collections::{BinaryHeap, HashMap};

// MurmurHash3 x64_128, first 64 bits. sourmash and Mash both hash canonical
// k-mers with this function (sourmash uses seed 42), so sketches built here
// are comparable with sketches those tools emit.
fn murmur3_x64_128(key: &[u8], seed: u32) -> (u64, u64) {
    const C1: u64 = 0x87c3_7b91_1142_53d5;
    const C2: u64 = 0x4cf5_ad43_2745_937f;
    let (mut h1, mut h2) = (seed as u64, seed as u64);
    let nblocks = key.len() / 16;

    for i in 0..nblocks {
        let k1 = u64::from_le_bytes(key[i * 16..i * 16 + 8].try_into().unwrap());
        let k2 = u64::from_le_bytes(key[i * 16 + 8..i * 16 + 16].try_into().unwrap());
        h1 ^= k1.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
        h1 = h1.rotate_left(27).wrapping_add(h2).wrapping_mul(5).wrapping_add(0x52dc_e729);
        h2 ^= k2.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
        h2 = h2.rotate_left(31).wrapping_add(h1).wrapping_mul(5).wrapping_add(0x3849_5ab5);
    }

    let tail = &key[nblocks * 16..];
    let (mut k1, mut k2) = (0u64, 0u64);
    for (i, &b) in tail.iter().enumerate() {
        if i < 8 { k1 |= (b as u64) << (8 * i) } else { k2 |= (b as u64) << (8 * (i - 8)) }
    }
    if !tail.is_empty() {
        if tail.len() > 8 {
            h2 ^= k2.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
        }
        h1 ^= k1.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
    }

    h1 ^= key.len() as u64;
    h2 ^= key.len() as u64;
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    h1 = fmix64(h1);
    h2 = fmix64(h2);
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    (h1, h2)
}

fn fmix64(mut k: u64) -> u64 {
    k ^= k >> 33;
    k = k.wrapping_mul(0xff51_afd7_ed55_8ccd);
    k ^= k >> 33;
    k = k.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    k ^= k >> 33;
    k
}

#[inline]
fn code(b: u8) -> Option<u64> {
    match b {
        b'A' | b'a' => Some(0),
        b'C' | b'c' => Some(1),
        b'G' | b'g' => Some(2),
        b'T' | b't' => Some(3),
        _ => None,
    }
}

/// Emits the canonical (lexicographically smaller of forward and reverse
/// complement) k-mer at each position, skipping windows containing a
/// non-ACGT base. k <= 32.
fn for_each_canonical_kmer<F: FnMut(&[u8])>(seq: &[u8], k: usize, mut f: F) {
    assert!((1..=32).contains(&k));
    let mask = if k == 32 { u64::MAX } else { (1u64 << (2 * k)) - 1 };
    let shift = 2 * (k - 1);
    let (mut fwd, mut rev, mut filled) = (0u64, 0u64, 0usize);
    let mut buf = vec![0u8; k];

    for &b in seq {
        match code(b) {
            Some(c) => {
                fwd = ((fwd << 2) | c) & mask;
                rev = (rev >> 2) | ((3 - c) << shift);
                filled += 1;
            }
            None => {
                filled = 0;
                fwd = 0;
                rev = 0;
                continue;
            }
        }
        if filled >= k {
            let canon = fwd.min(rev);
            // Render as text so the hash matches sourmash, which hashes the
            // k-mer string, not its 2-bit packing.
            for i in 0..k {
                buf[i] = b"ACGT"[((canon >> (2 * (k - 1 - i))) & 3) as usize];
            }
            f(&buf);
        }
    }
}

#[derive(Clone)]
pub struct FracMinHash {
    pub k: usize,
    pub scaled: u64,
    max_hash: u64,
    /// hash -> multiplicity of the k-mer in the input
    pub abundances: HashMap<u64, u64>,
    /// Total k-mers seen, retained or not.
    pub total_kmers: u64,
}

impl FracMinHash {
    pub fn new(k: usize, scaled: u64) -> Self {
        assert!(scaled >= 1);
        Self {
            k,
            scaled,
            // Retain h iff h < 2^64 / scaled, so E[|sketch|] = |distinct| / scaled.
            max_hash: (u64::MAX as u128 / scaled as u128) as u64,
            abundances: HashMap::new(),
            total_kmers: 0,
        }
    }

    pub fn add_sequence(&mut self, seq: &[u8]) {
        let max_hash = self.max_hash;
        let mut total = 0u64;
        let mut hits: Vec<u64> = Vec::new();
        for_each_canonical_kmer(seq, self.k, |kmer| {
            total += 1;
            let h = murmur3_x64_128(kmer, 42).0;
            if h < max_hash {
                hits.push(h);
            }
        });
        self.total_kmers += total;
        for h in hits {
            *self.abundances.entry(h).or_insert(0) += 1;
        }
    }

    pub fn len(&self) -> usize { self.abundances.len() }
    pub fn is_empty(&self) -> bool { self.abundances.is_empty() }

    /// Unbiased estimate of distinct k-mers: the sketch is a uniform 1/scaled
    /// sample of hash space, so the count scales back up directly.
    pub fn cardinality(&self) -> f64 {
        self.len() as f64 * self.scaled as f64
    }

    fn intersection_size(&self, other: &Self) -> usize {
        assert_eq!(self.k, other.k, "k mismatch");
        assert_eq!(self.scaled, other.scaled, "scaled mismatch");
        self.abundances
            .keys()
            .filter(|h| other.abundances.contains_key(*h))
            .count()
    }

    /// |A n B| / |A|. Valid only when both sketches share k and scaled.
    pub fn containment(&self, other: &Self) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        self.intersection_size(other) as f64 / self.len() as f64
    }

    /// Debiased containment: divides out the probability 1 - (1-s)^|A| that
    /// the sketch of A is non-empty. `cardinality_a` is |A|, known or
    /// HyperLogLog-estimated.
    pub fn containment_debiased(&self, other: &Self, cardinality_a: f64) -> f64 {
        let s = 1.0 / self.scaled as f64;
        let bias = 1.0 - (1.0 - s).powf(cardinality_a);
        if bias <= 0.0 {
            return 0.0;
        }
        self.containment(other) / bias
    }

    /// Abundance-weighted containment: the fraction of *this* sketch's k-mer
    /// mass, not of its distinct k-mers, that `other` contains. This tracks
    /// the fraction of a metagenome's reads attributable to a reference,
    /// where plain containment tracks the fraction of the reference present.
    pub fn weighted_containment(&self, other: &Self) -> f64 {
        assert_eq!(self.k, other.k, "k mismatch");
        assert_eq!(self.scaled, other.scaled, "scaled mismatch");
        let total: u64 = self.abundances.values().sum();
        if total == 0 {
            return 0.0;
        }
        let shared: u64 = self
            .abundances
            .iter()
            .filter(|(h, _)| other.abundances.contains_key(*h))
            .map(|(_, c)| *c)
            .sum();
        shared as f64 / total as f64
    }

    pub fn jaccard(&self, other: &Self) -> f64 {
        let inter = self.intersection_size(other);
        let union = self.len() + other.len() - inter;
        if union == 0 { 0.0 } else { inter as f64 / union as f64 }
    }

    /// Mash distance: the per-base substitution rate implied by Jaccard under
    /// a Poisson model of mutated k-mers.
    pub fn mash_distance(&self, other: &Self) -> f64 {
        let j = self.jaccard(other);
        if j <= 0.0 {
            return 1.0;
        }
        -(1.0 / self.k as f64) * (2.0 * j / (1.0 + j)).ln()
    }

    /// ANI from containment, inverting (1-p)^k = C.
    pub fn ani(&self, other: &Self, cardinality_a: f64) -> f64 {
        let c = self.containment_debiased(other, cardinality_a);
        if c <= 0.0 { 0.0 } else { c.powf(1.0 / self.k as f64) }
    }

    /// Bottom-k (MinHash proper) view of the same hash stream. Fixed-size
    /// sketches give fixed memory per genome but lose the containment
    /// estimator, because bottom-k sketches of a small and a large genome
    /// cover different fractions of hash space.
    pub fn bottom_k(&self, n: usize) -> Vec<u64> {
        let mut heap: BinaryHeap<u64> = BinaryHeap::with_capacity(n + 1);
        for &h in self.abundances.keys() {
            heap.push(h);
            if heap.len() > n {
                heap.pop();
            }
        }
        let mut v = heap.into_vec();
        v.sort_unstable();
        v
    }

    /// Downsample to a coarser scaled value. FracMinHash sketches are a nested
    /// family: a scaled=1000 sketch is recoverable from a scaled=100 one,
    /// never the reverse.
    pub fn downsample(&self, scaled: u64) -> Self {
        assert!(scaled >= self.scaled, "cannot refine a sketch");
        let max_hash = (u64::MAX as u128 / scaled as u128) as u64;
        Self {
            k: self.k,
            scaled,
            max_hash,
            abundances: self
                .abundances
                .iter()
                .filter(|(h, _)| **h < max_hash)
                .map(|(h, c)| (*h, *c))
                .collect(),
            total_kmers: self.total_kmers,
        }
    }
}
```

The `murmur3_x64_128` implementation reproduces the reference value `0xcbd8a7b341bd9b02` for `"hello"` at seed 0.

On a 2 Mbase pseudo-random sequence $A$, a sequence $B$ sharing $A$'s first 60% and diverging thereafter, plus 40 tandem copies of a 5 kb block appended to $A$ only, at $k=21$ and `scaled` 1000:

| Quantity | Sketch estimate | Exact |
|---|---|---|
| distinct k-mers in $A$ | 2 040 000 | 2 004 997 |
| $C(A,B)$ | 0.6029 | 0.5985 |
| abundance-weighted $C(A,B)$ | 0.5506 | |
| $J(A,B)$ | 0.4308 | 0.4278 |
| Mash distance | 0.02415 | |

The sketch held 2040 hashes, so these estimates came from 0.1% of the k-mers. The gap between plain containment (0.6029) and the abundance-weighted form (0.5506) is the tandem block: few distinct k-mers, high multiplicity, absent from $B$. Plain containment answers "what fraction of $A$'s sequence is in $B$"; the weighted form answers "what fraction of $A$'s *reads* would $B$ explain". For reference-presence questions use the former; for metagenome abundance profiling use the latter.

### Where sketching fails

**Below the threshold.** An organism at 0.1% abundance in a metagenome contributes about $10^{-3}$ of the k-mers. With `scaled` 1000 the expected number of its k-mers retained from a 5 Mb genome is $5000 \times 10^{-3} = 5$, which is indistinguishable from noise. Detecting low-abundance members requires a smaller `scaled`, and the sketch size grows proportionally. This is the main reason `sourmash gather` on real metagenomes uses `scaled` 1000 for genomes and smaller values for viral and plasmid searches.

**k is the resolution knob and a trap.** Survival probability $(1-p)^k$ means large $k$ saturates (no shared k-mers) at small $p$, and small $k$ saturates in the other direction (random k-mer sharing between unrelated genomes). At $k=21$ a 5% divergence leaves $(0.95)^{21} = 0.34$ of k-mers; at 20% divergence it leaves 0.009. Mash distance above about $0.1$ with $k=21$ is noise. Cross-species comparisons need protein-space k-mers or smaller $k$ with a larger reference.

**Horizontal transfer and contamination inflate containment.** A plasmid shared between two unrelated bacteria raises their containment without raising their relatedness. Containment measures sequence presence, not ancestry, and conflating the two is the standard misreading of a `sourmash gather` result.

**Repeats break the Poisson model.** The mutation-rate estimators assume k-mers survive independently. In a genome where 50% of k-mers lie in repeats, a single repeat-family mutation changes many k-mers at once, and the derived confidence intervals are too narrow.

## k-mer databases

Counting, membership and colour (which input contains this k-mer) are three different queries with different structures.

**Counting.** KMC and Jellyfish partition k-mers by prefix or minimizer into disk-backed bins, sort or hash each bin in memory, and merge. The design constraint is that a human genome holds of order $10^9$ distinct 31-mers and a deep read set holds an order of magnitude more once error k-mers are included, so the structure never fits in memory uncompressed and the algorithm is an external sort. Discarding singletons removes most error k-mers and most of the memory pressure, at the cost of discarding genuine low-coverage sequence too.

**Colour.** A coloured de Bruijn graph answers which of $N$ inputs contains a k-mer. Bifrost stores unitigs with a per-unitig colour bit matrix; Metagraph stores an annotated graph with compressed annotation matrices (BRWT, row-diff); Themisto and Fulgor separate the k-mer dictionary (SSHash-class) from the colour sets and compress the colour sets by deduplicating identical ones, which is effective because in a large collection most k-mers share a colour set with many others.

**Approximate membership.** A Bloom filter per input answers membership with one-sided error; the problem is querying $N$ of them. An *interleaved Bloom filter* (IBF) places $b$ equal-length Bloom filters side by side in one bit vector, interleaved so that the $b$ bits for a given hash position are contiguous. A query's $h$ hash functions each select a $b$-bit sub-vector, and their bitwise AND is a binning bit vector marking the bins containing the k-mer: one cache line per hash function instead of $b$ independent filter probes. The flaw is that all filters must be the same size, so the largest input sets the whole index's size, and query time grows with $b$.

The **hierarchical IBF** (Mehringer et al., *Genome Biology*, 2023) adds a tree. A *user bin* is a set of sequences the user groups; a *technical bin* is a slot in an internal IBF. A user bin may be split over several technical bins, occupy one, or be merged with other small user bins into one, and a merged technical bin gets a child IBF built recursively. A dynamic program over HyperLogLog size estimates chooses the layout, minimising $|{\rm HIBF}| = M \cdot (i+1) + \alpha L$ with $\alpha = 1.2$ by default, where $M$ tracks the maximum technical-bin size and $L$ the cost of lower-level IBFs; $t_{\max}$ defaults to $\sqrt{\#\text{user bins}}$ rounded to a multiple of 64. A query counts per technical bin at the top level and descends into a child IBF only when its merged bin passes threshold.

Measured: on 4 GiB of random sequence split into up to $2^{20}$ user bins (64 GiB total, 10 million 250 bp reads, 32-mers, 5% false-positive rate), the HIBF was 297 times faster than the flat IBF at a million user bins. On 25 321 RefSeq archaeal and bacterial genomes (about 98.8 GiB uncompressed, 10 million queries), the HIBF index built in about 40 min against 32 min for the IBF and 34 min for COBS, occupied 133 GiB on disk against COBS's 104 GiB and Bifrost's 68 GiB, and answered the ten million queries in 4 min, a factor of 24 faster than Metagraph and about 3x faster than the flat IBF using a third of its RAM. On the balanced simulated data the HIBF's index and query RAM exceeded the flat IBF's: the hierarchy pays only when bin sizes are skewed, which real genome collections are and simulated uniform splits are not.

**Phylogenetic compression** (Břinda et al., *Nature Methods*, 2024) is a reordering, not a new structure: cluster genomes by phylogeny, concatenate within clusters, and let a general-purpose compressor or a k-mer index exploit the resulting locality. Compressing the 661k bacterial COBS indexes this way took them from 937 GB to 110 GB (8.51x), and the quality-filtered 661k-HQ subset to 72.8 GB (12.3x). Phylign queries the resulting 102 GB database (29.2 GB assemblies plus 72.8 GB indexes, 12 GB RAM) on a desktop: 3.9 h for 1856 ARG-ANNOT resistance genes, 11 h for 2826 plasmid sequences, 4.3 h for 158 583 nanopore reads. The significance is the hardware, not the time: a petabase-scale bacterial search that previously required a cluster runs on one machine.

| Structure | Query | Space behaviour | Measured anchor |
|---|---|---|---|
| KMC / Jellyfish | count | external sort, disk-bound | |
| SSHash | membership + rank, exact | 6.5-9.4 bits per k-mer | 8.28 bpk, 1338 ns/lookup, human $k$=31 |
| Bifrost | colour, exact | unitig + colour matrix | 68 GiB on 25 321 RefSeq genomes |
| Fulgor / Themisto | colour, exact | dictionary + deduplicated colour sets | |
| COBS | colour, approximate | one Bloom filter per input | 104 GiB on the same 25 321 genomes |
| IBF | colour, approximate | $b \times n$ bits, largest input sets $n$ | |
| HIBF | colour, approximate | DP layout over HLL estimates | 133 GiB, 4 min / 10M queries |
| Metagraph | colour, exact | compressed annotation matrices | 24x slower than HIBF on the same queries |
| Phylogenetic compression | reordering for any of the above | 8.5-12.3x on COBS indexes | 661k collection, 102 GB on a desktop |
| r-index / move structure | full-text matching statistics | $O(r)$ in BWT runs | Movi 79 GB vs SPUMONI 16 GB, 94 HPRC haplotypes |
| FracMinHash | containment, approximate | $|A|/s$ hashes | 2040 hashes for 2 Mbase at scaled 1000 |

## Tiered storage and cost models

Cloud object storage prices three things separately: capacity per unit time, requests, and retrieval. Archive tiers reduce the first by one to two orders of magnitude and raise the third by more, plus a minimum billable storage duration. The structural facts, which outlast any price sheet: S3 Standard-IA has a 30-day minimum, Glacier Instant Retrieval and Glacier Flexible Retrieval 90 days, Glacier Deep Archive 180 days; Standard-IA and Glacier Instant Retrieval charge retrieval on a normal GET, while Flexible Retrieval and Deep Archive require a restore request with its own retrieval charge and latency measured in hours. Equivalent tiering exists on Azure (Hot/Cool/Cold/Archive) and GCS (Standard/Nearline/Coldline/Archive) with the same shape and different constants.

The decision is not which tier is cheapest but whether to keep the artefact at all, given that it can be regenerated.

$$ \text{keep}(T) = c_{\rm store}\,S\,T + p\,\big(c_{\rm req} + c_{\rm ret} S\big), \qquad \text{regenerate}(T) = p\,c_{\rm compute}(S) $$

over a horizon $T$ with access probability $p$ per horizon, size $S$, and $c_{\rm compute}$ the cost of rebuilding the artefact from its upstream input (which must itself be kept). Keeping is correct when $c_{\rm store} S T < p(c_{\rm compute} - c_{\rm req} - c_{\rm ret} S)$.

```python
from dataclasses import dataclass

@dataclass
class Tier:
    name: str
    store_per_gb_month: float     # capacity
    retrieve_per_gb: float        # restore/GET data charge
    request_per_1k: float         # GET or restore requests
    min_duration_days: int        # minimum billable duration
    first_byte_latency_s: float

def cost(tier: Tier, size_gb: float, months: float, reads_per_month: float,
         objects: int) -> dict:
    """Total cost of holding `size_gb` in `tier` for `months`, read
    `reads_per_month` times per month. Objects are counted because request
    charges scale with object count, not bytes: one million 1 MB objects and
    one 1 TB object cost the same to store and 10^6 times as much to list."""
    billable_months = max(months, tier.min_duration_days / 30.0)
    storage = tier.store_per_gb_month * size_gb * billable_months
    n_reads = reads_per_month * months
    retrieval = tier.retrieve_per_gb * size_gb * n_reads
    requests = tier.request_per_1k * (objects / 1000.0) * n_reads
    return {
        "tier": tier.name,
        "storage": storage,
        "retrieval": retrieval,
        "requests": requests,
        "total": storage + retrieval + requests,
        "latency_s": tier.first_byte_latency_s,
    }

def keep_or_regenerate(tier: Tier, size_gb: float, months: float,
                       access_prob: float, compute_cost: float,
                       objects: int) -> str:
    """Compare holding the artefact against recomputing it on demand.
    `compute_cost` is the cost of rebuilding it once from retained inputs."""
    hold = cost(tier, size_gb, months, access_prob / months, objects)["total"]
    regen = access_prob * compute_cost
    return "keep" if hold < regen else f"regenerate (saves {hold - regen:,.2f})"
```

Fill the `Tier` constants from the current price sheet of the provider in use; the figures move, and quoting them here would date the analysis. What does not move is the shape of the answer.

**Keep raw signal or raw reads.** They cannot be regenerated at any price, because the sample is gone. This is the one category where archive tiering, not deletion, is the answer.

**Keep CRAM, not BAM, and keep the reference with it.** CRAM at 3.1-3.5x smaller than BAM on NovaSeq data (Ch. 27) pays for itself immediately in capacity, and the retrieval asymmetry favours it too, because a column-projecting query over CRAM transfers fewer bytes.

**Regenerate alignments.** An aligned file is a deterministic function of reads, reference and aligner version. If the pipeline is pinned (Ch. 18), realigning costs compute that is often less than years of capacity, and the compute cost falls over time while the capacity cost does not.

**Never archive a pVCF.** A dense project VCF grows quadratically in cohort size (Ch. 27) and compresses poorly because most of its content is structurally redundant rather than statistically redundant. Archive the per-sample gVCFs and the reference-block representation; regenerate any dense matrix on demand.

**Count objects, not just bytes.** Request charges and listing latency scale with object count. A Zarr store chunked at 1 MB over a 10 TB matrix is $10^7$ objects; the same store sharded (Ch. 27) is a few thousand. The capacity cost is identical and the request cost differs by four orders of magnitude.

The practice in public archives reflects these constraints. The SRA stores submitted reads and serves them through on-demand format conversion rather than storing every representation. The ENA retains submitted files and generates derived ones. Both have moved, repeatedly, toward reference-based and lossy-quality representations, and each such move is a permanent decision about which future analyses remain possible, made on behalf of researchers who have not yet proposed them.
