# Chapter 24 - Assembly Algorithms

- [The problem is ill-posed](#the-problem-is-ill-posed)
- [Overlap-layout-consensus and string graphs](#overlap-layout-consensus-and-string-graphs)
- [de Bruijn graphs](#de-bruijn-graphs)
- [Multiplex de Bruijn graphs](#multiplex-de-bruijn-graphs)
- [hifiasm and read-level graphs](#hifiasm-and-read-level-graphs)
- [Repeat resolution](#repeat-resolution)
- [Bubbles and superbubbles](#bubbles-and-superbubbles)
- [Where assembly fails](#where-assembly-fails)

Assembly reconstructs a genome from reads that are individually far shorter than the repeats they must span. The algorithmic core is a graph whose vertices and edges encode local sequence agreement and whose paths encode candidate reconstructions; the biology enters as the repeat structure that makes most of those paths wrong. De Bruijn graphs and string graphs are developed here; haplotype-resolved assembly outcomes and phasing strategies are in Ch. 30, assembly evaluation in Ch. 32.

## The problem is ill-posed

Formulated as shortest common superstring, assembly is NP-hard and, worse, the shortest superstring is the wrong answer: it collapses every repeat to a single copy. The honest formulation is that a read set is consistent with a set of genomes, and the assembly graph is a representation of that set. Nagarajan and Pop (2009) showed that assembly is tractable only under assumptions about repeat structure and coverage that real genomes violate; Bresler, Bresler and Tse (2013) gave an information-theoretic feasibility threshold in terms of read length against the interleaved-repeat length distribution. The practical reading: a region is resolvable when some read spans the repeat plus a unique anchor on each side, and no algorithm recovers what the reads do not contain.

Two graph formulations dominate, and they differ in what they represent.

## Overlap-layout-consensus and string graphs

**OLC** computes pairwise overlaps among reads, lays out a consistent arrangement, then calls consensus. Myers (1995) formalized the overlap graph: vertices are reads, edges are suffix-prefix overlaps above a length and identity threshold. The layout step finds a Hamiltonian-like path, which is the expensive part, and the graph carries massive redundancy because transitively implied overlaps appear as explicit edges.

Myers (2005) removed the redundancy with the **string graph**. Two reductions:

- **Containment removal.** A read wholly contained in another carries no layout information and is deleted (its sequence is retained for consensus).
- **Transitive reduction.** If read $a$ overlaps $b$ and $b$ overlaps $c$ with the overlap $a \to c$ implied by composition, the edge $a \to c$ is removed. The reduction is computable in time linear in the number of edges because candidate transitive edges are found by examining only the neighbors of each vertex, sorted by overlap length.

What remains are the *irreducible* edges. Non-branching paths in the reduced graph contract to **unitigs**, maximal sequences that are unambiguous given the overlaps. The string graph's representational claim is that a unitig graph retaining read placements is a lossless representation of the read set, which is what makes it the natural substrate for haplotype-aware assembly: heterozygous alleles survive as paired paths rather than being averaged away.

**SGA** (Simpson and Durbin, 2012) made string graphs practical at short-read scale by replacing all-pairs overlap with FM-index queries (Ch. 23): the set of reads whose prefix matches a given read's suffix is a suffix-array interval, so all overlaps of length at least $\tau$ are enumerable without pairwise comparison. The remaining cost is memory for the index of the read set, which for a human short-read dataset is comparable to the reads themselves.

The quadratic overlap problem returned with long reads and was solved by sketching rather than indexing: MHAP (Berlin, Koren, Chin, Drake, Landolin and Phillippy, 2015) and minimap (Li, 2016) estimate overlap by MinHash or minimizer sharing before any alignment, reducing candidate pairs by orders of magnitude. This is the step treated in Ch. 28.

## de Bruijn graphs

The de Bruijn formulation (Idury and Waterman, 1995; Pevzner, Tang and Waterman, 2001) discards read identity. Vertices are the distinct $(k-1)$-mers of the read set, and each $k$-mer contributes an edge from its prefix to its suffix. A genome traversal is then an Eulerian path, which is computable in linear time, and the graph's size depends on genome complexity rather than on coverage depth.

The trade-off against string graphs:

| | String graph | de Bruijn graph |
|---|---|---|
| Vertex | read | $(k-1)$-mer |
| Overlap detection | explicit, indexed or sketched | implicit, exact $k-1$ overlap only |
| Error tolerance | tolerates read errors in the overlap | each error creates up to $k$ spurious $k$-mers |
| Coverage dependence | graph grows with read count | graph size independent of depth |
| Path problem | Hamiltonian-like (hard) | Eulerian (linear) |
| Read-level information | retained | lost at construction |
| Natural data | long, error-tolerant reads | deep short reads |

The "errors create $k$ spurious $k$-mers" property is why de Bruijn assembly is inseparable from error removal, and why the graph's topology is first interpreted as an error taxonomy:

- **Tips**: short dead-end paths from errors near a read end.
- **Bubbles**: two parallel paths between the same pair of vertices, from a substitution error (short bubble) or a heterozygous site or inexact repeat (longer bubble).
- **Chimeric or cross links**: spurious edges joining unrelated regions, from chimeric reads or from a $k$-mer shared by chance.
- **Low-coverage edges**: $k$-mers below the error threshold, removed by count filtering before construction.

Choosing $k$ trades specificity against connectivity: large $k$ resolves more repeats (a repeat shorter than $k$ collapses no longer) but fragments coverage, since the number of $k$-mers from a read of length $L$ is $L - k + 1$ and each must be error-free. Multi-$k$ assembly (SPAdes, MEGAHIT) builds a succession of graphs and carries unitigs from small $k$ forward as input to larger $k$, which is a heuristic for having both.

Compaction into unitigs is the first operation on any de Bruijn graph. BCALM2 (Chikhi, Limasset and Medvedev, 2016) does it in a distributed, low-memory way by partitioning $k$-mers on minimizers so that each partition can be compacted independently; the direct version is short enough to show:

```rust
use std::collections::{HashMap, HashSet};

/// Compacted de Bruijn graph. Vertices are (k-1)-mers, edges are k-mers whose
/// count reaches `min_count`. Returns the unitig sequences (forward strand
/// only; a canonical implementation also merges reverse-complement pairs).
pub fn unitigs(kmer_counts: &HashMap<Vec<u8>, u32>, min_count: u32) -> Vec<Vec<u8>> {
    let mut succ: HashMap<&[u8], Vec<u8>> = HashMap::new(); // prefix -> last bases
    let mut pred: HashMap<&[u8], Vec<u8>> = HashMap::new(); // suffix -> first bases
    for (kmer, &c) in kmer_counts {
        if c < min_count || kmer.len() < 2 {
            continue;
        }
        let k = kmer.len();
        succ.entry(&kmer[..k - 1]).or_default().push(kmer[k - 1]);
        pred.entry(&kmer[1..]).or_default().push(kmer[0]);
    }

    // A vertex can sit inside a unitig only if it has exactly one edge each way.
    let internal = |v: &[u8]| {
        succ.get(v).map_or(0, Vec::len) == 1 && pred.get(v).map_or(0, Vec::len) == 1
    };

    let mut out: Vec<Vec<u8>> = Vec::new();
    let mut seen: HashSet<Vec<u8>> = HashSet::new();

    let starts: Vec<&[u8]> = succ.keys().copied().filter(|v| !internal(v)).collect();
    for s in starts {
        let vlen = s.len();
        for &first in &succ[s] {
            let mut seq = s.to_vec();
            seq.push(first);
            let mut cur = seq[seq.len() - vlen..].to_vec();
            seen.insert(cur.clone());
            while internal(&cur) {
                let next = succ[cur.as_slice()][0];
                seq.push(next);
                cur = seq[seq.len() - vlen..].to_vec();
                if !seen.insert(cur.clone()) {
                    break; // re-entered a visited vertex
                }
            }
            out.push(seq);
        }
    }

    // Isolated cycles contain no branching vertex, so the scan above misses them.
    let cyclic: Vec<&[u8]> = succ
        .keys()
        .copied()
        .filter(|v| internal(v) && !seen.contains(*v))
        .collect();
    for v in cyclic {
        if seen.contains(v) {
            continue;
        }
        let vlen = v.len();
        let mut seq = v.to_vec();
        let mut cur = v.to_vec();
        loop {
            seen.insert(cur.clone());
            let next = succ[cur.as_slice()][0];
            seq.push(next);
            cur = seq[seq.len() - vlen..].to_vec();
            if cur == v || !internal(&cur) {
                break;
            }
        }
        out.push(seq);
    }
    out
}
```

## Multiplex de Bruijn graphs

HiFi reads changed the regime: 15-25 kb at better than 99.9% accuracy after homopolymer compression. At that accuracy, a de Bruijn graph with $k$ in the thousands is feasible, and a large $k$ resolves repeats that no short-read graph can. The obstacle is that a single global $k$ is wrong everywhere: it must be large enough for the longest repeat and small enough that coverage of $k$-mers holds up in the lowest-coverage region.

**LJA** (Bankevich, Bzikadze, Kolmogorov, Antipov and Pevzner, *Nature Biotechnology*, 2022) resolves this with the *multiplex de Bruijn graph*, in which vertices carry labels of **varying** length between $K$ and $K^{+}$ (default $K^{+} = 40{,}001$) rather than a single $k$. The graph is transformed iteratively, raising the $k$-mer size by one per iteration: vertices whose incoming and outgoing edges can be unambiguously *paired* by read paths are transformed (the pairing is read off a transition graph in which each edge is split into two vertices joined by a "blue" edge and each consecutive edge pair in a read path adds a "red" transition edge); vertices whose transitions cannot be paired are **frozen**, retaining their current $k$-mer label and local topology so that increasing $k$ does not create dead ends that would break the genome traversal. Some simple vertices adjacent to frozen ones are frozen too.

The pipeline around it matters as much as the graph. Reads are homopolymer-compressed first, which drops errors from about 2000 to about 620 per megabase and leaves 38% of compressed reads error-free. `jumboDBG` then constructs the compressed de Bruijn graph for large $k$ using minimizers plus $k$-prefixes and $k$-suffixes as anchors, a sparse de Bruijn graph, disjointigs, a Bloom filter and a junction superset; `mowerDBG` performs two rounds of error correction at $k = 501$ and $K = 5001$; `multiplexDBG` builds the variable-$k$ graph; `LJApolish` expands the homopolymer-compressed contigs.

Reported on the T2T-CHM13 HiFi read set: `jumboDBG` at $k = 501$ produced 33,230,906 edges in 2.7 h at 54 GB (against 214,517 edges in 0.6 h at 33 GB from error-free reads), error correction reduced this to 297,176 edges at $k = 501$ and 79,908 at $K = 5001$, the final near-error-free graph had 6,516 edges against 4,956 for the error-free reference graph, and the multiplex transformation reduced 6,516 edges to 1,432. Assembly comparison on the same data:

| | LJA | hifiasm | HiCanu |
|---|---|---|---|
| NG50 | 97 Mb | 90 Mb | - |
| Chromosomes fully assembled | 6 (plus 3 at 95%) | 0 (one at 95%) | - |
| Misassemblies | 10 | 58 | 47 |
| Contigs | 665 | 448 | - |
| Genome fraction | 99.7% | 99.3% | - |
| Single-base errors | 34,293 | 33,732 | ~10x more |

Among NG75-length contigs, 1 of 24 was misassembled for LJA against 9 of 23 for hifiasm. The polishing step leaves about 15 single-base errors per million nucleotides.

**Minimizer-space de Bruijn graphs** (Ekim, Berger and Chikhi, *Cell Systems*, 2021) take the opposite route: instead of raising $k$ over bases, change the alphabet. An mdBG of order $k$ is a de Bruijn graph over an alphabet of *minimizers*: vertices are $k$-min-mers, ordered lists of $k$ universe minimizers, and edges join $k$-min-mers overlapping in $k-1$ minimizers. With $\ell$ the minimizer length, $k$ the graph order and $\delta$ the minimizer density, the graph is roughly $\delta$ times smaller than a base-space graph. On HG002 HiFi at about 50x with $k = 21$, $\ell = 14$, $\delta = 0.003$ on 8 threads, `rust-mdbg` assembled in 10 min 23 s at 10 GB peak, reaching NG50 16.1 Mbp in 805 contigs at 95.5% completeness, against hifiasm's 58 h 41 min, 195 GB, NG50 88.0 Mbp, 431 contigs, 94.2% completeness, and Peregrine's 14 h 8 min, 188 GB, NG50 18.2 Mbp, 8,109 contigs, 97.0%. That is about 338x faster than hifiasm with 19x less memory at roughly one fifth the contiguity. Minimizer-space assembly is the right tool when the question is coarse structure at low cost and the wrong one when the question is base-level accuracy, because minimizer-space edges carry no guarantee about the bases between consecutive minimizers.

## hifiasm and read-level graphs

**hifiasm** (Cheng, Concepcion, Feng, Zhang and Li, *Nature Methods*, 2021) is a string-graph assembler built on the premise that HiFi accuracy makes *haplotype-aware* error correction possible. A read position is "informative" when two base types each have at least three supporting reads; overlapping reads disagreeing at informative positions are treated as coming from the other haplotype and excluded from correction, so correction does not average the haplotypes together. Three correction rounds run by default. Overlaps are then recomputed and a string graph built from consistent overlaps only, in which heterozygous alleles appear as bubbles that are deliberately *not* popped: this is the **phased assembly graph**, with homozygous reads on single paths between bubbles and heterozygous reads inside them.

Producing a primary assembly from it is a three-stage reduction: bubble popping, removal of tips that duplicate sequence from the other haplotype (using the recorded inconsistent overlaps), and a best-overlap-graph pass for the remaining hard substructures. A separate purge stage builds a graph whose nodes are contigs and whose edges are inconsistent overlaps, removing falsely duplicated haplotype sequence. Trio phasing is applied *in the graph* by labelling reads with parental $k$-mers and dropping wrong-haplotype reads, rather than partitioning reads up front, which keeps low-confidence reads usable.

Reported primary-assembly NG50 (Mb): CHM13 at 32x HiFi, 88.9 for hifiasm against 69.7 HiCanu, 37.8 Peregrine, 27.1 Falcon-Unzip; HG002 at 36x, 98.2 against 48.3, 33.4, 30.4; *Zea mays* at 22x, 37.5 against 24.1, 10.2, 9.3. Trio haplotype-resolved NG50: HG002 43.0 for hifiasm against 12.1 HiCanu and 25.8 Peregrine. Human assemblies took 7-9 wall-clock hours on 48 threads under 150 GB, against about 7-8x longer for HiCanu.

**Verkko** (Rautiainen et al., *Nature Biotechnology*, 2023) combines the two graph types by stage: a HiFi-based de Bruijn graph provides the accurate local structure, and ONT ultralong reads are aligned to that graph to resolve the remaining tangles. On the full-coverage HG002 dataset (105x HiFi, 85x ONT-UL) with trio phasing it resolved 27 chromosomes into single scaffolds, with 20 of 46 diploid chromosomes gapless at 99.9997% accuracy and a full-coverage trio assembly QV of 55.77; downsampled to 35x HiFi plus 60x ONT-UL with Hi-C phasing alone, 9 chromosomes were resolved into single scaffolds. The phasing machinery is treated in Ch. 30.

## Repeat resolution

Three mechanisms, in increasing order of information required:

**Coverage statistics.** Myers' A-statistic tests whether a unitig's read count is consistent with single-copy coverage against a two-copy alternative. A unitig that is statistically unique can be used as an anchor; one that is not must be treated as a repeat. This is the only mechanism available without read-level linking, and it fails on non-uniform coverage (GC bias, chromatin accessibility in ATAC-derived data, copy-number variation in cancer).

**Read threading.** A read that enters a repeat from one side and exits on the other determines which in-edge pairs with which out-edge. This is the pairing test at the heart of LJA's multiplex transformation and of Verkko's ONT resolution step, and it is the dominant mechanism for long reads. Its limit is exact: a repeat longer than the read plus its unique flanks is unresolvable, and the graph correctly represents the ambiguity as a tangle.

**Paired-end and linkage.** Mate pairs, Hi-C contacts and optical maps supply distance constraints that resolve repeats longer than any read. Pevzner's Eulerian superpath framework (Pevzner, Tang and Tesler, 2004) formalizes the short-read version: each read path through the graph is a constraint, and the graph is transformed so that every read path becomes a single edge. Hi-C scaffolding is Ch. 31.

## Bubbles and superbubbles

A **bubble** in its loose sense is any pair of parallel paths between two vertices. The useful formalization is the **superbubble** (Onodera, Sadakane and Shibuya, 2013). An ordered pair of distinct vertices $\langle s, t \rangle$ in a directed graph is a superbubble when:

1. $t$ is reachable from $s$ (S1);
2. the set of vertices reachable from $s$ without passing through $t$ equals the set of vertices that can reach $t$ without passing through $s$ (S2), and this common set $U_{st}$ is the superbubble's vertex set;
3. the subgraph induced by $U_{st}$ is acyclic (S3);
4. $\langle s, t \rangle$ is minimal: no interior vertex $s'$ gives a pair $\langle s', t \rangle$ satisfying 1-3.

$s$ is the entrance, $t$ the exit. Conditions S1-S3 without minimality define a **superbubbloid** (Gärtner, Müller and Stadler, *Algorithms for Molecular Biology*, 2018). The structure is what assemblers actually pop, because it is exactly the region whose internal ambiguity can be collapsed without affecting anything outside it: all paths entering $U_{st}$ do so through $s$ and all paths leaving do so through $t$, so replacing the interior with a single chosen path preserves every path through the rest of the graph.

**Complexity history.** Onodera et al. (2013) gave $O(nm)$. Sung, Sadakane, Shibuya, Belorkar and Pyrogova (2015) gave $O(m \log m)$ by partitioning into strongly connected components and converting the cyclic parts into DAGs in linear time, leaving superbubble detection within DAGs as the $O(m \log m)$ bottleneck. **Brankovic, Iliopoulos, Kundu, Mohamed, Pissis and Vayani** (*Theoretical Computer Science*, 2016; preprint arXiv:1505.04019, "Linear-Time Superbubble Identification Algorithm for Genome Assembly") removed that bottleneck with an $O(n+m)$ DAG algorithm, which combined with Sung et al.'s linear-time partitioning gives linear time for general graphs. Gärtner, Müller and Stadler (2018) then showed that Sung et al.'s auxiliary construction can yield false positives, that the notion they tacitly used is the *weak* superbubbloid (acyclicity relaxed to allow an edge $t \to s$; a weak superbubbloid is a superbubbloid exactly when $(t,s)$ is absent), and that every weak superbubbloid lies entirely within one strongly connected component or within the acyclic singleton set. Their replacement auxiliary graph $\hat{G}(C)$ is acyclic by construction and needs no post-filter, and their stack-based scan over a reverse DFS postorder reaches the same $O(|V| + |E|)$ bound with simpler data structures than range queries; their Python implementation was at least twice as fast as the alternatives benchmarked.

**The validation test.** Brankovic et al.'s linear bound rests on reducing each candidate check to two range queries. Fix a DFS-derived topological order $\mathrm{ord}$, after adding a super-source and super-sink so that every vertex has a parent and a child. Define, indexed by position,

$$
\mathrm{OutParent}[p] = \min_{u \to v_p} \mathrm{ord}(u), \qquad
\mathrm{OutChild}[p] = \max_{v_p \to u} \mathrm{ord}(u).
$$

Then $\langle s, t \rangle$ with $\mathrm{ord}(s) < \mathrm{ord}(t)$ is a superbubbloid iff

$$
\max_{p \in [\mathrm{ord}(s),\, \mathrm{ord}(t) - 1]} \mathrm{OutChild}[p] = \mathrm{ord}(t)
\quad\text{and}\quad
\min_{p \in [\mathrm{ord}(s) + 1,\, \mathrm{ord}(t)]} \mathrm{OutParent}[p] = \mathrm{ord}(s).
$$

The first condition says no vertex in the entrance-plus-interior has a child beyond $t$; the second says no vertex in the interior-plus-exit has a parent before $s$. Both are range queries answerable in $O(1)$ after linear preprocessing. Where the second query returns some position $p < \mathrm{ord}(s)$, that position bounds any valid entrance for this exit, which is what lets the candidate scan skip entrance candidates in bulk rather than testing each.

```rust
/// Sparse-table range minimum or maximum. O(n log n) build, O(1) query.
/// (An O(n)-preprocessing RMQ exists; the sparse table is what is used in
/// practice because its constant factor is smaller at assembly-graph sizes.)
pub struct Rmq {
    table: Vec<Vec<i64>>,
    is_min: bool,
}

impl Rmq {
    pub fn new(a: &[i64], is_min: bool) -> Self {
        let n = a.len();
        let mut table = vec![a.to_vec()];
        let mut j = 1usize;
        while (1usize << j) <= n {
            let span = 1usize << (j - 1);
            let len = n + 1 - (1usize << j);
            let prev = &table[j - 1];
            let mut cur = Vec::with_capacity(len);
            for i in 0..len {
                let (x, y) = (prev[i], prev[i + span]);
                cur.push(if is_min { x.min(y) } else { x.max(y) });
            }
            table.push(cur);
            j += 1;
        }
        Rmq { table, is_min }
    }

    /// Inclusive query over [l, r]; None for an empty range.
    pub fn query(&self, l: usize, r: usize) -> Option<i64> {
        if l > r || r >= self.table[0].len() {
            return None;
        }
        let len = r - l + 1;
        let j = (usize::BITS - 1 - len.leading_zeros()) as usize;
        let (x, y) = (self.table[j][l], self.table[j][r + 1 - (1usize << j)]);
        Some(if self.is_min { x.min(y) } else { x.max(y) })
    }
}

pub struct Dag {
    pub n: usize,
    pub out: Vec<Vec<usize>>,
    pub inn: Vec<Vec<usize>>,
}

/// Topological order as the reverse of a DFS postorder. Returns position -> vertex.
pub fn topo_order(g: &Dag) -> Vec<usize> {
    let mut colour = vec![0u8; g.n]; // 0 unvisited, 1 on stack, 2 done
    let mut post = Vec::with_capacity(g.n);
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for root in 0..g.n {
        if colour[root] != 0 {
            continue;
        }
        colour[root] = 1;
        stack.push((root, 0));
        while let Some((v, i)) = stack.pop() {
            if i < g.out[v].len() {
                stack.push((v, i + 1));
                let u = g.out[v][i];
                if colour[u] == 0 {
                    colour[u] = 1;
                    stack.push((u, 0));
                }
            } else {
                colour[v] = 2;
                post.push(v);
            }
        }
    }
    post.reverse();
    post
}

pub struct Superbubbles {
    pos: Vec<usize>,            // vertex -> position
    ord: Vec<usize>,            // position -> vertex
    out_parent: Rmq,
    out_child: Rmq,
    is_entrance: Vec<bool>,     // by position
    is_exit: Vec<bool>,         // by position
    prev_entrance: Vec<Option<usize>>, // by position: nearest entrance at or before
}

impl Superbubbles {
    /// `g` must be a DAG carrying a super-source and a super-sink, so that every
    /// other vertex has at least one parent and one child.
    pub fn new(g: &Dag) -> Self {
        let ord = topo_order(g);
        let mut pos = vec![0usize; g.n];
        for (p, &v) in ord.iter().enumerate() {
            pos[v] = p;
        }

        let mut op = vec![i64::MAX; g.n];
        let mut oc = vec![i64::MIN; g.n];
        for p in 0..g.n {
            let v = ord[p];
            for &u in &g.inn[v] {
                op[p] = op[p].min(pos[u] as i64);
            }
            for &u in &g.out[v] {
                oc[p] = oc[p].max(pos[u] as i64);
            }
        }

        // A vertex is an entrance candidate when some child has in-degree 1,
        // and an exit candidate when some parent has out-degree 1.
        let mut is_entrance = vec![false; g.n];
        let mut is_exit = vec![false; g.n];
        for p in 0..g.n {
            let v = ord[p];
            is_entrance[p] = g.out[v].iter().any(|&u| g.inn[u].len() == 1);
            is_exit[p] = g.inn[v].iter().any(|&u| g.out[u].len() == 1);
        }

        let mut prev_entrance = vec![None; g.n];
        let mut last: Option<usize> = None;
        for p in 0..g.n {
            if is_entrance[p] {
                last = Some(p);
            }
            prev_entrance[p] = last;
        }

        Superbubbles {
            pos,
            ord,
            out_parent: Rmq::new(&op, true),
            out_child: Rmq::new(&oc, false),
            is_entrance,
            is_exit,
            prev_entrance,
        }
    }

    /// Ok(()) when <s, t> is a superbubbloid. Err(None) rejects `t` for every
    /// entrance. Err(Some(p)) bounds the entrance: no position above `p` works.
    fn validate(&self, s: usize, t: usize) -> Result<(), Option<usize>> {
        if s >= t {
            return Err(None);
        }
        if self.out_child.query(s, t - 1) != Some(t as i64) {
            return Err(None);
        }
        match self.out_parent.query(s + 1, t) {
            Some(m) if m == s as i64 => Ok(()),
            Some(m) if m < s as i64 => {
                let p = m as usize;
                Err(if self.is_entrance[p] { Some(p) } else { self.prev_entrance[p] })
            }
            // The minimum lies strictly inside, so `s` reaches no interior
            // vertex; a smaller entrance may still work.
            _ => Err(self.prev_entrance[s.saturating_sub(1)]),
        }
    }

    /// All superbubbles as (entrance, exit) vertex pairs.
    pub fn find(&self) -> Vec<(usize, usize)> {
        let n = self.ord.len();
        let mut found = Vec::new();
        for t in 0..n {
            if !self.is_exit[t] || t == 0 {
                continue;
            }
            let mut s = match self.prev_entrance[t - 1] {
                Some(p) => p,
                None => continue,
            };
            loop {
                match self.validate(s, t) {
                    // Minimality: the first entrance found walking backwards is
                    // the closest one, hence the minimal superbubble for this exit.
                    Ok(()) => {
                        found.push((self.ord[s], self.ord[t]));
                        break;
                    }
                    Err(None) => break,
                    Err(Some(p)) if p < s => s = p,
                    Err(_) => break,
                }
            }
        }
        found
    }
}
```

The scan above tests every exit candidate and walks entrance candidates backwards, jumping by the bound `validate` returns. It is correct and uses $O(1)$ validation, but its worst case over all exits is superlinear; Brankovic et al. obtain $O(n+m)$ by deleting candidates from a linked list as they are consumed, caching failed entrance sequences in an `alternativeEntrance` array so later exits skip them, and recursing into nested superbubbles only within an already-reported one. Gärtner et al.'s stack-based scan obtains the same bound without range queries by pushing and popping each vertex at most once.

Popping a superbubble means choosing one interior path and deleting the rest, which is correct for sequencing error and incorrect for heterozygosity: the deleted path is the other allele. This is precisely the choice hifiasm defers by keeping bubbles in the phased assembly graph, and the reason a "primary assembly" is a lossy projection of a diploid genome (Ch. 30).

```bash
# HiFi, phased, with Hi-C
hifiasm -o sample -t 48 --h1 hic_R1.fq.gz --h2 hic_R2.fq.gz hifi.fq.gz
# HiFi plus ONT ultralong in the same graph
hifiasm -o sample -t 48 --ul ont_ul.fq.gz hifi.fq.gz
# Multiplex de Bruijn assembly
lja -o lja_out -t 48 --reads hifi.fq.gz
# Minimizer-space assembly
rust-mdbg --reads hifi.fq.gz -k 21 -l 14 --density 0.003 --threads 8 --prefix mdbg
# HiFi graph resolved with ONT, trio-phased
verkko -d asm --hifi hifi.fq.gz --nano ont_ul.fq.gz \
       --hap-kmers mat.meryl pat.meryl trio
# Inspect graph topology rather than contigs
gfatools stat sample.bp.p_ctg.gfa
```

## Where assembly fails

**Unresolvable repeats are represented, not solved.** A tangle in the graph is the honest output; collapsing it into a contig is the error. Assemblers that report high contiguity by aggressive tip and bubble removal trade misassemblies for N50, which is why contiguity and correctness must be reported together (Ch. 32) and why the LJA-hifiasm comparison above turns on misassembly count rather than NG50.

**Coverage non-uniformity breaks the statistics.** A-statistics, coverage-based bubble popping and error-threshold selection all assume Poisson-like depth. Satellite arrays, rDNA, GC extremes and, in cancer, focal amplification violate this, and the symptom is systematic: collapsed arrays, spurious tandem duplications, and repeat units merged into a chimeric consensus.

**Haplotype collapse propagates silently.** A primary assembly presents one allele per locus with no record of which, so heterozygous variants become reference-like at an arbitrary subset of sites. Downstream read mapping against such an assembly inherits a reference bias that no filter detects.

**Homopolymer compression is lossy in both directions.** It is what makes large-$k$ HiFi graphs work, and it means homopolymer length must be recovered by a separate polishing step whose accuracy is basecaller-model-dependent (Ch. 33, Ch. 44).

**Graph output is not a solved interchange problem.** GFA (Ch. 27) represents segments and links, but the read-path and phasing annotations that make a graph interpretable are tool-specific tags, so a graph produced by one assembler is often not consumable by another's downstream tooling.
