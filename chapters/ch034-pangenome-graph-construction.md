# Chapter 34 - Pangenome Graph Construction

- [Sequence graphs and variation graphs](#sequence-graphs-and-variation-graphs)
- [GFA semantics](#gfa-semantics)
  - [Segment versus stable coordinates](#segment-versus-stable-coordinates)
- [minigraph: incremental, reference-anchored, structural-variant-only](#minigraph-incremental-reference-anchored-structural-variant-only)
- [Minigraph-Cactus: base-level refinement of an SV skeleton](#minigraph-cactus-base-level-refinement-of-an-sv-skeleton)
- [PGGB: reference-free induction from all-pairs alignment](#pggb-reference-free-induction-from-all-pairs-alignment)
- [Comparison](#comparison)
- [Graph complexity control](#graph-complexity-control)
- [The GBWT and GBZ index family](#the-gbwt-and-gbz-index-family)
  - [Construction](#construction)
  - [GBWTGraph and GBZ](#gbwtgraph-and-gbz)
- [Parsing GFA](#parsing-gfa)

A linear reference genome is a single mosaic haplotype. Every sample analysed against it is described as a list of differences from that one path through sequence space, which works for substitutions and short indels and fails for everything that has no corresponding interval on the reference: long insertions, multi-allelic tandem arrays, structurally divergent haplotypes at HLA, KIR and the amylase locus. The pangenome graph replaces the single path with a graph whose vertices carry sequence and whose embedded paths are the genomes themselves. This chapter defines the data model, the three production construction pipelines, and the index family that makes such graphs queryable at genome scale.

## Sequence graphs and variation graphs

A **sequence graph** is a bidirected graph $G = (V, E)$ in which each vertex $v \in V$ carries a DNA string $\mathrm{seq}(v)$ and each edge joins two *sides*. Every vertex has two sides, a left (5') and a right (3') side, and an edge is an unordered pair of sides. Because an edge records which side it attaches to at each endpoint, there are four edge types (forward-forward, forward-reverse, reverse-forward, reverse-reverse), and traversing a vertex in reverse spells the reverse complement of its label. Write $\hat V = V \times \{+,-\}$ for the set of **oriented vertices**; a *walk* is a sequence $w = (\hat v_1, \dots, \hat v_k)$ over $\hat V$ in which consecutive oriented vertices are joined by an edge with compatible sides, and $\mathrm{spell}(w)$ is the concatenation of the (possibly reverse-complemented) vertex labels.

Bidirectedness is not decoration. DNA is double stranded, inversions and inverted duplications are common, and a graph that forces one strand per vertex either duplicates every inverted segment or cannot represent it at all. The cost is that path-finding, bubble decomposition and distance computation all have to respect side-compatibility rather than simple vertex adjacency, which is why nearly every algorithm in this Part is stated over oriented vertices rather than vertices.

A sequence graph alone defines a *language*: the set $L(G) = \{\mathrm{spell}(w) : w \text{ a walk in } G\}$. This set is strictly larger, usually enormously larger, than the set of input genomes, because the graph permits recombinations of alleles at distinct loci that no observed haplotype carries. For $n$ independent biallelic sites the graph spells $2^n$ strings while the input contained at most the number of haplotypes.

A **variation graph** is a sequence graph together with a set $P$ of embedded paths, each path being a walk that spells one input sequence (a chromosome, haplotype or contig). The paths are the ground truth; the graph topology is a compressed index over them. Three consequences follow, and they organise most of what is hard about graph references:

1. **Haplotype information is in $P$, not in $E$.** Linkage, allele frequency, and "does this combination of alleles exist in any human" are path queries. An algorithm that consults only the topology is working with a superset of reality and will align reads to recombinant paths that do not exist (Ch. 36).
2. **Node identity is an artefact of construction.** Splitting a vertex into two connected vertices changes $V$ and every segment-based coordinate while leaving $L(G)$ and $P$ unchanged.
3. **Orthology is a modelling choice.** When two input sequences traverse the same vertex, the construction pipeline has asserted that those bases are homologous. Collapsing too aggressively merges paralogs; collapsing too little leaves the same biological allele represented by several parallel vertex chains.

## GFA semantics

The Graphical Fragment Assembly format is the interchange representation (Ch. 27 covers formats generally; this section covers the pangenome-specific semantics). The core grammar is line-oriented and tab-delimited:

| Line | Meaning |
|---|---|
| `S <segId> <seq> [tags]` | segment: a vertex with its label |
| `L <segId> <or> <segId> <or> <cigar> [tags]` | link: a bidirected edge, orientations given per endpoint |
| `P <pathName> <segId><or>,... <overlaps>` | path: a walk, comma-separated, GFA 1.0 |
| `W <sample> <hapIdx> <seqId> <start> <end> <walk>` | walk: a path in `>`/`<` notation with sample and haplotype fields, GFA 1.1 |
| `J`, `C` | jump and containment, rarely used in pangenomes |

GFA names vertices "segments" and edges "links", and this chapter follows that usage when discussing files. The `P` line predates population-scale graphs and carries one opaque name string, so HPRC-era tooling encodes sample, haplotype and contig into the name with a `PanSN` convention (`sample#haplotype#contig`). `W` lines make those fields first-class and also carry the subrange of the original sequence, which matters because production graphs clip input sequence (below) and a path may therefore cover only part of a contig.

Overlaps on `L` lines are a legacy of assembly graphs. Pangenome graphs are blunt-ended: every link carries `0M` or `*`. Non-zero overlaps make the spelled sequence of a walk ambiguous and no pangenome tool supports them.

### Segment versus stable coordinates

GFA defines an implicit **segment coordinate system** in which a base is addressed by `(segId, offset)`. It is unusable as a reference coordinate for the reason given above: it is destroyed by any graph transformation, including the node chopping that every downstream indexer performs. Minigraph's **rGFA** (Li, Feng and Chu, 2020) fixes this by requiring each segment to carry three tags recording the linear sequence it came from:

```
S s5 TTTC  SN:Z:foo  SO:i:8  SR:i:1
```

`SN` is the stable sequence name, `SO` the offset on it, `SR` the rank (0 for the reference backbone, $>0$ for sequence introduced by later samples). A walk can then be reported in **stable coordinates**, `>chr1:0-8>foo:8-16`, which is an extension of the GRCh38 or CHM13 coordinate space rather than a replacement for it, and which survives segment splitting. The companion Graphical mApping Format (GAF) carries alignments in either coordinate system; column 6 holds the path, matching the grammar `([><][^\s><]+(:\d+-\d+)?)+`.

rGFA buys coordinate stability by forbidding **collapsed graphs**: each segment has exactly one origin, so two distinct regions of one input sequence can never be merged into one vertex. The vg path model permits collapse and is strictly more general, at the cost that mapping a walk back to a linear coordinate requires inspecting neighbouring segments to decide which occurrence is meant. The two models are not interconvertible in general, and the choice propagates into every downstream tool: a collapsed graph can represent a tandem array as a cycle and an rGFA graph cannot.

## minigraph: incremental, reference-anchored, structural-variant-only

Minigraph builds a graph by iterated sequence-to-graph alignment. Starting from a reference backbone $G_0$ (GRCh38 or CHM13 chromosomes), for each assembly $A_i$ in turn it maps $A_i$ to $G_{i-1}$ and augments the graph with the parts of $A_i$ that align poorly, yielding $G_i$. The mapper is a minimap2 derivative: minimizer seeds on segments, linear chaining within segments, then a graph-chaining step that connects linear chains along graph edges, with no base-level alignment except inside candidate variant regions.

The construction filter is the interesting part. For each query, minigraph identifies primary chains longer than 100 kb and declares a query region *orthogonal* to the graph if it lies inside such a chain and does not intersect another primary chain longer than 20 kb. This discards paralogous regions within a sample, which is exactly what rGFA's one-origin-per-segment rule requires. Inside orthogonal regions, adjacent anchor pairs are scored by

$$h_i = \begin{cases} -10 & d^x_i = d^y_i \le w_{i+1} \\ \eta \cdot \max\{d^x_i, d^y_i\} & \text{otherwise}\end{cases}$$

with $d^x$ and $d^y$ the graph and query distances between consecutive anchors and $\eta$ the mean anchor density. Maximal scoring intervals of $(h_i)$ are found with the Ruzzo-Tompa algorithm; these are the divergent regions, which are then base-aligned and retained only if they contain an indel of at least 100 bp or a 100 bp window below 80% identity. Later releases lowered the default threshold to 50 bp.

Reported scale: a graph over GRCh38 plus 20 human haplotypes took 2.7 wall-clock hours on 24 threads with 98.1 GB peak memory and contained 148,618 segments, 214,995 links, and 37,332 variations, where a variation is a minimal single-source single-sink subgraph with both boundary segments on GRCh38. Variations are enriched for Alu and VNTR content, and over half of VNTR variations are multi-allelic. A great-ape graph over four non-human species contained 206,452 variations, roughly half contributed by orangutan.

**Where it fails.** Minigraph by design represents no variant below the length threshold, so it is not a substrate for small-variant genotyping. It performs no base alignment during mapping, so similar paths through the graph are frequently confused; the paper's own benchmark on simulated PacBio reads shows 1.7% of minigraph mappings wrong versus 4.6% for GraphAligner, but with the failure modes inverted (minigraph picks the right locus and the wrong path, GraphAligner the wrong locus). It records no sample labels on segments, so allele frequency is not recoverable from the graph alone. In multi-allelic VNTRs, where insertion breakpoints differ by a few bases between haplotypes for reasons that are partly assembly error, absence of base alignment leaves minigraph unable to find the alignment that would merge the alleles.

A useful by-product: regions around graph variations, extended 50 bp and intersected with low-identity self-alignments, form **blacklist regions** totalling 29.2 Mb of GRCh38 (under 1% of the genome) that contain 21% of the false-positive SNP calls from a short-read GATK pipeline on the synthetic CHM1/CHM13 diploid, while containing only 0.7% of true SNPs. A graph can improve linear analysis without ever being mapped to.

## Minigraph-Cactus: base-level refinement of an SV skeleton

Minigraph-Cactus (Hickey et al., *Nature Biotechnology* 42(4):663-673, 2024) takes the minigraph graph as a skeleton and adds base-level alignment, producing a graph that supports both SV and small-variant analysis. The pipeline:

1. Build the SV graph with minigraph (variants $\ge 50$ bp by default).
2. Map each assembly, including the reference, back to the SV graph with minigraph; concatenate and filter the GAF.
3. Assign contigs to reference chromosomes by alignment coverage, then run the remaining steps per chromosome. This bounds peak memory per job.
4. Base-align with Cactus: exactly matching bases implied by the contig-to-graph mappings are *pinched* into shared vertices, and the interstitial unaligned sequence between anchors is aligned with abPOA, whose cost grows linearly rather than quadratically in the number of genomes. Convert the resulting HAL to vg format with `hal2vg`.
5. Normalise and index: make node IDs globally unique, collapse redundant vertices with `gfaffix`, force reference paths to forward orientation, emit GFA, VCF and Giraffe indexes.

Two filters control complexity. **Clipping** removes unaligned stretches of 10 kb or more, which the authors describe as arbitrary but empirically effective; its main effect is to excise centromeric and other satellite sequence that aligns to nothing. **Allele-frequency filtering** removes vertices carried by fewer than a set number of haplotypes. For the HPRC graphs the threshold was 10%, so vertices supported by fewer than 9 of 90 haplotypes were dropped; for *Drosophila melanogaster* the threshold was 2 haplotypes out of 16. The filtered graph, not the full one, is what Giraffe maps against and what variant calling uses.

Scale: HPRC Minigraph-Cactus graphs have roughly 200 times more vertices and edges than the minigraph SV graphs they derive from, and each took approximately three days to build and index. On *D. melanogaster* the pipeline took about 5 hours against 19 hours for Progressive Cactus, and produced a graph with roughly 45% fewer vertices and edges.

**Where it fails.** The graph inherits minigraph's reference backbone and therefore its reference bias: regions absent from the backbone enter only as insertions hung off it, and structurally divergent loci that minigraph failed to traverse are not rescued by the base-alignment stage. Clipping discards real sequence. Allele-frequency filtering discards real rare alleles, which is the correct trade for short-read mapping speed and the wrong trade for studying rare structural variation; the two graphs are different objects and conflating them in a methods section is a common reproducibility failure. The one-origin restriction propagated from minigraph means long segmental duplications are under-represented: the pangene analysis (Li et al., 2024) found that both minigraph and Minigraph-Cactus can miss genes inside long segmental duplications because they cannot align through those regions.

## PGGB: reference-free induction from all-pairs alignment

The PanGenome Graph Builder (Garrison et al., *Nature Methods* 21:2008-2012, 2024) removes the reference backbone entirely. Three stages:

1. **`wfmash`** aligns every input sequence to every other. Homology mappings come from an extension of MashMap, and base-level alignment inside each mapping comes from the bidirectional wavefront algorithm (BiWFA), giving linear-space base alignment of long segments. The chief parameters are the mapping identity floor and the segment length; for large inputs an Erdős-Rényi-derived threshold randomly sparsifies the mapping set, with negligible reported accuracy effect.
2. **`seqwish`** induces the variation graph from sequences plus alignments. It is a disk-backed transitive closure over the alignment-implied base-to-base equivalence relation, so it scales to terabase inputs, and it recovers transitive homologies that were absent from the input alignments (if $a \sim b$ and $b \sim c$ are aligned, $a \sim c$ is induced). Each input sequence is recoverable exactly by tracing its path.
3. **`smoothxg`** normalises the local topology, which seqwish graphs leave tangled. It learns a 1D embedding of the graph by path-guided stochastic gradient descent, cuts the embedding into overlapping blocks bounded by total path length, maximum edge jump and maximum block length (roughly 1 kb of path), realigns each block with partial-order alignment, and laces the blocks back together, by default for three iterations. `gfaffix` then collapses redundant vertices and vertices are chopped to 100 bp.

PG-SGD, the embedding used both here and in ODGI (Ch. 36), minimises a stress objective over pairs of vertices *on a common path*, using the path-wise distance as the target. For a pair $(i,j)$ on path $p$ with path distance $d^p_{ij}$ and embedded positions $x_i, x_j$, the term is $w_{ij}(|x_i - x_j| - d^p_{ij})^2$ with $w_{ij} = 1/(d^p_{ij})^2$, and the update samples pairs by walking paths rather than enumerating all vertex pairs. This is why generic force-directed layout fails on these graphs: only same-path distances are biologically meaningful, and generic algorithms compute distances between all vertices.

PGGB reported SNP F-scores above 90% against MUMmer4 pairwise calls across its test datasets.

**Where it fails.** Because it has no reference and performs all-pairs alignment, PGGB collapses paralogous copies into shared vertices whenever they are similar enough to align, which makes per-paralog analysis of gene families difficult and is the explicit motivation for gene-level graphs (Ch. 37). Its compute cost is the highest of the three by a wide margin. In the crop benchmark below, PGGB graphs were large enough that mapping indexes could not be built at all. Output graph structure is sensitive to `-p` (mapping identity) and segment length in ways that are not well characterised; two PGGB runs with different parameters on the same inputs are different references.

## Comparison

| Property | minigraph | Minigraph-Cactus | PGGB |
|---|---|---|---|
| Backbone | linear reference, required | linear reference, required | none |
| Smallest variant represented | $\ge 50$ bp (100 bp originally) | base level | base level |
| Base-level alignment | only inside candidate variants | abPOA in interstices | BiWFA in `wfmash`, POA in `smoothxg` |
| Collapsed graph permitted | no (rGFA one-origin rule) | no | yes |
| Coordinate model | stable (`SN`/`SO`/`SR`) | reference paths | reference paths, by convention |
| HPRC-scale cost | 2.7 h, 24 threads, 98 GB (20 haplotypes) | ~3 days per graph incl. indexing | highest of the three |
| Reference bias | by construction | inherited from minigraph | avoided |
| Paralog handling | excluded by orthogonality filter | under-represented in long SDs | collapsed |

Sources: Li, Feng and Chu (2020); Hickey et al. (2024); Garrison et al. (2024).

An independent crop-plant evaluation (Kopalli et al., *GigaScience*, 2025) ran all three on six *Sorghum* assemblies plus soybean, rapeseed and barley. Minigraph produced the smallest graphs, covered the least input sequence (about 83%) and had the most missing genes, but mapped reads well precisely because its graphs are simple. PGGB produced the largest graphs, had the lowest F1 against simulated truth (0.83) and the highest resource demand. Minigraph-Cactus scored F1 0.89, retained over 94% coverage of each input assembly, and gave the best perfect-alignment rate for real reads (82.77% against 68.77% for minimap2 on a linear reference). Pairwise assembly-to-assembly callers (SVIM-asm 0.93, SyRI 0.91) beat all three graph builders on the simulated benchmark, which the authors attribute partly to the simulation being too simple, since the graph tools recovered many real variants that the pairwise callers missed.

## Graph complexity control

"Complexity" here means vertex and edge count, local branching degree, and the presence of cycles, all of which determine whether downstream indexing and mapping are feasible. HPRC chromosome graphs have a mean vertex degree of 1.4 and density around $3.5 \times 10^{-7}$: these are overwhelmingly linear objects with locally dense tangles. The levers:

- **Node chopping** bounds label length (typically 32 bp for vg indexes, 100 bp in PGGB output). It increases vertex count linearly and is required because minimizer and distance indexes assume bounded vertex labels. It destroys segment coordinates, hence the `SN`/`SO`/`SR` or node-to-segment translation machinery.
- **Allele-frequency filtering** removes rare alleles. Linear in effect on mapping speed, destructive to rare-variant analysis.
- **Clipping** removes long unaligned stretches, mostly satellite.
- **Chromosome partitioning** bounds per-job memory and forbids inter-chromosomal edges, which also silently removes the ability to represent translocations and acrocentric recombination.
- **Sparsification** of the alignment set (PGGB) reduces the induced graph's edge count.
- **Unchopping and `gfaffix`** merge vertex chains with in-degree and out-degree 1, reversing chopping where it was gratuitous.

The underlying trade-off is between **over-collapse** (distinct loci merged, producing spurious cycles and inflated apparent variation, and breaking orthology) and **under-alignment** (one biological allele represented by several parallel chains, so a read matching it splits its mapping probability and gets a low mapping quality). Neither is detectable from graph statistics alone; both require path-level checks, such as whether each input assembly's path is recoverable and whether BUSCO genes appear at the expected copy number.

## The GBWT and GBZ index family

A variation graph with embedded paths is two different objects: a graph with labelled vertices, and a collection of strings over the oriented-vertex alphabet. The second is far larger. HPRC graphs carry hundreds of thousands of paths over tens of millions of vertices; the 1000 Genomes Project graph carries over 5,000 diploid samples. Storing paths as explicit vertex lists is hopeless, and the GBWT (Sirén et al.) solves it by building a run-length-encoded Burrows-Wheeler transform over the paths.

### Construction

Let $\hat V = \{2v, 2v+1\}$ index the two orientations of each vertex $v$, and let $\mathcal{P} = \{p_1,\dots,p_m\}$ be the paths, each a string over $\hat V$ terminated by an endmarker. Conceptually the GBWT is the multi-string BWT of $\mathcal{P}$: sort all suffixes of all paths, and record for each the preceding symbol. The two things that make it small and fast are both consequences of the graph structure:

**Local alphabets.** Group the BWT by the first symbol of the suffix. All suffixes beginning at oriented vertex $\hat v$ form one **record**. Within that record, the only symbols that can appear are the predecessors of $\hat v$ in the graph, of which there are typically one or two and rarely more than four. So each record is a string over a tiny alphabet, stored as a list of $\hat v$'s neighbours plus the sequence itself, rather than over a global alphabet of $|\hat V| \sim 10^7$ symbols.

**Run-length encoding.** Because the paths are haplotypes of one species, locally similar and locally in the same order, the suffixes entering a vertex are sorted into long blocks that all came from the same predecessor. The record's symbol sequence is therefore a short list of long runs. This is the reason the index scales sublinearly in haplotype count: the 1000GP GBWT is only a few times larger than the HPRC Cactus and PGGB indexes despite carrying more than 50 times as many haplotypes.

Search is LF-mapping restricted to records. A search state is a half-open range $[sp, ep)$ of path visits at oriented vertex $\hat v$, representing all paths whose traversal so far matches the queried walk. Extending the walk by edge $\hat v \to \hat w$ gives

$$[\,C_{\hat v}(\hat w) + \mathrm{rank}_{\hat w}(\hat v, sp),\; C_{\hat v}(\hat w) + \mathrm{rank}_{\hat w}(\hat v, ep)\,)$$

where $\mathrm{rank}_{\hat w}(\hat v, i)$ counts occurrences of successor $\hat w$ among the first $i$ visits in $\hat v$'s record, and $C_{\hat v}(\hat w)$ is the offset at which $\hat v$'s contribution begins inside $\hat w$'s record. Both are computed from the run-length encoding of a single record, so an extension costs time proportional to the number of runs scanned, not to the index size. The empty range answers "no haplotype carries this combination of alleles", which is precisely the query that distinguishes a variation graph from its topology.

The index is built **bidirectional**: each path is stored in both orientations, so the search can be extended in either direction, at roughly twice the space.

### GBWTGraph and GBZ

The GBWT stores paths but not sequence. **GBWTGraph** adds vertex labels (forward orientation only, as a string array with alphabet compaction over $\{A,C,G,N,T\}$) plus an optional node-to-segment translation, used when original GFA segments are longer than 1024 bp or carry non-integer names, so that a chopped graph can still report original segment names. The translation is a string array of segment names plus a sparse bitvector mapping vertex-ID ranges to segments.

**GBZ** is the serialisation container: a bidirectional GBWT, a GBWTGraph, a header and tags, laid out as an array of little-endian 64-bit elements with optional substructures length-prefixed so that a reader can skip what it does not understand. Paths belonging to the designated reference sample become `P` lines on GFA output and everything else becomes `W` lines. Reported figures: Cactus GBZ files were 3.6 times smaller and PGGB files 2.5 times smaller than gzipped GFA, with the ratio improving as haplotype count rises; compressing the 1000GP graph took about 13 hours, dominated by a 605-minute final construction pass; loading a GBZ took tens of seconds.

The practical consequence is that GBZ, not GFA, is the distribution format for a mappable pangenome. GFA is a text interchange format whose parse time and memory footprint are both unacceptable at HPRC scale, and whose segment IDs are not stable across the chopping that indexing requires. The vg toolkit's associated indexes (minimizer index over haplotype sequences, snarl distance index) are built from the GBZ and are what Giraffe actually consults (Ch. 36).

## Parsing GFA

Production code should read GBZ. Reading GFA is still necessary at the construction boundary: validating a builder's output, computing statistics, extracting a subgraph before indexing. A minimal correct parser has to handle bidirected links, `P` and `W` path lines, and rGFA tags, and it has to do so in a single streaming pass because the files are tens of gigabytes.

```rust
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Oriented {
    pub seg: u32,
    pub rev: bool,
}

#[derive(Debug, Default)]
pub struct Segment {
    pub name: String,
    pub seq: Vec<u8>,
    /// rGFA stable coordinate: (SN, SO, SR)
    pub stable: Option<(String, u64, u32)>,
}

#[derive(Debug, Default)]
pub struct Graph {
    pub segments: Vec<Segment>,
    pub name_to_id: HashMap<String, u32>,
    /// adjacency keyed by the *departing* oriented side
    pub links: HashMap<Oriented, Vec<Oriented>>,
    /// path name -> walk
    pub paths: Vec<(String, Vec<Oriented>)>,
}

impl Graph {
    fn intern(&mut self, name: &str) -> u32 {
        if let Some(&id) = self.name_to_id.get(name) {
            return id;
        }
        let id = self.segments.len() as u32;
        self.segments.push(Segment {
            name: name.to_string(),
            seq: Vec::new(),
            stable: None,
        });
        self.name_to_id.insert(name.to_string(), id);
        id
    }

    pub fn sequence(&self, o: Oriented) -> Vec<u8> {
        let s = &self.segments[o.seg as usize].seq;
        if !o.rev {
            s.clone()
        } else {
            s.iter().rev().map(|&b| complement(b)).collect()
        }
    }

    /// Total spelled length of a walk.
    pub fn walk_len(&self, walk: &[Oriented]) -> usize {
        walk.iter()
            .map(|o| self.segments[o.seg as usize].seq.len())
            .sum()
    }

    /// Check that every consecutive pair in a walk is joined by a link.
    pub fn walk_is_valid(&self, walk: &[Oriented]) -> bool {
        walk.windows(2).all(|w| {
            self.links
                .get(&w[0])
                .map_or(false, |succ| succ.contains(&w[1]))
        })
    }
}

fn complement(b: u8) -> u8 {
    match b {
        b'A' | b'a' => b'T',
        b'C' | b'c' => b'G',
        b'G' | b'g' => b'C',
        b'T' | b't' => b'A',
        other => other,
    }
}

/// Parse `>s1<s2>s3` (GFA 1.1 W-line walk notation).
fn parse_walk(g: &mut Graph, field: &str) -> Vec<Oriented> {
    let mut out = Vec::new();
    let bytes = field.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let rev = match bytes[i] {
            b'>' => false,
            b'<' => true,
            _ => break,
        };
        let start = i + 1;
        let mut j = start;
        while j < bytes.len() && bytes[j] != b'>' && bytes[j] != b'<' {
            j += 1;
        }
        let seg = g.intern(&field[start..j]);
        out.push(Oriented { seg, rev });
        i = j;
    }
    out
}

/// Parse `s1+,s2-,s3+` (GFA 1.0 P-line notation).
fn parse_path(g: &mut Graph, field: &str) -> Vec<Oriented> {
    field
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|item| {
            let (name, sign) = item.split_at(item.len() - 1);
            let seg = g.intern(name);
            Oriented {
                seg,
                rev: sign == "-",
            }
        })
        .collect()
}

pub fn read_gfa<R: Read>(src: R) -> std::io::Result<Graph> {
    let mut g = Graph::default();
    let reader = BufReader::new(src);
    for line in reader.lines() {
        let line = line?;
        if line.is_empty() {
            continue;
        }
        let mut f = line.split('\t');
        match f.next() {
            Some("S") => {
                let name = f.next().unwrap_or_default().to_string();
                let seq = f.next().unwrap_or("*");
                let id = g.intern(&name);
                if seq != "*" {
                    g.segments[id as usize].seq = seq.as_bytes().to_vec();
                }
                let (mut sn, mut so, mut sr) = (None, None, None);
                for tag in f {
                    if let Some(v) = tag.strip_prefix("SN:Z:") {
                        sn = Some(v.to_string());
                    } else if let Some(v) = tag.strip_prefix("SO:i:") {
                        so = v.parse::<u64>().ok();
                    } else if let Some(v) = tag.strip_prefix("SR:i:") {
                        sr = v.parse::<u32>().ok();
                    }
                }
                if let (Some(sn), Some(so), Some(sr)) = (sn, so, sr) {
                    g.segments[id as usize].stable = Some((sn, so, sr));
                }
            }
            Some("L") => {
                let a = f.next().unwrap_or_default().to_string();
                let a_or = f.next().unwrap_or("+") == "-";
                let b = f.next().unwrap_or_default().to_string();
                let b_or = f.next().unwrap_or("+") == "-";
                let ai = g.intern(&a);
                let bi = g.intern(&b);
                let from = Oriented { seg: ai, rev: a_or };
                let to = Oriented { seg: bi, rev: b_or };
                g.links.entry(from).or_default().push(to);
                // the same edge traversed from the other end
                let rfrom = Oriented { seg: bi, rev: !b_or };
                let rto = Oriented { seg: ai, rev: !a_or };
                g.links.entry(rfrom).or_default().push(rto);
            }
            Some("P") => {
                let name = f.next().unwrap_or_default().to_string();
                let items = f.next().unwrap_or_default().to_string();
                let walk = parse_path(&mut g, &items);
                g.paths.push((name, walk));
            }
            Some("W") => {
                let sample = f.next().unwrap_or_default();
                let hap = f.next().unwrap_or_default();
                let seqid = f.next().unwrap_or_default();
                let start = f.next().unwrap_or_default();
                let end = f.next().unwrap_or_default();
                let items = f.next().unwrap_or_default().to_string();
                let walk = parse_walk(&mut g, &items);
                g.paths
                    .push((format!("{sample}#{hap}#{seqid}:{start}-{end}"), walk));
            }
            _ => {}
        }
    }
    Ok(g)
}
```

Two details are load-bearing. Each `L` line is inserted twice, once per direction of traversal, because a bidirected edge is reachable from both of its sides and a traversal arriving at $\hat w$ in reverse must find the edge back to $\hat v$. And `S` lines are not guaranteed to precede the `L` and `P` lines that reference them, so segment names are interned on first sight from any line type, with the sequence filled in when the `S` line arrives.

For real workloads this parser should be replaced by `gfatools` for rGFA manipulation, `odgi build` for conversion to the ODGI binary format, or `vg gbwt`/`vg gbz` for index construction; the Rust `gfa` and `handlegraph` crates provide equivalents of the above with succinct backing stores.
