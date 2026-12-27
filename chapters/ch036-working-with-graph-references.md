# Chapter 36 - Working with Graph References

- [Graph read mapping](#graph-read-mapping)
  - [vg giraffe, short reads](#vg-giraffe-short-reads)
  - [Giraffe, long reads](#giraffe-long-reads)
  - [GraphAligner and minigraph](#graphaligner-and-minigraph)
  - [Haplotype sampling](#haplotype-sampling)
- [Variant definition as a bubble decomposition](#variant-definition-as-a-bubble-decomposition)
  - [Snarls, superbubbles, ultrabubbles](#snarls-superbubbles-ultrabubbles)
  - [From snarls to VCF](#from-snarls-to-vcf)
  - [Bubble finding and allele enumeration in Rust](#bubble-finding-and-allele-enumeration-in-rust)
- [Projection to linear coordinates](#projection-to-linear-coordinates)
- [Orchestrating graph genotyping](#orchestrating-graph-genotyping)
- [Layout and visualisation](#layout-and-visualisation)
  - [Why generic layout fails](#why-generic-layout-fails)
  - [GPU acceleration](#gpu-acceleration)
  - [ODGI](#odgi)
  - [Bandage and the interactive tier](#bandage-and-the-interactive-tier)
- [Tooling maturity gaps](#tooling-maturity-gaps)

A pangenome graph changes three things that every downstream tool assumes: that a locus is a position on a totally ordered axis, that annotation is a fixed interval set, and that the reference is stable across time. Each assumption fails in a specific way, and the failures are not symmetric. Coordinates break structurally and permanently. Annotation breaks because nobody has produced the resources. Reproducibility breaks because graph releases change faster than linear ones and the parameters that change the result are rarely reported (Ch. 35).

## Graph read mapping

### vg giraffe, short reads

Giraffe (Sirén et al., *Science* 374:6574, 2021) maps reads to the haplotype paths threaded through a graph, not to the graph topology. The distinction is the design: aligning to topology permits recombinant paths that no haplotype carries, inflating the search space and producing alignments to allele combinations that do not exist.

The pipeline:

1. **Seeding.** A minimizer index is built over the *haplotype sequences* stored in the GBWT (Ch. 34), not over graph vertices. Matching minimizers between read and haplotypes give seeds.
2. **Clustering.** Seeds are clustered by minimum graph distance, using a distance index over the snarl decomposition (below). Clusters are scored and only high-scoring clusters are pursued.
3. **Gapless extension.** Minimizers in surviving clusters are extended into maximal gapless local alignments along haplotype sequences. The design assumption is that almost all reads align gaplessly to *some* stored haplotype, which holds if the graph contains the sample's alleles and fails if it does not.
4. **Gapped alignment**, restricted to haplotypes, only for whatever gaps remain.

Reported performance: more than an order of magnitude faster than vg map in all tested conditions, 28 times faster for paired-end reads on the yeast graph, and faster than Bowtie2 and BWA-MEM against a linear reference. Full-GBWT mapping to the 1000 Genomes graph required about 80 GB of memory. Short-variant F1 was 0.9953 for Giraffe mappings to the 1000GP graph and 0.9965 for the Giraffe plus DeepVariant pipeline. In the accompanying SV analysis over 2,000 MESA and 3,202 1000 Genomes samples, a graph built from 123,785 SVs (53,663 deletions, 70,122 insertions) yielded 167,858 genotyped SV sites in MESA and 167,188 in 1000 Genomes, at 194.4 CPU-hours per sample, about 12 times less compute than the predecessor workflow. Mendelian error across 602 trios was 5.2% for deletions and 4.7% for insertions, dropping to 2.1% and 2.5% for the highest-quality 70% of calls.

### Giraffe, long reads

Long-read support was added through a seed-chain-extend path (Sirén et al., bioRxiv, September 2025):

- **Weighted minimizers** prioritise seeds with fewer graph hits; very frequent minimizers are skipped entirely.
- **Zip code trees** compute graph distances between seeds while handling cycles, duplications and inversions. This is the hard part: chaining requires a distance oracle, and a bidirected graph with cycles has no single well-defined distance, so the structure encodes positions hierarchically within the snarl tree and derives bounds rather than exact distances where the topology is ambiguous.
- **Two-pass chaining** by dynamic programming over the seeds.
- **Extension** by the wavefront algorithm against haplotype sequences, with a banded global aligner for interior gaps between seeds and the SIMD X-drop aligner Dozeu for read tails.

Reported: about an order of magnitude faster than GraphAligner's fast mode, with GraphAligner's default settings exceeding a seven-day limit on some datasets; speed comparable to the best linear mappers, with both speed and memory dependent on graph complexity and worst on the HPRC graphs; highest true-positive rate for HiFi reads on the HPRC-d46 graph and fewest incorrectly mapped reads at MAPQ 60. Downstream, DeepVariant on Giraffe long-read alignments was slightly better than on minimap2 alignments by precision, recall and F1, and `vg call` on a haplotype-sampled graph was comparable to minimap2 plus Sniffles2 for SV calling, with the highest recall of the methods tested and a higher F1 for R10 nanopore data.

The honest counterpoint from the same paper: for short reads the original Giraffe left noticeably more reads unmapped than other mappers. Unmapped reads in a graph mapper are not a neutral loss, because they are concentrated at the loci where the sample's haplotype is absent from the graph, which are the loci the graph was built to capture.

### GraphAligner and minigraph

GraphAligner (Rautiainen and Marschall, 2020) performs full base-level alignment to graph topology using bitvector dynamic programming, and is the tool of choice for aligning assembly contigs and error-prone long reads to assembly graphs. In minigraph's own benchmark on simulated PacBio reads, minigraph had 1.7% wrong mappings against GraphAligner's 4.6%, but with inverted failure modes: minigraph's errors were mostly correct locus and wrong path, GraphAligner's were mostly wrong locus. Minigraph performs no base-level alignment during mapping and cannot seed on graphs built at base resolution, because minimizers are not indexed across segment boundaries and a base-level graph is composed of millions of short segments.

### Haplotype sampling

The sharpest accuracy gain available is not a better mapper but a smaller graph. Personalised pangenome references (Sirén et al., *Bioinformatics*, 2024) derive a per-sample subgraph before mapping:

1. Partition each top-level chain of the snarl decomposition into blocks of adjacent snarls, about 10,000 bp each by default.
2. For each block, build a presence matrix of graph-unique minimizers ($k = 29$, $w = 11$) against haplotypes.
3. Count $k$-mers in the sample's reads with any KFF-compatible counter (KMC in the paper), discarding singletons, merging reverse complements, and classifying each $k$-mer as absent, heterozygous, homozygous or frequent, with frequent $k$-mers dropped.
4. Greedily select haplotypes per block, typically keeping 4 to 32, optionally followed by a diploid step that picks the best pair.
5. Join the selected local haplotypes into full-length haplotypes and store them in a new GBWT.

Because the sampled graph is a subgraph of the original, alignments against it remain valid in the full graph, which is what makes the result shareable. Requirements: a GBZ graph whose top-level chains are roughly linear (Minigraph-Cactus graphs satisfy this, PGGB graphs less reliably) and at least 20x read coverage.

Measured on HPRC v1.1 graphs, the sampling step adds under 15 minutes to the pipeline (for the HG002 diploid graph: 432 s $k$-mer counting, 341 s sampling, 997 s index construction). Small-variant errors with DeepVariant fell 9.1% relative to the v1.1 filtered graph, 35% on average relative to BWA-MEM on GRCh38, and 74% relative to GATK best practice. Coverage mattered more than any of this: 20x to 30x cut errors by 39.7% on average, 30x to 40x by a further 7.8%. For structural variants against GIAB Tier1 v0.6, PanGenie's F1 rose from 0.7780 on the v1.0 filtered graph to 0.8926 on the v1.1 diploid graph, and `vg call` reached 0.888 while running about 30.5% faster. On the harder Challenging Medically Relevant Genes benchmark, `vg call` reached only 0.8683.

**Where it fails.** Accuracy *declined* when more than 4 to 8 haplotypes were sampled, so the parameter is not "more is better". The $k$-mer presence matrices are uncompressed at roughly 21 MiB per haplotype. Haplotypes are sampled independently per block, which is adequate for short reads and does not supply the long-range phasing that long-read contiguity would need. And the entire approach presupposes the sample's alleles are in the graph; for a sample carrying a private structural haplotype, sampling discards the haplotypes that were the closest available approximations.

## Variant definition as a bubble decomposition

In a linear reference a variant is an interval plus substitute sequence. In a graph there is no interval, and the natural unit is a *bubble*: a subgraph with a single entrance and a single exit through which all alleles pass.

### Snarls, superbubbles, ultrabubbles

Paten et al. (*J Comput Biol*, 2018) gave the decomposition that vg uses. A **snarl** is a pair of oriented vertices $(s, t)$ such that removing the interior separates $s$ from $t$ in the bidirected graph; equivalently, $(s,t)$ is a minimal separating pair. Snarls are found via a reduction to the **cactus graph** of the sequence graph: three-edge-connected components are collapsed, and the bridge and cycle structure of the resulting cactus yields the separating pairs directly. Snarls nest, forming the **snarl tree**, and the **net graph** of a snarl is the quotient in which each child snarl is contracted to a single vertex, so that local topology can be examined one level at a time. **Top-level chains** are the maximal sequences of sibling snarls joined end to end, and they are what haplotype sampling partitions and what the zip-code distance index uses as its outermost coordinate.

An **ultrabubble** is a snarl whose interior is acyclic and tip-free, which is the case in which alleles can be enumerated as a finite set of paths. A **superbubble** is the directed-graph version of the same idea (Onodera et al., 2013), identifiable in linear time (Brankovic et al., 2016; see also Gärtner and Stadler on weak superbubbles for the cyclic case, and continuing work on linear-time identification of all snarls and superbubbles). The pangene paper (Li et al., 2024) gives the generalisation to bidirected graphs, *generalized bibubbles*, and notes that no efficient algorithm for finding them is known: pangene's implementation is adequate for gene graphs with around 20,000 vertices and would be too slow on a Minigraph-Cactus or PGGB graph with tens of millions.

Practical consequence: snarl decomposition of a whole-genome graph is a precomputed index (`vg snarls`, folded into the distance index), not something computed per query, and the cost of building it is part of the cost of publishing a graph release.

### From snarls to VCF

`vg deconstruct` walks the snarl tree and emits one VCF record per snarl, with alleles being the distinct paths from $s$ to $t$ traversed by embedded haplotypes. Two INFO fields carry what VCF cannot express natively: `LV`, the nesting level, and `PS`, the parent snarl. Nesting is the core impedance mismatch. A deletion snarl may contain SNP snarls inside its non-deleted allele; VCF has no representation for "this record is inside that record's reference allele", so a naive flattening either produces overlapping records that downstream tools mishandle or collapses nested variation into giant multi-allelic records whose allele strings are kilobases long. `vcfbub` exists specifically to filter the nesting, keeping records at or below a chosen level and dropping bubbles larger than a size threshold.

The consequences for benchmarking are severe and widely underappreciated:

- **There is no canonical VCF for a graph.** Different flattening policies over the same graph produce different call sets with different allele representations, and standard comparison tools (`bcftools isec`, `hap.py`, `truvari`) compare representations, not graph paths.
- **Multi-allelic sites dominate at the loci of interest.** Over half the VNTR variations in the original minigraph human graph were multi-allelic (Ch. 34), and multi-allelic records with long alleles defeat most normalisation.
- **A graph genotypes only the alleles it contains.** Discovery of novel structural alleles requires assembly, not graph genotyping (Ch. 42). Reporting a graph-genotyped call set as a discovery call set is a category error.

### Bubble finding and allele enumeration in Rust

The following operates on the oriented-vertex digraph induced by a bidirected graph, which is the representation from Ch. 34: each segment contributes two nodes, and each link contributes an edge in each traversal direction. A superbubble found in that digraph, paired with its reverse-complement counterpart, is one ultrabubble of the bidirected graph.

```rust
use std::collections::{HashMap, HashSet};

use crate::gfa::{Graph, Oriented};

#[derive(Debug)]
pub struct Bubble {
    pub entry: Oriented,
    pub exit: Oriented,
    pub interior: Vec<Oriented>,
}

/// In-degree of an oriented vertex in the doubled digraph.
fn in_degree(g: &Graph, v: Oriented) -> usize {
    // An edge into v+ is an edge out of v- reversed, so predecessors of v
    // are the successors of the complement of v, complemented.
    let flip = Oriented { seg: v.seg, rev: !v.rev };
    g.links.get(&flip).map_or(0, |s| s.len())
}

fn successors<'a>(g: &'a Graph, v: Oriented) -> &'a [Oriented] {
    g.links.get(&v).map_or(&[][..], |s| s.as_slice())
}

/// Onodera-style superbubble validation from a candidate entrance.
///
/// Returns `None` if `s` is not the entrance of a superbubble: the region
/// contains a tip, a cycle, or a vertex with an incoming edge from outside.
pub fn superbubble_from(g: &Graph, s: Oriented) -> Option<Bubble> {
    if successors(g, s).len() < 2 {
        return None;
    }
    let mut remaining: HashMap<Oriented, usize> = HashMap::new();
    let mut visited: HashSet<Oriented> = HashSet::new();
    let mut seen: HashSet<Oriented> = HashSet::new();
    let mut stack: Vec<Oriented> = vec![s];
    let mut interior: Vec<Oriented> = Vec::new();

    loop {
        let v = stack.pop()?;
        if !visited.insert(v) {
            return None; // revisited: cycle
        }
        if v != s {
            interior.push(v);
        }
        let succ = successors(g, v);
        if succ.is_empty() {
            return None; // tip inside the region
        }
        for &w in succ {
            if w == s {
                return None; // edge back to the entrance: cycle
            }
            if visited.contains(&w) {
                return None; // back edge: cycle
            }
            let left = remaining.entry(w).or_insert_with(|| in_degree(g, w));
            *left -= 1;
            if *left == 0 {
                seen.remove(&w);
                stack.push(w);
            } else {
                seen.insert(w);
            }
        }
        if stack.len() == 1 && seen.is_empty() {
            let exit = stack[0];
            // `exit` was pushed, never expanded, so it is not in `interior`.
            return Some(Bubble { entry: s, exit, interior });
        }
    }
}

/// All superbubbles whose entrance is a branching vertex. Nested bubbles are
/// reported from their own entrances, so the result is a forest, not a
/// partition; filter by `interior` containment to recover the nesting.
pub fn find_superbubbles(g: &Graph) -> Vec<Bubble> {
    let mut out = Vec::new();
    for seg in 0..g.segments.len() as u32 {
        for rev in [false, true] {
            let s = Oriented { seg, rev };
            if let Some(b) = superbubble_from(g, s) {
                out.push(b);
            }
        }
    }
    out
}

/// Enumerate alleles: every path from `entry` to `exit` staying inside the
/// bubble. Returns `None` if the count would exceed `cap`, which happens for
/// VNTR bubbles where the allele count is exponential in interior size.
pub fn enumerate_alleles(
    g: &Graph,
    b: &Bubble,
    cap: usize,
) -> Option<Vec<Vec<Oriented>>> {
    let inside: HashSet<Oriented> = b.interior.iter().copied().collect();
    let mut alleles: Vec<Vec<Oriented>> = Vec::new();
    let mut path: Vec<Oriented> = vec![b.entry];
    // Iterative DFS with an explicit frontier index per stack level.
    let mut frontier: Vec<usize> = vec![0];

    while let Some(&depth) = frontier.last() {
        let v = *path.last().unwrap();
        let succ = successors(g, v);
        if depth >= succ.len() {
            path.pop();
            frontier.pop();
            continue;
        }
        *frontier.last_mut().unwrap() += 1;
        let w = succ[depth];
        if w == b.exit {
            let mut done = path.clone();
            done.push(w);
            alleles.push(done);
            if alleles.len() > cap {
                return None;
            }
        } else if inside.contains(&w) && !path.contains(&w) {
            path.push(w);
            frontier.push(0);
        }
    }
    Some(alleles)
}

/// Which embedded haplotype paths traverse which allele. The returned vector
/// is parallel to `alleles`; an allele supported by no path exists in the
/// topology but in no observed haplotype.
pub fn allele_support(
    g: &Graph,
    alleles: &[Vec<Oriented>],
) -> Vec<Vec<String>> {
    let mut support: Vec<Vec<String>> = vec![Vec::new(); alleles.len()];
    for (name, walk) in &g.paths {
        for (i, allele) in alleles.iter().enumerate() {
            if walk.windows(allele.len()).any(|w| w == allele.as_slice()) {
                support[i].push(name.clone());
            }
        }
    }
    support
}
```

Three properties of this code are the properties of the problem. `enumerate_alleles` returns `None` past a cap because allele count is exponential in interior size, and for tandem-repeat bubbles the topological allele set is astronomically larger than the observed one. `allele_support` is the step that distinguishes a variation graph from a sequence graph: an allele with empty support is spellable but unobserved. And `superbubble_from` returns `None` for any cyclic region, so tandem arrays represented as cycles are simply not decomposed by this algorithm at all, which is why vg uses the cactus-based snarl decomposition rather than a superbubble finder.

Scanning for nested bubbles with `allele_support`'s naive substring search is $O(|P| \cdot L)$ per allele and is only appropriate for a locus-scale graph; at genome scale the same query is a GBWT search (Ch. 34), which answers "which haplotypes traverse this walk" in time proportional to the walk length rather than to the path collection.

## Projection to linear coordinates

Every linear-reference tool downstream of alignment, which is to say every variant caller except the graph-native ones, every coverage tool, every browser, requires BAM against a linear reference. `vg surject` performs that projection: given alignments in GAM or GAF, and a set of designated reference paths, it emits BAM with coordinates on those paths.

The mechanism is direct. An alignment occupying graph positions is intersected with the reference paths; where the alignment follows the reference path, graph positions convert to path offsets; where it leaves the reference path onto non-reference vertices, the excursion is re-expressed as a CIGAR operation, an insertion if the excursion carries sequence absent from the reference path and a deletion if the alignment skips reference-path vertices.

What is lost:

- **Reads with no reference-path overlap have no projection.** A read aligning entirely inside a long non-reference insertion is dropped or anchored at the nearest reference position with soft clips. The projected BAM therefore systematically understates coverage exactly in the non-reference sequence that motivated building the graph, and a linear caller run on a surjected BAM cannot call the variants that only the graph represents. This is the single most important fact about the graph-to-linear boundary, and pipelines that map to a graph and then call with GATK recover most of the mapping benefit and none of the representation benefit.
- **Inversions and strand-crossing paths** become split or heavily clipped alignments, because a BAM record has one strand.
- **MAPQ semantics change.** Graph mapping quality reflects uncertainty over graph paths, which includes ambiguity between alleles of the same locus. Two paths through the same bubble are biologically the same location and should not reduce confidence in placement, so Giraffe collapses such cases, and the resulting MAPQ distribution does not match BWA-MEM's. Thresholds tuned on linear MAPQ (the near-universal `MAPQ >= 20` or `>= 30` filter) are not transferable without recalibration.
- **Choice of reference path changes the answer.** A graph carrying both GRCh38 and CHM13 paths will surject to either, and the resulting BAMs are not intercomparable.

`odgi position` solves a different and narrower problem: lifting a coordinate between a path position and a graph position, using a "path jaccard" context method to disambiguate which occurrence is meant in repetitive regions. It is the right tool for moving an annotation interval between two paths in the same graph, and it is not a substitute for surjection of alignments.

## Orchestrating graph genotyping

The following drives the full short-read path: haplotype sampling, Giraffe mapping, surjection for linear-tool compatibility, and graph-native genotyping with `vg pack` and `vg call`. It is written to be auditable: every subprocess invocation is recorded with its exact argument vector, and the pipeline refuses to proceed if the graph and index versions do not match what was recorded.

```python
#!/usr/bin/env python3
"""Graph genotyping orchestration for a GBZ pangenome reference."""

from __future__ import annotations

import concurrent.futures as cf
import dataclasses
import hashlib
import json
import pathlib
import shlex
import subprocess
import sys
from typing import Iterable, Sequence


@dataclasses.dataclass(frozen=True)
class Sample:
    name: str
    fq1: pathlib.Path
    fq2: pathlib.Path


@dataclasses.dataclass(frozen=True)
class GraphRef:
    """A pinned graph release. Every field changes the call set (Ch. 35)."""

    gbz: pathlib.Path
    dist: pathlib.Path          # snarl distance index
    minimizer: pathlib.Path     # minimizer index over haplotype sequences
    hapl: pathlib.Path | None   # .hapl haplotype-sampling index
    reference_sample: str       # e.g. "GRCh38" or "CHM13"

    def digest(self) -> dict[str, str]:
        out = {}
        for field in ("gbz", "dist", "minimizer", "hapl"):
            p = getattr(self, field)
            if p is None:
                continue
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            out[field] = h.hexdigest()
        return out


def run(cmd: Sequence[str], log: pathlib.Path, stdout: pathlib.Path | None = None) -> None:
    """Run a command, append its argv and status to `log`, raise on failure."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as lf:
        lf.write(shlex.join(cmd) + "\n")
    if stdout is not None:
        with open(stdout, "wb") as out:
            proc = subprocess.run(cmd, stdout=out, stderr=subprocess.PIPE)
    else:
        proc = subprocess.run(cmd, stderr=subprocess.PIPE, stdout=subprocess.PIPE)
    with open(log, "a") as lf:
        lf.write(f"exit={proc.returncode}\n")
        if proc.stderr:
            lf.write(proc.stderr.decode(errors="replace"))
    if proc.returncode != 0:
        raise RuntimeError(f"failed ({proc.returncode}): {shlex.join(cmd)}")


def tool_versions(tools: Iterable[str]) -> dict[str, str]:
    versions = {}
    for tool in tools:
        proc = subprocess.run([tool, "version"], capture_output=True)
        text = (proc.stdout or proc.stderr).decode(errors="replace").strip()
        versions[tool] = text.splitlines()[0] if text else "unknown"
    return versions


def count_kmers(sample: Sample, outdir: pathlib.Path, threads: int) -> pathlib.Path:
    """KFF k-mer counts for haplotype sampling. k=29 matches the .hapl index."""
    kff = outdir / f"{sample.name}.kff"
    tmp = outdir / f"{sample.name}.kmc_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    listing = outdir / f"{sample.name}.fqlist"
    listing.write_text(f"{sample.fq1}\n{sample.fq2}\n")
    run(
        ["kmc", "-k29", "-m128", "-okff", f"-t{threads}", "-hp",
         f"@{listing}", str(kff.with_suffix("")), str(tmp)],
        outdir / f"{sample.name}.log",
    )
    return kff


def sample_haplotypes(
    ref: GraphRef, sample: Sample, kff: pathlib.Path, outdir: pathlib.Path, threads: int
) -> pathlib.Path:
    """Derive a per-sample diploid subgraph. Requires >=20x coverage."""
    if ref.hapl is None:
        raise ValueError("haplotype sampling requires a .hapl index")
    personal = outdir / f"{sample.name}.gbz"
    run(
        ["vg", "haplotypes", "-v", "1", f"-t{threads}",
         "--include-reference", "--diploid-sampling",
         "-i", str(ref.hapl), "-k", str(kff),
         "-g", str(personal), str(ref.gbz)],
        outdir / f"{sample.name}.log",
    )
    return personal


def giraffe(
    graph: pathlib.Path, sample: Sample, outdir: pathlib.Path, threads: int
) -> pathlib.Path:
    gam = outdir / f"{sample.name}.gam"
    run(
        ["vg", "giraffe", "-Z", str(graph), "-f", str(sample.fq1), "-f", str(sample.fq2),
         "-N", sample.name, "--sample", sample.name, f"-t{threads}", "-p"],
        outdir / f"{sample.name}.log",
        stdout=gam,
    )
    return gam


def surject(
    graph: pathlib.Path, gam: pathlib.Path, ref: GraphRef,
    sample: Sample, outdir: pathlib.Path, threads: int
) -> pathlib.Path:
    """Project to BAM on the designated reference paths.

    Reads with no overlap of a reference path are lost here; the resulting
    BAM cannot express non-reference alleles.
    """
    paths = outdir / f"{sample.name}.refpaths"
    run(["vg", "paths", "--list", "--xg", str(graph),
         "--sample", ref.reference_sample],
        outdir / f"{sample.name}.log", stdout=paths)
    if paths.stat().st_size == 0:
        raise RuntimeError(
            f"graph {graph} has no paths for sample {ref.reference_sample!r}; "
            "the backbone is probably the other reference build"
        )
    bam = outdir / f"{sample.name}.bam"
    run(
        ["vg", "surject", "-x", str(graph), "-F", str(paths),
         "-b", "-i", "-N", sample.name, "-R", sample.name, f"-t{threads}",
         str(gam)],
        outdir / f"{sample.name}.log",
        stdout=bam,
    )
    run(["samtools", "sort", f"-@{threads}", "-o", str(bam.with_suffix(".sorted.bam")),
         str(bam)], outdir / f"{sample.name}.log")
    run(["samtools", "index", str(bam.with_suffix(".sorted.bam"))],
        outdir / f"{sample.name}.log")
    return bam.with_suffix(".sorted.bam")


def graph_call(
    graph: pathlib.Path, gam: pathlib.Path, ref: GraphRef,
    sample: Sample, outdir: pathlib.Path, threads: int
) -> pathlib.Path:
    """Graph-native genotyping: coverage on the graph, then snarl genotypes."""
    pack = outdir / f"{sample.name}.pack"
    run(
        ["vg", "pack", "-x", str(graph), "-g", str(gam), "-Q", "5",
         f"-t{threads}", "-o", str(pack)],
        outdir / f"{sample.name}.log",
    )
    vcf = outdir / f"{sample.name}.vcf.gz"
    raw = outdir / f"{sample.name}.raw.vcf"
    run(
        ["vg", "call", str(graph), "-k", str(pack), "-s", sample.name,
         "-r", str(ref.dist), f"-t{threads}", "-a"],
        outdir / f"{sample.name}.log",
        stdout=raw,
    )
    run(["bgzip", "-f", str(raw)], outdir / f"{sample.name}.log")
    pathlib.Path(str(raw) + ".gz").rename(vcf)
    run(["tabix", "-f", "-p", "vcf", str(vcf)], outdir / f"{sample.name}.log")
    return vcf


def process(sample: Sample, ref: GraphRef, outdir: pathlib.Path, threads: int) -> dict:
    sdir = outdir / sample.name
    sdir.mkdir(parents=True, exist_ok=True)
    if ref.hapl is not None:
        kff = count_kmers(sample, sdir, threads)
        graph = sample_haplotypes(ref, sample, kff, sdir, threads)
    else:
        graph = ref.gbz
    gam = giraffe(graph, sample, sdir, threads)
    bam = surject(graph, gam, ref, sample, sdir, threads)
    vcf = graph_call(graph, gam, ref, sample, sdir, threads)
    return {"sample": sample.name, "graph": str(graph),
            "gam": str(gam), "bam": str(bam), "vcf": str(vcf)}


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print("usage: genotype.py <manifest.tsv> <outdir> [jobs] [threads]",
              file=sys.stderr)
        return 2
    manifest, outdir = pathlib.Path(argv[1]), pathlib.Path(argv[2])
    jobs = int(argv[3]) if len(argv) > 3 else 4
    threads = int(argv[4]) if len(argv) > 4 else 8

    # manifest.tsv:  ref<TAB>key<TAB>value   |   sample<TAB>name<TAB>fq1<TAB>fq2
    rows = [ln.split("\t") for ln in manifest.read_text().splitlines() if ln.strip()]
    ref_row = {r[1]: r[2] for r in rows if r[0] == "ref"}
    samples = [Sample(r[1], pathlib.Path(r[2]), pathlib.Path(r[3]))
               for r in rows if r[0] == "sample"]
    ref = GraphRef(
        gbz=pathlib.Path(ref_row["gbz"]),
        dist=pathlib.Path(ref_row["dist"]),
        minimizer=pathlib.Path(ref_row["min"]),
        hapl=pathlib.Path(ref_row["hapl"]) if "hapl" in ref_row else None,
        reference_sample=ref_row.get("reference_sample", "GRCh38"),
    )

    outdir.mkdir(parents=True, exist_ok=True)
    provenance = {
        "graph": ref.digest(),
        "reference_sample": ref.reference_sample,
        "tools": tool_versions(["vg", "samtools", "kmc"]),
    }
    (outdir / "provenance.json").write_text(json.dumps(provenance, indent=2))

    results, failures = [], []
    with cf.ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(process, s, ref, outdir, threads): s for s in samples}
        for fut in cf.as_completed(futures):
            s = futures[fut]
            try:
                results.append(fut.result())
            except Exception as exc:
                failures.append({"sample": s.name, "error": str(exc)})
    (outdir / "results.json").write_text(
        json.dumps({"ok": results, "failed": failures}, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
```

The `provenance.json` written before any sample runs is not ceremony. It is the only artefact that makes a graph-based call set reinterpretable later, for the reasons set out in Ch. 35: the same reads against HPRC v1.1 filtered, v1.1 full, and a per-sample sampled graph yield three different call sets with no way to tell them apart from the VCF alone.

## Layout and visualisation

### Why generic layout fails

Pangenome graphs are nearly linear objects with locally dense tangles. Across the 24 HPRC chromosome graphs the mean vertex degree is 1.4 and density ranges from $1.3 \times 10^{-7}$ to $4.4 \times 10^{-6}$, over $3.2 \times 10^5$ to $1.1 \times 10^7$ vertices per graph. Generic force-directed layout (Fruchterman-Reingold, ForceAtlas2, Yifan Hu, as in Gephi) computes distances between all vertex pairs and produces 2D structures that do not expose structural variants, because in a pangenome only distances between vertices *on a common path* carry meaning.

Path-guided stochastic gradient descent (PG-SGD, Ch. 34) encodes this directly: it minimises a stress function over same-path pairs only, sampling pairs by walking paths. The 2D version is `odgi layout`; the 1D version is `odgi sort`.

### GPU acceleration

PG-SGD layout is data-parallel but memory-bound with highly irregular access. Li et al. (SC24, arXiv:2409.00876) characterised it and built a CUDA implementation with three optimisations: a cache-friendly data layout, coalesced random-number-generator states, and warp merging to reduce divergence. Measured on all 24 HPRC chromosome graphs against the 32-thread `odgi layout` baseline on an Intel Xeon Gold 6246R:

| Platform | Geometric-mean speedup | Example: chr1 |
|---|---|---|
| 32-thread CPU (`odgi layout`) | 1.0 | 2:32:38 |
| NVIDIA RTX A6000 | 27.7x | 0:04:59 |
| NVIDIA A100 | 57.3x | 0:02:42 |

Hour-scale became minute-scale with no quality loss: the geometric-mean ratio of sampled path stress between GPU and CPU layouts was 1.08 on the A6000 and 1.03 on the A100. Both implementations scale linearly in total path length. The work is integrated into ODGI behind a `--gpu` flag.

The quality metric the paper introduces matters independently. Path stress, the natural measure, is quadratic in vertex count: computing it exactly for a chr1 layout was estimated at 194 GPU-hours on an A6000. Sampling $100|p|$ vertex pairs per path $p$ gives *sampled path stress*, linear in cost, 5.5 minutes for chr1, correlating with full path stress at 0.995 across 1,824 small layouts. With a scalable quality metric available, layout quality becomes tunable, and the paper reports an additional 1.5x speedup obtainable by trading quality that remains visually acceptable.

### ODGI

ODGI (Guarracino et al., *Bioinformatics* 38(13):3319-3326, 2022) is the graph manipulation toolkit that makes these operations feasible. Its data model stores each vertex with its sequence, its edges in both directions, and its path steps, all in dynamic succinct integer vectors; neighbour identifiers are stored as deltas $\delta = \mathrm{id}_i - \mathrm{id}_j$ rather than absolute identifiers, which is compact precisely because vertex identifiers in a sorted pangenome graph are locally sequential. Path steps form doubly linked lists, costing roughly $O(5nw)$ bits against $O(2nw)$ for edges. Each vertex carries a mutex, acquired in ascending identifier order to avoid deadlock, and path metadata lives in lock-free hash tables. The design target is vertex depth of $10^5$ to $10^6$, which is what centromeres and segmental duplications produce.

Subcommands that do real work:

| Command | Function |
|---|---|
| `build` | lossless GFA to `.og` binary, parallel path construction |
| `stats` | vertex, edge, path, component and base counts; MultiQC-compatible output |
| `sort` | 1D ordering, including PG-SGD |
| `viz` | binned 1D rendering, one row per path |
| `layout` / `draw` | 2D PG-SGD layout and rendering |
| `untangle` | segment paths into linear runs relative to a chosen reference, emitting BEDPE or PAF with copy number and orientation |
| `extract` | subgraph by path range |
| `position` | lift coordinates between path and graph positions, with path-jaccard context disambiguation |
| `paths` | list and extract paths as FASTA |

Against vg v1.37.0 on a chromosome 6 HPRC graph, ODGI used multithreading better and far less memory, up to 40x faster and 8x less memory for extracting a centromeric subgraph, with about 10 GB peak across the operations tested. `vg viz` is single-threaded and, for one haplotype, produced an 816 MB SVG that could not be opened; on larger graphs it produced SVGs containing only an XML header. On disk, vg's XG is smaller below 32 haplotypes and ODGI smaller at or above 32.

`untangle` is the most underused of these. It answers the question a biologist actually asks at a complex locus, which is not "what does the graph look like" but "how many copies of this reference segment does each haplotype carry, and in what orientation".

### Bandage and the interactive tier

Bandage and its maintained fork BandageNG render assembly graphs with force-directed layout on the OGDF backend, support interactive BLAST search against the graph, and are the standard tool for inspecting bacterial assembly graphs and small eukaryotic ones. They do not scale: BandageNG failed to produce a layout for a whole-chromosome human pangenome graph within seven days. For read-level inspection of a locus, `sequenceTubeMap` renders a small graph region with reads threaded through it, which is the graph analogue of an IGV pileup and the practical tool for deciding whether a genotype call is real. Panacus computes graph growth and core/accessory statistics and was the QC tool in the Emirati analysis (Ch. 35).

The working visualisation strategy is therefore layered and nobody should pretend otherwise: `odgi stats` for whole-graph numbers, `odgi viz` or `odgi draw` for chromosome-scale structure, `odgi extract` plus BandageNG or `sequenceTubeMap` for a locus, and no tool at all for the intermediate scale of a few megabases with read support overlaid.

## Tooling maturity gaps

Stated without hedging, because every one of these has produced published errors:

1. **No stable graph-native coordinate.** A variant position in a graph cannot be cited across graph versions. Off-reference coordinate systems shipped with HPRC2 are new and not yet consumed by third-party tools.
2. **No canonical VCF.** Snarl-to-VCF flattening is policy-dependent, nesting is expressed through INFO conventions (`LV`, `PS`) that most comparison tools ignore, and `vcfbub` filtering choices change which variants exist.
3. **Annotation does not transfer.** No GENCODE-equivalent resource is defined on a graph. Functional interpretation requires surjection, with the loss documented above, or per-haplotype annotation (Ch. 37).
4. **Surjection loses the non-reference signal.** A mapping-to-graph, calling-on-BAM pipeline is common and silently discards the representational benefit.
5. **MAPQ is not comparable** between graph and linear mappers, so inherited filter thresholds are miscalibrated.
6. **Benchmarks are GRCh38-shaped.** GIAB truth sets, confident regions and the tooling that consumes them are linear-reference objects, so graph methods are evaluated on the subset of the genome where a linear reference already works. The CMRG benchmark partially addresses this, and `vg call` on a haplotype-sampled graph scored only 0.8683 there against 0.888 on GIAB Tier1.
7. **Allele frequency from a graph is not population allele frequency.** Sample sizes are in the hundreds and ascertainment is conditioned on construction (Ch. 35).
8. **Generalized bibubble finding has no efficient algorithm** for bidirected graphs, so bubble decomposition at genome scale relies on the cactus reduction and on acyclicity assumptions that tandem arrays violate.
9. **No intermediate-scale visualisation** with read support, as above.
10. **Parameter sensitivity is undocumented.** PGGB output varies with mapping identity and segment length; Minigraph-Cactus output varies with clipping and allele-frequency thresholds; haplotype sampling degrades above 8 haplotypes. None of these have published sensitivity analyses at HPRC scale.
