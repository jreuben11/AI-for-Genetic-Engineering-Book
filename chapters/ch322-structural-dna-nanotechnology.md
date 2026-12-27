# Chapter 322 - Structural DNA Nanotechnology

- [Why DNA is a construction material](#why-dna-is-a-construction-material)
- [Tile assembly](#tile-assembly)
- [The origami method](#the-origami-method)
- [Scaffold routing](#scaffold-routing)
- [Staple design](#staple-design)
- [The sequence design problem](#the-sequence-design-problem)
- [Characterization](#characterization)

## Why DNA is a construction material

Watson–Crick pairing makes nucleic acid the only polymer whose intermolecular binding specificity is programmable from sequence, with a predictable geometry: B-form duplex has a rise of 0.332–0.34 nm per base pair, a diameter of ~2 nm, and a helical twist of ~10.5 bp per turn. Those three numbers convert a sequence design into a geometric design. Persistence length is ~50 nm (≈150 bp) for duplex and ~1–2 nm for single strand, so duplex segments behave as rigid rods on the scale of tens of nanometres and single-stranded regions as flexible hinges.

The structural primitive is the **Holliday junction**, a four-way branch point. Immobile junctions — sequence-designed so that branch migration cannot occur because the four arms have no sequence symmetry — are what Seeman's programme established as buildable, and every structure below is built from them.

## Tile assembly

A tile is a small multi-strand complex presenting single-stranded "sticky ends". Tiles with complementary sticky ends assemble into periodic lattices. The double-crossover (DX) tile, two duplexes joined by two crossovers, is the workhorse: it is rigid enough that lattices are flat, whereas a single crossover gives a flexible joint that produces disordered aggregates.

Tile assembly is *algorithmic* in the formal sense. The abstract tile assembly model (aTAM) treats tiles as unit squares with glue labels and strengths, growth as accretion onto a seed when the summed glue strength of a position meets a temperature threshold $\tau$, and shows that tile sets at $\tau = 2$ are computationally universal: a tile set can simulate a Turing machine, and shapes such as the Sierpinski triangle or binary counters assemble from a constant number of tile types. The practical obstacle is error rate. Each incorrect tile incorporation propagates into the growing pattern, and measured mismatch rates of $10^{-2}$–$10^{-4}$ per tile mean that algorithmic patterns of more than a few hundred tiles accumulate errors. Proofreading tile sets reduce the error rate by encoding each logical tile as a block of several physical tiles, trading tile count for fidelity.

## The origami method

Origami replaces designed stoichiometry with a single long scaffold. A ~7,249 nt circular single strand (M13mp18 bacteriophage genome, or its 8,064 nt and other variants) is folded by ~200 short "staple" strands, each ~32–48 nt, that bind two or more distant scaffold regions and pin them together. The properties that made it dominate:

- **Stoichiometry is forgiving.** Staples are added in excess; the scaffold is limiting, so yield does not depend on precise staple concentrations.
- **Addressability.** Every staple occupies a unique position, so every position on the structure is individually addressable by extending that staple with a handle. A 100 nm × 70 nm rectangle has ~200 independently addressable sites at ~6 nm pitch.
- **One-pot folding.** A thermal anneal from 90 °C to room temperature over hours (or an isothermal hold at the folding transition temperature for minutes) produces the structure in a single reaction, typically at 10–20 mM Mg²⁺.

Yields of well-designed 2D origami are high; 3D honeycomb- and square-lattice origami fold more slowly and with lower yield, and require higher Mg²⁺.

## Scaffold routing

The design problem: given a target shape, find a path for the scaffold that visits the whole shape, plus a staple set that holds the path in register.

**Lattice-based (raster) routing.** Pack the shape with parallel helices on a square or honeycomb lattice; route the scaffold as a boustrophedon through the helices, with crossovers between adjacent helices placed where the two helices are tangent. Crossover spacing is set by the helical twist: on a square lattice, crossovers every 8 bp place them at 270° intervals, which strains the structure and causes the global twist seen in early square-lattice designs; on a honeycomb lattice, 7 bp spacing (240°) matches the three-neighbour geometry. Deliberately deviating from the natural 10.5 bp/turn — inserting or deleting base pairs between crossovers — builds in twist and curvature, which is how curved and twisted origami is designed.

**Wireframe routing.** Represent the shape as a polyhedral mesh and route the scaffold along its edges, each edge becoming a duplex (or a bundle of duplexes) and each vertex a multi-arm junction. This is geometrically more efficient — a mesh encloses volume with far less DNA than a close-packed lattice — and folds at lower Mg²⁺, which matters for biological applications. The routing requirement is an Eulerian circuit: the scaffold must traverse every edge, so every vertex must have even degree, achieved by doubling each edge (so the scaffold goes out and back along every edge) or by adding Eulerian-completing edges. Automated tools in this family (vHelix, DAEDALUS, TALOS, PERDIX, ATHENA, NanoFrame) differ in the mesh class they accept and the edge cross-section they produce.

A minimal correct implementation of the doubled-edge Eulerian route:

```python
import networkx as nx

def wireframe_scaffold_route(mesh_graph, start=None):
    """Scaffold path over a polyhedral mesh with each edge traversed twice.

    Doubling every edge makes all degrees even, so an Eulerian circuit
    exists. The circuit is the scaffold route; each physical edge becomes a
    duplex whose two strands are the two traversals.
    """
    G = nx.MultiGraph()
    for u, v in mesh_graph.edges():
        G.add_edge(u, v, key=0)
        G.add_edge(u, v, key=1)          # antiparallel return traversal
    if not nx.is_connected(G):
        raise ValueError("mesh is disconnected")
    assert all(d % 2 == 0 for _, d in G.degree()), "doubling failed"
    start = start or next(iter(G.nodes()))
    return list(nx.eulerian_circuit(G, source=start, keys=True))

def route_length_nt(route, edge_lengths_bp):
    """Scaffold length consumed, in nucleotides."""
    return sum(edge_lengths_bp[frozenset((u, v))] for u, v, _ in route)

def check_scaffold_fits(route, edge_lengths_bp, scaffold_nt=7249):
    n = route_length_nt(route, edge_lengths_bp)
    return dict(required_nt=n, scaffold_nt=scaffold_nt, fits=n <= scaffold_nt,
                utilization=n / scaffold_nt)
```

Edge length in base pairs is not free: it must be a near-integer number of half-turns so that the two duplexes meeting at a vertex are rotationally in register. Edge lengths of 42, 52, 63, 73, 84 bp (multiples of ~10.5) recur in published wireframe designs for this reason, and a mesh whose edge lengths cannot be rounded to such values must be re-meshed rather than re-staffed.

## Staple design

Given a scaffold route, staples are the complement, broken into strands with crossovers at designed positions. Design rules:

| Rule | Value | Reason |
|---|---|---|
| Staple length | 32–48 nt | short staples bind weakly; long staples bind to multiple structures |
| Binding domain length | ≥ 8 nt, ideally 14–16 nt | shorter domains dissociate at folding temperature |
| Crossovers per staple | 1–3 | more crossovers raise cooperativity but strain geometry |
| Nick positions | staggered between adjacent helices | aligned nicks create a mechanical seam |
| No staple spanning a designed break | — | breaks are where the structure is meant to be flexible |
| Avoid poly-G and strong hairpins in staples | — | G-quadruplex formation and self-structure block folding |

Scaffold sequence is fixed (it is M13), so the sequence design freedom in origami is small: it lies in *where* to break staples and in handle sequences, not in the duplex sequence itself. This is the fundamental difference from tile assembly and from strand-displacement circuits (Ch. 324), where sequence is fully free and sequence design is the whole problem.

## The sequence design problem

For every non-origami nucleic acid nanostructure — tiles, wireframe designs using synthetic scaffolds, crisscross slat systems, and every dynamic system — sequences must be chosen so that the intended complexes are the thermodynamic minimum and unintended complexes are not. The requirements:

1. Each intended duplex domain has a melting temperature in a narrow window, so one anneal works for all of them.
2. No unintended domain pair has significant complementarity (sequence orthogonality).
3. No strand has significant self-structure.
4. Sequence composition constraints: GC fraction in range, no homopolymer runs beyond 3–4, no G-quadruplex motifs.

Formally this is a constrained optimization over $4^L$ sequences per domain with a pairwise objective, and it is handled by heuristic search against a thermodynamic model.

```python
import random
import numpy as np

def design_orthogonal_domains(n_domains, length, min_tm=48.0, max_tm=56.0,
                              max_cross_dg=-4.0, iters=50000, seed=0):
    """Design n mutually orthogonal domains using nearest-neighbour energetics.

    Requires ViennaRNA for duplex energies; falls back to a Hamming-distance
    surrogate if unavailable so the search structure is still testable.
    """
    try:
        import RNA
        def duplex_dg(a, b):
            return RNA.duplexfold(a.replace("T", "U"), b.replace("T", "U")).energy
        def self_dg(a):
            return RNA.fold(a.replace("T", "U"))[1]
    except ImportError:
        def duplex_dg(a, b):
            rc = b.translate(str.maketrans("ACGT", "TGCA"))[::-1]
            m = max(sum(1 for x, y in zip(a[i:], rc) if x == y)
                    for i in range(len(a)))
            return -0.5 * m
        def self_dg(a):
            return 0.0

    def tm(seq):
        # Wallace-corrected SantaLucia-style estimate, adequate for screening
        gc = (seq.count("G") + seq.count("C")) / len(seq)
        return 64.9 + 41.0 * (gc - 0.164)

    def valid_single(s):
        if not (min_tm <= tm(s) <= max_tm):
            return False
        for b in "ACGT":
            if b * 4 in s:
                return False
        if "GGGG" in s or s.count("G") / len(s) > 0.6:
            return False
        if self_dg(s) < -3.0:
            return False
        return True

    rng = random.Random(seed)
    domains = []
    attempts = 0
    while len(domains) < n_domains and attempts < iters:
        attempts += 1
        cand = "".join(rng.choice("ACGT") for _ in range(length))
        if not valid_single(cand):
            continue
        rc_cand = cand.translate(str.maketrans("ACGT", "TGCA"))[::-1]
        ok = True
        for d in domains:
            rc_d = d.translate(str.maketrans("ACGT", "TGCA"))[::-1]
            for a, b in ((cand, d), (cand, rc_d), (rc_cand, d)):
                if duplex_dg(a, b) < max_cross_dg:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            domains.append(cand)
    return domains, attempts
```

The acceptance rate of this rejection sampler falls sharply with `n_domains`, which is the quantitative form of a structural fact: the number of mutually orthogonal domains of length $L$ at a given cross-binding threshold is far below $4^L$, and for the 15–20 nt domains used in practice the practical ceiling is in the low hundreds. Systems needing thousands of orthogonal handles — crisscross megastructures assembling hundreds of unique slats — therefore need dedicated design workflows that search the space rather than sample it, and generating large thermodynamically orthogonal sequence-pair libraries is an active design problem in its own right.

## Characterization

What each method tells you, and what it does not:

| Method | Reports | Blind to |
|---|---|---|
| Agarose gel electrophoresis | folded vs unfolded vs aggregate; relative yield | internal structure; which features are correct |
| AFM | 2D shape at ~1 nm lateral resolution in liquid | 3D structure; surface deposition artefacts |
| Negative-stain TEM | 3D shape at ~1–2 nm; fast | stain artefacts; flattening |
| Cryo-EM | 3D structure to sub-nanometre with averaging | requires high yield and homogeneity |
| DNA-PAINT / super-resolution | which addressable sites are occupied | the DNA structure itself |
| Bulk fluorescence / FRET | distance changes in a designed pair | global correctness |

Yield reported from a gel is the fraction of scaffold in the monomer band, which is an upper bound on the fraction of structures that are correct: a structure with a missing staple or a locally misfolded region runs in the same band. Claims about structure correctness require imaging, and claims about the fraction of sites that are functional require site-resolved measurement such as DNA-PAINT.
