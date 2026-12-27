# Chapter 323 - Design Tools and Simulation

- [The tool stack](#the-tool-stack)
- [caDNAno and scadnano](#cadnano-and-scadnano)
- [Automated wireframe and polyhedral design](#automated-wireframe-and-polyhedral-design)
- [Coarse-grained simulation with oxDNA](#coarse-grained-simulation-with-oxdna)
- [Faster structure prediction](#faster-structure-prediction)
- [Thermodynamic validation and yield](#thermodynamic-validation-and-yield)

## The tool stack

| Layer | Tools | Input | Output |
|---|---|---|---|
| Lattice design (manual) | caDNAno, scadnano | helix layout, scaffold path drawn by hand | staple sequences, JSON design |
| Wireframe (automated) | DAEDALUS, PERDIX, TALOS, METIS, ATHENA, vHelix, NanoFrame | polyhedral mesh or 2D graph | scaffold route + staples |
| Curved and freeform | AutoMod, hollowframe generators | target curvature or mechanical spec | base-pair insertions/deletions, staples |
| Megastructures | crisscross slat design frameworks | slat architecture | thousands of orthogonal handles |
| Sequence design | NUPACK design, OrthoSeq-class workflows | domain-level specification | sequences meeting thermodynamic constraints |
| Structure prediction | oxDNA/oxDNA2/oxDNA3, mrDNA, CanDo, UC3B, SNUPI | design file | predicted 3D conformation, fluctuations |
| Reverse engineering | design-recovery tools | staple and scaffold sequence lists | editable design file |
| Web platforms | Foldnano and similar | design in browser | hosted design + visualization |

Two structural facts about this stack. First, design and simulation use different file conventions, so the practical pipeline depends on converters (`tacoxDNA` and equivalents) between caDNAno/scadnano JSON, oxDNA configuration/topology pairs, and PDB. Second, the majority of published structures are distributed only as staple and scaffold sequence lists, which is why reverse-engineering a design file from sequence lists is a tool category at all.

## caDNAno and scadnano

caDNAno presents helices as rows on a square or honeycomb lattice and lets the designer draw the scaffold path and staple breaks directly, enforcing lattice-consistent crossover positions. It encodes exactly the lattice routing model of Ch. 322 and nothing else: it cannot represent wireframe vertices, and it does not predict anything.

scadnano re-implements the same abstraction with a scripting API, which matters because origami design is overwhelmingly parametric — the same motif repeated with varying dimensions — and a GUI makes parametric design expensive.

```python
import scadnano as sc

def origami_rectangle(n_helices=24, bases_per_helix=448, scaffold_nt=7249):
    """Flat square-lattice rectangle with a boustrophedon scaffold route."""
    helices = [sc.Helix(max_offset=bases_per_helix) for _ in range(n_helices)]
    design = sc.Design(helices=helices, grid=sc.square)

    # Scaffold: alternate direction on successive helices
    domains = []
    for h in range(n_helices):
        forward = (h % 2 == 0)
        domains.append(sc.Domain(helix=h, forward=forward,
                                 start=0, end=bases_per_helix))
    scaffold = sc.Strand(domains=domains, is_scaffold=True)
    design.add_strand(scaffold)

    used = n_helices * bases_per_helix
    if used > scaffold_nt:
        raise ValueError(f"route needs {used} nt, scaffold has {scaffold_nt}")

    # Staples: 32-nt strands spanning two helices with one crossover at 16 nt
    for h in range(0, n_helices - 1):
        for start in range(0, bases_per_helix - 16, 32):
            forward = (h % 2 == 1)
            st = sc.Strand(domains=[
                sc.Domain(helix=h, forward=forward, start=start, end=start + 16),
                sc.Domain(helix=h + 1, forward=not forward,
                          start=start, end=start + 16),
            ])
            design.add_strand(st)

    design.assign_m13_to_scaffold()
    return design
```

The `used > scaffold_nt` check is the constraint that governs lattice design: the scaffold's length is a fixed budget, and helix count times helix length cannot exceed it. Designing a larger structure means a longer scaffold (8,064 nt variants, concatenated or synthetic scaffolds) or multi-scaffold assembly, not a cleverer route.

## Automated wireframe and polyhedral design

Automated tools take a mesh and emit a complete design. The pipeline they implement: compute a spanning tree of the mesh, route the scaffold as an Eulerian circuit over the doubled edges (Ch. 322), assign edge lengths to the nearest valid multiple of a half-turn, construct vertex staples that bridge the duplexes meeting at each vertex with the correct crossover geometry, and construct edge staples that span the duplex.

The design decisions that distinguish them:

- **Edge cross-section.** Single duplex per edge (PERDIX-class, 2D; DAEDALUS-class, 3D) gives minimal DNA use and maximum flexibility. Two-duplex (TALOS-class) and six-helix-bundle edges give rigidity at proportionally higher scaffold cost.
- **Vertex design.** The number of duplexes meeting at a vertex and their angular arrangement determine whether the vertex is a rigid corner or a flexible joint. Open vertices give flexibility; bridged vertices with crossovers between adjacent edges give defined angles.
- **Mesh class accepted.** Convex polyhedra only, versus arbitrary genus, versus non-manifold meshes.

The generic advantage over lattice designs is folding at physiological Mg²⁺ and in lower-salt buffers, because wireframe structures have far less electrostatic strain from close-packed helices. That is the property that makes them the candidates for biological and therapeutic application (Ch. 327).

## Coarse-grained simulation with oxDNA

oxDNA represents each nucleotide as a rigid body with three interaction sites (backbone, stacking, hydrogen bonding) and an anisotropic potential with terms for backbone connectivity, excluded volume, hydrogen bonding, stacking, cross-stacking and coaxial stacking, parameterized against duplex thermodynamics and mechanics. Its value for nanotechnology: it is the cheapest model that reproduces hybridization *and* the mechanics of a duplex, so it can simulate both structure and strand displacement (Ch. 324).

Successive versions changed what can be asked:

- **oxDNA1** reproduces duplex thermodynamics and persistence length at a fixed salt concentration, with averaged (sequence-independent) base pairing available.
- **oxDNA2** adds explicit Debye–Hückel electrostatics so ionic strength is a parameter, and corrects the major/minor groove asymmetry — both necessary for origami, where Mg²⁺ dependence and groove geometry set the structure.
- **oxDNA3** (Grabow et al., arXiv:2612.17236) introduces sequence-dependent curvature and elasticity, so intrinsic bending and local stiffness variation encoded by sequence are represented rather than averaged away. This matters specifically for designs whose geometry depends on sequence-encoded curvature and for predicting shape deviations that earlier versions attribute to design error.

A representative workflow:

```bash
# Convert a caDNAno design to oxDNA topology/configuration
python tacoxDNA/src/cadnano_oxDNA.py -q DNA design.json

# Relax: energy minimization, then a short MD run with a large thermostat
oxDNA input_relax      # min.dat -> relaxed configuration
oxDNA input_md         # production

# Analyse
oat output_bonds -v trajectory.dat input_md   # base-pair occupancy
oat mean -p 8 trajectory.dat                  # mean structure
oat deviations -r mean.dat trajectory.dat     # per-nucleotide RMSF
```

```python
# Programmatic analysis of base-pair fidelity along a trajectory
import numpy as np
from oxDNA_analysis_tools.UTILS.RyeReader import describe, get_confs

def designed_pair_occupancy(top_path, traj_path, designed_pairs, n_confs=None):
    """Fraction of frames in which each designed base pair is formed.

    designed_pairs: list of (i, j) nucleotide index pairs from the design file.
    """
    top_info, traj_info = describe(top_path, traj_path)
    n = n_confs or traj_info.nconfs
    confs = get_confs(top_info, traj_info, 0, n)
    counts = {p: 0 for p in designed_pairs}
    for conf in confs:
        pos = conf.positions
        for (i, j) in designed_pairs:
            # hydrogen-bonding site separation; oxDNA units, 1 unit = 0.8518 nm
            d = np.linalg.norm(pos[i] - pos[j])
            if d < 0.8:
                counts[(i, j)] += 1
    return {p: c / n for p, c in counts.items()}

def report_weak_regions(occupancy, threshold=0.5):
    weak = {p: v for p, v in occupancy.items() if v < threshold}
    return sorted(weak.items(), key=lambda kv: kv[1])
```

`report_weak_regions` is the diagnostic that turns a simulation into a design revision: positions whose designed pair is formed in fewer than half the frames are where the structure is strained or where a staple is too short, and they are where to add a crossover or lengthen a binding domain.

**Cost.** A 7 kb origami is ~15,000 nucleotides, so ~15,000 rigid bodies. Equilibrium structure and fluctuation analysis is tractable on a single GPU in hours to days. Folding *pathways* are not: the folding transition takes seconds to hours experimentally, which is many orders of magnitude beyond reachable simulation time even coarse-grained. Simulations of folding therefore either start from a near-folded state, use enhanced sampling (umbrella sampling, forward flux, metadynamics on a designed order parameter), or simulate a reduced representative subsystem.

## Faster structure prediction

Because oxDNA is too slow for iterative design, a second class of methods predicts equilibrium shape without sampling:

- **CanDo** treats each duplex as a finite-element beam with experimentally derived stretching, bending and torsional stiffness, and solves for the mechanical ground state plus thermal fluctuations. It gives a shape and a flexibility map in minutes.
- **mrDNA** uses a multi-resolution coarse-graining that relaxes at low resolution then refines, bridging to oxDNA- or atomistic-level detail.
- **SNUPI** and staged energy-minimization approaches (UC3B, bioRxiv 10.64898/2026.12.14.773481) similarly aim at rapid shape prediction for iterative design, reporting predicted conformation fast enough that shape becomes a quantity the designer can optimize against rather than check after the fact.

The division of labour that works in practice: a fast elastic model during design iteration, oxDNA for the final design and for anything involving hybridization or dynamics, and cryo-EM for ground truth.

## Thermodynamic validation and yield

Design-to-yield prediction remains the weakest link. The quantities a designer wants — will this fold, at what yield, under what anneal — depend on the folding pathway, not only on the folded state's free energy, and the pathway involves cooperative multi-staple binding that no tractable model captures.

What can be computed and is worth computing:

```python
def folding_diagnostics(staples, scaffold, na_mM=0, mg_mM=12.5):
    """Per-staple diagnostics predictive of folding problems."""
    import RNA
    out = []
    for name, seq in staples.items():
        dg_self = RNA.fold(seq.replace("T", "U"))[1]
        # effective Na+ from Mg2+ (Owczarzy-type conversion used for screening)
        na_eff = na_mM + 120.0 * (mg_mM ** 0.5)
        gc = (seq.count("G") + seq.count("C")) / len(seq)
        tm = 81.5 + 16.6 * np.log10(na_eff / 1000.0) + 41.0 * gc - 500.0 / len(seq)
        domains = seq_domains(name)                # from the design file
        out.append(dict(staple=name, length=len(seq), tm_est=round(tm, 1),
                        self_dg=round(dg_self, 2),
                        shortest_domain=min(len(d) for d in domains),
                        flag_short_domain=min(len(d) for d in domains) < 8,
                        flag_self_structure=dg_self < -4.0))
    return out
```

The two flags it raises are the two staple-level causes of poor yield that are fixable by redesign: a binding domain too short to stay bound at the folding temperature, and a staple with enough self-structure to compete with its intended target. Everything else about yield — Mg²⁺ optimum, anneal ramp, aggregation at high concentration — is determined empirically, by a Mg²⁺-versus-temperature screen read on a gel.

Machine-learned predictors are beginning to address adjacent quantities that have enough training data: predicting origami stability in physiological media from design and sequence features (bioRxiv 10.1101/2025.07.18.665506), for example, where the measured endpoint is degradation rather than folding and datasets exist across many designs. Design-to-yield itself has no comparable dataset, because yield is reported inconsistently and usually only for successful designs.
