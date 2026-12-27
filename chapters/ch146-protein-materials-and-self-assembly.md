# Chapter 146 - Protein Materials and Self-Assembly

- [Proteins as structural components](#proteins-as-structural-components)
- [Symmetry as the design primitive](#symmetry-as-the-design-primitive)
- [Beyond strict symmetry](#beyond-strict-symmetry)
- [Nucleating and templating inorganic materials](#nucleating-and-templating-inorganic-materials)
- [Applications](#applications)
- [What limits this field](#what-limits-this-field)

## Proteins as structural components

The designs of Ch. 137-144 are catalysts and binders — proteins whose function is a chemical or recognition event at one site. A designed protein material is different: its function is its architecture. A nanocage encapsulates cargo because it is a closed shell; a filament transmits force because it is a polymer; a crystal is a porous framework because of its lattice. The design objective is geometry at a scale two to four orders of magnitude above a single domain.

This is the application domain where computational design has been most consistently successful, for a structural reason. An assembly's architecture is determined by the symmetry of its interfaces and the geometry of its subunits, both of which are exactly what design methods control. No chemistry has to be invented.

## Symmetry as the design primitive

A finite assembly of identical subunits with no free ends must have point-group symmetry. The accessible groups and their subunit counts:

| Symmetry | Subunits | Architecture |
|---|---|---|
| C$_n$ | $n$ | Cyclic ring |
| D$_n$ | $2n$ | Dihedral, two stacked rings |
| T (tetrahedral) | 12 | Closed polyhedron |
| O (octahedral) | 24 | Closed polyhedron |
| I (icosahedral) | 60 | Closed polyhedron, virus-like |

Designing an assembly means designing one subunit plus one or two interfaces such that applying the symmetry operators produces the target architecture with no clashes and no free valencies. The subunit count follows from the group, which is why a 60-subunit icosahedron requires only one designed protein and one or two designed interfaces.

Two construction strategies. **Fusion** rigidly joins an oligomeric building block of one symmetry to another through a continuous helix, so that the two symmetry axes combine into the target group; machine learning now supplements the helical-fusion approach for protein cages (bioRxiv 10.64898/2026.05.27.727936). **Interface design** takes two oligomers with compatible symmetry axes and designs a new interface between them, which is the two-component strategy and is the dominant one for vaccines because the two components can be expressed separately and assembled in vitro with antigen already fused.

RFdiffusion's symmetric generation imposes the symmetry on the noisy structure at every reverse step so the denoiser only sees symmetric input (Ch. 137), producing cyclic, dihedral, tetrahedral, octahedral and icosahedral assemblies without symmetric training data — of 608 designs tested by SEC, at least 87 matched the intended oligomeric state at 95% confidence and 126 at 99%, with negative-stain EM support for a C3 trimer, expanded TIM-like barrels at C6 and C8, a cryo-EM-confirmed D4 assembly, and a 15 nm icosahedron. ProteinMPNN's tied positions enforce identical sequence across symmetry-related copies (Ch. 132), with 88% of 18 C5/C6 designs soluble and 27.7% in the correct oligomeric state against 0 of 10 for Rosetta, and 13 of 76 sequences across 27 tetrahedral backbones assembling at the expected ~1 MDa with one crystal structure matching at 1.2 Å C$\alpha$ RMSD over two subunits.

```python
import numpy as np
from itertools import product

def point_group_operators(group: str, n: int = 3):
    """Rotation matrices for the common design symmetries. Applying these to one
    designed subunit generates the assembly; the design problem is the interface
    between a subunit and its symmetry mates."""
    def Rz(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    def Rx(a):
        c, s = np.cos(a), np.sin(a)
        return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])
    if group == "C":
        return [Rz(2 * np.pi * k / n) for k in range(n)]
    if group == "D":
        return [Rz(2 * np.pi * k / n) @ f
                for k in range(n) for f in (np.eye(3), Rx(np.pi))]
    if group == "T":                      # tetrahedral: 12 rotations
        ops = []
        for sx, sy, sz in product((1, -1), repeat=3):
            if sx * sy * sz != 1:
                continue
            D = np.diag([sx, sy, sz]).astype(float)
            for P in ([0, 1, 2], [1, 2, 0], [2, 0, 1]):
                ops.append(D @ np.eye(3)[P])
        return ops
    raise ValueError(group)

def clash_count(subunit_xyz, ops, cutoff=3.0):
    """Symmetry mates must not clash. This is the first filter on any symmetric
    design and it eliminates most candidate interfaces before any scoring."""
    n = 0
    for R in ops[1:]:
        mate = subunit_xyz @ R.T
        d = np.linalg.norm(subunit_xyz[:, None] - mate[None], axis=-1)
        n += int((d < cutoff).sum())
    return n
```

## Beyond strict symmetry

Point-group symmetry is restrictive: it forces every subunit into an identical environment, so a cage cannot present two different things on two different faces, and an assembly cannot have a defined size that is not dictated by its group.

Three lines of work relax this.

**Bifaceted nanomaterials** (bioRxiv 2024.10.18.619149) break strict point-group symmetry so that distinct surfaces can carry distinct functions — one face for cargo binding, the other for cell targeting.

**Multi-component filaments** (bioRxiv 2025.03.26.645066) with two or three distinct structural components assemble inducibly, so polymerisation is triggered rather than constitutive. Induction is what makes a filament useful as a sensor or an actuator rather than as a static polymer, and it requires designing two states and the transition between them, which is the same multistate problem as allosteric enzyme design (Ch. 141).

**Bond-centric modular design** (bioRxiv 2024.10.11.617872) abstracts assembly design by analogy to chemical valency: define building blocks with a small number of designed "bonds" of defined geometry, and compose architectures from them, so a new architecture requires a new composition rather than a new design campaign.

**Multistate assemblies** (bioRxiv 10.64898/2026.10.26.762030) depart from strict geometric symmetry in the way evolved assemblies do — multiple weak interfaces that package cargo, facilitate metabolism or direct movement — and designing them requires generating and discriminating among alternative assembly states rather than a single target.

**Genetically programmable morphology and size** (bioRxiv 2025.07.24.666636) is the furthest extension: self-assembling materials whose shape and dimensions are set by sequence, giving control over hierarchical structure from the nanoscale upward.

## Nucleating and templating inorganic materials

A designed protein interface can control where, in what orientation and in which polymorph an inorganic crystal forms. Coupled design and screening (bioRxiv 2024.06.24.600095) has identified interfaces that guide mineralisation of specific metal oxides, including technologically relevant materials with no natural protein template. For metal carbonates, de novo design controls phase, form and function (bioRxiv 10.64898/2026.06.10.730916) — which polymorph crystallises (calcite versus vaginia versus aragonite for CaCO$_3$), its morphology, and the resulting material's properties.

Programmable mesoporous protein crystal frameworks (bioRxiv 10.64898/2026.08.25.747085) apply the same logic to the protein lattice itself, replacing empirical crystallisation with designed three-dimensional crystals whose pore structure is specified — a protein analogue of a metal-organic framework, with the pore chemistry set by designed side chains.

This is the clearest case of protein design producing something outside biology's own repertoire. Natural biomineralisation templates a handful of minerals; designed interfaces can in principle template any crystal whose surface chemistry a protein interface can complement.

## Applications

**Vaccines.** Multivalent antigen display on a nanoparticle elicits stronger B-cell responses than monomeric antigen, through avidity-driven B-cell receptor crosslinking. The two-component architecture is the standard platform because antigen is fused to one component and the assembly occurs in vitro. mRNA-launched protein nanoparticles (bioRxiv 10.64898/2026.12.16.774315) extend this by encoding the nanoparticle rather than manufacturing it, with reported superior B-cell activation and protection against viral disease relative to monomeric or small oligomeric forms (Ch. 401).

**Cryo-EM scaffolds.** A small protein is hard to solve by single-particle cryo-EM because it provides too little signal for alignment. Rigidly fusing it to a large designed cage through a designed helical binder, stabilised by disulfide bonds, makes it tractable (bioRxiv 10.64898/2026.11.26.769080) — a generalisable strategy and an inversion of the usual direction, where structural biology serves design.

**Delivery and encapsulation.** Cages encapsulate nucleic acid, enzymes or nanoparticles. Cooperative self-assembly of nanoparticle-encapsulating hybrid cages (bioRxiv 10.64898/2026.01.21.700743) shows the assembly can be templated by its cargo rather than merely containing it.

**Compartmentalisation.** Bacterial microcompartment shell proteins can be engineered by charged mutations to control self-assembly (bioRxiv 10.64898/2026.01.29.702620), and SpyTag-mediated assembly of microcompartment trimers produces macroscopic layered materials (bioRxiv 10.64898/2026.04.06.716716) that retain function outside aqueous environments — one of the few routes from nanoscale protein design to a bulk material.

## What limits this field

**Yield and fidelity.** The measured correct-assembly rates above — 87-126 of 608, 13 of 76, 27.7% of 18 — mean most designs with correct symmetry in silico do not assemble correctly. Off-target states (dimers, aggregates, wrong-sized cages) dominate the failures, and no current in-silico metric predicts which designs will land in the intended state.

**Assembly kinetics are not modelled.** Design optimises the thermodynamic end state. Whether a 60-subunit cage assembles through productive intermediates or kinetically traps in partial shells is determined by the pathway, which no design method represents. This is the assembly analogue of the folding-pathway problem and the main reason in-silico-to-wet-lab attrition is high.

**Mechanical properties are not designed.** A filament's stiffness, a cage's rupture pressure and a crystal's elastic moduli emerge from the design rather than being specified. Designing a protein material to a mechanical specification remains out of reach, and it is what "protein as structural material" would require.
