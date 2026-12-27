# Chapter 338 - Bottom-Up Synthetic Cells

- [The programme](#the-programme)
- [Compartments](#compartments)
- [Fabrication](#fabrication)
- [Encapsulated expression](#encapsulated-expression)
- [Permeability and transport](#permeability-and-transport)
- [Energy](#energy)
- [Membrane growth](#membrane-growth)
- [What the compartment buys](#what-the-compartment-buys)

## The programme

Build a cell from defined components rather than minimize an existing one (Ch. 340). The target is a compartment that contains a genome, expresses it, maintains itself, grows and divides. The value of the approach is epistemic: every component is known, so any observed behaviour is attributable, and the list of what has to be added to reach a given capability is explicit.

The functional decomposition the field works with:

| Function | Minimum realization | Status |
|---|---|---|
| Compartment | lipid or polymer vesicle | routine |
| Information | plasmid or linear DNA | routine |
| Expression | encapsulated PURE or TXTL | routine |
| Energy | supplied substrate, or an encoded ATP-generating module | partial |
| Transport / permeability | pores (α-hemolysin), or engineered transporters | partial |
| Membrane growth | lipid synthesis, or fusion with supplied vesicles | demonstrated by several routes |
| Division | mechanical, osmotic, protein crowding, or encoded machinery | partial; see Ch. 339 |
| DNA replication | Phi29 rolling-circle, or a reconstituted replisome | demonstrated |
| Inheritance / segregation | none established | the clearest gap |
| Self-sustained metabolism | ribosome synthesis absent | not achieved |

## Compartments

**Lipid vesicles.** Phospholipid bilayers, most often POPC or *E. coli* polar lipid extract with cholesterol or DOPG for stability and charge. The membrane is the closest analogue of a real cell's, supports membrane-protein insertion, and is deformable enough to divide. It is also fragile, permeable to small hydrophobic molecules, and sensitive to the osmotic and ionic conditions a PURE reaction needs.

**Polymersomes.** Amphiphilic block copolymers (PEG-*b*-PBD, PMOXA-*b*-PDMS-*b*-PMOXA) self-assemble into vesicles with a thicker, tougher membrane. Advantages: mechanical and chemical robustness, tunable thickness and permeability, long shelf life. Disadvantages: membrane proteins insert poorly into a thick synthetic membrane, and the membrane does not divide the way a lipid bilayer does.

**Hybrids.** Polymer–lipid hybrid membranes aim to combine the robustness of the polymer with the protein-compatibility and deformability of the lipid, and have been built specifically for durability in biosensing applications (bioRxiv 10.64898/2026.12.04.771507), where a compartment must survive handling rather than divide.

**Coacervates and condensates.** Membraneless compartments formed by liquid–liquid phase separation. They concentrate solutes strongly and exchange freely with the surroundings, which makes them useful as internal organelles rather than as the outer boundary. DNA condensates have been used as organelles for spatially regulated gene expression and protein targeting inside synthetic cells (bioRxiv 10.64898/2026.05.27.728287), supplying the internal spatial organization that a well-mixed vesicle lacks.

## Fabrication

| Method | Size control | Encapsulation efficiency | Throughput | Polydispersity |
|---|---|---|---|---|
| Lipid film rehydration (swelling) | poor | low | high | very broad |
| Electroformation | moderate | low | moderate | moderate |
| Inverted emulsion transfer | moderate | high | moderate | broad |
| Droplet microfluidics (double emulsion) | excellent | near-quantitative | high | narrow |
| Octanol-assisted liposome assembly (OLA) | excellent | high | high | narrow |
| cDICE (continuous droplet interface crossing encapsulation) | good | high | high | moderate |

Microfluidic methods dominate quantitative work for one reason: they give a narrow size distribution with controlled contents. Since reaction behaviour depends on volume (molecule number) and on surface-to-volume ratio, a polydisperse population cannot be modelled, only described. Microfluidic fabrication of polymersomes in particular is what made them usable as reactors rather than as containers.

Residual oil from emulsion-based methods is the characteristic artefact: octanol or other solvent retained in the bilayer alters membrane properties and protein insertion, and OLA was designed specifically to expel it as a visible droplet.

```python
import numpy as np

def encapsulation_statistics(diameter_um, species_conc_nM, n_species=1):
    """Molecule number and Poisson statistics for a vesicle of given size."""
    AVOGADRO = 6.02214076e23
    r = diameter_um * 1e-6 / 2.0
    volume_L = (4.0 / 3.0) * np.pi * r ** 3 * 1e3
    mean_n = species_conc_nM * 1e-9 * volume_L * AVOGADRO
    p_zero = np.exp(-mean_n)
    cv = 1.0 / np.sqrt(mean_n) if mean_n > 0 else np.inf
    # probability a vesicle contains at least one of every species
    p_complete = (1 - p_zero) ** n_species
    sa_to_vol = 3.0 / r * 1e-6                      # per metre
    return dict(volume_fL=volume_L * 1e15, mean_molecules=float(mean_n),
                p_empty=float(p_zero), poisson_cv=float(cv),
                p_all_species_present=float(p_complete),
                surface_to_volume_per_um=float(3.0 / (diameter_um / 2.0)))

for d in (0.5, 1.0, 5.0, 20.0):
    s = encapsulation_statistics(d, species_conc_nM=1.0, n_species=7)
    print(f"d={d:5.1f} um  V={s['volume_fL']:8.3f} fL  "
          f"<n>={s['mean_molecules']:9.1f}  P(empty)={s['p_empty']:.3f}  "
          f"P(all 7 present)={s['p_all_species_present']:.3f}")
```

The `p_all_species_present` column is the quantitative statement of why multi-plasmid synthetic cells are hard: with seven plasmids at low copy, the fraction of vesicles containing all of them falls steeply with decreasing size, and vesicles missing one plasmid are not partially functional but non-functional for the pathway that plasmid encodes.

## Encapsulated expression

PURE is the standard interior (Ch. 335) because its composition is known and it lacks the nucleases and proteases that degrade a sealed reaction's contents with no means of replacement. Encapsulated PURE expresses protein for hours and then stops, limited by energy and by accumulation of inorganic phosphate, with no route to resupply unless the membrane is made permeable.

Expression in a vesicle differs from bulk in ways the encapsulation statistics above predict and that measurement confirms: wide vesicle-to-vesicle variation, a substantial non-expressing fraction, and a dependence of per-vesicle yield on vesicle size that is not simply proportional to volume because membrane adsorption scales with surface area.

Membrane proteins are a special case: expressing them inside a vesicle allows co-translational insertion into the surrounding bilayer, which is the only way to install a membrane protein in a sealed compartment. Efficiency is low and orientation is uncontrolled. On-bead reconstitution approaches that express membrane proteins onto lipid-bilayer-coated beads (bioRxiv 10.64898/2026.08.26.747166) address the throughput problem for characterizing which membrane proteins insert at all, which is the prerequisite for choosing one for a synthetic cell.

## Permeability and transport

A sealed vesicle starves. Three ways to open it:

**Pores.** α-Hemolysin (αHL) forms a heptameric β-barrel with a ~1.4 nm lumen passing molecules up to ~3 kDa — nucleotides, amino acids, ions — while retaining proteins and DNA. It inserts from the outside spontaneously or is expressed inside and inserts co-translationally. It is the standard solution and the reason most feeding schemes work. Its cost is that selectivity is only by size: everything small enters and leaves, so no gradient can be maintained.

**Mechanosensitive channels.** MscL opens under membrane tension, giving osmotically gated, reversible permeability. Useful for controlled release and for osmotic protection.

**Specific transporters.** An ABC transporter or a secondary active transporter gives selectivity and, with an energy source, directionality. Reconstitution is difficult and the number successfully installed in synthetic cells is small, which is why selective permeability remains a partial capability.

The trade-off is fundamental rather than technical: a compartment permeable enough to be fed is permeable enough to lose its gradients, and selectivity requires specific transporters that must themselves be made and inserted.

## Energy

Supplying ATP in the lumen is a batch solution. Two routes to generating it:

**Light-driven.** Bacteriorhodopsin or proteorhodopsin pumps protons across the bilayer under illumination; F₀F₁-ATP synthase reconstituted in the same membrane uses the resulting gradient to make ATP. This is a complete, minimal, light-powered energy module and it has been coupled to downstream protein production, so that illumination drives expression inside the compartment. Constraints: both proteins must be inserted with correct and *opposed* orientation for the circuit to close, insertion efficiency and orientation are poorly controlled, and the achievable ATP flux is low relative to translation's demand.

**Substrate-level.** Encapsulating glycolytic enzymes or an acetate kinase regeneration system turns a supplied substrate into ATP without a membrane gradient. Simpler to assemble, and limited by substrate supply through the pores.

Coupling metabolism to expression is the harder version of this problem: programming metabolic dependency so that metabolic activity *controls* gene expression, rather than merely supplying it, has been pursued explicitly under resource scarcity (bioRxiv 10.64898/2026.07.01.735941), and is what would make a synthetic cell responsive to its own metabolic state rather than only powered by it.

## Membrane growth

Three demonstrated routes:

1. **Fusion with supplied vesicles.** Display a binding element on the synthetic cell's surface that captures externally supplied "feeder" vesicles and triggers fusion, delivering both membrane and lumen contents. This is the mechanism behind the most complete growth-and-division cycles reported (Ch. 339).
2. **Encoded lipid synthesis.** Express the enzymes of phospholipid biosynthesis inside the vesicle so that supplied precursors are converted into membrane lipid in situ. Phospholipid vesicles operating integrated DNA self-replication together with membrane biosynthesis have been engineered (bioRxiv 10.1101/2025.01.14.632951), which is the architecture in which growth is genetically encoded rather than supplied.
3. **Catalytic surface chemistry.** Vesicle-surface-templated catalytic polymers driving differential growth in minimal cell variants (arXiv:2608.18425) achieve growth by non-biological chemistry on the membrane, which is relevant to origins-of-life questions and to robustness, since it does not depend on protein machinery.

Growth alone is not division: a vesicle that accumulates membrane faster than volume becomes elongated or budded but does not separate without a mechanism that completes scission.

## What the compartment buys

Encapsulation is often presented as a step toward life. Its concrete experimental value is narrower and more immediate:

- **Individuation.** A population of vesicles is a population of independent experiments, so variation becomes measurable and selection becomes possible (Ch. 339).
- **Concentration.** Femtolitre volumes raise the effective concentration of a single DNA molecule into the nanomolar range, so single-template reactions proceed.
- **Spatial structure.** Gradients, localized reactions, and organelles become representable (Ch. 327).
- **Retention.** Products stay with their template, which is the requirement for any selection that links genotype to phenotype.

The last is the one that matters most for the field's stated goal, because a compartment that keeps a genome with the proteins it encodes is the minimum structure on which Darwinian evolution can act — and evolution, not any single capability, is the criterion by which Ch. 341 proposes a synthetic cell be judged.
