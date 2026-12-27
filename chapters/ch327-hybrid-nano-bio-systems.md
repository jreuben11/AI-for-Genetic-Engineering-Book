# Chapter 327 - Hybrid Nano-Bio Systems

- [Nanostructures as spatial organizers](#nanostructures-as-spatial-organizers)
- [Templated enzyme assembly](#templated-enzyme-assembly)
- [Nanodevices and sensors](#nanodevices-and-sensors)
- [Delivery vehicles](#delivery-vehicles)
- [Interfaces to membranes and synthetic cells](#interfaces-to-membranes-and-synthetic-cells)
- [What hybrid systems are good for](#what-hybrid-systems-are-good-for)

## Nanostructures as spatial organizers

A DNA origami (Ch. 322) is an addressable breadboard with ~6 nm site pitch and ~1–2 nm positional precision. Its use in hybrid systems is to impose a defined spatial arrangement on components that have no inherent spatial relationship — proteins, nanoparticles, fluorophores, membrane channels — and to use that arrangement as the experimental variable.

The attachment chemistries, with their trade-offs:

| Linkage | Mechanism | Precision | Limitations |
|---|---|---|---|
| DNA handle + oligo-conjugated protein | staple extension hybridizes to an oligo covalently attached to the protein | highest; one site, one protein | requires conjugation chemistry; conjugation is heterogeneous |
| Biotin–streptavidin | biotinylated staple binds tetrameric streptavidin | high | streptavidin is tetravalent, so stoichiometry is uncontrolled |
| SNAP/CLIP/HaloTag | self-labelling tag reacts with a benzylguanine/chloroalkane-oligo | high; genetically encoded, 1:1 | adds a 20–30 kDa tag |
| Aptamer | designed aptamer in the staple binds the target | moderate; no modification of the target | aptamers exist for few targets; affinity is modest |
| Nickel–histidine | His-tagged protein binds a NTA-modified staple | moderate | reversible; competes with buffer components |
| Click chemistry | azide–alkyne on staple and target | high | requires modified residues on the target |

Residual stoichiometric heterogeneity is the quantity that matters for any measurement on these systems: a nominally two-protein assembly is in practice a mixture of zero-, one- and two-protein structures, and the fraction correctly occupied must be measured per site (DNA-PAINT, or single-molecule colocalization) rather than assumed.

## Templated enzyme assembly

The canonical experiment: place two sequential enzymes of a pathway at a controlled separation on an origami and measure the cascade rate as a function of distance. The reported result across several systems is an enhancement at short separations that falls off over tens of nanometres.

The mechanistic interpretation is contested and the distinction matters for design. Three candidate explanations:

1. **Substrate channelling.** The intermediate diffuses directly from enzyme 1 to enzyme 2 without equilibrating with bulk solution. For a freely diffusing small-molecule intermediate in aqueous solution this is implausible on distance grounds: diffusion is fast, and a molecule released into a hemisphere at 10 nm equilibrates with bulk far faster than the enzyme's turnover. Genuine channelling requires a physical tunnel or an electrostatic track.
2. **Local environment.** The origami's dense negative charge creates a high local concentration of cations and a locally altered pH and hydration shell. Enzymes placed on it experience a different microenvironment from bulk, which can change $k_{\text{cat}}$ or $K_M$ independently of any distance effect. This explanation predicts enhancement that depends on being on the origami at all rather than on inter-enzyme distance, and control experiments separating the two are the ones to demand.
3. **Protein-bridged intermediate transfer.** A swinging-arm cofactor or a bound intermediate transferred by direct protein–protein contact. This is distance-dependent in the right way but requires the proteins to touch, which is a few nanometres, not tens.

The design-relevant conclusion: treat distance-dependent cascade enhancement as an empirical finding specific to the system, measure the on-origami/off-origami control, and do not design a metabolic pathway on the assumption that proximity alone delivers channelling. Ch. 247's mechanistic treatment of enzyme kinetics and Part LVI's metabolic engineering address the pathway-flux question directly.

## Nanodevices and sensors

**Logic-gated containers.** A hollow origami barrel or box with a lid held shut by duplex locks, each lock opened by toehold-mediated strand displacement (Ch. 324) or by an aptamer releasing its complement on target binding. Binding of the right combination of targets opens the container and exposes its cargo. The logic is in the lock set: two locks that must both open is an AND, two independent mechanisms either of which opens the lid is an OR.

**Force and conformation sensors.** A DNA origami with a designed flexible hinge, with a FRET pair across the hinge, reports the angle. Calibrated against the structure's known mechanics, this measures piconewton-scale forces — applied by a molecular motor, a receptor–ligand bond, or a membrane — with the structure acting as a calibrated spring. The calibration comes from the mechanical models of Ch. 323, which is one of the few places where a design-time simulation is quantitatively load-bearing rather than diagnostic.

**Plasmonic and optical devices.** Gold nanoparticles or fluorophores placed at defined separations produce chiral plasmonic responses, controlled energy transfer, and nanoantennas that enhance single-molecule fluorescence in a defined hotspot. The origami's role is purely geometric, and the precision requirement is tight: plasmonic coupling scales steeply with gap distance, so a 2 nm positional error is a large signal error.

## Delivery vehicles

Using DNA nanostructures as therapeutic carriers requires properties orthogonal to those that make them good breadboards.

| Requirement | Status | Mechanism of failure |
|---|---|---|
| Stability in serum | partial | nuclease digestion; divalent cation depletion unfolds lattice designs |
| Stability at physiological Mg²⁺ | wireframe designs yes, lattice designs poorly | lattice packing needs high Mg²⁺ for charge screening |
| Low immunogenicity | design-dependent | DNA activates innate nucleic acid sensors; the response depends on the design itself |
| Cellular uptake | achievable with targeting ligands | uptake is endocytic; endosomal escape is the bottleneck |
| Cargo release | designable | requires a trigger present at the target |
| Scalable production | scaffold is phage-derived; staples are synthetic | cost per dose at therapeutic scale |

Three facts shape current work. Lattice origami requires 10–20 mM Mg²⁺, far above the ~1 mM free Mg²⁺ of physiological fluid, so it partially unfolds in the body; wireframe designs fold and remain stable at much lower Mg²⁺, which is the primary reason for the shift to mesh-based design (Ch. 323). Nuclease resistance is addressed by oligolysine–PEG coating, by lipid bilayer encapsulation, or by backbone modification, each of which changes the surface chemistry the designer was using for targeting. And immunostimulatory activity is not a fixed property of DNA: it depends on the origami's design, so the shape and staple architecture are variables that modulate innate immune activation rather than constants to be worked around — which makes immunogenicity something to design for, and something that must be measured per structure.

Machine-learned predictors of origami stability in physiological media, trained across many designs with measured degradation, are the practical tool here: stability is the property with enough consistently measured data across designs for a predictor to be trained, unlike folding yield (Ch. 323).

## Interfaces to membranes and synthetic cells

DNA nanostructures interface with lipid membranes through cholesterol, tocopherol or porphyrin anchors on staples, or through designed hydrophobic belts.

**Synthetic membrane channels.** A bundle of duplexes with a hydrophobic belt inserts into a bilayer and conducts ions through its central lumen, with conductance measurable by single-channel electrophysiology. The lumen diameter is designed, so the channel's selectivity and conductance are design parameters rather than evolved properties — but the selectivity achieved is far below that of protein channels, because selectivity in proteins comes from an atomically precise coordination site that a 2 nm-resolution DNA structure cannot reproduce. A designed DNA channel is a hole of specified size; a potassium channel is a chemical filter.

**Membrane shaping.** Origami rings and curved rods anchored to a vesicle impose curvature, which is used to study and to drive membrane deformation, tubulation and fission — the processes a dividing synthetic cell needs (Ch. 339).

**Scaffolding inside compartments.** Encapsulating an origami inside a vesicle together with cell-free expression machinery (Ch. 338) gives a synthetic cell with internal spatial organization: positioned enzymes, a cytoskeleton analogue, or a localized reaction centre. This is the clearest convergence of the two programmes — the nanotechnology supplies the structure that bottom-up synthetic cells otherwise lack, and the compartment supplies the sustained chemistry that a nanostructure otherwise lacks.

```python
def membrane_anchor_design(staple_positions, bilayer_thickness_nm=4.0,
                           anchor="cholesterol", helix_diameter_nm=2.0):
    """Place hydrophobic anchors for membrane insertion of a helix bundle.

    Returns the staples that should carry anchors and the expected
    insertion free energy, which must exceed the electrostatic penalty of
    moving charged backbone into the hydrophobic core.
    """
    dg_anchor = {"cholesterol": -14.0, "tocopherol": -10.0,
                 "porphyrin": -8.0}[anchor]              # kcal/mol, approximate
    belt_positions = [p for p in staple_positions
                      if abs(p["z_nm"]) <= bilayer_thickness_nm / 2]
    n_anchors = len(belt_positions)
    # backbone charge inside the core, from helices crossing the bilayer
    n_helices_crossing = len({p["helix"] for p in belt_positions})
    bp_in_core = n_helices_crossing * (bilayer_thickness_nm / 0.34)
    dg_electrostatic = 0.6 * bp_in_core        # penalty per bp, order of magnitude
    total = n_anchors * dg_anchor + dg_electrostatic
    return dict(anchor_staples=[p["staple"] for p in belt_positions],
                n_anchors=n_anchors, dg_total=round(total, 1),
                inserts=total < -5.0,
                note="increase anchor count or reduce crossing helices"
                     if total >= -5.0 else "")
```

The sign competition in that function is the real design constraint on DNA membrane channels: every duplex crossing the bilayer carries two phosphates per base pair into the hydrophobic core, and the hydrophobic anchors must pay for all of them. This is why DNA channels use narrow bundles rather than wide barrels, and why insertion efficiency is low and heterogeneous.

## What hybrid systems are good for

The honest assessment, by application class:

- **Spatial organization as a research tool** — strong. Nothing else positions multiple distinct molecules at nanometre precision with individual addressability, and the resulting measurements (distance dependence of energy transfer, force on a single bond, receptor clustering thresholds) are not otherwise obtainable.
- **Optical and plasmonic devices** — strong, and the precision requirement matches what origami delivers.
- **Diagnostics** — plausible; the structure contributes multiplexing and signal amplification, and the constraints are those of Ch. 325.
- **Therapeutic delivery** — the hardest. The competition is lipid nanoparticles and conjugates, which are cheaper, more stable and already approved; a DNA nanostructure must justify itself by precision of ligand display or by logic-gated release, and must first solve stability, immunogenicity and manufacturing cost.
- **Enzymatic pathway engineering** — weak on current evidence. Proximity effects are smaller and more environment-dependent than the early reports suggested, and metabolic flux is governed by the considerations of Track E rather than by nanometre positioning.
