# Chapter 348 - Applications of Expanded Chemistry

- [Site-specific conjugation](#site-specific-conjugation)
- [Photo-crosslinking and proximity labelling](#photo-crosslinking-and-proximity-labelling)
- [Photocaged residues and optical control](#photocaged-residues-and-optical-control)
- [Covalent protein design](#covalent-protein-design)
- [Expanded-chemistry enzymes](#expanded-chemistry-enzymes)
- [Therapeutic proteins](#therapeutic-proteins)
- [The transferable constraint](#the-transferable-constraint)

## Site-specific conjugation

The oldest and most used application. A single noncanonical amino acid carrying a bioorthogonal handle at a defined position lets a protein be modified at that position and nowhere else.

The chemistries, with their design trade-offs:

| Handle (on the ncAA) | Partner | Rate constant | Considerations |
|---|---|---|---|
| Azide (e.g. azidohomoalanine, azido-lysine) | strained alkyne (DBCO, BCN) — SPAAC | $10^{-1}$–$1$ M⁻¹s⁻¹ | copper-free; slow; DBCO is hydrophobic and sticky |
| Azide | terminal alkyne + Cu(I) — CuAAC | fast | copper is cytotoxic; unsuitable in live cells |
| Tetrazine | trans-cyclooctene (TCO) — IEDDA | $10^{3}$–$10^{6}$ M⁻¹s⁻¹ | fastest available; TCO isomerizes to the unreactive cis form in serum |
| Cyclopropene | tetrazine | $10$–$10^{3}$ M⁻¹s⁻¹ | small handle, minimal structural perturbation |
| Ketone / aldehyde | hydrazide, aminooxy | slow, needs mildly acidic pH | not bioorthogonal in cells (endogenous carbonyls) |
| Norbornene | tetrazine | moderate | stable; a common compromise |

Rate matters because conjugation competes with dilution and clearance. For labelling a protein in vitro, a slow reaction driven by excess reagent is adequate; for labelling in a living animal at nanomolar concentrations, only the tetrazine–TCO reaction is fast enough.

```python
import numpy as np
from scipy.integrate import solve_ivp

def conjugation_yield(k2, protein_nM, reagent_uM, time_min, clearance_min=None):
    """Second-order conjugation yield, optionally with reagent clearance."""
    P0 = protein_nM * 1e-9
    R0 = reagent_uM * 1e-6
    k_clear = np.log(2) / (clearance_min * 60) if clearance_min else 0.0

    def rhs(t, y):
        P, R, C = y
        v = k2 * P * R
        return [-v, -v - k_clear * R, v]

    sol = solve_ivp(rhs, (0, time_min * 60), [P0, R0, 0.0],
                    method="LSODA", rtol=1e-10, atol=1e-20)
    return dict(conjugated_fraction=float(sol.y[2, -1] / P0),
                reagent_remaining_uM=float(sol.y[1, -1] * 1e6))

for name, k2 in [("SPAAC", 0.5), ("norbornene-tetrazine", 50.0),
                 ("TCO-tetrazine", 3e4)]:
    r = conjugation_yield(k2, protein_nM=10.0, reagent_uM=1.0,
                          time_min=60, clearance_min=20)
    print(f"{name:22s} yield={r['conjugated_fraction']:.3f}")
```

The clearance term is what separates in vitro from in vivo performance: with a 20-minute reagent half-life, slow chemistries never accumulate enough product regardless of incubation time, which is the quantitative reason tetrazine ligation dominates in vivo labelling.

**Antibody–drug conjugates** are the commercial application. Conventional ADCs conjugate to lysines or to reduced cysteines, giving a heterogeneous mixture with a distribution of drug-to-antibody ratios (DAR) and variable conjugation sites, both of which affect pharmacokinetics and therapeutic index. An ncAA at a chosen position gives a homogeneous DAR and a site chosen for stability and for distance from the antigen-binding site. The trade-off is manufacturing: expression of an ncAA-containing antibody requires the expansion machinery in the production cell line, and yields are below those of the unmodified antibody.

## Photo-crosslinking and proximity labelling

**Photo-crosslinkers.** An ncAA bearing a photoactivatable group — p-benzoyl-phenylalanine (pBpa, a benzophenone), p-azido-phenylalanine (pAzF, an aryl azide), or a diazirine-bearing residue — placed at a specific position in a protein crosslinks to whatever is within a few ångströms when irradiated. This captures interactions that are too weak or transient for co-immunoprecipitation, with positional resolution: the crosslink's position in the bait maps the interface.

Design considerations: benzophenones are reversible until they encounter an abstractable hydrogen, so they can be irradiated repeatedly and give higher yields; diazirines generate carbenes that react indiscriminately and quickly, giving less bias but more background; aryl azides form nitrenes that rearrange, reducing efficiency. Crosslinking yields are typically a few percent, so detection requires enrichment and sensitive mass spectrometry.

**Proximity labelling** with genetically encoded ncAAs complements enzyme-based methods (BioID, APEX). The ncAA approach gives nanometre positional specificity from a single site and low yield; the enzymatic approach gives high yield over a labelling radius of tens of nanometres. They answer different questions — which residue contacts what, versus what is in this compartment — and the choice follows from that.

## Photocaged residues and optical control

A photocaged ncAA carries a photolabile protecting group on a functionally essential side chain, so the protein is inactive until illumination removes the cage. Caged lysine, tyrosine, cysteine, serine and aspartate are available.

The properties that make this powerful: the inactivation is complete rather than partial, because a catalytic or binding residue is genuinely blocked; activation is fast (microseconds to milliseconds for photolysis) and spatially addressable to the diffraction limit; and the protein after uncaging is the wild-type protein, not a fusion.

Wavelength selectivity gives multiplexing. Different cages photolyse at different wavelengths, so two caged proteins carrying different cages can be activated independently in the same sample. The *C. elegans* two-ncAA work (Ch. 344) realizes this: photocaged FLP using an engineered *M. alvus* pair activated at both 365 nm and 435 nm, and photocaged Cre using the *M. mazei* NPY pair activating at 365 nm with no activation at 435 nm, so wavelength selected which of two recombinases — and therefore which of two target genes — switched on. The asymmetry is instructive: one cage was near-completely activated and the other reached about 46% at its own wavelength, so the two channels are not equivalent and the design must assign the demanding function to the better cage.

## Covalent protein design

A recent direction: genetic code expansion for programmable covalent protein design (bioRxiv 10.64898/2026.05.15.725538). Covalent chemistry has transformed small-molecule drug discovery — a covalent inhibitor forms a bond with its target, giving prolonged occupancy independent of affinity — and the equivalent for proteins has been inaccessible because covalent warheads cannot be readily integrated into biologics. An ncAA bearing a mild electrophile (an acrylamide, a sulfonyl fluoride, a fluorosulfate, or a 2-halomethyl aryl group) placed at a position that contacts a nucleophilic residue on the target forms a covalent bond on binding.

The design requirements are specific and quantitative:

- **Warhead reactivity window.** Reactive enough to form the bond on the timescale of the complex's lifetime, unreactive enough not to react with abundant cellular nucleophiles (glutathione at millimolar concentration is the competitor).
- **Geometric match.** The warhead must point at a target nucleophile within bonding distance in the complex. This requires either a structure of the complex or a scan of candidate positions.
- **Target nucleophile.** A lysine, cysteine, tyrosine, histidine or serine at the interface. Cysteine is the easiest and the rarest at surfaces; lysine is common and less reactive, so lysine-targeting warheads must be tuned.

```python
def covalent_site_scan(complex_structure_pairs, warhead_reach_A=5.0,
                       nucleophiles=("CYS", "LYS", "TYR", "HIS", "SER")):
    """Positions in the binder whose side chain is within reach of a target
    nucleophile in the complex.

    complex_structure_pairs: iterable of
      (binder_resnum, binder_resname, target_resnum, target_resname, distance_A)
    """
    hits = []
    for b_num, b_name, t_num, t_name, d in complex_structure_pairs:
        if t_name in nucleophiles and d <= warhead_reach_A:
            hits.append(dict(binder_position=b_num, binder_residue=b_name,
                             target_position=t_num, target_nucleophile=t_name,
                             distance_A=round(d, 2),
                             preferred_warhead=("acrylamide" if t_name == "CYS"
                                                else "sulfonyl fluoride"
                                                if t_name in ("LYS", "TYR")
                                                else "fluorosulfate")))
    return sorted(hits, key=lambda h: h["distance_A"])
```

## Expanded-chemistry enzymes

Placing a noncanonical residue in an active site adds chemistry the twenty canonical amino acids do not supply:

- **Metal coordination.** Bipyridyl-alanine and related chelating residues bind transition metals at a designed position, creating artificial metalloenzymes whose catalysis is not accessible to natural active sites.
- **Altered acid–base catalysis.** Fluorinated tyrosines and halogenated histidines shift p$K_\mathrm{a}$ by defined increments, which is the cleanest available probe of a proton-transfer mechanism and a route to tuning rate and pH optimum.
- **Photoredox.** Benzophenone and other chromophoric residues make an enzyme photoactivatable or photocatalytic.
- **Nucleophiles absent from the canonical set.** Residues carrying hydrazine, aminooxy or boronic acid groups give reactivity no natural enzyme has.

The results are genuine new catalysis, and the limit is efficiency on two axes: the expression yield of the ncAA-containing enzyme (Ch. 343), and the fact that a single designed residue rarely produces a well-organized active site without the surrounding scaffold being optimized for it, which is a protein design problem (Track B, Part XVI).

## Therapeutic proteins

Three distinct uses, with different maturity:

**Homogeneous conjugates.** ADCs and PEGylated proteins with defined attachment, as above. The furthest advanced.

**Half-life and immunogenicity modulation.** Site-specific PEGylation or albumin-binder attachment at a position chosen not to interfere with function, versus the random lysine modification that conventional chemistry gives.

**Containment-linked therapeutics.** An engineered cell therapy or living therapeutic (Ch. 352, Ch. 355) whose essential proteins require a noncanonical amino acid supplied as a drug: the cell functions only while the ncAA is administered, giving a pharmacological off-switch that is also a containment mechanism (Ch. 359). This couples the chemistry to the safety argument and is the application in which expanded chemistry does something no other approach does.

## The transferable constraint

Every application above is bounded by the same quantity: per-site incorporation efficiency, and its exponential in the number of sites (Ch. 343). Single-site applications — conjugation, caging, crosslinking, one covalent warhead, one metal site — are mature and in use. Applications needing many sites are not, and no amount of downstream chemistry changes that. The chemistry of Part XXIII is what the handles connect to; the bottleneck is upstream of all of it.
