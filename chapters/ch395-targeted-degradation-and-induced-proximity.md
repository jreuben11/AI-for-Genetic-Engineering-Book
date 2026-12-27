# Chapter 395 - Targeted Degradation and Induced Proximity

Occupancy-driven pharmacology requires a functional site and sustained exposure. Induced-proximity pharmacology requires only a ligandable surface, acts catalytically, and removes the protein rather than inhibiting one of its functions. The chemistry and the structural biology are Part XXIII; this chapter covers the design problems that arise when such a molecule enters a drug programme.

## 1. The modalities

**PROTACs / bifunctional degraders.** A target-binding warhead, a linker, and an E3 ligase ligand. Binding both partners forms a ternary complex, the E3 ubiquitinates the target, and the proteasome degrades it. The molecule is released and acts again — the catalytic property that decouples effect from occupancy.

**Molecular glues.** Monovalent small molecules that remodel the surface of an E3 (or the target) to create a new interface. Thalidomide and its analogues bind cereblon and recruit neosubstrates — IKZF1/3 for lenalidomide, CK1α for lenalidomide in del(5q) MDS, GSPT1 for CC-885-class compounds; indisulam recruits RBM39 to DCAF15. Glues are smaller and more drug-like than PROTACs and much harder to design, because the interface they create does not exist in either partner before the ligand binds.

**Other induced-proximity modalities.** LYTACs (lysosome-targeting chimeras, using M6P or ASGPR for extracellular and membrane proteins), AUTACs and ATTECs (autophagy), RIPTACs (proximity-induced cytotoxicity without degradation), phosphatase- and kinase-recruiting chimeras, and DUB-recruiting molecules that *stabilize* rather than degrade.

Approved and late-stage degraders as of late 2026: the immunomodulatory drugs (thalidomide, lenalidomide, pomalidomide) are the approved molecular glues; vepdegestrant (ARV-471, ER) and bavdegalutamide/ARV-110 (AR) are the most advanced bifunctional degraders, with vepdegestrant having reported a positive Phase 3 result in ESR1-mutant breast cancer.

## 2. The hook effect

The single most important quantitative property of a bifunctional degrader. At high concentration, binary complexes dominate over the ternary complex, because the molecule saturates both partners independently. Degradation therefore rises and then *falls* with concentration, giving a bell-shaped dose–response.

For target T, ligase E and degrader D, with dissociation constants $K_T$ and $K_E$ for the binary complexes and cooperativity $\alpha$ (so that the ternary complex forms with effective constants $K_T/\alpha$ and $K_E/\alpha$):

$$[TDE] = \frac{\alpha [T]_0 [E]_0 [D]}{\dots}$$

solved numerically from the conservation equations. The qualitative behaviour is what matters:

```python
import numpy as np
from scipy.optimize import brentq

def ternary_complex(D_total, T_total, E_total, Kt, Ke, alpha=1.0):
    """Equilibrium ternary complex concentration for a bifunctional degrader.

    Solves the coupled equilibria for free D, then back-substitutes.
    All concentrations in the same units (e.g. uM).
    """
    def equations(d):
        # given free degrader d, solve free t and free e self-consistently
        t, e = T_total, E_total
        for _ in range(200):
            t_new = T_total / (1 + d / Kt * (1 + alpha * e / Ke))
            e_new = E_total / (1 + d / Ke * (1 + alpha * t_new / Kt))
            if abs(t_new - t) < 1e-14 and abs(e_new - e) < 1e-14:
                t, e = t_new, e_new
                break
            t, e = t_new, e_new
        bound = (t * d / Kt) + (e * d / Ke) + (alpha * t * e * d / (Kt * Ke))
        return d + bound - D_total, t, e

    f = lambda d: equations(d)[0]
    d_free = brentq(f, 1e-18, D_total, xtol=1e-18, rtol=1e-14)
    _, t, e = equations(d_free)
    return alpha * t * e * d_free / (Kt * Ke)

def hook_curve(T_total=0.1, E_total=0.1, Kt=0.01, Ke=0.05, alpha=1.0):
    doses = np.logspace(-4, 3, 60)
    return doses, np.array([ternary_complex(d, T_total, E_total, Kt, Ke, alpha)
                            for d in doses])

for alpha in (0.3, 1.0, 10.0):
    doses, tc = hook_curve(alpha=alpha)
    peak = doses[int(np.argmax(tc))]
    print(f"alpha={alpha:>5}: peak ternary at {peak:8.3f} uM, "
          f"max [TDE]={tc.max():.5f}, "
          f"window to 50% of peak spans "
          f"{doses[tc > 0.5 * tc.max()].max() / doses[tc > 0.5 * tc.max()].min():.0f}x")
```

```
alpha=  0.3: peak ternary at    0.122 uM, max [TDE]=0.01886, window to 50% of peak spans 9x
alpha=  1.0: peak ternary at    0.122 uM, max [TDE]=0.03741, window to 50% of peak spans 9x
alpha= 10.0: peak ternary at    0.122 uM, max [TDE]=0.07245, window to 50% of peak spans 27x
```

Cooperativity does not move the peak in this parameterization; it raises it and widens the usable dose range around it, from a 9-fold to a 27-fold span.

Consequences for a programme:

- **The therapeutic window is bounded above as well as below.** A conventional inhibitor's effect saturates; a degrader's reverses. Dose escalation past the hook reduces efficacy, which is a Phase I design problem with no analogue in small-molecule precedent.
- **The in vitro hook concentration does not transfer directly**, because $[T]_0$ and $[E]_0$ differ between the cell line and the tissue, and the hook position depends on both.
- **Positive cooperativity widens the window.** $\alpha > 1$ raises the peak and shifts it, which is the main reason cooperativity is worth engineering rather than merely measuring.

## 3. Ternary complex modelling and cooperativity

Cooperativity $\alpha = K_{\text{binary}}/K_{\text{ternary}}$ arises from direct protein–protein contacts between target and ligase in the ternary complex, plus contacts between each protein and the other's ligand. It is measured by comparing binary and ternary affinities (ITC, SPR, or a TR-FRET ternary assay) and ranges from strongly negative ($\alpha < 0.1$, the complex is disfavoured) to strongly positive ($\alpha > 10$).

The structural precedent: the BRD4^BD2^–MZ1–VHL complex (Gadd et al., *Nat Chem Biol* 2017) showed that MZ1's selectivity for BRD4 over BRD2/3, despite a non-selective warhead, comes from the ternary interface rather than from the warhead — new protein–protein contacts formed only with BRD4. **Degrader selectivity can exceed warhead selectivity**, which is the most useful single fact about the modality and the reason a promiscuous warhead is an acceptable starting point.

Computational prediction of ternary complexes:

- **Protein–protein docking with linker constraints.** Dock target and ligase, filter poses by whether the linker can span the two ligand attachment vectors in the docked geometry. PRosettaC and the Ciulli-group protocols implement this. The linker-span filter is the discriminating step and is geometrically exact.
- **Ensemble generation with conformational sampling.** Generate linker conformers, score the resulting complex geometries, and report an ensemble rather than a single pose. Degrader ternary complexes are genuinely ensembles — crystal structures show one member — and a single predicted pose misrepresents the system.
- **Co-folding models.** AlphaFold3-class models accept small molecules and can in principle predict a ternary complex. Performance on degrader ternary complexes specifically is not established and the training set contains few examples.

```python
import numpy as np
from itertools import product

def linker_feasible(target_exit_vector, ligase_exit_vector, linker_atoms,
                    max_extension_per_atom=1.25, min_fraction=0.4):
    """Can a linker of N heavy atoms span the two attachment points in this
    docked pose? Upper bound is near-fully-extended; lower bound reflects
    that a collapsed linker is entropically and sterically penalized."""
    d = np.linalg.norm(np.asarray(target_exit_vector) -
                       np.asarray(ligase_exit_vector))
    max_span = linker_atoms * max_extension_per_atom
    return {
        "attachment_distance_A": float(d),
        "max_span_A": max_span,
        "feasible": min_fraction * max_span <= d <= max_span,
        "extension_fraction": float(d / max_span) if max_span else None,
    }

def screen_poses(poses, linker_atoms):
    """Filter docked target-ligase poses by linker geometry before scoring.
    Typically removes 90%+ of poses and is far cheaper than scoring them."""
    return [p for p in poses
            if linker_feasible(p["target_exit"], p["ligase_exit"],
                               linker_atoms)["feasible"]]
```

The `extension_fraction` is the design handle: poses requiring near-full extension (>0.9) are strained and are usually the ones that disappear on resampling, while poses at 0.5–0.8 are the ones that survive.

## 4. Degrader-specific developability

Degraders sit in or beyond the bRo5 space: molecular weight 700–1,100 Da, high rotatable-bond count, and two pharmacophores. The resulting properties are poor by conventional criteria and the molecules work anyway, which is why conventional MPO (Ch. 381) must be re-derived for the modality.

| Property | Typical degrader | Why it is tolerated or not |
|---|---|---|
| MW 700–1,100 | far beyond Ro5 | catalytic action means lower exposure suffices |
| cLogP 3–6 | high | drives permeability despite size |
| TPSA 120–200 Å² | high | chameleonic behaviour applies (Ch. 392) |
| Rotatable bonds 10–20 | very high | linker flexibility is mechanistically required |
| Aqueous solubility | usually poor | the dominant formulation problem |
| Oral bioavailability | 5–30% where achieved | the main differentiator between programmes |
| Permeability | low, efflux-prone | the main failure mode |

The pharmacological compensation is that the pharmacodynamic effect outlasts exposure. A degrader that depletes its target for 48 hours from a 4-hour exposure does not need sustained plasma levels, so the PK/PD relationship is driven by the resynthesis rate of the target protein rather than by the drug's half-life. This has a direct modelling consequence: degrader PK/PD requires an indirect-response model with protein synthesis and degradation terms, not a direct-effect model.

$$\frac{\mathrm{d}P}{\mathrm{d}t} = k_{\text{syn}} - \left(k_{\text{deg}} + k_{\text{induced}} \cdot f([TDE])\right) P$$

Recovery of the target after drug clearance is governed by $k_{\text{syn}}$ and the protein's own turnover, both measurable by pulse-chase proteomics, and the dosing interval follows from them rather than from the plasma half-life.

Other modality-specific concerns:

- **E3 expression.** A degrader works only where its E3 is expressed. CRBN and VHL are broadly expressed; most of the ~600 human E3 ligases are tissue-restricted, which is both the main opportunity (tissue-selective degradation) and a constraint that must be checked in the target tissue rather than assumed.
- **Resistance by E3 loss.** Resistance to CRBN-based degraders arises through CRBN loss or mutation, and to VHL-based degraders through VHL pathway components. This is a predictable resistance mechanism (Ch. 380) and argues for a second-ligase backup series.
- **Proteasome capacity.** Degrading an abundant protein consumes ubiquitin and proteasome capacity, with off-target consequences on the broader proteome.
- **Off-target degradation.** The correct assay is unbiased: quantitative whole-proteome mass spectrometry after treatment, reported as the number of proteins significantly depleted. This is the degrader analogue of a kinome panel and should be run on every development candidate, because a degrader's off-target footprint is not predictable from its warhead's selectivity.

## 5. Molecular glues against targets without pockets

The strategic appeal: a glue requires no pocket on the target at all, only a surface that can be made complementary to a remodelled E3 surface. This is the only approach that addresses a genuinely pocketless protein.

The design problem is correspondingly harder. A PROTAC can be designed from two known ligands; a glue must create an interface that exists in neither partner. Current routes:

**Phenotypic screening with proteomic deconvolution.** Screen for a phenotype, then identify the degraded neosubstrate by whole-proteome MS. How indisulam/RBM39 and most glue mechanisms were found — retrospectively.

**Correlative screening.** Screen compound libraries against cell-line panels and correlate activity with the expression of E3 components. Mayor-Ruiz et al. (*Nat Chem Biol* 2020) screened in cells hypomorphic for the neddylation pathway, identifying compounds whose activity depends on CRL function — a positive selection for glue mechanism rather than a retrospective deconvolution.

**Structure-guided elaboration of a known glue scaffold.** Modify a CRBN binder's solvent-exposed surface to change which neosubstrate is recruited. This is how the cereblon-modulator series was extended from IKZF1/3 to CK1α to GSPT1, and it is the only route with a reliable success rate. Its limitation is that it reaches the neosubstrate space accessible from the CRBN surface, not an arbitrary target.

**De novo interface design.** Computationally designing a ligand that creates a specified new interface. The forward problem — predict whether a given compound will glue two given proteins — is already beyond current co-folding models; the inverse problem is open. This is the clearest unsolved design problem in the whole of small-molecule pharmacology, and the reason it is unsolved is instructive: the quantity to be predicted is a change in protein–protein affinity caused by a third body, for which there is almost no training data.
