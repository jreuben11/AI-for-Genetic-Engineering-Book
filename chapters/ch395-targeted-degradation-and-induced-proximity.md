# Chapter 395 - Targeted Degradation and Induced Proximity

- [The modalities](#the-modalities)
- [What the mechanism imposes on a programme](#what-the-mechanism-imposes-on-a-programme)
- [Degrader-specific developability](#degrader-specific-developability)
- [Molecular glues against targets without pockets](#molecular-glues-against-targets-without-pockets)

Occupancy-driven pharmacology requires a functional site and sustained exposure. Induced-proximity pharmacology requires only a ligandable surface, acts catalytically, and removes the protein rather than inhibiting one of its functions. The chemistry and the structural biology are Part XXIII; this chapter covers the design problems that arise when such a molecule enters a drug programme.

## The modalities

**PROTACs / bifunctional degraders.** A target-binding warhead, a linker, and an E3 ligase ligand. Binding both partners forms a ternary complex, the E3 ubiquitinates the target, and the proteasome degrades it. The molecule is released and acts again — the catalytic property that decouples effect from occupancy.

**Molecular glues.** Monovalent small molecules that remodel the surface of an E3 (or the target) to create a new interface. Thalidomide and its analogues bind cereblon and recruit neosubstrates — IKZF1/3 for lenalidomide, CK1α for lenalidomide in del(5q) MDS, GSPT1 for CC-885-class compounds; indisulam recruits RBM39 to DCAF15. Glues are smaller and more drug-like than PROTACs and much harder to design, because the interface they create does not exist in either partner before the ligand binds.

**Other induced-proximity modalities.** LYTACs (lysosome-targeting chimeras, using M6P or ASGPR for extracellular and membrane proteins), AUTACs and ATTECs (autophagy), RIPTACs (proximity-induced cytotoxicity without degradation), phosphatase- and kinase-recruiting chimeras, and DUB-recruiting molecules that *stabilize* rather than degrade.

Approved and late-stage degraders as of late 2026: the immunomodulatory drugs (thalidomide, lenalidomide, pomalidomide) are the approved molecular glues; vepdegestrant (ARV-471, ER) and bavdegalutamide/ARV-110 (AR) are the most advanced bifunctional degraders, with vepdegestrant having reported a positive Phase 3 result in ESR1-mutant breast cancer.

## What the mechanism imposes on a programme

Ternary-complex equilibrium, the hook effect, cooperativity $\alpha$ and the prediction of the induced interface are (Ch. 200). Three of their consequences change how a degrader is developed rather than how it is designed.

- **The therapeutic window is bounded above as well as below.** A conventional inhibitor's effect saturates; a degrader's reverses, because at high concentration binary complexes outcompete the ternary one. Dose escalation past the hook reduces efficacy, which is a Phase I design problem with no analogue in small-molecule precedent.
- **The in vitro hook concentration does not transfer directly**, because $[T]_0$ and $[E]_0$ differ between the cell line and the tissue, and the hook position depends on both. A dose chosen from a cell-line bell curve is not a dose.
- **Cooperativity is a development parameter, not only a mechanistic one.** Engineering $\alpha > 1$ widens the usable dose range and lowers the exposure needed for a given extent of degradation, so it acts on efficacy and on exposure-driven toxicity at once.

## Degrader-specific developability

Degraders sit in or beyond the bRo5 space: molecular weight 700–1,100 Da (Ch. 200), high rotatable-bond count, and two pharmacophores. The resulting properties are poor by conventional criteria and the molecules work anyway, which is why conventional MPO (Ch. 381) must be re-derived for the modality.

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

```python
import numpy as np

def degrader_pkpd(dose_uM, ke_per_h, kd_ternary_uM, k_induced_per_h,
                  t_half_protein_h, t_end_h=168.0, dt=0.005):
    """Indirect response: drug clears, target depletes, then resynthesises.

    Protein is normalised to baseline, so k_syn = k_deg and the trajectory is
    the fraction of baseline remaining. The driver is ternary-complex
    occupancy, taken here as Hill-1 in free degrader; above the hook
    concentration occupancy falls again, which this form does not capture
    (Ch. 200).
    """
    k_deg = np.log(2.0) / t_half_protein_h
    t = np.arange(0.0, t_end_h, dt)
    C = dose_uM * np.exp(-ke_per_h * t)                 # one-compartment IV
    occupancy = C / (kd_ternary_uM + C)
    P = np.empty_like(t)
    P[0] = 1.0
    for i in range(1, t.size):
        dP = k_deg - (k_deg + k_induced_per_h * occupancy[i - 1]) * P[i - 1]
        P[i] = P[i - 1] + dt * dP
    return t, C, P

t, C, P = degrader_pkpd(dose_uM=1.0, ke_per_h=np.log(2) / 4.0,
                        kd_ternary_uM=0.05, k_induced_per_h=0.5,
                        t_half_protein_h=36.0)
nadir = P.argmin()
recovered = np.flatnonzero((t > t[nadir]) & (P > 0.8))
print(f"nadir {P[nadir]:.2f} of baseline at {t[nadir]:.0f} h, "
      f"drug below 1% of Cmax from {t[C < 0.01 * C[0]][0]:.0f} h")
print(f"back above 0.8 of baseline at {t[recovered[0]]:.0f} h")
```

```text
nadir 0.05 of baseline at 12 h, drug below 1% of Cmax from 27 h
back above 0.8 of baseline at 110 h
```

A 4-hour plasma half-life against a 36-hour protein half-life gives a pharmacodynamic effect lasting days after the drug is undetectable, so the dosing interval is set by the protein and a trough plasma concentration is not a meaningful target.

Other modality-specific concerns:

- **E3 expression.** A degrader works only where its E3 is expressed. CRBN and VHL are broadly expressed; most of the ~600 human E3 ligases are tissue-restricted, which is both the main opportunity (tissue-selective degradation) and a constraint that must be checked in the target tissue rather than assumed.
- **Resistance by E3 loss.** Resistance to CRBN-based degraders arises through CRBN loss or mutation, and to VHL-based degraders through VHL pathway components. This is a predictable resistance mechanism (Ch. 380) and argues for a second-ligase backup series.
- **Proteasome capacity.** Degrading an abundant protein consumes ubiquitin and proteasome capacity, with off-target consequences on the broader proteome.
- **Off-target degradation.** The correct assay is unbiased: quantitative whole-proteome mass spectrometry after treatment, reported as the number of proteins significantly depleted. This is the degrader analogue of a kinome panel and should be run on every development candidate, because a degrader's off-target footprint is not predictable from its warhead's selectivity.

## Molecular glues against targets without pockets

The strategic appeal: a glue requires no pocket on the target at all, only a surface that can be made complementary to a remodelled E3 surface. This is the only approach that addresses a genuinely pocketless protein.

The design problem is correspondingly harder. A PROTAC can be designed from two known ligands; a glue must create an interface that exists in neither partner. Current routes:

**Phenotypic screening with proteomic deconvolution.** Screen for a phenotype, then identify the degraded neosubstrate by whole-proteome MS. How indisulam/RBM39 and most glue mechanisms were found — retrospectively.

**Correlative screening.** Screen compound libraries against cell-line panels and correlate activity with the expression of E3 components. Mayor-Ruiz et al. (*Nat Chem Biol* 2020) screened in cells hypomorphic for the neddylation pathway, identifying compounds whose activity depends on CRL function — a positive selection for glue mechanism rather than a retrospective deconvolution.

**Structure-guided elaboration of a known glue scaffold.** Modify a CRBN binder's solvent-exposed surface to change which neosubstrate is recruited. This is how the cereblon-modulator series was extended from IKZF1/3 to CK1α to GSPT1, and it is the only route with a reliable success rate. Its limitation is that it reaches the neosubstrate space accessible from the CRBN surface, not an arbitrary target.

**De novo interface design.** Computationally designing a ligand that creates a specified new interface. The forward problem — predict whether a given compound will glue two given proteins — is already beyond current co-folding models; the inverse problem is open. This is the clearest unsolved design problem in the whole of small-molecule pharmacology, and the reason it is unsolved is instructive: the quantity to be predicted is a change in protein–protein affinity caused by a third body, for which there is almost no training data.
