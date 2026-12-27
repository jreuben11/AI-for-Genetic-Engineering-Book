# Chapter 337 - Cell-Free Biosensors and Diagnostics

- [The freeze-dried paper format](#the-freeze-dried-paper-format)
- [Sensor modalities](#sensor-modalities)
- [Amplification](#amplification)
- [Designing the sensor](#designing-the-sensor)
- [Small-molecule sensing](#small-molecule-sensing)
- [What limits deployment](#what-limits-deployment)
- [Regulatory status](#regulatory-status)
- [Environmental and biomanufacturing monitoring](#environmental-and-biomanufacturing-monitoring)

## The freeze-dried paper format

The construction that made cell-free sensing a field technology: a cell-free expression reaction plus a sensor template is pipetted onto a cellulose or other porous membrane disc and lyophilized. The disc is stable at ambient temperature, ships without a cold chain, and is activated by rehydration with the sample. Output is colorimetric (LacZ cleaving chlorophenol red-β-D-galactopyranoside, visible as yellow-to-purple) or fluorescent.

Why paper rather than a tube: the membrane immobilizes the reaction in a defined small volume, prevents it from being diluted by the sample, permits lateral flow of sample into the reaction, and is cheap and disposable. The lyophilization step costs some activity on rehydration and must be optimized with lyoprotectants (trehalose, sucrose) per formulation.

Three properties follow directly and are what distinguish this from a laboratory assay: no cold chain, no instrument beyond possibly a reader or a phone camera, and cost per test in cents of reagent.

## Sensor modalities

| Modality | Recognition element | What it detects | Dynamic range source |
|---|---|---|---|
| Toehold switch | designed RNA hairpin opened by a trigger RNA (Ch. 332) | any nucleic acid sequence | switch design; needs amplification |
| Allosteric transcription factor | natural or engineered TF responding to a small molecule | metals, antibiotics, metabolites, quorum signals | TF's own affinity and cooperativity |
| Riboswitch / aptazyme | aptamer plus expression platform | small molecules with available aptamers | aptamer affinity |
| Strand displacement logic | DNA gate network (Ch. 324) | combinations of nucleic acid inputs | thresholding |
| CRISPR collateral cleavage | Cas13/Cas12 trans-cleavage after target recognition | nucleic acids, with single-base discrimination | enzyme turnover |

The nucleic-acid and small-molecule branches have different bottlenecks. Nucleic-acid detection is limited by the need for amplification, because a toehold switch's trigger must reach nanomolar for the switch to open while a clinical sample contains femtomolar or less. Small-molecule detection is limited by the availability of a transcription factor for the analyte, because no general method produces a TF for an arbitrary small molecule.

## Amplification

An isothermal amplification step upstream of the sensor is what makes nucleic-acid detection clinically relevant. The options, all isothermal so that no thermocycler is needed:

| Method | Temperature | Product | Notes |
|---|---|---|---|
| NASBA | ~41 °C | RNA | RNA output feeds a toehold switch directly |
| RPA | ~37–42 °C | dsDNA | fast, very sensitive; crowded reaction, prone to primer artefacts |
| LAMP | ~60–65 °C | concatameric dsDNA | robust, but 65 °C is incompatible with the cell-free reaction, so it must precede it |
| RCA | ~30–37 °C | long ssDNA concatamer | needs a padlock probe; gives sequence-specific ligation discrimination |

NASBA is the natural partner for toehold switches because its product is RNA: the amplicon *is* the trigger. The Zika diagnostic built on this architecture combined isothermal RNA amplification with toehold switch sensors on freeze-dried paper, detecting Zika sequences at clinically relevant concentrations without cross-reacting with closely related dengue sequences, and adding a CRISPR/Cas9 module that discriminated viral strains at single-base resolution, demonstrated on plasma from a viremic macaque with a field-ready sample workflow (Pardee et al., *Cell* 2016). The single-base discrimination is the part that a toehold switch alone cannot do: switch opening tolerates mismatches, so strain typing requires an element whose specificity is enzymatic rather than thermodynamic.

## Designing the sensor

```python
import RNA
import numpy as np

def sensor_design_report(target_rna, amplicon_region, switch_candidates):
    """Rank toehold switch candidates for a diagnostic target.

    Checks that the trigger lies inside the amplicon, is conserved,
    is unstructured, and is absent from the near-neighbour organisms.
    """
    out = []
    a_start, a_end = amplicon_region
    for sw in switch_candidates:
        start, trig = sw["start"], sw["trigger"]
        in_amplicon = a_start <= start and start + len(trig) <= a_end
        _, dg_trig = RNA.fold(trig.replace("T", "U"))
        out.append(dict(start=start, in_amplicon=in_amplicon,
                        dg_trigger=round(dg_trig, 2),
                        usable=bool(in_amplicon and dg_trig > -8.0),
                        **{k: v for k, v in sw.items()
                           if k in ("dg_open", "toehold_accessibility")}))
    return sorted([o for o in out if o["usable"]],
                  key=lambda o: o.get("dg_open", 0.0))

def specificity_screen(trigger, near_neighbour_seqs, min_mismatches=3):
    """Reject triggers with close matches in related organisms."""
    def best_match(trig, seq):
        best = len(trig)
        for i in range(len(seq) - len(trig) + 1):
            mism = sum(1 for a, b in zip(trig, seq[i:i + len(trig)]) if a != b)
            best = min(best, mism)
        return best
    worst = min(best_match(trigger, s) for s in near_neighbour_seqs)
    return dict(min_mismatches_to_neighbour=worst,
                specific=bool(worst >= min_mismatches))

def limit_of_detection(sensor_kd_nM, amplification_fold, reaction_volume_uL,
                       sample_volume_uL, pre_amp_copies_per_uL):
    """Whether a given sample concentration reaches the sensor's threshold."""
    AVOGADRO = 6.02214076e23
    copies_in = pre_amp_copies_per_uL * sample_volume_uL
    copies_out = copies_in * amplification_fold
    conc_nM = copies_out / (AVOGADRO * reaction_volume_uL * 1e-6) * 1e9
    return dict(post_amplification_nM=conc_nM,
                detectable=bool(conc_nM >= sensor_kd_nM),
                fold_margin=conc_nM / sensor_kd_nM)
```

`limit_of_detection` makes the design constraint explicit: the required amplification fold is the ratio of the sensor's threshold to the sample's concentration times the dilution factor, and for a femtomolar sample and a nanomolar sensor that is $10^6$-fold — which is what an isothermal amplification delivers and what a sensor alone cannot. The `specificity_screen` is the step that distinguishes a sensor from an assay: a trigger with two mismatches to a related species will cross-react, since switch opening is tolerant.

## Small-molecule sensing

Allosteric transcription factors are the sensing elements, and the design problem is that the factor must exist. Three routes:

- **Mine natural regulators.** Bacteria regulate transport and catabolism of most small molecules, so a regulator usually exists; finding it requires genome mining plus characterization. This is how sensors for heavy metals (MerR, ArsR, CadC, ZntR), antibiotics (TetR, MphR), and common metabolites were obtained.
- **Engineer specificity.** Mutate a known regulator's ligand-binding pocket toward a related analyte, with selection. Works for close analogues of an existing ligand; does not produce a sensor for an unrelated molecule.
- **Couple to an enzyme.** Convert the analyte enzymatically into something a known regulator senses. This adds a step but makes any enzymatically accessible analyte detectable.

Deployed examples include paper-based cell-free sensors for water contaminants (fluoride via a riboswitch, lead and other heavy metals via metalloregulators) and for quorum signals from pathogens in clinical samples. The performance figures that matter are the limit of detection relative to the regulatory threshold for that contaminant, and the false-positive rate in the real matrix — a lead sensor must distinguish the action level in drinking water from zero, in water that also contains calcium, iron and chlorine.

## What limits deployment

| Limit | Mechanism | Current handling |
|---|---|---|
| Sample matrix inhibition | blood, urine, soil extract contain inhibitors of transcription, translation and amplification | sample preparation step, which reintroduces equipment |
| Nuclease in sample | degrades trigger and template | heat or chemical inactivation step |
| Amplification artefacts | RPA and LAMP generate primer-dimer products that give false positives | careful primer design; a sequence-specific readout downstream absorbs some artefacts |
| Quantification | colorimetric readout is qualitative | time-to-threshold with a phone camera gives semi-quantitative output |
| Lot-to-lot extract variability | lysate composition is not controlled | per-lot calibration; PURE for critical applications |
| Shelf life under real conditions | ambient temperature in humid conditions degrades lyophilized reactions | packaging with desiccant; reported stability is format-specific |

Sample preparation is the limit that recurs across every modality: a diagnostic whose reaction needs purified nucleic acid in a defined buffer has not removed the laboratory, it has moved it upstream. The approaches that get closest to a genuine point-of-need test either tolerate a crude lysate directly, or use a lateral-flow sample-prep membrane integrated with the reaction disc.

## Regulatory status

Cell-free paper diagnostics are, in regulatory terms, in vitro diagnostic devices, and no cell-free paper-based sensor has a general market authorization as a clinical diagnostic. The pathway requires analytical validation (limit of detection, precision, interference, stability) and clinical validation (sensitivity and specificity against a reference method on clinical samples) in the intended population and specimen type, with manufacturing under quality system regulation. The specific obstacles for this format:

- **Lot consistency.** Lysate is a biological preparation; demonstrating that every lot performs identically is a substantial burden, and it is the strongest argument for PURE in a regulated product despite its cost.
- **Stability claims.** A shelf-life claim must be supported by real-time and accelerated stability studies in the final packaging.
- **The reader.** A colorimetric readout judged by eye needs a validated interpretation protocol, including for colour-vision-deficient users; a phone-based reader is itself a regulated component.
- **Sample preparation as part of the device.** If the test requires upstream extraction, that step is part of the device and must be validated with it.

The honest position: the format is validated as a research and surveillance tool and as a demonstration platform for rapid response to emerging pathogens, with the Zika work as the reference case for how quickly a sensor can be designed and built once the sequence is known. Translation to a cleared clinical diagnostic has not happened, and the obstacles are manufacturing and validation rather than sensing chemistry.

## Environmental and biomanufacturing monitoring

The applications where the regulatory burden is lower and the format is already useful: water quality monitoring in settings without laboratory access, soil and agricultural testing, process monitoring in fermentation (detecting a metabolite or a contaminant in a bioreactor sample), and biosurveillance sampling. In these contexts a semi-quantitative, inexpensive, cold-chain-free test with a known false-positive rate is directly valuable, and a positive result triggers a laboratory confirmation rather than a clinical decision — which is the use pattern the technology currently fits.
