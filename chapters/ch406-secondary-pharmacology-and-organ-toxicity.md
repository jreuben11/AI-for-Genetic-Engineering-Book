# Chapter 406 - Secondary Pharmacology and Organ Toxicity

- [hERG and the QT prolongation paradigm](#herg-and-the-qt-prolongation-paradigm)
- [CiPA and the multi-channel in-silico approach](#cipa-and-the-multi-channel-in-silico-approach)
- [Drug-induced liver injury](#drug-induced-liver-injury)
- [Nephrotoxicity](#nephrotoxicity)
- [The predictive ceiling](#the-predictive-ceiling)

## hERG and the QT prolongation paradigm

The hERG channel (KCNH2, carrying the rapid delayed-rectifier potassium current I_Kr) repolarizes the cardiac action potential. Block prolongs the action potential, which prolongs the QT interval on the surface ECG, which is associated with torsade de pointes — a polymorphic ventricular tachycardia that can degenerate to ventricular fibrillation.

hERG is promiscuous for a structural reason: its inner cavity is unusually large and lined with aromatic residues (Tyr652 and Phe656 on the S6 helix) positioned to make cation–π and hydrophobic contacts with almost any protonated lipophilic amine. The pharmacophore is therefore minimal — a basic centre at a distance from an aromatic ring — and a large fraction of CNS-directed and aminergic chemistry satisfies it by accident.

The regulatory framework established by ICH S7B (nonclinical) and E14 (clinical) in 2005 used hERG IC₅₀ and the thorough QT study as the screening pair, with a margin of ~30-fold over free C_max as the informal nonclinical criterion. It is highly sensitive and poorly specific: it removes compounds that prolong QT without distinguishing those that cause arrhythmia, and several drugs prolong QT without proarrhythmic risk because they block inward currents as well.

## CiPA and the multi-channel in-silico approach

The Comprehensive In Vitro Proarrhythmia Assay was developed to replace the single-channel surrogate with a mechanistic model. Its logic: measure block of the ion currents that jointly determine repolarization, integrate them in a model of the human ventricular myocyte, and derive a metric that predicts arrhythmic risk rather than QT prolongation.

**The currents.** CiPA identified four as most influential on its metrics: I_Kr (hERG), late sodium current (I_NaL), L-type calcium current (I_CaL), and peak sodium current (I_Na). The inclusion of inward currents is the mechanistic point — a compound blocking I_CaL as well as I_Kr shortens the action potential against the hERG-driven prolongation, which is why verapamil prolongs QT and does not cause torsade.

**The model.** CiPAORdv1.0, a modified O'Hara–Rudy human ventricular myocyte model, with a dynamic hERG binding model replacing the simple IC₅₀/Hill description so that trapping and state-dependent binding kinetics can be represented.

**The metric.** qNet is the net charge carried by the relevant currents over a beat, integrated from the simulated current traces; the torsade metric score is the mean of qNet at 1×, 2×, 3× and 4× C_max.

**Validation.** 28 drugs: 12 training and 16 validation, each classified by clinical cardiologists and electrophysiologists into high, intermediate or low TdP risk. Reported ROC AUCs (Han et al., *Front Physiol*, and the CiPA validation literature):

| Discrimination | TMS | B_net at 5×C_max | dynamic B_net |
|---|---|---|---|
| low vs intermediate/high | 0.956 | 0.959 | 0.994 |
| low/intermediate vs high | 0.990 | 0.844 | 0.925 |

Two findings from that comparison are worth carrying. A simple composite of block potencies (B_net, a weighted sum of fractional block across channels at a multiple of C_max) performs about as well as the full simulation at separating low from higher risk, and the simulation's advantage appears specifically in separating intermediate from high risk. And the misclassifications are informative: TMS placed tamoxifen and metoprolol (low risk) in the intermediate cluster; B_net placed clarithromycin, domperidone and risperidone (intermediate) in the low cluster.

The practical reading: use a cheap composite for triage and the mechanistic model where the triage returns intermediate or high, which is exactly the tiering the authors recommend.

```python
import numpy as np

def fractional_block(conc, ic50, hill=1.0):
    return 1.0 / (1.0 + (ic50 / conc) ** hill)

# Signs reflect the direction of effect on repolarization reserve:
# blocking an outward current (hERG) is proarrhythmic; blocking inward
# currents (ICaL, INaL) is protective.
BNET_WEIGHTS = {"hERG": 1.0, "ICaL": -1.0, "INaL": -1.0, "INa": -0.5}

def b_net(ic50_by_channel, free_cmax_nM, multiple=5.0, hill=1.0,
          weights=BNET_WEIGHTS):
    """Weighted net block across channels at a multiple of free Cmax.
    A cheap triage metric that performs comparably to the full simulation
    for separating low-risk from higher-risk compounds."""
    conc = free_cmax_nM * multiple
    total = 0.0
    detail = {}
    for channel, w in weights.items():
        ic50 = ic50_by_channel.get(channel)
        if ic50 is None:
            continue                       # missing data is not zero block
        fb = fractional_block(conc, ic50, hill)
        detail[channel] = fb
        total += w * fb
    return {"b_net": total, "fractional_block": detail,
            "channels_measured": sorted(detail),
            "channels_missing": sorted(set(weights) - set(detail))}

def safety_margin(ic50_nM, free_cmax_nM):
    """The conventional nonclinical hERG criterion. Report the free, not
    total, Cmax: protein binding changes this by 10-100x."""
    return {"margin_fold": ic50_nM / free_cmax_nM,
            "meets_30x": ic50_nM / free_cmax_nM >= 30}
```

The `channels_missing` field is the point. A B_net computed from hERG alone, with I_CaL and I_NaL absent, is a hERG measurement with extra arithmetic, and reporting it as a multi-channel risk score is the most common misuse.

As of late 2026 the ICH E14/S7B Question-and-Answer process has opened a path for nonclinical data, including in-silico and human iPSC-cardiomyocyte evidence, to support clinical QT assessment in a "double-negative" framework — negative hERG with adequate margin plus negative in-vivo QT permitting a substitute for the thorough QT study. This is the only cardiac application where computational output has acquired formal regulatory standing, and its standing is as supporting evidence within an integrated risk assessment, not as a replacement for the clinical assessment.

## Drug-induced liver injury

DILI is the leading cause of post-marketing withdrawal and the hardest organ toxicity to predict, for a reason that is structural rather than methodological: it is not one phenomenon.

**Intrinsic (dose-dependent) DILI** — acetaminophen is the archetype — follows from a predictable mechanism: metabolism to a reactive species (NAPQI via CYP2E1), glutathione depletion, covalent protein binding, mitochondrial injury. Predictable from dose, metabolism and reactive-metabolite formation.

**Idiosyncratic DILI** occurs in a small fraction of exposed patients, is weakly dose-dependent above a threshold, has a variable latency of weeks to months, and depends on HLA genotype for several drugs — HLA-B*57:01 for flucloxacillin, HLA-B*35:02 for minocycline, HLA-A*33:01 for terbinafine. It is an adaptive immune reaction to a drug-modified protein, which means it depends on the patient's HLA and T-cell repertoire. **No structural model can predict a patient's HLA genotype**, which bounds what structure-based prediction can achieve.

Risk factors that do predict, in aggregate:

| Factor | Effect | Source |
|---|---|---|
| Daily dose ≥ 100 mg | strong association with DILI | the "rule of two" and its successors |
| cLogP ≥ 3 | strong association | lipophilicity drives hepatic uptake and metabolism |
| Reactive metabolite formation | strong | glutathione trapping studies |
| BSEP inhibition | moderate-strong, cholestatic phenotype | membrane vesicle assay |
| Mitochondrial toxicity | moderate | Seahorse/glucose-galactose assay |
| Extensive hepatic metabolism | moderate | fraction metabolized |

The dose–lipophilicity combination (the "rule of two": ≥100 mg/day and cLogP ≥3) is the most robust published association and is the practical screen. Its implication for design is direct and is the main actionable output of the whole DILI literature: **reduce the dose**, which means improve potency and reduce clearance (Ch. 376).

```python
import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen

def dili_risk_assessment(smiles, daily_dose_mg, bsep_ic50_uM=None,
                         glutathione_adduct=None, mito_ic50_uM=None,
                         fraction_metabolized=None):
    """Weight-of-evidence DILI assessment. There is no validated single
    predictor; this aggregates the associations that replicate."""
    mol = Chem.MolFromSmiles(smiles)
    clogp = Crippen.MolLogP(mol) if mol else None
    flags = []

    if daily_dose_mg is not None and clogp is not None:
        if daily_dose_mg >= 100 and clogp >= 3:
            flags.append(("rule_of_two", "high",
                          f"{daily_dose_mg} mg/day and cLogP {clogp:.1f}"))
        elif daily_dose_mg >= 100:
            flags.append(("high_dose", "moderate", f"{daily_dose_mg} mg/day"))
    if glutathione_adduct:
        flags.append(("reactive_metabolite", "high",
                      "GSH adduct detected in trapping study"))
    if bsep_ic50_uM is not None and bsep_ic50_uM < 50:
        flags.append(("bsep_inhibition", "moderate",
                      f"IC50 {bsep_ic50_uM} uM: cholestatic risk"))
    if mito_ic50_uM is not None and mito_ic50_uM < 50:
        flags.append(("mitochondrial", "moderate", f"IC50 {mito_ic50_uM} uM"))
    if fraction_metabolized is not None and fraction_metabolized > 0.7:
        flags.append(("extensive_metabolism", "low", "fm > 0.7"))

    return {"clogp": clogp, "daily_dose_mg": daily_dose_mg, "flags": flags,
            "note": "idiosyncratic DILI is HLA-dependent and not predictable "
                    "from structure; this assesses intrinsic and "
                    "mechanism-associated risk only"}
```

## Nephrotoxicity

Mechanistically heterogeneous, with the distinguishing feature that the kidney concentrates what it filters, so a compound at a safe plasma concentration can reach a toxic tubular concentration.

| Mechanism | Example class | Determinant |
|---|---|---|
| Proximal tubular accumulation | aminoglycosides, cidofovir, tenofovir | OAT1/3 uptake exceeding MATE/MRP efflux |
| Crystal nephropathy | aciclovir, sulfonamides, methotrexate | solubility at urinary pH and concentration |
| Haemodynamic | NSAIDs, ACE inhibitors | prostaglandin and angiotensin effects on glomerular tone |
| Interstitial nephritis | β-lactams, PPIs | immune-mediated; HLA-dependent |
| Glomerular | bisphosphonates, interferons | podocyte injury |

Transporter-mediated accumulation is the predictable class, and the computational input is a transporter interaction profile: uptake by OAT1/OAT3 (basolateral, from blood into tubular cell) without matched efflux by MATE1/MATE2-K or MRP2/4 (apical, into urine) produces intracellular accumulation. The ratio of uptake to efflux clearance, not either alone, is the risk quantity, and this is why a compound can be an OAT substrate and non-nephrotoxic.

Crystal nephropathy is predictable from solubility at urinary pH (5–8) and the projected urinary concentration from dose, fraction excreted unchanged and urine volume — a calculation rather than a model, and one worth doing for any renally cleared compound.

## The predictive ceiling

A common structure across these endpoints explains why accuracy plateaus:

$$P(\text{tox}) = \sum_k P(\text{mechanism } k \mid \text{compound}) \cdot P(\text{tox} \mid \text{mechanism } k, \text{patient})$$

Structure-based models estimate the first factor for mechanisms they were trained on. The second factor depends on patient genotype, comorbidity, co-medication and exposure, none of which is in the model. For a mechanistically uniform endpoint — phospholipidosis, hERG block, mutagenicity — the first factor dominates and prediction works. For a heterogeneous endpoint with a large patient-dependent term — idiosyncratic DILI, interstitial nephritis, severe cutaneous adverse reactions — no amount of structural modelling addresses the dominant term.

The consequences for how results should be read:

- **Reported accuracies on curated DILI datasets (AUC 0.75–0.85) are substantially inflated** relative to prospective performance, because the datasets conflate intrinsic and idiosyncratic DILI, are enriched for withdrawn drugs, and are confounded with dose — a model can achieve much of that AUC from dose and cLogP alone, and papers that do not report that two-descriptor baseline have not demonstrated a contribution.
- **Negative predictive value is what matters at the screening stage**, and it is rarely reported. A programme wants to know that a compound flagged clean is clean, and the prevalence of true positives in a discovery set is low enough that positive predictive value is poor almost by construction.
- **Mechanism-specific predictions outperform endpoint predictions.** BSEP inhibition, mitochondrial uncoupling, reactive-metabolite formation and phospholipidosis are each predictable; "hepatotoxicity" is not. Decomposing the endpoint into mechanisms is the approach of Ch. 407 and is the only route that has worked.
