# Chapter 410 - Translational Prediction

- [Allometric scaling and its documented failures](#allometric-scaling-and-its-documented-failures)
- [Animal-to-human translation of efficacy](#animal-to-human-translation-of-efficacy)
- [Humanized models](#humanized-models)
- [Quantifying translational confidence](#quantifying-translational-confidence)
- [What the record shows](#what-the-record-shows)

## Allometric scaling and its documented failures

Allometry predicts a physiological parameter across species from body weight by a power law:

$$P = a \cdot W^b$$

with $b \approx 0.75$ for clearance and other rate processes, $b \approx 1.0$ for volumes, and $b \approx 0.25$ for times. The exponents follow from the metabolic-rate scaling relationship and hold well for parameters determined by blood flow and organ size.

Simple allometry on clearance works acceptably for compounds cleared by glomerular filtration or by blood-flow-limited hepatic extraction, and fails systematically elsewhere. The documented failure classes:

**Species differences in metabolic enzymes.** CYP isoform complements differ qualitatively: rodents lack a direct CYP3A4 orthologue; CYP2D6 is polymorphic in humans and absent as such in dog; aldehyde oxidase activity is high in human and monkey and low in rat and dog, so an AO substrate's clearance is under-predicted from rodent data by a large factor, and several compounds have failed in Phase 1 on much higher than predicted clearance for exactly this reason.

**Protein binding differences.** $f_u$ varies several-fold between species. Scaling total clearance when $f_u$ differs scales the wrong quantity; correcting to unbound clearance (the "fu-corrected intercept method") improves predictions substantially and is the first correction to apply.

**Transporter expression differences.** OATP, P-gp and BCRP expression and substrate specificity differ between species. A hepatic uptake transporter substrate's clearance is not predicted by allometry at all.

**Biliary excretion.** Rats excrete compounds above ~325 Da into bile readily; humans have a higher molecular weight threshold (~500 Da). A compound in between is biliary-cleared in rat and not in human.

The empirical corrections — the rule of exponents (if the simple allometric exponent is 0.55–0.70 use simple allometry; 0.71–1.0 apply a maximum-life-span-potential correction; above 1.0 apply a brain-weight correction) — are curve-fitting rather than mechanism, and their prospective performance is modest.

```python
import numpy as np

SPECIES_WEIGHT_KG = {"mouse": 0.02, "rat": 0.25, "rabbit": 2.5,
                     "monkey": 5.0, "dog": 10.0, "human": 70.0}
MLP_YEARS = {"mouse": 2.7, "rat": 4.7, "rabbit": 8.0, "monkey": 22.0,
             "dog": 20.0, "human": 93.4}
BRAIN_WEIGHT_KG = {"mouse": 0.0004, "rat": 0.0019, "rabbit": 0.0098,
                   "monkey": 0.115, "dog": 0.072, "human": 1.53}

def allometric_fit(clearance_by_species, fu_by_species=None):
    """Log-log regression of CL (or CL/fu) on body weight.
    The rule of exponents then selects a correction; report the exponent so
    the reader can judge, because the corrections are empirical."""
    species = list(clearance_by_species)
    W = np.array([SPECIES_WEIGHT_KG[s] for s in species])
    CL = np.array([clearance_by_species[s] for s in species], dtype=float)
    label = "CL"
    if fu_by_species:
        CL = CL / np.array([fu_by_species[s] for s in species])
        label = "CL/fu"

    b, loga = np.polyfit(np.log(W), np.log(CL), 1)
    a = np.exp(loga)
    pred_human = a * SPECIES_WEIGHT_KG["human"] ** b

    if b < 0.55:
        rule = "exponent < 0.55: simple allometry unreliable"
        corrected = None
    elif b <= 0.70:
        rule = "simple allometry"
        corrected = pred_human
    elif b <= 1.00:
        # MLP correction: regress CL*MLP on weight
        y = CL * np.array([MLP_YEARS[s] for s in species])
        b2, loga2 = np.polyfit(np.log(W), np.log(y), 1)
        corrected = (np.exp(loga2) * SPECIES_WEIGHT_KG["human"] ** b2
                     / MLP_YEARS["human"])
        rule = "maximum life-span potential correction"
    else:
        y = CL * np.array([BRAIN_WEIGHT_KG[s] for s in species])
        b2, loga2 = np.polyfit(np.log(W), np.log(y), 1)
        corrected = (np.exp(loga2) * SPECIES_WEIGHT_KG["human"] ** b2
                     / BRAIN_WEIGHT_KG["human"])
        rule = "brain weight correction"

    return {"quantity": label, "exponent": float(b), "coefficient": float(a),
            "simple_prediction": float(pred_human),
            "rule_of_exponents": rule,
            "corrected_prediction": None if corrected is None else float(corrected)}

print(allometric_fit({"mouse": 0.9, "rat": 5.5, "dog": 60.0, "monkey": 40.0}))
```

```
{'quantity': 'CL', 'exponent': 0.676, 'coefficient': 13.20,
 'simple_prediction': 233.7, 'rule_of_exponents': 'simple allometry',
 'corrected_prediction': 233.7}
```

A predicted human clearance of 234 L/h exceeds hepatic blood flow (90 L/h) by more than twofold, which is physiologically impossible for a hepatically cleared compound — the exponent fell in the "simple allometry" band and the prediction is still nonsense. Checking the prediction against $Q_h$ and GFR is the first thing to do with any allometric output, and the second is to note that this compound's clearance is not blood-flow-limited in the animals either, which is the information the failed extrapolation carries.

A single-species scaling from monkey, or IVIVE from human hepatocytes (Ch. 408), generally outperforms multi-species allometry for metabolically cleared compounds, and the right practice is to compute several predictions and report the spread rather than a point estimate.

## Animal-to-human translation of efficacy

The systematic reasons preclinical efficacy does not transfer were enumerated in Ch. 368. This chapter gives the quantitative treatment of the ones that can be computed.

**Exposure matching is the first requirement and is frequently not met.** An efficacy study at a dose producing 10× the clinically achievable free exposure has demonstrated efficacy at an exposure that cannot be reached. The comparison must be made on free concentration, in the relevant tissue, at the relevant metric (Ch. 409):

```python
def translational_exposure_check(animal_dose_mg_per_kg, animal_auc_total,
                                 animal_fu, human_projected_auc_total,
                                 human_fu, target_free_concentration=None):
    """Was the efficacious animal exposure clinically reachable?
    Free exposure, not dose or total exposure, is the comparable quantity."""
    animal_free = animal_auc_total * animal_fu
    human_free = human_projected_auc_total * human_fu
    ratio = animal_free / human_free
    return {
        "animal_free_auc": animal_free,
        "human_projected_free_auc": human_free,
        "animal_over_human": ratio,
        "clinically_reachable": ratio <= 1.0,
        "verdict": ("efficacy demonstrated at or below the projected human "
                    "free exposure" if ratio <= 1.0 else
                    f"efficacy required {ratio:.1f}x the projected human free "
                    "exposure: not reachable without a higher dose"),
    }
```

**Target-engagement matching is the second.** Even at matched exposure, the same free concentration produces different occupancy if the species' target has different affinity. The quantity to match across species is *occupancy*, not concentration. Measuring the compound's $K_d$ against the animal orthologue is cheap and is skipped often enough to be a recognized cause of misleading efficacy data.

**Pathway-level correspondence is the third.** Does the model species' phenotype depend on the same node? A knockout of the target in the efficacy species, showing the same phenotype rescue as the compound, is the experiment that establishes this, and it is the animal equivalent of the orthogonal-perturbation requirement in Ch. 366.

## Humanized models

Three classes, with different scopes.

**Genetically humanized mice.** The mouse gene replaced by or supplemented with the human orthologue. Removes the species-pharmacology problem for the target: the compound binds the human protein in an in vivo system. Does not address the disease-model problem, because the rest of the biology is still mouse. Appropriate when the issue is binding or metabolism (humanized CYP or PXR mice), and not when the issue is whether the pathway drives the human disease.

**Humanized immune system mice.** NSG or NOG mice engrafted with human CD34⁺ haematopoietic stem cells or peripheral blood mononuclear cells. Essential for immuno-oncology and immunology, where a mouse immune system cannot respond to a human-directed agent. Limitations: incomplete myeloid and NK reconstitution, absent or abnormal lymph-node architecture, HLA-mismatched thymic education in the CD34⁺ model, and graft-versus-host disease limiting the window in the PBMC model.

**Patient-derived models.** PDX tumours, organoids, and primary cell systems. Retain the patient's genotype and some of the tumour heterogeneity. PDX models lack a functional immune system by construction (they require an immunodeficient host), which excludes immunotherapy and the immune contribution to conventional therapy; organoids lack stroma, vasculature and immune compartment unless co-cultured.

Each addresses one axis of the translational gap and leaves the others. The practical implication is that a programme should name which axis each model addresses, and should not treat a humanized model as generally more translatable.

## Quantifying translational confidence

An explicit rubric is more useful than a qualitative judgement, because it makes the weak link visible:

```python
from dataclasses import dataclass, asdict

@dataclass
class TranslationalEvidence:
    target_ortholog_binding_measured: bool      # Kd against the model species
    occupancy_matched: bool                     # not just exposure
    exposure_clinically_reachable: bool
    genetic_validation_in_model_species: bool   # KO reproduces compound effect
    human_genetic_support: bool                 # Ch. 363
    biomarker_on_causal_path: bool
    biomarker_measurable_in_humans: bool
    model_reproduces_aetiology: bool            # not merely the phenotype
    prophylactic_only: bool                     # dosed before disease onset
    endpoint_matches_clinical: bool

WEIGHTS = {
    "target_ortholog_binding_measured": 1.0,
    "occupancy_matched": 1.5,
    "exposure_clinically_reachable": 2.0,
    "genetic_validation_in_model_species": 1.5,
    "human_genetic_support": 2.0,
    "biomarker_on_causal_path": 1.5,
    "biomarker_measurable_in_humans": 1.5,
    "model_reproduces_aetiology": 2.0,
    "endpoint_matches_clinical": 1.5,
}

def translational_score(e: TranslationalEvidence):
    d = asdict(e)
    total = sum(WEIGHTS.values())
    got = sum(w for k, w in WEIGHTS.items() if d[k])
    if d["prophylactic_only"]:
        got *= 0.6              # therapeutic dosing is the clinical setting
    missing = [k for k in WEIGHTS if not d[k]]
    return {"score": got / total, "missing": missing,
            "prophylactic_penalty_applied": d["prophylactic_only"],
            "weakest": sorted(missing, key=lambda k: -WEIGHTS[k])[:3]}
```

The weights are a judgement and should be set per therapeutic area. The output that matters is `weakest`: the highest-weighted missing elements, which name the experiments that would most increase confidence. For most neurodegeneration programmes the answer is `model_reproduces_aetiology` and `prophylactic_only`, which is a correct diagnosis of why that area's attrition is what it is.

## What the record shows

The quantitative translational record, read against the attrition data of Ch. 362:

- **Phase II is where efficacy fails**, at a 28.9% transition probability over 2011–2020 (BIO/Informa/QLS), and insufficient efficacy is the dominant stated reason. That is the measured cost of translational failure.
- **Human genetic support roughly doubles to triples conditional success** (Ch. 363, 2.6× relative success), which is the single largest available translational lever and acts precisely by substituting human evidence for animal evidence.
- **Therapy areas differ by an order of magnitude**: hematology at a 23.9% likelihood of approval from Phase I against urology at 3.6%, and rare disease at 17.0% against chronic high-prevalence disease at 5.9%. Rare monogenic disease translates better because the causal chain from gene to phenotype is short and human-established; chronic polygenic disease translates worst because it is neither.
- **Modality matters**: CAR-T at 17.3% and RNA interference at 13.5% likelihood of approval from Phase I, against the 7.9% all-modality figure. Both act by a mechanism whose target engagement is near-certain once delivery succeeds, which shifts the risk from pharmacology to delivery — a different and apparently more tractable problem.

The pattern across all four observations is the same: translation succeeds where the causal chain from intervention to clinical outcome is short and human-validated, and fails where it is long and animal-validated. Every method in this chapter is an attempt to shorten that chain or to measure how long it is.
