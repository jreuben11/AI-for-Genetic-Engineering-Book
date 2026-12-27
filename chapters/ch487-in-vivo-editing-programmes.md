# Chapter 487 - In-Vivo Editing Programmes

- [Tissue-specific expression control](#tissue-specific-expression-control)
- [Dose-response modelling](#dose-response-modelling)
- [Durability and redosing](#durability-and-redosing)
- [What the first in-human programmes revealed](#what-the-first-in-human-programmes-revealed)
- [Programme design consequences](#programme-design-consequences)

*In-vivo* editing administers the editor to the patient and relies on it to reach the right cells. It removes cell manufacturing and makes tissues accessible that cannot be removed and returned, and it transfers the entire burden onto delivery (Ch. 430). The programmes that have reached patients are concentrated where delivery is solved, and what they have revealed is worth more than what the preclinical literature predicted.

## Tissue-specific expression control

When the editor is expressed from a vector rather than delivered as protein or mRNA, the promoter controls where it acts, and a tissue-restricted promoter is a second layer of specificity on top of vector tropism.

The practical promoter set is small and well characterized: liver (*ALB*, *TTR*, the hybrid liver-specific promoter), muscle (*MCK*, *desmin*, the synthetic CK8e), neurons (*hSyn*), photoreceptors (*GRK1*, *RHO*), and the ubiquitous promoters (CAG, CBh, EF1α, CMV) used when restriction is not needed. Each is a length-versus-strength trade, and in an AAV with a 4.7 kb budget a 1.6 kb promoter costs a sixth of the payload.

Deep-learning design of cell-type-specific AAV promoters addresses exactly this constraint: train a model to predict expression from sequence in the target cell type, and design short synthetic promoters with the specificity of a long endogenous one. The appeal is concrete — a 200 bp synthetic promoter with the specificity of a 1.6 kb endogenous one returns 1.4 kb of payload, which can be the difference between a single and a dual vector.

```python
def promoter_budget(payload_kb: dict, aav_capacity_kb: float = 4.7):
    """Does the cassette fit, and what does the promoter cost?

    payload_kb: {'itr': 0.3, 'promoter': ..., 'editor': ..., 'guide_cassette': ...,
                 'polyA': 0.25}
    """
    total = sum(payload_kb.values())
    return {"total_kb": round(total, 2),
            "fits_single_aav": total <= aav_capacity_kb,
            "headroom_kb": round(aav_capacity_kb - total, 2),
            "promoter_share": round(payload_kb["promoter"] / total, 3),
            "strategy": ("single vector" if total <= aav_capacity_kb
                         else "dual vector with split intein; reconstitution "
                              "efficiency multiplies the required dose")}
```

## Dose-response modelling

The relationship between administered dose and edited-cell fraction is the programme's central quantity and it is non-linear in ways that matter.

Editing fraction saturates with dose: once most target cells have been transduced, additional vector adds toxicity without efficacy. Below saturation the relationship is roughly proportional with a threshold, because a cell needs several editor copies to edit. And the therapeutic threshold — the edited-cell fraction that produces clinical benefit — is indication-specific and often far below 100%: for a secreted-protein deficiency, editing a small fraction of hepatocytes can normalize a serum level; for a cell-autonomous defect, every affected cell must be corrected.

```python
import numpy as np
from scipy.optimize import curve_fit

def hill_dose_response(dose_vg_per_kg, editing_fraction):
    """Fit a saturating dose-response and report the dose for a target effect.

    The fitted EC50 and the maximum are the two numbers a dose-escalation
    design needs; extrapolating beyond the measured range is where programmes
    overdose.
    """
    def hill(d, emax, ec50, n):
        return emax * d ** n / (ec50 ** n + d ** n)
    p0 = [max(editing_fraction), np.median(dose_vg_per_kg), 1.0]
    popt, pcov = curve_fit(hill, dose_vg_per_kg, editing_fraction, p0=p0, maxfev=20000)
    emax, ec50, n = popt
    def dose_for(target):
        if target >= emax:
            return None                      # unreachable at any dose
        return ec50 * (target / (emax - target)) ** (1.0 / n)
    return {"emax": float(emax), "ec50_vg_per_kg": float(ec50), "hill_n": float(n),
            "se": np.sqrt(np.diag(pcov)).tolist(),
            "dose_for_target": dose_for,
            "measured_range": (float(min(dose_vg_per_kg)), float(max(dose_vg_per_kg)))}

def therapeutic_fraction(indication_kind, enzyme_activity_needed=0.1):
    """What edited fraction is enough, by mechanism.

    Cross-correction and secreted products need far less editing than
    cell-autonomous defects, and this distinction determines whether a
    programme is feasible at an achievable dose.
    """
    return {
        "secreted_protein_deficiency": enzyme_activity_needed,
        "cell_autonomous_metabolic": 0.3,
        "cell_autonomous_structural": 0.7,
        "gain_of_function_knockout": 0.5,
        "cross_correcting_enzyme": 0.05,
    }[indication_kind]
```

## Durability and redosing

Three mechanisms determine how long an *in-vivo* edit lasts, and they differ by tissue.

**Permanent in non-dividing cells.** An edit in a neuron, a photoreceptor or a myofibre is permanent, because the cell is not replaced. Episomal AAV expression declines but the edit does not.

**Diluted in dividing tissue.** In a tissue with turnover, edited cells are replaced by unedited progenitors unless the stem compartment is edited. Liver hepatocytes turn over slowly in adults and rapidly in infants, which is the mechanism behind the central finding of paediatric liver programmes.

**Selected for or against.** If the edit confers a growth advantage, edited cells expand; if a disadvantage, they are lost.

Redosing an AAV programme is generally not possible because of neutralizing antibodies (Ch. 435); redosing an LNP/mRNA programme is possible, which is one of the modality's decisive advantages and is what makes a paediatric liver programme viable despite hepatocyte turnover.

## What the first in-human programmes revealed

**Systemic liver editing works at achievable doses.** Transthyretin amyloidosis programmes using LNP-delivered CRISPR nuclease, and subsequently base editors, demonstrated deep and durable reductions in serum transthyretin after a single intravenous infusion. The target is close to ideal — the protein is made in the liver, LNPs go to the liver, the readout is a serum level, and knocking the gene out is the therapeutic goal — and the result established that *in-vivo* editing is a clinical modality rather than a preclinical one.

**Bespoke editing is feasible on a clinical timescale.** The clearest demonstration is the treatment of an infant, KJ, with severe carbamoyl phosphate synthetase 1 deficiency at the Children's Hospital of Philadelphia and the University of Pennsylvania. A base editor targeting his specific *CPS1* variant, packaged in lipid nanoparticles and delivered to the liver, was designed and manufactured after his variant was identified within days of birth; he received the first infusion in late February 2025 at roughly six to seven months of age, with follow-up doses in March and April 2025. As of April 2025 no serious side effects were reported, he tolerated more dietary protein and required less nitrogen-scavenger medication, and he recovered from a rhinovirus infection without ammonia accumulation; the authors stated that longer follow-up is needed to assess benefit fully and that lifelong monitoring will be required (Musunuru et al., *New England Journal of Medicine*, online 15 May 2025, DOI 10.1056/NEJMoa2504747).

Several things about that case are consequential beyond the patient.

*The timeline.* Variant identification to dosing in approximately six months, including design, manufacture and regulatory interaction. That is the interval that makes bespoke therapy possible for a rapidly progressive disease, and it was achieved by reusing a platform — the same editor and delivery vehicle with a different guide — rather than by accelerating a conventional programme (Ch. 485's platform filing).

*Repeat dosing.* Three doses were given. An LNP-delivered editor can be redosed, which both addresses hepatocyte turnover in an infant and allows the clinical effect to be titrated — neither of which an AAV programme permits.

*The economics are unresolved.* A therapy designed for one patient has no conventional development economics, and the question of who pays for the next one is not a scientific question but is the one that determines whether this becomes a route or remains a demonstration (Ch. 505's framing).

*The evidence standard.* A single patient with improving biomarkers, treated with no control and with concurrent standard care, is suggestive and not a controlled result. The report says so, and that is the correct framing: the case establishes feasibility and safety-so-far, not efficacy.

## Programme design consequences

The honest ordering that follows from these results:

**Liver indications with a secreted or circulating readout** are the tractable class. Delivery is solved, the readout is a blood draw, dose-response can be measured directly, and redosing is available.

**Eye and CNS** are reachable by local administration and by engineered capsids, with the primate transfer caveat of Ch. 432.

**Muscle** is reachable systemically at doses near the toxicity ceiling, which is why capsid potency rather than editing efficiency is the limiting variable (Ch. 431).

**Everything else** is a delivery research programme. A target whose tissue has no demonstrated route is not a therapeutic programme yet, and saying so early is more useful than demonstrating excellent editing in a dish.
