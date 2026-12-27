# Chapter 408 - Pharmacokinetics and PBPK

## 1. ADME and the quantities that matter

Pharmacokinetics is what the body does to the drug. Four processes, each reducible to parameters that enter the dose calculation of Ch. 376.

**Absorption.** For an oral drug, the fraction of dose reaching systemic circulation:

$$F = F_a \cdot F_g \cdot F_h$$

with $F_a$ the fraction absorbed across the gut wall, $F_g$ the fraction escaping gut-wall metabolism (chiefly CYP3A4 and UGTs in enterocytes), and $F_h$ the fraction escaping hepatic first pass. $F_h = 1 - E_h$, where the hepatic extraction ratio $E_h = \mathrm{CL}_h / Q_h$ with hepatic blood flow $Q_h \approx 90$ L/h in a 70 kg adult. A compound with hepatic clearance approaching 90 L/h cannot have good oral bioavailability regardless of its permeability, which is the constraint that most often caps $F$.

**Distribution.** Volume of distribution at steady state, from the Øie–Tozer relation:

$$V_{ss} = V_p\left(1 + \frac{R_{E/I}}{1}\right) + f_u V_p \left(\frac{V_E}{V_p} - R_{E/I}\right) + V_R \frac{f_u}{f_{u,T}}$$

and more usefully, from tissue composition via Rodgers–Rowland, which predicts tissue:plasma partition coefficients $K_p$ from logP, pKₐ, fraction unbound and tissue lipid/water/acidic-phospholipid composition. Basic lipophilic compounds partition into acidic phospholipids and have large $V_{ss}$; acids bind albumin and stay in plasma with $V_{ss}$ near 0.1–0.3 L/kg.

**Metabolism.** In vitro intrinsic clearance from hepatocytes or microsomes, scaled to organ clearance by the well-stirred model:

$$\mathrm{CL}_h = \frac{Q_h \cdot f_{u,b} \cdot \mathrm{CL}_{int}}{Q_h + f_{u,b} \cdot \mathrm{CL}_{int}}$$

**Excretion.** Renal clearance as the sum of filtration ($f_u \times \mathrm{GFR}$), active secretion and reabsorption.

```python
import numpy as np

# Physiological constants, 70 kg human
Q_H = 90.0          # hepatic blood flow, L/h
GFR = 7.5           # L/h (125 mL/min)
HEP_PER_G_LIVER = 99e6   # hepatocytes per gram liver
LIVER_G = 1800.0         # grams

def scale_hepatocyte_clint(clint_ul_min_per_million_cells,
                           fu_inc=1.0, bp_ratio=1.0, fu_plasma=0.05):
    """In vitro CLint -> in vivo hepatic clearance (well-stirred model).

    clint: uL/min/1e6 cells. fu_inc: free fraction in the incubation
    (binding to hepatocytes and plates; ignoring it over-predicts clearance
    for lipophilic compounds, often several-fold).
    """
    clint_in_vivo = (clint_ul_min_per_million_cells / fu_inc
                     * HEP_PER_G_LIVER / 1e6 * LIVER_G
                     * 60 / 1e6)                        # L/h
    fu_b = fu_plasma / bp_ratio                         # free fraction in blood
    cl_h_blood = Q_H * fu_b * clint_in_vivo / (Q_H + fu_b * clint_in_vivo)
    return {"clint_in_vivo_L_per_h": clint_in_vivo,
            "cl_hepatic_blood_L_per_h": cl_h_blood,
            "extraction_ratio": cl_h_blood / Q_H,
            "f_h": 1 - cl_h_blood / Q_H}

def rodgers_rowland_kp(logp, pka, is_base, fu_plasma, tissue):
    """Tissue:plasma partition coefficient from tissue composition.

    tissue: dict with fw (water), fnl (neutral lipid), fnp (neutral
    phospholipid), ap (acidic phospholipid, mEq/g), fiw (intracellular water).
    Simplified; the published equations distinguish more compartments.
    """
    pH_p, pH_iw = 7.4, 7.0
    P = 10 ** logp
    if is_base:
        X = 1 + 10 ** (pka - pH_iw)
        Y = 1 + 10 ** (pka - pH_p)
        kp = (X / Y) * tissue["fiw"] + tissue["fw"] \
             + (P * tissue["fnl"] + (0.3 * P + 0.7) * tissue["fnp"]) / Y \
             + tissue["ap"] * 10 ** (pka - pH_iw) / Y
    else:
        X = 1 + 10 ** (pH_iw - pka)
        Y = 1 + 10 ** (pH_p - pka)
        kp = (X / Y) * tissue["fiw"] + tissue["fw"] \
             + (P * tissue["fnl"] + (0.3 * P + 0.7) * tissue["fnp"]) / Y
    return kp * fu_plasma
```

The `fu_inc` argument is the one that most often explains an under-predicted clearance. A compound with cLogP 4 binds substantially to hepatocytes and to the incubation plate, so the nominal concentration overestimates the free concentration driving metabolism, and the measured CLint underestimates the true intrinsic clearance. Correcting for incubation binding — measured, or predicted from logP by the Austin or Hallifax–Houston relationships — is routine in well-run DMPK groups and omitted often enough in the literature to be a recognized source of IVIVE discrepancy.

## 2. Transporters and drug–drug interactions

The regulatory expectation for a new molecular entity, from the FDA and EMA DDI guidances, is assessment of interaction with a defined set of enzymes and transporters:

| Class | Members assessed | Why |
|---|---|---|
| CYP inhibition (reversible) | 1A2, 2B6, 2C8, 2C9, 2C19, 2D6, 3A4/5 | victim drugs' clearance |
| CYP inhibition (time-dependent) | chiefly 3A4 | irreversible; larger magnitude |
| CYP induction | 1A2, 2B6, 3A4 (via AhR, CAR, PXR) | loss of victim efficacy |
| Efflux transporters | P-gp, BCRP | absorption, CNS and biliary clearance |
| Hepatic uptake | OATP1B1, OATP1B3 | statin and other victim exposure |
| Renal | OAT1, OAT3, OCT2, MATE1, MATE2-K | renal clearance, nephrotoxicity |

The decision metric for whether a clinical DDI study is required is a basic static model: the ratio $R_1 = 1 + I_{max,u}/K_i$ for reversible inhibition, with mechanistic static and PBPK models used when the basic model flags a potential interaction.

```python
def ddi_basic_model(i_max_unbound_uM, ki_uM, is_gut_cyp3a=False,
                    i_gut_uM=None, threshold=1.02):
    """FDA basic static model for reversible inhibition.
    R1 > 1.02 (systemic) or R1,gut > 11 triggers further evaluation."""
    r1 = 1.0 + i_max_unbound_uM / ki_uM
    out = {"R1": r1, "further_evaluation": r1 >= threshold}
    if is_gut_cyp3a and i_gut_uM is not None:
        r1_gut = 1.0 + i_gut_uM / ki_uM        # I_gut = dose / 250 mL
        out["R1_gut"] = r1_gut
        out["further_evaluation"] = out["further_evaluation"] or r1_gut >= 11.0
    return out

def tdi_r_value(k_inact_per_h, ki_app_uM, i_max_unbound_uM,
                k_deg_per_h=0.0193):
    """Time-dependent inhibition. k_deg for hepatic CYP3A4 ~0.0193/h
    (t1/2 ~36 h). R > 1.25 triggers further evaluation."""
    num = k_obs = k_inact_per_h * i_max_unbound_uM / (ki_app_uM + i_max_unbound_uM)
    return {"k_obs_per_h": k_obs,
            "R": (k_deg_per_h + k_obs) / k_deg_per_h,
            "further_evaluation": (k_deg_per_h + k_obs) / k_deg_per_h >= 1.25}
```

Time-dependent inhibition deserves separate attention because its magnitude is set by enzyme resynthesis rather than by drug clearance: the interaction persists after the inhibitor is gone, for roughly the enzyme's turnover half-life (~36 h for hepatic CYP3A4). A compound with modest reversible inhibition and significant TDI produces a larger and longer clinical interaction than its $K_i$ suggests.

## 3. PBPK

A physiologically based pharmacokinetic model represents the body as compartments corresponding to real organs, connected by blood flow, each with its own volume, composition and clearance processes. For a perfusion-limited tissue $i$:

$$V_i \frac{\mathrm{d}C_i}{\mathrm{d}t} = Q_i\left(C_{art} - \frac{C_i}{K_{p,i}/R_{bp}}\right) - \mathrm{CL}_{int,i} \cdot f_{u} \cdot \frac{C_i}{K_{p,i}}$$

The appeal over compartmental PK is that the parameters are physiological and therefore transferable: changing from an adult to a child, or from a healthy subject to a cirrhotic patient, means changing organ volumes, blood flows and enzyme abundances, all of which are tabulated, rather than refitting the model.

```python
import numpy as np
from scipy.integrate import solve_ivp

# Simplified adult male: volumes (L) and flows (L/h)
TISSUES = {
    "lung":    {"V": 0.5,  "Q": 312.0},
    "liver":   {"V": 1.8,  "Q": 90.0},    # total hepatic (portal + arterial)
    "kidney":  {"V": 0.31, "Q": 66.0},
    "gut":     {"V": 1.2,  "Q": 60.0},
    "muscle":  {"V": 29.0, "Q": 45.0},
    "adipose": {"V": 14.5, "Q": 15.0},
    "brain":   {"V": 1.45, "Q": 42.0},
    "rest":    {"V": 10.0, "Q": 54.0},
}
V_ART, V_VEN, CO = 1.7, 3.4, 312.0

def pbpk_iv(dose_mg, mw, kp, fu_plasma, clint_liver_L_per_h,
            cl_renal_L_per_h=0.0, bp_ratio=1.0, t_end_h=24.0):
    """Perfusion-limited whole-body PBPK, IV bolus.
    kp: tissue:plasma partition coefficients, one per tissue in TISSUES."""
    names = list(TISSUES)
    idx = {n: i for i, n in enumerate(names)}
    n_t = len(names)
    dose_umol = dose_mg * 1e3 / mw

    def rhs(t, y):
        C = y[:n_t]
        C_art, C_ven = y[n_t], y[n_t + 1]
        dC = np.zeros(n_t)
        venous_return = 0.0
        for name in names:
            i = idx[name]
            Q, V = TISSUES[name]["Q"], TISSUES[name]["V"]
            c_out = C[i] / (kp[name] / bp_ratio)
            inflow = C_art if name != "liver" else (
                # liver receives arterial blood plus gut venous outflow
                (TISSUES["gut"]["Q"] * C[idx["gut"]] / (kp["gut"] / bp_ratio)
                 + (Q - TISSUES["gut"]["Q"]) * C_art) / Q)
            elim = 0.0
            if name == "liver":
                elim = clint_liver_L_per_h * fu_plasma * C[i] / kp[name]
            if name == "kidney":
                elim = cl_renal_L_per_h * fu_plasma * C[i] / kp[name]
            dC[i] = (Q * (inflow - c_out) - elim) / V
            if name != "gut":                       # gut drains to liver
                venous_return += Q * c_out
        dC_art = CO * (C[idx["lung"]] / (kp["lung"] / bp_ratio) - C_art) / V_ART
        dC_ven = (venous_return - CO * C_ven) / V_VEN
        return np.r_[dC, dC_art, dC_ven]

    y0 = np.zeros(n_t + 2)
    y0[n_t + 1] = dose_umol / V_VEN                 # IV bolus into venous blood
    sol = solve_ivp(rhs, (0, t_end_h), y0, rtol=1e-8, atol=1e-12,
                    t_eval=np.linspace(0, t_end_h, 400))
    plasma = sol.y[n_t + 1] / bp_ratio
    return {"t": sol.t, "plasma_uM": plasma,
            "auc_uM_h": float(np.trapezoid(plasma, sol.t)),
            "cmax_uM": float(plasma.max()),
            "tissue_uM": {n: sol.y[idx[n]] for n in names}}
```

**Where PBPK is accepted regulatorily.** Enzyme-mediated DDI prediction is the established use: PBPK-predicted DDIs have supported label claims and, in multiple cases, replaced dedicated clinical DDI studies. Paediatric first-dose selection is the second accepted use. Both have in common that the mechanism is well characterized and the extrapolation is across parameters that are tabulated.

**Where it is weaker.** Transporter-mediated DDIs, because transporter abundances and in vitro-to-in vivo scaling factors are much less well established than those for CYPs. Absorption of poorly soluble compounds, because dissolution and precipitation in the gut are hard to parameterize. Organ impairment, where the disease changes multiple parameters simultaneously. And any prediction involving a tissue whose $K_p$ has not been measured.

## 4. First-in-human dose projection

Two frameworks, used together.

**NOAEL-based** (the default for most small molecules, per the FDA 2005 guidance): take the no-observed-adverse-effect-level in the most sensitive relevant species, convert to a human equivalent dose by body-surface-area scaling (divide by the species' $K_m$ factor: 6.2 for rat, 1.8 for dog, 3.1 for cynomolgus), and apply a safety factor of 10 to obtain the maximum recommended starting dose.

$$\mathrm{MRSD} = \frac{\mathrm{HED}_{\text{most sensitive species}}}{10}, \qquad
\mathrm{HED} = \frac{\mathrm{NOAEL}}{K_m^{\text{animal}} / K_m^{\text{human}}}$$

**MABEL-based** (minimal anticipated biological effect level): derive the dose producing minimal pharmacological activity from receptor occupancy and in vitro potency, and start below it. Required for agents with a plausible risk of severe on-mechanism toxicity — agonistic antibodies, T-cell engagers, cytokines. The TGN1412 trial, in which all six volunteers developed life-threatening cytokine release syndrome at 1/500 of the dose safe in macaques (Ch. 368), is why MABEL exists; the NOAEL approach failed because the species difference was pharmacological rather than toxicological.

```python
import numpy as np

KM = {"human": 37.0, "rat": 6.0, "mouse": 3.0, "dog": 20.0,
      "monkey": 12.0, "rabbit": 12.0}

def hed_from_noael(noael_mg_per_kg, species, human_weight_kg=60.0):
    """Body-surface-area scaling (FDA 2005). Returns HED in mg/kg and mg."""
    factor = KM[species] / KM["human"]
    hed = noael_mg_per_kg * factor
    return {"hed_mg_per_kg": hed, "hed_mg": hed * human_weight_kg,
            "scaling_factor": factor}

def mrsd(noael_by_species, human_weight_kg=60.0, safety_factor=10.0):
    heds = {s: hed_from_noael(n, s, human_weight_kg) for s, n in
            noael_by_species.items()}
    most_sensitive = min(heds, key=lambda s: heds[s]["hed_mg_per_kg"])
    h = heds[most_sensitive]["hed_mg_per_kg"]
    return {"most_sensitive_species": most_sensitive,
            "hed_mg_per_kg": h,
            "mrsd_mg_per_kg": h / safety_factor,
            "mrsd_mg": h / safety_factor * human_weight_kg,
            "all_species_hed": {s: v["hed_mg_per_kg"] for s, v in heds.items()}}

def mabel_dose(target_ec_free_nM, mw, v_central_L=3.0, fu_plasma=0.05,
               safety_factor=10.0):
    """Dose giving a peak free concentration at the minimal effective
    concentration, divided by a safety factor. Use for agonists and any
    agent with on-mechanism severe toxicity risk."""
    c_total_nM = target_ec_free_nM / fu_plasma
    dose_umol = c_total_nM * 1e-3 * v_central_L
    dose_mg = dose_umol * mw / 1000.0
    return {"dose_at_mec_mg": dose_mg,
            "mabel_starting_dose_mg": dose_mg / safety_factor}

print(mrsd({"rat": 50.0, "dog": 10.0}))
```

```
{'most_sensitive_species': 'dog', 'hed_mg_per_kg': 5.405405405405405,
 'mrsd_mg_per_kg': 0.5405405405405406, 'mrsd_mg': 32.43243243243244,
 'all_species_hed': {'rat': 8.108108108108109, 'dog': 5.405405405405405}}
```

Where the two approaches disagree, the lower dose governs. For a biologic with agonist activity they typically disagree by orders of magnitude, and the MABEL dose is the one to use.

## 5. Prediction quality

| Parameter | Typical prospective accuracy |
|---|---|
| Fraction unbound | within 2–3 fold; worse below $f_u$ 0.01 where the assay itself degrades |
| $V_{ss}$ | within 2-fold for ~70–80% of compounds (Rodgers–Rowland from physicochemistry) |
| Hepatic CL from hepatocytes | systematic under-prediction, 2–5 fold, improved but not eliminated by incubation-binding correction |
| $F_a$ from permeability | within 2-fold for passively absorbed compounds; poor for efflux substrates and low-solubility compounds |
| Human $t_{1/2}$ | within 2-fold for ~50–70% of compounds |
| CYP-mediated DDI magnitude by PBPK | within 2-fold for the majority; the strongest PBPK application |
| Transporter-mediated DDI | weaker; scaling factors poorly established |
| Tissue concentration | poor without measurement, except for well-perfused tissues |

The persistent under-prediction of hepatic clearance from in vitro data is the field's longest-standing unresolved discrepancy; proposed causes include incubation binding, loss of enzyme activity in suspension, unstirred water layer effects, and contributions from extrahepatic and non-CYP metabolism. Empirical scaling factors are used in practice and are an admission that the mechanistic account is incomplete.

The practical rule: PBPK is strong where the extrapolation is across physiology with a mechanism that is characterized, and weak where it is across a mechanism that is not. Use it for DDIs and paediatrics; measure, rather than predict, tissue exposure where tissue exposure is the question.
