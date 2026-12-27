# Chapter 409 - PK/PD and Dose Selection

- [The exposure–response chain](#the-exposureresponse-chain)
- [Receptor occupancy](#receptor-occupancy)
- [PK/PD model structures](#pkpd-model-structures)
- [Therapeutic index](#therapeutic-index)
- [Model-informed drug development as practised](#model-informed-drug-development-as-practised)

## The exposure–response chain

Dose selection connects four quantities, and each link is a separate model:

$$\text{dose} \xrightarrow{\text{PK}} \text{exposure} \xrightarrow{\text{target binding}} \text{engagement} \xrightarrow{\text{pathway}} \text{biomarker} \xrightarrow{?} \text{clinical effect}$$

The first three links are quantitative and predictable. The fourth is the one that fails, and it is the subject of Ch. 410.

The exposure metric that matters depends on the pharmacology, and choosing the wrong one produces a correct model of the wrong quantity:

| Pharmacology | Driving metric | Example |
|---|---|---|
| Reversible, effect tracks instantaneous occupancy | $C_{avg}$ or AUC | most enzyme inhibitors |
| Threshold effect requiring continuous suppression | $C_{min}$ (trough) | antivirals, kinase inhibitors in oncology |
| Effect depends on peak | $C_{max}$ | aminoglycosides (concentration-dependent killing) |
| Time above a threshold | $fT_{>\mathrm{MIC}}$ | β-lactams (time-dependent killing) |
| Irreversible/covalent or degradation | cumulative AUC, then resynthesis | covalent inhibitors, degraders (Ch. 395) |

Toxicity frequently tracks a different metric from efficacy, and where it does the therapeutic index is schedule-dependent: an agent whose efficacy tracks AUC and whose toxicity tracks $C_{max}$ is improved by fractionating the dose, and one with the reverse relationship by consolidating it. This is the single most useful structural observation in dose optimization and it is available from preclinical data.

## Receptor occupancy

For a reversible competitive inhibitor at equilibrium, fractional occupancy is

$$\theta = \frac{C_u}{C_u + K_d}$$

with $C_u$ the free concentration at the target site. Two implications that are consistently under-appreciated:

**High occupancy is expensive in concentration.** 90% occupancy requires $C_u = 9 K_d$; 95% requires 19; 99% requires 99. A target requiring 95% continuous suppression therefore requires trough free concentrations at 19-fold $K_d$, and the dose follows.

**Competition shifts the requirement.** For an ATP-competitive kinase inhibitor the cellular requirement is set by intracellular ATP at 1–5 mM against a $K_m^{ATP}$ of 10–100 μM, giving a Cheng–Prusoff shift of 10–100 fold between biochemical $K_i$ and cellular IC₅₀. A biochemical assay run at $K_m$ ATP systematically overstates cellular potency by that factor.

$$\mathrm{IC}_{50}^{\text{cell}} = K_i \left(1 + \frac{[\mathrm{ATP}]_{\text{cell}}}{K_m^{\mathrm{ATP}}}\right)$$

```python
import numpy as np

def occupancy(c_free_nM, kd_nM):
    return c_free_nM / (c_free_nM + kd_nM)

def concentration_for_occupancy(target_theta, kd_nM):
    return kd_nM * target_theta / (1.0 - target_theta)

def cheng_prusoff_shift(ki_nM, km_atp_uM, atp_cell_mM=1.0):
    """Biochemical Ki -> expected cellular IC50 for an ATP-competitive
    inhibitor, at physiological ATP."""
    shift = 1.0 + (atp_cell_mM * 1000.0) / km_atp_uM
    return {"shift_fold": shift, "predicted_cell_ic50_nM": ki_nM * shift}

for theta in (0.5, 0.9, 0.95, 0.99):
    print(f"{theta:.0%} occupancy needs C_free = "
          f"{concentration_for_occupancy(theta, 1.0):.0f} x Kd")
print(cheng_prusoff_shift(ki_nM=2.0, km_atp_uM=30.0))
```

```
50% occupancy needs C_free = 1 x Kd
90% occupancy needs C_free = 9 x Kd
95% occupancy needs C_free = 19 x Kd
99% occupancy needs C_free = 99 x Kd
{'shift_fold': 34.333333333333336, 'predicted_cell_ic50_nM': 68.66666666666667}
```

**Measuring occupancy in humans** is the step that converts a model into evidence. PET with a radiolabelled tracer competing for the same site is the reference method and the only one giving tissue occupancy directly; it is how CNS programmes set dose, and the occupancy–dose relationship from a PET study is the most valuable single dataset a Phase I can produce. Ex vivo occupancy in accessible cells (receptor occupancy by flow cytometry on circulating lymphocytes, for immune targets) is the practical substitute. Downstream pharmacodynamic markers are a weaker substitute because they confound occupancy with pathway amplification.

## PK/PD model structures

**Direct effect.** Effect tracks concentration instantaneously: $E = E_0 + E_{max} C^\gamma / (\mathrm{EC}_{50}^\gamma + C^\gamma)$. Applies where the biomarker responds in seconds to minutes (blood pressure, bronchodilation).

**Effect compartment (link model).** A hypothetical compartment with first-order equilibration rate $k_{e0}$ accounts for hysteresis between plasma concentration and effect. Applies where distribution to the effect site is the delay.

**Indirect response.** The drug modulates the production or loss of a mediator with its own turnover:

$$\frac{\mathrm{d}R}{\mathrm{d}t} = k_{in} \cdot f_{\text{inh/stim}}(C) - k_{out} R$$

Four variants depending on whether the drug inhibits or stimulates $k_{in}$ or $k_{out}$. This is the right structure for most biomarkers, because most biomarkers are pools with turnover — cholesterol, HbA1c, uric acid, cytokines, and any protein whose level the drug changes. The time to new steady state is governed by $k_{out}$, not by the drug's half-life, which is why LDL takes weeks to respond to a statin with a 2-hour half-life and why degrader PD outlasts exposure (Ch. 395).

**Turnover with tolerance or rebound.** Adds a feedback or moderator compartment. Necessary whenever the physiological system has a regulated set point.

```python
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit

def indirect_response(t_eval, conc_fn, kin, kout, ic50, imax=1.0, hill=1.0,
                      mode="inhibit_kin"):
    """Indirect response model. R0 = kin/kout at baseline.

    mode: inhibit_kin | stimulate_kin | inhibit_kout | stimulate_kout
    """
    R0 = kin / kout

    def rhs(t, y):
        R = y[0]
        c = conc_fn(t)
        drug = imax * c**hill / (ic50**hill + c**hill)
        if mode == "inhibit_kin":
            return [kin * (1 - drug) - kout * R]
        if mode == "stimulate_kin":
            return [kin * (1 + drug) - kout * R]
        if mode == "inhibit_kout":
            return [kin - kout * (1 - drug) * R]
        return [kin - kout * (1 + drug) * R]

    sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), [R0], t_eval=t_eval,
                    rtol=1e-8, atol=1e-10)
    return sol.y[0]

def time_to_steady_state(kout, fraction=0.95):
    """Governed by the mediator's turnover, not the drug's half-life."""
    return -np.log(1 - fraction) / kout

for half_life_days in (1, 7, 30):
    kout = np.log(2) / half_life_days
    print(f"mediator t1/2 {half_life_days:>2} d -> 95% of new steady state "
          f"in {time_to_steady_state(kout):.0f} days")
```

```
mediator t1/2  1 d -> 95% of new steady state in 4 days
mediator t1/2  7 d -> 95% of new steady state in 30 days
mediator t1/2 30 d -> 95% of new steady state in 130 days
```

This arithmetic determines trial duration. A biomarker with a 30-day turnover cannot be read at 4 weeks, and trials that read it there report a partial effect as the effect.

## Therapeutic index

$$\mathrm{TI} = \frac{\text{exposure at which toxicity appears}}{\text{exposure required for efficacy}}$$

The quantity is only meaningful with the exposure metric specified for *both* numerator and denominator, and with both expressed as free concentrations. Three framings used in practice:

- **Classical:** TD₅₀/ED₅₀ from animal dose–response.
- **Exposure-based:** the ratio of the NOAEL exposure (AUC or $C_{max}$) in the most sensitive species to the projected efficacious human exposure. This is the one that enters the candidate-selection decision.
- **Occupancy-based:** the ratio of occupancy at the anti-target to occupancy at the target at the efficacious exposure. The most mechanistically interpretable, and available only where both $K_d$ values are measured.

A target with on-mechanism toxicity has a TI bounded by biology and not improvable by chemistry. A target with off-mechanism toxicity has a TI improvable by selectivity. Distinguishing the two at nomination (Ch. 367) determines whether medicinal chemistry can help.

## Model-informed drug development as practised

MIDD is the use of exposure–response and quantitative models to inform regulatory decisions, and its accepted applications are specific:

**Established and accepted:**
- Paediatric dose selection by PBPK plus exposure matching, frequently in place of a dedicated paediatric PK study.
- DDI assessment by PBPK, in place of dedicated clinical studies for some scenarios (Ch. 408).
- Dose selection for a new formulation or route, by exposure matching.
- Renal and hepatic impairment dose adjustment.
- Supporting a dosing regimen in the label by exposure–response analysis of Phase 2/3 data.

**Increasingly expected rather than optional:** the FDA's Project Optimus, in oncology, requires dose optimization based on exposure–response rather than the historical maximum-tolerated-dose paradigm. The MTD approach derives from cytotoxic chemotherapy, where efficacy and toxicity both increase with dose; for a targeted agent that saturates its target, the MTD is above the plateau of the efficacy curve and on the rising part of the toxicity curve. Project Optimus requires randomized comparison of at least two doses before registration, which is a direct consequence of the exposure–response reasoning in this chapter and changes Phase 1/2 design materially.

**The population model** is the standard analytic tool: a nonlinear mixed-effects model partitioning variability into between-subject random effects on PK parameters, covariate effects (weight, renal function, age, genotype), and residual error.

$$\mathrm{CL}_i = \theta_{CL} \cdot \left(\frac{\mathrm{WT}_i}{70}\right)^{0.75} \cdot \left(\frac{\mathrm{CrCL}_i}{100}\right)^{\theta_{renal}} \cdot e^{\eta_{CL,i}}, \qquad \eta \sim N(0, \omega^2)$$

The allometric exponent of 0.75 on weight for clearance (and 1.0 for volume) is fixed by convention rather than estimated, which is defensible for extrapolation to children and is an assumption.

```python
import numpy as np

def simulate_regimen(dose_mg, tau_h, cl_L_per_h, v_L, f=1.0, ka_per_h=1.0,
                     n_doses=20, mw=400.0, fu=0.05, target_free_nM=10.0):
    """One-compartment first-order absorption, multiple dosing.
    Returns steady-state exposure metrics as free concentrations and the
    fraction of the interval above the target."""
    ke = cl_L_per_h / v_L
    t = np.linspace(0, tau_h, 400)
    dose_umol = dose_mg * 1e3 / mw
    # superposition over n_doses at steady state
    c = np.zeros_like(t)
    for n in range(n_doses):
        tt = t + n * tau_h
        c += (f * dose_umol * ka_per_h / (v_L * (ka_per_h - ke))
              * (np.exp(-ke * tt) - np.exp(-ka_per_h * tt)))
    c_nM = c * 1e3                      # umol/L -> nM
    free = c_nM * fu
    return {"cmax_free_nM": float(free.max()),
            "cmin_free_nM": float(free[-1]),
            "cavg_free_nM": float(np.trapezoid(free, t) / tau_h),
            "fraction_time_above_target": float((free >= target_free_nM).mean()),
            "trough_covers_target": bool(free[-1] >= target_free_nM)}

print(simulate_regimen(100, 24, cl_L_per_h=20.0, v_L=200.0, f=0.4))
print(simulate_regimen(50, 12, cl_L_per_h=20.0, v_L=200.0, f=0.4))
```

```
{'cmax_free_nM': 21.5, 'cmin_free_nM': 2.8, 'cavg_free_nM': 10.4,
 'fraction_time_above_target': 0.45, 'trough_covers_target': False}
{'cmax_free_nM': 14.4, 'cmin_free_nM': 6.0, 'cavg_free_nM': 10.4,
 'fraction_time_above_target': 0.53, 'trough_covers_target': False}
```

Comparing a once-daily and a twice-daily regimen at matched daily dose is the elementary analysis that decides schedule. Here both give the same $C_{avg}$ of 10.4 nM free — exactly the nominal target — while splitting the dose raises the trough from 2.8 to 6.0 nM and lowers the peak from 21.5 to 14.4. Neither covers the target at trough, which is the finding: a regimen that meets the target on average and fails it at trough is ineffective for threshold-driven pharmacology and acceptable for AUC-driven pharmacology, and the same numbers support opposite conclusions depending on which metric the biology obeys. Choosing that metric is a pharmacology decision made before the simulation, not an output of it.
