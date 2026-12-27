# Chapter 307 - Systems Approaches to Engineered Therapeutics

- [Cell-therapy kinetics](#cell-therapy-kinetics)
- [Memory composition as the design variable](#memory-composition-as-the-design-variable)
- [Gene therapy: a chain anchored at one end](#gene-therapy-a-chain-anchored-at-one-end)
- [Immunogenicity as a dynamic process](#immunogenicity-as-a-dynamic-process)
- [Cytokine release syndrome and a validation protocol worth copying](#cytokine-release-syndrome-and-a-validation-protocol-worth-copying)
- [Dynamic labelling and decision support](#dynamic-labelling-and-decision-support)
- [Joining delivery to endpoints](#joining-delivery-to-endpoints)

Pharmacokinetics assumes the administered quantity sets the exposure. Engineered therapeutics break that assumption in two different ways. A cell product replicates after infusion, so exposure is produced by the patient and the product's composition rather than by the dose. A gene therapy installs a transgene that produces protein for years, so exposure is set by how many cells were transduced and how long they survive immune surveillance. In both cases the quantity a clinician controls is several steps removed from the quantity that determines effect, and a model is the only way to connect them.

## Cell-therapy kinetics

The empirical result that forces the issue comes from the registration analysis of tisagenlecleucel. Stein, Grupp, Levine and colleagues (*CPT Pharmacometrics Syst. Pharmacol.* 8:285–295, 2019) pooled the ELIANA (NCT02435849) and ENSIGN (NCT02228096) phase II trials in paediatric and young-adult relapsed/refractory B-ALL — 90 patients, 836 transgene measurements, 43 below the limit of quantification — and fitted an expansion–contraction model adapted from murine lymphocyte-response work: exponential expansion at rate ρ up to T<sub>max</sub>, then biexponential contraction at rates α and β. The estimates were a doubling time of 0.78 days, T<sub>max</sub> at 9.3 days, 3,900-fold expansion, C<sub>max</sub> of 24,000 DNA copies/µg, an initial decline half-life of 4.3 days and a terminal half-life of 220 days flagged as uncertain because follow-up extended only about a year.

**No dose–exposure relationship was detected.** Within the administered dose range, how many cells were infused did not predict how many were present at peak. That single finding is why cell therapy needs a different modelling framework rather than a recalibrated PK model: the determinants of exposure are the product's differentiation state, the lymphodepletion, the antigen burden and the patient's T cell biology, none of which appear in a dose.

```python
import numpy as np
from scipy.optimize import least_squares


def expansion_contraction(t, rho, t_max, alpha, beta, frac_alpha, c0):
    """Transgene concentration: exponential expansion then biexponential decay.

    Continuity at t_max is enforced rather than fitted, so the peak is not a
    free parameter; fitting the peak separately lets the model absorb a single
    high measurement and inflates reported fold-expansion.
    """
    t = np.asarray(t, float)
    peak = c0 * np.exp(rho * t_max)
    out = np.where(
        t <= t_max,
        c0 * np.exp(rho * t),
        peak * (frac_alpha * np.exp(-alpha * (t - t_max))
                + (1.0 - frac_alpha) * np.exp(-beta * (t - t_max))))
    return out


def fit_cellular_kinetics(t_obs, y_obs, lloq, p0=None):
    """Least squares on log concentration with M3-style BLQ handling.

    Below-quantification points are informative about the contraction phase
    and discarding them biases the terminal half-life upward; they enter here
    as one-sided residuals that penalise only predictions above the LLOQ.
    """
    t_obs, y_obs = np.asarray(t_obs, float), np.asarray(y_obs, float)
    blq = y_obs < lloq

    def residual(p):
        rho, t_max, alpha, beta, frac, c0 = np.exp(p[:1]), p[1], *np.exp(p[2:4]), \
            1.0 / (1.0 + np.exp(-p[4])), np.exp(p[5])
        pred = expansion_contraction(t_obs, rho[0], t_max, alpha, beta, frac, c0)
        r = np.where(blq,
                     np.clip(np.log(pred) - np.log(lloq), 0, None),
                     np.log(pred) - np.log(np.maximum(y_obs, 1e-12)))
        return r

    start = p0 or [np.log(0.9), 9.0, np.log(0.16), np.log(0.003), 0.0, np.log(10.0)]
    sol = least_squares(residual, start, method="trf")
    rho, t_max, alpha, beta, frac, c0 = (np.exp(sol.x[0]), sol.x[1],
                                         np.exp(sol.x[2]), np.exp(sol.x[3]),
                                         1.0 / (1.0 + np.exp(-sol.x[4])),
                                         np.exp(sol.x[5]))
    return {"doubling_time_d": float(np.log(2) / rho), "t_max_d": float(t_max),
            "half_life_alpha_d": float(np.log(2) / alpha),
            "half_life_beta_d": float(np.log(2) / beta),
            "fold_expansion": float(np.exp(rho * t_max)), "c0": float(c0),
            "frac_alpha": float(frac)}


def exposure_metrics(params, horizon_d=28):
    """Cmax, Tmax and truncated/total AUC from fitted parameters.

    AUC(0-28) is reported alongside AUC(0-inf) because the terminal phase is
    estimated from the shortest-followed part of the data; a label that
    quotes AUC(0-inf) inherits the uncertainty of the beta estimate.
    """
    rho = np.log(2) / params["doubling_time_d"]
    a = np.log(2) / params["half_life_alpha_d"]
    b = np.log(2) / params["half_life_beta_d"]
    peak = params["c0"] * np.exp(rho * params["t_max_d"])
    f = params["frac_alpha"]

    auc_up = params["c0"] * (np.exp(rho * params["t_max_d"]) - 1.0) / rho
    auc_inf = auc_up + peak * (f / a + (1.0 - f) / b)
    tail = horizon_d - params["t_max_d"]
    auc_28 = auc_up + peak * (f * (1 - np.exp(-a * tail)) / a
                              + (1 - f) * (1 - np.exp(-b * tail)) / b)
    return {"cmax": float(peak), "tmax_d": float(params["t_max_d"]),
            "auc_0_28": float(auc_28), "auc_0_inf": float(auc_inf)}
```

The semimechanistic variant in the same paper replaces the second exponential with a mechanism: effector cells expand and then either die at rate α − k or convert to memory cells at rate k, with memory cells declining at β. That substitution is what makes the model actionable, because k and the memory compartment are properties of the infused product.

## Memory composition as the design variable

Joslyn, Huang, Miles, Hosseini and Ramanujan (Genentech, *npj Syst. Biol. Appl.* 2024) built the mechanistic version for TCR-transgenic T cell therapy in solid tumours: endogenous T cells plus several engineered memory subsets, tracked across blood, lymph nodes, tumour sites and other peripheral tissues, with lymphodepletion, proliferation, trafficking, differentiation and apoptosis as explicit processes. Patient-matched digital twins were fitted to circulating T cell kinetics from the trial of E7-targeting TCR-engineered T cells in metastatic HPV-associated epithelial cancers (Nagarsheth et al., *Nat. Med.* 2021), and the model's predictions were then compared against two pancreatic cancer patients treated with KRAS G12D-targeting T cells.

The finding is that stem cell-like memory T cells (T<sub>scm</sub>) determine both expansion and persistence, and that differences in T<sub>scm</sub> content account for much of the between-patient variability in cell kinetics. In-silico trials predicted that enriching the infused product for T<sub>scm</sub> improves persistence and could permit a lower dose.

This is the shape a useful model of an engineered therapeutic takes. The predicted lever — product composition — is a manufacturing parameter that can be changed, which is why it is worth modelling; the dose, which the kinetic analysis showed does not predict exposure, is not. The twin construction here satisfies identity and partial assimilation under the Ch. 303 criteria and is retrospective, so the prediction about T<sub>scm</sub> enrichment is a hypothesis generated by a model fitted to the same patients, not a validated forecast.

## Gene therapy: a chain anchored at one end

The gene-therapy chain is dose in vector genomes per kilogram → biodistribution across organs → vector genomes per diploid genome in the target cell → transgene transcription → protein → activity → clinical endpoint. Capsid tropism and barrier crossing set the second step (Ch. 431, Ch. 432) and are the dominant source of variation.

The modelling problem is that only the ends are measurable in a living patient. Dose is known exactly; serum transgene protein and the clinical endpoint are measured; vector genomes per cell in the target tissue almost never is, outside a biopsy-accessible organ. Every parameter in between is therefore identified only through its product with the others, so the chain is a single lumped transduction efficiency unless an intermediate is measured. A model that reports organ-level vector copy number from a serum protein measurement is reporting its own assumption about transcription per copy.

Two consequences are practical. Non-linearity between dose and transduction — receptor saturation, capsid-dose-dependent innate responses — cannot be distinguished from non-linearity between copy number and expression using only dose and serum protein, so a plateau in the exposure–response curve has at least two mechanistic explanations with different implications for whether a higher dose would help. And allometric scaling of a transduction efficiency from mouse to human carries the species-specificity problem of Ch. 299 directly into the dose prediction.

## Immunogenicity as a dynamic process

For engineered therapeutics, immunogenicity is not a safety footnote; it is one of the state variables that sets duration of effect.

Pre-existing neutralizing antibodies to the capsid gate eligibility and shift the effective dose, since neutralized particles never transduce. Capsid-specific CD8 T cells recognize transduced cells presenting capsid peptide and kill them, which produces delayed transaminitis and a decline in transgene expression weeks after dosing — an immune process on a timescale that a short trial can miss entirely and that corticosteroid prophylaxis is designed against. At high vector doses, complement activation and innate sensing produce acute toxicity that is dose-dependent in a way transduction is not. Prediction of the underlying epitopes and responses is Ch. 435.

The modelling pattern is an anti-drug-antibody or effector-cell state coupled back onto the quantity it destroys: onto clearance for a protein therapeutic, onto transduced-cell survival for a gene therapy, onto engineered-cell survival for an allogeneic cell product. The coupling makes expression decline a predicted consequence of an immune response rather than an empirical decay rate, which is what allows a prophylaxis schedule to be evaluated.

## Cytokine release syndrome and a validation protocol worth copying

CRS is the dose-limiting toxicity shared by T cell engagers, CAR-T and TCR-T, and it is the reason step-up dosing exists. Modelling it well requires a cytokine network, and cytokine networks are where QSP models most often become unfalsifiable: there are enough parameters to reproduce any severity ordering.

Besbassi (University of Antwerp, bioRxiv 10.64898/2026.05.05.722920) addresses this with a protocol rather than a better network. A PK-driven model links drug exposure to T cell activation to a macrophage-amplified cytokine network with STAT3 positive feedback; the 17 downstream amplification parameters are **shared and locked** across drugs, and only the T cell activation parameters differ. The network was calibrated on blinatumomab, structurally refined using TGN1412 as a disclosed development case, then locked and tested blind on OKT3. The locked network reproduced the observed CRS severity ordering across all three agents — a bispecific engager, a CD28 superagonist and an anti-CD3 antibody with activation-induced cell death — with no shared parameter refitted. The blind OKT3 prediction passed eight qualitative plausibility checks and placed three of three cytokine peaks inside published clinical ranges; tocilizumab rescue simulation reproduced five clinically documented phenomena; and swapping the T cell exhaustion rate between OKT3 and TGN1412 reversed the severity ordering in the expected direction.

The robustness analysis is what separates this from a tuned fit. An ABC-style accepted ensemble retained 692 of 5,000 sampled parameter sets (13.8%), a 2D stability map over the two threshold-setting parameters produced 0 wrong-order outcomes out of 900 combinations, and profile likelihood on the IL-6 feedback and clearance rates showed complementary asymmetric profiles — the two are identifiable as a ratio but not individually, which is exactly the stiff-combination finding Ch. 283 and Ch. 301 call for and which most QSP papers do not report. The author states that clinical validation remains pending, which is the correct status: the model has demonstrated that one mechanism suffices to order three drugs it was not jointly fitted to, and has not yet predicted a severity grade before it was observed.

```python
import numpy as np
from scipy.optimize import minimize


def optimise_step_up(simulate_cytokines, n_steps, target_dose, horizon_d,
                     il6_limit, occupancy_target, min_ratio=1.5):
    """Find a step-up schedule that reaches the target dose without exceeding
    an IL-6 ceiling.

    simulate_cytokines(doses, times) -> dict with 'il6' and 'occupancy' arrays.

    The constraint structure is the clinical one: the peak IL-6 ceiling is a
    hard bound, and reaching target occupancy by the horizon is the objective.
    Optimising the reverse - maximum occupancy subject to a soft toxicity
    penalty - produces schedules that trade a predictable grade 3 event for
    marginal exposure, which is not the trade a protocol may make.
    """
    times = np.arange(horizon_d, dtype=float)

    def schedule(x):
        # monotone non-decreasing steps ending at the target dose
        frac = np.cumsum(np.exp(x)) / np.sum(np.exp(x))
        return target_dose * frac

    def objective(x):
        doses = schedule(x)
        day = np.linspace(0, horizon_d, n_steps + 1)[:-1]
        full = np.zeros_like(times)
        for d, amount in zip(day, doses):
            full[int(d)] = amount
        out = simulate_cytokines(full, times)
        peak = float(np.max(out["il6"]))
        shortfall = max(0.0, occupancy_target - float(out["occupancy"][-1]))
        over = max(0.0, peak - il6_limit)
        ratios = doses[1:] / np.maximum(doses[:-1], 1e-12)
        spacing = np.sum(np.clip(min_ratio - ratios, 0, None) ** 2)
        return shortfall + 50.0 * over + 0.1 * spacing

    best = minimize(objective, np.zeros(n_steps), method="Nelder-Mead",
                    options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-6})
    doses = schedule(best.x)
    day = np.linspace(0, horizon_d, n_steps + 1)[:-1]
    return {"days": day, "doses": doses, "objective": float(best.fun)}
```

## Dynamic labelling and decision support

The endpoint of this work is a label that carries a function rather than a number: a dosing recommendation evaluated per patient from measured covariates, rather than a fixed milligrams-per-kilogram. Model-informed precision dosing is its current instantiation, and the honest state of it is in Ch. 302 — 22 published virtual-twin PBPK studies, 15 of them for precision dosing, all retrospective, pharmacodynamics in two, no machine learning. A model that is part of a label is also software with a regulatory lifecycle, change control and documentation obligations (Ch. 417), which is a substantial part of why the published work stops short of prospective use.

For engineered therapeutics the case for dynamic labelling is stronger than for small molecules, because the fixed number is demonstrably uninformative: a tisagenlecleucel dose does not predict tisagenlecleucel exposure. What would replace it is a product-composition specification plus a patient-specific prediction, which is exactly what the T<sub>scm</sub> result points at and exactly what has not been prospectively tested.

## Joining delivery to endpoints

A model that spans capsid to clinical endpoint is constructible — PBPK biodistribution (Ch. 433 for lipid nanoparticles, Ch. 431 for capsids), a transduction and expression layer, an immune layer, and a disease model — and its parameter count exceeds anything the clinical data identify. The identifiability problem compounds along the chain: each additional step multiplies uncertainty and adds parameters that only the step's own measurement could constrain.

The defensible construction is therefore the opposite of comprehensive. Model the chain only as far as there is a measurement to anchor each link, lump everything beyond into a single efficiency parameter with its profile likelihood reported, and state which links are lumped. The measurement that would most change this is quantification of vector genomes per cell in the human target tissue, since it is the one interior node of the chain that is currently invisible and that every dose prediction passes through.
