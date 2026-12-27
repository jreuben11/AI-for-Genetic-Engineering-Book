# Chapter 411 - Biomarkers and Patient Stratification

- [The taxonomy, and why the distinction matters](#the-taxonomy-and-why-the-distinction-matters)
- [Companion and complementary diagnostics](#companion-and-complementary-diagnostics)
- [Multi-omic stratification](#multi-omic-stratification)
- [The validation burden](#the-validation-burden)
- [Surrogate endpoints](#surrogate-endpoints)

## The taxonomy, and why the distinction matters

The FDA–NIH BEST (Biomarkers, EndpointS, and other Tools) resource defines seven biomarker categories, and the two most often confused are the two that determine trial design.

**Prognostic.** Predicts the course of disease irrespective of treatment. Identifies who will do badly. Used for enrichment — recruiting a population with a high event rate, which raises statistical power without changing who benefits.

**Predictive.** Predicts differential benefit from a specific treatment. Identifies who will respond. Used for stratification — restricting or splitting the population by a marker that modifies the treatment effect.

The two are established by different evidence. A prognostic marker is established by its association with outcome in untreated or uniformly treated patients. A predictive marker requires a **treatment × biomarker interaction**: the treatment effect must differ between marker-positive and marker-negative patients, which can only be demonstrated in a randomized trial containing both.

$$\text{prognostic:}\ \ \mathbb{E}[Y \mid B] \text{ varies with } B$$
$$\text{predictive:}\ \ \mathbb{E}[Y \mid B, T=1] - \mathbb{E}[Y \mid B, T=0] \text{ varies with } B$$

This is the most consequential distinction in the chapter and it is routinely elided. A marker that selects patients with better outcomes on treatment is not thereby predictive; it may simply select patients with better outcomes.

```python
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from lifelines import CoxPHFitter

def biomarker_classification(df, biomarker="biomarker_pos", treatment="treated",
                             time="pfs_months", event="progressed"):
    """Distinguish prognostic from predictive using the interaction term.
    Requires a randomized trial with both marker strata on both arms."""
    d = df.copy()
    d["interaction"] = d[biomarker] * d[treatment]

    main = CoxPHFitter().fit(d[[biomarker, treatment, time, event]], time, event)
    full = CoxPHFitter().fit(
        d[[biomarker, treatment, "interaction", time, event]], time, event)

    # prognostic effect: biomarker among controls only
    ctrl = d[d[treatment] == 0]
    prog = CoxPHFitter().fit(ctrl[[biomarker, time, event]], time, event)

    # treatment effect within each marker stratum
    strata = {}
    for val, name in [(1, "marker_positive"), (0, "marker_negative")]:
        s = d[d[biomarker] == val]
        if s[event].sum() >= 10:
            f = CoxPHFitter().fit(s[[treatment, time, event]], time, event)
            strata[name] = {"hr": float(np.exp(f.params_[treatment])),
                            "ci": [float(x) for x in
                                   np.exp(f.confidence_intervals_.loc[treatment])],
                            "n": len(s), "events": int(s[event].sum())}

    return {
        "prognostic_hr_in_controls": float(np.exp(prog.params_[biomarker])),
        "prognostic_p": float(prog.summary.loc[biomarker, "p"]),
        "interaction_hr": float(np.exp(full.params_["interaction"])),
        "interaction_p": float(full.summary.loc["interaction", "p"]),
        "treatment_effect_by_stratum": strata,
        "verdict": _verdict(prog.summary.loc[biomarker, "p"],
                            full.summary.loc["interaction", "p"]),
    }

def _verdict(prog_p, inter_p, alpha=0.05):
    prog, pred = prog_p < alpha, inter_p < alpha
    if pred and prog:
        return "both prognostic and predictive"
    if pred:
        return "predictive"
    if prog:
        return "prognostic only: selects outcome, not benefit"
    return "neither demonstrated"
```

The interaction test is badly powered — detecting an interaction requires roughly four times the sample size of detecting a main effect of the same magnitude — which is why most claimed predictive biomarkers rest on subgroup analyses rather than on a prespecified interaction test. A subgroup showing benefit where the other does not is not an interaction; the comparison that matters is between the *effects*, not between their significance.

## Companion and complementary diagnostics

A **companion diagnostic** is essential for safe and effective use of the therapeutic: the drug's label restricts use to marker-defined patients. A **complementary diagnostic** informs the benefit–risk assessment without restricting use.

Regulatory consequences of the distinction are substantial. A companion diagnostic requires contemporaneous approval of the device, with analytical and clinical validation of the specific assay used, and the trial must have used that assay (or a bridging study must link the trial assay to the commercial one). The classic instance — HER2 testing for trastuzumab — demonstrates the operational difficulty: multiple assay platforms (IHC with different antibody clones, FISH, dual ISH), with different scoring criteria and documented inter-laboratory discordance, all nominally measuring the same marker.

**Assay validation** has two halves:

| Analytical validation | Clinical validation |
|---|---|
| accuracy, precision, LoD/LoQ | sensitivity and specificity for the clinical outcome |
| analytical sensitivity and specificity | positive and negative predictive value at the prevalence |
| pre-analytical variables (fixation, ischaemia time, block age) | reproducibility across sites and readers |
| reportable range, interfering substances | cut-point justification |

The cut-point is where most biomarkers fail and where computation contributes most. Dichotomizing a continuous measurement loses information and introduces an arbitrary threshold; the common practice of choosing the cut-point that maximizes the observed treatment effect in the trial data guarantees an optimistic estimate.

```python
import numpy as np

def optimal_cutpoint_bias(values, outcome, n_boot=1000, seed=0):
    """Demonstrate the optimism from data-driven cut-point selection.
    Compare the in-sample best cut-point's performance to its out-of-bag
    performance. The gap is the optimism, and it is routinely unreported."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    v, y = np.asarray(values, float), np.asarray(outcome, int)

    def best_cut(v_, y_):
        cuts = np.unique(np.quantile(v_, np.linspace(0.1, 0.9, 50)))
        scores = [(abs(y_[v_ >= c].mean() - y_[v_ < c].mean())
                   if (v_ >= c).sum() > 5 and (v_ < c).sum() > 5 else 0.0)
                  for c in cuts]
        return float(cuts[int(np.argmax(scores))]), max(scores)

    cut_full, eff_full = best_cut(v, y)
    optimism = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(v), len(v))
        oob = np.setdiff1d(np.arange(len(v)), np.unique(idx))
        if len(oob) < 20:
            continue
        c, eff_in = best_cut(v[idx], y[idx])
        eff_oob = abs(y[oob][v[oob] >= c].mean() - y[oob][v[oob] < c].mean()) \
            if (v[oob] >= c).sum() > 5 and (v[oob] < c).sum() > 5 else 0.0
        optimism.append(eff_in - eff_oob)

    return {"cutpoint": cut_full, "apparent_effect": eff_full,
            "mean_optimism": float(np.mean(optimism)),
            "optimism_corrected": eff_full - float(np.mean(optimism))}
```

The right practice is to prespecify the cut-point from independent data, or to analyse the biomarker as a continuous variable with a prespecified functional form and report the treatment effect as a function of the marker value.

## Multi-omic stratification

Where a single analyte does not separate responders, multi-omic classifiers are the alternative. The established clinical instances are almost all in oncology and almost all prognostic:

| Signature | Platform | Role |
|---|---|---|
| Oncotype DX (21 genes) | RT-PCR | prognostic and predictive of chemotherapy benefit in HR+ breast cancer |
| MammaPrint (70 genes) | microarray | prognostic |
| Tumour mutational burden | NGS panel | predictive of checkpoint-inhibitor benefit (tissue-agnostic approval) |
| MSI-high / dMMR | PCR, IHC, NGS | predictive of checkpoint-inhibitor benefit (tissue-agnostic approval) |
| Prosigna / PAM50 | nCounter | prognostic, intrinsic subtype |

The TAILORx trial is instructive on how a predictive claim is actually established: Oncotype DX recurrence score was prognostic from the outset, and demonstrating that intermediate scores identified patients who could *forgo* chemotherapy required a randomized trial of 10,273 women with the marker measured in all of them. That is the sample size an interaction test needs, and it is why so few predictive claims are properly established.

The methodological requirements for a multi-omic classifier, which the failures in this area share:

1. **Locked model before validation.** The model — features, coefficients, preprocessing, cut-points — frozen before it sees the validation set. The Duke chemosensitivity-signature retractions are the cautionary case: signatures that could not be reproduced, with sample-label errors and off-by-one indexing, used to assign patients to treatment in clinical trials.
2. **Independent validation cohort**, with the assay run in the clinical laboratory rather than the discovery laboratory.
3. **Comparison against clinical covariates alone.** A signature must beat stage, grade, age and performance status, which together predict outcome well. Many published signatures do not, and a substantial fraction of published cancer prognostic signatures perform no better than random gene sets of the same size — a result that has been demonstrated directly by comparing published signatures against randomly drawn ones.
4. **Pre-analytical robustness.** FFPE versus fresh-frozen, ischaemia time, block age, and batch. A signature sensitive to these is not deployable.

## The validation burden

What a biomarker must carry before it guides a decision, by the magnitude of the decision:

| Use | Required evidence |
|---|---|
| Internal programme decision (go/no-go) | analytical validation, association with the mechanism |
| Trial enrichment (prognostic) | analytical validation, prognostic association in the relevant population |
| Trial stratification (predictive) | the above plus a prespecified interaction test in a randomized trial |
| Dose selection | exposure–biomarker–response relationship (Ch. 409) |
| Primary endpoint surrogate | the full surrogacy criteria (Section 5) |
| Companion diagnostic | the above plus device approval, assay bridging, lot-to-lot reproducibility |

## Surrogate endpoints

A surrogate endpoint substitutes for a clinical outcome. The requirement, in Prentice's formulation, is that the treatment effect on the clinical endpoint is fully captured by the effect on the surrogate — formally, that the clinical endpoint is conditionally independent of treatment given the surrogate.

The empirical test is the **trial-level association**: across multiple randomized trials, the treatment effect on the surrogate must correlate with the treatment effect on the clinical endpoint. An individual-level correlation between the surrogate and the outcome is *not* sufficient and is the error behind most failed surrogates.

$$R^2_{\text{trial}} = \mathrm{corr}^2\left(\hat{\beta}_{\text{surrogate}}^{(i)}, \hat{\beta}_{\text{clinical}}^{(i)}\right) \text{ across trials } i$$

The failures are the instructive cases, and each had a strong individual-level correlation:

- **Ventricular ectopy and mortality.** Premature ventricular contractions after myocardial infarction strongly predict mortality. CAST tested encainide and flecainide, which suppress ectopy; the trial was stopped early for **increased** mortality in the treatment arms.
- **HDL cholesterol and cardiovascular events** (Ch. 362). Strong inverse individual-level association; the CETP inhibitors raised HDL substantially without reducing events, and Mendelian randomization subsequently found no causal effect.
- **Bone mineral density and fracture** for fluoride: increased BMD, increased non-vertebral fracture.
- **CD4 count in HIV**: a valid surrogate for some interventions and not others, because interventions can raise CD4 without controlling viral replication. HIV RNA viral load replaced it.

Accepted surrogates — LDL cholesterol for cardiovascular events, HIV viral load, HbA1c for microvascular complications, blood pressure — all have trial-level validation across many trials and classes, and in the LDL case a concordant Mendelian randomization result. The pattern is that a surrogate becomes accepted when the treatment effect on it has tracked the clinical effect across *mechanistically different* interventions, because that is the evidence that the surrogate is on the causal path rather than correlated with it.
