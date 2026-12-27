# Chapter 413 - Real-World Evidence

- [The data and what each source omits](#the-data-and-what-each-source-omits)
- [Confounding and the forms it takes](#confounding-and-the-forms-it-takes)
- [Target trial emulation](#target-trial-emulation)
- [External control arms](#external-control-arms)
- [What RWE is reliably good for](#what-rwe-is-reliably-good-for)

## The data and what each source omits

Real-world data is health data collected outside a randomized trial. The sources differ in what they capture and, more importantly, in what they systematically miss.

| Source | Captures | Systematically misses |
|---|---|---|
| Administrative claims | every billed encounter, diagnosis codes, dispensed prescriptions, costs | clinical values (labs, vitals, stage), inpatient drug administration, over-the-counter and sample drugs, anything not billed, patients who change insurer |
| Electronic health records | labs, vitals, notes, orders, imaging | care delivered outside the network, adherence, outcomes after transfer, death unless linked |
| Registries | disease-specific detail, often prospective | non-enrolled patients; enrolment is selective |
| Pharmacy dispensing | fills and refill timing | whether the drug was taken |
| Mortality files | death and cause | timing precision varies; linkage is incomplete |
| Patient-generated / wearable | continuous physiology, behaviour | device non-wear, selection by device ownership |

The two omissions that defeat most analyses are **death** and **loss to follow-up**. An EHR dataset in which patients disappear from the record contains no distinction between death, recovery, transfer and insurance change, and any time-to-event analysis is uninterpretable without mortality linkage. Claims data has better capture of disenrolment but no clinical detail.

## Confounding and the forms it takes

**Confounding by indication** is the dominant threat: the reason a patient received a treatment is associated with their prognosis. Sicker patients receive more aggressive therapy, so naive comparison makes the aggressive therapy look harmful.

**Healthy-adherer bias** is the one that calibrates the field's credibility. Across multiple randomized trials, patients adherent to *placebo* have substantially lower mortality than non-adherent placebo patients — the coronary drug project found roughly 15% versus 28% five-year mortality for good and poor adherers to placebo, and the association persisted after adjustment for 40 baseline covariates. Adherence is a marker of unmeasured health behaviour that no covariate set captures, and any observational comparison of treated versus untreated inherits it.

**Immortal time bias** arises when the exposure definition requires surviving long enough to be exposed. If "treated" means receiving the drug at any point during follow-up, then treated patients must have survived to that point, and the unexposed person-time before treatment is misclassified. This single error has produced a long series of spurious observational benefits, and target trial emulation, below, avoids it by construction.

**Depletion of susceptibles** biases prevalent-user designs: patients already tolerating a drug have been selected for not having had an early adverse event, so a prevalent-user cohort understates early harm.

```python
import numpy as np
import pandas as pd

def detect_immortal_time(df, treatment_start="tx_start_date",
                         cohort_entry="index_date", exit="exit_date",
                         event="died"):
    """Quantify the immortal person-time that a naive 'ever treated'
    definition would misclassify as exposed."""
    d = df.copy()
    treated = d[treatment_start].notna()
    immortal_days = (d.loc[treated, treatment_start]
                     - d.loc[treated, cohort_entry]).dt.days
    total_fu = (d[exit] - d[cohort_entry]).dt.days
    return {
        "n_treated": int(treated.sum()),
        "median_immortal_days": float(immortal_days.median()),
        "total_immortal_person_years": float(immortal_days.sum() / 365.25),
        "total_person_years": float(total_fu.sum() / 365.25),
        "fraction_immortal": float(immortal_days.sum() / total_fu.sum()),
        "events_in_treated": int(d.loc[treated, event].sum()),
        "remedy": "classify person-time as unexposed until treatment start "
                  "(time-varying exposure), or match on time since entry",
    }

def negative_control_outcome(df, treatment, outcomes, covariates,
                             time="time", event_prefix="event_"):
    """A negative control outcome has no plausible causal relationship to
    the treatment. A non-null association indicates residual confounding
    and bounds how much of the primary association is causal."""
    from lifelines import CoxPHFitter
    rows = []
    for outcome in outcomes:
        cols = [treatment] + covariates + [time, f"{event_prefix}{outcome}"]
        fit = CoxPHFitter().fit(df[cols], time, f"{event_prefix}{outcome}")
        hr = float(np.exp(fit.params_[treatment]))
        ci = [float(x) for x in np.exp(fit.confidence_intervals_.loc[treatment])]
        rows.append({"outcome": outcome, "hr": hr, "ci_low": ci[0],
                     "ci_high": ci[1],
                     "null_excluded": not (ci[0] <= 1.0 <= ci[1])})
    return pd.DataFrame(rows)
```

Negative control outcomes are the most useful single diagnostic available and are under-used. If the treatment appears to reduce the risk of an outcome it cannot plausibly affect — fractures, motor vehicle accidents, outcomes before treatment initiation — the analysis has residual confounding of that magnitude, and the primary estimate must be discounted accordingly.

## Target trial emulation

The framework (Hernán and Robins; see also Part XXXVI) specifies the randomized trial that would answer the question, then emulates each of its components in the observational data. Its value is that it forces every design decision to be made explicitly, and the common biases arise precisely from leaving them implicit.

| Protocol component | What must be specified | Bias if left implicit |
|---|---|---|
| Eligibility criteria | assessed at and only at baseline | selection on post-baseline information |
| Treatment strategies | including duration, switching, discontinuation rules | ill-defined exposure |
| Assignment procedure | the covariates on which exchangeability is assumed | confounding |
| Follow-up start | **must coincide with eligibility and treatment assignment** | immortal time bias |
| Outcome | measured identically in both groups | differential ascertainment |
| Causal contrast | intention-to-treat or per-protocol | mismatched estimand |
| Analysis plan | adjustment method, censoring handling | informative censoring |

The fourth row — time zero alignment — is where the framework earns its keep. The requirement that eligibility, treatment assignment and follow-up start all coincide eliminates immortal time bias by construction. Several prominent observational findings that randomized trials later contradicted have been re-analysed under target trial emulation and the discrepancy attributed to this misalignment; the hormone-replacement-therapy case, in which observational studies showed cardiovascular benefit and the Women's Health Initiative showed harm, largely reconciles once the emulation aligns time zero and restricts to new users.

**New-user active-comparator design** is the practical embodiment: compare patients initiating drug A with patients initiating drug B for the same indication, both at initiation. The active comparator addresses confounding by indication (both groups were judged to need treatment) and the new-user requirement addresses both immortal time and depletion of susceptibles.

```python
import numpy as np
import pandas as pd

def emulate_target_trial(data, eligibility_fn, strategies, time_zero_col,
                         outcome_col, covariates, washout_days=365):
    """New-user active-comparator emulation skeleton.
    Every step corresponds to a protocol component; the assertion enforces
    the alignment that prevents immortal time bias."""
    d = data[data.apply(eligibility_fn, axis=1)].copy()

    # New-user requirement: no exposure to either strategy in the washout
    d = d[d["days_since_any_prior_exposure"] > washout_days]

    # Time zero == initiation == eligibility assessment == follow-up start
    d["time_zero"] = d[time_zero_col]
    assert (d["time_zero"] == d["eligibility_assessed"]).all(), \
        "time zero must coincide with eligibility assessment"
    assert (d["time_zero"] == d["followup_start"]).all(), \
        "follow-up must start at time zero"

    d = d[d["initiated_strategy"].isin(strategies)]

    # Covariates measured strictly before time zero
    pre_baseline = [c for c in covariates if d[f"{c}_measured_before_tz"].all()]
    dropped = sorted(set(covariates) - set(pre_baseline))

    return {"n": len(d), "by_strategy": d["initiated_strategy"].value_counts().to_dict(),
            "covariates_used": pre_baseline,
            "covariates_dropped_post_baseline": dropped,
            "note": "post-baseline covariates are colliders or mediators; "
                    "adjusting for them introduces bias"}
```

## External control arms

An external control arm replaces a concurrent randomized control with patients from another source: a historical trial, a registry, or real-world data.

**When regulators have accepted them**, from the FDA's and EMA's actual decisions, the conditions recur:

1. **A rare disease where randomization is infeasible**, because the population cannot support two arms.
2. **A well-characterized, highly predictable natural history**, so the counterfactual outcome is known with little uncertainty. This is the critical condition.
3. **An objective, unambiguous endpoint** measured the same way in both sources — overall survival, or an objective response assessed by the same criteria.
4. **A large effect size**, large enough that residual confounding cannot plausibly explain it.
5. **No effective available therapy**, so the control arm would receive supportive care only.

Oncology accounts for most accepted instances: blinatumomab in relapsed/refractory B-cell precursor ALL was approved with a single-arm trial supported by a historical comparison assembled from patient-level data across multiple study groups, and several tissue-agnostic and rare-tumour approvals rest on single-arm data with external context. Gene therapies for rare monogenic disease follow the same pattern.

**Where they fail**, and the failure is predictable from the conditions above:

- **Time trends in supportive care.** A historical control from five years ago received different supportive care, and improvements in supportive care alone can produce an apparent treatment effect.
- **Differential endpoint ascertainment.** Progression assessed by investigators on a protocol schedule and progression recorded in routine care are different measurements, and the schedule difference alone biases progression-free survival.
- **Unmeasured prognostic factors.** Trial patients have performance status, staging and molecular characterization that routine-care patients may not.
- **Selection into the trial.** Trial participants are healthier than the general patient population with the same diagnosis, a difference that no adjustment on measured covariates removes.

Quantitative bias analysis is the appropriate response where an external control is used: specify a plausible range for the unmeasured confounder's prevalence and effect, and report how large it would have to be to explain the observed effect.

```python
import numpy as np

def e_value(hr, ci_bound_nearest_null=None):
    """VanderWeele-Ding E-value: the minimum strength of association, on the
    risk-ratio scale, that an unmeasured confounder would need with both
    treatment and outcome to explain away the observed effect.

    The CI E-value uses the confidence limit NEAREST the null (the upper
    limit for a protective HR), not the point estimate's side.
    """
    def ev(rr):
        rr = 1.0 / rr if rr < 1 else rr
        return rr + np.sqrt(rr * (rr - 1.0))
    out = {"e_value_point": round(float(ev(hr)), 2)}
    if ci_bound_nearest_null is not None:
        b = ci_bound_nearest_null
        if (hr < 1 and b >= 1) or (hr > 1 and b <= 1):
            out["e_value_ci"] = 1.0          # CI crosses the null
        else:
            out["e_value_ci"] = round(float(ev(b)), 2)
    return out

for hr, near_null in [(0.80, 0.92), (0.50, 0.65), (0.30, 0.45)]:
    print(f"HR {hr} (CI nearest null {near_null}): {e_value(hr, near_null)}")
```

```
HR 0.8 (CI nearest null 0.92): {'e_value_point': 1.81, 'e_value_ci': 1.39}
HR 0.5 (CI nearest null 0.65): {'e_value_point': 3.41, 'e_value_ci': 2.45}
HR 0.3 (CI nearest null 0.45): {'e_value_point': 6.12, 'e_value_ci': 3.87}
```

An HR of 0.8 has a point E-value of 1.81 and a confidence-limit E-value of 1.39: an unmeasured confounder associated with both treatment and outcome at RR 1.39 would push the interval across the null, and confounders of that strength are ubiquitous in observational data — the healthy-adherer association above is larger than that on its own. An HR of 0.3 requires a confounder at RR 6.12 to nullify the point estimate and 3.87 to nullify the interval, which is implausible for most unmeasured factors. **This is the quantitative content of condition 4 above**, and it is why external controls are accepted for large effects and not for modest ones.

## What RWE is reliably good for

Independent of the controversies about comparative effectiveness:

- **Safety signal detection and characterization.** The largest, most settled use. Sentinel, EU PAS and the equivalent systems detect rare adverse events at a scale no trial reaches, and the comparison is usually within-person (self-controlled case series, case-crossover), which removes time-invariant confounding by design.
- **Natural history characterization**, which is what makes an external control possible in the first place.
- **Feasibility and trial design inputs**: prevalence, event rates, standard-of-care patterns, eligibility yield.
- **Label expansion for dosing, paediatric or geriatric populations**, where the comparison is of exposure rather than of effect.
- **Post-approval effectiveness in populations excluded from trials**, with the limitations stated rather than elided.

The self-controlled designs deserve emphasis because they are the strongest observational tool available and are under-used outside pharmacoepidemiology. A self-controlled case series compares a patient's exposed and unexposed person-time to themselves, eliminating all time-invariant confounding — genotype, sex, chronic comorbidity, health behaviour — without measuring any of it. It requires a transient exposure and an acute outcome, which limits its scope, and within that scope it is closer to a randomized comparison than any adjustment method on between-person data.
