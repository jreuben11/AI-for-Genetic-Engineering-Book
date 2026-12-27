# Chapter 412 - Machine Learning in Clinical Trials

- [Where models enter a trial](#where-models-enter-a-trial)
- [Site and patient selection](#site-and-patient-selection)
- [Endpoint and dropout prediction](#endpoint-and-dropout-prediction)
- [Digital endpoints](#digital-endpoints)
- [Adaptive designs](#adaptive-designs)
- [Regulatory expectations, by application](#regulatory-expectations-by-application)

## Where models enter a trial

Six distinct applications, with very different regulatory status. The distinction that governs is whether the model's output affects a regulatory conclusion about safety, effectiveness or quality — if it does, the credibility framework of Ch. 417 applies; if it affects only operations, it does not.

| Application | Affects the regulatory conclusion? | Status |
|---|---|---|
| Site and investigator selection | no | operational; unregulated |
| Patient identification and pre-screening from records | no, if a clinician confirms eligibility | operational, with consent and privacy obligations |
| Automated eligibility determination | yes | requires credibility assessment |
| Endpoint adjudication or measurement | yes | requires validation; often a device |
| Dropout and enrolment forecasting | no | operational |
| Covariate adjustment and prognostic score in the analysis | yes | prespecified in the SAP; accepted, as the regulatory expectations below set out |
| Digital endpoint derivation | yes | requires full endpoint validation |

## Site and patient selection

**Site selection** models predict enrolment rate from historical trial performance, disease prevalence in the catchment, competing trials, and investigator track record. The gain is real and operational: enrolment is the dominant determinant of trial duration, and a substantial fraction of sites in a typical multi-centre trial enrol no patients at all.

The modelling caution is feedback. A model trained on historical enrolment ranks the sites that have historically enrolled, which are the large academic centres, which systematically under-represent the populations most affected by many diseases. Selecting sites by predicted enrolment therefore degrades the trial population's representativeness, and the FDA's diversity action plan requirements now pull in the opposite direction. The two objectives are in tension and the tension should be made explicit rather than resolved silently by the ranking.

**Patient pre-screening** from electronic health records matches structured and unstructured record content against eligibility criteria. The useful framing is as a recall-oriented retrieval problem: the model's job is to produce a candidate list that a coordinator reviews, so recall matters and precision matters only through reviewer workload.

```python
import numpy as np

def prescreening_tradeoff(y_true, scores, coordinator_capacity,
                          review_minutes=12.0):
    """Operating point for a pre-screening model.
    Threshold is set by review capacity, so report recall at that capacity
    rather than AUC, which is insensitive to where the threshold must sit."""
    y, s = np.asarray(y_true, int), np.asarray(scores, float)
    order = np.argsort(-s)
    y_sorted = y[order]
    k = min(coordinator_capacity, len(y))
    reviewed = y_sorted[:k]
    total_eligible = int(y.sum())
    return {
        "charts_reviewed": k,
        "eligible_found": int(reviewed.sum()),
        "recall_at_capacity": float(reviewed.sum() / max(total_eligible, 1)),
        "precision_at_capacity": float(reviewed.mean()),
        "reviewer_hours": k * review_minutes / 60.0,
        "eligible_missed": total_eligible - int(reviewed.sum()),
        "note": "a missed eligible patient is a lost enrolment; a false "
                "positive costs one chart review",
    }
```

The asymmetry in the note is the design point: the costs of the two error types differ by orders of magnitude, so the threshold should be set far toward recall, and a model tuned to maximize F1 or accuracy is tuned for the wrong objective.

Two obligations attach regardless of model quality. Screening identifiable records requires an appropriate legal basis and typically IRB approval with a waiver of authorization. And a model that systematically under-identifies eligible patients in a subgroup — because that subgroup's records are sparser, or coded differently, or in a different language — produces an unrepresentative trial population by a mechanism that is invisible in the aggregate performance metric. Report recall by subgroup.

## Endpoint and dropout prediction

**Dropout prediction** supports retention effort allocation and enrolment planning. Its value is operational, and its validity requirement is that the prediction not influence the outcome it predicts: if high-risk patients receive extra retention effort, the model's calibration degrades and the trial's arms may become differentially retained if the model's inputs correlate with treatment.

**Informative censoring** is the statistical issue that matters. If dropout depends on unobserved outcome — a patient who feels worse leaves the trial — then complete-case analysis is biased. Multiple imputation under missing-at-random assumes dropout is explained by observed covariates; pattern-mixture and selection models allow dependence on the unobserved outcome and require a sensitivity parameter. The ICH E9(R1) addendum on estimands requires that the handling of intercurrent events, including discontinuation, be specified in the estimand definition rather than treated as an analysis-stage decision, which is the correct framing: the question "what is being estimated" must be answered before the missing-data method is chosen.

```python
import numpy as np
import pandas as pd

def tipping_point_analysis(observed_effect, se, n_missing_treated,
                           n_missing_control, n_treated, n_control,
                           delta_range=np.linspace(0, 2, 41)):
    """Sensitivity to departures from missing-at-random: at what assumed
    penalty on missing treated outcomes does the conclusion reverse?
    Reporting the tipping point is more informative than reporting a single
    imputation result."""
    rows = []
    for delta in delta_range:
        # shift imputed outcomes in the treated arm by -delta (worse)
        shift = delta * n_missing_treated / n_treated
        adjusted = observed_effect - shift
        z = adjusted / se
        rows.append({"delta": float(delta), "adjusted_effect": float(adjusted),
                     "z": float(z), "significant": abs(z) > 1.96})
    df = pd.DataFrame(rows)
    tipped = df[~df.significant]
    return {"table": df,
            "tipping_delta": float(tipped.delta.iloc[0]) if len(tipped) else None,
            "interpretation": "the assumed penalty on missing treated "
                              "outcomes at which significance is lost"}
```

## Digital endpoints

A digital endpoint is derived from sensor data — accelerometry, continuous glucose, ECG patch, smartphone-based assessment — rather than from a clinic visit. The appeal is continuous measurement in the patient's own environment, higher sensitivity to change, and smaller sample sizes.

Validation requirements, which are the full endpoint-validation burden and not merely the model's:

1. **Verification.** The sensor measures the physical quantity accurately (bench testing).
2. **Analytical validation.** The algorithm converts the sensor signal to the digital measure accurately, against a reference standard, in the target population. An accelerometry-derived step count validated in healthy adults is not validated in patients with Parkinson's disease whose gait differs.
3. **Clinical validation.** The digital measure relates to the clinical concept it represents, and change in it is meaningful to patients.
4. **Meaningful within-patient change.** The threshold of change that patients perceive as beneficial, established by anchor-based methods. Without it, a statistically significant change in a digital measure cannot be interpreted.

The precedent is instructive: the EMA qualified stride velocity 95th centile as a secondary endpoint in Duchenne muscular dystrophy, the first wearable-derived digital endpoint to receive such qualification. The qualification process took years and required all four steps above, which sets the realistic expectation for a new digital endpoint.

## Adaptive designs

Adaptive designs modify the trial based on accumulating data under a prespecified rule, and they are the area where quantitative methods have the clearest accepted role.

| Adaptation | Mechanism | Principal risk |
|---|---|---|
| Group sequential | interim efficacy/futility stops at prespecified looks | alpha inflation without spending functions |
| Sample size re-estimation | adjust N on observed nuisance parameters (variance, event rate) | unblinded re-estimation leaks the effect size |
| Response-adaptive randomization | shift allocation toward the better arm | time trends confound; can *lose* power |
| Seamless Phase 2/3 | dose selection at interim, continue to confirmation | multiplicity across doses |
| Population enrichment | restrict to a marker-defined subgroup at interim | multiplicity and interpretability |
| Platform/master protocol | shared control, arms enter and leave | control-arm drift over time |

Two technical points govern the valid ones.

**Type I error control.** With $K$ interim analyses at nominal level $\alpha$, the family-wise error exceeds $\alpha$. Alpha-spending functions (O'Brien–Fleming, Pocock, Lan–DeMets) allocate the error rate across looks; the O'Brien–Fleming boundary is conservative early and nearly full-alpha at the final look, which is why it dominates in confirmatory trials.

```python
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

def alpha_spending_boundaries(information_fractions, alpha=0.025,
                              family="obrien_fleming"):
    """Lan-DeMets boundaries from a spending function.
    Returns the nominal significance level and z-boundary at each look."""
    t = np.asarray(information_fractions, float)

    def spent(tau):
        if family == "obrien_fleming":
            return 2 * (1 - norm.cdf(norm.isf(alpha / 2) / np.sqrt(tau)))
        if family == "pocock":
            return alpha * np.log(1 + (np.e - 1) * tau)
        raise ValueError(family)

    cumulative = [spent(x) for x in t]
    increments = np.diff([0.0] + cumulative)
    # Approximate per-look nominal levels from the increments (exact
    # computation requires the multivariate normal recursion).
    z = [float(norm.isf(max(inc, 1e-12))) for inc in increments]
    return [{"information_fraction": float(x), "cumulative_alpha": float(c),
             "incremental_alpha": float(i), "z_boundary": zz}
            for x, c, i, zz in zip(t, cumulative, increments, z)]

for row in alpha_spending_boundaries([0.25, 0.5, 0.75, 1.0]):
    print(f"t={row['information_fraction']:.2f} "
          f"z>{row['z_boundary']:.2f} "
          f"(alpha spent {row['cumulative_alpha']:.4f})")
```

```
t=0.25 z>4.33 (alpha spent 0.0000)
t=0.50 z>2.96 (alpha spent 0.0015)
t=0.75 z>2.40 (alpha spent 0.0096)
t=1.00 z>2.16 (alpha spent 0.0250)
```

The shape is the whole point of O'Brien–Fleming: stopping at the first look needs $z > 4.33$, which almost never happens, so the final-look boundary stays near the unadjusted 1.96 — the design buys early-stopping capability at almost no cost in final-analysis power. A Pocock boundary spreads the alpha evenly and gives up substantially more at the final look, which is why it is used for safety monitoring rather than for confirmatory efficacy.

**Operational bias.** Any adaptation that reveals information about the treatment effect to investigators can change their behaviour — recruitment, assessment, concomitant care. The firewall between the data monitoring committee and the trial team exists for this reason, and an adaptation implemented without one is a protocol deviation rather than an adaptive design.

The FDA's adaptive design guidance accepts prespecified adaptations with simulation-based demonstration of type I error control and of operating characteristics across a range of plausible scenarios. The expectation is that the simulation be submitted, with its assumptions, which makes the simulation itself part of the regulatory record.

## Regulatory expectations, by application

Summarizing what each application must satisfy:

- **Operational uses** (site selection, enrolment forecasting, retention targeting): no regulatory requirement beyond privacy and human-subjects obligations. The internal requirement is that the model not silently degrade population representativeness.
- **Eligibility determination**: if a clinician confirms every inclusion, the model is a retrieval aid. If the model's output is itself the determination, it affects who is in the trial and requires credibility assessment.
- **Endpoint measurement and adjudication**: full analytical and clinical validation, and in many cases regulation as a device.
- **Analysis-stage covariate adjustment**: prespecification in the statistical analysis plan. Prognostic covariate adjustment, including model-derived prognostic scores, is accepted — the EMA has issued a qualification opinion on a prognostic covariate adjustment method using a historical-control-trained model, which is the clearest instance of a machine-learning-derived quantity accepted in a confirmatory analysis. The acceptance turns on the fact that covariate adjustment with a prespecified, locked, treatment-blind prognostic score does not bias the treatment effect estimate even if the score is poor; it only affects precision. **That property — being unable to bias the estimate — is what made it acceptable**, and it is the general criterion to look for when assessing whether a model has a defensible place in a confirmatory analysis.
- **Adaptive design**: prespecification plus simulation evidence of type I error control.
