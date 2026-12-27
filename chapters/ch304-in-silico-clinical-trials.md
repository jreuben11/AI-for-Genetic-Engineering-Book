# Chapter 304 - In-Silico Clinical Trials

- [The harness](#the-harness)
- [Dose and regimen optimization](#dose-and-regimen-optimization)
- [Virtual control arms, and what regulators have actually accepted](#virtual-control-arms-and-what-regulators-have-actually-accepted)
- [Small and rare populations](#small-and-rare-populations)
- [Multi-agent platforms](#multi-agent-platforms)
- [The regulatory framework](#the-regulatory-framework)
- [What makes a simulated trial believable](#what-makes-a-simulated-trial-believable)

A trial simulation is a virtual population (Ch. 302) plus a protocol plus a decision rule. The protocol supplies eligibility criteria, randomization, dosing, a visit schedule, an endpoint definition and a dropout process; the decision rule supplies what the sponsor will do with the result. Running the combination many times produces a distribution over trial outcomes, and the output that matters is the *operating characteristics* — power, type I error, probability of a go decision, expected sample size — not a point estimate of the treatment effect. Confusing the two is the commonest error in reading this literature: a simulated trial does not tell you the drug works, it tells you whether a trial of that design would detect an effect of that size if the model is right.

## The harness

```python
import numpy as np
from scipy import stats


def simulate_trial(vpop, protocol, simulate_subject, rng):
    """One realization of a trial over a virtual population.

    vpop:     (n_vp, n_params) virtual patients; subjects are drawn from it
              WITH replacement, because a trial samples a population.
    protocol: dict with n_per_arm, arms (list of dose levels), visit_times,
              endpoint (callable on the simulated trajectory), eligibility
              (callable on baseline state), dropout_hazard (per unit time).

    Returns per-arm endpoint values and the per-arm dropout counts.
    """
    results, dropouts = {}, {}
    pool = rng.permutation(len(vpop))
    cursor = 0

    for arm_dose in protocol["arms"]:
        vals, n_drop = [], 0
        while len(vals) < protocol["n_per_arm"]:
            if cursor >= len(pool):
                pool, cursor = rng.permutation(len(vpop)), 0
            theta = vpop[pool[cursor]]
            cursor += 1

            baseline = simulate_subject(theta, dose=0.0,
                                        t_eval=np.array([0.0]))[0]
            if not protocol["eligibility"](baseline):
                continue                      # screen failure, not a dropout

            traj = simulate_subject(theta, dose=arm_dose,
                                    t_eval=protocol["visit_times"])

            # time-to-dropout competes with the visit schedule
            t_drop = rng.exponential(1.0 / protocol["dropout_hazard"])
            kept = protocol["visit_times"] <= t_drop
            if not kept[-1]:
                n_drop += 1
            if kept.sum() < 2:
                continue                      # too few visits to score

            vals.append(protocol["endpoint"](traj[kept],
                                             protocol["visit_times"][kept]))
        results[arm_dose] = np.array(vals)
        dropouts[arm_dose] = n_drop
    return results, dropouts


def operating_characteristics(vpop, protocol, simulate_subject, decision_rule,
                             n_replicates, rng, effect_scale=1.0):
    """Power, type I error and go-probability across replicate trials.

    effect_scale multiplies the drug effect; setting it to 0 gives the null
    and therefore the empirical type I error of the decision rule, which is
    the figure a simulated design must report alongside power. A design tuned
    only on power inflates alpha and the inflation is invisible in the power
    curve.
    """
    def run(scale):
        gos = []
        for _ in range(n_replicates):
            def sim(theta, dose, t_eval):
                return simulate_subject(theta, dose * scale, t_eval)
            res, _ = simulate_trial(vpop, protocol, sim, rng)
            gos.append(bool(decision_rule(res)))
        return float(np.mean(gos))

    return {"go_probability": run(effect_scale),
            "type_I_error": run(0.0),
            "n_replicates": n_replicates}


def two_arm_decision(results, alpha=0.05, min_effect=0.0):
    """Superiority test plus a clinical-relevance floor.

    Two gates, because a simulated trial on a large virtual population will
    reach significance on effects no clinician would act on.
    """
    arms = sorted(results)
    control, treat = results[arms[0]], results[arms[-1]]
    stat = stats.ttest_ind(treat, control, equal_var=False)
    observed = float(np.mean(treat) - np.mean(control))
    return (stat.pvalue < alpha) and (observed > min_effect)
```

## Dose and regimen optimization

This is where model-based trial simulation carries the most regulatory weight, because the question is one that empirical dose escalation answers badly. Oncology dosing historically fixed the dose at the maximum tolerated dose from a small escalation study, a convention that fits cytotoxics and fits targeted agents and immunotherapies poorly, where the exposure–response curve for efficacy plateaus well below the toxicity limit. The FDA's Oncology Center of Excellence addressed this through Project Optimus, and the resulting guidance — *Optimizing the Dosage of Human Prescription Drugs and Biological Products for the Treatment of Oncologic Diseases*, finalized 9 August 2024 — expects a randomized comparison of at least two dosages before the dose is fixed, rather than an escalation to tolerability.

That expectation creates the demand a QSP model answers: which two or three dosages to randomize. The model supplies the exposure–target-occupancy–response chain (Ch. 301) that predicts where the efficacy plateau falls, and the dose levels either side of it are what go into the randomized comparison. The FDA submission landscape reflects this directly — 66.8% of QSP submissions address effectiveness questions, principally dose finding, dose ranging, dose selection and regimen optimization, and 65% arrive in phases I and II (Ch. 301).

Regimen questions have the same structure and are less tractable empirically. A step-up dosing schedule to limit cytokine release syndrome, a loading dose to reach target occupancy before the first assessment, an interval chosen to keep trough occupancy above a threshold: each is a trajectory property that no realistic number of trial arms can search, and each follows from binding and turnover kinetics the model represents explicitly.

## Virtual control arms, and what regulators have actually accepted

The term "virtual control arm" conflates two different things, and the distinction is the whole regulatory story.

An **external control arm** is built from real patients who were not randomized in the trial: a natural history cohort, a disease registry, retrospective medical records, or a prior trial's control group. These have supported approvals, consistently and repeatedly, in rare disease. Hughes, Beretich, Fuller, Goodspeed, Penn, Valentino and McCombs (*Mol. Ther. Adv.*, 2026, doi:10.1016/j.omta.2026.201754) catalogue the FDA record: Zolgensma in spinal muscular atrophy (2019) against the prospective PNCR Network and NeuroNEXT SMA Infant Biomarker cohorts; risdiplam in infantile-onset SMA (2020) against retrospective natural history; Zokinvy in progeria (2020) against genotype- and baseline-matched natural history; Skysona in early active cerebral adrenoleukodystrophy (2022) against the retrospective ALD-101 record review; Kebilidi in AADC deficiency (2024) against a cross-sectional untreated cohort; the Brineura expanded indication in CLN2 (2024) against controls matched for genotype and age at treatment start; Lenmeldy in metachromatic leukodystrophy (2024) against retrospective and prospective natural history, with Exondys 51 (2016) against the CINRG Duchenne Natural History Study as the precedent. Across external controls from 2000–2019, 44% were retrospective medical record reviews.

A **simulated control arm** is generated by a model. No equivalent list exists. The reason is not conservatism about models in general — PBPK predictions of drug–drug interactions routinely replace dedicated clinical studies, and QSP appears in 367 FDA submissions (Ch. 301) — but that a simulated control is circular in a way an external control is not: the model's untreated trajectory is a property of the model's disease progression assumptions, which were themselves fitted to natural history data. If the natural history data exist, they can serve as the external control directly; if they do not, the model has nothing to be fitted to. The modelling adds value where the external data need adjusting — different endpoint definitions, different assessment schedules, baseline covariate imbalance — not where they are absent.

The bias sources regulators require to be addressed are the same list every time: selection bias, changes in standard of care between the historical period and the trial, patient heterogeneity, endpoint drift, and missing baseline data. The methodological expectations are systematic data collection, clear endpoint definitions, independent validation, clinically meaningful endpoints, and matching on the variables that drive prognosis — genotype and age at treatment in the Brineura and Zokinvy cases. The article's own caveat is worth carrying: failed programmes usually have several causes, so external-control methodology is rarely identifiable as the reason for a rejection, which means the record is a record of acceptances and not a controlled comparison.

## Small and rare populations

In an ultra-rare disease the trial is small enough that the model's contribution is not design refinement but part of the evidence. Klabunde, Hernandez, van der Graaf and Andreani (*Clin. Pharmacol. Ther.*, 2026, doi:10.1002/cpt.70486) report an FDA approval supported by digital-twin evidence in an ultra-rare disease among their case studies, alongside a target trial emulation that reproduced a landmark cardiovascular randomized trial (Ch. 306) and the replacement of animal testing for a portfolio of bispecific antibodies. The rare-disease QSP twin work in Ch. 303 — the infantile-onset Pompe model comparing avalglucosidase alfa with standard of care — is the same pattern: the model supplies a comparison the trial could not.

## Multi-agent platforms

A combination regimen requires a PBPK or popPK layer per agent feeding a shared disease model, with interaction terms where the agents' effects are not independent. The construction is straightforward and the inference problem compounds: each additional agent adds its own exposure parameters, and the interaction terms are identified only by arms that administer the combination, which is the arm the simulation is meant to replace. A platform model calibrated on monotherapy arms predicts combination response under an assumed interaction, and that assumption is doing the work. Reporting it explicitly — additive, multiplicative on the hazard, or a fitted synergy parameter with its profile likelihood — is the minimum, and the FDA's safety-focused submissions (33.2%, with cytokine release syndrome risk at 34% of those) are largely of this kind.

## The regulatory framework

ICH M15, *General Principles for Model-Informed Drug Development*, reached Step 4 and was adopted on 29 January 2026, and it is now the governing framework. It covers popPK/popPD, PBPK and physiologically based biopharmaceutics, exposure–response, model-based meta-analysis, quantitative systems pharmacology and toxicology, agent-based models, disease progression models, and AI/ML, alone or in combination, and is a general framework rather than a set of per-method technical standards.

Its assessment structure is adapted from ASME V&V 40 and has three parts. The **key assessment elements** are the question of interest, the *context of use* ("the role and scope of the model(s) used to answer the question of interest"), *model influence* ("the intended weight of the model outcomes in decision-making", rated low, medium or high), the consequence of a wrong decision, *model risk* ("the contribution of the model outcomes to a possible wrong decision", derived by combining influence and consequence), and *model impact* ("the extent to which the proposed MIDD strategy varies from regulatory standards"). **Model evaluation** covers verification (that the analysis code is error-free), validation and applicability assessment — data adequacy, structure, assumptions, diagnostics, external validation — at a depth commensurate with model risk. **Reporting** requires a Model Analysis Plan and Model Analysis Report plus a structured assessment table.

Three of its statements bear directly on in-silico trials. Model outcomes become "MIDD evidence" only once the assessment framework has found them appropriate for the question of interest. "When model outcomes are the sole source to support the decision, model influence should be considered as high" — so a simulated control arm is by construction a high-influence use and attracts the heaviest evaluation burden. And external validation "can in some cases be essential for the model's proposed application", depending on context of use and model risk. The guideline sets no fixed evidence hierarchy and no numerical acceptance thresholds; the outcome is a multidisciplinary judgement.

## What makes a simulated trial believable

The operating characteristics of a simulated trial are properties of the virtual population's tails, because power depends on the variance and on the responder fraction, not on the mean. The virtual population was fitted to the reported means, standard deviations and responder fractions of previous trials (Ch. 301), and its tails were determined by the sampler (Ch. 302), which is known to over-select low-density outliers and to introduce parameter correlations that are not in the data (Ch. 303). A simulated power calculation therefore inherits a sampler artefact as a design decision.

The minimum defence is to repeat the trial simulation across virtual populations generated by different methods — simulated annealing, nested annealing, the DREAM(ZS) sampler — and report the spread of the operating characteristics. If power varies by a few percent, the design conclusion holds. If it varies enough to change the sample size, the result is a statement about the sampler and should be reported as one.
