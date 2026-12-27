# Chapter 306 - Causal Inference Alongside Mechanism

- [The target trial](#the-target-trial)
- [How well emulation works](#how-well-emulation-works)
- [What each method estimates](#what-each-method-estimates)
- [When they should agree](#when-they-should-agree)
- [The asymmetry in standing](#the-asymmetry-in-standing)

Two methods claim to answer what would happen under an intervention without running the trial, and they do it in opposite directions. A QSP model encodes mechanisms as equations and reads the intervention's effect off the solution; Klabunde, Hernandez, van der Graaf and Andreani (*Clin. Pharmacol. Ther.*, 2026, doi:10.1002/cpt.70486) call this **causality by construction**. Target trial emulation starts from what happened to real patients and removes the biases that separate an observational contrast from a randomized one; they call it **causality by inference**. The first is only as good as its mechanisms, the second only as good as its measured confounders, and they do not estimate the same quantity unless they are deliberately made to.

## The target trial

The method's content is a discipline, not an estimator. Hernán and Robins (*Am. J. Epidemiol.* 183:758–764, 2016) require that the protocol of the randomized trial one would have run be written out before touching the data, in seven components: eligibility criteria; treatment strategies; assignment procedures; follow-up period; outcome; causal contrasts of interest; and analysis plan. Each is then emulated in the observational data, and where it cannot be, that is recorded as a limitation rather than silently dropped.

The biases the discipline prevents are the ones that arise from leaving a component unspecified. **Prevalent-user bias**: comparing people currently on a therapy — who started long before baseline — with never-users compares a group depleted of those susceptible to early harm against an undepleted one, and the authors' verdict on it is categorical, that such a comparison "does not correspond to any contrast" a randomized trial could test. The **time-zero** problem: if follow-up starts after the moment of assignment, outcomes occurring in between are excluded, which manufactures an apparent benefit from nothing but the alignment of the clock. Specifying assignment procedures and the follow-up period forces time zero to coincide with eligibility and strategy assignment, which is what removes it.

The analysis that follows for a sustained-treatment strategy is clone–censor–weight: each eligible person is cloned once per strategy, each clone is censored when its data stop being compatible with the strategy it was assigned, and the informative censoring this creates is corrected by inverse probability of censoring weights.

```python
import numpy as np
import pandas as pd
import statsmodels.api as sm


def emulate_sustained_strategies(df, strategies, grace_periods, covariates,
                                 horizon, id_col="id", time_col="t",
                                 treat_col="treated", event_col="event"):
    """Clone-censor-weight emulation of sustained treatment strategies.

    df: long format, one row per person-interval from time zero, with
        baseline covariates and time-varying treatment and event indicators.
    strategies: {name: predicate(row) -> bool}, whether an interval is
        compatible with that strategy.
    grace_periods: {name: n_intervals} during which non-initiation is still
        compatible; a zero grace period makes the emulation of "initiate at
        baseline" assume that real-world initiation is instantaneous, which
        it is not, and discards most of the cohort.

    Returns the expanded, censored, weighted dataset.
    """
    frames = []
    for name, compatible in strategies.items():
        clone = df.copy()
        clone["strategy"] = name
        ok = clone.apply(compatible, axis=1)
        within_grace = clone[time_col] < grace_periods[name]
        clone["deviates"] = (~ok) & (~within_grace)

        # censor each clone at its first deviation
        first = (clone[clone["deviates"]]
                 .groupby(id_col)[time_col].min().rename("t_dev"))
        clone = clone.merge(first, on=id_col, how="left")
        clone = clone[clone[time_col] <= clone["t_dev"].fillna(np.inf)]
        clone["censored"] = (clone[time_col] == clone["t_dev"]).astype(int)
        frames.append(clone)

    out = pd.concat(frames, ignore_index=True)
    return out[out[time_col] < horizon]


def ipcw(expanded, covariates, id_col="id", time_col="t"):
    """Stabilised inverse-probability-of-censoring weights.

    Censoring here is artificial (induced by the cloning) and depends on the
    same covariates that predict the outcome, so it is informative by
    construction. Unweighted clone-censor analysis is biased, not merely
    inefficient.
    """
    expanded = expanded.sort_values(["strategy", id_col, time_col]).copy()
    expanded["w"] = 1.0
    for name, grp in expanded.groupby("strategy", sort=False):
        X = sm.add_constant(grp[covariates].astype(float))
        num = sm.Logit(grp["censored"], np.ones((len(grp), 1))).fit(disp=0)
        den = sm.Logit(grp["censored"], X).fit(disp=0)
        ratio = ((1.0 - num.predict(np.ones((len(grp), 1))))
                 / (1.0 - den.predict(X)))
        # weights are cumulative products within a person, in time order
        expanded.loc[grp.index, "w"] = (
            pd.Series(ratio.values, index=grp.index)
            .groupby(grp[id_col].values).cumprod().values)
    cap = np.percentile(expanded["w"], 99)
    expanded["w"] = expanded["w"].clip(upper=cap)
    return expanded


def risk_curves(expanded, covariates, horizon, time_col="t", event_col="event"):
    """Pooled logistic hazard -> cumulative risk per strategy.

    The pooled logistic model approximates a time-varying hazard when the
    interval risk is small; the output is a risk difference at the horizon,
    which is the estimand a trial reports.
    """
    expanded = expanded.copy()
    expanded["is_treat"] = (expanded["strategy"] != "control").astype(float)
    terms = ["is_treat", time_col] + covariates
    expanded["t2"] = expanded[time_col] ** 2
    X = sm.add_constant(expanded[terms + ["t2"]].astype(float))
    fit = sm.GLM(expanded[event_col], X, family=sm.families.Binomial(),
                 freq_weights=expanded["w"]).fit()

    curves = {}
    for is_treat, label in [(0.0, "control"), (1.0, "treat")]:
        grid = pd.DataFrame({
            "const": 1.0, "is_treat": is_treat,
            time_col: np.arange(horizon), "t2": np.arange(horizon) ** 2,
            **{c: expanded[c].mean() for c in covariates}})
        h = fit.predict(grid[X.columns])
        curves[label] = 1.0 - np.cumprod(1.0 - h)
    curves["risk_difference"] = curves["treat"][-1] - curves["control"][-1]
    return curves
```

## How well emulation works

The field has an empirical answer, which QSP does not. The RCT-DUPLICATE initiative pre-specified emulations of randomized trials in US claims data and compared the results against the trials. Wang, Schneeweiss, Franklin and colleagues (*JAMA* 329:1376–1385, 2023) report 32 trials — 30 completed, 2 ongoing — emulated in Optum Clinformatics, IBM MarketScan and Medicare Parts A/B/D, against three pre-specified metrics: statistical significance agreement 75% (56% full, 19% partial), estimate agreement 66%, and standardized difference agreement 75%, with a Pearson correlation of 0.82 (95% CI 0.64–0.91) between trial and database effect estimates, usually on the log hazard-ratio scale.

The figure that determines how to use the method is the stratified one. Across the 16 trials whose design features could *not* be closely emulated, the correlation fell to 0.53. What made close emulation impossible is specific and recognizable in advance: run-in phases, and treatment patterns in the trial that do not occur in clinical practice. Patient characteristics — age, sex, comorbidity, pre-exposure medication — often differed as well. The authors are explicit that emulation differences, chance and residual confounding all contribute to divergence and are difficult to disentangle, so a single disagreeing emulation cannot be attributed.

The usable rule is that target trial emulation reproduces a randomized result when the trial's design has close observational analogues, and degrades markedly when it does not — and whether it does is assessable from the protocol before any data are analysed.

## What each method estimates

A target trial emulation estimates a contrast of risks between treatment strategies, in a population defined by eligibility criteria, over a specified follow-up, identified from individual-level observational data under the assumption of no unmeasured confounding given the covariates used. It carries no mechanism: the estimate says nothing about why, and cannot be extrapolated to a dose, schedule or population outside the data.

A QSP simulation estimates a trajectory of mechanistic state variables under a specified dosing regimen, for a virtual population calibrated to aggregate summary statistics of previous trials plus literature parameters, under the assumption that the model structure is right and the stiff parameter combinations are identified (Ch. 301). It carries no population contrast at all until one is constructed, and it can be extrapolated to doses and regimens not studied, which is its whole purpose.

## When they should agree

They should agree when they have been made to estimate the same thing, and the common reason they do not is estimand mismatch rather than biology. Four alignments are required.

**The same contrast.** A QSP cohort simulation produces, by default, outcomes under the regimen as modelled — everybody takes the drug on schedule. That is a per-protocol effect. An emulation's headline result is frequently an intention-to-treat analogue. Comparing the two compares different quantities, and the gap is the size of the non-adherence effect.

**The same population.** The emulation's eligibility criteria must be applied to the virtual population, not merely noted. A VPop calibrated to a phase III cohort is not the claims population the emulation drew on, which differs in age, comorbidity and prior medication.

**The same follow-up and outcome.** A model's biomarker trajectory is not an event risk. Converting one to the other requires a link from biomarker to event, which is itself a model component and usually the weakest one.

**The same handling of time zero.** The model's `t = 0` is the first dose. The emulation's time zero is eligibility plus strategy assignment, with a grace period. Simulating from first dose and comparing against an emulation with a 90-day grace period mismatches the clock in exactly the way Hernán and Robins warn about.

```python
import numpy as np


def qsp_to_risk_difference(vpop, simulate_subject, eligibility, horizon,
                           event_hazard, strategies, grace, rng, n_draws=1):
    """Render a QSP cohort simulation as the emulation's estimand.

    event_hazard: (state_trajectory, t) -> per-interval event hazard. The
    biomarker-to-event link is a separate model component and the dominant
    source of disagreement with a causal estimate; it is an explicit argument
    here so it cannot be left implicit.

    strategies/grace mirror the emulation protocol so that time zero, the
    follow-up window and the contrast match. Without this the comparison is
    between different estimands and any agreement is coincidental.
    """
    t_eval = np.arange(horizon, dtype=float)
    risks = {}
    for name, dose_schedule in strategies.items():
        surv, n = [], 0
        for theta in vpop:
            base = simulate_subject(theta, dose_schedule(0.0),
                                    np.array([0.0]))[0]
            if not eligibility(base):
                continue
            n += 1
            for _ in range(n_draws):
                start = rng.integers(0, max(grace[name], 1))
                doses = np.array([dose_schedule(t - start) if t >= start else 0.0
                                  for t in t_eval])
                traj = simulate_subject(theta, doses, t_eval)
                h = np.array([event_hazard(traj[k], t_eval[k])
                              for k in range(horizon)])
                surv.append(np.prod(1.0 - h))
        risks[name] = 1.0 - float(np.mean(surv))
        risks[f"{name}_n_eligible"] = n

    arms = [k for k in strategies]
    risks["risk_difference"] = risks[arms[-1]] - risks[arms[0]]
    return risks
```

Given those alignments, disagreement is informative. If the model and the emulation agree, the model's structure is consistent with what happened in a population it was not fitted to, which is the Ch. 283 definition of a prediction rather than a reproduction. If they disagree, the candidates are unmeasured confounding in the emulation, a wrong biomarker-to-event link, a wrong exposure–response shape, or a population difference that neither accounts for — and distinguishing them requires the sensitivity analyses each field already has: an E-value or negative-control analysis on the causal side, a profile likelihood on the stiff parameter combinations on the mechanistic side.

Klabunde and colleagues include a target trial emulation that reproduced a landmark cardiovascular randomized trial among their case studies, which is the pattern worth generalizing: a method validated by reproducing a known answer, then applied where no answer exists.

## The asymmetry in standing

Causal inference from real-world data has an acceptance record in regulatory decisions (Ch. 413) and a published benchmark of 32 pre-specified emulations against their trials. QSP has an acceptance record for dose and regimen questions (Ch. 301, Ch. 304) and no benchmark of comparable form: nobody has registered QSP predictions for a set of trials before they read out and reported the agreement rate. That absence, rather than any difference in the rigour of the underlying mathematics, is why a simulated control arm does not substitute for an external control arm (Ch. 304) while an emulated trial sometimes does.

The benchmark is constructible. QSP models are routinely submitted in phases I and II, before the phase III readout, with a stated question of interest and context of use under ICH M15; registering those predictions and scoring them against the subsequent trials would produce the missing evidence within a few years. The reason it has not been done is that the predictions are proprietary and the incentive to publish a scored forecast is asymmetric — which is a sociological obstacle, not a methodological one.
