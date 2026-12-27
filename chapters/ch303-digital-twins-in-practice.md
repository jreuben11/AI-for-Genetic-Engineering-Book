# Chapter 303 - Digital Twins in Practice

- [Immuno-oncology: what the twin inherits from the population model](#immuno-oncology-what-the-twin-inherits-from-the-population-model)
- [Imaging-driven forecasting: the closest published case](#imaging-driven-forecasting-the-closest-published-case)
- [Rare disease and dose–response](#rare-disease-and-doseresponse)
- [Scoring a claimed twin](#scoring-a-claimed-twin)
- [The accounting](#the-accounting)

Ch. 302 set out three criteria — identity, assimilation, prospective use. The engineering literature states the first two more precisely. Wright and Davidson (*Adv. Model. Simul. Eng. Sci.* 7:13, 2020) require of a digital twin that it carry enough mechanistic detail for its parameters to be updated from new measurements, that it remain accurate under those updated parameters, and that it run fast enough to answer before the answer is needed. An and Cockrell (*Front. Syst. Biol.* 2:928387, 2022) add the medical constraints: biology is incompletely understood, quantitative data for periodic updating are hard to obtain, and biological measurement uncertainty is large. Laubenbacher, Mehrad, Shmulevich and Trayanova (*Nat. Comput. Sci.* 4:184–191, 2024) survey where that leaves medicine. This chapter applies the criteria to the published work.

## Immuno-oncology: what the twin inherits from the population model

The clearest account of the problem comes from the group that has built the largest QSP immuno-oncology platform. Wang, Arulraj, Ippolito and Popel (Johns Hopkins, arXiv:2403.03335) identify three reasons virtual-patient generation is harder in immuno-oncology than in cardiovascular modelling, where the methods were developed. The mechanisms of the cancer–immunity cycle, including the mechanism of action of new agents, are not fully known, so effects are represented by Hill functions rather than biochemical equations. Immune cell densities and cytokine levels vary enormously between and within patients. And most of the relevant parameters are unmeasurable, allometrically scaled from animals, or sampled at one to three time points in a whole trial.

The consequence for plausibility filtering is specific and worth stating as a number: in digital-pathology analysis of tumour tissue from 43 breast cancer patients, intratumoral CD8 T cell density spans more than three orders of magnitude (Cimino-Mathews et al., *Hum. Pathol.* 47:52–63, 2016). A plausibility box wide enough to contain the observed range excludes almost nothing, so the filter that defines plausible patients (Ch. 302) does no work on exactly the variables the model's predictions depend on.

Calibration in this regime proceeds by iterated trial simulation: at least 1,000 virtual patients are generated per iteration, model-output medians are compared with clinically measured values, and parameters are adjusted. The reason it cannot be done more directly is that the model is nonlinear, so median parameter values do not produce median outputs — a point that applies to every QSP model and is routinely violated by calibrating a single "typical patient" parameter set against population medians.

Where omics data give per-patient rather than summary values, selection by probability of inclusion can be applied against the real cohort. Wang, Arulraj, Kimko and Popel (*npj Precis. Oncol.* 7:55, 2023) did this for an advanced NSCLC model, selecting virtual patients to match immune-subset ratios from the CRI iAtlas database. The marginal distributions of each immune-subset ratio in the virtual cohort were statistically indistinguishable from the real data by Kolmogorov–Smirnov test. The *correlation* between CD8/CD4 and CD8/Treg ratios was significantly different (Fisher transformation and Z-test), attributed to over-selection of outliers: plausible patients at low CD8/Treg and low CD8/CD4 have near-zero plausible-population density but finite target density, so the density ratio that drives probability of inclusion diverges and selects them preferentially.

This is the concrete form of the sampler-induced correlation problem from Ch. 302, and it has a direct consequence for anything built on top. A virtual population that matches every marginal and gets a joint relationship wrong will mis-stratify patients, because stratification uses the joint. Matching marginals is a necessary check, not a sufficient one, and the joint structure must be tested explicitly.

## Imaging-driven forecasting: the closest published case

The work that comes nearest to satisfying the criteria calibrates a mechanistic model to one patient's imaging and predicts that patient's later imaging. Wu, Jarrett, Zhou and colleagues, with Yankeelov (*Cancer Res.* 82:3394–3404, 2022), applied a reaction–diffusion model of tumour cell density — diffusion coupled to tissue mechanics through von Mises stress, so cell mobility falls in stiffer tissue; logistic proliferation with a spatially varying rate; treatment as a cell-death rate driven by drug concentration estimated from normalized DCE-MRI enhancement — to 56 patients with triple-negative breast cancer in the ARTEMIS trial (NCT02276443). The underlying imaging and calibration protocol is given in Jarrett et al. (*Nat. Protoc.* 16:5309–5338, 2021).

Two frameworks were evaluated. The first calibrated on the baseline scan and the scan after two cycles of adriamycin/cyclophosphamide, then predicted the end-of-A/C scan, in 50 patients: concordance correlation coefficient 0.95 for change in total tumour cellularity and 0.94 for total tumour volume. The second calibrated on three scans and predicted pathological complete response after the full neoadjuvant regimen, in 37 patients (18 pCR, 19 non-pCR): AUC 0.89 (95% CI 0.78–0.99) from predicted cellularity or volume, against 0.78 (95% CI 0.62–0.94) from the measured post-A/C values, with sensitivity/specificity 0.72/0.95 for the prediction against 0.72/0.79 for the measurement.

The improvement over simply measuring is the claim that matters, and it should be read with the paper's own arithmetic: 14.28% AUC improvement for cellularity at P = 0.04, and 13.83% for volume at P = 0.07. The abstract describes the result as statistically superior at P < 0.05; only the cellularity comparison meets that. The authors also note that excluding nine patients enrolled in other trials enriched the cohort for pCR, which may overstate accuracy, that paclitaxel efficacy (0.3 day<sup>−1</sup>) and decay were set from literature or assumed because no imaging was acquired during that phase, and that drug delivery and angiogenesis are not modelled.

Against the criteria: identity, satisfied — the model is this patient's. Assimilation, partly — parameters are updated from that patient's scans, and the authors themselves conclude that more frequent on-treatment measurements are needed to update the twins and reduce prediction uncertainty. Prospective use, not satisfied — the cohort is historical and the predictions were generated after all the data existed.

## Rare disease and dose–response

Where a disease is rare enough that a conventional comparator arm is not available, a mechanistic model trained on the available patients becomes evidence rather than a design tool. Kaddi, Tao, Bergeler, George, Geerts, van der Graaf, Batista, Foster, Ortemann-Renon, Zaher, Haack and Zaph (*Clin. Pharmacol. Ther.* 117(2), 2024) built a QSP virtual-twin model of infantile-onset Pompe disease to compare avalglucosidase alfa against the existing standard of care, in a setting where the trial data alone do not support the comparison. Klabunde, Hernandez, van der Graaf and Andreani (*Clin. Pharmacol. Ther.*, 2026, doi:10.1002/cpt.70486) report an FDA approval in an ultra-rare disease supported by digital-twin evidence as one of four case studies, which is the strongest regulatory precedent in this area; the general regulatory position is in Ch. 304.

Dose–response characterization is the other setting where twins have been used in registration-directed work. Susilo and colleagues (*Clin. Transl. Sci.*, 2023, doi:10.1111/cts.13501) built systems-based digital twins for a phase I study of the bispecific antibody mosunetuzumab in non-Hodgkin lymphoma, to characterize dose–response and propose predictive biomarkers. The construction there is the one worth adopting: rather than fitting a single parameter vector to each patient, multiple twin candidates are selected from a virtual population by matching that patient's time-course data, so the spread across surviving candidates quantifies prediction uncertainty instead of hiding it in a point estimate. The reverse direction also works — Tivay, Kramer and Hahn (American Control Conference 2020) construct a compressed latent parameter space from twins fitted to individual patients and generate new virtual patients from it, which preserves the parameter correlations that independent sampling destroys.

## Scoring a claimed twin

The criteria can be enforced procedurally. The function below is the instrument the literature lacks: it forces a forecast to be recorded before the observation it predicts exists, updates the parameter posterior only on data up to that point, and scores calibration rather than point accuracy.

```python
import numpy as np


def prospective_protocol(visits, assimilate, forecast, horizon):
    """Run a twin under a protocol that cannot be satisfied retrospectively.

    visits:     [(t, y_observed), ...] in chronological order for ONE subject.
    assimilate: (state, t, y) -> state, updating the parameter posterior on
                one observation (e.g. the particle filter of Ch. 302).
    forecast:   (state, t) -> {"q025", "mean", "q975", "samples"} at time t.

    At visit k the forecast for visit k+1 is recorded before y_{k+1} is read,
    so a forecast cannot be tuned to its own target. Running this on a
    historical cohort reproduces the protocol but not the claim: the
    modeller already knows the outcomes, and only pre-registration separates
    a prospective prediction from a well-executed replay.
    """
    state, records = None, []
    for k, (t, y) in enumerate(visits):
        if k + 1 < len(visits):
            t_next = visits[k + 1][0]
            if t_next - t <= horizon:
                state = assimilate(state, t, y)
                pred = forecast(state, t_next)
                records.append({"made_at": t, "for": t_next, "pred": pred})
        else:
            state = assimilate(state, t, y)

    for r in records:
        r["observed"] = dict(visits)[r["for"]]
    return records, state


def crps(samples, observation):
    """Continuous ranked probability score; lower is better.

    CRPS penalises both miscalibration and over-wide intervals, so a twin
    cannot improve it by widening its forecast until everything is covered.
    It reduces to absolute error for a point forecast, which makes point and
    distributional forecasts directly comparable.
    """
    x = np.sort(np.asarray(samples, float))
    n = len(x)
    term1 = np.mean(np.abs(x - observation))
    term2 = np.sum((2 * np.arange(1, n + 1) - n - 1) * x) / (n * n)
    return float(term1 - 0.5 * term2)


def evaluate(records):
    """Coverage and sharpness alongside CRPS.

    Report all three: a twin with 95% coverage and intervals spanning the
    whole plausible outcome range has predicted nothing, and a sharp twin
    with 40% coverage is confidently wrong.
    """
    cov = np.mean([r["pred"]["q025"] <= r["observed"] <= r["pred"]["q975"]
                   for r in records])
    width = np.mean([r["pred"]["q975"] - r["pred"]["q025"] for r in records])
    score = np.mean([crps(r["pred"]["samples"], r["observed"]) for r in records])
    return {"coverage_95": float(cov), "mean_interval_width": float(width),
            "crps": float(score), "n_forecasts": len(records)}
```

## The accounting

Applying the three criteria to the published work gives a consistent answer. The PBPK virtual-twin literature reviewed in Ch. 302 is 22 of 22 retrospective, with pharmacodynamics in two studies and no machine learning at all. The imaging-driven breast-cancer work satisfies identity, partly satisfies assimilation, and is retrospective. The immuno-oncology platforms generate virtual populations whose purpose is population-level prediction and which are explicitly not individual twins. The dose–response work selects multiple candidates per patient and reports the spread, which is the right treatment of uncertainty, within a phase I analysis rather than a prospective forecast. An editorial surveying the area notes that the two terms are often used interchangeably and declines to define either (Zhao, He and Ma, *Front. Syst. Biol.* 3:1293076, 2023).

The accurate description of nearly all of it is *personalized mechanistic model, evaluated retrospectively*, which is a useful thing and is not what the word twin implies. Four things would change the accounting, and none requires better models: registering forecasts before the outcome is observed; updating on each new measurement rather than fitting once; reporting calibration and interval width rather than correlation with outcome; and stating which parameters were measured in this subject, which were transferred from a population, and which were assumed (Ch. 278). The National Academies' assessment of digital twins across domains reaches the same conclusion about where the gaps are (*Foundational Research Gaps and Future Directions for Digital Twins*, 2024, doi:10.17226/26894).

What a twin can and cannot predict follows directly from what was fitted. The breast-cancer models predict tumour cellularity and volume because those are what the MRI measures and what the reaction–diffusion equation describes; they explicitly cannot predict lymph node or axillary involvement, which the model has no state for. A PBPK twin predicts exposure, not response, because 20 of 22 studies had no pharmacodynamic layer. A twin's prediction scope is the intersection of its state variables with the measurements it assimilates, and claims outside that intersection are extrapolations of model structure, not predictions supported by the patient's data.
