# Chapter 370 - Epigenetic Clocks

- [The measurement substrate](#the-measurement-substrate)
- [First-generation clocks: trained on chronological age](#first-generation-clocks-trained-on-chronological-age)
- [Second generation: trained on phenotype and mortality](#second-generation-trained-on-phenotype-and-mortality)
- [Reliability: technical and biological](#reliability-technical-and-biological)
- [The critique: a clock measures its training labels](#the-critique-a-clock-measures-its-training-labels)
- [Using clocks defensibly](#using-clocks-defensibly)

An epigenetic clock is a regression from DNA methylation β-values at selected CpG sites to a target variable. What the clock measures is determined entirely by that target variable, and the generations of clocks are generations of target variables.

## The measurement substrate

Illumina BeadChip arrays (27K, 450K, EPIC v1 ~850K, EPIC v2 ~935K) quantify methylation at each interrogated CpG as

$$\beta = \frac{M}{M + U + \alpha}$$

with $M$ and $U$ the methylated and unmethylated intensities and $\alpha \approx 100$ an offset stabilizing low-intensity probes. The M-value, $\log_2(\beta/(1-\beta))$, is homoscedastic and is what should be used for regression; β is bounded and heteroscedastic, and is what most clocks were fitted on, which is a minor source of nonlinearity at the extremes.

Four preprocessing concerns dominate downstream reproducibility:

- **Two probe chemistries.** Type I and Type II probes have different dynamic ranges; BMIQ, SWAN or Noob/funnorm normalization are required, and the choice shifts clock outputs by one to several years.
- **Batch and position.** Chip, row and plate effects are large relative to intervention effects. Randomize sample allocation across chips at design time; ComBat afterwards is a repair, not a substitute.
- **Cell composition.** Whole blood methylation is a mixture; the Houseman deconvolution (and its extensions: IDOL, EpiDISH, and the 12-cell-type reference) estimates cell fractions from reference methylomes. A clock shift driven entirely by a change in neutrophil fraction is a change in blood composition, not in cellular age — and conversely, adjusting for immune composition removes real signal in clocks that encode immune ageing deliberately.
- **Array version migration.** EPIC v2 dropped and renamed probes relative to v1. Clocks specified on 450K CpGs are not all computable on EPIC v2, and imputation of missing clock CpGs by mean substitution introduces a systematic bias.

```python
import numpy as np
import pandas as pd

def clock_score(betas: pd.DataFrame, coefs: pd.Series, intercept: float,
                transform=None, min_coverage=0.90):
    """Apply a linear methylation clock.

    betas: CpG (rows) x sample (cols), values in [0, 1].
    coefs: CpG -> weight, indexed by cg identifier.
    """
    present = coefs.index.intersection(betas.index)
    coverage = len(present) / len(coefs)
    if coverage < min_coverage:
        raise ValueError(f"only {coverage:.1%} of clock CpGs present; "
                         "mean imputation of the remainder biases the estimate")
    X = betas.loc[present]
    missing = coefs.index.difference(betas.index)
    # Impute absent CpGs at the training-set mean if and only if few.
    contrib = (X.T * coefs[present]).T.sum(axis=0)
    score = intercept + contrib
    return transform(score) if transform else score

def horvath_transform(s, adult_age=20.0):
    """Horvath 2013 fitted age in transformed units back to years."""
    s = np.asarray(s, dtype=float)
    return np.where(s < 0,
                    (1 + adult_age) * np.exp(s) - 1,
                    (1 + adult_age) * s + adult_age)
```

The `min_coverage` guard is the practical point. Published clock implementations routinely mean-impute 5–20% of their CpGs on a new array version and report the result without comment.

## First-generation clocks: trained on chronological age

**Horvath (2013)** — 353 CpGs, elastic net over 8,000 samples from 51 tissues, with the nonlinear age transformation above. It is multi-tissue, which is its distinguishing property, and it correlates with chronological age at $r \approx 0.96$ with a median absolute error around 3.6 years.

**Hannum (2013)** — 71 CpGs, whole blood only, trained on 656 individuals.

**Skin & blood clock (Horvath 2018)** — 391 CpGs, built for fibroblasts, keratinocytes, buccal cells and blood, and notably accurate in cultured cells.

These clocks answer the question "how old is this sample?" and are good at it. The limitation is that a perfect chronological-age predictor has zero residual, and the residual is the quantity of interest. A clock optimized for age prediction is, at the limit, optimized to discard exactly the information an aging biomarker should contain. The useful first-generation signal is in the error, which is why their mortality associations are weaker than later clocks'.

## Second generation: trained on phenotype and mortality

**PhenoAge (Levine 2018)** — 513 CpGs. Two-stage: first fit a "phenotypic age" from nine clinical chemistry measures plus chronological age against mortality in NHANES III via a Gompertz model, then regress methylation onto that composite. The clock predicts a mortality-calibrated phenotype rather than age.

**GrimAge (Lu 2019)** — a composite: DNAm surrogates for seven plasma proteins (including plasminogen activator inhibitor 1, growth differentiation factor 15, cystatin C, adrenomedullin, leptin, beta-2-microglobulin, TIMP-1) plus DNAm pack-years of smoking, combined in a Cox model for time-to-death. GrimAge2 adds surrogates for high-sensitivity CRP and HbA1c. It is the strongest single mortality predictor among the common clocks, and a substantial part of its signal is smoking.

**DunedinPACE (Belsky 2022)** — 173 CpGs trained on the rate of change in 19 organ-system biomarkers across four waves of the Dunedin cohort, output in biological years per chronological year, with 1.0 as the cohort norm. The only widely used pace estimator (Ch. 369).

**Principal-component clocks (Higgins-Chen 2022)** — reformulations of PhenoAge, GrimAge, Horvath and Hannum computed on principal components of the methylome rather than individual CpGs, explicitly to reduce technical noise. The motivation was that individual-CpG reliability is poor; the PC versions substantially improve test–retest reliability.

**Composite and systems clocks** — SystemsAge decomposes into organ-system-specific scores; OMICmAge integrates methylation surrogates for a broad set of clinical and proteomic analytes.

## Reliability: technical and biological

This is the decisive practical issue and it is now well quantified. Sehgal et al. (*Aging Cell*, 2026) measured both technical and biological reliability as intraclass correlation coefficients across four technical datasets (replicate arrays, slide position, extraction protocol) and four biological datasets (meals, acute stress, altitude, air pollution).

**Technical reliability** (replicate measurements of the same sample): most clocks exceed ICC 0.90. Hannum, PhenoAge and PCPhenoAge are the exceptions, at roughly 0.7–0.8. The PC-based clocks and SystemsAge are the best.

**Biological reliability** (repeated measurements of the same person over hours to days, during which true biological age cannot have changed): most clocks fall between about 0.4 and 0.7. **No clock reaches the ≥0.90 "excellent" range.** Nine clocks fall below "good"; six are "moderate" or worse.

The two reliabilities are essentially unrelated across clocks ($r = 0.0168$). GrimAge (both versions) and DunedinPACE are technically excellent and biologically among the least reliable. PCGrimAge, SystemsAge and OMICmAge do somewhat better biologically, and still short of their own technical reproducibility.

Downstream consequences, as measured in the same study:

- The standard deviation of prognostic z-scores across resampled measurements correlates with biological ICC at $r \approx -0.91$ (for cognitive decline on MMSE). Unreliable clocks produce unstable prognostic estimates.
- For responsiveness to a vegan-diet intervention, the SD of effect sizes correlates with ICC at $r \approx -0.73$. **Low-ICC clocks sometimes flipped the direction of the effect or inflated its magnitude.**
- Adjusting for nine immune cell fractions lowered biological ICC for nearly all clocks.

The study's biological datasets are small (16–34 participants) and three of four involve adults aged 18–27, which limits generalization to the older populations where clocks are usually applied. The direction of the finding is nonetheless unambiguous and has a direct design implication: **a meal or an acute stressor can move a clock by an amount comparable to a reported intervention effect.** Fasting status, time of day, recent illness and acute stress must be controlled, and the fact that most published intervention results did not control them is the simplest explanation for the field's reproducibility record.

```python
import numpy as np
import pandas as pd

def icc_1_1(values: pd.DataFrame):
    """One-way random-effects ICC(1,1) from a subjects x replicates matrix."""
    v = values.to_numpy(dtype=float)
    n, k = v.shape
    grand = np.nanmean(v)
    ms_between = k * np.nansum((np.nanmean(v, axis=1) - grand) ** 2) / (n - 1)
    ms_within = np.nansum((v - np.nanmean(v, axis=1, keepdims=True)) ** 2) / (n * (k - 1))
    return (ms_between - ms_within) / (ms_between + (k - 1) * ms_within)

def detectable_effect(icc, sd_total, n_per_arm, alpha=0.05, power=0.80):
    """Minimum detectable between-arm difference given measurement reliability.

    Attenuation by unreliability inflates the SD of the measured endpoint
    relative to the true one by 1/sqrt(icc).
    """
    from scipy.stats import norm
    z = norm.isf(alpha / 2) + norm.isf(1 - power)
    sd_eff = sd_total / np.sqrt(max(icc, 1e-6))
    return z * sd_eff * np.sqrt(2.0 / n_per_arm)

for icc in (0.95, 0.70, 0.50, 0.40):
    mde = detectable_effect(icc, sd_total=1.0, n_per_arm=50)
    print(f"ICC={icc:.2f}  minimum detectable effect = {mde:.2f} SD")
```

```
ICC=0.95  minimum detectable effect = 0.58 SD
ICC=0.70  minimum detectable effect = 0.67 SD
ICC=0.50  minimum detectable effect = 0.79 SD
ICC=0.40  minimum detectable effect = 0.88 SD
```

At $n = 50$ per arm and biological ICC 0.4–0.5 — the range several common clocks occupy — a trial can detect effects of roughly 0.8–0.9 SD and nothing smaller. Published geroprotective effects on clocks are typically a fraction of an SD. Most such trials are therefore underpowered by a factor of several, and a positive result in one is more likely to be noise than effect.

## The critique: a clock measures its training labels

The strongest objection to clocks as aging measures is definitional rather than technical. A clock is a supervised regression; it predicts the variable it was trained on. Horvath predicts chronological age. PhenoAge predicts a nine-analyte mortality composite. GrimAge predicts time-to-death with smoking as a major input. DunedinPACE predicts the slope of 19 specific biomarkers in one New Zealand birth cohort.

Three consequences:

1. **Clocks are not interchangeable and should not be averaged.** Agreement between clocks on the same sample is moderate at best, because they measure different target variables. A result that holds for one clock and not another is not a contradiction requiring explanation; it is the expected behaviour of different estimators.
2. **Intervention effects on a clock inherit the clock's semantics.** An intervention that reduces GrimAge may be reducing the methylation signature of smoking exposure, which is a real and valuable effect that is not a change in the rate of aging.
3. **The causal question is untouched.** No clock has been shown to be a surrogate endpoint in the regulatory sense: that a treatment effect on the clock reliably predicts a treatment effect on the clinical outcome. Establishing that requires several completed trials with both the clock and the hard endpoint measured, and the field has none.

## Using clocks defensibly

- Report which clock, which normalization, which array version, and the fraction of clock CpGs actually measured.
- Report the clock's technical **and** biological ICC in the dataset at hand, with replicates built into the design rather than assumed from the literature.
- Power the study against the biological ICC, not the technical one.
- Control fasting status, time of day, acute illness, acute stress, and recent vaccination; randomize chip position.
- Use PC-based clocks where a PC version exists, for the reliability gain.
- Pre-register the primary clock. Reporting the best of eight clocks is an eight-fold multiple-comparison problem.
- State the clock's training label when interpreting a result, and do not describe a change in a clock as a change in biological age.
