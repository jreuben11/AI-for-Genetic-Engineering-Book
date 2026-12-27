# Chapter 371 - Multi-Omic and Functional Aging Measures

- [Transcriptomic clocks](#transcriptomic-clocks)
- [Proteomic clocks](#proteomic-clocks)
- [Metabolomic and glycomic measures](#metabolomic-and-glycomic-measures)
- [Imaging-derived age](#imaging-derived-age)
- [Functional and frailty measures](#functional-and-frailty-measures)
- [Concordance between measures](#concordance-between-measures)

Methylation is not the only substrate from which an age estimate can be regressed, and the alternatives differ in what they capture, how stably they can be measured, and how readily they connect to a mechanism.

## Transcriptomic clocks

Bulk tissue transcriptomes predict chronological age poorly relative to methylation — typical median absolute errors of 7–10 years against methylation's 3–4 — for reasons that are informative rather than incidental. Transcript abundance is dominated by cell-type composition, circadian phase, feeding state and acute stress; it is a state variable on a timescale of hours. Methylation at clock CpGs changes on a timescale of years.

The transcriptomic signal that does carry age information is not primarily the mean expression level but second-order properties:

- **Increased transcriptional noise.** Cell-to-cell variance in expression rises with age across tissues, independently of mean shifts. Single-cell data is required to see it, and it is confounded with technical dropout, so the measurement needs a noise model that separates biological overdispersion from sampling.
- **Loss of co-expression structure.** Modules that are tightly coordinated in young tissue decohere with age. Quantified as the decline in module eigengene variance explained, or as reduced network density.
- **Splicing dysregulation.** Intron retention and alternative-exon usage shift systematically with age, and are measurable from the same data without additional assay.
- **Consistent directional changes.** Across many tissues and species, mitochondrial electron-transport and ribosomal transcripts decline and inflammatory and lysosomal transcripts rise. Single-cell atlases (Tabula Muris Senis, the aging Human Cell Atlas tissues) show these as cell-type-specific rather than global.

```python
import numpy as np
import scanpy as sc

def transcriptional_noise(adata, group_key, cell_type, min_cells=50):
    """Excess over-dispersion per cell type: biological CV^2 above the
    Poisson expectation, computed on size-factor-normalized counts."""
    out = {}
    for grp in adata.obs[group_key].unique():
        sel = adata[(adata.obs[group_key] == grp) &
                    (adata.obs["cell_type"] == cell_type)]
        if sel.n_obs < min_cells:
            continue
        X = sel.layers["counts"].toarray().astype(float)
        sf = X.sum(1, keepdims=True)
        sf /= np.median(sf)
        Y = X / sf                                   # normalized, not logged
        mu = Y.mean(0)
        var = Y.var(0, ddof=1)
        keep = mu > 0.5                              # avoid the dropout regime
        # Poisson expectation after size-factor scaling is var = mu * <1/sf>
        poisson_var = mu[keep] * np.mean(1.0 / sf)
        excess = (var[keep] - poisson_var) / mu[keep] ** 2
        out[grp] = float(np.median(np.clip(excess, 0, None)))
    return out
```

Subtracting the Poisson expectation is what distinguishes this from a measurement of sequencing depth. Reports of increased transcriptional noise with age that compare raw CV² between groups with different depths are measuring depth.

## Proteomic clocks

Plasma proteomics — SomaScan (aptamer, ~7,000–11,000 analytes) and Olink (proximity extension, panels up to ~5,400) — supports age regression with the practical advantage that the analytes are themselves candidate mediators rather than epigenetic marks requiring interpretation.

Two findings have held up across cohorts:

**Non-monotonic trajectories.** Plasma proteome composition does not drift uniformly; large-scale cross-sectional studies report waves of change clustered in particular decades, commonly around the fourth, sixth and eighth. The interpretation is contested — cross-sectional cohorts of different birth years differ in exposure history, and wave detection is sensitive to the smoothing and the sampling density — but the pattern replicates across independent cohorts and platforms.

**Organ-specific clocks.** Oh et al. (*Nature* 2023) assigned plasma proteins to tissues by expression enrichment (≥4-fold over other tissues in GTEx) and fitted per-organ age models from the organ-enriched subsets. Roughly one in five adults showed strongly accelerated aging in at least one organ, and organ-specific age gaps predicted organ-specific disease — brain age gap with Alzheimer's progression, heart age gap with heart failure and atrial fibrillation. The appeal is mechanistic specificity: an organ-specific age gap names a tissue for intervention.

The caution on organ clocks is that "organ-enriched plasma protein" is an inference about tissue of origin, not a measurement of it. A protein enriched in brain tissue appears in plasma through blood–brain barrier transit, which is itself age- and disease-dependent, so a rising brain age gap is partly a measure of barrier permeability.

Platform comparability is a serious operational problem. SomaScan aptamer measurements and Olink PEA measurements of the same protein correlate at median Spearman ρ of roughly 0.4–0.6 across large comparison studies, with a substantial minority of proteins near zero. Cross-platform clock transfer therefore requires refitting, not coefficient transfer.

## Metabolomic and glycomic measures

Metabolomic clocks (Nightingale NMR, Metabolon LC-MS) are less accurate than methylation or proteomic clocks for chronological age but track metabolic health strongly, and the Nightingale platform's standardization across biobanks makes them unusually portable. GlycanAge, derived from IgG N-glycosylation (principally agalactosylated and sialylated species), is notable for responding to inflammatory state on a months timescale, which makes it unusually suitable as an intervention readout and unusually sensitive to confounding by acute illness.

## Imaging-derived age

**Brain age** from structural MRI is the most developed: a CNN or kernel regression from T1-weighted volumes to chronological age, with the residual ("brain-predicted age difference", brain-PAD) as the biomarker. Trained on UK Biobank-scale data, MAE reaches 2.5–4 years. Brain-PAD associates with cognitive decline, mortality and multiple neurological and psychiatric diagnoses.

Two technical issues recur and are worth stating because they apply to every imaging-derived age measure:

**Regression dilution.** Any imperfect age predictor regresses toward the training-set mean, so predicted age is systematically overestimated in the young and underestimated in the old, and the raw residual correlates negatively with chronological age. Correcting by regressing the residual on age (Beheshti/de Lange–Cole correction) is standard and necessary; results reported on uncorrected residuals carry an age confound. The correction must be fitted on a held-out set, not the test set.

**Site and scanner effects.** Multi-site imaging requires harmonization (ComBat/neuroCombat or its longitudinal variants). Unharmonized multi-site brain-age differences frequently reflect scanner rather than biology.

Other imaging-derived ages: retinal fundus photographs ("RetiAGE", predictive of mortality and cardiovascular events, and attractive because the retina is the only directly visualizable vascular bed), chest radiographs, DXA-derived body composition, and facial photographs. The last are the most commercially promoted and the most confounded by factors — sun exposure, adiposity, cosmetic intervention — that have no claim to be aging.

```python
import numpy as np
from sklearn.linear_model import LinearRegression

class AgeGapCorrector:
    """De Lange & Cole bias correction for predicted-age residuals.

    Fit on a held-out calibration set; never on the evaluation set.
    """
    def fit(self, chrono_age, predicted_age):
        self.lm_ = LinearRegression().fit(np.asarray(chrono_age).reshape(-1, 1),
                                          np.asarray(predicted_age))
        return self

    def gap(self, chrono_age, predicted_age):
        a = np.asarray(chrono_age, dtype=float)
        p = np.asarray(predicted_age, dtype=float)
        alpha = float(self.lm_.coef_[0])
        beta = float(self.lm_.intercept_)
        return p - (alpha * a + beta)          # residual about the fitted line
```

## Functional and frailty measures

The measures with the strongest outcome associations are the simplest.

**Gait speed** over 4 m predicts mortality with a hazard ratio per 0.1 m/s that is comparable to, or larger than, most molecular clocks' per-SD hazard ratios; the pooled analysis of nine cohorts by Studenski et al. (*JAMA* 2011, 34,485 participants) established survival stratification across the speed range. **Grip strength** likewise predicts all-cause and cardiovascular mortality across large cohorts.

**Frailty indices** come in two forms, and they are not interchangeable. The *deficit-accumulation* index (Rockwood) is the proportion of a long list of health deficits present, typically 30–70 items; it is continuous, robust to item substitution, and increases roughly exponentially with age. The *phenotypic* frailty definition (Fried) is a five-item syndrome (weight loss, exhaustion, weakness, slowness, low activity) scored 0–5. Deficit indices discriminate mortality better; phenotypic frailty maps better onto a clinical intervention.

An electronic frailty index can be computed directly from coded health records:

```python
import pandas as pd

def deficit_frailty_index(records: pd.DataFrame, deficit_codes: dict,
                          min_items=30):
    """Rockwood-style FI from coded diagnoses.

    records: columns [patient_id, code]
    deficit_codes: deficit_name -> set of codes counting as that deficit
    """
    if len(deficit_codes) < min_items:
        raise ValueError("deficit indices need >= ~30 items to be stable")
    out = {}
    grouped = records.groupby("patient_id")["code"].apply(set)
    for pid, codes in grouped.items():
        present = sum(1 for cs in deficit_codes.values() if codes & cs)
        out[pid] = present / len(deficit_codes)
    return pd.Series(out, name="frailty_index")
```

The index is remarkably insensitive to which deficits are chosen, provided there are enough of them and they are not all from one organ system — which is itself evidence that it is measuring a system-level quantity rather than any specific pathology.

## Concordance between measures

The empirical finding, across cohorts with multiple measures, is that aging biomarkers of different modalities correlate weakly with each other once chronological age is partialled out — typically $r = 0.1$–$0.4$ between methylation age acceleration, proteomic age gap, brain-PAD and frailty index. Three readings, all partly true:

1. **Aging is not one process.** Different organ systems deteriorate at different rates in the same person, which is precisely what the organ-clock results show. Under this reading, low concordance is the correct answer and a single composite is the wrong object.
2. **Each measure is noisy.** Attenuation by unreliability caps the observable correlation at $\sqrt{\rho_{11}\rho_{22}}$; with biological ICCs around 0.5, the ceiling on an observed correlation is ~0.5 even if the underlying constructs were identical. Much of the apparent discordance in the methylation literature is this.
3. **The measures capture different constructs.** Mortality-trained, age-trained and rate-trained measures should not agree (Ch. 370).

The practical implication is to treat the measures as a profile rather than collapsing them, and to interpret a discordance between, say, an improved methylation score and an unchanged functional measure as the absence of an established relationship rather than as a puzzle. When an intervention study reports agreement across modalities, that is meaningful; when it reports movement in one modality only, that is the base case.
