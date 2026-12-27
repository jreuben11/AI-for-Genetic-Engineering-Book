# Chapter 167 - The Affinity Prediction Problem

- [The claim](#the-claim)
- [The counter-evidence](#the-counter-evidence)
  - [Large-scale comparison against ensemble physics](#large-scale-comparison-against-ensemble-physics)
  - [Interpolation, not generalization](#interpolation-not-generalization)
  - [PLABench: the leakage-controlled measurement](#plabench-the-leakage-controlled-measurement)
  - [Structure-free models match structure-based ones](#structure-free-models-match-structure-based-ones)
  - [The data are not clean enough](#the-data-are-not-clean-enough)
- [The prospective evidence](#the-prospective-evidence)
- [What the evidence supports](#what-the-evidence-supports)
- [How to evaluate an affinity model](#how-to-evaluate-an-affinity-model)
- [The alternatives](#the-alternatives)
- [Hybrid designs](#hybrid-designs)

Predicting binding affinity from structure is the field's central unsolved problem and, in 2025–26, the site of its most contested claim. A co-folding backbone with an affinity head reportedly approaches free-energy-perturbation accuracy at a thousandth of the cost. A sequence of independent evaluations has pushed back hard. This chapter lays out what was claimed, what was measured, and what the evidence supports.

The framing from Ch. 164 governs everything here: a tenfold potency gain is 1.36 kcal mol⁻¹, the useful range of drug discovery is about 12 kcal mol⁻¹, and the errors of every method discussed are 1–3 kcal mol⁻¹. A method that cannot resolve below ~1 kcal mol⁻¹ cannot rank analogues in a series, which is the task lead optimization requires.

## The claim

**Boltz-2** adds two heads to an AlphaFold3-like trunk: a regression head predicting affinity (trained on $\log$ IC₅₀-scale labels) and a binary binding-classification head, both reading the trunk's structural embeddings for a designated binder component. Reported results:

- Average **Pearson $r = 0.62$** on the FEP+ (OpenFE) benchmark with targets held out of training, described as comparable to the OpenFE free-energy pipeline.
- Best performance across the **CASP16 affinity challenge**, 140 complexes.
- Roughly **double the average precision** of ML and docking methods on MF-PCBA retrospective hit-discovery screens.
- **Over 1000× faster** than FEP.

The architectural pitch is coherent: a model that has already placed the ligand in the pocket has the representation from which affinity ought to be readable, and the affinity labels available (BindingDB, ChEMBL) are three orders of magnitude more numerous than crystallographic complexes.

## The counter-evidence

### Large-scale comparison against ensemble physics

Wan, Zhang, Xue and Coveney (UCL, arXiv:2603.05532) benchmarked Boltz-2 against their ESMACS ensemble free-energy protocol on two targets at a scale no other evaluation has matched: **16,780 compounds for SARS-CoV-2 3CLPro and 21,702 for tankyrase-2**, with fine-grained ESMACS (25 replicas × 10 ns = 250 ns per compound) on the top-100 Boltz-2 selections for each target.

Findings:

- **Global correlation is modest and target-dependent.** TNKS2: Pearson $r = 0.45$, Spearman $\rho = 0.46$. 3CLPro: $r = 0.24$, $\rho = 0.25$. The difference tracks pocket architecture — TNKS2's narrow, well-defined site versus 3CLPro's large branched one.
- **Regression to the centre.** Predictions concentrate between −5 and −8 kcal mol⁻¹, including for probable non-binders. The model does not spread its predictions over the range the chemistry spans.
- **Correlation vanishes exactly where it is needed.** Among the top-100 Boltz-2 selections, correlation with fine-grained ESMACS was **near zero** (Pearson and Spearman both ≈ 0) regardless of how protonation and saturation states were assigned. The variance of Boltz-2's predictions within that subset is below 1.0 kcal mol⁻¹ — below the model's own run-to-run reproducibility.
- **Top-100 overlap with the physics method is at chance.** 2 of 100 compounds for 3CLPro, 1 of 100 for TNKS2.
- **Affinity and binding probability disagree.** The two heads, reading the same structural embeddings, correlate only weakly with each other ($r = 0.21$ for 3CLPro, 0.25 for TNKS2).
- **Confidence scores are uninformative.** Every ligand in both libraries scored above 0.8; ~90% above 0.9. Discriminatory power appears only above 0.95.
- **Reproducibility is high but not sufficient.** Between independent inference runs, $r = 0.913$ (3CLPro) and $0.962$ (TNKS2) — yet absolute differences reach ~1.5 kcal mol⁻¹, which exceeds the spread of the top-ranked subset.
- **Predicted ligand geometries drift in saturation state** (Ch. 166), and ESMACS run from docked structures gave more favourable binding free energies than ESMACS run from Boltz-2 structures.

The structural half of the same study found that for 3CLPro, a substantial fraction of ligands were placed at non-native sites — up to five distinct binding sites across the library, with ~11.3% of ligands showing LDDT-PLI deviation above 6 Å.

### Interpolation, not generalization

MIRAGE (arXiv:2609.14491) measures interpolation and redundancy in affinity benchmarks directly and finds that co-folding affinity results reported as approaching FEP accuracy sit largely within the interpolation regime — the test complexes are close to training complexes under the relevant similarity measures. A separate analysis identified and corrected systematic data leakage in protein–ligand affinity benchmarks, with performance dropping on corrected splits (bioRxiv 10.64898/2026.06.29.735309).

Runs N' Poses (Ch. 166) adds the scaling evidence: Boltz-2, trained on more than 25,000 additional PDB entries relative to Boltz-1, did not generalize better.

### PLABench: the leakage-controlled measurement

The sharpest available number comes from PLABench (Wang and Cheng, bioRxiv 10.64898/2026.09.17.752433), which evaluates nine methods — six structure-based (Boltz-2, FLOWR.root, Graph_RG, LCDD-team, FlowDock, MFE) and three sequence-based (DeepDTA, LLF, MixingDTA) — under splits built to remove leakage.

Its construction is the part to copy. The training corpus is PDBbind v2020 refined with CASF-2013/2016 and CSAR-HiQ overlaps excluded (4,962 of 5,316 complexes retained; 4,465 train, 497 validation). Its leakage-controlled test set is drawn from ChEMBL35 with **every test ligand at ECFP4 Tanimoto ≥ 0.85 to any training molecule removed, regardless of target**, EC₅₀ records excluded and targets with fewer than 10 ligands dropped — leaving 4,862 complexes across 71 targets. Davis (25,772 pairs, 379 proteins, 68 ligands) and KIBA (117,657 pairs, 229 proteins, 2,068 ligands) are evaluated under random, cold-target and cold-drug splits. Where no experimental complex exists, structures come from AlphaFold3.

On the leakage-controlled ChEMBL35 set, the best method is FLOWR.root at **Pearson $r = 0.392$, Kendall $\tau = 0.264$, RMSE 0.928**; Boltz-2 is second at $r = 0.321$, $\tau = 0.211$. An ensemble of the two reaches $r = 0.410$. For comparison, FLOWR.root's reported Pearson on the FEP+/OpenFE industry benchmark is 0.86 and Boltz-2's reported FEP+ figure is 0.62 (Ch. 175). The gap between 0.86 and 0.392 is the measurement of what leakage control costs.

Two further findings matter as much as the headline:

- **Family-level blind spots.** Cytochrome P450 was failed by every model — FLOWR.root at $r = -0.373$, the ensemble at $-0.514$. Transcription factors were poor for Boltz-2 ($r = -0.188$) and for the ensemble ($-0.113$). Negative correlation on a whole target family is worse than no prediction, and an aggregate figure averaged across families conceals it.
- **Contamination is live even in blind challenges.** A cross-corpus audit of the CASP16 affinity targets found test ligands present in the models' training data: 19 of 123 Autotaxin (L3000) ligands in Boltz-2's training set and 14 of 123 in FLOWR.root's, plus 1 of 17 Chymase (L1000) ligands in each.
- **Better input poses did not give better affinity.** On L3000 ($n = 93$), native interactions recovered rose from 35.4% to 52.0% to 73.1% as ligand RMSD improved from 6.96 Å to 3.72 Å to 0.76 Å, while total interaction counts stayed at 97.0–103.6% of the crystal complex's — and higher pose accuracy did not consistently improve affinity correlation. The affinity head is not reading the pose in the way the architecture implies.

The authors' conclusion is the correct summary of the whole subfield: "training scale and structural input alone cannot guarantee cross-target generalization."

### Structure-free models match structure-based ones

STORM (arXiv:2611.23777) and Savant predict affinity from sequence and SMILES with no structure and perform competitively on the standard affinity benchmarks. If structural input is not required to match a structure-based model, the benchmark is not measuring structural reasoning — it is measuring whatever a sequence-plus-ligand model can also learn, which is target-family identity and ligand-series membership.

### The data are not clean enough

Assay-Aware BindingDB (arXiv:2609.34001) documents the heterogeneity in the training data: bioactivity values pooled across assay formats, conditions and types, with the experimental context discarded. A model trained on the pooled labels is fitting a mixture of quantities. The curated alternative — preserving assay context as a conditioning variable — is the right construction and is not what the deployed models were trained on.

## The prospective evidence

The strongest evidence in either direction comes from a prospective study on a target with exceptional experimental depth. Kim, Correy, Hall et al. (UCSF; Shoichet and Fraser labs) evaluated co-folding across **551 ligands bound to the SARS-CoV-2 NSP3 macrodomain (Mac1)**, 489 of adequate quality for scoring, all determined after the models' training cut-offs, plus three prospective virtual screens against AmpC β-lactamase, dopamine D4 and σ2 receptors.

Results:

- **Pose prediction works.** AF3, Boltz-2 and Chai-1 each reproduced more than 50% of Mac1 ligand poses to better than 2 Å RMSD.
- **Conformational response is not predicted.** The peptide flip and large loop opening that stabilize ligand binding in this system were not recapitulated.
- **Affinity signal is real but weak.** For AF3 and Chai-1, ligand pose confidence tracked experimental potency weakly but significantly; DOCK3.7 energies were only weakly correlated. **Boltz-2 affinity predictions showed the strongest correlation with measured potency, and after calibration achieved lower mean absolute error than a baseline predictor.**
- **Rescoring hit lists: mixed.** AF3 ligand pose confidence did **not** separate true ligands from high-scoring false positives as effectively as docking scores or Boltz-2 affinity predictions did.
- **The useful conclusion is complementarity.** Docking score and co-folding confidence or affinity correlate modestly with potency and do so *independently*, which is the argument for integrating physics-based and deep-learning scores rather than choosing between them.

Note what "after calibration" is doing. A target-specific calibration — fitting a linear map from predicted to measured potency on a subset — is the step that makes the predictions usable, and it requires measured data for that target. This is not zero-shot affinity prediction; it is a learned prior that a small experimental set calibrates.

## What the evidence supports

**Supported:**

- Co-folding affinity heads are useful **binary classifiers**: binder versus non-binder, active versus inactive in a screen. The MF-PCBA average-precision gains and the Mac1 hit-list results are consistent with this.
- They are useful for **early enrichment in virtual screening**, especially after adaptation on a small amount of target-specific activity data (arXiv:2609.24302 reports exactly this; the open fine-tuning recipe is bioRxiv 10.64898/2026.05.26.727958).
- Their errors are **independent of docking's**, so consensus helps.
- **Calibrated on target-specific data**, they can beat a naive baseline on absolute error.

**Not supported:**

- Zero-shot quantitative affinity prediction at FEP accuracy on novel targets.
- Rank-ordering analogues within a congeneric series — the hit-to-lead and lead-optimization task. The variance of the predictions in a tight series is below the model's own reproducibility.
- Using the model's internal confidence as a reliability filter.
- Any claim benchmarked on data inside the interpolation regime, which is most published affinity benchmarks.

The honest summary: these models are good screening filters and poor potency predictors, and the published FEP-comparable correlation is a statement about a benchmark whose test complexes resemble its training complexes.

## How to evaluate an affinity model

```python
import numpy as np
from scipy.stats import pearsonr, spearmanr, kendalltau

def affinity_report(pred, meas, series_id=None, assay_sd=0.6):
    """pred, meas in log units (pIC50 / pKd). series_id groups congeneric series."""
    out = {
        "n": len(pred),
        "pearson": pearsonr(pred, meas)[0],
        "spearman": spearmanr(pred, meas)[0],
        "kendall": kendalltau(pred, meas)[0],
        "mae_kcal": np.abs(pred - meas).mean() * 1.36,
        "pred_sd": float(np.std(pred)),          # regression-to-centre diagnostic
        "meas_sd": float(np.std(meas)),
        "mae_vs_mean_baseline": np.abs(meas - meas.mean()).mean() * 1.36,
        "assay_noise_floor_kcal": assay_sd * 1.36,
    }
    if series_id is not None:                    # the number that matters
        within = [spearmanr(pred[series_id == s], meas[series_id == s])[0]
                  for s in np.unique(series_id)
                  if (series_id == s).sum() >= 5]
        out["within_series_spearman_median"] = float(np.nanmedian(within))
        out["n_series"] = len(within)
    return out
```

The mandatory comparisons, in order of how often they are omitted:

1. **Against predicting the dataset mean.** If MAE does not beat the mean baseline, the model carries no information. The Mac1 study makes this comparison explicitly; most do not.
2. **Within-series Spearman**, not pooled correlation. Pooled correlation across targets is dominated by between-target differences in typical potency, which a model can get from target identity alone.
3. **Against the assay noise floor.** ~0.5–0.7 log units (0.7–1.0 kcal mol⁻¹) for pooled public data.
4. **Prediction spread versus measurement spread.** A model whose predictions span 1 kcal mol⁻¹ over data spanning 6 cannot rank anything, whatever its correlation.
5. **Training-set similarity stratification**, and performance per target family. Report binned by ligand and pocket similarity to training, as Runs N' Poses does, and per family, since PLABench shows whole families at negative correlation behind a positive aggregate.
6. **Protein ablation** (Ch. 165).
7. **Run-to-run reproducibility**, and whether the prediction spread in the decision-relevant subset exceeds it.

## The alternatives

| Method | Cost per compound | Typical accuracy | Regime |
|---|---|---|---|
| Docking score | $10^{-4}$–$10^{-3}$ CPU-h | enrichment only, no affinity | $10^6$–$10^{10}$ compounds |
| Learned scoring function | $10^{-3}$ GPU-h | $r \approx 0.4$–0.6 on diverse sets, ~0 within series | $10^5$–$10^7$ |
| Co-folding affinity head | $10^{-2}$ GPU-h | classifier good; regressor unreliable zero-shot | $10^3$–$10^5$ |
| MMPBSA / ESMACS | $10^0$–$10^1$ GPU-h | $r \approx 0.5$–0.7, ~1.5–2 kcal mol⁻¹ | $10^2$–$10^4$ |
| Relative FEP (FEP+, OpenFE) | $10^1$–$10^2$ GPU-h | ~1 kcal mol⁻¹ RMSE within series | $10^1$–$10^3$ |
| Absolute binding FEP | $10^2$–$10^3$ GPU-h | ~1–1.5 kcal mol⁻¹ | $10^0$–$10^2$ |
| Measured assay | ~$50, days | 0.2–0.5 log units | the ground truth |

Ch. 168 covers the physics methods. The practical reading of this table: there is a cost–accuracy frontier, learned affinity models occupy a new point on it that is fast and roughly classifier-grade, and nothing has yet moved the frontier at the accurate end. The target-specific QSAR trained on a project's own measured series (Ch. 157) remains the most accurate cheap predictor for that series, and co-folding's role is for chemistry and targets where no such series exists.

## Hybrid designs

The constructions that the evidence supports:

- **Docking to generate, co-folding to rescore.** BoltzDock (bioRxiv 10.64898/2026.12.18.775133) combines docking-generated poses with Boltz-2 scoring to make co-folding affordable at ultra-large-library scale. The pattern generalizes: use the cheap method for search and the expensive one for the surviving $10^3$–$10^4$.
- **Consensus of independent errors.** Docking score plus co-folding affinity plus a target-specific QSAR, rank-combined. Justified by the Mac1 finding of independent modest correlations.
- **Few-shot calibration.** Fine-tune or linearly calibrate the affinity head on the project's measured compounds as they accumulate. This converts the model from a zero-shot predictor into a prior that experimental data corrects, which is what the evidence says it is.
- **Physics on the shortlist.** Whatever ranks the top 50, run relative FEP on the analogue series before committing synthesis.
