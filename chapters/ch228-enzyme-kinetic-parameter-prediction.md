# Chapter 228 - Enzyme Kinetic Parameter Prediction

- [The quantities](#the-quantities)
- [The data](#the-data)
- [CatPred](#catpred)
- [The leakage critique](#the-leakage-critique)
- [Further entries](#further-entries)
- [Downstream use](#downstream-use)
- [What the field can currently support](#what-the-field-can-currently-support)

Predicting $k_{\text{cat}}$, $K_m$ and $K_i$ from sequence and reaction, without computing a mechanism, is the throughput answer to Ch. 223-227. It is also the clearest case in this book of a field whose reported accuracy is dominated by data leakage, and where the honest ceiling is set by the measurements rather than by the models.

## The quantities

For Michaelis-Menten kinetics, $v = k_{\text{cat}}[E][S]/(K_m + [S])$. $k_{\text{cat}}$ is the turnover number of the saturated enzyme, $K_m$ the substrate concentration at half-maximal rate, and $k_{\text{cat}}/K_m$ the specificity constant governing the dilute-substrate regime. $K_i$ is an inhibition constant whose interpretation depends on the inhibition mode.

$K_m$ is a thermodynamic-like quantity that approximates a dissociation constant when substrate binding equilibrates fast relative to catalysis. $k_{\text{cat}}$ is a composite rate over every step after binding, so it is the parameter with the least direct structural interpretation and, predictably, the hardest to predict.

## The data

BRENDA and SABIO-RK aggregate published kinetics without standardizing assay conditions: pH, temperature, buffer, ionic strength, substrate saturation and whether a value is for the physiological substrate all vary and are inconsistently recorded. $k_{\text{cat}}$ values for the same enzyme differ by more than one log unit across papers.

That is the noise floor, and it is about 1.4 kcal/mol of equivalent barrier uncertainty (Ch. 227). It bounds every model trained on this data.

## CatPred

CatPred is the best-documented entry (Boorla and Maranas, *Nat. Commun.* 2025, 16, doi 10.1038/s41467-025-57215-9; bioRxiv 10.1101/2024.03.10.584340). CatPred-DB holds **23,197 $k_{\text{cat}}$, 41,174 $K_m$ and 11,929 $K_i$** measurements, split 80/10/10 with no enzyme-substrate pair shared across splits.

| Metric | $k_{\text{cat}}$ | $K_m$ | $K_i$ |
|---|---|---|---|
| Held-out test $R^2$ | 0.607 | 0.648 | 0.637 |
| Within one order of magnitude | ~80% | ~87% | ~70% |
| OOD $R^2$ ($\le$99% identity to training) | **0.390** | 0.536 | **0.409** |
| OOD within one order of magnitude | 63.5% | 82.7% | 58.6% |
| $R^2$ at 40% identity cutoff | **0.33** | 0.48 | 0.42 |

The identity-dependence is the result. $k_{\text{cat}}$ $R^2$ falls from 0.607 to 0.390 merely by excluding near-identical sequences, and to 0.33 at 40% identity — which is the regime an engineering campaign on a novel enzyme actually occupies. $K_m$ degrades least, consistent with it being a binding-like quantity that structure and chemistry constrain more directly.

Uncertainty quantification uses a Gaussian negative-log-likelihood head with a ten-model ensemble, with aleatoric uncertainty as the root mean ensemble variance and epistemic as the standard deviation of ensemble means. No formal calibration metric is reported. Filtering to the lowest-uncertainty quartile raises $R^2$ to 0.78, 0.76 and 0.61 with MAE about 36% lower — useful triage, which is the realistic deployment of these models.

Comparators as CatPred reports them: DLKcat, trained on 16,838 $k_{\text{cat}}$ values, scored $R^2 = -0.61$ on dissimilar sequences in an independent evaluation; TurNuP, trained on 4,271 values, gave OOD $k_{\text{cat}}$ $R^2$ 0.40 against CatPred's 0.39; UniKP gave in-distribution 0.65 against 0.61. The authors attribute the $k_{\text{cat}}$ ceiling to experimental noise rather than architecture, and report that equivariant GNN structural features gave no gain. Engineered and mutant enzymes were excluded, and pH and temperature are not modelled.

## The leakage critique

Homology-aware splitting is the general requirement (Ch. 14), and this field supplies the clearest measurement of what ignoring it costs. An independent evaluation on a held-out set (KcatTIE) and its 64-point subset at under 0.5 identity to each model's training data gives the sharpest available picture (Zhang et al., Research Square, doi 10.21203/rs.3.rs-9154046/v1, April 2026):

| Model | Spearman, full | Spearman, <0.5 identity | Pearson, full → subset | MAE, full → subset |
|---|---|---|---|---|
| UniKP | 0.573 | **0.346** | 0.000 → −0.007 | 233.5 → 410.5 |
| CataPro | 0.544 | 0.184 | 0.129 → 0.060 | 234.9 → 415.6 |
| TurNuP | 0.517 | 0.257 | 0.198 → 0.005 | 230.1 → 414.6 |
| DLKcat | 0.407 | 0.237 | −0.046 → −0.093 | 242.4 → 420.3 |
| EITLEM-Kinetics | 0.380 | **−0.192** | 0.187 → −0.124 | 1076.5 → 421.5 |

Only UniKP stays above Spearman 0.3 on dissimilar sequences, and **every model's Pearson correlation collapses to approximately zero on the full set** — meaning rank order is the only thing that survives, and absolute predictions carry no information. EITLEM-Kinetics goes negative. CatPred was not included in this benchmark, and no trivial baseline was reported, which is itself a gap: the comparison a reader needs is against predicting the mean $k_{\text{cat}}$ of the enzyme's EC class.

CataPro is the one model among the five trained with sequence-identity clustering (CD-HIT at identity below 0.4), on the explicit argument that earlier models overfit to sequence similarity; its own reported metrics were not verifiable (Wang et al., *Nat. Commun.* 2025, 16, doi 10.1038/s41467-025-58038-4).

## Further entries

**KcatNet** applies geometric learning for genome-wide prediction: 11,757 entries, 11,288 unique reactions, 7,441 unique enzymes from wild-type data plus BRENDA 2023.1 and SABIO-RK mutants (bioRxiv 10.1101/2025.03.09.642294). Reported test metrics: Pearson 0.84, $R^2$ 0.69, RMSE 0.78, MAE 0.55; mutants $R^2$ 0.71 against wild types at 0.59; unseen enzymes ($N = 1{,}116$) $R^2$ 0.57 and RMSE 0.90; a high-identity subset at Pearson 0.90.

The methodological caveat is decisive: the split was **random 80/20**, with sequence identity analysed post hoc rather than used for splitting. Given the leakage results above, metrics from a randomly split dataset in this field are not comparable to identity-clustered ones. The v4 text is also internally inconsistent on test-set size, stating $n = 1{,}175$ where 20% would be about 2,351.

**MCKcat** fuses sequence and reaction fingerprints by cross-attention; **DeepEnzyKat** uses adaptive expert ensembles; **EITLEM-Kinetics** applies iterative transfer learning. Figures for these were not verified. Useful 2026 syntheses: *Brief. Bioinform.* 2026, 27(5):bbag533 on integrative approaches, and Ge et al., *Adv. Sci.* 2026, doi 10.1002/advs.77789 on turnover-number prediction for rational evolution.

```python
"""Evaluating a kinetic-parameter predictor the way the leakage literature requires.

Overall correlation on a random split is the number these models are usually
reported with and is the number the field has shown to be inflated. Identity
stratification and a class-mean baseline are the minimum honest report.
"""
import numpy as np
from scipy.stats import pearsonr, spearmanr


def identity_stratified_metrics(y_true, y_pred, max_identity_to_train, bins=(0.4, 0.5, 0.8, 1.01)):
    """Metrics by maximum sequence identity to the training set.

    y_* are log10 values, as every model in this field predicts.
    """
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    ident = np.asarray(max_identity_to_train, float)

    out = {}
    lower = 0.0
    for upper in bins:
        mask = (ident >= lower) & (ident < upper)
        if mask.sum() >= 5:
            t, p = y_true[mask], y_pred[mask]
            out[f"[{lower:.2f},{upper:.2f})"] = {
                "n": int(mask.sum()),
                "spearman": float(spearmanr(t, p).statistic),
                "pearson": float(pearsonr(t, p).statistic),
                "r2": float(1.0 - np.sum((t - p) ** 2) / np.sum((t - t.mean()) ** 2)),
                "mae_log10": float(np.abs(t - p).mean()),
                "within_1_order": float((np.abs(t - p) <= 1.0).mean()),
            }
        lower = upper
    return out


def class_mean_baseline(y_true_train, ec_train, ec_test):
    """Predict the training mean of the enzyme's EC class. Any model that does not
    beat this on out-of-distribution data has learned nothing transferable."""
    y = np.asarray(y_true_train, float)
    by_class: dict[str, list[float]] = {}
    for v, ec in zip(y, ec_train):
        for depth in (4, 3, 2, 1):
            by_class.setdefault(".".join(str(ec).split(".")[:depth]), []).append(v)
    overall = float(y.mean())

    preds = []
    for ec in ec_test:
        parts = str(ec).split(".")
        value = overall
        for depth in (4, 3, 2, 1):
            key = ".".join(parts[:depth])
            if key in by_class and len(by_class[key]) >= 3:
                value = float(np.mean(by_class[key]))
                break
        preds.append(value)
    return np.array(preds)


def uncertainty_triage(y_true, y_pred, uncertainty, quantile=0.25):
    """Accuracy on the lowest-uncertainty quantile. This is the deployment mode
    these models support: triage, not point prediction."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    u = np.asarray(uncertainty, float)
    keep = u <= np.quantile(u, quantile)
    t, p = y_true[keep], y_pred[keep]
    return {
        "n_retained": int(keep.sum()),
        "fraction_retained": float(keep.mean()),
        "r2": float(1.0 - np.sum((t - p) ** 2) / np.sum((t - t.mean()) ** 2)),
        "mae_log10": float(np.abs(t - p).mean()),
        "mae_reduction_vs_all": float(1.0 - np.abs(t - p).mean() / np.abs(y_true - y_pred).mean()),
    }
```

## Downstream use

Predicted kinetic parameters feed proteome allocation and genome-scale models. Enzyme-constrained flux balance analysis (Ch. 251) adds a constraint that the total enzyme mass allocated to a flux distribution cannot exceed the proteome budget:

$$\sum_i \frac{v_i}{k_{\text{cat},i}} \cdot \text{MW}_i \le P_{\text{total}}$$

Every $k_{\text{cat}}$ in that sum is usually a prediction, because measurements exist for a small minority of an organism's enzymes. The sensitivity is one-sided and asymmetric: underestimating a $k_{\text{cat}}$ forces the model to allocate more protein than necessary, which tightens the constraint and can make a feasible flux infeasible; overestimating relaxes it. With an OOD $R^2$ near 0.39 and a one-log-unit error on more than a third of predictions, the resulting proteome allocation carries errors that propagate nonlinearly through the optimization.

The defensible use is to seed a model with predictions and then identify, by sensitivity analysis, the small number of $k_{\text{cat}}$ values whose uncertainty dominates the predicted phenotype, and measure those. Treating a full predicted $k_{\text{cat}}$ vector as data is not supported by the accuracy figures above.

## What the field can currently support

Rank-ordering candidate enzymes for a reaction within a family, with triage by predicted uncertainty. That is the use the numbers support.

What it does not support: absolute $k_{\text{cat}}$ for a novel enzyme, where Pearson correlation is approximately zero across models; mutant effect prediction, since engineered variants were excluded from CatPred's training and the models that include them did so under random splits; and any comparison across assay conditions, since pH and temperature are not modelled at all.

The ceiling argument deserves a closing qualification. CatPred's authors attribute the $k_{\text{cat}}$ ceiling to experimental noise, which is plausible given the one-log-unit disagreement in the source databases. But a noise ceiling and a leakage artefact are distinguishable: if noise were the binding constraint, performance would not collapse so sharply with sequence identity, since noise is identity-independent. The identity-dependence in the tables above indicates that a substantial part of the reported in-distribution performance is memorization, and the remaining signal at low identity — Spearman 0.35 at best — is what the models have actually learned.
