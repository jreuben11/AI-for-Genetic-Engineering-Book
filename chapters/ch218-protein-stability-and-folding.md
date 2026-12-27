# Chapter 218 - Protein Stability and Folding

- [The measurement](#the-measurement)
- [Predicting ΔΔ*G*](#predicting-deltadelta-g)
  - [The antisymmetry constraint](#the-antisymmetry-constraint)
- [Cold and heat denaturation](#cold-and-heat-denaturation)
- [Stability against function](#stability-against-function)

Folding stability is the same free energy as binding, with the unfolded ensemble as the reference state: $\Delta G_{\text{fold}} = G_{\text{folded}} - G_{\text{unfolded}}$, conventionally reported so that a positive $\Delta G$ means the folded state is favoured. Typical small domains sit at 3-10 kcal/mol, which is the free energy of a few hydrogen bonds — marginal stability is the normal condition, and it is why a single substitution can unfold a protein.

For engineering, stability is both a constraint and a proxy. A designed protein must fold to work, and most computational designs that fail do so by not folding. But stability is not activity, and the relation between them is the main subject at the end of this chapter.

## The measurement

Classically, $\Delta G$ comes from a denaturation curve — urea, guanidinium or temperature — fitted to a two-state model with linear extrapolation to zero denaturant. The method needs purified protein, assumes two-state cooperative folding, and yields one number per construct in days. That throughput ceiling shaped the field: ProTherm-derived datasets are small, redundant and biased toward whatever proteins were convenient.

Mega-scale proteolysis changed the scale. cDNA display proteolysis measures resistance to trypsin and chymotrypsin for a library displayed on its own mRNA, converting protease resistance into $\Delta G$ (Tsuboyama et al., *Nature* 2023, 620:434-444). The dataset is **776,298 high-quality $\Delta G$ values** from about 1.8 million total measurements, across 331 natural and 148 designed domains of 40-72 residues, at pH 7.4 and about 22 °C.

The quality controls are what make it usable as training data. Trypsin and chymotrypsin agreement is $R = 0.94$ after filtering, and the assay reproduces purified-protein measurements with Pearson above 0.75 across 1,188 variants of ten proteins. Dynamic range is about 5 kcal/mol, and estimates with 95% confidence intervals wider than 0.5 kcal/mol are flagged low-confidence.

The constraints are equally important and are frequently ignored when the data is reused. Domains are 72 residues or shorter. The method requires cooperative two-state folding and no aggregation, so anything that unfolds through an intermediate is excluded or misreported. Expression is cell-free. And cleavage from partly folded states causes underestimation of stability — the assay reports the free energy of the most protease-accessible transition, which equals the global folding free energy only when the protein is two-state.

A figure of about 850,000 circulates in secondary sources for this dataset and does not match the paper. Use 776,298 high-quality values, or about 1.8 million raw measurements.

## Predicting $\Delta\Delta G$

The prediction task is the change in stability on mutation, $\Delta\Delta G = \Delta G_{\text{mut}} - \Delta G_{\text{wt}}$. The current baseline table, assembled in a 2026 paper on constraint-aware optimization (arXiv:2606.08100), reports Spearman correlations:

| Method | S669 | S461 | S783 | S2648 | S8754 |
|---|---|---|---|---|---|
| ESM | 0.37 | — | — | — | — |
| ProteinMPNN | 0.43 | — | — | — | — |
| ThermoMPNN | 0.44 | 0.61 | 0.70 | 0.65 | 0.61 |
| Stability Oracle | 0.50 | — | — | — | — |
| SPURS | 0.50 | 0.66 | 0.71 | 0.69 | 0.64 |
| Constraint-aware (arXiv:2606.08100) | 0.540 ± 0.002 | 0.711 | 0.697 | 0.682 | 0.628 |

Two structural facts about this table matter more than the ranking.

**The out-of-distribution gain costs in-distribution performance.** The same method's Megascale-test Spearman falls from 0.749 to 0.713 as the OOD metrics improve. This is the characteristic signature of a method that has traded fitting the training distribution for generalizing off it, and it means a single headline number cannot summarize a stability predictor. Which split produced a reported figure therefore decides what it means (Ch. 14).

**Stabilizing mutations are rare in every benchmark.** Mutations with $\Delta\Delta G < -0.5$ kcal/mol are 4.2% of the Megascale training set, 12.7% of S669, 5.0% of S461 and 11.4% of Ssym-direct. A predictor optimized on overall correlation is dominated by destabilizing mutations, which is the opposite of the engineering use case: finding the few substitutions that stabilize.

### The antisymmetry constraint

Physics requires $\Delta\Delta G(A \to B) = -\Delta\Delta G(B \to A)$. Predictors trained only on forward mutations violate it. Measured on Ssym, the baseline forward bias is **+0.335 kcal/mol**; a soft Siamese regularizer leaves 0.3-0.4 kcal/mol; a bias-corrected loss cuts it below 0.1 kcal/mol but **does not improve OOD Spearman**. Violation grows with effect size, from 0.26 kcal/mol in the most neutral quartile to 0.50 kcal/mol for the largest $|\Delta\Delta G|$.

JanusDDG enforces antisymmetry architecturally by averaging direct and inverse passes, achieving a direct-reverse Pearson of exactly −1.00 by construction (arXiv:2504.03278).

The lesson generalizes beyond stability. Enforcing a known physical constraint improves the *consistency* of a model without necessarily improving its accuracy, because the constraint removes a systematic error that was not the dominant error. Antisymmetry violation is a diagnostic that a model has learned a dataset artefact; fixing it does not supply the physics the model is missing.

```python
"""Stability-predictor evaluation that reports what the engineering use needs.

Overall Spearman is dominated by destabilizing mutations. These metrics
separate stabilizing-mutation recovery and antisymmetry violation.
"""
import numpy as np
from scipy.stats import spearmanr


def stability_metrics(y_true, y_pred, stabilizing_cutoff=-0.5, top_k=20):
    """y_true, y_pred: ddG in kcal/mol, negative = stabilizing."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    stab = y_true < stabilizing_cutoff

    order = np.argsort(y_pred)
    picked = order[:top_k]

    return {
        "spearman_all": float(spearmanr(y_true, y_pred).statistic),
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "stabilizing_fraction": float(stab.mean()),
        "stabilizing_recall_at_cutoff": float((y_pred[stab] < stabilizing_cutoff).mean())
        if stab.any() else float("nan"),
        "precision_top_k": float(stab[picked].mean()),
        "enrichment_top_k": float(stab[picked].mean() / stab.mean()) if stab.any() else float("nan"),
        "mean_true_ddg_top_k": float(y_true[picked].mean()),
    }


def antisymmetry_violation(pred_forward, pred_reverse):
    """Mean |ddG_fwd + ddG_rev| and the signed bias. Physics requires both to be zero."""
    f = np.asarray(pred_forward, float)
    r = np.asarray(pred_reverse, float)
    return {
        "mean_abs_violation": float(np.abs(f + r).mean()),
        "signed_bias": float((f + r).mean() / 2.0),
        "pearson_fwd_rev": float(np.corrcoef(f, r)[0, 1]),
    }
```

`enrichment_top_k` is the metric a design campaign actually cares about: of the twenty substitutions the model ranks most stabilizing, how many are, relative to the base rate. A model with Spearman 0.54 and enrichment 1.2 is of little use for engineering even though the correlation looks respectable.

## Cold and heat denaturation

The folding free energy depends on temperature through a large positive heat capacity change on unfolding, $\Delta C_p$, which arises from burying nonpolar surface. The Gibbs-Helmholtz relation with constant $\Delta C_p$ gives

$$\Delta G(T) = \Delta H_m\left(1 - \frac{T}{T_m}\right) - \Delta C_p\left[(T_m - T) + T \ln\frac{T}{T_m}\right]$$

This is a downward parabola in $T$, so $\Delta G$ passes through zero twice: once at the familiar melting temperature and once at a lower temperature, usually below 0 °C and so observable only under destabilizing conditions. Cold denaturation is not a curiosity — it is a direct consequence of the hydrophobic effect's temperature dependence, and it is why extrapolating thermostability engineering from one temperature to another fails.

The engineering reading: raising $T_m$ and raising $\Delta G$ at the operating temperature are different objectives. A mutation that increases $\Delta H_m$ raises $T_m$ and may do nothing at 25 °C; one that reduces $\Delta C_p$ flattens the parabola and broadens the stable range without moving $T_m$ much. Ancestral sequence reconstruction (Ch. 229) tends to produce the first kind.

```python
import numpy as np

R_KCAL = 0.001987204259


def gibbs_helmholtz(T, Tm, dHm, dCp):
    """Folding free energy (kcal/mol) versus temperature (K).
    Tm in K, dHm in kcal/mol at Tm, dCp in kcal/(mol*K)."""
    T = np.asarray(T, float)
    return dHm * (1.0 - T / Tm) - dCp * ((Tm - T) + T * np.log(T / Tm))


def denaturation_temperatures(Tm, dHm, dCp, lo=200.0, hi=400.0, n=4001):
    """Both roots of dG(T) = 0: cold and heat denaturation."""
    grid = np.linspace(lo, hi, n)
    dg = gibbs_helmholtz(grid, Tm, dHm, dCp)
    sign_change = np.flatnonzero(np.diff(np.signbit(dg)))
    roots = []
    for i in sign_change:
        a, b = grid[i], grid[i + 1]
        fa = gibbs_helmholtz(a, Tm, dHm, dCp)
        fb = gibbs_helmholtz(b, Tm, dHm, dCp)
        roots.append(float(a - fa * (b - a) / (fb - fa)))
    return sorted(roots)
```

## Stability against function

Stability and activity are frequently in tension. Catalytic residues are often destabilizing: a buried charged pair that performs chemistry pays a desolvation penalty, and flexible loops that permit substrate access cost conformational entropy. Enzymes are therefore not maximally stable, and consensus or ancestral designs that maximize stability often lose activity.

The quantitative relationship is one-sided. Below a stability threshold, function collapses, because the protein does not fold at the operating temperature. Above it, additional stability buys tolerance to further destabilizing mutations — the mechanism by which thermostabilization enables directed evolution, since a stabilized scaffold can absorb activity-enhancing substitutions that would unfold the wild type. The mutational robustness this provides is the practical reason stabilization comes first in most engineering campaigns.

This is also the correct frame for BioEmu's use of MEGAscale data (Ch. 209). Stability measurements supply information about the folded-unfolded free-energy difference that short MD cannot, because MD of a stable domain never unfolds it. Training a conformational generator on stability data is training it on the one macrostate pair the simulation data has nothing to say about.

The measured correlations in that direction are modest and informative. Gibbs reports zero-shot Spearman 0.60 against MGnify stability and 0.83 supervised, and on Megascale's 28,172 substitutions a Spearman of 0.67 with RMSE 0.73 kcal/mol (Ch. 209) — comparable to the dedicated $\Delta\Delta G$ predictors in the table above, from a model built for a different purpose.
