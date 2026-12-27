# Chapter 157 - Classical QSAR and Molecular ML

- [The regression and classification setup](#the-regression-and-classification-setup)
- [Baselines that work](#baselines-that-work)
  - [Random forest](#random-forest)
  - [Gradient-boosted trees](#gradient-boosted-trees)
  - [Support vector regression with a Tanimoto kernel](#support-vector-regression-with-a-tanimoto-kernel)
  - [Multiple linear regression and the historical form](#multiple-linear-regression-and-the-historical-form)
- [Applicability domain](#applicability-domain)
- [Activity cliffs](#activity-cliffs)
- [Why scaffold splits are mandatory](#why-scaffold-splits-are-mandatory)
- [Data curation specifics for bioactivity](#data-curation-specifics-for-bioactivity)
- [Interpretation](#interpretation)
- [When to reach past the baseline](#when-to-reach-past-the-baseline)

Quantitative structure–activity relationship modelling predicts a measured property from a structural representation. The modern form is supervised learning on fingerprints or descriptors (Ch. 155), and its defining empirical fact is that the simple version is hard to beat: a count ECFP4 fingerprint with a gradient-boosted tree or random forest remains the baseline that learned representations are measured against, and frequently fail to beat.

## The regression and classification setup

Targets are almost always log-transformed potencies or rates: pIC₅₀ = $-\log_{10}(\mathrm{IC_{50}}/\mathrm{M})$, pK$_i$, logS, logP, log(CL$_{\text{int}}$). The log transform is not cosmetic. Free energy is logarithmic in the dissociation constant,

$$\Delta G = RT \ln K_d,$$

so a model linear in log-potency is linear in free energy, and additive structural contributions — the implicit assumption behind fingerprint-based QSAR — are additive in the right units. Modelling raw IC₅₀ produces a heteroscedastic target dominated by the weakest compounds and is simply wrong.

Classification arises when the data are qualitative (active/inactive at a screening threshold) or when a continuous measurement is censored. Censoring is pervasive and usually mishandled: a reported ">10 μM" is a left-censored observation, not a measurement of 10 μM, and not a measurement of 100 μM either. Treating censored records as point values biases the model toward the censoring threshold. The defensible options are to discard them, to model them with a censored likelihood (Tobit regression, or a GBDT with a quantile objective on the uncensored subset plus a separate classifier), or to use them only as negatives in a classification formulation.

## Baselines that work

### Random forest

RF on count fingerprints remains a strong default: no feature scaling, no hyperparameter sensitivity worth worrying about beyond tree count and `max_features`, out-of-bag error for free, and a naturally bounded prediction range that prevents the wild extrapolation neural networks produce off-distribution. Its weakness is also its bound: an RF cannot predict outside the convex hull of training targets, so it systematically under-predicts the most potent compounds in a series, which is exactly the regime that matters for lead optimization.

### Gradient-boosted trees

XGBoost and LightGBM on count fingerprints or descriptor vectors generally edge out RF on larger datasets and are the strongest tabular baseline. Critically, they handle the fingerprint's sparsity well — a tree split on a count bin is exactly the "is this substructure present $\ge k$ times" question the representation was built to answer.

```python
import numpy as np
from lightgbm import LGBMRegressor
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator as rfg

gen = rfg.GetMorganGenerator(radius=2, fpSize=2048)

def featurize(smiles_list):
    X = np.zeros((len(smiles_list), 2048), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        for idx, c in gen.GetCountFingerprint(mol).GetNonzeroElements().items():
            X[i, idx] = c
    return X

model = LGBMRegressor(n_estimators=2000, learning_rate=0.02, num_leaves=63,
                      min_child_samples=5, colsample_bytree=0.4,
                      subsample=0.8, subsample_freq=1, verbose=-1)
model.fit(featurize(train_smiles), y_train)
pred = model.predict(featurize(test_smiles))
```

`colsample_bytree` well below 1 matters: with 2048 mostly-zero features, sampling a small column subset per tree is what prevents the model from locking onto a handful of frequent bins.

### Support vector regression with a Tanimoto kernel

The Tanimoto (MinMax) kernel is positive semi-definite on count vectors and is the chemically natural kernel. Gaussian process regression with it gives calibrated uncertainty out of the box (Ch. 163) and is competitive on datasets up to a few thousand compounds, beyond which the $O(n^3)$ cost bites.

```python
import numpy as np

def tanimoto_gram(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """MinMax (generalized Tanimoto) kernel for non-negative count matrices."""
    K = np.empty((A.shape[0], B.shape[0]), dtype=np.float64)
    for i, a in enumerate(A):
        mn = np.minimum(a, B).sum(axis=1)
        mx = np.maximum(a, B).sum(axis=1)
        K[i] = np.where(mx > 0, mn / np.maximum(mx, 1e-12), 0.0)
    return K
```

### Multiple linear regression and the historical form

Classical Hansch analysis fits potency to a handful of physicochemical substituent constants — Hammett $\sigma$ for electronic effects, $\pi$ for hydrophobicity, Taft $E_s$ or molar refractivity for sterics — within one congeneric series:

$$\log(1/C) = a\pi + b\sigma + cE_s + d.$$

Free–Wilson analysis instead fits additive contributions per substituent position. Both are restricted to a single scaffold with varying substituents and both are still used, because within a congeneric series with 20 analogues they are interpretable, defensible to a medicinal chemist, and about as accurate as anything else. They break the moment the series changes scaffold.

## Applicability domain

A QSAR model's prediction is only meaningful for molecules resembling its training set. Quantifying "resembling" is the applicability domain (AD) problem, and it is the difference between a model that is useful and one that is dangerous.

The practical approaches, in order of how well they work:

- **Distance to training set**: mean Tanimoto similarity to the $k$ nearest training molecules. Simple, effective, and the one that correlates best with error in most published comparisons. A threshold around 0.3–0.4 mean similarity to the 5 nearest neighbours is a common cut, but the right threshold is dataset-specific and should be set by looking at the error-vs-similarity curve on a held-out set.
- **Leverage** ($h_i = x_i^\top (X^\top X)^{-1} x_i$, the Williams plot with a $3p/n$ cut): principled for linear models, meaningless for trees and nonlinear models, still widely reported.
- **Ensemble variance**: the spread of predictions across an RF's trees or a deep ensemble. Captures model uncertainty but is poorly calibrated out of the box (Ch. 163).
- **Conformal prediction**: gives a distribution-free coverage guarantee, which is the only AD construct with a theorem attached (Ch. 163).

```python
import numpy as np
from sklearn.neighbors import NearestNeighbors

def ad_similarity(X_train, X_query, k=5):
    """Mean Tanimoto similarity to k nearest training molecules."""
    K = tanimoto_gram(X_query, X_train)
    topk = np.sort(K, axis=1)[:, -k:]
    return topk.mean(axis=1)

# Error stratified by AD: this plot decides the deployment threshold.
sim = ad_similarity(X_train, X_test)
for lo, hi in [(0.0,0.2),(0.2,0.3),(0.3,0.4),(0.4,0.6),(0.6,1.0)]:
    m = (sim >= lo) & (sim < hi)
    if m.sum():
        print(f"sim [{lo},{hi}): n={m.sum():4d} "
              f"MAE={np.abs(pred[m]-y_test[m]).mean():.3f}")
```

## Activity cliffs

An activity cliff is a pair of structurally similar molecules with large potency difference. They falsify the similar-property principle locally, and they are where lead optimization actually happens — a 100-fold gain from a methyl group is a cliff.

Quantified as the structure–activity landscape index for a pair $(i,j)$:

$$\mathrm{SALI}_{ij} = \frac{|y_i - y_j|}{1 - \mathrm{sim}(i,j)}.$$

Cliffs break fingerprint QSAR for a structural reason: if two molecules differ in one fingerprint bit and their potencies differ by two log units, any model that is smooth in fingerprint space must split the difference, so it under-predicts the potent one and over-predicts the weak one. This is not a training-data problem and it is not fixed by more capacity.

The empirical findings that matter:

- Benchmarks built specifically from matched molecular pairs spanning cliffs (MoleculeACE) show that neither descriptor-based models nor graph neural networks predict cliff compounds well, and that on cliff-rich data the learned representations lose their advantage entirely — in the original MoleculeACE evaluation across 30 ChEMBL targets, descriptor-based models with SVM or GBM outperformed graph and sequence deep learning on cliff compounds.
- Overall RMSE on a cliff-rich dataset can look acceptable while every cliff is predicted wrongly, because cliff pairs are a small fraction of the pairs.
- Reporting error separately on cliff and non-cliff subsets is the minimum honest evaluation for a lead-optimization model.

**Matched molecular pair analysis** (MMPA) is the medicinal-chemistry method for the same data. Fragment molecules at single acyclic bonds, index by the invariant part, and collect transformations (R₁ → R₂) with their associated property deltas. The resulting transformation table is directly actionable and transfers across series better than a trained model does for small changes.

```python
from rdkit import Chem
from rdkit.Chem import rdMMPA

def mmp_fragments(smiles: str):
    """Single-cut fragmentations: (core_with_attachment, substituent)."""
    mol = Chem.MolFromSmiles(smiles)
    out = []
    for core, chains in rdMMPA.FragmentMol(mol, maxCuts=1, resultsAsMols=False):
        if core == "":          # single cut returns the pair in `chains`
            parts = chains.split(".")
            if len(parts) == 2:
                out.append(tuple(parts))
    return out
```

## Why scaffold splits are mandatory

A random split of a bioactivity dataset puts analogues of the same chemical series in both train and test. Since analogues share most fingerprint bits and most of their potency, the model is evaluated on interpolation within series — a task it performs well and that nobody needs a model for, because the chemist already made those compounds.

What a model is used for is prediction on a new series. The evaluation must match: split by scaffold (Ch. 156's Bemis–Murcko framework), by cluster at a similarity threshold, or by time.

The size of the inflation is large and reproducible. Across molecular-ML benchmarks the gap between random-split and scaffold-split performance is routinely 0.1–0.3 in AUROC and a factor of 1.5–2 in regression RMSE; the direction is always the same. Worse, the *ranking of methods* changes: a 2026 analysis of machine-learning virtual screening found that the two recurring narratives — deep learning beats simple baselines, and some methods are decisively best — are both artefacts of evaluation design rather than architecture, and reverse under appropriate splits and decision-relevant metrics (arXiv:2612.17675). A reproduction study of the BOOM out-of-distribution benchmark reached a compatible conclusion: simple models are competitive and the evaluation design dominates (arXiv:2612.00543).

Implementation, including the detail most implementations get wrong — deterministic assignment of scaffold groups to folds, largest group first, so that the split is reproducible and the test set is not accidentally all singletons:

```python
from collections import defaultdict
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

def scaffold_split(smiles, frac_train=0.8, frac_valid=0.1, include_chirality=False):
    groups = defaultdict(list)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        core = MurckoScaffold.MurckoScaffoldSmiles(
            mol=mol, includeChirality=include_chirality)
        groups[core].append(i)

    # Deterministic: largest scaffold groups first.
    sets = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
    n = len(smiles)
    n_train, n_valid = int(frac_train * n), int(frac_valid * n)
    train, valid, test = [], [], []
    for g in sets:
        if len(train) + len(g) <= n_train:
            train += g
        elif len(valid) + len(g) <= n_valid:
            valid += g
        else:
            test += g
    return train, valid, test
```

Caveats on scaffold splits themselves: Bemis–Murcko equates ring-system topology, so a benzene and a pyridine core are different scaffolds while two very different decorations of the same core are the same scaffold. Scaffold splitting is therefore neither necessary nor sufficient for a genuine distribution shift. Stronger protocols:

- **Cluster split**: Taylor–Butina clustering at Tanimoto 0.6–0.7, whole clusters to one fold. Closer to the chemistry.
- **Time split**: train on compounds measured before date $T$, test after. The only split that reproduces the actual deployment condition, and the one that correlates best with prospective performance in published retrospective studies. Requires measurement dates, which public datasets often lack and ChEMBL supplies only via document year.
- **Target split** for multi-task data: hold out entire assays.

See Ch. 14 for the general treatment of leakage, and Ch. 162 for what the benchmark suites do and do not implement.

## Data curation specifics for bioactivity

The quality ceiling is set by curation, not by the model.

**Assay heterogeneity.** IC₅₀ depends on substrate concentration relative to $K_m$ (Cheng–Prusoff), on enzyme concentration, on incubation time for slow binders, and on readout. Pooling IC₅₀ values from different papers for the same target introduces a between-assay variance that the model will attribute to structure. Published analyses of ChEMBL find the standard deviation of repeated pIC₅₀ measurements for the same compound–target pair at roughly 0.5–0.7 log units, with a corresponding ceiling on achievable $R^2$: no model can beat the data's own reproducibility. A reported RMSE below ~0.5 log units on heterogeneous public potency data is evidence of leakage, not of accuracy.

**Aggregation.** When the same compound–target pair has several measurements, take the median of log values, and drop pairs whose measurements span more than ~1 log unit rather than averaging through the disagreement.

**Unit and type errors.** ChEMBL mixes IC₅₀, K$_i$, EC₅₀, K$_d$ and % inhibition; mixing them is a category error (K$_i$ and IC₅₀ differ by the Cheng–Prusoff factor). Filter on `standard_type`, `standard_relation = '='`, `standard_units = 'nM'`, and the assay confidence score (≥ 8 for single-protein targets).

```sql
-- ChEMBL: curated single-protein potency for one target, median-aggregated.
SELECT cs.canonical_smiles,
       md.chembl_id,
       -LOG10(AVG(act.standard_value) * 1e-9) AS pchembl
FROM activities act
JOIN assays       a  ON a.assay_id = act.assay_id
JOIN target_dictionary td ON td.tid = a.tid
JOIN molecule_dictionary md ON md.molregno = act.molregno
JOIN compound_structures cs ON cs.molregno = act.molregno
WHERE td.chembl_id = 'CHEMBL203'           -- EGFR
  AND a.confidence_score >= 8
  AND a.assay_type = 'B'                   -- binding
  AND act.standard_type IN ('IC50')
  AND act.standard_relation = '='
  AND act.standard_units = 'nM'
  AND act.standard_value BETWEEN 0.01 AND 1e7
  AND act.data_validity_comment IS NULL
  AND act.potential_duplicate = 0
GROUP BY cs.canonical_smiles, md.chembl_id;
```

ChEMBL's own `pchembl_value` column performs a similar normalization and is the right default unless the aggregation policy matters.

## Interpretation

Fingerprint models admit substructure attribution: for a tree ensemble, SHAP values per bin map back to atom environments via `bitInfo`, giving per-atom contributions. This is genuinely useful for generating medicinal-chemistry hypotheses and genuinely misleading if read as mechanism — the model has learned correlations in a dataset with scaffold-level confounding, so a highlighted substructure often marks a series rather than a pharmacophore.

```python
import shap
expl = shap.TreeExplainer(model)
sv = expl.shap_values(featurize([smi]))[0]          # per-bin attribution

ao = rfg.AdditionalOutput(); ao.AllocateBitInfoMap()
gen.GetFingerprint(Chem.MolFromSmiles(smi), additionalOutput=ao)
atom_attr = defaultdict(float)
for bit, envs in ao.GetBitInfoMap().items():
    for atom_idx, radius in envs:
        atom_attr[atom_idx] += sv[bit] / len(envs)   # split across occurrences
```

Folding collisions corrupt this attribution, so compute attributions on an unfolded sparse fingerprint when interpretation is the point.

## When to reach past the baseline

The conditions under which a learned representation is worth the cost:

- **Multi-task with many correlated endpoints.** Parameter sharing across a 20-assay ADMET panel is where GNNs and chemical LMs earn their keep.
- **Large single-task datasets** ($>10^5$ labelled compounds from one assay — typically internal pharma data, rarely public).
- **Properties determined by geometry** rather than substructure (Ch. 160, Ch. 193).
- **Tasks requiring a differentiable, invertible representation** for generation or latent optimization (Part XX).

Outside those, run the fingerprint baseline first, and require any alternative to beat it on a scaffold or time split with a statistical test over multiple datasets.
