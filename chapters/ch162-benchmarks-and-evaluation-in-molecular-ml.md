# Chapter 162 - Benchmarks and Evaluation in Molecular ML

- [The suites](#the-suites)
  - [MoleculeNet](#moleculenet)
  - [Therapeutics Data Commons](#therapeutics-data-commons)
  - [Polaris](#polaris)
  - [Task-specific suites](#task-specific-suites)
- [Splits](#splits)
- [Metrics](#metrics)
  - [Regression](#regression)
  - [Classification](#classification)
  - [Statistical comparison](#statistical-comparison)
- [The reproducibility findings](#the-reproducibility-findings)
- [The protocol](#the-protocol)

Molecular machine learning has a measurement problem. Reported progress on public benchmarks has substantially outrun prospective performance, and several 2026 re-analyses conclude that the field's conclusions about architecture are artefacts of evaluation design. This chapter covers the benchmark suites, their defects, and the evaluation protocol that survives scrutiny.

## The suites

### MoleculeNet

MoleculeNet (2018) assembled 17 datasets spanning quantum mechanics (QM7/8/9), physical chemistry (ESOL, FreeSolv, Lipophilicity), biophysics (PCBA, MUV, HIV, BACE) and physiology (BBBP, Tox21, ToxCast, SIDER, ClinTox) with prescribed splits and a DeepChem implementation. It made molecular ML comparable and is the most cited benchmark in the field.

Its defects are catalogued and uncorrected:

- **Label quality.** BBBP labels were extracted from heterogeneous literature statements and are noisy; ClinTox's "approved" and "toxic" labels conflate distinct regulatory outcomes; SIDER's side-effect labels are MedDRA terms from package inserts, not assay measurements. Reported AUROC ceilings on these sets measure agreement with the labelling process.
- **Duplicates and invalid structures.** Several datasets contain duplicate compounds with conflicting labels and SMILES that fail sanitization; the DeepChem loader silently drops some.
- **Split semantics.** The prescribed "scaffold" split is a deterministic Bemis–Murcko split, not cross-validated, so single-split comparisons have variance that exceeds the differences being reported.
- **Metric choice.** AUROC over the whole set on severely imbalanced sets (MUV has ~0.2% actives) is nearly uninformative about the top-$k$ behaviour that matters.
- **Size.** Many sets are in the hundreds of compounds, so the test split is $10^2$ molecules and the confidence interval on any metric is wide.

MoleculeNet remains useful as a smoke test and as a point of comparison with published numbers. It is not a basis for claiming a method is better.

### Therapeutics Data Commons

TDC organizes ~66 datasets into problem groups — single-instance prediction (ADMET, HTS), multi-instance (DTI, DDI), and generation — with a Python API, prescribed splits (scaffold, random, cold-start, temporal where available), and leaderboards. The ADMET group (22 datasets) is the de facto standard for ADMET claims.

TDC is a real improvement: more data, cleaner provenance, split functions as code rather than prose, and support for cold-start and temporal splits. The audits in Ch. 161 nonetheless found reproducibility problems and leakage sensitivity in the ADMET leaderboard procedures, and the leaderboard's five-seed protocol does not separate tuning from architecture.

```python
from tdc.benchmark_group import admet_group
import numpy as np

group = admet_group(path="data/")
preds_all = []
for seed in [1, 2, 3, 4, 5]:
    predictions = {}
    for name in group.dataset_names:
        bench = group.get(name)
        train_val, test = bench["train_val"], bench["test"]
        train, valid = group.get_train_valid_split(
            benchmark=name, split_type="default", seed=seed)
        model = fit(train, valid)                       # your pipeline
        predictions[name] = model.predict(test["Drug"])
    preds_all.append(predictions)
print(group.evaluate_many(preds_all))   # mean and std over seeds, per dataset
```

Note what this protocol does and does not control: the seed varies the train/valid split, so the reported standard deviation reflects validation-split variance, not test-set variance, and the test set is fixed across seeds. Repeated submission against a fixed test set is the classic overfitting-by-leaderboard mechanism.

### Polaris

Polaris was built in response to exactly these problems, by a consortium including pharma and academic groups. Its design commitments: curated datasets with documented provenance and error estimates, splits chosen by domain experts for the question at hand rather than by a generic rule, held-out test labels so the test set cannot be fitted, and benchmark specifications that are versioned artefacts rather than file dumps. It also hosts prospective challenges — in particular an antiviral series where predictions were submitted before the measurements existed, which is the only evaluation design that cannot be gamed.

Polaris is the right default for a new benchmark claim in 2026. Its limitation is coverage: fewer datasets than TDC, and the strict protocols mean fewer published comparisons exist to cite against.

### Task-specific suites

- **MoleculeACE**: 30 ChEMBL targets structured around activity cliffs, with cliff and non-cliff subsets reported separately. The benchmark that exposed deep learning's weakness on cliffs (Ch. 157).
- **TDC-DTI / Davis / KIBA / BindingDB**: drug–target affinity. Beware the warm-start default: evaluating on held-out interactions where both drug and target appeared in training establishes interpolation only. Stress tests of relational generalization under cold-drug, cold-target and cold-both splits show large degradation (arXiv:2612.28193).
- **BOOM**: out-of-distribution molecular property prediction. A 2026 reproduction found the headline conclusions sensitive to evaluation design and simple models competitive (arXiv:2612.00543).
- **MARCEL**: conformer-ensemble property prediction, used for the 3D-complementarity analysis in Ch. 160.
- **GuacaMol** and **MOSES**: generative chemistry (Ch. 173), with their own distinct and more severe metric problems.
- **PoseBusters** and **Runs N' Poses**: structure prediction and docking validity (Ch. 165, Ch. 166).
- **OpenADMET / Chem World**: newer consolidations aiming at physics-aware and large-scale protocols.

## Splits

The split is the experiment. Ch. 14 covers leakage in general and Ch. 157 argues the scaffold-split case; what follows is the molecular-ML specific hierarchy, weakest first.

**Random.** Analogues span train and test. Measures interpolation within series. Inflates every metric and reverses method rankings. Appropriate only when the deployment condition genuinely is interpolation within a known series — rare, and never for a method claim.

**Scaffold (Bemis–Murcko).** Groups by ring-system framework. Better, and still weak: the framework equates topologically identical cores with different heteroatoms and separates decorations of the same core. Two variants — including or excluding chirality, and plain versus generic framework — give materially different splits, so state which.

**Cluster.** Taylor–Butina or hierarchical clustering at Tanimoto 0.6–0.7, whole clusters assigned to folds. Closer to the chemistry than scaffold, and the fairest generic choice. Sensitive to the fingerprint and threshold.

**Temporal.** Train on everything measured before date $T$. Reproduces deployment exactly, captures both chemical and assay drift, and correlates best with prospective performance in retrospective pharma studies. Needs dates; ChEMBL supplies only publication year, which is a coarse proxy and leaks when a paper reports a series measured over years.

**Cold-start** (for multi-instance tasks): hold out entire drugs, entire targets, or both. Cold-both is the hardest and the one that matches "new chemotype against new target".

**Prospective.** Predict, then measure. The only design with no leakage channel. Expensive, and therefore rare — which is why the handful of prospective generative-chemistry campaigns (Ch. 181) carry disproportionate evidential weight.

```python
import numpy as np
from rdkit import DataStructs
from rdkit.ML.Cluster import Butina
from rdkit.Chem import rdFingerprintGenerator as rfg

def butina_cluster_split(mols, cutoff=0.35, frac_train=0.8, seed=0):
    """cutoff is a DISTANCE: 0.35 -> Tanimoto similarity 0.65."""
    gen = rfg.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(m) for m in mols]
    n = len(fps)
    dists = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend(1.0 - s for s in sims)
    clusters = Butina.ClusterData(dists, n, cutoff, isDistData=True)

    rng = np.random.default_rng(seed)
    clusters = sorted(clusters, key=len, reverse=True)
    train, test = [], []
    for c in clusters:                      # alternate to balance, deterministic
        (train if len(train) / max(len(train) + len(test), 1) < frac_train
         else test).extend(c)
    return train, test
```

A further leakage channel specific to this field, and routinely missed: **the same compound under a different SMILES, salt form, tautomer or stereo-specification appears on both sides of the split.** Deduplicate by InChIKey skeleton block (Ch. 155) *before* splitting, not after.

## Metrics

### Regression

RMSE and MAE in log units, plus Pearson $r$ and Spearman $\rho$. Report all four: $R^2$ alone is sensitive to the test set's target variance, so a model looks better on a test set spanning 6 log units than on one spanning 2, with identical errors. For comparing across datasets, RMSE normalized by the target standard deviation, or RMSE relative to the assay's reproducibility, is the honest quantity.

### Classification

AUROC is the default and is the wrong default on imbalanced data. For a set with 0.2% actives, AUROC is dominated by the ranking of inactives against each other. Use:

- **AUPRC** (average precision), which is sensitive to the positive class.
- **Enrichment factor** at the screening fraction you will actually test:
  $$\mathrm{EF}_{\chi} = \frac{\text{actives in top } \chi N}{\chi \cdot \text{total actives}}.$$
  EF$_{1\%}$ and EF$_{0.1\%}$ are the virtual-screening standards.
- **BEDROC**, an exponentially weighted early-recognition metric with parameter $\alpha$ (conventionally 20, giving ~80% of the weight to the top 8%). Bounded and less sensitive to actives count than EF, at the cost of an arbitrary $\alpha$.
- **Hit rate in the top $k$**, where $k$ is the synthesis budget. This is the quantity the project cares about and should always be reported.

```python
import numpy as np

def enrichment_factor(y_true, y_score, chi=0.01):
    n = len(y_true); n_top = max(int(round(chi * n)), 1)
    order = np.argsort(-np.asarray(y_score))
    n_act_top = np.asarray(y_true)[order[:n_top]].sum()
    n_act = np.asarray(y_true).sum()
    return (n_act_top / n_top) / (n_act / n) if n_act else float("nan")

def bedroc(y_true, y_score, alpha=20.0):
    y_true = np.asarray(y_true, dtype=int)
    n, na = len(y_true), int(y_true.sum())
    if na == 0 or na == n:
        return float("nan")
    ra = na / n
    order = np.argsort(-np.asarray(y_score))
    ranks = np.flatnonzero(y_true[order]) + 1               # 1-based ranks of actives

    # Robust initial enhancement: observed sum over its random-ranking expectation.
    s_obs = np.exp(-alpha * ranks / n).sum()
    s_rand = na * (1 - np.exp(-alpha)) / (n * (np.exp(alpha / n) - 1))
    rie = s_obs / s_rand

    # Map RIE onto [0, 1].
    scale = ra * np.sinh(alpha / 2) / (np.cosh(alpha / 2) - np.cosh(alpha / 2 - alpha * ra))
    offset = 1.0 / (1.0 - np.exp(alpha * (1 - ra)))
    return float(rie * scale + offset)
```

`rdkit.ML.Scoring.Scoring.CalcBEDROC` is the production implementation. The normalization above depends on the actives fraction $r_a$, which is why BEDROC values are not comparable across datasets with different actives fractions — a point frequently ignored when BEDROC is averaged across a benchmark suite.

### Statistical comparison

Single-dataset comparisons do not support method claims. The protocol that does:

1. Evaluate on $\ge 10$ datasets with cross-validated splits.
2. Compare by a test that accounts for multiple datasets and multiple models — the Bayesian Bradley–Terry model with a region of practical equivalence used in the 25-model embedding benchmark (Ch. 155), or the Friedman test with post-hoc Nemenyi, or paired bootstrap per dataset with Holm correction.
3. Declare practical equivalence explicitly. A 0.3% AUROC difference is not a result, and reporting it as one is the field's most common error.

## The reproducibility findings

Three 2026 results, taken together, define the current state of evaluation:

**Evaluation, not architecture, drives conclusions.** An analysis of machine-learning virtual screening (arXiv:2612.17675) showed that the two standard narratives — deep learning outperforms simple baselines, and some methods are decisively superior — both arise from judging models by accuracy and ROC-AUC on randomly split data, and do not survive decision-relevant metrics on appropriate splits.

**Representation contributes as much as model.** Controlled comparisons on small molecular benchmarks with external evaluation found that improvements usually attributed to the model are partly attributable to the representation, because new models are benchmarked against baselines using a different (weaker) representation (arXiv:2611.32568).

**OOD benchmarks are sensitive to their own design.** The BOOM reproduction (arXiv:2612.00543) began as a replication and became an investigation of how evaluation design determines the conclusion, with simple models competitive throughout.

None of these say deep learning does not work. They say the published evidence does not establish by how much, and that a method claim requires a specific experimental design to be meaningful.

## The protocol

For a new method claim in molecular property prediction:

1. **Baseline**: count ECFP4 (and atom pair) with a tuned LightGBM/XGBoost and a tuned random forest, with the same hyperparameter budget as the proposed method.
2. **Datasets**: at least 10, spanning endpoint types and sizes, from TDC or Polaris, with provenance recorded.
3. **Deduplication**: by InChIKey skeleton block, before splitting.
4. **Splits**: scaffold *and* cluster, cross-validated with $\ge 5$ folds; temporal where dates exist; cold-start for multi-instance tasks.
5. **Metrics**: decision-relevant (EF at the realistic $\chi$, hit rate in top $k$) plus the conventional ones; for regression, RMSE relative to assay reproducibility.
6. **Statistics**: a multi-dataset test with an explicit practical-equivalence threshold.
7. **Stratification**: error by applicability domain, and separately on activity cliffs where the dataset supports it.
8. **Ablation**: the proposed component removed, at matched budget; and the representation held fixed while the model varies, and vice versa.
9. **Artefacts**: pinned environment, split indices committed, predictions released. A benchmark result whose split indices are not published is not checkable.

For a prospective claim, which is the only kind that settles anything: register the predictions before the measurements, report the full predicted set rather than the successful subset, and state the hit rate of the comparison arm (random selection from the same library, or the project's historical rate). Without a comparison arm, "we made 20 compounds and 4 were active" is a number with no denominator.
