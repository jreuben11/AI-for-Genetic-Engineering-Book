# Chapter 439 - The Benchmarking Reckoning

- [The delta gap](#the-delta-gap)
- [Linear baselines and single-PCA controls](#linear-baselines-and-single-pca-controls)
- [Zero-shot evaluations of foundation models](#zero-shot-evaluations-of-foundation-models)
- [VCBench](#vcbench)
- [Immune-aware and primary-cell generalization](#immune-aware-and-primary-cell-generalization)
- [Systema and evaluation beyond systematic variation](#systema-and-evaluation-beyond-systematic-variation)
- [What reliable means, per prediction](#what-reliable-means-per-prediction)
- [How to evaluate, operationally](#how-to-evaluate-operationally)

Between 2023 and 2026 a sequence of independent evaluations established that single-cell foundation models and deep perturbation-response models do not outperform simple baselines on the tasks they were built for, and that the metrics which had reported otherwise were measuring something else. The results are reproducible, the diagnoses are specific, and several are now addressed by changed objectives. This chapter states what was measured.

## The delta gap

The most quantitatively precise finding concerns the metric. Perturbation-response models are evaluated almost exclusively by the global Pearson correlation between predicted and observed transcriptomes. That correlation is dominated by the thousands of genes a given perturbation does not change, because predicted and observed profiles both closely resemble the control profile.

On the Replogle K562 screen with 509 unseen perturbations over 5,000 genes:

| Quantity | Value |
|---|---|
| GEARS global Pearson | 0.977 |
| GEARS **delta** Pearson (predicted vs. observed *change*) | 0.076 |
| Trivial baseline (predict the mean training delta for every perturbation), delta Pearson | **0.267** |

The trivial baseline is 3.5× better than the model on the quantity of interest, while the model reports a global correlation that reads as solved. The 0.267 for a constant prediction is itself informative: much of what any model captures is the average direction of transcriptional response, which is shared across perturbations and carries no perturbation-specific information.

Two post-hoc corrections — random-walk-with-restart smoothing on a co-expression graph, and k-nearest-neighbour matching — recover part of the gap, and an ablation attributes about 2.8× of the remainder to the geometry of the perturbation representation rather than to decoder capacity. Delta-aligned training (λ = 3.0 on the delta term) raises delta Pearson to 0.179, 2.35× standard GEARS, and surpasses the trivial baseline on direction accuracy (0.680 vs. 0.567) and gene recovery (1.52 vs. 1.19); with kNN matching it reaches 0.217, and an amplitude-calibration variant (η = 0.3) raises gene recovery to 2.16 at delta Pearson 0.218. Crucially, delta-aligned representations transfer zero-shot across cell lines: from Replogle K562 to unseen Norman A549, delta Pearson 0.328 on 741 shared genes, 4.7× a trivial baseline and 2.1× standard GEARS.

So the gap is an artifact of the objective and the metric, it is partially addressable, and after addressing it the absolute numbers remain low. Delta Pearson 0.2 is not a predictive model of perturbation response.

## Linear baselines and single-PCA controls

Independently of the metric question, simple models match or exceed deep ones on these tasks. Linear additive models — a learned per-perturbation shift vector added to a control profile — are competitive across several benchmarks, and a unified linear framework for single-cell perturbation modelling has been shown to cover the task's main variants. The informative detail is where linearity fails: in VCBench's combinatorial genetic setting on Norman2019, linear additive baselines were consistently weaker than more expressive models such as SAMS-VAE on highly-variable-gene metrics, indicating that combinatorial perturbation effects are genuinely non-additive. Linearity is a strong baseline for single perturbations and an inadequate model for combinations, which is the one place deep models have a defensible advantage.

A sharper control is the single-PCA ablation: replace the model's learned representation with the first principal component of the training expression matrix and refit the head. Where this matches the full model, the model's representation is carrying variance structure and nothing more.

```python
import numpy as np
from sklearn.linear_model import Ridge

def linear_additive_baseline(train_delta, train_pert_emb, test_pert_emb, alpha=1.0):
    """Predict the delta as a linear function of the perturbation embedding."""
    m = Ridge(alpha=alpha).fit(train_pert_emb, train_delta)
    return m.predict(test_pert_emb)

def knn_retrieval_baseline(train_delta, train_pert_emb, test_pert_emb, k=5):
    """Predict an unseen perturbation's delta by averaging its nearest measured ones."""
    tr = train_pert_emb / (np.linalg.norm(train_pert_emb, axis=1, keepdims=True) + 1e-9)
    te = test_pert_emb / (np.linalg.norm(test_pert_emb, axis=1, keepdims=True) + 1e-9)
    sim = te @ tr.T
    idx = np.argsort(-sim, axis=1)[:, :k]
    w = np.take_along_axis(sim, idx, axis=1)
    w = np.clip(w, 0, None); w /= (w.sum(axis=1, keepdims=True) + 1e-9)
    return np.einsum("nk,nkg->ng", w, train_delta[idx])

def required_baselines(train_delta, train_emb, test_emb, n_test):
    """The baseline panel a perturbation-prediction result must report."""
    return {
        "mean_training_delta": np.repeat(train_delta.mean(0)[None], n_test, 0),
        "zero": np.zeros((n_test, train_delta.shape[1])),
        "linear_additive": linear_additive_baseline(train_delta, train_emb, test_emb),
        "knn_retrieval": knn_retrieval_baseline(train_delta, train_emb, test_emb),
    }
```

Retrieval deserves emphasis because it has recently been pushed furthest: methods that predict an unseen perturbation's response by retrieving and combining measured responses to related perturbations, with no pretraining at all, report state-of-the-art results across unseen perturbations, cross-context transfer and zero-shot cell lines, for both genetic and chemical perturbations. If retrieval over measured responses beats a pretrained generative model, the pretraining is not supplying transferable mechanism.

## Zero-shot evaluations of foundation models

Several independent evaluations have assessed single-cell foundation models without fine-tuning, using their embeddings as-is for clustering, batch integration and cell-type separation, and have found them at or below simple baselines — highly-variable-gene selection plus PCA, or scVI. A related finding is that the final layer is the wrong place to read: evaluating Geneformer, scBERT, scGPT and scFoundation as frozen feature extractors for molecular prediction shows that useful depth is task-dependent and that intermediate layers often carry more signal than the final one, which is a pretraining-objective misalignment rather than a capacity limit.

## VCBench

Two benchmarks carry this name and they measure different things; both are worth knowing.

**VCBench (Shanghai AI Laboratory, 2026) — in-the-wild perturbation response.** A standardized, modular framework over 11 models (8 deep: scLAMBDA, SAMS-VAE, PRNet, GEARS, BioLORD, CPA, STATE, GenePert; 3 baselines: linear additive, latent additive, decoder-only), 7 scPerturb datasets, and 13 metrics spanning correlation measures, top-50 differentially-expressed-gene precision/recall/overlap, and distribution distances (RMSE, energy distance, Sinkhorn divergence). Three explicit generalization axes: unseen cells, unseen perturbations (single, combinatorial, chemical), and multi-dataset merging. Findings:

- Splits constructed in a foundation-model embedding space, which separate transcriptionally similar cell states, are substantially harder than random splits, and performance falls across nearly all methods. Random splitting overestimates robustness to cell-context shift.
- Performance on combinatorial genetic perturbations correlates inversely with the energy distance between training and test perturbation-embedding sets — generalization degrades predictably with how far the test perturbations sit from the training ones.
- Global Pearson has limited discriminative power and correlates weakly with the other metrics; perturbation-delta correlation and DEG-recovery metrics separate models and are the ones to report.
- On chemical perturbations, models predict the *direction* of change for the top 20 DEGs reasonably but not their magnitude — per-gene Pearson for DEGs falls between −0.1 and 0.1.
- No model wins across scenarios. Linear additive, BioLORD and scLAMBDA are the stable top group for unseen cells; CPA, BioLORD and latent additive lead on unseen chemical perturbations; PRNet is most stable on DEG metrics despite weaker global reconstruction.
- Cross-study dataset merging degrades performance in ways not explained by scale, so dataset identity itself matters.

**VCBench (2026) — multi-dimensional scFM benchmark.** A separate effort evaluating single-cell foundation models across seven capability dimensions, built on the observation that fragmented single-task benchmarks obscure where these models improve on simpler approaches. Read the two as complementary: one asks whether perturbation models generalize, the other what pretrained representations are actually good at.

## Immune-aware and primary-cell generalization

Benchmarks constructed on primary cells rather than immortalized lines, with immune-aware splits, consistently show lower performance than cell-line benchmarks. Locked-evaluation studies of CRISPRi perturbation prediction report that in-distribution success does not survive distribution shift, and that benchmark endpoints can be entangled with design factors such as sampling depth — so an apparent capability is partly a property of the experiment's depth rather than of the biology. Cell-line-to-primary-cell transfer is the shift that matters for every therapeutic application (Ch. 476).

## Systema and evaluation beyond systematic variation

A further class of critique asks whether apparent performance reflects systematic variation that is not the perturbation effect — batch, plate, depth, cell-cycle phase. Systema-style evaluation removes that variation before scoring, and model rankings change. The general principle: a perturbation-prediction benchmark should score the component of variation attributable to the perturbation, with everything else regressed out, and most published benchmarks do not do this.

## What reliable means, per prediction

Aggregate accuracy is the wrong summary when predictions are used to choose experiments. A low-rank decoder bottleneck bounds per-prediction reliability in foundation-model perturbation predictors: when the decoder's effective rank is smaller than the response space's dimensionality, individual predictions cannot be reliable even if aggregate correlation is acceptable. For experiment prioritization the needed quantity is a per-prediction reliability estimate (Ch. 475), and the finding is that current architectures bound it structurally.

A complementary positive result: data quality explains part of the gap. Restricting training and evaluation to perturbations whose measured effects are reliable — sufficient cells, reproducible across replicates — both explains why simple baselines compete and improves model performance. Much of what the benchmarks score is unreliably measured, and most individual perturbations in a genome-wide screen have small effects measured in few cells.

## How to evaluate, operationally

1. Score in delta space; report global correlation only as a diagnostic, never as the headline.
2. Report the four baselines: zero effect, mean training delta, linear additive, kNN retrieval over measured responses.
3. State the generalization axis and split on the biological unit — perturbation, cell line, donor, dataset — not on cells.
4. Report the per-perturbation distribution of the metric, and report performance stratified by effect size, since weak perturbations dominate by count.
5. Report DEG recovery alongside correlation; they rank models differently.
6. Restrict to reliably measured perturbations, and say which filter was applied.
7. For combinations, report whether neither, one, or both single effects were in training.

None of this is onerous, and applying it to a published result usually changes the conclusion.
