# Chapter 436 - The Virtual Cell Programme

- [What a virtual cell would have to predict](#what-a-virtual-cell-would-have-to-predict)
- [The Turing-test framing and the Virtual Cell Challenge](#the-turing-test-framing-and-the-virtual-cell-challenge)
- [The CZI benchmarking-and-evaluation recommendations](#the-czi-benchmarking-and-evaluation-recommendations)
- [What exists and what it would take](#what-exists-and-what-it-would-take)
- [How to read a virtual-cell claim](#how-to-read-a-virtual-cell-claim)

"Virtual cell" names an objective rather than a method: a computational model that predicts how a cell responds to an intervention it has not been shown. The programme matters to genetic engineering because every design decision in Track F and Track G eventually asks what a perturbation will do to a cell, and that question is currently answered by doing the experiment.

## What a virtual cell would have to predict

The priorities-and-opportunities framing set out by the Chan Zuckerberg Initiative and collaborators (Bunne et al., *Cell* 2024) defines the target as a model that takes a cell state and a perturbation and returns the perturbed state, across modalities and scales. Decomposed into predictions, that means at minimum:

1. **Transcriptional response to a genetic perturbation** — knockout, knockdown, or overexpression of one or several genes, in a specified cell type and state.
2. **Response to a chemical perturbation** at a given dose and exposure time.
3. **Response in a cell type not in the training data.**
4. **Response to a perturbation not in the training data**, including combinations whose single-agent effects are known.
5. **Non-transcriptional consequences** — proteome, morphology, viability, differentiation state.
6. **Dynamics**, not just endpoints.

Items 1 and 2 within the training distribution are approached by current models. Items 3 and 4 are the generalization claims that benchmarks test and that current models largely fail (Ch. 439). Items 5 and 6 are barely attempted at the predictive level, because the data to train them are thin relative to transcriptomics.

The engineering use cases require 3 and 4, not 1 and 2. A design loop that needs the model to predict perturbations it has measured has no use for the model.

## The Turing-test framing and the Virtual Cell Challenge

The Virtual Cell Challenge poses the problem as an explicit prediction competition: given training data from a Perturb-seq-style screen, predict the single-cell transcriptional response to held-out perturbations in a held-out cell context, scored against measured data. The framing as a Turing test is useful because it forces the operational question — can the model's output be distinguished from a real measurement — rather than accepting a correlation.

Two design choices in the Challenge are worth noting because they encode lessons the benchmarking literature arrived at independently. The held-out set is defined by perturbation and context, not by random cell sampling, so a model cannot succeed by memorizing cell-state structure. And scoring is multi-metric, including differential-expression recovery, rather than a single global correlation — the metric choice that Ch. 439 shows is decisive.

## The CZI benchmarking-and-evaluation recommendations

The accompanying recommendations on benchmarking virtual cell models converge on a short list that reads as a direct response to the field's measured failures:

- **Define the generalization axis explicitly.** Unseen perturbation, unseen cell context, unseen dataset, and unseen modality are different problems with different difficulty; a benchmark that mixes them reports an average over incommensurable tasks.
- **Include trivial baselines.** The mean training response, a linear additive model, and nearest-neighbour retrieval must be reported alongside any learned model.
- **Score in the space of the effect, not the state.** Correlation between predicted and observed expression profiles is dominated by the unperturbed baseline; the quantity of interest is the difference.
- **Report per-perturbation distributions, not aggregates.** A mean metric over hundreds of perturbations hides that a model is accurate on strong perturbations and useless on weak ones, and most perturbations are weak.
- **Standardize preprocessing.** Normalization, highly-variable-gene selection, and the gene universe materially change rankings, so comparisons across papers with different pipelines are not comparisons.

```python
import numpy as np

def delta_space(pred: np.ndarray, obs: np.ndarray, ctrl: np.ndarray):
    """Evaluate in effect space rather than state space.

    pred, obs: (n_perturbations, n_genes) pseudobulk profiles
    ctrl:      (n_genes,) control profile for the same context
    Global correlation on raw profiles is dominated by `ctrl`; the delta is
    the quantity a design loop consumes.
    """
    dp, do = pred - ctrl, obs - ctrl
    global_r = np.corrcoef(pred.ravel(), obs.ravel())[0, 1]
    delta_r = np.corrcoef(dp.ravel(), do.ravel())[0, 1]
    per_pert = np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(dp, do)])
    direction = float(np.mean(np.sign(dp) == np.sign(do)))
    return {"global_r": float(global_r), "delta_r": float(delta_r),
            "per_perturbation_delta_r": per_pert, "direction_accuracy": direction}

def trivial_baselines(train_delta: np.ndarray, n_test: int):
    """The two baselines every virtual-cell result must report."""
    mean_delta = train_delta.mean(axis=0)
    return {"mean_training_delta": np.repeat(mean_delta[None], n_test, axis=0),
            "zero_effect": np.zeros((n_test, train_delta.shape[1]))}
```

## What exists and what it would take

The components of a virtual cell that are built: representation learning over single-cell transcriptomes at scale (Ch. 437); supervised and generative models of perturbation response within a context (Ch. 438); gene regulatory network inference (Ch. 441); and mechanistic kinetic and constraint-based models of metabolism and signalling (Track E), which are predictive where they are parameterized and are parameterized for few systems.

The components that are not built: a model that composes these across scales; a representation of cell state that is causal rather than correlational (Ch. 478); and a training signal for dynamics, which requires time-resolved perturbation data at a scale nobody has collected.

The honest assessment of the gap is quantitative. On the Replogle K562 screen with 509 unseen perturbations, GEARS achieves a global Pearson correlation of 0.977 between predicted and observed transcriptomes — a figure that reads as a solved problem — while its delta Pearson, the correlation of predicted with observed *changes*, is 0.076, and a trivial baseline that predicts the mean training delta for every perturbation achieves 0.267, 3.5× better (Ch. 439). The programme's gap is not that models are somewhat short of the target; it is that the field's standard metric was measuring the wrong quantity, and the corrected quantity is near zero for the method that defined the task.

That is a tractable situation rather than a hopeless one, because it is diagnostic. The same analysis shows that delta-aligned training raises delta Pearson to 0.179 and that the resulting representations transfer zero-shot across cell lines better than the originals do, which locates the problem in the training objective and the perturbation representation rather than in the data or in model capacity. The virtual cell programme's immediate work is not scale; it is an objective that optimizes the quantity the application needs.

## How to read a virtual-cell claim

Four questions determine whether a reported result bears on the programme's objective.

1. **What was held out?** Random cells, or unseen perturbations, or an unseen cell context, or an unseen dataset. Random cell holdouts measure reconstruction, not generalization, and splits built to separate transcriptionally similar cells are substantially harder than random ones.
2. **Was the metric computed in delta space?** If the headline number is a correlation between predicted and observed expression profiles, it is dominated by the baseline.
3. **What baselines were reported?** Mean training delta, linear additive, and nearest-neighbour retrieval. A model that does not beat all three on the held-out axis has not demonstrated anything.
4. **Is the per-perturbation distribution shown?** Aggregate performance driven by a minority of high-effect perturbations is a different capability from uniform accuracy, and only the second supports a design loop.
