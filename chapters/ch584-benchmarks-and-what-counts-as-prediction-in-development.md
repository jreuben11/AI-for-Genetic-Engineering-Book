# Chapter 584 - Benchmarks and What Counts as Prediction in Development

- [The evaluation protocol is the result](#the-evaluation-protocol-is-the-result)
- [What a held-out developmental task looks like](#what-a-held-out-developmental-task-looks-like)
- [Retrospective fitting dressed as prediction](#retrospective-fitting-dressed-as-prediction)
- [What the field does not have](#what-the-field-does-not-have)
- [How a developmental claim should be evaluated](#how-a-developmental-claim-should-be-evaluated)

Ch. 471 sets out what makes a claim reliable: prospective beats retrospective, effect sizes beat significance, and publication incentives inflate reported capability. Developmental prediction is a case where those general points have a specific and unusually sharp form, because the field has almost no held-out prediction tasks of the kind that would settle a capability claim, and the evaluation machinery it has borrowed from single-cell perturbation modelling has a documented record of not determining which model is best.

## The evaluation protocol is the result

The clearest available account of how bad this gets comes from perturbation-response prediction, which is the nearest well-studied neighbour. Schäfer and colleagues built a taxonomy decomposing an evaluation into explicit choices — the representation in which predicted and observed responses are compared, the metric, the cross-perturbation strategy, and the score transformation and reporting — and annotated the protocols reported in 312 studies, 2,405 protocol records in all (2026, bioRxiv 10.64898/2026.07.23.740433).

Two numbers describe the state of the field. 80% of protocols appear in only one study, and the most common protocol is used in only 12% of studies. Most pairs of studies share no protocol at all, even among studies addressing the same task on the same dataset. And the consequence is not academic: applying 124 recurring literature protocols to the same model predictions across three prediction tasks, between seven and ten models ranked first per task depending on choices such as gene selection and whether comparison is made at single-cell or pseudobulk resolution. The discordance between new models reporting substantial gains and benchmark studies finding no consistent advantage over baselines — reported by Ahlmann-Eltze, Huber and Anders under the title "Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines" (*Nat. Methods* 2025) and by Wei and colleagues (*Nat. Methods* 2025) among others — is substantially a discordance between protocols.

Several of the design choices are consequential in ways that are easy to miss. Restricting to highly expressed genes reduces sampling noise but excludes lowly expressed regulators such as transcription factors. Highly variable gene selection favours genes altered across many perturbations, such as cell-cycle or shared stress programmes, over perturbation-specific ones. Selecting differentially expressed genes per perturbation evaluates each perturbation in a different feature space, making scores incomparable across perturbations, and restricting to observed DEGs ignores false-positive changes elsewhere unless weights derive from both observed and predicted changes. In genetic screens, the perturbed gene's own expression reflects editing efficacy rather than downstream regulation, and including or excluding it can reverse model rankings, which is why protocols often exclude it.

The paper's criteria for assessing a protocol are worth stating because they transfer directly to the developmental case: benchmark validity, task alignment and interpretability, signal recovery, complementarity, and scalability and estimation error. Under task alignment, the operative point is that even a bounded metric can be uninformative — a near-perfect Pearson correlation on uncentred expression means little when a no-change baseline reaches a similar value — so scores should be normalized against naive baselines or replicate references. Under signal recovery, four surrogate checks substitute for the missing external reference: control separability, testing whether perturbed populations sit farther from controls than control subsamples do from each other; perturbation discriminability, testing whether replicates of the same perturbation resemble each other more than other perturbations' responses; positive-negative reference separation, testing whether a technical duplicate scores better than an uninformative baseline; and sensitivity to graded perturbation strength. The dynamic range fraction measures how much of the score range between an uninformative baseline and an exact match a technical duplicate recovers. Computed across five public screens, unweighted centroid protocols over all genes, direct differential-expression metrics and Sinkhorn Wasserstein-2 often achieved limited dynamic range, while retrieval-based protocols and maximum mean discrepancy or energy distance, especially in 50-dimensional PCA space, separated much more strongly — with the caveat that a protocol can achieve high dynamic range by focusing on a few strongly responding genes while ignoring errors elsewhere, so it is not a sole selection criterion. Under estimation error, empirical Wasserstein distances converge slowly in high dimensions and can give large distances between two samples from the same distribution, which matters when each condition holds few cells over thousands of genes.

```python
# A minimal evaluation harness for a developmental or perturbation prediction:
# the baselines that a model has to beat before its score means anything, and
# the dynamic range fraction that says whether the metric can see the signal.
# Reporting a raw correlation without these is the failure mode this chapter is
# about -- the number is bounded, looks high, and does not distinguish a model
# from returning its own input.
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def copy_source(source):
    """Return the source cells unchanged. In a developmental setting this is the
    baseline that says nothing developed over the interval, and it is the one
    that a model predicting a later stage from an earlier one most often fails
    to beat when the interval is short."""
    return source


def population_mean(train_targets):
    """Predict the mean of the training target populations, ignoring the source
    and the condition entirely. Any model scoring near this has learned the
    marginal, not the transition."""
    return jnp.mean(train_targets, axis=0, keepdims=True)


def nearest_neighbour(source, train_sources, train_targets):
    """Retrieve the training target whose source is most similar. This is the
    baseline that catches a model doing lookup rather than prediction, and it is
    strong whenever the test condition resembles a training condition."""
    d = jnp.sum((source[:, None, :] - train_sources[None, :, :]) ** 2, axis=-1)
    return train_targets[jnp.argmin(d, axis=1)]


def linear_extrapolation(prev, current, steps=1.0):
    """Continue the last observed change linearly. For a monotone programme this
    is hard to beat; the value of a learned model shows up on non-monotonic
    programmes, so a benchmark containing only monotone genes cannot distinguish
    the two."""
    return current + steps * (current - prev)


def delta_correlation(pred, obs, control, genes=None):
    """Pearson correlation between predicted and observed *change* from control,
    optionally restricted to a gene set. Centring on the control is what stops a
    no-change prediction from scoring well, and is the single most important
    representation choice: on uncentred expression the same model can score 0.99
    while predicting nothing."""
    p = jnp.mean(pred, axis=0) - jnp.mean(control, axis=0)
    o = jnp.mean(obs, axis=0) - jnp.mean(control, axis=0)
    if genes is not None:
        p, o = p[genes], o[genes]
    p = p - p.mean()
    o = o - o.mean()
    denom = jnp.sqrt(jnp.sum(p**2) * jnp.sum(o**2))
    return jnp.where(denom > 0, jnp.sum(p * o) / denom, 0.0)


def dynamic_range_fraction(score_fn, observed, duplicate, uninformative):
    """How much of the range between an uninformative baseline and an exact match
    a technical duplicate of the observation recovers.

    A protocol whose duplicate scores barely above the baseline cannot see the
    signal, so a model's score on it is uninterpretable however it compares with
    other models. Near 1 means the protocol has headroom; near 0 means the
    ranking it produces is noise. A high value obtained by keying on a few
    strongly responding genes is not evidence of a good protocol, so this is
    read alongside a per-gene error, not instead of one."""
    s_exact = score_fn(observed, observed)
    s_dup = score_fn(duplicate, observed)
    s_base = score_fn(uninformative, observed)
    span = s_exact - s_base
    return jnp.where(jnp.abs(span) > 1e-12, (s_dup - s_base) / span, jnp.nan)


def evaluate(pred, obs, control, baselines, score_fn):
    """Score a prediction and every baseline under one protocol, and report the
    model's score as a fraction of the gap between the best baseline and a
    perfect prediction. That fraction, not the raw score, is what a reader can
    compare across datasets."""
    s_model = score_fn(pred, obs)
    s_base = {name: score_fn(b, obs) for name, b in baselines.items()}
    best = max(s_base.values())
    s_exact = score_fn(obs, obs)
    span = s_exact - best
    return {
        "model": s_model,
        "baselines": s_base,
        "best_baseline": best,
        "gain_over_best_baseline": jnp.where(
            jnp.abs(span) > 1e-12, (s_model - best) / span, jnp.nan
        ),
    }
```

## What a held-out developmental task looks like

The most thoroughly specified developmental evaluation currently available is the one accompanying Devo, a conditional flow-matching model trained on 1.76 million cells spanning zebrafish, mouse and human embryogenesis, which composes learned single-step transitions into long-horizon trajectories (He, Cui and colleagues, 2026, bioRxiv 10.64898/2026.12.13.773672). Its design is worth reading as a template, because the splits are the part that determines whether a number means anything.

Temporal generalization was tested by withholding six mouse and five zebrafish stages from training; generation of unseen cell types by removing the forebrain/midbrain, hindbrain and first-heart-field lineages from all training data. One-step prediction at held-out stages was scored as the correlation between predicted and observed expression change from the preceding stage, per cell type and at the population level. The comparators include both learned models and, crucially, analytical baselines: linear extrapolation of trajectories, nearest-neighbour retrieval, resampling, population means, and copy-source, which returns the source cells unchanged.

Three findings set the current ceiling, and the negative ones are the informative ones.

Rollout accuracy depends on staying inside the training distribution. Within the embryo atlas, where rollout runs through up to 18 stages, Devo kept its one-step accuracy while a comparator lost about a third of its accuracy and another nearly all. But in organoid studies withheld from training, all three models lost about half their accuracy under rollout, and in the zebrafish atlas, where only one to four steps separate stages, rollout and a single step were equally accurate. The headline rollout result is therefore a statement about the training atlas, not about long-horizon prediction in general.

Generalization to an unseen condition failed. When five gene knockouts were held out at every stage, no model predicted their effects better than the average effect of the training knockouts — and for two of the five, Devo predicted effects opposite in sign to the measured ones. Extending a knockout observed at some stages to the stages where it was not measured worked; predicting a gene never perturbed in training did not. Similarly, in the morphogen screen, predictions were limited to concentrations present in training: when one dose level of a factor was removed from every training cocktail, the model was less accurate than simply copying the response measured at the neighbouring dose.

A naive baseline sometimes wins. When every condition at 48 hours post-fertilization was held out and predicted from the same knockout at 36 hpf, the model exceeded one learned comparator but not a copy of the source cells. Over a short interval in which little changes, returning the input is a strong prediction, and a benchmark that omits that baseline will report a learned model as succeeding at a task it has not been shown to do.

The structure of the knockout evaluation is also worth copying. Most of the change between an early and a late stage is normal development, shared by control and knockout embryos, and part of the remainder is common to many knockouts. The authors therefore scored two quantities separately: the knockout effect relative to stage-matched controls, and each knockout's deviation from the average trajectory of the other knockouts, which is zero for a prediction that reproduces only the shared response. Without the second, a model that has learned nothing but the average perturbation response scores well.

## Retrospective fitting dressed as prediction

The second developmental generator with a published evaluation, BLOOM, illustrates the other half of the problem (Liang and colleagues, 2026, bioRxiv 10.64898/2026.10.26.761895). It ranks first against 22 time-series forecasting baselines for stage-averaged gene and cell correlations across three mouse atlases, with gene correlations of 0.532, 0.634 and 0.488 and cell correlations of 0.427, 0.864 and 0.814, and the highest global $R^2$ at 0.466, 0.762 and 0.673. On measured stages those are checkable numbers.

The capability the framing emphasizes, though, is interpolation between measured stages and rollout before the first and beyond the last observation, and the authors state the position plainly: the interpolated and extrapolated query populations have no independent experimental counterparts in the supplied evaluation, so they were assessed through their relationship to observed reference states, their time-dependent population organization and their expression summaries. That is not a defect of the paper — it is the honest description — but it fixes what such outputs are. A trajectory generated between two measured stages is a model-internal object with no measurement against it, and the checks applied to it are consistency checks, not accuracy measurements. Presented as a virtual embryo it is easy to read as prediction; it is interpolation whose only validation is that it does not contradict the anchors.

The in-silico perturbation results carry the same reading, and the paper gives the disconfirming cases: an edit to *Actc1* decreased *Acta1*, whereas *Actc1*-null newborn hearts showed increased skeletal-actin transcripts, and an edit to *Ldb3* decreased *Myh7*, whereas neonatal mouse hearts lacking long Cypher isoforms showed increased *Myh7* despite decreases in *Acta1* and *Actc1*. The authors name tissue composition, developmental timing, isoform specificity and intervention persistence as possible contributors, and say that paired control and perturbed populations sampled over time would enable direct tests of response direction, magnitude and duration. Reporting a concordant example beside a discordant one is what makes the set of predictions interpretable; reporting only the concordant ones would have left the same model looking validated.

All three of its evaluations are on mouse development, and transfer to human systems is named as requiring sufficiently dense temporal sampling, consistent developmental annotations and appropriate perturbation measurements — none of which currently exists at the needed density for human material, for the reasons Ch. 582 sets out.

## What the field does not have

Putting the two together: there is no benchmark that measures prospective developmental prediction. What exists are held-out splits over existing atlases, which measure whether a model interpolates within a sampled distribution, and the best-documented of those splits shows the capability collapsing at the boundary of the training distribution in every direction tested — unseen perturbations, unseen doses, unseen systems under rollout.

Three absences follow and are worth naming rather than inferring.

There is no equivalent of the Perturbation Evaluation Atlas for developmental prediction, so there is no survey establishing how protocols vary across developmental papers, and the 80% figure quoted above is from perturbation prediction. Whether developmental evaluation is equally fragmented is not measured; the two papers above do not share a protocol, which is suggestive and not evidence.

There is no registered prospective task — a set of developmental outcomes predicted before measurement, with the predictions deposited — of the kind that would separate capability from retrospective fit. The nearest analogue in this book's territory is the community challenge format of Ch. 472, and nothing comparable exists for developmental outcome.

And the outcome variables that matter in practice are mostly not what is scored. The chapters of this track measure morphology, mechanics, timing and lineage composition; the benchmarks score transcriptomic agreement. A model that predicts expression change well may say nothing about whether a structure forms, which is the quantity a design application needs (Ch. 585).

## How a developmental claim should be evaluated

The requirements below follow from the findings above rather than from principle, and each has a specific failure it prevents.

State the split, and state what it holds out. Held-out stages, held-out lineages, held-out perturbations and held-out systems are four different tasks with four different difficulties, and performance on the easiest does not transfer. A paper reporting a single accuracy number without naming which of these it measured has not made a checkable claim.

Include the naive baselines, copy-source among them. A learned model that does not beat returning its input has not been shown to predict anything, and over short intervals that baseline is strong.

Separate the shared response from the specific one. In any setting where most of the observed change is common across conditions — normal development, a shared stress programme — score the deviation from the average response as well as the response itself.

Report what the metric can see. A dynamic range fraction, or at minimum a technical-duplicate score against an uninformative baseline, establishes whether the protocol has headroom. Without it, a ranking of models is not known to be distinguishable from noise.

Say which outputs are unmeasured. Interpolations and extrapolations beyond the measured range are model-internal objects; consistency with anchors is not accuracy, and labelling them differently from held-out predictions is the difference between a defensible paper and an overclaiming one.

Give the disconfirming cases. Where predictions are checked against published experiments, report the ones that disagree alongside the ones that agree, as both papers above do. A list of concordant examples is not evidence about a model's error rate, because the selection procedure is unstated.
