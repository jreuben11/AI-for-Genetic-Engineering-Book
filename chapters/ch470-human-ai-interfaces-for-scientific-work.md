# Chapter 470 - Human-AI Interfaces for Scientific Work

- [What has to be shown](#what-has-to-be-shown)
- [Visual analytics over model output](#visual-analytics-over-model-output)
- [Trust calibration and automation bias](#trust-calibration-and-automation-bias)
- [Interactive constraint specification](#interactive-constraint-specification)
- [Design patterns for research settings](#design-patterns-for-research-settings)
- [What this Part amounts to](#what-this-part-amounts-to)

Every result in Part LVIII reaches a scientist through an interface, and the interface determines whether its limitations are visible. A system whose measured accuracy is 0.5 on long-horizon analysis (Ch. 467) is useful to someone who can see which half is wrong and harmful to someone who cannot. Interface design is therefore not presentation; it is the mechanism by which a fallible system becomes usable.

## What has to be shown

Four classes of information, each addressing a specific failure mode from earlier chapters.

**The decisions, not the output.** The analysis contract of Ch. 466 — design formula, filters, exclusions, test, thresholds — is the artefact a scientist can check in a minute, and the substituted-filter failure mode is only visible there. An interface that shows results and hides decisions makes the field's most common silent error invisible by construction.

**Provenance per claim.** Every number traceable to the artefact that produced it (Ch. 464). An interface that lets a reader click a figure and see the code, the input file hash and the tool version converts an unverifiable report into a checkable one.

**Uncertainty, in the form the decision needs.** Not a confidence score; the quantity that changes the action. For a ranked candidate list, the probability that the top candidate outranks the fifth. For a predicted titer, the interval against the assay's own replicate variance (Ch. 475).

**Disagreement and alternatives.** Where the system chose among defensible options — a normalization, a clustering resolution, a cell-type label — showing the alternative and its effect on the conclusion is what distinguishes a robust result from one that depends on a coin flip.

```python
def sensitivity_panel(analysis_fn, data, choices: dict, conclusion_fn):
    """Re-run the analysis across defensible alternative choices.

    choices: {'normalisation': ['CPM','TMM','DESeq'], 'min_count': [5,10,20], ...}
    Reports whether the conclusion survives. This is cheap to compute, decisive
    for trust, and almost never shown.
    """
    import itertools
    keys = list(choices)
    rows = []
    for combo in itertools.product(*(choices[k] for k in keys)):
        cfg = dict(zip(keys, combo))
        res = analysis_fn(data, **cfg)
        rows.append({**cfg, "conclusion": conclusion_fn(res)})
    agree = sum(r["conclusion"] == rows[0]["conclusion"] for r in rows) / len(rows)
    return {"runs": rows, "conclusion_stability": agree,
            "robust": agree >= 0.9}
```

## Visual analytics over model output

The design patterns that work in this domain are the ones that preserve the scientist's ability to move between the aggregate and the instance.

**Aggregate with drill-down.** A volcano plot, a UMAP, a ranked list — each point linked to the underlying data for that entity. A scientist's expertise is applied at the instance level ("that gene should not be there"), and an interface that only shows aggregates cannot receive it.

**Attribution overlaid on the native representation.** For sequence models, per-base attribution aligned to the sequence and to annotation tracks, so a learned motif can be compared against a known one (Ch. 477). For structure models, per-residue confidence on the structure. The alignment to the domain's own coordinate system is what makes attribution interpretable.

**Comparison as the default view.** Prediction against measurement, this run against the previous run, model against baseline. A single number with no comparator cannot be judged.

**Explicit absence.** What the model was not shown, what the assay could not detect, which wells failed. The Ch. 469 distinction between *missing* and *measured zero* must survive into the display, or it is lost.

## Trust calibration and automation bias

The literature on human-automation interaction, which predates this field by decades, establishes two failure modes that are now appearing in computational biology.

**Automation bias** is the tendency to accept an automated recommendation without the scrutiny applied to a human's. It is strongest when the system is usually right, when the user is under time pressure, and when verification is effortful — which describes a bioinformatics agent exactly. Its specific form here is accepting a generated analysis whose decisions nobody checked because the output looked professional.

**Disuse** is the mirror: after a visible failure, users abandon a system that remains useful. It follows from miscalibrated initial trust, so overselling a system's capability produces both failures in sequence.

The design responses that have evidence behind them:

**Make verification cheaper than acceptance.** If checking the contract takes a minute and reading the code takes an hour, scientists will check the contract. The interface's job is to make the cheap check the sufficient one.

**Show reliability per case, not per system.** "This model is 85% accurate" invites uniform trust. Per-prediction uncertainty, and an explicit flag when a query is outside the training distribution, direct scrutiny where it is needed.

**Surface the known failure modes.** A system whose failure modes have been characterized (Ch. 467) should check for them and say so: "the specified filter was applied as stated", "every reported number traces to an artefact", "sample accounting balances". A green check on a mechanical audit is worth more than a confidence score.

**Preserve the human's veto with a low cost.** Rejecting or editing a recommendation should be one action and should feed back into the record, so the disagreement is data (Ch. 459's preference elicitation).

```python
def prediction_card(pred, uncertainty, training_distance, baseline_pred,
                    assay_cv, ood_threshold=0.9):
    """The per-prediction summary an interface should carry.

    'Within training distribution' and 'exceeds assay noise' are the two facts
    that determine whether a prediction should be acted on, and both are
    computable. A bare point estimate carries neither.
    """
    interval = 1.96 * uncertainty
    return {
        "prediction": float(pred),
        "interval_95": (float(pred - interval), float(pred + interval)),
        "exceeds_assay_noise": bool(interval < assay_cv * abs(pred)),
        "out_of_distribution": bool(training_distance > ood_threshold),
        "vs_baseline": float(pred - baseline_pred),
        "action": ("act" if interval < assay_cv * abs(pred)
                   and training_distance <= ood_threshold
                   else "measure before acting"),
    }
```

## Interactive constraint specification

A design campaign's constraints come from the experimentalist, and eliciting them is an interface problem (Ch. 459). What works:

**Thresholds, not weights.** Scientists answer "below what value is this useless to me" readily and "how much activity is one unit of stability worth" not at all.

**Constraints by example.** "Not like this one" is easier than a specification, and it is a preference comparison the system can learn from.

**Visible feasibility.** When a constraint set empties the candidate space, saying so immediately — with which constraint binds — is more useful than returning nothing. The staged-filter funnel of Ch. 459 is this, surfaced.

**Editable, not re-specified.** Constraints change as a campaign proceeds; the interface should let a scientist adjust one and see the effect on the candidate set, rather than restart.

## Design patterns for research settings

Research use differs from production use in ways that change the interface.

**The user is the domain expert and the system is not.** The interface should be built to receive correction rather than to explain itself. A scientist who knows that a gene is a known artefact of the protocol needs a way to exclude it that persists, not an explanation of why the model ranked it.

**The output is an argument, not an answer.** Scientific work is judged by whether the evidence supports the claim, so an interface should render the chain — claim, analysis, data, method — rather than the conclusion. Evidence-grounded scoring (Ch. 467) is this principle applied to evaluation.

**Reproducibility is a user-facing feature.** An export that reproduces the analysis — container, lockfile, code, inputs by hash — is what makes a result usable in a paper, and generating it is cheap for the system and expensive for the scientist.

**Failure must be legible.** A system that cannot do something should say which part and why, in the domain's terms. "The design formula requires a replicate structure this dataset does not have" is actionable; an error trace is not.

## What this Part amounts to

Automation has moved the bottleneck. Building and measuring are faster and cheaper than they were, the integration cost of adding an instrument has fallen, and the bookkeeping that corrupted manual campaigns can be made reliable. The cycle time is still biological, the planning methods are still Part LVII's, and the scientific judgements — what to measure, whether the assay is reporting what it should, whether a result means what it appears to — are still the scientist's, measurably so.

The interfaces that make these systems productive are the ones built on that division: machines do the mechanical work and the bookkeeping, surface their decisions for checking, and leave the judgements where the measured evidence says they belong.
