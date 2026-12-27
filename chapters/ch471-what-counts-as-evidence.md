# Chapter 471 - What Counts as Evidence

- [The hierarchy](#the-hierarchy)
- [Prospective versus retrospective](#prospective-versus-retrospective)
- [Effect sizes, not significance](#effect-sizes-not-significance)
- [Wet-lab validation and what it does not settle](#wet-lab-validation-and-what-it-does-not-settle)
- [Publication incentives](#publication-incentives)
- [A claim's checklist](#a-claims-checklist)

Every chapter in this book reports measured claims, and their reliability varies by orders of magnitude. The variation is not random: it tracks a small number of structural properties of how the claim was produced. This chapter states those properties, because the rest of Part LIX is the machinery for checking them.

## The hierarchy

Ordered by what each design can support, weakest first.

**An in-silico metric on a public benchmark.** The weakest, because the benchmark's construction determines the number and the model was selected on it. The specific hazards are documented: on the genomic-language-model benchmarks that have been audited, copies and relatives occur in 8 of 11 DNA and RNA benchmarks published from 2024 to 2026, and train-test overlap or negatives built from positives let a rule or lookup exceed the best published score on 24 of 86 tasks (Ch. 14). The aggregate finding worth carrying is narrower than a blanket dismissal: about two thirds of the improvement reported on GUE and the original Nucleotide Transformer tasks since release does not exceed a no-model leak rule's score, while on Genomic Benchmarks most of that improvement does clear the rule — so the published numbers alone cannot distinguish learned biology from leak exploitation, task by task.

**An in-silico metric with a grouped split and reported baselines.** Substantially stronger. The guide-level grouping and free-baseline requirements of Ch. 423 are what make an off-target figure comparable at all, and the same discipline generalizes.

**Retrospective validation against held-out measurements.** A model predicts data that existed but was not used. Stronger, and vulnerable to the data having been in a pretraining corpus, and to the analyst having seen it.

**Prospective in-silico prediction, then measurement.** Predictions registered before the experiment, then measured. This is the design that distinguishes a model that works from one that fits.

**A wet-lab result with a matched control.** The claim is about biology rather than about a model. The control is what makes it a claim.

**A prospective, pre-registered campaign with a human or random comparator at matched budget.** The strongest design available for a method claim, and the rarest (Ch. 468).

## Prospective versus retrospective

The difference is not about data freshness; it is about the analyst's degrees of freedom. Retrospectively, the choice of metric, split, baseline, subset and model checkpoint is made after seeing the outcomes, and each choice is a place where a null result becomes positive. The number of such choices in a typical biological evaluation is large — which cell lines, which genes, which effect-size threshold, which correlation, pooled or stratified — so the multiplicity is substantial and unreported.

Prospective design removes this by fixing the choices first. Its cost is that it must be planned, and its benefit is the only one that matters: the reported number means what it says.

```python
import hashlib, json
from datetime import datetime, timezone

def preregister(spec: dict, path: str) -> str:
    """Freeze the analysis plan and hash it. The hash is the claim that the
    choices were not made after seeing the outcome, and it costs nothing.

    spec must fix: the hypothesis, the primary endpoint with its exact
    definition, the test, the threshold, the sample size and its power
    calculation, the comparator, the exclusion rules, and the subgroups.
    """
    required = {"hypothesis", "primary_endpoint", "endpoint_definition", "test",
                "success_threshold", "n_planned", "power_calculation", "comparator",
                "exclusion_rules", "prespecified_subgroups", "secondary_endpoints"}
    missing = required - set(spec)
    if missing:
        raise ValueError(f"underspecified preregistration: {sorted(missing)}")
    spec = {**spec, "registered_at": datetime.now(timezone.utc).isoformat()}
    blob = json.dumps(spec, sort_keys=True).encode()
    h = hashlib.sha256(blob).hexdigest()
    with open(path, "wb") as f:
        f.write(blob)
    return h

def check_against_preregistration(spec: dict, reported: dict) -> list[str]:
    """Deviations a reader should be told about."""
    out = []
    if reported["primary_endpoint"] != spec["primary_endpoint"]:
        out.append(f"primary endpoint changed: {spec['primary_endpoint']} "
                   f"-> {reported['primary_endpoint']}")
    if reported["n_analysed"] < spec["n_planned"]:
        out.append(f"n below plan: {reported['n_analysed']} < {spec['n_planned']}")
    extra = set(reported.get("subgroups_reported", [])) - set(spec["prespecified_subgroups"])
    if extra:
        out.append(f"post-hoc subgroups reported: {sorted(extra)}")
    if reported["test"] != spec["test"]:
        out.append(f"test changed: {spec['test']} -> {reported['test']}")
    return out
```

## Effect sizes, not significance

A *p*-value is a statement about a null hypothesis at a sample size; it is not a measure of how much something works. In this field sample sizes are either small — tens of strains, ten validated guides, two macaques — or enormous — hundreds of thousands of library variants — and in neither regime is significance informative. With ten guides nothing is significant; with 500,000 variants everything is.

What to report instead: the effect size with a confidence interval, in the units the decision uses, against the comparator named. "Spearman 0.87 [0.46, 0.99] on ten guides" says what is known; "*p* < 0.05" does not. The bootstrap interval over the *biological* unit — the guide, the animal, the strain, the lipid — is the one that matters, and it is routinely computed over rows instead, which understates it by whatever the within-unit replication is.

```python
import numpy as np

def grouped_bootstrap(values, groups, statistic, n_boot=2000, seed=0):
    """Resample the biological unit, not the row.

    A dataset with 584,949 rows and 10 guides has an effective sample size of
    10 for any per-guide claim; bootstrapping rows gives an interval that is
    too narrow by more than two orders of magnitude.
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in pick])
        draws.append(statistic(values[idx], groups[idx]))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"point": float(statistic(values, groups)),
            "ci95": (float(lo), float(hi)), "n_units": int(len(uniq))}
```

## Wet-lab validation and what it does not settle

A measurement settles a claim about the thing measured, in the system it was measured in. Three gaps recur.

**The validated subset is selected.** A model proposes a thousand designs, five are tested, three work, and "60% hit rate" is reported. The five were chosen by the model's confidence, so the rate applies to the model's top five and not to its output. Reporting the selection rule and testing a random sample alongside the top-ranked is what makes the figure a rate.

**The system is not the system of interest.** A result in HEK293T is not a result in primary cells; in mouse, not in human; *in vitro*, not *in cellulo* (Ch. 422, Ch. 476). Each of these transfers has a measured failure rate in this book and none is assumed.

**The readout is not the endpoint.** Vector genomes in a tissue are not transduction; an indel frequency among sequenced alleles is not an edited cell fraction; enrichment in a pooled screen is not activity. The quantity measured must be named as what it is (Ch. 432).

## Publication incentives

The inflation in this literature has identifiable mechanisms, and naming them is more useful than deploring it.

**Selective reporting of splits and metrics.** With many defensible choices and no preregistration, the reported configuration is the best one found. This is why the leakage audits of Ch. 14 found that a large share of claimed improvement does not clear a no-model rule: not because anyone cheated, but because the pipeline from choice to publication selects for the configuration that looks best.

**Baselines implemented by the method's authors.** A baseline tuned less carefully than the method is not a baseline. The measured consequence appears throughout Track H: trivial baselines beat published models whenever someone implements them carefully (Ch. 439's mean-training-delta at 3.5× GEARS; Ch. 423's alignment counts at ρ 0.96 against a trained oracle's 0.018).

**Benchmark saturation and silent retirement.** A benchmark is used until models saturate it, then abandoned without the field recording what the saturation meant (Ch. 472).

**Negative results are unpublished.** The denominator of every success rate in this field is unknown. A campaign that failed is not in the literature, so the reported distribution of outcomes is the right tail of the actual one.

**Validation performed by the proposing group.** Independent replication is rare and, where it has happened, has repeatedly reduced the reported effect.

## A claim's checklist

Applied to any result in this book, and to any paper a reader evaluates:

1. What exactly was measured, in what units, in what system, at what time?
2. What was held out, and was the split grouped on the biological unit?
3. What baselines were reported, and who implemented them?
4. Was the comparison prospective, and was the plan registered?
5. What is the effect size with an interval over the biological unit?
6. How were the validated items selected from the proposed ones?
7. What is the denominator — how many attempts produced this result?
8. Has anyone independent reproduced it?

Items 3, 6 and 7 are the ones most often absent and most often decisive.
