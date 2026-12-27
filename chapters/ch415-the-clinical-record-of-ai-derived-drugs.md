# Chapter 415 - The Clinical Record of AI-Derived Drugs

- [The three cohorts](#the-three-cohorts)
- [How much the Phase I number depends on bookkeeping](#how-much-the-phase-i-number-depends-on-bookkeeping)
- [Where the Phase I advantage comes from](#where-the-phase-i-advantage-comes-from)
- [Phase II and beyond](#phase-ii-and-beyond)
- [What "AI-discovered" denotes](#what-ai-discovered-denotes)
- [Reading any new figure in this literature](#reading-any-new-figure-in-this-literature)

Three cohort analyses published between 2024 and 2026 attempt the same measurement: of the molecules a company has described as discovered or designed with AI, how many have cleared each clinical phase, and how does that compare with the industry base rate. They reach broadly compatible numbers and diverge on what the numbers mean. Their figures are given here as each study reports them, with its cohort definition and cutoff, because the figures are quoted loosely elsewhere and the cohort definitions are not interchangeable.

## The three cohorts

| | Jayatunga et al. 2024 | Haque et al. 2026 | Tancev 2026 |
|---|---|---|---|
| Molecules | 75, entering trials since 2015 | 129 assets, 69 companies | 107 |
| Data cutoff | 2023 | 1 Mar 2026 | 6 Nov 2026 |
| Scope | AI-discovered, any indication | Any indication; oncology 74 (57.3%) | AI-derived, any indication |
| Funding | Boston Consulting Group | — | — |
| Phase I success | 80–90% | 77.8% observed | 69–90%, depending on how failures are counted |
| Phase II success | ~40% (n = 10) | 19.5% observed | 48–67% positive |
| Later phases | Not assessable | 5 entered or completed Phase 3 | Phase II → Phase III or approval 28% (7/25) |

Jayatunga, Ayers, Bruens, Jayanth and Meier reported the first of these, as "How successful are AI-discovered drugs in clinical trials? A first analysis and emerging lessons" (*Drug Discovery Today*, 2024). Of 75 molecules from AI-native companies that had entered the clinic since 2015, Phase I success ran at 80–90% against a historic 40–65%, and Phase II at around 40% from a sample of 10 against a historic 30–40%. Carried through, they projected end-to-end probability of success rising from the industry's 5–10% to 9–18%. The authors state the sample is small, that Phase II rests on ten molecules, and that the cohort is self-selected. The analysis was conducted at Boston Consulting Group, which advises the sector.

Haque, Sai-Palm, Rana, Esposito, Verlingue, Garassino and Veronesi (*Cancer Treatment Reviews* 2026;151:103223, doi:10.1016/j.ctrv.2026.103223) assembled 129 assets from 69 companies with a cutoff of 1 March 2026. Small molecules dominated at 103 (79.8%) and oncology at 74 (57.3%). Seventy-two assets (55.8%) had completed Phase 1 and 24 (18.9%) Phase 2, with five entering or completing Phase 3. Observed probability of success was 77.8% at Phase 1 and 19.5% at Phase 2. Forty-eight assets (37.2%) addressed a novel target. The operational figures are the ones with no counterpart elsewhere: median time from company founding to first Phase 1 of 6.5 years (IQR 4.0–9.2), median funding raised of $186.7M (IQR $48.1–595.0M), median headcount of 73 (IQR 32–129), and $2.72M raised per employee.

Tancev ("What 'AI-Discovered' Means in the Clinic: An Audit of 107 AI-Derived Drug Candidates", *AI Chemistry* 2026;1(4):23, doi:10.3390/aichem1040023, published 18 December 2026, cutoff 6 November 2026) is the audit rather than the tally, and its contribution is to show how much of the headline depends on definitions.

## How much the Phase I number depends on bookkeeping

Tancev's Phase I figure ranges from 69% to 90% across counting conventions for the same 107 molecules. The 90% figure counts only disclosed safety or tolerability failures. Counting strategic discontinuations and undisclosed stops as failures lowers it to 71%. Under the convention that matches how the published industry benchmark counts attrition, Phase I success is 71% — 35 of 49, 95% CI 58–82% — against a 54% industry median. That difference does not survive correction for multiple comparisons across the audit's tests.

The possibility that silent programmes are hidden failures was checked rather than assumed: only 2 of 107 molecules ended with no announcement of any kind, and treating silence beyond a 12- to 36-month threshold as failure moves the Phase I rate to 66–70% in the worst case. The uncertainty in the headline is therefore mostly definitional, not missing-data.

The arithmetic of why a cohort this size cannot settle the question is short.

```python
from math import comb

from scipy.stats import beta


def binom_pmf(k: int, n: int, p: float) -> float:
    return comb(n, k) * p**k * (1.0 - p) ** (n - k)


def clopper_pearson(successes: int, trials: int, alpha: float = 0.05):
    """Exact (conservative) interval; wider than the Wilson interval usually reported."""
    lo = 0.0 if successes == 0 else beta.ppf(alpha / 2, successes, trials - successes + 1)
    hi = (
        1.0
        if successes == trials
        else beta.ppf(1 - alpha / 2, successes + 1, trials - successes)
    )
    return round(float(lo), 3), round(float(hi), 3)


def exact_binomial_test(successes: int, trials: int, p_null: float) -> dict:
    """One-sided exact test that an observed rate exceeds a benchmark rate."""
    return {
        "observed": round(successes / trials, 3),
        "ci95": clopper_pearson(successes, trials),
        "p_one_sided": round(
            sum(binom_pmf(k, trials, p_null) for k in range(successes, trials + 1)), 4
        ),
    }


def detectable_rate(trials: int, p_null: float, alpha: float = 0.05) -> float:
    """Smallest observed rate that would clear a one-sided test at this n."""
    for k in range(trials + 1):
        if sum(binom_pmf(j, trials, p_null) for j in range(k, trials + 1)) < alpha:
            return k / trials
    return 1.0


print("Phase I, benchmark 0.54:", exact_binomial_test(35, 49, 0.54))
for n in (10, 25, 49, 100, 300):
    print(f"n={n:3d} detectable Phase I rate vs 0.54: {detectable_rate(n, 0.54):.3f}")
print("Phase II->III, benchmark 0.32:", exact_binomial_test(7, 25, 0.32))
```

```
Phase I, benchmark 0.54: {'observed': 0.714, 'ci95': (0.567, 0.834), 'p_one_sided': 0.0096}
n= 10 detectable Phase I rate vs 0.54: 0.900
n= 25 detectable Phase I rate vs 0.54: 0.760
n= 49 detectable Phase I rate vs 0.54: 0.673
n=100 detectable Phase I rate vs 0.54: 0.630
n=300 detectable Phase I rate vs 0.54: 0.590
Phase II->III, benchmark 0.32: {'observed': 0.28, 'ci95': (0.121, 0.494), 'p_one_sided': 0.7343}
```

At n = 49 the cohort must show 67.3% to clear a one-sided test against a 54% benchmark, and it shows 71.4%, so the nominal p is 0.0096 — positive in isolation, and not surviving the audit's multiple-comparison correction. The exact interval runs 0.567 to 0.834, slightly wider than the 58–82% the audit reports, which is a Wilson interval; either way the data are consistent with a Phase I rate barely above the benchmark and with one far above it. The `detectable_rate` column is the more useful output: a 10-molecule cohort has to hit 90% before a one-sided test registers anything, and separating a true 10-point improvement from no improvement needs several hundred molecules — roughly the entire population of AI-derived candidates that has ever reached the clinic.

## Where the Phase I advantage comes from

Tancev's most consequential finding is not the rate but its stratification by target. Of 107 molecules, three in four addressed a target with an approved drug or established clinical precedent. The 36 molecules directed at targets that already have an approved drug achieved 1.44 times the expected number of Phase I successes (95% interval 1.02–1.71), falling to 1.35 (0.90–1.66) under the stricter failure-counting criterion. For molecules against targets with clinical precedent but no approved drug, the ratio was 0.95 — no advantage at all.

Read against Ch. 362, this is the expected result. Phase I tests safety and tolerability in a small cohort, and the strongest predictor of clearing it is that a molecule hits a target humans have already been dosed against. Target choice, not molecular design, carries the signal. A cohort that concentrates on precedented targets will show a Phase I advantage whether or not the design method contributed anything, and the stratified figures are what distinguish the two explanations.

## Phase II and beyond

Phase II is where the attrition sits for every modality (Ch. 362: 28.9% over 4,933 transitions) and where the AI cohorts are thinnest. Jayatunga's 40% rests on 10 molecules. Haque's 19.5% observed rate rests on 24 assets that had completed Phase 2 by March 2026. Tancev reports 48–67% positive at Phase II depending on convention, and a Phase II-to-Phase-III-or-approval rate of 28% — 7 of 25, 95% CI 14–48% — against an industry median of 32%.

That last comparison is the one that bears on the original claim and it points the other way: 28% against 32%, with an interval wide enough to contain both and a one-sided p of 0.73 against the benchmark. Three to five molecules have reached Phase 3 across the cohorts, and none of the three studies can assess approval.

The divergence between Jayatunga's 40% and Haque's 19.5% is not a contradiction to be averaged. The cohorts differ in composition — Haque's is 57.3% oncology, where Phase 2 attrition is highest — in cutoff, and in whether a molecule still in Phase 2 counts in the denominator. Two years also separate them, and the molecules that read out in between were the earliest and therefore the most selected.

## What "AI-discovered" denotes

The audit's finding on provenance constrains every number above. Of 107 molecules, 6 have a peer-reviewed paper describing the design, and all six were written by the molecule's developers. Thirty-six are described as AI-derived only in company material. For 61 — the majority — no molecule-level statement of what AI contributed could be found at all.

The label therefore spans at least: a structure generated de novo by a model; a hit from a model-prioritised virtual screen; a compound optimised by an ML property model within a conventional medicinal-chemistry campaign; and a conventional programme at a company that describes itself as AI-driven. These have different prior probabilities of success and the cohorts pool them. No external party can stratify the cohort by actual AI contribution, because the information required is not public, and self-reporting is the only source for a claim that affects the reporter's valuation.

This is also why the three studies agree on their numbers and disagree on their interpretation. They are counting the same molecules out of the same public registries; they differ on what counting them establishes.

## Reading any new figure in this literature

Five questions resolve most claims.

Which molecules are in the cohort, and who decided they were AI-derived. Self-nomination is the usual answer.

How failures are counted. A 90% Phase I rate and a 71% Phase I rate can describe the same 107 molecules.

What the comparator is. Industry benchmarks differ by therapeutic area, modality and era by more than the effect being claimed; an oncology-heavy cohort compared against an all-indication median is not a like comparison.

What the denominator excludes. Molecules still in a phase, programmes stopped for strategic reasons, and assets that moved between companies are each handled differently across the three studies.

Whether the result is stratified by target precedence. Unstratified, a Phase I advantage is as consistent with conservative target selection as with better molecules, and Tancev's 1.44 against 0.95 is the measurement that separates them.
