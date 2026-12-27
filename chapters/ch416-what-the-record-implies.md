# Chapter 416 - What the Record Implies

- [What is demonstrated](#what-is-demonstrated)
- [What is weakly supported](#what-is-weakly-supported)
- [What is not supported](#what-is-not-supported)
- [Why the cohorts cannot settle the question](#why-the-cohorts-cannot-settle-the-question)
- [What would settle it](#what-would-settle-it)
- [The conclusion the record supports](#the-conclusion-the-record-supports)

The figures in Ch. 415 support one claim firmly, one weakly, and none at all about approval. Separating these is the whole of the interpretive problem, because the three are routinely reported as a single trend.

## What is demonstrated

Preclinical cycle time. Several programmes have gone from target to development candidate in 12 to 18 months against a conventional 3 to 6 years, and the compression is documented at the level of chemistry: fewer compounds synthesised per lead, fewer design-make-test-analyse cycles, and a candidate meeting its target product profile earlier. This is the contribution that is measurable without a clinical comparator, because the units are internal and the counterfactual — how many compounds a conventional campaign on the same target needs — is partly known from the sponsor's own history.

It should be stated at the right scope. Haque et al.'s median of 6.5 years from company founding to first Phase 1 (IQR 4.0–9.2) is not in tension with an 18-month discovery phase; it says that discovery is a minority of the elapsed time, and compressing it compresses a minority. Target selection, preclinical safety packages, manufacturing and regulatory submission occupy the rest, and none of them has been shown to shorten.

## What is weakly supported

The Phase I advantage. It is present in all three cohorts at 69–90% against a 54–65% benchmark, and at n = 49 it clears a nominal one-sided test and not a corrected one. More importantly, it stratifies: Tancev's 1.44-fold excess of Phase I successes concentrates in the 36 molecules against targets with an approved drug, and falls to 0.95 for targets with clinical precedent but no approval. Target precedence explains the pattern at least as well as molecular design does, and the cohorts are three-quarters precedented targets.

The arithmetic of attrition says the same thing from the other direction. Phase transition probabilities fail for reasons usually assumed to distribute unevenly across phases: Phase I attrition is dominated by safety and tolerability, which are largely molecule properties, while around half of Phase II and Phase III failures are attributed to lack of efficacy and so to the target hypothesis (Ch. 362). Neither attribution is clean — mechanism-based toxicity is a property of the target and can end a programme in Phase I, and a Phase II failure can reflect insufficient exposure or target engagement rather than a wrong hypothesis (Tancev's audit, Ch. 415). On that reading a method that improves molecules should move Phase I a great deal and Phase II hardly at all.

```python
BASE = {"PhI": 0.520, "PhII": 0.289, "PhIII": 0.578, "Reg": 0.906}

# Share of each phase's FAILURES attributable to each cause.
# These are assumptions, not measurements; vary them and re-read the output.
ATTRIBUTION = {
    "PhI": {"molecule": 0.70, "target": 0.10, "trial": 0.20},
    "PhII": {"molecule": 0.15, "target": 0.70, "trial": 0.15},
    "PhIII": {"molecule": 0.10, "target": 0.45, "trial": 0.45},
    "Reg": {"molecule": 0.20, "target": 0.10, "trial": 0.70},
}


def loa(transitions: dict) -> float:
    p = 1.0
    for v in transitions.values():
        p *= v
    return p


def improve(cause: str, reduction: float) -> dict:
    """Cut the share of each phase's failures attributable to `cause`."""
    out = {}
    for phase, p_success in BASE.items():
        failure = 1.0 - p_success
        out[phase] = p_success + failure * ATTRIBUTION[phase][cause] * reduction
    return out


base = loa(BASE)
print(f"base LOA {base:.4f}")
for cause in ("molecule", "target", "trial"):
    for red in (0.25, 0.50):
        t = improve(cause, red)
        l = loa(t)
        print(
            f"{cause:8s} failures cut {int(red * 100):2d}%: "
            f"PhI {t['PhI']:.3f} PhII {t['PhII']:.3f} "
            f"LOA {l:.4f} ({l / base:.2f}x)"
        )
```

```
base LOA 0.0787
molecule failures cut 25%: PhI 0.604 PhII 0.316 LOA 0.1022 (1.30x)
molecule failures cut 50%: PhI 0.688 PhII 0.342 LOA 0.1292 (1.64x)
target   failures cut 25%: PhI 0.532 PhII 0.413 LOA 0.1250 (1.59x)
target   failures cut 50%: PhI 0.544 PhII 0.538 LOA 0.1793 (2.28x)
trial    failures cut 25%: PhI 0.568 PhII 0.316 LOA 0.0991 (1.26x)
trial    failures cut 50%: PhI 0.568 PhII 0.342 LOA 0.1229 (1.56x)
```

Halving molecule-attributable failures raises Phase I from 52.0% to 68.8% while moving Phase II only from 28.9% to 34.2%. That is the signature the cohorts display: a large Phase I effect and no detectable Phase II effect. The observation is consistent with design methods working exactly as advertised and, separately, with conservative target selection; the arithmetic cannot distinguish them, which is why the stratification by target precedence is the measurement that matters. The attribution matrix above is an assumption with no published source — it is a plausible reading of the failure literature, not a measured decomposition — and the conclusion that matters is robust to reasonable variation in it: improving molecules buys less end-to-end than improving targets, because the phase with most of the attrition is not the phase molecules fail in.

## What is not supported

Approval. Across all three cohorts, three to five molecules have reached Phase 3 and none of the studies can assess approval. Tancev's Phase II-to-Phase-III-or-approval figure of 28% (7 of 25, 95% CI 14–48%) sits below the 32% industry median with a one-sided p of 0.73. Read on its own, it is the only direct evidence on the stage that determines whether any of this changes the economics, and it points to no difference.

That should not be read as a negative finding either. Seven events cannot establish equivalence any more than they can establish superiority, and the molecules now in Phase 2 were designed by methods several generations behind the current ones — a lag that applies symmetrically to every clinical read-out in this field and will continue to.

## Why the cohorts cannot settle the question

Four problems are structural rather than fixable by waiting.

There is no control arm. These are observational cohorts of molecules whose sponsors chose to describe them a particular way, compared against published industry benchmarks computed over different indications, modalities and eras. The benchmarks themselves vary by more than the effect in dispute: hematology ran 23.9% and urology 3.6% likelihood of approval from Phase I in the BIO/Informa/QLS data, and rare disease 17.0% against 5.9% for chronic high-prevalence conditions. A comparison that does not match on indication, modality and target class is comparing portfolio composition.

The exposure is undefined. Of 107 molecules, 61 carry no molecule-level statement of what AI contributed, 36 are described as AI-derived only in company material, and 6 have a peer-reviewed design paper, all written by developers. The treatment variable in this observational study is self-reported by a party whose valuation depends on the answer, and it spans generated structures, prioritised screening hits, ML-assisted optimisation, and conventional work at companies that describe themselves as AI-driven.

Selection operates at the company level, not just the molecule level. A firm whose first candidate fails at Phase I may not survive to produce a second, so the cohort is thinned of early failures by attrition of the sponsors. Haque et al.'s figures — median $186.7M raised, median headcount 73, $2.72M per employee — describe organisations whose continued existence depends on the pipeline they are being evaluated on.

The read-out lag exceeds the method's half-life. A molecule reaching Phase 3 in 2026 was designed around 2019–2021. Any clinical evidence about current methods arrives after those methods have been superseded, permanently.

## What would settle it

Four designs, in ascending order of cost and of what they establish.

A registered design claim. Before a molecule enters the clinic, the sponsor deposits a statement of what the computational method contributed, at the level of the specific decision — the structure, the series, the property model, the target call — with the version and the date. This costs nothing and removes the definitional problem that makes every retrospective cohort uninterpretable. Nothing else on this list works without it.

Matched comparison. Compare AI-derived molecules against conventionally derived molecules matched on target, modality, indication and sponsor era, drawn from the same registries. This is feasible now for Phase I and will be feasible for Phase II within a few years, and it addresses the portfolio-composition confound. It does not address the exposure definition.

Within-sponsor paired campaigns. The same organisation runs two campaigns against the same target, one with the method and one without, and reports compound counts, cycle counts, time to candidate and the property profile of the delivered molecule. The endpoint is preclinical and the comparison is internal, which is why this is the only design in the list that a company can run and the only one that produces a clean effect estimate. Several sponsors have the data from historical programmes already.

Prospective cohort with a pre-specified benchmark. Register the cohort, its inclusion rule and its comparator before the read-outs, specify the phase transitions as the endpoints, and stratify by target precedence. This is what Ch. 387's controlled antibody benchmark did for design methods at the bench — fixed targets, fixed effort, one assay, published negatives — transposed to the clinic. It would take a decade and would answer the question the three cohorts are trying to answer.

## The conclusion the record supports

Computational methods have shortened the discovery phase and improved the properties of molecules entering the clinic; that is visible in Phase I rates and in the internal metrics of programmes that report them. They have not been shown to improve the probability that a molecule works in patients, and the attrition arithmetic explains why that would be hard: the molecule is not where most of the failure is. The methods that would move Phase II are the target-evidence methods of Ch. 362–368 and the translational models of Ch. 405–410, where the only effect size with a published prospective estimate is the 2.6-fold Phase II advantage for genetically supported targets (Minikel et al., *Nature* 629:624–629, 2024) — a property of target selection, not of design.

A programme that reports both — what it synthesised and how fast, and what evidence supports the target — is making a claim the record can bear. One that reports a candidate in 18 months and calls that a solution to attrition is describing the part of the problem that was never the bottleneck.
