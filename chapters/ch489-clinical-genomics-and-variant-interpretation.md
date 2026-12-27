# Chapter 489 - Clinical Genomics and Variant Interpretation

- [The ACMG/AMP framework](#the-acmgamp-framework)
- [Where computational predictions enter](#where-computational-predictions-enter)
- [Reclassification of variants of uncertain significance](#reclassification-of-variants-of-uncertain-significance)
- [Non-coding variants](#non-coding-variants)
- [LLMs in clinical interpretation, and their documented failure modes](#llms-in-clinical-interpretation-and-their-documented-failure-modes)
- [Where this leaves computation](#where-this-leaves-computation)

Clinical variant interpretation decides whether a genetic variant in a patient explains their disease. The decision has consequences — a diagnosis, a surveillance programme, a reproductive choice, an eligibility for a therapy — and it is made within a structured evidence framework that computational predictions enter as one weighted input among many. Understanding where they enter, and with what weight, is what distinguishes a usable model from an impressive one.

## The ACMG/AMP framework

The 2015 ACMG/AMP guidelines classify variants into five tiers — pathogenic, likely pathogenic, variant of uncertain significance (VUS), likely benign, benign — by combining evidence criteria of specified strengths. The criteria are codes: PVS1 (null variant in a gene where loss of function is the disease mechanism), PS1-4 (strong pathogenic), PM1-6 (moderate), PP1-5 (supporting), and the benign counterparts BA1, BS1-4, BP1-7. Combining rules convert the set of applicable codes into a classification.

The ClinGen Sequence Variant Interpretation working group has since specified each code more precisely and introduced a Bayesian reformulation in which the codes correspond to likelihood-ratio strengths that multiply against a prior — which is the framework that makes a computational predictor's contribution quantifiable rather than categorical.

```python
from math import log, exp

# ClinGen Bayesian points framework: evidence strength -> points.
POINTS = {"very_strong": 8, "strong": 4, "moderate": 2, "supporting": 1}

def classify(pathogenic_evidence: dict, benign_evidence: dict, prior_prob=0.1):
    """Bayesian points classification (Tavtigian et al.).

    pathogenic_evidence / benign_evidence: {code: strength}
    Points sum, benign negatively, and map to the five tiers. The framework
    makes the weight of a computational prediction explicit: PP3 is supporting
    at best unless the predictor has been calibrated to a stronger level.
    """
    pts = sum(POINTS[s] for s in pathogenic_evidence.values()) \
        - sum(POINTS[s] for s in benign_evidence.values())
    # Odds of pathogenicity: OddsPath = 350^(points/8) under the standard calibration.
    odds = 350.0 ** (pts / 8.0)
    prior_odds = prior_prob / (1 - prior_prob)
    post = (odds * prior_odds) / (1 + odds * prior_odds)
    if pts >= 10:
        tier = "Pathogenic"
    elif 6 <= pts <= 9:
        tier = "Likely pathogenic"
    elif -6 < pts < 6:
        tier = "VUS"
    elif -7 >= pts > -10:
        tier = "Likely benign"
    else:
        tier = "Benign"
    return {"points": pts, "odds_pathogenic": odds,
            "posterior_probability": post, "classification": tier,
            "codes_applied": {**pathogenic_evidence, **benign_evidence}}
```

## Where computational predictions enter

**PP3 / BP4** are the computational codes: "multiple lines of computational evidence support a deleterious effect" and its benign counterpart. In the original guidelines these are *supporting* strength — the weakest tier — and deliberately so, because the predictors available in 2015 were correlated with each other and weakly calibrated.

This has changed in a specific, quantified way. ClinGen's recommendations for calibrating computational predictors establish that a predictor whose score has been calibrated against a reference set of known pathogenic and benign variants can be assigned a strength up to *strong* for some tools at some score thresholds, with thresholds published per tool. The calibration is the whole content: a score is entitled to a strength only where the likelihood ratio at that score has been measured on variants independent of the tool's training data.

The practical consequences for anyone using a foundation-model variant score:

**A raw score is not evidence.** It must be mapped to a likelihood ratio by calibration against a reference set, and the reference set must be independent of training — which for a model trained on ClinVar means ClinVar cannot be the calibration set.

**Predictors are correlated.** Combining several conservation-based scores is not combining independent lines of evidence; the guidelines' "multiple lines" was written before this was understood, and the current practice is to use one calibrated predictor at its calibrated strength rather than several uncalibrated ones.

**Sequence-model scores are new to the framework.** Models predicting variant effects from sequence alone — protein language models for missense, genomic language models and regulatory models for non-coding — are being calibrated against the same reference sets. Their advantage over conservation-based tools is coverage of variants with shallow alignments; their calibration is where the evidence stands or falls.

```python
import numpy as np

def calibrate_predictor(scores_pathogenic, scores_benign, bins=20, prior=0.1):
    """Map a predictor's score to an ACMG evidence strength by likelihood ratio.

    The reference variants must be independent of the predictor's training
    data; calibrating a ClinVar-trained model on ClinVar returns the training
    accuracy dressed as a likelihood ratio.
    """
    edges = np.quantile(np.r_[scores_pathogenic, scores_benign],
                        np.linspace(0, 1, bins + 1))
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        np_ = ((scores_pathogenic >= lo) & (scores_pathogenic < hi)).sum()
        nb = ((scores_benign >= lo) & (scores_benign < hi)).sum()
        if np_ + nb < 20:
            continue
        lr = ((np_ + 0.5) / (len(scores_pathogenic) + 1)) / \
             ((nb + 0.5) / (len(scores_benign) + 1))
        # Strength thresholds from the 350^(points/8) calibration.
        strength = ("very_strong" if lr >= 350 else "strong" if lr >= 18.7
                    else "moderate" if lr >= 4.33 else "supporting" if lr >= 2.08
                    else "indeterminate" if lr > 0.48 else "benign_supporting")
        out.append({"score_range": (float(lo), float(hi)), "n_path": int(np_),
                    "n_benign": int(nb), "likelihood_ratio": float(lr),
                    "acmg_strength": strength})
    return out
```

## Reclassification of variants of uncertain significance

VUS are the field's largest problem by volume: a substantial fraction of clinically reported variants are uncertain, and a VUS is clinically unactionable while causing patient anxiety and occasionally prompting inappropriate action.

Four routes reduce them, and only one scales.

**More population data.** A variant at appreciable frequency in a population matched to the patient's ancestry is benign (BA1/BS1). Expanding gnomAD and equivalent resources reclassifies large numbers of VUS to benign, and the reclassification is unequal across ancestries because the reference data are — a variant rare in European reference panels and common in an under-represented population will be called a VUS for patients from that population and benign for others (Ch. 505 in the governance Part covers the equity consequences; the mechanism is this one).

**Functional assays at scale.** Multiplexed assays of variant effect (MAVEs, deep mutational scans) measure every possible variant in a gene in one experiment, and calibrated MAVE data can reach *strong* evidence strength (PS3/BS3). This is the route that scales, it is the clearest high-value application of the pooled-assay methods of Part LVII to clinical genetics, and the obstacle is that a MAVE must be built and calibrated per gene.

**Family segregation and case data.** Strong evidence, not scalable.

**Better computational prediction.** Useful, bounded by the strength the calibration supports.

```python
def vus_reclassification_potential(variant, gnomad, mave_registry, predictor_cal):
    """Which evidence route would most move this VUS."""
    af = gnomad.popmax_af(variant)
    routes = []
    if af > 1e-4:
        routes.append(("BS1/BA1 population frequency", "strong_benign",
                       f"popmax AF {af:.2e}"))
    if mave_registry.has_gene(variant.gene):
        routes.append(("PS3/BS3 functional (existing MAVE)", "strong",
                       mave_registry.describe(variant.gene)))
    else:
        routes.append(("PS3/BS3 functional (MAVE would need building)", "strong",
                       "one experiment covers the whole gene"))
    s = predictor_cal.strength_for(variant.predictor_score)
    routes.append((f"PP3/BP4 computational ({predictor_cal.tool})", s,
                   f"score {variant.predictor_score:.3f}"))
    return {"variant": str(variant), "current": "VUS",
            "routes": sorted(routes, key=lambda r: -POINTS.get(r[1].replace(
                "strong_benign", "strong"), 0))}
```

## Non-coding variants

The framework handles coding variants well and non-coding ones poorly, because PVS1 and the missense codes have no non-coding analogue and the functional evidence is thin. A non-coding variant's interpretation requires knowing which gene it regulates in which cell type and by how much — the fine-mapping and regulatory-model problem of Ch. 444 — and the resulting evidence is currently supporting at best.

This is where sequence-to-function models have the most to contribute and where their calibration is weakest: a regulatory model's variant-effect performance is substantially below its reference-sequence performance (Ch. 472's DART-Eval), so a score from such a model is not yet entitled to meaningful ACMG strength. Saying so is more useful than applying it anyway.

## LLMs in clinical interpretation, and their documented failure modes

Language models have been evaluated for variant classification, for phenotype-driven gene prioritization, and for drafting interpretation reports. The documented failure modes are specific.

**Fabricated evidence.** A model asked to justify a classification produces plausible citations to papers that do not report what is claimed, or do not exist (Ch. 483). In a clinical report this is the most serious failure, because the report is the record.

**Inconsistent classification.** The same variant classified differently across runs, or across prompt phrasings. Measurable and routinely measured in evaluations, with disagreement rates that would be unacceptable in a laboratory.

**Framework misapplication.** Codes applied where their stated conditions do not hold — PVS1 to a missense variant, PM2 to a variant with population frequency, PS3 without a functional assay. The combining rules are mechanical and a model's application of them should be checked mechanically.

**Outdated knowledge.** Classifications change; a model recalling a 2019 classification for a variant reclassified in 2024 is wrong in the direction that matters.

**Ancestry-dependent error.** Performance differs by the variant's population, tracking the reference data's composition.

```python
def audit_llm_interpretation(model_output, variant, clinvar, gnomad, literature_index):
    """Mechanical checks on a model-produced ACMG interpretation."""
    problems = []
    codes = model_output["codes_applied"]
    if "PVS1" in codes and variant.consequence not in (
            "frameshift", "stop_gained", "splice_donor", "splice_acceptor",
            "start_lost", "exon_deletion"):
        problems.append("PVS1 applied to a non-null consequence")
    if "PM2" in codes and gnomad.popmax_af(variant) > 1e-4:
        problems.append(f"PM2 (absent from controls) applied with popmax AF "
                        f"{gnomad.popmax_af(variant):.2e}")
    if "PS3" in codes and not model_output.get("functional_assay_citation"):
        problems.append("PS3 (functional evidence) applied with no assay cited")
    for cit in model_output.get("citations", []):
        rec = literature_index.resolve(cit["pmid"])
        if rec is None:
            problems.append(f"citation {cit['pmid']} does not resolve")
        elif not literature_index.supports(cit["pmid"], cit["claim"]):
            problems.append(f"citation {cit['pmid']} does not support: {cit['claim']}")
    current = clinvar.latest_classification(variant)
    if current and current != model_output["classification"]:
        problems.append(f"disagrees with current ClinVar: {current}")
    recomputed = classify(model_output["pathogenic_evidence"],
                          model_output["benign_evidence"])
    if recomputed["classification"] != model_output["classification"]:
        problems.append(f"combining rules misapplied: codes imply "
                        f"{recomputed['classification']}")
    return problems
```

The combining-rules recheck is the highest-value item: the rules are deterministic, so a model's classification can be recomputed from the codes it claims to have applied, and a mismatch is an unambiguous error.

## Where this leaves computation

Variant interpretation is a structured evidence problem with a quantitative framework, which makes it unusually well suited to computational contribution — and the framework also makes the contribution's weight explicit and bounded. A calibrated predictor contributes supporting to strong evidence at specified score thresholds; an uncalibrated one contributes nothing that can be entered. A multiplexed functional assay contributes strong evidence and is the route that scales. A language model drafting an interpretation contributes a draft whose codes and citations must be checked mechanically, which is a real saving and not a delegation of the judgement.
