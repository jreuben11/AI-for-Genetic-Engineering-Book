# Chapter 484 - Automated Synthesis and Review

- [The pipeline and where automation stands](#the-pipeline-and-where-automation-stands)
- [Reproducibility auditing](#reproducibility-auditing)
- [The limits of what text can establish](#the-limits-of-what-text-can-establish)

A systematic review is the most structured form of scientific reading: a pre-registered protocol, an exhaustive search, screening against explicit criteria, data extraction, risk-of-bias assessment, and synthesis. Each step is a candidate for automation, they differ sharply in how well automation works, and the step where automation is most tempting is the one where it is least sound.

## The pipeline and where automation stands

**Search.** Build and execute a query across databases (PubMed, Embase, Web of Science, trial registries). Query construction is a skill — the balance of sensitivity and specificity, the MeSH and free-text combinations, the database-specific syntax — and language models produce plausible queries whose recall is unmeasured. The check is a known-item test: a set of papers that must be found, used to measure the query's sensitivity before it is trusted.

```python
def query_sensitivity(query, database, known_relevant_pmids):
    """Measure a search strategy's recall against a seed set before relying on it.

    A query that misses known-relevant papers will miss unknown ones, and the
    number of them is unknowable. This check costs one search.
    """
    hits = set(database.search(query, return_ids=True))
    found = hits & set(known_relevant_pmids)
    return {"n_retrieved": len(hits),
            "seed_recall": len(found) / max(len(known_relevant_pmids), 1),
            "missed": sorted(set(known_relevant_pmids) - hits),
            "usable": len(found) == len(known_relevant_pmids)}
```

**Screening.** Classify titles and abstracts as include or exclude against the protocol's criteria. This is where automation works best, and the reason is that the task tolerates asymmetric error: a screening tool used to *prioritize* rather than to *exclude* reorders the list so that relevant records surface early, and a human still reads until a stopping criterion is met. Active-learning screening (Ch. 455) is the established form, with measured workload savings in the region of half the records for the same recall.

The failure mode to avoid is using the classifier to exclude. A systematic review's value rests on its exhaustiveness, and a model that excludes a record removes it from the record permanently and invisibly.

```python
import numpy as np

def prioritised_screening(records, classifier, seed_labels, batch=50,
                          target_recall=0.95):
    """Active-learning screening with a defensible stopping rule.

    The stopping rule estimates how many relevant records remain unseen from
    the recent yield; screening stops when the estimated recall exceeds the
    target. Records are never auto-excluded — only deprioritised.
    """
    labelled = dict(seed_labels)
    remaining = [r for r in records if r.id not in labelled]
    screened_order, yields = [], []
    while remaining:
        clf = classifier.fit([r.features for r in records if r.id in labelled],
                             [labelled[r.id] for r in records if r.id in labelled])
        scores = clf.predict_proba([r.features for r in remaining])[:, 1]
        order = np.argsort(-scores)[:batch]
        chunk = [remaining[i] for i in order]
        new = {r.id: human_screen(r) for r in chunk}          # human decides
        labelled.update(new)
        screened_order.extend(chunk)
        yields.append(sum(new.values()) / len(new))
        remaining = [r for r in remaining if r.id not in labelled]
        n_found = sum(labelled.values())
        # Estimate remaining relevant records from the recent yield rate.
        recent = float(np.mean(yields[-3:]))
        est_remaining = recent * len(remaining)
        est_recall = n_found / max(n_found + est_remaining, 1)
        if est_recall >= target_recall:
            break
    return {"screened": len(labelled), "relevant_found": sum(labelled.values()),
            "unscreened": len(remaining), "estimated_recall": est_recall,
            "note": "unscreened records are deprioritised, not excluded"}
```

**Data extraction.** Pull the study's characteristics, population, intervention, comparator, outcomes and effect estimates into a table. Automation here is partially reliable: structured fields (sample size, design, country) extract well; effect estimates and their uncertainty extract poorly, because they live in figures, in supplementary tables, and in prose with inconsistent reporting conventions. Dual extraction — two independent extractors with reconciliation — is the standard in human reviews, and the defensible automated version is model plus human as the second extractor, with disagreements resolved by a person.

**Risk-of-bias assessment.** Judging whether a study's design supports its conclusion — allocation concealment, blinding, attrition, selective reporting. This requires reading the methods against what the paper does not say, and automation is weak. A model asked whether allocation was concealed will answer from whether the paper uses the phrase.

**Synthesis.** Combining effect estimates into a pooled estimate with heterogeneity assessment. This is statistics, it is fully automatable, and it is where automating the *wrong* thing is most dangerous: pooling studies that should not be pooled produces a confident wrong number.

```python
import numpy as np

def random_effects_meta(effects, ses, labels=None):
    """DerSimonian-Laird random-effects pooling with the diagnostics that
    determine whether pooling was appropriate at all."""
    w_fixed = 1.0 / np.asarray(ses) ** 2
    mu_fixed = float(np.sum(w_fixed * effects) / np.sum(w_fixed))
    Q = float(np.sum(w_fixed * (effects - mu_fixed) ** 2))
    df = len(effects) - 1
    C = float(np.sum(w_fixed) - np.sum(w_fixed ** 2) / np.sum(w_fixed))
    tau2 = max(0.0, (Q - df) / C) if C > 0 else 0.0
    w = 1.0 / (np.asarray(ses) ** 2 + tau2)
    mu = float(np.sum(w * effects) / np.sum(w))
    se = float(np.sqrt(1.0 / np.sum(w)))
    I2 = max(0.0, (Q - df) / Q) if Q > 0 else 0.0
    # Egger's regression for small-study effects / publication bias.
    prec = 1.0 / np.asarray(ses)
    z = np.asarray(effects) * prec
    A = np.c_[np.ones_like(prec), prec]
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    from scipy.stats import chi2
    return {"pooled": mu, "se": se, "ci95": (mu - 1.96 * se, mu + 1.96 * se),
            "tau2": tau2, "I2": I2, "Q": Q, "Q_pvalue": float(chi2.sf(Q, df)),
            "egger_intercept": float(coef[0]),
            "high_heterogeneity": bool(I2 > 0.75),
            "pooling_questionable": bool(I2 > 0.75),
            "small_study_effects": bool(abs(coef[0]) > 1.0),
            "k": len(effects)}
```

Returning `pooling_questionable` rather than only a pooled estimate is the design choice that matters: with I² above 0.75 the studies are measuring different things, and the pooled number is an average over heterogeneous quantities regardless of how precisely it is computed.

## Reproducibility auditing

A distinct and more tractable application: checking whether a published result is reproducible from its own reported numbers and data.

**Statistical consistency checks.** Recompute a reported *p*-value from the reported test statistic and degrees of freedom, and flag inconsistencies. The statcheck approach applied at scale finds inconsistency rates in the published literature that are not small, and the check is purely mechanical.

**Internal arithmetic.** Do the group sizes sum to the total; do the percentages match the counts; does the reported mean lie within the reported range; is the standard deviation possible given the scale's bounds (the GRIM and SPRITE tests for granularity).

**Data and code availability.** Does the stated accession resolve; does the repository exist; does the code run.

**Re-analysis.** Where data are available, re-run the stated analysis and compare. This is the strongest form and is what makes an audit a finding rather than a flag.

```python
def statistical_consistency(reported):
    """Recompute test statistics and p-values from reported values.

    reported: {'test': 't'|'F'|'chi2', 'stat': float, 'df1': int, 'df2': int|None,
               'p_reported': float, 'tails': 1|2}
    """
    from scipy import stats
    t, s = reported["test"], reported["stat"]
    if t == "t":
        p = stats.t.sf(abs(s), reported["df1"]) * reported.get("tails", 2)
    elif t == "F":
        p = stats.f.sf(s, reported["df1"], reported["df2"])
    elif t == "chi2":
        p = stats.chi2.sf(s, reported["df1"])
    else:
        return {"checked": False}
    pr = reported["p_reported"]
    return {"checked": True, "p_recomputed": float(p), "p_reported": pr,
            "inconsistent": bool(abs(p - pr) > max(0.01 * pr, 0.005)),
            "decision_changing": bool((p < 0.05) != (pr < 0.05))}

def grim_check(mean_reported, n, decimals=2):
    """Is the reported mean of integer-valued data achievable with this n?"""
    import numpy as np
    possible = {round(k / n, decimals) for k in range(0, n * 100 + 1)}
    return {"achievable": round(mean_reported, decimals) in possible, "n": n}
```

`decision_changing` is the field to act on: an inconsistency that does not change whether a result crosses a threshold is a typographical matter, and one that does is a correction.

## The limits of what text can establish

The chapter's boundary condition. A synthesis over published text inherits everything wrong with the published record, and the defects are structural rather than incidental.

**Publication bias.** The literature is the right tail of the conducted experiments. Funnel-plot asymmetry and Egger's test detect it imperfectly, trial registries bound it for clinical work, and for preclinical biology there is no registry, so the denominator is unknown. A meta-analysis of preclinical studies has no defensible way to estimate what was not published.

**Selective reporting within studies.** The reported outcome is the one that worked. Detectable only against a pre-registered protocol, which preclinical work does not have.

**Replication is rare.** Most published findings in this field have not been independently tested, so a synthesis over them aggregates single observations.

**Text omits what was done.** Methods sections underspecify; a synthesis cannot assess what is not reported, and automated assessment is particularly prone to treating absence of a statement as absence of a problem or as its presence, depending on the prompt.

**The literature is correlated.** Papers from one group using one reagent share errors; the effective number of independent observations is smaller than the paper count, exactly as in Ch. 480's deduplication problem.

The consequence: automated synthesis can be excellent at the mechanical parts — searching, prioritizing, tabulating, recomputing, checking consistency — and the conclusion of a review remains a judgement about whether a body of evidence supports a claim. That judgement depends on knowing what the field does not report, which is not in the text, and it is the part that no amount of reading automates.
