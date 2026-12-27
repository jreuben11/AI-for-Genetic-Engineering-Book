# Chapter 375 - Intervention Discovery and Evaluation

- [Signature-based discovery of geroprotectors](#signature-based-discovery-of-geroprotectors)
- [What the mouse intervention record actually shows](#what-the-mouse-intervention-record-actually-shows)
- [Trial design for aging endpoints](#trial-design-for-aging-endpoints)
- [The evidentiary standard a geroprotective claim must meet](#the-evidentiary-standard-a-geroprotective-claim-must-meet)

## Signature-based discovery of geroprotectors

The repurposing logic (Ch. 414 for the general method): define a transcriptional signature of aging, then search a compound-perturbation database for compounds whose signature is anti-correlated with it. The resources are LINCS L1000 (~1.3 million profiles, 978 landmark genes with the rest inferred) and the Connectivity Map.

```python
import numpy as np
import pandas as pd

def cmap_connectivity(query_up, query_dn, ranked_profile: pd.Series):
    """Weighted Kolmogorov-Smirnov connectivity score (Lamb et al. 2006).

    ranked_profile: genes ranked by differential expression under a compound,
    most up-regulated first; values are the ranks.
    """
    n = len(ranked_profile)
    rank = pd.Series(np.arange(1, n + 1), index=ranked_profile.index)

    def es(tags):
        t = rank[rank.index.intersection(tags)].sort_values().to_numpy()
        if len(t) == 0:
            return 0.0
        k = len(t)
        a = np.max(np.arange(1, k + 1) / k - t / n)
        b = np.max(t / n - (np.arange(1, k + 1) - 1) / k)
        return a if a > b else -b

    es_up, es_dn = es(query_up), es(query_dn)
    if np.sign(es_up) == np.sign(es_dn):
        return 0.0                       # discordant directions -> no connectivity
    return (es_up - es_dn) / 2.0
```

The same-sign guard is not a detail: without it, a compound that moves both the up and down halves of the signature in the same direction — which is what a general transcriptional shutdown does — scores as strongly connected.

Three structural problems with applying this to aging specifically:

1. **The aging signature is tissue- and cell-type-specific**, and L1000 profiles are overwhelmingly from cancer cell lines at 6 and 24 hours. The query and the reference are from different biology.
2. **Signature reversal is not mechanism.** A compound that reverses an inflammatory aging signature may be an anti-inflammatory with no effect on aging rate. This is the same objection as in Ch. 370: the readout inherits the semantics of the signature.
3. **Replication.** Independent evaluations of connectivity-based repurposing report low concordance between L1000-derived predictions and RNA-seq-derived ones for the same compounds, which bounds how seriously a single connectivity score should be taken.

Compounds that recur across such analyses — rapamycin and rapalogs, metformin, HDAC inhibitors, PI3K/mTOR pathway inhibitors, NAD⁺ precursors, flavonoids — are also the compounds most heavily represented in the perturbation databases, which is a sampling observation as much as a biological one.

## What the mouse intervention record actually shows

The NIA Interventions Testing Program is the only source of adequately powered, multi-site, genetically heterogeneous mouse lifespan data, and it is the correct reference against which to read any geroprotection claim. Across more than two decades it has tested 54 agents in over 30,000 UM-HET3 mice at three independent sites; **13 extended median lifespan significantly in at least one sex**, and most of those worked mainly or only in males.

Median lifespan changes, from the ITP's own two-decade review (Miller and colleagues, *J Gerontol A Biol Sci Med Sci* 2025):

| Intervention | Dose / start | Female | Male |
|---|---|---|---|
| Rapamycin | 4.7 ppm, 9 mo | +17% | +3% (ns) |
| Rapamycin | 14 ppm, 9 mo | +22% | +10% |
| Rapamycin | 42 ppm, 9 mo | +28% | +22% |
| Rapamycin | 14 ppm, 20 mo (late) | ~+13–14% | ~+13–14% |
| Acarbose | 1000 ppm, 8 mo | +4.8% | +17.5% |
| Acarbose | 1000 ppm, 4 mo | +4.0% | +21.7% |
| Rapamycin + acarbose | 14.7 + 1000 ppm, 9 mo | +28% | +37% |
| Rapamycin + metformin | 9 mo | +23.6% | +21.2% |
| 17α-estradiol | 14.4 ppm, 10 mo | +2% (ns) | +17% |
| Canagliflozin | 180 ppm, 7 mo | +1% (ns) | +14% |
| NDGA | 2500 ppm, 9 mo | ns | +12% |
| Captopril | — | +5% | +14% |
| Glycine | — | +3.7% | +6.3% |
| **Metformin alone** | — | **ns** | **~+8% by Gehan test only; not significant by log-rank** |

Four readings that matter for human programmes.

**Sex-specificity is the rule.** Rapamycin is the only agent that works better in females, and only at some doses and start ages. Acarbose, captopril and 1,3-butanediol favour males; 17α-estradiol, canagliflozin, NDGA, astaxanthin, aspirin, meclizine and Protandim worked in males only. 16α-hydroxyestradiol *shortened* female lifespan (−6.7%) while extending male (+15.4%), and late-start canagliflozin shortened female lifespan. Any single-sex rodent result should be assumed not to generalize to the other sex.

**Dose-response is monotonic for rapamycin and saturating for others.** Rapamycin 4.7 → 14 → 42 ppm gives +17 → +22 → +28% in females. Acarbose saturates between 1000 and 2500 ppm.

**Late starts work, with reduced effect.** Rapamycin from 20 months (roughly equivalent to a human in their sixties) still gives ~13%, which is the result with the most direct human relevance.

**Metformin, the compound with by far the largest human geroprotective literature, did not significantly extend lifespan in the ITP.** It contributed to the rapamycin combination, but alone it failed the primary test in the best-powered mouse system available. Read that against the observational human studies of metformin and diabetes outcomes before accepting the latter as evidence of geroprotection.

## Trial design for aging endpoints

The regulatory obstacle is that aging is not a recognized indication, so a trial must be designed against a recognized one. Three designs:

**Composite morbidity endpoint.** The TAME (Targeting Aging with Metformin) design: >3,000 participants aged 65–79 across 14 sites, six years, with a primary endpoint of time to first occurrence of a composite of major age-related diseases — cardiovascular events, cancer, dementia — plus mortality. The design's logic is that an agent that delays multiple unrelated diseases is acting on a shared upstream process, which is the operational definition of a geroprotector. As of late 2026 the trial has not launched; it remains partially funded and unenrolled, which is itself informative about the economics of a trial on a generic drug with no exclusivity.

**Single-indication trial with aging biomarkers as secondary endpoints.** The pragmatic route: run a conventional trial in a specific age-related indication and collect clocks, proteomic measures and functional endpoints alongside. This is how most human geroscience data is actually being generated.

**Surrogate-endpoint trial.** Primary endpoint is a clock or multi-omic measure. Fast and cheap, and establishes nothing about clinical benefit (Ch. 370). The distinction between "changed the biomarker" and "slowed aging" is the single most frequently elided step in the field's communications.

Sample size for a composite-morbidity design, under proportional hazards:

```python
import numpy as np
from scipy.stats import norm

def events_needed(hr, alpha=0.05, power=0.90, allocation=0.5):
    """Schoenfeld: number of EVENTS for a target hazard ratio."""
    z = norm.isf(alpha / 2) + norm.isf(1 - power)
    return z**2 / (np.log(hr)**2 * allocation * (1 - allocation))

def n_required(hr, event_rate, **kw):
    return events_needed(hr, **kw) / event_rate

for hr in (0.70, 0.80, 0.85, 0.90):
    e = events_needed(hr)
    print(f"HR={hr:.2f}: {e:,.0f} events -> n={n_required(hr, 0.30):,.0f} "
          f"at a 30% six-year composite event rate")
```

```
HR=0.70: 297 events -> n=991 at a 30% six-year composite event rate
HR=0.80: 673 events -> n=2,243 at a 30% six-year composite event rate
HR=0.85: 1,114 events -> n=3,715 at a 30% six-year composite event rate
HR=0.90: 2,532 events -> n=8,440 at a 30% six-year composite event rate
```

This is the arithmetic that shapes the field. A geroprotector producing a 10% hazard reduction on a composite endpoint — a plausible effect for a safe, generic, orally available agent — needs on the order of 8,000 participants followed for six years. That is a cardiovascular-outcomes-trial budget for a drug with no patent, which is why TAME is unfunded and why the field keeps returning to surrogate endpoints.

## The evidentiary standard a geroprotective claim must meet

Stated as a checklist, because the field's claims are routinely made at a lower standard than any other therapeutic area tolerates:

1. **Effect on a hard endpoint**, or on a surrogate validated as a surrogate for that endpoint. No aging biomarker currently meets the second condition.
2. **Both sexes**, given the ITP record. A male-only mouse result is a male-specific hypothesis.
3. **Genetically heterogeneous animals**, or multiple strains. Inbred-strain lifespan extension frequently reflects correction of a strain-specific pathology — a result in a short-lived strain with a dominant cause of death may be treating that disease, not aging.
4. **Multi-site replication**, which is the ITP's design feature and the reason its results are trusted.
5. **Late-start arms.** An intervention effective only from early adulthood is of limited clinical relevance.
6. **Healthspan alongside lifespan.** Lifespan extension with extended morbidity is not the goal; the ITP and other programmes collect functional and pathology data alongside survival for this reason.
7. **Pre-registration and the primary measure named in advance.** Measuring eight clocks and reporting the one that moved is an eight-fold multiplicity problem (Ch. 370).
8. **Controls for the acute confounders** that move clocks on an hours timescale: fasting state, time of day, recent illness, acute stress.

What is honestly established in humans, as of late 2026: caloric restriction (CALERIE-2, two years, 25% restriction target with ~12% achieved) improved cardiometabolic risk factors and slowed DunedinPACE; several senolytic and NAD⁺-precursor trials have shown target engagement and biomarker effects; no intervention has demonstrated an effect on a composite morbidity or mortality endpoint in a randomized trial designed for that purpose. Claims beyond that are extrapolations from mouse data, from observational cohorts, or from surrogates whose surrogacy is unvalidated.
