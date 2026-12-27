# Chapter 423 - Benchmark Integrity in Off-Target Prediction

- [The leakage: a grouping key finer than the biological unit](#the-leakage-a-grouping-key-finer-than-the-biological-unit)
- [Free baselines that are not beaten](#free-baselines-that-are-not-beaten)
- [What conformal selection can and cannot certify](#what-conformal-selection-can-and-cannot-certify)
  - [The certificate's value, measured at matched yield](#the-certificates-value-measured-at-matched-yield)
- [What survives](#what-survives)
- [The transferable lesson](#the-transferable-lesson)

This chapter is a case study with a general lesson. The off-target literature reports pair-level ROC-AUC above 0.9 and, more recently, certified safety selection over generated guide libraries. A 2026 audit (Malekpouri and Lotfi, arXiv:2611.15555) reproduced those numbers, then removed one source of leakage and recomputed. What survives is instructive about this benchmark, about distribution-free guarantees generally, and about the obligation to report free baselines.

## The leakage: a grouping key finer than the biological unit

The CIRCLE-seq whole-dataset file carries two columns that look like the on-target sequence. `sgRNA_seq` is a per-row *aligned* on-target string; `sgRNA_type` is the canonical on-target. Stripping gap characters from `sgRNA_seq` yields 80 distinct strings (800 raw); `sgRNA_type` yields exactly ten. The 80 are ten protospacers × eight representations: four near-cognate PAM variants (NAGG/NCGG/NGGG/NTGG) crossed with two alignment hypotheses, a mismatch-only alignment and a bulge alignment, with `-` as an alignment pad at index 0 and `_` as a bulge marker.

Because feature extraction truncates the guide to its first 20 nucleotides, the guide-side features of all eight representations are bit-identical. Grouping cross-validation on `sgRNA_seq` therefore places the same guide, with the same feature vector, on both sides of a nominally guide-disjoint split. The split raises no error, reports no warning, and returns a number that looks like success.

With the learner, features and hyperparameters held fixed and only the grouping key changed:

| Metric | Grouped on `sgRNA_seq` | Grouped on `sgRNA_type` |
|---|---|---|
| Pair-level ROC-AUC | 0.925 | 0.762 |
| Pair-level average precision (prevalence 1.26%) | 0.281 | 0.034 |
| Per-guide burden fidelity (Spearman ρ) | 1.000 | 0.018 [−0.80, 0.66] |

A per-guide ρ of exactly 1.000 is itself diagnostic of memorization. Post-correction, the trained oracle carries no information about the off-target burden of a guide it has not seen.

This is an instance of the leakage taxonomy of Kapoor and Narayanan (*Patterns*, 2023), who document leakage affecting at least 294 papers across 17 disciplines; the variant here is non-independence between train and test reached through a grouping key finer than the biological unit. The audit's own authors note that it applies to their earlier generative work as well: a pooled multi-assay corpus partitioned at the (guide, site) pair level, where 99.9% of validation rows carry an sgRNA also present in training, and where correcting the split alone drops validation Pearson *R* from 0.811 to 0.464.

The published deep pair-level models — DeepCRISPR, CRISPR-Net, the Lin and Wong CNN, piCRISPR, CRISPR-DIPOFF — are each reported on their own split, and none examined states a grouping unit coarser than the aligned on-target string. The finding therefore bears on the class rather than describing a defect of one implementation, and the correct reading of published pair-level figures is *not comparable* rather than *refuted*.

```python
import pandas as pd
from sklearn.model_selection import GroupKFold

df = pd.read_csv("circle_seq_whole_dataset.csv")
print(df["sgRNA_seq"].str.replace("-", "", regex=False).nunique())   # 80
print(df["sgRNA_type"].nunique())                                     # 10

# The only defensible grouping for this file.
gkf = GroupKFold(n_splits=5)
for tr, te in gkf.split(X, y, groups=df["sgRNA_type"]):
    ...
```

Three reporting conventions follow and cost nothing: state the grouping column explicitly; report average precision next to AUC at the stated prevalence; report within-guide discrimination as well as pooled, because the pooled figure confounds ranking sites within a guide with ranking guides against each other.

## Free baselines that are not beaten

Once the split is corrected, the comparators that cost nothing to compute are competitive or better. On the leak-free CIRCLE-seq evaluation (584,949 pairs, ten guides, prevalence 1.26%):

| Scorer | Pooled AUC | Pooled AP | Within-guide AUC | Per-guide burden ρ |
|---|---|---|---|---|
| Mismatch count | 0.696 | 0.026 | 0.725 | — |
| MIT/Hsu-Zhang (2013), 20 published weights, no training | 0.783 | 0.040 | 0.800 | 0.915 [0.62, 1.00] |
| Position-substitution logistic (320 features) | 0.747 | 0.030 | 0.799 | 0.539 [−0.06, 0.87] |
| 21-feature mismatch pattern | 0.790 | 0.045 | 0.821 | 0.867 [0.46, 0.99] |
| 181-feature pair oracle (audited) | 0.762 | 0.034 | 0.826 | 0.018 [−0.80, 0.66] |
| Candidate-site count (free) | — | — | — | 0.964 [0.79, 1.00] |
| mm ≤ 3 site count (free) | — | — | — | 0.939 [0.69, 1.00] |

Two conclusions. First, the trained oracle's only advantage is within-guide site ranking — a real advantage, and the regime a triage tool operates in — while its pooled discrimination is below a 2013 position-weight vector. Second, per-guide off-target burden, the quantity a guide-selection pipeline actually consumes, is predicted best by counting enumerated near-match sites, which the alignment step already produces. Burden is to first order an alignment statistic, not a learned one.

The ablation that explains the collapse is the removal of guide-identity channels: a 21-feature model on the mismatch pattern alone attains the best pair-level figures in the table and retains burden fidelity ρ = 0.867, where the 181-feature model with one-hot guide and off-target channels collapses to ρ = 0.018. Identity channels make leakage profitable and leave nothing transferable. They should not appear in any model intended to generalize to unseen guides.

With ten guides every per-guide statistic carries a wide interval and is unstable across fold schemes — the audited oracle's ρ moves between 0.018 and 0.273 depending on whether folds hold out one guide or two. Report the interval.

## What conformal selection can and cannot certify

Conformal selection (Jin and Candès, *JMLR* 2023) converts distribution-free coverage into control of a decision's error rate: applying a Benjamini-Hochberg step to conformal *p*-values bounds the expected fraction of accepted candidates that violate a design constraint (the false acceptance rate, FAR). It wraps an arbitrary predictor without retraining, which makes it attractive as a safety layer over a generative guide designer.

The obstruction is arithmetic, not statistical. A conformal *p*-value computed against a calibration cohort of size *n*<sub>cal</sub> satisfies

$$p_j \ge \frac{1}{n_\text{cal}+1}$$

because its numerator is at least 1. BH at level *q* over *m* candidates rejects the *k*-th smallest only if *p*<sub>(*k*)</sub> ≤ *qk/m*. A non-empty accepted set therefore requires at least

$$k_\text{min} = \left\lceil \frac{m}{q\,(n_\text{cal}+1)} \right\rceil$$

candidates attaining the minimal *p*-value, and certifying a *single* candidate (*k* = 1) requires

$$n_\text{cal} \ge m/q - 1 .$$

The calibration cohort must grow linearly in the candidate pool and inversely in the tolerated error rate. In off-target biology the calibration unit is an experimentally validated guide. CIRCLE-seq supplies ten. Certifying one guide from a generated pool of 2,000 at *q* = 0.10 requires 19,999. Pooling every public source — GUIDE-seq (22 guides), SITE-Seq (9), Digenome-seq, DISCOVER-seq, CHANGE-seq, each reporting validated cleavage for at most a few tens of guides — still leaves the cohort two orders of magnitude short.

Applied to the ten-guide cohort at the real-guide level with a pre-registered absolute tolerance, the accepted set is empty in at least 96.7% of calibration/test splits at every tolerance and at both *q* ∈ {0.10, 0.20}, with mean power below 0.04. With *n*<sub>cal</sub> ≤ 7 the smallest attainable *p*-value is ≥ 0.125 while BH requires *p*<sub>(*k*)</sub> ≤ *qk/m*. No appeal to oracle quality is needed.

```python
import numpy as np

def conformal_pvalues(cal_scores: np.ndarray, test_scores: np.ndarray) -> np.ndarray:
    """One-sided conformal p-values; lower score = safer. Ties broken conservatively."""
    n = cal_scores.size
    return np.array([(1 + np.sum(cal_scores <= s)) / (n + 1) for s in test_scores])

def bh_select(p: np.ndarray, q: float) -> np.ndarray:
    m = p.size
    order = np.argsort(p)
    thresh = q * (np.arange(1, m + 1)) / m
    passing = np.where(p[order] <= thresh)[0]
    if passing.size == 0:
        return np.array([], dtype=int)
    return order[: passing.max() + 1]

def min_cohort_for_one(m: int, q: float) -> int:
    """Validated calibration guides needed to certify a single candidate."""
    return int(np.ceil(m / q - 1))

assert min_cohort_for_one(2000, 0.10) == 19999
```

A design sweep over cohort size and oracle fidelity ρ, anchored on the measured per-guide burden distribution, puts numbers on what would be needed. At *q* = 0.10, mean power reaches 0.5 only at ρ ≈ 0.99 and *n* ≈ 200 validated guides; at the fidelity of the best *free* predictor (ρ ≈ 0.95) power is 0.21 even at *n* = 400; at the measured fidelity of the trained oracle (ρ = 0.018) it is zero everywhere. At the more permissive *q* = 0.20, *n* ≈ 80 suffices when ρ ≈ 0.99. These are simulations from a measured distribution rather than data, but the feasibility bound itself is an identity.

A second, independent obstacle appears in an end-to-end loop. Generating 2,000 novel spacers, enumerating their off-target sites by exhaustive PAM scan on chr22, scoring every site with a CIRCLE-trained per-site oracle and certifying against the ten validated guides: the loop runs and the accepted set is empty. Beyond the cohort bound, the calibration cohort's truth is a genome-wide validated count while the candidates' scores come from a chr22-restricted scan, and the public file carries no site coordinates with which to put both on one footprint. Exchangeability between calibration and candidate pairs, not oracle quality, blocks the loop.

### The certificate's value, measured at matched yield

Conformal selection is usually defended against a calibration-tuned threshold, which is reported to violate the target error rate on a large fraction of deployments. That gap reproduces — and it is a yield gap. At its own operating point the tuned threshold accepts roughly twice as much and violates FAR ≤ *q* on 37-47% of splits; constrained to accept exactly what conformal selection accepted, its FAR is 0.001, identical to conformal's, and its violation rate falls to 0.01. The certificate does not make a given accepted set safer. It selects a conservative operating point automatically and with a finite-sample justification — a real benefit, and a much narrower one than usually claimed.

A corollary for practice: reporting realized yield alongside the error rate is not optional. An empty or near-empty accepted set satisfies every FAR bound trivially.

## What survives

The guarantees are sound. In-distribution split-conformal coverage behaves as the theory predicts — 0.899 [0.896, 0.901] on 55,603 wild-type efficacy measurements at nominal 0.90 — and FAR control held wherever it was examined. The fail-safe behaviour of an empty accepted set is preferable to an uncontrolled one.

What does not survive is the claim that a validated oracle plus conformal selection currently delivers useful off-target safety selection, and the claim that conformalization is needed to repair standard uncertainty quantification. On that second claim: forming a deep-ensemble interval as μ̂ ± z·sd(member means) uses only the epistemic spread and omits the predictive-noise term, giving coverage 0.024 at nominal 0.90 — a number forced by arithmetic, not by the method. Implemented as their source papers specify, Gaussian-NLL deep ensembles cover at 0.911 and MC-dropout with the observation-noise term at 0.919, against split conformal's 0.903. Conformal needs no distributional assumption and gives competitive width; it does not repair a broken competitor (Ch. 475).

The realistic near-term deployment of conformal selection in this field is triage of a short shortlist — about a hundred validated guides for a ten-candidate shortlist at *q* = 0.10 — not the filtering of large generated libraries, which is how it is usually proposed.

## The transferable lesson

Three rules, stated so they survive outside this dataset.

1. **Distribution-free does not mean data-free.** A finite-sample certificate consumes validated calibration units, and the requirement scales with the size of the pool being filtered. Compute the feasibility bound before designing the pipeline.
2. **Group on the biological unit, and check what the file encodes.** The row is not the independent unit in this domain; the guide is, and public corpora contain three orders of magnitude fewer guides than rows. The grouped-shift conventions of WILDS (Koh et al., 2021) are the closest existing template.
3. **Compare against what is free.** An aggregate model should be asked to beat the enumerated near-match count, and a per-site model to beat MIT/Hsu-Zhang and CFD, before it is described as validated.
