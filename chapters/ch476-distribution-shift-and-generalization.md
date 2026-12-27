# Chapter 476 - Distribution Shift and Generalization

- [The taxonomy, by what changes](#the-taxonomy-by-what-changes)
- [The shifts that recur in this book, with measured magnitudes](#the-shifts-that-recur-in-this-book-with-measured-magnitudes)
- [Remedies, matched to kind](#remedies-matched-to-kind)
- [Out-of-distribution detection](#out-of-distribution-detection)
- [The practical limits of extrapolation in sequence space](#the-practical-limits-of-extrapolation-in-sequence-space)
- [What to state](#what-to-state)

Every model in this book is deployed somewhere other than where it was trained. The shifts are named and recurrent — another species, another cell type, another assay, another laboratory, another region of sequence space — and their magnitudes are measured. This chapter organizes them by *kind*, because the kind determines which remedy applies and most proposed remedies address only one.

## The taxonomy, by what changes

Writing the joint as P(X, Y) = P(Y | X) P(X):

**Covariate shift.** P(X) changes, P(Y | X) does not. Importance weighting by the density ratio is valid, and the ratio must be estimable — which requires the supports to overlap.

**Concept shift.** P(Y | X) changes. No reweighting of inputs helps, because the inputs are not what changed. The only remedies are in-domain labels or a model of how the mechanism differs.

**Label shift.** P(Y) changes, P(X | Y) does not. Arises when prevalence differs between training and deployment — a classifier trained at 1.26% positive rate applied where the rate is 10%. Correctable by prior adjustment.

**Open-set shift.** The deployment distribution contains classes or regimes absent from training. Detection, not correction.

The distinction between the first two is where most published remedies go wrong, and the CRISPR nuclease panel is the clean demonstration: eSpCas9 and SpCas9-HF1 share 93.7% and 95.4% of their guide sets with the wild-type calibration data, a sequence-disjoint domain classifier reports chance discrimination (AUC 0.506), and yet a wild-type-calibrated predictor's coverage collapses to 0.182 and 0.509 at nominal 0.90. Matched inputs, shifted labels: concept shift, and covariate reweighting reduces to the identity (Ch. 475). A paper proposing domain adaptation for this would report no gain and conclude the method failed, when the diagnosis was wrong.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

def diagnose_shift(X_src, y_src, X_tgt, y_tgt, groups_src=None, groups_tgt=None):
    """Distinguish covariate from concept shift before choosing a remedy.

    A domain classifier near chance with degraded performance is concept shift;
    a discriminating classifier is covariate shift. The classifier must be
    fitted on a *unit-disjoint* split, or duplicated sequences make any two
    domains look distinguishable.
    """
    X = np.vstack([X_src, X_tgt])
    d = np.r_[np.zeros(len(X_src)), np.ones(len(X_tgt))]
    g = np.r_[groups_src if groups_src is not None else np.arange(len(X_src)),
              (groups_tgt if groups_tgt is not None else np.arange(len(X_tgt)))
              + 10 ** 6]
    aucs = []
    for tr, te in GroupKFold(5).split(X, d, g):
        clf = LogisticRegression(max_iter=2000).fit(X[tr], d[tr])
        p = clf.predict_proba(X[te])[:, 1]
        from sklearn.metrics import roc_auc_score
        aucs.append(roc_auc_score(d[te], p))
    auc = float(np.mean(aucs))
    overlap = len(set(map(tuple, X_src.round(6))) & set(map(tuple, X_tgt.round(6))))
    return {"domain_auc": auc,
            "input_overlap_fraction": overlap / max(len(X_tgt), 1),
            "diagnosis": ("covariate shift" if auc > 0.75 else
                          "concept shift (inputs matched)" if auc < 0.6 else
                          "mixed or weak shift"),
            "reweighting_applicable": auc > 0.75}
```

## The shifts that recur in this book, with measured magnitudes

**Species transfer.** Mouse to primate. The Ly6a case (Ch. 432) is the canonical failure: capsids selected for blood-brain-barrier crossing in mouse act through a receptor primates lack, and provide no CNS advantage in non-human primates. The canonical success is the Fit4Function liver work (Ch. 431), where models trained on mouse and human-cell data transferred to macaque. The difference is whether the mechanism is conserved, which is knowable in advance from the receptor rather than from the model.

**Cell-type transfer.** Immortalized line to primary cell, and between primary cell types. Editing efficiency, perturbation response and regulatory activity all shift. In the CRISPR efficacy panel, cell-line transfer gave coverage 0.085-0.133 at nominal 0.90, with domain AUC 0.85-0.94 — genuine covariate shift, unlike the nuclease panels.

**Assay and platform transfer.** Cell-free to in-cell off-target nomination (Ch. 422); one sequencing platform to another; one plate reader to another (Ch. 469). The calibration remedy applies here specifically: absolute units make measurements poolable where instrument units do not.

**Sequence-space extrapolation.** A model fitted on measured variants applied to designs far from them (Ch. 456). The limit is informational rather than methodological.

**Temporal shift.** A model trained on data up to a date, applied later. In this field the dominant temporal effect is that reference assemblies, annotations and nomenclature change, so a model's inputs mean something different (Ch. 472).

## Remedies, matched to kind

**For covariate shift:** importance weighting with an estimated density ratio, and the weighted-quantile constructions that extend conformal validity. Requires support overlap; with none, the weights are unbounded and the correction is unstable.

**For concept shift:** in-domain labels. Fifty are enough to restore conformal coverage in every panel measured (Ch. 475), which is a plate. Fine-tuning on a small in-domain set, or fitting a per-domain affine correction on top of a shared latent (Ch. 422's hierarchical model), are the model-level versions.

**For label shift:** prior adjustment, using an estimate of the deployment prevalence.

**For open-set shift:** detection and abstention. The model declines rather than extrapolating.

**Architectural, for species:** build the invariance in, as Universal Cell Embeddings does by representing genes through protein-language-model embeddings of their products so that an unseen species' genes have representations (Ch. 437). This is the only remedy that works with zero target-domain labels, and it works by having solved the correspondence problem rather than by adapting.

```python
def affine_domain_correction(pred_src, y_tgt_small, pred_tgt_small):
    """Fit a per-domain affine map on a handful of in-domain labels.

    Under concept shift the ranking often transfers while the scale does not,
    which an affine correction fixes with far fewer labels than refitting.
    Report the ranking correlation too: if that has also collapsed, no
    rescaling helps and the model must be refitted.
    """
    import numpy as np
    A = np.c_[pred_tgt_small, np.ones(len(pred_tgt_small))]
    coef, *_ = np.linalg.lstsq(A, y_tgt_small, rcond=None)
    rho = float(np.corrcoef(np.argsort(np.argsort(pred_tgt_small)),
                            np.argsort(np.argsort(y_tgt_small)))[0, 1])
    return {"slope": float(coef[0]), "intercept": float(coef[1]),
            "ranking_preserved_spearman": rho,
            "rescaling_sufficient": rho > 0.5,
            "apply": lambda p: coef[0] * p + coef[1]}
```

## Out-of-distribution detection

Flagging an input as outside the training distribution is more useful than predicting on it confidently, and in sequence space the detectors that work are domain-specific rather than generic.

**Distance to the training set.** Minimum Hamming distance, minimum sequence identity, or minimum embedding distance. Interpretable, and it is the quantity a trust region already computes (Ch. 454).

**Density under a sequence prior.** Likelihood under a protein or genomic language model. Detects chemically implausible designs, which distance does not.

**Ensemble disagreement.** High epistemic variance (Ch. 475), with members differing by data split rather than by seed.

**Coverage of the relevant covariates.** For a cell-type-conditioned model, whether the target cell type's chromatin tracks exist; for an assay-conditioned model, whether the assay is in the training set. This is checked by looking rather than by computing and is the most common silent extrapolation.

```python
def ood_flags(query_seq, train_seqs, plm_logprob, ensemble_preds,
              identity_floor=0.4, logprob_percentile=5.0):
    """Several independent detectors; disagreement among them is informative."""
    import numpy as np
    def identity(a, b):
        n = min(len(a), len(b))
        return sum(x == y for x, y in zip(a[:n], b[:n])) / n
    max_id = max(identity(query_seq, t) for t in train_seqs)
    lp = plm_logprob(query_seq)
    floor = np.percentile([plm_logprob(t) for t in train_seqs], logprob_percentile)
    return {"max_identity_to_train": max_id,
            "below_identity_floor": max_id < identity_floor,
            "plm_logprob": lp, "below_prior_floor": lp < floor,
            "ensemble_sd": float(np.std(ensemble_preds)),
            "any_flag": (max_id < identity_floor) or (lp < floor)}
```

## The practical limits of extrapolation in sequence space

Three statements with measured support.

**Within a few mutations of measured sequences, models interpolate well.** Single- and double-mutant prediction from a single-mutant scan is reliable; this is the regime directed evolution operates in and why it works (Ch. 458).

**Beyond that, performance degrades with distance and the degradation is measurable.** Stratifying held-out performance by distance to the nearest training sequence is the diagnostic, it is cheap, and it is the single most useful plot in a model paper that claims generalization.

**Far from any measured sequence, a prediction is a hypothesis.** No method converts absence of evidence into prediction, and the appropriate output is an OOD flag with a proposal to measure.

```python
def performance_vs_distance(model, test_seqs, test_y, train_seqs, bins=(0, 1, 2, 4, 8, 16)):
    """Held-out performance stratified by distance to the training set.

    The plot that substantiates or refutes a generalisation claim, and the one
    most often absent from papers that make one.
    """
    import numpy as np
    def min_dist(s):
        return min(sum(a != b for a, b in zip(s, t)) for t in train_seqs)
    d = np.array([min_dist(s) for s in test_seqs])
    pred = model.predict(test_seqs)
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (d >= lo) & (d < hi)
        if m.sum() < 10:
            continue
        out.append({"distance": f"[{lo},{hi})", "n": int(m.sum()),
                    "spearman": float(np.corrcoef(
                        np.argsort(np.argsort(pred[m])),
                        np.argsort(np.argsort(test_y[m])))[0, 1])})
    return out
```

## What to state

A generalization claim is interpretable when it names the shift by kind, reports performance in the target domain rather than in the source, gives the number of in-domain labels used for any correction, and shows performance stratified by distance or by domain. A claim of "generalizes to new cell types" supported by held-out performance within one cell type is not a claim about cell types, and that substitution is the commonest form the error takes.
