# Chapter 498 - Synthetic Data and Governance

- [Generative models of genomes and health records](#generative-models-of-genomes-and-health-records)
- [Measuring leakage](#measuring-leakage)
- [Consent](#consent)
- [Cross-border transfer and legal de-identification](#cross-border-transfer-and-legal-de-identification)

Synthetic data promises an escape from the dilemma of Ch. 493: train a generative model on protected records, release samples instead of the records, and let anyone analyse them. The promise holds only to the degree that the samples do not carry the training individuals, and that degree is measurable. It is almost never measured.

## Generative models of genomes and health records

Genotype generation is sequence modelling over correlated discrete states. The practical requirement is to reproduce linkage disequilibrium, allele frequency spectra and population structure, because a synthetic cohort that fails any of these is useless for the analyses people want to run on it. The model families in use are GANs and VAEs over genotype matrices, autoregressive and HMM-style models over SNP sequences, and diffusion models over continuous embeddings of genotype blocks. Differentially private variants exist: DP-SNP-TIHMM trains a time-inhomogeneous hidden Markov model over SNP sequences under a stated budget and samples GWAS datasets from it (arXiv:2510.05777), which gets the local correlation structure right because the model, not the per-SNP output, is what the noise protects.

Synthetic electronic health records and synthetic single-cell expression are the other two heavily worked cases. For expression data the targets are the mean-variance relationship, the zero-inflation pattern, cell-type composition and the batch structure; several of these are exactly the quantities that make an individual's profile distinctive.

Utility is evaluated by whether downstream analyses agree with the real data: do the same variants reach significance, does the same cell-type clustering appear, does a classifier trained on synthetic data perform on real test data. The standard result is that first-order statistics transfer well and higher-order structure transfers poorly, so synthetic genomic data supports pipeline development, teaching and power calculation, and does not support discovery.

## Measuring leakage

A generative model fit to $n$ individuals can in the limit memorize them, and the attacks of Ch. 494 apply directly to its samples. Three measurements are needed, and the first two are frequently reported in place of the third.

**Nearest-neighbour distance.** For each synthetic record, the distance to its closest real record, compared against the distance from a held-out real record to its closest training record. If synthetic records sit systematically closer to training records than held-out real records do, the model has copied. This is a necessary check and a weak one: a model can leak membership without producing near-duplicates.

**Attribute disclosure.** Given some attributes of a target, how well does the synthetic set predict the rest, compared with a baseline trained on an independent cohort. This measures what an adversary learns about a person who may or may not be in the training data.

**Membership inference.** The actual privacy question: can an adversary distinguish training members from non-members given the synthetic data. This is the measurement that matters and the one that fails most often. Attacks on synthetic genomic data have been evaluated repeatedly with consistent conclusions: utility and privacy trade off, and configurations achieving usable utility retain measurable membership signal (arXiv:2102.03314). For synthetic single-cell data, membership inference succeeds against standard generators (bioRxiv 10.64898/2026.01.22.701160), and a unified weighted-distance framework for *no-box* membership inference — the adversary having neither model access nor shadow-model training, only the synthetic release — audits synthetic gene expression data under the weakest realistic adversary and still finds signal (arXiv:2610.04060, Emory). Biologically informed attacks exploiting LD outperform generic ones against generative genomic models (arXiv:2511.07503).

```python
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score

def nn_distance_audit(synthetic, train_real, holdout_real):
    """Compare synthetic-to-train distances against holdout-to-train distances.
    ratio < 1 means synthetic records sit closer to training data than genuine
    non-members do: direct evidence of copying."""
    nn = NearestNeighbors(n_neighbors=1).fit(train_real)
    d_syn = nn.kneighbors(synthetic)[0].ravel()
    d_out = nn.kneighbors(holdout_real)[0].ravel()
    return {"median_synthetic": float(np.median(d_syn)),
            "median_holdout": float(np.median(d_out)),
            "ratio": float(np.median(d_syn) / np.median(d_out))}

def no_box_membership_auc(synthetic, members, non_members, weights=None):
    """No-box MIA: score each candidate by weighted distance to its nearest
    synthetic record, then measure how well that separates members from
    non-members. AUC near 0.5 is the only acceptable result; anything above
    is a quantified leak, and it must be reported with the release.

    `weights` should upweight rare variants, which carry most of the signal.
    """
    w = np.ones(synthetic.shape[1]) if weights is None else np.asarray(weights)
    def score(X):
        d = np.sqrt((((X[:, None, :] - synthetic[None, :, :]) ** 2) * w).sum(-1))
        return -d.min(axis=1)                      # closer to synthetic => member
    y = np.r_[np.ones(len(members)), np.zeros(len(non_members))]
    s = np.r_[score(np.asarray(members)), score(np.asarray(non_members))]
    return float(roc_auc_score(y, s))

def rare_variant_weights(allele_freq, floor=1e-4):
    """Rarity weighting. A singleton shared between a synthetic record and a
    training record is near-conclusive; a common variant is uninformative."""
    f = np.clip(np.asarray(allele_freq, float), floor, 1 - floor)
    return 1.0 / (2 * f * (1 - f))
```

The honest position is that a synthetic genomic dataset is privacy-preserving only if it was generated under a differential privacy guarantee, or if membership inference has been measured against it at near-chance AUC under a realistic adversary. Without one of those, "synthetic" describes how the data was produced, not what it protects. The common governance error is to classify synthetic data as non-personal by definition and release it outside the controls that applied to its source, which inverts the burden of proof.

## Consent

The classical model — specific, informed, one-time consent to a defined protocol — fits a single study and fits genomic data reuse badly, because reuse is the point. Three alternatives are in use.

**Broad consent** permits unspecified future research within stated limits, typically with oversight by a research ethics committee or data access committee that substitutes for the participant's judgement on each use. It is the dominant biobank model and the basis of UK Biobank, All of Us and most national cohorts. Its weakness is that the participant cannot be informed of what they consented to, which is the coherence problem of Ch. 493 in legal form.

**Dynamic consent** replaces the one-time form with an ongoing interface: participants see which studies have used their data, set preferences by research category, and revoke or extend permission over time. It addresses the information asymmetry directly, and the deployed systems report meaningful participant engagement. Its costs are real — infrastructure, the risk of selection bias as consent is differentially withdrawn across studies, and the practical impossibility of unwinding a completed analysis or a published summary statistic when consent is revoked.

**Opt-out and public-interest bases.** Several jurisdictions permit secondary use of health data under a legal basis other than consent, with safeguards. This is the structure the European Health Data Space takes.

Withdrawal is the hard case. Removing a participant's records from a repository does not remove their contribution to published summary statistics, trained models, or synthetic data generated from a cohort including them. A revocation right that is honoured for storage and not for derived artefacts is a partial right, and no major platform currently retrains models on withdrawal.

## Cross-border transfer and legal de-identification

Legal regimes classify genomic data in ways that do not match the technical facts of Ch. 493.

**HIPAA** in the United States permits de-identification either by Safe Harbor — removing eighteen enumerated identifier categories, none of which is the genomic sequence — or by Expert Determination that re-identification risk is "very small". Safe Harbor is, as applied to genomic data, not a privacy control at all; Expert Determination can reach the right answer but has no quantitative standard. **GINA** (2008) prohibits genetic discrimination in employment and health insurance, and does not cover life, disability or long-term care insurance, which is the gap most often misunderstood by participants weighing a consent decision.

**GDPR** treats genetic data as a special category under Article 9, requiring an Article 9 condition in addition to an Article 6 lawful basis. Recital 26's pseudonymisation/anonymisation distinction turns on whether re-identification is reasonably likely by any means — a test genomic data generally fails, so genomic data remains personal data under GDPR almost regardless of processing. Transfers out of the EEA require an adequacy decision or appropriate safeguards; the invalidation of Privacy Shield in *Schrems II* and its replacement by the EU–US Data Privacy Framework in 2023 is the recent history, and the recurring lesson is that a transfer mechanism can be invalidated after data has moved, which for genomic data is irreversible.

**The European Health Data Space** (published in the Official Journal 5 March 2025, in force 26 March 2025) builds a secondary-use regime around health data access bodies that issue permits, with processing confined to secure environments and results released only in aggregate form. Secondary-use rules apply from March 2029 for most categories, with genomic data among the remaining categories from March 2031. Its architecture is data visiting (Ch. 497) made statutory: it assumes the data cannot be de-identified and controls the computation instead, which is the correct technical premise.

The gap between regimes and reality has a specific shape. The regimes are built around a predicate — "is this data identifiable?" — that for genomic data always evaluates to yes, so the regimes either over-restrict by treating all genomic processing as high-risk, or under-restrict by accepting a de-identification standard that does not apply. The regimes that work in practice are the ones that abandon the predicate: controlled access, secure processing environments, permit-based secondary use, and output checking. Synthetic data belongs in that framework as a derived artefact whose disclosure must be measured before release, not as an exit from it.
