# Chapter 121 - Variant Effect Prediction

- [The task and its three regimes](#the-task-and-its-three-regimes)
- [Coding versus non-coding](#coding-versus-non-coding)
- [Zero-shot likelihood scoring](#zero-shot-likelihood-scoring)
- [Supervised probes on foundation-model embeddings](#supervised-probes-on-foundation-model-embeddings)
- [Calibration for clinical use](#calibration-for-clinical-use)
- [Integration](#integration)

## The task and its three regimes

A variant is a difference between an observed genome and a reference: a substitution, small insertion or deletion, or larger structural change (Ch. 38-45). Variant effect prediction asks what that difference does. "Does" has at least three distinct meanings, and conflating them is the most common error in reading this literature.

**Molecular effect.** Does the variant change a measurable quantity — protein stability, splicing efficiency, chromatin accessibility, transcript abundance? This is a regression problem against assay data, and it is the only one of the three that a model can be trained on at scale.

**Functional effect.** Does the variant abolish, reduce or alter the function of the gene product? Deep mutational scanning (Ch. 135) measures a proxy for this under one selection condition.

**Clinical effect.** Does carrying the variant cause disease, in whom, with what penetrance? This depends on molecular effect, gene dosage sensitivity, modifier background, environment, and the definition of the disease. No sequence model predicts it; models predict molecular effect and clinical pipelines use that as one line of evidence (Ch. 48).

The mapping between regimes is lossy in both directions. A variant with a large molecular effect in a gene with no dosage sensitivity has no clinical effect. A variant with a small molecular effect in a haploinsufficient gene can be fully penetrant.

## Coding versus non-coding

The two classes are different problems and are served by different models.

**Coding variants** change the protein sequence. The constraint signal is amino-acid-level conservation across homologs, structural context, and biophysics. The best predictors are protein-centric: AlphaMissense (Cheng et al., *Science* 2023), built on AlphaFold with protein language modelling and fine-tuned on population frequency labels (variants common in humans and closely related primates treated as benign, never-observed variants as pathogenic), reports auROC above 0.9 on ClinVar and the highest mean Spearman correlation — near 0.5 — against experimental assays across 25 proteins, without training on either benchmark. Its catalogue covers all 71 million possible human missense variants, classifying 89% at a threshold yielding 90% precision on known disease variants: 57% likely benign, 32% likely pathogenic, 11% uncertain. ESM-1b zero-shot likelihoods and GPN-MSA are the other strong baselines in this class.

Two cautions attach to the AlphaMissense construction. Its labels are population frequency, so it is trained to predict "is this variant observed in healthy populations", which correlates with but is not identical to pathogenicity — a variant can be absent from gnomAD because it is deleterious or because it is simply rare. And the 89% classification rate is a function of the threshold, not of knowledge; at 90% precision, 11% of variants fall in the uncertain band, and the fraction of ClinVar missense variants reported as uncertain clinical significance remains about 90% in practice, because clinical classification requires evidence that a computational score cannot by itself supply.

**Non-coding variants** are the majority of the genome and of GWAS associations and have no protein to reason about. The mechanism is regulatory: a variant alters a transcription factor binding site, a splice signal, a polyadenylation site, chromatin state, or a long-range contact. The constraint signal is weaker, the relevant context is longer, and the cell type matters. This is the regime where track predictors (Ch. 120) and long-context gLMs (Ch. 119) are the only options, and where their eQTL and splicing numbers — AlphaGenome's eQTL sign auROC 0.80 and 41% GTEx recovery at 90% sign accuracy — are the state of the art.

**Synonymous variants** sit awkwardly between. The protein is unchanged, so a classifier separating pathogenic from benign synonymous variants is reading something else: splicing disruption, codon usage and translation efficiency, mRNA structure and stability, or an overlapping regulatory element. Benchmarks on this class must separate gene-level context (which gene the variant is in) and exon position from the variant-specific component, or a classifier that has merely learned which genes are disease genes will appear to be predicting variant effects.

## Zero-shot likelihood scoring

The cheapest method requires no labels: score the reference and the alternate under a pretrained generative model and take the difference (Ch. 116). It applies to any variant class the model's context covers, including classes with no training labels at all.

Its limits are structural. The model estimates evolutionary likelihood, which conflates every reason a sequence might be rare — deleteriousness, mutational bias, GC content, repeat context, recent mutation. It has no notion of cell type or developmental stage. It cannot distinguish loss of function from gain of function, since both reduce likelihood. And it is unsigned with respect to direction of effect on expression, which is exactly the quantity an eQTL benchmark asks for.

Empirically, zero-shot scoring from a nucleotide model loses to specialists inside their domains: Evo 2 ranks fourth and fifth on ClinVar coding SNVs behind AlphaMissense, ESM-1b and GPN-MSA (Ch. 119). It wins where no specialist exists — non-SNV variants, deep intronic variants, non-coding variants outside assayed cell types.

## Supervised probes on foundation-model embeddings

The middle path between zero-shot scoring and training a model from scratch is to fit a small supervised head on a frozen foundation model's hidden states. This is the dominant practical pattern, for three reasons: it needs $10^3$-$10^5$ labels rather than $10^6$; it beats zero-shot likelihood substantially when any labels exist (Evo 2 embeddings plus a supervised classifier reach BRCA1 AUROC 0.94-0.95 against markedly weaker zero-shot scores); and it is cheap enough to refit per gene, per assay or per cell type.

The Evo Variant Effect Explorer (EVEE; Pearce et al., bioRxiv 10.64898/2026.04.10.717844) is the developed form of this idea. A covariance-based probe captures second-order structure in Evo 2 7B embeddings to predict pathogenicity across variant types and functional consequences, and a complementary panel of disruption probes, each trained on existing genomic annotations, detects *which* genomic property a variant disrupts. A language model then combines the categorised disruption evidence with the variant's genomic context to produce variant-specific mechanistic hypotheses. Released scores, disruption profiles and interpretations cover 4.2 million ClinVar variants; the authors report that pathogenicity predictions correlate with experimental variant-function measures, clinical penetrance and biobank disease associations, and that the probe matches or exceeds specialised predictors within their domains.

The design point worth extracting is the separation of "how damaging" from "damaging to what". A single pathogenicity score is unactionable in a clinical setting, where the question is which functional evidence code applies; a panel of annotation-trained probes converts an opaque embedding into a structured claim that a downstream process can check.

A minimal version of the same pattern:

```python
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

@torch.no_grad()
def variant_features(model, tokenizer, ref_win, alt_win, layer, device="cuda"):
    """Concatenate reference, alternate and difference embeddings at the variant."""
    feats = []
    for s in (ref_win, alt_win):
        ids = tokenizer(s, return_tensors="pt").input_ids.to(device)
        h = model(ids, output_hidden_states=True).hidden_states[layer][0]
        c = h.shape[0] // 2                       # variant is window-centred
        feats.append(h[c - 8:c + 8].mean(0).float().cpu().numpy())
    return np.concatenate([feats[0], feats[1], feats[1] - feats[0]])

def fit_probe(X, y, genes):
    """Gene-grouped CV: a probe split at random learns which genes are disease genes."""
    clf = LogisticRegression(C=0.1, max_iter=5000)
    cv = GroupKFold(n_splits=5)
    aucs = []
    for tr, te in cv.split(X, y, groups=genes):
        clf.fit(X[tr], y[tr])
        from sklearn.metrics import roc_auc_score
        aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
    return clf.fit(X, y), float(np.mean(aucs)), float(np.std(aucs))
```

The `GroupKFold` on gene is not optional. ClinVar pathogenic variants cluster in a few hundred well-studied genes and benign variants are spread across the genome, so a random split lets the probe reach high AUROC by recognising gene identity from the embedding — which it can do easily, since the embedding encodes sequence context. The resulting score is useless on a novel gene. Grouped splitting by gene, and ideally by protein family, is the minimum (Ch. 14); family-aware conformal prediction (ProtCOVER, bioRxiv 10.64898/2026.11.13.766406) extends this to calibrated uncertainty on unseen families.

Frozen representations are also not uniformly accessible (arXiv:2608.05329): the information a probe can extract depends on the readout's capacity and on which layer is used, and a linear probe failing does not establish that the information is absent. Conversely, on the design-oriented BEND 2.0 tasks, linear readouts fitted to frozen representations match or exceed models' own native outputs, and transfer across assays and genes — so the native zero-shot score is not the model's best available answer.

## Calibration for clinical use

Under the ACMG/AMP framework (Ch. 48), a computational predictor supplies the PP3 (supporting pathogenic) and BP4 (supporting benign) evidence codes, with strength tiers assigned by calibrating the score against a labelled set to a target likelihood ratio. A raw score is not evidence; a calibrated threshold with a stated strength is.

Three findings from the calibration literature constrain how far such a threshold travels.

A threshold calibrated for one variant class does not transfer to another: calibrations of CADD v1.7 and AlphaGenome differ across variant classes, model versions and the reference data used (bioRxiv 10.64898/2026.10.31.763309), so a published cutoff is valid only under the conditions of its calibration. The AlphaGenome Variant Impact score requires separate calibration for missense and for each non-coding class, as does SpliceAI2 (bioRxiv 10.64898/2026.10.21.760715). Predictor performance varies by ancestry, because the population-frequency features and training labels underpinning several predictors derive from cohorts with uneven ancestry representation, so a threshold calibrated on one population mis-states evidence strength in another. And gene- and domain-aware calibration measurably increases clinical utility (bioRxiv 10.64898/2026.02.17.706269) over a single global threshold, because the relationship between score and pathogenicity depends on the gene's mechanism and dosage sensitivity.

A further methodological trap: predictors leave different variants unscored (bioRxiv 10.64898/2026.11.23.768553), so reported accuracies often rest on different variant sets and a head-to-head comparison can be decided by variants one of the predictors never scored. Any comparison must report coverage alongside accuracy, and restrict to the intersection where a like-for-like claim is intended.

```python
def lr_plus(scores_path, scores_benign, threshold):
    """Positive likelihood ratio at a threshold: the quantity ACMG tiers are set from."""
    tpr = (scores_path  >= threshold).mean()
    fpr = (scores_benign >= threshold).mean()
    return tpr / max(fpr, 1e-9)

# ACMG/AMP strength tiers correspond to approximate LR+ bands (Tavtigian et al. formulation):
#   supporting ~2.08, moderate ~4.33, strong ~18.7, very strong ~350
def acmg_strength(lr: float) -> str:
    for cut, name in ((350, "very_strong"), (18.7, "strong"),
                      (4.33, "moderate"), (2.08, "supporting")):
        if lr >= cut:
            return name
    return "indeterminate"
```

## Integration

A production variant interpretation pipeline does not pick one model. It routes by variant class, applies the calibrated predictor for that class, and combines with orthogonal evidence:

| Variant class | Primary model | Orthogonal evidence |
|---|---|---|
| Missense | AlphaMissense, ESM-1b, GPN-MSA | DMS where available (Ch. 135), structure (Ch. 129) |
| Synonymous | AlphaGenome / SpliceAI2 splice heads | Codon usage, MPRA (Ch. 148) |
| Canonical splice | SpliceAI, Pangolin, AlphaGenome | RNA-seq from patient tissue |
| Deep intronic | AlphaGenome, Evo 2 | Minigene assay |
| Promoter/enhancer | AlphaGenome, Borzoi | eQTL, MPRA, ATAC in the relevant cell type |
| Structural | Assembly-based callers (Ch. 42) | Breakpoint annotation, dosage sensitivity |

The orthogonal column is what distinguishes interpretation from scoring. Every model in the primary column was trained on data correlated with the labels in the benchmarks used to evaluate it, and the audit literature in Ch. 122 documents how far that correlation can carry a model that has learned little about variant biology.
