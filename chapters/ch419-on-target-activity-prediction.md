# Chapter 419 - On-Target Activity Prediction

- [Label sources, which determine everything downstream](#label-sources-which-determine-everything-downstream)
- [From rules to CNNs](#from-rules-to-cnns)
- [Multi-modal models: sequence plus chromatin](#multi-modal-models-sequence-plus-chromatin)
- [Interpretability and per-nucleotide attribution](#interpretability-and-per-nucleotide-attribution)
- [What the ceiling is, and why](#what-the-ceiling-is-and-why)

The task: given a spacer and its genomic context, predict the fraction of alleles that carry an indel after editing. The label is a frequency between 0 and 1 (often rescaled to 0-100), measured by amplicon sequencing or by survival in a library screen, and it confounds the first three factors of the mechanism decomposition in Ch. 418. The field has run this task for a decade; the models have changed and the measured ceiling has not moved much.

## Label sources, which determine everything downstream

Three experimental designs produce on-target labels, and they are not interchangeable.

**Integrated synthetic target libraries.** A library of oligonucleotides, each containing a spacer and its cognate target, is integrated at a single genomic locus (usually lentivirally, one copy per cell). The guide and the target are read out from the same amplicon, so tens of thousands of guide-target pairs are measured in one experiment at matched chromatin. DeepSpCas9 (Kim et al., *Science Advances* 2019) and the DeepHF panel (Wang et al., *Nature Communications* 2019, 55,603 wild-type SpCas9 guides plus matched panels for eSpCas9, SpCas9-HF1, Sniper-Cas9, xCas9 and SpCas9-NG across HeLa, HCT116 and HL-60) are of this type. The design controls for locus, which is the point, and also removes it as a variable, which is the limitation: a model trained on these data learns the *intrinsic* sequence preference and knows nothing about accessibility.

**Endogenous-locus panels.** Hundreds to a few thousand guides measured at their native sites. These carry the chromatin signal but are small and heterogeneous across labs. CRISPRon (Xiang et al., *Nature Communications* 2021) integrates such data with a thermodynamic feature and reports gains over sequence-only predecessors.

**Pooled dropout/enrichment screens.** Log-fold change of guide abundance under selection. The label is *phenotype*, not editing, so it folds gene essentiality into guide activity; using it as an activity label requires modelling the gene effect as a random intercept. Azimuth/Rule Set 2 (Doench et al., 2016) was fitted this way, with gene-level normalization.

Any model combining these sources without a hierarchical or multi-task formulation is fitting assay identity as much as guide quality (Ch. 15). A pooled correlation that exceeds the within-assay correlation of every constituent assay is diagnostic of this, not of a result.

## From rules to CNNs

The rule-based era — GC content in a 30-50% window, avoid poly-T (a Pol III terminator, which truncates the sgRNA), prefer G at position 20, disfavour certain PAM-proximal dinucleotides — captured real effects and still accounts for a surprising share of explainable variance. Rule Set 2 formalized it as gradient-boosted regression over position-specific and position-independent nucleotide features plus thermodynamics; Rule Set 3 extended it with a target-gene and a tracrRNA-variant term.

The convolutional generation replaced hand-specified features with learned ones over a one-hot 30-mer (4-nt 5′ context + 20-nt spacer + 3-nt PAM + 3-nt 3′ context). DeepSpCas9 is the canonical architecture: a convolutional block over the one-hot sequence, concatenated with scalar biophysical features (GC content, melting temperatures of guide subsequences, the guide-target and guide-self folding free energies), then a small MLP. Reported Spearman on held-out guides sits in the 0.7-0.8 band on integrated-library data and drops to roughly 0.5 on endogenous sites — a gap that is a chromatin gap and a locus-heterogeneity gap, not a model-capacity gap.

A minimal version in JAX, using the features that actually carry the signal:

```python
import jax, jax.numpy as jnp
import flax.linen as nn

BASES = "ACGT"
def onehot(seq: str) -> jnp.ndarray:
    idx = jnp.array([BASES.index(c) for c in seq])
    return jax.nn.one_hot(idx, 4)                      # (L, 4)

class ActivityCNN(nn.Module):
    """DeepSpCas9-style: conv tower over the 30-mer + scalar biophysics."""
    widths: tuple = (80, 80, 80)
    kernels: tuple = (3, 5, 7)

    @nn.compact
    def __call__(self, seq, feats, train: bool = True):
        # seq: (B, 30, 4); feats: (B, F) e.g. GC, dG_fold, dG_hybrid, Tm windows
        branches = []
        for w, k in zip(self.widths, self.kernels):
            h = nn.Conv(w, (k,), padding="VALID")(seq)
            h = nn.relu(h)
            h = nn.avg_pool(h, (2,), strides=(2,))
            branches.append(h.reshape(h.shape[0], -1))
        h = jnp.concatenate(branches + [feats], axis=-1)
        for d in (256, 128, 64):
            h = nn.relu(nn.Dense(d)(h))
            h = nn.Dropout(0.3, deterministic=not train)(h)
        return nn.Dense(1)(h).squeeze(-1)

def spearman(a, b):
    ra = jnp.argsort(jnp.argsort(a)).astype(jnp.float32)
    rb = jnp.argsort(jnp.argsort(b)).astype(jnp.float32)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return (ra * rb).sum() / (jnp.linalg.norm(ra) * jnp.linalg.norm(rb))
```

The scalar features are not decoration. The guide-self folding free energy (computed with ViennaRNA over the full sgRNA including scaffold) captures sgRNAs that sequester their spacer in secondary structure, and the guide-target hybridization free energy captures the R-loop thermodynamics of Ch. 418. On endogenous data these two features alone recover a substantial fraction of the CNN's advantage over Rule Set 2.

## Multi-modal models: sequence plus chromatin

DeepCRISPR (Chuai et al., *Genome Biology* 2018) is the reference for the multi-modal design: the input is a 4-channel one-hot sequence stacked with 4 binary epigenetic channels — CTCF binding, DNase I hypersensitivity, H3K4me3, and CpG methylation — at single-nucleotide resolution over the target window, pretrained as a denoising convolutional autoencoder on unlabelled genome-wide sites and then fine-tuned on labelled activity. The pretraining matters because labelled guides number in the tens of thousands while PAM sites number in the hundreds of millions.

The design generalizes. Recent work on Cas12a replaces the hand-picked epigenetic channels with a genomic language model embedding of the target context concatenated to accessibility (Ch. 437 covers the analogous move in single-cell models), which is the natural response to the fact that Cas12a activity data are an order of magnitude scarcer than Cas9's and vary strongly across PAM variants.

Two cautions apply to every accessibility-conditioned model. First, the epigenetic channels are cell-type specific, so the model's predictions are only valid for cell types with matched tracks; applying a K562-conditioned model to primary T cells is extrapolation. Second, accessibility and activity are confounded through expression: guides targeting expressed genes are in open chromatin and are also the guides whose phenotype is measurable, so in screen-derived labels the accessibility channel can absorb selection effects.

## Interpretability and per-nucleotide attribution

Because the spacer is only 20 positions over a 4-letter alphabet, the full first-order effect surface is 80 numbers and can be measured directly rather than attributed. *In-silico* saturation mutagenesis — substitute every position with every base, re-predict, and tabulate the delta — is exact for the model and cheap:

```python
def ism(apply_fn, params, seq: str, feats, pad5="GGGG", pad3="GGGGGG"):
    """In-silico saturation mutagenesis over the 20-nt spacer.
    Returns (20, 4) of predicted-activity deltas vs. the wild-type spacer."""
    def build(s): return onehot(pad5 + s + pad3)[None]
    base = apply_fn(params, build(seq), feats, train=False)
    out = []
    for i in range(len(seq)):
        row = []
        for b in BASES:
            mut = seq[:i] + b + seq[i + 1:]
            row.append(float(apply_fn(params, build(mut), feats, train=False) - base))
        out.append(row)
    return jnp.array(out)
```

Averaged over thousands of guides, the ISM map of any well-fit model reproduces the known determinants: strong preference against T in the PAM-proximal positions, a G preference at position 20, depletion of poly-T runs, and the PAM-proximal dominance that matches the seed logic of Ch. 418. Gradient-based attributions (saliency, DeepLIFT, integrated gradients — Ch. 477) agree with ISM here because the input is short and the model is shallow; the disagreements that motivate careful attribution methods appear at the kilobase scale of regulatory models, not at 30 nt.

Attribution is diagnostic, not evidence. An ISM map that recovers known chemistry says the model has not learned an artifact; it does not say the model will rank unseen guides well. For that, the test is held-out Spearman under a split that is grouped on the biological unit and, where endogenous labels are used, on the target gene.

## What the ceiling is, and why

Across a decade, held-out Spearman on integrated-library data has moved from roughly 0.6 (Rule Set 2) to roughly 0.75-0.85 (CNN and multi-modal era), and on endogenous panels from roughly 0.4 to roughly 0.55. The residual is not obviously model-limited. Replicate-to-replicate correlation of indel frequency at the same site in the same cell line is itself well below 1, and cross-cell-line correlation is lower still — a model cannot exceed the reliability of its labels (Ch. 15). The DeepHF panel's cross-cell-line and cross-nuclease structure makes this measurable: a wild-type-calibrated predictor under-covers badly on engineered nucleases and other cell lines, and recalibrating on ~50 in-domain labels restores it, which says the transferable part of the model is the ranking and the non-transferable part is the scale (Ch. 475, Ch. 476).

Practical consequence for design: use an activity model to *exclude* the bottom of the distribution, not to pick the single best guide. The gap between the 10th and 90th percentile of predicted activity is large and real; the gap between rank 1 and rank 5 is within label noise. Designing three to five guides and measuring them is cheaper than trusting a rank ordering the data cannot support.
