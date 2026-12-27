# Chapter 120 - Supervised Genomic Track Prediction

- [The problem](#the-problem)
- [The Basenji lineage](#the-basenji-lineage)
- [AlphaGenome](#alphagenome)
- [Scoring a variant with a track predictor](#scoring-a-variant-with-a-track-predictor)
- [Track predictors as design oracles](#track-predictors-as-design-oracles)
- [What these models do not do](#what-these-models-do-not-do)

## The problem

Given a window of reference DNA, predict the measured value of functional assays along it: RNA-seq coverage, DNase/ATAC accessibility, CAGE transcription initiation, histone and transcription factor ChIP-seq, Hi-C contact frequency, splice-site usage, polyadenylation site usage. Formally, learn $f: \{A,C,G,T\}^L \to \mathbb{R}^{B \times T}$ where $B$ is the number of output bins and $T$ the number of assay tracks, each track being one (assay, cell type or tissue) pair.

This differs from the generative models of Ch. 116-119 in three ways that determine what it can be used for. It is supervised, so its ceiling is the quality and coverage of the assays. It is cell-type-aware by construction, because cell type is encoded in the track index rather than in the input. And it is not a density model over sequence, so it cannot generate — but it can score, which makes it the oracle half of every design loop in Part XVII.

## The Basenji lineage

**Basenji** (Kelley et al., *Genome Res.* 2018) established the shape: a convolution tower that downsamples a long input to a coarse bin resolution, dilated convolutions to widen the receptive field, and a multi-task output head with one channel per track, trained with a Poisson loss appropriate to count data.

**Enformer** (Avsec et al., *Nat. Methods* 2021) replaced the dilated convolutions with self-attention. The convolution tower halves the sequence repeatedly until each position represents 128 bp, then 11 transformer blocks operate at that resolution with relative positional encodings, and a head predicts 5,313 human and 1,643 mouse tracks over 896 bins of 128 bp from a 196,608 bp input. Attention at 128 bp resolution is the key move: $L/128 = 1536$ positions is small enough that quadratic attention is affordable, and attention gives direct long-range interaction where dilated convolutions give only indirect, depth-limited mixing. The gain showed up most strongly in enhancer-promoter interaction and in variant effect prediction at distance.

**Borzoi** (Linder et al., *Nat. Genet.* 2025, bioRxiv 2023.08.30.555582) pushed the input to 524,288 bp and the output resolution to 32 bp, predicting 6,144 bins over the core 196,608 bp of the input, with 7,611 human and 2,608 mouse tracks and 235M parameters. The architecture adds U-Net upsampling: downsample to a coarse resolution, run 8 self-attention blocks there (reduced from Enformer's 11), then upsample back with skip connections from the encoder. The finer output resolution is what admits RNA-seq coverage as a target, which in turn gives the model exon-level structure and therefore handles on splicing and polyadenylation that coarse-binned models lack. Borzoi can score regulatory sites up to 262 kb from a gene, roughly twice Enformer's reach.

The U-Net pattern — encode to coarse resolution where global mixing is affordable, decode back to fine resolution for the output — is the architectural answer to the resolution/context tension, and it carries directly into AlphaGenome.

## AlphaGenome

AlphaGenome (bioRxiv 2025.06.25.661532) takes 1 Mb ($2^{20}$ bp) of DNA plus a species identifier (human or mouse) and predicts 5,930 human or 1,128 mouse tracks across 11 output types at resolutions down to single base pairs, in ~450M trainable parameters, implemented in JAX and Haiku.

**Encoder.** Seven downsampling stages (max-pool stride 2) take the representation from 1 bp to 128 bp resolution while channels rise from 768 to 1536, giving 8,192 positions $\times$ 1,536 channels. The first embedding layer uses kernel width 15; the convolution blocks use width 5.

**Transformer tower.** Nine blocks at 128 bp resolution with multi-query attention (8 heads), rotary position embeddings, and a $2\times$-expansion ReLU MLP. Multi-query attention — one shared key/value head across query heads — cuts the KV memory that dominates at 8,192 positions.

**Pairwise blocks.** Executed before transformer blocks 0, 2, 4, 6 and 8, operating at 2,048 bp resolution (512 positions) with 128 channels. They produce the contact-map output and an attention bias fed back into the 1D tower. This is a direct import of AlphaFold's pair representation (Ch. 129): a 2D tensor over position pairs that accumulates evidence about interactions and biases the 1D track, letting the model reason about contacts explicitly rather than hoping attention discovers them.

**Decoder.** Seven upsampling stages back to 1 bp with channels reduced to 768 and U-Net skip connections from the encoder.

**Outputs.** 1 bp resolution for RNA-seq, ATAC, DNase and splice sites; 128 bp for histone and CTCF ChIP-seq; 2,048 bp for contact maps. Splice junctions use a separate mechanism modelling donor/acceptor pairs as a $512 \times 512$ matrix per strand, up to 512 splice sites per strand per interval — again the pairwise trick, since a junction is inherently a relation between two positions and no per-position track can express it.

**Training.** Fold-specific models use 4-fold cross-validation on Borzoi's splits, with each genome divided into eight sections, six for training and one each for validation and test; "all-folds" teacher models train on all eight. A single student is then distilled from an ensemble of frozen all-folds teachers on augmented and mutated inputs, with dropout 0.3 in pretraining and 0.1 in distillation, using sequence parallelism across 8 TPUv3 devices. The student is what serves variant effect prediction and runs in under one second on an H100.

The distillation step is the methodological contribution most worth copying. Variant effect prediction requires evaluating two sequences differing at one position, so the signal is a difference between two large predictions and is dominated by model noise. An ensemble reduces that noise but costs $N\times$ inference; distilling the ensemble into one student on *mutated* inputs transfers the ensemble's variant-difference behaviour into a single network. The student is trained on exactly the operation it will be asked to perform.

**Results.** On genome track prediction, AlphaGenome outperforms the best external model on 22 of 24 evaluations, improving cell-type-specific expression log-fold-change by 17.4% over Borzoi and contact-map Pearson $r$ by 6.3% over Orca. On variant effects it matches or beats the best external model on 24 of 26 evaluations: eQTL effect size rises from Borzoi's tissue-weighted mean Spearman $\rho = 0.39$ to 0.49; eQTL sign auROC from 0.75 to 0.80 (a 25.5% relative gain); at 90% sign accuracy it recovers 41% of GTEx eQTLs against Borzoi's 19%; alternative polyadenylation Spearman $\rho = 0.894$ against 0.790. On splicing it is state of the art on 6 of 7 benchmarks, with ClinVar deep-intronic/synonymous auPRC 0.66 against Pangolin's 0.64, the exception being MFASS where Pangolin leads 0.54 to 0.51. Enhancer-gene linking comes within 1% auPRC of ENCODE-rE2G-extended, which was trained on that task specifically.

Two of these deserve emphasis for downstream use. The eQTL recovery figure (41% versus 19% at matched precision) is the practically meaningful one: at a fixed tolerance for sign errors, the model finds more than twice as many real regulatory variants. And the MFASS exception matters because MFASS is an experimental saturation assay rather than a clinical label set, so it is the benchmark least contaminated by the annotation biases that clinical sets carry (Ch. 122).

A derived resource, AlphaGenome Atlas (Google DeepMind, alphaXiv preprint `2609.alphagenome-atlas-a-predictive-map-of-every-possible-dna-let`), precomputes predictions for ~9 billion single-nucleotide variants across the human genome, ~1 PB of output — making the model's variant scores a lookup rather than an inference for any human SNV.

## Scoring a variant with a track predictor

The score is a function of the difference between reference and alternate predictions, and the choice of function is not neutral.

```python
import numpy as np
from alphagenome.data import genome
from alphagenome.models import dna_client

model = dna_client.create(API_KEY)

def variant_tracks(chrom, pos, ref, alt, width=2**20):
    interval = genome.Interval(chrom, pos - width // 2, pos + width // 2)
    variant = genome.Variant(chromosome=chrom, position=pos,
                             reference_bases=ref, alternate_bases=alt)
    out = model.predict_variant(
        interval=interval, variant=variant,
        requested_outputs=[dna_client.OutputType.RNA_SEQ,
                           dna_client.OutputType.ATAC,
                           dna_client.OutputType.SPLICE_SITES],
        ontology_terms=["UBERON:0001157"])          # transverse colon
    return out.reference, out.alternate

def summarise(ref_out, alt_out, window_bp=2048, centre=None):
    """Three summaries of the same difference, which do not agree."""
    r = ref_out.rna_seq.values; a = alt_out.rna_seq.values   # (bins, tracks)
    c = centre if centre is not None else r.shape[0] // 2
    half = window_bp // 2
    local = slice(max(0, c - half), c + half)
    return {
        "log2_total":  np.log2((a.sum(0) + 1) / (r.sum(0) + 1)),      # gene-level effect
        "local_l2":    np.linalg.norm((a - r)[local], axis=0),         # magnitude, unsigned
        "max_abs_bin": np.abs(a - r).max(0),                           # sharpest local change
    }
```

`log2_total` answers "does the gene's expression change", which is what an eQTL benchmark measures and what a disease association usually means. `local_l2` answers "does anything change near the variant", which is more sensitive but unsigned and so cannot distinguish gain from loss of function. `max_abs_bin` catches point disruptions such as a destroyed splice site that barely move the gene total. Published variant-effect numbers are only comparable when the summary statistic is the same, and the summary is frequently the difference between a model that appears to work and one that does not.

## Track predictors as design oracles

A model mapping sequence to measured function is exactly what a design loop needs for scoring, and this is how Enformer, Borzoi and AlphaGenome are used in Part XVII. Three properties determine whether that use is sound.

**Gradients.** The models are differentiable in the one-hot input, so a design objective can be optimised directly rather than by sampling. Gradient ascent on a relaxed one-hot, with a straight-through estimator or Gumbel-softmax relaxation, is the basis of machine-guided CRE design (Ch. 149).

```python
import jax, jax.numpy as jnp

def design_step(params, x_logits, apply_fn, target_track, target_value, lr=0.1):
    """One gradient step on a relaxed one-hot toward a target track value."""
    def loss(xl):
        x = jax.nn.softmax(xl, axis=-1)                     # relaxed one-hot (L, 4)
        pred = apply_fn(params, x[None])[0][:, target_track]
        return jnp.mean((pred - target_value) ** 2)
    g = jax.grad(loss)(x_logits)
    return x_logits - lr * g
```

**Calibration off-distribution.** The model was trained on natural genomic sequence. A design loop pushes sequence away from that distribution, and the model's predictions there are extrapolations with no training support. Predicted activity that rises monotonically as a design drifts from anything natural is the signature of reward hacking (Ch. 143), and the standard mitigations are a likelihood penalty from a generative model (Ch. 119), a distance-to-natural constraint, or restriction of edits to a small Hamming radius.

**Independence from the generator.** If the same model proposes and scores, the score measures self-consistency. AlphaGenome's own evaluation shows why this is not pedantic: it was trained on Borzoi's splits, so Borzoi and AlphaGenome share held-out regions and are not independent oracles of each other (Ch. 154).

## What these models do not do

They predict the assay, not the biology. A track is a measurement with its own protocol, depth, antibody and batch structure (Ch. 8, Ch. 15); a model that predicts ChIP-seq coverage is predicting what that experiment would report, including its artefacts. They are limited to the cell types assayed — a prediction for a cell state absent from ENCODE and GTEx requires fine-tuning on data from that state, which is what Scooby-2 (bioRxiv 10.64898/2026.10.28.762238) does by fine-tuning AlphaGenome for single-cell track prediction and what CREsted does for cell-type-specific enhancer modelling (Ch. 149). They are reference-genome-anchored, so applying them to a non-human, non-mouse genome means retraining. And they give a conditional expectation, not a distribution: two sequences with the same predicted accessibility are not thereby equally likely to work, and the model offers no uncertainty on which is which.
