# Chapter 124 - Epigenome Prediction

- [Base-resolution TF binding and the bias problem](#base-resolution-tf-binding-and-the-bias-problem)
- [Cell-type-specific accessibility and single-cell models](#cell-type-specific-accessibility-and-single-cell-models)
- [DART-Eval and the value of pretraining for regulatory DNA](#dart-eval-and-the-value-of-pretraining-for-regulatory-dna)
- [DNA methylation](#dna-methylation)
- [Epigenome models as design oracles](#epigenome-models-as-design-oracles)

The epigenome is the set of chemical and structural states layered on DNA that determine which parts of it are available and active in a given cell: nucleosome occupancy, chromatin accessibility, histone modifications, DNA methylation, transcription factor occupancy, and three-dimensional contacts (Ch. 3). Predicting these from sequence is the task on which most regulatory design oracles are built, because a designed element must do its work by altering one of them.

## Base-resolution TF binding and the bias problem

BPNet (Avsec et al., *Nat. Genet.* 2021) established the base-resolution paradigm: a dilated convolutional network predicting ChIP-nexus read counts at single-nucleotide resolution, with the profile and the total count predicted by separate output heads. Separating shape from magnitude matters because the two carry different information — total count reflects occupancy, profile shape reflects the footprint of the protein on DNA and therefore the precise motif position and orientation. Learned filters recover known motifs, and in-silico mutagenesis of the trained model recovers motif syntax: spacing and orientation preferences between cooperating factors, which a position weight matrix cannot express.

ChromBPNet (bioRxiv 2024.12.25.630221) applies the same architecture to chromatin accessibility and adds the correction that makes accessibility models usable for variant effect prediction. ATAC-seq and DNase-seq read out enzymatic cleavage, and both Tn5 and DNase I have sequence preferences; a model trained on raw accessibility coverage learns the enzyme's bias alongside the biology. ChromBPNet factorises the two: a bias model is trained on background regions where accessibility is driven by the enzyme rather than by regulatory activity, then frozen, and the accessibility model is trained to explain the residual. The output is a base-resolution model of accessibility whose attributions reflect transcription factor footprints and regulatory syntax rather than cleavage preference, and whose variant predictions do not spuriously track changes in Tn5 insertion propensity.

This is a general lesson for assay-trained models. Every track is a measurement with an instrument-specific bias (Ch. 8, Ch. 15), and a model with enough capacity will fit the instrument. If the downstream use is variant scoring — where the signal is a small difference between two sequences — an uncorrected instrument bias can dominate the difference entirely.

```python
# In-silico mutagenesis on a base-resolution accessibility model: the standard
# attribution method for regulatory sequence, and the input to motif discovery.
import numpy as np

ALPHABET = "ACGT"

def ism(predict_fn, seq: str, summary=lambda p: p.sum()):
    """Per-position, per-base change in the summarised prediction.
    predict_fn: str -> np.ndarray profile. Returns (len(seq), 4)."""
    base = summary(predict_fn(seq))
    out = np.zeros((len(seq), 4), dtype=np.float32)
    for i, wt in enumerate(seq):
        for j, b in enumerate(ALPHABET):
            if b == wt:
                continue
            mut = seq[:i] + b + seq[i + 1:]
            out[i, j] = summary(predict_fn(mut)) - base
    return out

def contribution(ism_matrix, seq):
    """Collapse to one value per position: the mean effect of mutating away from WT
    (the convention used for TF-MoDISco-style motif discovery)."""
    idx = np.array([ALPHABET.index(c) for c in seq])
    delta = ism_matrix.copy()
    delta[np.arange(len(seq)), idx] = 0.0
    return -delta.sum(axis=1) / 3.0
```

ISM costs $3L$ forward passes for a sequence of length $L$, which is prohibitive at megabase scale; gradient-times-input and DeepLIFT/DeepSHAP approximations are the standard substitutes, with ISM reserved for validating them on a subset. The collapsed contribution scores are what TF-MoDISco clusters into motifs, converting a trained model into a motif catalogue with syntax (Ch. 477).

## Cell-type-specific accessibility and single-cell models

ENCODE and the Roadmap Epigenomics project provide bulk accessibility and histone data for a few hundred cell types, which is what Enformer, Borzoi and AlphaGenome train on (Ch. 120). Single-cell ATAC changes the resolution: scATAC atlases now span thousands of experiments and allow models to predict accessibility per cell type or per cell state rather than per bulk sample.

Two architectural strategies exist. The first keeps sequence as the only input and treats the cell type as an output index, learning a per-cell-type embedding multiplied into a shared sequence representation — scBasset's approach, and the one taken by CREsted for cell-type-specific enhancer modelling (Ch. 149). This generalises to new sequence but not to new cell types. The second conditions on a cellular context vector derived from expression or accessibility, so a new cell type can be specified by its profile rather than by an index (XChrom, bioRxiv 2025.11.18.689149; EpiZoo, bioRxiv 10.64898/2026.09.24.754017; MUSS, arXiv:2611.08086), which trades some accuracy for the ability to query unassayed states. Scooby-2 takes a third route by fine-tuning AlphaGenome for single-cell track prediction, inheriting the pretrained sequence representation and adapting the output head.

For design work, the distinction decides a basic question: can the oracle score a design for a cell state that was not in its training data? With an index-based output head, no — and a fine-tune on data from that state is required, which is what the rare-cell-state applications of Borzoi do (Ch. 149).

## DART-Eval and the value of pretraining for regulatory DNA

DART-Eval (Stanford, arXiv:2412.05430) evaluates DNA language models on regulatory DNA in zero-shot, probed and fine-tuned settings against ab initio models, across tasks covering functional sequence feature discovery, cell-type-specific regulatory activity prediction, and counterfactual prediction of genetic variant effects. The finding is blunt: current DNALMs show inconsistent performance and do not offer compelling gains over alternative baseline models on most tasks, while requiring significantly more computational resources.

This is the sharpest available statement of a claim that recurs through Ch. 122. For regulatory DNA specifically, a supervised convolutional model trained directly on the assay — BPNet, ChromBPNet, Enformer-class — is competitive with or better than a probe on a large self-supervised model, at a fraction of the cost. The reason is structural: self-supervised pretraining on genomic sequence optimises for evolutionary likelihood, and regulatory activity in a particular cell type is not a monotone function of evolutionary likelihood. The information needed is in the assay, and a model given the assay directly does not need to rediscover it.

Related benchmarking of six sequence-to-function models across regulatory genomics tasks and biological contexts (bioRxiv 10.64898/2026.12.02.770709), and the finding that an autoencoder outperforms two transformers at predicting RNA abundance from chromatin accessibility on 126,604 paired single-nucleus profiles (arXiv:2610.28853), point the same way: in this corner of the field, architectural sophistication has produced smaller gains than matched training data.

The practical recommendation that follows is not "do not use foundation models" but "establish the ab initio baseline first". A ChromBPNet model for the relevant cell type takes hours to train on a single GPU given the ATAC data, and it sets the bar that any pretrained alternative must clear.

## DNA methylation

Methylation prediction splits into two problems. Predicting *measured* methylation from sequence has the same form as any other track and is included in AlphaGenome's output types. Predicting methylation from raw nanopore signal is a basecalling problem, handled by the modified-base models in Dorado and Remora (Ch. 25, Ch. 126) rather than by a sequence model, since the information is in the current trace and not in the base sequence.

The distinction matters because methylation is partly sequence-determined (CpG density, local motif context) and partly not (cell-type-specific establishment and maintenance, imprinting, environmental and stochastic components). A sequence model's ceiling is the sequence-determined part, and the residual is irreducible from sequence alone.

## Epigenome models as design oracles

Every regulatory design method in Part XVII uses one of these models for scoring, so their failure modes are the design pipeline's failure modes.

**They predict the assay.** A design that maximises predicted ATAC signal maximises predicted Tn5 insertion, which in a bias-corrected model is a better proxy for accessibility than in an uncorrected one but is still a proxy. Accessibility is necessary but not sufficient for transcriptional activity, which is why MPRA-trained activity models (Ch. 148) and accessibility models give different answers and why both are used.

**They are trained on the natural sequence distribution.** Predicted activity for a designed sequence far from anything natural is extrapolation. The empirical signature of reward hacking is a design whose predicted activity exceeds the maximum observed in the training set by a wide margin while its sequence similarity to any natural element is low (Ch. 143).

**Attribution is not causation in the cell.** ISM and DeepSHAP report what the model uses, which is a hypothesis about what the cell uses. The hypothesis is testable by mutagenesis, and the agreement rate between model attributions and measured mutagenesis effects is the quantity that establishes whether a given model's syntax claims can be trusted — not its held-out predictive accuracy.

**Independent oracles must be genuinely independent.** An accessibility model and an activity model trained on the same cell line from the same consortium share batch structure, peak-calling pipeline and genomic coverage. Agreement between them is weaker evidence than it appears (Ch. 154).
