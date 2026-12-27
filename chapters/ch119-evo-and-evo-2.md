# Chapter 119 - Evo and Evo 2

- [Evo: prokaryotic genomes at single-nucleotide resolution](#evo-prokaryotic-genomes-at-single-nucleotide-resolution)
- [Evo 2: all domains of life, 1 Mb context](#evo-2-all-domains-of-life-1-mb-context)
- [What Evo 2 predicts](#what-evo-2-predicts)
- [Mechanistic interpretability](#mechanistic-interpretability)
- [Generation](#generation)
- [Running Evo 2](#running-evo-2)

## Evo: prokaryotic genomes at single-nucleotide resolution

Evo (Nguyen et al., *Science* 2024, doi:10.1126/science.ado9336) is a 7B-parameter autoregressive model over raw nucleotides built on StripedHyena: 29 data-controlled convolution layers interleaved with 3 rotary multi-head attention layers, attention therefore about 10% of the stack. Tokenization is byte-level, one token per nucleotide, with no $k$-merisation and no annotation of any kind in the training signal — the objective is next-token prediction on raw sequence.

The corpus, OpenGenome, is ~300 billion nucleotide tokens: over 80,000 bacterial and archaeal genomes from GTDB plus millions of predicted prokaryotic phage and plasmid sequences from IMG/PR and IMG/VR. Viruses infecting eukaryotic hosts were excluded on biosecurity grounds (Ch. 502). Eukaryotic genomes were excluded entirely, which the authors identify as the reason Evo does not predict human protein fitness well. Training ran at 8k tokens, then a context-extension stage to 131k.

The results establish the central claim of the genomic-LM programme: one model trained only on nucleotides scores molecules at three levels of organisation.

*Molecular.* Zero-shot likelihood ratios predict protein fitness from *E. coli* deep mutational scans better than other nucleotide models including GenSLM and competitively with protein language models (Ch. 127, Ch. 135) — notable because Evo has no protein-level representation and must infer amino-acid constraint through the codon structure of the nucleotide sequence. On ncRNA deep mutational scans it beats nucleotide baselines including RNA-FM, best on 5S rRNA at Spearman $r = 0.64$. On a promoter-RBS library, sequence likelihood correlates with mRNA expression at Spearman $r = 0.41$ and predicts binarised protein expression at AUROC 0.68.

*Systems.* Gene essentiality is predicted zero-shot by inserting premature stop codons and scoring the likelihood ratio against the wild-type locus with up to 66 kb of context. The score is significantly predictive in 43 of 58 genomes (56 bacterial, 2 phage), reaching AUROC 0.86 for lambda phage and 0.81 for *Pseudomonas aeruginosa*. GenSLM cannot perform this task at all, because the required context exceeds its window — a direct demonstration that context length is a capability threshold, not a quality knob.

*Genome.* Fine-tuned on 82,430 CRISPR-Cas loci and prompted with Cas9, Cas12 or Cas13 tokens, 15-45% of 8 kb generations contain Cas coding sequence up to 5 kb, some under 40% identical to the closest training match, with AlphaFold2 models resembling SpCas9 and predicted crRNA:tracrRNA duplexes. Fine-tuned on 10,720 IS605 and 219,867 IS200 elements, generations with predicted TnpA and TnpB yield 22.5% of TnpA and 90.1% of TnpB proteins under 50% identity to training, with ESMFold pLDDT > 70 for 87.6% of TnpA and 25.5% of TnpB. These validations are computational; the paper reports no wet-lab activity measurements for either.

Unconditional genome-scale generation is the honest negative result. Twenty ~650 kb sequences show coding density near natural genomes and operon-like strand clustering, but across ~13 Mb of output the model produced 18 tRNAs against the 35 in the ~580 kb *Mycoplasma genitalium* genome, and no detectable rRNAs. The authors call the output a "blurry image" of a genome, which is the correct characterisation: global statistics are right, the specific machinery a cell needs to translate anything is not.

## Evo 2: all domains of life, 1 Mb context

Evo 2 (Brixi et al., 2025, bioRxiv 2025.02.18.638918) scales the corpus to eukaryotes and the context to a megabase.

**Data.** OpenGenome2 holds ~8.8 trillion nucleotides: ~357 Gnt of prokaryotic sequence from 113,379 genomes, ~6.98 Tnt of eukaryotic sequence, ~854 Gnt metagenomic, ~2.82 Gnt organellar, and ~602 Gnt of eukaryotic genic windows — the last a deliberate oversampling of gene-proximal sequence to counteract the fact that eukaryotic genomes are mostly repeat and a perplexity-minimising model would otherwise spend its capacity there (Ch. 116).

**Architecture.** StripedHyena 2, a convolutional multi-hybrid combining Hyena-SE (inner filter length 7), Hyena-MR (inner filter length 128), Hyena-LI (implicit long filter) and rotary self-attention in a striped layout, with GELU only in the first layer (Ch. 118). Three sizes: 40B (50 layers, hidden 8192, 64 heads, 40.3B parameters), 7B (32 layers, hidden 4096, 32 heads, 6.5B parameters), and a 1B base (25 layers, hidden 1920, 15 heads, 1.1B parameters). Tokenization remains byte-level single-nucleotide.

**Training.** 9.3T tokens for the 40B model, 2.4T for 7B, 1T for 1B. The 40B model trained first at 1,024 tokens for 6.6T tokens, then at 8,192 for 1.1T. Midtraining then extended context stepwise to 1,048,576 tokens, using 600B tokens for the 40B model and 300B for the 7B; at each context doubling the rotary embeddings were adjusted by positional interpolation and a $10\times$ base-frequency increase. Parallelism was data, tensor and context, with ZeRO-3 and FP8 linear layers, benchmarked at 1,024 GPUs; estimated training compute for the 40B model is $2.25 \times 10^{24}$ FLOPs.

The two-stage schedule is the standard answer to a tension in long-context training. Short contexts give more sequences per batch and faster convergence per FLOP; long contexts are what the model must ultimately handle. Training entirely at 1 Mb would waste most of the compute budget on padding and attention over irrelevant distance; training only short leaves the positional machinery uncalibrated. Nearly 90% of the token budget goes to the short stage and ~6% to extension.

## What Evo 2 predicts

**Variant effects.** A supervised classifier on 40B embeddings reaches AUROC 0.94 / AUPRC 0.84 on BRCA1 coding SNVs and AUROC 0.95 / AUPRC 0.86 on all BRCA1 SNVs. On ClinVar coding SNVs, Evo 2 models rank fourth and fifth behind AlphaMissense, ESM-1b and GPN-MSA — a result worth stating plainly, since the headline framing of "all domains of life at 1 Mb" invites the inference that it dominates every variant task and it does not. Evo 2 is best on non-SNV and non-coding variants, where the specialist coding-variant predictors have no model, and achieves the highest zero-shot performance on SpliceVarDB for both exonic and intronic splice variants. Prokaryotic gene essentiality prediction by premature-stop insertion matches Evo 1.

The pattern to carry forward: a general nucleotide model loses to specialists inside their domain and wins outside it. For a clinical coding-variant question, AlphaMissense (Ch. 121) is the better tool; for a deep intronic or structural variant with no specialist, Evo 2 may be the only tool.

**Exon structure.** An embedding-based classifier reaches AUROC 0.82-0.99 for exon classification across eight held-out species, i.e. the representation encodes coding structure transferably, not just for the training species.

## Mechanistic interpretability

Sparse autoencoders trained on layer 26 activations recover features with clean biological identities (Ch. 477): prophage regions and CRISPR spacers; a mutation-sensitivity feature responding to frameshifts and premature stop codons; human promoter motifs resembling transcription factor binding sites; and exon, intron and exon-boundary features that transfer to the woolly mammoth genome, a species absent from training. Protein secondary-structure features — $\alpha$-helix and $\beta$-sheet — appear in a model that has only ever seen nucleotides.

This is the strongest available evidence that a genomic LM learns biology rather than sequence statistics, and it should be read with its limits. SAE features are found by searching a large dictionary for units that correlate with annotations one already has, so the method confirms that recognisable concepts are linearly decodable; it does not establish that those features are causally used in the model's predictions, and the gap between structure and mechanism in genomic foundation models is an active target of criticism (Ch. 122).

## Generation

**Yeast.** Prompted with 10.5 kb of *S. cerevisiae* chromosome III, the model generated 330 kb containing tRNAs, promoters and intron-containing genes, with gene and tRNA density below native.

**Bacterial.** Prompted with 10.5 kb of *Mycoplasma genitalium*, it generated ~600 kb in which nearly 70% of called genes had significant Pfam hits, against 18% for Evo 1 — the single clearest quantification of what the corpus and scale increase bought.

**Mitochondrial.** 250 human-like 16 kb mitochondrial genomes with the expected gene complement.

None of these has been synthesised and booted (Ch. 153 covers what that would require). The Pfam-hit rate measures whether generated genes resemble known gene families, not whether the ensemble constitutes a viable replicon; gene density below native and absent rRNA complement in the Evo 1 case are the kind of defect that makes a genome non-functional regardless of how good its parts look.

**Epigenome-conditioned design.** The most consequential generation result for Part XVII. Beam search over Evo 2 samples, scored by an ensemble of Enformer and Borzoi (Ch. 120), produced sequences whose predicted chromatin accessibility matches a specified target pattern. Sampling 30 or more 128 bp chunks per beam step gave designs scoring AUROC ~0.9 against the target, and design quality improved log-linearly with inference compute. The demonstration encoded the Morse-code strings "LO", "ARC" and "EVO2" into designed accessibility peaks.

Three things follow. The generator supplies sequence plausibility and the oracle supplies function, which is the generate-and-filter architecture of all of Part XVI and Part XVII (Ch. 136). Inference-time compute substitutes for model quality on a measurable curve, so the design budget is a tunable rather than a fixed property. And the evaluation is oracle-bound: the designs score AUROC 0.9 against Enformer and Borzoi, which are themselves models, and nothing in the result establishes that a cell would produce the predicted accessibility pattern. This is the circularity problem of Ch. 154, in its canonical form.

## Running Evo 2

Weights are released at 1B, 7B and 40B (plus a faster 20B checkpoint reported at 40B-level performance), with `evo2` on PyPI and NVIDIA BioNeMo recipes for multi-GPU inference.

```python
from evo2 import Evo2
import numpy as np

model = Evo2("evo2_7b")     # 40b requires multi-GPU; 1b_base fits a single 24 GB card

def score_variant(chrom_seq: str, pos: int, ref: str, alt: str, window: int = 8192):
    """Delta log-likelihood for a single substitution, centred window, both strands."""
    assert chrom_seq[pos] == ref, "reference mismatch"
    lo, hi = max(0, pos - window // 2), pos + window // 2
    wt = chrom_seq[lo:hi]
    mt = wt[:pos - lo] + alt + wt[pos - lo + 1:]
    comp = str.maketrans("ACGTN", "TGCAN")
    rc = lambda s: s.translate(comp)[::-1]
    fwd = model.score_sequences([wt, mt])
    rev = model.score_sequences([rc(wt), rc(mt)])
    return float(np.mean([fwd[1] - fwd[0], rev[1] - rev[0]]))
```

`score_sequences` returns mean per-token log-likelihoods, so the difference is already length-normalised; for raw sums, multiply by the token count. Three operational points. Window choice is the dominant hyperparameter for non-coding variants and should be swept against a labelled held-out set rather than fixed by default — a variant whose mechanism is a 300 kb enhancer contact is invisible in an 8 kb window. Both strands must be scored and averaged, since StripedHyena 2 is not RC-equivariant by construction. And the embedding route (a supervised head on hidden states) outperformed zero-shot likelihood on BRCA1 by a wide margin, so where even a few thousand labels exist, probing beats scoring; the layer should be selected by sweep, as in Ch. 117.

For embeddings:

```python
embeds = model.forward(model.tokenizer.tokenize(seq), return_embeddings=True,
                       layer_names=["blocks.26.mlp.l3"])   # SAE-analysed layer
```

Layer 26 of the 7B model is the one the published SAE analysis targets, which makes it a reasonable default for probing, not a guaranteed optimum for any given task.
