# Chapter 116 - Why Genomic Language Models

- [The label scarcity that motivates self-supervision](#the-label-scarcity-that-motivates-self-supervision)
- [Where the NLP analogy holds](#where-the-nlp-analogy-holds)
- [Where the analogy breaks](#where-the-analogy-breaks)
- [What multi-species pretraining buys, and what it costs](#what-multi-species-pretraining-buys-and-what-it-costs)
- [Scoring a variant zero-shot](#scoring-a-variant-zero-shot)
- [Three model families, three contracts](#three-model-families-three-contracts)

## The label scarcity that motivates self-supervision

Every supervised task in genomics is bounded by an assay. Deep mutational scanning of a single protein yields $10^4$-$10^5$ labelled variants; a massively parallel reporter assay (MPRA) covering one cell type yields $10^5$-$10^6$ labelled 200-mers; ClinVar, after thirty years of clinical genetics, contains roughly $3 \times 10^6$ submitted variant interpretations of which only a minority are unambiguously classified. Against this, the sequence archives hold $10^{13}$ nucleotides of assembled genomes and considerably more unassembled reads. The ratio is five to eight orders of magnitude, and it does not improve: assays scale with laboratory throughput, sequence accumulates with the cost curve of sequencing.

Self-supervision converts the large unlabelled corpus into a training signal by predicting sequence from sequence. The claim is that a model forced to compress $10^{13}$ nucleotides of evolved sequence must internalise the constraints that produced it, and that those constraints are the same ones that determine function. The argument has three steps, each of which is defensible and none of which is airtight.

**Step one: extant sequence is filtered sequence.** Every genome in GenBank descends from an organism that survived. Mutations that destroyed function were removed by selection, and the residual sequence distribution is therefore a sample from the set of functional sequences, not from the set of all sequences. A density model $p_\theta(x)$ fitted to that sample assigns low probability to sequence features that selection removes.

**Step two: likelihood ratios approximate fitness effects.** For a reference sequence $x$ and a variant $x'$ differing at one position, the log-likelihood ratio

$$\Delta = \log p_\theta(x') - \log p_\theta(x)$$

is a zero-shot estimate of how surprising the variant is under the evolutionary distribution. If selection is the dominant force shaping that distribution, $\Delta$ orders variants by deleteriousness. This is the single operation behind nearly every zero-shot variant effect prediction in Part XIV and Part XV (Ch. 121, Ch. 135).

**Step three: intermediate representations transfer.** The hidden states of a model trained for density estimation form a feature space in which functionally related sequences lie near one another, so a small supervised head fitted on $10^3$-$10^5$ labels can reach accuracies that would require far more labels if trained from one-hot input. This is the empirically strongest of the three claims and the one that carries most production use.

## Where the NLP analogy holds

The mechanics transfer almost unchanged. A genome is a string over a four-letter alphabet (plus ambiguity codes); masked and autoregressive objectives apply verbatim; the transformer, the state-space model and the long convolution all operate on token sequences without caring what the tokens mean. The following objectives appear throughout Part XIV:

| Objective | Form | Used by |
|---|---|---|
| Masked LM | $\mathbb{E}_{M}\left[-\sum_{i \in M} \log p_\theta(x_i \mid x_{\setminus M})\right]$ | DNABERT, DNABERT-2, Nucleotide Transformer, GPN |
| Causal LM | $-\sum_i \log p_\theta(x_i \mid x_{<i})$ | Evo, Evo 2, HyenaDNA, ProGen |
| Bidirectional causal | sum of forward and reverse-complement causal losses | Caduceus-PS/PH, GPN-MSA variants |
| Span corruption | mask contiguous spans, reconstruct | genomic T5 variants |
| Contrastive | InfoNCE over augmented pairs | DNABERT-S, metagenomic binning models |

Scaling behaviour also transfers in form: loss falls as a power law in parameters and tokens, representations improve monotonically with scale on most probing tasks, and emergent capability thresholds are visible on some tasks (Ch. 125). The engineering transfers too — mixed precision, sequence parallelism, FlashAttention-class kernels, activation checkpointing (Ch. 16).

## Where the analogy breaks

Six differences matter enough to change architecture and evaluation decisions.

**1. No words, and therefore no good tokens.** Natural language has a lexicon whose units carry approximately separable meaning; subword tokenizers approximate it. DNA has no lexicon. The functional unit is context-dependent: a codon (3 bp) inside an exon, a transcription factor motif (6-20 bp) inside a promoter, a splice signal (2-9 bp) at an intron boundary, a nucleosome positioning sequence (~147 bp) in chromatin, a topologically associating domain ($10^5$-$10^6$ bp) in nuclear space. A fixed tokenization commits to one scale. Byte-pair encoding over nucleotides, used by DNABERT-2, compresses sequence by a factor of ~5 but destroys positional alignment between a sequence and its single-nucleotide variants, which is fatal for variant effect prediction. Evo 2's choice of single-nucleotide byte-level tokenization is a direct consequence (Ch. 10).

**2. Strand symmetry.** Double-stranded DNA carries the same information on both strands. A sequence $x$ and its reverse complement $\bar{x}$ are the same physical molecule read in opposite directions, so the model's output should satisfy $f(\bar{x}) = \overline{f(x)}$ for track predictions and $f(\bar{x}) = f(x)$ for sequence-level scores. Natural language has no analogous symmetry. Models either build this in architecturally (Caduceus, Ch. 118), average predictions over both strands at inference, or train with reverse-complement augmentation and accept approximate equivariance.

**3. Phylogenetic non-independence.** Text corpora are approximately independent samples from a writing process. Genomes are related by descent. The 850+ species in the Nucleotide Transformer corpus are not 850 independent draws; a clade with many sequenced members contributes many near-copies. Effective dataset size is far smaller than nominal token count, and a model can score well on a held-out sequence purely because a homolog sits in training (Ch. 14, Ch. 125). Every benchmark in this Part is exposed to this, and the audit literature (Ch. 122) shows that nearest-neighbour lookup baselines exploiting it match large models on several published tasks.

**4. Functional signal is sparse and the background is structured.** In the human genome, ~1.5% is protein-coding and perhaps 8-15% is under measurable constraint. The remainder is dominated by transposable element families, satellite arrays and other repeats with strong compositional structure. A model minimising perplexity will spend most of its capacity modelling repeat grammar, because that is where the probability mass is. Low perplexity therefore does not imply that constrained elements are well modelled, and per-element perplexity stratified by annotation class is the diagnostic that matters.

**5. The context length required is set by physics, not style.** An enhancer regulating a gene 800 kb away acts through chromatin looping; the model cannot represent that dependency unless both elements are in context. Transformer attention is $O(L^2)$ in sequence length; at $L = 10^6$ this is $10^{12}$ pairwise terms per layer per head. This single constraint drives the architectural divergence described in Ch. 118 and Ch. 119, and has no analogue in text, where documents rarely require megabase-scale dependency.

**6. The ground truth is partly unknown.** Asking whether a model understands English can be settled by asking a speaker. Asking whether a model has correctly modelled the regulatory role of a given intergenic sequence often cannot be settled at all, because nobody knows. Evaluation therefore leans on proxy tasks (variant classification against clinical labels, track prediction against assays), each of which carries its own noise and bias (Ch. 15).

## What multi-species pretraining buys, and what it costs

Training across species substitutes breadth for depth. The mechanism is the same as the one exploited by multiple sequence alignment methods (Ch. 22, Ch. 128): a position conserved across 500 vertebrates is constrained, and a model that has seen all 500 can infer the constraint without an alignment being constructed at inference time. This is the central practical advantage of gLMs over alignment-based conservation scores — the evolutionary signal is amortised into weights and available for sequences that have no alignable homologs, including synthetic designs.

The cost is interference. A promoter motif in *E. coli* and a promoter motif in *Homo sapiens* are different objects, and a single set of weights representing both must either keep them separate (consuming capacity) or conflate them (degrading both). Evidence on both sides exists: multi-species pretraining improves human variant-effect transfer in the Nucleotide Transformer ablations, whereas species-conditioned models and species-aware embeddings (DNABERT-S, Ch. 117) show that unconditioned models mix species representations in ways that must be undone for some tasks.

## Scoring a variant zero-shot

The complete zero-shot pipeline, with no training, for any causal gLM:

```python
import torch

@torch.no_grad()
def sequence_logprob(model, tokenizer, seq: str, device="cuda") -> float:
    """Sum of log p(x_i | x_<i) over the sequence under a causal gLM."""
    ids = tokenizer(seq, return_tensors="pt").input_ids.to(device)
    logits = model(ids).logits[:, :-1]                      # predict position i+1
    targets = ids[:, 1:]
    logp = torch.log_softmax(logits.float(), dim=-1)
    return logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1).sum().item()

def variant_score(model, tokenizer, ref_window: str, pos: int, alt: str) -> float:
    """Delta log-likelihood. Negative means the variant is less likely than reference.
    pos is 0-based within ref_window; the window should be centred on pos."""
    alt_window = ref_window[:pos] + alt + ref_window[pos + 1:]
    return sequence_logprob(model, tokenizer, alt_window) - \
           sequence_logprob(model, tokenizer, ref_window)
```

Three details decide whether this works. The window must be centred on the variant, because autoregressive models condition only on the left and a variant near the right edge of the window is scored with almost no downstream context. The window must be long enough to contain the relevant regulatory context but short enough that the single-position difference is not swamped by numerical noise in the summed log-likelihood over $10^6$ positions — in practice, scoring a 1 bp change inside a 1 Mb window requires float32 accumulation and benefits from restricting the sum to a neighbourhood of the variant. And both strands should be scored and averaged unless the architecture is reverse-complement equivariant.

For masked models the analogous score is the masked marginal, which avoids the summation problem entirely by looking only at the variant position:

```python
@torch.no_grad()
def masked_marginal(model, tokenizer, window: str, pos: int, ref: str, alt: str):
    ids = tokenizer(window, return_tensors="pt").input_ids
    ids[0, pos + 1] = tokenizer.mask_token_id          # +1 for the CLS/BOS token
    logp = torch.log_softmax(model(ids).logits[0, pos + 1].float(), dim=-1)
    return (logp[tokenizer.convert_tokens_to_ids(alt)]
            - logp[tokenizer.convert_tokens_to_ids(ref)]).item()
```

The masked marginal is cheaper, numerically better behaved, and the standard choice for BERT-style gLMs; it is also strictly local, which is why models using it underperform on variants whose effect is mediated by long-range context.

## Three model families, three contracts

Part XIV covers three classes of model that are often conflated under "genomic foundation model" and which make different promises.

*Generative sequence models* (Evo, Evo 2, HyenaDNA, Ch. 119) estimate $p(x)$ over raw nucleotides. They give zero-shot variant scores, generate sequence, and provide embeddings. They are trained without any functional measurement and know nothing about cell type.

*Supervised track predictors* (Enformer, Borzoi, AlphaGenome, Ch. 120) learn $p(y \mid x)$ where $y$ is a vector of measured functional assays. They answer cell-type-specific questions directly and quantitatively, cannot generate sequence, and are bounded by the assays in their training set.

*Encoder models* (DNABERT, Nucleotide Transformer, Ch. 117) produce representations intended for downstream fine-tuning. They are the cheapest to adapt and the least useful out of the box.

The distinction matters for design (Part XVII): a generative model proposes sequence, a track predictor scores it, and the two must not share training data or the evaluation is circular (Ch. 154).
