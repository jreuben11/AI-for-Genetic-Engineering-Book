# Chapter 125 - Scaling Laws and Data Regimes in Biology

- [The standard form and what it assumes](#the-standard-form-and-what-it-assumes)
- [Redundancy and effective dataset size](#redundancy-and-effective-dataset-size)
- [Protein language model scaling](#protein-language-model-scaling)
- [Genomic model scaling](#genomic-model-scaling)
- [Compute-optimal training under redundancy](#compute-optimal-training-under-redundancy)
- [The entropy floor](#the-entropy-floor)

## The standard form and what it assumes

Neural scaling laws state that cross-entropy loss falls as a power law in model parameters $N$, dataset size $D$ and compute $C$:

$$L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}$$

with $E$ an irreducible entropy floor. Under a compute budget $C \approx 6ND$, the optimum allocates $N$ and $D$ in a fixed ratio, which is the Chinchilla result. Three assumptions underlie the derivation, and all three are violated by biological sequence data.

**Samples are independent.** The derivation treats $D$ as a count of independent draws from a fixed distribution. Genomes and proteins are related by descent, so a corpus of $D$ tokens contains far fewer than $D$ tokens of independent information.

**The data distribution is stationary.** Text corpora grow by addition of new text from the same process. Sequence databases grow non-uniformly: a model organism, a pathogen of current interest, or a clade targeted by a sequencing consortium can gain orders of magnitude of coverage in a year, shifting the corpus composition rather than enlarging it proportionally.

**Loss predicts downstream capability.** In NLP, lower loss reliably means better downstream performance. For biological sequence models this link is much weaker, and in several measured cases it breaks.

## Redundancy and effective dataset size

Phylogenetic redundancy is the dominant correction. UniRef and GTDB are clustered precisely because raw sequence counts are dominated by near-duplicates: thousands of *E. coli* genomes differ from each other by a fraction of a percent, and a model trained on all of them sees one genome many times. The standard clustering thresholds — UniRef90, UniRef50, GTDB species representatives — are crude attempts to define effective dataset size, and the choice of threshold changes both the nominal token count and the model's behaviour.

A useful empirical handle: the compressibility of a corpus predicts its data-dependent scaling behaviour, with gzip compression ratio serving as a measure of redundancy that modifies the fitted exponents (Pandey, arXiv:2405.16684). A biological corpus is far more compressible than text, and the practical consequence is that the data-side exponent $\beta$ is effectively smaller — more tokens buy less.

The effect is visible in design decisions already discussed. Evo 2's OpenGenome2 deliberately includes ~602 Gnt of eukaryotic genic windows as a separate component alongside ~6.98 Tnt of whole eukaryotic genomes, because the whole-genome component is dominated by repeat and intergenic sequence whose redundancy is high and whose functional density is low (Ch. 119). The Nucleotide Transformer ablations found that 3,202 human genomes add less than 850 species, which is the same observation: within-species population variation is almost entirely neutral and therefore nearly redundant for a constraint-learning objective (Ch. 117).

```python
import gzip, random

def corpus_redundancy(seqs, n_sample=2000, seed=0):
    """Compression ratio as a cheap proxy for effective dataset size.
    Compare a shuffled concatenation (cross-sequence redundancy included) against
    the sum of individually compressed sequences (within-sequence structure only)."""
    rng = random.Random(seed)
    s = rng.sample(seqs, min(n_sample, len(seqs)))
    joint = len(gzip.compress("".join(s).encode(), 9))
    separate = sum(len(gzip.compress(x.encode(), 9)) for x in s)
    raw = sum(len(x) for x in s)
    return {"raw_bytes": raw,
            "joint_ratio": raw / joint,            # higher means more redundancy
            "separate_ratio": raw / separate,
            "cross_sequence_gain": separate / joint}   # >1 means sequences repeat each other
```

`cross_sequence_gain` is the number worth reporting next to a token count in any paper claiming a corpus size. A corpus of $10^{12}$ tokens with a cross-sequence gain of 20 is not comparable to a text corpus of $10^{12}$ tokens.

## Protein language model scaling

The protein case is the best measured, and it is messier than the NLP case.

Fitting NLP-style scaling methodology to pLMs (arXiv:2406.07249) finds that model size scales sublinearly with compute, that training loss shows a plateau, and that widely used pLMs may not be compute-optimal — with the striking data point that a 35M-parameter model trained on a reduced token set with a single pass reached perplexity comparable to ESM-2 (15B) and xTrimoPGLM (100B). Whatever the 15B and 100B models are buying, it is not perplexity.

Scaling data rather than parameters, by training on yearly UniRef100 snapshots from 2011 to 2024 and measuring protein function prediction (arXiv:2507.22210), finds no evidence of saturation on that task: performance improves with more data, though non-monotonically, and the trend differs between unsupervised and supervised evaluation. In a $\beta$-lactamase case study, unsupervised predictions improve year over year but do not yet consistently beat the supervised baseline.

Against this, representation quality does *not* scale cleanly: within the same model family, downstream task performance plateaus or decreases with scale for many tasks, which is the phenomenon that reverse distillation (arXiv:2603.07710) and related techniques attempt to repair. Larger models also represent the long tail unevenly — viral proteins, which are underrepresented and divergent, occupy a measurably different region of the embedding geometry across ESM sizes (arXiv:2606.12609), and combining genomic with metagenomic protein atlases changes performance on functionally diverse families (bioRxiv 10.64898/2026.08.14.744703).

Memorisation is the other confound. Pseudoperplexity on training sequences probes memorisation in pLMs directly (bioRxiv 10.64898/2026.06.08.730685), and the question it raises is whether improved perplexity on held-out UniRef reflects generalisation or recall of near-duplicates that clustering failed to remove.

The coherent summary: perplexity scales, representations do not scale reliably, and the gap between them is where the redundancy sits. For a practitioner choosing a model, this means benchmarking candidate models on the actual downstream task rather than selecting the largest, and it is why a 650M ESM-2 checkpoint remains the default in many pipelines over the 15B one (Ch. 127).

## Genomic model scaling

Direct scaling studies for gLMs are thinner, but the available evidence points the same way. Evo 2 trains 1B, 7B and 40B models on 1T, 2.4T and 9.3T tokens respectively — roughly 1,000, 370 and 230 tokens per parameter, so the larger models are relatively less data-rich, which the compute-optimal analysis would call under-trained on data. The reported 20B checkpoint matching 40B-level performance suggests that the 40B model is not on the efficient frontier.

On the capability side, the audit results of Ch. 122 bear directly on scaling: if a $k$-mer composition baseline is competitive on most classification tasks and nearest-neighbour lookup beats published scores on 24 of 86, then measured downstream performance is a weak instrument for detecting what additional scale provides. A scaling curve plotted against a leaky benchmark measures how fast the model learns to exploit the leak.

The two capabilities that do appear to require scale, on present evidence, are long-context generation — Evo 2's 70% Pfam-hit rate against Evo 1's 18% on generated bacterial sequence — and transferable structural features, such as exon boundary features that carry to the woolly mammoth genome. Both are generative or representational rather than classification-benchmark results, which is consistent with the protein finding that perplexity-adjacent capabilities scale and benchmark scores do not.

## Compute-optimal training under redundancy

Practical allocation for a biological sequence model, given the above:

1. **Measure effective dataset size before fixing $N$.** Cluster at the identity threshold appropriate to the task and count cluster representatives, not raw sequences. Report cross-sequence compression gain.
2. **Prefer breadth to depth in the corpus.** Cross-species sequence carries constraint information; within-species population variation mostly does not. Deduplicate aggressively at the clade level before deduplicating at the sequence level.
3. **Oversample the functionally dense fraction.** Genic windows, constrained elements, annotated ncRNA. A uniform sample of a eukaryotic genome is a sample of repeats.
4. **Separate the context schedule from the scaling budget.** Long context is expensive per token and should occupy the minority of the budget, as in Evo 2's ~90/6 split between short pretraining and long midtraining (Ch. 119).
5. **Validate on a downstream task with homology-aware splits, not on held-out perplexity.** Held-out perplexity over a redundant corpus is close to training perplexity.
6. **Check whether a small model with the same data suffices.** The 35M-versus-15B perplexity result and DART-Eval's ab initio baselines (Ch. 124) are the standing reminder that the answer is frequently yes.

## The entropy floor

The irreducible term $E$ has a biological interpretation worth stating. A genome contains sequence that is not under selection — neutral drift, recent insertions, polymorphism — and this component is genuinely unpredictable from any amount of data or parameters. The loss floor for a genomic model is therefore set by the neutral fraction, which varies by species and by genomic compartment: a compact bacterial genome with ~90% coding has a lower floor than a mammalian genome with ~1.5% coding, and per-compartment perplexity is far more informative than genome-wide perplexity.

The consequence for interpreting a loss curve: a model whose genome-wide perplexity has plateaued may still be improving substantially on the constrained fraction, and a model whose genome-wide perplexity is improving may be getting better only at repeat grammar. Stratified evaluation by annotation class is the only way to distinguish these, and it is reported far less often than it should be.
