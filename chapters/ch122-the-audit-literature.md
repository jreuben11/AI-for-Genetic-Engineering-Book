# Chapter 122 - The Audit Literature

- [Reported blind spots in frontier models](#reported-blind-spots-in-frontier-models)
- [Trivial baselines](#trivial-baselines)
- [Why these confounds exist](#why-these-confounds-exist)
- [Benchmark fragmentation](#benchmark-fragmentation)
- [Interpretability claims](#interpretability-claims)
- [Memorisation](#memorisation)
- [How to read a capability claim](#how-to-read-a-capability-claim)

A capability claim about a genomic foundation model has three parts: a benchmark, a baseline, and a split. The audit literature attacks all three. How far each attack reaches varies by task, and the per-task breakdown rather than the headline is where the information is. This matters directly for engineering practice: a design pipeline is only as sound as its oracle, and an oracle whose benchmark score comes from leakage will fail silently on designed sequence, which by construction has no homolog in the training set.

## Reported blind spots in frontier models

Controlled benchmarks built on well-characterised nuclear and mitochondrial features (Mathur & Sachidanandam, bioRxiv 10.64898/2026.03.10.710786) show Evo 2 achieving strong aggregate performance on mitochondrial variants (AUROC 0.927) while failing systematically on specific, well-understood constraints. Two failures are diagnostic.

**Short-range signals.** Codon usage bias is a local, strongly conserved property with direct consequences for translation. Evo 2 does not capture it, despite having single-nucleotide resolution and megabase context — the model's capacity goes to the scales where probability mass lives, not to the scales where small amounts of strongly constrained signal live (Ch. 116). A model whose receptive field spans a chromosome can still be blind to a 3 bp periodicity.

**Spurious context sensitivity.** Changing flanking sequence, with no change to the variant itself, can flip pathogenic tRNA variants to benign. This is a sharper result than low accuracy: the prediction depends on sequence the biology says is irrelevant, so the model is scoring sequence regularity rather than biological constraint. The authors conclude that performance "may rely more heavily on learned sequence regularities than on the biological constraints governing variant function", and challenge zero-shot pathogenicity claims on that basis.

A related finding concerns the most severe variants. Zero-shot likelihood scoring from large gLMs has been reported to drop on the variant classes with the largest functional consequence, which is the opposite of the expected monotone relationship and is unexplained by the likelihood-ratio argument of Ch. 116. Where the severe variants are also the rarest in training, a density model may simply be extrapolating.

**Flanking-sensitivity probe.** Two lines of code test the second failure mode on any model:

```python
import numpy as np

def flank_sensitivity(score_fn, core: str, var_pos: int, ref: str, alt: str,
                      flanks, n=32, rng=np.random.default_rng(0)):
    """Variance of the variant score across randomised flanks.
    score_fn(window, pos, ref, alt) -> float. A well-behaved model gives low spread."""
    out = []
    for _ in range(n):
        L = "".join(rng.choice(list("ACGT"), flanks))
        R = "".join(rng.choice(list("ACGT"), flanks))
        out.append(score_fn(L + core + R, flanks + var_pos, ref, alt))
    return float(np.mean(out)), float(np.std(out)), float(np.ptp(out))
```

Report the range alongside the mean. If the range across random flanks exceeds the gap between the model's pathogenic and benign score distributions, the per-variant score is not usable.

## Trivial baselines

The strongest audits are the ones that replace the model entirely.

**Composition.** Across 57 genomic classification datasets plus two gene-expression regression tasks, frozen embeddings from five DNA foundation models were compared with normalised $k$-mer frequency features (University of Florence, arXiv:2610.15711). Simple $k$-mer features remain competitive with most of the models. Concatenating embeddings with global 6-mer features, NTv3 improves 46 of 57 datasets with a mean $\Delta$MCC of +0.072, Caduceus gives smaller gains, and the remaining models do not improve mean MCC at all. The appropriate reading is that for most classification tasks in this space, nucleotide composition is most of the signal, and the marginal contribution of $10^8$-$10^{10}$ parameters of pretraining is measured in hundredths of MCC.

**Position.** For bacterial operon prediction, gene position alone beats every language model compared (Tomar, alphaXiv preprint `2612.gene-position-genomic-model-benchmarks`); a simple intergenic-distance rule does the same (Tomar, alphaXiv preprint `2612.distance-rule-genomic-language-models-operon-prediction`). On operons labelled independently from nanopore reads of expressed genes — labels constructed without reference to genome layout — no model gains more than 0.002 AUROC over position. For eukaryotic long-range tasks, a distance baseline matches or beats most published DNA language models on most tasks. On BacBench genome-level tasks, genomic relatedness explains much of the reported performance.

**Lookup.** On widely used DNA benchmarks, train-test overlap or negatives constructed from positives allow a simple rule or a nearest-training-item lookup to beat the best published score on 24 of 86 tasks (Tomar, alphaXiv preprint `2612.genomic-benchmark-leak-detection`) — a minority of tasks, and on most tasks no leak rule comes close. Ch. 14 gives the full accounting, including the finding that constructed negatives, not homology, carry the large effect. A nearest-neighbour baseline that copies the label of the most similar training item is not a model of biology; where it wins, the benchmark is measuring retrieval.

Signal does survive these controls in places: on gene-level tasks, likely from gene identity and neighbouring genes; on STRING interaction labels beyond position; and in DNA LMs fine-tuned on a causal eQTL task — though the authors note the surviving signal is often not specifically genomic. The `seqleak` tool releases the position baseline and the associated metrics.

## Why these confounds exist

They are not carelessness; they follow from how the data are organised.

**Genomes are related by descent.** A random train/test split over sequences puts homologs on both sides. The model does not need to learn constraint if it can recognise a near-copy (Ch. 14). Clustering by sequence identity, splitting by chromosome, or splitting by taxon are the corrections, and they lower reported numbers substantially.

**Labels are derived from annotation, and annotation is derived from sequence.** If a benchmark's positive examples are annotated promoters and the annotation pipeline used motif content to call them, a model that detects motif content reproduces the annotation rather than the biology. This is why author-constructed labels from independent measurements — nanopore reads of expressed genes rather than annotated operons — are worth more than curated label sets, and why they yield much smaller model-versus-baseline gaps.

**Negatives are often constructed from positives.** Shuffling or dinucleotide-shuffling a positive to make a negative creates a discriminable compositional difference, and a classifier learns the construction procedure rather than the biology. This is the largest measured effect in the leakage audits — models fine-tuned on GUE's constructed negatives score markedly lower when tested on matched genomic negatives (Ch. 14). Matched genomic background is the correct negative set and is harder to assemble.

**Position carries information the model does not need to earn.** In a bacterial genome, functionally related genes are adjacent; in a eukaryotic genome, regulatory interaction probability decays with distance. Any model given coordinates, or any input from which coordinates can be inferred, gets this for free, and a benchmark that does not hold position fixed cannot distinguish learned biology from learned layout.

## Benchmark fragmentation

Beyond confounding, the field's benchmarks are not comparable: fragmented task sets, incompatible evaluation protocols and task-specific reporting mean that claims of superiority frequently cannot be checked against one another (GENEB, arXiv:2606.04525). Unified efforts (GUE, Ch. 117; BEND, arXiv:2311.12570; BEND 2.0, Bjerregaard et al., arXiv:2611.03806) exist precisely to impose a common protocol. Predictors also differ in which variants they score at all, so published accuracies are computed over different variant sets and a comparison can be decided by variants one predictor never scored (Ch. 121).

BEND 2.0 reframes the question for design rather than classification (arXiv:2611.03806): across eight tasks on five experimental datasets, it finds that model choice and representation-access method both matter; linear readouts on frozen representations match or exceed models' native outputs and transfer across assays and genes; functional post-training substantially improves capability; strong prediction of *average* effects conceals weaker prediction of *context-specific* effects; and accurate prediction of combined mutation effects does not imply accurate prediction of their interactions. In design tasks, model predictions reduce the number of candidates needed to find a desired response but leave substantial headroom, particularly for context-specific and multi-cell objectives.

The epistasis point is the one that most directly limits Part XVII. A design pipeline composes edits; a model that predicts each edit's marginal effect well and their interaction poorly will propose combinations that do not behave as scored, and the error grows with the number of edits.

## Interpretability claims

Sparse autoencoders recover recognisable features from Evo 2 (Ch. 119), and the woolly-mammoth transfer is a genuinely strong result. The audit counterpoint is that feature recovery and mechanism are different claims: high-gain gated-FFN rows recur across text and genomic foundation models (arXiv:2609.17599), and structural regularity of this kind does not establish that the structures are mechanistically used in predictions. SAE analysis finds units correlating with annotations one already possesses; it does not show those units are causally load-bearing, which requires intervention (ablation, activation patching) and a measured change in the model's behaviour on the corresponding task (Ch. 477).

## Memorisation

Because generation is one of the headline capabilities, what a generative gLM reproduces from training matters. Outputs from short prefixes can be traced back to training sequences through the generation interface (arXiv:2610.15396), which bears on two separate concerns: a designed sequence that is actually a memorised natural sequence is not a design, and a model trained on restricted or consented sequence can emit it. Any generative design campaign should therefore screen outputs against the training corpus by alignment, not only by model likelihood (Ch. 154).

## How to read a capability claim

A checklist that disposes of most of the failures above:

1. **What is the baseline?** $k$-mer composition, position/distance, and nearest-training-item lookup. If the paper does not report them, compute them; they are cheap.
2. **How was the split made?** Random over sequences is uninformative. Require homology-aware clustering, chromosome holdout, or taxon holdout, and check whether the held-out set contains homologs of training items.
3. **Where did the labels come from?** Independent measurement beats curated annotation. If labels derive from a sequence-based annotation pipeline, the benchmark may be measuring that pipeline.
4. **How were negatives constructed?** Shuffled positives are not negatives.
5. **Is position held fixed?** If not, position is a candidate explanation for the whole result.
6. **Is the comparison like-for-like?** Same variants, same summary statistic (Ch. 120), same coverage.
7. **Does the aggregate hide the stratum of interest?** Per-class and per-region breakdowns, especially for rare and severe variants.
8. **For a design oracle: is it independent of the generator?** Shared training data or shared splits make the evaluation circular (Ch. 154).
9. **Does the result survive a flanking-sequence randomisation?** If not, the score is reading irrelevant context.
10. **For generated sequence: has it been aligned against the training corpus?** Memorisation presents as novelty under likelihood-based novelty metrics.

None of this implies that genomic foundation models do not work. AlphaGenome's eQTL recovery at matched precision, Evo 2's exon-structure transfer to an unseen species, and RAGenome's variant-effect AUROC at 168M parameters are results that survive scrutiny. It implies that the fraction of published headline numbers attributable to learned biology is smaller than the headline numbers suggest, and that the fraction is recoverable only by running the baselines.
