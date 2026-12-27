# Chapter 472 - Benchmarks of the Field

- [The major benchmarks and what each actually measures](#the-major-benchmarks-and-what-each-actually-measures)
- [Construction](#construction)
- [Maintenance](#maintenance)
- [Saturation and what it means](#saturation-and-what-it-means)
- [Retirement, done properly](#retirement-done-properly)
- [How to use a benchmark](#how-to-use-a-benchmark)

A benchmark is a social institution as much as a dataset: it coordinates what a field competes on, and its construction decides what counts as progress. This chapter surveys the benchmarks that have governed the areas in this book, and treats construction, maintenance, saturation and retirement as the properties that determine whether a benchmark's numbers mean anything.

## The major benchmarks and what each actually measures

**CASP and CAPRI.** Protein structure and complex prediction, run as blind biennial prediction rounds against structures solved but unpublished at prediction time. CASP is the field's exemplary benchmark and the reason is its design: prospective, blind, with targets released on a schedule and assessed by independent assessors. It cannot be gamed by split selection because the analyst does not have the answer. CASP14's result for AlphaFold2 was credible precisely because of this design, and no in-silico benchmark in this book has comparable standing.

**ProteinGym.** A standardized collection of deep mutational scanning assays for variant-effect prediction, with substitution and indel benchmarks across many proteins, standardized splits including homology-aware and position-based ones, and zero-shot and supervised tracks. Its value is in the splits and the breadth; its limitation is that the assays are heterogeneous in what they measure (binding, stability, fluorescence, growth), so a single leaderboard number averages over incommensurable quantities.

**DART-Eval.** A benchmark suite for DNA regulatory sequence models, built explicitly around the observation that sequence models' reference-sequence performance does not predict their variant-effect performance. Its tasks are ordered by difficulty from counting motifs to predicting variant effects on regulatory activity, with matched negatives and attention to the confounds (GC content, repeat content) that let a model score well without regulatory understanding.

**GIAB** (Genome in a Bottle). Benchmark variant call sets with confident regions for a small number of extensively characterized human samples. The confident-region concept is the important methodological contribution: a variant caller is scored only where the truth set is trustworthy, which makes the comparison fair and also means performance in hard regions — segmental duplications, satellites, the regions T2T assembly opened (Ch. 29) — is systematically unmeasured.

**CAMI** (Critical Assessment of Metagenome Interpretation), now CAMI2. Simulated metagenomes with known composition, for assembly, binning and taxonomic profiling. Simulation is both its enabling choice and its limitation (Ch. 474).

**NovoBench** and related *de novo* peptide sequencing benchmarks; **PertEval-scFM** for perturbation-response evaluation of single-cell foundation models; **VCBench** in both its senses (Ch. 439); **CRISPR off-target test sets**, whose defects are the subject of Ch. 423; **nucleic-acid screening test sets** (Ch. 500, Ch. 501); and the **DREAM challenges**, which pioneered the community-challenge format in systems biology and established the repeated finding that ensembles of submitted methods beat any individual method.

## Construction

Four decisions determine a benchmark's validity, and the first two are where most failures originate.

**The split.** Homology-aware, chromosome-held-out, temporal, or grouped on whatever the biological unit is (Ch. 14). A random split on biological sequence data measures retrieval.

**The negatives.** This is the most under-appreciated source of error, and the leakage audits quantified it: six models fine-tuned on GUE's constructed negatives rather than matched genome windows scored lower on matched genomic negatives by 0.15 and 0.41 AUROC for shuffled and segment-substituted negatives respectively, and by 0.14 and 0.31 on independent GC-matched test sets (Ch. 14). Constructed negatives — shuffled sequences, dinucleotide-preserving shuffles, random genomic windows — each induce a different and learnable artefact, and the choice can dominate the benchmark's apparent difficulty.

**The metric.** Must match the prevalence and the decision. Average precision rather than AUROC at low prevalence (Ch. 420); delta-space rather than state-space correlation for perturbation (Ch. 439); within-unit as well as pooled.

**The baselines.** A benchmark that does not ship no-model baselines invites every subsequent paper to omit them. The leak-rule baseline — nearest-neighbour label copying — is the one that exposed the genomic benchmarks' problems, and it belongs in every release.

```python
import numpy as np

def nearest_neighbour_leak_rule(train_X, train_y, test_X, similarity):
    """The no-model baseline every sequence benchmark should ship.

    Copy the label of the most similar training example. If this matches a
    published model, the benchmark measures homology retrieval rather than
    learned biology.
    """
    preds = []
    for x in test_X:
        sims = np.array([similarity(x, t) for t in train_X])
        preds.append(train_y[int(np.argmax(sims))])
    return np.array(preds)

def negative_set_sensitivity(fit_fn, score_fn, positives, negative_sets: dict):
    """Refit and rescore under each negative-construction scheme.

    A benchmark whose ranking changes across negative schemes is measuring the
    negatives. Report the matrix, not one cell.
    """
    out = {}
    for train_name, train_neg in negative_sets.items():
        model = fit_fn(positives, train_neg)
        out[train_name] = {test_name: float(score_fn(model, positives, test_neg))
                           for test_name, test_neg in negative_sets.items()}
    return out
```

The `negative_set_sensitivity` matrix is the diagnostic to run before trusting any binary sequence benchmark: the diagonal is the within-scheme score and the off-diagonal is what the model learned about the negatives rather than the positives.

## Maintenance

A benchmark is software and data with a maintenance burden, and the failure modes of neglect are specific. Identifiers drift as reference assemblies and annotations update, so a benchmark pinned to GRCh37 silently measures a different thing on GRCh38 coordinates. Links rot. The evaluation code's dependencies break. New data overlapping the test set enters public repositories, so a benchmark released in 2023 may be in the pretraining corpus of every model evaluated on it in 2026 — which is the contamination problem and is why temporal splits degrade with time.

The practices that address this: version the benchmark, pin the reference and annotation releases, ship the evaluation as a container, and publish a contamination statement naming which public data the test set overlaps.

## Saturation and what it means

A benchmark saturates when the top scores cluster near the ceiling and differences between methods fall below the benchmark's own noise. Three distinct situations get described as saturation, and they call for different responses.

**The task is solved.** Rare and identifiable: performance matches the measurement's reliability. Single-domain protein structure prediction approached this.

**The benchmark is exhausted but the task is not.** Scores are high because the benchmark's examples are easy or leaky, while the underlying capability is not achieved. The variant-effect case is the clear one: high reference-sequence performance coexists with poor variant-effect performance, which is why DART-Eval separates them.

**The benchmark has been overfitted by the community.** Repeated evaluation on a public test set is model selection on that test set, distributed across a field. The symptom is that gains on the benchmark do not transfer to a fresh benchmark of the same task.

Distinguishing these requires a held-out benchmark of the same task, which is the function a new release serves. A field that retires a saturated benchmark without replacing it loses the measurement.

## Retirement, done properly

Benchmarks are abandoned rather than retired, which destroys information. The practice worth adopting:

```python
def retirement_record(name, versions, final_leaderboard, leak_audit,
                      successor=None):
    """What a retirement should publish, so the measurement is not lost."""
    return {
        "benchmark": name,
        "versions": versions,
        "reason": "saturated | superseded | invalidated | unmaintained",
        "final_top_scores": final_leaderboard,
        "no_model_baseline_score": leak_audit["leak_rule_score"],
        "fraction_of_reported_gain_clearing_baseline": leak_audit["frac_clearing"],
        "known_defects": leak_audit["defects"],
        "contamination": leak_audit["public_overlap"],
        "successor": successor,
        "guidance": "whether published numbers remain comparable, and to what",
    }
```

The field's accumulated experience is in those fields, and it is currently in nobody's possession: when a benchmark is quietly dropped, the knowledge of why — that its negatives were constructed, that its split was random, that its gains did not clear a leak rule — is lost, and the next benchmark repeats the construction.

## How to use a benchmark

**For model development:** use several, with different split protocols and different negative constructions, and treat agreement across them as the signal.

**For a claim about capability:** a benchmark number supports a claim only alongside the no-model baseline, the split protocol, and a statement of contamination. For a capability claim that matters, a prospective evaluation is the standard (Ch. 471).

**For choosing a model for a task:** the benchmark closest to the task's own split structure and prevalence, and a local evaluation on the actual data, which is usually cheap and is more informative than any leaderboard.

**For judging a field's progress:** the trajectory on a benchmark that has been audited, with the audited fraction stated. Progress on GUE since release is a mixture of learned biology and leak exploitation whose proportions the published numbers cannot separate; progress on Genomic Benchmarks mostly clears the leak rule. Those are different situations and the distinction is the whole value of the audit.
