# Chapter 154 - Evaluating Generated DNA

- [Four questions](#four-questions)
- [Plausibility](#plausibility)
- [Novelty](#novelty)
- [Function](#function)
- [The circularity problem](#the-circularity-problem)
- [A reporting checklist](#a-reporting-checklist)

## Four questions

Any generated sequence must answer four separate questions, and no single metric addresses more than one.

**Is it plausible?** Does it resemble the class of sequence it is meant to belong to — correct composition, motif content, length distribution, local structure?

**Is it novel?** Is it genuinely new, or reproduced from training data?

**Does it work?** Does it have the intended function?

**Is the evidence independent?** Do the measurements supporting the claim come from sources that could have falsified it?

The last is the one most often failed, and it is the subject of most of this chapter.

## Plausibility

**Likelihood.** The probability of the sequence under a generative model not used in the design. Reported as per-nucleotide log-likelihood or perplexity, compared against the distribution for natural sequence of the same class. A generated element whose likelihood is far below the natural range is unlikely to behave as a natural element does; one far *above* the natural range is typically a low-complexity or repetitive sequence that the model finds easy, not a better element.

**Motif distribution divergence.** Scan with a motif database (JASPAR, HOCOMOCO) and compare the motif-frequency distribution to held-out natural sequence by Jensen-Shannon divergence. The essential control is the natural train-versus-test divergence as the floor: DNA-Diffusion reports 0.101 for generated-versus-test against 0.048 for train-versus-test (bioRxiv 2024.02.01.578352; Ch. 150), which makes the number interpretable in a way that 0.101 alone would not.

**$k$-mer statistics.** Given that $k$-mer composition alone is competitive with foundation models on most genomic classification tasks (Ch. 122), $k$-mer divergence against natural sequence is both a cheap plausibility check and a check on whether an oracle's favourable prediction is explained by composition.

**Grammar checks.** Motif count, spacing and orientation against the arrangements seen in natural elements of the class — the quantities the fly enhancer campaign found to be determinative, with activator sites within ~100 bp and specific preferred offsets (Ch. 149). A design with the right motifs in the wrong arrangement is detectable here and nowhere else.

```python
import numpy as np
from collections import Counter

def kmer_js(seqs_a, seqs_b, k=6):
    """Jensen-Shannon divergence between k-mer distributions, in bits.
    Always report the natural train-vs-test value as the floor."""
    def dist(seqs):
        c = Counter()
        for s in seqs:
            for i in range(len(s) - k + 1):
                c[s[i:i + k]] += 1
        keys = sorted(set(c))
        return c, keys
    ca, _ = dist(seqs_a); cb, _ = dist(seqs_b)
    keys = sorted(set(ca) | set(cb))
    p = np.array([ca.get(x, 0) for x in keys], float); p /= p.sum()
    q = np.array([cb.get(x, 0) for x in keys], float); q /= q.sum()
    m = 0.5 * (p + q)
    kl = lambda u, v: np.sum(np.where(u > 0, u * np.log2(u / v), 0.0))
    return float(0.5 * kl(p, m) + 0.5 * kl(q, m))

def complexity(seq: str):
    """Low-complexity output is the commonest plausibility failure of an optimiser
    that has been allowed to maximise an oracle without a likelihood term."""
    c = Counter(seq); n = len(seq)
    p = np.array([v / n for v in c.values()])
    runs, worst = 1, 1
    for a, b in zip(seq, seq[1:]):
        runs = runs + 1 if a == b else 1
        worst = max(worst, runs)
    return {"entropy_bits": float(-(p * np.log2(p)).sum()),
            "max_homopolymer": worst,
            "distinct_6mers": len({seq[i:i+6] for i in range(len(seq) - 5)}),
            "max_distinct_6mers": max(len(seq) - 5, 0)}
```

## Novelty

**Novelty must be measured by alignment, not by likelihood.** A memorised training sequence has high likelihood by construction, so any likelihood-based novelty metric scores memorisation as excellent. Training-data extraction from genomic language models has been demonstrated directly through the generation interface (arXiv:2610.15396; Ch. 122), so this is a live failure mode rather than a theoretical one.

The procedure: align every generated sequence against the training corpus and report the identity and alignment-length distribution, with natural held-out sequence as the comparator. DNA-Diffusion's numbers are the model for how to report it (Ch. 150): a mean alignment length for generated sequence well below the endogenous comparator, and a count rather than a rate for the sequences that exceed a stated overlap threshold. The phage campaign's equivalent control was showing that the base models did not recall $\Phi$X174 at any prompt length, and reporting that mutations in 13 of 16 functional genomes could not be traced to any known natural sequence (Ch. 153).

```python
import subprocess, tempfile, os

def novelty_vs_corpus(seqs: dict[str, str], corpus_db: str, threads=8):
    """Alignment-based novelty against the training corpus. Report the distribution,
    and compute the same statistic for held-out natural sequence as a comparator."""
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "q.fa")
        with open(fa, "w") as fh:
            for name, s in seqs.items():
                fh.write(f">{name}\n{s}\n")
        out = os.path.join(td, "hits.m8")
        subprocess.run(["blastn", "-query", fa, "-db", corpus_db, "-out", out,
                        "-outfmt", "6 qseqid sseqid pident length evalue bitscore",
                        "-num_threads", str(threads), "-max_target_seqs", "5",
                        "-task", "blastn", "-word_size", "11"],
                       check=True, stdout=subprocess.DEVNULL)
        best = {}
        for line in open(out):
            q, s, pid, ln, ev, bs = line.split("\t")
            rec = {"target": s, "pident": float(pid), "alnlen": int(ln),
                   "evalue": float(ev)}
            if q not in best or rec["alnlen"] > best[q]["alnlen"]:
                best[q] = rec
    return {name: best.get(name, {"target": None, "alnlen": 0, "pident": 0.0})
            for name in seqs}
```

## Function

**Independent-oracle agreement.** Score with a model that did not participate in the design. Agreement raises confidence; disagreement localises the problem. The degree to which this is meaningful depends entirely on the independence of the oracle, which is the next section.

**Stratified prediction.** Where the design has multiple objectives — on-target activity, off-target repression, dynamic range — report each separately rather than a composite score, since a composite can be satisfied by trading away the objective that matters.

**Experiment.** A reporter assay for a regulatory element, expression and function for a coding design, plaque formation or growth inhibition for a replicon. Nothing substitutes for it, and the campaigns that are persuasive are the ones that did it: 51,000 synthetic CREs measured by MPRA with natural comparators (Ch. 149), 68 transgenic fly lines, 285 synthesised phage genomes.

## The circularity problem

Designer and evaluator are frequently not independent, and the dependence is usually structural rather than incidental. The protein-design form of this, where generator and filter both descend from the PDB, is Ch. 136; what follows is specific to genomic models.

**Shared training data.** Every genomic model is trained on reference genomes and public functional assays. Enformer, Borzoi, AlphaGenome and ChromBPNet all learn from ENCODE and allied resources; AlphaGenome was trained on Borzoi's splits, so the two share held-out regions and are not independent oracles of one another (Ch. 120). An MPRA oracle and an accessibility oracle for the same cell line come from overlapping consortia with shared batch structure, peak-calling pipelines and genomic coverage.

**Shared architecture.** Two transformers over one-hot DNA with similar receptive fields make correlated errors. An agreement between them is weaker evidence than an agreement between a learned model and a thermodynamic calculation.

**Oracle used in design.** The strongest form of the problem: a sequence optimised against an oracle and then evaluated by that oracle has been measured on its own objective. Where the design used an ensemble, no member of the ensemble is independent.

**Shared conceptual frame.** All sequence-to-function models predict the assay rather than the biology (Ch. 120, Ch. 124). A design that satisfies every available model may be exploiting something all of them get wrong about the assay.

What to do about it:

| Mitigation | Independence gained |
|---|---|
| Different architecture (CNN oracle, transformer generator) | Partial: error modes differ |
| Different training data (MPRA oracle, genomic-track generator) | Substantial, where the corpora genuinely differ |
| Different modality (thermodynamic folding, physics energy) | High: no shared training data |
| Natural comparator sequences in the same assay | High: calibrates the whole measurement |
| Experiment | Complete |

The *natural comparator* row deserves more use than it gets. Running natural sequences through the identical pipeline and assay — DHS-derived and oracle-selected natural CREs alongside synthetics in the same MPRA library (Ch. 149), natural proteins alongside designs in the same expression and activity screen (Ch. 140) — calibrates everything downstream. It costs library space and nothing else, and it converts an uninterpretable success rate into a comparison.

## A reporting checklist

For a generated-sequence claim to be assessable:

1. Generator: model, training corpus, conditioning, sampling parameters.
2. Oracles: every model used in design and in evaluation, with training corpora stated, and an explicit statement of overlap between them and with the generator.
3. Plausibility: motif and $k$-mer divergence against held-out natural sequence, *with the natural train-versus-test value as the floor*.
4. Novelty: alignment-based identity distribution against the training corpus, with natural held-out sequence as comparator.
5. Diversity: pairwise identity within the generated set, and number of clusters at a stated threshold.
6. Selection: how many sequences were generated, how many passed each filter, and how many were tested — the funnel of Ch. 145.
7. Experiment: assay, natural comparators measured in the same assay, negative controls, and effect sizes rather than only pass/fail counts.
8. Failures: how many designs failed at each stage, including synthesis.

The eighth is the one that distinguishes a method report from a demonstration. A campaign reporting only its successes gives no information about what a reader attempting the same method should expect, and the measured success rates in this Part — 16 of 285 phage genomes, 4 of 96 retroaldolases, 14 of $10^5$ DNA-binding designs with model-matching specificity, 10 of 13 fly enhancers — are the numbers that make the methods usable.
