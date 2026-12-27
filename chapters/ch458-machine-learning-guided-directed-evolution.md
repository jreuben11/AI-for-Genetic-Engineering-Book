# Chapter 458 - Machine-Learning-Guided Directed Evolution

- [The loop](#the-loop)
- [Representations](#representations)
- [Library design: the actual decision](#library-design-the-actual-decision)
- [Round-over-round gains](#round-over-round-gains)
- [Comparison with classical directed evolution](#comparison-with-classical-directed-evolution)
- [Where the advantage is real, summarized](#where-the-advantage-is-real-summarized)

Directed evolution improves a protein by iterated mutagenesis and selection. Machine-learning-guided directed evolution replaces random mutagenesis with model-designed libraries: measure a library, fit a sequence-to-fitness model, design the next library where the model predicts improvement. It is the best-validated model-guided design loop in biology, with measured results across protein engineering, capsid engineering (Ch. 431) and enzyme engineering (Ch. 450), and its advantage over classical directed evolution is real, bounded, and specific to identifiable regimes.

## The loop

1. **Round zero library.** A single-mutant scan, a random mutagenesis library, or a designed diverse library, measured by a pooled assay. This is the training set and its design determines what the model can learn.
2. **Fit a sequence-to-fitness model.** Regression from sequence to measured enrichment or activity.
3. **Design round *n+1*.** Select or generate sequences predicted to improve, within a constraint on distance from the measured set.
4. **Measure, refit, repeat.** Three to six rounds is typical.

```python
import numpy as np

def enrichment_from_counts(pre: np.ndarray, post: np.ndarray, pseudocount: float = 1.0):
    """Log-enrichment with its standard error; the label a pooled assay produces.

    The SE matters: a variant read 5 times pre-selection has an enrichment
    estimate too noisy to train on, and filtering by read depth is the most
    effective single preprocessing step for this data.
    """
    p = (pre + pseudocount) / (pre + pseudocount).sum()
    q = (post + pseudocount) / (post + pseudocount).sum()
    le = np.log(q) - np.log(p)
    se = np.sqrt(1.0 / (pre + pseudocount) + 1.0 / (post + pseudocount))
    return le, se

def filter_by_precision(le, se, max_se=0.5):
    """Keep variants whose enrichment is measured precisely enough to be a label."""
    return np.where(se <= max_se)[0]
```

## Representations

The representation determines how far the model can generalize from the measured library.

**One-hot.** A linear model on one-hot encoding is an additive model over single-mutation effects, fitted exactly. It is the correct baseline, it is often close to the best model, and it extrapolates to unmeasured combinations of measured mutations — which is the extrapolation that matters most in round two.

**One-hot plus pairwise.** Adds epistasis between measured positions. The parameter count is quadratic and the data rarely support it beyond the top positions; restricting pairs to positions with large single effects is the standard reduction and is well justified, because epistasis is concentrated among beneficial mutations.

**Protein-language-model embeddings.** A pretrained embedding places the variant in a space where functionally similar sequences are nearby, which supplies information the measured library does not contain. The measured benefit is largest in the low-data regime — with a few dozen labels, a pLM embedding plus ridge regression substantially outperforms one-hot — and shrinks as labels accumulate, because one-hot plus enough data captures the same local structure.

**Zero-shot pLM scores as a prior.** Masked-marginal log-likelihood ratios predict variant effects with no labels at all. Their correlation with measured fitness across deep mutational scans is modest and positive, which makes them a useful prior for library design in round zero and a weak predictor thereafter.

```python
from sklearn.linear_model import RidgeCV
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"

def onehot_variants(seqs, wt):
    """Mutation-indicator encoding: columns are (position, amino acid) pairs
    observed in the library, which is far smaller than L x 20."""
    muts = sorted({(i, s[i]) for s in seqs for i in range(len(wt)) if s[i] != wt[i]})
    index = {m: j for j, m in enumerate(muts)}
    X = np.zeros((len(seqs), len(muts)), dtype=np.float32)
    for r, s in enumerate(seqs):
        for i in range(len(wt)):
            if s[i] != wt[i]:
                X[r, index[(i, s[i])]] = 1.0
    return X, muts

def fit_additive(seqs, y, wt, weights=None):
    """Additive model with per-mutation coefficients; the baseline to beat."""
    X, muts = onehot_variants(seqs, wt)
    m = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(X, y, sample_weight=weights)
    return m, muts, dict(zip(muts, m.coef_))

def design_combinations(mut_effects, wt, k_max=5, top_positions=12, n=20_000, rng=None):
    """Combine the best single mutations, one per position, respecting a budget.

    This is where an additive model earns its keep: it extrapolates from
    measured singles to unmeasured combinations, which is the extrapolation
    with the strongest empirical support.
    """
    rng = rng or np.random.default_rng(0)
    best = sorted(mut_effects.items(), key=lambda kv: -kv[1])[:top_positions]
    out = set()
    while len(out) < n:
        k = rng.integers(1, k_max + 1)
        pick = rng.choice(len(best), size=k, replace=False)
        chosen = [best[i][0] for i in pick]
        if len({p for p, _ in chosen}) != len(chosen):       # one mutation per position
            continue
        s = list(wt)
        for p, a in chosen:
            s[p] = a
        out.add("".join(s))
    return sorted(out)
```

## Library design: the actual decision

With a pooled oracle, each round's decision is a library of 10⁴-10⁷ sequences, and three properties determine its value.

**Predicted-fitness mass.** Sequences the model expects to be good. Pure exploitation produces a library concentrated in one basin.

**Diversity.** A pooled assay measures everything in the library at once, so diversity is nearly free — the marginal cost of a more diverse library is zero, while the information gained is large. This is the structural difference from sequential optimization and the reason library design favours much more exploration than an acquisition function would select.

**Constructibility.** The library must be synthesizable: oligo pool length limits, degenerate-codon schemes (NNK, NNS, or custom), and assembly constraints. A design specified as an arbitrary sequence set costs orders of magnitude more to build than one specified as a degenerate codon pattern, so the design is frequently constrained to patterns rather than to sets.

```python
def nnk_library_size(positions: int) -> dict:
    """NNK degenerate codon: 32 codons, 20 amino acids + 1 stop per position.

    Cheap to synthesise and inefficient: stop codons and uneven amino-acid
    representation. Custom 'trimer' mixes avoid both at higher cost.
    """
    return {"dna_variants": 32 ** positions,
            "aa_variants": 21 ** positions,
            "stop_free_fraction": (20 / 21) ** positions}

def design_degenerate(mut_effects, wt, n_positions=6, codons_per_pos=4):
    """Specify a library as per-position amino-acid subsets, which is what an
    oligo pool can cheaply encode."""
    by_pos = {}
    for (p, a), e in mut_effects.items():
        by_pos.setdefault(p, []).append((a, e))
    best_pos = sorted(by_pos, key=lambda p: -max(e for _, e in by_pos[p]))[:n_positions]
    spec = {p: [wt[p]] + [a for a, _ in sorted(by_pos[p], key=lambda t: -t[1])
                          [: codons_per_pos - 1]] for p in best_pos}
    size = 1
    for v in spec.values():
        size *= len(v)
    return {"positions": spec, "library_size": size}
```

## Round-over-round gains

The measured pattern across published campaigns: gains are multiplicative per round and diminish, with most of the total improvement in the first two model-guided rounds. Reported total improvements span a wide range — a factor of a few to a few orders of magnitude depending on the objective and how far the starting point was from optimal.

The determinant of the magnitude is how unoptimized the objective was at round zero. A novel objective that nobody has engineered before — a new capsid trait, an enzyme on a new substrate, a manufacturing property — has large accessible gains, and machine-learning-assisted directed evolution on such objectives reports dramatic improvements. An objective that has been subject to decades of engineering has small accessible gains, and the method delivers correspondingly little.

This is not a criticism of the method; it is the correct prior for planning a campaign. The question to ask before starting is how much headroom exists, and the honest answer usually comes from the distribution of the round-zero library: if the library's best member already matches the best-reported value for the objective, the headroom is small.

## Comparison with classical directed evolution

Where the model-guided version wins:

**Sample efficiency per round.** A model-designed library has a far higher fraction of functional and improved variants than a random-mutagenesis library, where most variants are neutral or deleterious. Measured hit-rate improvements of an order of magnitude are common.

**Multi-objective campaigns.** Classical directed evolution optimizes whatever the selection selects for. A model can score several objectives, and conjunctive screening over several models is where the largest measured advantage lies (Ch. 431: 88.4% versus 2.6% satisfying six criteria jointly). This is the clearest case where the method does something classical evolution cannot.

**Combining distant mutations.** Random mutagenesis explores locally; a model trained on single mutants proposes combinations of mutations that random mutagenesis would reach only after many rounds.

Where it does not win:

**Discovering mechanisms the data do not contain.** A model trained on a library cannot propose a mutation class the library did not sample. Classical evolution with high mutational load and large population size occasionally finds solutions outside the designed space; a model-designed library cannot.

**When the assay is the bottleneck.** If the campaign is limited by assay throughput rather than by library quality, improving the library does not help.

**Epistatic landscapes with deep valleys.** A model fitted on a local neighbourhood predicts a smooth landscape and cannot see a distant optimum across a fitness valley. Both methods fail here; neither is a remedy.

## Where the advantage is real, summarized

The method's advantage is concentrated in: objectives with substantial headroom, multi-objective requirements, and campaigns where pooled measurement makes diverse library design nearly free. Its advantage is marginal on: heavily optimized single objectives, campaigns limited by assay throughput, and any setting where the round-zero library's best member is already at the state of the art.

Reported results should be read with the Ch. 453 decomposition: improvement over the parent, improvement over the round-zero library's best member, and the random-library baseline at the same total budget. The second is what the model contributed, and it is the figure most often absent.
