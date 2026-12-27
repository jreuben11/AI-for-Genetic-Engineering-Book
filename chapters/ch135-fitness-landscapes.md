# Chapter 135 - Fitness Landscapes

- [The object](#the-object)
- [Deep mutational scanning](#deep-mutational-scanning)
- [Epistasis](#epistasis)
- [Ruggedness and its consequence for optimisation](#ruggedness-and-its-consequence-for-optimisation)
- [Zero-shot prediction](#zero-shot-prediction)
- [Few-shot and supervised prediction](#few-shot-and-supervised-prediction)
- [Landscapes as design objectives](#landscapes-as-design-objectives)

## The object

A fitness landscape maps sequence to a scalar performance measure under a specified selection. The sequence space for a protein of length $L$ has $20^L$ points; a deep mutational scan measures a vanishing fraction of it, typically all $19L$ single substitutions and a biased sample of doubles.

"Fitness" is always assay-relative. The same protein measured for binding affinity, for catalytic turnover, for stability by proteolysis, for abundance in a cell, and for growth rescue of a knockout gives five different landscapes with different ruggedness and different optima. A model reporting "fitness" prediction is reporting correlation with one assay, and transfer between assays on the same protein is itself an open question (Ch. 15).

## Deep mutational scanning

The standard protocol: construct a library covering the desired variants, apply a selection that couples function to survival or to a sortable signal, sequence before and after, and compute each variant's log enrichment ratio

$$s_v = \log \frac{f_v^{\mathrm{post}}}{f_v^{\mathrm{pre}}}$$

normalised against wild type or against synonymous variants. Selections include binding by display and FACS, catalysis by a coupled reporter, abundance by a degron-linked fluorescent fusion, stability by proteolysis (Ch. 133), and growth complementation.

Three properties of the resulting data determine how models must be fitted. Read depth sets the noise floor, so low-frequency variants carry large errors and uniform weighting across variants is wrong. Dynamic range is bounded at both ends: variants more deleterious than the selection can resolve pile up at the floor, and the ceiling truncates improvements, making the measured landscape flatter than the real one at both extremes. And library construction biases coverage, so absence of a variant is usually a construction failure rather than a measurement.

## Epistasis

Epistasis is non-additivity: the effect of a mutation depends on the background it is made in. For a double mutant,

$$\epsilon_{ij} = s_{ij} - (s_i + s_j)$$

Two mechanisms produce it. **Specific epistasis** is a physical interaction — two residues in contact, a salt bridge, a disulfide, coupled catalytic residues. **Global** or **nonspecific epistasis** is a nonlinearity between an underlying additive trait and the measured one; the commonest case is a stability threshold, where a protein with stability above the folding threshold is fully functional and one below it is dead, so mutations appear neutral in a stable background and lethal in a marginal one.

The distinction is operationally decisive because the second kind is removable. Fitting a monotone nonlinearity from a latent additive phenotype to the measurement — a global epistasis (Otwinowski et al., *PNAS* 2018) or LANTERN-style model (Tonner et al., *Nat. Commun.* 2022) — absorbs most apparent epistasis and leaves the specific component, which is the part that encodes structure.

```python
import numpy as np
from scipy.optimize import least_squares
from sklearn.isotonic import IsotonicRegression

def fit_global_epistasis(X, y, n_iter=25):
    """Alternate between a linear latent phenotype and a monotone link.
    X: (n_variants, n_mutations) binary design matrix. y: measured fitness.
    Returns additive effects and the fitted monotone g with y ~ g(X @ beta)."""
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    g = IsotonicRegression(out_of_bounds="clip")
    for _ in range(n_iter):
        phi = X @ beta
        g.fit(phi, y)
        resid = lambda b: g.predict(X @ b) - y
        beta = least_squares(resid, beta, method="lm", max_nfev=200).x
    return beta, g

def specific_epistasis(X, y, beta, g, pairs):
    """Residual epistasis after removing the global nonlinearity. What remains is
    the physically interesting part; what was removed was a measurement effect."""
    pred = g.predict(X @ beta)
    out = {}
    for (i, j), rows in pairs.items():
        out[(i, j)] = float(np.mean(y[rows] - pred[rows]))
    return out
```

Measured coupling magnitudes from the mega-scale stability data are 0.5-1.0 kcal/mol typically and above 2 at the extreme (Ch. 133), against single-mutation effects of order 1-3 kcal/mol. Epistasis is therefore of the same order as the main effect, not a correction to it, and additive prediction of multi-mutants fails at the magnitude of the thing being predicted.

For modelling, order-resolved analysis of what interaction information survives through ESM-2 shows that strong aggregate predictive performance does not establish that higher-order interaction information is retained in the representation (Ch. 127) — which matters because multi-mutant design is where epistasis is the binding constraint, and BEND 2.0 reports the analogous finding for DNA: accurate prediction of combined mutation effects does not imply accurate prediction of their interactions (Ch. 122).

## Ruggedness and its consequence for optimisation

A smooth landscape can be climbed by single mutations. A rugged one has local optima separated by valleys, so reaching a distant optimum requires passing through less-fit intermediates — the inaccessible-pathway problem that bounds directed evolution (Ch. 7). Ruggedness is measured by the fraction of sign epistasis (mutations whose sign flips with background), by the number of local optima in a complete combinatorial landscape, and by the autocorrelation of fitness along random walks.

The engineering consequence is a split in strategy. Smooth landscapes reward greedy local search, so a model good at single-mutation effects suffices. Rugged landscapes reward jumps, so what is needed is a generative model of the functional region of sequence space rather than a gradient — which is the argument for using a pLM's sequence prior as the proposal distribution and a fitness model only as the scorer (Ch. 143).

## Zero-shot prediction

Zero-shot methods predict fitness with no measurement of the target protein, using evolutionary likelihood (Ch. 116, Ch. 128):

| Method | Basis |
|---|---|
| Independent-site conservation | Per-column frequencies from an MSA |
| EVmutation | Potts model including pairwise couplings |
| DeepSequence | VAE over the MSA, higher-order dependencies |
| GEMME (Laine et al., *Mol. Biol. Evol.* 2019) | Explicit phylogenetic/epistatic model over the MSA |
| ESM-1b/ESM-2 masked marginals | pLM likelihood, no alignment |
| Evo 2 likelihood | Nucleotide-level likelihood, works on ncRNA too (Ch. 119) |
| MSA Transformer | Learned alignment processing |

ProteinGym (Notin et al., NeurIPS 2023) is the standard evaluation: about 2.7M missense variants across 217 DMS assays plus 2,525 clinical proteins in the substitution benchmark, and about 300k mutants across 74 DMS assays plus 1,555 clinical proteins in the indel benchmark, scored by Spearman, NDCG, AUC, MCC and top-$K$ recall for zero-shot, Spearman and MSE for supervised, AUC for clinical, with results averaged across functional categories and cross-validation folds provided for substitution singles, substitution multiples and indels.

Three durable conclusions from the leaderboard's history rather than from any single number. Alignment-based and alignment-free methods are close in aggregate and differ by protein, with alignment-based methods winning where the family is deep and pLMs winning on shallow families and non-standard proteins (Ch. 128). Ensembling heterogeneous methods beats any single one. And aggregate Spearman conceals the stratification that matters: performance varies widely across functional categories, and a method that is best on stability assays need not be best on binding assays.

FLIP (Dallago et al., NeurIPS 2021 Datasets and Benchmarks, bioRxiv 10.1101/2021.11.09.467890) covers the complementary supervised case over three landscapes — GB1 at four positions, a 28-residue window of the AAV VP-1 capsid, and Meltome Atlas thermostability across 13 species — and its contribution is the splits rather than the data: one-versus-rest and two- and three-versus-rest by mutation count, and low-versus-high by fitness, which ask whether a model extrapolates to higher-order combinations and to variants fitter than anything it trained on. A random split on the same data answers neither question.

Reporting practice to insist on: per-assay and per-category results, not only the mean, and the indel benchmark separately, since indel handling is where tokenization choices break (Ch. 10).

## Few-shot and supervised prediction

Once any measurements of the target exist, supervised methods dominate. The standard architecture is a small head on frozen pLM embeddings (Ch. 121, Ch. 127), with three refinements that matter.

**Augmented models.** Concatenate the zero-shot score as an additional input feature to the supervised model. With few labels the zero-shot term carries the prediction; as labels accumulate the learned term takes over. This dominates both pure zero-shot and pure supervised in the low-data regime and costs nothing.

**Non-parametric attention over labelled neighbours.** ProteinNPT-style models (Notin et al., NeurIPS 2023) attend over the labelled training variants at inference rather than compressing them into weights, which suits the regime of a few hundred labels and allows the model to update as a campaign generates data without retraining.

**Split design.** This is where most published few-shot numbers go wrong. A random split over variants puts single mutants from the same position on both sides, and the model interpolates. The informative protocols are contiguous splits (hold out a contiguous sequence region), modulo splits (hold out every $k$-th position), and extrapolation splits (train on singles, test on multiples; or train on low-order, test on high-order). ProteinGym supplies fold definitions for exactly this reason, and a reported Spearman without a named split protocol is uninterpretable.

```python
import numpy as np

def extrapolation_splits(variants: list[tuple[int, ...]], positions: np.ndarray):
    """Three honest held-out sets for DMS regression.
    variants: tuple of mutated positions per variant. positions: unique positions."""
    order = np.array([len(v) for v in variants])
    pos0 = np.array([v[0] for v in variants])
    n_pos = positions.max() + 1
    return {
        # train on singles, test on multiples: measures epistasis extrapolation
        "order": (np.where(order == 1)[0], np.where(order > 1)[0]),
        # hold out a contiguous region: measures positional extrapolation
        "contiguous": (np.where(pos0 < 0.8 * n_pos)[0],
                       np.where(pos0 >= 0.8 * n_pos)[0]),
        # every 5th position held out: measures local interpolation only
        "modulo": (np.where(pos0 % 5 != 0)[0], np.where(pos0 % 5 == 0)[0]),
    }
```

## Landscapes as design objectives

For Part XVI the landscape is the objective function, and three properties of DMS-derived models limit how far they can be optimised against.

**They are local.** A DMS covers the neighbourhood of one wild type. A model fitted to it is valid in that neighbourhood and extrapolates poorly beyond a few mutations, which is why machine-learning-guided directed evolution proceeds in rounds within a bounded Hamming radius rather than jumping to a predicted global optimum.

**The ceiling is the assay's.** A model trained on an assay saturating at wild-type-like activity cannot identify variants better than that, because the training labels do not distinguish them. Designing for improvement requires an assay with headroom, which is a wet-lab design decision that no model can compensate for.

**Optimising a fitted landscape invites reward hacking.** The optimum of a model fitted on $10^4$ variants in a $20^L$ space is very likely in a region with no training support. The standard controls — a likelihood or naturalness penalty from a generative model, a Hamming-radius constraint, uncertainty-aware acquisition that penalises variance — are the subject of Ch. 143, and the measured consequence of omitting them is a design set that scores perfectly and does not express.
