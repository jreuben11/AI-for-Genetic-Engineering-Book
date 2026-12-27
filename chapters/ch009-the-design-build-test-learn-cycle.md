# Chapter 9 - The Design-Build-Test-Learn Cycle

- [The loop](#the-loop)
- [What binds each stage](#what-binds-each-stage)
- [The formalism](#the-formalism)
- [Model-guided campaigns in practice](#model-guided-campaigns-in-practice)
- [Where the rest of the book attacks the loop](#where-the-rest-of-the-book-attacks-the-loop)

## The loop

Genetic engineering is an iterative search over sequence space under an expensive, noisy oracle. The loop has four stages:

- **Design** — choose which sequences to make, from a space of size 4^n or 20^n.
- **Build** — synthesize and assemble them into physical constructs in a host (Ch. 7).
- **Test** — measure the phenotype (Ch. 8).
- **Learn** — update the model of the sequence-function map and choose the next batch.

The loop is the organizing structure of the field because the oracle is the binding constraint. In a domain where function can be evaluated computationally, search is limited by compute. Here, the only ground truth is an experiment, and the cost and latency of that experiment determine what algorithm is rational. A method that needs 10⁶ labelled examples is unusable where each example costs $50 and three weeks; a method that needs 200 and tolerates batch feedback is usable even if its accuracy is lower.

## What binds each stage

The useful decomposition is by *which resource runs out first*. The answer differs per stage and per application, and it determines which part of this book is relevant to a given problem.

**Design is data-bound.** The limit is not compute or imagination but the quality of the sequence-function model, which is limited by labelled data in the relevant regime. Zero-shot predictors trained on evolutionary data generalize to natural-like sequences and degrade on designed ones precisely because designed sequences are off the manifold evolution sampled. This is why a large share of the modelling literature is about extracting more signal from unlabelled sequence (Ch. 10, Track B), about not fooling yourself with leaky evaluation (Ch. 14), and about merging heterogeneous assays into usable labels (Ch. 15).

**Build is cost- and length-bound.** DNA synthesis sets the floor. Oligo pools deliver 10⁴-10⁶ distinct sequences of up to ~200 nt at a fraction of a cent per sequence, which is why library-scale experiments concentrate on short elements — promoters, UTRs, guide RNAs, short peptides, single domains. Gene-length synthesis (0.5-3 kb per fragment) is orders of magnitude more expensive per sequence, so whole-gene libraries are small. Assembly adds junction-count constraints (Ch. 7). Enzymatic synthesis and benchtop synthesizers have reduced turnaround but not changed the order of magnitude of cost per base. The practical consequence: library *size* and library *length* trade against each other, and the design algorithm must know which it is allowed to spend.

**Test is throughput- and fidelity-bound, and the two conflict.** This is the central tension of the field.

| Readout | Scale | Fidelity relative to the real objective |
|---|---|---|
| Growth selection / display | 10⁹-10¹² | low: measures survival or binding, not the target function |
| FACS on a reporter | 10⁶-10⁸ | moderate: measures the reporter |
| Pooled sequencing readout (MPRA, DMS, screens) | 10⁴-10⁶ | moderate: measures enrichment under a chosen selection |
| Plate-based biochemical assay | 10³-10⁴ | high for the measured property |
| Low-throughput characterization (kinetics, structure, in vivo) | 10⁰-10² | highest |

Every point on this ladder is a proxy. The design problem is almost never "maximize the high-throughput readout": it is to maximize a property the high-throughput readout correlates with imperfectly. Optimizing hard against a proxy is the standard way a campaign fails — the winners of a display selection are frequently aggregation-prone, unstable, or exploiting an artefact of the selection. Hence multi-objective formulations and explicit tiering: use the cheap assay to narrow by orders of magnitude, then spend fidelity on the survivors.

**Learn is latency-bound.** Even with a good model, the cycle time sets how many rounds are possible. A bacterial round is one to three weeks; a mammalian cell round is four to eight; an animal or plant round is months to years; PACE (Ch. 7) compresses a round to ~10 minutes but only for functions that can be coupled to phage propagation. Reducing the number of rounds required, not merely improving per-round accuracy, is therefore what a good design algorithm delivers — and is why batch design, rather than sequential one-at-a-time optimization, is the right formulation.

## The formalism

Let $x \in \mathcal{X}$ be a sequence, $f(x)$ the property of interest, and $y = f(x) + \epsilon$ the noisy measurement. At round $t$ the state is a dataset $D_t = \{(x_i, y_i)\}$ and the action is a batch $B_{t+1} \subset \mathcal{X}$ of size $b$ fixed by the build and test budget. The objective is not the next measurement but the best sequence found after $T$ rounds, which makes this **batch Bayesian optimization** with a large discrete domain, a large batch size, and few rounds — a regime where the standard sequential acquisition functions are not directly applicable and where diversity within a batch matters more than the rank of any single candidate.

Two properties of the biological case alter the standard treatment. First, $b$ is large (hundreds to millions) and $T$ is small (2-10), which inverts the usual assumption that batches are small and rounds are many; a batch should therefore be chosen to be informative as a *set*, covering distinct hypotheses, rather than being the top-$b$ by acquisition score, which concentrates on one mode. Second, the measurement noise is heteroscedastic and partly known — a DMS score's standard error depends on read depth (Ch. 7), and an assay's dynamic range saturates — so a model that ignores per-observation uncertainty will overfit the noisiest points.

```python
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel

def onehot(seqs: list[str], alphabet: str = "ACDEFGHIKLMNPQRSTVWY") -> np.ndarray:
    idx = {a: i for i, a in enumerate(alphabet)}
    L, A = len(seqs[0]), len(alphabet)
    X = np.zeros((len(seqs), L * A), dtype=np.float32)
    for n, s in enumerate(seqs):
        for p, c in enumerate(s):
            X[n, p * A + idx[c]] = 1.0
    return X

def fit_surrogate(X: np.ndarray, y: np.ndarray, y_se: np.ndarray | None = None):
    """Per-observation noise via alpha; this is what makes heteroscedastic
    assay error usable rather than ignored."""
    alpha = (y_se ** 2) if y_se is not None else 1e-6
    kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) \
        + WhiteKernel(noise_level=0.1)
    gp = GaussianProcessRegressor(kernel=kernel, alpha=alpha,
                                  normalize_y=True, n_restarts_optimizer=3)
    return gp.fit(X, y)

def batch_thompson(gp, X_pool: np.ndarray, batch_size: int,
                   rng: np.random.Generator) -> np.ndarray:
    """Draw one posterior sample per batch slot and take its argmax.
    Diversity comes from the posterior, not from a distance heuristic, so
    the batch spreads across modes the data does not yet distinguish."""
    chosen, remaining = [], np.arange(len(X_pool))
    for _ in range(batch_size):
        sample = gp.sample_y(X_pool[remaining], n_samples=1,
                             random_state=int(rng.integers(2**31))).ravel()
        k = int(np.argmax(sample))
        chosen.append(remaining[k])
        remaining = np.delete(remaining, k)
    return np.array(chosen)

def expected_improvement(gp, X_pool: np.ndarray, best_y: float,
                         xi: float = 0.01) -> np.ndarray:
    from scipy.stats import norm
    mu, sd = gp.predict(X_pool, return_std=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (mu - best_y - xi) / sd
        ei = (mu - best_y - xi) * norm.cdf(z) + sd * norm.pdf(z)
    return np.where(sd > 0, ei, 0.0)
```

Thompson sampling is the practical default for large batches because it produces diversity for free: each slot is the maximizer of an independent posterior draw, so slots disagree exactly where the posterior is uncertain. Exact GPs do not scale past ~10⁴ observations, so at library scale the surrogate is a neural network with an uncertainty estimate — a deep ensemble, a last-layer Bayesian linear model on learned features, or an evidential head — and the acquisition logic is unchanged.

The pool itself must be constructed: enumerating 20^n is impossible, so candidates come from a generative model conditioned on the task, from mutational neighbourhoods of known actives, or from a designed combinatorial library. This is where the generative models of Track B enter the loop, and the quality of the proposal distribution matters as much as the acquisition function.

## Model-guided campaigns in practice

The empirical record, across protein engineering campaigns that report it, is that model-guided design finds improved variants in fewer rounds than random or purely rational mutagenesis, and that the margin comes mostly from avoiding dead variants rather than from precisely ranking good ones. Two consistent findings:

**Zero-shot evolutionary scores are a strong prior and a weak optimizer.** Likelihoods from protein language models and from alignment-based models (direct coupling analysis, Ch. 5) correlate with function well enough to enrich a library several-fold for actives, which is valuable when the baseline hit rate is 1%. They do not rank the top variants well, because evolutionary likelihood measures compatibility with the natural family, and the engineering objective is usually orthogonal to or in tension with it — higher activity, altered specificity, non-natural substrate, higher stability at the expense of flexibility.

**A few hundred labels beat a very large prior.** Fitting even a simple supervised model on the campaign's own measurements typically overtakes zero-shot ranking after a few hundred examples, especially when the labels come from one assay with consistent conditions. This is the argument for spending the first round on a *designed* library chosen for coverage of the sequence space rather than for predicted performance — an exploration round is not a wasted round.

The corollary is that the highest-leverage engineering is usually on the Test stage, not the Design stage. An assay that is ten times cheaper or that reports the real objective rather than a proxy changes what is achievable more than a better model does. This is the reasoning behind investment in automated and cloud laboratories, self-driving labs with closed-loop execution, and the general push to make the loop run without a human in it.

## Where the rest of the book attacks the loop

Each later Part addresses one of these bottlenecks, and reading them in that frame makes the organization legible.

| Bottleneck | Attacked by |
|---|---|
| Reading the system at all | Track A (III-XIII): assembly, variants, expression, proteomics, communities |
| Representation and leak-free evaluation | Part II (Ch. 10-19) |
| Design-stage data scarcity | Track B: pretraining on unlabelled sequence, transfer, generative design |
| Mechanism where data is unavailable | Track D: physics-based energetics, QM/MM, free-energy methods |
| Chemical layer: inducers, substrates, delivery | Track C (XVIII-XXIII) |
| Cell- and organism-level response prediction | Track E (XXIX-XXXVI) |
| Build-stage constraints and part composition | Track F (XXXVII-XLIV) |
| Translating a design into a product | Track G (XLV-LII) |
| Whether the loop's output is trustworthy and permitted | Track H (LIII-LXIV) |

The two questions that should be asked of any method in the remainder of this book: which stage of the loop does it accelerate, and does the acceleration survive an honest evaluation. The second question is the subject of Ch. 14, and it is where most reported gains in this field do not survive.
