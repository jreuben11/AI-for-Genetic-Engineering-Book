# Chapter 149 - Machine-Guided Cis-Regulatory Element Design

- [Optimisation against an oracle](#optimisation-against-an-oracle)
- [Mammalian cell-type-targeting CREs](#mammalian-cell-type-targeting-cres)
- [Condensed grammar: the fly and melanoma campaigns](#condensed-grammar-the-fly-and-melanoma-campaigns)
- [Designing for cell types without an MPRA](#designing-for-cell-types-without-an-mpra)
- [Out-of-distribution control](#out-of-distribution-control)
- [Benchmarking](#benchmarking)

## Optimisation against an oracle

Given a differentiable or queryable oracle (Ch. 148) and an objective combining on-target activity with off-target repression, designing a CRE is an optimisation over a 200-500 bp discrete sequence. Three optimiser classes are used, and the choice has consequences for interpretability as much as for performance.

**Evolutionary.** Mutate, score, select, repeat. Needs only oracle queries, no gradients, so it works with any scorer. AdaLead (Sinai et al., 2020) is the standard batch variant.

**Probabilistic.** Simulated annealing over single-nucleotide moves, with a temperature schedule trading exploration for exploitation.

**Gradient-based.** Relax the one-hot encoding to a continuous simplex, backpropagate the objective to the input, and project back. Fast SeqProp (Linder & Seelig, *BMC Bioinformatics* 2021) is the standard implementation. Far more query-efficient than the others and restricted to differentiable oracles.

```python
import jax, jax.numpy as jnp
import numpy as np

def fast_seqprop(oracle_apply, params, objective_fn, length=200, n_seqs=64,
                 n_steps=1000, lr=0.1, tau=1.0, key=jax.random.PRNGKey(0)):
    """Gradient design on a relaxed one-hot with straight-through Gumbel sampling.
    The straight-through estimator matters: scoring a soft one-hot lets the optimiser
    exploit intermediate nucleotide states the oracle never saw, which do not exist
    in DNA. Sampling hard and passing gradients through avoids that."""
    logits = jax.random.normal(key, (n_seqs, length, 4)) * 0.01

    def loss(logits, key):
        g = -jnp.log(-jnp.log(jax.random.uniform(key, logits.shape) + 1e-9) + 1e-9)
        soft = jax.nn.softmax((logits + g) / tau, axis=-1)
        hard = jax.nn.one_hot(jnp.argmax(soft, -1), 4)
        x = jax.lax.stop_gradient(hard - soft) + soft        # straight-through
        return -jnp.mean(objective_fn(oracle_apply(params, x)))

    grad_fn = jax.jit(jax.grad(loss))
    for step in range(n_steps):
        key, sub = jax.random.split(key)
        logits = logits - lr * grad_fn(logits, sub)
    return ["".join("ACGT"[i] for i in row) for row in np.argmax(np.asarray(logits), -1)]
```

## Mammalian cell-type-targeting CREs

The CODA campaign (Gosai et al., *Nature* 2024) designed synthetic CREs for three human cell lines using all three optimiser classes against the Malinois oracle (Ch. 148): 4,000 sequences per cell type from each of AdaLead, simulated annealing and Fast SeqProp (36,000 total), plus 15,000 more from Fast SeqProp with a motif penalty to diversify motif content — 51,000 synthetic sequences in a ~77,000-sequence MPRA library alongside 12,000 DHS-derived natural and 12,000 Malinois-selected natural comparators and 2,157 controls.

| Set | Meets specificity criteria | Meets 4$\times$ stricter threshold |
|---|---|---|
| Synthetic | 94.1% | 54.7% |
| Malinois-selected natural | 73.6% | 21.5% |
| DHS natural | 40.6% | 4.7% |

Median MinGap was higher for synthetics than for Malinois-selected natural sequences in all three cell types (K562 1.70, HepG2 0.65, SK-N-SH 2.28). Most of the gain came from repressing off-target cell types rather than from raising on-target activity.

Including a *Malinois-selected natural* comparator alongside the DHS natural set is the control that makes this interpretable. The jump from 40.6% to 73.6% is what the oracle's selection achieves on existing sequence; the further jump to 94.1% is what *design* adds beyond selection. Without that middle column the result would conflate two different contributions.

**In vivo.** In zebrafish, two of three HepG2-targeted CREs drove consistent liver expression and two of three SK-N-SH-targeted CREs drove expression in neuronal cell types with minimal off-target expression. In mouse, the synthetic neuronal CRE synN1 integrated at the H11 safe-harbour locus drove expression restricted to developing cortex at E14.5 and localised to layer 6 and subplate neurons at five weeks postnatal, with cortical X-gal signal in 3 of 6 synN1 mice and 0 of 5 negative controls.

The transgenic numbers are small and the point is categorical rather than statistical: a sequence designed against a cell-line MPRA oracle retained cell-type-restricted activity in a developing vertebrate, which neither the oracle nor the MPRA could have predicted.

## Condensed grammar: the fly and melanoma campaigns

The second major line (Taskiran et al., *Nature* 2024) designs enhancers by in-silico evolution against cell-type accessibility models — DeepFlyBrain for *Drosophila* brain cell types, DeepMEL2 for melanoma — with three strategies: in-silico evolution by greedy nucleotide-by-nucleotide mutation of 500 bp random sequences toward a target class; motif implantation of strong binding sites at the highest-scoring positions in random sequence; and a Wasserstein GAN, which the authors describe as less interpretable but which still produced functional, specific enhancers.

**Validation.** Of 13 randomly selected in-silico-evolved Kenyon cell enhancers, 10 drove GFP specifically in Kenyon cells — a success rate the authors give as greater than 75% with two negatives and one inconclusive. Four of six perineurial glia enhancers validated. 68 transgenic fly lines were generated in total. Dual-code enhancers were demonstrated, expanding activity to a second cell type or pruning it to a single one.

**What the grammar turned out to be.** Activator sites (Eyeless, Mef2, Onecut, Sr) drive activity, with Eyeless and Mef2 strongest. Repressor sites occur commonly in random sequence and are preferentially *destroyed* during in-silico evolution — so part of what the optimiser does is remove repression, matching the mammalian finding that specificity comes largely from off-target repression (Ch. 147). Enough repressor sites silence an otherwise functional activator set. High-scoring configurations placed activator sites within about 100 bp, with Mef2 preferring 5 bp upstream of Eyeless on the same strand and Onecut 3 bp downstream — spacing and orientation preferences at single-base resolution, which no position weight matrix encodes.

The most striking structural result: a 49 bp subsequence containing three abutting sites reproduced the activity and specificity of the 500 bp design. Regulatory information can be packed far more densely than natural enhancers pack it, which matters directly for delivery-size-constrained applications (Ch. 147, Ch. 430). In the human melanoma experiments, synthetic enhancer activity fell in the range of native positive controls rather than exceeding them.

## Designing for cell types without an MPRA

Most target cell types have no MPRA, so design proceeds against accessibility oracles trained on single-cell data.

**CREsted** (bioRxiv 2025.04.02.646812) provides end-to-end enhancer modelling, explanation and design from scATAC across tissues and species, which is the packaged form of the DeepFlyBrain/DeepMEL approach.

**Fine-tuned Borzoi** extends genomic track prediction to rare cell states by fine-tuning on data from the state of interest, inheriting the pretrained sequence representation (Ch. 120).

**Regulatory grammar design across species** (bioRxiv 10.64898/2026.11.17.767007) targets the grammar itself — the combinatorial identity, number and arrangement of motifs — rather than optimising raw sequence against a black-box score, which makes designs transferable across species where the motifs are conserved.

**Reconstructing sequence-grammar trajectories** (bioRxiv 10.64898/2026.07.10.737719) makes the optimisation interpretable by tracking which grammatical features appear at which step of the design trajectory, converting a black-box optimisation into a readable account of what the design does, and allowing activity to be tuned by truncating the trajectory.

Applied campaigns now target specific therapeutic cell states — candidate synthetic CREs for a TCF7+ progenitor-exhausted-like CD8+ T-cell state (bioRxiv 10.64898/2026.11.23.768730), and predictive design of tissue-specific mammalian enhancers validated in vivo in the mouse embryo (bioRxiv 10.64898/2025.12.22.695948), which extends the fly and cell-line results to a mammalian developmental context.

## Out-of-distribution control

Every method above drives sequence away from the oracle's training distribution, and the resulting reward hacking (Ch. 143) is the central practical problem in this field.

Three mitigations specific to regulatory DNA. **Locality-controlled OOD guidance** (arXiv:2610.41736) constrains property-conditioned diffusion to stay within a controlled distance of the training distribution, trading attainable activity for reliability. **Generative population annealing** (GPA, arXiv:2612.04555) improves predicted function while keeping samples inside the distribution where the oracle is trustworthy, by annealing a population of candidates rather than optimising each independently. **Evolutionary conditioning** (bioRxiv 10.64898/2026.04.13.718170) conditions generation on evolutionary context so that generated enhancers remain functionally diverse and plausible rather than collapsing onto a single high-scoring motif arrangement.

The empirical signature of the failure is specific here and worth checking directly: a designed CRE whose predicted activity exceeds every sequence in the oracle's training set, whose motif content has collapsed to many copies of the single strongest activator motif, and whose predicted activity falls sharply under a second independent oracle. The motif-penalty term in the CODA campaign's additional 15,000 Fast SeqProp designs exists to counter exactly the second of these.

## Benchmarking

RegDesign-Bench (bioRxiv 10.64898/2026.10.18.759890) provides a common evaluation for cell-type-specific regulatory DNA design methods, which the field needs for the reason Ch. 122 gives: published campaigns use different oracles, cell types, library sizes and specificity thresholds, so reported success rates are not comparable. Until a method is evaluated on a shared benchmark with a shared oracle, a claim that one optimiser beats another is a claim about one campaign's configuration.
