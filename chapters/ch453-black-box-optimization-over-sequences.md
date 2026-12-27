# Chapter 453 - Black-Box Optimization over Sequences

- [The problem](#the-problem)
- [Pooled versus sequential oracles](#pooled-versus-sequential-oracles)
- [Search versus generation](#search-versus-generation)
- [The budget structure](#the-budget-structure)
- [Evaluating an optimizer honestly](#evaluating-an-optimizer-honestly)
- [What the rest of Part LVII covers](#what-the-rest-of-part-lvii-covers)

Part LVII is about one problem: find a sequence that maximizes a property, when the only way to evaluate the property is to make the sequence and measure it. Every design task in this book reduces to it — a guide RNA (Ch. 421), a capsid peptide (Ch. 431), an enzyme variant (Ch. 450), a pathway configuration (Ch. 448), a protein binder (Track B). The algorithms differ by what they assume about the oracle; this chapter states the problem and the distinctions that determine which algorithm applies.

## The problem

Maximize *f*(**x**) over **x** ∈ 𝒳, where 𝒳 is a discrete sequence space and *f* is accessible only by evaluation. The structure that matters:

**𝒳 is discrete and large.** A 7-mer peptide over 20 amino acids is 1.28 × 10⁹ points; a 20-nt spacer is 10¹²; a 300-residue protein is 20³⁰⁰. There is no gradient, no convexity, and no useful notion of a continuous neighbourhood except through an embedding.

**Evaluation is expensive and batched.** A wet-lab measurement costs days to weeks and dollars to thousands of dollars, and arrives in batches because experiments are run in plates. The relevant budget is tens to thousands of evaluations total, in a handful of rounds — not the millions that classical black-box optimization benchmarks assume.

**Evaluation is noisy.** Replicate measurements of the same sequence differ, often by an amount comparable to the differences being chased (Ch. 448). The noise is heteroscedastic: high-activity variants are measured less precisely in relative terms by most assays.

**The oracle is sometimes cheap and sometimes not.** Pooled assays — library selection, FACS sorting, barcoded screens — evaluate 10⁴-10⁷ sequences at the cost of one experiment. This is a *different problem*: with a pooled oracle, the question is library design, not sequential optimization. Confusing the two is the most common category error in this area.

## Pooled versus sequential oracles

The distinction determines everything about method choice.

| | Pooled oracle | Sequential oracle |
|---|---|---|
| Evaluations per experiment | 10⁴-10⁷ | 1-10³ |
| Measurement quality | noisy, relative (enrichment) | precise, absolute |
| What can be measured | anything selectable or sortable | anything |
| Right method | library design, regression, filtering | Bayesian optimization, active learning |
| Rounds | 2-5 | 5-50 |

Capsid engineering (Ch. 431) and directed evolution (Ch. 458) have pooled oracles, and their successful methods are library-design methods: train a model on round *n*, design round *n+1* as a library, measure the library. Strain construction (Ch. 448) and animal experiments have sequential oracles, and their methods are acquisition-function methods.

A pooled oracle imposes its own constraint: the property must be linkable to the sequence in a pooled format. Growth, survival, fluorescence, binding and library recovery are linkable; specific activity, selectivity, toxicity and anything requiring a separate assay per variant are not. A substantial amount of method development in this field consists of engineering a pooled proxy for a property that is natively sequential, and the proxy's fidelity (Ch. 450) then caps the campaign.

## Search versus generation

Two distinguishable things get called design.

**Search** restricts to a defined candidate set — enumerate, score, pick the top. The candidate set is given: all 20-nt spacers in a gene, all single mutants of a parent, all designs in a combinatorial library. The problem is ranking, the model needs only to rank within the set, and extrapolation is bounded because every candidate is in the set by construction.

**Generation** produces sequences not in any enumerated set, from a model of the sequence distribution. The problem is that the generator's support extends beyond where any oracle has been measured, so the ranking model is asked to extrapolate, which is where reward hacking (Ch. 457) and the distribution-shift failures of Ch. 456 live.

The practical rule: use search when a candidate set with enough diversity exists, because its failure modes are bounded. Use generation when it does not — when the design space is a protein with no natural homologues to enumerate, or when enumeration would produce only near-neighbours of a parent whose basin is exhausted. A generation step should be paired with a non-learned filter and a trust region (Ch. 456).

```python
import numpy as np

def sequence_space_size(length: int, alphabet: int = 20) -> float:
    return float(alphabet) ** length

def enumerable(length: int, alphabet: int = 20, max_mutations: int = 2,
               budget: int = 10 ** 7) -> dict:
    """Whether a neighbourhood of a parent can be exhaustively enumerated.

    Single and double mutants of a 300-residue protein are ~1.6e7 points,
    which is at the edge of pooled-oracle scale; triples are not.
    """
    from math import comb
    sizes = {k: comb(length, k) * (alphabet - 1) ** k
             for k in range(1, max_mutations + 1)}
    total = sum(sizes.values())
    return {"per_order": sizes, "total": total, "enumerable": total <= budget}

def batch_budget(total_evals: int, n_rounds: int) -> int:
    """Rounds trade against batch size. Few large batches suit pooled oracles;
    many small batches suit sequential ones and extract more from a model."""
    return total_evals // n_rounds
```

## The budget structure

How a fixed evaluation budget is split across rounds determines the achievable gain, and the trade is well characterized.

**One round** (design a library from prior knowledge, measure it) extracts no benefit from the model and gives a dataset. This is the right choice when no model exists.

**Two rounds** is the minimum for model-guided design and captures a substantial share of the available gain, because the first round's data is what a model most needs.

**Many rounds** extracts more per evaluation but has diminishing returns and a practical floor: each round has fixed overhead (construction, QC, sequencing) that does not scale down, and wall-clock time scales linearly with rounds. Published campaigns run three to six rounds.

The adaptive-versus-fixed-design comparison is worth stating honestly: adaptive design beats a fixed design of the same total size when the response surface is structured and the model captures that structure, and matches it otherwise. The published gains of model-guided campaigns over random libraries of the same size are real and typically a factor of a few in hit rate, not orders of magnitude — with the notable exception of conjunctive multi-trait screening, where the gain is larger (Ch. 431: 88.4% versus 2.6% satisfying all six criteria).

## Evaluating an optimizer honestly

Three measurement choices determine whether a reported result means anything.

**Simple regret against evaluation count**, not against iteration count. A method that evaluates 1,000 sequences per iteration is not better than one evaluating 10 because it reaches a higher value in fewer iterations.

**Report the baseline of random selection at the same budget.** For pooled oracles, this is the library's own best member, and it is a strong baseline — a library of 10⁵ random variants contains good variants by chance.

**Report the parent and the best-measured-in-round-one separately.** An improvement over the parent includes whatever the first library found by chance; an improvement over round one's best measures what the model contributed. The p-coumaric acid campaign's distinction between its first cycle's 1-6% and its two-cycle 68% (Ch. 448) is exactly this, and only the decomposition is informative.

```python
def regret_curve(history, oracle_best=None):
    """Best-so-far versus cumulative evaluations, with the right baselines."""
    import numpy as np
    evals, best, out = 0, -np.inf, []
    for round_idx, batch in enumerate(history):
        evals += len(batch["values"])
        best = max(best, float(np.max(batch["values"])))
        out.append({"round": round_idx, "cum_evals": evals, "best_so_far": best,
                    "round_best": float(np.max(batch["values"])),
                    "round_mean": float(np.mean(batch["values"])),
                    "regret": None if oracle_best is None else oracle_best - best})
    return out

def random_baseline(all_measured_values, budget, n_boot=1000, rng=None):
    """What a random subset of the same budget would have found."""
    import numpy as np
    rng = rng or np.random.default_rng(0)
    v = np.asarray(all_measured_values)
    draws = [v[rng.choice(len(v), size=budget, replace=False)].max()
             for _ in range(n_boot)]
    return {"median": float(np.median(draws)),
            "p90": float(np.quantile(draws, 0.9))}
```

## What the rest of Part LVII covers

Ch. 454 covers Bayesian optimization, which is the right machinery when the oracle is sequential and the budget is small. Ch. 455 covers active learning, which differs in objective — learn the function rather than find its maximum — and is the right framing when the dataset is the deliverable. Ch. 456 covers offline model-based optimization, where no new evaluations are possible at all and the entire problem is controlling extrapolation. Ch. 457 covers reinforcement learning, which applies when design is sequential within an episode. Ch. 458 covers the pooled-oracle case as practised in directed evolution. Ch. 459 covers the multi-objective structure every real design has, and Ch. 460 covers simulated campaigns as a testbed for comparing these methods, which is the only setting in which they have been compared at all systematically.
