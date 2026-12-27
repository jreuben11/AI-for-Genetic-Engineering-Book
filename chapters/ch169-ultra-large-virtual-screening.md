# Chapter 169 - Ultra-Large Virtual Screening

- [Exhaustive docking and what it bought](#exhaustive-docking-and-what-it-bought)
- [Active-learning-accelerated docking](#active-learning-accelerated-docking)
- [Synthon-based screening](#synthon-based-screening)
- [Thompson sampling over combinatorial space](#thompson-sampling-over-combinatorial-space)
- [Evolutionary search](#evolutionary-search)
- [Hybrid and higher-fidelity pipelines](#hybrid-and-higher-fidelity-pipelines)
- [Designing a campaign](#designing-a-campaign)

Make-on-demand chemical space passed $10^{11}$ compounds (Ch. 156), and conventional docking costs on the order of one CPU-core-minute per compound (Ch. 164). The product is around $10^9$ CPU-hours to dock the whole space once, which no project can pay. Every method in this chapter exists to avoid paying it.

## Exhaustive docking and what it bought

The result that established the approach: Lyu et al. (2019) docked over **99 million** lead-like make-on-demand molecules against AmpC β-lactamase and over **138 million** against the D4 dopamine receptor.

- **AmpC**: 51 compounds selected, 44 synthesized (86% success), **5 inhibitors** ($K_i$ 1.3–400 μM), an 11% hit rate. The best hit, at 1.3 μM, was optimized to **77 nM** by testing 90 analogues from the same library, over half of which were active.
- **D4**: 589 selected, 549 synthesized (93%), **122 compounds** displacing more than 50% of radioligand at 10 μM — a 22% hit rate — with $K_i$ values from the low nanomolar into the micromolar, and a **180 pM** full agonist.
- Hit rate fell nearly monotonically with docking score: ~22–26% among the top-ranked, 12% at −54 kcal mol⁻¹, zero by −43. Extrapolating that curve estimated ~453,000 D4 ligands at $K_i \le 10$ μM in the library (95% range 188,000–1,035,000), and ~158,000 at $\le 1$ μM.

Two things to take from this. First, the hit rates are real and an order of magnitude above a conventional HTS campaign's. Second, the mechanism is not that docking became accurate — the score-versus-hit-rate curve is a statement about enrichment, and the same scoring function that enriches at 22% still cannot tell you which of two analogues is more potent (Ch. 164). Large libraries win because the top of a long ranked list contains more true positives in absolute number, not because the ranking improved.

The subsequent literature broadly supports the scaling claim — hit rates and potencies improving as libraries grow from millions to billions — while noting that the comparison is confounded, since larger libraries also contain more novel chemotypes and are screened by better-prepared protocols.

**Cost at scale.** Over 100 billion compounds requires more than 50 years on 2,000 CPU cores with conventional docking (bioRxiv 10.64898/2026.06.07.730716). GPU docking (AutoDock-GPU, Uni-Dock, Vina-GPU) moves this by two to three orders of magnitude and makes $10^9$ feasible; $10^{11}$ still is not.

## Active-learning-accelerated docking

The dominant acceleration. Dock a random sample, train a surrogate on (molecule → docking score), predict over the whole library, dock the predicted top, retrain, iterate. The oracle is docking, not an assay, so it is cheap and abundant — exactly the regime where active learning works (Ch. 163).

Reported cost reductions are large and consistent: Deep Docking, MolPAL, Active Learning Glide and similar pipelines recover 80–90% of the top-scoring compounds from a library while docking 1–10% of it, i.e. a **10–100×** reduction; with aggressive settings and large libraries, $10^3$× is reported.

```python
import numpy as np
from lightgbm import LGBMRegressor

def active_learning_dock(library_fps, dock_fn, n_init=50_000, n_iter=5,
                         batch=50_000, keep_frac=0.01, seed=0):
    """Iterative surrogate-guided docking over a large library.
    dock_fn(indices) -> np.ndarray of docking scores (lower is better)."""
    rng = np.random.default_rng(seed)
    n = len(library_fps)
    labelled = rng.choice(n, n_init, replace=False)
    scores = dock_fn(labelled)

    for it in range(n_iter):
        model = LGBMRegressor(n_estimators=800, learning_rate=0.05,
                              num_leaves=127, colsample_bytree=0.4, verbose=-1)
        model.fit(library_fps[labelled], scores)
        pred = model.predict(library_fps)
        pred[labelled] = np.inf                      # never re-dock
        # Exploit-dominant: the oracle is cheap, the objective is recall of the
        # true top, not a calibrated model. Pure greedy beats UCB here.
        nxt = np.argpartition(pred, batch)[:batch]
        new_scores = dock_fn(nxt)
        labelled = np.concatenate([labelled, nxt])
        scores = np.concatenate([scores, new_scores])

    order = np.argsort(scores)
    return labelled[order[:int(keep_frac * len(labelled))]], scores[order]
```

Two design points that the literature converged on and that are easy to get wrong:

- **Greedy beats uncertainty-aware acquisition here.** The goal is recall of the library's true top-$k$ by docking score, not a well-calibrated surrogate. Exploration costs recall.
- **Fingerprints plus a tree ensemble is a strong surrogate.** Deep models are used and the gains over count ECFP + GBDT are small; large-scale pretraining improves sample efficiency somewhat (arXiv:2309.11687, Biogen).

The failure mode: the surrogate learns the docking score's biases, including the molecular-weight bias (Ch. 164), so the recovered top is enriched in large compounds. It also inherits any pathology in the scoring function — an active-learning run recovers the docking function's top, faithfully, including its false positives.

Understanding *when* it works has been analysed directly (arXiv:2406.12919): performance depends on the correlation structure between the surrogate's feature space and the docking score, and degrades when the library's actives are structurally isolated.

## Synthon-based screening

Active learning reduces the number of docked compounds; synthon methods reduce the number of *enumerated* ones, which matters because at $10^{11}$ even enumeration is expensive.

**V-SYNTHES** (Sadybekov, Katritch et al.) exploits the combinatorial structure of make-on-demand space (Ch. 156). Build minimal representative products — one synthon in a slot, the others capped with a small placeholder — dock those, keep the synthons whose minimal products score well, then enumerate only full products from the surviving synthon combinations. The enumerated and docked count drops by three to four orders of magnitude.

The assumption is that a synthon's score in a minimal product predicts its contribution to the full product's score. This is a fragment-additivity assumption and it is violated whenever a substituent's contribution depends on the rest of the molecule — which is often. In practice the method retains enough true positives to work, with the understood cost that it discards products whose quality comes from the combination rather than from any one part.

Successors and alternatives:

- **PharmacoNet-steered prescreening** combined with synthon docking, adapting the pharmacophore model to the target (bioRxiv 10.64898/2026.09.02.748684).
- **APEX** (Numerion/NVIDIA, arXiv:2510.24380): approximate-but-exhaustive search over combinatorial synthesis libraries, bounding the error of the approximation rather than relying on fragment additivity.
- **Active learning on synthons** (Recursion, arXiv:2505.12913): the surrogate operates in synthon space, so acquisition selects combinations rather than molecules.
- **Generative access to make-on-demand space** (bioRxiv 10.64898/2026.09.17.752345): a generative model constrained to emit only products that exist in the catalogue, which converts screening into conditional generation over a tangible space — the convergence point of Part XX and this chapter.

## Thompson sampling over combinatorial space

Thompson sampling is the natural algorithm for a combinatorial library with a cheap stochastic oracle, and it has become the default for reagent-selection problems. Model each synthon's contribution to the score as a distribution; sample a score from each synthon's posterior; assemble the product from the argmax synthons in each slot; evaluate it; update the posteriors of the synthons used.

The method never enumerates. It samples $10^4$–$10^5$ products from a $10^{11}$-product space and converges on the high-scoring regions, with a per-synthon posterior that is itself informative — it tells the chemist which building blocks matter.

```python
import numpy as np

class ThompsonReagentSampler:
    """Normal-inverse-gamma posterior per (slot, synthon) over the score it yields.
    Oracle convention: lower score is better, so sample and take the minimum."""

    def __init__(self, synthon_counts, prior_mu=0.0, prior_sd=3.0, obs_sd=1.0):
        self.n = synthon_counts                     # e.g. [3000, 12000, 800]
        self.mu = [np.full(k, prior_mu) for k in synthon_counts]
        self.var = [np.full(k, prior_sd ** 2) for k in synthon_counts]
        self.obs_var = obs_sd ** 2

    def propose(self, rng):
        return tuple(int(np.argmin(rng.normal(self.mu[s], np.sqrt(self.var[s]))))
                     for s in range(len(self.n)))

    def update(self, choice, score):
        for s, j in enumerate(choice):              # Gaussian conjugate update
            prec = 1.0 / self.var[s][j] + 1.0 / self.obs_var
            self.mu[s][j] = (self.mu[s][j] / self.var[s][j]
                             + score / self.obs_var) / prec
            self.var[s][j] = 1.0 / prec

    def warmup(self, rng, oracle, n_per_synthon=3):
        """Each synthon must be seen a few times before its posterior means anything."""
        for s in range(len(self.n)):
            for j in range(self.n[s]):
                for _ in range(n_per_synthon):
                    choice = tuple(j if t == s else int(rng.integers(self.n[t]))
                                   for t in range(len(self.n)))
                    self.update(choice, oracle(choice))
```

The warm-up is the part that gets omitted and must not be: a synthon with no observations has its prior, and the sampler will either ignore it forever or chase it. Budget roughly $3\sum_s |S_s|$ oracle calls for warm-up, which for a three-component library with $10^4$ synthons is $10^5$ evaluations — comparable to the whole search budget, and the reason Thompson sampling is applied to libraries with moderate synthon counts and enormous product counts rather than the reverse.

The same credit-assignment weakness as V-SYNTHES applies: the model is additive over slots and cannot represent an interaction between synthons. Extensions use a low-rank interaction term or a GNN over the assembled product, trading the closed-form posterior for sampling.

Related bandit formulations: target-aware bandit allocation for surrogate optimization in chemical space (arXiv:2606.26657), and graph neural bandits scaled to million-molecule screening (arXiv:2612.37496).

## Evolutionary search

**REvoLd** (arXiv:2404.17329, Leipzig/Vanderbilt) runs a genetic algorithm in Rosetta over the combinatorial library: individuals are (reaction, reagent-tuple) genotypes, mutation swaps a reagent or a reaction, crossover exchanges reagents between parents, and fitness is the RosettaLigand docking score. Because mutation operates on the genotype, every individual is by construction a catalogue compound — the synthesizability constraint is free.

Evolutionary search explores differently from active learning: it exploits local structure in reagent space without a global surrogate, so it is cheap to set up and provides no model of the library. Reported enrichments are substantial relative to random sampling at matched docking budget.

## Hybrid and higher-fidelity pipelines

The emerging pattern is a fidelity cascade: a cheap method ranks everything, successively more expensive methods re-rank the survivors.

| Stage | Method | Compounds | Cost/compound |
|---|---|---|---|
| 0 | Property and alert filters (Ch. 156) | $10^{11} \to 10^{10}$ | $10^{-8}$ CPU-h |
| 1 | Surrogate / synthon / Thompson sampling | $10^{10} \to 10^{7}$ | $10^{-7}$ |
| 2 | Docking | $10^{7} \to 10^{5}$ | $10^{-3}$ |
| 3 | Pose validity + rescoring (Ch. 165) | $10^{5} \to 10^{4}$ | $10^{-2}$ |
| 4 | Co-folding affinity (Ch. 166–167) | $10^{4} \to 10^{3}$ | $10^{-2}$ GPU-h |
| 5 | MMPBSA/ESMACS (Ch. 168) | $10^{3} \to 10^{2}$ | $10^{0}$ GPU-h |
| 6 | Relative FEP | $10^{2} \to 10^{1}$ | $10^{1}$ GPU-h |
| 7 | Synthesis and assay | $10^{1}$–$10^{2}$ | ~$100 + weeks |

Concrete instances: **BoltzDock** uses docking-generated poses with Boltz-2 scoring for ultra-large ranking (bioRxiv 10.64898/2026.12.18.775133); **distillation** approaches train a fast student on a high-fidelity teacher so the expensive score can be applied library-wide (bioRxiv 10.64898/2026.06.29.735361); **HelixVS** and similar platforms package the cascade.

The cascade's weakness is that each stage can only reject, never recover. A true active discarded at stage 1 is gone, and stage-1 recall is rarely measured because measuring it requires running stage 2 on everything. Report recall of a known-active set at each stage; if the set is small, report it with its confidence interval rather than as a point.

## Designing a campaign

1. **Validate the docking protocol first** (Ch. 164). Everything downstream inherits its errors, and an unvalidated protocol at $10^9$ scale buys $10^9$ wrong answers.
2. **Filter for the modality**, not generically. Property envelopes appropriate to the target class, structural alerts recorded rather than silently applied.
3. **Choose the search strategy by library structure.** Enumerated library of $10^7$–$10^8$: dock it, or active-learn with a 10× reduction. Combinatorial library of $10^{10}$–$10^{12}$: synthon-based, Thompson sampling, or constrained generation. Never enumerate a trillion-compound space.
4. **Diversify the selection.** A top-500 by score is often 20 chemotypes; cluster and pick representatives, because the purpose of selecting 100 compounds is to test 100 hypotheses, not one hypothesis 100 times.
5. **Inspect poses manually.** A chemist looking at 50 poses will reject a third of them for reasons no filter encodes, and this is reliably worth the time.
6. **Check availability at order time**, not design time; building-block stock changes.
7. **Order controls.** Property-matched compounds from the same library ranked in the middle of the list give the baseline hit rate, without which the campaign's hit rate has no denominator.
8. **Report everything tested**, including the compounds that failed synthesis and the inactives. A campaign's reported hit rate conditioned on successful synthesis and on a post-hoc activity threshold is not comparable to anything.
