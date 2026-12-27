# Chapter 460 - Simulated DBTL Studies

- [The construction](#the-construction)
- [What the simulations find](#what-the-simulations-find)
- [What simulations get wrong](#what-simulations-get-wrong)
- [How to use them](#how-to-use-them)

Methods in Part LVII are rarely compared against each other, because a comparison requires running several campaigns on the same problem and each campaign costs months. Simulated design-build-test-learn studies substitute a computational oracle for the wet lab, run many campaigns under controlled conditions, and measure which method configurations matter. They are the only systematic evidence in this area about the design of the loop itself.

## The construction

A simulated DBTL study needs four components.

**A ground-truth oracle.** Either a mechanistic model — a genome-scale metabolic model (Ch. 445), a kinetic model, an enzyme-constrained model — or a surrogate fitted to a real dataset and then treated as truth. The mechanistic choice is preferred because its structure is independent of the methods being tested; a surrogate fitted with one model class and queried by another biases the comparison toward the fitting class.

**A noise model.** The oracle's outputs must be corrupted the way measurements are: heteroscedastic, with a realistic coefficient of variation, and with a between-round batch effect, since a real campaign's rounds are separate experiments. Omitting the batch effect is the most consequential simplification, because it makes round-over-round model refitting cleaner than reality.

**A construction model.** Not every design can be built; failure is correlated with design features (Ch. 448). A simulation in which every proposed design is realized overstates every method's performance equally and overstates the aggressive ones more.

**A campaign configuration.** Library size per round, number of rounds, total budget, model class, acquisition strategy, and the design space's topology.

```python
import numpy as np

class SimulatedCampaign:
    """DBTL simulation with the three corruptions that change conclusions:
    heteroscedastic noise, between-round batch effects, and construction failure."""

    def __init__(self, oracle, cv=0.25, batch_sd=0.15, build_success=0.75,
                 build_bias=None, seed=0):
        self.oracle, self.cv, self.batch_sd = oracle, cv, batch_sd
        self.build_success, self.build_bias = build_success, build_bias
        self.rng = np.random.default_rng(seed)
        self.round = 0

    def build(self, designs):
        """Construction attrition, optionally biased by a design feature."""
        p = np.full(len(designs), self.build_success)
        if self.build_bias is not None:
            p = np.clip(p * self.build_bias(designs), 0.0, 1.0)
        ok = self.rng.random(len(designs)) < p
        return [d for d, k in zip(designs, ok) if k], float(ok.mean())

    def test(self, designs):
        """Measure with multiplicative noise and a per-round offset."""
        true = np.array([self.oracle(d) for d in designs])
        offset = self.rng.normal(0.0, self.batch_sd)          # batch effect, this round
        noise = self.rng.normal(0.0, self.cv, size=true.shape)
        self.round += 1
        return true * np.exp(offset + noise), true

    def run(self, strategy, n_rounds, batch_size, candidate_pool):
        measured_X, measured_y, log = [], [], []
        for r in range(n_rounds):
            proposed = strategy(measured_X, measured_y, candidate_pool, batch_size)
            built, build_rate = self.build(proposed)
            if not built:
                log.append({"round": r, "built": 0}); continue
            obs, truth = self.test(built)
            measured_X.extend(built); measured_y.extend(obs)
            log.append({"round": r, "proposed": len(proposed), "built": len(built),
                        "build_rate": build_rate,
                        "best_observed": float(obs.max()),
                        "best_true": float(truth.max()),
                        "cum_best_true": float(max(l.get("best_true", -np.inf)
                                                   for l in log + [{"best_true": truth.max()}]))})
        return log
```

Separating `best_observed` from `best_true` is the point of the simulation: a campaign's apparent winner is the design with the luckiest measurement, and the gap between the two quantifies the selection bias that no real campaign can measure about itself.

## What the simulations find

Studies comparing metabolic-engineering scenarios through simulated DBTL cycles vary the experimental and algorithmic design parameters systematically and report which ones move the outcome. The consistent findings:

**Library size per round matters more than model sophistication.** Doubling the number of designs built per round improves the outcome more than replacing a linear model with a flexible one, across most configurations. The reason is that model quality saturates against label noise while library size directly increases the chance of a good design being present.

**Rounds trade against batch size with an interior optimum.** Too few rounds extracts nothing from the model; too many spends the budget on small, noisy batches whose models are poorly fitted. The optimum under realistic noise sits at a handful of rounds, consistent with what published campaigns do.

**Measurement noise sets the achievable ceiling.** Beyond a certain noise level, no method configuration outperforms random selection, because the ranking signal is destroyed. Replication buys back performance, at budget cost, with an optimum that depends on the noise-to-effect ratio.

**Pathway topology changes which method wins.** On a linear pathway with one bottleneck, an additive model plus exploitation performs well. On a branched pathway with competing fluxes, interactions dominate and additive models plateau early. This is the clearest argument for reporting the design space's structure alongside a method comparison: a method validated on one topology does not transfer.

**Exploration pays early, exploitation late.** A schedule that explores in round one and exploits thereafter dominates a fixed balance, which matches the empirical observation from the p-coumaric acid campaign that round one's model-guided gain was 1-6% and the gain came later (Ch. 448).

```python
def sweep(oracle, strategies, budgets, round_counts, noise_levels, pool, seeds=range(20)):
    """Factorial comparison. The sweep, not any single run, is the result."""
    import itertools, numpy as np
    rows = []
    for strat_name, strat in strategies.items():
        for B, R, cv in itertools.product(budgets, round_counts, noise_levels):
            finals = []
            for s in seeds:
                sim = SimulatedCampaign(oracle, cv=cv, seed=s)
                log = sim.run(strat, R, B // R, pool)
                finals.append(max(l.get("best_true", -np.inf) for l in log))
            rows.append({"strategy": strat_name, "budget": B, "rounds": R,
                         "cv": cv, "batch": B // R,
                         "mean_final": float(np.mean(finals)),
                         "sd_final": float(np.std(finals))})
    return rows
```

## What simulations get wrong

The conclusions are conditional on the oracle, and the oracle is where the simulation differs from reality.

**A GEM oracle is smooth and deterministic in ways biology is not.** Its response to a design is a linear-programming solution, so it has no epistasis beyond what stoichiometry imposes, no regulation, and no toxicity. Methods that exploit smoothness are flattered.

**A surrogate oracle fitted to real data has the fitted model's inductive bias.** A Gaussian-process oracle makes GP-based methods look good; a tree-ensemble oracle favours tree-based methods. Using a different model class for the oracle than for any method under test is the minimum control, and reporting results across several oracle classes is better.

**Construction failure is modelled as a rate, not as a mechanism.** Real failure is correlated with the design features a model is simultaneously trying to exploit.

**The design space is fixed.** This is the largest divergence from practice. The measured gains in real campaigns came substantially from *expanding* the design space between rounds based on what the model's feature attribution revealed (Ch. 448), and a simulation with a fixed space cannot represent that mechanism at all. A simulation therefore systematically understates the value of interpretable models and overstates the value of better acquisition within a fixed space.

## How to use them

Simulated DBTL studies are a tool for choosing a campaign's *configuration* — batch size, round count, replication, exploration schedule — not for choosing a model class. The configuration conclusions are robust across oracle choices because they follow from the budget arithmetic and the noise level rather than from the oracle's structure. The model-class conclusions are not robust and should not be transferred.

Before a real campaign, the useful exercise is cheap: build an oracle from whatever mechanistic model or prior dataset exists, set the noise level from the assay's measured replicate variance, set the construction failure rate from the cloning history, and sweep the budget allocation. The output is a defensible choice of how many designs to build per round and how many rounds to plan — the decisions that must be made before anything is known, that are expensive to change later, and that the simulation says matter more than the model.
