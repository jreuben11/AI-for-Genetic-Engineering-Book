# Chapter 185 - Multi-Step Synthesis Planning

- [The search problem](#the-search-problem)
- [Search algorithms](#search-algorithms)
  - [Monte Carlo tree search](#monte-carlo-tree-search)
  - [Retro* and neural-guided A*](#retro-and-neural-guided-a)
  - [Proof-number search and bidirectional search](#proof-number-search-and-bidirectional-search)
  - [LLM-driven search](#llm-driven-search)
- [Value functions and guidance](#value-functions-and-guidance)
- [Planning under uncertainty](#planning-under-uncertainty)
- [Synthesizability-aware and practical planning](#synthesizability-aware-and-practical-planning)
- [Building blocks](#building-blocks)
- [Protocol](#protocol)

Multi-step planning searches an AND–OR graph: a target molecule is an OR node whose children are candidate reactions, each reaction is an AND node whose children are its precursor molecules, and the search terminates when every leaf of a subtree is purchasable. The expansion operator is a single-step model (Ch. 184), and the search's job is to spend its budget on the expansions that lead somewhere.

## The search problem

Formally: find a subtree rooted at the target in which every leaf is in a building-block set $\mathcal{B}$, minimizing a cost (step count, estimated cost, estimated failure probability) and subject to a budget (wall-clock time, or single-step model calls).

The structural features that make it unlike ordinary graph search:

- **AND nodes.** A reaction is solved only when *all* its precursors are solved. Standard shortest-path algorithms assume OR branching and do not apply unmodified.
- **The graph is infinite and generated on demand.** Expansion is a neural network call costing $10^{-2}$–$10^0$ seconds, so the number of expansions is the budget.
- **Molecules recur.** The same intermediate appears in many subtrees, so the search structure is a DAG, not a tree, and caching expansions is worth a large constant factor.
- **Costs are uncertain.** A proposed reaction may not work. Planning for the most likely route and planning for a route that is robust to individual steps failing are different problems, which is what planning under uncertainty addresses below.

```python
from dataclasses import dataclass, field

@dataclass
class MolNode:
    smiles: str
    purchasable: bool
    children: list = field(default_factory=list)    # ReactionNode
    value: float = float("inf")                     # estimated cost-to-go
    solved: bool = False
    expanded: bool = False

@dataclass
class ReactionNode:
    parents: list                                   # MolNode (the product)
    children: list                                  # MolNode (the precursors)
    cost: float                                     # -log P(reaction) from the model
    solved: bool = False

def update_solved(node: MolNode):
    """Propagate solvedness upward: a molecule is solved if purchasable, or if any
    child reaction has all precursors solved. AND-OR semantics in four lines."""
    if node.purchasable:
        node.solved = True
        return True
    for rxn in node.children:
        if all(update_solved(m) for m in rxn.children):
            rxn.solved = True
            node.solved = True
    return node.solved
```

## Search algorithms

### Monte Carlo tree search

The approach of Segler, Preuss and Waller's 2018 *Nature* paper, which established that neural-guided search could plan routes chemists could not distinguish from literature routes in a double-blind A/B test. Three networks: an expansion policy proposing templates, an in-scope filter rejecting implausible reactions, and a rollout policy for the simulation phase. Selection by a UCB-style criterion over the tree.

MCTS adapts awkwardly to AND–OR structure — the backup must respect that a reaction node requires all children — and implementations differ in how they handle it, which is one reason published MCTS results are hard to compare.

### Retro* and neural-guided A*

Retro\* (Chen et al., 2020) formulates the problem as A* search on the AND–OR graph with a learned value function $V(m)$ estimating the cost to synthesize molecule $m$ from building blocks. The cost of a frontier is the sum of reaction costs on the path plus the value estimates of the unsolved leaves:

$$f(\text{frontier}) = \sum_{\text{reactions on path}} c(r) + \sum_{\text{unsolved leaves } m} V(m)$$

Expand the frontier minimizing $f$. With an admissible $V$ this is optimal; with a learned $V$ it is a heuristic search that works well in practice. Retro\* also contributed the standard hard-target benchmark: 190 molecules that the baseline methods of the time could not solve, which remains the reference set.

A finding that recurs and is worth taking seriously: **MCTS and Retro\* perform similarly.** Syntheseus's controlled comparison found a surprisingly small difference between a re-implemented MCTS and Retro\*, consistent with Genheden and Bjerrum's earlier result and contrary to the original Retro\* paper's claim. Search-algorithm choice is not where the performance is.

### Proof-number search and bidirectional search

Proof-number search is natively AND–OR and has been applied with neural guidance. **Double-ended goal-constrained bidirectional search** grows from the target backward and from specified starting materials forward, meeting in the middle — which matters when the project has particular materials it wants used, a constraint forward-only backward search cannot express.

### LLM-driven search

A 2026 cluster of work puts a language model in the search loop:

- **AOT\*** uses LLM-empowered AND–OR tree search, with the model proposing and evaluating.
- **RetroAgent** (arXiv:2607.14512, UCLA/MIT/Amazon/Penn) searches over *structured memory*: the agent accumulates and retrieves prior planning experience rather than re-deriving it, which is the agentic version of the precedent-retrieval argument of Ch. 184.
- **RetroPlanner** (arXiv:2610.16391) adds multi-route expansion and multi-objective reasoning, on the premise that a route to purchasable materials is not the same as a practical route.
- **ReTRACE** (arXiv:2610.24744) adds feedback-guided iteration in a chemistry harness; **RetroGraft** (arXiv:2612.17986) adds verifier-guided multi-scale repair; **verification-guided retrosynthesis** (arXiv:2610.38245) studies when in the search the reaction feedback should arrive.
- **Reinforced reasoning for end-to-end planning** (arXiv:2603.29723) trains the planner as a reasoning model rather than assembling a hybrid framework.

The counter-result is worth as much as the methods. "The Bitter Lesson in Retrosynthesis" (arXiv:2612.38860, Bern) tests minimal agent shells with basic tools against specialized LLM harnesses, on the hypothesis that general methods scaling with compute overtake hand-coded scaffolding. Anyone building an elaborate agentic harness should read it before building.

Hallucination is the distinctive failure of this family: an LLM will propose a reaction that does not exist, confidently, and a route built on it is worthless. SureRoute (arXiv:2609.05450, XtalPi) addresses it directly as a platform-level problem, and the verifier-guided methods above are all responses to the same thing. The general fix is to keep the search grounded in a validated single-step model or a reaction database and use the LLM for strategy, not for chemistry.

## Value functions and guidance

The value function — estimated cost to synthesize a molecule — is where most of the learnable structure in planning lives.

Training signal options, in increasing fidelity: a molecule's SA score or synthetic-complexity score (cheap, weak); supervised regression on route lengths extracted from a reaction corpus; self-play, in which the planner's own successes and failures supply targets, which is where the method becomes a reinforcement-learning problem.

A practical note that the Syntheseus evaluation makes explicit: when comparing *search algorithms*, the single-step model must be held fixed. The correct way to add learned guidance on top is to train a **policy that re-ranks a fixed single-step model's outputs**, not to swap in a different single-step model — otherwise the comparison confounds search with expansion, which is how several published search-algorithm comparisons went wrong.

## Planning under uncertainty

A route is a plan, and plans fail. The standard objective — find the shortest route — assumes every proposed reaction works.

**Retro-fallback** (Tripp et al., arXiv:2310.09270, Cambridge) reformulates the objective: rather than optimizing for one route, maximize the probability that *at least one* route in a returned set succeeds, under a model of per-reaction success probability. The output is a portfolio of routes with fallbacks, which is what a chemist planning a campaign actually wants — if step 3 of plan A fails, plan B shares steps 1 and 2 and diverges at step 3.

This also reframes diversity. A planner that returns five routes sharing every step has returned one route; the quantity to maximize is the number of *disjoint* routes, and Syntheseus implements packing-number-style diversity metrics for exactly this.

```python
import numpy as np
from itertools import combinations

def disjoint_route_count(routes, threshold=0.0):
    """Maximum set of routes sharing no reaction. Greedy lower bound on the
    packing number; the quantity retro-fallback-style planning maximizes."""
    chosen = []
    for r in sorted(routes, key=lambda r: len(r.reactions)):
        rxns = set(r.reactions)
        if all(len(rxns & set(c.reactions)) <= threshold * len(rxns) for c in chosen):
            chosen.append(r)
    return len(chosen), chosen

def route_success_probability(route, p_step):
    """Probability the whole route works, assuming step independence (optimistic)."""
    return float(np.prod([p_step(r) for r in route.reactions]))

def portfolio_success_probability(routes, p_step, n_samples=10_000, seed=0):
    """P(at least one route succeeds), accounting for shared steps.
    Monte Carlo over per-reaction success, which is what makes shared steps matter."""
    rng = np.random.default_rng(seed)
    all_rxns = sorted({r for route in routes for r in route.reactions})
    idx = {r: i for i, r in enumerate(all_rxns)}
    p = np.array([p_step(r) for r in all_rxns])
    draws = rng.random((n_samples, len(all_rxns))) < p
    ok = np.zeros(n_samples, dtype=bool)
    for route in routes:
        cols = [idx[r] for r in route.reactions]
        ok |= draws[:, cols].all(axis=1)
    return float(ok.mean())
```

The difference between `route_success_probability` summed over routes and `portfolio_success_probability` is the value of disjointness, and it is large when routes share early steps.

## Synthesizability-aware and practical planning

**GuideRetro** and related work bias the search toward routes using available or preferred chemistry. The general problem — a solved search is not a workable synthesis — has produced several formulations:

- **Pareto-optimal synthesis planning** (arXiv:2605.07521, Imperial and Manchester) treats route selection as multi-objective rather than shortest-path, on the stated premise that CASP treats retrosynthesis as solved once one feasible route is found.
- **Multi-objective reasoning in LLM planners** (RetroPlanner, above).
- **Cost- and condition-aware planning**, where the objective includes reagent cost, step count, overall yield estimate and purification burden.

The objectives that matter to a practising chemist, roughly in order: does every step have precedent; is the longest linear sequence short (a convergent route beats a linear one of the same step count); are the starting materials cheap and in stock; is each step scalable; are protecting groups avoided; is the chemistry safe at the intended scale.

Most of these are not in any planner's objective function, which is the gap Ch. 186 measures.

## Building blocks

The building-block set defines the search's termination condition and is the most underappreciated parameter. Syntheseus's multi-step evaluation used over **23 million purchasable molecules from eMolecules** against the 190 Retro\* hard targets. A planner with a 100,000-block catalogue and one with 23 million are solving different problems, and solve rates across papers with different catalogues are not comparable.

Practical considerations: in-stock versus make-on-demand (a make-on-demand block is itself a synthesis, Ch. 156); price and quantity tiers; and the fact that availability changes, so a route validated six months ago may no longer have purchasable leaves.

## Protocol

1. **Fix the single-step model, the building-block set, and the budget**, and report all three. A solve rate without them is not a number.
2. **Cap the search by a black-box resource** — wall-clock time or memory — rather than by model calls, when single-step models of differing speed are being compared; otherwise the slow model is handed more compute.
3. **Cache single-step calls.** Molecules recur; a well-engineered system caches, and a benchmark that does not is measuring something no deployed system does.
4. **Report time to first solution**, not only whether a solution was found.
5. **Report route diversity** as disjoint-route count, not as the number of routes returned.
6. **Report route quality**, not only solve rate — by a chemist's assessment on a sample, or by a feasibility model (Ch. 183, Ch. 186).
7. **Validate the top routes forward.** Every step through a forward model with calibrated confidence; a route containing a step the forward model will not reproduce is a route to inspect before it is a route to run.
