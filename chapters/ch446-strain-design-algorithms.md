# Chapter 446 - Strain Design Algorithms

- [Growth coupling, formally](#growth-coupling-formally)
- [OptKnock and the bilevel formulation](#optknock-and-the-bilevel-formulation)
- [Minimal cut sets](#minimal-cut-sets)
- [High-throughput search](#high-throughput-search)
- [Graph learning over GEMs](#graph-learning-over-gems)
- [Identifying activation targets](#identifying-activation-targets)
- [What these designs achieve in practice](#what-these-designs-achieve-in-practice)

Given a GEM and a target product, which genetic interventions make the organism produce it? The algorithms answer a specific version of that: which reaction or gene deletions make product formation a *necessary consequence* of growth, so that selection for growth selects for production. Growth coupling is the design principle that makes a strain stable in a bioreactor, where any non-producing escape mutant otherwise outcompetes the producer.

## Growth coupling, formally

A design is growth-coupled if the minimum product flux at the maximum growth rate is strictly positive. Stronger notions require the coupling to hold across a range of growth rates (strong coupling) or at every growth rate including zero (unconditional). The computational object is the production envelope: the projection of the flux polytope onto the (growth, product) plane.

```python
import cobra, numpy as np

def production_envelope(model, product_ex: str, n: int = 25):
    """Min and max product flux across the achievable growth range.

    The lower boundary is what matters: if min product flux at max growth is
    zero, the design is not growth-coupled and a non-producer can outgrow it.
    """
    bio = [r for r in model.reactions if r.objective_coefficient][0]
    with model:
        mu_max = model.slim_optimize()
        rows = []
        for mu in np.linspace(0, mu_max * 0.999, n):
            with model:
                bio.lower_bound = bio.upper_bound = mu
                model.objective = model.reactions.get_by_id(product_ex)
                hi = model.slim_optimize()
                model.objective_direction = "min"
                lo = model.slim_optimize()
            rows.append({"growth": mu, "min_product": lo, "max_product": hi})
    return rows

def is_growth_coupled(env, tol=1e-6):
    at_max = max(env, key=lambda r: r["growth"])
    return at_max["min_product"] > tol
```

## OptKnock and the bilevel formulation

OptKnock (Burgard, Pharkya and Maranas, 2003) states the problem as a bilevel program: the outer problem chooses up to *k* reaction deletions to maximize product flux; the inner problem is the cell maximizing growth given those deletions. The nesting is the essential content — the designer does not get to choose the flux distribution, the cell does, so a design must make production unavoidable rather than merely possible.

The bilevel program is converted to a single mixed-integer program by replacing the inner LP with its KKT conditions or its dual, giving a MILP with binary deletion indicators *y*:

```
max   v_product
s.t.  S v = 0
      y_j · lb_j ≤ v_j ≤ y_j · ub_j        (deletion forces v_j = 0)
      Σ_j (1 - y_j) ≤ k                     (deletion budget)
      [dual feasibility and strong duality of the inner growth problem]
```

Solve time grows sharply with *k*; beyond four or five deletions on a genome-scale model, exact solution is impractical and heuristics take over.

The family that followed each relaxes one assumption. **OptGene** replaces the MILP with an evolutionary search, trading optimality for scale. **RobustKnock** maximizes the *worst-case* product flux at optimal growth rather than the best case, which is the correct objective — OptKnock's solution can have a product flux of zero in an alternative optimum, and RobustKnock's cannot. **OptForce** identifies the set of flux changes that *must* occur to reach a target, classified into must-increase, must-decrease and must-zero, then finds interventions achieving them; it handles up- and down-regulation rather than only deletion. **OptSwap** adds cofactor-specificity changes, **OptReg** continuous regulation, and **OptCouple** optimizes the strength of coupling rather than the product flux.

```python
from cobra.flux_analysis import flux_variability_analysis as fva
import itertools

def robust_product_at_max_growth(model, product_ex: str, deletions=()):
    """RobustKnock's objective: the guaranteed product flux, not the attainable one."""
    with model:
        for g in deletions:
            model.genes.get_by_id(g).knock_out()
        mu = model.slim_optimize()
        if mu is None or mu < 1e-6:
            return {"growth": 0.0, "guaranteed_product": 0.0}
        res = fva(model, reaction_list=[product_ex], fraction_of_optimum=0.999)
        return {"growth": float(mu),
                "guaranteed_product": float(res.minimum.iloc[0]),
                "best_case_product": float(res.maximum.iloc[0])}
```

Reporting `guaranteed_product` rather than `best_case_product` is the difference between a design that works and one that works in a figure.

## Minimal cut sets

An alternative and more complete formulation: a minimal cut set is a minimal set of reaction deletions that eliminates a specified set of undesired flux distributions (for instance, all distributions with growth but no product) while preserving a specified desired set. Computing minimal cut sets via the dual network gives *all* designs up to a size bound rather than one optimum, which is operationally better — the optimum is usually not implementable, and having fifty designs lets the engineer pick one whose genes are tractable. The `straindesign` package implements MCS enumeration at genome scale with modern MILP solvers.

## High-throughput search

Exhaustive deletion search beyond size four is combinatorially infeasible by brute force but tractable with pruning, and the relevant observation is that most deletions are either lethal or have no effect, so the search tree prunes hard.

**FastPros** iteratively screens for reaction knockouts by ranking candidates with a shadow-price-based score — the sensitivity of product flux to each reaction's bound — and expanding only the top candidates, reaching deletion sets of size ten or more that exact MILP cannot. Shadow prices come free from the LP dual, which is what makes the screening cheap.

**MetNetComp** takes the enumeration to its conclusion: a database of tens of thousands of growth-coupling gene-deletion strategies computed across many organism-target pairs, constructed by exhaustive computational search. A database of this kind changes the engineer's task from "compute a design" to "select among computed designs", which is a better-posed problem — and it raises the validation question, since a database of computed designs is a database of model predictions. Work examining what single-deletion metabolomics can and cannot validate in such a database concludes that single-deletion data constrain some predictions and are structurally unable to validate the multi-deletion strategies that the database mostly contains.

```python
def shadow_price_screen(model, product_ex: str, top: int = 50):
    """FastPros-style candidate ranking from LP duals; cheap sensitivity screen."""
    with model:
        model.objective = model.reactions.get_by_id(product_ex)
        sol = model.optimize()
    # Reduced costs: the rate of change of the objective per unit bound change.
    rc = {r.id: sol.reduced_costs[r.id] for r in model.reactions
          if r.id != product_ex and r.gene_reaction_rule}
    return sorted(rc.items(), key=lambda kv: kv[1])[:top]

def greedy_deletion_search(model, product_ex: str, k: int = 5, beam: int = 20):
    """Beam search over gene deletions scored by guaranteed product flux."""
    cands = [g.id for g in model.genes]
    frontier = [((), robust_product_at_max_growth(model, product_ex))]
    best = []
    for _ in range(k):
        nxt = []
        for dels, _ in frontier:
            for g in cands:
                if g in dels:
                    continue
                d = tuple(sorted(dels + (g,)))
                r = robust_product_at_max_growth(model, product_ex, d)
                if r["growth"] > 0.05:                       # keep viable designs only
                    nxt.append((d, r))
        nxt = sorted({d: r for d, r in nxt}.items(),
                     key=lambda kv: -kv[1]["guaranteed_product"])[:beam]
        best.extend(nxt); frontier = nxt
    return sorted(best, key=lambda kv: -kv[1]["guaranteed_product"])
```

## Graph learning over GEMs

The search above re-solves an LP for every candidate, which is the cost bottleneck. Learning a surrogate that predicts whether a deletion set is growth-coupling, from the model's graph structure, removes it.

**GraphGDel** (Kyoto University) constructs graph representations of genome-scale metabolic models and trains a graph neural network to predict growth-coupled gene deletion strategies. The contribution is as much representational as predictive: a GEM is naturally a hypergraph (a reaction connects many metabolites), and the choice of how to project it — metabolite-metabolite, reaction-reaction, or bipartite metabolite-reaction — determines what a message-passing network can express. **HGPRGDel** extends this with explicit GPR-awareness, learning over the gene-protein-reaction structure rather than over reactions alone, which matters because the gene level is where deletions are actually made and the GPR mapping is many-to-many.

```python
import numpy as np

def gem_to_bipartite(model):
    """Bipartite metabolite-reaction graph: the projection that loses least.

    Reaction-reaction projections (connect reactions sharing a metabolite)
    create dense hubs at currency metabolites (ATP, NADH, H2O) and lose
    stoichiometric sign; the bipartite form keeps both.
    """
    mets = {m.id: i for i, m in enumerate(model.metabolites)}
    rxns = {r.id: i for i, r in enumerate(model.reactions)}
    src, dst, w = [], [], []
    for r in model.reactions:
        for m, coeff in r.metabolites.items():
            src.append(mets[m.id]); dst.append(len(mets) + rxns[r.id]); w.append(coeff)
    # Node features: metabolites by formula/charge; reactions by bounds,
    # subsystem, and GPR complexity (number of genes, and/or structure).
    rxn_feat = np.array([[r.lower_bound, r.upper_bound,
                          len(r.genes), r.gene_reaction_rule.count(" and "),
                          r.gene_reaction_rule.count(" or ")]
                         for r in model.reactions], dtype=np.float32)
    return {"edge_index": np.array([src, dst]), "edge_weight": np.array(w),
            "n_metabolites": len(mets), "reaction_features": rxn_feat}
```

Currency-metabolite handling is the detail that determines whether such a graph is usable: ATP, NADH, H⁺ and water participate in a large fraction of reactions, so leaving them in makes the graph a hub-dominated near-complete graph in which message passing conveys nothing. Removing them loses redox and energy balance, which is often the mechanism of interest. The common compromise is to keep them as a separate node type with their own edge type — the heterograph formulation of Ch. 449.

## Identifying activation targets

Deletion is only half the design space. Overexpression and heterologous addition are the other half, and FBA is poorly suited to them because a reaction's flux in an FBA solution is not a function of enzyme level — the model has no enzyme. The workable approaches are: OptForce-style must-increase classification, which identifies reactions whose flux must rise without specifying how; enzyme-constrained models, where enzyme allocation is explicit so overexpression has a representation; and treating expression level as a continuous design variable measured experimentally (Ch. 448), which is what the combinatorial pathway optimization literature does and is why that literature is empirical rather than FBA-driven.

## What these designs achieve in practice

The gap between a computed growth-coupling design and a producing strain is large and is the field's honest central fact. A computed design specifies deletions; building them takes months, the resulting strain usually grows poorly, adaptive laboratory evolution is required to recover growth, and evolution frequently breaks the coupling by finding a flux route the model did not contain. Published successes exist and are mostly for products close to central metabolism — organic acids, alcohols, amino acids — where the stoichiometric argument is strong and the required flux rerouting is small.

The practical use of these algorithms is therefore to generate a shortlist and a theoretical bound, not a final design. The bound (maximum theoretical yield, Ch. 445) is reliable. The shortlist is a hypothesis set. The selection among them is made on criteria the model does not contain: gene tractability, known regulation, and whether the deletions hit genes with pleiotropic effects.
