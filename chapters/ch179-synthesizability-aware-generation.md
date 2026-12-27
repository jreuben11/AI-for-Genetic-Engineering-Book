# Chapter 179 - Synthesizability-Aware Generation

- [How to measure synthesizability](#how-to-measure-synthesizability)
- [Retrosynthesis in the loop](#retrosynthesis-in-the-loop)
- [Generating the route](#generating-the-route)
- [LLM-based editing](#llm-based-editing)
- [The trade-off, measured](#the-trade-off-measured)
- [Recommendation](#recommendation)

A generated molecule that cannot be made is not a design. Unconstrained generators produce such molecules at high rates, and the heuristic used to detect them — SA score — measures fragment frequency rather than route existence, so optimizing it makes the problem invisible rather than absent. This chapter covers the two families of fix: filter or reward against a real route search, and generate the route rather than the molecule.

## How to measure synthesizability

In increasing fidelity and cost:

**SA score.** Ertl–Schuffenhauer: a fragment-contribution term derived from PubChem fragment frequencies plus complexity penalties for size, stereocentres, macrocycles and ring fusion. Instant, correlates with chemist judgement at rank level. Measures *familiarity*, not accessibility, and is gameable — a generator rewarded for low SA score emits common fragments, which is not the same property.

**SC score** and **RA score.** SC score is a neural model trained on reaction data to predict synthetic complexity as the number of reaction steps implied; RA score is a classifier trained on whether a retrosynthesis planner solved the molecule. RA score is the right idea — a learned surrogate for the expensive measurement — and it inherits the planner's biases.

**Retrosynthesis route search.** Run a multi-step planner (Ch. 185) and ask whether it finds a route to purchasable starting materials within a step and cost budget. This is the measurement. Cost: seconds to minutes per molecule, which is $10^2$–$10^4$ times a property prediction, and therefore the binding constraint on using it in a generation loop.

**Catalogue membership.** Is the molecule in, or one reaction from, a make-on-demand catalogue (Ch. 156)? A binary check against a $10^{11}$-compound synthon space, answerable in milliseconds by retrosynthetic matching against the catalogue's reaction set. The strongest practical signal, because catalogue membership comes with a vendor-quoted success rate and a price.

```python
def synthesizability_report(smiles, planner, catalogue, max_steps=5, timeout_s=60):
    """Report all four levels. Only the last two are measurements."""
    from rdkit import Chem
    from rdkit.Chem import RDConfig
    import sys, os
    sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
    import sascorer

    mol = Chem.MolFromSmiles(smiles)
    out = {"sa_score": sascorer.calculateScore(mol)}
    out["in_catalogue"] = catalogue.contains(smiles)
    out["catalogue_one_step"] = catalogue.one_step_from(smiles)   # synthon match
    route = planner.plan(smiles, max_steps=max_steps, timeout_s=timeout_s)
    out["route_found"] = route is not None
    out["n_steps"] = len(route) if route else None
    out["starting_materials_purchasable"] = (
        all(catalogue.is_building_block(s) for s in route.leaves) if route else False)
    return out
```

## Retrosynthesis in the loop

The direct approach: make route-search success part of the objective.

**As a filter**, post hoc: generate, then discard unsynthesizable molecules. Simple, wasteful — if 80% of the output fails, the generator spent 80% of its capacity on the wrong region — and it does not improve the generator.

**As a reward term**, during RL or guided sampling. Directly optimizing for synthesizability using retrosynthesis models (arXiv:2407.12186, EPFL) does exactly this and reports that it works: the generator learns to stay in routable chemistry. The cost problem is handled by caching, by calling the planner on a subsample, or by distilling the planner into a fast classifier and periodically recalibrating it.

**Constrained synthesizability** (arXiv:2410.11527, "It Takes Two to Tango") is the harder variant: not merely "a route exists" but "a route exists using *these* building blocks" or "within *this* reaction set" — which is what a project with a specific synthetic capability or a specific set of available intermediates actually needs. Multi-parameter optimization under that constraint is the realistic formulation and was unaddressed before this line of work.

**Steerable and granular control** (arXiv:2505.08774, EPFL) addresses the next question: synthesizability is not binary and projects want to set the level. Their framework allows specifying how synthesizable, against which building-block set and which reactions, rather than accepting whatever a planner's default scope permits. This is the right interface, because the measured trade-off below is a decision the project should make explicitly.

## Generating the route

The structural fix: generate a synthetic pathway and read the molecule off its product. Synthesizability then holds by construction, with no filter and no reward term.

**SynFormer** (MIT, arXiv:2410.03494) generates synthetic pathways — building blocks and reaction templates — with a transformer, navigating synthesizable chemical space directly. Two modes: unconditional sampling, and inversion, i.e. finding a synthesizable molecule close to an arbitrary query molecule, which is the practical operation for turning an unsynthesizable generated design into a makeable analogue.

**SynLlama** (arXiv:2503.12602) fine-tunes an LLM to emit routes and analogues. **SynGA** (MIT, arXiv:2509.20719) runs a genetic algorithm whose genotype *is* the synthesis route, so mutation and crossover act on building blocks and reactions and every individual is synthesizable — the same trick as REvoLd (Ch. 169) applied to generation rather than screening, and a reminder that the simplest method in this space is competitive.

**RGFN** (arXiv:2406.08506) and its successors use GFlowNets over a reaction-action DAG, which combines synthesizability-by-construction with the diversity guarantee of proportional sampling (Ch. 174). Soft-constrained GFlowNets with rich chemical priors (arXiv:2602.04119) relax the hard reaction constraint to a soft one so the model can propose slightly-off-catalogue chemistry when the objective justifies it. HRFlowNet (arXiv:2612.10833) scales the reaction-driven GFlowNet to million-scale building-block libraries, which is the engineering problem the approach runs into.

**Iterative pathway refinement** (NVIDIA/KAIST, arXiv:2509.16084) attacks the search difficulty: the pathway space is exponential, so rather than generating a route in one shot, refine it iteratively.

**3D route generation.** SynCoGen (arXiv:2507.11818) models reactions and coordinates jointly, so a synthesizable molecule comes with a 3D structure — joining this chapter to Ch. 175. SynLaD (arXiv:2607.01105) conditions latent diffusion on 3D pharmacophore profiles while generating synthesizable molecules, i.e. "what to make" and "how to make it" in one model.

**Analogue generation.** SynTwins (arXiv:2507.02752) and the hit-expansion work on localized exploration of synthesizable space (arXiv:2611.35133) address the most common real request: given a confirmed hit, generate synthesizable analogues. This is the operation with the clearest return, because the hit is validated and the analogues are directly testable.

```python
# Route-as-genotype: the construction that makes synthesizability free.
from dataclasses import dataclass
from rdkit import Chem
from rdkit.Chem import AllChem

@dataclass
class RouteNode:
    reaction_smarts: str | None          # None for a leaf (building block)
    children: list                       # RouteNode, in reactant-slot order
    building_block: str | None = None    # SMILES, for leaves

def realize(node: RouteNode):
    """Execute the route bottom-up; returns the product mol or None if any step fails."""
    if node.reaction_smarts is None:
        return Chem.MolFromSmiles(node.building_block)
    reactants = [realize(c) for c in node.children]
    if any(r is None for r in reactants):
        return None
    rxn = AllChem.ReactionFromSmarts(node.reaction_smarts)
    products = rxn.RunReactants(tuple(reactants))
    if not products:
        return None
    p = products[0][0]
    try:
        Chem.SanitizeMol(p)
    except ValueError:
        return None
    return p

def mutate_route(node, building_blocks, reactions, rng, p_bb=0.7):
    """Mutation acts on the route, so every offspring is synthesizable by construction."""
    import copy
    node = copy.deepcopy(node)
    leaves = collect_leaves(node)
    if rng.random() < p_bb and leaves:
        leaf = rng.choice(leaves)
        leaf.building_block = rng.choice(building_blocks)
    else:
        internals = collect_internals(node)
        if internals:
            n = rng.choice(internals)
            compatible = [r for r in reactions if arity(r) == len(n.children)]
            if compatible:
                n.reaction_smarts = rng.choice(compatible)
    return node
```

## LLM-based editing

A distinct recent line uses language models to propose *edit sequences* rather than molecules: SynCraft (arXiv:2512.20333) guides an LLM to predict edits that improve synthesizability, and LLM-guided dynamic action spaces (arXiv:2604.07669) lets the LLM propose which synthetic modifications are available at each step rather than fixing the action set in advance. The appeal is that reaction knowledge is well represented in text and a fixed template library is not; the risk is that an LLM will propose a plausible-sounding reaction that does not work, which a template library cannot do.

## The trade-off, measured

Constraining to synthesizable space costs something, and the honest literature reports it.

- **Property optima are worse.** The best molecule in synthesizable space scores lower than the best molecule in unconstrained space, by construction. Reported gaps on standard benchmarks are modest for easy objectives and larger for hard ones.
- **Diversity is lower.** Reaction-constrained generation is confined to the chemistry the reaction set spans — typically amide coupling, reductive amination, SNAr, Suzuki, click, sulfonylation, which is a narrow slice of synthetic chemistry. Soft constraints and larger reaction sets widen it at the cost of route reliability.
- **Building-block dependence.** The accessible space is a function of the building-block library. A route-generating model with a 10,000-block library and one with a 200,000-block library are different models, and comparisons across papers with different libraries are not comparisons.

Against that, the gain: the molecules can be made. The relevant comparison is not property score at fixed compute but **property score among molecules that were actually synthesized and tested**, where an unconstrained generator's effective yield is its routable fraction. A generator with 20% higher predicted potency and a 20% route-found rate loses to one with a 95% rate.

The trade-off also reframes: catalogue-constrained generation and ultra-large virtual screening (Ch. 169) converge on the same object from opposite directions. Generative access to make-on-demand space (Ch. 169) is a generative model restricted to a catalogue; synthesizability-constrained generation is a generative model restricted to a reaction set and building blocks, which is what a catalogue is. The distinction between "screening" and "generation" dissolves at the limit, and what remains is whether the search is enumerative or model-guided.

## Recommendation

- **Always report route-found rate**, not SA score, as the synthesizability metric. SA score may be reported alongside; it must not be the only number.
- **For analogue generation around a hit**, use catalogue-constrained or route-generating methods. The answer should be purchasable or one step from purchasable.
- **For de novo design**, generate with a synthesizability reward or constraint, and expect 50–90% route-found rather than the 10–30% an unconstrained model gives.
- **Specify the building-block set and reaction set** in any synthesizability claim, because the claim is relative to them.
- **Validate the generated route.** A planner-found route is a hypothesis; a chemist's assessment of 20 sampled routes is the cheapest available check, and published route-quality assessments (Ch. 186) consistently find a gap between "solved by the planner" and "a chemist would run this."
