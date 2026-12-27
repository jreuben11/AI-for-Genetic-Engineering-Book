# Chapter 186 - Evaluating Synthesis Planning

- [Syntheseus](#syntheseus)
  - [What it standardizes](#what-it-standardizes)
  - [What the re-evaluation found](#what-the-re-evaluation-found)
  - [The best practices it codifies](#the-best-practices-it-codifies)
- [Other evaluation infrastructure](#other-evaluation-infrastructure)
- [Route quality versus solve rate](#route-quality-versus-solve-rate)
- [Expert assessment](#expert-assessment)
- [The gap between solved and workable](#the-gap-between-solved-and-workable)

Computer-aided synthesis planning has a well-documented evaluation problem, and unlike several of the cases in Part XVIII and XIX, the community response has been to build the shared infrastructure rather than only to publish the critique. This chapter covers what the re-evaluations found, what the frameworks enforce, and what route quality means once solve rate is no longer the metric.

## Syntheseus

Maziarz et al. (arXiv:2310.19796, Microsoft Research AI for Science with Cambridge, Jagiellonian and JKU Linz) argue that "imperfect benchmarks and inconsistent comparisons mask systematic shortcomings of existing techniques, and unnecessarily hamper progress," and ship an open-source library that enforces consistent evaluation by default.

### What it standardizes

For **single-step models**, a minimal interface that automatically: strips atom maps from inputs (preventing the leakage channel of Ch. 182); discards invalid outputs; deduplicates predictions; applies a consistent stereochemistry-matching rule; measures precision by round-trip accuracy against a forward model; measures inference time at batch size 1; and caches model calls during multi-step search.

For **multi-step search**, separation of the single-step model, the building-block set, the search graph and the search heuristics as independent components, so each can be varied while the others are held fixed; time-to-first-solution in both wall-clock and model calls; diversity metrics including packing-number-style disjoint-route counts; and route visualization for human inspection.

### What the re-evaluation found

Eight single-step models (Chemformer, GLN, Graph2Edits, LocalRetro, MEGAN, MHNreact, RootAligned, RetroKNN) on USPTO-50K and Pistachio 2023Q2 (3.4M preprocessed reactions, with minimal overlap with the USPTO-50K test set), all queried for $n = 100$ outputs at batch size 1 on a single V100:

- **Published numbers were both overstated and understated.** Deduplication raised top-$k$ for $k > 1$ (GLN notably); exact stereochemistry matching lowered LocalRetro's and RetroKNN's numbers, which had used a relaxed match. The ranking of state-of-the-art models changed.
- **Out-of-distribution performance degraded substantially**: top-50 accuracy below 55% on Pistachio against nearly 100% on USPTO-50K, with rankings largely preserved.
- **Template-free models did not generalize better** than template-based ones.
- **An accuracy–speed frontier exists**: SMILES-decoding transformers are slower and competitive at top-1; graph-transformation models often win at higher $k$. RetroKNN was at or near best across metrics on both datasets while remaining fast.
- In multi-step search over the 190 Retro\* hard targets with 23M eMolecules building blocks, 10-minute wall-clock cap, hyperparameters tuned per single-step model with Optuna: most single-step models let both MCTS and Retro\* find **several disjoint routes** for most targets, and the difference between MCTS and Retro\* was surprisingly small.

The authors note these multi-step results are preliminary and demonstrate the framework rather than settle the search-algorithm question.

### The best practices it codifies

Worth reproducing as a checklist, because they are the field's current standard:

*Single-step*: evaluate precision as well as recall; standardize post-processing (discard invalid, deduplicate, exact stereo by default); report inference time and reason on the Pareto front; evaluate without reaction-type hints, since that is the planning-relevant setting; strip atom maps; choose datasets carefully, acknowledging USPTO-50K's limitations.

*Multi-step*: hold the single-step model fixed when comparing search algorithms, adding guidance as a re-ranking policy over a fixed model; do not use solve rate alone to compare single-step models, since a permissive model finds unrealistic routes; cap search by a black-box resource; cache model calls; report diversity; and obtain controlled qualitative assessment from expert chemists.

## Other evaluation infrastructure

- **Procrustean Bed for AI-Driven Retrosynthesis** (arXiv:2512.07079) makes the same argument from the reproducibility side: progress in CASP is obscured by the lack of standardized evaluation infrastructure and by metrics prioritizing topological completion over chemical validity.
- **URSA** (arXiv:2607.04688, Insilico) is a chemistry-aware benchmark for *utilitarian* assessment, comparing specialized deep-learning planners with LLM-based ones on whether the output is usable.
- **RetroOOD** (arXiv:2312.10900) isolates out-of-distribution generalization.
- **AiZynthFinder** (AstraZeneca) is the widely used open implementation with a published evaluation and is the practical reference planner; **ASKCOS** (MIT) is the other, with forward prediction, condition recommendation and planning in one system.

## Route quality versus solve rate

Solve rate — the fraction of targets for which any route to purchasable materials is found — is the field's headline metric and is the wrong one on its own, for a specific reason: **a more permissive single-step model solves more targets and produces worse routes**, because it proposes reactions that do not work. Solve rate rewards exactly the model behaviour a chemist most objects to.

What route quality means, decomposed:

| Dimension | Measurement | Automatable |
|---|---|---|
| Step feasibility | round-trip accuracy per step; forward-model confidence | yes |
| Precedent | does an analogous reaction exist in a reaction database | yes |
| Convergence | longest linear sequence vs total steps | yes |
| Starting-material availability | catalogue lookup, price, quantity | yes |
| Overall yield | product of per-step yield estimates | poorly (Ch. 187) |
| Protecting-group burden | count of protect/deprotect steps | yes |
| Scalability | does each step scale; cryogenic, high-dilution, chromatography-dependent | no |
| Safety | hazardous reagents, exotherms, energetic intermediates | partially, by reagent lookup |
| Chemoselectivity | will the reaction occur at the intended site given the rest of the molecule | no |
| Strategic quality | is the disconnection a good idea | no |

The last three are what a chemist is judging when they reject a computer-generated route, and none of them is in any planner's objective.

```python
import numpy as np
from rdkit import Chem

def canon(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None

def route_metrics(route, forward_model, catalogue, reaction_db=None):
    """Automatable route-quality dimensions. The non-automatable ones are the
    reason expert assessment (section 4) remains necessary."""
    steps = route.reactions
    fwd = [forward_model.predict(r.precursors, return_confidence=True) for r in steps]
    confidences = [c for _, c in fwd]
    recovered = [canon(p) == canon(r.product) for (p, _), r in zip(fwd, steps)]

    protecting = sum(1 for r in steps
                     if any(t in r.template_label.lower()
                            for t in ("protect", "deprotect", "boc", "cbz", "tbs", "benzyl")))
    leaves = route.leaves
    return {
        "n_steps": len(steps),
        "longest_linear_sequence": route.longest_linear_sequence(),
        "convergence": route.longest_linear_sequence() / max(len(steps), 1),
        "min_forward_confidence": float(min(confidences)) if confidences else 0.0,
        "frac_steps_round_trip": sum(recovered) / max(len(steps), 1),
        "estimated_route_probability": float(np.prod(confidences)),
        "protecting_group_steps": protecting,
        "all_leaves_purchasable": all(catalogue.is_building_block(m) for m in leaves),
        "max_leaf_price_per_gram": max((catalogue.price(m) for m in leaves), default=None),
        "steps_with_precedent": (
            sum(reaction_db.has_analogue(r) for r in steps) if reaction_db else None),
    }
```

## Expert assessment

The Segler–Preuss–Waller 2018 result stands as the methodological template: a double-blind A/B test in which chemists were shown computer-generated and literature routes for the same targets and could not reliably distinguish them. That design — blinded, paired, with a literature control — is what an expert-assessment claim needs, and most subsequent work substitutes a few hand-picked example routes in a figure.

Syntheseus's recommendation is to make controlled qualitative assessment routine, as a middle ground between computational metrics and wet-lab validation. The protocol that works:

1. Sample targets randomly from the evaluation set, not by hand.
2. Generate routes from each method under matched budgets.
3. Include literature routes as a control where they exist.
4. Blind the assessor to provenance, and randomize presentation order.
5. Ask for a specific judgement — "would you run this", "would you run this at 10 g scale", "which step would you change" — rather than a Likert rating.
6. Use several assessors and report inter-rater agreement, because synthetic strategy is a matter of opinion and a single chemist's verdict is one opinion.
7. Report the rejection *reasons*, categorized. These are the most useful output of the whole exercise, because they say which objective is missing.

## The gap between solved and workable

The honest state of the field: planners solve most drug-like targets, the routes are chemically reasonable at the level of individual transformations, and the gap to a workable synthesis is in dimensions the planners do not model — chemoselectivity in the presence of the rest of the molecule, scalability, and strategy.

Three specific gaps, each a research direction:

**Reaction feasibility models.** Syntheseus points to this as the key missing component: a model that scores whether a proposed reaction will actually work, usable post hoc to assess single-step precision and to assign realistic probabilities to whole routes. Forward prediction with calibrated confidence (Ch. 183) is the current proxy and conflates its own recall with retrosynthesis precision. A dedicated feasibility model trained on reaction outcomes including failures would resolve both, and the data for it barely exist (Ch. 182).

**Conditions.** A route without conditions is not executable. Planners emit transformations; conditions are a separate prediction (Ch. 187) and are rarely integrated into the search, even though condition feasibility should constrain which disconnections are chosen.

**Context sensitivity.** A template says a reaction type applies at a site; it does not say whether the rest of the molecule tolerates the conditions, or whether a more reactive site elsewhere will react first. This is the single most common reason a chemist rejects a generated route, and modelling it requires reasoning about the whole molecule under specific conditions — which is forward prediction, closing the loop.

Until those are addressed, the correct reading of a solve rate is: the planner found a sequence of transformations each of which has precedent in isolation. That is genuinely useful — it is a starting point a chemist can revise — and it is not a synthesis.
