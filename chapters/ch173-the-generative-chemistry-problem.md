# Chapter 173 - The Generative Chemistry Problem

- [Problem formulations](#problem-formulations)
- [The metrics that do not work](#the-metrics-that-do-not-work)
- [The benchmark suites](#the-benchmark-suites)
- [The reward-hacking problem](#the-reward-hacking-problem)
- [What to measure instead](#what-to-measure-instead)
- [Where generative chemistry earns its place](#where-generative-chemistry-earns-its-place)

Generative chemistry proposes molecules rather than selecting them. The shift from screening a library to sampling a distribution changes what the computational problem is, and it changes the evaluation problem completely: a screening method can be measured by whether its hits are active, while a generative method can produce $10^6$ molecules that satisfy every published metric and none that anyone can make.

## Problem formulations

**Unconditional generation.** Sample from $p(\text{molecule})$ fitted to a training distribution. Almost never useful on its own; the diagnostic value is that it tests whether the model has learned chemical validity and the training distribution's shape.

**Property-conditioned generation.** Sample from $p(\text{molecule} \mid y)$ for a target property value, or optimize $\mathbb{E}_{p_\theta}[r(\text{molecule})]$ for a reward $r$. The reward is a predictive model, so the generator inherits every weakness of that model — this is the central structural problem of the field, and it is reward hacking.

**Target-conditioned (structure-based) generation.** Sample from $p(\text{ligand} \mid \text{pocket})$, generating atoms and coordinates inside a binding site. Part XX's Ch. 175–178.

**Constrained generation.** Hold part of the molecule fixed and generate the rest: scaffold decoration, R-group enumeration, linker design, fragment growing. This is where generative chemistry delivers most of its practical value, because the constraint supplies the chemistry knowledge the model lacks (Ch. 177).

**Optimization in a learned latent space.** Encode molecules to a continuous latent, optimize a property there with gradients or Bayesian optimization, decode. The VAE formulation (Ch. 174).

**Synthesis-constrained generation.** Generate a synthetic route and read the molecule off its product, so that synthesizability holds by construction (Ch. 179).

## The metrics that do not work

The conventional triad — validity, uniqueness, novelty — and the standard property filters are satisfied by trivial models and are now actively misleading.

**Validity** is the fraction of outputs that parse and sanitize. Any grammar-constrained decoder achieves 100%, and SELFIES (Ch. 155) achieves it by construction, so reporting validity for a SELFIES model reports a property of the representation. A model emitting `CCCCCCCCCC` is 100% valid.

**Uniqueness** is the fraction of distinct molecules in a sample. Trivially gamed by raising sampling temperature.

**Novelty** is the fraction not in the training set. Maximized by generating nonsense: the further from the training distribution, the more novel and the less useful. Novelty and quality are in tension by construction, and reporting them separately hides the trade-off.

**QED** (quantitative estimate of drug-likeness) is a desirability function over eight descriptors fitted to a set of oral drugs. It is bounded in [0,1], it is easy to optimize, and optimizing it produces molecules that score well and look wrong — QED has no information about the target, about synthesizability, or about anything a project cares about. Reporting mean QED of generated molecules is the field's most common empty metric.

**SA score** (synthetic accessibility) is a fragment-frequency heuristic: fragments common in PubChem score as easy, rare ones as hard, with size and complexity penalties. It correlates with chemist judgement at rank level and is routinely optimized directly, at which point it stops measuring anything — a model rewarded for low SA score learns to emit common fragments, which is not the same as being synthesizable.

**Vina docking score** as a generative reward is the specific failure that defines the structure-based subfield. Docking scores correlate with molecular size (Ch. 164), so maximizing a docking score produces large, greasy, high-scoring molecules. Published comparisons routinely report generated molecules with better mean docking scores than the *reference crystallographic ligands*, which should be read as a falsification of the metric rather than as a result.

```python
# Diagnostic: the size-confound check every generative-docking result needs.
import numpy as np
from scipy.stats import pearsonr

def size_confound(scores, n_heavy, ref_scores, ref_n_heavy):
    """If generated molecules beat reference ligands on docking score while
    being larger, the comparison is measuring size, not design."""
    return {
        "r_score_vs_size": pearsonr(scores, n_heavy)[0],
        "mean_heavy_gen": float(np.mean(n_heavy)),
        "mean_heavy_ref": float(np.mean(ref_n_heavy)),
        "mean_score_gen": float(np.mean(scores)),
        "mean_score_ref": float(np.mean(ref_scores)),
        "ligand_efficiency_gen": float(np.mean(-np.asarray(scores) / n_heavy)),
        "ligand_efficiency_ref": float(np.mean(-np.asarray(ref_scores) / ref_n_heavy)),
    }
```

Ligand efficiency, not raw score, is the comparison that survives. If generated molecules have worse LE than the reference ligands, the model has learned to be big.

## The benchmark suites

**GuacaMol** defines distribution-learning benchmarks (validity, KL divergence of descriptor distributions, Fréchet ChemNet Distance) and 20 goal-directed tasks: rediscovery of known drugs from a training set with them removed, similarity to a target molecule, isomer generation, median-molecule tasks, and multi-property objectives ("Osimertinib MPO"). The goal-directed suite is more informative than the distribution one, and even it is saturated — a genetic algorithm over SMILES mutations beats most deep generative models on the GuacaMol suite, which was the finding of the suite's own follow-up literature and remains true.

**MOSES** provides a cleaned ZINC subset with a fixed scaffold split and distribution metrics (FCD, SNN, scaffold similarity, internal diversity, filters passed). Useful for distribution matching, silent on utility.

**Practical Molecular Optimization (PMO)** is the methodological correction: it fixes the *oracle budget* (e.g. 10,000 calls) and measures the area under the top-$k$ average-property curve as a function of calls. Because every real campaign is oracle-limited, sample efficiency is the quantity that matters, and PMO's finding was that many methods that look strong at unlimited budget are poor under a realistic one — with simple methods (genetic algorithms, REINVENT-style RL on SMILES) near the top.

**GenBench3D** and **PoseCheck** evaluate 3D generative models on conformation quality and physical validity rather than on 2D properties (Ch. 178).

A systematic 2026 evaluation of molecule-generation models for de novo design, from benchmarks through to practical insights (arXiv:2609.10099), is the current consolidated survey of what the benchmarks do and do not show.

## The reward-hacking problem

A generative model optimizing a learned reward will find the reward model's errors. This is not a tuning issue; it is the generic behaviour of optimization against an imperfect surrogate, and chemistry makes it worse because the proxies are weak (Ch. 157, Ch. 167) and the search space is enormous.

The mechanism, concretely: a QSAR model trained on a project's series has an applicability domain; a generator optimizing it will leave that domain, because the highest-predicted compounds are off-distribution, where the model extrapolates and the extrapolation is optimistic. The generator is therefore a search for the QSAR model's adversarial examples.

Mitigations, none complete:

- **Constrain to the applicability domain.** Penalize distance from the training set, or reject outside it. Caps the achievable novelty, which is the point.
- **Use an uncertainty-aware reward**: optimize a lower confidence bound, $\hat\mu - \kappa\hat\sigma$, rather than $\hat\mu$. Requires calibrated uncertainty (Ch. 163) and buys robustness at the cost of conservatism.
- **Ensemble disagreement as a penalty**, which is the cheap version of the above.
- **Independent oracles.** Score with a model that shares neither training data nor architecture with the reward. Agreement between a learned score and a physics score is much harder to hack than either alone.
- **Physics in the loop.** A strain-energy or clash penalty (Ch. 178) cannot be satisfied by a molecule that is not geometrically real.
- **Synthesizability by construction** (Ch. 179), which removes the largest class of degenerate solutions.

## What to measure instead

A generative-chemistry result should report, in this order:

1. **What was made and measured.** Number of molecules synthesized, number assayed, hit rate, potency distribution, and the comparison arm (random selection from the same accessible space, or the project's historical rate). Ch. 181 covers this.
2. **Synthesizability, by retrosynthesis rather than by SA score.** The fraction of generated molecules for which a retrosynthesis planner (Ch. 185) finds a route to purchasable starting materials, within a step budget, and the fraction present in or one step from a make-on-demand catalogue.
3. **Physical validity, for 3D methods.** PoseBusters checks, steric clashes against the pocket, strain energy relative to the relaxed conformer, and interaction counts compared to reference ligands (Ch. 178).
4. **Ligand efficiency**, not raw docking score, against reference ligands for the same target.
5. **Independent-oracle agreement.** The reward model's score and at least one method that shares nothing with it.
6. **Sample efficiency under a fixed oracle budget** (the PMO protocol), since unlimited-budget results do not transfer.
7. **Diversity of the output at matched quality** — the number of distinct scaffolds among molecules above a quality threshold, not the diversity of the raw sample.
8. **Comparison against a genetic algorithm** over the same objective and budget. This is the baseline that most deep generative models have not cleanly beaten, and omitting it is the field's standard oversight.

```python
def generative_report(mols, scores, retro_planner, pocket=None, ref_mols=None,
                      quality_threshold=None):
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    rep = {"n": len(mols)}

    # Synthesizability by actual route search, not SA score.
    solved = [retro_planner.solve(Chem.MolToSmiles(m), max_steps=5) for m in mols]
    rep["frac_route_found"] = float(np.mean([s is not None for s in solved]))
    rep["median_route_steps"] = float(np.median([len(s) for s in solved if s]))

    # Diversity at matched quality, not raw diversity.
    if quality_threshold is not None:
        keep = [m for m, s in zip(mols, scores) if s <= quality_threshold]
        scaffolds = {MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in keep}
        rep["n_above_threshold"] = len(keep)
        rep["n_scaffolds_above_threshold"] = len(scaffolds)

    if ref_mols is not None:
        rep.update(size_confound(scores, [m.GetNumHeavyAtoms() for m in mols],
                                 ref_scores, [m.GetNumHeavyAtoms() for m in ref_mols]))
    return rep
```

## Where generative chemistry earns its place

Screening a $10^{11}$-compound catalogue (Ch. 169) already covers a large, synthesizable, diverse region of chemical space at hit rates of 11 to 22% in the published campaigns. A generative model must beat that, and the honest cases where it does are specific:

- **Constrained design** where the answer is not in any catalogue: linkers for a specific fragment pair with a specific geometry, a macrocyclization, a degrader linker (Ch. 200), a scaffold hop that preserves a pharmacophore while escaping an IP position.
- **Modalities with no catalogue**: macrocycles, peptidomimetics, lipids (Ch. 203), oligonucleotide modification patterns (Ch. 204).
- **Multi-objective optimization within a series**, where the generator is proposing analogues under several simultaneous constraints and the chemistry is close enough to the training data that the model is interpolating (Ch. 180).
- **Expansion from a confirmed hit**, where the generator proposes the next round and the project's own measured data is the reward model.

The case where generative chemistry is weakest is also the one it is most often applied to: unconstrained de novo design against a pocket, scored by docking, with no synthesis. That configuration has produced a large literature and very few molecules.
