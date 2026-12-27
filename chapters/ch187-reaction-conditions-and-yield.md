# Chapter 187 - Reaction Conditions and Yield

- [Condition recommendation](#condition-recommendation)
- [Yield prediction and its ceiling](#yield-prediction-and-its-ceiling)
  - [Why it is hard](#why-it-is-hard)
  - [What works, and where](#what-works-and-where)
  - [Route-level yield](#route-level-yield)
- [Reaction optimization as Bayesian optimization](#reaction-optimization-as-bayesian-optimization)
- [Self-optimizing flow chemistry](#self-optimizing-flow-chemistry)
- [Extracting the data](#extracting-the-data)
- [What to report](#what-to-report)

A retrosynthesis gives a transformation; running it needs a catalyst, ligand, base, solvent, temperature, time and atmosphere. Condition selection is where synthesis planning meets the bench, where the data are worst, and where the one genuinely closed computational loop in chemistry exists — Bayesian optimization driving automated experiments.

## Condition recommendation

Given reactants and a desired product, propose conditions. Formulations:

**Hierarchical classification.** Predict catalyst, then ligand conditioned on catalyst, then base, solvent and temperature, each from a vocabulary extracted from the corpus. Coley's condition-recommendation model in ASKCOS is the reference implementation, trained on Reaxys. The factorization reflects chemical dependence — the ligand choice depends on the metal — and the vocabularies are the recorded conditions, so nothing novel is reachable.

**Retrieval of precedents.** Find similar reactions and copy their conditions. Simple, strong, and auditable — a chemist can see the precedent. **HiRes** (arXiv:2605.21420) makes this explicit with inspectable precedent memory, on the stated grounds that chemists require both accurate predictions and the precedents that justify them, which is the correct requirement for a recommendation that will be acted on.

**Open-world variable spaces.** The vocabularies are the problem: a model trained to reproduce recorded conditions cannot propose a reagent absent from its training set, and the candidate sets keep expanding. ChemVD (arXiv:2612.12286) constructs compact high-value variable subspaces from expanding candidate sets by hierarchical contrastive alignment, which addresses the failure mode rather than working around it.

**LLM-based reasoning.** From-what-to-why multi-agent systems retrieve evidence and reason about conditions (arXiv:2509.23768); RxnOptBench (arXiv:2610.02242) benchmarks LLMs on condition optimization — catalyst, ligand, solvent, reagent, temperature, time and atmosphere jointly maximizing yield and stereoselectivity — treating it as the judgement-heavy task it is. The most useful result in this line is the negative one: a 2026 EPFL analysis of LLM blind spots and strengths in predicting reaction conditions and incompatibilities (arXiv:2612.12524) addresses the specific thing a planner needs and a template cannot supply — **will these conditions destroy something else in the molecule** — and documents where the models fail at it. Functional-group incompatibility is the commonest reason a generated route fails at the bench (Ch. 186), and it is a conditions question.

```python
def condition_recommendation(rxn_smiles, retrieval_db, k=25):
    """Precedent-based recommendation with the precedents attached.
    The provenance is the point: a condition set without its precedent cannot be checked."""
    neighbours = retrieval_db.similar_reactions(rxn_smiles, k=k)
    from collections import Counter
    votes = {field: Counter() for field in ("catalyst", "ligand", "base", "solvent")}
    for rxn, sim in neighbours:
        for field, counter in votes.items():
            value = rxn.conditions.get(field)
            if value:
                counter[value] += sim                 # similarity-weighted vote
    return {
        "recommendation": {f: c.most_common(3) for f, c in votes.items()},
        "temperature_median": float(np.median(
            [r.conditions["temperature_c"] for r, _ in neighbours
             if r.conditions.get("temperature_c") is not None])),
        "precedents": [(r.reaction_id, r.doi, round(s, 3)) for r, s in neighbours[:5]],
        "n_precedents": len(neighbours),
    }
```

## Yield prediction and its ceiling

Yield is the most-requested and least-predictable reaction property.

### Why it is hard

- **The data are catastrophic.** Patent-derived yields are sparse, unreliable and truncated (a "quantitative" yield is recorded as 100%, a failed reaction is not recorded at all). Literature yields are optimized, reported for the best run, and systematically inflated.
- **Negatives are missing.** Without failed reactions, a model learns the yield distribution of reactions that worked.
- **Yield depends on execution.** Scale, stirring, water content, reagent age and the operator all matter, and none is recorded.
- **Yield is not a property of the reaction.** It is a property of the reaction *as run by someone*, and the same transformation gives 30% and 90% in two labs.

### What works, and where

HTE datasets (Ch. 182) are the exception and are where every credible yield result comes from: a defined substrate × ligand × base × additive matrix, run in one campaign under one protocol, with real zeros. On the Buchwald–Hartwig dataset (Ahneman et al., *Science* 2018), models with DFT-derived descriptors reach $R^2$ in the 0.8s **within that matrix**; extrapolating to held-out ligands or substrates is substantially worse, and that gap is the measurement of what yield prediction can and cannot do.

Reported figures to calibrate against. Chemma (Ch. 159 for the model) reports $R^2$ of 0.83 (Suzuki–Miyaura), 0.79 (Buchwald–Hartwig) and 0.74 (C–H arylation), with $R^2 \approx 0.8$ maintained on held-out substrate scopes where a random forest degrades substantially — the held-out-scope figure being the one that matters. Merck's RxnCLF (arXiv:2608.06259) states the problem precisely: labelled data are scarce and reaction space is combinatorially large and sparsely populated, limiting generalization; its answer is contrastive transformation-aware pretraining. RxnPFN (arXiv:2611.38505) takes the in-context-learning route for training-free prediction from enantioselectivity to yield, motivated by the fact that an asymmetric-catalysis screen rarely yields more than a few dozen measurements — which is the regime a prior-fitted tabular model is designed for.

The practical rule: **yield prediction works within a reaction class with HTE data and does not transfer across classes.** A yield prediction for a novel transformation with no HTE data behind it is a guess, and should be reported as a class-level prior rather than a prediction.

### Route-level yield

Multiplying per-step yield estimates to get an overall route yield compounds the errors multiplicatively and assumes independence. A five-step route at 80% per step is 33% overall; at 70% it is 17%. Since the per-step estimates carry ±20 percentage points of uncertainty, the route-level number spans an order of magnitude and should be reported as a range, or as a rank among routes rather than a figure.

## Reaction optimization as Bayesian optimization

Once the reaction is chosen, finding its best conditions is a black-box optimization over a mixed discrete–continuous space: categorical (catalyst, ligand, base, solvent) and continuous (temperature, time, concentration, equivalents). Each evaluation is an experiment costing hours and material. This is the textbook Bayesian-optimization setting, and it is the clearest success of machine learning in experimental chemistry.

Shields et al. (*Nature* 2021) established the template: a GP over featurized conditions, expected improvement acquisition, and a demonstration that the algorithm matched or beat human experts on reaction optimization. Encodings for the categorical variables — one-hot, DFT descriptors, learned embeddings — materially affect performance, with chemistry-derived descriptors winning in low data.

```python
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from scipy.stats import norm

class ReactionOptimizer:
    """GP-EI over a mixed categorical-continuous condition space.
    Categorical levels enter as descriptor vectors, not one-hot, which is what
    makes the surrogate generalize to untested levels."""

    def __init__(self, candidates, descriptors, noise=0.05):
        self.X = np.asarray(descriptors, dtype=float)      # [n_candidates, d]
        self.candidates = candidates
        mu, sd = self.X.mean(0), self.X.std(0) + 1e-9
        self.Xs = (self.X - mu) / sd
        kernel = (ConstantKernel(1.0) * Matern(length_scale=np.ones(self.Xs.shape[1]),
                                               nu=2.5)
                  + WhiteKernel(noise_level=noise))
        self.gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                           n_restarts_optimizer=5)
        self.tried, self.yields = [], []

    def suggest(self, batch=1, xi=0.01):
        if len(self.tried) < 3:                            # initial design
            rng = np.random.default_rng(len(self.tried))
            pool = [i for i in range(len(self.candidates)) if i not in self.tried]
            return list(rng.choice(pool, size=min(batch, len(pool)), replace=False))
        self.gp.fit(self.Xs[self.tried], np.asarray(self.yields))
        mu, sd = self.gp.predict(self.Xs, return_std=True)
        best = max(self.yields)
        z = (mu - best - xi) / np.maximum(sd, 1e-9)
        ei = (mu - best - xi) * norm.cdf(z) + sd * norm.pdf(z)
        ei[self.tried] = -np.inf
        return list(np.argsort(-ei)[:batch])               # greedy batch

    def observe(self, index, yield_pct):
        self.tried.append(int(index))
        self.yields.append(float(yield_pct))
```

Two refinements that matter in practice:

**Cold start.** With a large condition space and few initial observations, early BO is no better than random. Chemical priors for deciding where to search (arXiv:2509.08736) address this by using chemical knowledge to partition the space before any data exist; ORGANIC-BO (arXiv:2612.37281) learns a non-additive coupling-graph representation of the search space, since the standard additive assumption misrepresents how ligand and base interact.

**Multiple objectives.** Yield alone is the wrong objective: selectivity, impurity profile, cost and safety matter. Dynamic language-model representations for multi-objective reaction optimization (arXiv:2609.11790, Roche and EPFL) make the case that representation choice is the critical factor, and multi-objective BO over yield, selectivity and safety is the right formulation (Ch. 180).

## Self-optimizing flow chemistry

The closed loop. A continuous-flow reactor with programmable pumps, a heated reactor coil and an inline analytical detector (HPLC, IR, NMR, MS) runs a condition set, measures the outcome, and feeds it to an optimizer that chooses the next — with no human in the loop and a cycle time of minutes rather than hours.

Flow suits this better than batch for three reasons: the reactor reaches steady state so a measurement is a clean function of the conditions; residence time is set by flow rate, making time a continuous variable; and reagent consumption per experiment is microlitres.

Published systems have optimized yield, selectivity and throughput for Suzuki couplings, C–N couplings, nucleophilic aromatic substitutions, photochemical reactions and multi-step sequences, typically reaching optima in tens of experiments over hours. The limitations are chemistry-dependent: solids precipitate and block the reactor, slow reactions need impractical coil volumes, and the inline analytical method must resolve the product from everything else, which is a method-development problem of its own.

The broader framing is self-driving laboratories, where Bayesian optimization is the decision layer. Physics-informed BO workflows for self-driving materials laboratories (arXiv:2608.26016, NTT) and multi-stage BO for dynamic decision-making in SDLs (arXiv:2512.15483, KIT) cover the algorithmic side; Ch. 189 covers the robotics.

## Extracting the data

Most condition data is in figures and tables rather than text, which is why the corpora of Ch. 182 lack it. Two 2026 tool lines attack this:

- **MinerU.Chem** (arXiv:2608.03525) for optical chemical structure and reaction recognition — extracting structures, schemes and condition tables from papers and patents.
- **RxnExBench** (arXiv:2610.32221) benchmarks vision-language models on structured reaction extraction from screen tables and substrate scopes, which are the information-dense figures where condition optimization data actually lives.

If these work, the condition and yield datasets of the next few years will be substantially larger and better than ORD and ORDerly, and the ceiling on yield prediction described below will need re-measuring.

## What to report

For a condition-recommendation claim: top-$k$ accuracy per condition field against the recorded conditions, and — more informatively — whether a chemist judges the recommendation workable, since the recorded conditions are one choice among several that work. Include the precedents.

For a yield-prediction claim: the reaction class, the data source (HTE or literature), the split (random within the matrix, held-out substrate, held-out ligand, held-out reaction class — in increasing difficulty), $R^2$ and MAE in percentage points, and the standard deviation of replicate measurements where known, since that is the ceiling.

For an optimization claim: the number of experiments to reach a target yield, against random search and against a human expert's design on the same system, with the condition space fully specified.
