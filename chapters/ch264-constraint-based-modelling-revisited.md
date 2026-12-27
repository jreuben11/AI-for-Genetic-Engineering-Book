# Chapter 264 — Constraint-Based Modelling Revisited

Reconstruction, the base FBA formulation and model quality control are Ch. 445. This chapter is the modelling-practice view: which variant answers which question, what each one assumes beyond stoichiometry, and where the formalism is used to produce numbers it cannot support.

## 1. The base problem and its degeneracy

$$\max_v\ c^\top v \quad \text{s.t.}\quad S v = 0,\ \ l \leq v \leq u.$$

Two assumptions carry everything: steady state, which is defensible on the timescale separation between metabolic and growth dynamics, and the objective, which is not derived from anything. Maximizing biomass flux encodes a hypothesis about evolution that holds reasonably for laboratory-evolved microbes in exponential growth and poorly for everything else — stationary phase, stress, multicellular tissue, engineered strains carrying burden (Ch. 251).

**The optimum is almost never unique.** The LP's optimal face is typically high-dimensional: many flux vectors achieve the same objective value. Reporting "the FBA flux distribution" is reporting one vertex returned by a solver, and a different solver or a different ordering returns a different one. Three correct responses:

**Flux variability analysis.** For each reaction, maximize and minimize $v_j$ subject to the objective being held at (a fraction of) its optimum. The output is an interval per reaction, and the width of that interval is the honest statement of what the model determines. Reactions with wide intervals are unconstrained by the data; reactions with zero-width intervals are the model's actual predictions.

**Parsimonious FBA.** Fix the objective at its optimum, then minimize $\sum_j |v_j|$. This selects the flux distribution of minimal total enzyme usage among the optima, which is a second hypothesis (minimal protein investment) layered on the first, and is reasonable, but it is a hypothesis and it resolves the degeneracy by assumption rather than by evidence.

**Flux sampling.** Sample uniformly from the feasible polytope, with or without an objective constraint, and report marginal distributions. Coordinate hit-and-run with rounding (CHRR) handles the ill-conditioning of genome-scale polytopes, which defeats naive hit-and-run; `optGpSampler` and COBRApy's samplers are the standard implementations. Sampling answers the question FBA is often misused to answer — what flux distributions are consistent with the constraints — without asserting an objective at all.

```python
import cobra
from cobra.flux_analysis import flux_variability_analysis, pfba
from cobra.sampling import sample

model = cobra.io.load_model("iML1515")
model.reactions.EX_glc__D_e.lower_bound = -10.0

sol = model.optimize()
fva = flux_variability_analysis(model, fraction_of_optimum=0.95, loopless=True)
fva["width"] = fva.optimum_maximum - fva.optimum_minimum \
    if "optimum_maximum" in fva else fva.maximum - fva.minimum

# Reactions whose value the model actually pins down at 95% of optimal growth:
pinned = fva[fva.width < 1e-6]
print(f"{len(pinned)} of {len(model.reactions)} reactions determined")

par = pfba(model)                       # one flux vector, chosen by minimal |v|
samples = sample(model, 5000, method="achr", thinning=100, processes=4)
print(samples[["PGI", "PFK", "G6PDH2r"]].describe())
```

`loopless=True` in FVA is not optional on a genome-scale model: without it, internal cycles (Ch. 249 §3) give reactions unbounded variability that is thermodynamically impossible and that dominates the width statistic.

## 2. Perturbation: relaxing optimality

Wild-type cells plausibly sit near an optimum; a freshly constructed knockout does not, because its regulation has not adapted. Two formulations encode this.

**MOMA** minimizes the Euclidean distance from the wild-type flux vector: $\min \lVert v - v^{\mathrm{wt}}\rVert_2$ subject to the knockout's constraints. A QP. The implicit claim is that the mutant's regulatory machinery keeps enzyme levels near wild type, so fluxes move as little as the stoichiometry forces.

**ROOM** minimizes the *number* of fluxes that change by more than a tolerance: a MILP with a binary per reaction. The claim is that regulatory adjustment is discrete and costly, so the cell changes few reactions substantially rather than many slightly.

Empirically, MOMA and ROOM predict immediately-after-knockout phenotypes better than FBA, and FBA predicts evolved-knockout phenotypes better than either — which is consistent with adaptive laboratory evolution moving a mutant toward the optimum, and is one of the cleaner validations in the field. Choose the formulation by whether the strain has been evolved.

## 3. Dynamic FBA

When the extracellular environment changes on a timescale comparable to the experiment, couple an outer ODE to an inner LP:

$$\frac{dX}{dt} = \mu(v^\ast) X, \qquad \frac{dC_i}{dt} = v_i^{\mathrm{ex}}(v^\ast)\, X,$$

with $v^\ast$ the LP solution under uptake bounds that depend on the current $C$ (typically Michaelis–Menten uptake kinetics, $u_i = u_i^{\max} C_i/(K_i + C_i)$).

Two implementations. The **static optimization approach** solves the LP at each ODE step, which is simple and introduces a discretization error that is hard to control. The **direct approach** formulates the coupled system as a DAE with the LP's optimality conditions embedded, integrated by a DAE solver; DFBAlab and similar handle this properly, including the lexicographic tie-breaking needed when the LP has multiple optima.

That tie-breaking is the correctness issue. LP degeneracy means the solution can jump discontinuously between optimal vertices as constraints vary smoothly, and a naive dFBA then produces a flux trajectory with spurious discontinuities that propagate into the concentration trajectory. Lexicographic optimization — fix the primary objective, then optimize a declared sequence of secondary objectives — selects a unique vertex continuously and removes the artefact.

Diauxic growth is the canonical validated application: the model reproduces sequential substrate consumption with a lag, from stoichiometry and uptake kinetics alone, without encoding the regulatory switch.

## 4. Adding constraints that are not stoichiometric

Each layer narrows the feasible set and adds parameters.

**Thermodynamic** (Ch. 249): direction constraints coupled to $\Delta_r G'$ with concentration variables, as a MILP. Removes infeasible directions and internal loops.

**Enzyme-constrained** (Ch. 251): $v_j \leq k_{\mathrm{cat},j} e_j$ with a protein-pool bound. Produces overflow metabolism without a hand-set oxygen bound. Inherits $k_{\mathrm{cat}}$ uncertainty.

**Regulatory.** rFBA imposes Boolean regulatory rules as time-varying bounds, which requires a Boolean regulatory model (Ch. 262) and makes the result as good as that model. SR-FBA encodes the regulatory logic in the MILP itself. PROM (Chandrasekaran and Price) replaces Boolean rules with conditional probabilities estimated from an expression compendium, so that a regulator's effect on a target is a probability that scales the target's bound — which is the pragmatic version, because it needs expression data rather than curated logic.

**Expression-derived.** GIMME, iMAT, INIT/tINIT and E-Flux map transcript levels onto reaction bounds or onto an objective penalizing flux through low-expression reactions. A systematic evaluation (Machado and Herrgård, *PLoS Computational Biology* 2014) found that these methods frequently fail to outperform the unconstrained parsimonious model on gene-essentiality and flux prediction, that their relative performance depends strongly on the dataset and the thresholding choices, and that different methods applied to the same data give substantially different flux distributions. Transcript abundance is a weak proxy for flux — it predicts enzyme abundance imperfectly, and enzyme abundance predicts flux imperfectly (Ch. 247 §7) — and these methods cannot manufacture the missing information. Use them when the question is which reactions are *off* in a tissue, which is the signal they capture best; do not use them to predict flux magnitudes.

## 5. Communities

Microbial community models compartmentalize each member's network and connect them through a shared extracellular pool. The question is what the community optimizes, and the formulations differ precisely there.

**Naive joint FBA** maximizes the sum of biomass fluxes over the merged network. This permits a solution in which one member grows and another is driven to zero because that maximizes the total, which is not a community steady state.

**SteadyCom** (Chan, Simons and Maranas) fixes the observation that at steady state all members share one community growth rate $\mu$, with relative abundances $X_k$ as variables. Each member's fluxes are scaled by its abundance, biomass flux equals $\mu X_k$, and $\sum_k X_k = 1$. For fixed $\mu$ the problem is an LP; the maximum community growth rate is found by bisection on $\mu$. The output — $\mu$ plus the abundance distribution — is directly comparable with 16S or metagenomic abundance data, which naive joint FBA's output is not.

```python
import cobra
from cobra import Model, Reaction
import numpy as np

def steadycom_feasible(members, mu, medium, abundance_lb=1e-6):
    """SteadyCom feasibility LP at fixed community growth rate mu.
    members: {name: cobra.Model with exchange reactions on a shared namespace}.
    Returns the solution with relative abundances X_k, or None if infeasible."""
    comm = Model("community")
    abund = {}
    for name, m in members.items():
        m = m.copy()
        for rxn in m.reactions:                      # namespace the interior
            if not rxn.boundary:
                rxn.id = f"{name}__{rxn.id}"
        for met in m.metabolites:
            if met.compartment != "e":
                met.id = f"{name}__{met.id}"
        comm.merge(m, inplace=True)
        X = Reaction(f"X_{name}", lower_bound=abundance_lb, upper_bound=1.0)
        comm.add_reactions([X])
        abund[name] = X

    # Biomass flux of member k must equal mu * X_k ; uptake scales with X_k.
    for name, m in members.items():
        bio = comm.reactions.get_by_id(f"{name}__{_biomass_id(m)}")
        c = comm.problem.Constraint(bio.flux_expression - mu * abund[name].flux_expression,
                                    lb=0, ub=0, name=f"growth_{name}")
        comm.add_cons_vars(c)
        for rxn in comm.reactions:
            if rxn.id.startswith(f"{name}__") and rxn.lower_bound < 0 and _is_uptake(rxn):
                lim = comm.problem.Constraint(
                    rxn.flux_expression + abs(rxn.lower_bound) * abund[name].flux_expression,
                    lb=0, ub=None, name=f"uptake_{rxn.id}")
                comm.add_cons_vars(lim)

    total = comm.problem.Constraint(sum(a.flux_expression for a in abund.values()),
                                    lb=1.0, ub=1.0, name="abundance_sum")
    comm.add_cons_vars(total)
    comm.medium = medium
    comm.objective = sum(a.flux_expression for a in abund.values())
    sol = comm.optimize()
    return sol if sol.status == "optimal" else None


def max_community_growth(members, medium, lo=0.0, hi=2.0, tol=1e-4):
    """Bisection on mu: the SteadyCom outer loop."""
    best = None
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        sol = steadycom_feasible(members, mid, medium)
        if sol is None:
            hi = mid
        else:
            lo, best = mid, sol
    return lo, best
```

(`_biomass_id` and `_is_uptake` are the model-specific lookups: the member's biomass reaction identifier, and whether an exchange is oriented as uptake in that member's convention.)

**OptCom** poses the community as a bilevel problem with each member maximizing its own objective subject to a community-level objective, which represents the game-theoretic structure honestly and is far harder to solve. **cFBA** handles cyclic, time-varying communities. **COMETS** adds space and time by running dFBA per member on a lattice (Ch. 290).

The standing conceptual problem is that community members do not optimize a shared objective and are not individually at their own optima either; SteadyCom's assumption — equal growth rates — is a consequence of steady-state coexistence rather than an optimality claim, which is why it is the most defensible of the three.

## 6. What constraint-based models determine

The feasible set is determined by stoichiometry, the uptake bounds and whatever additional constraints have been imposed. Everything inside it is permitted; nothing inside it is predicted without an objective, and the objective is an assumption.

Claims the formalism supports: a reaction cannot carry flux in this network under these bounds (infeasibility is a theorem about the network); a knockout is lethal because no feasible flux vector supports biomass production (strong, and the basis of the field's best validations, with typical genome-scale essentiality prediction accuracy in the 80–90% range against knockout libraries for well-curated models); the maximum theoretical yield of a product is $Y^{\max}$ (an upper bound, achieved by no real strain).

Claims it does not support without further argument: that the cell adopts the optimal flux distribution; that a reaction carries the flux pFBA assigned it; that a flux distribution derived from transcript-constrained FBA is quantitative. And two parameters are fitted rather than measured and absorb a great deal of error: the non-growth-associated ATP maintenance term, and the biomass composition vector, whose coefficients are usually transplanted from a different organism and growth condition and which directly scales every yield prediction.
