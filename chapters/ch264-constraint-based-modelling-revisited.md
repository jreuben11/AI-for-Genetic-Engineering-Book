# Chapter 264 - Constraint-Based Modelling Revisited

- [The base problem and its degeneracy](#the-base-problem-and-its-degeneracy)
- [Perturbation: relaxing optimality](#perturbation-relaxing-optimality)
- [Dynamic FBA](#dynamic-fba)
- [Adding constraints that are not stoichiometric](#adding-constraints-that-are-not-stoichiometric)
- [Communities](#communities)
- [What constraint-based models determine](#what-constraint-based-models-determine)

Reconstruction, the base FBA formulation and model quality control are Ch. 445. This chapter is the modelling-practice view: which variant answers which question, what each one assumes beyond stoichiometry, and where the formalism is used to produce numbers it cannot support.

## The base problem and its degeneracy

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

`loopless=True` in FVA is not optional on a genome-scale model: without it, internal cycles (Ch. 249) give reactions unbounded variability that is thermodynamically impossible and that dominates the width statistic.

## Perturbation: relaxing optimality

Wild-type cells plausibly sit near an optimum; a freshly constructed knockout does not, because its regulation has not adapted. Two formulations encode this.

**MOMA** minimizes the Euclidean distance from the wild-type flux vector: $\min \lVert v - v^{\mathrm{wt}}\rVert_2$ subject to the knockout's constraints. A QP. The implicit claim is that the mutant's regulatory machinery keeps enzyme levels near wild type, so fluxes move as little as the stoichiometry forces.

**ROOM** minimizes the *number* of fluxes that change by more than a tolerance: a MILP with a binary per reaction. The claim is that regulatory adjustment is discrete and costly, so the cell changes few reactions substantially rather than many slightly.

Empirically, MOMA and ROOM predict immediately-after-knockout phenotypes better than FBA, and FBA predicts evolved-knockout phenotypes better than either — which is consistent with adaptive laboratory evolution moving a mutant toward the optimum, and is one of the cleaner validations in the field. Choose the formulation by whether the strain has been evolved.

## Dynamic FBA

When the extracellular environment changes on a timescale comparable to the experiment, couple an outer ODE to an inner LP:

$$\frac{dX}{dt} = \mu(v^\ast) X, \qquad \frac{dC_i}{dt} = v_i^{\mathrm{ex}}(v^\ast)\, X,$$

with $v^\ast$ the LP solution under uptake bounds that depend on the current $C$ (typically Michaelis–Menten uptake kinetics, $u_i = u_i^{\max} C_i/(K_i + C_i)$).

Two implementations. The **static optimization approach** solves the LP at each ODE step, which is simple and introduces a discretization error that is hard to control. The **direct approach** formulates the coupled system as a DAE with the LP's optimality conditions embedded, integrated by a DAE solver; DFBAlab and similar handle this properly, including the lexicographic tie-breaking needed when the LP has multiple optima.

That tie-breaking is the correctness issue. LP degeneracy means the solution can jump discontinuously between optimal vertices as constraints vary smoothly, and a naive dFBA then produces a flux trajectory with spurious discontinuities that propagate into the concentration trajectory. Lexicographic optimization — fix the primary objective, then optimize a declared sequence of secondary objectives — selects a unique vertex continuously and removes the artefact.

Diauxic growth is the canonical validated application: the model reproduces sequential substrate consumption with a lag, from stoichiometry and uptake kinetics alone, without encoding the regulatory switch.

## Adding constraints that are not stoichiometric

Each layer narrows the feasible set and adds parameters.

**Thermodynamic** (Ch. 249): direction constraints coupled to $\Delta_r G'$ with concentration variables, as a MILP. Removes infeasible directions and internal loops.

**Enzyme-constrained** (Ch. 251): $v_j \leq k_{\mathrm{cat},j} e_j$ with a protein-pool bound. Produces overflow metabolism without a hand-set oxygen bound. Inherits $k_{\mathrm{cat}}$ uncertainty.

**Regulatory.** rFBA imposes Boolean regulatory rules as time-varying bounds, which requires a Boolean regulatory model (Ch. 262) and makes the result as good as that model. SR-FBA encodes the regulatory logic in the MILP itself. PROM (Chandrasekaran and Price) replaces Boolean rules with conditional probabilities estimated from an expression compendium, so that a regulator's effect on a target is a probability that scales the target's bound — which is the pragmatic version, because it needs expression data rather than curated logic.

**Expression-derived.** GIMME, iMAT, INIT/tINIT and E-Flux map transcript levels onto reaction bounds or onto an objective penalizing flux through low-expression reactions. A systematic evaluation (Machado and Herrgård, *PLoS Computational Biology* 2014) found that these methods frequently fail to outperform the unconstrained parsimonious model on gene-essentiality and flux prediction, that their relative performance depends strongly on the dataset and the thresholding choices, and that different methods applied to the same data give substantially different flux distributions. Transcript abundance is a weak proxy for flux — it predicts enzyme abundance imperfectly, and enzyme abundance predicts flux imperfectly (Ch. 247) — and these methods cannot manufacture the missing information. Use them when the question is which reactions are *off* in a tissue, which is the signal they capture best; do not use them to predict flux magnitudes.

## Communities

The first decision in a multi-organism model is compartmentalisation. A *lumped* model pools all members' reactions into one network, which is computationally trivial and biologically wrong: it lets any organism's enzymes act on any other's intracellular metabolites. A *compartmentalised* model gives each member its own internal metabolite set plus a shared extracellular pool, so exchange between members must pass through transporters the member models actually encode. Only the second can represent cross-feeding, auxotrophy or metabolic division of labour.

The second is the objective, and the formulations differ precisely there. Single-organism FBA maximizes biomass flux on the argument that a lineage under selection approximates a growth-rate optimiser; no corresponding argument exists for a community, which is not a unit of selection.

**Naive joint FBA** maximizes the sum of biomass fluxes over the merged network. This permits a solution in which one member grows and another is driven to zero because that maximizes the total, which is not a community steady state; Chan, Simons and Maranas note that joint FBA also admits a non-growing organism supplying substrate to a growing one, and typically needs ad hoc constraints to reproduce observed co-growth (*PLoS Comput. Biol.* 2017, 13:e1005539).

**SteadyCom** (same paper) replaces the shared objective with the condition for time-averaged coexistence: all members share one community growth rate $\mu$, with relative abundances $X_k$ as variables. Each member's fluxes are scaled by its abundance, biomass flux equals $\mu X_k$, and $\sum_k X_k = 1$. The equal-rate requirement "applies not at every time point but averaged over the time interval of the study", so instantaneous composition may vary. "Though nonlinear, SteadyCom becomes a linear program (LP) once the community growth rate μ is fixed", and the maximum $\mu$ follows from testing feasibility at successive values — bisection suffices — generally in fewer than ten iterations for an accuracy of 10⁻⁶ or better. The output, $\mu$ plus the abundance distribution, is directly comparable with 16S or metagenomic abundance data, which naive joint FBA's output is not.

A two-member cross-feeding pair is enough to separate the formulations. Organism A ferments glucose to acetate and is auxotrophic for an amino acid; organism B respires the acetate and secretes the amino acid.

```python
"""SteadyCom-style community FBA: equal growth rate, abundances as variables."""
import numpy as np
from scipy.optimize import linprog

# Organism A: ferments glucose to acetate, is auxotrophic for an amino acid.
A_MET = ["glc", "ac", "atp", "aa"]
A_RXN = ["glc_in", "ferment", "ac_out", "aa_in", "BIO"]
S_A = np.array([                       # rows = metabolites, cols = reactions
    [ 1, -1,  0,  0,  0],              # glc
    [ 0,  2, -1,  0,  0],              # ac
    [ 0,  2,  0,  0, -2],              # atp
    [ 0,  0,  0,  1, -1],              # aa
], float)
UB_A = np.array([10.0, 100.0, 100.0, 100.0, 100.0])   # per gDW of A

# Organism B: respires acetate, secretes the amino acid A needs.
B_MET = ["ac", "atp", "aa"]
B_RXN = ["ac_in", "respire", "aa_synth", "aa_out", "BIO"]
S_B = np.array([
    [ 1, -1,  0,  0,  0],              # ac
    [ 0,  3, -2,  0, -1],              # atp
    [ 0,  0,  1, -1,  0],              # aa
], float)
UB_B = np.array([100.0, 100.0, 100.0, 100.0, 100.0])

GLC_SUPPLY = 5.0                       # mmol gDW_community^-1 h^-1
NA, NB = len(A_RXN), len(B_RXN)
N = NA + NB + 2                        # V_A, V_B, X_A, X_B
iA, iB, iXA, iXB = slice(0, NA), slice(NA, NA + NB), NA + NB, NA + NB + 1

def _blocks(mu):
    """Equalities and inequalities of the SteadyCom LP at fixed community rate mu.

    Fluxes V = X_k * v_k are abundance-weighted, so S_k V_k = 0 still holds and the
    growth coupling V_k[BIO] = mu * X_k is linear once mu is fixed.
    """
    A_eq = np.zeros((S_A.shape[0] + S_B.shape[0] + 3, N))
    A_eq[: S_A.shape[0], iA] = S_A
    A_eq[S_A.shape[0] : S_A.shape[0] + S_B.shape[0], iB] = S_B
    r = S_A.shape[0] + S_B.shape[0]
    A_eq[r, iA.start + A_RXN.index("BIO")] = 1.0        # V_A[BIO] - mu X_A = 0
    A_eq[r, iXA] = -mu
    A_eq[r + 1, iB.start + B_RXN.index("BIO")] = 1.0    # V_B[BIO] - mu X_B = 0
    A_eq[r + 1, iXB] = -mu
    A_eq[r + 2, [iXA, iXB]] = 1.0                       # abundances sum to 1
    b_eq = np.zeros(A_eq.shape[0]); b_eq[-1] = 1.0

    rows, rhs = [], []
    g = np.zeros(N); g[iA.start + A_RXN.index("glc_in")] = 1.0
    rows.append(g); rhs.append(GLC_SUPPLY)              # shared glucose supply
    x = np.zeros(N)                                     # acetate pool: uptake <= release
    x[iB.start + B_RXN.index("ac_in")] = 1.0
    x[iA.start + A_RXN.index("ac_out")] = -1.0
    rows.append(x); rhs.append(0.0)
    y = np.zeros(N)                                     # amino-acid pool
    y[iA.start + A_RXN.index("aa_in")] = 1.0
    y[iB.start + B_RXN.index("aa_out")] = -1.0
    rows.append(y); rhs.append(0.0)
    for j, ub in enumerate(UB_A):                       # V <= X_k * v_max
        row = np.zeros(N); row[iA.start + j] = 1.0; row[iXA] = -ub
        rows.append(row); rhs.append(0.0)
    for j, ub in enumerate(UB_B):
        row = np.zeros(N); row[iB.start + j] = 1.0; row[iXB] = -ub
        rows.append(row); rhs.append(0.0)
    return A_eq, b_eq, np.array(rows), np.array(rhs)

def feasible(mu):
    A_eq, b_eq, A_ub, b_ub = _blocks(mu)
    res = linprog(np.zeros(N), A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=[(0, None)] * N, method="highs")
    return res

def steadycom(lo=0.0, hi=20.0, tol=1e-6):
    best = feasible(lo)
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        res = feasible(mid)
        if res.status == 0:
            lo, best = mid, res
        else:
            hi = mid
    return lo, best

mu, res = steadycom()
V = res.x
print(f"community growth rate mu = {mu:.4f} /h")
print(f"abundances: X_A = {V[iXA]:.3f}, X_B = {V[iXB]:.3f}")
for name, v in zip(A_RXN, V[iA]):
    print(f"  A.{name:<9}{v:8.3f}")
for name, v in zip(B_RXN, V[iB]):
    print(f"  B.{name:<9}{v:8.3f}")

# Joint FBA: maximise summed biomass with no equal-rate constraint.
A_eq, b_eq, A_ub, b_ub = _blocks(0.0)
A_eq, b_eq = A_eq[:-3], b_eq[:-3]                       # drop growth coupling and sum(X)
c = np.zeros(N)
c[iA.start + A_RXN.index("BIO")] = -1.0
c[iB.start + B_RXN.index("BIO")] = -1.0
A_ub2 = np.vstack([A_ub, np.eye(N)[[iXA, iXB]].sum(0)[None, :]])
joint = linprog(c, A_ub=A_ub2, b_ub=np.append(b_ub, 1.0), A_eq=A_eq, b_eq=b_eq,
                bounds=[(0, None)] * N, method="highs")
jv = joint.x
bioA, bioB = jv[iA.start + A_RXN.index("BIO")], jv[iB.start + B_RXN.index("BIO")]
print(f"\njoint FBA total biomass flux = {-joint.fun:.3f}"
      f"  (X_A {jv[iXA]:.3f}, X_B {jv[iXB]:.3f})")
print(f"  implied per-organism rates: A {bioA / jv[iXA]:.2f} /h, B {bioB / jv[iXB]:.2f} /h")
```

The two formulations disagree about both the composition and the answer. A's biomass stoichiometry makes its growth rate equal to its glucose uptake, so the per-gDW uptake bound of 10 caps $\mu$ at 10 h⁻¹ and the community biomass flux at $\mu\sum_k X_k = 10$. Joint FBA reaches 25, and it gets there by driving A's biomass flux to 5 and B's to 20 while B consumes nothing but the acetate A excretes. Because the shared glucose supply forces $X_A \geq 0.5$ and B's biomass flux forces $X_B \geq 0.2$, B's specific growth rate exceeds A's by a factor between 4 and 16 at every optimal vertex. No chemostat sustains that: B washes A out, and with A gone there is no acetate and no community. The objective-function problem in concrete form — joint FBA's objective is not wrong for a reason the solver can detect.

Degeneracy does not disappear under the equal-rate constraint. Any $X_A \in [0.2, 0.5]$ attains $\mu = 10$ here, so the abundances printed are one point in an interval, and the 4-to-16-fold spread in the joint-FBA growth-rate ratio is the same artefact: both formulations pin the biomass fluxes and leave the composition partly free. Relative abundance is therefore an FVA quantity, not a point prediction, which is how the SteadyCom paper reports it — maximum and minimum relative abundance per member, by FVA at a fixed community growth rate (Chan, Simons and Maranas, *PLoS Comput. Biol.* 2017, 13:e1005539, Fig 2).

Several further formulations are in use. **OptCom** poses the community as a bilevel problem with each member maximizing its own objective subject to a community-level objective, which represents the game-theoretic structure honestly and is far harder to solve (Zomorrodi and Maranas, *PLoS Comput. Biol.* 2012, 8:e1002363). **cFBA** assumes balanced growth — one specific growth rate for all members with every intracellular and extracellular metabolite at steady state — and computes the community growth rate, the intra- and inter-species fluxes and the relative biomass fractions together (Khandelwal et al., *PLoS ONE* 2013, doi:10.1371/journal.pone.0064567). **MICOM** takes relative abundances from metagenomic data as weights rather than solving for them, and resolves the degeneracy by a two-step cooperative trade-off: maximize community growth, then minimize the sum of squared member growth rates subject to community growth held at a fraction of its maximum (Diener, Gibbons and Resendis-Antonio, *mSystems* 2020, 5:e00606-19). **COMETS** drops the steady state instead, running dFBA per member on a lattice with diffusion between voxels (Dukovski et al., *Nat. Protoc.* 2021, doi:10.1038/s41596-021-00593-3); **BacArena** makes the agent an individual cell rather than a voxel population, solving one FBA per individual per time step alongside metabolite diffusion, movement and division (Bauer et al., *PLoS Comput. Biol.* 2017, 13:e1005544).

The standing conceptual problem is that community members do not optimize a shared objective and are not individually at their own optima either; SteadyCom's assumption — equal growth rates — is a consequence of steady-state coexistence rather than an optimality claim, which is why it is the most defensible of the objectives on offer. It is still an ecological assumption imposed from outside, defensible for a well-mixed continuous culture and much less so for a gut with spatial structure and non-uniform washout.

## What constraint-based models determine

The feasible set is determined by stoichiometry, the uptake bounds and whatever additional constraints have been imposed. Everything inside it is permitted; nothing inside it is predicted without an objective, and the objective is an assumption.

Claims the formalism supports: a reaction cannot carry flux in this network under these bounds (infeasibility is a theorem about the network); a knockout is lethal because no feasible flux vector supports biomass production (strong, and the basis of the field's best validations, with typical genome-scale essentiality prediction accuracy in the 80–90% range against knockout libraries for well-curated models); the maximum theoretical yield of a product is $Y^{\max}$ (an upper bound, achieved by no real strain).

Claims it does not support without further argument: that the cell adopts the optimal flux distribution; that a reaction carries the flux pFBA assigned it; that a flux distribution derived from transcript-constrained FBA is quantitative. And two parameters are fitted rather than measured and absorb a great deal of error: the non-growth-associated ATP maintenance term, and the biomass composition vector, whose coefficients are usually transplanted from a different organism and growth condition and which directly scales every yield prediction.
