# Chapter 290 - Microbial Communities and Ecosystems

- [Dynamic flux balance analysis in space](#dynamic-flux-balance-analysis-in-space)
- [Alternative optima are not a numerical detail](#alternative-optima-are-not-a-numerical-detail)
- [Spatial structure does not simply favour cross-feeding](#spatial-structure-does-not-simply-favour-cross-feeding)
- [Inferring interactions](#inferring-interactions)
- [Designed consortia](#designed-consortia)
- [What the data constrain](#what-the-data-constrain)

A microbial community is the one multicellular system where genome-scale metabolism is tractable for every member. Each species has a reconstruction (Ch. 445), the interactions are mediated by diffusible metabolites rather than by mechanics, and the observable — who is present at what abundance, and what the community secretes — is measurable by sequencing and metabolomics. That combination makes community modelling the best-instrumented topic in this part and the one where a specific failure of identifiability has been quantified most precisely.

## Dynamic flux balance analysis in space

The community formulations — compartmentalisation, the choice of community objective, SteadyCom, MICOM and the coupling of an outer ODE to an inner LP — are Ch. 264. Space changes the computational object rather than the formulation. COMETS discretizes the domain into a lattice, lets metabolites diffuse between voxels, and solves one LP per species *per voxel* per step, with uptake bounds set from the voxel's current concentrations through Michaelis-Menten kinetics (Dukovski et al., *Nat. Protoc.* 2021, doi:10.1038/s41596-021-00593-3). A spatially resolved community simulation of modest size therefore performs $10^6$ to $10^8$ LP solves, and the properties of that LP family, not the biology, decide whether the simulation is feasible and whether its output is reproducible.

The structure of that LP family is unusual and exploitable. All LPs for one species share the stoichiometric matrix and the objective exactly; they differ only in a narrow subset of exchange-variable bounds, and those bounds change only marginally from one step to the next (temporal coherence) and only slightly across ensemble members (ensemble coherence). Each LP is small — $10^3$ to $10^4$ variables.

```python
# One community dFBA step with the bounds-parametric structure made explicit,
# and a lexicographic pFBA-unique rule so the returned flux vector does not
# depend on the solver's pivoting. Objective 1 maximizes biomass; objective 2
# minimizes total absolute flux subject to objective 1 at its optimum, which
# selects a single geometrically defined vertex of the optimal face.
import numpy as np
from scipy.optimize import linprog


def uptake_bounds(model, conc, dt, biomass):
    """Michaelis-Menten uptake caps, further capped by what is actually there.

    model.ex_idx: flux indices of exchange reactions, uptake negative.
    model.vmax, model.km: per-exchange kinetics. Returns a copy of lb.
    """
    lb = model.lb.copy()
    kinetic = -model.vmax * conc / (model.km + conc)
    # a species cannot take up more than the voxel holds in this step
    available = -conc / max(biomass * dt, 1e-12)
    lb[model.ex_idx] = np.maximum(kinetic, available)
    return lb


def solve_pfba_unique(model, lb, tol=1e-9):
    """Two-stage lexicographic solve. Returns (growth, flux) or (0.0, zeros).

    Stage 1: max c.v. Stage 2: min sum|v| with c.v fixed at its stage-1
    optimum, formulated by splitting each flux into non-negative parts.
    """
    n = model.S.shape[1]
    r1 = linprog(-model.c, A_eq=model.S, b_eq=np.zeros(model.S.shape[0]),
                 bounds=list(zip(lb, model.ub)), method="highs")
    if not r1.success:
        return 0.0, np.zeros(n)
    growth = float(model.c @ r1.x)

    # stage 2 in split variables v = vp - vn, vp, vn >= 0
    S2 = np.hstack([model.S, -model.S])
    A_eq = np.vstack([S2, np.hstack([model.c, -model.c])[None, :]])
    b_eq = np.concatenate([np.zeros(model.S.shape[0]), [growth]])
    bnds = ([(max(0.0, l), max(0.0, u)) for l, u in zip(lb, model.ub)] +
            [(max(0.0, -u), max(0.0, -l)) for l, u in zip(lb, model.ub)])
    r2 = linprog(np.ones(2 * n), A_eq=A_eq, b_eq=b_eq, bounds=bnds,
                 method="highs")
    if not r2.success:                       # stage 1 vertex is the fallback
        return growth, r1.x
    return growth, r2.x[:n] - r2.x[n:]


def community_step(models, biomass, conc, dt):
    """Explicit Euler step for a well-mixed community. Returns new state."""
    dC = np.zeros_like(conc)
    new_biomass = biomass.copy()
    for k, m in enumerate(models):
        if biomass[k] <= 0.0:
            continue
        lb = uptake_bounds(m, conc, dt, biomass[k])
        mu, v = solve_pfba_unique(m, lb)
        dC[m.metabolite_of_ex] += v[m.ex_idx] * biomass[k]
        new_biomass[k] = biomass[k] * np.exp(mu * dt)
    return new_biomass, np.maximum(conc + dC * dt, 0.0)
```

The `solve_pfba_unique` call is not an optimization nicety. It is the fix for the central correctness problem in this field.

## Alternative optima are not a numerical detail

Flux balance analysis pins the optimal growth rate but generally does not identify the internal flux vector, and in static FBA that degeneracy is a familiar caveat handled by flux variability analysis (Ch. 264). In dFBA it is a different and worse problem, because the *exchange* fluxes extracted from whichever optimal vertex the solver happened to return are what drive the differential equations. The arbitrary choice therefore compounds across time steps, and the trajectory depends on the solver and its pivoting rules.

Cumbo quantified this (arXiv:2610.14566). Exact solvers agreeing on the optimal growth rate for the same LP returned exchange fluxes differing by up to 2.7 mmol gDW⁻¹ h⁻¹. Integrating a 12-species gut community over 48 h under an alternative-optima envelope — 49 distinct flux-selection policies evaluated simultaneously, including the pFBA-unique rule, 32 random directions on the optimal face, and extreme secretion profiles for eight fermentation products, with all 282 828 LPs certified optimal and unique under their respective policies — gives the spread that FBA leaves undetermined:

| Quantity | Minimum | pFBA-unique | Maximum | Ratio |
|---|---|---|---|---|
| Acetate (mM) | 0.209 | 0.436 | 0.883 | 4.2× |
| Butyrate (mM) | 0.115 | 0.172 | 0.343 | 3.0× |
| H₂ (mM) | 1.17 | 1.25 | 1.79 | 1.5× |
| Propionate (mM) | 4.4×10⁻⁶ | 7.0×10⁻⁵ | 1.6×10⁻³ | 364× |
| *B. fragilis* relative abundance | 15.7% | — | 20.6% | 1.31× |

Short-chain fatty acid predictions vary by factors of three to four across equally optimal flux choices, and the uncertainty propagates into community composition because cross-feeding metabolite availability shifts with the chosen trajectory. Three conventional exact solvers running plain FBA — GLPK, HiGHS and SciPy `linprog` — land on different arbitrary trajectories inside that envelope. Even within one solver configuration, the arbitrary vertex selected produced final biomass differences up to 1.4% against a systematic uniqueness rule.

So any published dFBA prediction of a community's SCFA output that does not state a flux-selection rule is reporting one point from a band several-fold wide, and the band is a property of the model rather than of the biology. Enforcing a lexicographic pFBA-unique rule makes trajectories deterministic and platform-independent: two independent implementations of the same rule agreed to 4×10⁻¹⁵ gDW L⁻¹ in biomass and 9×10⁻¹³ mM in metabolites.

Two further findings from the same audit belong in any modelling workflow. First, solver status flags are not evidence of lexicographic optimality: FICO Xpress under default settings returned non-lexicographically-optimal fluxes for 29% of tested genome-scale LPs while reporting success. Second, GPU first-order methods built for large single LPs fail on these matrices — in a 185 088-LP coherent workload, NVIDIA cuOpt PDLP managed 0.40 LP/s and MPAX solved 12.3% of LPs at a 2.5×10⁻² maximum relative objective error, against 3 986 LP/s for HiGHS dual simplex.

The throughput fix follows the structure rather than the hardware. Because the LPs differ only in bounds, an optimal basis stays dual feasible across a whole critical region, so the solution is an affine function of the bounds and a cached basis certifies an entire batch with one dense matrix product. On the same coherent workload a certify-and-repair solver reached 47 889 LP/s on CPU, 12 to 33 times faster than HiGHS, Gurobi, Xpress, GLPK and OR-Tools GLOP; on a single A100, community ensembles reached 682 000 LP/s, requiring 76 simplex solves to evaluate 94.6 million LPs. Critical regions depend only on stoichiometry and objective, so a persistent basis atlas computed once can be distributed with a model, and under a certified unique flux rule loading it cannot change a biological result. Highly incoherent batches, where nearly every LP needs its own basis, neutralize the cache and a conventional compiled simplex is faster; and the certificates are numerical, at tolerances around $10^{-9}$, not rational proofs.

## Spatial structure does not simply favour cross-feeding

The received theory is that spatial structure favours cross-feeding, because localization gives producers and recipients preferential access to exchanged metabolites and generates positive assortment that directs returns toward producers while excluding hitchhikers. A contrary body of evidence has accumulated: assortment within species can segregate mutualistic partners, diffusion-limited assembly can be governed by metabolic flux rather than proximity, and slow mediator diffusion can weaken interactions and reduce coexistence.

A simulation study resolves the contradiction by adding a third axis to D'Souza's classification. Its identifier could not be established for this chapter, so the quantitative figures below should be traced before being quoted; the structural finding is the part that carries the argument. Cross-feeding is characterized by *directionality* (unidirectional or bidirectional), *investment* (the fraction of a producer's metabolic capacity diverted from growth to secretion, with net growth $\mu_{\text{net}} = \mu_{\text{gross}}(1-I) - \delta$), and *metabolic dependency* — whether the receiver requires the exchanged metabolite to grow (obligate) or merely benefits from it (facultative, subdivided into sequential, parallel and synergistic). Simulating all combinations in a spatially explicit individual-based model, in well-mixed and structured conditions, gives the resolution: dependency sets the *sign* of the spatial effect.

For unidirectional cross-feeding, spatial structure increases the coexistence index by about 93.8% in facultative consortia and decreases it by about 36.5% in obligate consortia, relative to well-mixed. The same physical process produces both. Localizing a producer-derived metabolite restricts a facultative receiver's extra competitive advantage to cells near producers, preventing it from outcompeting the producer; the identical localization deprives a spatially segregated obligate receiver of a metabolite it cannot grow without, weakening the coupling that its persistence requires.

Investment interacts with this. Obligate bidirectional cross-feeding has an initiation threshold — both partners must invest above a minimum or the consortium collapses — producing all-or-nothing coexistence through an ecological Allee effect, consistent with engineered mutualisms converging to an intermediate species ratio from a wide range of initial frequencies. Above threshold, well-mixed coexistence declines from near 1 to about 0.9 as investment rises, because the intrinsically faster species compounds its advantage; spatial structure confines that advantage to local neighbourhoods and holds coexistence at about 0.97. Obligate unidirectional cross-feeding initiates at low investment because the producer grows on the primary substrate regardless, but coexistence stays low until supply is sufficient; at high investment, well-mixed conditions reverse dominance so that the receiver takes over and then declines as its supply collapses with the producer, while spatial structure prevents the reversal.

Across all dependency types, spatial structure increasingly favours the *slower*-growing species as investment rises. At low investment, substrate competition dominates and local depletion by the faster species hurts its slower neighbours; at high investment, partner-derived metabolites matter more and their local retention compensates for the slower species' competitive disadvantage.

Under open boundaries, where metabolites can leave the domain or decay, the spatial effect is non-monotone in diffusivity. Low diffusivity concentrates metabolites near producers but lets them decay before reaching segregated partners; high diffusivity carries them further but loses them to the boundary. Solving the steady-state reaction-diffusion field and coupling metabolite availability to Monod growth gives a dimensionless cross-feeding reproduction number $R_0$, with persistence for $R_0 > 1$, as a product of a transport term increasing in $D$ and a local-retention term decreasing in $D$. The product has a single interior maximum at an optimal diffusivity $D^*$: neither maximal retention nor maximal dispersal is best, and transport must match the distance between partners and the rate of environmental loss. Independently, diffusive coupling in cross-feeding communities can itself produce Turing instabilities under nutrient limitation (Ch. 288), so spatial pattern in such a community need not reflect any spatial pattern in its environment.

The model's own caveats matter: it treats ecological dynamics only, with no evolution of investment, so whether these coexistence patterns survive selection for reduced investment and hitchhiker emergence is untested, and metabolites are generic rather than carrying specific diffusivities, uptake kinetics, stoichiometry and degradation rates.

## Inferring interactions

Interaction inference from community data is the inverse problem, and the usual target — a signed interaction matrix, with each pair labelled competitive, mutualistic or exploitative — discards most of what metabolism determines. Sign alone does not capture the magnitude distribution, the asymmetry, or the resource dependence, and metabolic process structure shapes those distributions in ways a sign matrix cannot represent. Metabolic network structure also governs how a community responds to *pulsed* rather than constant resource supply, so two communities with the same resource pool and the same inferred interaction signs diverge under different supply timing.

Generalized modelling offers a route to stability conclusions without committing to functional forms: parameterize a steady state by elasticities and scale parameters rather than by rate laws, and compute the Jacobian's spectrum over that parameterization. Applied to cross-feeding communities, it identifies stabilizing mechanisms without the structural assumptions that make conventional stability analysis a statement about the chosen rate laws. Consumer-resource formulations give the complementary analytic treatment of feasibility and stability jointly, which matters because a community can be dynamically stable at a state where some species have negative abundance — a mathematically stable equilibrium that does not exist.

## Designed consortia

Design turns the inference problem around: given monoculture characterizations, predict and then build a community with a wanted property. Metabolic blueprints derived from monocultures have been used to predict and design synthetic consortia, which is the strongest form of the claim because the prediction precedes the assembly. Synthetic communities with defined membership — a bacterial synthetic community on maize roots, a synthetic soil community — are where mechanistic drivers of stability can actually be tested, because the composition is known, the perturbation is controlled, and genome-scale models exist for every member. Community-level behaviour deviating from single-species predictions is the finding these systems exist to quantify.

Engineering such consortia, by dividing labour across strains, is Ch. 353; what this chapter supplies is the modelling and the honest error bars.

Two integration routes connect this chapter to the rest of the part. PhysiCelldFBA links single-cell genome-scale metabolism to spatially explicit multicellular dynamics in PhysiCell (Ch. 285), so the same machinery serves host tissue and microbial community. Coarse-graining genome-scale models for dynamic multi-scale simulation — demonstrated for *Pseudomonas aeruginosa* in gel environments — is the reduction (Ch. 267) that makes the LP count tractable when the full reconstruction is unaffordable, trading flux resolution for simulation scale.

## What the data constrain

*Stoichiometry* is the best-constrained object here, and it is what makes community modelling work at all: a reconstruction from a metagenome-assembled genome carries real information about what a species can and cannot consume.

*The objective* is not identified. Biomass maximization is an assumption, and it is the assumption from which the alternative-optima problem flows. Protein-expression-optimal formulations give emergent cooperation from a different objective and are not equivalent.

*Internal fluxes* are not identified by the optimum, demonstrably, and the consequence for a community prediction is a several-fold band on secreted metabolites. The minimum reporting standard is a stated flux-selection rule; the better standard is the envelope across policies, which is now computable in one batched run and turns flux uncertainty from an unmeasured artefact into a reported interval.

*Interaction signs and strengths* inferred from abundance time series are weakly constrained and contingent on supply timing. Where a mechanism is claimed, a monoculture-level metabolic blueprint and a designed community are the test; a fitted interaction matrix is not.

*The sign of the spatial effect* on cross-feeding is determined by metabolic dependency, not by proximity, and the dependency of a natural community's interactions is usually unknown. A model that assumes obligate exchange where the real interaction is facultative predicts the wrong sign for the effect of structuring the environment.
