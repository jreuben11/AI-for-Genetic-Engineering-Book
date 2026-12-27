# Chapter 249 - Thermodynamics of Metabolic Networks

- [Transformed Gibbs energies](#transformed-gibbs-energies)
- [Estimating $\Delta_r G'^\circ$](#estimating-delta_r-gcirc)
- [Feasibility constraints in network models](#feasibility-constraints-in-network-models)
- [Max-min driving force](#max-min-driving-force)
- [Routes that pass stoichiometry and fail thermodynamics](#routes-that-pass-stoichiometry-and-fail-thermodynamics)

Stoichiometry says a pathway balances. Thermodynamics says whether it can run. A route that is stoichiometrically perfect and thermodynamically marginal will require enzyme concentrations that the cell cannot afford, or will not carry net flux at all. Thermodynamic screening is the cheapest filter in pathway design, and it is applied before any kinetic parameter is assigned.

## Transformed Gibbs energies

Biochemical reactions are written over *reactant pools* — "ATP" is the sum of ATP$^{4-}$, HATP$^{3-}$, MgATP$^{2-}$ and so on — at fixed pH, ionic strength and free Mg$^{2+}$. The thermodynamic quantity for such a pool is Alberty's transformed Gibbs energy $\Delta_f G'^\circ$, which absorbs the proton and magnesium binding equilibria into the standard state. Consequences:

- $\Delta_r G'^\circ$ is a function of pH, $I$ and pMg, not a constant of the reaction. A value quoted without those three is incomplete.
- Protons and water do not appear in the reaction quotient; their chemical potentials are in the transformed standard state.
- Reactions that differ only in proton stoichiometry are not independent, which matters when checking cycle consistency.

The driving force at actual concentrations is

$$\Delta_r G' = \Delta_r G'^\circ + RT \ln Q, \qquad Q = \prod_i c_i^{S_{ij}},$$

and flux is possible in the forward direction only if $\Delta_r G' < 0$. At 298 K, $RT \approx 2.48\ \mathrm{kJ\,mol^{-1}}$, so a tenfold concentration ratio is worth $5.7\ \mathrm{kJ\,mol^{-1}}$ — which sets the scale for how much a cell can bend a reaction's direction by adjusting pools. The relation between driving force and the forward/backward flux ratio is exact for any mechanism:

$$\frac{J^+}{J^-} = \exp\left(\frac{-\Delta_r G'}{RT}\right).$$

A reaction at $\Delta_r G' = -2.5\ \mathrm{kJ\,mol^{-1}}$ runs backwards about 37% of the time, so its net flux requires roughly $1/(1 - e^{\Delta_r G'/RT}) \approx 2.7$ times the enzyme that the same net flux would need if it were far from equilibrium. This factor is the thermodynamic penalty term in enzyme-cost models and is the quantitative reason marginal pathways are expensive.

## Estimating $\Delta_r G'^\circ$

Direct measurements exist for a few hundred reactions. Estimation fills the rest.

**Group contribution** decomposes a compound into substructural groups with additive contributions fitted to measured equilibrium constants and calorimetry. It generalizes to unmeasured compounds but errs badly where group additivity fails: strained rings, adjacent charged groups, aromatic systems, and any compound whose decomposition contains a group not represented in the training data at all (which returns no estimate rather than a bad one, if the implementation is honest).

**Component contribution** (Noor et al., *PLoS Comput Biol* 2013) is the method in current use. It projects each reaction onto the span of reactions with directly measured equilibria and applies reactant contribution there; the orthogonal residual is estimated by group contribution. The result is exact-where-measured, additive-where-not, and — this is the part routinely discarded by users — comes with a full covariance matrix over compound formation energies.

That covariance is not diagonal. Errors in a shared cofactor cancel within a reaction and accumulate across a pathway in structured ways. Propagating uncertainty by assuming independent per-reaction errors systematically misstates the uncertainty on a pathway's total driving force, usually by overestimating it for reactions sharing cofactors and underestimating it for sums along a linear route. Carry the covariance.

**eQuilibrator 3.0** (Beber et al., *Nucleic Acids Research* 2022) is the reference implementation and database: compound identification via InChIKey with cross-database mapping, component-contribution estimates with covariance, and conditions (pH, $I$, pMg, $T$) as explicit parameters. Its Python API is the standard entry point.

```python
from equilibrator_api import ComponentContribution, Q_

cc = ComponentContribution()
cc.p_h = Q_(7.5)
cc.ionic_strength = Q_("0.25M")
cc.p_mg = Q_(3.0)
cc.temperature = Q_("298.15K")

rxn = cc.parse_reaction_formula(
    "kegg:C00031 + kegg:C00002 = kegg:C00668 + kegg:C00008"   # hexokinase
)
assert rxn.is_balanced()
dg = cc.standard_dg_prime(rxn)
print(dg)                      # value with uncertainty, kJ/mol

# Physiological driving force at 1 mM glucose, 3 mM ATP, 0.1 mM G6P, 0.5 mM ADP
dgp = cc.dg_prime(rxn, {"kegg:C00031": Q_("1mM"), "kegg:C00002": Q_("3mM"),
                        "kegg:C00668": Q_("0.1mM"), "kegg:C00008": Q_("0.5mM")})
```

Learned estimators trained on the same measured corpus plus quantum-chemical descriptors (dGPredictor and graph-neural-network approaches, bioRxiv 10.1101/2024.01.15.575679) report lower held-out error than group contribution on compounds outside the additive regime, but they inherit the corpus's coverage: the measured set is concentrated in central metabolism, and error on a novel heterocycle from a designed pathway is not bounded by the reported test error. That regime is where the estimate stops being usable as a point value — for a metabolite with no measured relative the uncertainty runs to tens of kJ mol⁻¹, which is large enough to flip the sign of $\Delta_r G'^\circ$ and therefore the predicted direction of the reaction.

## Feasibility constraints in network models

Flux balance alone permits two thermodynamic violations.

**Direction violations.** FBA can run a reaction against its driving force because nothing couples $v_j$ to $\Delta_r G'_j$. Thermodynamics-based flux analysis (TMFA; Henry, Broadbelt and Hatzimanikatis, *Biophysical Journal* 2007) adds, per reaction, log-concentration variables $y_i = \ln c_i$ within measured or physiological bounds, the linear relation

$$\Delta_r G'_j = \Delta_r G'^\circ_j + RT \sum_i S_{ij} y_i,$$

and a binary $z_j$ with big-$M$ coupling so that $v_j > 0 \Rightarrow \Delta_r G'_j < 0$. The result is a MILP. Its solution is a flux distribution that admits at least one consistent metabolite concentration vector; infeasibility proves no such vector exists within the bounds.

**Loop violations.** A set of reactions forming a cycle with zero net stoichiometry can carry arbitrary flux in FBA while satisfying mass balance — a Type III extreme pathway. Physically these are perpetual motion: around a closed cycle $\sum_j \Delta_r G'_j = 0$, so not all steps can be negative. Loopless FBA (Schellenberger, Lewis and Palsson, *Biophysical Journal* 2011) enforces this with the null-space condition on internal reactions and binaries, or more cheaply by `loopless_solution` post-processing in COBRApy, which finds a loop-free flux vector with the same objective and exchange fluxes.

The same cycle condition applied to *parameters* rather than fluxes is the Wegscheider condition: equilibrium constants around any cycle must multiply to one. Independently fitting $K_{\mathrm{eq}}$ per reaction violates it; parameter balancing imposes it by construction, which is the structural reason to parameterize rate laws through Gibbs energies rather than through $K_{\mathrm{eq}}$ directly (Ch. 247).

## Max-min driving force

MDF (Noor et al., *PLoS Comput Biol* 2014) asks the design question: given a pathway and concentration bounds, what is the best achievable worst case? Maximize $B$ subject to

$$-\Delta_r G'^\circ_j - RT\sum_i S_{ij} y_i \geq B \quad \forall j, \qquad \ln c^{\min}_i \leq y_i \leq \ln c^{\max}_i.$$

This is an LP in $(y, B)$. The optimum $B^\ast$ is the driving force of the pathway's bottleneck reaction under the most favourable feasible concentration profile; $B^\ast \leq 0$ means the pathway cannot carry net flux within those bounds, whatever enzymes are expressed. The reactions sitting at exactly $-B^\ast$ in the solution are the bottlenecks, and every other step has slack: those are the steps to redesign, since improving an enzyme cannot buy driving force that the stoichiometry and the bounds do not allow.

Interpretation requires care on four points.

- **The bounds carry the result.** Default physiological ranges ($1\ \mu\mathrm{M}$ to $10\ \mathrm{mM}$) are wide, and whether a route passes often hinges on whether one intermediate is allowed to reach $10\ \mathrm{mM}$. Report the bounds with the MDF.
- **Fixed cofactor ratios dominate.** ATP/ADP/P$_\mathrm{i}$ and NAD(P)H/NAD(P)$^+$ should be pinned at measured values, not left free, or the LP will buy driving force by setting the cell's energy charge to whatever the pathway needs.
- **MDF is a bound, not a prediction.** It establishes that no concentration profile does better. It says nothing about whether the cell adopts that profile, and the optimizing profile frequently pushes several intermediates to a bound simultaneously, which is not a physiological state.
- **The network context changes the answer.** $B^\ast$ is computed over the reactions included in $S$, so a heterologous route evaluated in isolation can pass and then fail once it shares ATP, NAD(P)H and CoA pools with central metabolism, because the shared pools are no longer free to take the values the LP chose for them.

Because $\Delta_r G'^\circ$ carries uncertainty, the output to report is the distribution of $B^\ast$ over $\Delta_r G'^\circ$ vectors sampled from the component-contribution covariance, not the point value at the mean estimate. Sampling also identifies routes whose bottleneck identity changes between samples, which is a different and worse failure than a route with a low but stable $B^\ast$.

Enzyme-cost minimization generalizes MDF by replacing the min-driving-force objective with total enzyme mass, where each reaction's enzyme demand is the product of a capacity term $v/k_{\mathrm{cat}}$, a saturation term and the thermodynamic term $1/(1 - e^{\Delta_r G'/RT})$ above. It answers the better question — what does this route cost in protein — at the price of needing $k_{\mathrm{cat}}$ values with all the uncertainty of Ch. 247.

```python
import numpy as np
from scipy.optimize import linprog

def mdf(S, dg0, lnc_lo, lnc_hi, RT=2.4790, fixed=None):
    """Max-min driving force. S: m x n stoichiometry (internal metabolites x
    pathway reactions, all written in the intended direction). dg0 in kJ/mol.
    Returns (B*, ln concentrations, indices of the bottleneck reactions)."""
    m, n = S.shape
    # variables: [y_1..y_m, B]; maximize B  ->  minimize -B
    c = np.zeros(m + 1); c[-1] = -1.0
    # -dg0_j - RT * sum_i S_ij y_i >= B   ->   RT*S^T y + B <= -dg0
    A_ub = np.hstack([RT * S.T, np.ones((n, 1))])
    b_ub = -np.asarray(dg0, dtype=float)
    bounds = [(lo, hi) for lo, hi in zip(lnc_lo, lnc_hi)] + [(None, None)]
    A_eq, b_eq = None, None
    if fixed:                                   # pin measured pools
        rows = []
        vals = []
        for i, lnc in fixed.items():
            r = np.zeros(m + 1); r[i] = 1.0
            rows.append(r); vals.append(lnc)
        A_eq, b_eq = np.vstack(rows), np.array(vals)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    y, B = res.x[:m], res.x[-1]
    dg = np.asarray(dg0, dtype=float) + RT * (S.T @ y)
    return B, y, np.flatnonzero(np.isclose(dg, -B, atol=1e-6))

# Reverse beta-oxidation-style toy: four steps, one near-equilibrium bottleneck.
S = np.array([[-1.,  0.,  0.,  0.],
              [ 1., -1.,  0.,  0.],
              [ 0.,  1., -1.,  0.],
              [ 0.,  0.,  1., -1.]])
dg0 = [-12.0, 4.5, -3.0, -20.0]
lo, hi = np.log(np.full(4, 1e-6)), np.log(np.full(4, 1e-2))
B, y, bottlenecks = mdf(S, dg0, lo, hi)
print(f"MDF = {B:.2f} kJ/mol; concentrations = {np.exp(y)}; "
      f"limiting steps = {bottlenecks}")
```

A positive $B^\ast$ of less than about $1\ \mathrm{kJ\,mol^{-1}}$ should be read as infeasible in practice: it sits inside the component-contribution uncertainty on $\Delta_r G'^\circ$, which is commonly several kJ/mol per reaction, and it implies a forward/backward ratio near unity at the bottleneck.

## Routes that pass stoichiometry and fail thermodynamics

Retrosynthetic pathway enumeration over reaction-rule databases (Ch. 202) returns many routes per target, and thermodynamics eliminates a large fraction of them for recurring structural reasons.

- **Unassisted carboxylation.** Fixing CO$_2$ onto a carbon skeleton without coupling to ATP hydrolysis or a high-energy intermediate is strongly uphill. Natural carboxylases are either ATP-coupled (acetyl-CoA carboxylase), coupled to an enol/enolate intermediate (PEP carboxylase), or reductive and NAD(P)H-driven.
- **Alcohol-to-alkane and other deep reductions** at NAD(P)H potential. NAD(P)H sets a reduction potential near $-320\ \mathrm{mV}$; a step requiring more reducing power needs reduced ferredoxin ($\approx -420\ \mathrm{mV}$) and therefore an electron-bifurcating or ATP-driven source.
- **Thermodynamic dead-ends from thioester hydrolysis.** A route that spends a CoA thioester on an unfavourable condensation and then cannot regenerate it has a locally feasible step and an infeasible cycle; checking per-reaction $\Delta_r G'$ without the cycle condition misses this.
- **Concentration-coupled chains.** Three consecutive mildly endergonic steps can each be made feasible by pushing the intermediate pools, but not simultaneously — the required profile is monotone over a range exceeding the bounds. This is exactly what MDF detects and per-reaction screening does not.

The operational order for a designed pathway: balance it, run component contribution with covariance, run MDF with cofactor ratios pinned and intermediate bounds justified, run ECM if $k_{\mathrm{cat}}$ estimates exist, and only then assign rate laws and build the kinetic model of Ch. 248. Routes that survive this filter are a small fraction of routes that survive stoichiometry alone, and the ordering of survivors by $B^\ast$ or by enzyme cost correlates with experimentally achieved titres better than any stoichiometric yield ranking.
