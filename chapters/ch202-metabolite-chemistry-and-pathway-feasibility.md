# Chapter 202 - Metabolite Chemistry and Pathway Feasibility

Retrosynthesis over organic chemistry (Ch. 184, Ch. 185) searches reactions that a chemist can run. Retrobiosynthesis searches reactions that an enzyme can catalyze, in a cell, at physiological concentrations, without poisoning the host. The search machinery is similar; the feasibility criteria are not, and they are where most computationally proposed pathways fail.

## 1. Reaction rules over metabolic space

Enzymatic reactions are encoded as SMARTS-like transformation rules abstracted from known biochemistry, so that a rule learned from one substrate can be applied to a different one — which is exactly the substrate promiscuity of Ch. 201 §3, used as a generative operator.

| Resource | What it holds |
|---|---|
| RetroRules | reaction rules derived from curated biochemistry (MetaNetX, Rhea) at multiple reaction-centre diameters |
| BNICE / ATLAS of Biochemistry | generalized enzymatic rules applied exhaustively to enumerate hypothetical reactions between known metabolites |
| RetroPath2.0 / RetroPath RL | retrosynthetic search over rule sets, the latter with learned search policy |
| RetroBioCat | curated biocatalysis rules with enzyme-level annotation, oriented to cascade design (Ch. 188) |
| MINE databases | metabolites reachable in a small number of promiscuous steps from known ones |
| enviPath | biodegradation rules and observed environmental transformation pathways |
| Selenzyme | enzyme sequence retrieval for a proposed reaction |

The central parameter is **rule diameter** — how many bonds around the reaction centre the rule specifies. A small diameter generalizes widely and produces many chemically implausible products; a large diameter is faithful and barely generalizes. Running a search at several diameters and reporting which diameter supported each step is the honest version, and a pathway found only at diameter 2 should be labelled as such.

Learned search policies have arrived here as they did for organic retrosynthesis. An agentic framework with learned frontier selection (arXiv:2608.30702) asks the question that matters for every LLM-driven planner: how much of the performance comes from the search policy independent of the underlying reaction model — and the answer determines whether the agent is doing work or decorating a rule engine.

Two shifts in framing are worth noting. Systematic pathway comparison over the *powerset* of rule-based systems (arXiv:2608.23180) addresses the combinatorial question directly — which other enzyme subsets would also work — instead of evaluating a handful of hand-picked routes. And graph-diffusion generation of pathway candidates, validated against independent transcriptomic evidence (arXiv:2612.36060), treats metabolic reconstruction gaps as a generative problem with an external check, which is the right structure for a field where the reference network is known to be incomplete.

## 2. Thermodynamic feasibility

A proposed pathway is infeasible if no achievable set of metabolite concentrations makes every step proceed forward. This is checked at two levels, and only the second is meaningful.

**Per-reaction**: the standard transformed Gibbs energy $\Delta_r G'^\circ$ at pH, ionic strength, and temperature. Estimated by **group contribution** (decomposing the molecule into groups with fitted energies) or the **component contribution method** (Noor et al. 2013, PLoS Comput. Biol. 9:e1003098), which combines measured reactant formation energies where available with group contribution for the remainder and — importantly — returns a covariance matrix, so every estimate carries uncertainty. eQuilibrator is the standard implementation. For novel metabolites with no measured data the uncertainty is tens of kJ mol⁻¹, large enough to flip a sign, and learned estimators (dGPredictor and GNN-based approaches, bioRxiv 10.1101/2024.01.15.575679) target exactly that regime.

**Per-pathway**: the **max-min driving force** (Noor et al. 2014, PLoS Comput. Biol. 10:e1003483). Choose metabolite concentrations within physiological bounds so as to maximize the smallest thermodynamic driving force across the pathway. The result is a single number: the driving force available to the pathway's worst step. If it is near zero or negative, the pathway has a bottleneck that no amount of enzyme can overcome, because the step is at equilibrium.

```python
import numpy as np
from scipy.optimize import linprog

R_KJ = 8.314e-3            # kJ / (mol K)

def max_min_driving_force(S, dG0, T=298.15, c_min=1e-6, c_max=1e-2,
                          fixed=None):
    """Max-min driving force. S: stoichiometric matrix [n_metabolites, n_reactions]
    with reactions oriented in the forward (production) direction; dG0: standard
    transformed Gibbs energies [n_reactions], kJ/mol. fixed: {metabolite_index:
    concentration in M} for species held at known values (water, H+, cofactor ratios).

    Variables are x = [ln c_1..ln c_n, B]; maximize B subject to
        dG0_j + RT * sum_i S_ij ln c_i <= -B   for every reaction j.
    Returns B in kJ/mol: the driving force of the pathway's worst step.
    """
    S = np.asarray(S, float)
    dG0 = np.asarray(dG0, float)
    n_met, n_rxn = S.shape
    RT = R_KJ * T

    # A_ub @ x <= b_ub
    A_ub = np.hstack([RT * S.T, np.ones((n_rxn, 1))])
    b_ub = -dG0

    lo = np.full(n_met, np.log(c_min))
    hi = np.full(n_met, np.log(c_max))
    for i, c in (fixed or {}).items():
        lo[i] = hi[i] = np.log(c)
    bounds = list(zip(lo, hi)) + [(None, None)]

    res = linprog(c=np.concatenate([np.zeros(n_met), [-1.0]]),
                  A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        return {"feasible": False, "mdf": None, "message": res.message}

    ln_c, B = res.x[:n_met], res.x[-1]
    dG = dG0 + RT * (S.T @ ln_c)
    return {
        "feasible": B > 0,
        "mdf": float(B),                       # kJ/mol; > ~3 is comfortable
        "concentrations_M": np.exp(ln_c),
        "dG_per_reaction": dG,
        "bottlenecks": np.flatnonzero(np.isclose(dG, -B, atol=1e-6)),
    }
```

The bottleneck reactions are the ones at exactly $-B$: every other step has slack, and these are where the pathway must be redesigned rather than the enzyme improved. Because $\Delta_r G'^\circ$ carries uncertainty, the honest output is the MDF distribution over sampled $\Delta_r G'^\circ$ from the component-contribution covariance, not a point value.

Several lines address the problem as combinatorial optimization rather than evaluation of given routes: mixed-integer linear programming over hypergraph flows finds thermodynamically favourable pathways in a reaction network directly (arXiv:2411.15900), and the same machinery extended with kinetic annotation finds pathways guided by energy barriers (arXiv:2504.10609). For a specific case, the systematic free-energy mapping of non-oxidative glycolysis variants (arXiv:2506.19841) shows what the output looks like when it is done exhaustively for one design problem. At the whole-cell level, the accessible Gibbs energy at metabolic activation has been shown to bound long-term growth (bioRxiv 10.64898/2026.04.30.722108) — the same constraint operating on the host rather than the pathway.

Three practical points. Cofactor ratios — NADH/NAD⁺, NADPH/NADP⁺, ATP/ADP — are usually fixed rather than optimized, since the cell holds them; leaving them free lets the optimizer invent a thermodynamically convenient but physiologically impossible redox state. Concentration bounds of 1 µM to 10 mM are conventional and should be stated. And a pathway's MDF depends on which reactions are included, so a route that looks feasible in isolation may not be once it shares cofactor pools with central metabolism.

## 3. Host constraints beyond thermodynamics

A thermodynamically feasible pathway with available enzymes still fails for reasons that belong to the host.

- **Intermediate toxicity.** Aldehydes are the recurring offender — reactive toward amines and thiols, and toxic at low millimolar. Acyl-CoA accumulation sequesters the CoA pool; alcohols and terpenes above a few grams per litre disrupt membranes; many aromatics are membrane-active. A pathway whose flux-control bottleneck is downstream of an aldehyde accumulates it.
- **Cofactor and precursor drain.** Pathways demanding NADPH compete with biosynthesis and the oxidative pentose phosphate pathway's capacity; demanding acetyl-CoA competes with the TCA cycle and lipid synthesis.
- **Redox and energy balance.** A net-reducing pathway in an aerobic host, or an ATP-consuming pathway without a compensating step, is balanced on paper and not in a cell.
- **Enzyme availability and expression burden.** Every heterologous enzyme is a proteome cost, and some do not fold, localize, or acquire their cofactor in the chosen host.
- **Spontaneous side reactions.** Reactive intermediates do chemistry without an enzyme, and the products are often the observed major species.

The honest ranking of candidate pathways therefore combines: number of steps, whether each step has a known enzyme (with homology-aware evidence, Ch. 201 §2), MDF with its uncertainty, net cofactor and ATP balance, maximum predicted intermediate concentration against a toxicity threshold, and whether any intermediate is a known reactive class. Multistep frameworks that integrate these rather than treating retrobiosynthesis as a graph search (arXiv:2604.13471) are the current direction, and carbon-fixation pathway design (bioRxiv 10.1101/2025.09.13.671265) is the canonical test case because the thermodynamic constraints are tight enough to dominate.

## 4. Non-enzymatic transformation

The same rule machinery predicts what happens to a compound in the environment or in a host it was not designed for. Biodegradation pathway prediction suffers from very sparse observed data, and the response is to generate synthetic reaction data from transformation rules and pretrain on it — enviGraph (arXiv:2610.19640) does exactly this, using rule-generated reactions for graph-to-sequence pretraining before fine-tuning on observed biodegradation. The pattern, using a rule engine as a data generator for a learned model rather than as the predictor, is applicable wherever the observed data is too thin to train on and the rules are trustworthy enough to pretrain on.

## 5. Finding out what the cell actually made

Pathway engineering is checked by metabolomics, and the limiting step there is identification, not detection. An untargeted LC-MS/MS run detects thousands of features; spectral libraries annotate a small minority of them, and the rest are unknowns.

The computational chain (Part IX) is: spectrum to molecular formula, formula to structure. Formula assignment from isotope pattern and accurate mass is largely solved. Structure elucidation is not: fragmentation-tree methods with learned fingerprint prediction (SIRIUS with CSI:FingerID) rank candidates retrieved from a structure database, compound-class prediction (CANOPUS) assigns a class when no structure matches, and *de novo* structure generation from spectra (MSNovelist and successors) attempts the case where the compound is in no database — which is precisely the case for an engineered pathway's novel intermediate.

Two things make this chapter's subject the hard case for metabolite identification. An engineered intermediate may be absent from every structure database, so retrieval-based methods cannot return it. And the pathway prediction *itself* supplies a candidate set — the rule engine's proposed intermediates — which is the most useful piece of prior information available and is usually not exploited. Scoring observed spectra against the predicted intermediates of the designed pathway, rather than against a generic database, closes the loop between this chapter's prediction and Part IX's measurement.

Benchmarking in this area has the same disease as elsewhere: reported performance depends heavily on whether the test compounds, or close analogues, are in the retrieval database. Treat it as the retrieval problem it is, and report performance with the true structure removed from the candidate set (Ch. 14).
