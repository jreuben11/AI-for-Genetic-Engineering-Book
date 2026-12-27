# Chapter 202 - Metabolite Chemistry and Pathway Feasibility

- [Reaction rules over metabolic space](#reaction-rules-over-metabolic-space)
- [Thermodynamic feasibility](#thermodynamic-feasibility)
- [Host constraints beyond thermodynamics](#host-constraints-beyond-thermodynamics)
- [Non-enzymatic transformation](#non-enzymatic-transformation)
- [Finding out what the cell actually made](#finding-out-what-the-cell-actually-made)

Retrosynthesis over organic chemistry (Ch. 184, Ch. 185) searches reactions that a chemist can run. Retrobiosynthesis searches reactions that an enzyme can catalyze, in a cell, at physiological concentrations, without poisoning the host. The search machinery is similar; the feasibility criteria are not, and they are where most computationally proposed pathways fail.

## Reaction rules over metabolic space

Enzymatic reactions are encoded as SMARTS-like transformation rules abstracted from known biochemistry, so that a rule learned from one substrate can be applied to a different one — which is exactly the substrate promiscuity of Ch. 201, used as a generative operator.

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

## Thermodynamic feasibility

A proposed pathway is infeasible if no achievable set of metabolite concentrations makes every step proceed forward. Per-reaction screening on $\Delta_r G'^\circ$ alone is not that check, because consecutive mildly endergonic steps can each be rescued by a concentration profile that no single profile satisfies simultaneously; the pathway-level criterion is the max-min driving force, and both it and the component-contribution estimation of $\Delta_r G'^\circ$ with its covariance are developed in Ch. 249. A retrobiosynthetic enumeration should run MDF with cofactor ratios pinned before any route is costed or handed to an enzyme-selection step, because it is the cheapest filter available and it removes a large fraction of stoichiometrically valid routes.

Several lines address the problem as combinatorial optimization rather than evaluation of given routes: mixed-integer linear programming over hypergraph flows finds thermodynamically favourable pathways in a reaction network directly (arXiv:2411.15900), and the same machinery extended with kinetic annotation finds pathways guided by energy barriers (arXiv:2504.10609). For a specific case, the systematic free-energy mapping of non-oxidative glycolysis variants (arXiv:2506.19841) shows what the output looks like when it is done exhaustively for one design problem. At the whole-cell level, the accessible Gibbs energy at metabolic activation has been shown to bound long-term growth (bioRxiv 10.64898/2026.04.30.722108) — the same constraint operating on the host rather than the pathway.

## Host constraints beyond thermodynamics

A thermodynamically feasible pathway with available enzymes still fails for reasons that belong to the host.

- **Intermediate toxicity.** Aldehydes are the recurring offender — reactive toward amines and thiols, and toxic at low millimolar. Acyl-CoA accumulation sequesters the CoA pool; alcohols and terpenes above a few grams per litre disrupt membranes; many aromatics are membrane-active. A pathway whose flux-control bottleneck is downstream of an aldehyde accumulates it.
- **Cofactor and precursor drain.** Pathways demanding NADPH compete with biosynthesis and the oxidative pentose phosphate pathway's capacity; demanding acetyl-CoA competes with the TCA cycle and lipid synthesis.
- **Redox and energy balance.** A net-reducing pathway in an aerobic host, or an ATP-consuming pathway without a compensating step, is balanced on paper and not in a cell.
- **Enzyme availability and expression burden.** Every heterologous enzyme is a proteome cost, and some do not fold, localize, or acquire their cofactor in the chosen host.
- **Spontaneous side reactions.** Reactive intermediates do chemistry without an enzyme, and the products are often the observed major species.

The honest ranking of candidate pathways therefore combines: number of steps, whether each step has a known enzyme (with homology-aware evidence, Ch. 201), MDF with its uncertainty, net cofactor and ATP balance, maximum predicted intermediate concentration against a toxicity threshold, and whether any intermediate is a known reactive class.

```python
from dataclasses import dataclass, field

REACTIVE_CLASSES = {"aldehyde", "epoxide", "quinone", "acyl-phosphate"}

@dataclass
class Route:
    name: str
    steps: int
    enzyme_evidence: list          # per step: "characterised", "homologous", "rule-only"
    mdf_samples: list              # kJ/mol, one per sampled dG'0 vector (Ch. 249)
    atp_balance: float             # mol ATP per mol product, negative = consumes
    nadph_balance: float
    max_intermediate_mM: dict      # metabolite -> peak predicted concentration
    intermediate_classes: dict = field(default_factory=dict)

def screen(route, toxicity_mM, min_mdf=1.0, mdf_quantile=0.1):
    """Reject-or-rank a candidate pathway. Returns (verdict, reasons, score).

    The MDF enters as a low quantile of its sampled distribution, not as a
    point value, so a route whose feasibility depends on a favourable draw of
    dG'0 is not promoted over one that is feasible across the covariance.
    Toxicity and reactive-class flags do not reject on their own: they are
    design problems with known fixes (compartmentalisation, downstream pull,
    enzyme fusion), whereas a non-positive driving force has none.
    """
    s = sorted(route.mdf_samples)
    q = s[max(0, int(mdf_quantile * len(s)) - 1)] if s else float("-inf")
    reasons = []
    if q < min_mdf:
        reasons.append(f"MDF q{int(mdf_quantile * 100)}={q:.2f} kJ/mol below {min_mdf}")
    for m, c in route.max_intermediate_mM.items():
        if c > toxicity_mM.get(m, float("inf")):
            reasons.append(f"{m} predicted at {c:.1f} mM over threshold "
                           f"{toxicity_mM[m]:.1f} mM")
        if route.intermediate_classes.get(m) in REACTIVE_CLASSES:
            reasons.append(f"{m} is a reactive class: {route.intermediate_classes[m]}")
    rule_only = route.enzyme_evidence.count("rule-only")
    score = (q
             - 0.5 * route.steps
             - 2.0 * rule_only
             - 1.0 * max(0.0, -route.atp_balance)
             - 1.0 * max(0.0, -route.nadph_balance))
    return ("reject" if any(r.startswith("MDF") for r in reasons) else "rank",
            reasons, score)
```

The weights are arbitrary and should be fitted to whatever outcome data a group has; what is not arbitrary is which criteria are hard rejections and which are costs, and the common error is to treat a rule-only step as a cost when no enzyme has ever been shown to perform that chemistry on any substrate. Multistep frameworks that integrate these rather than treating retrobiosynthesis as a graph search (arXiv:2604.13471) are the current direction, and carbon-fixation pathway design (bioRxiv 10.1101/2025.09.13.671265) is the canonical test case because the thermodynamic constraints are tight enough to dominate.

## Non-enzymatic transformation

The same rule machinery predicts what happens to a compound in the environment or in a host it was not designed for. Biodegradation pathway prediction suffers from very sparse observed data, and the response is to generate synthetic reaction data from transformation rules and pretrain on it — enviGraph (arXiv:2610.19640) does exactly this, using rule-generated reactions for graph-to-sequence pretraining before fine-tuning on observed biodegradation. The pattern, using a rule engine as a data generator for a learned model rather than as the predictor, is applicable wherever the observed data is too thin to train on and the rules are trustworthy enough to pretrain on.

## Finding out what the cell actually made

Pathway engineering is checked by metabolomics, and the limiting step there is identification, not detection. An untargeted LC-MS/MS run detects thousands of features; spectral libraries annotate a small minority of them, and the rest are unknowns.

The computational chain (Part IX) is: spectrum to molecular formula, formula to structure. Formula assignment from isotope pattern and accurate mass is largely solved. Structure elucidation is not: fragmentation-tree methods with learned fingerprint prediction (SIRIUS with CSI:FingerID) rank candidates retrieved from a structure database, compound-class prediction (CANOPUS) assigns a class when no structure matches, and *de novo* structure generation from spectra (MSNovelist and successors) attempts the case where the compound is in no database — which is precisely the case for an engineered pathway's novel intermediate.

Two things make this chapter's subject the hard case for metabolite identification. An engineered intermediate may be absent from every structure database, so retrieval-based methods cannot return it. And the pathway prediction *itself* supplies a candidate set — the rule engine's proposed intermediates — which is the most useful piece of prior information available and is usually not exploited. Scoring observed spectra against the predicted intermediates of the designed pathway, rather than against a generic database, closes the loop between this chapter's prediction and Part IX's measurement.

Benchmarking in this area has the same disease as elsewhere: reported performance depends heavily on whether the test compounds, or close analogues, are in the retrieval database. Treat it as the retrieval problem it is, and report performance with the true structure removed from the candidate set (Ch. 14).
