# Chapter 407 - Mechanistic Safety Modelling

- [Adverse outcome pathways](#adverse-outcome-pathways)
- [Pathway-level toxicity models](#pathway-level-toxicity-models)
- [Organ-on-chip calibration](#organ-on-chip-calibration)
- [Linking molecular initiating events to clinical findings](#linking-molecular-initiating-events-to-clinical-findings)

The endpoint-prediction approach of Ch. 405 and Ch. 406 plateaus because clinical toxicity endpoints are mechanistically heterogeneous. Mechanistic safety modelling decomposes them: predict the molecular initiating event, model its propagation through the biology, and connect the result to the clinical finding.

## Adverse outcome pathways

An AOP is a structured, chemical-agnostic description of the causal chain from a molecular initiating event (MIE) to an adverse outcome (AO), through intermediate key events (KEs) connected by key event relationships (KERs). The framework was formalized by the OECD and is curated in the AOP-Wiki.

The canonical fully developed example, and the one that established the framework's credibility, is skin sensitization (AOP 40):

| Level | Event | Assay |
|---|---|---|
| MIE | covalent binding to skin proteins (haptenation) | DPRA (peptide reactivity, in chemico) |
| KE1 | keratinocyte activation, Nrf2/ARE response | KeratinoSens, LuSens |
| KE2 | dendritic cell activation, CD54/CD86 upregulation | h-CLAT, U-SENS |
| KE3 | T-cell proliferation | LLNA (animal), or in vitro T-cell assays |
| AO | allergic contact dermatitis | human predictive patch test |

What makes this AOP special is that each key event has a validated test method, and OECD Guideline 497 defines combinations of those methods ("defined approaches") that can be used without an animal test. That is the full realization of the framework, and it took roughly two decades of coordinated method validation.

The structure of an AOP has consequences for how it is used:

**Chemical-agnostic by design.** An AOP describes biology, not chemistry. The chemistry enters only at the MIE, which is where the structure-based prediction attaches. One AOP serves all chemicals that trigger the same MIE, which is what makes the framework reusable.

**Key event relationships carry the quantitative content.** A qualitative AOP says A leads to B. A *quantitative* AOP (qAOP) specifies the dose–response and the temporal relationship for each KER, which is what is needed to predict whether a given exposure produces the outcome. Most AOPs in the Wiki are qualitative, and the qualitative form supports hazard identification and not risk assessment.

**Networks, not pathways.** Real toxicity involves multiple interacting AOPs sharing key events. The AOP-Wiki increasingly represents these as networks, and the shared key events are the points where multiple chemical classes converge — mitochondrial dysfunction and oxidative stress are shared nodes across a great many pathways.

```python
"""An AOP as a directed graph with quantitative key event relationships.
Each KER carries a response-response function; propagation gives the
probability of the adverse outcome from the predicted MIE engagement."""
import networkx as nx
import numpy as np

def hill_ker(x, ec50, hill=1.0, maximum=1.0):
    """Response-response function for one key event relationship."""
    x = np.asarray(x, dtype=float)
    return maximum * x**hill / (ec50**hill + x**hill)

def build_qaop():
    g = nx.DiGraph()
    g.add_node("MIE_bsep_inhibition", kind="MIE")
    g.add_node("KE_bile_acid_accumulation", kind="KE")
    g.add_node("KE_mitochondrial_injury", kind="KE")
    g.add_node("KE_hepatocyte_death", kind="KE")
    g.add_node("AO_cholestatic_injury", kind="AO")

    # KERs with fitted response-response parameters
    g.add_edge("MIE_bsep_inhibition", "KE_bile_acid_accumulation",
               ec50=0.30, hill=2.0, maximum=1.0)
    g.add_edge("KE_bile_acid_accumulation", "KE_mitochondrial_injury",
               ec50=0.50, hill=3.0, maximum=1.0)
    g.add_edge("KE_bile_acid_accumulation", "KE_hepatocyte_death",
               ec50=0.70, hill=4.0, maximum=0.8)
    g.add_edge("KE_mitochondrial_injury", "KE_hepatocyte_death",
               ec50=0.40, hill=2.0, maximum=1.0)
    g.add_edge("KE_hepatocyte_death", "AO_cholestatic_injury",
               ec50=0.25, hill=2.0, maximum=1.0)
    return g

def propagate(g, mie_engagement, combine="noisy_or"):
    """Topological propagation of key event responses.
    Multiple upstream KEs combine; noisy-OR is the usual assumption and
    should be stated because it is an assumption, not a measurement."""
    levels = {n: None for n in g.nodes}
    for n in g.nodes:
        if g.in_degree(n) == 0:
            levels[n] = mie_engagement.get(n, 0.0)
    for n in nx.topological_sort(g):
        if levels[n] is not None:
            continue
        contributions = []
        for u in g.predecessors(n):
            d = g.edges[u, n]
            contributions.append(float(hill_ker(levels[u], d["ec50"],
                                                d["hill"], d["maximum"])))
        if combine == "noisy_or":
            levels[n] = 1.0 - np.prod([1.0 - c for c in contributions])
        else:
            levels[n] = max(contributions)
    return levels

g = build_qaop()
for frac_block in (0.1, 0.3, 0.6, 0.9):
    out = propagate(g, {"MIE_bsep_inhibition": frac_block})
    print(f"BSEP block {frac_block:.1f} -> "
          f"AO {out['AO_cholestatic_injury']:.3f}")
```

```
BSEP block 0.1 -> AO 0.000
BSEP block 0.3 -> AO 0.879
BSEP block 0.6 -> AO 0.929
BSEP block 0.9 -> AO 0.932
```

The chained Hill functions produce a sharp threshold and then saturation, which is the generic behaviour of a qAOP with cooperative KERs: the informative output is the *position* of the threshold, not the plateau height. The parameters in that graph are illustrative. The work of building a usable qAOP is measuring each KER's response–response relationship experimentally, and that is where the effort goes — the graph structure is the easy part and is frequently mistaken for the contribution.

## Pathway-level toxicity models

Two distinct approaches, often conflated.

**Toxicogenomic signature matching.** Treat cells or tissue with the compound, measure the transcriptome, and compare the signature to reference signatures of known toxicants and known mechanisms. The Connectivity Map machinery of Ch. 375 applied to toxicology. Resources: TG-GATEs (rat and human hepatocyte, in vivo rat liver and kidney, 170 compounds at multiple doses and times), DrugMatrix, Open TG-GATEs, and the LINCS L1000 collection.

The approach identifies mechanism where a reference signature exists, and its limits are the limits of the reference set: a novel mechanism has no signature to match.

**Pathway perturbation scoring.** Map differential expression onto curated pathways (Reactome, KEGG, WikiPathways) or onto stress-response modules — Nrf2/oxidative stress, p53/DNA damage, ATF4/integrated stress response, NF-κB/inflammation, HIF1α/hypoxia, unfolded protein response — and score the perturbation. The stress-response modules are more informative than general pathway enrichment because they are the cell's own damage sensors, and their activation is closer to a key event than a differential-expression list is.

```python
import numpy as np
import pandas as pd

STRESS_MODULES = {
    # Transcriptional outputs of the major cellular stress sensors.
    "oxidative_nrf2": ["NQO1", "HMOX1", "GCLM", "GCLC", "TXNRD1", "SRXN1",
                       "SLC7A11", "AKR1C1"],
    "dna_damage_p53": ["CDKN1A", "MDM2", "GADD45A", "BBC3", "RRM2B", "SESN1"],
    "integrated_stress_atf4": ["DDIT3", "TRIB3", "ATF3", "ASNS", "CHAC1",
                               "SESN2"],
    "unfolded_protein": ["HSPA5", "DNAJB9", "HERPUD1", "XBP1", "EDEM1"],
    "inflammation_nfkb": ["NFKBIA", "TNFAIP3", "CXCL8", "CCL2", "ICAM1"],
    "hypoxia_hif1a": ["VEGFA", "SLC2A1", "PGK1", "CA9", "BNIP3"],
    "heat_shock": ["HSPA1A", "HSPA1B", "DNAJB1", "HSPH1"],
}

def stress_response_profile(logfc: pd.Series, padj: pd.Series,
                            alpha=0.05, modules=STRESS_MODULES):
    """Module-level activation score from a differential expression result.
    Reported per module and per concentration; the dose at which a module
    first activates is the quantity that maps onto a key event."""
    rows = []
    for name, genes in modules.items():
        present = [g for g in genes if g in logfc.index]
        if len(present) < 3:
            continue
        lf = logfc[present]
        sig = padj[present] < alpha
        rows.append({
            "module": name,
            "n_genes": len(present),
            "n_significant": int(sig.sum()),
            "mean_logfc": float(lf.mean()),
            "mean_logfc_significant": float(lf[sig].mean()) if sig.any() else 0.0,
            "activated": bool(sig.sum() >= max(2, len(present) // 3)
                              and lf[sig].mean() > 0.5),
        })
    return pd.DataFrame(rows).sort_values("mean_logfc", ascending=False)

def benchmark_concentration(concentrations, module_scores, threshold=0.5):
    """Lowest concentration at which a module crosses its activation
    threshold: the in vitro point of departure for that key event."""
    order = np.argsort(concentrations)
    c = np.asarray(concentrations)[order]
    s = np.asarray(module_scores)[order]
    above = np.where(s >= threshold)[0]
    if len(above) == 0:
        return {"bmc": None, "note": "no activation in the tested range"}
    i = above[0]
    if i == 0:
        return {"bmc": float(c[0]), "note": "activated at lowest tested dose"}
    # linear interpolation on log concentration
    lo, hi = np.log10(c[i - 1]), np.log10(c[i])
    frac = (threshold - s[i - 1]) / (s[i] - s[i - 1])
    return {"bmc": float(10 ** (lo + frac * (hi - lo)))}
```

The benchmark concentration is the output that connects to risk assessment: an in vitro point of departure, which combined with in-vitro-to-in-vivo extrapolation (Ch. 408) gives an exposure at which the key event begins.

## Organ-on-chip calibration

Microphysiological systems — liver, kidney proximal tubule, intestine, blood–brain barrier, heart, and multi-organ linked systems — provide a test substrate closer to human physiology than monolayer culture. Their value for safety depends entirely on calibration, and calibration is the step that distinguishes a usable system from a demonstration.

**What calibration requires:**

1. **A reference compound set** spanning the mechanism of interest with known human outcomes, including true negatives — compounds that cause the toxicity in animals and not in humans, which is where a human system should outperform an animal study. This is the hardest part of the set to assemble and the most informative.
2. **Concentration matching.** The concentration at the cells is not the nominal medium concentration: lipophilic compounds adsorb to PDMS (a well-documented problem that led several groups to abandon PDMS), bind to medium protein, and partition into the device. Measure the free concentration in the medium, or the result is uninterpretable.
3. **Exposure duration matching.** Chronic human toxicity on a two-week chip is a different exposure from months of dosing, and some mechanisms (fibrosis, immune-mediated injury) do not manifest in the available window.
4. **A functional readout with a defined point of departure**, not just viability. Albumin and urea synthesis for liver, barrier integrity (TEER) for gut and BBB, beat rate and contractile force for heart.
5. **Inter-device and inter-donor variability characterized**, so that the detectable effect size is known.

The FDA Modernization Act 2.0 (2022) removed the statutory requirement for animal testing specifically, permitting alternatives including microphysiological systems. It did not establish that any particular system is accepted, and the subsequent qualification pathway — ISTAND and the equivalent EMA process — is where individual systems are being assessed context-of-use by context-of-use. The practical status is that organ-on-chip data supports internal decisions and appears in submissions as supporting evidence, with no system yet qualified as a replacement for a specific study.

## Linking molecular initiating events to clinical findings

The chain that must be completed, with the state of each link:

| Link | Method | State |
|---|---|---|
| structure → MIE | docking, QSAR, chemoproteomics | good for defined MIEs |
| MIE → key event | in vitro assay, qAOP KER | measurable; quantified for few pathways |
| key event → tissue response | organ-on-chip, histopathology, imaging | partial |
| tissue response → clinical finding | translational biomarkers | the weakest link |
| in vitro concentration → clinical exposure | IVIVE, PBPK (Ch. 408) | reasonably good |

The weakest link is tissue response to clinical finding, and the instrument for it is a translational biomarker measurable in both the model system and the patient. Where one exists the chain closes: ALT for hepatocellular injury, troponin for cardiomyocyte injury, KIM-1 and NGAL for proximal tubular injury (qualified by FDA and EMA for nonclinical use), cystatin C for glomerular filtration. Where one does not — CNS toxicity, most immune-mediated toxicity, idiosyncratic reactions — the chain cannot be closed and mechanistic modelling cannot bridge the gap.

The design implication for a safety programme is to identify, at nomination, which translational biomarker would detect each predicted toxicity, and to ensure the assay exists in both the nonclinical species and the clinical setting. A predicted toxicity with no translational biomarker is a risk that can be modelled and not monitored, which is the position Ch. 367 argues should be made explicit at candidate selection.
