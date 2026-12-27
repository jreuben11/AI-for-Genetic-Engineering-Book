# Chapter 205 - Chemical Probes and Screening Biology

- [What makes a probe](#what-makes-a-probe)
- [Target deconvolution](#target-deconvolution)
- [Chemical genetics](#chemical-genetics)
- [AI-driven antimicrobial discovery](#ai-driven-antimicrobial-discovery)
- [What to require](#what-to-require)

A chemical probe is a small molecule used to test what a protein does. Its output is a biological conclusion, which makes a bad probe worse than no probe: a promiscuous compound used as a selective inhibitor produces a phenotype attributed to the wrong target, and that conclusion propagates into the literature and into target selection for everything downstream. The standards in this chapter exist because that has happened repeatedly and at scale.

## What makes a probe

The community criteria (Frye 2010, *Nat. Chem. Biol.*; maintained in practice by the Chemical Probes Portal and the Structural Genomics Consortium) are a conjunction, not a menu:

| Criterion | Typical bar |
|---|---|
| Biochemical potency | $\mathrm{IC_{50}}$ or $K_d$ below 100 nM |
| Selectivity | > 30-fold over related family members, with the panel stated |
| Cellular activity | effect at ≤ 1 µM |
| Target engagement in cells | demonstrated directly (NanoBRET, CETSA), not inferred from phenotype |
| Negative control | a structurally close, inactive analogue, used in every experiment |
| Off-target profile | characterized, published, and available |
| Chemical integrity | identity, purity, and stability in assay medium confirmed |

The **negative control** is the criterion most often skipped and the one that does the most work: a structurally matched inactive analogue separates the target-dependent phenotype from everything else the chemotype does. A probe without one supports a correlation.

```python
PROBE_CRITERIA = {
    "potency_nM": 100.0,          # biochemical IC50/Kd
    "selectivity_fold": 30.0,     # over the nearest family members tested
    "cell_activity_uM": 1.0,
}

def probe_scorecard(p):
    """Evaluate a candidate chemical probe against the community criteria.
    p: dict with measured values and evidence flags. Returns per-criterion
    verdicts; a probe is fit for use only if every criterion passes."""
    checks = {
        "potency": (p.get("ic50_nM") is not None
                    and p["ic50_nM"] <= PROBE_CRITERIA["potency_nM"]),
        "selectivity": (p.get("selectivity_fold") is not None
                        and p["selectivity_fold"] >= PROBE_CRITERIA["selectivity_fold"]
                        and bool(p.get("selectivity_panel"))),
        "cell_activity": (p.get("cell_ec50_uM") is not None
                          and p["cell_ec50_uM"] <= PROBE_CRITERIA["cell_activity_uM"]),
        "target_engagement": p.get("engagement_assay") in
                             {"NanoBRET", "CETSA", "chemoproteomic_competition"},
        "negative_control": bool(p.get("negative_control_id")),
        "off_target_profile": bool(p.get("off_target_panel")),
        "chemical_integrity": bool(p.get("purity_pct", 0) >= 95
                                   and p.get("stability_checked")),
        "not_assay_interferer": not (p.get("pains_alert")
                                     or p.get("aggregator")
                                     or p.get("redox_cycler")),
    }
    failing = [k for k, v in checks.items() if not v]
    return {"checks": checks, "failing": failing,
            "fit_for_use": not failing,
            "note": ("usable as a probe" if not failing else
                     "a tool compound, not a probe; state the limitation wherever used")}
```

A compound that fails any criterion is a tool compound. The distinction is not pedantic — it determines whether a phenotype can be attributed to a target.

Two recurring classes of false probe. **Assay interferers** — aggregators, redox cyclers, covalent promiscuous electrophiles, PAINS substructures (Ch. 378) — produce activity in many assays through mechanisms unrelated to any target. And **promiscuous kinase or bromodomain inhibitors** repurposed as selective probes on the strength of one panel: selectivity measured against 50 kinases says nothing about the other 450, and a probe's selectivity claim is only as broad as its panel.

The downstream value of good probes is measurable: a systematic analysis of chemical probes in the literature quantified their contribution to target–disease evidence in early drug discovery (bioRxiv 10.64898/2026.02.19.706919), which is the argument for the investment the quality bar requires.

## Target deconvolution

A phenotypic screen gives a compound and a phenotype. Finding the target is the hard part, and no single method settles it.

**Chemoproteomic methods** identify binding directly:

- **Affinity pull-down** with an immobilized analogue. Requires a structure–activity relationship identifying a tolerant position for the linker, and recovers abundant proteins preferentially.
- **Photoaffinity labelling** installs a diazirine or benzophenone plus a click handle, so the probe crosslinks its binding partners in live cells on irradiation. Carbene reactivity and labelling efficiency are the limits, and new photoaffinity chemistries continue to appear — second-generation acyl silane probes for cellular chemoproteomic profiling (bioRxiv 10.1101/2025.05.24.655972) are a current example.
- **Activity-based protein profiling** uses a reactive group that labels a catalytic residue across an enzyme family — fluorophosphonates for serine hydrolases, iodoacetamide for cysteines — and competitive ABPP ranks a compound's engagement across the family in one experiment. This is the method of choice for enzyme families with a conserved nucleophile, and it maps a family's functional members in an organism as well as a compound's targets (bioRxiv 10.64898/2026.07.18.739127).

**Stability-based methods** need no probe modification, which is their decisive advantage:

- **CETSA and thermal proteome profiling** detect ligand-induced thermal stabilization proteome-wide.
- **LiP-MS**, **DARTS**, and **SPROX** read out protease susceptibility or oxidation rates as proxies for conformational change.

The weakness is uniform: stabilization identifies binders, but also downstream proteins whose stability changes because the pathway changed, and weak or non-stabilizing binders are missed.

**Genetic methods** identify the *functional* target rather than a binder:

- **Resistance mutation selection** — grow under compound pressure and sequence the survivors. The strongest evidence available when it works, and it only works for organisms that can be selected.
- **CRISPR resistance and sensitization screens**, and haploinsufficiency profiling in yeast, rank genes whose loss changes sensitivity.

**Signature matching** compares the compound's transcriptional (L1000/Connectivity Map) or morphological (Cell Painting) signature to reference perturbations. It proposes a mechanism rather than a target and is best used to generate the hypothesis the methods above test. Combining morphology with thermal proteome profiling gets closer, since one supplies the phenotype and the other the binding (bioRxiv 10.1101/2025.05.30.657006). Automation is changing the scale: robotic perturbation proteomics with agentic analysis has been used for drug-mechanism discovery at screening throughput (bioRxiv 10.64898/2026.05.04.722718), and extracellular proteome profiling adds a readout that does not require lysis (bioRxiv 10.64898/2026.12.07.771928).

Learned approaches to the interactome are arriving, and the useful ones are explicit that *in vitro* affinity data is the wrong training distribution for a cellular question — chemi-proteomic attention models trained toward fragment-based ligand interactomes with binding-site evidence (bioRxiv 10.64898/2026.08.26.747036) are an attempt to close that gap.

Converging evidence is the standard: a target identified by one method and confirmed by a second of a different kind — ideally one chemoproteomic and one genetic — plus a negative control compound showing no phenotype, plus rescue by a resistant allele. Anything less is a candidate.

## Chemical genetics

Forward chemical genetics goes phenotype to target, as above. Reverse chemical genetics goes target to phenotype, which is what a validated probe enables, and where the bump-and-hole and degron systems of Ch. 198 and Ch. 199 are superior to any inhibitor: they give acute, selective, reversible loss of function with a built-in control.

Chemical-genetic interaction maps — profiling a compound library against a genome-wide deletion or knockdown collection — place compounds into mechanism classes by the genetic dependencies that modulate them, and identify pathway rather than protein. The yeast chemogenomic collections remain the most complete, and the approach is the chemical analogue of a genetic interaction map.

## AI-driven antimicrobial discovery

Antibacterials are the clearest case where machine learning has produced novel chemical matter, and also the clearest case for careful reading of what was shown.

Stokes et al. (2020, *Cell*) trained a directed message-passing neural network (Ch. 158) on **2,335 unique molecules** screened for *E. coli* growth inhibition, then applied it as a filter. Over the Drug Repurposing Hub, **6,111 molecules** were scored, the **top 99** tested, and **51** showed growth inhibition. Over **107,349,233 molecules** from selected ZINC15 tranches, **23 were tested** and **8 were active** against at least one pathogen. The headline hit, **halicin**, was a preclinical nitrothiazole (SU3327) previously developed as a c-Jun N-terminal kinase inhibitor and investigated for diabetes; it cleared pan-resistant *Acinetobacter baumannii* in a murine wound model and was effective in a murine *Clostridioides difficile* model.

Three things are worth taking from those numbers. The model's value was as a *prioritizer* over a library that already existed — the chemistry was not generated. Of 107 million molecules scored, 23 were tested, so the hit rate quoted for the virtual screen is a statement about 23 compounds. And halicin's proposed mechanism — selective dissipation of the ΔpH component of the proton motive force, possibly with iron binding and ionophore-like behaviour — is exactly the mechanism class that whole-cell antibacterial screens enrich for and that usually fails on selectivity, since a molecule that collapses a bacterial membrane potential tends to do the same to mitochondria. That halicin was nonetheless tolerated in mice is a result; it is not a reason to skip the question for the next hit.

Later work extended the pattern: narrow-spectrum hits against single pathogens, and explainable models in which substructure rationales identify a *structural class* rather than individual molecules (Wong et al. 2024, *Nature*), with representative compounds validated in mouse MRSA models. The explainability here does real work — a rationale that generalizes to a class is a medicinal-chemistry starting point, which a ranked list is not.

Current directions: pipelines that begin from target selection using structure prediction rather than from a phenotypic library (arXiv:2504.11091); active learning to push whole-cell models out of their training distribution, which is the binding constraint when the chemistry of interest is novel (bioRxiv 10.64898/2026.07.04.736489); targeted degradation applied to bacteria, where BacPROTACs have been reported to outperform inhibitors in *Mycobacterium tuberculosis* (bioRxiv 10.64898/2026.06.12.731830), extending Ch. 200's logic to targets that occupancy cannot drug; adjuvants that restore existing antibiotics rather than replacing them (bioRxiv 10.64898/2026.07.20.739709); and multimodal cellular-response readouts for rapid mode-of-action assignment (bioRxiv 10.64898/2026.03.31.715570), which addresses the fact that most new candidates still act on long-established targets.

**Validation requirements for an antibacterial hit**, in order, because each can kill the series:

1. **MIC by a standard method** (CLSI or EUCAST broth microdilution) against a defined panel, with quality-control strains. A zone of inhibition is not an MIC.
2. **Mechanism class.** Is it a membrane disruptor, a protonophore, or an aggregator? Test at sub-MIC against mammalian mitochondria, measure haemolysis, and check for detergent-like behaviour. This should come early, because it ends most series.
3. **Selectivity index**: mammalian cytotoxicity divided by MIC. A single-digit index is not a drug.
4. **Resistance frequency** by single-step selection, and the resistant mutants sequenced — which also gives the target.
5. **Accumulation.** For Gram-negatives, the permeability barrier and efflux determine whether a potent enzyme inhibitor is active at all, and intrabacterial accumulation is measurable (bioRxiv 10.1101/2025.05.28.656715) rather than something to assume.
6. **Activity in physiological media** — serum protein binding and cation content change MICs by orders of magnitude for some classes.
7. **Pharmacokinetics, then efficacy in an animal infection model**, in that order.

The same discipline applies to the screening design itself: pooling strategies for high-throughput antimicrobial screens have their own statistical design questions (arXiv:2602.16616), and a screen whose pooling confounds actives with interferers delivers a hit list that step 2 will demolish.

## What to require

- For a probe: every criterion for a probe above met, the selectivity panel stated, and the negative control used in the same experiments — not merely available.
- For a target claim from a phenotypic screen: two methods of different kinds, a negative control compound, and ideally a resistant allele that rescues.
- For an AI-derived hit: how many molecules were **tested**, not how many were scored; and the mechanism class established before potency is optimized.
- For an antibacterial: MIC by a standard method, selectivity index, resistance frequency, and accumulation data for Gram-negatives.
- Wherever a conclusion rests on a compound: name it, give its purity, and say whether it meets the probe criteria. Most published compounds do not, and saying so is more useful than implying otherwise.
