# Chapter 403 - Immunogenicity of Therapeutics

- [What ADAs do](#what-adas-do)
- [The determinants](#the-determinants)
- [T-cell epitope prediction for deimmunization](#t-cell-epitope-prediction-for-deimmunization)
- [Experimental immunogenicity risk assessment](#experimental-immunogenicity-risk-assessment)
- [Engineered proteins and capsids](#engineered-proteins-and-capsids)
- [What the prediction is worth](#what-the-prediction-is-worth)

Anti-drug antibodies (ADAs) are an adaptive immune response against a therapeutic protein. They reduce exposure, neutralize activity, cause infusion reactions, and in the worst case cross-react with an endogenous counterpart. The prediction problem is the inverse of vaccine design: the same tools, used to minimize rather than maximize immunogenicity.

## What ADAs do

| Consequence | Mechanism | Detection |
|---|---|---|
| Accelerated clearance | immune-complex formation, Fc-receptor-mediated uptake | PK deviating from the population model |
| Loss of efficacy | neutralization of the active site or receptor-binding surface | neutralizing-antibody (NAb) assay, trough concentration |
| Hypersensitivity | IgE-mediated or complement activation by immune complexes | clinical infusion reactions |
| Cross-reaction with endogenous protein | the therapeutic shares epitopes with a self-protein | the catastrophic case; erythropoietin-associated pure red cell aplasia is the precedent |

The pure red cell aplasia cases following a formulation change in one epoetin alfa product are the clearest illustration that immunogenicity is not a property of the amino-acid sequence alone: the sequence was unchanged, and a change in formulation and container closure was associated with a breaking of tolerance to endogenous erythropoietin.

## The determinants

**Sequence-intrinsic.**

- *T-cell epitope content.* The central determinant for a T-cell-dependent response. Peptides from the therapeutic, presented on MHC class II by antigen-presenting cells, provide help to B cells. Class II rather than class I, because it is the CD4⁺ help that drives class switching and affinity maturation.
- *Non-human sequence.* Murine and chimeric antibodies elicit ADAs at high rates; humanization reduces it substantially. The residual murine content in a humanized antibody is the CDRs, which are therefore the dominant remaining T-cell epitope source.
- *Novel junctions.* Fusion proteins, bispecific linkers and engineered disulfides create sequences absent from any natural protein. The same junctional-epitope problem as in Ch. 400, in a context where it is a liability rather than a diversion.

**Product-related.**

- *Aggregates.* The strongest single non-sequence determinant. Aggregates present repetitive arrays that crosslink B-cell receptors and can elicit T-cell-independent responses, bypassing tolerance. Sub-visible particles in the 0.1–10 μm range are the relevant population, and they are poorly characterized by the standard SEC release assay.
- *Impurities.* Host-cell proteins, residual DNA, and leachables act as adjuvants.
- *Glycosylation.* Non-human glycans — α-1,3-galactose (the cetuximab anaphylaxis cases traced to pre-existing anti-Gal IgE) and N-glycolylneuraminic acid — are immunogenic epitopes. Aglycosylation also raises aggregation propensity.
- *Formulation and container.* Polysorbate degradation products, silicone oil from prefilled syringes, and tungsten residues from needle manufacture all promote aggregation.

**Patient- and regimen-related**, which are outside the molecule's control and frequently dominate the observed rate:

- *HLA genotype.* A patient presenting a given therapeutic peptide is at risk; one who does not is not. ADA risk is therefore allele-dependent, and HLA-DRB1 associations with ADA formation have been identified for several biologics.
- *Immune status.* Immunosuppressed patients mount fewer ADAs; methotrexate co-administration measurably reduces ADA incidence against adalimumab and infliximab, which is why it is co-prescribed.
- *Route, dose and frequency.* Subcutaneous is more immunogenic than intravenous; low doses and intermittent dosing are more immunogenic than high continuous doses, because high sustained antigen induces tolerance.
- *Indication.* Patients with autoimmune disease mount ADAs more readily than oncology patients on cytotoxic therapy.

The HLA dependence and the regimen dependence together explain why reported ADA incidences for the same molecule vary by an order of magnitude between trials, and why cross-product comparisons of ADA rates from different trials are uninterpretable.

## T-cell epitope prediction for deimmunization

The workflow: scan the therapeutic's sequence for predicted MHC class II binders across a panel of alleles covering the target population, weight by allele frequency, and localize the risk.

```python
import numpy as np
from collections import defaultdict

DRB1_PANEL = {   # frequency-weighted panel; extend with DRB3/4/5, DQ, DP
    "DRB1_0101": 0.085, "DRB1_0301": 0.095, "DRB1_0401": 0.065,
    "DRB1_0405": 0.030, "DRB1_0701": 0.115, "DRB1_0801": 0.035,
    "DRB1_1101": 0.080, "DRB1_1301": 0.055, "DRB1_1501": 0.090,
}

def epitope_risk_profile(sequence, netmhciipan, alleles=DRB1_PANEL,
                         core_len=9, peptide_len=15, rank_cut=10.0):
    """Per-residue, frequency-weighted class II epitope density.

    netmhciipan(peptide, allele) -> percentile rank.
    rank_cut 10% is the conventional class II weak-binder threshold; class II
    prediction is weaker than class I, so a narrower cut discards real risk.
    """
    per_residue = np.zeros(len(sequence))
    hits = []
    for start in range(len(sequence) - peptide_len + 1):
        pep = sequence[start:start + peptide_len]
        for allele, freq in alleles.items():
            rank = netmhciipan(pep, allele)
            if rank <= rank_cut:
                # weight by allele frequency and by how strong the binder is
                w = freq * (1.0 - rank / rank_cut)
                per_residue[start:start + peptide_len] += w
                hits.append({"peptide": pep, "start": start, "allele": allele,
                             "rank": rank, "weight": w})
    return {"per_residue_risk": per_residue,
            "hotspots": _hotspots(per_residue, sequence),
            "hits": sorted(hits, key=lambda h: h["rank"])}

def _hotspots(risk, sequence, z=1.5, min_len=9):
    """Contiguous regions above z standard deviations of the mean risk."""
    thr = risk.mean() + z * risk.std()
    regions, start = [], None
    for i, v in enumerate(risk):
        if v > thr and start is None:
            start = i
        elif v <= thr and start is not None:
            if i - start >= min_len:
                regions.append({"start": start, "end": i,
                                "sequence": sequence[start:i],
                                "mean_risk": float(risk[start:i].mean())})
            start = None
    if start is not None and len(risk) - start >= min_len:
        regions.append({"start": start, "end": len(risk),
                        "sequence": sequence[start:],
                        "mean_risk": float(risk[start:].mean())})
    return sorted(regions, key=lambda r: -r["mean_risk"])
```

**Deimmunization** then substitutes residues within hotspots to abolish binding while preserving function. The design problem is a constrained optimization: minimize predicted epitope content subject to maintaining binding affinity, stability and expression. The constraint usually binds — hotspots in an antibody are frequently in the CDRs, where substitution costs affinity, and hotspots in an enzyme are frequently near the active site.

The practical procedure: identify substitutions that remove the anchor residue at P1, P4, P6 or P9 of the predicted binding core (the positions whose side chains occupy the class II pockets), rank them by predicted effect on binding and on stability, make a panel, and measure both ADA risk (by assay, Section 4) and function.

**Tolerogenic design** is the alternative to epitope removal: co-opt regulatory mechanisms rather than hide from recognition. Routes include engineered regulatory T-cell epitopes ("Tregitopes", sequences from IgG Fc that expand Tregs), fusion to tolerizing moieties, nanoparticle co-delivery with rapamycin, and antigen-specific tolerance induction protocols. These have the advantage of addressing patient-specific HLA variation, which epitope removal cannot.

## Experimental immunogenicity risk assessment

Prediction is weak enough that experimental assessment is required, and a tiered cascade exists:

1. **In silico epitope scan** (Section 3). Cheap; moderate predictive value; best used to localize risk rather than to score molecules.
2. **MHC-associated peptide proteomics (MAPPs).** Pulse monocyte-derived dendritic cells from HLA-typed donors with the therapeutic, immunoprecipitate MHC class II, and identify the eluted peptides by LC-MS/MS. **This measures presentation directly** rather than predicting it, and it is the single most informative assay in the cascade. It identifies which peptides from the therapeutic are actually presented, by which donors' alleles.
3. **In vitro T-cell proliferation / DC:T-cell assay.** PBMCs or purified CD4⁺ T cells from 50+ HLA-diverse donors, stimulated with the therapeutic or with overlapping peptides, read out by CFSE dilution, thymidine incorporation or cytokine ELISPOT. Reported as the fraction of donors responding, which correlates with clinical ADA incidence across molecules well enough to rank candidates.
4. **HLA-binding assays.** Direct measurement of peptide binding to recombinant MHC class II, confirming the predictions for specific peptides.
5. **Transgenic mouse models.** HLA-DR or DQ transgenic mice with the mouse class II knocked out. Partial relevance; the murine T-cell repertoire and APC biology differ.

The assay format for clinical ADA measurement is itself a source of between-study variability: bridging ELISA and electrochemiluminescence assays differ in drug tolerance (the ability to detect ADA in the presence of circulating drug), and a molecule with a long half-life measured by a drug-intolerant assay will show an artificially low ADA rate. Reported ADA incidences must be read with the assay's drug tolerance and sensitivity stated.

## Engineered proteins and capsids

Two cases where immunogenicity assessment is both harder and more consequential.

**De novo designed proteins.** A designed binder (Ch. 386, Ch. 390) has no natural homologue, so no part of its sequence has been subject to central tolerance. Every segment is potentially a T-cell epitope. The practical consequence is that designed proteins should be scanned and assayed as a matter of course, and the scanning should treat the whole sequence as candidate rather than focusing on CDR-analogous regions. Designed miniproteins have the compounding property of small size with high stability, which favours intact uptake and presentation.

**AAV capsids.** Pre-existing immunity is the limiting factor for gene therapy (Ch. 396): neutralizing anti-capsid antibodies from prior natural infection exclude a substantial fraction of patients, varying by serotype and geography, and capsid-specific CD8⁺ T cells cause the transaminase elevations that limit liver-directed dosing. The computational contributions:

- **Epitope mapping** on the capsid surface, for both antibody and T-cell epitopes, from structures and from characterized neutralizing antibodies.
- **Capsid engineering** to escape pre-existing neutralization while preserving assembly and tropism — the ancestral-reconstruction approach (Anc80), directed evolution with machine-learning-guided library design, and variable-region swapping. The constraint is severe: capsid fitness is a sharply peaked function of sequence, and most substitutions abolish assembly or packaging.
- **Serotype selection by population seroprevalence**, which is a measurable epidemiological quantity and an under-used input to programme design.

Capsid immunogenicity feeds directly into the delivery problem of Part LIV: the capsid is both the delivery vehicle and the immunogen, and the two cannot be optimized independently.

## What the prediction is worth

Summarizing the predictive value of each input, because immunogenicity is an area where the gap between what is computed and what is known is unusually wide:

| Input | Predictive value for clinical ADA |
|---|---|
| Humanness score (Ch. 384) | weak; screens out the worst, does not rank the rest |
| Class II epitope prediction | moderate for localizing risk; weak for ranking molecules |
| MAPPs presentation | good; measures the step being predicted |
| DC:T-cell assay donor response rate | good; the best available pre-clinical predictor |
| Aggregate content | strong, and under-measured in the relevant size range |
| Non-human glycans | strong, and determined by the production system |
| HLA genotype of the patient | strong, and not a property of the molecule |
| Route, dose, frequency, co-medication | strong, and not a property of the molecule |

The last two rows contain much of the variance, which is why immunogenicity cannot be designed out and can only be reduced. The design objective is to remove the molecule's contribution — epitopes, aggregates, glycans, junctions — and then to manage the rest through regimen and monitoring.
