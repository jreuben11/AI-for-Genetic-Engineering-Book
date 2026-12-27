# Chapter 278 - Reconstruction and Parameterization

- [The reconstruction stack](#the-reconstruction-stack)
- [Where parameters come from](#where-parameters-come-from)
- [Parameter balancing](#parameter-balancing)
- [The classes of invention, ranked by consequence](#the-classes-of-invention-ranked-by-consequence)
- [Minimum disclosure](#minimum-disclosure)

A whole-cell model needs a value for every process. The annotated genome supplies the parts list, the omics layers supply abundances, structural and imaging data supply geometry, and the remainder — which is most of the kinetics — is transferred, estimated or invented. Distinguishing those three in the final model is the difference between a reproducible artefact and an unfalsifiable one.

## The reconstruction stack

**Annotated genome.** The parts list. Every gene becomes a transcription unit, an mRNA with a length and a half-life, a protein with a length, a mass, a localization and a function. The failure mode is annotation itself: hypothetical proteins have no function to model, misannotated enzymes contribute reactions that do not exist, and regulatory proteins mistaken for pseudogenes are omitted entirely. The *Prochlorococcus* effort of Ch. 280 began by re-annotating the laboratory strain's genome from public databases specifically to fill functional gaps and to identify regulatory proteins that had been called pseudogenes — a step that is routinely skipped and routinely needed.

**Metabolic reconstruction.** A genome-scale metabolic model supplies stoichiometry, gene–reaction associations and biomass composition (Ch. 445). It arrives with its own gap-filled reactions, which are reactions with no evidence beyond network connectivity and which propagate into everything downstream.

**Transcriptomics and proteomics.** Absolute transcript and protein copy numbers per cell, which initialize the simulation and constrain synthesis and degradation rates. Converting relative abundance to absolute copies requires a spike-in standard or a total-protein anchor, and the conversion factor is a systematic error affecting every species proportionally.

**Cryo-electron tomography.** Subcellular geometry — membrane, cell wall, thylakoid, carboxysome, nucleoid, ribosome positions — segmented into a spatial lattice. This is what makes a spatially resolved model possible at all, and its resolution bounds the model's: the autotroph model of Ch. 280 is built on tomograms reconstructed at 10 nm.

**Chromosome contact maps.** Hi-C or equivalent constrains the genome's spatial configuration, which matters because transcription rates depend on where a gene is relative to the polymerase pool.

**Predicted structural proteomes.** AlphaFold-class structure prediction supplies hydrodynamic radii for diffusion coefficient estimation, oligomeric state hypotheses, and interaction-interface predictions — parameters that are otherwise unavailable at proteome scale.

## Where parameters come from

| Parameter class | Source | Typical quality |
|---|---|---|
| Molecule copy numbers | Quantitative proteomics, single-molecule counting | Measured, with a global scaling uncertainty |
| mRNA half-lives | Transcription-shutoff time courses | Measured for a minority of genes, median-filled for the rest |
| Protein half-lives | Pulse-chase, ribosome profiling | Sparse; dilution by growth often dominates and is known |
| $k_{\mathrm{cat}}$, $K_M$ | BRENDA, SABIO-RK, learned predictors | Worst class in the model (Ch. 247) |
| Diffusion coefficients | Structure-based calculation, rescaled for crowding | Estimated, with a crowding correction |
| Complex stoichiometries | Structural data, proteomics ratios | Mixed |
| Binding rates | Rarely measured; inferred or assumed | Mostly invented |
| Transcription initiation rates | Fitted to match measured mRNA levels | Fitted, not measured |

The pattern: abundances are measured, rates are not. A whole-cell model's kinetic layer is predominantly inferred, and the inference is usually a consistency requirement — the synthesis rate is whatever reproduces the measured abundance given the measured degradation rate. That is a legitimate procedure and it means those rates are not independent evidence; using the reproduced abundance as validation is circular.

**Diffusion coefficients** are worth a note because the estimation chain is explicit and reproducible. Compute the hydrodynamic radius from a predicted structure, obtain the free-solution diffusion coefficient (HYDROPRO or equivalent), then apply a crowding correction that reduces the effective rate in proportion to hydrodynamic radius, since larger molecules are more strongly impeded. The autotroph model follows exactly this chain, and transcript diffusion is scaled by the cube root of transcript length. Every step is an approximation and the whole chain is auditable, which is more than can be said for most of the kinetics.

**Turnover numbers** are increasingly filled by learned predictors — the autotroph model used DLKcat for enzyme parameters alongside literature values. This is the pragmatic choice at proteome scale and it imports the predictor's held-out error, which is not the error on a novel enzyme (Ch. 228).

## Parameter balancing

Independently sourced parameters are mutually inconsistent: equilibrium constants violate Wegscheider cycle conditions, fitted rates contradict measured thermodynamics, abundances contradict synthesis and degradation rates. Parameter balancing resolves this by treating the whole parameter set as a Bayesian estimation problem, with measured values as observations, thermodynamic relations as hard constraints, and priors on unmeasured quantities. The output is a consistent set with posterior uncertainties, which is both more defensible and less precise than the inconsistent set it replaces.

The same logic applies at the whole-cell scale and is applied less often, because the constraint structure is harder to write down. Where it is not applied, the inconsistencies surface as simulation artefacts (Ch. 277).

```python
import numpy as np
import cobra


def audit_parameter_provenance(model_params):
    """Classify every parameter by how it was obtained, and report the fractions.

    model_params: {name: {"value": float, "source": str, "reference": str|None,
                          "conditions": dict|None}}
    'source' is one of: measured, transferred, predicted, fitted, assumed.
    """
    classes = ("measured", "transferred", "predicted", "fitted", "assumed")
    counts = {c: 0 for c in classes}
    unreferenced = []
    unconditioned = []
    for name, p in model_params.items():
        src = p["source"]
        if src not in classes:
            raise ValueError(f"{name}: unknown source {src!r}")
        counts[src] += 1
        if src in ("measured", "transferred") and not p.get("reference"):
            unreferenced.append(name)
        if src == "measured" and not p.get("conditions"):
            unconditioned.append(name)
    total = sum(counts.values())
    fractions = {c: counts[c] / total for c in classes}
    return {"counts": counts, "fractions": fractions,
            "measured_without_reference": unreferenced,
            "measured_without_conditions": unconditioned}


def gapfill_provenance(model, universal):
    """Reactions present only because gap-filling added them carry no evidence.
    Tag them so that downstream analyses can exclude or flag them."""
    added = cobra.flux_analysis.gapfill(model, universal, demand_reactions=False)
    for rxn_set in added:
        for rxn in rxn_set:
            rxn.notes["provenance"] = "gapfilled"
            rxn.notes["evidence"] = "network connectivity only"
    return added


def crowding_corrected_diffusion(radius_nm, d_free_um2_s, phi=0.3, alpha=1.0):
    """Effective diffusion in a crowded cytoplasm: the reduction scales with
    hydrodynamic radius, so large complexes are impeded far more than metabolites.
    phi is the macromolecular volume fraction; alpha is a fitted exponent.

    This is an estimation chain, not a measurement: report it as such.
    """
    r = np.asarray(radius_nm, dtype=float)
    reduction = np.exp(-alpha * phi * (r / 2.0) ** 0.5)
    return np.asarray(d_free_um2_s, dtype=float) * reduction
```

The provenance audit is the artefact a whole-cell model should ship with and usually does not. Reporting that, say, 20% of parameters are measured with conditions, 30% transferred from a related organism, 25% predicted, 20% fitted to reproduce abundances and 5% assumed is a more informative description of the model than any validation plot.

## The classes of invention, ranked by consequence

**Fitted-to-reproduce.** Synthesis rates set to match measured abundances. Defensible, circular as validation, and the most common.

**Transferred across organisms.** A rate measured in *E. coli* used for a cyanobacterium. Sometimes reasonable, sometimes not; the transfer should be flagged with the donor organism.

**Median-filled.** An unmeasured half-life set to the median of the measured distribution. Wrong by the width of that distribution for any individual gene, and the width is typically an order of magnitude. Harmless on aggregate behaviour, consequential for any single-gene conclusion.

**Order-of-magnitude placeholder.** A binding rate set to a diffusion-limited value because nothing is known. The model's behaviour in any process depending on it is a property of the placeholder.

**Tuned to make the model run.** A parameter adjusted until the simulation stops crashing or produces a plausible growth rate. This is the category that must be disclosed and frequently is not, and it converts the model from a prediction into a fit.

## Minimum disclosure

For a whole-cell model to be assessable:

1. A machine-readable parameter table with a source class, a reference and assay conditions per entry.
2. The gap-filled reactions marked, with any analysis depending on them identified.
3. Every parameter that was tuned, with its original and final value and what the tuning targeted.
4. The data that were used for parameterization distinguished from the data used for validation, with no overlap.
5. The annotation version and any manual re-annotation.
6. The resolution and processing of any imaging data constraining geometry.

Items 3 and 4 are where whole-cell models most often fail to be falsifiable. A model whose growth rate was tuned and whose growth rate is then reported as a successful prediction has validated nothing, and the reader cannot detect this without item 3.
