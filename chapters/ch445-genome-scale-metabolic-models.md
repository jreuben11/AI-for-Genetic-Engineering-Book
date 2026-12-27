# Chapter 445 - Genome-Scale Metabolic Models

- [The model object](#the-model-object)
- [FBA and its variants](#fba-and-its-variants)
- [Automated reconstruction](#automated-reconstruction)
- [Quality control](#quality-control)
- [What a GEM can and cannot predict](#what-a-gem-can-and-cannot-predict)
- [Where to get models](#where-to-get-models)

A genome-scale metabolic model (GEM) is a stoichiometric accounting of every metabolic reaction an organism's annotated genome can catalyse. It predicts flux distributions — not concentrations, not dynamics — from mass balance and a small number of measured bounds, and it does so for organisms with no kinetic parameters whatsoever. That combination of broad applicability and weak data requirement is why GEMs are the substrate for most computational strain design.

Track E covers constraint-based modelling as a modelling discipline; this chapter covers GEMs as the engineering artefact that Part LVI's design algorithms operate on.

## The model object

A GEM is, computationally, four things: a stoichiometric matrix **S** of dimension (metabolites × reactions), flux bounds (lower, upper) per reaction, gene-protein-reaction (GPR) rules mapping genes to reactions as Boolean expressions, and a biomass reaction encoding the drain of precursors required for growth.

The GPR rule is the component that makes a GEM a *genetic* engineering tool rather than a biochemical one. `(gene1 and gene2) or gene3` states that a reaction is catalysed by a heterodimer or, alternatively, by a single-subunit isozyme; deleting gene3 alone does not remove the reaction, deleting gene1 does. Every gene-deletion design algorithm in Ch. 446 operates through GPR rules, and GPR quality is the main determinant of whether a predicted deletion strategy is realizable.

```python
import cobra
from cobra.flux_analysis import single_gene_deletion, flux_variability_analysis

model = cobra.io.read_sbml_model("iML1515.xml")      # E. coli K-12 MG1655

# Flux balance analysis: maximise biomass subject to S.v = 0 and bounds.
sol = model.optimize()
print(sol.objective_value)                            # growth rate, 1/h

# What a GPR rule means for a deletion.
rxn = model.reactions.get_by_id("SUCDi")
print(rxn.gene_reaction_rule)                         # e.g. 'b0721 and b0722 and b0723 and b0724'
print(rxn.functional)                                 # False once any required gene is knocked out

# Deleting one gene of an 'and' complex removes the reaction; one of an 'or'
# isozyme pair does not. This asymmetry is what design algorithms search over.
with model:
    model.genes.get_by_id("b0721").knock_out()
    print(model.slim_optimize())
```

## FBA and its variants

**Flux balance analysis** solves max cᵀv subject to **S**v = 0, lb ≤ v ≤ ub. The steady-state assumption **S**v = 0 is the whole content; the objective c is an assumption about what the cell does, conventionally biomass maximization, which is well supported for laboratory-evolved microbes under nutrient limitation and poorly supported for engineered strains, stressed cells and most eukaryotes.

The solution is a vertex of a polytope and is generally non-unique: many flux distributions achieve the same objective value. Every practically important variant addresses some consequence of that.

**Flux variability analysis (FVA)** computes, for each reaction, the minimum and maximum flux consistent with achieving a specified fraction of the optimum. This is the right way to report an FBA result, because a reaction whose flux can be anything from 0 to 20 while the objective is unchanged has not been predicted.

**Parsimonious FBA (pFBA)** adds a secondary minimization of total flux, selecting the solution that achieves the objective with the least enzyme investment. It is a strong heuristic and substantially improves agreement with measured fluxes.

**Flux sampling** draws uniformly from the solution polytope (artificial centering hit-and-run, or OptGP), giving a distribution over fluxes per reaction rather than a point. This is the honest output when the objective is uncertain, and it is the form a downstream machine-learning model should consume.

**MOMA and ROOM** predict the flux state of a *mutant* by minimizing deviation from the wild-type flux distribution (quadratic for MOMA, number of significantly changed fluxes for ROOM) rather than by re-optimizing growth. They encode the premise that an unevolved knockout has not re-optimized, which is correct immediately after construction and wrong after adaptive laboratory evolution — so the choice of mutant-prediction method is a statement about which experiment is being predicted.

**Dynamic FBA** couples FBA to an outer ODE for extracellular metabolites and biomass, giving time-course predictions for batch and fed-batch culture (Ch. 452).

**Enzyme-constrained models** (GECKO, sMOMENT, ecModels) add a constraint that total enzyme mass is bounded and each flux consumes enzyme in proportion to its turnover number, which reproduces overflow metabolism — the Crabtree and acetate-overflow effects that plain FBA cannot explain — and makes predictions sensitive to measured k<sub>cat</sub> values, which are sparse and noisy.

```python
# Report an FBA result the way it should be reported.
fva = flux_variability_analysis(model, fraction_of_optimum=0.95)
determined = fva[(fva.maximum - fva.minimum).abs() < 1e-6]
print(f"{len(determined)}/{len(fva)} reactions have a determined flux at 95% of optimum")

from cobra.sampling import sample
samples = sample(model, 5000, method="optgp", thinning=100)
print(samples[["EX_ac_e", "EX_etoh_e"]].describe())
```

## Automated reconstruction

Building a GEM by hand takes a person-year. Automated tools build a draft in minutes from a genome.

**CarveMe** takes a top-down approach: start from a manually curated universal reaction database, and carve away reactions whose enzymes have no sequence evidence in the target genome, formulated as a single MILP that maximizes retained evidence subject to the model producing biomass. The result is gap-free by construction and fast.

**ModelSEED / KBase** takes a bottom-up approach: annotate the genome, map annotations to reactions by subsystem, assemble, then gapfill to achieve growth on a specified medium. Gapfilling adds reactions with no genomic evidence, which is both the method's strength (the model grows) and its characteristic failure (the added reactions are frequently wrong and are indistinguishable from evidenced ones downstream unless annotated).

**RAVEN** is a MATLAB/Python toolbox for template-based reconstruction from a related curated model plus homology evidence, used heavily for fungi and other eukaryotes where universal databases are weaker.

**Merlin, gapseq, AuReMe** occupy similar niches with different evidence-weighting choices. gapseq in particular emphasizes pathway-level evidence and transporter prediction, which are the two places draft models are most often wrong.

All of them produce a model that grows and is wrong in specifics. The standard caution: a draft GEM is a hypothesis-generation object. Using one for strain design without curation produces designs that fail for reasons internal to the model.

## Quality control

**MEMOTE** (Lieven et al., *Nature Biotechnology* 2020) is the community standard test suite, and running it is the minimum reportable diligence. Its checks fall into three groups.

*Consistency.* Stoichiometric consistency (no reaction set can create mass from nothing), mass and charge balance per reaction, and absence of thermodynamically infeasible energy-generating cycles. A model that produces ATP with no substrate — an energy-generating cycle from an unbalanced or wrongly directed reaction — will report impossible yields, and this is the single most common serious defect in draft models.

*Annotation.* SBO terms, database cross-references (MetaNetX, BiGG, KEGG, ChEBI) on metabolites, reactions and genes. Poor annotation makes a model unusable for integration with other data, which is most of what a GEM is for.

*Basic.* Presence of a biomass reaction, growth under the stated medium, non-zero objective, no blocked reactions in central metabolism.

```python
# Energy-generating-cycle check, the defect that most corrupts yield predictions.
def has_energy_generating_cycle(model) -> bool:
    with model:
        for ex in model.exchanges:                    # close all uptake
            ex.lower_bound = 0.0
        atpm = model.reactions.get_by_id("ATPM")      # ATP maintenance demand
        model.objective = atpm
        return model.slim_optimize() > 1e-6           # ATP from nothing

print(has_energy_generating_cycle(model))
```

Run MEMOTE in CI on any model under active curation. A score is not the point; the regression tests are — a curation edit that silently introduces an infeasible cycle is otherwise found months later, in a design that does not work.

## What a GEM can and cannot predict

**Can, with reasonable reliability:** gene essentiality on a defined medium (typically 80-90% agreement with experimental essentiality screens for well-curated bacterial models); growth or no growth on a carbon source; maximum theoretical yield of a product from a substrate, which is a stoichiometric bound and the single most useful output for an engineering decision; qualitative flux rerouting after a knockout.

**Cannot predict:** metabolite concentrations, reaction rates in absolute terms without kinetics, regulation (a reaction present in the model is assumed available; transcriptional and allosteric regulation are absent unless added by a regulatory extension), the effect of expression level on flux, or anything requiring dynamics without a dFBA wrapper.

The maximum-theoretical-yield calculation deserves emphasis because it bounds every design. It is computed by maximizing product export with growth constrained to zero or to a minimum, and it is an upper bound set by element and redox balance alone. If the maximum theoretical yield for a target is below the economic threshold, no amount of strain engineering helps and the pathway or the feedstock must change — a conclusion available in seconds, before any experiment.

```python
def max_theoretical_yield(model, product_ex: str, substrate_ex: str,
                          substrate_uptake: float = 10.0, min_growth: float = 0.0):
    """C-mol yield bound from stoichiometry alone; the first calculation in any campaign."""
    with model:
        model.reactions.get_by_id(substrate_ex).lower_bound = -substrate_uptake
        bio = model.objective.expression
        model.reactions.get_by_id(
            model.objective.to_json()["expression"]["args"][0]["args"][1]["name"]
            if False else [r.id for r in model.reactions if r.objective_coefficient][0]
        ).lower_bound = min_growth
        model.objective = model.reactions.get_by_id(product_ex)
        v = model.slim_optimize()
    return {"product_flux": v, "mol_per_mol": v / substrate_uptake}
```

## Where to get models

BiGG Models hosts manually curated, standardized GEMs for the main model organisms (*E. coli* iML1515, *S. cerevisiae* Yeast8, human Recon3D) with consistent identifiers — these are the models to use when one exists for the organism. AGORA and its successors supply thousands of semi-automated models for gut microbes, appropriate for community-scale work (Ch. 447) and not for single-strain design without curation. The MetabolicAtlas and Human-GEM resources cover human and model-eukaryote metabolism.

For a non-model host (Ch. 451), the realistic path is: automated reconstruction from the genome, MEMOTE, manual curation of central carbon metabolism and the target pathway, and validation against whatever growth-phenotype data exist. The curation effort is weeks, it is the main cost of working with a non-model host, and skipping it moves the cost to the wet lab.
