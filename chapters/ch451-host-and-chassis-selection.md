# Chapter 451 - Host and Chassis Selection

- [What distinguishes a host](#what-distinguishes-a-host)
- [Model versus non-model hosts](#model-versus-non-model-hosts)
- [Yeast biodiversity](#yeast-biodiversity)
- [Learned host-pathway compatibility](#learned-host-pathway-compatibility)
- [Non-conventional organisms](#non-conventional-organisms)
- [Decision procedure](#decision-procedure)

The host is the first design decision and the one most often made by default. *E. coli* and *S. cerevisiae* account for most published metabolic engineering because their tooling is mature, not because they are the best producers; the cost of that default appears later, as a pathway that does not work in the chosen host for reasons intrinsic to it.

## What distinguishes a host

Five properties determine host-pathway compatibility, and all five are at least partly computable from the genome.

**Precursor supply.** A pathway draws from a node in central metabolism — acetyl-CoA, malonyl-CoA, erythrose-4-phosphate, chorismate. The host's native flux through that node, and the maximum theoretical flux achievable after engineering, is a direct FBA calculation (Ch. 445) and is the single most informative screen. A host with a tenfold higher achievable flux through the required precursor starts tenfold ahead.

**Redox and energy balance.** A pathway consuming NADPH requires a host that can supply it; the stoichiometric cost of regenerating it differs by host and by carbon source, and is again an FBA quantity. Pathways that are redox-neutral are host-agnostic; pathways with a large cofactor demand are not.

**Compartmentalization.** Eukaryotic hosts offer mitochondria, peroxisomes and the endoplasmic reticulum, which matters for pathways needing membrane-bound enzymes (cytochrome P450s require ER membrane and a reductase partner) or needing to sequester a toxic intermediate. Prokaryotes offer none of this and compensate with scaffolding and microcompartments.

**Post-translational machinery.** Glycosylation, disulfide bond formation, and chaperone capacity. A pathway whose enzymes require any of these excludes *E. coli* cytoplasm.

**Tolerance.** The host must survive the product. Product toxicity is frequently the binding constraint at industrial titers, and tolerance is a strain property that is not predictable from the genome and is measurable cheaply.

```python
import cobra

def screen_hosts(host_models: dict, precursor_rxn: dict, cofactor: str,
                 carbon_source: dict, product_demand: float = 1.0):
    """Rank candidate hosts by achievable precursor and cofactor flux.

    host_models: {name: cobra model}
    precursor_rxn: {name: reaction id producing the required precursor}
    carbon_source: {name: exchange reaction id} for the intended feedstock
    """
    rows = []
    for name, model in host_models.items():
        with model:
            ex = model.reactions.get_by_id(carbon_source[name])
            ex.lower_bound = -10.0
            mu_wt = model.slim_optimize()
            # Max precursor flux with growth held at 10% of wild type, which is
            # the regime an engineered producer actually operates in.
            bio = [r for r in model.reactions if r.objective_coefficient][0]
            bio.lower_bound = 0.1 * mu_wt
            model.objective = model.reactions.get_by_id(precursor_rxn[name])
            v_prec = model.slim_optimize()
            # Cofactor regeneration capacity at the same growth constraint.
            model.objective = model.reactions.get_by_id(cofactor)
            v_cof = model.slim_optimize()
        rows.append({"host": name, "mu_wt": float(mu_wt),
                     "max_precursor_flux": float(v_prec or 0.0),
                     "max_cofactor_flux": float(v_cof or 0.0),
                     "precursor_per_substrate": float((v_prec or 0.0) / 10.0)})
    return sorted(rows, key=lambda r: -r["precursor_per_substrate"])
```

This screen is cheap, it uses only stoichiometry, and it frequently contradicts the default choice. It is also the most defensible computational contribution to host selection, because it is a bound rather than a prediction.

## Model versus non-model hosts

The trade is tooling against performance.

**Model hosts** (*E. coli*, *S. cerevisiae*, *B. subtilis*, *P. putida*, *Y. lipolytica*, CHO) have curated GEMs, characterized part libraries, established transformation and genome-editing protocols, and a literature of prior pathways. The engineering cycle is weeks.

**Non-model hosts** have the trait that motivated choosing them — thermotolerance, halotolerance, utilization of a cheap feedstock (methanol, CO₂, lignocellulose hydrolysate), high native flux to a precursor, high product tolerance — and little else. The engineering cycle starts with establishing transformation, a selection marker, a promoter set and a genome-editing method, which is six to eighteen months of work before any pathway is built.

The decision rule that follows: choose a non-model host only when the trait it has is one no engineering can add to a model host. Thermotolerance and native feedstock utilization are such traits. Higher precursor flux usually is not, because flux can be engineered.

**Genome reduction** is the converse strategy: start from a model host and remove what the application does not need — prophages, insertion sequences, non-essential secondary metabolism — producing a chassis with reduced genomic instability and a smaller metabolic burden. Reduced *E. coli* and *B. subtilis* strains exist and show improved genetic stability and, in some cases, improved heterologous expression. The computational contribution is identifying the removable set, which is an essentiality calculation (Ch. 445) intersected with condition-specific requirements, plus an assessment of which removals are synergistically lethal.

## Yeast biodiversity

The *Saccharomycotina* subphylum spans roughly a thousand sequenced species with wide variation in carbon-source utilization, thermotolerance, stress resistance and native product formation. Genome-scale sequencing and phenotyping of this diversity (the Y1000+ project and related efforts) makes it a searchable space: for a required trait, find the species that has it, and either use it as the host or transfer the trait.

The computational problem is the comparative-genomics one of Ch. 444 at smaller scale — correlating trait presence with gene presence across a phylogeny, with phylogenetic non-independence correctly handled. The practical payoff is realized mainly as trait transfer: identify the genes underlying a trait in a non-model yeast and move them into a model host, rather than adopting the non-model host.

## Learned host-pathway compatibility

The prediction task: given a pathway and a host, will the pathway function. Data are the published record of pathways attempted in hosts, which is small, biased toward successes, and heterogeneously reported.

What the task reduces to in practice is a set of computable compatibility checks, which is a more honest framing than a learned classifier on fifty data points:

```python
def compatibility_report(pathway, host):
    """Rule-based host-pathway checks, each traceable to a mechanism."""
    issues = []
    for enz in pathway.enzymes:
        if enz.requires_membrane and not host.has_er:
            issues.append(f"{enz.name} requires ER membrane; {host.name} has none")
        if enz.requires_disulfide and host.cytoplasm_reducing:
            issues.append(f"{enz.name} needs disulfide bonds; use periplasm or a "
                          f"reducing-pathway-deficient strain")
        if enz.requires_glycosylation and not host.glycosylates:
            issues.append(f"{enz.name} requires N-glycosylation")
        if enz.cofactor not in host.available_cofactors:
            issues.append(f"{enz.name} needs {enz.cofactor}, absent in {host.name}")
        # Codon usage: a crude but real expression determinant.
        cai = codon_adaptation_index(enz.cds, host.codon_usage)
        if cai < 0.6:
            issues.append(f"{enz.name} CAI {cai:.2f} in {host.name}; recode")
    if pathway.product in host.known_toxic:
        issues.append(f"{pathway.product} is toxic to {host.name} above "
                      f"{host.known_toxic[pathway.product]} g/L")
    return issues

def codon_adaptation_index(cds: str, usage: dict) -> float:
    """CAI against a host's codon usage table (Kazusa codon usage database)."""
    import numpy as np
    codons = [cds[i:i+3] for i in range(0, len(cds) - 2, 3)]
    w = [usage[c] for c in codons if c in usage]
    return float(np.exp(np.mean(np.log(w)))) if w else 0.0
```

Each check corresponds to a known mechanism and each is actionable — a failed check names the fix (recode, change compartment, change host, engineer tolerance). A learned classifier returning a compatibility score does not.

## Non-conventional organisms

Beyond microbes: microalgae and cyanobacteria for CO₂ fixation, where the attraction is the feedstock and the obstacle is areal productivity and harvesting cost; filamentous fungi for enzyme secretion, where titers for secreted protein exceed any other host by an order of magnitude and genetic tractability is poor; plants for protein and metabolite production, where scale is cheap and the engineering cycle is a growing season; and cell-free systems, where the chassis is removed entirely and the trade is complete control for cofactor regeneration cost.

Cell-free deserves a note because it inverts the chapter's problem. With no host, there is no growth constraint, no toxicity, no regulation and no compartmentalization; the pathway is assembled from purified or lysate-supplied enzymes at chosen concentrations. Design becomes an enzyme-concentration optimization problem — continuous, low-dimensional, with a fast assay — which is the easiest setting for the active-learning methods of Part LVII and is used as their testbed. The cost is cofactor and energy regeneration, which no cell-free system does economically at scale for commodity products.

## Decision procedure

1. Compute maximum theoretical yield and achievable precursor flux for the target in each candidate host from its GEM (minutes).
2. Run the mechanistic compatibility checks: compartments, cofactors, post-translational requirements, codon usage.
3. Check product toxicity against each host from the literature; if unknown, measure it, which takes days and is the cheapest derisking available.
4. Weight the surviving hosts by tooling maturity, and choose the most mature host that is not excluded on 1-3.
5. Choose a non-model host only if a step-1 or step-3 exclusion applies to every model host and the non-model host's advantage is one that cannot be engineered.

Step 5 is the one that gets skipped, usually in the direction of an exciting non-model host, and it is where the eighteen months go.
