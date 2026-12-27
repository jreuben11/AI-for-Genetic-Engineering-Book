# Chapter 490 - Agricultural Genome Engineering

- [What is different](#what-is-different)
- [Trait design](#trait-design)
- [Crop pangenomes as a design substrate](#crop-pangenomes-as-a-design-substrate)
- [Regulatory divergence](#regulatory-divergence)
- [Gene drives and ecological modelling](#gene-drives-and-ecological-modelling)
- [What computation contributes here](#what-computation-contributes-here)

Agricultural editing differs from therapeutic editing in every constraint that matters. The organism is the product rather than the patient, germline editing is the point rather than the prohibition, the economics are measured in dollars per hectare rather than per dose, regulatory treatment diverges sharply across jurisdictions, and a released organism can persist and spread. The computational problems inherit all of that.

## What is different

**Germline editing is the objective.** An edited plant or animal is propagated, so the edit must be heritable and homozygous. The design question is not what fraction of cells to edit but how to obtain a line — editing, regeneration, segregation of the editing machinery away from the edit, and backcrossing.

**Polyploidy.** Bread wheat is hexaploid with three homoeologous subgenomes; potato is autotetraploid; many crops carry duplicated genomes. Knocking out a gene means knocking out every homoeologue, which multiplies the required editing and makes guide design a multi-target problem where the guide must cut several near-identical sites and no others.

```python
def homoeologue_guide_design(target_gene, subgenome_sequences, genome_index,
                             max_mm_on=2, max_mm_off=3):
    """Design guides that cut every homoeologue and nothing else.

    In a polyploid, a guide tolerant enough to cut all copies is also tolerant
    of off-targets, so the two objectives pull against each other and the
    feasible set is often empty for a single guide — in which case the answer
    is a multi-guide design, not a better guide.
    """
    from itertools import product
    cands = []
    for g in genome_index.guides_in(subgenome_sequences[0], target_gene):
        hits = {}
        for sg_name, sg in subgenome_sequences.items():
            best = genome_index.best_match(g, sg, gene=target_gene)
            hits[sg_name] = best["mismatches"] if best else None
        cuts_all = all(m is not None and m <= max_mm_on for m in hits.values())
        # Off-target burden at the tolerance the on-targets require.
        burden = genome_index.count_sites(g, max_mm=max(
            [m for m in hits.values() if m is not None] + [0]) + 1)
        cands.append({"guide": g, "per_subgenome_mismatches": hits,
                      "cuts_all_homoeologues": cuts_all,
                      "offtarget_sites_at_required_tolerance": burden})
    single = [c for c in cands if c["cuts_all_homoeologues"]
              and c["offtarget_sites_at_required_tolerance"] <= 5]
    return {"single_guide_solutions": sorted(
                single, key=lambda c: c["offtarget_sites_at_required_tolerance"]),
            "fallback": ("multiplex one guide per subgenome" if not single
                         else None)}
```

**Transformation and regeneration are the bottleneck**, not editing. Many crop genotypes are recalcitrant to tissue culture, so an edit demonstrated in a model cultivar must be remade in an elite one. Morphogenic regulator approaches (*Baby boom*, *Wuschel2*) and haploid-inducer-mediated editing widen the genotype range, and the recalcitrance remains the practical limit.

**Transgene-free outcomes are achievable and are the regulatory objective** in several jurisdictions: deliver the editor as ribonucleoprotein, or deliver it as a transgene and segregate it away in the progeny, leaving a plant carrying only an edit. This is the single most consequential technical choice because it determines the regulatory pathway.

## Trait design

Traits divide by genetic architecture, and the division determines whether editing is the right tool.

**Monogenic, loss of function.** The tractable class and where nearly every commercialized edit sits: non-browning mushroom and potato (polyphenol oxidase knockout), high-oleic soybean (*FAD2* knockout), waxy maize (*Wx1*), reduced-gluten wheat (multiplexed gliadin knockouts), high-GABA tomato (truncating the autoinhibitory domain of glutamate decarboxylase). The pattern is consistent: knock out a gene whose product does something undesirable.

**Disease resistance by susceptibility-gene removal.** Knocking out a susceptibility factor the pathogen requires — *MLO* for powdery mildew in wheat and other species, *SWEET* promoter editing for bacterial blight in rice. Durable in a way that resistance genes are not, because the pathogen cannot evolve around the absence of a host factor it needs, and it can carry a fitness cost.

**Yield and abiotic stress tolerance.** Highly polygenic, with small effects spread across the genome (Ch. 444). Editing is a poor tool for a polygenic trait, and the programmes that have progressed act on the few loci with large effects — plant architecture and flowering-time genes (*IPA1*, *Gn1a*, *DENSE AND ERECT PANICLE*), and the green-revolution genes whose large effects were found by classical breeding.

**De novo domestication.** Introducing domestication alleles — compact architecture, synchronous fruiting, loss of seed shattering — into a wild relative that already carries stress tolerance, rather than introgressing tolerance into a domesticated crop. Demonstrated in wild tomato and in orphan crops, and it is the most ambitious application because it treats the domestication syndrome as a set of known edits.

## Crop pangenomes as a design substrate

A single reference genome misrepresents a crop species: presence-absence variation is extensive, and genes present in some accessions are absent from the reference entirely. Crop pangenomes — for rice, maize, wheat, tomato, soybean, barley — change what design means, because the allele a designer wants frequently exists somewhere in the species or its wild relatives.

That reframes the design question: before editing to create an allele, search the pangenome for an accession that has it, in which case the route is breeding and marker-assisted selection rather than editing. Editing is for alleles that do not exist in the gene pool, or for stacking several that exist in incompatible backgrounds.

```python
def allele_search_before_editing(target_gene, desired_consequence, pangenome,
                                 germplasm_db):
    """Does the allele already exist in the gene pool?

    If it does, introgression is cheaper, unregulated in most jurisdictions,
    and already field-tested. Editing's comparative advantage is alleles that
    do not exist, or stacks that recombination cannot assemble.
    """
    hits = pangenome.search_alleles(target_gene, consequence=desired_consequence)
    available = [h for h in hits if germplasm_db.is_accessible(h["accession"])]
    return {"allele_exists": bool(hits),
            "accessible_accessions": [h["accession"] for h in available],
            "linkage_drag_cM": [h.get("linked_deleterious_cM") for h in available],
            "recommendation": (
                "introgress" if available and all(
                    (h.get("linked_deleterious_cM") or 0) < 5 for h in available)
                else "edit: allele absent, inaccessible, or carries linkage drag")}
```

Linkage drag is the quantity that decides it. An allele in a wild relative comes with the surrounding chromosome segment, and breaking that linkage takes generations; editing installs the allele without the segment, which is its concrete advantage over introgression even where the allele exists.

## Regulatory divergence

The same edited plant is a different regulated object in different jurisdictions, and the divergence is the dominant commercial consideration.

**United States.** USDA APHIS exempts certain plant modifications from regulation where the change could have been achieved by conventional breeding — single base changes, deletions, and insertion of sequence from a sexually compatible relative — through a confirmation process. FDA consults on food safety, EPA regulates plant-incorporated protectants. The practical effect is that a transgene-free knockout is typically not regulated as a genetically engineered plant.

**European Union.** The 2018 Court of Justice ruling held that organisms produced by directed mutagenesis fall within the GMO Directive, which imposed the full authorization regime on edited plants. Subsequent legislative proposals on new genomic techniques would create a separate category for plants that could have arisen naturally or by conventional breeding, with lighter requirements, and the proposals have been in negotiation rather than in force.

**Elsewhere.** Argentina, Brazil, Japan, Canada, Australia and others operate case-by-case determinations that generally exempt transgene-free edits producing changes achievable by breeding. England's Genetic Technology (Precision Breeding) Act creates a lighter regime for precision-bred organisms.

```python
def regulatory_classification(edit):
    """Jurisdictional triage from the edit's own properties.

    The determining facts are the same everywhere and are weighted differently:
    whether foreign DNA remains, whether the change is of a kind conventional
    breeding could produce, and whether the product is food, feed or a
    protectant.
    """
    foreign = edit["residual_transgene"] or edit["foreign_sequence_inserted"]
    breeding_achievable = (not foreign) and (
        edit["kind"] in ("point_substitution", "small_indel", "deletion")
        or edit.get("donor_from_sexually_compatible_relative", False))
    return {
        "US_APHIS": ("likely exempt via confirmation" if breeding_achievable
                     else "regulated article"),
        "EU": ("GMO Directive applies under current law; NGT proposals would "
               "create a lighter category" if breeding_achievable
               else "GMO Directive applies"),
        "case_by_case_jurisdictions": ("generally exempt" if breeding_achievable
                                       else "regulated"),
        "determining_facts": {"residual_foreign_dna": foreign,
                              "conventional_breeding_achievable": breeding_achievable,
                              "edit_kind": edit["kind"]},
        "design_implication": ("segregate the editing machinery or deliver RNP "
                               "to reach the exempt class" if foreign else None),
    }
```

The design implication runs backwards from the regulation: because transgene-free status determines the pathway, the delivery choice — RNP, or transgene plus segregation — is made for regulatory reasons before any agronomic consideration. This is the clearest case in this book of a regulatory regime determining a technical design.

## Gene drives and ecological modelling

A gene drive biases its own inheritance above the Mendelian 50%, so an introduced allele can spread through a wild population from a small release. The applications under development are vector control — suppressing *Anopheles gambiae* populations, or replacing them with Plasmodium-refractory variants — and agricultural pest control.

The computational work is population-genetic and ecological modelling, and the two findings that dominate it.

**Resistance arises predictably.** A drive that cuts a target site selects for cut-resistant alleles: non-homologous end joining at the target produces indels that destroy the recognition site while preserving gene function, and such alleles are strongly selected because they resist the drive. The remedies are multiplexed guides at the same target (resistance must arise at all of them simultaneously) and targeting sequences where any functional allele is cleavable — a conserved, essential, haplosufficient site such as a female-fertility gene's exon, where a resistant indel is also a non-functional allele.

**Spread is a spatial problem.** Whether a drive spreads, and how far, depends on release size, migration structure, the drive's fitness cost and the threshold behaviour of the specific drive architecture. Threshold-dependent drives (two-locus underdominance, daisy-chain designs) spread only above a release frequency and are self-limiting in space, which is the main engineering response to the irreversibility concern.

```python
import numpy as np

def drive_with_resistance(n_generations=60, q0=0.01, conversion=0.95,
                          resistance_formation=0.02, drive_cost=0.05,
                          n_guides=1):
    """Allele-frequency dynamics for a homing drive against resistance.

    Multiplexing reduces per-generation resistance formation multiplicatively,
    which is the mechanism behind multi-guide designs; it does not eliminate
    standing resistance already present in the population.
    """
    r_rate = resistance_formation ** n_guides
    q, r, w = q0, 0.0, 1.0 - q0                       # drive, resistant, wild-type
    traj = []
    for g in range(n_generations):
        # Germline conversion in drive heterozygotes, with resistance formation.
        het = 2 * q * w
        converted = het * conversion * (1 - r_rate)
        resisted = het * conversion * r_rate
        q_new = q ** 2 + converted + 0.5 * (het - converted - resisted)
        r_new = r + resisted
        q_new *= (1 - drive_cost)                      # fitness cost of the drive
        tot = q_new + r_new + max(0.0, 1 - q_new - r_new)
        q, r = q_new / tot, r_new / tot
        w = 1 - q - r
        traj.append({"generation": g, "drive": q, "resistant": r, "wildtype": w})
    return {"trajectory": traj, "final_drive_frequency": q,
            "final_resistance": r,
            "drive_fails": bool(r > 0.5),
            "resistance_rate_per_generation": r_rate}

def release_threshold(drive_fitness_cost, conversion, migration_rate):
    """Does this architecture have a release threshold, and roughly where?

    A drive with a threshold is spatially self-limiting; one without spreads
    from any introduction, which is the irreversibility that governance
    frameworks are concerned with.
    """
    # A homing drive with a low enough cost has no threshold.
    thresholded = drive_fitness_cost > conversion / 2.0
    return {"threshold_dependent": bool(thresholded),
            "approx_threshold_frequency": (drive_fitness_cost / max(conversion, 1e-9)
                                           if thresholded else None),
            "spatially_self_limiting": bool(thresholded or migration_rate < 0.01),
            "note": "threshold-dependent and daisy-chain architectures trade "
                    "reach for containment"}
```

Modelling of this kind is the basis of the risk assessment for any proposed release, and its limitations are the usual ones for ecological models: the migration structure, the fitness cost in the wild and the standing resistance frequency are each estimated with wide uncertainty, and the model's output is a range of outcomes rather than a prediction. The parameters that most change the result — wild fitness cost and population structure — are the hardest to measure, and measuring them in the target population before release is the substantive derisking step.

## What computation contributes here

Guide design against polyploid genomes with a hard multi-target constraint; pangenome search that decides between editing and breeding; genomic prediction for the polygenic traits editing cannot address (Appendix C's AlphaSimR, BGLR and ASReml tooling); population-genetic and spatial modelling for drives; and the regulatory classification that determines the development path. The constraint that computation does not relieve is regeneration: a design that cannot be transformed into the target genotype is not a product, and that remains a tissue-culture problem.
