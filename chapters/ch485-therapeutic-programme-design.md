# Chapter 485 - Therapeutic Programme Design

- [Target selection and validation](#target-selection-and-validation)
- [Choosing the editing strategy](#choosing-the-editing-strategy)
- [Preclinical model selection](#preclinical-model-selection)
- [IND-enabling studies](#ind-enabling-studies)
- [The regulatory pathway](#the-regulatory-pathway)
- [The decision sequence, in order](#the-decision-sequence-in-order)

A therapeutic genome-editing programme is a sequence of decisions, each constraining the next, made years before any patient is treated. The computational contribution is concentrated at the front — target selection, editing strategy, model selection — and the programme's failure modes are concentrated at the back, in delivery and in safety. Getting the order right matters because a target chosen without regard to whether its tissue is reachable is a target that cannot be drugged whatever the editing efficiency.

## Target selection and validation

The question is which gene, in which tissue, to change in which direction. Four evidence classes, in descending reliability.

**Human genetics.** A loss-of-function variant that protects against the disease is the strongest evidence available, because it is a natural experiment in the right species with lifetime exposure. *PCSK9* loss-of-function carriers have low LDL cholesterol and no apparent penalty; *ANGPTL3* likewise; *HBG1/HBG2* promoter variants causing hereditary persistence of fetal haemoglobin ameliorate sickle cell disease. Each of these became a therapeutic programme because the human genetic experiment had already been run. Open Targets Genetics aggregates this evidence systematically, and programmes supported by it have a substantially higher clinical success rate than those without.

**Mendelian disease causation.** For a monogenic disease the target is the causal gene and the question is only the editing strategy. This is the cleanest case and the one where editing is most clearly the right modality.

**Perturbation and functional genomics.** CRISPR screens in a disease-relevant model identify genes whose perturbation changes a phenotype. Good for hypothesis generation, weaker as validation, because the model's relevance is the claim being assumed (Ch. 476).

**Expression correlation.** A gene whose expression tracks the disease. Weakest, and the one where causal direction is unidentified (Ch. 478).

```python
def target_evidence_score(gene, open_targets, gnomad, expression_atlas, tissue):
    """Assemble target evidence with the safety checks that come with it.

    The LOF-tolerance check is the one that most often disqualifies an
    otherwise attractive target: if no human carries two null alleles, the
    gene is probably essential and knocking it out is not a therapy.
    """
    assoc = open_targets.associations(gene)
    con = gnomad.constraint(gene)
    return {
        "human_genetic_support": max((a["score"] for a in assoc
                                      if a["datatype"] == "genetic_association"),
                                     default=0.0),
        "protective_lof_reported": any(a.get("direction") == "protective"
                                       and a.get("consequence") == "LoF"
                                       for a in assoc),
        "pLI": con["pLI"],                      # probability of LoF intolerance
        "LOEUF": con["oe_lof_upper"],           # tighter constraint metric
        "homozygous_lof_in_gnomad": con["n_homozygous_lof"],
        "lof_tolerated": con["n_homozygous_lof"] > 0 or con["oe_lof_upper"] > 0.6,
        "expressed_in_target_tissue": expression_atlas.tpm(gene, tissue) > 1.0,
        "expression_breadth": expression_atlas.n_tissues_expressed(gene),
        "off_tissue_risk": expression_atlas.n_tissues_expressed(gene) > 20,
    }
```

## Choosing the editing strategy

The decision tree, with the chapter that covers each branch.

**Restore function at a known point mutation** → base editing if the change is a transition reachable within an editing window with an acceptable bystander profile (Ch. 425); prime editing otherwise (Ch. 426).

**Knock out a gene** → nuclease with a frameshifting cut, chosen for predicted out-of-frame outcome fraction (Ch. 424). This is the most efficient and best-validated strategy and the reason several first-in-human programmes are knockouts.

**Knock down without permanent change** → epigenome editing, accepting the durability uncertainty (Ch. 427), or RNA-targeting.

**Replace a large region or insert a transgene** → integrase- or recombinase-mediated insertion with prime-editing-installed landing sites (Ch. 428), accepting lower efficiency and a heavier verification burden.

**Change a regulatory element's activity** → nuclease disruption of a repressor binding site, which is the *HBG* promoter strategy, or CRISPRa/i.

A constraint that reorders this tree: the editor's size determines the delivery options (Ch. 430). A nuclease fits in a single AAV with a compact ortholog; a base editor requires dual AAV or an mRNA/LNP or RNP route; a prime editor is larger still. A programme targeting a tissue reachable only by AAV and requiring prime editing is a programme with no delivery route, and that conflict should be resolved at design time rather than discovered in year three.

## Preclinical model selection

Four model classes with distinct roles, and the common error is using one to answer another's question.

**Patient cells *ex vivo*.** The right system for efficacy of an *ex-vivo* programme — it is the actual therapeutic product. For an *in-vivo* programme it tests editing chemistry in the right genetic background with none of the delivery biology.

**Humanized mice.** Carrying the human target sequence, so a human-targeting guide has a cognate site. Necessary for any guide whose site is not conserved, and they do not model human delivery or human immunology.

**Non-human primates.** The only model informative about AAV (Ch. 432) and LNP (Ch. 430) biodistribution in a primate, about immune responses to capsid and editor, and about liver and CNS dosing. Expensive, small-*n*, and the step where many programmes discover that mouse efficacy did not transfer.

**Large-animal disease models.** Pigs and dogs for specific indications where the disease phenotype requires organ scale.

```python
def model_selection(programme):
    """Which models answer which question, and which questions remain open."""
    plan, gaps = [], []
    if programme["modality"] == "ex_vivo":
        plan.append(("patient-derived cells", "efficacy and product identity"))
        plan.append(("immunodeficient mouse engraftment", "persistence of edited cells"))
    else:
        if not programme["target_site_conserved_in_mouse"]:
            plan.append(("humanized mouse", "on-target editing with a cognate site"))
        else:
            plan.append(("wild-type mouse", "on-target editing and tissue response"))
        plan.append(("non-human primate", "biodistribution, dose-response, immunogenicity"))
        if programme["tissue"] not in ("liver",):
            gaps.append(f"no model predicts human {programme['tissue']} transduction; "
                        f"NHP is the only informative system and transfer is uncertain")
    plan.append(("orthogonal off-target assay in the therapeutic cell type",
                 "off-target nomination (Ch. 422)"))
    if programme["editor_size_kb"] > 4.5 and programme["delivery"] == "AAV":
        gaps.append("editor exceeds single-AAV capacity; dual-vector reconstitution "
                    "efficiency becomes a dose multiplier")
    return {"plan": plan, "unanswerable_preclinically": gaps}
```

Listing what the preclinical package *cannot* establish is as important as listing what it can, because those items are the ones the first-in-human dose escalation carries.

## IND-enabling studies

The package required before a first-in-human trial, and the computational contribution to each.

**Pharmacology / proof of concept.** Editing efficiency and the resulting biomarker change in the most relevant model, with a dose-response.

**Biodistribution.** Where the editor goes and for how long, measured by qPCR or sequencing of the editing itself across tissues. The computational part is the assay design and the limit of detection.

**Genotoxicity and off-target.** Covered in Ch. 488. The regulatory expectation is an orthogonal, unbiased nomination assay in a disease-relevant human cell type, followed by targeted deep sequencing of nominated sites with a stated limit of detection, plus assessment of large deletions and chromosomal rearrangements. Computational prediction informs the panel and does not substitute for the assay.

**Toxicology.** GLP studies in a relevant species, typically including the dose above the intended clinical dose.

**Product characterization and potency.** For a cell product, identity, purity, viability, editing level and a potency assay. The potency assay is frequently the hardest regulatory item: it must measure the mechanism of action quantitatively and be qualified.

## The regulatory pathway

Genome-edited therapies are regulated as gene therapies — biologics — with pathway features that matter for programme design.

**Platform-based filings.** Where a programme shares a delivery platform and an editor across products differing only in the guide, regulators have accepted platform data supporting multiple products. This is the mechanism that makes bespoke editing feasible at all (Ch. 487), and it shifts the computational burden toward demonstrating that the guide-specific component — the off-target profile — is assessed per product.

**Accelerated pathways.** Orphan designation, rare paediatric disease designation, RMAT and breakthrough designations, PRIME in the EU. These change timelines and interaction frequency, not the evidence required.

**Long-term follow-up.** Fifteen years for integrating vectors, with lighter requirements for non-integrating ones. A permanent edit creates a permanent monitoring obligation, which is a cost that belongs in the programme's plan from the start.

**The approved precedents.** Exagamglogene autotemcel (Casgevy), an *ex-vivo* CRISPR nuclease disruption of the *BCL11A* erythroid enhancer for sickle cell disease and transfusion-dependent beta-thalassaemia, approved in late 2023 in the UK, US and EU, is the regulatory template for *ex-vivo* editing. The *in-vivo* precedents — transthyretin amyloidosis programmes using LNP-delivered nuclease and base editors — are the template for systemic liver editing.

## The decision sequence, in order

1. **Is the target supported by human genetics, and is loss of function tolerated?** If not, stop or change the direction of effect.
2. **Which tissue, and is it reachable?** Resolve the delivery question before the editing question (Ch. 430).
3. **Which editing modality does the required change demand, and does it fit the delivery route?** If not, the programme has a conflict.
4. **Is there a cell type in which efficacy and off-target can both be measured?** If not, the safety package will not be assessable.
5. **What is the potency assay?** If the mechanism cannot be measured quantitatively, the product cannot be released.
6. **What does the preclinical package not establish, and what will the first cohort therefore carry?**

Step 2 before step 3 is the inversion that distinguishes programmes that reach the clinic from those that produce impressive editing data and stop.
