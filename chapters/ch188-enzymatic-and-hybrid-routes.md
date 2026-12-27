# Chapter 188 - Enzymatic and Hybrid Routes

- [Biocatalytic retrosynthesis](#biocatalytic-retrosynthesis)
- [Enzyme–substrate compatibility](#enzymesubstrate-compatibility)
- [Hybrid planners](#hybrid-planners)
- [Cascade design](#cascade-design)
- [Where biocatalysis wins](#where-biocatalysis-wins)
- [Protocol](#protocol)

Enzymes catalyse transformations that synthetic chemistry does badly: selective oxidation of unactivated C–H bonds, asymmetric reduction without a chiral auxiliary, regioselective glycosylation, amination of a ketone to a single enantiomer. They do it in water, at ambient temperature, with no protecting groups. The planning problem is correspondingly different — the constraint is not whether a bond can be formed but whether an enzyme exists that accepts *this* substrate.

## Biocatalytic retrosynthesis

A biocatalytic retrosynthesis step is a reaction rule plus an enzyme assignment. Both halves matter and they fail differently.

**Reaction rules.** Enzyme-catalysed transformations are encoded as SMARTS rules, derived from the EC classification and from curated reaction databases. Rule sets in use:

- **RetroRules**, derived from MetaNetX and Rhea, with rules at multiple specificity radii — the same radius trade-off as chemical templates (Ch. 182), and more consequential here because enzyme promiscuity is exactly the question the radius encodes.
- **RetroBioCat**'s curated rule set, built specifically for biocatalytic cascade design in synthetic chemistry rather than for metabolic-network exploration, which is the distinction that matters: the rules correspond to enzymes a chemist can buy or express.
- **BNICE/Pickaxe** generalized enzymatic reaction rules for metabolic-space exploration (Ch. 202).

**Enzyme assignment.** A rule says the transformation is enzymatically known; it does not say an enzyme will accept the substrate. Promiscuity — an enzyme acting on substrates other than its native one — is what makes biocatalysis useful and what makes prediction hard, because the training data are native-substrate annotations.

```python
from rdchiral.main import rdchiralRunText

def apply_biocatalytic_rules(product_smiles, rule_set, radius_filter=None):
    """Enumerate enzymatic disconnections. Each result carries the EC class and
    the rule's specificity radius, both of which bear on whether it is real."""
    proposals = []
    for rule in rule_set:
        if radius_filter is not None and rule.radius != radius_filter:
            continue
        try:
            for precursors in rdchiralRunText(rule.retro_smarts, product_smiles):
                proposals.append({
                    "precursors": precursors,
                    "ec_class": rule.ec_class,
                    "radius": rule.radius,
                    "cofactors": rule.cofactors,
                    "n_precedents": rule.n_source_reactions,
                })
        except Exception:
            continue
    return proposals
```

## Enzyme–substrate compatibility

The prediction that decides whether a biocatalytic step is real. Formulations:

**Classification over (enzyme, substrate) pairs.** Protein language model embedding (ESM-2) for the enzyme, molecular representation for the substrate, a joint head — the same architecture as the drug–target models of Ch. 172, and with the same evaluation trap: a warm split where both the enzyme and the substrate appear elsewhere in training measures matrix completion. Cold-enzyme and cold-substrate splits are the informative ones, and performance drops on both.

**EC-number prediction** from sequence assigns function to an uncharacterized enzyme. Useful for mining genomes and metagenomes (Ch. 89) for candidate catalysts; it predicts the native reaction class, not substrate scope.

**Enzyme retrieval for a given reaction** is the practically useful direction: given a transformation, find enzymes that might catalyse it. RIVER (arXiv:2611.07757) does this with evidence-guided multi-agent retrieval, on the observation that existing methods handle enzyme function annotation and candidate-enzyme identification for a given reaction poorly. The evidence requirement is the right design: a candidate enzyme with its supporting precedent can be checked.

**Unified enzymatic-reaction modelling.** A 2026 benchmark and pretrained model formulate the problem as learning molecular transformation *jointly with* catalytic function, rather than treating enzymatic reactions as ordinary reactions with an annotation attached (arXiv:2610.11694) — the correct framing, since the same substrates give different products with different enzymes.

**Kinetics.** $k_{\text{cat}}$ and $K_M$ prediction matters for whether a step is practical at scale: an enzyme with $k_{\text{cat}} = 0.1$ s⁻¹ needs a lot of protein. KineCouple (arXiv:2611.09377) predicts kinetic parameters with a substrate-conditioned residual readout rather than pooling residue-level features, which addresses the specific problem that kinetics depend on the substrate and most predictors average it away.

```python
def enzyme_substrate_screen(reaction, enzyme_db, esm_model, compat_model, top_k=20):
    """Rank candidate enzymes for a transformation. Report the split regime under
    which the compatibility model was validated: cold-enzyme performance is what
    matters here, because the enzyme for a new transformation is by definition new."""
    rule_matches = [e for e in enzyme_db if e.ec_class == reaction.ec_class]
    scored = []
    for enz in rule_matches:
        emb = esm_model.embed(enz.sequence)
        p = compat_model.predict(emb, reaction.substrate_fingerprint)
        scored.append({
            "enzyme": enz.uniprot_id,
            "organism": enz.organism,
            "p_accepts_substrate": float(p),
            "native_substrate_similarity": tanimoto(reaction.substrate,
                                                    enz.native_substrate),
            "kcat_native": enz.kcat,
            "commercially_available": enz.vendor is not None,
        })
    return sorted(scored, key=lambda d: -d["p_accepts_substrate"])[:top_k]
```

`native_substrate_similarity` belongs in the output because it is the single most predictive feature and the one a chemist will check: an enzyme asked to accept something resembling its native substrate probably will, and one asked to accept something very different probably will not, whatever the model says.

## Hybrid planners

A real route mixes chemistry and biocatalysis. The planning problem is a search over a union of two reaction sets with different cost structures:

- Chemical steps: broad scope, poor selectivity, protecting groups, organic solvents, well-characterized conditions.
- Enzymatic steps: narrow scope, excellent selectivity, aqueous, no protecting groups, conditions constrained to what the enzyme tolerates.

The search machinery of Ch. 185 applies unchanged; what changes is the cost function and the compatibility constraints:

**Cofactor accounting.** Most useful enzymes need a cofactor — NAD(P)H for reductions, NAD(P)+ for oxidations, SAM for methylation, ATP for activation, PLP for transamination. Cofactors are expensive stoichiometrically, so a practical route needs a regeneration system (glucose dehydrogenase for NADPH, formate dehydrogenase for NADH), which is an extra enzyme and an extra reagent. A planner that proposes a cofactor-dependent step without accounting for regeneration has proposed something uneconomic.

**Interface compatibility.** A chemical step in DMF followed by an enzymatic step in buffer requires a solvent swap and a purification. A route with four chemistry–biology alternations costs four workups, which often outweighs the selectivity gained. Costing the *interfaces* rather than only the steps is what distinguishes a usable hybrid plan.

**Equilibrium.** Many enzymatic reactions are reversible and near thermodynamic equilibrium — transaminations notoriously so. A step with $\Delta G \approx 0$ needs the product removed or a coupled reaction to drive it, and $\Delta G$ estimation (Ch. 202) therefore belongs in the planner's feasibility check.

```python
COFACTOR_REGENERATION = {
    "NADPH": ("glucose dehydrogenase", "glucose", "gluconolactone"),
    "NADH":  ("formate dehydrogenase", "formate", "CO2"),
    "NAD+":  ("NADH oxidase", "O2", "H2O"),
    "SAM":   ("SAM synthetase + methionine recycling", "methionine + ATP", "SAH"),
    "ATP":   ("acetate kinase", "acetyl phosphate", "acetate"),
}

def hybrid_route_cost(route, solvent_of):
    """Cost terms a hybrid planner needs beyond step count."""
    cost = {"n_steps": len(route.steps), "n_enzymatic": 0, "interface_switches": 0,
            "cofactors": set(), "regeneration_enzymes": set()}
    prev_aqueous = None
    for step in route.steps:
        aqueous = step.kind == "enzymatic" or solvent_of(step) == "water"
        if prev_aqueous is not None and aqueous != prev_aqueous:
            cost["interface_switches"] += 1            # workup and solvent swap
        prev_aqueous = aqueous
        if step.kind == "enzymatic":
            cost["n_enzymatic"] += 1
            for cf in step.cofactors:
                cost["cofactors"].add(cf)
                if cf in COFACTOR_REGENERATION:
                    cost["regeneration_enzymes"].add(COFACTOR_REGENERATION[cf][0])
    return cost
```

## Cascade design

The highest-value biocatalytic construction: several enzymes in one pot, so intermediates are consumed as formed and no isolation is needed. Advantages compound — unstable intermediates never accumulate, unfavourable equilibria are pulled by the next step, and the whole sequence is one operation.

The design constraints are severe and are what make cascade design a distinct problem:

- **Shared conditions.** Every enzyme must be active at one pH, temperature and ionic strength. Overlapping optima rarely exist for enzymes from different sources, and an enzyme run 2 pH units from its optimum may retain 10% activity.
- **No mutual inhibition.** Enzyme A's product may inhibit enzyme B; a substrate at high concentration may inhibit the enzyme that consumes it.
- **Cofactor balance.** A cascade with an oxidation and a reduction can be *redox-neutral* — the oxidation regenerates the cofactor the reduction consumes — which removes the regeneration system entirely. This is the elegant case and is worth designing toward explicitly.
- **Flux matching.** The slowest step sets the rate; enzyme loadings must be tuned so no intermediate accumulates.

RetroBioCat was built around cascade design for exactly these reasons: its rules correspond to enzyme classes available as commercial preparations, and its output is a cascade proposal rather than a metabolic pathway.

## Where biocatalysis wins

Reactions where the enzymatic route is the one industry actually uses:

| Transformation | Enzyme class | Why |
|---|---|---|
| Ketone → chiral amine | transaminase, amine dehydrogenase, IRED | single enantiomer, no chiral auxiliary; sitagliptin's transaminase route is the canonical industrial case |
| Ketone → chiral alcohol | ketoreductase (KRED) | high ee, mild; the most widely deployed biocatalytic reaction |
| Alkene → epoxide, C–H → C–OH | P450, unspecific peroxygenase | selective oxidation at unactivated positions, which chemistry cannot target |
| Nitrile → amide/acid | nitrilase, nitrile hydratase | chemoselective, avoids strong acid or base |
| Ester/amide hydrolysis, kinetic resolution | lipase, esterase, protease | cheap, robust, tolerant of organic cosolvents |
| Selective acylation of polyols | lipase | regioselectivity no chemical method achieves |
| Reductive amination | imine reductase, reductive aminase | direct amine synthesis with stereocontrol |
| C–C bond formation | aldolase, ThDP enzymes, transketolase | stereodefined aldol products |
| Methylation | methyltransferase + SAM | selective, no alkyl halide |
| Halogenation | halogenase | regioselective aromatic halogenation |

Where it loses: anything requiring strongly non-aqueous conditions, high substrate concentration with a poorly soluble substrate, scope far from any characterized enzyme, or a timeline that does not allow enzyme discovery and engineering. An enzyme for a novel substrate is typically a six-to-eighteen-month directed-evolution campaign (Part XVI covers the design side, Ch. 201 the substrate chemistry), which is a different kind of commitment from buying a ligand.

## Protocol

1. **Run chemical and biocatalytic planners over the same target** and compare, rather than choosing a paradigm first.
2. **For every enzymatic step, check substrate similarity to the enzyme's native substrate** and report it alongside any model score.
3. **Account for cofactors and their regeneration** in the route cost, not afterwards.
4. **Count interface switches** between aqueous and organic steps, and treat each as a workup.
5. **Check thermodynamics** for reversible steps, and plan the driving force.
6. **Prefer commercially available enzyme panels** at the design stage — a kit of 24 ketoreductases screened in a week is a different proposition from expressing a candidate from a genome mining hit.
7. **Report whether a biocatalytic step was validated** or only proposed. The gap between a rule firing and an enzyme accepting a substrate is the whole difficulty, and a planner's enzymatic step is a hypothesis about an enzyme, not about chemistry.
