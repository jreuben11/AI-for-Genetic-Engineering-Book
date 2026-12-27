# Chapter 341 - The SynCell Roadmap

- [The organized programmes](#the-organized-programmes)
- [The standing assessment](#the-standing-assessment)
- [Criteria for claiming a synthetic cell](#criteria-for-claiming-a-synthetic-cell)
- [Where the effort is going](#where-the-effort-is-going)
- [Why it is worth doing](#why-it-is-worth-doing)

## The organized programmes

Synthetic cell construction is pursued by named, funded consortia rather than by isolated laboratories, because the component list exceeds what one group can build.

| Programme | Base | Emphasis |
|---|---|---|
| Build-a-Cell | international, US-centred open network | community coordination, standards, open protocols |
| BaSyC (Building a Synthetic Cell) | Netherlands | growing and dividing cell; division machinery, energy, DNA replication |
| MaxSynBio | Max Planck Society, Germany | modular bottom-up construction, membrane modules, compartments |
| SynCell / FET-class European efforts | Europe | cross-programme coordination and infrastructure |
| Fabricell | France | microfluidic fabrication and artificial cell physics |
| JCVI minimal cell programme | US | top-down minimization and whole-cell modelling (Ch. 340) |
| National biofoundries (Agile BioFoundry, London Biofoundry, and peers) | multiple | automated design-build-test infrastructure that these programmes use |

The community perspective "Building a Synthetic Cell Together" (*Nat. Commun.* 2025) is the field's own statement of coordination needs: shared standards, shared parts, and agreement on what counts as progress. The organizational argument is straightforward — the modules (compartment, expression, energy, growth, division, replication, segregation) are each a multi-year effort, and integration is a distinct effort again, so the only way the programme completes is if modules built in different laboratories compose.

Module composition is the same problem Ch. 308 identifies at the part level, one level up. A division module characterized in one laboratory's vesicle formulation, at one lipid composition, with one buffer, is not guaranteed to work inside another laboratory's expression module. The standards the consortia argue for — common lipid formulations, common buffer, common reporter, common vesicle size distribution — exist to make module characterization transferable, which is the same remedy that calibration provides for parts (Ch. 309).

## The standing assessment

The field's own evaluation is that it remains far from the initial conditions needed to boot a bottom-up synthetic cell. That phrasing is deliberate and worth unpacking, because it is stronger than saying the cell has not been built.

"Initial conditions" means the starting state: the set of molecules that must be in the compartment at $t=0$ for the system to proceed without further intervention. For a living cell this is the content of a newborn daughter — a genome, a full complement of ribosomes and translation factors, a membrane, a metabolic enzyme set, and the energy currency to start. The bottom-up programme can supply a genome, expression machinery, a membrane and energy, and it cannot supply a system that *regenerates* those from the genome. The assessment is therefore not that a capability is missing but that the closure condition is missing: nothing built so far produces more of its own machinery than it consumes.

Measured against the reference growth-and-division result (Ch. 339), the specific absences are the ones its authors enumerate: no ribosome synthesis, no segregation, division dependent on externally added reagents, and no spontaneous variation. Each is a term in the closure condition.

## Criteria for claiming a synthetic cell

Because "synthetic cell" is claimed for systems of very different completeness, defensible criteria matter. A usable set, ordered so that each presupposes the previous:

1. **Compartmentalized expression.** A bounded compartment expresses an encapsulated genome. Routine (Ch. 338).
2. **Genome replication.** The genome is copied inside the compartment, by machinery the genome encodes. Demonstrated with Phi29; the polymerase gene being on the replicated template is the stricter form.
3. **Compartment growth.** Membrane area increases, by a mechanism the genome drives. Demonstrated by fusion-based feeding and by encoded lipid synthesis.
4. **Division.** The compartment separates into two, by a mechanism the genome drives, without external reagent addition. Partially demonstrated; the encoded routes have low yield.
5. **Inheritance.** Both daughters receive a complete, functional genome, reliably. Not demonstrated; ~30% completeness after five generations is the reported figure.
6. **Sustained propagation.** The cycle iterates indefinitely without intervention and without dilution of inherited machinery. Not demonstrated; blocked by (5) and by the absence of ribosome synthesis.
7. **Heritable variation and selection.** Variation arises spontaneously, is heritable, and is acted on by selection. Selection on designed variants is demonstrated; spontaneous variation is not.
8. **Open-ended evolution.** The population explores phenotypes not designed in. Not demonstrated.

Three disciplines make these criteria usable rather than rhetorical.

**State which criterion is met, not which word applies.** "A synthetic cell that grows and divides" is ambiguous between criteria 3–4 and criterion 6. Reporting the criterion number, the number of iterated generations, and what was added externally at each one settles it.

**Separate encoded from supplied.** For every function, say whether the genome encodes it or the experimenter supplies it. A function performed by an externally added protein is not a function of the cell. The fusion-feeding architecture is the instructive case: the recipient encodes the binding element, the donor vesicles and their cargo are supplied, so growth is half encoded.

**Report inheritance, not only division.** A division event that produces one functional and one non-functional daughter has halved the population of functional cells. The quantity that determines whether a cycle can iterate is the fraction of daughters that are complete, and it compounds geometrically (Ch. 339).

```python
def syncell_capability_audit(claims):
    """Score a reported system against the eight criteria.

    claims: dict with booleans and measured values, e.g.
      {'expression': True, 'replication_encoded': True,
       'growth_encoded': 'partial', 'division_encoded': 'partial',
       'daughter_completeness': 0.30, 'generations_iterated': 5,
       'external_additions': ['feeder liposomes', 'streptavidin', 'linker'],
       'spontaneous_variation': False}
    """
    level = 0
    notes = []
    if claims.get("expression"):
        level = 1
    if level == 1 and claims.get("replication_encoded"):
        level = 2
    if level == 2 and claims.get("growth_encoded") in (True, "partial"):
        level = 3
        if claims["growth_encoded"] == "partial":
            notes.append("growth partly supplied externally")
    if level == 3 and claims.get("division_encoded") is True:
        level = 4
    elif level == 3 and claims.get("division_encoded") == "partial":
        notes.append("division requires external reagent; criterion 4 not met")
    comp = claims.get("daughter_completeness")
    if comp is not None and comp >= 0.95 and level >= 4:
        level = 5
    elif comp is not None:
        notes.append(f"inheritance incomplete: {comp:.0%} of daughters complete")
        g = claims.get("generations_iterated", 1)
        notes.append(f"at that rate, complete lineages after {g} generations: "
                     f"{comp ** g:.1e}")
    if not claims.get("spontaneous_variation", False):
        notes.append("variation designed, not spontaneous; criteria 7-8 not met")
    return dict(highest_criterion_met=level,
                external_additions=claims.get("external_additions", []),
                caveats=notes)

print(syncell_capability_audit({
    "expression": True, "replication_encoded": True,
    "growth_encoded": "partial", "division_encoded": "partial",
    "daughter_completeness": 0.30, "generations_iterated": 5,
    "external_additions": ["feeder liposomes", "streptavidin", "linker",
                           "mechanical extrusion"],
    "spontaneous_variation": False,
}))
```

Running the audit on the current best result returns criterion 3 with four external additions and a complete-lineage fraction after five generations of order $10^{-3}$. That is a substantial achievement and it is not a cell, and the audit's value is that it says both without requiring a judgement about the word.

## Where the effort is going

The modules receiving concentrated effort, and the specific gap each addresses:

- **Division.** Reconstituting ESCRT-III or dynamin-family scission, or engineering a crowding-based mechanism that needs no external crosslinker. Addresses criterion 4.
- **Segregation.** Reconstituting ParABS or an equivalent, or consolidating the genome onto a single replicon. Addresses criterion 5, which bounds everything above it.
- **Ribosome synthesis.** In vitro ribosome assembly (iSAT-class approaches) coupled to expression, so that translation capacity is regenerated rather than inherited. Addresses criterion 6 and is the hardest item.
- **Energy autonomy.** Light-driven or substrate-level ATP generation coupled to expression, with enough flux to support translation rather than only to demonstrate the module (Ch. 338).
- **Metabolic coupling.** Making metabolic state control expression rather than merely power it, so the cell responds to resource scarcity (bioRxiv 10.64898/2026.07.01.735941).
- **Spatial organization.** Condensate organelles and cytoskeletal analogues, which also supply the positioning that segregation and division require (Ch. 327).
- **Communication and populations.** Signal exchange between compartments, which reduces expression noise relative to isolated vesicles (bioRxiv 10.64898/2026.09.24.754039) and makes consortium behaviour available at this scale (Ch. 353).

What the list shows is that the remaining work is not one breakthrough. Segregation, division and ribosome synthesis are three independent multi-year problems, each with identified candidate solutions and none solved, and the closure condition requires all three plus their integration — which is the content of the assessment that the field is far from the initial conditions rather than close to the finish.

## Why it is worth doing

Three returns that do not depend on completing the programme.

**A complete parts list for life.** Every function reconstituted is a function understood mechanistically rather than genetically, and the gap between the bottom-up list and syn3A's 149 unknown-function genes (Ch. 340) is a map of what remains unexplained.

**Chassis with no evolutionary legacy.** A constructed compartment has no stress responses, no horizontal gene transfer, no transposons and no growth-rate coupling, so it has none of the context dependence that defeats circuit engineering in living hosts (Ch. 308, Ch. 313). A circuit in a synthetic cell behaves as designed because there is nothing else in the cell. This is the most immediately exploitable return, and it is already realized in cell-free prototyping (Ch. 336).

**Containment by construction.** A system that cannot reproduce without supplied components cannot escape, which is a stronger containment argument than any engineered kill switch (Ch. 359). That property is a consequence of the capability gaps above, so it holds exactly as long as the programme is incomplete — a point Ch. 360 takes up.
