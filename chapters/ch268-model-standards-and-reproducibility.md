# Chapter 268 - Model Standards and Reproducibility

- [The measured state](#the-measured-state)
- [SBML](#sbml)
- [Describing the experiment, not just the model](#describing-the-experiment-not-just-the-model)
- [Ontologies](#ontologies)
- [Repositories and execution infrastructure](#repositories-and-execution-infrastructure)
- [What to deposit](#what-to-deposit)
- [Reproducible does not mean correct](#reproducible-does-not-mean-correct)

A published model is a claim about a system. Checking it requires the equations, the parameters, the initial conditions, the simulation settings and the algorithm — and the measured rate at which published models supply all of these is poor enough that it is a methodological problem rather than a housekeeping one.

## The measured state

Tiwari et al. (*Molecular Systems Biology* 2021) attempted to reproduce **455 published ODE models** from the literature. Results:

- **233 (51%) were directly reproducible** from the published description.
- **53 more (12%) were reproduced with further effort**: 40 (9%) by manual empirical correction of the model, 13 (3%) with support from the original authors.
- **169 (37%) could not be reproduced.**
- Authors of 90 models were contacted; 27 responded.

Among the 99 non-reproducible models whose cause could be identified: **missing parameter values (52), missing initial conditions (44), inconsistent model structure (36)**, with overlaps. The remaining 70 had no identifiable cause. The authors' summary — insufficient and incorrect reporting of model content is the main reason models fail to reproduce — locates the problem in reporting, not in the science, which is why it is fixable by standards.

A follow-up analysis found that reproducible models accrue more citations, which at least aligns the incentive.

## SBML

The Systems Biology Markup Language is the exchange format for reaction-network models. Level 3 core covers compartments, species, parameters, reactions with kinetic laws, rules, events and units; the capability that matters is the **package** mechanism, which extends core without breaking core-only readers.

| Package | Adds | Used for |
|---|---|---|
| `fbc` | Flux bounds, objectives, gene-product associations | Constraint-based models (Ch. 264) |
| `qual` | Qualitative species and transitions | Boolean and multi-valued logical models (Ch. 262) |
| `comp` | Submodels, ports, replacements | Hierarchical composition |
| `multi` | Multistate, multicomponent species | The rule-based bridge (Ch. 263) |
| `distrib` | Distributions and uncertainty on values | Parameter uncertainty (Ch. 253) |
| `groups` | Named groups of elements | Pathway and subsystem annotation |
| `layout`, `render` | Diagram geometry and styling | Reproducible figures |

Two things SBML gets right that hand-rolled formats do not. **Units are explicit and composable**, so a reader can check that a rate law's units balance — the error class that no amount of code review catches reliably. And **annotation is machine-resolvable**: MIRIAM-compliant annotations attach qualified cross-references (`bqbiol:is`, `bqbiol:isVersionOf`, `bqmodel:isDerivedFrom`) with identifiers.org URIs, so a species is tied to a specific ChEBI or UniProt entry rather than to a string.

```python
import libsbml as sb

def check(code, msg):
    if code != sb.LIBSBML_OPERATION_SUCCESS:
        raise RuntimeError(f"{msg}: {sb.OperationReturnValue_toString(code)}")

doc = sb.SBMLDocument(3, 2)
m = doc.createModel()
check(m.setId("michaelis_menten"), "model id")
check(m.setTimeUnits("second"), "time units")
check(m.setSubstanceUnits("mole"), "substance units")
check(m.setExtentUnits("mole"), "extent units")

# Units declared, not implied.
for uid, parts in {
    "per_second": [(sb.UNIT_KIND_SECOND, -1, 0)],
    "mole_per_litre": [(sb.UNIT_KIND_MOLE, 1, 0), (sb.UNIT_KIND_LITRE, -1, 0)],
    "mole_per_litre_per_second": [(sb.UNIT_KIND_MOLE, 1, 0),
                                  (sb.UNIT_KIND_LITRE, -1, 0),
                                  (sb.UNIT_KIND_SECOND, -1, 0)],
}.items():
    ud = m.createUnitDefinition(); check(ud.setId(uid), uid)
    for kind, exp, scale in parts:
        u = ud.createUnit()
        u.setKind(kind); u.setExponent(exp); u.setScale(scale); u.setMultiplier(1.0)

c = m.createCompartment()
c.setId("cytosol"); c.setConstant(True); c.setSize(1.0); c.setUnits("litre")
c.setSpatialDimensions(3)
# Annotate the compartment against GO, resolvable rather than descriptive.
c.setMetaId("meta_cytosol")
cv = sb.CVTerm(sb.BIOLOGICAL_QUALIFIER)
cv.setBiologicalQualifierType(sb.BQB_IS)
cv.addResource("http://identifiers.org/go/GO:0005829")
c.addCVTerm(cv)

for sid, amount, chebi in [("S", 1e-3, "CHEBI:17234"), ("P", 0.0, "CHEBI:4167")]:
    s = m.createSpecies()
    s.setId(sid); s.setCompartment("cytosol"); s.setConstant(False)
    s.setBoundaryCondition(False); s.setHasOnlySubstanceUnits(False)
    s.setInitialConcentration(amount); s.setSubstanceUnits("mole")
    s.setMetaId(f"meta_{sid}")
    t = sb.CVTerm(sb.BIOLOGICAL_QUALIFIER)
    t.setBiologicalQualifierType(sb.BQB_IS)
    t.addResource(f"http://identifiers.org/chebi/{chebi}")
    s.addCVTerm(t)

for pid, val, unit, sbo in [("Vmax", 1e-4, "mole_per_litre_per_second", 186),
                            ("Km", 2e-4, "mole_per_litre", 27)]:
    p = m.createParameter()
    p.setId(pid); p.setValue(val); p.setConstant(True); p.setUnits(unit)
    p.setSBOTerm(sbo)                       # SBO:0000186 Vmax, SBO:0000027 Km

r = m.createReaction()
r.setId("v1"); r.setReversible(False); r.setSBOTerm(176)   # biochemical reaction
sr = r.createReactant(); sr.setSpecies("S"); sr.setStoichiometry(1.0); sr.setConstant(True)
pr = r.createProduct();  pr.setSpecies("P"); pr.setStoichiometry(1.0); pr.setConstant(True)
kl = r.createKineticLaw()
kl.setMath(sb.parseL3Formula("cytosol * Vmax * S / (Km + S)"))
kl.setSBOTerm(29)                            # Henri-Michaelis-Menten

if doc.checkConsistency():
    for i in range(doc.getNumErrors()):
        e = doc.getError(i)
        if e.getSeverity() >= sb.LIBSBML_SEV_ERROR:
            raise RuntimeError(e.getMessage())
sb.writeSBMLToFile(doc, "mm.xml")
```

`doc.checkConsistency()` includes unit consistency checking, which catches the `cytosol *` factor being absent — without it the kinetic law has units of concentration per time where SBML expects extent per time, and the model integrates to the wrong answer with no warning.

**CellML** is the alternative, with units as first-class citizens from the start and a component/connection structure that makes hierarchical assembly natural; it dominates physiological and cardiac modelling via the Physiome repository. **NeuroML** with **LEMS** covers neuronal models, where the component types need their own dimensional semantics.

## Describing the experiment, not just the model

A model file does not say how to reproduce a figure. **SED-ML** does: it declares the model, the changes applied to it (parameter overrides, a knockout), the simulation (type, time course or steady state, start and end, number of points), the algorithm as a **KiSAO** term, the tasks (possibly repeated over a parameter scan), the data generators (post-processing of raw outputs) and the outputs (plots and reports).

```text
<sedML xmlns="http://sed-ml.org/sed-ml/level1/version4" level="1" version="4">
  <listOfModels>
    <model id="wt" language="urn:sedml:language:sbml" source="mm.xml"/>
    <model id="low_km" language="urn:sedml:language:sbml" source="#wt">
      <listOfChanges>
        <changeAttribute target="/sbml:sbml/sbml:model/sbml:listOfParameters/
                                 sbml:parameter[@id='Km']/@value" newValue="2e-5"/>
      </listOfChanges>
    </model>
  </listOfModels>
  <listOfSimulations>
    <uniformTimeCourse id="tc" initialTime="0" outputStartTime="0"
                       outputEndTime="100" numberOfSteps="500">
      <algorithm kisaoID="KISAO:0000560">            <!-- LSODA with fixed settings -->
        <listOfAlgorithmParameters>
          <algorithmParameter kisaoID="KISAO:0000209" value="1e-9"/>  <!-- rtol -->
          <algorithmParameter kisaoID="KISAO:0000211" value="1e-12"/> <!-- atol -->
        </listOfAlgorithmParameters>
      </algorithm>
    </uniformTimeCourse>
  </listOfSimulations>
  <listOfTasks>
    <task id="t_wt" modelReference="wt" simulationReference="tc"/>
    <task id="t_low" modelReference="low_km" simulationReference="tc"/>
  </listOfTasks>
</sedML>
```

The KiSAO identifier plus its algorithm parameters is the part most often missing from a methods section, and it is not optional: a stiff model integrated with different tolerances gives different trajectories, and a stochastic model's statistics depend on the algorithm (exact SSA versus tau-leaping, Ch. 250).

A **COMBINE archive** (`.omex`) bundles the model, the SED-ML, any data files and a manifest declaring each entry's format and which is the master. One file, one `unzip`, one command to rerun. This is the deposition unit to aim for.

## Ontologies

- **SBO** (Systems Biology Ontology) classifies model elements by role: this parameter is a Michaelis constant, this reaction is a Henri–Michaelis–Menten rate law, this species is a macromolecule. It makes a model's semantics machine-readable, which is what allows automated conversion between formalisms and automated detection of a rate law used with the wrong parameter type.
- **KiSAO** classifies algorithms, with a hierarchy that lets a tool substitute a compatible algorithm when the exact one is unavailable, and record what it actually used.
- **TEDDY** classifies dynamic behaviours (bistability, oscillation, adaptation), so that a model's claimed behaviour is a term rather than a sentence.
- **MIRIAM** specifies the minimum annotation for a model to be reusable, and the identifiers.org resolution scheme that makes the cross-references work.

**SBGN** standardizes the diagram, with three languages — process description, entity relationship and activity flow — so that a figure is unambiguous about whether an arrow means a reaction, an influence or a flow.

## Repositories and execution infrastructure

**BioModels** holds curated and non-curated branches. Curation means a curator reproduced a figure from the publication using the deposited model, which is the only guarantee in this area that is backed by work rather than by declaration. Deposit into the curated branch, which requires the SED-ML.

**BioSimulators** addresses the next problem: a SED-ML file names an algorithm, and the reader needs a tool that implements it. BioSimulators is a registry of containerized simulation tools, each with a standard command-line interface (COMBINE archive in, outputs directory out) and a machine-readable declaration of its capabilities — which model formats, which SED-ML features, which KiSAO algorithms with which parameters. From that declaration a service can *recommend* a simulator given a model and a requested algorithm, and the containerization means a reader runs the same tool version the author did.

This is the piece that converts standards from a documentation convention into an executable one: with a COMBINE archive and a BioSimulators container, reproduction is one command, and the measured 37% failure rate becomes measurable per-model rather than discovered by hand.

## What to deposit

For a kinetic or logical model supporting a published claim:

1. The model in SBML (with the relevant package) or CellML, unit-consistent and passing validation.
2. MIRIAM annotations on species, compartments and reactions, with resolvable identifiers; SBO terms on parameters and rate laws.
3. All parameter values **and all initial conditions** — the two commonest omissions, accounting for 52 and 44 of the identified failures above.
4. SED-ML for each figure, with KiSAO algorithm and tolerances.
5. A COMBINE archive bundling the above plus the experimental data used for fitting.
6. If parameters were estimated: the PEtab problem, the optimization settings, and the profile likelihoods (Ch. 253).
7. Provenance for every fixed parameter: source database, entry, organism, and assay conditions.
8. A statement of the model's validity domain — the conditions and parameter ranges over which it was checked.

Items 3 and 4 alone would have moved most of the 169 irreproducible models above into the reproducible set. Nothing here is technically difficult; the barrier is that it is done at submission rather than during development, when the information is still available.

## Reproducible does not mean correct

A model that reruns to the published figure is reproducible. Whether it is right is a separate question answered by Ch. 253: identifiability of the parameters interpreted, prediction bands on the predictions, and validation against a held-out perturbation. The 51% directly reproducible figure is a floor on quality, not a measure of it — a model can reproduce its figure exactly and still be unidentifiable, overfitted, and wrong about the mechanism. Standards make the claim checkable; they do not make it true.
