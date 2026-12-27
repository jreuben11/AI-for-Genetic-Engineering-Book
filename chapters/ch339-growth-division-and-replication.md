# Chapter 339 - Growth, Division, and Replication

- [What a cell cycle requires](#what-a-cell-cycle-requires)
- [The reference result](#the-reference-result)
- [Segregation is the binding constraint](#segregation-is-the-binding-constraint)
- [Division mechanisms](#division-mechanisms)
- [Replication](#replication)
- [Selection and population dynamics](#selection-and-population-dynamics)
- [The distance remaining](#the-distance-remaining)

## What a cell cycle requires

A complete cycle needs four things to happen in a coordinated way: the compartment grows, the genome is copied, the compartment divides, and each daughter receives a functional copy of the genome. The fourth is the one most often omitted from claims of a synthetic cell cycle, and it is the one that determines whether the cycle can be iterated.

## The reference result

A chemically defined synthetic cell capable of growth and replication has been demonstrated with a complete cell cycle (bioRxiv 10.64898/2026.07.01.735724). The construction and its measured performance:

**Composition.** A lipid liposome encapsulating a multi-plasmid genome totalling ~90 kbp — seven plasmids encoding GFP, α-hemolysin (αHL), three lipid-related constructs, a replication plasmid and T7 RNA polymerase — together with the PURE system, which the authors use specifically because its component concentrations are known. Encoded genes include translation-factor genes, Phi29 DNA polymerase, His-tagged αHL, T7 RNA polymerase and a GFP reporter, plus generation-counter oligonucleotides. Earlier feeding experiments used whole-cell TXTL extract, which is not chemically defined; the defined claim rests on PURE.

**Growth and feeding.** αHL expressed inside the cell carries a His tag and binds Ni-NTA lipids presented on externally supplied feeder liposomes. Binding triggers membrane fusion, which grows the membrane and mixes the lumens, delivering fresh RNA polymerase, Phi29 and PURE components along with membrane. Feeding is therefore genetically encoded on the recipient's side and supplied on the donor's side.

**Replication.** Phi29 DNA polymerase performs rolling-circle amplification of the plasmids.

**Division.** Two mechanisms were used. Most cycle experiments divided the cells mechanically, by extrusion through a membrane filter. A genetically encoded route used tagged αHL displayed on the surface, which binds externally added streptavidin and a linker; protein crowding at the membrane generates curvature and drives division with no cytoskeleton. Encoded division was shown for one cycle on bead-immobilized cells, and combined growth and division in one bead-based experiment.

**Selection.** A stronger αHL promoter variant (T7Max) was introduced artificially. T7Max cells grew more and produced more daughters. Over five generations the GFP-carrying fraction rose from 50% to 58% in the T7Max population and fell to 34% in the T7 population; sequencing showed T7Max rising from 50% to 61%, and from 10% to 38% when seeded as a minority. Under limiting feeder liposomes (0.1×), GFP-marked fast growers reached 70% of the population against 29% for slow growers. A fitness cost of GFP expression was also measured.

**Iteration.** Five generations of the full cycle with mechanical division, with the generation counter detected in cells fed at every generation. After five generations, single-cell analysis found about 30% of cells contained all seven plasmids.

**What the authors state is not achieved.** Complete metabolic independence — the cells have very limited metabolism and cannot make ribosomes, which they say will require a larger genome. A functional cytoskeleton or DNA segregation mechanism — plasmid inheritance is incomplete, with only ~30% of daughters carrying the full genome. Fully genetically encoded division — division required externally added streptavidin and linker, at lower yield than mechanical division. Spontaneous mutation and true Darwinian evolution — the beneficial variant was introduced artificially. Self-sustaining operation — the cell requires external intervention. And capability comparable to living minimal cells.

That list is the honest state of the art, and it is more informative than the headline: the cycle is complete in the sense that every stage occurs, and it is not autonomous in the sense that several stages are driven from outside.

## Segregation is the binding constraint

With no segregation mechanism, each plasmid partitions independently, so the probability a daughter receives all $k$ distinct plasmids falls off sharply.

```python
import numpy as np
from math import comb

def inheritance_probability(copies_per_plasmid, n_plasmids, n_daughters=2):
    """Random partitioning: probability one daughter gets >=1 of every plasmid.

    Each copy goes to a daughter independently with probability 1/n_daughters.
    """
    p_miss_one = (1.0 / n_daughters) ** 0  # placeholder for clarity
    # probability a given plasmid is absent from a given daughter
    p_absent = (1.0 - 1.0 / n_daughters) ** copies_per_plasmid
    p_complete = (1.0 - p_absent) ** n_plasmids
    return dict(p_plasmid_absent=float(p_absent),
                p_daughter_complete=float(p_complete),
                expected_complete_daughters=float(n_daughters * p_complete))

def copies_needed(n_plasmids, target_complete=0.9, n_daughters=2):
    """Copies per plasmid required for a target completeness probability."""
    c = 1
    while c < 500:
        if inheritance_probability(c, n_plasmids, n_daughters)["p_daughter_complete"] \
                >= target_complete:
            return c
        c += 1
    return None

for k in (1, 3, 7, 15):
    print(f"{k:2d} plasmids: need {copies_needed(k)} copies each for 90% complete "
          f"daughters; at 5 copies -> "
          f"{inheritance_probability(5, k)['p_daughter_complete']:.3f}")

def generations_to_loss(copies, n_plasmids, generations=10):
    """Fraction of lineages still carrying the full genome after n generations."""
    p = inheritance_probability(copies, n_plasmids)["p_daughter_complete"]
    return [p ** g for g in range(1, generations + 1)]
```

The structure this exposes: random partitioning at modest copy number loses a multi-plasmid genome within a few generations, and the only remedies are high copy number (which costs expression capacity and makes replication the bottleneck), consolidation onto fewer replicons (which is why a single chromosome is the architecture evolution settled on), or an active segregation system. Bacterial plasmid partition systems (ParABS, ParMRC) are the candidates for an encoded solution: a centromere-like site, a motor and an adaptor, which move copies to opposite poles before division. Reconstituting one inside a vesicle has not been achieved as part of a working cycle, and it is the single addition that would convert the five-generation result above into an indefinitely propagating line.

## Division mechanisms

| Mechanism | Encoded? | Yield | Controllability | Notes |
|---|---|---|---|---|
| Mechanical extrusion | no | high | external | the workhorse; a laboratory operation, not a cell function |
| Osmotic shock / deflation | no | moderate | external | drives budding by volume loss |
| Protein crowding at the membrane | partly | lower | partly encoded | surface-displayed tags plus external crosslinker generate curvature |
| Lipid composition shift | yes in principle | low | encoded | changing the lipid ratio alters spontaneous curvature |
| FtsZ ring reconstitution | yes | low | encoded | FtsZ constricts in vesicles but full scission is unreliable |
| ESCRT-III | yes | low | encoded | performs the correct topology of scission; reconstitution is partial |
| Dynamin-family scission | yes | low | encoded | GTP-driven; demonstrated on membrane tubes |

Scission is topologically distinct from constriction, and that is why the encoded mechanisms stall: FtsZ constricts a vesicle to a narrow neck and the neck often fails to separate, because the final membrane fission step requires either high local curvature stress or a dedicated fission machine. ESCRT-III and dynamin are the machines that do this in cells, which is why they are the targets, and they are multi-component systems that must be assembled in the right stoichiometry inside the compartment.

## Replication

**Phi29 rolling-circle.** A single polymerase with strong strand-displacement activity amplifies a circular template, requires few accessory factors, and works in PURE. Its limitation is that it produces concatamers rather than monomers, so resolution to unit-length circles requires an additional activity, and its processivity on long templates is limited.

**Reconstituted replisome.** The full *E. coli* machinery — DnaA, DnaB/DnaC, DnaG, Pol III holoenzyme, SSB, gyrase, ligase, Pol I — reconstituted from purified components replicates an oriC plasmid, with the advantage that initiation is controlled and the product is a unit-length circle. The cost is more than a dozen purified components, which must be either supplied or encoded; encoding them all is beyond current expression capacity inside a vesicle.

**Self-encoded replication.** The requirement for autonomy: the polymerase gene is on the template it replicates. This closes the loop, and it is where the coupling to expression capacity becomes binding — a cell must make enough polymerase to replicate the DNA that encodes the polymerase, inside a compartment whose total protein synthesis is limited by its PURE content.

## Selection and population dynamics

A compartment population under limited resource is a selectable system, and this is the capability that makes synthetic cells more than a demonstration.

Functional selection in populations of synthetic cells with minimal metabolism has been demonstrated (bioRxiv 10.1101/2025.08.25.672132), using the compartment as a vessel for Darwinian experiments: the compartment links a genotype to the phenotype it produces, and limiting a resource makes that phenotype consequential. Controlled exchange of protein and nucleic acid signals between synthetic minimal cells (bioRxiv 10.1101/2022.01.03.474826) adds the communication dimension, so populations can be made interdependent rather than merely competitive.

What the selection experiments to date establish and do not establish: that a fitness difference introduced by the experimenter is amplified over generations by differential growth and division, with measured enrichment; and not that the variation arises spontaneously, which is the missing half of Darwinian evolution. The distinction matters because the criterion for claiming a synthetic cell is usually stated as open-ended evolution, and selection on designed variants is the easier half of it.

## The distance remaining

Ordered by what each would unblock:

1. **Segregation.** Without it, no multi-replicon genome propagates. This bounds every other capability, because capability requires genes and genes require replicons.
2. **Encoded, high-yield division.** Without it, the cycle needs a pipette once per generation, so the system cannot run unattended and cannot be selected over many generations.
3. **Ribosome synthesis.** Without it, the cell consumes its inherited translation capacity and dilutes it to nothing. This is the hardest: assembling a ribosome requires ~50 proteins, three rRNAs, and ~20 assembly factors and modification enzymes, and in vitro ribosome assembly from components remains inefficient.
4. **Spontaneous variation.** Without it, there is no evolution, only selection. A replication system with a tunable error rate supplies it, and Phi29's high fidelity means the current systems would need mutagenesis added deliberately.

Items 1 and 2 are engineering problems with identified candidate solutions. Item 3 is the one that separates a synthetic cell from a living one, and it is why the authors of the five-generation result say a larger genome will be required: a cell that cannot make ribosomes is running on a finite inheritance.
