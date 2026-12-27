# Chapter 359 - Biocontainment

- [Escape rate is the metric](#escape-rate-is-the-metric)
- [Mechanisms and their measured performance](#mechanisms-and-their-measured-performance)
- [Why Lon protease is the lesson](#why-lon-protease-is-the-lesson)
- [Layering](#layering)
- [Intrinsic versus extrinsic](#intrinsic-versus-extrinsic)
- [What a containment claim should state](#what-a-containment-claim-should-state)

## Escape rate is the metric

A containment mechanism is characterized by one number: the frequency with which a cell escapes it, per cell per generation or per colony-forming unit. Everything else — the mechanism's elegance, its layering, the number of redundant components — is argument. The number is measurable, and a containment claim without it is not a claim.

The measurement is a plating experiment: grow a large population under permissive conditions, plate under non-permissive conditions, and count survivors. The detection limit is $1/N$ where $N$ is the number of cells plated, so a claim of "no escape detected" is a claim about $N$, and reporting $N$ is what makes the claim interpretable.

```python
import numpy as np
from scipy.stats import poisson

def escape_frequency(survivors, cells_plated, confidence=0.95):
    """Escape frequency with a confidence interval, handling zero survivors."""
    if survivors == 0:
        # one-sided upper bound: largest rate consistent with seeing zero
        upper = -np.log(1 - confidence) / cells_plated
        return dict(point_estimate=0.0, upper_bound=float(upper),
                    detection_limit=1.0 / cells_plated, cells_plated=cells_plated,
                    statement=f"<{upper:.1e} per c.f.u. at {confidence:.0%} confidence")
    f = survivors / cells_plated
    lo = poisson.ppf((1 - confidence) / 2, survivors) / cells_plated
    hi = poisson.ppf(1 - (1 - confidence) / 2, survivors) / cells_plated
    return dict(point_estimate=float(f), ci=(float(lo), float(hi)),
                cells_plated=cells_plated)

def cells_needed(target_bound, confidence=0.95):
    """Population that must be plated to bound escape below `target_bound`."""
    return int(np.ceil(-np.log(1 - confidence) / target_bound))

for bound in (1e-6, 1e-8, 1e-10, 1e-12):
    n = cells_needed(bound)
    print(f"to claim <{bound:.0e}: plate {n:.2e} c.f.u. "
          f"({n / 1e9:.1f} mL at 1e9/mL)")
```

The printed table is the practical constraint on containment claims: bounding escape below $10^{-12}$ requires plating of order $10^{12}$ cells, which is litres of dense culture, and no mechanism can be claimed tighter than the largest population anyone has tested it against. Reports of "no escape" from $10^{8}$ cells bound the frequency at about $10^{-8}$ and say nothing about $10^{-10}$.

## Mechanisms and their measured performance

| Mechanism | How it works | Reported escape frequency | Dominant escape route |
|---|---|---|---|
| Natural auxotrophy | delete a biosynthetic gene; supply the metabolite | $\sim 10^{-8}$–$10^{-9}$ per c.f.u. over 7 days | cross-feeding; scavenging from the environment; reversion |
| Kill switch (toxin–antitoxin) | a toxin expressed when a signal is absent | $10^{-6}$–$10^{-8}$ per cell per generation, design-dependent | mutation in the toxin, its promoter, or the sensor |
| Multi-layered kill switches | several independent switches | lower; the product of the individual rates if the routes are independent | a shared component (a single regulator) correlates the failures |
| Synthetic auxotrophy for a noncanonical amino acid | essential proteins redesigned to require the ncAA | undetectable in the largest assays; see below | protease loss; compensating substitutions |
| Semantic containment (recoding) | the engineered gene is mistranslated elsewhere | not well quantified | horizontal acquisition of the missing tRNA or release factor |
| Xeno nucleic acid genome | the genome cannot be replicated by wild polymerases | no organism exists to test (Ch. 347) | — |

**Synthetic auxotrophy is the best-measured mechanism.** Mandell et al. (*Nature* 2015) redesigned the cores of essential *E. coli* enzymes so that they require the noncanonical amino acid L-4,4′-biphenylalanine (bipA) to fold and function, in the recoded strain C321.ΔA where UAG encodes bipA. Six essential genes were redesigned — *adk*, *alaS*, *holB*, *metG*, *pgk* and *tyrS* — with the final escape-resistant strains combining redesigned *adk.d6* with *tyrS.d8*.

The measured results:

- *adk.d6_tyrS.d8*: no detectable escape after 24 h, undetectable growth beyond 72 h, detection limit $7.4 \times 10^{-11}$ escapees per c.f.u.
- *adk.d6_tyrS.d8_int* and *adk.d6_tyrS.d8_bipARS.d7*: undetectable escape monitored over 14 days, detection limit $2.2 \times 10^{-12}$ escapees per c.f.u.
- Triple-enzyme strains with *asd* knocked out: undetectable escape after 7 days, detection limit $6.4 \times 10^{-11}$.
- For comparison, a natural *asd* auxotroph gave a 7-day escape frequency of $8.97 \times 10^{-9}$ escapees per c.f.u.

Escape routes were identified rather than assumed: disruption of the Lon protease — a frameshift, an L611P substitution, and IS186 insertions in the *lon* promoter — with replacement of *lon* by a kanamycin resistance gene confirming it as a route; and an A70V substitution in *tyrS.d8* found in all four of one set of sequenced escapees but absent from eight others, so not the only route. No mutations were found in the ribosome, the tRNAs, or the designed amino acid positions.

Horizontal transfer was tested directly by conjugation with an *oriT*-donor library over 50 min or 12 h: conjugal escape frequency fell as the number of auxotrophies increased, and all 50-minute escapees from multi-enzyme strains carried wild-type donor DNA at all 23 assayed alleles.

Two features of that work are the methodological standard for the field. Escape routes were sequenced and then confirmed by reconstruction, rather than inferred. And horizontal acquisition was tested as its own experiment, because a containment mechanism that resists mutation can still be defeated by receiving a wild-type gene.

## Why Lon protease is the lesson

The escape route that defeated the single-enzyme designs was not a mutation in the designed protein or in the translation machinery. It was loss of a protease. A redesigned enzyme lacking bipA is misfolded, and a misfolded protein is degraded by Lon; removing Lon lets the misfolded, partially active enzyme persist at a level sufficient for growth.

The generalizable point: a containment mechanism built on "the protein does not work without X" is defeated by anything that makes a marginally working protein sufficient, and protein quality control is the obvious target because its loss is a single mutation with a large effect. Designing against this means requiring that the dependent protein be not merely impaired but non-functional without the ncAA, and testing in a quality-control-deficient background to see whether that is true.

## Layering

The arithmetic of layered containment:

```python
def layered_escape(layer_rates, independent=True, shared_component_rate=None):
    """Combined escape frequency for layered mechanisms.

    If the layers share a component (a common regulator, a common inducer,
    a common integration site), failures are correlated and the product is
    not achievable.
    """
    product = 1.0
    for r in layer_rates:
        product *= r
    if independent:
        return dict(combined=product, basis="product of independent rates")
    floor = shared_component_rate or max(layer_rates)
    return dict(combined=max(product, floor),
                basis="bounded below by the shared component's failure rate",
                shared_floor=floor)

print(layered_escape([1e-6, 1e-7, 1e-8]))
print(layered_escape([1e-6, 1e-7, 1e-8], independent=False,
                     shared_component_rate=5e-7))
```

The second line is the one that matters. Three kill switches responding to the same inducer, or regulated by the same transcription factor, or integrated at the same locus, fail together when that shared element fails, so the combined rate is bounded by the shared element rather than by the product. Published multi-layer designs that claim the product have usually not demonstrated independence, and demonstrating it means sequencing escapees from the layered strain and showing that no single mutation accounts for them.

## Intrinsic versus extrinsic

**Extrinsic containment** is physical and procedural: laboratory containment levels, filtration, inactivation of waste, personnel practice. It does not depend on the organism and it fails when a procedure fails.

**Intrinsic containment** is encoded in the organism: auxotrophy, kill switches, recoding, orthogonal chemistry. It travels with the organism and fails when the encoding mutates.

The two have complementary failure modes — a procedural failure does not cause a genetic failure, and vice versa — which is the argument for using both rather than choosing. For a deliberate environmental release (Ch. 360) extrinsic containment is unavailable by definition, so intrinsic containment carries the whole burden and its escape frequency must be bounded against the population size that will actually be released, which for an agricultural or environmental application is many orders of magnitude above what any plating assay has tested.

## What a containment claim should state

1. The mechanism, and the specific genetic change implementing it.
2. The measured escape frequency, with the population plated and the duration monitored, or the detection-limit upper bound when no escape was observed.
3. The escape routes identified by sequencing escapees, and confirmation by reconstruction.
4. The result of a horizontal-transfer challenge, since mutation is not the only route.
5. The fitness cost of the mechanism, because a costly mechanism is under selection to be lost over the deployment's duration (Ch. 356) — a containment mechanism's escape frequency measured over 14 days does not bound its escape frequency over a year.
6. The population size and duration of the intended deployment, against which (2) must be compared.

Point 5 is the one most often missing and is the connection to the previous chapters in this Part: containment mechanisms impose fitness costs, costs are selected against, and the escape frequency of a containment mechanism therefore rises over the deployment's lifetime unless the mechanism is cost-free or coupled to an essential function. Synthetic auxotrophy is strong partly because it *is* coupled to essential functions — the cell cannot discard the dependency without discarding adenylate kinase.

This chapter treats containment as a mechanism with measurable performance and identified failure modes. Whether a given escape frequency is acceptable for a given application, who decides, and under what oversight, is governance, and Part LXIII is the canonical treatment.
