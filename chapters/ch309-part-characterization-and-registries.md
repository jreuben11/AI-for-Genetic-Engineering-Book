# Chapter 309 - Part Characterization and Registries

- [What a part datasheet has to contain](#what-a-part-datasheet-has-to-contain)
- [Relative promoter units](#relative-promoter-units)
- [Absolute units and what calibration actually buys](#absolute-units-and-what-calibration-actually-buys)
- [Computing RPU and MEFL from raw plate-reader data](#computing-rpu-and-mefl-from-raw-plate-reader-data)
- [The iGEM Registry and its data quality](#the-igem-registry-and-its-data-quality)
- [SBOL and design-data exchange](#sbol-and-design-data-exchange)
- [Interlaboratory reproducibility as a design constraint](#interlaboratory-reproducibility-as-a-design-constraint)

## What a part datasheet has to contain

A part is usable in design automation only if its behaviour is expressed in units another laboratory can reproduce and another tool can compose. Arbitrary fluorescence units satisfy neither condition: they depend on instrument gain, filter set, optical path, cell density estimate and growth phase. The minimum datasheet for a transcriptional part is therefore a transfer function in calibrated units, plus the conditions under which it was measured.

For a repressor-based inverter, that is:

$$y = y_{\min} + \frac{y_{\max} - y_{\min}}{1 + (x/K)^n}$$

with $x, y$ in **relative promoter units (RPU)**, $K$ the input at half-maximal output, $n$ the effective cooperativity, together with the host strain, plasmid backbone and copy number, medium, temperature, growth phase at measurement, and the identity of the RPU reference standard. Cello's user constraints files (Ch. 310) encode exactly this, with the Hill parameters stored as named values that a shared function definition points at, so one functional form is reused across a library.

## Relative promoter units

RPU normalizes a promoter's output against a reference promoter measured in the same cells, same instrument, same run:

$$\text{RPU} = \frac{(\text{d}F/\text{d}t)_{\text{test}} / \text{OD}}{(\text{d}F/\text{d}t)_{\text{ref}} / \text{OD}}$$

evaluated during balanced exponential growth, where $F$ is total culture fluorescence. The ratio cancels instrument gain, reporter maturation and translation efficiency *provided* the test and reference constructs share RBS, coding sequence, backbone and growth state. Every one of those provisos is a place where RPU values diverge between laboratories, and the reference promoter itself differs between libraries, so an RPU figure is comparable only inside the library that defined it. Cello's documentation states this explicitly: the unit's realization varies by library and host.

## Absolute units and what calibration actually buys

Calibration converts instrument-specific signal to a physical quantity using a calibrant of known concentration.

| Measurement | Calibrant | Absolute unit |
|---|---|---|
| Optical density | colloidal silica (LUDOX HS-30, HS-40, CL-X) against water | particle-equivalent OD, then estimated cell count |
| Plate-reader GFP | fluorescein (sodium salt) dilution series | molecules of equivalent fluorescein (MEFL) |
| Flow-cytometry GFP | SpheroTech RCP-30-5A rainbow particles | MEFL per cell |
| Cell count from OD | microsphere particle calibrant | particles, cross-checked against CFU |

The iGEM interlaboratory studies are the largest body of evidence on what this is worth. Across the 2016–2018 studies (Beal et al., *PLoS ONE* 2021, comparative analysis of the three studies; calibration protocols in Beal et al., *PLoS ONE* 2018 and Beal et al., *Commun. Biol.* 2020) (65 bulk-fluorescence data sets in 2016 of which 36 met retrospective criteria, 188 accepted plate-reader sets in 2017, 244 in 2018), the comparative analysis reports: fluorescein calibration residuals within 1.2-fold for 96.9%, 97.9% and 98.0% of sets in the three years; replicate precision at $\mathrm{CV} \le 0.1$ for 72.2%, 84.6% and 76.9%; a geometric mean of geometric standard deviations of **2.04-fold** for plate-reader MEFL/OD across nine conditions, falling to **1.52-fold** for MEFL/cell across four year-and-modality conditions. Plate-reader results from 2017 and 2018 differ by a geometric mean ratio of 1.51-fold. The 2016 plate-reader values sit 28.9-fold above the others, attributed to fluorescein calibrant preparation.

Two conclusions follow. Calibration to MEFL/cell brings independent laboratories and independent measurement modalities into agreement within roughly 1.5-fold. That is good enough to compose gates whose logic levels differ by an order of magnitude, and not good enough to predict a composite's quantitative output. A single systematic error in calibrant preparation can shift a whole year's data by more than an order of magnitude without any individual laboratory noticing, which is the argument for distributing calibrants centrally rather than asking each laboratory to prepare them.

## Computing RPU and MEFL from raw plate-reader data

```python
import numpy as np
from scipy.stats import linregress

def fluorescein_calibration(concentrations_uM, au_blanked, volume_uL=100.0):
    """Return MEFL per arbitrary fluorescence unit.

    concentrations_uM : serial-dilution concentrations of fluorescein
    au_blanked        : media-blanked plate-reader readings for those wells
    """
    AVOGADRO = 6.02214076e23
    molecules = concentrations_uM * 1e-6 * (volume_uL * 1e-6) * AVOGADRO
    fit = linregress(au_blanked, molecules)
    if fit.rvalue ** 2 < 0.98:
        raise ValueError(f"calibration curve non-linear, R^2={fit.rvalue**2:.3f}")
    return fit.slope                     # MEFL per AU

def growth_rate_window(time_h, od, min_points=4):
    """Index window of maximal exponential fit quality on log(OD)."""
    best, best_r2 = None, -np.inf
    log_od = np.log(od)
    for i in range(len(time_h) - min_points):
        for j in range(i + min_points, len(time_h) + 1):
            f = linregress(time_h[i:j], log_od[i:j])
            if f.rvalue ** 2 > best_r2 and f.slope > 0:
                best, best_r2 = (i, j), f.rvalue ** 2
    return best

def rpu(time_h, od_test, au_test, od_ref, au_ref, od_blank_au, mefl_per_au):
    """Relative promoter units from paired test and reference time courses."""
    i, j = growth_rate_window(time_h, od_test)
    def synthesis_rate(od, au):
        mefl = (au - od_blank_au) * mefl_per_au
        slope = linregress(time_h[i:j], mefl[i:j]).slope       # MEFL / h
        return slope / np.mean(od[i:j])                        # MEFL / h / OD
    test = synthesis_rate(od_test, au_test)
    ref = synthesis_rate(od_ref, au_ref)
    return test / ref, test
```

The `growth_rate_window` step matters more than it looks: RPU computed over a window that includes entry into stationary phase is biased low for strong promoters and high for weak ones, because reporter synthesis and dilution decouple at different points. Reporting the window alongside the value is part of the datasheet.

## The iGEM Registry and its data quality

The Registry of Standard Biological Parts holds tens of thousands of submitted parts in BioBrick and related assembly standards. It is the largest public parts collection and the least reliable. The structural reasons:

- **Submission is not gated on characterization.** A large fraction of entries have a sequence and a description but no quantitative measurement in any unit.
- **Sequence drift.** Deposited sequences have historically disagreed with the physical DNA in the distribution kit; re-sequencing campaigns find mismatches, truncations and point mutations in a non-trivial minority of wells.
- **No common reference.** Characterization data, where present, is in arbitrary units from whichever instrument the submitting team had, usually without calibrant.
- **No context annotation.** The host, backbone and growth condition are often absent, which makes the number unusable even when it is correct.

The practical rule is to treat the Registry as a sequence source and a design-idea source rather than as a parameter source, and to re-characterize any part before compiling against it. Curated subsets exist and are the ones that appear in design tools: the Voigt laboratory's repressor libraries, the Marionette sensor collection, the MoClo and CIDAR part kits, and the yeast and *Bacteroides* libraries distributed with Cello 2.0 (Jones et al., *Nat. Protoc.* 2022). Each of these is internally calibrated against a single reference in a single host, which is what makes them composable at all.

## SBOL and design-data exchange

The Synthetic Biology Open Language is the interchange format for designs. SBOL 1 described sequences and their hierarchical composition; SBOL 2 added function (interactions between components, module definitions) and provenance; SBOL 3 restructured the data model around an RDF graph with explicit `Component`/`SubComponent` relations, separated sequence features from subcomponents, and dropped the SBOL 2 distinction between `ComponentDefinition` and `ModuleDefinition` in favour of a uniform `Component` carrying both structure and interactions.

```python
import sbol3

sbol3.set_namespace("https://example.org/parts")
doc = sbol3.Document()

p_tac = sbol3.Component("pTac", sbol3.SBO_DNA, roles=[sbol3.SO_PROMOTER])
p_tac.sequences = [sbol3.Sequence("pTac_seq", elements="ttgacaattaatcatcggctcgtataatg",
                                  encoding=sbol3.IUPAC_DNA_ENCODING).identity]
rbs = sbol3.Component("B0034", sbol3.SBO_DNA, roles=[sbol3.SO_RBS])
cds = sbol3.Component("srpR", sbol3.SBO_DNA, roles=[sbol3.SO_CDS])
term = sbol3.Component("L3S2P21", sbol3.SBO_DNA, roles=[sbol3.SO_TERMINATOR])

device = sbol3.Component("SrpR_inverter", sbol3.SBO_DNA,
                         roles=[sbol3.SO["0000804"]])          # engineered region
subs = [sbol3.SubComponent(c) for c in (p_tac, rbs, cds, term)]
device.features = subs
device.constraints = [
    sbol3.Constraint(sbol3.SBOL_PRECEDES, subs[i], subs[i + 1])
    for i in range(len(subs) - 1)
]

# Attach a measured transfer function as typed measures on the device.
for name, value, unit in [("ymin", 0.003, "RPU"), ("ymax", 2.1, "RPU"),
                          ("K", 0.19, "RPU"), ("n", 1.9, "dimensionless")]:
    device.measures.append(sbol3.Measure(value, f"https://example.org/unit/{unit}", name=name))

doc.add([p_tac, rbs, cds, term, device])
doc.write("srpR_inverter.nt", sbol3.SORTED_NTRIPLES)
```

Two honest limits. First, SBOL expresses *what a design is*, not *how it behaves*: quantitative models live in attached SBML or in tool-specific files (Cello's JSON UCFs), and the link between a design and its characterization data is by reference, not by construction. The `Measure` mechanism shown above carries numbers but not the measurement context that makes them interpretable. Second, round-tripping a design through independent tools loses information: ordering constraints, placement rules and library-specific annotations are frequently dropped, so a design exported from one tool and re-imported into another is often structurally correct and functionally incomplete.

SynBioHub is the reference repository implementation, serving SBOL over HTTP with SPARQL query and holding the Registry's contents alongside curated collections. Querying it directly is usually the fastest way to resolve a part identifier to a sequence with provenance:

```python
import requests

SPARQL = """
PREFIX sbol: <http://sbols.org/v2#>
SELECT ?part ?seq WHERE {
  ?part a sbol:ComponentDefinition ;
        sbol:role <http://identifiers.org/so/SO:0000167> ;   # promoter
        sbol:sequence ?s .
  ?s sbol:elements ?seq .
} LIMIT 20
"""
r = requests.post("https://synbiohub.org/sparql",
                  data={"query": SPARQL},
                  headers={"Accept": "application/json"}, timeout=60)
rows = r.json()["results"]["bindings"]
```

## Interlaboratory reproducibility as a design constraint

The 1.5-fold agreement figure is the field's effective measurement floor for cross-laboratory part data, and it sets what design automation can promise. A compiler that selects gates by signal matching needs the ON and OFF levels of adjacent layers to be separated by more than the measurement uncertainty, which in practice means it needs at least a 4- to 10-fold separation to produce circuits that work on first build. Libraries are curated to provide that margin, which is why usable repressor libraries contain tens rather than thousands of gates: most candidate repressors have transfer functions too shallow, too weak or too overlapping to be distinguishable after the measurement error is accounted for.
