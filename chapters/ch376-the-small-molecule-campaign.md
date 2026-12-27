# Chapter 376 - The Small-Molecule Campaign

- [Stage gates](#stage-gates)
- [The target product profile](#the-target-product-profile)
- [The cascade](#the-cascade)
- [Where each Track C method enters](#where-each-track-c-method-enters)
- [Where the stage model breaks](#where-the-stage-model-breaks)

## Stage gates

A small-molecule programme runs through defined stages, each with an exit criterion that gates the next commitment. The names vary by organization; the structure does not.

| Stage | Entry condition | Exit criterion | Typical duration | Compounds in play |
|---|---|---|---|---|
| Target validation | target hypothesis documented (Ch. 362) | orthogonal perturbation evidence, assay in hand | 6–18 mo | 0 |
| Hit finding | screening-ready assay, cascade defined | confirmed hits with dose–response and orthogonal confirmation | 3–9 mo | 10³–10⁶ screened, 10–100 confirmed |
| Hit-to-lead | ≥2 confirmed series | series with SAR, cellular activity, early ADME acceptable | 6–12 mo | 200–2,000 synthesized |
| Lead optimization | lead series with established SAR | compound meeting most of the TPP in vivo | 12–30 mo | 500–3,000 synthesized |
| Candidate selection | optimized compound | PCC nomination, backup series identified | 3–6 mo | 1–3 |
| Preclinical development | nominated candidate | IND/CTA-enabling package complete | 12–18 mo | 1 + backup |

The compound counts are the ones to internalize. A conventional programme synthesizes 1,000–5,000 compounds to produce one candidate — a number that has barely moved in thirty years, and is the number generative chemistry is meant to reduce.

## The target product profile

The TPP is the specification the molecule must meet, written before hit finding and revised rarely. It is the objective function, and its quality determines whether optimization converges on something useful.

A minimal TPP for an oral small molecule:

```
Indication / population      the specific patient group and line of therapy
Route / frequency            oral, once daily
Target engagement            >=90% occupancy at Cmin at the projected human dose
Potency                      cellular IC50 <= 50 nM in the disease-relevant assay
Selectivity                  >=100x over named anti-targets; kinome S(1 uM) <= 0.05
Permeability                 Caco-2 Papp >= 5e-6 cm/s, efflux ratio <= 2
Metabolic stability          human hepatocyte CLint <= 5 uL/min/1e6 cells
hERG                         IC50 >= 30x free Cmax
Solubility                   >= 50 uM at pH 6.8, FaSSIF
Protein binding              fu >= 0.01 (reported with the assay, not assumed)
Projected human dose         <= 200 mg once daily
Genotoxicity                 negative Ames, negative in vitro micronucleus
DDI                          no reversible or TDI CYP inhibition below 10x free Cmax
Formulation                  crystalline, non-salt form developable
```

Two lines deserve comment. "Target engagement ≥90% occupancy at C_min" is the line that connects the molecule to the biology, and it should come from the graded-depletion experiment in Ch. 366 — if the phenotype requires 90% target loss, 70% occupancy is not a less-good drug, it is an inactive one. And "projected human dose ≤200 mg" is the line that silently constrains everything else: dose follows from potency, clearance and bioavailability, and a TPP that specifies potency and clearance without closing the loop to dose permits a compound that satisfies every other criterion and cannot be formulated.

The dose projection itself is elementary and should be computed continuously during optimization, not at candidate selection:

```python
def oral_dose_mg(target_cav_free_nM, mw, cl_L_per_h_per_kg, f_oral,
                 fu_plasma, body_kg=70.0, tau_h=24.0):
    """Dose required to maintain a target free average concentration.

    Cav_total = F * Dose / (CL * tau);  Cav_free = fu * Cav_total
    """
    cav_total_nM = target_cav_free_nM / fu_plasma
    cav_total_mol_per_L = cav_total_nM * 1e-9
    cl_L_per_h = cl_L_per_h_per_kg * body_kg
    dose_mol = cav_total_mol_per_L * cl_L_per_h * tau_h / f_oral
    return dose_mol * mw * 1000.0        # mg

# 10 nM free target coverage, MW 420, CL 0.3 L/h/kg, F 0.4, fu 0.02
print(f"{oral_dose_mg(10, 420, 0.3, 0.4, 0.02):.0f} mg/day")
```

```
1103 mg/day
```

That compound fails the TPP on dose despite a respectable 10 nM free-concentration requirement, because fu = 0.02 and F = 0.4 together cost two orders of magnitude. Running this calculation at every design cycle is the cheapest intervention available in lead optimization, and it is routinely deferred.

## The cascade

The assay cascade is the sequence of measurements a compound passes through, ordered by cost and throughput. A typical arrangement:

1. **Primary biochemical** — target activity, 10⁴–10⁶/week, single concentration then 10-point dose–response.
2. **Orthogonal biochemical** — different readout (e.g. SPR or ITC after a fluorescence-based primary) to catch assay-technology artefacts (Ch. 378).
3. **Cellular target engagement** — NanoBRET, CETSA, or a pathway-proximal reporter. The first measurement that requires the compound to cross a membrane.
4. **Cellular phenotype** — the disease-relevant functional readout.
5. **Counter-screens** — selectivity against named anti-targets, cytotoxicity, the secondary pharmacology panel (Ch. 367).
6. **In vitro ADME** — permeability, efflux, microsomal and hepatocyte stability, plasma protein binding, solubility, CYP inhibition.
7. **In vivo PK** — rodent IV/PO cassette, then full PK in two species.
8. **In vivo PD and efficacy** — target engagement in tissue, then the efficacy model.

The gap between steps 2 and 4 is where most compounds die, and it is the gap generative design is worst at predicting: biochemical potency is learnable from large datasets, and the biochemical-to-cellular shift depends on permeability, efflux, intracellular ATP concentration for ATP-competitive inhibitors, target abundance and residence time — properties with far less training data and weaker structure–activity relationships.

## Where each Track C method enters

| Stage | Methods that apply | What they are actually used for |
|---|---|---|
| Hit finding | ultra-large docking, generative design, DEL ML decoding, pharmacophore search | expanding the compound set beyond physical inventory (Ch. 377) |
| Hit triage | PAINS/aggregator filters, assay-interference models, structural alerts | removing artefacts before chemistry is committed (Ch. 378) |
| Hit-to-lead | similarity/scaffold search, free-energy perturbation on the hit pose, co-folding | prioritizing which analogues to make from an enumerable set |
| Lead optimization | FEP/ABFE, QSAR, matched molecular pairs, multiparameter scoring, retrosynthesis | ranking a few hundred designs per cycle (Ch. 379, Ch. 381) |
| Candidate selection | ADMET prediction, PBPK, crystal-form prediction | risk assessment on 1–5 molecules |

The pattern across the stages: computational methods are most valuable where the candidate set is large and the measurement is expensive, and least valuable where the candidate set is already small. Affinity prediction on five compounds adds little to simply measuring them; affinity prediction that ranks 10⁹ compounds adds the entire campaign.

## Where the stage model breaks

Three deviations from the clean picture, each common:

**Hit finding does not terminate.** Programmes that fail at lead optimization frequently return to hit finding with a different strategy, and the literature records only the successful route. The hit-rate comparisons in Ch. 377 are therefore conditioned on campaigns that produced a publication.

**The TPP changes.** When a series cannot reach the potency specification, the specification is relaxed and justified by a revised PK argument. This is sometimes correct and is the mechanism by which programmes advance compounds that do not work. Version-control the TPP and record the reason for every change.

**Candidate nomination precedes the data.** Commercial pressure moves nomination earlier. The specific consequence is that the backup series is not identified, so a candidate failure in development ends the programme rather than costing a year. Ch. 382 treats the record that should exist at nomination.
