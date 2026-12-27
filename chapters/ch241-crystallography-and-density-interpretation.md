# Chapter 241 - Crystallography and Density Interpretation

- [Refinement and the R-factors](#refinement-and-the-r-factors)
- [Multiconformer modelling](#multiconformer-modelling)
- [Cryocooling](#cryocooling)
- [Time-resolved crystallography](#time-resolved-crystallography)
- [Ligand density in fragment screening](#ligand-density-in-fragment-screening)
- [Automated model building](#automated-model-building)

A crystal structure is a model refined against a diffraction pattern averaged over roughly $10^{15}$ unit cells and over the exposure time. The model's parameters — coordinates, occupancies, B-factors — are chosen to fit that average, and whether heterogeneity is represented at all depends on whether the refinement protocol allowed it. Most deposited structures do not, which is the subject of this chapter.

## Refinement and the R-factors

Refinement maximizes a likelihood target rather than minimizing a least-squares residual, treating model incompleteness and coordinate error through the $\sigma_A$ formalism. $R_{\text{work}}$ measures agreement with the data used in refinement; $R_{\text{free}}$ measures agreement with a held-out set of reflections, typically 5%, and is the only statistic that reports overfitting. The gap between them grows when parameters are added without support from the data.

Thermal and disorder contributions are absorbed by the B-factor, isotropic or anisotropic per atom, and by TLS parameterization, which models rigid-body translation, libration and screw motion for a group of atoms with 20 parameters instead of one per atom. The specifics of the likelihood targets and TLS parameterization were not verified against primary sources for this chapter.

The practical reading: $R_{\text{free}}$ falling while the $R_{\text{free}}$ minus $R_{\text{work}}$ gap stays constant means the added parameters are supported by the data. $R_{\text{work}}$ falling while the gap widens means they are not.

## Multiconformer modelling

Most deposited structures are single-conformer models, and most proteins are not single-conformer objects. qFit builds multiconformer models automatically (Riley et al., *eLife* 2024, 12:RP90606).

The algorithm, in the order it runs. Backbone translation of N, C$\alpha$, C and O in 0.1 Å steps out to 0.3 Å — nine conformations isotropic, 81 anisotropic. Aromatic C$\alpha$-C$\beta$-C$\gamma$ angles at $\pm 7.5°$ in 3.75° steps. $\chi_1$ every 6° over $\pm 24°$ about each idealized rotamer. Redundant conformers removed at 0.01 Å all-atom RMSD. **Quadratic programming** then selects 5-15 density-explaining conformers; B-factors are scaled 0.5-1.5 in 0.2 steps, giving 50-150 combinations; **mixed-integer quadratic programming** imposes a cardinality cap of 5 and a minimum occupancy of 0.2; and the final cardinality from 1 to 5 is chosen by BIC. Then `qFit segment` handles three-residue fragments with BIC, and `qFit relabel` assigns altlocs by Monte Carlo.

On 144 single-chain unliganded structures at 1.2-1.5 Å, clustered at 30% sequence identity:

| Quantity | Deposited | qFit |
|---|---|---|
| $R_{\text{free}}$, median | 18.1% | 17.5% |
| $R$-gap, mean | 3.0% | 3.0% |
| Multiconformer residues | 2.9% (970) | 40.7% (11,049) |
| MolProbity score, median | 1.27 | 1.09 |
| Bond-angle RMSD | 1.30° | 0.91° |
| Clashscore | 2.50 | 1.80 |

$R_{\text{free}}$ improved in 76% of cases (109 of 144), with a mean drop of 0.6%, and the unchanged $R$-gap is the evidence that the additional conformers are not overfitting. Of qFit's multiconformer residues, 92.5% are two-conformer and 2.4% have more than two. Over all 42,626 residues, rotamer agreement with the deposited models is 93.7%, with qFit adding a rotamer in 2.38% and differing in 3.04%. Performance was worse in 24% of cases, mostly entries with deposited $R_{\text{free}}$ above 20%.

The limitations bound the method's domain. Alternate-conformer detection **falls off sharply beyond about 1.8-2.0 Å**, established both by a synthetic resolution series on 7KR0 from 0.8 to 3.0 Å and by a 103-protein test from 1.0 to 3.0 Å. Backbone sampling is geometrically unconstrained, so Ramachandran and C$\beta$ deviation metrics do not improve. Larger loop and secondary-structure motions are not modelled. PDB and mmCIF cannot represent nested ensembles. And the method handles proteins only, not nucleic acids.

Applied to cryo-EM, only 8 of 22 candidate structures had EMDB resolution better than 2 Å. Deposited multiconformer content rose from 8.21% (64 residues) to 39.6% (266), and for apoferritin 7A4M at 1.22 Å, 77% of residues were correctly modelled. But median MolProbity rose from 1.49 to 1.59 and median clashscore from 3.15 to **8.45** — the authors describe cryo-EM use as exploratory.

Two internal inconsistencies in that paper are worth flagging for anyone quoting it: the multiconformer fraction appears as 40.7% in the Results and 31.7% in the Figure 2C caption, and a bond-length $p$-value appears as 0.021 in the text and 0.002 in the caption.

## Cryocooling

Nearly all structures are collected at 100 K, and cryocooling is not a neutral operation. A multitemperature series on cyclophilin A — eight synchrotron structures from 100 to 310 K, one 1.75 Å XFEL structure at about 273 K, and a 1.2 Å room-temperature synchrotron structure — classified residues by behaviour (Keedy et al., *eLife* 2015, 4:e07574):

- About **13%** have separable multiple rotameric states at high temperature (240-310 K) that collapse to one state at or below 180 K.
- About **6%** *gain* new rotameric states only at or below 180 K — for example Lys91 and the surface loop 79-83, possibly water-stabilized.
- About **67%** stay in one rotamer well at all temperatures.
- About **6%** keep multiple states only at or below 180 K.

Those four classes are the paper's rounded figures and sum to 92%, so a residual of a few percent falls outside them.

So cryocooling **remodels** the ensemble heterogeneously rather than collapsing it uniformly. A cryo structure is not a conservative low-information version of the room-temperature one; it is a differently biased sample. The damage-free XFEL data confirm that room-temperature alternate conformers are not radiation-damage artefacts, which was the obvious competing explanation.

A frequently quoted figure attributes roughly 35% of side chains, or 18.9% hidden conformers, to an earlier room-temperature study (Fraser et al., *PNAS* 2011, 108:16247). Those numbers could not be verified for this chapter and should be checked against the paper; the Keedy multitemperature classification above carries the same argument and is verifiable.

## Time-resolved crystallography

Serial femtosecond crystallography at an XFEL collects diffraction from a stream of microcrystals, each destroyed by its own pulse, outrunning radiation damage. Pump-probe variants initiate a reaction — by light, by caged-compound release, by mixing — and collect at a series of delays, giving structural intermediates rather than an averaged ground state. The specifics of achievable time resolution and the systems studied were not verified for this chapter.

For this Part, the relevance is that time-resolved crystallography and the ensemble predictors of Ch. 208-212 answer the same question from opposite ends: a predicted ensemble is a population without a timeline, and a time-resolved series is a timeline of populations.

## Ligand density in fragment screening

A fragment at partial occupancy produces density too weak to interpret in a conventional difference map, which is why fragment campaigns historically missed most of their hits. PanDDA extracts the signal by using the many datasets of a campaign to build a ground-state model, then subtracting it (Pearce et al., *Nat. Commun.* 2017, 8:15123).

The measured effect, across 834 datasets and four targets, with one soaked compound per dataset:

| Target | Datasets | Human hit rate | PanDDA hit rate | Binding sites found |
|---|---|---|---|---|
| JMJD2D | 226 | 0.9% | 10.6% | 1 → 5 |
| BAZ2B | 200 | 1.5% | 4.5% | 1 → 1 |
| SP100 | 116 | 0% | 1.7% | 0 → 1 |
| BRD1 | 292 | 9.9% | 13.7% | 1 → 2 |

Total hits rose from 34 to 75, an additional 41 datasets with a bound ligand. The JMJD2D case is the striking one: a tenfold increase in hit rate and five binding sites where manual inspection found one — the sites were in the data all along, below the threshold of what a per-dataset difference map could show.

The background-density-correction formalism, the event-map construction and the reported occupancy floor were not verified for this chapter; only the Table 1 hit rates above.

The methodological content generalizes beyond crystallography: a weak signal present in many datasets is recoverable by modelling the common background explicitly, which is the same logic as the heterogeneity methods of Ch. 243.

## Automated model building

Deep-learning model building into density is covered for cryo-EM in Ch. 242, and the tools increasingly span both. For X-ray maps the lineage runs from ARP/wARP's iterative density interpretation to current learned methods; specific accuracy figures for X-ray applications of these were not verified here.

```python
"""Reading heterogeneity out of a deposited structure.

Most structures are single-conformer; this reports what heterogeneity the
deposited model actually contains, which is the baseline a multiconformer
rebuild is measured against.
"""
from collections import Counter

import gemmi


def altloc_inventory(mmcif_path: str):
    """Residues with alternate conformers, their occupancies, and the fraction
    of the model that carries any heterogeneity."""
    structure = gemmi.read_structure(mmcif_path)
    structure.setup_entities()
    model = structure[0]

    total, with_alt, details = 0, 0, []
    for chain in model:
        for residue in chain:
            total += 1
            altlocs = {atom.altloc for atom in residue if atom.altloc}
            if altlocs:
                with_alt += 1
                occupancies = {}
                for atom in residue:
                    if atom.altloc:
                        occupancies.setdefault(atom.altloc, atom.occ)
                details.append({
                    "chain": chain.name, "resid": residue.seqid.num,
                    "resname": residue.name, "n_conformers": len(altlocs),
                    "occupancies": occupancies,
                    "min_occupancy": min(occupancies.values()),
                })
    return {
        "resolution_angstrom": structure.resolution,
        "n_residues": total,
        "n_multiconformer": with_alt,
        "fraction_multiconformer": with_alt / total if total else 0.0,
        "detectable_at_this_resolution": bool(structure.resolution <= 2.0),
        "conformer_counts": dict(Counter(d["n_conformers"] for d in details)),
        "residues": details,
    }


def b_factor_statistics(mmcif_path: str):
    """B-factor distribution by atom class. A narrow distribution with high mean
    often indicates a TLS-refined model where per-atom B was not refined freely."""
    structure = gemmi.read_structure(mmcif_path)
    bs = {"backbone": [], "sidechain": [], "water": []}
    for chain in structure[0]:
        for residue in chain:
            for atom in residue:
                key = ("water" if residue.is_water()
                       else "backbone" if atom.name in ("N", "CA", "C", "O")
                       else "sidechain")
                bs[key].append(atom.b_iso)
    import numpy as np
    return {
        k: {"mean": float(np.mean(v)), "sd": float(np.std(v)),
            "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)}
        for k, v in bs.items() if v
    }
```

The `detectable_at_this_resolution` flag encodes the qFit result: beyond about 2.0 Å, the absence of alternate conformers in a deposited model is uninformative about whether the protein has them.

A final practical point. PDB-REDO re-refines deposited entries with current restraints and parameterization and can introduce alternate conformers, so occupancies and B-factors differ between original and re-refined coordinates. Any ensemble-derived claim should state which coordinate set it used.
