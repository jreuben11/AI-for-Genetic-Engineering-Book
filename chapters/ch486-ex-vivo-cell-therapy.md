# Chapter 486 - Ex-Vivo Cell Therapy

- [Why *ex vivo* works where *in vivo* is hard](#why-ex-vivo-works-where-in-vivo-is-hard)
- [CAR-T and engineered immune cells](#car-t-and-engineered-immune-cells)
- [What gene editing adds to cell therapy](#what-gene-editing-adds-to-cell-therapy)
- [Synthetic cis-regulatory elements for immune cell states](#synthetic-cis-regulatory-elements-for-immune-cell-states)
- [Manufacturing variability and release testing](#manufacturing-variability-and-release-testing)
- [Where the computational leverage is](#where-the-computational-leverage-is)

*Ex-vivo* editing removes the delivery problem: cells are taken from the patient or a donor, edited in a dish by electroporation at 80-95% efficiency, characterized, and returned. What it substitutes is a manufacturing problem, and the computational contributions are concentrated in construct design and in the statistics of release testing.

## Why *ex vivo* works where *in vivo* is hard

The editor reaches the cells by electroporation, which no *in-vivo* route matches; the edited product can be sequenced, sorted and characterized before administration, so the safety assessment is made on the actual product rather than inferred; the editor is cleared before the cells are returned, so there is no sustained expression and no sustained off-target exposure (Ch. 434); and the dose is a number of cells, which is controllable.

The cost: only cells that can be removed and returned are eligible — haematopoietic stem and progenitor cells, T cells, NK cells, and induced pluripotent stem cell derivatives — and manufacturing a personalized product per patient is the dominant cost and the dominant source of variability.

## CAR-T and engineered immune cells

A chimeric antigen receptor is a synthetic single-chain protein: an extracellular antigen-binding domain (usually an scFv), a hinge, a transmembrane domain, one or more costimulatory domains, and the CD3ζ signalling domain. Each module is a design variable and their combination determines potency, persistence and exhaustion.

The measured design facts that computation works with:

**Costimulatory domain sets the kinetics.** CD28-costimulated CARs signal strongly and expand fast with shorter persistence; 4-1BB-costimulated CARs expand more slowly with greater persistence and less exhaustion. The approved products split along this line and the choice is indication-dependent rather than optimizable in general.

**Affinity has an optimum, not a maximum.** Higher scFv affinity does not give better activity: very high affinity causes activation-induced cell death and worse discrimination between high- and low-antigen cells. Tuning affinity *down* improves the therapeutic window against targets expressed on normal tissue, which is the central problem for solid tumours.

**Hinge and transmembrane length matter** because they set the immunological synapse geometry and the distance to the target epitope; a membrane-proximal epitope needs a longer hinge.

**Tonic signalling** — antigen-independent CAR clustering driven by the scFv's self-association — causes exhaustion before the cell sees a tumour, and it is a property of the scFv's biophysics that can be predicted and engineered against.

```python
def car_construct_space(scfvs, hinges, costim, epitope_distance_nm):
    """Enumerate a CAR design space with the mechanistic constraints applied.

    Hinge length is matched to epitope distance rather than optimised freely:
    the synapse must close, and a membrane-proximal epitope with a short hinge
    will not signal regardless of affinity.
    """
    hinge_len = {"CD8a": 4.5, "IgG4-hinge": 6.0, "IgG4-CH2CH3": 12.0, "CD28": 3.5}
    out = []
    for s in scfvs:
        for h in hinges:
            if abs(hinge_len[h] - epitope_distance_nm) > 4.0:
                continue                                   # synapse cannot close
            for c in costim:
                out.append({
                    "scfv": s["name"], "kd_nM": s["kd_nM"], "hinge": h,
                    "costim": c,
                    # Affinity window: too tight loses discrimination.
                    "affinity_in_window": 1.0 <= s["kd_nM"] <= 100.0,
                    "predicted_tonic_signalling": s["self_association_score"],
                    "expected_persistence": "high" if c == "4-1BB" else "low",
                    "expected_potency": "high" if c == "CD28" else "moderate",
                })
    return [c for c in out if c["affinity_in_window"]
            and c["predicted_tonic_signalling"] < 0.5]

def therapeutic_window(antigen_tumour, antigen_normal, kd_nM, hill=1.0):
    """Discrimination between tumour and normal antigen density.

    The quantity solid-tumour CAR design must maximise, and the reason
    lowering affinity can help: the response curve's steepness relative to the
    antigen-density gap is what separates the two.
    """
    def occupancy(a):
        return a ** hill / (kd_nM ** hill + a ** hill)
    ot, on = occupancy(antigen_tumour), occupancy(antigen_normal)
    return {"tumour_occupancy": ot, "normal_occupancy": on,
            "discrimination": ot / max(on, 1e-9),
            "selective": bool(ot > 0.5 and on < 0.1)}
```

## What gene editing adds to cell therapy

Editing is used in cell therapy for four purposes, each with a different risk profile.

**Allogeneic ("off-the-shelf") products.** Knock out the T-cell receptor alpha constant region to prevent graft-versus-host disease, and B2M or class II transactivator to reduce host rejection. This requires multiplexed editing — several simultaneous cuts — which raises the translocation risk in proportion to the number of pairwise cut combinations (Ch. 488). Translocation frequency is the dominant safety readout for multiplexed products and it is measurable.

**Resistance to the tumour microenvironment.** Knocking out inhibitory receptors or their signalling components — PD-1, and the TGF-β receptor — to resist suppression.

**Site-specific CAR insertion.** Targeting the CAR to the TRAC locus rather than integrating randomly by lentivirus, which places the CAR under endogenous TCR regulation and improves function and uniformity. This is an HDR knock-in, so efficiency is the constraint (Ch. 418).

**Removing an unwanted function.** Disrupting the antigen on the therapeutic cells themselves, where the target is also expressed on T cells and would otherwise cause fratricide.

```python
from itertools import combinations

def translocation_risk(cut_sites, editing_efficiency, pairwise_rate=1e-3):
    """Expected translocation burden for multiplexed editing.

    Each pair of simultaneous breaks can join; the number of pairs is
    quadratic in the number of cuts, so a four-guide product has six
    candidate translocations and a six-guide product fifteen.
    """
    pairs = list(combinations(range(len(cut_sites)), 2))
    per_pair = [{"pair": (cut_sites[i], cut_sites[j]),
                 "expected_frequency": pairwise_rate * editing_efficiency ** 2}
                for i, j in pairs]
    return {"n_pairs": len(pairs),
            "expected_total": sum(p["expected_frequency"] for p in per_pair),
            "per_pair": per_pair,
            "note": "measure by targeted or unbiased junction assay; a predicted "
                    "frequency is not a release criterion"}
```

## Synthetic cis-regulatory elements for immune cell states

A CAR expressed from a constitutive promoter is on always. A CAR expressed from a synthetic promoter active only in a defined cell state — activated, tissue-resident, hypoxic — is conditional, which is the route to narrower therapeutic windows.

Designing such a promoter is a sequence-design problem with a learned oracle: train a model to predict regulatory activity from sequence in the relevant immune cell state, then design sequences that are active in the target state and inactive elsewhere (Track A's regulatory models; CREsted-class tooling). This is one of the clearer applications of regulatory sequence models to a design task, because the objective is measurable in a massively parallel reporter assay in the actual cell type, so the oracle can be fitted and validated in the same system where the design will be used.

The caution is the usual one: a designed element validated in a reporter assay is validated as a reporter, and its behaviour in genomic context at a specific integration site is a separate question.

## Manufacturing variability and release testing

The product is a population of cells from one patient, and its properties vary with the patient's starting material — T-cell fitness, prior chemotherapy, disease burden. Manufacturing variability is therefore not a process defect to be eliminated but a distribution to be characterized.

Release testing must establish identity, purity, sterility, viability, editing level, vector copy number where applicable, and potency. Two statistical points that are routinely mishandled.

**The limit of detection for a rare contaminant is set by the number of cells tested**, not by the assay's sensitivity per cell. Detecting a 0.01% residual population requires sampling enough cells that the population is present.

**Editing level is measured on a sample and reported for a dose.** The sampling variance must be propagated, and for a heterogeneous product the distribution matters more than the mean — a product with 80% editing could be uniform or bimodal, and those are different products.

```python
import numpy as np
from scipy import stats

def detection_sample_size(target_frequency, confidence=0.95):
    """Cells that must be assayed to detect a population at a given frequency.

    From the Poisson/binomial zero-detection bound: n >= ln(1-confidence) /
    ln(1-f). Detecting 0.01% at 95% confidence needs ~30,000 cells, which is
    an assay design constraint, not an afterthought.
    """
    n = np.log(1 - confidence) / np.log(1 - target_frequency)
    return {"min_cells": int(np.ceil(n)), "target_frequency": target_frequency}

def editing_level_ci(edited_reads, total_reads, confidence=0.95):
    """Wilson interval for an editing fraction; report the interval, not the point."""
    lo, hi = stats.binomtest(edited_reads, total_reads).proportion_ci(
        confidence_level=confidence, method="wilson")
    return {"point": edited_reads / total_reads, "ci": (lo, hi), "n": total_reads}

def release_decision(measurements, specifications):
    """Compare the measured interval against the specification, not the point.

    A product whose point estimate passes and whose lower bound does not is a
    product the data do not establish as passing.
    """
    out = []
    for name, spec in specifications.items():
        m = measurements[name]
        out.append({"attribute": name, "spec": spec,
                    "measured": m["point"], "ci": m.get("ci"),
                    "passes_on_point": m["point"] >= spec["min"],
                    "passes_on_lower_bound": (m.get("ci", (m["point"],))[0]
                                              >= spec["min"])})
    return {"attributes": out,
            "release": all(a["passes_on_lower_bound"] for a in out)}
```

## Where the computational leverage is

Construct design — CAR modules, synthetic regulatory elements, guide selection for multiplexed knockouts — is a genuine design problem with measurable objectives and pooled assays, and it is where models contribute. Manufacturing analytics — release statistics, product heterogeneity characterization, batch-to-batch comparability — is unglamorous, mandatory, and where errors have direct consequences for patients. Predicting clinical response from product attributes is the open problem: attempts to predict persistence and response from product phenotype have found associations and not predictors, and the sample sizes are small because each observation is a treated patient.
