# Chapter 378 - Hit Triage and Artefact Filtering

- [Colloidal aggregation](#colloidal-aggregation)
- [Reactive compounds](#reactive-compounds)
- [PAINS and the limits of substructure filters](#pains-and-the-limits-of-substructure-filters)
- [Assay-technology interference](#assay-technology-interference)
- [Frequent hitters](#frequent-hitters)
- [Dose–response quality](#doseresponse-quality)
- [The triage cascade](#the-triage-cascade)

Most primary screening hits are not inhibitors of the target. They are aggregators, reactive compounds, assay-technology interferents, redox cyclers, metal chelators, fluorescent compounds, or insoluble precipitates. Triage is the process of removing them before synthetic chemistry is committed, and the cost of failing at it is a lead series that cannot be optimized because the SAR is noise.

## Colloidal aggregation

The dominant artefact class in biochemical screening. Above a compound-specific critical aggregation concentration, typically 1–50 μM for drug-like molecules, many compounds self-associate into colloids of 50–1,000 nm that sequester and partially denature protein non-specifically. The result is apparent inhibition of essentially any enzyme.

Diagnostic signatures:

- **Detergent sensitivity.** Inhibition is abolished or strongly reduced by 0.01–0.1% Triton X-100 or 0.025% Tween-80. This is the single most informative control in biochemical screening and it is cheap. A screen run without detergent in the buffer will report aggregators; a confirmation run with and without detergent identifies them.
- **Enzyme-concentration dependence.** True competitive inhibition is independent of enzyme concentration (at [E] ≪ K_i); aggregation-based inhibition weakens as enzyme is added, because the colloid's capacity is finite.
- **Steep Hill slopes.** Hill coefficients above ~1.5, often 2–4, because inhibition switches on at the critical aggregation concentration.
- **Non-specific inhibition of a counter-screen enzyme** such as AmpC β-lactamase, malate dehydrogenase or chymotrypsin.
- **Light scattering / DLS.** Direct detection of particles.
- **Time-dependent and order-of-addition effects.**

Computational prediction: Aggregator Advisor (Shoichet group) matches query compounds against ~12,000 experimentally confirmed aggregators by similarity and flags compounds above a cLogP and similarity threshold. It is a lookup with a similarity extension, not a model, and its correct use is to raise suspicion rather than to exclude — aggregation depends on concentration, buffer and protein, so no structure-only prediction is dispositive.

```python
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, DataStructs
from rdkit.Chem import rdFingerprintGenerator

MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def aggregation_risk(smiles: str, known_aggregator_fps, sim_cut=0.70):
    """Heuristic triage, in the spirit of Aggregator Advisor.
    High cLogP plus low solubility plus similarity to a known aggregator."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = MORGAN.GetFingerprint(mol)
    sims = DataStructs.BulkTanimotoSimilarity(fp, known_aggregator_fps)
    logp = Crippen.MolLogP(mol)
    return {
        "clogp": logp,
        "tpsa": Descriptors.TPSA(mol),
        "max_sim_to_known": max(sims) if sims else 0.0,
        "flag": (logp > 3.0 and (max(sims) if sims else 0.0) > sim_cut),
        "note": "requires detergent control regardless of flag",
    }
```

## Reactive compounds

Electrophiles that covalently modify the target or assay components non-specifically: Michael acceptors on activated scaffolds, epoxides, aldehydes, acyl halides, alkyl halides, quinones, isothiocyanates, maleimides. These give potent, irreversible, time-dependent apparent inhibition with flat SAR.

Detection: time-dependent pre-incubation dependence of IC₅₀, protection by excess substrate or by thiol nucleophiles (glutathione, DTT, β-mercaptoethanol — note that reducing agents are frequently omitted from screening buffers precisely because they interfere with some detection chemistries), and intact-protein mass spectrometry for adduct formation.

The distinction that matters: a *designed* covalent inhibitor is a legitimate and now well-precedented modality (osimertinib, ibrutinib, sotorasib, nirmatrelvir), characterized by a weakly electrophilic warhead (acrylamide, chloroacetamide, cyanoacrylamide) with reversible recognition driving selectivity, measured by k_inact/K_I rather than IC₅₀. An *accidental* reactive hit has a strongly electrophilic group with no recognition element. The filters below flag both, so a covalent programme must turn them off deliberately rather than accept their output.

## PAINS and the limits of substructure filters

Baell and Holloway (2010) derived 480 substructure filters from six AlphaScreen campaigns against protein–protein interaction targets, identifying classes that appear as hits repeatedly. The derivation is frequency-based: a substructure is an alert because compounds containing it hit often in that collection against those targets, not because a mechanism was demonstrated for it. The widely implemented families are toxoflavins, isothiazolones, hydroxyphenylhydrazones, curcumin-like enones, phenolic Mannich bases, catechols, rhodanines, quinones and 2-aminothiophenes.

PAINS filters are substantially over-applied, and the over-application is documented. Three limits:

1. **Assay-specific derivation.** The filters came from AlphaScreen, a bead-proximity luminescence assay with specific interference chemistry (singlet-oxygen quenching). Many PAINS alerts do not predict interference in an orthogonal assay format.
2. **False positives on approved drugs.** Multiple marketed drugs match PAINS substructures. A PAINS alert on a compound with clean orthogonal confirmation, a crystal structure and interpretable SAR is a false alarm.
3. **Reported overcalling.** Capuzzi et al. (*J Chem Inf Model* 2017) tested PAINS alerts against large public bioactivity data and found that many flagged substructures showed no evidence of promiscuity, while many promiscuous compounds carried no alert.

The defensible use: a PAINS alert is a prompt to test the interference mechanisms its class is associated with — redox cycling, aggregation, covalent reactivity, fluorescence or luminescence interference — and a reason to require additional orthogonal evidence. It is never a verdict, and never a reason to discard a compound that already has that evidence.

```python
from rdkit import Chem
from rdkit.Chem import FilterCatalog

_params = FilterCatalog.FilterCatalogParams()
for cat in (FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_A,
            FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_B,
            FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_C,
            FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK,
            FilterCatalog.FilterCatalogParams.FilterCatalogs.NIH):
    _params.AddCatalog(cat)
CATALOG = FilterCatalog.FilterCatalog(_params)

def structural_alerts(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return [{"catalog": e.GetProp("FilterSet"), "alert": e.GetDescription()}
            for e in CATALOG.GetMatches(mol)]
```

## Assay-technology interference

Each detection technology has a characteristic artefact:

| Technology | Interference mechanism | Control |
|---|---|---|
| Fluorescence intensity | compound autofluorescence or quenching at the reporter wavelengths | no-enzyme control; shift to red-shifted dye or TR-FRET |
| FRET / TR-FRET | inner-filter effect, direct acceptor excitation | ratiometric readout; donor-only control |
| AlphaScreen | singlet-oxygen quenching, biotin mimicry, bead aggregation | TruHits counter-screen |
| Luciferase reporter | direct luciferase inhibition or stabilization | purified-luciferase counter-screen; orthogonal reporter |
| Absorbance/colorimetric | compound absorbance at the readout wavelength | compound-only blank |
| ADP-Glo / coupled enzyme | inhibition of the coupling enzyme | coupling-enzyme-only control |
| β-lactamase / esterase reporters | compound hydrolysis by the reporter | substrate-only control |

The structural generalization: no single detection technology should be trusted. A confirmed hit is one that reproduces in a second assay whose detection chemistry is unrelated to the first.

## Frequent hitters

Compounds active across many unrelated targets. Two causes requiring different treatment:

**Artefactual promiscuity** — aggregation, reactivity, interference. Should be removed.

**Genuine polypharmacology** — a privileged scaffold binding a real family of related sites. Should be retained, with the family relationship understood. Kinase hinge binders, aminergic GPCR scaffolds and nucleotide mimetics are genuinely promiscuous and are the basis of many approved drugs.

Distinguishing them requires knowing whether the targets hit are structurally related. A compound active against 40 kinases is polypharmacological; one active against 40 unrelated proteins across five folds is an artefact. Public frequent-hitter annotations (ChEMBL promiscuity counts, the NIH "badapple" promiscuity score) are useful, with the caveat that they are confounded by how often a compound has been tested — a heavily screened compound accumulates hits.

## Dose–response quality

A confirmed hit requires a dose–response curve that is interpretable, not merely one with a fitted IC₅₀. Criteria:

- **Complete curve.** Defined upper and lower asymptotes, with at least two concentrations in each plateau. A curve that has not plateaued yields an IC₅₀ that is an extrapolation.
- **Hill slope near 1.** Slopes above ~1.5 indicate aggregation, cooperativity or compound precipitation; slopes below ~0.5 indicate multiple binding modes or assay artefact.
- **Maximum effect consistent with mechanism.** An inhibitor reaching only 60% maximal inhibition at saturating concentration is either partial, hitting one of two enzyme pools, or precipitating.
- **Solubility bracketing.** The IC₅₀ must be below the compound's kinetic solubility in the assay buffer; an IC₅₀ above it is measuring a suspension.
- **Replication.** Independent powder, independently weighed, independently serially diluted. Re-testing the same DMSO stock is not replication, and DMSO stocks degrade and absorb water.

```python
import numpy as np
from scipy.optimize import curve_fit

def hill(x, bottom, top, logIC50, hill_slope):
    return bottom + (top - bottom) / (1.0 + 10 ** ((logIC50 - np.log10(x)) * hill_slope))

def fit_dose_response(conc_M, response, solubility_M=None):
    p0 = [min(response), max(response), np.log10(np.median(conc_M)), 1.0]
    popt, pcov = curve_fit(hill, conc_M, response, p0=p0, maxfev=20_000)
    bottom, top, logIC50, slope = popt
    perr = np.sqrt(np.diag(pcov))
    ic50 = 10 ** logIC50
    resid = response - hill(conc_M, *popt)
    ss_tot = np.sum((response - response.mean()) ** 2)
    flags = []
    if not (0.5 <= slope <= 1.5):
        flags.append(f"hill slope {slope:.2f} outside 0.5-1.5")
    if ic50 < conc_M.min() or ic50 > conc_M.max():
        flags.append("IC50 outside tested range (extrapolated)")
    if solubility_M is not None and ic50 > solubility_M:
        flags.append("IC50 above kinetic solubility")
    if perr[2] > 0.5:
        flags.append("logIC50 SE > 0.5 log units")
    return {"ic50_M": ic50, "hill": slope, "top": top, "bottom": bottom,
            "r2": 1 - np.sum(resid**2) / ss_tot, "flags": flags}
```

## The triage cascade

In order, with the cheapest discriminating experiment first:

1. **Structural alerts and aggregator similarity** — computational, free, advisory only.
2. **Detergent counter-screen** — one plate, catches most aggregators.
3. **Dose–response with Hill slope and solubility check** — as above.
4. **Orthogonal assay with unrelated detection chemistry** — the single most informative confirmation.
5. **Counter-screen enzyme or target-free control** — non-specific inhibition.
6. **Pre-incubation time dependence** — reactivity and slow binding.
7. **Direct binding** — SPR, ITC, native MS or thermal shift. Establishes that the compound binds the protein at all, which none of the preceding steps does.
8. **Fresh powder re-synthesis and re-test** — identity and purity confirmation by LC-MS and NMR. A nontrivial fraction of screening-collection compounds are degraded or misassigned, and the hit is sometimes an impurity.
9. **Structure or mutational mapping** — binding site confirmation.

Steps 4, 7 and 8 are the ones most often skipped under time pressure and the ones whose omission produces unoptimizable series. A programme that has committed medicinal chemistry resource to a hit that has not passed steps 4 and 7 is generating SAR on an artefact, and the characteristic symptom — flat SAR, with analogues either equipotent or inactive and no interpretable trend — appears six months later.
