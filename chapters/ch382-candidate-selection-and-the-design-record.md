# Chapter 382 - Candidate Selection and the Design Record

- [Preclinical candidate criteria](#preclinical-candidate-criteria)
- [Backup series](#backup-series)
- [The information a programme should hold at nomination](#the-information-a-programme-should-hold-at-nomination)
- [Audit trails for computationally designed molecules](#audit-trails-for-computationally-designed-molecules)
- [Reconciling prediction with outcome](#reconciling-prediction-with-outcome)
- [What nomination should not be](#what-nomination-should-not-be)

## Preclinical candidate criteria

Nomination commits the organization to roughly 12–18 months and a seven- to eight-figure spend on IND-enabling work before any human data. The criteria are the TPP (Ch. 376) plus a set of development-readiness requirements that do not appear in the TPP because they are not pharmacology.

**Pharmacology.** Potency and selectivity meeting the TPP in the disease-relevant assay; demonstrated cellular target engagement; efficacy in an in vivo model with a measured exposure–engagement–effect relationship, not merely a dose–effect relationship. The distinction matters: a dose–effect curve without plasma and tissue exposure data cannot be translated to a human dose.

**PK and projected human dose.** PK in two species (typically rat and dog or cyno), with clearance, volume, bioavailability and half-life; allometric and in-vitro-in-vivo-extrapolated human prediction; a projected human dose and dosing interval; and the free-fraction measurement in all species rather than assumed.

**Safety.** Secondary pharmacology panel with margins expressed as multiples of projected free C_max; hERG with a ≥30-fold margin; genotoxicity (Ames and in vitro micronucleus) negative; cytotoxicity margin; exploratory 7–14-day tolerability in a rodent with histopathology and clinical chemistry.

**Developability.** Crystalline solid form with a characterized polymorph landscape; solubility in biorelevant media (FaSSIF/FeSSIF); chemical stability under ICH conditions; a synthetic route with a credible path to kilogram scale; no step requiring a reagent that cannot be scaled.

**Intellectual property.** Composition-of-matter filed with claims covering the candidate and a reasonable analogue scope; freedom-to-operate opinion.

The two criteria most often waived under pressure are the polymorph landscape and the backup series. Both are expensive to waive. An uncharacterized solid form produces a formulation crisis at first GMP manufacture; no backup series means a candidate failure ends the programme rather than costing a year.

## Backup series

A backup is a compound from a chemically distinct series — distinct enough that a failure mode of the lead does not apply. "Distinct" means a different scaffold with a different metabolic soft spot, a different ionization state, or a different binding mode, not a close analogue.

The decision is economic. Carrying a backup costs perhaps 15–25% of programme resource. It pays if the probability of a candidate failing for a series-specific reason is high enough, which in practice it is: the attrition data in Ch. 362 implies most nominated candidates do not reach approval, and a substantial fraction of failures are series-specific (idiosyncratic toxicity, unexpected human metabolite, crystal-form problems, human PK diverging from prediction).

What a backup must share with the lead: the target and the mechanism, so that the biology is not re-tested. What it must not share: the liability most likely to kill the lead. Identifying that liability in advance is the useful exercise, and it is usually visible — the series' highest-risk property is the one where the lead is closest to its TPP threshold.

## The information a programme should hold at nomination

Beyond the criteria, a set of facts that will be needed later and is expensive to reconstruct:

- **The full SAR dataset** with assay protocols, versions and dates, including compounds that failed. Negative data is the input to any future model of the series, and it is routinely discarded.
- **The binding mode**, experimentally determined, with the specific interactions that account for potency and selectivity identified.
- **The metabolic soft spots**, identified by metabolite ID rather than predicted, and the structural reason the candidate is stable at them.
- **The exposure–response relationship** in the efficacy model, in free-concentration terms.
- **The human dose projection** with its assumptions written out — each of which is a point at which the projection can fail, and which will be revisited after Phase I.
- **The resistance liability** where relevant, with the predicted escape mutations (Ch. 380) and whether the candidate retains activity against them.
- **The failure analysis for the compounds that did not advance**, which is the dataset that tells a future team what has already been tried.

## Audit trails for computationally designed molecules

Where a molecule's structure originated in a generative model or was selected by a predictive model, the record must support reconstruction. This matters for two reasons: IP prosecution may require evidence of conception, and a failure analysis is impossible without knowing what the model was asked and what it said. Regulators do not currently require it — the FDA's draft guidance puts AI used in drug discovery outside its scope (Ch. 417) — so the record is kept for internal reasons rather than for a filing.

The minimum record per design cycle:

```python
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone

def design_record(smiles, model_name, model_version, model_weights_path,
                  objective, constraints, seed, parent_smiles=None,
                  selection_rationale=None, predicted=None):
    """One immutable record per nominated design. Write to append-only storage."""
    def sha256_file(path):
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    try:
        code_rev = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        code_rev = None

    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "smiles": smiles,
        "inchikey_prefix": None,     # fill from RDKit; links to registration
        "parent_smiles": parent_smiles,
        "model": {"name": model_name, "version": model_version,
                  "weights_sha256": sha256_file(model_weights_path),
                  "code_revision": code_rev},
        "objective": objective,          # exact scoring function and weights
        "constraints": constraints,      # hard filters applied
        "seed": seed,
        "predicted_properties": predicted or {},
        "selection_rationale": selection_rationale,
        "environment": {"python": platform.python_version(),
                        "platform": platform.platform()},
    }
    record["record_sha256"] = hashlib.sha256(
        json.dumps(record, sort_keys=True).encode()).hexdigest()
    return record
```

Four fields carry most of the value and are the ones usually missing.

**Weights hash.** "Designed with model X v2" is not reconstructible; model versions are retrained and overwritten. The hash of the exact weights file is.

**Objective and constraints, verbatim.** The scoring function with its weights and thresholds, as code or serialized configuration, not as prose. "Optimized for potency and ADME" cannot be reproduced.

**Seed.** Generative sampling is stochastic. Without the seed the specific molecule cannot be regenerated, only the distribution it came from.

**Predicted versus measured.** Recording the prediction at design time, against which the measurement is later compared, is what makes the model's prospective accuracy measurable. An organization that does not store predictions cannot report its models' prospective performance, and almost none do — which is why the published evidence for prospective generative-design performance is so thin.

## Reconciling prediction with outcome

The discipline worth building is a standing comparison of design-time predictions against subsequent measurements, per model and per property, reported as prospective error rather than retrospective fit.

```python
import numpy as np
import pandas as pd

def prospective_calibration(records: pd.DataFrame, prop: str):
    """records: one row per design with predicted_<prop> and measured_<prop>.
    Report prospective error, bias and rank correlation per model version."""
    from scipy.stats import spearmanr
    out = []
    for (model, version), grp in records.groupby(["model_name", "model_version"]):
        p = grp[f"predicted_{prop}"].to_numpy(dtype=float)
        m = grp[f"measured_{prop}"].to_numpy(dtype=float)
        ok = np.isfinite(p) & np.isfinite(m)
        if ok.sum() < 10:
            continue
        p, m = p[ok], m[ok]
        out.append({
            "model": model, "version": version, "n": int(ok.sum()),
            "rmse": float(np.sqrt(np.mean((p - m) ** 2))),
            "bias": float(np.mean(p - m)),
            "spearman": float(spearmanr(p, m).statistic),
            "frac_within_0.5_log": float(np.mean(np.abs(p - m) < 0.5)),
        })
    return pd.DataFrame(out)
```

The bias term is the one that changes behaviour. Models trained on public bioactivity data systematically over-predict potency on new chemotypes, because the training data is enriched for compounds reported *because* they were active. A model with an RMSE of 0.8 log and a bias of +0.6 log is usable once the bias is known and corrected; the same model, used uncorrected, nominates compounds that are consistently weaker than designed.

## What nomination should not be

Two anti-patterns, both common:

**Nomination as a scheduling event.** A date in the plan, met by nominating whatever the best compound is at that date. The criteria exist to be met, not to be scored against; a compound meeting six of eight criteria is not 75% nominated.

**Nomination without a named failure hypothesis.** For every candidate, the team should be able to state what is most likely to kill it and what would detect that early. If the answer is "nothing in particular", the package has not been examined. The specific value of writing it down is that it determines what goes into the first-in-human study design — a candidate whose named risk is human-specific metabolism gets a different Phase I than one whose named risk is on-mechanism cardiovascular effect.
