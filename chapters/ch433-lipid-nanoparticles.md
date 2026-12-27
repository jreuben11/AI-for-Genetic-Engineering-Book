# Chapter 433 - Lipid Nanoparticles

- [What the design variables are](#what-the-design-variables-are)
- [High-throughput barcoded screens](#high-throughput-barcoded-screens)
- [Models](#models)
- [Safety and the cytotoxicity axis](#safety-and-the-cytotoxicity-axis)
- [What is not modelled](#what-is-not-modelled)

An LNP is a four-component formulation that encapsulates nucleic acid, is taken up by endocytosis, and releases its cargo into the cytosol when the endosome acidifies. It delivered the COVID-19 mRNA vaccines and the first systemic *in-vivo* CRISPR therapy, and it is the default modality for liver editing. Its design problem is unlike capsid engineering: the search space is chemistry × composition × process rather than sequence, the structure-activity relationship is non-additive across those axes, and the key functional step — endosomal escape — is both rate-limiting and almost never measured directly.

## What the design variables are

Four components at a molar ratio near 50 : 38.5 : 10 : 1.5 — ionizable lipid, cholesterol, helper phospholipid, PEG-lipid — with the apparent pKa of the formulated particle the dominant parameter; the chemistry of each component, the structure–activity relationships over them, and the ApoE-driven corona that makes the liver the default destination are (Ch. 203).

Two additions to that account define what a model here is fitted to. Process is a design variable rather than a nuisance: microfluidic mixing of an ethanolic lipid phase with an aqueous nucleic-acid phase at a given flow-rate ratio and total flow rate sets size, polydispersity and encapsulation efficiency, so the same four lipids at the same ratios, mixed differently, are a different particle. And organ selectivity is reachable by composition alone — a fifth, permanently charged lipid shifts delivery to lung or spleen by changing the corona — with no mechanistic account of which proteins and which receptors carry the shift, so extrahepatic design is an empirical search over composition, which is what makes an interpretable model more useful here than a more accurate opaque one.

## High-throughput barcoded screens

The experimental design that makes LNP screening scalable is DNA barcoding: each formulation encapsulates a unique barcode oligonucleotide, formulations are pooled and co-administered, and tissues are sequenced to recover barcode abundance per organ. Hundreds of formulations per animal, with internal controls.

The critical caveat: barcode recovery measures *biodistribution*, not functional delivery. A particle that accumulates in an organ and never escapes an endosome produces barcode reads. Functional pooled screens address this with a Cre-reporter design — each formulation carries Cre mRNA, tissues from a reporter mouse are sorted for recombined cells, and barcodes are recovered from the recombined population only — which measures cytosolic delivery and is the readout that correlates with therapeutic effect. Screens that report only barcode biodistribution and screens that report functional delivery are measuring different things, and the correlation between them is modest.

```python
import numpy as np, pandas as pd

def analyse_barcoded_screen(counts: pd.DataFrame, input_pool: pd.Series,
                            tissue_col="tissue", animal_col="animal"):
    """Normalised enrichment per (formulation, tissue), with animal as a blocking factor.

    counts: long frame with columns [formulation, tissue, animal, reads]
    input_pool: reads per formulation in the injected pool
    """
    df = counts.copy()
    # Within-sample compositional normalisation: counts are relative, not absolute.
    df["cpm"] = df.groupby([tissue_col, animal_col])["reads"].transform(
        lambda r: 1e6 * r / r.sum())
    df["input_cpm"] = df["formulation"].map(1e6 * input_pool / input_pool.sum())
    df["log_enrich"] = np.log2((df["cpm"] + 1) / (df["input_cpm"] + 1))
    # Centre per animal-tissue so between-animal recovery differences do not
    # appear as formulation effects.
    df["z"] = df.groupby([tissue_col, animal_col])["log_enrich"].transform(
        lambda x: (x - x.mean()) / (x.std() + 1e-9))
    out = df.groupby(["formulation", tissue_col]).agg(
        mean_z=("z", "mean"), sd_z=("z", "std"), n=("z", "size")).reset_index()
    # Selectivity: a formulation's z in the target organ minus its z in liver.
    piv = out.pivot(index="formulation", columns=tissue_col, values="mean_z")
    if "liver" in piv:
        for t in piv.columns:
            if t != "liver":
                out.loc[out[tissue_col] == t, "selectivity"] = (
                    piv[t] - piv["liver"]).reindex(
                        out.loc[out[tissue_col] == t, "formulation"]).values
    return out
```

Compositional normalization is not optional. Barcode counts are relative abundances within a sample; a formulation's apparent enrichment in an organ depends on what else was recovered there, so an unnormalized comparison across tissues with different total recovery is uninterpretable (Ch. 12 covers the same issue for sequencing counts generally).

## Models

Three model classes, matching three design questions.

**Ionizable-lipid generation.** Given a synthesizable chemical space, propose new ionizable lipids. Deep generative models over reaction-constrained chemical space are the right formulation here — ionizable lipids are made by a small number of reliable reactions (Michael addition of amines to acrylates, reductive amination, epoxide opening), so generation over *reaction templates and building blocks* guarantees synthesizability in a way that generation over molecular graphs does not. This is the same synthesizability-constrained generation problem as Track C's, with a smaller and better-defined reaction vocabulary.

**Formulation-to-activity regression.** Given composition, process parameters and lipid descriptors, predict delivery. The practically important property of this task is that the inputs are heterogeneous — molecular descriptors for the ionizable lipid, continuous molar ratios, categorical helper identity, continuous process parameters — and the response surface has strong interactions, so tree ensembles and gradient boosting are competitive with neural models and far easier to interpret. Deep-learning-accelerated screening of clinical-stage formulations has been used to prioritize candidates from large virtual libraries, with the model's role being triage of a space too large to formulate.

**Interpretable extrahepatic models.** Recent work on decoding extrahepatic targeting with interpretable machine learning addresses the specific question of which composition and chemistry features drive organ selectivity, rather than potency. Interpretability is the point: the actionable output is which axis to vary next, and a SHAP-style attribution over composition features gives that directly where a black-box potency score does not.

```python
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
import numpy as np

def fit_formulation_model(X, y, groups):
    """Predict delivery from formulation features.

    groups: the ionizable-lipid identity. Splitting on formulation rows leaks,
    because one lipid appears in many compositions; the lipid is the unit that
    a new design asks about.
    """
    gkf, scores, models = GroupKFold(n_splits=5), [], []
    for tr, te in gkf.split(X, y, groups):
        m = HistGradientBoostingRegressor(
            max_depth=6, learning_rate=0.05, max_iter=600,
            l2_regularization=1.0).fit(X[tr], y[tr])
        p = m.predict(X[te])
        scores.append(np.corrcoef(p, y[te])[0, 1])
        models.append(m)
    return models, float(np.mean(scores)), float(np.std(scores))
```

Grouping on the ionizable lipid is this field's version of the grouping problem in Ch. 423. A formulation dataset typically contains a modest number of distinct lipids in many compositions; a random row split trains and tests on the same lipid and reports a number that answers a question nobody asked.

## Safety and the cytotoxicity axis

Ionizable lipids are surfactants, and potency correlates with membrane disruption. Cytotoxicity is therefore a co-objective rather than a constraint to be checked afterwards, and until recently it was data-poor relative to potency — a public cytotoxicity dataset for ionizable LNPs, released specifically to support data-driven safe design, is the kind of resource that changes which objective can be modelled. Lipid biodegradability (ester linkages that hydrolyse) was the chemical response to the same problem and is now standard in clinical-stage lipids.

The immunological axis is separate: LNP-mediated complement activation-related pseudoallergy, anti-PEG antibodies that drive accelerated blood clearance and so cap repeat dosing — the PEG-lipid being also the component most implicated in immediate hypersensitivity reactions — and the intrinsic adjuvanticity of ionizable lipids, which is desirable in a vaccine and undesirable in a repeat-dosed therapeutic.

## What is not modelled

Endosomal escape, which is the rate-limiting step and releases only a few percent of internalized cargo (Ch. 203), is measured by few groups and by indirect methods (galectin recruitment assays, split-fluorophore cytosolic reporters). No formulation model in the literature predicts escape efficiency as such; models predict functional delivery, which is the product of uptake and escape, and therefore cannot say which to improve. This is the measurement that would most change LNP design, and the argument for it is the same one as for capsids: the field optimizes what it can measure, and the step it cannot measure is the one that limits it.
