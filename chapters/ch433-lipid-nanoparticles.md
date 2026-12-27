# Chapter 433 - Lipid Nanoparticles

An LNP is a four-component formulation that encapsulates nucleic acid, is taken up by endocytosis, and releases its cargo into the cytosol when the endosome acidifies. It delivered the COVID-19 mRNA vaccines and the first systemic *in-vivo* CRISPR therapy, and it is the default modality for liver editing. Its design problem is unlike capsid engineering: the search space is chemistry × composition × process rather than sequence, the structure-activity relationship is non-additive across those axes, and the key functional step — endosomal escape — is both rate-limiting and almost never measured directly.

## Composition and what each component does

**Ionizable lipid** (~50 mol%) is the active component. It carries a tertiary amine with a pKa near 6.5: neutral at physiological pH 7.4, which limits circulation toxicity and complement activation, and protonated in the acidifying endosome, where the resulting cationic charge drives fusion with anionic endosomal lipids and membrane destabilization. The apparent pKa of the formulated particle, not of the free lipid, is the predictive quantity, and the window for hepatic delivery is narrow — roughly 6.2-6.8, with activity falling sharply outside it.

**Helper phospholipid** (~10 mol%; DSPC, or DOPE) sets bilayer phase behaviour. DOPE favours the inverted hexagonal phase and generally improves endosomal escape; DSPC gives more stable particles. The choice interacts with the ionizable lipid's own geometry, which is one of the non-additive couplings.

**Cholesterol** (~38.5 mol%) fills packing defects and modulates membrane fluidity. Cholesterol analogues with modified sterol rings alter endosomal trafficking and have produced measurable delivery gains, which is a reminder that the "structural" components are not inert.

**PEG-lipid** (~1.5 mol%) controls particle size during formation and provides steric stabilization in circulation. It is also the component that limits repeat dosing, because anti-PEG antibodies drive accelerated blood clearance, and the component most implicated in immediate hypersensitivity reactions. PEG molar fraction has an outsized effect on size and on biodistribution relative to its small share of the formulation.

**Process** matters as much as composition. Microfluidic mixing of an ethanolic lipid phase with an aqueous nucleic-acid phase at a specified flow-rate ratio and total flow rate determines particle size, polydispersity and encapsulation efficiency. The same four lipids at the same ratios, mixed differently, are a different particle.

## The protein corona and why the liver

Systemically administered LNPs adsorb serum proteins. Apolipoprotein E binds preferentially to many ionizable-lipid formulations and is recognized by hepatic LDL receptor, so ApoE adsorption is the mechanism of hepatocyte tropism. This is why liver delivery is easy and everything else is hard: the default biodistribution is set by a serum protein, not by a targeting ligand.

Selective organ targeting (SORT) exploits this by adding a fifth, charged lipid: a permanently cationic lipid shifts delivery to lung, an anionic lipid to spleen, with the shift attributable to a change in corona composition rather than to receptor engagement. The effect is reproducible and striking, and the mechanistic account — which corona proteins and which receptors — remains incomplete, which is why extrahepatic LNP design is still largely empirical.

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

The immunological axis is separate: LNP-mediated complement activation-related pseudoallergy, anti-PEG responses, and the intrinsic adjuvanticity of ionizable lipids, which is desirable in a vaccine and undesirable in a repeat-dosed therapeutic.

## What is not modelled

Endosomal escape, which is the rate-limiting step, is measured by few groups and by indirect methods (galectin recruitment assays, split-fluorophore cytosolic reporters). Published efficiency estimates put cytosolic release at a low single-digit percentage of internalized cargo. No formulation model in the literature predicts escape efficiency as such; models predict functional delivery, which is the product of uptake and escape, and therefore cannot say which to improve. This is the measurement that would most change LNP design, and the argument for it is the same one as for capsids: the field optimizes what it can measure, and the step it cannot measure is the one that limits it.
