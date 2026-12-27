# Chapter 405 - In-Silico Toxicology

- [Where computational toxicology is regulatorily accepted](#where-computational-toxicology-is-regulatorily-accepted)
- [ICH M7: the worked case of accepted (Q)SAR](#ich-m7-the-worked-case-of-accepted-qsar)
- [Structural alerts beyond mutagenicity](#structural-alerts-beyond-mutagenicity)
- [Read-across](#read-across)
- [The boundary of regulatory acceptance](#the-boundary-of-regulatory-acceptance)

## Where computational toxicology is regulatorily accepted

Computational toxicology occupies a narrow band of regulatory acceptance, and the boundary is sharp. For one application — mutagenic impurities in pharmaceuticals — a (Q)SAR prediction can **replace** a test. Everywhere else it informs internal decisions and supports but does not substitute for an animal or in vitro study.

That one application is ICH M7, and it is worth understanding precisely because it is the template any future expansion of regulatory acceptance will follow.

## ICH M7: the worked case of accepted (Q)SAR

ICH M7(R2) governs the assessment and control of DNA-reactive (mutagenic) impurities in pharmaceuticals. Its logic: an impurity present at trace level cannot practicably be tested for carcinogenicity, so classify it by structure and control it to a limit derived from a conservative risk extrapolation.

**The five impurity classes:**

| Class | Definition | Action |
|---|---|---|
| 1 | Known mutagenic carcinogen | control to a compound-specific limit |
| 2 | Known mutagen, carcinogenicity unknown (Ames-positive, no rodent data) | control to TTC-based limits |
| 3 | Alerting structure unrelated to the drug substance, no mutagenicity data | control to TTC limits, **or** run a bacterial mutagenicity assay (negative → Class 5; positive → Class 2) |
| 4 | Alerting structure shared with the drug substance or a related compound already shown nonmutagenic | treat as nonmutagenic |
| 5 | No structural alerts, or an alert with sufficient data showing no mutagenicity | treat as nonmutagenic |

**The two-methodology requirement** is the provision that makes computation dispositive. The guideline states that "two (Q)SAR prediction methodologies that complement each other should be applied", and specifies that one should be **expert rule-based** and the other **statistical-based**, both following the OECD validation principles. Concordant absence of alerts from both is sufficient to classify an impurity as Class 5 — that is, to conclude it is nonmutagenic without testing it.

The complementarity is methodological rather than cosmetic. An expert rule-based system (Derek Nexus, Toxtree, the OECD QSAR Toolbox alerts) encodes mechanistic knowledge of DNA-reactive chemistry: alkylating agents, aromatic amines and nitro compounds metabolized to nitrenium ions, epoxides, Michael acceptors, N-nitroso compounds, hydrazines. It generalizes by mechanism and fails on chemistry no expert has encoded. A statistical system (Sarah Nexus, CASE Ultra, Leadscope) learns from Ames data by fragment or descriptor correlation; it generalizes within its training chemistry and fails outside it. The two have genuinely different failure modes, which is why their concordance is informative.

**Expert knowledge** is defined in the guideline as a review of pre-existing data and other relevant information to evaluate the accuracy of the in-silico prediction, and may be applied to positive, negative, conflicting or inconclusive predictions. A documented expert review can override a prediction, and this is the mechanism that keeps the framework from being a pure algorithm.

**The threshold of toxicological concern** is **1.5 μg/day**, derived by linear extrapolation from the TD₅₀ to a 1-in-10⁶ incidence using the most sensitive species and tumour site, corresponding to a theoretical 10⁻⁵ excess lifetime cancer risk. The guideline itself describes the derivation as very conservative.

**Less-than-lifetime limits** distribute the cumulative lifetime dose (1.5 μg/day × 25,550 days ≈ 38.3 mg) across the treatment duration:

| Treatment duration | Daily intake |
|---|---|
| < 1 month | 120 μg/day |
| > 1 to 12 months | 20 μg/day |
| > 1 to 10 years | 10 μg/day |
| > 10 years to lifetime | 1.5 μg/day |

The N-nitrosamine contamination events in sartans, ranitidine and metformin from 2018 onward are what made this framework operationally prominent, and they also exposed its limits: the "cohort of concern" compounds (N-nitroso, azoxy and aflatoxin-like structures) are more potent than the generic TTC assumes and require compound-specific limits, which is why nitrosamine-specific acceptable-intake frameworks were developed alongside M7.

```python
"""ICH M7 classification from two complementary (Q)SAR predictions.
The function encodes the decision table; the expert review it calls out is
a human step and cannot be automated away."""
from dataclasses import dataclass
from typing import Literal, Optional

Call = Literal["positive", "negative", "out_of_domain", "equivocal"]

@dataclass
class ImpurityAssessment:
    impurity_id: str
    expert_rule_call: Call           # Derek Nexus / Toxtree
    statistical_call: Call           # Sarah Nexus / CASE Ultra / Leadscope
    ames_result: Optional[str] = None
    rodent_carc_data: bool = False
    shares_alert_with_api: bool = False
    api_shown_nonmutagenic: bool = False

def classify_m7(a: ImpurityAssessment):
    if a.ames_result == "positive":
        return {"class": 1 if a.rodent_carc_data else 2,
                "basis": "experimental mutagenicity",
                "expert_review_required": False}
    if a.ames_result == "negative":
        return {"class": 5, "basis": "negative bacterial mutagenicity assay",
                "expert_review_required": False}
    if a.shares_alert_with_api and a.api_shown_nonmutagenic:
        return {"class": 4, "basis": "alert shared with nonmutagenic API",
                "expert_review_required": False}

    calls = {a.expert_rule_call, a.statistical_call}
    if calls == {"negative"}:
        return {"class": 5, "basis": "concordant negative from two "
                                     "complementary (Q)SAR methodologies",
                "expert_review_required": False}
    if "positive" in calls:
        return {"class": 3, "basis": "alerting structure; control to TTC or test",
                "expert_review_required": True}
    # conflicting, equivocal, or either model out of applicability domain
    return {"class": 3,
            "basis": "non-concordant or out-of-domain prediction",
            "expert_review_required": True,
            "note": "a Class 5 call requires concordant negatives; "
                    "out-of-domain is not a negative"}
```

The last branch is the one that matters in practice. An out-of-domain prediction is not a negative prediction, and treating it as one is the commonest misuse of these systems. The applicability-domain output is part of the result.

## Structural alerts beyond mutagenicity

Alert systems exist for other endpoints and carry much less regulatory weight, because the underlying mechanisms are less uniform than DNA reactivity.

| Endpoint | Alerts | Mechanistic basis |
|---|---|---|
| Mutagenicity | alkylating agents, aromatic amines, nitroaromatics, epoxides, N-nitroso, hydrazines, azides | DNA adduct formation; uniform |
| Hepatotoxicity | quinones, thiophenes, furans, anilines, acyl glucuronide precursors, nitroaromatics | reactive metabolite formation; heterogeneous |
| Skin sensitization | Michael acceptors, SNAr electrophiles, acyl transfer agents, Schiff-base formers | covalent protein haptenation; reasonably uniform |
| Phospholipidosis | cationic amphiphiles (basic amine + high logP) | lysosomal accumulation; uniform and well predicted |
| Idiosyncratic DILI | no reliable alerts | mechanism unknown; alerts fail |

Skin sensitization is the second area where computation has real regulatory standing: the OECD adverse-outcome-pathway framework for skin sensitization defines four key events (haptenation, keratinocyte activation, dendritic cell activation, T-cell proliferation), each with a validated non-animal test method (DPRA, KeratinoSens, h-CLAT), and defined approaches combining them with in-silico predictions are accepted under OECD Guideline 497. This is the template for how an AOP plus a battery of assays plus computation can replace an animal test, and it took two decades.

Phospholipidosis is the cleanest structure–activity relationship in toxicology: a cationic amphiphilic structure — a basic amine with pKₐ > 8 and cLogP > 3 — accumulates in acidic lysosomes by ion trapping and inhibits phospholipases. Predicted with high accuracy from two descriptors, and avoidable by moving either one.

```python
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors

def phospholipidosis_risk(smiles: str, clogp_cut=3.0):
    """Cationic amphiphilic drug flag: a basic nitrogen plus lipophilicity.
    pKa is approximated by nitrogen class; use a real pKa predictor in anger."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    basic_n = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(N[!#6]);!$(N=*);!$(N#*);"
                                 "!$([N+]);!$(N[a]);!$(NC=[O,N,S])]")
    n_basic = len(mol.GetSubstructMatches(basic_n))
    clogp = Crippen.MolLogP(mol)
    return {"n_basic_amines": n_basic, "clogp": clogp,
            "cad_flag": n_basic >= 1 and clogp > clogp_cut,
            "remediation": "lower cLogP below 3, or reduce amine basicity "
                           "below pKa 8, or remove the basic centre"}
```

## Read-across

Read-across infers an endpoint for an untested substance from tested analogues. It is the dominant non-testing approach under REACH and is accepted for pharmaceutical impurities under M7's Class 4 provision.

A defensible read-across argument states: the analogues and why they are analogues (structural similarity *and* a shared mechanistic hypothesis), the endpoint data for each, the direction and magnitude of any trend, what differs between the target and the analogues, and why that difference does not change the endpoint. The ECHA Read-Across Assessment Framework formalizes this, and the most common reason a read-across is rejected is that similarity was asserted on a fingerprint Tanimoto score with no mechanistic argument.

Similarity thresholds are not transferable between endpoints. Two molecules differing by one methyl can have identical mutagenicity and 10-fold different hepatotoxicity, because the first depends on an electrophilic centre that the methyl does not touch and the second on a metabolic soft spot that it does. The relevant similarity is similarity *with respect to the mechanism*, which means similarity at the reactive centre and in the metabolic fate, not global structural similarity.

## The boundary of regulatory acceptance

Stated plainly, because it is routinely overstated in both directions:

**Accepted to replace testing:** mutagenicity of impurities under ICH M7, with two complementary methodologies and documented expert review. Skin sensitization under OECD GL497 defined approaches, as part of a battery with in chemico and in vitro methods.

**Accepted as supporting evidence, not as a replacement:** everything else. In-silico predictions appear in regulatory submissions for hERG, hepatotoxicity, carcinogenicity and developmental toxicity as part of a weight-of-evidence argument, and no agency accepts them in place of the corresponding study.

**Used internally and never submitted:** the large majority of predictive toxicology, including every machine-learning ADMET model in routine use at the discovery stage. Their value is in triaging compounds before any study is run, and their accuracy does not need to meet a regulatory bar for that purpose.

**What would be required to extend acceptance**, from the M7 and skin-sensitization precedents:

1. A mechanistically uniform endpoint, so that structure-based prediction has a coherent target.
2. A large, curated, public reference dataset with consistent protocols.
3. Models validated under the OECD principles: a defined endpoint, an unambiguous algorithm, a defined applicability domain, appropriate measures of goodness-of-fit and predictivity, and a mechanistic interpretation where possible.
4. Independent prospective validation, not retrospective cross-validation.
5. A defined role for expert review, with the criteria for overriding a prediction written down.
6. An orthogonal second methodology with a different failure mode.

Idiosyncratic hepatotoxicity fails at requirement 1 and will not be addressed by better models on the current data. The AOP-based approach of Ch. 407 is the attempt to satisfy requirement 1 by decomposing heterogeneous endpoints into mechanistically uniform key events.
