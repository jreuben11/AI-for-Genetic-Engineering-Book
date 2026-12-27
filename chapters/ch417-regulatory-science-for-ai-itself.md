# Chapter 417 - Regulatory Science for AI Itself

- [The credibility assessment framework](#the-credibility-assessment-framework)
- [Lifecycle and change control](#lifecycle-and-change-control)
- [A qualified tool versus an accepted result](#a-qualified-tool-versus-an-accepted-result)
- [What acceptance would require, by method](#what-acceptance-would-require-by-method)

Three regimes govern machine learning in drug development and they are frequently conflated. Which one applies is determined by what the model's output is used for, not by what the model is.

| Regime | What is regulated | Mechanism | Change control |
|---|---|---|---|
| AI as or in a medical device | The software itself, as a product | 510(k), De Novo or PMA | Predetermined change control plan |
| AI generating evidence in a drug submission | Not the model; the conclusion it supports | Credibility assessment within the application | Locked for the submission unless a plan is agreed |
| AI in discovery | Nothing | None | None |

The third row is explicit. The FDA's January 2025 draft guidance *Considerations for the Use of Artificial Intelligence To Support Regulatory Decision-Making for Drug and Biological Products* (Draft Level 1, docket FDA-2024-D-4689, non-binding, still in draft as of late 2026) states that AI used in drug discovery is outside its scope, as is AI for operational efficiencies that do not affect patient safety, drug quality, or the reliability of nonclinical or clinical study results. Cybersecurity is outside the scope but is to be considered.

Most of the methods in this book fall in that third row. A generative model that proposes a molecule, a structure predictor that produces a binding mode, a target-prioritisation graph — none of these is reviewed, because none of their outputs is submitted as evidence. The molecule is reviewed. This is the single most useful fact in the chapter: the regulatory burden attaches at the point where a model's output replaces a measurement, and almost nothing in discovery does that.

## The credibility assessment framework

The draft guidance sets out seven steps, in this order.

1. Define the Question of Interest.
2. Define the Context of Use for the AI Model.
3. Assess the AI Model Risk.
4. Develop a Plan to Establish AI Model Credibility Within the Context of Use.
5. Execute the Plan.
6. Document the Results of the Credibility Assessment Plan and Discuss Deviations From the Plan.
7. Determine the Adequacy of the AI Model for the Context of Use.

The question of interest is the specific regulatory question — not the modelling task. The context of use "defines the specific role and scope of the AI model used to address a question of interest", which is narrower than the model's capability: the same model has a different COU when it screens candidates for a trial than when it adjudicates an endpoint.

Model risk is the product of two factors, each rated independently. **Model influence** is the weight of evidence contributed by the model relative to other evidence addressing the question. **Decision consequence** is the significance of an adverse outcome resulting from an incorrect decision, and the guidance is explicit that it is assessed independently of the context of use. Risk rises as either rises, so a model carrying all the evidential weight for a low-consequence decision and a model carrying a small share of the weight for a high-consequence decision can land in the same band for different reasons, and the credibility evidence they need differs accordingly.

```python
INFLUENCE = {"low": 1, "medium": 2, "high": 3}
CONSEQUENCE = {"low": 1, "medium": 2, "high": 3}

EVIDENCE = {
    "low": [
        "Describe the model, its inputs and its intended use",
        "Report performance on a held-out set from the development data",
    ],
    "medium": [
        "Document data provenance, curation and train/test separation",
        "Evaluate on data independent of development, matched to the COU population",
        "State the applicability domain and how out-of-domain inputs are handled",
        "Report calibration and uncertainty, not point estimates alone",
    ],
    "high": [
        "Prospective or externally held-out evaluation in the COU population",
        "Subgroup performance across the populations the decision will affect",
        "Sensitivity analysis over preprocessing, hyperparameters and random seeds",
        "Life-cycle maintenance plan: drift monitoring, retraining triggers, "
        "and the acceptance criteria for a retrained model",
        "Engagement with the review division before the plan is executed",
    ],
}


def model_risk(influence: str, consequence: str) -> dict:
    i, c = INFLUENCE[influence], CONSEQUENCE[consequence]
    score = i * c
    band = "low" if score <= 2 else ("medium" if score <= 4 else "high")
    required, seen = [], set()
    for level in ("low", "medium", "high"):
        for item in EVIDENCE[level]:
            if item not in seen:
                required.append(item)
                seen.add(item)
        if level == band:
            break
    return {
        "influence": influence,
        "decision_consequence": consequence,
        "risk_band": band,
        "evidence_items": len(required),
        "adds_at_this_band": EVIDENCE[band],
    }


CASES = [
    ("QSAR for a mutagenic impurity under ICH M7", "high", "medium"),
    ("Prognostic covariate adjustment, locked and treatment-blind", "low", "high"),
    ("Pre-screening patients for trial eligibility", "medium", "low"),
    ("Digital endpoint replacing a clinician-rated scale", "high", "high"),
    ("In silico model replacing an animal toxicology study", "high", "high"),
]
for label, infl, cons in CASES:
    r = model_risk(infl, cons)
    print(f"{r['risk_band']:6s} ({r['evidence_items']} evidence items)  {label}")
```

```
high   (11 evidence items)  QSAR for a mutagenic impurity under ICH M7
medium (6 evidence items)  Prognostic covariate adjustment, locked and treatment-blind
low    (2 evidence items)  Pre-screening patients for trial eligibility
high   (11 evidence items)  Digital endpoint replacing a clinician-rated scale
high   (11 evidence items)  In silico model replacing an animal toxicology study
```

The grid thresholds and the evidence lists are a reading of the guidance, not text from it; the guidance describes the two factors and requires a risk-proportionate plan without publishing a matrix. The useful discipline is that the two axes are separated. The second case is instructive: prognostic covariate adjustment affects a pivotal efficacy conclusion, so decision consequence is high, yet a score locked before unblinding and computed without treatment assignment cannot bias the treatment effect — only its precision — so model influence on the estimate is low, and the band falls accordingly (Ch. 412). Pre-screening lands lower still, despite acting on patients, because a missed candidate is a recruitment cost rather than an adverse outcome and every inclusion is adjudicated by a human — but that holds only while exclusions are reviewed, and a screen that excludes without review has a different consequence rating. A model's risk is not read off the importance of the trial.

## Lifecycle and change control

A model that is retrained is a different model, and the regulatory question is whether the change invalidates the credibility already established.

On the device side this is handled by a predetermined change control plan. The FDA finalised *Marketing Submission Recommendations for a Predetermined Change Control Plan for Artificial Intelligence-Enabled Device Software Functions* in December 2024 (Federal Register notice of 4 December 2024). A PCCP is authorised as part of the marketing submission and has three parts: a description of the specific modifications planned, a modification protocol specifying how each will be developed, validated and implemented, and an impact assessment of the benefits and risks of each modification and how the protocol mitigates them. Changes inside the authorised plan can be made without a new submission; changes outside it cannot. The plan is therefore a commitment made in advance about what kinds of change are anticipated — which is the opposite of continuous unsupervised learning, and in practice PCCPs cover retraining on new data within a specified distribution rather than changes to the model's intended use or its architecture.

On the drug side there is no equivalent mechanism. The default is that the model is locked for the submission: the weights, the preprocessing, the version and the random seed are fixed and recorded, and the credibility assessment describes that artefact. Where a model will be updated during the programme, the plan for doing so is a matter for discussion with the review division before the evidence is generated, which is step 4 of the framework rather than an afterthought.

Three practices make the lock meaningful rather than nominal. Pin the full computational environment, not only the weights — a change in a numerical library can move a prediction. Record the exact inputs for every prediction submitted, so a reviewer can reproduce the specific output rather than the aggregate performance. And distinguish the frozen model from the monitoring that surrounds it: drift detection on the input distribution can run continuously without changing the model, and is the evidence that the applicability domain still holds.

## A qualified tool versus an accepted result

These are distinct and the difference determines how much work a sponsor has to redo.

A result is accepted when a reviewer agrees, within one application, that the model's output supports the conclusion drawn from it. Nothing carries over; the next sponsor starts from the beginning.

A tool is qualified when a regulator has accepted it for a stated context of use across applications. The FDA's Drug Development Tool qualification programmes do this for biomarkers, clinical outcome assessments and animal models; the EMA's qualification of novel methodologies does the same, and its qualification of stride velocity 95th centile as a secondary endpoint in Duchenne muscular dystrophy (Ch. 412) is the worked example for a digital measure. A qualified tool is usable by any sponsor inside the qualified COU without re-establishing it.

Only one place in the regime lets a computational prediction substitute for an experiment by rule. ICH M7(R2) states that "Two (Q)SAR prediction methodologies that complement each other should be applied" to assess bacterial mutagenicity of impurities — one expert rule-based and one statistical, both OECD-validated — and that two negative predictions with no structural alert are sufficient to conclude the impurity is of no mutagenic concern without running an Ames test (Ch. 405). That is the whole of it. The conditions attached are instructive about what acceptance costs: the methodologies are specified, their validation is specified, expert knowledge may be used to override but must be documented and justified, and an out-of-domain prediction is not a negative. Nothing in protein structure prediction, binding affinity, toxicity beyond this endpoint, or efficacy has an equivalent.

## What acceptance would require, by method

| Method | Regime | What a submission would need |
|---|---|---|
| Generative design of a molecule | None | The molecule's own data |
| Structure prediction for a target | None | Nothing; it informs chemistry, not evidence |
| QSAR for mutagenic impurities | Evidence, high risk | ICH M7's two complementary methodologies, domain statement |
| In silico tox replacing a study | Evidence, high risk | Prospective concordance in the relevant species and endpoint; no current precedent |
| PBPK for a DDI claim or dose | Evidence, medium to high | Verification against observed clinical data, prediction within stated fold-error |
| Prognostic covariate adjustment | Evidence, medium | Locked, treatment-blind, pre-specified in the SAP |
| Digital endpoint algorithm | Evidence, high; or device | Analytical and clinical validation; qualification is the durable route |
| Trial eligibility pre-screening | Evidence, low to medium | Recall at operating point, subgroup performance, human adjudication of exclusions |
| Clinical decision support at the point of care | Device | 510(k), De Novo or PMA; PCCP for planned updates |
| Manufacturing process control | Evidence, via CMC | Process validation; the model is part of the control strategy |

The pattern across the table is that the regulatory question is never "is this model good" but "what would be believed on this model's word, and what happens if it is wrong". A method whose output is checked by an experiment before anything is concluded from it carries almost no burden, however sophisticated. A method whose output replaces an experiment carries the burden of that experiment, and the only endpoint where that transfer has actually been granted is bacterial mutagenicity of impurities, with two independent methodologies and a documented applicability domain.
