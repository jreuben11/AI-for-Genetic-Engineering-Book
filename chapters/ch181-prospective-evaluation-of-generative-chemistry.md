# Chapter 181 - Prospective Evaluation of Generative Chemistry

- [What a prospective claim must contain](#what-a-prospective-claim-must-contain)
- [Reading the de novo design literature](#reading-the-de-novo-design-literature)
- [Clinical-stage molecules](#clinical-stage-molecules)
- [Designing a prospective test](#designing-a-prospective-test)
- [How to read a "designed by AI" claim](#how-to-read-a-designed-by-ai-claim)

Every method in Part XX is evaluated retrospectively on benchmarks whose defects Ch. 173 catalogues. The only evidence that settles anything is what was synthesized, measured, and what happened next. That evidence exists, it is thinner than the literature implies, and reading it correctly requires knowing which comparison each number is against.

## What a prospective claim must contain

A campaign report is interpretable only with all of the following, and most published reports omit at least two:

1. **The full designed set**, not the synthesized subset. If 1,000 molecules were generated and 20 synthesized, the selection of those 20 was done by a chemist, and the chemist's filter is part of the method.
2. **Synthesis outcome.** How many were attempted, how many succeeded, at what cost and over what timeline.
3. **Assay outcome for everything made**, including the inactives, at a stated concentration and assay.
4. **The activity threshold**, set before the assay. A hit rate computed against a threshold chosen afterwards is not a hit rate.
5. **A comparison arm.** Random or diversity selection from the same accessible chemical space, under the same synthesis and assay protocol, or at minimum the project's own historical hit rate for that target class. Without a denominator, "4 of 20 were active" is uninterpretable: against a 1% library baseline it is a result; against a 20% baseline for a well-precedented kinase it is not.
6. **Novelty relative to known chemistry**, measured — similarity of the hits to the target's known ligands, and whether the hits are in the patent literature.
7. **Potency relative to known ligands.** A 10 μM de novo hit against a target with 1 nM clinical compounds has demonstrated a pipeline, not a molecule.
8. **What the generator contributed** beyond the structure, the reward model and the chemist. Where a docking-based reward was used, the campaign is partly a virtual screen (Ch. 169), and the relevant comparison is against screening the same library with the same scoring function.

## Reading the de novo design literature

Reported generative campaigns cluster into three kinds, with different evidential weight.

**Rediscovery.** The model proposes molecules resembling known actives for the target, which are then confirmed. Demonstrates that the pipeline runs; demonstrates nothing about discovery, because the known actives were in the training data or in the reward model's.

**Hit-finding against a precedented target.** A generative model proposes molecules for a target with existing chemical matter; some are active. Hit rates in the tens of percent are reported, and are credible — but a precedented target is also one where ultra-large docking (Ch. 169), similarity search from known actives, and analogue enumeration all work. The comparison arm decides whether the generator added anything, and it is usually absent.

**Hit-finding against an unprecedented target or site.** The case that would settle the question, and the rarest.

Two structural problems recur in the reporting. First, **the generator is rarely the only method in the pipeline**: published campaigns typically generate, filter by predicted properties, dock, filter by a chemist's inspection, and then synthesize. Attribution to the generative step requires an ablation nobody runs. Second, **negative campaigns are not published**, so the visible hit-rate distribution is the upper tail of the true one.

## Clinical-stage molecules

The strongest available evidence is the clinical record, because it is public, dated, and has a regulatory paper trail. Read it with care about what "AI-designed" means in each case: the label covers target identification by data mining, lead optimization with QSAR, de novo structure generation, and antibody design, which are different claims.

**Rentosertib (ISM001-055 / INS018_055)**, Insilico Medicine, is the clearest case of a molecule whose target and structure both came from a generative pipeline. A selective inhibitor of TNIK, with TNIK nominated as an idiopathic-pulmonary-fibrosis target by the company's target-discovery system and the molecule designed with its generative platform (Pharma.AI); the discovery history was published in *Nature Biotechnology* (March 2024). It progressed from target discovery through Phase 0 and Phase 1 in under 30 months.

The Phase IIa result (GENESIS-IPF), published in *Nature Medicine* in 2025: a multicentre, double-blind, placebo-controlled randomized trial, 71 IPF patients across 22 sites in China, enrolled July 2023 to June 2024, randomized to placebo, 30 mg once daily, 30 mg twice daily or 60 mg once daily for 12 weeks. The primary endpoint was the incidence of treatment-emergent adverse events and was met. Forced vital capacity, a secondary endpoint, changed by **+98.4 mL in the 60 mg once-daily arm against −20.3 mL on placebo** over 12 weeks, reported as dose-dependent. These FVC figures are from the company's announcement of the publication; per-arm sample sizes, p-values and confidence intervals are not in that source. A Phase III trial (GENESIS-IPF-3) dosed its first patient on 9 September 2026.

Treat that as what it is: a positive, small, 12-week secondary-endpoint signal on a target nominated computationally, in a Phase III that has not read out. It is the best evidence the field has, and it is not yet an approved drug — no AI-discovered drug had completed Phase III as of the *Nature Medicine* publication.

Insilico's own process figures, which are the more transferable claim: across 22 nominated candidates from 2021 to 2024, 12–18 months on average from project initiation to preclinical candidate nomination against a typical 2.5–4 years, with **about 60–200 molecules synthesized and tested per project**. That last number is the one to remember. Conventional medicinal-chemistry campaigns typically synthesize $10^3$–$10^4$ compounds to reach a candidate; if 60–200 is reproducible, the contribution of computational design is a reduction in compounds made, not an increase in hit quality — which is exactly the economics Ch. 156 predicts should matter.

**The broader clinical record** is mixed and still young:

- **DSP-1181** (Exscientia with Sumitomo Dainippon), a 5-HT$_{1A}$ agonist for obsessive–compulsive disorder, entered Phase I in Japan in January 2020 as the first widely publicized "AI-designed" molecule in trials.
- **Recursion** (which merged with Exscientia in 2024) has REC-4881 (MEK1/2, familial adenomatous polyposis) in Phase 2 with a sponsor-reported median polyp-burden reduction of 43% at week 13, and REC-617 (CDK7) in Phase 1/2 with one confirmed partial response in platinum-resistant ovarian cancer. It discontinued REC-2282, REC-994 and REC-3964 in May 2025. EXS74539/REC-4539 (LSD1) was paused in May 2025 and restarted in a new trial in April 2026.
- **EXS4318** (PKC-θ, Exscientia/BMS) was discontinued by BMS in October 2025 in a cost-cutting programme.
- **SGR-1505** (Schrödinger, MALT1) is in Phase 1 with a 22% overall response rate; **IAM1363** (Iambic, HER2) reports preliminary partial responses in 28% of 18 evaluable patients, sponsor-reported; **GB-0895** (Generate:Biomedicines, anti-TSLP antibody) reached Phase 3 in December 2025; **RLY-2608** (Relay, PI3Kα) is in Phase 3.

Aggregate statistics, each with its own caveat: a 2024 Boston Consulting Group analysis reported Phase 1 success of 80–90% for AI-discovered molecules — well above the historical average — with Phase 2 success around 40%, comparable to historical rates and on a small sample. A 2025 *Nature Medicine* analysis states that AI-discovered drugs have experienced similar levels of Phase 2 failure as non-AI-discovered drugs. A 2026 ASCO/JCO abstract counts 117 AI-enabled assets in interventional trials, of which 60 (51.3%) had completed Phase 1 and 8 (6.8%) Phase 2 — completion shares, not success rates.

The pattern this supports: **computational design appears to improve the probability of surviving Phase 1 and not the probability of surviving Phase 2.** Phase 1 failure is largely a safety and pharmacokinetics problem, which is what ADMET and property optimization address (Ch. 161, Ch. 180). Phase 2 failure is largely a target-validation problem — the molecule engaged its target and the target did not drive the disease — and no amount of chemical design addresses that. This is the least surprising possible result and it is the one the data shows.

## Designing a prospective test

A test that would move the field's position, at a cost a single group can bear:

1. **Pick a target with a measured inactive set** — an assay where both actives and inactives were determined, so the baseline hit rate is known rather than assumed (LIT-PCBA-style, Ch. 164).
2. **Pre-register.** The generation protocol, the selection rule, the number of compounds, the assay and the activity threshold, deposited before synthesis.
3. **Run the comparison arm concurrently**: $n$ compounds from the generator and $n$ from ultra-large docking of a catalogue, selected by the same chemist under the same rules, synthesized and assayed in the same run. Any other comparison confounds the generator with the pipeline.
4. **Make everything selected.** Do not drop compounds that fail synthesis and report the rest.
5. **Report the full table** — every compound, its predicted score, its synthesis outcome, its measured activity.
6. **Report ligand efficiency and similarity to known actives** for every hit.

The handful of campaigns that approach this standard are the ones worth citing, and the Mac1 co-folding study (Ch. 167) is the model for how it is done on the scoring side: hundreds of post-cut-off complexes, prospective screens against three additional targets, a baseline predictor to beat, and a negative result reported alongside the positive one.

## How to read a "designed by AI" claim

A checklist, in descending order of how often the answer is unsatisfying:

- **What did the model actually output?** A target, a scaffold, an R-group, a full structure, or a ranking of a catalogue? These are very different contributions, labelled identically.
- **What was the reward?** If it was docking, the campaign is a virtual screen with a generative sampler, and Ch. 169's comparisons apply.
- **How many molecules did a human filter, and on what grounds?** The chemist's rejection rate is the model's error rate on criteria the model did not encode.
- **How many were made, and how many were in a catalogue already?** A design that turns out to be purchasable was not designed.
- **What is the comparison arm?** If none, the hit rate is a number without a denominator.
- **Is the potency competitive with the target's known chemistry?** If not, the claim is about the pipeline.
- **Is the negative result from the same group available?** Groups that report only successes are reporting a selected sample of their own work.

The defensible current statement about generative chemistry, as of late 2026: it produces molecules that can be made and that are sometimes active, it has contributed to at least one molecule with a positive Phase IIa secondary endpoint and an ongoing Phase III, its clearest measured benefit is a reduction in the number of compounds synthesized per candidate rather than an improvement in hit quality, and the retrospective benchmark literature substantially overstates all of this. The discipline that would close the gap — pre-registration, concurrent comparison arms, full reporting — is available and is not yet standard.
