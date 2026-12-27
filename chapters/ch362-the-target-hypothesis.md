# Chapter 362 - The Target Hypothesis

- [What a target is, and what it is not](#what-a-target-is-and-what-it-is-not)
- [Mechanism of action and the direction problem](#mechanism-of-action-and-the-direction-problem)
- [Modality fit](#modality-fit)
- [The historical record of confident target calls that failed](#the-historical-record-of-confident-target-calls-that-failed)
- [Why target choice dominates programme risk](#why-target-choice-dominates-programme-risk)
- [What a target hypothesis document should contain](#what-a-target-hypothesis-document-should-contain)

A drug programme begins with a claim of the form: *modulating protein X in direction Y, in tissue Z, in patients selected by criterion W, will change clinical outcome E*. That claim is the target hypothesis. Every computational method in this track either sharpens it, tests it, or builds a molecule that acts on it. Nothing downstream repairs a false one.

## What a target is, and what it is not

"Target" is used loosely for three distinct objects, and conflating them causes most of the confusion in target-discovery papers.

**The molecular entity.** A specific protein isoform, in a specific conformational or post-translationally modified state, in a specific complex. KRAS is not a target; KRAS G12C in its GDP-bound state, accessible via the switch-II pocket, is. BTK is not a target; the ATP site of BTK is one target and the BTK protein as a degradation substrate is another, and they fail differently under the C481S resistance mutation.

**The perturbation.** Inhibition, activation, degradation, stabilization, relocalization, or isoform switching. A gene knockout tests complete loss of all functions of all isoforms, permanently, from the moment of knockout. A reversible occupancy-driven inhibitor tests partial loss of one function, for hours, in an adult. These are different hypotheses about the same gene, and a screen that supports the first frequently fails to support the second (Ch. 366).

**The therapeutic context.** Indication, patient subgroup, line of therapy, tissue of action, duration of exposure. The same molecular hypothesis can be right in one indication and wrong in another: anti-IL-17 is effective in psoriasis and worsens Crohn's disease, because IL-17 is pathogenic at the skin and barrier-protective at the gut epithelium.

A target package that specifies only the gene symbol has specified roughly a third of the hypothesis.

## Mechanism of action and the direction problem

Human genetics and functional genomics are usually direction-agnostic: an association between a locus and a disease says that variation in that gene changes risk, not which direction of pharmacological intervention reduces it. Resolving direction requires either an allelic series with a known functional consequence (Ch. 363) or a mechanistic model.

The archetype is *PCSK9*. Gain-of-function variants cause autosomal dominant hypercholesterolaemia; loss-of-function variants, found at ~2% frequency in African-ancestry cohorts, reduce LDL cholesterol and coronary events lifelong, with no discernible cost in homozygous null carriers. The direction, the tissue, the biomarker, the dose-response and the safety margin were all legible in human genetics before a molecule existed. The two approved antibodies and the approved siRNA all reproduce the LOF phenotype.

The counter-archetype is *CETP*. Loss-of-function variants raise HDL cholesterol, and HDL is inversely associated with coronary disease. Three CETP inhibitors failed in Phase III: torcetrapib on off-target mineralocorticoid toxicity, dalcetrapib and evacetrapib on futility despite large HDL increases. The genetic signal was real; the causal interpretation of the biomarker was not. Mendelian randomization on HDL cholesterol itself subsequently found no causal effect on coronary disease, while the LDL-lowering effect of CETP variants did track outcomes — which is why anacetrapib showed a small event reduction proportional to its LDL effect, not its HDL effect. The lesson is that the direction must be established against the clinical endpoint, not against an intermediate the field has grown attached to.

## Modality fit

A target hypothesis is only actionable if some modality can execute the required perturbation at the required site with an acceptable exposure profile. The decision tree is covered in Ch. 391; the point here is that it belongs *inside* target selection, not after it.

| Required perturbation | Candidate modalities | Binding-site requirement |
|---|---|---|
| Inhibit enzyme/receptor activity | small molecule, antibody (extracellular), peptide | defined pocket or orthosteric site |
| Remove protein | degrader, siRNA, ASO, CRISPR | ligandable surface (degrader) or sequence (nucleic acid) |
| Restore lost function | enzyme replacement, gene therapy, readthrough, splice switching | none, or splice site |
| Block a protein–protein interface | antibody, macrocycle, molecular glue | flat, large interface |
| Rewire localization | glue, bifunctional | two ligandable surfaces |

An intracellular transcription factor that must be inhibited, has no pocket, and is required in healthy tissue is a hypothesis without a modality. Recognizing that at nomination costs a meeting; recognizing it after two years of hit-finding costs a programme.

## The historical record of confident target calls that failed

Target invalidation is the dominant cause of Phase II failure. Analyses of pipeline attrition consistently attribute the largest single share of Phase II and Phase III terminations to insufficient efficacy rather than to safety, formulation or commercial factors. AstraZeneca's longitudinal review of its own small-molecule projects from 2005 to 2010 (Cook et al., *Nat Rev Drug Discov* 2014;13:419–431) distilled the determinants of success into five, of which the first is "the right target"; the framework exists because the link between target and disease, rather than molecule quality, was where their projects failed. The molecules in these failures were generally fine: potent, selective, well-exposed, with demonstrated target engagement.

Canonical examples, each instructive for a different reason:

- **BACE1 in Alzheimer's disease.** Verubecestat, atabecestat, lanabecestat and elenbecestat all achieved profound, dose-dependent CSF Aβ reduction — unambiguous target engagement — and all failed, several with cognitive worsening versus placebo. The target was engaged; the amyloid-production hypothesis at that stage of disease was not supported. Genetic support existed (the *APP* A673T protective variant), but it acts from birth, not from age 70.
- **Anti-IL-17 in Crohn's disease.** Context-dependent biology, discussed above.
- **Dickkopf-1, sclerostin and bone.** Romosozumab works, but carries a cardiovascular signal absent from the genetics as originally read, because sclerostin is expressed in vascular tissue.
- **p38 MAPK in rheumatoid arthritis.** More than a dozen inhibitors reached the clinic with convincing preclinical packages. All failed on tachyphylaxis and hepatotoxicity; feedback through MKK and the upstream kinases restores cytokine output within weeks, something no acute preclinical model captured.
- **Reproducibility of the preclinical base.** Amgen's attempt to reproduce 53 landmark oncology papers confirmed 6; Bayer's internal audit reproduced roughly a quarter of 67 target-validation projects. Neither was published with per-target detail, which limits what can be concluded, but the direction is consistent with the attrition data.

## Why target choice dominates programme risk

Let $p_{\text{target}}$ be the probability that the target hypothesis is true and $p_{\text{mol}}$ the probability that a molecule meeting the target product profile can be found and developed. End-to-end success is roughly their product, but the two are not symmetric in cost or in reducibility.

$p_{\text{mol}}$ is attacked by every method in Track C: generative design, affinity prediction, ADMET models, synthesis planning. These have made the molecule problem substantially cheaper and faster. They do not move $p_{\text{target}}$ at all.

$p_{\text{target}}$ is attacked by human genetics (Ch. 363), functional genomics (Ch. 366), and evidence aggregation (Ch. 364), all of which are slower, noisier, and much harder to industrialize. This asymmetry is why the measured gains from AI-enabled discovery so far concentrate in preclinical timeline compression and not in clinical success rates (Ch. 415, Ch. 416).

A simple sensitivity calculation makes the point. The reference phase-transition probabilities are those of BIO/Informa/QLS Advisors, *Clinical Development Success Rates 2011–2020*, computed over 12,728 phase transitions in 9,704 development programmes across 1,779 companies between January 2011 and November 2020: Phase I→II 52.0% (n = 4,414), II→III 28.9% (n = 4,933), III→filing 57.8% (n = 1,928), filing→approval 90.6% (n = 1,453), giving an overall 7.9% likelihood of approval from Phase I. Asking what each lever buys:

```python
import numpy as np

# BIO/Informa/QLS 2011-2020, all diseases, all modalities
BASE = {"I_II": 0.520, "II_III": 0.289, "III_NDA": 0.578, "NDA_APP": 0.906}

def pos(p):
    return float(np.prod(list(p.values())))

base = pos(BASE)

# Lever 1: better molecules. Affects Phase I (tolerability, PK) only.
mol = dict(BASE, I_II=min(0.90, BASE["I_II"] * 1.6))

# Lever 2: better targets. Genetic support acts mainly on efficacy readouts,
# i.e. II->III and III->NDA. Minikel et al. 2024 report per-phase relative
# success >2 for most sources; use 2.0 on the two efficacy transitions.
tgt = dict(BASE, II_III=min(0.90, BASE["II_III"] * 2.0),
                 III_NDA=min(0.95, BASE["III_NDA"] * 1.3))

for name, p in [("base", BASE), ("better molecules", mol), ("better targets", tgt)]:
    print(f"{name:>18}: PoS = {pos(p):.3f}  ({pos(p)/base:.2f}x)")
```

```
              base: PoS = 0.079  (1.00x)
  better molecules: PoS = 0.126  (1.60x)
    better targets: PoS = 0.205  (2.60x)
```

The multipliers here are illustrative, not measured, and the Phase I multiplier in particular is generous: Phase I attrition is dominated by safety and tolerability, but mechanism-based toxicity is a property of the target rather than of the molecule, so better molecules do not remove all of it (Tancev, *AI Chemistry* 2026;1(4):23). The structural point survives any plausible reparameterization: the efficacy transitions carry most of the attrition, and only target evidence touches them.

## What a target hypothesis document should contain

The artefact that precedes capital commitment, independent of how it was generated:

1. **Molecular specification.** Isoform, state, complex, species orthologue identity at the binding site, expression atlas across human tissues with the assay named (bulk GTEx, HPA protein, single-cell), and the fraction of target protein in the intended compartment.
2. **Direction and magnitude.** The required perturbation, the required degree of modulation, and the evidence that partial modulation suffices. "Knockout rescues the phenotype" does not establish that 70% inhibition does.
3. **Human evidence.** Genetic associations with effect direction, allelic series, LOF carrier phenotypes, and any human pharmacology on the pathway (Ch. 363).
4. **Causal chain to the endpoint.** Explicit statement of each inferential step from target engagement to the registrable endpoint, and which steps are assumed rather than shown.
5. **Safety hypothesis.** Constitutive LOF phenotypes, essentiality in DepMap across lineages, expression in heart/liver/kidney/CNS, anti-targets within the family, and known on-mechanism toxicities (Ch. 367).
6. **Modality and tractability.** Pocket evidence, precedent, and the specific tractability class (Ch. 365).
7. **Biomarker.** A target-engagement readout measurable in humans, and whether it is on the causal path or merely correlated. The BACE1 programmes had an excellent engagement biomarker on the causal path of the *wrong* hypothesis.
8. **Falsification plan.** The smallest, fastest human experiment that would disconfirm the hypothesis, and its cost. Programmes that cannot name this experiment are usually carrying a hypothesis that cannot be disconfirmed before Phase III.

Points 4, 7 and 8 are where computational target-discovery outputs are weakest and where reviewers should concentrate. Ranking genes by aggregated evidence weight (Ch. 364) is genuinely useful for points 3 and 5, and says nothing about the others.
