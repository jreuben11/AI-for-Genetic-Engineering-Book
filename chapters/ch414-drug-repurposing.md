# Chapter 414 - Drug Repurposing

- [Where hypotheses come from](#where-hypotheses-come-from)
- [Signature reversion](#signature-reversion)
- [Network and knowledge-graph methods](#network-and-knowledge-graph-methods)
- [The exposure filter](#the-exposure-filter)
- [Why repurposing stops at the publication](#why-repurposing-stops-at-the-publication)
- [What has actually been shown](#what-has-actually-been-shown)
- [What a defensible contribution looks like](#what-a-defensible-contribution-looks-like)

A repurposing hypothesis asserts that a compound already given to humans will treat a disease it was not developed for. The asymmetry is sharp: human pharmacokinetics, formulation, manufacturing and the common toxicities are already established, so the hypothesis cannot fail for those reasons; it can only fail for efficacy, for dose, or for lack of a sponsor. Everything that distinguishes repurposing from de novo discovery follows from that sentence.

The de-risking is real but narrower than usually claimed. Pinzi, Bisi and Rastelli (*Front. Drug Discov.* 4, 2024, doi:10.3389/fddsv.2024.1460100) put repurposing at roughly $300M and 3–12 years against $2–3B and 10–17 years for a new molecular entity, with an approval probability near 30% against roughly 10%; those are the review's figures and they aggregate programmes selected for having a sponsor willing to run them, which is the selection effect this chapter is about. The Phase II transition — 28.9% over 4,933 transitions in the BIO/Informa/QLS 2011–2020 analysis (Ch. 362) — is the gate repurposing does not escape, because Phase II is where efficacy is tested and efficacy is the one thing prior human exposure says nothing about.

## Where hypotheses come from

| Family | Evidence used | Typical output | Characteristic failure |
|---|---|---|---|
| Clinical observation | Off-target effect seen in patients | One compound, one indication | Not systematic; cannot be run as a programme |
| Target-based inference | Drug binds a protein implicated in the new disease | Drug set per target | Tissue exposure and achievable dose ignored |
| Signature reversion | Drug-perturbation transcriptomes vs disease signature | Ranked compound list | Signature is of the wrong cell type at the wrong dose |
| Network / knowledge graph | Curated drug–target–disease edges | Ranked drug–disease pairs | Scores recover curation, not biology |
| Phenotypic screening of approved libraries | Direct assay readout | Hits with known safety | Assay concentration unachievable in vivo |
| Electronic health records | Incidental association in treated populations | Candidate signal | Confounding by indication (Ch. 413) |
| Literature mining / LLM | Co-occurrence in text | Narrative hypothesis | Fluent and mechanistically inert |

The canonical successes — thalidomide in myeloma, sildenafil in erectile dysfunction, minoxidil in alopecia — came from the first row. They are quoted as evidence for the computational rows, which they are not.

## Signature reversion

The Connectivity Map framing is that a disease is a differential expression signature and a treatment is a perturbation whose signature is its inverse. LINCS L1000 provides perturbation profiles across cell lines, doses and times; the connectivity score measures enrichment of the disease's up-genes among the compound's down-genes and conversely (Ch. 375 gives the implementation and the same-sign guard).

Three assumptions are load-bearing and usually unexamined. The disease signature is derived from tissue, often post-mortem and at end stage, while the perturbation signature comes from a cancer cell line at 10 µM for 6 or 24 hours; the comparison is cross-context. Reversing a transcriptional signature is not the same as reversing the pathology that produced it, since much of a disease signature is downstream consequence rather than cause. And L1000 measures 978 landmark genes with the rest inferred, so a score computed over all genes is partly computed over a regression.

The weighting of the disease gene set changes the ranking substantially, which is the point of the systemic sclerosis analysis released as bioRxiv 2026.12.02.770866: the same perturbation data and the same disease produce different compound orderings under different gene-set weightings, so the ranking is a property of the analyst's choice as much as of the biology. Report the method's sensitivity to that choice or the ranking means little.

## Network and knowledge-graph methods

Hetionet (Himmelstein & Baranzini, *eLife* 2017;6:e26726) established the template: integrate curated biomedical relations into a heterogeneous graph, hold out known drug–disease `treats` edges, and score candidates by learned embeddings or metapath features. TxGNN (Huang et al., *Nat. Med.* 2024;30:3601–3613) extended it to a zero-shot setting over rare diseases.

The method's weakness is structural. The graph's `treats` edges are the curated record of what has already been approved, and the graph's topology encodes the same literature that produced those edges. Cattaneo et al. (*Bioinformatics* 2024;41(10):btaf547) found node degree and local edge pattern to be the primary drivers of completion performance, outweighing the scoring function; Sosa et al. (*J. Biomed. Semantics* 2024;15(1):5) named the semantics–topology trade-off, where inference leans so heavily on high-degree hubs that biological semantics are overridden. A model that ranks well-studied drugs against well-studied diseases is reproducing study effort.

Two 2026 evaluations make the size of the problem concrete.

Abo-Dahab, Hernandez and Arechiga Duran (arXiv:2603.01537) built a pharmacology graph from ChEMBL 36 — 5,348 entities (3,127 drugs, 1,156 proteins, 1,065 indications) and 20,015 edges over four relation types — and imposed a temporal split, training on edges timestamped ≤2022 and testing on 2023–2025, with hard negatives mined from recorded failures rather than sampled from unobserved pairs: 11,433 drug–indication pairs that reached Phase 3 and failed, 13,185 that failed at Phase 2 or earlier, and drug–protein pairs experimentally confirmed inactive at pChEMBL < 4.5. Under that split, drug–protein PR-AUC was 0.1855–0.2314 for the five knowledge-graph embedding models and 0.5631 for a 3.44M-parameter heterogeneous GNN, rising to 0.5910 for a 9.73M-parameter variant. The drug–indication numbers in the same paper are much higher — 0.8175 and 0.8658 — and the authors state why in their limitations: ChEMBL does not timestamp indications completely, so that task used a random split and risks leakage. The honest column is the time-split one, and it sits near 0.59.

Their ablation is worth stating separately. Removing the GAT encoder that read drug chemical structure, leaving topological embeddings and ESM-2 protein features, *raised* drug–protein PR-AUC from 0.5631 to 0.5785 and cut peak VRAM from 5.30 GB to 353 MB; substituting Morgan fingerprints for the GAT gave 0.5286. Data volume mattered and parameters did not: a 1.66M-parameter model on all the data beat a 3.44M-parameter model on half of it, and scaling past 2.44M parameters degraded the time-split task. For macro-scale repurposing over approved drugs, structure is redundant with the target annotations the graph already carries.

Their external validation is the part most often misread. Six of the top 14 novel predictions were confirmed — but confirmed as FDA-approved labels or standard practice: dabigatran for pulmonary embolism, cortisone for serum sickness, methotrexate for immune disease, pantoprazole for gastric ulcer. The model recovered indications absent from its graph but present in the clinic. That measures graph incompleteness, not discovery. The one prediction that was genuinely prospective — etrasimod in atopic dermatitis, ranked 22nd — corresponds to a Phase 2b trial (ADVISE, Silverberg et al., *JEADV* 2023;37:1366–1374) whose primary endpoint on EASI change did not reach significance. That is the realistic shape of a positive result here.

Ravandi et al. (Alexion AstraZeneca Rare Disease, bioRxiv 2026.06.15.732135) attacked the evaluation rather than the model. They built a positive set, IxIDN, by projecting trial records into a disease–disease network where an edge means the same drug entered trials for both indications — 574 rare diseases, 5,336 edges, each edge a real indication-expansion decision — and a negative set, ORDON, of 793 diseases and 5,000 edges chosen as the 5,000 most hierarchically distant pairs in the Orphanet ontology by summed lowest-common-ancestor distance. Models score blinded pairs for mechanistic relatedness. The reported result: with drug nodes withheld from the knowledge graph during a full retraining cycle, TxGNN's separation of positives from negatives degrades to near-random. The drug–disease edges were doing the work. Three further graph models evaluated indirectly, by overlap of their top-10 predicted drug sets across IxIDN pairs, recovered little of the transfer signal. Benchmark files are at Zenodo record 20694608.

Neither result says graph methods cannot work. Both say that a reported AUROC from a curated graph, validated on that graph, is uninformative about prospective performance, and that the diagnostic is to remove the edges that encode the answer and see what remains.

## The exposure filter

Most published repurposing hypotheses die on arithmetic that takes a few lines. A compound active at 10 µM in a cell assay is only a candidate if 10 µM free drug is reachable at a tolerated dose. Total plasma concentration is not the comparator — plasma protein binding typically leaves 1–10% free — and tissue is often lower still.

```python
def exposure_margin(
    ic50_um: float,
    cmax_total_um: float,
    fraction_unbound: float,
    tissue_partition: float = 1.0,
) -> dict:
    """Compare an in vitro active concentration with achievable free exposure.

    ic50_um          potency in the assay, µM
    cmax_total_um    total plasma Cmax at the approved dose, µM
    fraction_unbound plasma free fraction (fu), 0-1
    tissue_partition Kp for the target tissue; 1.0 assumes plasma-equivalent
    """
    free_cmax = cmax_total_um * fraction_unbound * tissue_partition
    margin = free_cmax / ic50_um
    if margin >= 3.0:
        verdict = "covered at the approved dose"
    elif margin >= 1.0:
        verdict = "marginal; needs exposure-response data"
    elif margin >= 0.1:
        verdict = "requires dose escalation beyond approved exposure"
    else:
        verdict = "not reachable; assay activity is off-pathway or irrelevant"
    return {
        "free_cmax_um": round(free_cmax, 4),
        "margin": round(margin, 3),
        "fold_dose_increase_needed": round(max(1.0, 1.0 / margin), 1),
        "verdict": verdict,
    }


for name, ic50, cmax, fu in [
    ("potent, high exposure", 0.05, 2.0, 0.10),
    ("micromolar, high exposure", 5.0, 2.0, 0.10),
    ("micromolar, bound drug", 5.0, 2.0, 0.01),
]:
    print(name, exposure_margin(ic50, cmax, fu))
```

```
potent, high exposure {'free_cmax_um': 0.2, 'margin': 4.0, 'fold_dose_increase_needed': 1.0, 'verdict': 'covered at the approved dose'}
micromolar, high exposure {'free_cmax_um': 0.2, 'margin': 0.04, 'fold_dose_increase_needed': 25.0, 'verdict': 'not reachable; assay activity is off-pathway or irrelevant'}
micromolar, bound drug {'free_cmax_um': 0.02, 'margin': 0.004, 'fold_dose_increase_needed': 250.0, 'verdict': 'not reachable; assay activity is off-pathway or irrelevant'}
```

The middle and bottom rows are the common case. A 25-fold dose increase on an approved drug is a new safety programme, which erases the one advantage repurposing had. Run this filter before ranking, not after: it removes most of a signature-reversion list and most of an approved-library screen, and it needs only the label's pharmacokinetics (Ch. 408) and the assay's reported potency. Where the mechanism is covalent, slow-off-rate or accumulates in the target tissue, the Cmax comparison understates coverage and the arithmetic should use AUC or measured tissue concentration instead.

A second filter is as cheap: check whether the new indication's target engagement requires the drug to reach a compartment it is known not to reach. Brain, eye, bone and pancreas each eliminate large fractions of the approved pharmacopoeia on distribution grounds alone (Ch. 391).

## Why repurposing stops at the publication

Three reasons, in descending frequency, and only the first is scientific.

Exposure, as above. The hypothesis was generated from a concentration nobody can achieve.

Trial design. The new indication needs an endpoint, a population and a comparator, and for a repurposed generic the comparator is standard of care rather than placebo, which raises the required effect size. The patients are also often already taking the drug for its original indication at the dose being proposed, so a positive signal should have appeared in registries; its absence is evidence against the hypothesis that computational screens never see.

Exclusivity. A generic has no market protection, so a positive Phase 3 produces a treatment nobody can charge for. Method-of-use patents are weak against off-label prescribing. This is why repurposing programmes concentrate in rare disease, where orphan exclusivity restores a return, and in on-patent compounds being expanded by their own sponsor — exactly the population Ravandi et al.'s IxIDN captures as real investment decisions. A hypothesis about an off-patent generic for a common disease will not be tested regardless of its merit, and a ranking that ignores this is ranking things that cannot happen.

## What has actually been shown

Baricitinib in COVID-19 is the case the field cites, and it should be stated precisely. BenevolentAI's knowledge graph identified the JAK1/2 inhibitor as a candidate on the basis of AAK1-mediated viral endocytosis alongside its anti-inflammatory activity; the hypothesis was published as correspondence in *The Lancet* in February 2020, and the published account of the method describes it as expert-augmented — the system narrowed the candidate set and humans selected within it. It then went through ACTT-2 and COV-BARRIER and received FDA authorisation and subsequently approval for hospitalised patients. The computational step produced a hypothesis in days; the evidence that mattered was two randomised trials, and the drug was already approved in rheumatoid arthritis with a known dose that covered the target.

Against that stands the COVID repurposing literature as a whole, in which thousands of docking and network studies were published, hydroxychloroquine and ivermectin were advanced on in vitro and observational grounds, and the randomised evidence was negative. The informative comparison is not baricitinib's success against a null but baricitinib against the base rate of everything published alongside it.

The narrative review by Ogungbite and Sibiya (*CPT Pharmacometrics Syst. Pharmacol.* 2026;15(7):e70272) surveys AI repurposing across COVID and oncology for 2020–2025 and reports AUROC figures of roughly 0.82–0.90 for link prediction in representative studies, projected cost reductions, and no count of candidates that entered trials and no success rate. The absence is the finding: five years into a large literature, the denominator has not been assembled, and the retrospective metrics that are reported are the ones the preceding sections show to be inflated by leakage.

## What a defensible contribution looks like

A repurposing result is worth acting on when it carries four things. A temporal or entity-held-out split, so the evaluation does not score recall of the curation. A negative set drawn from recorded failures rather than unobserved pairs, since unobserved pairs are dominated by untested rather than untreatable. An exposure calculation showing the proposed mechanism is reachable at or near an approved dose. And a named sponsor pathway — an on-patent compound, an orphan indication, or an investigator-initiated trial with funding — because the hypothesis is otherwise a statement about a trial that will not be run.

Prospective tests exist and are cheap relative to the claim: take a model trained on data up to year *T*, rank the pairs, and compare against the indications that entered trials in *T+1* onward, counting the pairs the model ranked highly that have since failed as well as those that succeeded. The failures are in ChEMBL and in the trial registries, as Abo-Dahab et al. demonstrate, and a method that cannot distinguish a Phase 3 failure from an approval is not ranking efficacy.
