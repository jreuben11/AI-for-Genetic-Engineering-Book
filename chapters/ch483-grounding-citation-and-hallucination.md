# Chapter 483 - Grounding, Citation, and Hallucination

- [Retrieval-augmented reasoning over primary literature](#retrieval-augmented-reasoning-over-primary-literature)
- [Citation verification](#citation-verification)
- [Failure modes specific to biological claims](#failure-modes-specific-to-biological-claims)
- [Calibration of expressed confidence](#calibration-of-expressed-confidence)
- [What a grounded system should output](#what-a-grounded-system-should-output)

A biological claim with a wrong citation is worse than no claim: it carries the authority of a source that does not support it, and checking it costs a reader more than looking it up themselves would have. This chapter covers how to ground generated claims in primary literature, how to verify the citations, and the failure modes specific to biology.

## Retrieval-augmented reasoning over primary literature

The architecture is standard — retrieve, then generate conditioned on the retrieved passages — and the biomedical specifics that determine whether it works:

**Hybrid retrieval is mandatory.** A gene symbol, an accession, a variant notation or a compound identifier must match exactly; dense embeddings return semantically similar passages about different entities (Ch. 482).

**Retrieve the right granularity.** An abstract rarely contains the methodological detail a claim depends on. Full text, chunked by section, with the section label retained, so that a claim can be attributed to Results rather than to Discussion — the distinction between a finding and a speculation.

**Retrieve enough to contradict.** A retriever that returns only passages supporting the query's framing produces a confirmation. Retrieving for the negation of the claim as well is cheap and is the difference between a search and a review.

**Carry the metadata.** Publication type (review versus primary), study design, organism, sample size and retraction status. These determine what a passage can support and none is inferable from the passage text.

```python
def grounded_answer(question, retriever, generator, k=12):
    """Retrieve for the claim and its negation; generate with mandatory citation.

    The negation retrieval is what converts an answer into an assessment: a
    system that retrieves only confirming passages cannot report disagreement,
    and disagreement is frequently the honest answer in biology.
    """
    support = retriever.search(question, k=k)
    contra = retriever.search(negate(question), k=k // 2)
    passages = dedupe(support + contra)
    prompt = {
        "question": question,
        "passages": [{"id": p.id, "pmid": p.pmid, "section": p.section,
                      "publication_type": p.pub_type, "organism": p.organism,
                      "retracted": p.retracted, "text": p.text}
                     for p in passages if not p.retracted],
        "instructions": (
            "Answer only from the passages. Attach [pmid:ID] to every claim. "
            "Where passages disagree, state the disagreement and cite both. "
            "Where the passages do not settle the question, say so and stop. "
            "Mark any claim drawn from a Discussion section as the authors' "
            "interpretation rather than a reported result."),
    }
    answer = generator(prompt)
    return {"answer": answer, "passages": passages,
            "retracted_excluded": [p.pmid for p in passages if p.retracted]}

def negate(question: str) -> str:
    """Query for the opposite claim, so contradicting evidence is retrieved."""
    for a, b in (("increases", "decreases"), ("activates", "inhibits"),
                 ("improves", "worsens"), ("is associated with",
                                           "is not associated with")):
        if a in question:
            return question.replace(a, b)
    return "evidence against: " + question
```

## Citation verification

A generated citation can fail in four distinguishable ways, and all four are mechanically checkable.

**Non-existent.** The identifier resolves to nothing, or to a paper whose title does not match the one given. Checkable against PubMed, Crossref or the retrieval index.

**Real but irrelevant.** The paper exists and does not concern the claim.

**Real, relevant, and does not support the claim.** The hardest and the commonest in a retrieval-augmented system: the passage is about the topic, and the specific assertion is not in it — frequently because the model combined a retrieved fact with a remembered one.

**Real, supports a weaker claim.** The source reports an association and the text asserts causation, or reports an effect in mouse and the text omits the species, or reports an effect at one dose and the text generalizes.

```python
def verify_citations(answer_text: str, passages: dict, entailment_model,
                     resolver) -> list:
    """Four-level citation check, mechanical where possible.

    The entailment check is the one that catches the common case; run it per
    claim against the cited passage only, not against the whole retrieved set.
    """
    import re
    problems = []
    for claim, pmids in extract_claims_with_citations(answer_text):
        if not pmids:
            problems.append({"claim": claim, "problem": "uncited assertion"})
            continue
        for pmid in pmids:
            rec = resolver.lookup(pmid)
            if rec is None:
                problems.append({"claim": claim, "pmid": pmid,
                                 "problem": "identifier does not resolve"})
                continue
            if pmid not in passages:
                problems.append({"claim": claim, "pmid": pmid,
                                 "problem": "cited source was not retrieved; "
                                            "claim is unsupported by context"})
                continue
            verdict = entailment_model.check(premise=passages[pmid].text,
                                             hypothesis=claim)
            if verdict.label == "contradiction":
                problems.append({"claim": claim, "pmid": pmid,
                                 "problem": "source contradicts the claim"})
            elif verdict.label == "neutral":
                problems.append({"claim": claim, "pmid": pmid,
                                 "problem": "source does not support the claim",
                                 "score": verdict.score})
            elif _overclaims(claim, passages[pmid]):
                problems.append({"claim": claim, "pmid": pmid,
                                 "problem": "claim is stronger than the source"})
    return problems

CAUSAL = ("causes", "leads to", "results in", "induces", "drives")

def _overclaims(claim: str, passage) -> bool:
    """Causal language over a source reporting association; or a species
    generalisation the source does not make."""
    causal_claim = any(t in claim.lower() for t in CAUSAL)
    causal_source = any(t in passage.text.lower() for t in CAUSAL)
    if causal_claim and not causal_source:
        return True
    if passage.organism and passage.organism != "human" \
            and "human" not in passage.text.lower() \
            and not any(o in claim.lower() for o in ("mouse", "rat", "mice",
                                                     "in vitro", "cell")):
        return True                                  # species elided
    return False
```

The "cited source was not retrieved" check is worth emphasizing: in a retrieval-augmented system, a citation to a paper that was not in the context window is necessarily from the model's weights, which means the claim is ungrounded regardless of whether the paper happens to exist.

## Failure modes specific to biological claims

Beyond generic fabrication, biology has recurring errors that a general-purpose check misses.

**Species elision.** A result in mouse presented without the species. This is the single most common substantive error in biomedical generation, it is consequential — the Ly6a case (Ch. 432) is what happens when a mouse result is assumed to transfer — and it is detectable, because the source states the organism.

**Gene-symbol confusion.** Orthologues with the same symbol, paralogues with similar symbols, and symbols that collide with English words (Ch. 479). A claim about *SET* may concern the gene or the word.

**Context elision.** An effect measured in one cell type, under one condition, at one dose, stated generally (Ch. 480).

**Direction reversal.** Activation stated as inhibition, up as down. Surprisingly frequent, trivially consequential, and checkable by extracting the direction from both claim and source.

**Effect-size invention.** A plausible number attached to a real finding that reported no number, or a different one. The remedy is to require that any numeral in a claim appear in the cited passage.

**Negation dropped.** "X does not bind Y" becomes "X binds Y" (Ch. 480).

```python
def numeral_grounding(claim: str, passage_text: str) -> list:
    """Every number in a claim must appear in the source. Cheap and decisive."""
    import re
    nums = re.findall(r"\d+(?:\.\d+)?(?:\s?[%×xX])?", claim)
    return [n for n in nums if n.split()[0] not in passage_text]

def direction_check(claim: str, passage_text: str) -> str | None:
    """Flag a reversed direction between claim and source."""
    up = ("increase", "elevate", "upregulat", "activat", "enhance", "induce")
    down = ("decrease", "reduce", "downregulat", "inhibit", "suppress", "attenuate")
    c_up, c_down = any(t in claim.lower() for t in up), any(t in claim.lower() for t in down)
    s_up = any(t in passage_text.lower() for t in up)
    s_down = any(t in passage_text.lower() for t in down)
    if c_up and s_down and not s_up:
        return "claim says increase; source says decrease"
    if c_down and s_up and not s_down:
        return "claim says decrease; source says increase"
    return None
```

## Calibration of expressed confidence

A model's verbal confidence is not calibrated: "clearly", "well established", "likely" do not correspond to stable probabilities, and instruction tuning increases assertiveness (Ch. 482). Three practices help.

**Tie hedging to evidence, not to the model's sense of it.** The language should be determined by what was retrieved: multiple primary studies in the relevant system supports a plain assertion; one study in a different organism supports a qualified one; no supporting passage supports abstention.

**Require abstention to be available and trained for.** A system that cannot say "the retrieved evidence does not settle this" will instead produce an answer.

**Measure calibration on a held-out set with known answers**, binning by the model's expressed confidence and reporting accuracy per bin. If the bins are not monotone, the expressed confidence carries no information and should not be shown.

```python
def evidence_tier(passages, claim_organism="human"):
    """Determine the language a claim is entitled to, from the evidence."""
    primary = [p for p in passages if p.pub_type == "primary"]
    in_species = [p for p in primary if p.organism == claim_organism]
    if len(in_species) >= 2:
        return {"tier": "established", "language": "plain assertion"}
    if len(in_species) == 1:
        return {"tier": "single_study", "language": "attribute to the study"}
    if primary:
        return {"tier": "cross_species", "language":
                "state the organism explicitly and do not generalise"}
    return {"tier": "insufficient", "language": "abstain"}
```

## What a grounded system should output

Per claim: the claim, its citations, the passage spans that support it, the section each came from, the organism and context of each source, the entailment verdict, and the evidence tier. Per answer: the passages retrieved and excluded, with reasons, including retractions.

That output is verifiable in minutes by a reader who would otherwise need an hour, which is the only standard that makes a generated literature synthesis usable (Ch. 484). A fluent answer with plausible citations and none of this apparatus is not a synthesis; it is a draft whose errors a reader must find by doing the work themselves.
