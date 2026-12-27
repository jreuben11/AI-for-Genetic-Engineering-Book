# Chapter 482 - Domain Language Models

- [The lineage](#the-lineage)
- [Continued pretraining versus retrieval](#continued-pretraining-versus-retrieval)
- [Instruction tuning on scientific tasks](#instruction-tuning-on-scientific-tasks)
- [Benchmark suites and what they measure](#benchmark-suites-and-what-they-measure)
- [Practical guidance](#practical-guidance)

A domain language model is a general language model adapted to biomedical text. The adaptation question — whether to continue pretraining on domain corpora or to leave the model general and supply domain knowledge at inference through retrieval — has a clear answer that has shifted over the last few years, and the benchmarks used to settle it have their own problems.

## The lineage

**Encoder-only, domain-pretrained.** BioBERT (continued pretraining of BERT on PubMed and PMC), SciBERT (pretrained from scratch on scientific text with a domain vocabulary), PubMedBERT (pretrained from scratch on PubMed only, with a PubMed-derived vocabulary), BioLinkBERT (adding citation-link structure to the pretraining objective). The measured ordering on biomedical NER and relation extraction favours from-scratch domain pretraining with a domain vocabulary over continued pretraining from a general checkpoint, and the mechanism is the tokenizer: a general vocabulary fragments biomedical terms into many pieces, so the model spends capacity reassembling them.

**Decoder-only, domain-pretrained.** BioGPT, BioMedLM, PMC-LLaMA, Meditron and their successors — generative models pretrained or continued-pretrained on biomedical corpora. Their trajectory has been complicated by the rapid improvement of general models: a domain-adapted model of one generation is frequently outperformed by a general model of the next, on the same biomedical benchmarks, with no domain adaptation at all.

**General models with retrieval.** A frontier general model, given the relevant passages at inference, on most biomedical question-answering and extraction tasks. This is now the strongest configuration for knowledge-intensive tasks and the reason is straightforward: the knowledge is in the retrieved text rather than in the weights, so it is current, attributable and correctable.

## Continued pretraining versus retrieval

The trade, stated by what each buys.

**Continued pretraining buys** fluency in the domain's register and notation, better tokenization of domain terms, and improved performance on tasks that depend on *implicit* domain structure rather than on retrievable facts — sentence segmentation of methods text, parsing variant nomenclature, recognizing that a string is a gene symbol. It does not buy reliable factual recall: a fact seen a handful of times in pretraining is not retrievable from the weights with useful reliability, and most biomedical facts are seen a handful of times.

**Retrieval buys** currency, attribution and correctability. The model's answer traces to a passage, the passage can be checked, and updating the corpus updates the answer. It costs a retrieval system whose failure modes become the system's failure modes.

The resolution that has emerged in practice: use a general model with strong reasoning, give it domain-specific *tools* and retrieval rather than domain-specific weights, and reserve domain pretraining for the encoder components where tokenization and register matter — embedding models for retrieval, NER models, and rerankers.

```python
def domain_retrieval_stack(query: str, corpus_index, reranker, encoder,
                           k_retrieve=100, k_rerank=10):
    """The configuration that works: domain-pretrained retrieval, general reasoning.

    The embedding model and the reranker benefit from domain pretraining
    because they must represent biomedical terms; the generator benefits from
    general capability plus the retrieved evidence.
    """
    dense = corpus_index.dense_search(encoder.embed(query), k=k_retrieve)
    sparse = corpus_index.bm25_search(query, k=k_retrieve)       # exact terms matter
    fused = reciprocal_rank_fusion([dense, sparse])
    reranked = reranker.rank(query, [d.text for d in fused[:k_retrieve]])
    return [fused[r.index] for r in reranked[:k_rerank]]

def reciprocal_rank_fusion(rankings, k=60):
    """Fuse dense and sparse retrieval. Sparse is essential in this domain:
    a gene symbol or an accession must match exactly, and a dense embedding
    does not guarantee that."""
    scores = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            scores[doc.id] = scores.get(doc.id, 0.0) + 1.0 / (k + rank + 1)
    by_id = {d.id: d for r in rankings for d in r}
    return [by_id[i] for i in sorted(scores, key=scores.get, reverse=True)]
```

Keeping lexical search in the stack is not legacy practice. A query about *IL6* must retrieve passages containing *IL6*, and dense retrieval regularly returns semantically similar passages about other interleukins — a failure mode that is invisible in aggregate retrieval metrics and fatal for a specific question.

## Instruction tuning on scientific tasks

Instruction tuning adapts a model to follow task specifications, and in this domain the useful datasets are assembled from existing annotated corpora reformatted as instructions: extraction tasks from BC5CDR and ChemProt, question answering from PubMedQA and BioASQ, summarization from structured abstracts, reasoning from USMLE-style question sets.

Two cautions specific to this domain.

**Instruction tuning on benchmark-derived data trains on the benchmarks.** The resulting model's performance on those benchmarks is in-sample, and this is rarely stated.

**Instruction tuning increases confident assertion.** A tuned model answers rather than declining, which is the desired behaviour for a tractable question and the wrong behaviour for a question the evidence does not settle. The measured effect is a reduction in appropriate abstention, and the remedy is to include abstention examples in the tuning data — questions whose correct answer is that the provided evidence is insufficient.

```python
def abstention_examples(corpus, n=500, rng=None):
    """Generate training items whose correct answer is 'insufficient evidence'.

    Without these, instruction tuning teaches a model to answer every question,
    which is exactly wrong for a literature-grounded system (Ch. 483).
    """
    import random
    rng = rng or random.Random(0)
    items = []
    for _ in range(n):
        doc = rng.choice(corpus)
        # A question about an entity the passage mentions but says nothing about.
        ent = rng.choice(doc.mentioned_entities_without_assertions)
        items.append({
            "instruction": f"Based only on the passage, what is the effect of "
                           f"{ent} on the outcome studied?",
            "context": doc.text,
            "response": f"The passage mentions {ent} but makes no claim about "
                        f"its effect on the outcome. This cannot be answered "
                        f"from the provided text."})
    return items
```

## Benchmark suites and what they measure

**PubMedQA** — yes/no/maybe answers to research questions given abstracts. Its "maybe" class is the abstention signal and is the class models handle worst.

**BioASQ** — large-scale semantic indexing and question answering over PubMed, run as an annual challenge, which gives it some of CASP's prospective character.

**MedQA, MedMCQA, MMLU's medical subsets, PubMedQA** — licensing-exam-style multiple choice. Widely reported and weakly informative: performance on these has risen to and past human pass marks while the capabilities that matter for research work have not changed correspondingly. A multiple-choice question with a memorized answer tests recall.

**BLURB** — a composite of biomedical NLP tasks (NER, relation extraction, QA, sentence similarity) with a leaderboard, which was the standard for encoder-model comparison.

**LAB-Bench and LabBench2** — biology research capabilities including literature comprehension, figure interpretation, database querying and protocol reasoning (Ch. 467). Closer to research work than exam questions, and the finding to carry forward is that high performance here does not imply an agent can execute an analysis.

The contamination problem is acute for all of them. These are public, old, and extensively discussed online, so a current model has very likely seen both the questions and the answers. The evidence-dependence audit of Ch. 467 — perturb or withhold the evidence and check whether performance drops — is the available diagnostic, and applied to biomedical QA it frequently shows that a model answers from entity knowledge rather than from the supplied passage.

```python
def benchmark_contamination_probe(model, benchmark_items, n=200):
    """Does the model answer without the passage? If so, the benchmark measures
    recall of the benchmark, not comprehension of the evidence."""
    import numpy as np
    with_ctx, without_ctx, shuffled_ctx = [], [], []
    for item in benchmark_items[:n]:
        with_ctx.append(model.score(item))
        without_ctx.append(model.score({**item, "context": ""}))
        shuffled_ctx.append(model.score({**item, "context": item["unrelated_context"]}))
    return {"with_context": float(np.mean(with_ctx)),
            "no_context": float(np.mean(without_ctx)),
            "wrong_context": float(np.mean(shuffled_ctx)),
            "context_contribution": float(np.mean(with_ctx) - np.mean(without_ctx)),
            "answers_from_memory": bool(np.mean(without_ctx) > 0.6 * np.mean(with_ctx))}
```

## Practical guidance

**For extraction and NER:** a domain-pretrained encoder, fine-tuned, with retrieve-then-link normalization (Ch. 479). The domain pretraining earns its keep here.

**For retrieval:** a domain-pretrained embedding model plus lexical search plus a reranker. Hybrid retrieval, not dense alone.

**For reasoning over retrieved evidence:** the strongest general model available, with the evidence supplied and citation required (Ch. 483). Do not rely on domain pretraining for factual recall.

**For a factual question:** retrieval, always. The weights are the wrong place for a fact that has a source.

**For evaluating any of this:** a held-out, non-public evaluation set on the actual task, plus the contamination probe. Published leaderboard positions on the standard suites carry little information about performance on a specific group's data, and the local evaluation is usually a day's work.
