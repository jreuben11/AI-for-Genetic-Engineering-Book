# Chapter 479 - Biomedical Information Extraction

- [The task stack](#the-task-stack)
- [Methods](#methods)
- [Annotation scarcity, which shapes the field](#annotation-scarcity-which-shapes-the-field)
- [Error propagation into downstream use](#error-propagation-into-downstream-use)
- [What to report](#what-to-report)

The biomedical literature holds the field's accumulated knowledge in prose: tens of millions of abstracts, millions of full texts, and the figures and tables in them. Extracting structured facts from that text is the input to knowledge bases (Ch. 480), hypothesis generation (Ch. 481) and retrieval-augmented reasoning (Ch. 483), and the quality of everything downstream is bounded by it.

## The task stack

**Named entity recognition.** Locate mentions of genes, proteins, chemicals, diseases, cell types, species, variants, anatomical terms. The domain's difficulties are specific: gene symbols collide with English words (SET, HR, CAT, ACHE, MAX, WAS), with each other across species, and with their own aliases; chemical names are compositional and arbitrarily long; variant nomenclature appears in several incompatible conventions in the same paper.

**Normalization (entity linking).** Map a mention to an identifier in an ontology — NCBI Gene, UniProt, MeSH, ChEBI, HGNC, Cell Ontology, the Human Phenotype Ontology. This is the step that makes extraction useful and the step where most error accumulates. "p53" must resolve to *TP53* for human and *Trp53* for mouse, and which depends on the paper's organism, which must itself be inferred.

**Relation extraction.** Given two normalized entities, determine whether the text asserts a relationship and of what type — drug-target binding, gene-disease association, protein-protein interaction, chemical-induced disease, drug-drug interaction.

**Event extraction.** Structured representations with typed arguments and nesting: *phosphorylation(agent=MAPK1, theme=RPS6KB1, site=Thr389)*, and events taking other events as arguments, as in regulation of a phosphorylation. Richer than relations, harder, and required for mechanistic knowledge.

**Document- and cross-document inference.** The relation stated across two sentences, or in a figure caption while its entities appear in the methods, or holding only by combining two papers.

```python
import re
from dataclasses import dataclass

@dataclass
class Mention:
    text: str
    start: int
    end: int
    entity_type: str
    candidates: list = None
    normalized_id: str = None
    confidence: float = 0.0

def normalize_gene(mention: str, context: str, gene_db, organism_hint: str = None):
    """Gene normalisation with organism disambiguation and ambiguity reporting.

    The organism is the dominant disambiguator and is usually stated once, in
    the methods. A normaliser that ignores it assigns mouse results to human
    genes, which is the single most consequential error in biomedical
    extraction because it silently merges two literatures.
    """
    cands = gene_db.lookup(mention)                       # symbol, alias, or full name
    if not cands:
        return None
    if organism_hint:
        same = [c for c in cands if c.organism == organism_hint]
        if same:
            cands = same
    # Context scoring: co-mentioned partners, pathway terms, tissue terms.
    for c in cands:
        c.score = sum(1 for p in c.known_partners if p in context) \
                  + sum(1 for t in c.pathway_terms if t in context)
    cands.sort(key=lambda c: -c.score)
    top = cands[0]
    ambiguous = len(cands) > 1 and cands[1].score >= top.score
    return Mention(mention, -1, -1, "gene",
                   candidates=[c.id for c in cands[:5]],
                   normalized_id=None if ambiguous else top.id,
                   confidence=0.0 if ambiguous else min(1.0, 0.5 + 0.1 * top.score))

HGVS = re.compile(r"\b(?:c\.|g\.|p\.)\s?[\w>*+\-\[\]=]+\b")
PROTEIN_SUB = re.compile(r"\b([A-Z])(\d+)([A-Z*])\b")      # e.g. R175H

def extract_variants(text: str):
    """Variants appear in several conventions in one paper; capture and tag each.

    Legacy protein notation (R175H) is ambiguous without the transcript, so it
    is emitted as a candidate requiring transcript resolution rather than as a
    normalised variant.
    """
    out = [{"text": m.group(0), "convention": "HGVS", "span": m.span()}
           for m in HGVS.finditer(text)]
    out += [{"text": m.group(0), "convention": "legacy_protein",
             "ref": m.group(1), "pos": int(m.group(2)), "alt": m.group(3),
             "span": m.span(), "needs_transcript": True}
            for m in PROTEIN_SUB.finditer(text)]
    return out
```

Returning `normalized_id = None` for an ambiguous mention, rather than the top candidate, is the design decision that keeps a downstream knowledge base honest. A normalizer that always commits produces a graph whose error rate is invisible.

## Methods

**Rule and dictionary based.** Gazetteer matching with morphological variants and abbreviation resolution. Still the backbone for well-curated vocabularies — chemicals, species, MeSH terms — and the components used in production pipelines. **scispaCy** supplies tokenization, sentence segmentation and entity linking tuned for biomedical text; **PubTator Central** provides pre-computed, normalized annotations for the whole of PubMed across six entity types, which is the single most useful resource in this chapter because it removes the extraction step for anyone building downstream; **BioC** is the interchange format that makes annotations from different tools composable.

**Supervised neural.** Domain-pretrained encoders (BioBERT, PubMedBERT, BioLinkBERT, and their successors) fine-tuned per task. The domain pretraining matters measurably — a general-domain encoder underperforms on biomedical NER by several points — and the gains are largest where the vocabulary is most specialized.

**Generative extraction with LLMs.** Prompt a model to emit structured output. Zero- and few-shot performance is competitive with supervised models on relation extraction and weaker on NER with normalization, because normalization requires the ontology and a model recalls identifiers unreliably. The failure mode is specific and serious: a model asked for a gene identifier will produce a well-formed, plausible, wrong one. Constrained decoding against the ontology's actual identifier set, or a retrieve-then-link architecture, is the fix.

```python
def constrained_link(mention: str, context: str, retriever, scorer, k: int = 20):
    """Retrieve-then-rank, never generate an identifier.

    The generative model scores candidates retrieved from the ontology rather
    than emitting an id, which makes a hallucinated identifier impossible by
    construction.
    """
    cands = retriever.search(mention, k=k)                 # from the ontology itself
    if not cands:
        return {"id": None, "reason": "no ontology candidate"}
    scored = scorer.rank(mention=mention, context=context,
                         candidates=[c.name + " | " + c.definition for c in cands])
    best, second = scored[0], scored[1] if len(scored) > 1 else None
    margin = best.score - (second.score if second else -1e9)
    return {"id": cands[best.index].id, "score": best.score, "margin": margin,
            "ambiguous": margin < 0.1,
            "alternatives": [cands[s.index].id for s in scored[1:4]]}
```

## Annotation scarcity, which shapes the field

Expert-annotated biomedical corpora are small because annotation requires domain expertise: BC5CDR (chemical-disease relations), NCBI Disease, JNLPBA, GENIA (event extraction), ChemProt and DrugProt (chemical-protein relations), BioRED (multi-entity, multi-relation) each contain hundreds to a few thousand abstracts. Inter-annotator agreement on relation extraction is well below 1, so the ceiling is set by the annotation.

Three consequences shape method choice:

**Distant supervision** generates training data by projecting a curated database onto text: if a database asserts a relation between A and B, label sentences co-mentioning them as positive. Scales without annotation and introduces systematic noise — a co-mention is not an assertion — so the methods that work model the noise explicitly (multiple-instance learning over the bag of sentences for a pair).

**Transfer from a general corpus** with domain pretraining is the default, and its measured gains are the clearest argument for domain-specific pretraining anywhere in this book.

**Evaluation is contaminated.** The standard corpora are public and old, so they are in the pretraining data of every current model. A reported *F*-score on BC5CDR is partly recall of the corpus (Ch. 472).

## Error propagation into downstream use

The pipeline's errors compound multiplicatively, and the arithmetic is worth stating because it is routinely elided.

```python
def pipeline_precision(ner_p=0.90, norm_p=0.85, rel_p=0.75, organism_p=0.95):
    """A correctly extracted, normalised, organism-resolved relation requires
    every stage to be right. Stage F-scores do not describe the output."""
    end_to_end = ner_p ** 2 * norm_p ** 2 * organism_p * rel_p
    return {"end_to_end_precision": round(end_to_end, 3),
            "note": "two entities must each be found and normalised correctly"}

# 0.90^2 * 0.85^2 * 0.95 * 0.75 ~= 0.42
```

Roughly four in ten extracted relations are correct in every component, with stage-level figures that each look respectable. This is why a knowledge graph built from extraction needs per-edge confidence and per-edge provenance (Ch. 480), and why an extracted relation should never be presented to a downstream consumer as a fact.

## What to report

An extraction result is interpretable with: per-stage performance *and* end-to-end precision on a held-out, non-public evaluation set; the ambiguity rate — what fraction of mentions the normalizer declined; the organism-resolution accuracy, separately, because it is the error that merges literatures; and a contamination statement for the evaluation corpus. The ambiguity rate is the figure most often missing and the one that tells a downstream user how much of the output to trust.
