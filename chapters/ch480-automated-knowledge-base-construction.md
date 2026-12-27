# Chapter 480 - Automated Knowledge Base Construction

- [What exists](#what-exists)
- [Evidence attribution and confidence](#evidence-attribution-and-confidence)
- [Deduplication: the study, not the sentence](#deduplication-the-study-not-the-sentence)
- [Contradiction detection](#contradiction-detection)
- [Keeping a graph current](#keeping-a-graph-current)
- [Using a knowledge graph responsibly](#using-a-knowledge-graph-responsibly)

A biomedical knowledge graph asserts typed relationships between normalized entities at a scale no curator can reach. It is the substrate for target identification (Ch. 485), literature-based discovery (Ch. 481) and retrieval-augmented reasoning (Ch. 483), and its usefulness depends entirely on whether a consumer can tell which of its edges to believe.

## What exists

**Curated, by experts.** Reactome, KEGG, STRING's experimental channel, IntAct, DrugBank, ClinVar, UniProt's annotations. High precision, slow, incomplete, and biased toward well-studied biology — the curation effort follows the literature's attention, so a gene with ten papers has ten times the annotations of one with one paper, irrespective of its importance.

**Assembled from curated sources.** Hetionet, the Open Targets platform, PrimeKG, SPOKE, CROssBAR. These integrate many curated databases into one graph with harmonized identifiers. The integration is the work, and the provenance of each edge back to its source database is the property that makes them usable.

**Extracted from literature at scale.** SemMedDB (predications from all of PubMed by SemRep), INDRA (statements assembled from several reading systems and curated databases, with belief scores), and LLM-extracted graphs. Broad coverage, and the end-to-end precision of roughly 40% implied by stage-wise extraction performance (Ch. 479) is the number a consumer must work with.

**Hybrid.** The practical architecture: curated edges as a high-confidence core, extracted edges as a lower-confidence periphery, with the distinction preserved per edge rather than merged.

## Evidence attribution and confidence

An edge without provenance is unusable, because a consumer cannot assess it and a contradiction cannot be adjudicated. The minimum per-edge record:

```python
from dataclasses import dataclass, field
from enum import Enum

class EvidenceType(Enum):
    EXPERIMENTAL_DIRECT = "experimental_direct"     # measured in a primary paper
    EXPERIMENTAL_HIGH_THROUGHPUT = "experimental_ht"
    CURATED_DATABASE = "curated_database"
    TEXT_MINED = "text_mined"
    INFERRED_HOMOLOGY = "inferred_homology"
    PREDICTED = "predicted"

@dataclass
class Edge:
    subject_id: str
    predicate: str
    object_id: str
    evidence: list = field(default_factory=list)
    # Each evidence item: {type, source, pmid, sentence_span, assay, organism,
    #                      direction, extraction_confidence, curator}
    negated: bool = False                 # 'X does not bind Y' is an assertion
    hypothetical: bool = False            # 'X may regulate Y' is not a finding
    organism: str | None = None
    context: dict = field(default_factory=dict)    # cell type, tissue, condition

    def belief(self) -> float:
        """Combine independent evidence; weight by type, not by count.

        Twenty text-mined mentions of one original finding are one piece of
        evidence, so deduplication by the underlying study must happen before
        aggregation or a widely-cited claim scores as twenty confirmations.
        """
        weights = {EvidenceType.EXPERIMENTAL_DIRECT: 0.9,
                   EvidenceType.CURATED_DATABASE: 0.8,
                   EvidenceType.EXPERIMENTAL_HIGH_THROUGHPUT: 0.5,
                   EvidenceType.TEXT_MINED: 0.3,
                   EvidenceType.INFERRED_HOMOLOGY: 0.3,
                   EvidenceType.PREDICTED: 0.15}
        seen_studies, p_none = set(), 1.0
        for e in self.evidence:
            key = e.get("pmid") or e.get("source_record")
            if key in seen_studies:
                continue
            seen_studies.add(key)
            w = weights[e["type"]] * e.get("extraction_confidence", 1.0)
            p_none *= (1.0 - w)
        return 1.0 - p_none
```

Three fields in that record carry disproportionate weight.

**`negated`.** A paper reporting that two proteins do not interact is a finding, and an extraction pipeline that drops negation converts it into an interaction edge. Negation detection is a solved-enough problem and omitting it is a common and severe defect.

**`hypothetical`.** Discussion sections speculate. "X may regulate Y" extracted as *regulates(X, Y)* turns a hypothesis into a fact, and the resulting edge then supports a downstream inference as if measured. Hedge detection is required.

**`context`.** An interaction in one cell type under one condition is not a general fact. A context-free graph asserts universality that no experiment established, and context collapse is why graph-derived mechanistic claims frequently fail on inspection.

## Deduplication: the study, not the sentence

The citation network makes one finding appear hundreds of times. A graph that counts mentions scores a widely-repeated claim as overwhelming evidence and a recent primary finding as weak.

```python
def deduplicate_evidence(evidence: list) -> list:
    """Collapse evidence to distinct underlying studies.

    A review citing a primary paper is not independent evidence. Where the
    extraction records a citation, the evidence resolves to the cited study;
    where it does not, same-claim mentions in reviews are collapsed by their
    cited source if available and otherwise flagged as possibly redundant.
    """
    by_study, flagged = {}, []
    for e in evidence:
        key = e.get("primary_pmid") or e.get("cited_pmid") or e.get("pmid")
        if e.get("publication_type") in ("Review", "Comment", "Editorial") \
                and not (e.get("primary_pmid") or e.get("cited_pmid")):
            flagged.append(e); continue
        prev = by_study.get(key)
        if prev is None or e.get("extraction_confidence", 0) > prev.get(
                "extraction_confidence", 0):
            by_study[key] = e
    return list(by_study.values()) + ([] if not flagged else
                                      [{**flagged[0], "redundancy_unresolved": len(flagged)}])
```

## Contradiction detection

Literature contradicts itself, for good reasons (different cell types, different assays, different conditions) and bad (irreproducibility). A graph that silently takes the majority or the most recent discards the information that matters.

```python
def find_contradictions(graph, predicate_pairs=(("activates", "inhibits"),
                                                ("increases", "decreases"),
                                                ("binds", "does_not_bind"))):
    """Surface contradictions and classify whether context explains them.

    A contradiction explained by differing cell type or assay is biology and
    should be retained as two context-qualified edges. One that is not is a
    reproducibility problem and should be flagged to the consumer, not resolved
    by vote.
    """
    out = []
    for (s, o) in graph.entity_pairs():
        preds = graph.predicates_between(s, o)
        for a, b in predicate_pairs:
            if a in preds and b in preds:
                ea, eb = graph.evidence(s, a, o), graph.evidence(s, b, o)
                ctx_a = {tuple(sorted(x["context"].items())) for x in ea}
                ctx_b = {tuple(sorted(x["context"].items())) for x in eb}
                out.append({
                    "subject": s, "object": o, "predicates": (a, b),
                    "context_disjoint": ctx_a.isdisjoint(ctx_b),
                    "resolution": ("context-dependent" if ctx_a.isdisjoint(ctx_b)
                                   else "unresolved conflict"),
                    "belief_a": max(x["belief"] for x in ea),
                    "belief_b": max(x["belief"] for x in eb)})
    return out
```

## Keeping a graph current

Sources change under a graph: new papers appear, curated databases release, identifiers are retired and merged, retractions are issued. A graph built once is wrong within months in identifiable ways.

**Identifier drift.** Genes are merged, split, renamed and withdrawn; UniProt accessions are demerged. An edge keyed on a retired identifier silently refers to nothing. The remedy is to store the identifier *with its source version* and to run the source's own history mapping on update.

**Retractions.** An edge supported only by a retracted paper must be withdrawn, and the retraction record is machine-readable (the Retraction Watch database, and PubMed's publication type). Checking it is cheap and is almost never done.

**Incremental update.** Re-extracting all of PubMed per release is expensive; incremental extraction over new records plus re-resolution of changed identifiers is the practical design, and it requires the graph to record extraction provenance per edge so that an edge can be invalidated when its source changes.

```python
def refresh(graph, id_history, retraction_db, since_date):
    """Three maintenance passes a live graph needs."""
    report = {"remapped": 0, "withdrawn_retracted": 0, "orphaned": 0}
    for e in graph.edges():
        for side in ("subject_id", "object_id"):
            new = id_history.resolve(getattr(e, side))
            if new is None:
                graph.flag(e, "orphaned_identifier"); report["orphaned"] += 1
            elif new != getattr(e, side):
                graph.remap(e, side, new); report["remapped"] += 1
        live = [ev for ev in e.evidence
                if not retraction_db.is_retracted(ev.get("pmid"))]
        if not live and e.evidence:
            graph.withdraw(e, reason="all supporting evidence retracted")
            report["withdrawn_retracted"] += 1
        elif len(live) < len(e.evidence):
            graph.replace_evidence(e, live)
    return report
```

## Using a knowledge graph responsibly

**Query with a belief threshold and report it.** A result assembled from 0.3-belief edges is a hypothesis; the same query at 0.8 is a summary of established knowledge. Running both and comparing is the cheapest sensitivity analysis available.

**Respect context.** A path through the graph that crosses cell types is not a mechanism.

**Account for the attention bias.** A well-studied gene has more edges, so any graph-topology measure — centrality, connectivity, path count — partly measures publication volume. Normalizing by publication count, or comparing against a degree-preserving randomization, separates biology from bibliometrics.

```python
def degree_corrected_enrichment(graph, gene_set, n_permutations=1000, seed=0):
    """Is this gene set's connectivity more than its study volume explains?

    Compares against a degree-preserving null: the commonest false discovery
    from a knowledge graph is that famous genes are connected to each other.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    obs = graph.subgraph_edge_count(gene_set)
    degs = {g: graph.degree(g) for g in gene_set}
    null = []
    for _ in range(n_permutations):
        sampled = [graph.sample_node_with_degree(d, rng) for d in degs.values()]
        null.append(graph.subgraph_edge_count(sampled))
    null = np.array(null)
    return {"observed": obs, "null_mean": float(null.mean()),
            "empirical_p": float((null >= obs).mean()),
            "interpretation": "degree-corrected: a significant result is not "
                              "explained by publication volume alone"}
```

**Never present an extracted edge as a fact.** With end-to-end extraction precision near 40%, an interface that shows a graph-derived assertion without its evidence and its belief is showing a coin flip with the authority of a database.
