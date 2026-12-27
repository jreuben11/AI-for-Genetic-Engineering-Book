# Chapter 481 - Literature-Based Discovery

- [Swanson linking](#swanson-linking)
- [Modern successors](#modern-successors)
- [Co-occurrence versus mechanism](#co-occurrence-versus-mechanism)
- [The base rate](#the-base-rate)
- [What a useful system looks like](#what-a-useful-system-looks-like)

Literature-based discovery proposes that knowledge already published, but never juxtaposed, implies findings nobody has made. The premise is sound — the literature exceeds any reader's capacity and specialization keeps subfields apart — and the field's history is a long record of generating plausible hypotheses whose base rate of being right is almost never measured.

## Swanson linking

Don Swanson's construction: if literature A reports that X influences B, and literature B reports that B influences Y, and no paper connects X to Y, then X-Y is a candidate hypothesis. The canonical case, proposed in 1986, linked dietary fish oil to Raynaud's syndrome through intermediate terms (blood viscosity, platelet aggregability, vascular reactivity) and was subsequently supported by trials.

Two structural notes. **Open discovery** starts from X and finds candidate Y; **closed discovery** starts from a given X and Y and finds the intermediate B that might connect them. Closed discovery is far more tractable, because the hypothesis is supplied and the task is explanation, and it is the mode in which these systems are actually useful.

```python
from collections import Counter

def swanson_open(graph, source, max_intermediates=200, min_support=3,
                 exclude_generic=None):
    """Open discovery: A -> B -> C where A-C is unpublished.

    The generic-term exclusion is the whole difficulty. Terms like 'protein',
    'cell', 'inflammation' or 'signalling' connect everything to everything and
    dominate the candidate list; without pruning them the output is noise.
    """
    exclude_generic = exclude_generic or set()
    b_terms = [b for b in graph.neighbours(source)
               if b not in exclude_generic
               and graph.degree(b) < graph.degree_percentile(95)
               and graph.evidence_count(source, b) >= min_support]
    cand = Counter()
    intermediates = {}
    for b in b_terms[:max_intermediates]:
        for c in graph.neighbours(b):
            if c == source or graph.has_edge(source, c):
                continue                                   # already published
            cand[c] += 1
            intermediates.setdefault(c, []).append(b)
    return [{"target": c, "n_paths": n, "intermediates": intermediates[c][:10]}
            for c, n in cand.most_common(100)]

def swanson_closed(graph, source, target, max_len=3):
    """Closed discovery: explain a supplied hypothesis. The tractable mode."""
    paths = graph.shortest_paths(source, target, max_len=max_len)
    return [{"path": p,
             "min_edge_belief": min(graph.belief(a, b) for a, b in zip(p, p[1:])),
             "contexts": [graph.context(a, b) for a, b in zip(p, p[1:])],
             "context_consistent": len({frozenset(graph.context(a, b).items())
                                        for a, b in zip(p, p[1:])}) == 1}
            for p in paths]
```

The `context_consistent` flag is the single most useful filter. A path whose first edge is measured in neurons and whose second is measured in hepatocytes is not a mechanism, and context collapse (Ch. 480) is how most spurious LBD hypotheses are generated.

## Modern successors

**Embedding-based link prediction.** Embed the knowledge graph (TransE, ComplEx, RotatE, or a graph neural network) and score missing edges by the embedding's scoring function. More flexible than path counting and with a specific pathology: embedding models reconstruct the graph's degree distribution and community structure, so their highest-scoring missing edges are predominantly between high-degree nodes in the same community. The prediction "this famous gene is related to this famous disease" is almost always among the top hits and is almost never a discovery.

**Temporal validation.** Train on literature up to year *T*, predict, and check against literature after *T*. This is the field's standard evaluation and it measures something real — whether the method anticipates what the field went on to publish. Its limitations are that it rewards predicting what was *fashionable* as much as what was true, and that a modern language model has read the post-*T* literature, so the evaluation is contaminated unless the model's cutoff precedes *T*.

**Language-model hypothesis generation.** Prompt a model for hypotheses given context (Ch. 465). Fluent, abundant, and with no mechanism connecting plausibility to truth. The output's value rests entirely on the filtering applied afterwards.

```python
def temporal_evaluation(method, graph_at_T, graph_now, T, k=100,
                        degree_matched_null=True):
    """Did the method predict edges the field went on to publish?

    The degree-matched null is required: predicting that two heavily studied
    entities will be connected succeeds often and means nothing.
    """
    import numpy as np
    preds = method(graph_at_T)[:k]
    new_edges = graph_now.edges_added_since(T)
    hits = sum(1 for p in preds if (p["source"], p["target"]) in new_edges)
    out = {"precision_at_k": hits / k, "k": k}
    if degree_matched_null:
        rng = np.random.default_rng(0)
        null = []
        for _ in range(200):
            sampled = [graph_at_T.sample_pair_with_degrees(
                graph_at_T.degree(p["source"]), graph_at_T.degree(p["target"]), rng)
                for p in preds]
            null.append(sum(1 for s in sampled if s in new_edges) / k)
        out["null_precision_at_k"] = float(np.mean(null))
        out["lift_over_degree_null"] = out["precision_at_k"] / max(np.mean(null), 1e-9)
    return out
```

## Co-occurrence versus mechanism

The distinction decides what an LBD hypothesis is worth.

**Co-occurrence-based hypotheses** rest on statistical association between terms. They generate many candidates and carry no account of why the connection would hold, so they cannot be triaged by plausibility — only by a further filter.

**Mechanism-based hypotheses** specify the path: this transcription factor regulates this gene, whose product catalyses this reaction, whose product is depleted in this condition. They are far fewer, they are checkable against existing data before any experiment, and they state what measurement would refute them.

The practical difference is that a mechanistic hypothesis can be *pre-screened computationally* — does the regulator have a binding site, is the gene expressed in that cell type, is the flux thermodynamically feasible, do the contexts match — and each screen removes a large fraction of candidates at no experimental cost.

```python
def mechanistic_prescreen(hypothesis, expression_atlas, binding_data,
                          pathway_db, gem=None):
    """Checks a mechanistic hypothesis must survive before costing an experiment."""
    checks = {}
    ct = hypothesis["cell_type"]
    checks["all_genes_expressed_in_context"] = all(
        expression_atlas.expressed(g, ct) for g in hypothesis["genes"])
    if hypothesis.get("regulation"):
        tf, tgt = hypothesis["regulation"]
        checks["binding_site_present"] = binding_data.has_site(tf, tgt, cell_type=ct)
        checks["tf_expressed_in_context"] = expression_atlas.expressed(tf, ct)
    if hypothesis.get("reactions") and gem is not None:
        checks["pathway_thermodynamically_feasible"] = gem.mdf(
            hypothesis["reactions"]) > 0
        checks["enzymes_present_in_host"] = all(
            gem.has_reaction(r) for r in hypothesis["reactions"])
    checks["not_already_known"] = not pathway_db.asserts(hypothesis["claim"])
    checks["passes"] = all(v for k, v in checks.items() if k != "passes")
    return checks
```

## The base rate

This is the chapter's central and least comfortable point. Literature-based discovery systems produce hypotheses abundantly, and the fraction that survive experimental test is rarely reported, because testing requires a laboratory and a discovery paper's incentive is to report the hypothesis.

What is known:

**Prospective validations exist and are few.** The Swanson cases (fish oil and Raynaud's; magnesium and migraine) were followed up and supported, and they are cited repeatedly because the set is small.

**Temporal validation shows signal above a degree-matched null**, which is a real but weak result: anticipating published literature is not the same as being right, and the field's own replication rate bounds what "published" implies.

**Plausibility is not predictive.** The relationship between how convincing a hypothesis reads and whether it is true is unestablished in this domain and is the assumption on which language-model ideation implicitly rests.

The honest framing: LBD is a *prioritization* method for a space where the alternative is an expert's attention, and its value is that it covers literature no expert reads. Measured as prioritization against the right null, it works modestly. Measured as discovery, the denominator is unknown.

## What a useful system looks like

Given the above, the design that is defensible:

1. **Closed rather than open discovery** where possible — explain a hypothesis a scientist already has, which is the mode with a checkable output.
2. **Mechanistic paths, not co-occurrence**, so the hypothesis says what would refute it.
3. **Context consistency enforced** along every path.
4. **Degree-corrected scoring**, so famous entities do not dominate.
5. **Computational pre-screening** against expression, binding, thermodynamics and existing knowledge, which is cheap and removes most candidates.
6. **Output as a ranked, evidence-linked list with the path shown**, so a domain expert can apply the judgement the system cannot.
7. **A tracked denominator**: record every hypothesis proposed, and record the outcome of every one tested, so the system's base rate becomes measurable over time.

Item 7 costs almost nothing and would change the field's evidential position more than any methodological advance. No current system does it.
