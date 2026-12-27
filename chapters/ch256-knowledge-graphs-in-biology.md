# Chapter 256 - Knowledge Graphs in Biology

- [Ontologies as the node vocabulary](#ontologies-as-the-node-vocabulary)
- [Pathway and interaction resources](#pathway-and-interaction-resources)
- [Integrative graphs](#integrative-graphs)
- [Sign and direction](#sign-and-direction)
- [Provenance and curation debt](#provenance-and-curation-debt)
- [Using a knowledge graph honestly](#using-a-knowledge-graph-honestly)

A biomedical knowledge graph is a typed, directed multigraph whose nodes are biological entities and whose edges are assertions drawn from curated resources. Unlike the inferred networks of Ch. 255, its edges carry provenance. That provenance is what makes the graph a usable substrate for representation learning (Ch. 257) and agentic interpretation (Ch. 261), and it is also where the graph's liabilities are recorded.

## Ontologies as the node vocabulary

**Gene Ontology** is a DAG over three aspects — molecular function, biological process, cellular component — with `is_a` and `part_of` relations. Two properties govern its use. The *true path rule*: an annotation to a term implies annotation to all its ancestors, so counting annotations without propagating is wrong and propagating twice double-counts. *Evidence codes*: IEA (inferred from electronic annotation) dominates the corpus by volume and is not experimental; EXP, IDA, IMP, IGI and IPI are. An enrichment analysis over all annotations is largely an analysis of homology-transferred annotations, which means it recovers whatever the sequence similarity already told you.

**Human Phenotype Ontology** covers clinical abnormalities and is the vocabulary for rare-disease gene prioritization. **Mondo** reconciles disease terminologies (OMIM, Orphanet, DOID, ICD) into one hierarchy, which is necessary because the same disease carries different identifiers and non-identical definitions in each. **ChEBI** covers chemical entities, **UBERON** anatomy, **Cell Ontology** cell types, **EFO** experimental factors.

**Identifier mapping is the recurring practical failure.** Gene symbols are not stable identifiers: they are renamed, reused and, famously, corrupted by spreadsheet software that converts `SEPT1` and `MARCH1` to dates — a problem documented at a measurable rate in published supplementary files and eventually addressed by HGNC renaming the affected gene families. Use stable accessions (Ensembl gene IDs, UniProt accessions, Entrez IDs) internally and map symbols only for display. Mapping is many-to-many and version-dependent; use a service that reports ambiguity (UniProt ID mapping, MyGene.info, BridgeDb) rather than a static dictionary, and record the mapping version in the graph.

## Pathway and interaction resources

| Resource | Content | Signed/directed | Licence |
|---|---|---|---|
| Reactome | Curated reactions, hierarchical pathways | Directed reactions | CC0 |
| KEGG | Pathway maps, orthology, compounds | Partly | Proprietary; redistribution restricted |
| WikiPathways | Community-curated pathways | Variable | CC0 |
| MetaCyc / BioCyc | Metabolic pathways and enzymes | Directed | Tiered subscription |
| SIGNOR | Causal signalling, explicit activation/inhibition | Signed, directed | CC-BY |
| OmniPath | Meta-resource aggregating the above with provenance | Signed, directed, with consensus | Mixed; per-source flags |

The licensing column is operationally decisive. KEGG cannot be redistributed inside a derived graph without a subscription, which is why the open integrative graphs either omit KEGG or include only the identifiers. A knowledge graph built for release must track per-edge licence, not just per-edge source, and a graph that silently includes non-redistributable content cannot be published.

**OmniPath** is the pragmatic default for signalling, because it aggregates with per-edge records of which source asserted it, which references support it, whether the direction and sign are agreed across sources, and whether the interaction was curated from literature or derived from high-throughput data. Its `pypath`/`omnipath` Python clients expose these as columns, and filtering on them is the substitute for trusting a graph wholesale.

## Integrative graphs

**Hetionet** (Himmelstein et al., *eLife* 2017) is the reference design: 47,031 nodes of 11 types and 2,250,197 edges of 24 types, assembled from 29 public resources, with the Project Rephetio drug-repurposing analysis built on it by learning weights over metapaths. Its value is as much methodological as empirical — it established typed metapath features as an interpretable alternative to opaque embeddings.

**PrimeKG** (Chandak, Huang and Zitnik, *Scientific Data* 2023) integrates 20 primary resources across ten biological scales into 4,050,249 relationships, with disease as the organizing node type: 17,080 diseases, each connected to genes, drugs, phenotypes, exposures and other diseases, and augmented with disease descriptions harmonized from clinical text. It is designed for precision-medicine tasks where disease is the query, and its disease-side curation — merging duplicate disease concepts across source terminologies — is the part most relevant to downstream performance and the part hardest to verify.

**SPOKE**, the **Clinical Knowledge Graph** and **Bioteque** extend in different directions: SPOKE toward linkage with electronic health records, CKG toward proteomics and clinical trial data, Bioteque toward precomputed embeddings over many metapaths. More recent work assembles graphs with schema-level constraints derived from structured sources rather than text mining, on the argument that text-derived graphs lack type discipline and accumulate unverifiable assertions.

## Sign and direction

Most knowledge graphs collapse heterogeneous relations into `interacts_with`. For any mechanistic question this is fatal: an activation and an inhibition have opposite consequences and identical representation. The specific tasks that fail are mechanism-of-action prediction (does this drug activate or inhibit the pathway?), directionality of perturbation response, and anything involving propagation over more than one hop, where sign composition determines the result.

A sign-aware graph requires, per edge, a direction (source regulates target) and a sign (positive, negative, or unsigned/unknown), with unknown kept distinct from both. SIGNOR and OmniPath provide these; most other resources do not, and inferring sign from expression correlation reintroduces every problem in Ch. 255.

Sign composition along a path is the product of edge signs, which means a path through an unsigned edge has undetermined sign and should be excluded from sign-dependent inference rather than treated as positive. Models that ignore this (Ch. 257) learn to propagate magnitude without sign and cannot distinguish agonist from antagonist.

```python
import pandas as pd
import networkx as nx
from omnipath.interactions import AllInteractions

df = AllInteractions.get(genesymbols=True)

# Keep only edges with an agreed direction and an unambiguous sign.
signed = df[
    df["consensus_direction"]
    & (df["consensus_stimulation"] ^ df["consensus_inhibition"])   # exactly one
].copy()
signed["sign"] = signed["consensus_stimulation"].map({True: 1, False: -1})

G = nx.MultiDiGraph()
for r in signed.itertuples():
    G.add_edge(
        r.source_genesymbol, r.target_genesymbol,
        sign=r.sign,
        n_references=r.n_references,          # provenance depth
        curated=bool(r.curation_effort),
        sources=r.sources,
    )

def signed_paths(G, src, dst, cutoff=3, min_refs=1):
    """Paths whose sign is determined, filtered by provenance depth."""
    for path in nx.all_simple_paths(G.to_directed(), src, dst, cutoff=cutoff):
        sign, ok = 1, True
        for u, v in zip(path, path[1:]):
            edges = [d for d in G.get_edge_data(u, v).values()
                     if d["n_references"] >= min_refs]
            if not edges:
                ok = False
                break
            s = {d["sign"] for d in edges}
            if len(s) != 1:                   # sources disagree on sign
                ok = False
                break
            sign *= s.pop()
        if ok:
            yield path, sign
```

The `min_refs` filter is the cheapest quality control available and it discards a large fraction of edges, which is the point: an edge asserted by one source from one high-throughput experiment is weaker evidence than an edge curated from five papers, and treating them identically is what makes a knowledge graph's apparent coverage exceed its real coverage.

## Provenance and curation debt

Every integrative graph inherits problems from its sources and adds its own.

**No negative assertions.** Databases record interactions found, not interactions tested and absent. A missing edge therefore means untested, not absent, and supervised link prediction over a knowledge graph is trained with a negative set sampled from the untested pairs — which contains an unknown fraction of true positives. Reported AUROC on such a task is an upper bound on real performance by an unknown margin, and models are implicitly rewarded for predicting edges that look like curated edges, which includes predicting popularity.

**Circular citation.** Resource A imports an assertion from resource B, which imported it from C, which curated it from one paper. In the merged graph the assertion appears three times and looks independently supported. Deduplicate on primary reference, not on source database.

**Entity resolution debt.** The same protein under two UniProt accessions, the same disease under non-identical concepts in two terminologies, a drug recorded both as a parent compound and as a salt. Each duplicate splits a node's neighbourhood, which depresses performance on exactly the well-studied entities where it should be highest.

**Staleness.** Annotations persist after retraction or revision. GO annotations are reviewed; most interaction records are not.

**Type discipline.** Text-mined edges frequently connect entities of inconsistent type ("gene X treats disease Y"), and schema-free graphs accumulate these. Adopting a schema — the Biolink Model, with KGX as the exchange format — turns type violations into load-time errors rather than silent noise.

**Versioning.** A knowledge graph without a pinned version is not a reproducible input. Record source versions, the build date, the identifier-mapping version and the filters applied, and release the build script. Downstream models trained on different snapshots are not comparable, and much of the apparent variation in published benchmark numbers on these graphs is snapshot variation.

## Using a knowledge graph honestly

The design question is whether the task needs the graph's structure or only its node features. Graph structure helps when the signal is relational — repurposing by shared mechanism, prioritization by proximity to a seed set, mechanism inference over signed paths. It helps less than reported when node degree alone predicts the label, which it frequently does, because degree encodes how much an entity has been studied and well-studied entities are enriched for every positive label in the graph.

The diagnostic, applied before any model: fit a predictor using only node degree and node type. If it approaches the graph model's performance, the graph model is reading study bias. Run this baseline, report it, and use temporal splits on curation date so the evaluation asks the question the application asks — will this edge be curated in the future — rather than whether a held-out curated edge looks curated.
