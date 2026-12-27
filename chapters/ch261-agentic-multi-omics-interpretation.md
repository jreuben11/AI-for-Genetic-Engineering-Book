# Chapter 261 - Agentic Multi-Omics Interpretation

- [The problem being solved](#the-problem-being-solved)
- [The BiOmics architecture](#the-biomics-architecture)
- [Reported results](#reported-results)
- [What grounding fixes](#what-grounding-fixes)
- [What grounding does not fix](#what-grounding-does-not-fix)
- [Evaluating an interpretation agent](#evaluating-an-interpretation-agent)
- [Where this sits](#where-this-sits)

The analysis of an omics dataset is largely automated; the interpretation is not. An LLM agent with tool access can run the pipeline, and the open question is whether it can produce interpretations that are traceable to evidence rather than fluent and ungrounded. The current architectural answer couples a continuously updated knowledge graph to a modular toolchain and a multi-agent planner. This chapter covers what that design fixes, what it does not, and how to evaluate it.

## The problem being solved

Two failure modes bracket the design space.

**Statistical pipelines without grounding.** A differential-expression result plus an enrichment table is a list of associations with no mechanism and no provenance. The analyst supplies the interpretation from memory, and the interpretation is unrecorded.

**LLM agents without grounding.** An agent that runs tools and narrates the output produces plausible mechanism claims that are not traceable to any source. The failure is not that the claims are always wrong; it is that a correct claim and a fabricated one are indistinguishable in the output.

Grounding against a knowledge graph is the standard remedy: every assertion in the interpretation must be backed by a retrieved path, and the path is reported. This converts the hallucination problem into a retrieval problem, which is tractable, and into a graph-quality problem, which is Ch. 256's.

## The BiOmics architecture

BiOmics (Cao, Li, Qin, Shang et al., BGI Research) is the fullest published instance and a useful reference design. It is organized as three components under a "Retrieving–Reasoning–Predicting" paradigm, with a dual representation: an explicit reasoning space over the graph for traceable logical inference, and a latent embedding space in which omics features and retrieved knowledge entities are jointly embedded for link prediction.

**BiOmics-KG.** The knowledge layer. Reported scale: **10,882,055 nodes and 356,017,954 relationships**, built on a skeleton of 23 ontologies (GO, DOID, Cell Ontology, UBERON and others), mapping 89 public databases (UniProt, DisGeNET, Reactome and others), and incorporating approximately 6 million PubMed articles with impact factor $\geq 4$ from 2004 onward. The schema has six primary and 13 secondary node classes — anatomical (species, tissue, cell, cell component), temporal (stage), molecular (gene, protein, mutation, chemical), process/function (pathway, function, process) and bibliographic (publication) — and 28 fundamental relations curated against the Relation Ontology, with `original_relation` preserving the source's own wording and `info_source` recording evidence origin. Deduplication merged roughly 140,000 nodes and attached semantic vectors to 376,000 core entities for hybrid retrieval. Implementation is Neo4j 5.14, with a nightly cron job performing incremental literature retrieval, entity extraction and normalization, so the graph updates daily without human intervention.

**BiOmics-BRICK.** The tool layer: six pluggable modules — data processing (format conversion, preprocessing, subgraph construction, autonomous bioinformatic execution), query (entity, relation, neighbour and path retrieval anchored on differential genes, variants or proteins), ranking (statistical significance or prior weight), reasoning (casting prediction as classification or enrichment and building inference trajectories), representation learning (joint embedding of the omics subgraph and knowledge subgraph; GRACE for contrastive node representation, AnyGraph for zero-shot cross-domain inference), and visualization. The query module populates Cypher templates from parsed parameters including hop depth, which is the mechanism by which a natural-language request becomes a bounded graph traversal.

**BiOmics-Agent.** The orchestration layer, built on LangGraph: requirement parsing, scheme generation by retrieval-augmented assembly of BRICK components, planning and stepwise code execution in a dockerized sandbox with a Jupyter kernel gateway, report compilation, multi-turn interaction, and a dual memory — long-term holding the vectorized graph, past successful analyses and the toolchain; short-term holding current data features and intermediate state. Human-in-the-loop checkpoints at data inspection, initial report and analysis plan make the workflow intervenable rather than fully autonomous.

## Reported results

On the Biomix QA benchmark: **91.32% on true/false questions**, a 6.43 point gain over the vanilla LLM, and **66.01% on multiple-choice questions**, rising to **76.44% for queries whose relevant information was indexed in the knowledge graph**. Benchmarking spanned eleven biological categories covering retrieval, reasoning-driven analysis and association prediction, with comparisons to GPT-4o and Biomni.

On analysis tasks: cell annotation without a reference, with subpopulation refinement; cellular trajectory inference adding 140% more edges than PAGA while reportedly maintaining higher edge-level accuracy; differential expression surfacing knowledge-graph markers that also carry higher log-fold changes; enrichment across seven conceptual categories simultaneously rather than one ontology at a time.

On genotype-to-phenotype reasoning: applied to a type 2 diabetes GWAS with 290 significant variants, it retrieved 37 with previously reported direct T2D links, mapped a further 151 to genes essential for T2D (recovering JAZF1, CDKAL1, ADCY5, KCNQ1, TCF7L2), and ranked T2D as the top phenotype for the dataset without supervision — which is the right sanity check for an unsupervised prioritization claim.

## What grounding fixes

**Provenance per assertion.** An interpretation backed by a retrieved path can be audited: the path, its edge types and its source records are in the report. This is the central gain, and it is real.

**Hallucinated entities and relations.** Constraining the agent to query a schema-typed graph eliminates invented gene names and invented relation types, which is a substantial fraction of ungrounded-agent errors.

**Recency.** A nightly-updated graph incorporates literature published after the LLM's training cutoff, which a parametric model cannot. For a field where the relevant paper may be weeks old, this matters more than it does elsewhere.

**Breadth of interpretation.** Retrieval across a graph with tissue, cell-type, phenotype and chemical node classes produces interpretations spanning scales that a single enrichment analysis cannot reach. The reported move from pathway enrichment to multi-category phenotypic profiling is a consequence of the schema, not of the reasoning.

## What grounding does not fix

**The graph's own edges.** Every limitation in Ch. 256 propagates. Specifically here: the literature layer is built by a **sentence-level co-occurrence paradigm** — two entities co-occurring in one sentence instantiate a `co-mentioned` relation, with the sentence preserved for traceability. With roughly 6 million articles feeding a 356-million-relation graph, co-mention is necessarily a large share of the edges. Co-mention is traceable and it is not mechanism: two genes named in one sentence may be contrasted, one may be a negative control, the sentence may be a hypothesis or a refutation. A traceable path through co-mention edges certifies that someone wrote the two things near each other. The provenance is real and the biology is not established, and that distinction has to survive into the report.

**Retrieval coverage determines accuracy.** The 76.44% figure is conditioned on the query's information being indexed; the unconditional 66.01% is the number that describes the system's behaviour on an arbitrary question. The gap is the cost of queries the graph cannot answer, and on those the agent is operating ungrounded — which is the regime the architecture was built to avoid. Report both numbers; a system that is accurate when it has the answer and unconstrained when it does not has a routing problem, not a reasoning solution.

**Reasoning over a correct path can still be wrong.** Path retrieval is sound; the synthesis step is an LLM summarizing paths into a mechanism, and that step can over-read a weak path, ignore sign (Ch. 256), or compose hops whose composition is not valid. A three-hop path from a variant to a phenotype through co-expression and co-mention edges is not a causal chain.

**Code generation is a failure surface.** The authors note that data processing relies on LLM-generated code against Scanpy and Stereopy, effective for standard tasks and liable to break on complex ones. A silently wrong preprocessing step invalidates everything downstream of it, and the grounding layer does not check it.

**Evaluation gaps the authors state.** No systematic evaluation for metabolomics or epigenomics; the platform is cell-omics-focused, and generalization requires expanding graph coverage and accumulating cross-omics cases.

## Evaluating an interpretation agent

The benchmarks that exist measure retrieval accuracy and task performance. Neither measures interpretation quality, which is the thing being claimed. Four criteria that do:

1. **Traceability rate.** What fraction of the assertions in the generated report are backed by a retrieved path, and what fraction are the LLM's unsupported connective tissue? Measure it by annotating reports, not by asserting the architecture guarantees it.
2. **Edge-type composition of the supporting paths.** A report whose paths run predominantly on co-mention edges is weaker than one running on curated causal edges, and the two look identical in the output unless the edge types are reported. Require the breakdown.
3. **Held-out-in-time evaluation.** Freeze the graph at date $T$, ask questions whose answers were established after $T$, and measure whether the agent proposes them as hypotheses or denies them. This is the only test that distinguishes retrieval from discovery, and the daily-update design makes it easy to run.
4. **Negative controls.** Give the agent a dataset with no real signal — permuted labels, a scrambled variant list — and measure how much mechanism it reports. A grounded agent should return little; an ungrounded one returns a coherent story, because the graph can connect any two entities within a few hops.

Frameworks for evaluating agentic bioinformatics on function, evidence and validation separately have begun to appear, on the argument that fluent output, successful tool calls and benchmark scores do not establish scientific credibility. That is the right decomposition: tool-call success is engineering, benchmark accuracy is retrieval, and whether the interpretation would survive an expert audit is the question nobody's benchmark currently answers.

## Where this sits

An interpretation agent of this design is a literature-and-database analyst with a current index and an audit trail. That is genuinely useful and it is not a mechanistic reasoner, because its substrate is curation and co-mention rather than measurement. The appropriate use is to generate a ranked, sourced set of hypotheses that an expert then reads, with the paths in front of them — which is also why the human-in-the-loop checkpoints are a feature rather than an incomplete automation. Claims that such a system produces mechanistic insight should be read against what grounding does not fix: the mechanism in a grounded report is as good as the edges it traverses, and the edge-type composition is the number to ask for.
