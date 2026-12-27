# Chapter 63 - Cell-Type Annotation

- [Marker-based annotation](#marker-based-annotation)
- [Reference-based annotation](#reference-based-annotation)
  - [SingleR](#singler)
  - [CellTypist](#celltypist)
  - [Azimuth and weighted-nearest-neighbour references](#azimuth-and-weighted-nearest-neighbour-references)
- [LLM-assisted annotation](#llm-assisted-annotation)
- [The Cell Ontology](#the-cell-ontology)
- [Validating an annotation](#validating-an-annotation)

Annotation assigns a biological identity to each cell or each cluster. It is the step at which an unsupervised partition (Ch. 61) acquires meaning, and the step most often treated as bookkeeping when it is in fact the main inferential commitment in a single-cell study. Every downstream result, differential expression between conditions, composition shifts, communication inference (Ch. 66), is conditioned on the labels, and label error propagates without trace.

Three structural facts constrain the problem. Cell type is not a well-defined partition of a continuum: many tissues contain states that grade into one another, and the number of distinguishable types depends on sequencing depth and cell count. Labels are hierarchical, so "T cell" and "CD4 central memory T cell" are both correct and differ only in granularity, which makes flat accuracy a category error. And the ground truth against which methods are scored is itself manual annotation, so a benchmark measures agreement with an expert, not correctness.

## Marker-based annotation

The classical procedure clusters, computes differentially expressed genes per cluster, and matches them against known markers. Its appeal is that it requires no reference dataset and produces an auditable rationale.

Scoring a marker set against a cluster is the mechanical part. The simplest statistic, implemented as `scanpy.tl.score_genes`, is the mean expression of the marker set minus the mean of a reference set of genes sampled to match the markers' expression bins, which removes the dependence on overall expression level. AUCell (Aibar et al., SCENIC, *Nat. Methods* 2017) instead ranks all genes within each cell and computes the area under the recovery curve of the marker set over the top-ranked fraction, making the score invariant to any monotone transformation of expression and therefore to normalization choice and depth. The AUCell formulation is preferable precisely because scores from different cells are then comparable without having corrected depth.

```python
import numpy as np
from scipy.sparse import issparse

def aucell(adata, gene_sets: dict, top_frac: float = 0.05):
    """Rank-based marker enrichment per cell (AUCell). Returns cells x sets array."""
    X = adata.X.toarray() if issparse(adata.X) else np.asarray(adata.X)
    n_cells, n_genes = X.shape
    thr = max(1, int(round(top_frac * n_genes)))
    # descending rank of each gene within each cell; ties broken by order
    order = np.argsort(-X, axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(n_genes)[None, :].repeat(n_cells, 0), axis=1)

    gidx = {g: i for i, g in enumerate(adata.var_names)}
    out = np.zeros((n_cells, len(gene_sets)), dtype=np.float32)
    for j, (_, genes) in enumerate(gene_sets.items()):
        cols = [gidx[g] for g in genes if g in gidx]
        if not cols:
            continue
        r = np.sort(rank[:, cols], axis=1)                 # ranks of set genes
        inside = r < thr                                    # within top fraction
        # area under recovery curve, normalized by the maximum attainable area
        steps = np.cumsum(inside, axis=1)
        auc = (steps * np.diff(np.concatenate(
            [r, np.full((n_cells, 1), thr)], axis=1).clip(max=thr), axis=1)).sum(1)
        out[:, j] = auc / (thr * len(cols))
    return out
```

The failure modes are systematic rather than incidental.

Marker panels are mostly inherited from flow cytometry and bulk sorting, where the measurement is surface protein. Transcript and protein abundance correlate weakly for many surface markers, and canonical examples are the worst: *CD4* transcript is frequently undetected in CD4 T cells at standard 10x depth, and *PTPRC* (CD45) isoforms are not distinguished by 3' counting. A panel that works on an antibody is not a panel that works on mRNA.

Specificity is usually asserted, not measured. A marker that is enriched in a type relative to the other types in the original study need not be enriched relative to the types present in a new tissue. *CD68* marks macrophages against lymphocytes and fails against other myeloid populations.

The procedure is conditioned on clustering resolution, and resolution is chosen by looking at whether clusters are annotatable, which is circular. Increasing resolution until every cluster has a clean marker profile guarantees that every cluster has a clean marker profile.

Negative evidence is unreliable. Absence of a marker transcript in a cell is consistent with absence of the gene product and with dropout, and annotation logic of the form "marker-positive and marker-negative" inherits the dropout rate as a false-assignment rate.

Marker databases carry these problems at scale. PanglaoDB, CellMarker 2.0 and the marker tables bundled with annotation tools aggregate literature claims without uniform evidence standards, so a marker's presence in a database says only that someone published it.

## Reference-based annotation

Replacing a curated marker list with an annotated dataset moves the expertise from the panel to the reference and converts annotation into a classification or nearest-neighbour problem.

### SingleR

SingleR (Aran et al., *Nat. Immunol.* 2019) correlates each query cell against each reference sample over a reduced gene set. Markers are taken as the union of genes from pairwise comparisons between reference labels, which restricts the correlation to the dimensions that actually separate labels. Correlation is Spearman, which is invariant to monotone transformation and therefore to differences in normalization between query and reference, and is the design choice that makes cross-platform transfer work at all.

The per-label score is the 0.8 quantile of the correlations across reference samples with that label, not the mean or the maximum. The quantile is the substantive detail: a mean penalizes heterogeneous labels whose query cell matches only a minority of reference samples, and a maximum is dominated by a single outlying reference sample. Fine-tuning then iterates. Labels with scores close to the maximum are retained, markers are recomputed for just that subset, scores are recomputed, and the procedure repeats until one label remains. This is what resolves closely related labels, since the markers distinguishing two T-cell subsets are swamped when all labels, including unrelated myeloid types, contribute to the gene union.

```r
library(SingleR); library(celldex)
ref <- celldex::HumanPrimaryCellAtlasData()          # or MonacoImmuneData()
pred <- SingleR(test = sce_query, ref = ref, labels = ref$label.fine,
                de.method = "wilcox", fine.tune = TRUE, prune = TRUE)
table(pred$pruned.labels, useNA = "ifany")           # NA = pruned as low confidence
plotDeltaDistribution(pred)                          # per-label score gap
```

`pruned.labels` is the only honest output. Pruning discards assignments whose delta, the gap between the best score and the median score across labels, is small, and the pruned fraction is the method's own estimate of how much of the query the reference does not cover.

### CellTypist

CellTypist (Domínguez Conde et al., *Science* 2022) trains L2-regularized logistic regression with stochastic gradient descent on large annotated references, shipping pretrained models at two granularities for immune cells (`Immune_All_Low`, `Immune_All_High`) plus tissue-specific models. A linear classifier on log-normalized expression is a weaker model than a correlation-based matcher in principle, but it trains on hundreds of thousands of cells and its coefficients are directly inspectable as a weighted marker panel. Its distinctive feature is majority voting: cells are over-clustered, and each cluster's label is set to its dominant per-cell prediction. This exploits the fact that neighbouring cells in expression space are overwhelmingly the same type, and it converts a noisy per-cell classifier into a stable one at the cost of being unable to call a type whose cells never form a local majority.

```bash
celltypist --indata query.h5ad --model Immune_All_Low.pkl \
           --majority-voting --over-clustering leiden --outdir ./ct_out
```

### Azimuth and weighted-nearest-neighbour references

Azimuth (Hao et al., *Cell* 2021) maps a query onto a multimodal reference built with weighted nearest neighbours. WNN addresses a problem specific to multimodal references: RNA and protein disagree about which cells are neighbours, and a fixed weighting of the two is wrong for every cell. WNN computes, per cell, $k = 20$ nearest neighbours in each modality separately, predicts the cell's profile in each modality by averaging its neighbours both from the same modality and from the other, compares each prediction with the measured value, converts prediction accuracy to affinities through a cell-specific bandwidth kernel, and passes the affinities through a softmax to obtain non-negative per-cell modality weights summing to one. A cell whose protein neighbours predict its protein profile better than its RNA neighbours do receives a higher protein weight. The WNN graph is then built on a weighted average of the normalized per-modality similarities and used for clustering, UMAP and reference construction. The weights are computed without cell labels, which is what prevents the procedure from being circular.

The reference itself is the asset: 210,911 PBMCs after quality control and doublet filtering from eight volunteers in an HIV vaccine trial sampled at days 0, 3 and 7, of which 161,764 cells carry 228 TotalSeq-A antibodies and define the 3' reference, with a separate 49,147-cell 5' dataset carrying 54 antibodies plus paired BCR and TCR.

Mapping uses supervised PCA, a projection of the reference transcriptome chosen to maximize the Hilbert-Schmidt Independence Criterion between a linear kernel of the projected data and the WNN graph. In effect, the reference's multimodal structure determines which transcriptomic directions matter, and the resulting projection applies to any RNA-only query. Query cells are then placed by anchor correspondence (Stuart et al., *Cell* 2019) and annotations transferred.

Two scores accompany the transfer, and conflating them is the standard error. The prediction score is the classifier's confidence in a label given that the cell belongs somewhere in the reference. The mapping score projects each query cell into the reference-defined space and back again, and measures how much its local neighbourhood changed in the round trip; a large change means either that the population is missing from the reference or that the query state differs substantially from the matching reference type. A novel cell type gets a poor mapping score and may get a high prediction score, which is what happened to developing and differentiated neutrophils in a COVID-19 query mapped onto the PBMC reference: the reference contains few anucleate or multi-lobed cells, so those populations could not be mapped.

```r
library(Seurat); library(Azimuth)
query <- RunAzimuth(query, reference = "pbmcref")
# predicted.celltype.l2, predicted.celltype.l2.score, mapping.score
subset(query, subset = mapping.score > 0.5 & predicted.celltype.l2.score > 0.75)
```

| Method | Reference form | Statistic | Handles absent types | Granularity |
|---|---|---|---|---|
| SingleR | Bulk or single-cell profiles per label | 0.8-quantile Spearman correlation, iterative fine-tuning | Pruning by score delta | Set by reference label depth |
| CellTypist | Pretrained logistic regression | Linear decision function, majority vote over over-clustering | No explicit mechanism | Two fixed hierarchies plus tissue models |
| Azimuth | WNN multimodal atlas | Anchor transfer in supervised PCA space | Mapping score | Fixed reference levels l1-l3 |
| scANVI | Trained conditional VAE (Ch. 62) | Posterior $q(c \mid z)$ | Posterior entropy threshold | Set by training labels |

## LLM-assisted annotation

The construction is simple: give a language model the top differentially expressed genes for a cluster and ask for a cell type. GPTCelltype (Hou and Ji, *Nat. Methods* 2024) packages this as an R interface to the OpenAI API.

The reported results, stated as the paper states them: GPT-4 annotations "fully or partially match manual annotations in over 75% of cell types in most studies and tissues", scored with full match as 1, partial match as 0.5 and mismatch as 0, averaged within dataset, across ten datasets spanning five species and including normal and cancer tissue. Full matches reached at least 70% for literature-derived marker genes in most tissues, with lower agreement when differential-expression genes were used. In simulation the model distinguished pure from mixed cell types with 93% accuracy and known from unknown types with 99% accuracy, and reproduced identical annotations for the same marker genes in 85% of cases, with Cohen's $\kappa$ of 0.65 between two GPT-4 versions. The comparison methods were GPT-3.5, CellMarker 2.0, SingleR and ScType; the paper reports GPT-4 outperforming them on average agreement score without giving their numeric scores in the main text.

Four things about those figures matter more than their magnitude.

The partial-match credit does most of the work and carries no distance information: "epithelial cell" scored against "club cell" is a partial match, as is "T cell" against "CD8 effector memory T cell", and the two errors are not comparable. A follow-up evaluation on nine CZ CELLxGENE datasets across prostate, blood, retina, fallopian tube, lung, heart, colon, gastric, esophagus and brain (bioRxiv 2025.02.11.637659) argued this explicitly and added a taxonomic distance and a granularity index in place of the partial-match score; with retrieval augmentation, partial matches dropped and exact matches rose, which raised average scores.

The 85% reproducibility figure comes from simulation, not real datasets, and is itself the headline problem: a method that returns a different answer 15% of the time cannot be audited, and temperature-zero decoding does not eliminate it because the API is not deterministic across versions.

Training-data contamination is unresolved. The authors themselves caution that results on datasets published before September 2021 should be read carefully, since those predate the training cutoff. An annotation reproduced from the paper the data came from is not an independent annotation.

Performance degrades exactly where annotation is hard. The reported weak spots are malignant cells in B-cell lymphoma, populations of ten or fewer cells, and subtypes relative to major types. The follow-up evaluation adds a consistent pattern of retreat to broad labels ("epithelial cells" where a subtype was expected), confusion of adjacent states (oligodendrocytes versus oligodendrocyte precursor cells, microglia versus macrophage-like cells, rod versus cone photoreceptors), and misclassification of stromal and fibroblast-like populations in lung and prostate. One dataset scored 0.08 on average with the basic prompt, rising to 0.38 with chain-of-thought and literature context on the top-10 gene list.

A broader comparison, Single-Cell Omics Arena (arXiv 2412.02915), benchmarked eight instruction-tuned models over 1,191 cell types across 37 tissues using BLEU and F1 against ontology synonym sets rather than exact match, and found a persistent gap between open-weight models and GPT-4o, with per-tissue performance tracking how well studied the tissue is. That last point is the fundamental one: the model's prior is the literature, so it is most confident where annotation needs the least help and least reliable where a new reference would actually be useful.

The defensible use is as a hypothesis generator that must produce an auditable rationale. Requiring the model to return the specific genes supporting its call, constraining the output to valid Cell Ontology terms, and treating the result as a draft for marker-based verification retains the speed advantage without inheriting the error modes.

```python
import json, anthropic

SCHEMA = ("Return JSON: {\"label\": str, \"cl_term\": str, \"evidence_genes\": [str], "
          "\"alternatives\": [str], \"confidence\": \"high\"|\"medium\"|\"low\"}. "
          "cl_term must be a Cell Ontology identifier of the form CL:nnnnnnn. "
          "evidence_genes must be a subset of the input genes. "
          "If the markers do not identify a type, set label to \"unresolved\".")

def annotate_cluster(genes, tissue, client):
    msg = client.messages.create(
        model="claude-opus-5-6", max_tokens=512, temperature=0,
        system=SCHEMA,
        messages=[{"role": "user", "content":
                   f"Tissue: {tissue}. Top marker genes: {', '.join(genes)}."}])
    return json.loads(msg.content[0].text)

# run n times and keep only calls that are stable across runs
def annotate_stable(genes, tissue, client, n=5):
    calls = [annotate_cluster(genes, tissue, client) for _ in range(n)]
    labels = [c["label"] for c in calls]
    top = max(set(labels), key=labels.count)
    return {"label": top, "stability": labels.count(top) / n,
            "evidence_genes": calls[labels.index(top)]["evidence_genes"]}
```

The `stability` field is not optional. Any claim about an LLM annotation that does not report run-to-run agreement is unverifiable.

## The Cell Ontology

Free-text labels do not compose. "CD8+ T cell", "CD8 T cell", "cytotoxic T lymphocyte" and "T cell, CD8-positive" denote the same population and are four distinct strings, and no amount of string matching makes a label from one atlas comparable with a label from another. The Cell Ontology (CL) supplies identifiers and a subsumption hierarchy: over 2,700 cell type classes under CC BY 4.0, linked to anatomical structures in Uberon by part-of relations, to processes in the Gene Ontology by capable-of relations, and to the Protein Ontology for marker assertions. The Provisional Cell Ontology (PCL) holds data-driven types from consortium atlases such as BICCN that are not yet established classes, each a subclass of a CL term.

CZ CELLxGENE Discover mandates ontology term identifiers in its submission schema rather than free text, which is the mechanism by which its corpus (over 1,550 datasets and 169.3 million cells, 93.6 million unique, as of 1 October 2024) is queryable across studies at all.

The practical consequence is that annotation accuracy should be measured as a distance in the ontology graph, not as a binary match. A prediction of `CL:0000624` (CD4-positive, alpha-beta T cell) against a truth of `CL:0000895` (naive thymus-derived CD4-positive, alpha-beta T cell) is one step too coarse; a prediction of `CL:0000236` (B cell) is a different lineage. Those are not the same error.

```python
import obonet, networkx as nx

# cl-basic.obo from a pinned CL release (the OBO Foundry releases/<date>/ path),
# downloaded separately so the exact version is recorded in the analysis
cl = obonet.read_obo("cl-basic-2026-06-08.obo")
# keep only is_a edges, oriented child -> parent
isa = nx.DiGraph((u, v) for u, v, k in cl.edges(keys=True) if k == "is_a")

def ontology_distance(pred: str, true: str):
    """Signed granularity (positive = prediction too coarse) and path length."""
    if pred == true:
        return 0, 0
    pred_anc = nx.descendants(isa, pred) | {pred}       # is_a edges point to ancestors
    true_anc = nx.descendants(isa, true) | {true}
    if pred in true_anc:                                 # prediction subsumes truth
        return nx.shortest_path_length(isa, true, pred), nx.shortest_path_length(isa, true, pred)
    if true in pred_anc:                                 # prediction too specific
        return -nx.shortest_path_length(isa, pred, true), nx.shortest_path_length(isa, pred, true)
    common = pred_anc & true_anc
    if not common:
        return None, None                                # no shared ancestor: lineage error
    lca = min(common, key=lambda c: (nx.shortest_path_length(isa, pred, c)
                                     + nx.shortest_path_length(isa, true, c)))
    return None, (nx.shortest_path_length(isa, pred, lca)
                  + nx.shortest_path_length(isa, true, lca))
```

Pinning the release is required; CL classes are added, merged and deprecated between releases, and an analysis that resolves terms against the latest build is not reproducible.

The ontology does not solve the granularity question, it only makes it explicit. Choosing the level at which to annotate is a scientific decision determined by what the data can support: a cluster of 40 cells at 1,200 median genes cannot support a label three levels below "T cell", whatever a classifier reports.

## Validating an annotation

An annotation is a hypothesis with testable consequences. Five classes of evidence, in increasing order of strength.

**Internal consistency.** The marker genes supporting a label should be specific within the dataset, not merely enriched. The test is whether the label's markers are expressed in that cluster and not in the others at comparable depth, which requires checking expression fraction and not only mean expression, since a mean can be driven by a minority of cells. Clusters whose defining genes are mitochondrial, ribosomal, heat-shock or dissociation-response genes are technical artefacts regardless of what any classifier returns (Ch. 60).

**Cross-method agreement.** Running a marker-based, a reference-based and a classifier-based annotation and examining the confusion matrix localizes disagreement to specific populations. Agreement is weak evidence, since the methods share marker databases and references, but the disagreements are informative and are where manual attention belongs.

**Cross-dataset consistency.** A cell type that is real reappears in an independent dataset of the same tissue produced by a different protocol. Integration (Ch. 62) makes this checkable: a population that appears in one batch and nowhere else, after correction, is either rare, protocol-specific, or not a population.

**Independent modality.** CITE-seq protein measurement on the same cells is the closest thing to orthogonal validation available at scale, since the label was assigned from RNA and the protein was not used. Chromatin accessibility at the locus of the defining transcription factor is a second axis (Ch. 64). Spatial position is a third, and is the only one that can distinguish a genuine cell type from a dissociation-induced state.

**Function.** Isolating the population by the surface markers implied by the annotation and demonstrating the functional property the label asserts is the standard outside single-cell genomics, and the only evidence that a "regulatory" T cell regulates anything.

One negative control is worth running and is almost never run. Shuffle the cluster labels, re-derive the differentially expressed genes, and submit those to the same annotation procedure. A procedure that returns confident, plausible labels for permuted clusters is measuring the plausibility of its own output rather than the data, and both marker-database lookup and LLM annotation are vulnerable to this.
