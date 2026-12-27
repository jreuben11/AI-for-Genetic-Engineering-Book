# Chapter 254 - Biological Networks as Objects

- [What each network's edges are](#what-each-networks-edges-are)
- [Representation choices that change the answer](#representation-choices-that-change-the-answer)
- [Topology measures and their routine overinterpretation](#topology-measures-and-their-routine-overinterpretation)
- [Incompleteness and ascertainment bias](#incompleteness-and-ascertainment-bias)
- [What a network analysis can and cannot establish](#what-a-network-analysis-can-and-cannot-establish)

A biological network is a data structure built from an assay, and the assay determines what the edges mean. Most errors in network biology are category errors: treating a co-expression edge as a regulatory edge, a graph projection of a metabolic hypergraph as a metabolic network, or a literature-curated interactome as a sample of the true one.

## What each network's edges are

**Protein–protein interaction.** Yeast two-hybrid reports binary, direct, pairwise binding in a nuclear context with both proteins as fusions. Affinity purification with mass spectrometry reports co-complex membership, not binary contact: a bait pulls a complex, and the naive spoke or matrix models convert that into pairwise edges that may not physically touch. Proximity labelling (BioID, TurboID, APEX) reports being within tens of nanometres for the labelling window, which includes transient and compartment-level proximity. These three assays measure three different relations, and merging them into one "interactome" produces a graph whose edges are not commensurable.

**Metabolic.** Correctly a bipartite graph of metabolites and reactions, or equivalently a hypergraph in which a reaction is one hyperedge over several metabolites. Projecting onto a metabolite-metabolite graph by connecting all substrates to all products creates enormous hubs around ATP, NAD(P)H, H$_2$O and CoA — "currency" metabolites that participate in hundreds of reactions without connecting their pathways in any functional sense. Path lengths computed on the unfiltered projection are meaningless: every metabolite is three steps from every other via ATP. Currency-metabolite removal is standard and is itself a judgement call that changes every downstream statistic.

**Regulatory.** Directed and signed: TF to target, activating or repressing. Sources differ sharply in what they certify. ChIP-seq gives binding, not regulation — a large fraction of bound sites have no detectable effect on the target's expression. Perturbation (knockout, CRISPRi, degron) followed by expression profiling gives regulation, including indirect effects propagated through the network. Motif scanning gives neither. RegulonDB for *E. coli* and the yeast equivalents are the small, well-curated cases; human regulatory networks are mostly inferred (Ch. 255).

**Signalling.** Directed, signed, and inherently dynamic: an edge means "modifies the activity of", and the same edge can be active or not depending on cell state. Static signalling graphs are a projection over conditions.

**Genetic interaction.** An edge is a deviation of double-mutant fitness from the product of single-mutant fitnesses. Negative (aggravating, synthetic sick/lethal) and positive (alleviating) interactions have different biological interpretations, and the global yeast map built from millions of double mutants (Costanzo et al., *Science* 2016) remains the reference dataset. Genetic interaction is not physical interaction: functionally related genes interact genetically whether or not their products ever meet.

**Co-expression.** A correlation over samples. It is not a network in the mechanistic sense at all, and calling it one is the most consequential category error in the field.

## Representation choices that change the answer

- **Directed versus undirected.** Centrality measures, path lengths and community structure all change. Undirected analysis of a directed network silently assumes reciprocity.
- **Signed versus unsigned.** An activation and an inhibition are opposite in function and identical in an unsigned adjacency matrix. Message passing on an unsigned graph propagates influence without regard to sign, which is why downstream prediction of mechanism of action requires sign-aware architectures (Ch. 257).
- **Weighted versus binary.** Thresholding a weighted network at an arbitrary cutoff creates a binary graph whose topology statistics are a function of the cutoff. Report the sensitivity of any topological claim to the threshold, or use a weighted measure.
- **Hypergraph versus graph.** Metabolic reactions and protein complexes are hyperedges. Projection loses the constraint that a reaction's participants act jointly.
- **Multilayer.** Genes, proteins, metabolites and phenotypes form distinct layers with distinct intra-layer and inter-layer edge semantics. Collapsing layers into one graph makes "distance" a mixture of incommensurable relations.

## Topology measures and their routine overinterpretation

Degree, betweenness, closeness, eigenvector centrality, clustering coefficient, assortativity and $k$-core are cheap to compute and almost always reported. Three standing problems.

**The scale-free claim.** The influential early finding that biological networks have power-law degree distributions does not survive careful statistical testing. Applying proper maximum-likelihood fitting with goodness-of-fit testing and comparison against alternative heavy-tailed distributions across thousands of real networks, strong evidence for scale-free structure is rare, and most biological networks are better described by log-normal or stretched-exponential distributions (Broido and Clauset, *Nature Communications* 2019). Separately, a subnetwork sampled from a scale-free network is generally not scale-free, and the interactome maps available are samples — so the observed degree distribution was never a reliable estimator of the true one in the first place (Stumpf et al.).

**Centrality–lethality.** The observation that high-degree proteins in the yeast interactome are enriched for essentiality (Jeong et al., *Nature* 2001) launched a large literature. It is confounded in at least three ways: protein abundance correlates with both detectability in AP-MS and essentiality; essential genes are studied more and therefore acquire more curated edges; and hubs are enriched for members of essential complexes, so the relation may be about complex membership rather than topology. The correlation is real; the causal reading — that being a hub makes a protein essential — is not established by it.

**Study bias.** In literature-curated networks, a protein's degree is strongly predicted by the number of publications mentioning it. Any analysis whose conclusion depends on degree, in a curated network, is partly an analysis of what researchers chose to study. Systematic, unbiased maps exist precisely to control for this: HuRI (Luck et al., *Nature* 2020) reports roughly 53,000 binary interactions among about 8,275 proteins from systematic all-by-all screening, and its degree distribution is markedly less skewed than the curated literature's.

The correct null model for any topology statistic is degree-preserving randomization, not Erdős–Rényi. Most "significant" topological findings against an ER null are statements that the network has a heavy-tailed degree distribution, which was already known.

```python
import networkx as nx
import numpy as np

def degree_preserving_null(G, statistic, n_rep=1000, n_swap_mult=10, seed=0):
    """Z-score of `statistic` against the configuration-model null that
    preserves each node's degree exactly (double-edge swaps)."""
    rng = np.random.default_rng(seed)
    obs = statistic(G)
    null = np.empty(n_rep)
    for r in range(n_rep):
        H = G.copy()
        nx.double_edge_swap(H, nswap=n_swap_mult * H.number_of_edges(),
                            max_tries=200 * H.number_of_edges(),
                            seed=int(rng.integers(1 << 31)))
        null[r] = statistic(H)
    return obs, null.mean(), null.std(ddof=1), (obs - null.mean()) / null.std(ddof=1)

# Example: is the clustering coefficient higher than degree alone explains?
# G = nx.read_edgelist("huri.tsv")
# print(degree_preserving_null(G, nx.transitivity))
```

For directed or signed networks the swap must preserve in-degree, out-degree and sign separately; `nx.directed_edge_swap` handles the first two and sign must be handled by stratifying swaps within sign classes.

## Incompleteness and ascertainment bias

Every published network is a biased sample. The biases are known and partly correctable.

**Coverage.** Systematic human binary-interaction screening has tested a large fraction of the all-by-all protein space but with per-pair sensitivity well below one, so absence of an edge is weak evidence of absence of interaction. Estimates of total human binary interactome size derived from screen sampling statistics are in the hundreds of thousands of interactions, against which current maps are a minority fraction. Metabolic networks are better covered for model organisms and worse for anything else; gap-filling in reconstructions (Ch. 445) adds reactions with no direct evidence, and those gap-filled reactions propagate into every topological analysis of the reconstruction.

**Assay bias.** Y2H under-detects membrane proteins and interactions requiring post-translational modification or a specific compartment; AP-MS under-detects transient and low-affinity binding and over-reports abundant contaminants (hence CRAPome-style contaminant controls); proximity labelling reports compartment co-residence as interaction.

**Reference bias.** Interactions curated from the literature are concentrated in the pathways that attract funding. A disease-module analysis performed on a curated network will find modules in well-studied disease areas, which is what the input encodes.

**Reporting bias on negatives.** Failed interaction tests are rarely deposited, so the distinction between "tested and negative" and "untested" is usually unavailable. This is what makes supervised link prediction on interactomes ill-posed: the negative set is constructed by sampling unobserved pairs, which includes true positives at an unknown rate, and reported AUROC is inflated accordingly.

**Correction strategies.** Restrict to systematic screens where the question is topological; stratify by evidence type and report per-stratum results; include publication count as a covariate when degree is a predictor; and when evaluating a link predictor, use a temporal split on curation date (train on edges known before year $T$, test on edges added after) rather than a random split, which is the network analogue of the leakage problem of Ch. 14.

## What a network analysis can and cannot establish

Sound: identifying that a gene set is more densely interconnected than degree-matched random sets; prioritizing candidates by proximity to a known seed set for experimental follow-up; detecting that two conditions have different network structure when the networks were built from matched assays.

Not sound without additional evidence: inferring that a hub is functionally important from its degree; inferring direction or sign from an undirected network; inferring mechanism from path existence; comparing centrality across networks built from different assays; and treating a topology statistic's significance against an inappropriate null as a biological finding.

The networks in this chapter are inputs to the knowledge graphs of Ch. 256 and the representation learning of Ch. 257, and every bias above is inherited by the models trained on them. A graph foundation model pretrained on a curated interactome has learned the curation process as well as the biology, and the two are not separable at inference time.
