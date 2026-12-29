# Chapter 65 - Trajectories and Dynamics

- [Pseudotime](#pseudotime)
  - [Monocle 3](#monocle-3)
  - [PAGA](#paga)
  - [Palantir](#palantir)
- [RNA velocity and what breaks](#rna-velocity-and-what-breaks)
  - [Which assumption fails where](#which-assumption-fails-where)
  - [Identifiability, and the statistical critique](#identifiability-and-the-statistical-critique)
  - [What to do about it](#what-to-do-about-it)
- [Heritable barcode lineage tracing](#heritable-barcode-lineage-tracing)
- [Metabolic labelling](#metabolic-labelling)

A single-cell experiment is a snapshot. Dynamics must therefore be inferred from the geometry of the snapshot, supplied by a second measurement that carries time, or recovered from a heritable mark that records ancestry. The three strategies differ in what they can establish, and conflating them is the commonest error in this part of the field.

Pseudotime orders cells along a manifold and says nothing about direction or rate. RNA velocity attempts to recover direction from the ratio of unspliced to spliced transcripts under a kinetic model whose assumptions are frequently violated in ways documented below. Metabolic labelling measures new versus old RNA directly, converting the inference into an estimation problem. Lineage tracing records which cells shared an ancestor and is the only approach that observes relatedness rather than inferring it.

Normalization, PCA, the kNN graph, Leiden clustering and UMAP are prerequisites, treated in Ch. 61; quality control in Ch. 60.

## Pseudotime

Pseudotime assigns each cell a scalar position along an inferred progression. It is identified only up to a monotone transformation, so the quantity that means something is cell order, not value, and any statement of the form "the transition occurs at pseudotime 0.4" is uninterpretable without reference to that specific run.

The dynverse benchmark (Saelens et al., *Nat. Biotechnol.* 2019) evaluated 45 methods on 110 real and 229 synthetic datasets across accuracy, scalability, stability under subsampling and usability, and concluded that tool choice should be driven by the known or expected trajectory topology. That recommendation is a statement about the methods' structural assumptions: methods differ mainly in which topologies they can represent (linear, bifurcating, tree, connected or disconnected graph), and a method that cannot express the true topology will return a wrong answer confidently.

### Monocle 3

Monocle's lineage runs from an unsupervised linear ordering (Monocle 1) through reversed graph embedding (Monocle 2) to a UMAP-based principal graph (Monocle 3, Cao et al., *Nature* 2019).

The Monocle 2 formulation, DDRTree (Qiu et al., *Nat. Methods* 2017), makes the structure explicit. It simultaneously learns a linear projection $W$, latent coordinates $z_i$, graph node positions $y_k$, a spanning-tree adjacency $b$, and soft assignments $r_{ik}$:

$$\min_{W,B,R,Z,Y} \sum_i \lVert x_i - W z_i \rVert^2 + \frac{\lambda}{2}\sum_{k,k'} b_{kk'} \lVert W y_k - W y_{k'} \rVert^2 + \gamma \sum_{k}\sum_i r_{ik}\!\left( \lVert z_i - y_k \rVert^2 + \sigma \log r_{ik} \right)$$

subject to $b$ forming a spanning tree, $W^\top W = I$, and $\sum_k r_{ik} = 1$ with $r_{ik} \geq 0$. The first term is reconstruction, the second penalizes long tree edges so the graph stays compact, and the third assigns cells to nodes with the $\sigma \log r$ entropy term softening what would otherwise be k-means. The problem is solved by alternating optimization, with the graph node count set as $K = N$ for $N < 100$ and $K = 2 \cdot 100 \log N / (\log N + \log 100)$ otherwise, so cost in the expensive steps is independent of cell count at fixed $K$.

Monocle 3 replaces the learned linear projection with UMAP, partitions cells by an approximate-graph community test so that disconnected biology stays disconnected, and fits a SimplePPT principal graph within each partition. Pseudotime is geodesic distance along the principal graph from a user-selected root. Two consequences follow. The root is an input, not an output: Monocle 3 cannot determine direction, and choosing the wrong root reverses every conclusion. And the trajectory inherits UMAP's distortions, including its sensitivity to `min_dist` and `n_neighbors`, so a branch that appears or disappears when those change is an embedding artefact.

```r
library(monocle3)
cds <- new_cell_data_set(counts, cell_metadata = meta, gene_metadata = genes)
cds <- preprocess_cds(cds, num_dim = 50)
cds <- align_cds(cds, alignment_group = "batch")          # residual batch removal
cds <- reduce_dimension(cds, reduction_method = "UMAP")
cds <- cluster_cells(cds)                                  # also computes partitions
cds <- learn_graph(cds, use_partition = TRUE,
                   learn_graph_control = list(minimal_branch_len = 10))
cds <- order_cells(cds, root_cells = colnames(cds)[meta$cell_type == "HSC"])
graph_test(cds, neighbor_graph = "principal_graph", cores = 8)   # Moran's I per gene
```

`graph_test` computes Moran's I over the principal graph, a spatial autocorrelation statistic rather than a differential expression test, which is the right form: the question is whether expression varies smoothly along the trajectory, not whether two groups differ.

### PAGA

PAGA (Wolf et al., *Genome Biol.* 2019) does not fit a trajectory. It quantifies, for each pair of clusters, whether the number of kNN edges between them exceeds what a null model predicts, and returns a coarse graph whose edge weights are those ratios. This sidesteps the question of topology entirely: tree, cycle and disconnected structures are all representable because nothing is fitted.

The statistic, as implemented in `scanpy.tl.paga` with `model='v1.2'`: build a binary graph from the kNN distance matrix, partition it, and for clusters $i$ and $j$ with sizes $n_i$, $n_j$, total cells $n$, inter-cluster edge count $\epsilon_{ij}$ (symmetrized), and $e_i$ the total number of edges incident to cluster $i$ (intra-cluster edges plus its inter-cluster edges),

$$\mathbb{E}_{ij} = \frac{e_i n_j + e_j n_i}{n-1}, \qquad c_{ij} = \min\!\left(\frac{\epsilon_{ij}}{\mathbb{E}_{ij}},\, 1\right)$$

The null is a configuration-style model in which cluster $i$'s $e_i$ edge endpoints attach to cells chosen uniformly, so cluster $j$ receives a share $n_j/(n-1)$; the expression symmetrizes over both directions. Capping at 1 makes $c_{ij}$ a confidence rather than an enrichment. The authors are explicit that no p-value is provided, because the null strongly overestimates the expected value and does not capture what "connected" means in real data. A tree-like subgraph is obtained as a minimum spanning tree on the reciprocal connectivities.

```python
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import minimum_spanning_tree

def paga_connectivity(knn_adj, labels):
    """knn_adj: sparse (N, N) binary kNN adjacency. labels: (N,) integer clusters."""
    A = sp.csr_matrix(knn_adj)
    A.data = np.ones_like(A.data, dtype=np.float64)
    K = int(labels.max()) + 1
    n = A.shape[0]
    M = sp.csr_matrix((np.ones(n), (np.arange(n), labels)), shape=(n, K))

    block = (M.T @ A @ M).toarray()            # block[i, j] = edges from i to j
    n_k = np.asarray(M.sum(0)).ravel()
    e_inner = np.diag(block).copy()
    inter = block - np.diag(np.diag(block))
    e_k = e_inner + inter.sum(axis=1)          # edges incident to cluster k
    eps = inter + inter.T                      # symmetrized inter-cluster edges

    expected = (e_k[:, None] * n_k[None, :] + e_k[None, :] * n_k[:, None]) / (n - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        C = np.where(expected > 0, eps / expected, 1.0)
    C = np.minimum(C, 1.0)
    np.fill_diagonal(C, 0.0)

    inv = np.where(C > 0, 1.0 / np.maximum(C, 1e-12), 0.0)
    tree = minimum_spanning_tree(sp.csr_matrix(inv)).toarray()
    return C, np.where(tree > 0, C, 0.0)
```

PAGA's limitation is stated by its authors: the kNN graph contains only topology, so a connection need not be a biological transition. Two clusters are adjacent in the graph if their expression profiles are similar, and similarity between a progenitor and its product is confounded with similarity between two convergent states. PAGA's partitions come from Louvain or Leiden at a chosen resolution, and the abstracted graph changes with that resolution.

### Palantir

Palantir (Setty et al., *Nat. Biotechnol.* 2019) treats differentiation as an absorbing Markov chain and returns, per cell, a probability of reaching each terminal fate rather than a single assignment.

The construction: normalize, log-transform, reduce by PCA (300 components in the CD34+ analysis) and then diffusion maps, choosing the number of components from the eigengap; build a kNN graph in diffusion space; compute an initial pseudotime as shortest-path distance from a user-supplied early cell, then refine it iteratively using distances from waypoints sampled to span the manifold (1,200 waypoints for CD34+); orient the undirected edges so they agree with the pseudotime ordering; assign transition probabilities to the directed edges; identify terminal states as cells that are both extrema of diffusion components and outliers of the chain's stationary distribution, and make them absorbing.

With states ordered transient-first, $P = \begin{pmatrix} Q & R \\ 0 & I \end{pmatrix}$, the fundamental matrix is $N = (I-Q)^{-1}$ and absorption probabilities are $B = NR$, where $B_{ij}$ is the probability that a walk from transient cell $i$ ends in terminal state $j$. Differentiation potential is the entropy $-\sum_j B_{ij}\log B_{ij}$, which decreases as a cell commits. Gene trends along pseudotime are fitted with generalized additive models weighted by branch probability, so a gene's trajectory toward one fate is estimated using the cells likely to take it.

```python
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.sparse.csgraph import dijkstra

def palantir_fates(knn_dist, start, terminals, n_waypoints=1200, back=1e-3, seed=0):
    """knn_dist: sparse (N,N) kNN distances in diffusion space.
    Returns pseudotime, branch probabilities (N x |terminals|), entropy.
    `back` down-weights rather than deletes backward edges, which keeps the
    transient sub-chain irreducible so that (I - Q) stays invertible."""
    rng = np.random.default_rng(seed)
    N = knn_dist.shape[0]

    # --- pseudotime: shortest path from start, refined against waypoints ---
    wp = np.unique(np.concatenate([[start], terminals,
                                   rng.choice(N, min(n_waypoints, N), replace=False)]))
    D = dijkstra(knn_dist, directed=False, indices=wp)          # (|wp|, N)
    t = D[np.where(wp == start)[0][0]].copy()
    t[~np.isfinite(t)] = np.nanmax(t[np.isfinite(t)])
    for _ in range(25):
        # orient each waypoint's distance by its own pseudotime, then average
        signed = np.where(t[wp][:, None] <= t[None, :], 1.0, -1.0) * D + t[wp][:, None]
        w = 1.0 / (1.0 + D ** 2)
        t_new = (signed * w).sum(0) / w.sum(0)
        if np.max(np.abs(t_new - t)) < 1e-6:
            t = t_new
            break
        t = t_new

    # --- directed transition matrix consistent with pseudotime ---
    A = sp.coo_matrix(knn_dist)
    sigma = np.median(A.data) + 1e-12
    w = np.exp(-(A.data ** 2) / sigma ** 2)
    w = w * np.where(t[A.col] >= t[A.row], 1.0, back)            # down-weight backward
    T = sp.lil_matrix(sp.csr_matrix((w, (A.row, A.col)), shape=(N, N)))
    for k in terminals:                                          # make absorbing
        T.rows[k], T.data[k] = [int(k)], [1.0]
    T = sp.csr_matrix(T)
    T = sp.diags(1.0 / np.maximum(np.asarray(T.sum(1)).ravel(), 1e-12)) @ T

    # --- absorption probabilities B = (I - Q)^{-1} R ---
    trans = np.setdiff1d(np.arange(N), terminals)
    Q = sp.csc_matrix(T[trans][:, trans])
    R = np.asarray(T[trans][:, terminals].todense())
    B = np.zeros((N, len(terminals)))
    B[trans] = splu(sp.eye(len(trans), format="csc") - Q).solve(R)
    B[terminals, np.arange(len(terminals))] = 1.0
    B = np.clip(B, 0.0, None)
    B = B / np.maximum(B.sum(1, keepdims=True), 1e-12)
    ent = -(B * np.log(np.maximum(B, 1e-12))).sum(1)
    return t, B, ent
```

The authors' own limitations are the honest list. Progression is assumed unidirectional from less to more differentiated, which "fails in aberrant systems such as cancer", and dedifferentiation cannot be distinguished from scRNA-seq alone. Transitions are memoryless, though developmental history may be recorded in the epigenome. Terminal-state detection failed for tuft cells in mouse colon, too similar to early cells, and had to be set manually. Peak differentiation potential did not coincide with the start of pseudotime in mouse hematopoiesis, attributed to too few multipotent cells. Branch-probability correlations dropped for the plasmacytoid dendritic cell branch at $k=25$ from insufficient graph connectivity. And a representative start cell plus asynchronous sampling of the full range of states is required, which excludes synchronized time-course designs.

CellRank 2 (Weiler, Lange et al., *Nat. Methods* 2024) generalizes this architecture by separating the construction of the transition matrix (kernels) from its analysis (estimators). Kernels build a Markov chain from pseudotime (biasing kNN edges toward increasing pseudotime by soft or hard thresholding), from RNA velocity, from a CytoTRACE-style stemness score derived from the number of expressed genes (which needs no root cell), from experimental time points via Waddington optimal transport, or from metabolic labelling rates. The estimator is generalized Perron cluster cluster analysis, which coarse-grains the chain into macrostates classified as initial, intermediate or terminal, with fate probabilities as absorption probabilities computed toward a pseudo-state built from 30 representative cells per terminal state, a roughly 30-fold speed-up. The reported scaling includes running the CytoTRACE kernel on a 1.3-million-cell mouse organogenesis atlas in under two minutes where the original implementation failed above 80,000 cells, and roughly 9-fold faster macrostates and 56-fold faster fate probabilities with thresholded real-time kernels on a 165,892-cell dataset.

## RNA velocity and what breaks

The model (La Manno et al., *Nature* 2018) is two ODEs for unspliced $u$ and spliced $s$ per gene:

$$\frac{du}{dt} = \alpha(t) - \beta u, \qquad \frac{ds}{dt} = \beta u - \gamma s, \qquad v = \beta u - \gamma s$$

Velocyto estimates $\gamma/\beta$ by regression on the extremal quantiles of the $(s, u)$ phase plot, assuming the extremes are at steady state. scVelo (Bergen et al., *Nat. Biotechnol.* 2020) fits the full piecewise-deterministic solution with per-gene induction and repression phases and a per-gene latent time, then aggregates gene times into a global latent time. Velocities are projected onto an embedding as arrows by converting each cell's velocity into transition probabilities over its neighbours and taking a weighted mean of displacement directions.

Two bodies of critique exist: Bergen, Soldatov, Kharchenko and Theis (*Mol. Syst. Biol.* 2021), from scVelo's own authors, and Gorin, Fang, Chari and Pachter (*PLoS Comput. Biol.* 2022, bioRxiv 2022.02.12.480214), which attacks the statistical foundations. The failures they identify are specific, and naming them generically as "velocity can be unreliable" loses the information.

### Which assumption fails where

**Constant transcription rate, violated by transcriptional boosts.** The dynamical model allows $\alpha$ to take one value during induction and zero during repression. If $\alpha$ increases again within a lineage, the phase portrait's upper arm moves up and the fitted $\gamma/\beta$ puts cells below the fitted steady-state line, yielding negative velocity that is read as down-regulation. Bergen et al. document this in erythroid maturation in mouse gastrulation and in human bone marrow CD34+ cells, where the inferred direction is reversed in exactly the lineage of interest.

**Constant splicing and degradation rates across a lineage.** If $\gamma$ changes with time, the curvature of the phase portrait changes sign. Bergen et al. show that a slow decrease in splicing rate or an increase in degradation rate flips curvature, and report *RBPMS* reversing direction in cord blood CD34+ hematopoiesis, attributed to time-dependent degradation, with *CD99* and *CD44* showing simultaneous apparent up- and down-regulation.

**One induction and one repression event per gene.** This is the "multiple kinetic regimes" failure: a gene with different kinetics in different lineages produces several slopes in one phase plot, and a single fit averages them. Dentate gyrus neurogenesis is their example.

**Steady state is observed.** The velocyto estimator needs the extremal quantiles to be at equilibrium. In a mature, non-differentiating population nothing is transient, so the regression fits noise and the projection step still produces arrows. Bergen et al. show this for mature PBMCs (Zheng et al. 2017), where the embedded arrows derive from three genes (*NKG7*, *IGHM*, *GNLY*) with no transient states at all. An arrow field is always produced; its existence is not evidence of dynamics.

**The full kinetic trajectory is sampled.** Their "incomplete scope of observation" case: a gene up-regulated only at the end of the process, or down-regulated only at the start, contributes a truncated phase portrait from which the rates are not recoverable.

**Sufficient kinetic signal.** Curvature in the phase plot comes from the splicing-to-degradation ratio. Where splicing is slower than degradation the portrait is close to a straight line and the fit is unidentifiable. This is gene-specific and not diagnosable from the fit quality.

**Constant degradation and nuclear export, for nuclei.** Single-nucleus data violates the compartment assumptions, and Bergen et al. note that corrections for this have not been conclusively verified.

**Spliced and unspliced modalities remain linked under batch correction.** Correcting the spliced matrix (Ch. 62) without the unspliced matrix breaks the ratio the model depends on. The authors recommend fitting each sample separately rather than integrating first.

**Unbiased gene selection.** Intron proximity to the 3' end creates compositional bias in which genes have detectable unspliced counts under 3' chemistry, and concurrent processes such as the cell cycle distort the projection.

### Identifiability, and the statistical critique

Gorin et al. attack the layer beneath. Four points are structural.

*The binary spliced/unspliced classification does not exist.* The average human transcript has four to seven introns, so between the nascent and terminal forms lies a combinatorial set of partially spliced intermediates. Assigning every UMI with an intronic read to "unspliced" conflates parent with intermediate; assigning every UMI with a splice junction to "spliced" conflates intermediate with terminal. The binary model holds approximately only when one terminal isoform predominates and one splicing step is rate-limiting, and the literature they cite reports non-negligible minor isoforms and physiologically significant intron retention.

*Time scale is not identifiable from a snapshot.* The system is invariant under $(\alpha, \beta, \gamma, t) \mapsto (c\alpha, c\beta, c\gamma, t/c)$, so only ratios are recoverable and velocity carries units of an unknown time scale. Worse, $u$ and $s$ have different capture efficiencies, so the fitted $\gamma/\beta$ absorbs a technical factor that varies with protocol. Gorin et al. put this as the gene-specific components of velocity being underspecified through their direct dependence on the imputation neighbourhood and the splicing timescale.

*The noise model contradicts known transcriptional biophysics.* A continuous deterministic model fitted with Gaussian residuals is inappropriate in the low-copy-number regime that covers most of the transcriptome; fitting mean abundance invokes the central limit theorem for a small strictly positive quantity. If induction and repression periods are long, as for a stationary population, the model implies genome-wide constitutive transcription, which would make stationary populations Poisson. Three decades of evidence support bursty transcription described by a telegraph model instead. This has a direct consequence for the standard gene filter: velocyto retains genes with spliced-unspliced Pearson correlation above 0.05 on the grounds that a stationary constitutive gene has zero correlation, but bursty transcription yields strictly positive correlations, so the filter does not separate dynamic from stationary genes.

*Smoothing is circular and the gene-wise likelihood factorization is wrong.* kNN pooling is defined as denoising in velocyto's text and as an estimator of $\mu_u(t), \mu_s(t)$ in scVelo, and in both cases the neighbourhood is computed from the same observed counts, so the "correction" is circular. Varying $k$ on the human embryonic forebrain data distorts the phase plots with no apparent optimum. In scVelo, the per-gene latent times $t_i$ are shared across genes in reality but the optimization splits the likelihood into independent per-gene problems, which is not a valid factorization; the implementation patches this afterwards by identifying root cells from the velocity embedding and aggregating gene-specific times at a quantile near the median, a procedure that presupposes the velocity graph is already self-consistent.

*The embedding step destroys the quantitative content.* Two-dimensional embeddings distort pairwise relationships at a rate growing as $O(\sqrt{M})$ in the number of cells $M$, and the velocity arrows are defined with reference to embedding neighbours. Gorin et al. find that PCA retained the known radial glia to neuroblast to neuron relationship while UMAP and t-SNE suggested different relationships between the same cell types, and that a Boolean embedding using only the sign of each velocity was as good as the quantitative one, which indicates the magnitudes carry no information that survives projection. The starkest demonstration is that velocyto and scVelo produce qualitatively different directions on the same human embryonic forebrain data from the original publication.

### What to do about it

Velocity is best treated as one weak directional prior among several, which is the design premise of CellRank 2; its authors report the velocity kernel inferring incorrect dynamics in steady-state human hematopoiesis, missing the classical dendritic cell lineage and assigning implausible erythroid-progenitor-to-monocyte transitions, while the pseudotime kernel recovered the expected structure. Their recommendations, which transfer: do not interpret projected velocity streams, since they are parameter-sensitive; use random walks and fate probabilities instead; check whether each kernel's assumptions hold on the system at hand.

Concretely, before reporting a velocity result: confirm the system contains transient states rather than a mature steady-state population; inspect the per-gene phase portraits of the genes driving the embedding rather than only the arrow field; check that the inferred direction agrees with an independent signal (a known marker, an experimental time point, labelling data); and verify stability under the kNN smoothing parameter $k$ and under the choice of embedding. A direction that changes between PCA and UMAP projections is not a result.

## Heritable barcode lineage tracing

Pseudotime and velocity infer relatedness from similarity. Lineage tracing records it. An integrated barcode is inherited by a cell's progeny, so cells sharing a barcode share an ancestor, and the barcode can be read from the same scRNA-seq library as the transcriptome.

Two designs. Static barcodes label a founder population once: LARRY (Weinreb et al., *Science* 2020) uses a random 28-mer in the 3' UTR of an EF1α-driven eGFP transgene, read directly from scRNA-seq reads, with a library of about $0.5 \times 10^6$ barcodes giving under 1% clone collision at 5,000 cells and one or more barcodes detected in 93% of GFP+ cells. Evolving barcodes accumulate edits over time, so the barcode encodes a tree rather than a label: GESTALT (McKenna et al., *Science* 2016) uses a tandem array of CRISPR target sites edited progressively during development, and CARLIN (Bowling et al., *Cell* 2020) places an inducible edit array in a transcribed locus so the record is readable in RNA.

LARRY's result bears directly on everything above. In vitro, about 130,887 transcriptomes with 38% of cells in clones of two or more (5,864 clones); in vivo across ten transplanted mice, about 182,173 cells with 63% in clones of two or more (7,751 clones). Day-2 sister cells were transcriptionally similar, median $R = 0.846$, with about 70% falling in the same or a neighbouring cluster. Progenitors with different fate potentials formed a continuum rather than discrete clusters. And in the predictability analysis, transcription factors were only marginally more informative about fate than size-matched random gene sets, while differentially expressed genes reached about 38% in vitro and 20% in vivo. The paper's claim is that fate choice occurs earlier than inference algorithms detect.

The implication for trajectory inference is direct: transcriptomic state is an incomplete predictor of fate, so a method that infers fate probabilities from transcriptomic geometry has a ceiling set by biology rather than by algorithm quality. Palantir-style branch probabilities and velocity-derived fate maps cannot recover information that the transcriptome does not contain, and the missing information is presumably epigenetic, which is the argument for the multimodal measurements of Ch. 64.

The practical constraints are real. Barcoding requires genetic manipulation, so it is restricted to model organisms and cultured or transplanted cells. Barcodes in the 3' UTR are detected only when that transcript is captured, so detection is depth-dependent and clone assignment is incomplete. Clone size distributions are heavy-tailed, so a handful of clones dominate and most are singletons. Evolving barcodes saturate, losing resolution at late time points, and edits are not independent, since deletions between sites remove downstream targets; recorder capacity, editing-rate calibration and tree reconstruction from the recorded edits are treated in Ch. 566. Transplantation and culture are themselves perturbations. CoSpar (Wang et al., *Nat. Biotechnol.* 2022) infers transition maps from clonal data observed at two time points, which is the right use: clonal data as the supervision signal for a dynamical model rather than as a direct readout. Ch. 569 sets out what such a model licenses and what distinguishes a trajectory from a fate claim.

## Metabolic labelling

Feeding cells a nucleoside analogue for a defined window marks transcripts made during that window, converting the dynamics question from inference to measurement.

The chemistry: 4-thiouridine (4sU, also written S4U) is incorporated into nascent RNA; thiol-linked alkylation with iodoacetamide converts the 4sU to a species that base-pairs as cytosine, so newly made transcripts carry T-to-C conversions that are read directly from the sequence. Each read's conversion count is a binomial observation, and the new-RNA fraction per gene per cell is estimated from a mixture over labelled and unlabelled reads.

| Method | Chemistry | Platform | Scale and system |
|---|---|---|---|
| scSLAM-seq (Erhard et al., *Nature* 2019) | 4sU, thiol alkylation | Plate-based Smart-seq | Low throughput, high per-cell depth; CMV infection of mouse fibroblasts |
| sci-fate (Cao et al., *Nat. Biotechnol.* 2020) | 4sU, alkylation | Combinatorial indexing | Over 6,000 cells; cortisol response in cultured cells |
| scEU-seq (Battich et al., *Science* 2020) | 5-ethynyluridine, click biotinylation and physical separation | Plate-based | Pulse-chase designs giving rates rather than one fraction |
| NASC-seq | 4sU, alkylation | Plate-based | Nascent and mature in parallel |

sci-fate's application measured cell-cycle and glucocorticoid-receptor activation dynamics and their overlap in the same cells, with accompanying software for inferring state transitions, which is the shape of what labelling buys: two measurements of the same cell separated in time by the labelling window, so the transition is observed rather than postulated.

The limitations are chemical rather than statistical. 4sU is cytotoxic and inhibits rRNA synthesis at the concentrations and durations needed for good labelling, so the labelling window perturbs the process being measured, and short windows give few conversions. Incorporation is not uniform across genes, since uridine content varies. Alkylation is incomplete, so a labelled transcript may carry zero conversions and be misclassified as old; and background conversions from sequencing error produce the opposite misclassification, which is why the estimator must be a mixture model with a fitted background rate rather than a threshold on conversion count. At 3' counting depth, most transcripts yield few sequenced bases and therefore few opportunities for a conversion, which is why the plate-based protocols dominate the high-accuracy end.

Dynamo (Qiu et al., *Cell* 2022) builds on labelling data to estimate absolute kinetic rates and then fits a continuous vector field in expression space, from which it computes differential geometry quantities (Jacobians, divergence, curl, acceleration) and performs in silico perturbations. This is the correct destination for the velocity programme: the rates come from a measurement that identifies the time scale, so the vector field has units, and the quantities derived from it are not artefacts of an arbitrary scaling. CellRank 2's metabolic-labelling kernel takes the same route into fate mapping, requiring pulse data at two or more durations or chase data at three or more.
