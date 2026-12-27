# Chapter 260 - Module Detection and Network Medicine

Network medicine rests on one hypothesis: the molecular determinants of a disease are not scattered at random over the interactome but cluster in a connected neighbourhood, the disease module. If true, the module is a target set, proximity to it predicts drug efficacy, and overlap between two modules predicts comorbidity. The hypothesis has measurable support, bounded by interactome incompleteness and by study bias in a way that most applications do not control.

## Community detection

**Modularity maximization.** Modularity

$$Q = \frac{1}{2m}\sum_{ij}\left(A_{ij} - \frac{k_i k_j}{2m}\right)\delta(c_i, c_j)$$

compares within-community edge density to the configuration-model expectation. Louvain optimizes it greedily by local moves and aggregation; Leiden (Traag, Waltman and van Eck, *Scientific Reports* 2019) adds a refinement phase that guarantees communities are internally connected — Louvain can and does return communities that are internally disconnected, which is a defect rather than a trade-off, so use Leiden.

Modularity has a **resolution limit** (Fortunato and Barthélemy): communities smaller than roughly $\sqrt{2m}$ edges cannot be resolved, because merging two such communities increases $Q$. On an interactome with $10^5$ edges, this puts the floor near 450 edges, which is larger than most protein complexes. Use the Constant Potts Model objective in Leiden, which has no resolution limit, and scan the resolution parameter, reporting the structure's stability across the scan rather than one partition.

**Stochastic block models.** Degree-corrected SBMs fit a generative model with group-to-group connection probabilities and select the number of groups by minimum description length, which gives a principled answer to "how many communities" and detects assortative and disassortative structure alike. Modularity methods can only find assortative structure, so a functional group defined by connecting *to the same things* rather than to each other is invisible to them.

**WGCNA** is the dominant method for co-expression modules: soft-threshold the correlation matrix by a power $\beta$ chosen for approximate scale-free topology, compute the topological overlap measure, cluster hierarchically, and cut the dendrogram dynamically. Its modules are summarized by eigengenes (first principal component), which are then correlated with traits. The caution is that WGCNA modules are co-expression modules — Ch. 254 — and the standard pipeline's $\beta$ selection criterion rests on the scale-free assumption that Ch. 254 shows is usually unsupported; in practice $\beta$ is a smoothing parameter and the modules are robust to it over a reasonable range.

**Overlapping and local methods.** Proteins participate in several complexes, so hard partitions are structurally wrong for PPI networks. Clique percolation (CFinder), MCL (Markov clustering, long the default for complex detection), and seed-and-expand local methods return overlapping modules. For the specific task of recovering known protein complexes, MCL and its derivatives remain competitive with far more elaborate methods.

## Disease modules, measured

Menche et al. (*Science* 2015) quantified the hypothesis on an interactome of 13,460 proteins and 141,296 physical interactions, with 299 MeSH-defined diseases each having at least 20 associated genes from OMIM and GWAS. Results:

- **226 of the 299 diseases** show a statistically significant tendency to form a module, judged by both the size $S$ of the largest connected subgraph of disease proteins and the mean shortest distance $d_s$ among them.
- Percolation theory applied to the interactome gives a critical size $N_c \approx 25$: a disease with fewer than about 25 known genes cannot have an observable module in an interactome of this coverage, regardless of whether one exists. This is the sharpest available statement of what incompleteness costs, and it means that negative module findings for sparsely annotated diseases are uninformative.
- The separation measure

$$s_{AB} = \langle d_{AB}\rangle - \frac{\langle d_{AA}\rangle + \langle d_{BB}\rangle}{2}$$

distinguishes overlapping ($s_{AB} < 0$) from separated ($s_{AB} > 0$) module pairs. **93% of disease pairs are topologically separated** and 7% overlap.

- Overlapping pairs show higher GO similarity, co-expression, symptom similarity and comorbidity, with relative risk of 10 or more against approximately 1 for separated pairs. The relation holds for 717 overlapping pairs that share no genes at all, which is the result that makes the module concept more than a restatement of shared-gene annotation.

## Proximity-based repurposing

Guney et al. (*Nature Communications* 2016) formalized drug–disease proximity. Given drug targets $T$ and disease genes $S$, define a distance and compare it to a degree-preserving null:

$$d_c(T,S) = \frac{1}{|T|}\sum_{t \in T} \min_{s \in S} d(t,s), \qquad z = \frac{d_c - \mu_{\mathrm{null}}}{\sigma_{\mathrm{null}}},$$

where the null is built by repeatedly sampling degree-matched random node sets of the same sizes. Variants use the shortest, centre, kernel or separation measure rather than the closest; the closest measure performed best for distinguishing drug–disease pairs with a known indication.

**The degree-matched null is not optional.** Drug targets are high-degree proteins, disease genes are high-degree proteins, and high-degree nodes are close to everything. Against a uniform-random null, nearly every drug is significantly proximal to nearly every disease. The degree-preserving null removes that, and binning degree logarithmically (so that a degree-500 hub is matched against other hubs, not against degree-50 nodes) is necessary because the degree distribution is heavy-tailed.

```python
import numpy as np
import networkx as nx
from collections import defaultdict

def degree_bins(G, bin_min=100):
    """Log-ish degree bins, each with at least bin_min nodes, for degree-matched
    sampling. Returns {node: list of nodes in its bin}."""
    by_deg = defaultdict(list)
    for n, d in G.degree():
        by_deg[d].append(n)
    degrees = sorted(by_deg)
    bins, cur = [], []
    for d in degrees:
        cur.extend(by_deg[d])
        if len(cur) >= bin_min:
            bins.append(cur); cur = []
    if cur:
        if bins:
            bins[-1].extend(cur)
        else:
            bins.append(cur)
    return {n: b for b in bins for n in b}

def closest_distance(G, sources, targets, sp=None):
    sp = sp or dict(nx.all_pairs_shortest_path_length(G))
    vals = []
    for s in sources:
        ds = [sp[s][t] for t in targets if t in sp.get(s, {})]
        if ds:
            vals.append(min(ds))
    return np.mean(vals) if vals else np.inf

def proximity_z(G, drug_targets, disease_genes, n_perm=1000, seed=0, sp=None):
    """Guney-style proximity with a degree-preserving null."""
    rng = np.random.default_rng(seed)
    sp = sp or dict(nx.all_pairs_shortest_path_length(G))
    T = [n for n in drug_targets if n in G]
    S = [n for n in disease_genes if n in G]
    if not T or not S:
        return np.nan, np.nan
    obs = closest_distance(G, T, S, sp)
    bins = degree_bins(G)
    null = np.empty(n_perm)
    for i in range(n_perm):
        T_r = [rng.choice(bins[t]) for t in T]
        S_r = [rng.choice(bins[s]) for s in S]
        null[i] = closest_distance(G, T_r, S_r, sp)
    return obs, (obs - null.mean()) / null.std(ddof=1)
```

Precomputing all-pairs shortest paths is $O(nm)$ and memory-heavy on a full interactome; for repeated screening, compute single-source BFS from the disease gene set only and cache, which is what makes a genome-scale screen tractable.

## Network propagation

Guilt-by-association generalizes from "neighbours of known genes" to a diffusion over the whole network. Random walk with restart solves

$$p = (1 - \alpha)\, W p + \alpha\, p_0,$$

with $W$ the column-normalized adjacency, $p_0$ the seed distribution and $\alpha$ the restart probability; the closed form $p = \alpha (I - (1-\alpha)W)^{-1} p_0$ is practical for networks up to tens of thousands of nodes and otherwise iterated. Related kernels: the heat kernel $e^{-tL}$ and the regularized Laplacian. Cowen et al. (*Nature Reviews Genetics* 2017) surveyed the family and its applications; the empirical regularity is that propagation amplifies weak genetic association signal by aggregating it over network neighbourhoods and consistently outperforms ranking by single-gene statistics for gene prioritization.

$\alpha$ controls locality: high restart keeps mass near the seeds, low restart spreads it over the network and makes the ranking converge toward degree. At $\alpha \to 0$ the stationary distribution *is* degree-proportional, so a propagation result with a small restart probability and no degree correction is a degree ranking. Normalize scores against a degree-matched seed permutation, exactly as for drug-disease proximity above.

## Failure modes

**Study bias, again.** Disease genes are genes studied in that disease, drug targets are proteins studied as targets, and curated interactions are concentrated in studied proteins. Proximity between two well-studied sets in a curated network is partly an artefact of co-study. The degree-matched null controls for degree and not for study intensity; a stronger control is to additionally match on publication count per node, which is cheap to compute from PubMed gene2pubmed and is rarely done.

**Interactome dependence.** Module size, separation and proximity all change with the interactome used. Results computed on a literature-curated network, a systematic screen and a functional network (STRING with text-mining edges) are not comparable, and STRING's text-mining channel in particular introduces co-citation as an edge type, which makes co-study into topology directly. Report the network, its version, and the edge types included; rerun on at least one alternative network.

**Cross-validation leakage.** Holding out disease genes to evaluate prioritization leaks when the held-out gene's edges were curated in the same papers that established its disease association. A gene associated with a disease is often connected to the other disease genes because someone looked for that connection. Temporal splits on the association's curation date are the available mitigation.

**Module as target set.** A statistically significant module is evidence of topological clustering, not evidence that perturbing the module's members treats the disease. The step from proximity to efficacy is a prediction requiring validation, and the reported enrichment of known indications among proximal pairs is a retrospective statistic on drugs that were developed for reasons including their network context.

## What to use when

For protein complexes from a PPI network: MCL or an overlapping method, evaluated against CORUM.

For co-expression modules from bulk or pseudobulk expression: WGCNA, with the eigengene–trait correlations treated as association and the $\beta$ sensitivity reported.

For communities in a heterogeneous knowledge graph: Leiden with the Constant Potts Model over a resolution scan, or a degree-corrected SBM when the number of communities matters and disassortative structure is plausible.

For gene prioritization from a seed set: random walk with restart with degree-matched normalization and a temporal split, benchmarked against ranking by seed-set adjacency alone.

For repurposing candidates: closest-measure proximity with a degree-matched null on at least two independent interactomes, reported as a ranked shortlist for experimental testing rather than as predicted efficacy.
