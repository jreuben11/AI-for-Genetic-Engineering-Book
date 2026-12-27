# Chapter 53 - Tumour Phylogenetics

- [Constraints that define the tree](#constraints-that-define-the-tree)
  - [The clonal illusion](#the-clonal-illusion)
- [Single-cell reconstruction](#single-cell-reconstruction)
  - [Copy-number phylogenies](#copy-number-phylogenies)
- [Migration and seeding](#migration-and-seeding)
- [Timing against whole-genome doubling](#timing-against-whole-genome-doubling)
  - [What the PCAWG timing analysis established](#what-the-pcawg-timing-analysis-established)
- [Parallel evolution within one tumour](#parallel-evolution-within-one-tumour)

A tumour phylogeny is a rooted tree whose root is the normal genome, whose internal vertices are ancestral cell populations, and whose edges carry the somatic alterations acquired between one population and the next. Three distinct objects go by the name. A **mutation tree** places each mutation on an edge and says nothing about population frequency. A **clone tree** has one vertex per clone, with each clone defined by the set of mutations on the path from the root, and carries a frequency per clone per sample. A **cell lineage tree** has one leaf per observed cell. Bulk sequencing supports the first two; single-cell sequencing supports the third, and the clone tree is recovered from it by collapsing clades.

Clustering mutations into clones from variant allele frequency and allele-specific copy number, and the identifiability limits of that step, are (Ch. 52). What follows takes a cluster assignment and per-sample cancer cell fractions (CCFs) as given and asks what tree they admit, how the tree is constrained by anatomical sampling, how events are ordered against whole-genome doubling, and what it means when the same gene is hit twice on different branches.

## Constraints that define the tree

Two combinatorial constraints do most of the work.

**Infinite sites.** Each genomic site mutates at most once in the tumour's history, and no mutation is subsequently lost. Under this assumption the mutation presence/absence matrix admits a perfect phylogeny, and the tree is unique up to the ordering of mutations within a clone. The assumption fails in exactly the places that matter: a deletion spanning a mutated locus removes the mutation (loss of heterozygosity over a subclonal SNV), CpG hotspots and APOBEC-targeted TpC sites recur, and chromothripsis (Ch. 54) rewrites large intervals. Methods that drop the assumption (SiFit, SCARLET, SPhyR) pay for it in identifiability.

**The pigeonhole principle on CCFs.** If clone $i$ is ancestral to clone $j$, then in every sample $\mathrm{CCF}_i \ge \mathrm{CCF}_j$. More usefully, the *sum condition*: the CCFs of the children of a vertex cannot exceed the CCF of the parent in any sample,

$$\sum_{j \in \mathrm{children}(i)} \mathrm{CCF}_{j,s} \le \mathrm{CCF}_{i,s} \quad \forall s,$$

with the root taking $\mathrm{CCF} = 1$. A pair of clusters whose CCFs sum to more than 1 in some sample cannot both be children of the root, so one must be the ancestor of the other; this is the *crossing rule* used in TRACERx and elsewhere. The constraint is per-sample, which is why multi-region sequencing resolves trees that a single sample cannot: each additional region adds inequalities and prunes the admissible set.

Enumerating the trees consistent with a CCF matrix is the first thing a reconstruction method should do, because the answer is usually "many". The problem is to list the spanning arborescences of the directed graph on clusters whose edge $i \to j$ exists when $\mathrm{CCF}_{i,s} \ge \mathrm{CCF}_{j,s}$ for all $s$, subject to the sum condition at every vertex.

```python
"""Enumerate clone trees consistent with a per-sample CCF matrix.

Nodes are mutation clusters; the root is an implicit clone at CCF 1 in every
sample. An arborescence is admissible if, at every vertex, the children's CCFs
sum to no more than the parent's in every sample (the sum condition), with a
tolerance for CCF estimation error.
"""

from itertools import product

import numpy as np


def candidate_parents(ccf, tol=0.0):
    """ccf: (K, S) cancer cell fractions. Returns, for each cluster, the list of
    possible parents, where index K denotes the normal/root vertex."""
    K, _ = ccf.shape
    parents = []
    for j in range(K):
        allowed = [K]  # root is always a candidate ancestor
        for i in range(K):
            if i == j:
                continue
            if np.all(ccf[i] + tol >= ccf[j]):
                allowed.append(i)
        parents.append(allowed)
    return parents


def _is_tree(parent_of, K):
    """No cycles among the K clusters; root (index K) terminates every path."""
    for start in range(K):
        seen = set()
        node = start
        while node != K:
            if node in seen:
                return False
            seen.add(node)
            node = parent_of[node]
    return True


def _sum_condition(parent_of, ccf, tol):
    K, S = ccf.shape
    child_sum = np.zeros((K + 1, S))
    for j in range(K):
        child_sum[parent_of[j]] += ccf[j]
    root_ccf = np.vstack([ccf, np.ones((1, S))])
    return bool(np.all(child_sum <= root_ccf + tol))


def enumerate_clone_trees(ccf, tol=0.05, max_trees=100_000):
    """Return admissible trees as tuples parent_of[j] for j in 0..K-1."""
    K, _ = ccf.shape
    parents = candidate_parents(ccf, tol)
    out = []
    for assignment in product(*parents):
        if len(out) >= max_trees:
            break
        if not _is_tree(assignment, K):
            continue
        if not _sum_condition(assignment, ccf, tol):
            continue
        out.append(assignment)
    return out


if __name__ == "__main__":
    # Four clusters, two regions. Cluster 0 is truncal; 1 nests inside it;
    # 2 and 3 have CCFs close enough that their order is not determined.
    ccf = np.array([
        [1.00, 1.00],
        [0.60, 0.55],
        [0.30, 0.25],
        [0.25, 0.22],
    ])
    trees = enumerate_clone_trees(ccf)
    print(f"{len(trees)} admissible trees")
    for t in trees:
        print({j: ("root" if p == len(ccf) else p) for j, p in enumerate(t)})
```

The branching factor of the candidate-parent graph is what makes bulk reconstruction hard. With $K$ clusters the naive enumeration is $O((K+1)^K)$; practical implementations (CITUP, Hajirasouliha et al. 2014; PhyloWGS, Deshwar et al. 2015; Pairtree, Wintersinger et al., *Blood Cancer Discov.* 2022, PMC9780082) either formulate the search as an integer program over the ancestry matrix or sample it with MCMC over tree space. Pairtree makes the pairwise ancestry relation the inference target, computing a Pairs Tensor giving the posterior over the three mutually exclusive relations for each ordered pair of subclones under infinite sites (ancestor, descendant, branched) and using it to guide MCMC over trees, returning a posterior-weighted consensus graph. Across 576 simulations spanning 3 to 100 subclones and 1 to 100 samples it was the only method to return results for every dataset; CITUP failed on all datasets with ten or more subclones, PASTRI could not run above 15, LICHeE timed out on 92 percent of 100-subclone datasets, and PhyloWGS ran up to 30 subclones with generally higher VAF loss and relationship error. Accuracy was reported for as many as 30 subclones and degraded at 100, so the practical ceiling sits where multi-region studies currently are rather than comfortably above it. On 14 B-progenitor acute lymphoblastic leukaemia cancers with 13 to 90 samples each (median 42) and 5 to 26 subclones (median 8), Pairtree matched or improved on the expert-derived baseline tree for all 14.

CONIPHER (COrrecting Noise In PHylogenetic Evaluation and Reconstruction; *Nat. Protoc.* 2024, PMID 38017136), the framework used for the TRACERx421 analysis, sits one level earlier: it runs clustering and tree building jointly, correcting for copy-number alterations and for mutation-call errors that distort cancer cell fraction estimates, and then removes clusters that no admissible tree can place, on the grounds that such clusters are usually artefacts of mutation misassignment rather than real populations. Its three stages are clustering, tree reconstruction and removal of spurious clusters, with tree building following the pigeonhole principle and the crossing rule above.

### The clonal illusion

A mutation present in every cancer cell of the sequenced region but absent from the rest of the tumour is scored as clonal. TRACERx 421 (Frankell et al., *Nature* 2023) sequenced 1,644 regions from 421 NSCLC patients, roughly four regions per tumour, and states that subclonal mutations at CCF 1 in some regions would be "incorrectly classified as truncal without multiregion sequencing". The practical consequence is for therapy selection: a driver called clonal from one biopsy and targeted on that basis may be present in a minority of the tumour mass. The error is asymmetric and does not shrink with sequencing depth, only with spatial sampling.

## Single-cell reconstruction

Single-cell DNA sequencing removes the deconvolution problem and replaces it with a genotyping problem. Whole-genome amplification (MDA, MALBAC, PTA) produces three error classes that dominate inference:

- **Allelic dropout (ADO).** One allele fails to amplify, turning a heterozygous site into an apparent homozygote. Rates of 10 to 40 percent per site are typical for MDA; primary template-directed amplification reduces but does not remove it.
- **Amplification error.** A polymerase error in an early cycle is propagated to a large fraction of reads, producing a false variant at high apparent allele fraction that read-depth filters cannot remove.
- **Doublets.** Two cells in one well produce a genotype that is the union of two lineages and is not a leaf of any tree.

The likelihood-based methods differ in how they absorb these.

**SCITE** (Jahn et al. 2016, *Genome Biol.*) infers a *mutation* tree: a tree whose vertices are mutations, with cells attached to vertices. Given false-positive rate $\alpha$ and false-negative rate $\beta$, the likelihood of the observed binary matrix $D$ given tree $T$ and attachment $\sigma$ factorizes over cells and sites, and the attachment can be marginalized analytically, leaving MCMC over tree topologies only. The mutation-tree parameterization is efficient but assumes infinite sites and binary genotypes.

**SiFit** (Zafar et al. 2017, *Genome Biol.*) places cells at the leaves of a cell lineage tree and adds a finite-sites model with explicit mutation-loss and recurrence rates, inferring $\alpha$, $\beta$ and the loss rate jointly with the topology by a heuristic search.

**CellPhy** (Kozlov et al. 2022, *Genome Biol.*) abandons the binary matrix. It defines GT16, a GTR-style continuous-time Markov model over the 16 phased diploid genotypes, with two free error parameters, an allelic dropout rate $\delta$ and an amplification/sequencing error rate $\varepsilon$, allowing both to apply to the same genotype and at most one amplification error per genotype. Inference is maximum likelihood via Felsenstein pruning implemented inside RAxML-NG (Ch. 93), with a parsimony starting tree, SPR search, and standard or transfer bootstrap for branch support. Taking per-site genotype likelihoods as input rather than hard calls is what gives it its advantage at low coverage: at 5x the genotype-likelihood mode clearly outperformed infSCITE, SiFit, SCIPhI and ScisTree in the authors' simulations, while at 30x and 100x the methods converge. CellPhy ran one to two orders of magnitude faster than SiFit, SCIPhI and infSCITE, and it is the only one of that group to report branch support. Its stated limits: SNVs and copy number are not modelled jointly, sites are assumed independent, and doublets degrade accuracy for every method tested including CellPhy.

**SCARLET** (Satas et al. 2020, *Cell Syst.*) inverts the dependency. Rather than treating mutation loss as a nuisance parameter, it takes a copy-number tree as a scaffold and allows a mutation to be lost only on branches where the copy-number profile actually deletes the locus. This converts an unconstrained finite-sites model into one with a small, data-supported set of allowed loss events, which is the right trade when single-cell CNA calls are available from the same cells.

### Copy-number phylogenies

When the measured quantity is copy number rather than genotype, the tree metric changes. MEDICC2 (Kaufmann et al. 2022, *Genome Biol.*) defines the **minimum-event distance** (MED) between two allele-specific integer copy-number profiles as the minimum number of segmental gains and losses of arbitrary length, plus whole-genome doublings, needed to transform one into the other. The distance is computed with weighted finite-state transducers over the tropical semiring, is linear in the number of segments, and is *asymmetric*, because a segment at copy number zero cannot be gained back and is ignored by subsequent operations. Symmetric distances are obtained by minimizing over common ancestors, with lazy composition of the transducer along the shortest path giving roughly an order-of-magnitude speedup over full composition.

WGD is handled as a distinct transducer that doubles every non-zero segment across chromosome boundaries. A sample is called WGD-positive when inserting a WGD event lowers the MED to a diploid normal by at least one, with bootstrap resampling (100 replicates, WGD called if at least 5 percent of replicates contain one) used to raise sensitivity. On the 2,778 PCAWG tumours this recovered the reference WGD status for 96.0 percent of cases without bootstrapping and 98.8 percent with it. Where MEDICC2 fails is where its event alphabet is wrong: translocations and inversions are not represented, complex events such as breakage-fusion-bridge and chromothripsis are not modelled explicitly, and each whole-chromosome loss costs one event, so the MED overestimates the count when many chromosomes are lost together. Locally, WGD and segmental gain are indistinguishable until the whole profile is considered.

## Migration and seeding

A multi-region or primary/metastasis dataset carries an anatomical label on each sample. Projecting the clone tree onto those labels gives a **migration graph**: a directed multigraph whose vertices are anatomical sites and whose edges are inferred migrations. MACHINA (El-Kebir et al. 2018, *Nat. Genet.*, PMC6103651) formalizes the inference as a vertex-labelling problem.

Given a clone tree and a set of allowed patterns, the **Parsimonious Migration History** (PMH) problem asks for a labelling of each tree vertex by an anatomical site that minimizes, first, the **migration number** $\mu$, the count of tree edges whose endpoints carry different site labels, and then, as a secondary objective, the **comigration number** $\gamma$, the smallest number of migration *events* when simultaneous migrations between the same ordered pair of sites are counted once. The relation $m - 1 \le \gamma \le \mu$ holds for $m$ sites. Two extensions matter in practice. **PMH-TR** additionally refines polytomies, internal vertices with more than two children, since an unresolved polytomy can only inflate the apparent number of independent seeding events. **PMH-TI** infers the clone tree, the clone frequencies and the labelling jointly from mutation-frequency confidence intervals, which is the correct formulation when the tree itself is uncertain.

The labelling constrains which of four pattern classes the data support:

| Pattern | Migration graph | Interpretation |
| --- | --- | --- |
| mS | tree, no multi-edges | monoclonal single-source seeding: each site seeded once, from one site, by one clone |
| pS | tree, multi-edges allowed | polyclonal single-source seeding: several clones co-migrate along the same route |
| mM / pM | directed acyclic, some site with several sources | multi-source seeding: a site receives clones from several donors |
| pR | contains a directed cycle | reseeding: a migration returns to a site it originated from |

The classes are nested: any mS history is also pS, pM and pR, so a claim of reseeding is a claim that no simpler history fits. MACHINA's re-analyses show how often that claim fails. In the Gundem et al. lethal prostate cohort, polyclonal migration is supported, but for three of eight patients reported to show metastasis-to-metastasis spread (A10, A31, A32), MACHINA finds histories in which every metastasis is seeded in parallel from the primary. In the McPherson et al. ovarian data, patient 1's published pM labelling has $\gamma = 10$, while two labellings with the same $\mu = 13$ achieve $\gamma = 7$, both with the left ovary as primary and no metastasis-to-metastasis migration, and a single-source labelling exists at $\mu = 14$, $\gamma = 6$, so the data alone do not settle the history. The computational complexity of PMH, PMH-TR and PMH-TI is not known.

Two failure modes are structural rather than algorithmic. Unsampled sites: a clone that transited an unsampled lymph node appears as a direct primary-to-distant-site migration, and no parsimony criterion can detect the missing vertex. Parsimony itself: the number of migration events is not a quantity with a known prior, and when seeding is frequent, the parsimonious history is systematically wrong in the direction of too few events.

A labelling that minimizes $\mu$ for a fixed tree is a Sankoff small-parsimony problem on the site alphabet, solvable exactly in $O(nm^2)$ for $n$ vertices and $m$ sites; the hardness lies entirely in the secondary objective and in tree refinement.

```python
"""Minimum-migration vertex labelling of a clone tree over anatomical sites
(Sankoff small parsimony with unit migration cost), plus the induced migration
graph and its pattern class.
"""

import numpy as np


def min_migration_labelling(parent, leaf_site, n_sites, root=None,
                            root_site=None):
    """parent: dict child -> parent over vertex ids. leaf_site: dict leaf -> site
    index for observed vertices. root_site fixes the label of the MRCA, as
    MACHINA does by designating the primary. Returns (labels, migration_number).
    """
    children = {}
    for c, p in parent.items():
        children.setdefault(p, []).append(c)
    if root is None:
        root = next(v for v in children if v not in parent)

    order = []
    stack = [root]
    while stack:
        v = stack.pop()
        order.append(v)
        stack.extend(children.get(v, []))

    INF = float("inf")
    cost = {}
    for v in reversed(order):  # post-order
        c = np.zeros(n_sites)
        if v in leaf_site:
            c[:] = INF
            c[leaf_site[v]] = 0.0
        for u in children.get(v, []):
            # unit cost for a label change on edge v -> u
            c += np.minimum(cost[u], cost[u].min() + 1.0)
        cost[v] = c

    labels = {}
    for v in order:  # pre-order
        if v == root:
            labels[v] = (int(np.argmin(cost[v])) if root_site is None
                         else int(root_site))
        else:
            p = labels[parent[v]]
            keep = cost[v][p]
            best = cost[v].min() + 1.0
            labels[v] = p if keep <= best else int(np.argmin(cost[v]))

    mu = sum(1 for c, p in parent.items() if labels[c] != labels[p])
    return labels, mu


def migration_pattern(parent, labels):
    """Classify the induced migration multigraph: 'S' single-source,
    'M' multi-source acyclic, 'R' reseeding; prefixed 'm' or 'p'."""
    edges = [(labels[p], labels[c]) for c, p in parent.items()
             if labels[c] != labels[p]]
    if not edges:
        return "none"
    multi = len(edges) != len(set(edges))
    sources = {}
    for s, t in set(edges):
        sources.setdefault(t, set()).add(s)

    adj = {}
    for s, t in set(edges):
        adj.setdefault(s, set()).add(t)
    colour = {}

    def cyclic(v):
        colour[v] = 1
        for w in adj.get(v, ()):
            if colour.get(w, 0) == 1 or (colour.get(w, 0) == 0 and cyclic(w)):
                return True
        colour[v] = 2
        return False

    if any(colour.get(v, 0) == 0 and cyclic(v) for v in list(adj)):
        shape = "R"
    elif any(len(s) > 1 for s in sources.values()):
        shape = "M"
    else:
        shape = "S"
    return ("p" if multi else "m") + shape


if __name__ == "__main__":
    # Vertex 0 is the MRCA, fixed to the primary (site 0); leaves sit in the
    # primary and in two metastatic sites.
    parent = {1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 2}
    leaf_site = {3: 0, 4: 1, 5: 1, 6: 2}
    labels, mu = min_migration_labelling(parent, leaf_site, n_sites=3,
                                         root_site=0)
    print("labels:", labels, "migrations:", mu)
    print("pattern:", migration_pattern(parent, labels))
    # Unconstrained, parsimony prefers an MRCA already outside the primary:
    print("free root:", min_migration_labelling(parent, leaf_site, 3)[1],
          "migrations")
```

## Timing against whole-genome doubling

A somatic point mutation in a region that was later duplicated is carried on every descendant copy of the duplicated allele. A mutation acquired after the duplication sits on one copy only. The **mutation copy number** (multiplicity) $m$ therefore times the mutation relative to the gain, and the ratio of multiplicity-2 to multiplicity-1 mutations times the gain relative to the tumour's whole mutational history. This is the only clock in cancer genomics that needs no calibration to real time.

Multiplicity is read off the VAF. For purity $\rho$, total tumour copy number $C$, normal copy number $N$ (2 on autosomes), and a mutation present in a fraction $f$ of cancer cells at multiplicity $m$,

$$\mathbb{E}[\mathrm{VAF}] = \frac{m\,f\,\rho}{N(1-\rho) + C\rho},$$

as in Gerstung et al. (*Nature* 2020, PCAWG evolutionary history of 2,658 cancers). Inverting at $f = 1$ gives $\hat{m} = \mathrm{VAF}\,[N(1-\rho) + C\rho]/\rho$, and the integer multiplicity is assigned by comparing binomial likelihoods at each admissible $m \in \{1, \dots, C_{\mathrm{maj}}\}$ against a clonal-$m$ and a subclonal-$m{=}1$ hypothesis.

The molecular time of a gain follows from counting. Write $\mu$ for the per-copy mutation rate per unit of molecular time, $t$ for the time of the gain on a scale where the tumour's clonal history runs from 0 to 1, and $n_k$ for the number of clonal mutations observed at multiplicity $k$ in the segment. For a single gain to major/minor state 2+1, two copies accumulate mutations before the gain, of which only those on the copy that is duplicated reach multiplicity 2, and three copies accumulate after:

$$n_2 = \mu t, \qquad n_1 = \underbrace{\mu t}_{\text{non-duplicated copy}} + \underbrace{3\mu(1-t)}_{\text{post-gain}} = \mu(3 - 2t),$$

$$\boxed{\;t_{2+1} = \frac{3\,n_2}{n_1 + 2 n_2}\;}$$

which is Equation 1 of AmplificationTimeR (Hosseini et al. 2024, *Bioinformatics*, PMC11153944) and the same relation used by MutationTimeR, both tracing to Durinck et al. (2011). For 2+2, the state produced by WGD from a diploid region, both copies are duplicated so every pre-event mutation reaches multiplicity 2 ($n_2 = 2\mu t$) and four copies accumulate afterwards ($n_1 = 4\mu(1-t)$). For 2+0, copy-neutral LOH, one copy is duplicated and the other lost, so $n_2 = \mu t$ and $n_1 = 2\mu(1-t)$. Both give

$$t_{2+2} = t_{2+0} = \frac{2\,n_2}{n_1 + 2 n_2}.$$

The denominator $n_1 + 2n_2$ is, in each case, the total clonal mutation count scaled by the post-event copy number, which is why molecular time is a fraction of the clonal mutational history rather than of elapsed years.

```python
"""Mutation multiplicity assignment and molecular timing of copy-number gains.

JAX for the per-mutation multiplicity posterior; NumPy for the bootstrap.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.stats import binom


def expected_vaf(m, f, purity, total_cn, normal_cn=2):
    return m * f * purity / (normal_cn * (1.0 - purity) + total_cn * purity)


@partial(jax.jit, static_argnames=("max_m",))
def multiplicity_posterior(alt, depth, purity, total_cn, major_cn,
                           subclonal_prior=0.2, max_m=8):
    """Posterior over multiplicity 1..max_m (clonal, f=1) plus a subclonal
    state (m=1, f free, integrated on a grid). Returns (K, max_m+1) array where
    the last column is the subclonal state."""
    ms = jnp.arange(1, max_m + 1, dtype=jnp.float32)
    valid = ms <= major_cn[:, None]

    p_clonal = expected_vaf(ms[None, :], 1.0, purity,
                            total_cn[:, None])
    ll = binom.logpmf(alt[:, None], depth[:, None], jnp.clip(p_clonal, 1e-6, 1 - 1e-6))
    ll = jnp.where(valid, ll, -jnp.inf)

    fgrid = jnp.linspace(0.02, 0.98, 49)
    p_sub = expected_vaf(1.0, fgrid[None, :], purity, total_cn[:, None])
    ll_sub = binom.logpmf(alt[:, None], depth[:, None],
                          jnp.clip(p_sub, 1e-6, 1 - 1e-6))
    ll_sub = jax.scipy.special.logsumexp(ll_sub, axis=1) - jnp.log(fgrid.size)

    prior = jnp.concatenate([
        jnp.full(max_m, (1.0 - subclonal_prior) / max_m),
        jnp.array([subclonal_prior]),
    ])
    joint = jnp.concatenate([ll, ll_sub[:, None]], axis=1) + jnp.log(prior)
    return jnp.exp(joint - jax.scipy.special.logsumexp(joint, axis=1, keepdims=True))


def molecular_time(n1, n2, state):
    """state: '2+1', '2+2' or '2+0'. Returns time in [0, 1], NaN if uninformative."""
    denom = n1 + 2.0 * n2
    if denom <= 0:
        return float("nan")
    k = 3.0 if state == "2+1" else 2.0
    return float(np.clip(k * n2 / denom, 0.0, 1.0))


def timing_ci(post, state, subclonal_cut=0.9, n_boot=500, seed=0):
    """Bootstrap CI over mutations. post: (K, max_m+1) multiplicity posterior
    whose last column is the subclonal state. Mutations whose subclonal
    posterior exceeds subclonal_cut are dropped; the rest are assigned a
    multiplicity by renormalizing over the clonal states only."""
    rng = np.random.default_rng(seed)
    post = np.asarray(post)
    keep = post[:, -1] <= subclonal_cut
    clonal = post[keep, :-1]
    if clonal.shape[0] == 0:
        return float("nan"), (float("nan"), float("nan")), 0
    mult = (clonal / clonal.sum(axis=1, keepdims=True)).argmax(axis=1)
    ts = np.empty(n_boot)
    for b in range(n_boot):
        s = rng.choice(mult, size=mult.size, replace=True)
        ts[b] = molecular_time((s == 0).sum(), (s == 1).sum(), state)
    point = molecular_time((mult == 0).sum(), (mult == 1).sum(), state)
    return point, (float(np.nanpercentile(ts, 2.5)),
                   float(np.nanpercentile(ts, 97.5))), int((~keep).sum())


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    purity, total_cn, major_cn = 0.7, 3, 2
    n_early, n_late, depth = 60, 140, 80
    p_hi = expected_vaf(2, 1.0, purity, total_cn)
    p_lo = expected_vaf(1, 1.0, purity, total_cn)
    alt = np.concatenate([rng.binomial(depth, p_hi, n_early),
                          rng.binomial(depth, p_lo, n_late)]).astype(np.float32)
    dep = np.full(alt.size, depth, dtype=np.float32)
    post = multiplicity_posterior(
        jnp.asarray(alt), jnp.asarray(dep), 0.7,
        jnp.full(alt.size, total_cn, dtype=jnp.float32),
        jnp.full(alt.size, major_cn, dtype=jnp.float32))
    t, ci, dropped = timing_ci(post, "2+1")
    print(f"molecular time {t:.3f}  95% CI [{ci[0]:.3f}, {ci[1]:.3f}]  "
          f"({dropped} mutations dropped as subclonal)")
    # Generative truth: t = 3*60/(140 + 2*60) = 0.692
```

### What the PCAWG timing analysis established

Of 47 million point mutations in 2,583 samples, 22 percent were classed early clonal (clonal, multiplicity above 1, therefore pre-dating a gain), 7 percent late clonal (clonal, multiplicity 1 in a region with total copy number above 2 and minor copy number 0, therefore post-dating the gain), 53 percent clonal but untimeable, and 17 percent subclonal (Gerstung et al. 2020). Among mutations in 453 driver genes the distribution shifts earlier: 29 percent early clonal, 5 percent late clonal, 56 percent clonal untimeable, 8 percent subclonal. Copy-number gains have a median molecular time of 0.60 (IQR 0.10 to 0.87), and the synchrony of timing across many gains in one sample is itself the evidence that they arose in a single event: 542 samples had synchronous WGD-associated gains, 149 asynchronous, 129 uninformative. WGD frequency is strongly lineage-dependent, around 38 percent in colorectal adenocarcinoma, 40 percent in pancreatic adenocarcinoma, 60 percent in ovarian adenocarcinoma and 69 percent in squamous lung cancer.

Converting molecular time to years requires an assumed mutation rate and is the weakest link. The PCAWG estimates place WGD several years, and in some lineages a decade or more, before diagnosis, with median WGD-to-diagnosis latency above 10 years in ovarian adenocarcinoma, while the interval from the most recent common ancestor to the last detectable subclone is typically months to a few years. These rest on a constant-rate assumption that the signature analysis in the same paper contradicts: 1,069 of 2,688 samples (40 percent) showed a change in mutational spectrum between early and late clonal or between clonal and subclonal windows, which means the clock itself changes rate and composition over the history being timed.

Three further assumptions are load-bearing and each fails somewhere. Every site mutates once, so hypermutated and APOBEC-dominated tumours, where the same TpC context recurs, bias $n_2$ upward. Each chromosome copy is equally likely to mutate, which replication-timing-dependent and strand-asymmetric processes violate. Losses of the major allele are not modelled, so a gain followed by a partial loss is mis-timed. MutationTimeR times only the first two gains; AmplificationTimeR extends to as many as nine sequential time points with state-specific rather than generalized equations, and reports that first-gain estimates agree closely between the two while second-gain estimates diverge, particularly in breast cancer.

## Parallel evolution within one tumour

Parallel (convergent) evolution is the independent acquisition of alterations in the same gene or pathway on separate branches of one tumour's tree. It is the strongest available evidence of selection acting inside a single patient, because the alternative explanation, chance, is quantifiable from the gene's length and the local mutation rate, and because no shared ancestry can account for the pattern.

Detection requires three things that single-sample data cannot supply: distinct variants (or distinct breakpoints, for copy-number events) in the same gene; assignment of each to a different clone; and a tree in which those clones are on non-nested branches. Multi-region data supply all three. TRACERx 421 reports parallel driver mutations in *B2M* (2 tumours), *SMARCA4* (2), *BAP1* (1) and *KMT2D* (1); parallel copy-number losses in *PTEN* (10), *B2M* (9) and *SMAD2* (6); parallel gains in *MYC* (14), *PIK3CA* (12) and *EGFR* (7); and parallel subclonal whole-genome doubling in 39 of 401 tumours (10 percent). Per tumour there were on average 4.2 truncal and 2.8 subclonal driver mutations, with selection signals stronger on truncal than subclonal mutations in most genes (68 percent of frequently mutated genes in lung adenocarcinoma, 84 percent in squamous carcinoma showed the truncal excess), although 22 of 40 frequently mutated genes in adenocarcinoma did show significant subclonal selection.

The recurring appearance of *B2M* and *PTEN* in parallel-loss lists is informative about mechanism: *B2M* is an immune-escape gene (Ch. 56), and convergence on genes of that kind implies immune selection acting on several subclones at once.

Two sources of false positives dominate. First, a single mutational event miscalled as two: a complex indel, an MNV split into adjacent SNVs, or a mapping artefact in a paralogous region produces two variants from one event, which then appear on two branches after clustering noise separates them. Second, the clustering itself: a truncal mutation whose CCF is underestimated in one region (low purity, subclonal copy-number state) falls into a region-private cluster, and the same mutation in another region falls into another, producing an apparent parallel event from one real one. Requiring the two variants to be at different genomic positions, verifying both in the raw alignments, and checking that the two clones are genuinely non-nested under every admissible tree removes most of these. Copy-number parallelism is harder: two subclones losing overlapping intervals of the same gene by distinct breakpoints is parallel evolution, while two subclones inheriting one truncal loss and extending it differently is not, and distinguishing them needs breakpoint-level, not segment-level, comparison.
