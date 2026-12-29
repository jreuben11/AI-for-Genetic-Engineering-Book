# Chapter 569 - Fate Mapping and Trajectory Inference in Practice

- [Three things called fate](#three-things-called-fate)
- [Why snapshots underdetermine dynamics](#why-snapshots-underdetermine-dynamics)
  - [The identifiability problem](#the-identifiability-problem)
  - [What a transport cost assumes](#what-a-transport-cost-assumes)
  - [Where the assumption fails](#where-the-assumption-fails)
- [Clone-resolved fate bias](#clone-resolved-fate-bias)
  - [The split-clone design](#the-split-clone-design)
  - [Estimating bias](#estimating-bias)
  - [What a bias estimate is confounded by](#what-a-bias-estimate-is-confounded-by)
- [Using the tree as context](#using-the-tree-as-context)
  - [Coupling refinement](#coupling-refinement)
  - [Generative models over trees](#generative-models-over-trees)
  - [When lineage context pays](#when-lineage-context-pays)
- [Transcriptional convergence](#transcriptional-convergence)
- [Evaluating a trajectory claim](#evaluating-a-trajectory-claim)
  - [Metrics that need no labels](#metrics-that-need-no-labels)
  - [Metrics that use annotation](#metrics-that-use-annotation)
  - [Prospective validation](#prospective-validation)
- [A standard of evidence](#a-standard-of-evidence)

Pseudotime, RNA velocity, metabolic labelling and heritable barcodes are the four strategies for recovering dynamics from single-cell data, and Ch. 65 establishes what each measures. This chapter concerns the inferential question that follows: what licenses the statement that cell state A becomes cell state B, and under what conditions is that statement about fate rather than about geometry.

The commonest error in developmental single-cell analysis is treating a path through an expression manifold as a lineage relationship. It is not one, and the gap between them is where lineage measurement (Ch. 566) and live imaging (Ch. 565) earn their cost.

## Three things called fate

A *trajectory* is an ordered set of states in an expression representation. It is a property of the data and the embedding, and it exists whether or not any cell traverses it.

A *lineage relationship* is an ancestor–descendant fact. It is a property of the biology, observed by imaging or recorded in the genome, and it holds regardless of how similar the ancestor and descendant look.

A *fate* is the distribution over outcomes for a cell in a given state under given conditions. It is a counterfactual as much as an observation: it describes what a cell would become, which is why fate claims are the hardest of the three to support and the easiest to assert.

A trajectory is evidence about fate only under an assumption linking expression similarity to ancestry. Stating that assumption is the discipline this chapter asks for.

## Why snapshots underdetermine dynamics

### The identifiability problem

Transcriptomic measurement destroys the cell, so a cell is observed once. An experiment therefore yields a sequence of marginal distributions over state, and the object of interest — the coupling between consecutive marginals, saying which earlier cells gave rise to which later ones — is not determined by them. Many distinct dynamics produce the same sequence of snapshots (Gowri et al., arXiv:2610.40447).

This is not a limitation of current methods. It is a property of the data, and no method operating on snapshots alone resolves it without an added assumption.

### What a transport cost assumes

Optimal transport methods resolve the ambiguity by selecting the coupling that minimizes a transport cost, typically squared distance in a latent expression space, with entropic regularization. The assumption this encodes is a least-action principle: cells move as little as possible in expression space between observations, so an earlier cell is paired with the later cell it most resembles.

The assumption is often reasonable and always load-bearing. Where it holds, transport methods recover dynamics well; the question is how to tell whether it holds.

### Where the assumption fails

It fails wherever molecular similarity is an unreliable proxy for shared ancestry or for fate (Gowri et al., arXiv:2610.40447). Three cases recur.

Crossing trajectories, where two populations exchange relative position in expression space, violate the minimal-displacement principle directly: the cheapest coupling is the wrong one.

Convergence, where distinct progenitor populations reach a common state, is invisible to a cost over present states, because the converged cells look alike by construction and a transport solution will assign them a common origin.

Heritable bias not expressed in state, where a cell's history constrains its outcome without a corresponding transcriptional difference, breaks the link between state and fate at its root.

The diagnostic is constructive: where methods that use ancestry and methods that use only expression disagree, the assumption is doing work, and the disagreement localizes where.

## Clone-resolved fate bias

### The split-clone design

The design that measures fate rather than inferring it labels progenitors with heritable barcodes (Ch. 566), splits the labelled population, profiles one part immediately and allows the other to differentiate before profiling. Barcodes shared between the two halves link an observed early state to the observed outcomes of its clonal relatives.

This is the only design in common use in which an early state and a later fate are both measured in related cells, which is why it is the reference point for evaluating everything else. Its cost is that the early and late cells are not the same cells, so what is measured is the fate of a clone, not of an individual.

### Estimating bias

For each early cell, the quantity of interest is a distribution over outcomes. Observed clone sizes are small, so the raw empirical distribution per clone is noisy, and the standard remedy is to smooth over the expression neighbourhood of the early cells: fate bias is assumed to vary coherently across nearby states, which pools information without pooling across unrelated states.

```python
import numpy as np

def smooth_fate_bias(early_knn, clone_outcomes, n_iter=5, alpha=0.5, prior=0.5):
    """Smooth per-cell fate probabilities over an expression kNN graph.

    early_knn:      (n_early, k) neighbour indices among early cells.
    clone_outcomes: (n_early, n_fates) counts of late clonal relatives per fate;
                    rows may be all zero where a clone has no late members.
    Returns (n_early, n_fates) smoothed fate probabilities.
    """
    counts = np.asarray(clone_outcomes, dtype=float)
    observed = counts.sum(axis=1) > 0
    P = (counts + prior) / (counts.sum(axis=1, keepdims=True) + prior * counts.shape[1])
    P0 = P.copy()
    for _ in range(n_iter):
        neighbour_mean = P[early_knn].mean(axis=1)
        P = alpha * neighbour_mean + (1.0 - alpha) * P0
        # cells with no observed outcome carry only propagated information
        P[~observed] = neighbour_mean[~observed]
        P /= P.sum(axis=1, keepdims=True)
    return P

def fate_entropy(P):
    """Per-cell entropy of the fate distribution; low entropy is strong bias."""
    Q = np.clip(P, 1e-12, 1.0)
    return -(Q * np.log(Q)).sum(axis=1)
```

Two properties of this estimator should be stated whenever it is used. The smoothing parameter controls how much of a cell's reported bias comes from its own clone and how much from its neighbours, so a strong smoothing produces spatial coherence in fate bias as an artefact. And cells with no late clonal relatives receive a value entirely by propagation, which is a prediction, not a measurement, and should be reported as such.

### What a bias estimate is confounded by

Barcode collisions merge clones (Ch. 566), which mixes outcomes and biases every estimate towards the population mean. Differential proliferation changes the probability a clone is sampled at all, so fates associated with fast-dividing outcomes are over-represented. Differential recovery does the same through dissociation (Ch. 567). And the labelling itself fixes the time at which ancestry is defined, so "fate bias" always means bias relative to that moment.

## Using the tree as context

### Coupling refinement

Where a lineage tree is available, it can be used to refine the coupling between snapshots: methods of this class add a tree-distance term to the transport cost, so that candidate pairings consistent with recorded ancestry are preferred. Fused Gromov–Wasserstein formulations do this by combining a state-space cost with a structural cost over intra-domain tree distances.

The limitation is in what is returned. These methods yield a coupling over observed cells, not a generative model, so they cannot be used to sample trajectories, forecast states, or predict a perturbation response (Gowri et al., arXiv:2610.40447).

### Generative models over trees

The alternative is to model the distribution of states on a tree directly. One such formulation imputes the unobserved internal-node states of a reconstructed lineage tree and fits a generative model over whole trees, using tree-structured attention and stochastic interpolants, trained by a consistency objective requiring that generated states match observations from other trees at corresponding developmental times (Gowri et al., arXiv:2610.40447). The objective is what removes the need for exact cell-to-cell correspondence between specimens — necessary in mammals, where development is non-deterministic and lineage relationships do not fix a correspondence between cells in different embryos.

The approach also makes explicit a structural fact worth stating independently: internal node states are never observed, whether the tree came from imaging or from a recorder, so ancestral state reconstruction is an imputation problem with no ground truth to regress against (Gowri et al., arXiv:2610.40447).

### When lineage context pays

The benefit of lineage context is conditional and has been characterized. On synthetic dynamics where a progenitor commits stochastically and the commitment biases descendants only weakly against noise of scale $\sigma$, all methods do well at low noise ($\sigma = 0.2$), where the bias is evident in a single cell; as noise rises, performance improves with the number of clonal relatives attended over, because the model can average evidence across a clone that no single cell carries (Gowri et al., arXiv:2610.40447).

On semi-synthetic benchmarks assembled from real cells wired by known rules, transport-based generative models performed well where the imposed dynamics were transport-like and failed otherwise, while the tree-based model recovered a broader class — specifically, essentially every motif in which assigning sibling-group means to their imposed progenitors is cheaper than swapping them, and failing outside that set (Gowri et al., arXiv:2610.40447). Both methods therefore have a characterizable domain of validity, which is more useful than a single accuracy figure.

At the smallest context sizes the tree-based model was comparable to or worse than the transport baselines, improving beyond them only as context grew (Gowri et al., arXiv:2610.40447). Lineage context is not free information; it is information that requires enough relatives to aggregate.

## Transcriptional convergence

Convergence — distinct origins reaching a common state — is the case that separates the approaches most sharply, and it can be scored. For each cell, take its nearest neighbours in the latent space and measure the transcriptional variance among their *inferred progenitors*, relative to local cell spacing. Because the neighbours are similar in present state by construction, residual variance among ancestors reflects divergence in origin (Gowri et al., arXiv:2610.40447).

Applied across a mouse embryogenesis atlas, this convergence score aligned with the disagreement between transport-based and lineage-based ancestor predictions (Spearman $\rho = 0.78$), with the same cell types high on both (Gowri et al., arXiv:2610.40447). Endothelium was the clearest case: inferred progenitors fell largely into somatic mesoderm, dermomyotome, splanchnic mesoderm, head paraxial mesoderm and allantois, consistent with prior literature establishing multiple mesodermal origins of endothelium (Gowri et al., arXiv:2610.40447).

The mechanism of the disagreement is instructive. At E9.5 the endothelial cells sit in clades composed predominantly of leaves of a single other type, with different endothelial cells embedded among different types, so the ancestry is legible in the clonal structure and invisible in the expression state. A model with no access to clonal information at test time cannot recover it in principle.

## Evaluating a trajectory claim

A trajectory method's output is a hypothesis, and the evaluation problem is that the quantity being predicted — the ancestor's state — is unobservable. Several usable substitutes exist.

### Metrics that need no labels

Cycle consistency asks whether pushing a population to another time and back recovers the starting distribution. Two variants are useful: clonal distortion, which pushes a clone back to an ancestral state and forward again and compares the result to the clone's original distribution of states, and marginal distortion, which compares imputed distributions to the empirical cell-state distribution at each observed time (Gowri et al., arXiv:2610.40447).

These are the honest metrics, because they rest on no annotation and no prior biology.

### Metrics that use annotation

Annotation-dependent checks test whether inferred transitions are biologically admissible: how often they cross germ layers, how often they oscillate between cell-type labels, and whether genes known to be stable within a lineage — Hox genes within neural ectoderm and neural crest, for instance — remain correlated between ancestor and descendant (Gowri et al., arXiv:2610.40447). Linkage distortion compares a summary of how recently pairs of cell types shared a progenitor between real and imputed trees, testing tree structure rather than individual trajectories.

Agreement with a curated transition map is the weakest such check, since curation is itself inference; reported as a figure it is still informative — 93% of inferred single-cell transitions were consistent with a published curated list, with the remainder enumerated (Gowri et al., arXiv:2610.40447) — but a method that agreed with curation completely would be measuring curation.

### Prospective validation

The strongest available test is to predict a perturbation response and measure it. A model fitted only to unperturbed development can be used to simulate counterfactual knockouts, and the predictions can be compared against measured mutants. For *Tbx5*, predicted and measured nearest-neighbour distortion over the E9.5 heart tube correlated at $r = 0.57$ at single-cell resolution, against roughly $9 \times 10^4$ cells from eight crispant embryos including 1,691 heart-tube cells (Gowri et al., arXiv:2610.40447).

The disagreements are as informative as the correlation and were reported: the atrioventricular canal was predicted to shift and did not, and the crispant embryos showed a delay in neuronal development the model did not predict (Gowri et al., arXiv:2610.40447). An observational model recovering many known perturbation responses is a substantive result; recovering all of them would indicate a leak.

## A standard of evidence

A claim that state A transitions to state B should be accompanied by the following, and the list is short enough to apply.

What was measured: expression at one time, expression at several times, clonal relationship, recorded ancestry, or direct observation. Which assumption converts the measurement into the claim — a transport cost, a continuity assumption on the manifold, a tree. What would distinguish the claim from the alternatives: convergence from a shared origin, a crossing from a non-crossing, an unexpressed heritable bias from none. Which evaluation was run, with the unlabelled metrics reported alongside the annotation-dependent ones. And whether anything prospective was tested.

Claims that survive this are usually narrower than the ones first written down, and the narrowing is the result.
