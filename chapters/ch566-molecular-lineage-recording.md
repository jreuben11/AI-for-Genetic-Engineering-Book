# Chapter 566 - Molecular Lineage Recording

- [What a recorder is](#what-a-recorder-is)
- [Static clonal barcodes](#static-clonal-barcodes)
- [Cas9 target-array recorders](#cas9-target-array-recorders)
- [Sequential writers](#sequential-writers)
- [Base and prime editing recorders](#base-and-prime-editing-recorders)
- [Information capacity](#information-capacity)
  - [A counting argument](#a-counting-argument)
  - [Editing rate and saturation](#editing-rate-and-saturation)
  - [The editing window](#the-editing-window)
- [Reconstructing the tree](#reconstructing-the-tree)
  - [Distance and parsimony methods](#distance-and-parsimony-methods)
  - [Likelihood and Bayesian methods](#likelihood-and-bayesian-methods)
  - [Joint inference with expression](#joint-inference-with-expression)
- [Dropout, silencing, and filtering](#dropout-silencing-and-filtering)
- [What the tree supports](#what-the-tree-supports)
- [Designing a recording experiment](#designing-a-recording-experiment)

Imaging-based lineage reconstruction (Ch. 565) requires an optically accessible specimen followed continuously. A mouse embryo past implantation is neither, for most of development. Molecular recording solves the access problem by writing ancestry into the genome: cells accumulate heritable, irreversible marks, descendants inherit them, and the tree is reconstructed afterwards from marks read out by single-cell sequencing.

The trade is complete. Imaging observes divisions directly and loses the molecular state; recording measures the molecular state and infers the divisions. What an inferred tree can support is therefore the central question of this chapter, and it is answerable quantitatively.

## What a recorder is

A recorder has four parts: a target substrate written into the genome, an editing enzyme, a signal that controls when editing happens, and a readout. The design constraints are that edits must be heritable, irreversible, and legible in a single-cell assay — usually by capturing the barcode in the same droplet as the transcriptome, so that each cell carries both its ancestry marks and its expression profile.

Irreversibility is what makes the marks phylogenetically informative: a shared edit implies shared ancestry only if the edit could not have arisen twice and could not have been undone. Both assumptions fail in practice, and the failure modes are the subject of most of the inference machinery below.

## Static clonal barcodes

The simplest design labels cells once, with a random barcode from a large library, and does not edit again. All descendants of a labelled cell share one barcode, so the readout partitions cells into clones.

This yields a partition, not a tree. It answers "did these two cells share an ancestor at labelling time" and nothing about relationships within a clone. For many questions the partition is sufficient and far more robust than a tree, which is why static barcoding remains the method of choice where the question is clonal fate bias rather than genealogy (Ch. 569).

The design parameter is library complexity against the number of labelled founders. With $B$ equally likely barcodes and $k$ founders, the probability that every founder is uniquely labelled falls as a birthday problem, so collisions must be either made negligible by excess library size or modelled.

```python
import numpy as np

def collision_free_probability(n_founders, library_size):
    """Probability all founders receive distinct barcodes, computed in log space."""
    k, B = n_founders, library_size
    if k > B:
        return 0.0
    return float(np.exp(np.sum(np.log1p(-np.arange(k) / B))))

def expected_distinct_clones(n_founders, library_size):
    """Expected number of distinct barcodes observed among n_founders draws."""
    k, B = n_founders, library_size
    return B * (1.0 - (1.0 - 1.0 / B) ** k)
```

## Cas9 target-array recorders

Dynamic recorders install an array of Cas9 target sites and express Cas9 with guides against them. Each site is cut independently and repaired by non-homologous end joining, leaving an indel "scar". Sites accumulate scars over time, and because the scar at a given site is inherited, cells sharing a scar share an ancestor after that site was cut.

The family includes GESTALT and its single-cell extension scGESTALT, ScarTrace, LINNAEUS and CARLIN. They differ in array design, delivery, and how the barcode is captured alongside the transcriptome, but share the architecture: multiple independently editable targets, random editing outcomes, no ordering between sites.

Three properties of the chemistry govern the inference. Scar outcomes are diverse but highly non-uniform, with a few repair products far more common than the rest, so identical scars arise independently at appreciable rates — homoplasy, in phylogenetic terms. Cutting at two nearby sites in one cell can excise the intervening sequence, deleting marks that were already written. And once a site is scarred, it is no longer a substrate, so the recorder's effective writing rate declines over the experiment.

## Sequential writers

Sequential recorders impose an order. Targets are arranged in tandem arrays ("tapes") in which only the first unedited position is active; an editing event writes an insertion and shifts the active position one place along the array. DNA Typewriter is the canonical implementation, and it has been applied to record mouse lineage from zygote to late organogenesis (bioRxiv 10.64898/2026.07.29.741625).

Ordering adds information beyond the set of edits, because the position of an edit within a tape carries a relative timestamp. It also changes the saturation dynamics decisively: in a non-sequential recorder all sites are active from the start, so editing activity across the whole barcode is highest at the beginning and the recorder saturates early; in a sequential recorder sites activate gradually, so the recorder accumulates information for longer (Pilarski, Stadler & Seidel, 2025, bioRxiv 10.1101/2025.01.08.631854).

## Base and prime editing recorders

Base editors install single-nucleotide changes without a double-strand break, which removes the excision failure mode of Cas9 arrays and the toxicity of repeated cutting. The edits are small and the per-site alphabet is narrow, so capacity must come from site count rather than from outcome diversity. Platforms of this class have been built for mammalian-scale tracing (BASELINE, bioRxiv 10.1101/2025.03.19.644238), and designs that regenerate an editable substrate aim at deeper recording than a fixed array supports (bioRxiv 10.64898/2026.02.06.703857).

Prime editors write short templated insertions, which gives defined rather than random outcomes. The consequence for inference is subtle and favourable: a defined insertion set is smaller than the Cas9 scar repertoire, so per-edit information is lower, but the outcome distribution is known rather than estimated, and ordering within a tape supplies what the alphabet does not.

## Information capacity

### A counting argument

A recorder with $m$ independent sites, each of which ends in one of $s$ states including unedited, has at most $s^m$ distinguishable barcodes. This is an upper bound and a loose one, because outcome probabilities are far from uniform. The quantity that actually predicts reconstruction accuracy is the realized diversity: the fraction of sampled cells carrying a barcode no other cell carries.

That relationship is measurable. Across a wide range of simulated designs, barcode diversity and tree accuracy are strongly associated — Kendall's $\tau = -0.68$ between the proportion of unique barcodes per recording and the weighted Robinson–Foulds distance from inferred to true tree — and once nearly all cells carry unique barcodes, lineage relationships resolve almost perfectly, with further edits adding little (Pilarski, Stadler & Seidel, 2025, bioRxiv 10.1101/2025.01.08.631854).

Capacity scales with site count as statistical theory predicts. The mean distance between inferred and true trees halved going from 5 to 20 targets or tapes, and improved further at 40 (Pilarski, Stadler & Seidel, 2025, bioRxiv 10.1101/2025.01.08.631854).

```python
import numpy as np

def simulate_barcodes(tree_parent, n_targets, edit_rate, outcome_probs, branch_len, rng):
    """Simulate non-sequential recording down a tree.

    tree_parent: array where tree_parent[i] is the parent index of node i, -1 for root.
    branch_len:  array of branch lengths, same indexing.
    outcome_probs: (s-1,) probabilities of each non-null editing outcome.
    Returns an (n_nodes, n_targets) int array; 0 is unedited.
    """
    n = len(tree_parent)
    bc = np.zeros((n, n_targets), dtype=np.int16)
    order = np.argsort(np.where(tree_parent < 0, -1, tree_parent))
    probs = np.asarray(outcome_probs) / np.sum(outcome_probs)
    for i in order:
        p = tree_parent[i]
        if p >= 0:
            bc[i] = bc[p]
        open_sites = np.flatnonzero(bc[i] == 0)
        if open_sites.size == 0:
            continue
        p_edit = 1.0 - np.exp(-edit_rate * branch_len[i])
        hit = open_sites[rng.random(open_sites.size) < p_edit]
        if hit.size:
            bc[i, hit] = 1 + rng.choice(len(probs), size=hit.size, p=probs)
    return bc

def unique_fraction(barcodes):
    """Proportion of rows that are distinct from every other row."""
    _, inv, counts = np.unique(barcodes, axis=0, return_inverse=True, return_counts=True)
    return float(np.mean(counts[inv] == 1))
```

Forward simulation of this kind, run before the experiment, is the recommended way to choose site count and editing rate: it is cheap, and barcode diversity is a usable proxy for how well inference will work (Pilarski, Stadler & Seidel, 2025, bioRxiv 10.1101/2025.01.08.631854).

### Editing rate and saturation

The editing rate must be matched to capacity and duration. Too low, and few sites are written, so most cell divisions leave no trace. Too high, and the recorder saturates before the experiment ends: groups of cells acquire identical fully-edited barcodes, and all development after saturation is unrecorded.

The asymmetry between recorder types shows here clearly. For a non-sequential recorder with 20 targets, reconstruction was worse at both an editing rate of 0.01 and of 0.15 than at a baseline of 0.05, and at the highest rate the distance from inferred to true tree nearly doubled through saturation; for a sequential recorder with 20 tapes of length 5, reconstruction was *best* at the highest rate, because ordered activation prevented early saturation (Pilarski, Stadler & Seidel, 2025, bioRxiv 10.1101/2025.01.08.631854).

### The editing window

Where editing cannot be sustained across a long developmental period, its placement is a design variable. Editing only early identifies clones well but resolves relationships within them poorly, a point long observed experimentally and reproduced in simulation. Restricting editing to an interval around the middle of the experiment gave topology reconstruction nearly as accurate as editing throughout, while restricting it to the first or second half alone was worse — though that result depends on when divisions occur in the simulated process, which the authors state explicitly (Pilarski, Stadler & Seidel, 2025, bioRxiv 10.1101/2025.01.08.631854).

## Reconstructing the tree

### Distance and parsimony methods

The workhorse methods treat barcodes as characters and apply phylogenetic reconstruction. Neighbour-joining on a barcode distance is fast and has reconstruction guarantees under stated models for Cas9 data (bioRxiv 10.1101/2024.08.27.610007). Camin–Sokal parsimony is the natural criterion for irreversible characters, and heuristic greedy-plus-parsimony solvers are what made whole-organism reconstruction tractable in practice.

The modelling subtlety is that mutation here is not the standard substitution process. Characters are irreversible, states are not exchangeable, outcome probabilities are sharply non-uniform, and the "missing" state carries information because silencing is itself heritable. Methods that ignore these behave worse than their guarantees suggest.

### Likelihood and Bayesian methods

Maximum-likelihood estimation over an explicit model of the editing process came early to this problem (arXiv:1904.00117) and Bayesian formulations now jointly infer the time-scaled tree and the parameters of the cell population that generated it. Scaling is the open constraint: likelihood-based reconstruction at the scale modern recorders reach — hundreds of thousands of cells — is a current engineering target (bioRxiv 10.64898/2026.11.06.764882), and in the evaluation study above each MCMC chain required hours, with the multi-type model running up to three weeks (Pilarski, Stadler & Seidel, 2025, bioRxiv 10.1101/2025.01.08.631854).

### Joint inference with expression

Because the readout pairs barcode with transcriptome, the expression state is available as additional evidence about relatedness, and methods that use both resolve trees better than either alone (bioRxiv 10.1101/2025.09.21.677669). The inferential hazard is circularity: if expression similarity informs the tree and the tree is then used to argue that expression similarity reflects shared ancestry, the argument is empty. Any claim of that form requires that the lineage evidence be separable from the expression evidence in the reported analysis.

Tooling has followed the data: lineage structures are now handled as first-class objects alongside the expression matrix in standard single-cell frameworks (bioRxiv 10.64898/2026.10.30.763227).

## Dropout, silencing, and filtering

Two distinct mechanisms produce missing barcodes. Target silencing is heritable loss of the recording substrate — the site becomes unreadable and that loss is passed to descendants, so entire clades go dark together. Sequencing dropout is technical and approximately independent across cells.

The distinction matters because the two have different consequences for inference. Dropout thins the data; silencing removes clades, so filtering on completeness is not random sampling.

In simulation with a silencing rate of 0.01 and a dropout probability of 0.2, 40–60% of barcodes per recording were missing. Filtering as practitioners do — retaining the largest subset of targets for which at least 10% of cells have complete barcodes — left on average 5 of 20 targets and subsets of 35 to 250 cells, roughly 2.5% of the data. Even so, cell division and death rates, editing rate and tree height were recovered in at least 90% of simulations; topologies, however, were measurably worse than from a clean 5-target recorder (median shared phylogenetic information 0.53 against 0.59 for non-sequential, 0.67 against 0.74 for sequential) (Pilarski, Stadler & Seidel, 2025, bioRxiv 10.1101/2025.01.08.631854).

The implication is that filtering buys parameter estimates at the cost of the tree, and that modelling the error processes explicitly — rather than filtering them away — preserves both the data and the phylogenetic signal that heritable silencing itself carries. Bayesian treatments of incomplete tracing data are aimed precisely at this (bioRxiv 10.64898/2026.10.07.757283).

## What the tree supports

A reconstructed lineage is used for three kinds of claim, and the evidence for them is not equally strong.

Topology — who is more closely related to whom — is what the data most directly constrain, and is where sequential recording helps most: ordered edits improved topology reconstruction significantly (one-sided paired Wilcoxon signed-rank test, *V* = 4754, *P* < 0.001), an improvement of roughly twofold in weighted Robinson–Foulds distance (Pilarski, Stadler & Seidel, 2025, bioRxiv 10.1101/2025.01.08.631854).

Rates — division, death, differentiation — are inferred by fitting a population-dynamic model to the time-scaled tree. The signal on division rate is strong and survives considerable model misspecification; the signal on death rate is weak, and estimates were biased in every class of synchronous tree tested, because the inference model assumed exponential waiting times while early development divides synchronously. Notably, sequential recording did *not* substantially improve these estimates: it sharpened topology, not temporal resolution (Pilarski, Stadler & Seidel, 2025, bioRxiv 10.1101/2025.01.08.631854).

Differentiation structure is inferred when cell types are observed at the leaves and transitions are modelled on the tree. This worked better than might be expected — ancestral cell types were correctly inferred for more than 80% of ancestral cells across settings, with a median of 97.8% where transitions were terminal and 87.4% where they were chain-like — but transition rates were inflated with very wide credible intervals (Pilarski, Stadler & Seidel, 2025, bioRxiv 10.1101/2025.01.08.631854).

The honest summary is that recorders support topology claims well, division-rate claims well, death- and transition-rate claims poorly, and that the limiting factor for the latter is the phylodynamic model rather than the recorder. Fixing the recorder does not fix it: biases from model misspecification persisted even as information content increased, and grew more evident at larger sample size.

## Designing a recording experiment

The design sequence that follows from the above is short. Decide the depth required, which fixes the number of divisions to resolve. Simulate forward under the intended growth dynamics, editing chemistry, sampling and filtering, and read off expected barcode diversity. Choose site count and editing rate so that diversity approaches saturation of unique barcodes at the end of the experiment, not before. Where recording cannot span the whole period, place the editing window over the divisions of interest rather than at the start. Choose a sequential writer where topology is the claim and the period is long; a non-sequential array is adequate, cheaper and better characterized where the question is clonal.

Then state what the tree is being asked to support, and check it against the list above before the analysis rather than after.
