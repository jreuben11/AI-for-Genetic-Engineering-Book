# Chapter 294 - Connectomics as a Data Problem

- [What exists](#what-exists)
- [Alignment and segmentation](#alignment-and-segmentation)
- [Proofreading is the rate-limiting step](#proofreading-is-the-rate-limiting-step)
- [Degree-preserving nulls](#degree-preserving-nulls)
- [What a wiring diagram does and does not explain](#what-a-wiring-diagram-does-and-does-not-explain)
- [What the data constrain](#what-the-data-constrain)

A connectome is a wiring diagram at the resolution of individual neurons and synapses, reconstructed from electron microscopy of densely stained tissue by tracing every neuron and detecting every synapse. It is the largest single-specimen dataset in biology and the clearest case in this book of a measurement whose difficulty is entirely in the processing. The imaging is a solved problem in the sense that it runs; the volume that comes out of it is not a connectome until it has been aligned, segmented, proofread and annotated, and each of those steps is where the real cost and the real uncertainty live.

## What exists

Four open datasets define the field's current state, and the fourth column is the one to read first.

| Project | Species and region | Volume | Neurons | Proofread fraction |
|---|---|---|---|---|
| FlyWire | *D. melanogaster*, adult, whole brain | whole brain | ~139 255 | ~100% |
| MICrONS | mouse visual cortex | ~1 mm³ | >200 000 | ~1% |
| Fish1 | larval zebrafish, whole brain | whole larval brain | ~100 000 | <1% |
| H01 | human temporal cortex | ~1 mm³ fragment | ~50 000 | <1% |

Exactly one complete, proofread connectome of an entire brain exists, and it is an insect's. The mouse, zebrafish and human volumes are segmented in full and proofread in the low single digits of percent or less. A statement about mouse cortical connectivity drawn from MICrONS is a statement about the proofread subset or about automatic segmentation with its errors intact, and which of those it is changes what the statement means.

Scale drives the engineering. Serial electron microscopy throughput remains the acquisition bottleneck at cubic-millimetre scale, which is what motivates super-resolution approaches that image at lower magnification and recover detail computationally. Downstream, terabyte- to petabyte-scale segmentation volumes need visualization that runs on commodity hardware and tools that make the resources accessible without a cluster, because a dataset nobody can open is not a resource.

## Alignment and segmentation

Serial-section imaging produces thousands of individual sections, each distorted by cutting, folding and charging, which must be registered into a coherent volume before anything three-dimensional can be computed. Misalignment is not a cosmetic problem: a shear between consecutive sections looks exactly like a neurite that changes direction, and a segmentation algorithm will either follow it or break there. Missing sections are a distinct failure mode with its own literature, demonstrated across fly, mouse and human.

Segmentation partitions the aligned volume into biological objects — neurons, glia, blood vessels. Flood-filling networks reframed this from boundary detection plus agglomeration into an iterative region-growing process in which a network repeatedly predicts, from the current partial object mask and the image, how that mask should extend, and that remains the basis of high-precision automated reconstruction. Specialized problems sit alongside it: soma instance segmentation under partial annotation, topology-guided neuronal reconstruction at petabyte scale, and prompt generation for promptable models so that segmentation can run without user input.

Segmentation at current quality makes two kinds of error, and the asymmetry between them matters.

A **split error** (false split) divides one neuron into several segments. It costs completeness, and the fix is to merge the correct continuation.

A **merge error** (false merge) fuses several neurons into one segment. It costs correctness, and it is worse: a single false merge creates spurious connectivity between two cells that may be far apart in the circuit, so one error can corrupt many edges of the graph. Fixing it requires not a binary decision but an exact split boundary.

## Proofreading is the rate-limiting step

Correcting those errors by hand is the bottleneck in synapse-resolution connectomics, and the FlyWire table above represents an enormous community proofreading effort. The infrastructure is worth understanding because it determines what can be measured about the process. In the CAVE model, a *supervoxel* is a set of imaging voxels in one small local segment and a *root* is a set of supervoxels grouped at a timestamp, representing a putative neuron. Roots are nodes in an append-only directed provenance graph: a merge edit creates one new root subsuming several, a split edit creates several out of one. The leaf roots at a timestamp are the current segmentation state, and the whole edit history is therefore recoverable — which is what makes proofreading decisions into training data.

Brown, Farkas, Razgar and Boyden exploited that to build ConnectomeBench2: over 716 485 expert-labelled proofreading decisions with more than 4 500 000 associated images across all four connectomes, covering both error types under consistent task definitions. Three tasks: split error correction (binary — should these two segments be merged?), merge error classification (binary — does this segment contain a false merge?), and mask segmentation for merge error correction (where exactly to cut).

Negative examples are the hard part of such a dataset and the construction is instructive. For split errors, negatives are synapses between two separately proofread neurons — where the correct answer to "merge these?" is no by construction — and adjacent segments sampled within a 200 nm bounding box of the edit, because the task requires distinguishing the true continuation from plausible wrong ones. For merge errors, negatives are skeleton junctions (degree > 2 nodes) on proofread neurons, since false merges typically show up as spurious junctions. The authors note that junction controls are inherently less trustworthy than edits, because establishing the *absence* of a false merge is harder than confirming that two segments are separate, and that in human and zebrafish — proofread too sparsely for absence to be inferable — only a few hundred such controls met their density thresholds.

Splitting was spatial, into (80 µm)³ cubes assigned 75/12.5/12.5 to train, validation and test — 1 960 cubes in mouse, 264 in fly, 5 616 in human, 784 in zebrafish — rather than by neuron or by edit, because intermediate roots often cannot be unambiguously assigned to a final root and because semantically correlated nearby edits (a split followed by a merge) would otherwise leak. Fewer than 0.5% of validation and test edits lay within 500 nm of a training edit across a boundary.

The headline result is that a single Vision Transformer with shared encoders for mesh geometry and electron microscopy reaches or exceeds human-level accuracy:

| | Split error (bAcc) | Merge error (bAcc) | mIoU |
|---|---|---|---|
| Human experts | 93.0 [87.2, 97.7] | 84.1 [75.8, 91.7] | — |
| ViT-B | 97.0 [96.9, 97.2] | 93.0 [92.7, 93.2] | 0.696 |
| ViT-L | 97.2 [97.1, 97.4] | 92.8 [92.5, 93.0] | 0.678 |
| ViT-B, geometry only | 96.2 | 90.6 | 0.696 |
| ViT-B, EM only | 94.2 | 91.1 | — |
| ViT-B, geometry minus masks | 77.7 | 90.6 | 0.696 |

Read the human baseline carefully: expert agreement on merge errors is 84.1% with a confidence interval reaching down to 75.8%. The ceiling the models are measured against is not sharp, and a model exceeding it is exceeding a noisy label-generating process, not establishing ground truth. Synapse detection reached 98.2% balanced accuracy on mouse and 96.1% on fly. The ablation that matters is the mask channels: removing them collapses split error correction from 96.2% to 77.7% while leaving merge error identification untouched, because the split task is fundamentally about *which two* segments are being asked about.

Two deployment-relevant findings follow. Accuracy scales with training data across all three tasks, and it also scales with the number of rendered views aggregated per decision — up to 64 geometry views recovers three to four percentage points, with the largest gains on edits where views disagree most. That supports adaptive sampling: spend more compute where the views disagree. And connectomics-specific pretraining, whether self-supervised on unlabelled data or supervised leave-one-species-out, transfers to a new species far better than ImageNet initialization; at a fixed budget of 300 operations on a held-out species, active-learning selection beat random, though absolute performance remained well below deployment level.

The stated limitations bound this. The 2D slice renders are lossy against full 3D cutouts; only vision transformers were evaluated, where 3D CNNs and point-cloud methods are established in this literature; and species counts are heavily imbalanced, so cross-species claims should be read with that in mind.

Related work converges on the same point from several directions: automated proofreading at scale in *Drosophila*, automated proofreading and feature extraction integrated into a reconstruction pipeline, partition-aware contact selection for executable false-merge corrections, vision-language models benchmarked on the annotator's actual decisions, and evidence-gathering agents that surpass trained detectors by inspecting rather than classifying. A complementary and underrated result is that connectome quality converges predictably as proofreading proceeds, which makes an optimal stopping point computable: past some effort, additional corrections stop changing the connectivity conclusions, and knowing where that point is turns proofreading from an open-ended commitment into a budgeted one.

## Degree-preserving nulls

Any claim that measured wiring is special requires a null, and in connectomics the right null is almost always degree-preserving (Ch. 254): a random graph with the same in-degree and out-degree sequences, so that anything explained by how many partners each cell has is held fixed and only the *pairing* is randomized.

```python
# Curveball trades: uniform sampling of binary matrices with fixed row and
# column sums. The standard null for "is the measured pairing special?",
# because it holds both degree sequences and randomizes only which rows share
# which columns. Swap-based alternatives are slower to mix; curveball trades
# whole sets of discordant columns at once.
import numpy as np


def curveball(M, n_trades, rng=None):
    """M: (d, m) binary. Returns a sample with identical row and column sums.

    One trade picks two rows, finds the columns where exactly one of them has
    a 1 (the discordant set), and redeals that set between them keeping each
    row's count. Row and column sums are invariant by construction.
    """
    rng = np.random.default_rng() if rng is None else rng
    A = [set(np.flatnonzero(r)) for r in np.asarray(M, dtype=bool)]
    d = len(A)
    for _ in range(n_trades):
        i, j = rng.choice(d, size=2, replace=False)
        shared = A[i] & A[j]
        disc = list((A[i] | A[j]) - shared)
        n_i = len(A[i]) - len(shared)          # how many discordant go to i
        if n_i == 0 or n_i == len(disc):
            continue                            # nothing to redeal
        rng.shuffle(disc)
        A[i] = shared | set(disc[:n_i])
        A[j] = shared | set(disc[n_i:])
    out = np.zeros_like(np.asarray(M, dtype=np.int8))
    for r, cols in enumerate(A):
        out[r, list(cols)] = 1
    return out


def cooccurrence(M):
    """Sum of squared shared-column counts between row pairs: the statistic
    that measures how much rows cluster beyond their degrees. Use it to check
    that the trade chain has mixed before drawing samples."""
    C = np.asarray(M, dtype=np.float64) @ np.asarray(M, dtype=np.float64).T
    iu = np.triu_indices(C.shape[0], k=1)
    return float(np.sum(C[iu] ** 2))


def equal_connection_control(M, even_fanout=False, even_indegree=False,
                             rng=None):
    """Random matrix with exactly nnz(M) ones, optionally forcing one or both
    degree sequences to be even. This separates 'is the pairing special' from
    'are the degree sequences themselves costly', which the degree-preserving
    null cannot answer because it shares them."""
    rng = np.random.default_rng() if rng is None else rng
    M = np.asarray(M, dtype=np.int8)
    d, m = M.shape
    nnz = int(M.sum())
    row_tot = (np.full(d, nnz // d) + (np.arange(d) < nnz % d)
               if even_fanout else M.sum(axis=1))
    col_tot = (np.full(m, nnz // m) + (np.arange(m) < nnz % m)
               if even_indegree else M.sum(axis=0))
    # fill greedily by remaining column capacity, shuffling to avoid bias
    out = np.zeros((d, m), dtype=np.int8)
    cap = col_tot.astype(np.int64).copy()
    for r in rng.permutation(d):
        k = int(row_tot[r])
        order = rng.permutation(m)
        pick = order[np.argsort(-cap[order], kind="stable")][:k]
        out[r, pick] = 1
        cap[pick] -= 1
    return out
```

The `equal_connection_control` function answers a question the degree-preserving null cannot. Because the null shares both degree sequences with the measurement, nothing about those sequences can explain a difference between them; testing whether the degrees themselves are good or bad requires changing one at a time at fixed total connections.

## What a wiring diagram does and does not explain

The honest case study is the fly hashing algorithm, because it is the clearest instance of a computational claim made before the wiring was known and testable now that it is.

Dasgupta, Stevens and Navlakha showed that the *Drosophila* olfactory circuit — about 50 glomeruli projecting onto about 2 000 Kenyon cells per hemisphere, each sampling a handful of glomeruli, with a single inhibitory neuron enforcing winner-take-all so only a few percent fire — computes a locality-sensitive hash, and that this fly hash beat classical LSH by up to about 3×. The projection matrix in that work was random, because the wiring was unknown and was believed to be effectively random.

Senge tested it against four connectomes (MaleCNS, hemibrain, FlyWire, BANC; four animals, seven hemispheres, 49 shared glomeruli, 1 761 to 2 406 Kenyon cells at 5.00 to 6.05 inputs per cell), changing only the matrix. Three findings.

The original pattern replicates with random matrices: the fly hash beats $k$ Gaussian projections at short hash lengths, by 3.1× in AP@200 on MNIST at $k = 4$, with the advantage shrinking as $k$ grows and LSH overtaking it from $k \approx 8$–16 on some datasets.

The advantage is **per active cell, not per operation**. Setting $k$ active cells against $k$ projections equates arithmetic only at one network size; the headline network does roughly $d^2$ additions against $2kd$ for LSH, a factor near $d/2k$ — 98× on MNIST at $k = 4$. Given equal projection arithmetic, real-valued Gaussian projections retrieve better on every dataset and at every input dimension tested. Against one-bit codes the comparison is closer: on odours the fly hash beats sign codes of $k$ bits by 1.37× at the circuit's own size, trails at matched storage (0.90×), and at matched operations leads from $k = 32$.

And the measured wiring gives **no consistent retrieval advantage over degree-preserving rewiring**. Across 168 combinations of hemisphere, dataset and hash size the median difference is −1.6% (IQR −3.2% to −0.3%), negative in 134, with a negative mean in all four animals; on odours at the primary size it is negative in all seven hemispheres, −3.1% to −0.7%, with two surviving Holm adjustment. The pairing does depart from its null by a co-occurrence statistic in six of seven hemispheres, consistent with the known structured sampling — but that departure does not buy retrieval. The small odour deficits are sensitive to how unmeasured odour responses are handled: treating them as zero gives −3.9% to −0.7%, imputing them gives −0.7% to +0.6% with $p \ge 0.439$, and using all glomeruli with data gives no difference at all.

Separately, within the model, equalizing glomerular fan-out at fixed connection count *improves* retrieval in every hemisphere (+3.9% to +6.4%) while equalizing inputs per cell lowers it. The measured fan-out is strongly skewed — up to 473 Kenyon cells for one glomerulus against a mean near 195, a factor of about 17 across glomeruli — and that skew is similar across the four sampled animals (between-animal Spearman $\rho$ 0.73 to 0.95, median 0.86), is not offset by structural synapse counts (synapses per connection correlates *positively* with fan-out in six of seven hemispheres, making the summed count even more uneven), and relates only weakly to odour tuning.

The conclusion is specific and it is the right note on which to close the connectomics chapter. A circuit's wiring diagram, measured completely in four animals, does not by itself tell you that the circuit is good at the task someone proposed for it. The measured pairing performs like random pairing with the same degrees; the degree sequence that does differ from an idealized model costs performance on that task, so whatever the skew is for, it is not generic similarity search — innate valence and novelty detection are candidates the paper names and does not test. The algorithm that was inspired by the circuit needs no connectome data to work.

This generalizes beyond one circuit. A connectome identifies which cells contact which, with what counted synapses. It does not identify synaptic sign, strength, neuromodulatory state, short-term plasticity, electrical coupling, or what the circuit is for, and contact does not guarantee connection. Inferring function from structure requires a model of what the cells do with their inputs (Ch. 557), and that model — not the wiring — is where the claim lives. The chapters of Part XXXV that follow take up what can be built on top of a wiring diagram once that limit is accepted.

## What the data constrain

*Connectivity* is identified, in one brain, for one species, at the proofreading quality achieved there. Elsewhere it is identified in the proofread subset and estimated with error rates in the remainder, and the error rates are asymmetric: a false merge corrupts many edges, a false split loses one path.

*Expert ground truth* is itself noisy — 84.1% balanced accuracy among experts on merge-error decisions, with an interval reaching 75.8% — which caps what any supervised system can be shown to achieve and means that "human-level" is a statement about agreement rather than correctness.

*Absence of error* is harder to establish than its presence, which is why junction controls are the weak class in proofreading datasets and why sparsely proofread volumes cannot supply them at all.

*When to stop* is now partly answerable, because connectome quality converges predictably with proofreading effort; reporting the effort spent and the convergence state is more informative than reporting a proofread percentage alone.

*Function* is not constrained by the wiring diagram. The fly hashing test is the cleanest available demonstration: complete wiring, in four animals, that performs like its own degree-preserving null on the task the circuit was famous for computing.
