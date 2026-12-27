# Chapter 295 - Automated Reconstruction

- [Affinity prediction and agglomeration](#affinity-prediction-and-agglomeration)
- [Flood-filling networks](#flood-filling-networks)
- [Measuring split and merge error](#measuring-split-and-merge-error)
- [Proofreading workflows and their cost](#proofreading-workflows-and-their-cost)
- [What has been reconstructed](#what-has-been-reconstructed)
- [Stated accuracy and biological reliability are different claims](#stated-accuracy-and-biological-reliability-are-different-claims)

Reconstruction turns an aligned EM volume (Ch. 294) into labelled objects: one integer per voxel, such that voxels of the same neuron share a label and voxels of different neurons do not. Two failure modes follow. A **split** assigns one neuron several labels, losing its connections. A **merge** assigns two neurons one label, fusing their connections into a chimera. The costs are not symmetric. A split removes edges from the graph and is locally repairable by joining two fragments. A merge invents edges between neurons that never touched, propagates along the merged arbor, and cannot be localized without re-examining the whole object. Every production pipeline is therefore tuned to oversegment, accepting many splits to suppress merges, and the proofreading effort that follows is largely the cost of undoing that choice.

## Affinity prediction and agglomeration

The dominant pipeline is two-stage. A 3D convolutional network — in practice a U-Net — predicts, for each voxel, the **affinity** to its neighbours along each axis: the probability that voxel and neighbour belong to the same object. Affinities are thresholded and watershed-transformed into a heavy oversegmentation of **supervoxels**, each small enough to be almost certainly merge-free. Supervoxels are then agglomerated into neurons by clustering a region adjacency graph whose edge weights derive from the affinities.

Nearest-neighbour affinities alone are a weak supervisory signal: they constrain the membrane surface but say nothing about object shape, so a network has no gradient encouraging it to close a membrane it has already half-predicted. Two extensions supply that. **Long-range affinities** add offsets of 3–27 voxels, which force the network to reason about whether two voxels separated by a plausible membrane are in fact connected around it. **Local shape descriptors** (Sheridan, Nguyen, Deb, Lee, Saalfeld, Turaga, Manor and Funke, *Nat. Methods* 2023) add an auxiliary target: for each voxel, the mean offset, covariance and size of the object within a Gaussian window. Predicting a 10-dimensional shape statistic per voxel and using it as a second input to an affinity head approaches the accuracy of much more expensive methods while retaining the throughput of a feedforward segmentation.

Agglomeration is where the merge/split trade-off is explicitly set. Mean-affinity hierarchical clustering with a single global threshold is the baseline. **Mutex watershed** adds repulsive edges from long-range affinities and produces a segmentation with no free parameter, since attractive and repulsive constraints resolve against each other. Learned agglomeration (GALA and successors) trains a classifier on merge decisions using features of the candidate pair and accumulates them in order of predicted score.

```python
import numpy as np
import networkx as nx


def build_rag(supervoxels, affinities, offsets):
    """Region adjacency graph with mean-affinity edge weights.

    supervoxels: int array (Z, Y, X), 0 = background.
    affinities:  float array (n_offsets, Z, Y, X), affinity[k, p] is the
                 affinity between p and p + offsets[k].
    offsets:     list of (dz, dy, dx).
    """
    acc, cnt = {}, {}
    for k, (dz, dy, dx) in enumerate(offsets):
        a = supervoxels[
            max(dz, 0) : supervoxels.shape[0] + min(dz, 0),
            max(dy, 0) : supervoxels.shape[1] + min(dy, 0),
            max(dx, 0) : supervoxels.shape[2] + min(dx, 0),
        ]
        b = supervoxels[
            max(-dz, 0) : supervoxels.shape[0] + min(-dz, 0),
            max(-dy, 0) : supervoxels.shape[1] + min(-dy, 0),
            max(-dx, 0) : supervoxels.shape[2] + min(-dx, 0),
        ]
        w = affinities[k][
            max(dz, 0) : supervoxels.shape[0] + min(dz, 0),
            max(dy, 0) : supervoxels.shape[1] + min(dy, 0),
            max(dx, 0) : supervoxels.shape[2] + min(dx, 0),
        ]
        mask = (a != b) & (a != 0) & (b != 0)
        for u, v, aff in zip(a[mask], b[mask], w[mask]):
            key = (int(min(u, v)), int(max(u, v)))
            acc[key] = acc.get(key, 0.0) + float(aff)
            cnt[key] = cnt.get(key, 0) + 1

    g = nx.Graph()
    for key, total in acc.items():
        g.add_edge(*key, affinity=total / cnt[key], n_faces=cnt[key])
    return g


def agglomerate(rag, threshold):
    """Greedy mean-affinity agglomeration, highest-affinity edge first.

    Edge weights are recomputed as the face-count-weighted mean over the
    merged boundary, which is what makes this differ from a flat cut at
    `threshold`: merging changes the scores of neighbouring edges.
    """
    g = rag.copy()
    parent = {n: n for n in g}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    while g.number_of_edges():
        u, v, d = max(g.edges(data=True), key=lambda e: e[2]["affinity"])
        if d["affinity"] < threshold:
            break
        g = nx.contracted_nodes(g, u, v, self_loops=False)
        parent[find(v)] = find(u)
        for w in g[u]:
            # contracted_nodes stacks the two edges; recombine them by face count
            merged = g[u][w].get("contraction", {})
            if merged:
                a0, n0 = g[u][w]["affinity"], g[u][w]["n_faces"]
                a1 = sum(e["affinity"] * e["n_faces"] for e in merged.values())
                n1 = sum(e["n_faces"] for e in merged.values())
                g[u][w]["affinity"] = (a0 * n0 + a1) / (n0 + n1)
                g[u][w]["n_faces"] = n0 + n1
                del g[u][w]["contraction"]
    return {n: find(n) for n in parent}
```

## Flood-filling networks

Flood-filling networks (FFNs; Januszewski, Kornfeld, Li, Pope, Blakely, Lindsey, Maitin-Shepard, Tyka, Denk and Jain, *Nat. Methods* 15:605–610, 2018) abandon the two-stage structure. One recurrent network segments one object at a time. Its input is the raw image plus a running **predicted object mask**; its output updates that mask inside a field of view that then moves to a new position chosen from the mask's own boundary, and the process repeats until the object stops growing. Because the mask is an input, the network conditions every local decision on the object it has already traced, which is the information that nearest-neighbour affinity prediction throws away.

Accuracy is reported as **expected run length** (ERL): the expected error-free path length from a uniformly sampled point on a ground-truth skeleton. It is the metric that matters because it converts an error rate into the physical distance a neurite can be followed, which is what determines whether a reconstruction is usable. On a 10<sup>6</sup> µm<sup>3</sup> serial block-face volume of zebra finch brain, FFN reconstruction reached an ERL of 1.1 mm with four mergers, against 112 µm for the best prior deep-learning baseline on the same data. Oversegmentation consensus — intersecting two FFN segmentations produced from different seed orderings and keeping only agreeing voxels — increased splits by a factor of 2 while reducing mergers by a factor of 82.

The same paper makes a methodological point that still gets ignored: accuracy measured on small subvolumes does not predict accuracy on a whole volume. For the CNN+GALA baseline, the probability that a 5 × 5 × 5 µm subvolume contained a merger rose from 7.3% to 46.3% when evaluated in situ rather than in isolation. A pipeline validated on cubes a few microns on a side has not been validated.

FFNs cost far more compute than feedforward affinity prediction, since the network is evaluated many times per object with substantial field-of-view overlap. That is why both approaches persist: FFN-class methods for the flagship reconstructions, affinity-plus-agglomeration where throughput dominates.

## Measuring split and merge error

ERL and the variation of information (VI) are the two metrics in use, and they answer different questions. VI decomposes into VI<sub>split</sub> and VI<sub>merge</sub>, reported separately, and measures label disagreement over voxels or skeleton nodes. ERL measures traceability and is dominated by the largest error-free runs. A segmentation can improve its VI while losing ERL, because VI is insensitive to *where* an error falls along an arbor whereas ERL penalizes a single mid-arbor split far more than a distal one.

```python
import numpy as np
from collections import defaultdict


def expected_run_length(skeletons, node_segment, merge_policy="zero"):
    """ERL over ground-truth skeletons.

    skeletons:    {neuron_id: (nodes, edges, positions)} where positions maps
                  node -> (z, y, x) in nm and edges is a list of node pairs.
    node_segment: {(neuron_id, node): segment_id}; 0 means unassigned.
    merge_policy: 'zero' scores any segment spanning >1 ground-truth neuron as
                  contributing no correct path length, which is the standard
                  convention; 'ignore' drops those segments from both sums.

    Returns ERL in nm and the split/merge breakdown.
    """
    seg_neurons = defaultdict(set)
    for (nid, _node), seg in node_segment.items():
        if seg:
            seg_neurons[seg].add(nid)
    merged = {s for s, ns in seg_neurons.items() if len(ns) > 1}

    total_len, sum_sq, merged_len = 0.0, 0.0, 0.0
    for nid, (_nodes, edges, pos) in skeletons.items():
        runs = defaultdict(float)
        for u, v in edges:
            su, sv = node_segment.get((nid, u), 0), node_segment.get((nid, v), 0)
            d = float(np.linalg.norm(np.subtract(pos[u], pos[v])))
            total_len += d
            if su and su == sv:          # edge lies inside one segment
                runs[su] += d
            # su != sv is a split; an endpoint in segment 0 is unassigned
        for seg, length in runs.items():
            if seg in merged:
                merged_len += length
                if merge_policy == "ignore":
                    total_len -= length
            else:
                sum_sq += length * length

    erl = sum_sq / total_len if total_len else 0.0
    return {
        "erl_nm": erl,
        "total_path_nm": total_len,
        "merged_path_nm": merged_len,
        "n_merged_segments": len(merged),
    }
```

## Proofreading workflows and their cost

Three workflows absorb nearly all human effort, and the order matters because each assumes the previous one is finished.

**Cleaving** splits false merges. It runs first, because a merge left in place corrupts every subsequent decision about the object.

**Focused proofreading** repairs false splits and is *guided*: the pipeline emits candidate merge pairs — typically supervoxel or fragment pairs the agglomeration scored just below its accept threshold — each with a location, and the proofreader answers yes or no. One decision takes seconds.

**Orphan linking** repairs the splits focused proofreading cannot propose, where a disconnected fragment has no scored candidate. The proofreader must search for the attachment point, which takes far longer; throughput is roughly 200 tasks per proofreader-day. Fragments are worked in descending order of contained synapse count, since that is what determines their effect on the graph.

The target is **connectivity completeness**: the fraction of detected synapses whose pre- and postsynaptic partners both belong to identified neurons. It is the right figure of merit because it measures the graph rather than the voxels.

The cost is the field's central fact. FlyWire's adult brain reconstruction consumed roughly 33 person-years of manual proofreading (Dorkenwald, Matsliah, Sterling, Schlegel, Yu, McKellar, Lin, Costa, Eichler, Yin et al., *Nature* 634:124–138, 2024). Estimates for a *Drosophila* central-nervous-system-scale reconstruction run to 50–100 proofreader-years. Nothing about this scales to a mouse brain.

Automated proofreading attacks the workflows directly rather than the segmentation. **RoboEM** (Schmidt, Motta, Sievers and Helmstaedter, *Nat. Methods* 21:908–913, 2024) trains an agent to fly through the volume following a neurite, avoiding membranes, and uses the trajectory to resolve ambiguous continuations. **NEURD** (Celii, Papadopoulos, Ding, Fahey, Wang et al., *Nature* 640:487–496, 2025) decomposes each neuron into a graph of soma, axon, dendrite and spine compartments and applies morphological rules to detect merges. **Autoproof** (Huang, Katz, Berg and Scheffer, Janelia, arXiv:2509.26585) trains on the proofreaders' own accept/reject decisions — ground truth that pipelines otherwise discard — using a 3D CNN over the raw image plus binary masks of the two candidate segments, augmented with point-cloud shape features and synaptic-partner overlap. On the male *Drosophila* CNS (8 × 8 × 8 nm, 160 teravoxels, ~90 million FFN segments, 300 million predicted synapses) it reaches above 90% precision at 90% recall on focused-merge decisions, where the empirical merge rate is 20%; that recovers 90% of the available merges from 20% of the task list. Applied to one million previously unexamined orphan fragments it accepted 200 thousand merges automatically, adding 309 thousand presynaptic T-bars and 2.4 million postsynaptic densities, raising connectivity completeness by 1.3 percentage points — about four person-years of orphan-link work.

## What has been reconstructed

*C. elegans* (302 neurons) was traced by hand over a decade. The *Drosophila* larval brain followed (Winding, Pedigo, Barnes, Patsolic, Park et al., *Science* 379:eadd9330, 2023), then the adult central brain hemibrain (Scheffer, Xu, Januszewski, Lu, Takemura et al., *eLife* 9:e57443, 2020), the male ventral nerve cord (Takemura, Hayworth, Huang, Januszewski, Lu et al., *eLife* 13, 2024), and the complete adult female brain through FlyWire: 139,255 proofread neurons, 118,501 of them intrinsic, in 0.0175 mm<sup>3</sup> of neuropil, with roughly 54.5 million synapses between them at a five-synapse connection threshold, and more than 8,400 annotated cell types in the companion typing paper. Mammalian cortex arrived as volumes rather than brains: **H01**, 1 mm<sup>3</sup> of human temporal cortex at 1.4 PB, ~57,000 cells (16,000 neurons, 32,000 glia, 8,000 vascular) and ~150 million synapses (Shapson-Coe, Januszewski, Berger, Pope, Wu et al., *Science* 2024); and **MICrONS**, 1 mm<sup>3</sup> of mouse visual cortex at 1.6 PB with more than 200,000 cells and 524 million synapses, released in 2025 with co-registered two-photon functional recordings from the same tissue.

Light microscopy has begun to compete at the same resolution: LICONN (Tavakoli, Lyudchik, Januszewski, Vistunou, Agudelo Dueñas et al., *Nature* 2025) uses hydrogel expansion and protein-density labelling to reconstruct mammalian tissue with conventional confocal imaging, trading EM's universal membrane contrast for throughput and multiplexed molecular readout in the same sample.

## Stated accuracy and biological reliability are different claims

A reconstruction's headline accuracy is almost always a **volumetric** or skeleton-overlap figure: FlyWire reports a mean F1 of 99.2% by volume on re-proofreading 826 central-brain neurons. That number says the labelled voxels of a proofread neuron are nearly all the right voxels. It does not say the connectivity is nearly right, and in the same reconstruction it is not: 93.7% of presynapses but only 44.7% of postsynapses were attached to proofread segments, with false negatives dominating. Postsynaptic sites sit on fine dendritic and spine processes near the imaging resolution limit, which is exactly where segmentation fails and where the missing fragments are too small to be worth an orphan-link task.

The consequence for anyone using a connectome as data is that edge weights are biased downward and the bias is not uniform: it is largest for neurons with the thinnest postsynaptic arbors, which in cortex means it correlates with cell type. Connection-strength thresholds (five synapses in FlyWire's central brain, two in the optic lobes) are chosen against this error floor and are not biologically motivated. Two reconstructions of the same circuit can also differ enough to change a model's behaviour: across nine published versions of the *Drosophila* head-direction circuit, connectome-constrained models of the compass differ in drift and in their predictions of stability, so a result derived from one wiring diagram should be checked against another before it is attributed to the biology rather than to the reconstruction.
