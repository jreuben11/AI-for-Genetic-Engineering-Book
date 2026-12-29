# Chapter 565 - Cell Tracking and Lineage Reconstruction from Imaging

- [The problem, stated as a graph](#the-problem-stated-as-a-graph)
- [Detection as the tracking substrate](#detection-as-the-tracking-substrate)
- [Linking](#linking)
  - [Frame-to-frame assignment](#frame-to-frame-assignment)
  - [Global association over a candidate graph](#global-association-over-a-candidate-graph)
  - [Learned association](#learned-association)
- [Division detection](#division-detection)
- [Measuring tracking](#measuring-tracking)
  - [The AOGM family: DET, LNK, TRA](#the-aogm-family-det-lnk-tra)
  - [Biologically motivated measures](#biologically-motivated-measures)
  - [Higher-order measures](#higher-order-measures)
  - [What the metrics disagree about](#what-the-metrics-disagree-about)
- [Error propagation into the lineage tree](#error-propagation-into-the-lineage-tree)
- [Proofreading](#proofreading)
- [Choosing a configuration](#choosing-a-configuration)

Tracking converts a time-lapse (Ch. 564) into a lineage: who divided, when, into what, and where the daughters went. It is the measurement that imaging-based developmental biology ultimately reports, and it is the step at which most of the error enters.

Cell tracking is not multiple object tracking with a different dataset. Instances look alike, so appearance carries little identity information. Motion between frames is large relative to inter-object spacing, because the frame interval is set by the dose budget rather than by the dynamics. Objects divide, which no standard tracking formalism represents. And the output is a tree, so an error is not local: a missed division orphans a subtree.

## The problem, stated as a graph

Let frame $t$ contain detections $D_t = \{d_{t,1}, \dots, d_{t,n_t}\}$. A tracking solution is a directed graph on $\bigcup_t D_t$ whose edges go forward in time by one frame, in which every node has in-degree at most one and out-degree at most two. Out-degree two is a division; out-degree zero is a track end, which may be a death, an exit from the field, or a detection failure; in-degree zero is a track start, which may be an entry, a true beginning, or a false positive.

Two formulations follow from this. Either the detections are fixed and only the edges are chosen, which is the pure *linking* problem; or detection hypotheses and edges are chosen jointly, which lets the tracker resolve an under-segmented pair into two cells when the temporal context demands it. The second is strictly more powerful and strictly more expensive, and multiple-hypothesis segmentation is what makes dense 3D trajectories tractable in embryo data.

## Detection as the tracking substrate

Detection quality bounds everything. Where a nuclear label is used, detection is instance segmentation of roughly convex blobs, and star-convex polygon models (StarDist) and generalist cellular segmentation models (Cellpose) are the standard baselines; both are available as detectors inside tracking platforms (Girstmair et al., 2025, bioRxiv 10.64898/2025.12.10.693416). Membrane labels invert the problem into boundary detection followed by watershed-style partitioning, which recovers cell shape at the cost of being far more sensitive to boundary gaps.

Two detection errors have asymmetric downstream cost. A false negative removes a node and, under conventions that forbid temporal gaps, fragments the track into two, changing the identity. Under-segmentation — two nuclei detected as one — is worse, because it creates a node that genuinely corresponds to two cells, and any linker that assumes one-to-one correspondence will resolve it by discarding one lineage.

A practical consequence is that detectors should be tuned for recall at the expense of precision when a global linker follows. False positives that are inconsistent with any trajectory are cheap for the linker to leave unlinked; false negatives are information that is simply gone.

## Linking

### Frame-to-frame assignment

The minimal formulation assigns detections in frame $t$ to detections in frame $t+1$ by solving a bipartite matching with a cost that encodes displacement and, optionally, appearance and volume change:

$$c(d_{t,i}, d_{t+1,j}) = \lVert x_{t,i} - x_{t+1,j} \rVert^2 + \lambda_v \lvert \log(v_{t,i}/v_{t+1,j}) \rvert + \lambda_a \, \delta_a(i,j)$$

with dummy rows and columns priced at a gating threshold so that unmatched detections become track ends and starts. This is the TrackMate-style linker and it is solved exactly in polynomial time.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment

def link_frame_pair(pos_a, pos_b, vol_a, vol_b, max_dist, lambda_v=10.0):
    """Hungarian linking of two consecutive frames, with gating.

    pos_a, pos_b: (n, 3) and (m, 3) voxel-scaled centroids.
    vol_a, vol_b: (n,) and (m,) detection volumes.
    Returns (i, j) index pairs that were linked.
    """
    n, m = len(pos_a), len(pos_b)
    d2 = ((pos_a[:, None, :] - pos_b[None, :, :]) ** 2).sum(-1)
    vr = np.abs(np.log(vol_a[:, None] / vol_b[None, :]))
    cost = d2 + lambda_v * vr
    gate = max_dist ** 2
    big = gate * 10.0
    # square block matrix: real/dummy on both sides
    C = np.full((n + m, n + m), big, dtype=float)
    C[:n, :m] = np.where(d2 <= gate, cost, big)
    np.fill_diagonal(C[:n, m:], gate)   # a -> end
    np.fill_diagonal(C[n:, :m], gate)   # start -> b
    C[n:, m:] = 0.0
    r, c = linear_sum_assignment(C)
    return [(i, j) for i, j in zip(r, c) if i < n and j < m and C[i, j] < big]
```

The formulation cannot represent division, because the matching is one-to-one. Divisions are therefore handled by a post hoc pass — a track that ends near two tracks that start is reinterpreted as a parent — which is where the standard pipeline leaks.

### Global association over a candidate graph

The better formulation builds a candidate graph over all plausible links across the whole movie and selects a subgraph by integer programming, with the tree constraints imposed directly. Binary variables mark each candidate detection and each candidate edge; linear constraints enforce flow conservation, in-degree at most one, out-degree at most two, and the requirement that a division's two children both be selected.

```python
import pulp

def solve_tracking_ilp(nodes, edges, node_cost, edge_cost, appear_cost, disappear_cost):
    """Select detections and links as a min-cost forest with divisions.

    nodes: iterable of node ids. edges: iterable of (u, v) with time(v) == time(u) + 1.
    Costs are negative where selection is favoured.
    """
    prob = pulp.LpProblem("tracking", pulp.LpMinimize)
    y = {n: pulp.LpVariable(f"y_{n}", cat="Binary") for n in nodes}
    x = {e: pulp.LpVariable(f"x_{e[0]}_{e[1]}", cat="Binary") for e in edges}
    app = {n: pulp.LpVariable(f"a_{n}", cat="Binary") for n in nodes}
    dis = {n: pulp.LpVariable(f"d_{n}", cat="Binary") for n in nodes}

    prob += (
        pulp.lpSum(node_cost[n] * y[n] for n in nodes)
        + pulp.lpSum(edge_cost[e] * x[e] for e in edges)
        + pulp.lpSum(appear_cost[n] * app[n] for n in nodes)
        + pulp.lpSum(disappear_cost[n] * dis[n] for n in nodes)
    )

    incoming = {n: [] for n in nodes}
    outgoing = {n: [] for n in nodes}
    for e in edges:
        outgoing[e[0]].append(e)
        incoming[e[1]].append(e)

    for n in nodes:
        # a selected node has exactly one source: an incoming link or an appearance
        prob += pulp.lpSum(x[e] for e in incoming[n]) + app[n] == y[n]
        # and one or two continuations, or it disappears
        prob += pulp.lpSum(x[e] for e in outgoing[n]) + dis[n] >= y[n]
        prob += pulp.lpSum(x[e] for e in outgoing[n]) <= 2 * y[n]
        prob += dis[n] <= y[n]

    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    return (
        {n for n in nodes if y[n].value() > 0.5},
        {e for e in edges if x[e].value() > 0.5},
    )
```

The formulation's value is that division is a first-class decision made jointly with everything else, rather than a correction applied afterwards. Its cost is the candidate graph, which must be pruned by gating before the solve is tractable at embryo scale, and pruning is itself a source of irrecoverable error: a true link not present as a candidate cannot be selected.

### Learned association

The costs above are hand-designed, and the quantities that actually discriminate a correct link — local density, coordinated neighbourhood motion, the appearance change characteristic of mitotic rounding — are poorly captured by displacement and volume. Learned association replaces the cost function with a model. Transformer-based linkers take a window of detections and predict association directly, attending over neighbourhoods rather than scoring pairs independently (Trackastra: Gallusser & Weigert, arXiv:2405.15700), and higher-order formulations score groups of candidate edges rather than one edge at a time (Higher-Order Cell Tracking Transformer, arXiv:2607.11754). Training data remain the constraint: expert-curated lineages are expensive, which is why weakly and sparsely supervised formulations recur in this literature (arXiv:2208.11467; arXiv:2611.06624).

A learned linker is usually paired with a combinatorial solver rather than replacing it — the model supplies edge probabilities and the solver enforces the tree constraints — which keeps the output structurally valid regardless of what the model predicts.

## Division detection

Divisions are rare, and this is the whole difficulty. In a long time-lapse with thousands of detections per frame, divisions are a small fraction of the events, so a detector optimized for aggregate accuracy can ignore them entirely and still look excellent. The Cell Tracking Challenge datasets make the imbalance explicit: BF-C2DL-HSC holds 73,178 instances and 168 branches, and BF-C2DL-MuSC holds 12,706 instances and 44 branches (Kaiser, Ulman & Rosenhahn, arXiv:2408.11571).

Three signals are available. The mother rounds up and brightens shortly before cytokinesis, which is an appearance cue; the daughters appear as a close, symmetric pair moving apart, which is a configuration cue; and the inter-division interval has a characteristic distribution, which is a prior. Mitosis-aware trackers encode these explicitly, including as multi-hypothesis formulations with uncertainty over the division decision (arXiv:2403.15011).

Temporal sampling bounds what is achievable. If the frame interval exceeds the time over which daughters remain identifiably adjacent, the division is unrecoverable from the images, and no model will recover it.

## Measuring tracking

### The AOGM family: DET, LNK, TRA

The Cell Tracking Challenge scores a result by the edit distance between the predicted and reference tracking graphs. Vertices are detections, link-edges join consecutive detections of the same track, and parent-edges join a mother's last vertex to each daughter's first. The Acyclic Oriented Graph Measure counts the weighted operations needed to transform the prediction into the reference:

$$\mathrm{AOGM} = w_{NS}\,\mathrm{NS} + w_{FN}\,\mathrm{FN} + w_{FP}\,\mathrm{FP} + w_{ED}\,\mathrm{ED} + w_{EA}\,\mathrm{EA} + w_{EC}\,\mathrm{EC}$$

where NS splits a vertex matched to several reference annotations, ED and EA delete and add edges, and EC changes an edge's semantics between link and parent. Normalizing by the cost of building the reference graph from nothing gives the challenge's headline tracking measure:

$$\mathrm{TRA} = 1 - \frac{\min\{\mathrm{AOGM}, \mathrm{AOGM}_0\}}{\mathrm{AOGM}_0}$$

Setting the edge weights to zero gives DET, the detection-only measure; setting the vertex weights to zero gives LNK, the linking-only measure. Matching is by majority overlap: a predicted pixel set $S_c$ matches reference set $R_c$ when $|S_c \cap R_c| > 0.5|R_c|$, which permits one detection to match several annotations and so makes under-segmentation representable rather than merely wrong (Kaiser, Ulman & Rosenhahn, arXiv:2408.11571).

### Biologically motivated measures

TRA is dominated by the vast number of ordinary frame-to-frame links, so the challenge also reports measures aimed at what a biologist uses the lineage for. Complete Tracks (CT) is the F₁ score over reference tracks reconstructed end to end without error. Largest Track Fraction (TF) relaxes this to the mean longest correctly tracked fraction per reference track. Cell Cycle Accuracy (CCA) compares the predicted and reference distributions of cell-cycle length by their maximum CDF difference. Branching Correctness BC($i$) is the F₁ score of divisions detected within $i$ frames of the reference.

### Higher-order measures

The general multiple-object-tracking literature resolved an analogous local-versus-global split with Higher Order Tracking Accuracy, which weights each true positive by the global coherence of the trajectory it belongs to. CHOTA extends this to lineages by redefining a trajectory to include ancestry: two cells belong to the same trajectory if their identities are equal or if one is an ancestor of the other.

$$\sigma(i,j) = \begin{cases} 1 & i = j \\ 1 & \exists n: i = p^n(j) \text{ or } j = p^n(i) \\ 0 & \text{otherwise} \end{cases} \qquad \mathrm{CHOTA} = \sqrt{\frac{\sum_{c \in TP} A_\sigma(c)}{|TP| + |FN| + |FP|}}$$

The association score $A_\sigma(c)$ is computed over this lineage-oriented trajectory, so a mistaken link that creates a spurious ancestry relation is penalized in proportion to how much of the tree it corrupts (Kaiser, Ulman & Rosenhahn, arXiv:2408.11571).

### What the metrics disagree about

The disagreement is measurable and large. Evaluating a strong tracker (EmbedTrack) across nine Cell Tracking Challenge datasets, TRA sits between 0.908 and 0.982 on every dataset, while on BF-C2DL-HSC the same result scores CT 0.032, CCA 0.108 and CHOTA 0.542 (Kaiser, Ulman & Rosenhahn, arXiv:2408.11571). Read through TRA, tracking looks close to solved; read through complete-track reconstruction on the same output, 3% of lineages are correct.

The controlled version of the experiment is sharper. Injecting errors into a perfect result and measuring the response, TRA and LNK remain close to 100% even when *every* division is removed, while CHOTA falls to about 50%; and among the biologically motivated measures, CT, TF, CCA and BC show large variance under equal numbers of identical errors, meaning they do not treat like errors alike (Kaiser, Ulman & Rosenhahn, arXiv:2408.11571).

The practical rule follows: report a detection measure, a lineage-aware measure, and the division F₁ separately. A single aggregate score on this task hides the error that matters.

## Error propagation into the lineage tree

Per-link accuracy and per-tree accuracy are related by depth. If links are correct independently with probability $p$, a path of $L$ links survives with probability $p^L$, so a 0.999 link accuracy over a 500-frame movie leaves about 61% of long paths intact, and a tree is correct only if all of its paths are. This is the arithmetic behind a TRA of 0.976 coexisting with a CT of 0.032.

Divisions compound it. A missed division does not lose one node: it assigns one daughter's entire subtree to the other daughter or to no one, so the error scales with how much development remains after the point of failure. Errors early in a movie are therefore categorically more expensive than errors late, which is an argument for allocating proofreading effort by depth rather than uniformly.

The downstream consequences are concrete. Segmentation errors, identity switches, missing links, division errors and left-censored trajectories all propagate into every fate calculation built on the tree, which is why explicit tracking quality control, rather than a single reported score, is the standard this literature now asks for (Xian et al., 2026, bioRxiv 10.64898/2026.12.18.775063).

## Proofreading

At current accuracy, an embryo-scale lineage is a curated object rather than a computed one, and the tooling for curation is part of the method. The requirement is interactive navigation of millions of annotations jointly with the raw images, because the only way to adjudicate a link is to look at it.

Measured performance sets expectations for what "interactive" means at this scale. Mastodon reports roughly 1 s of latency at around 100,000 annotations in a single time point under full ellipsoid-and-track rendering, rising above 3.5 s at 361,000; the largest available biological lineage dataset, of mouse embryonic development, holds at most 21,093 cells in one time point, well inside that range, and zooming in to a working region restores responsiveness regardless (Girstmair et al., 2025, bioRxiv 10.64898/2025.12.10.693416). The same work reports hard structural limits — unresponsiveness approaching 10 million spots in one session, traced to unbounded undo, and a ceiling at 23,342,213 annotations set by a single-array memory pool — which indicates that the binding constraint on curation is now the data structure, not the biology.

Proofreading also produces the ground truth that learned trackers need, so curation effort compounds: the dataset a lab curates to measure its own lineage is the dataset that trains the next tracker.

## Choosing a configuration

The decision that matters most is made before any software: temporal sampling. A linker can be improved; a division that happened between frames cannot be recovered.

Given the movie, the defensible pipeline is a high-recall detector, a global association step that treats division as a decision in the optimization rather than a post hoc fix, a learned edge score where curated data exist to train one, and evaluation that reports detection, lineage and division accuracy separately. Where the lineage itself is the scientific claim, the tree is curated and the curation effort is concentrated where subtree mass is largest, which is early.
