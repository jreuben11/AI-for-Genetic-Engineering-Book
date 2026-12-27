# Chapter 296 - Synapses and Cell Types

- [Synapse detection as partner assignment](#synapse-detection-as-partner-assignment)
- [Neurotransmitter prediction from ultrastructure](#neurotransmitter-prediction-from-ultrastructure)
- [Morphological typing from embeddings](#morphological-typing-from-embeddings)
- [Transcriptomic typing, and the mismatch](#transcriptomic-typing-and-the-mismatch)

A segmentation (Ch. 295) gives objects, not a graph. Two further predictions turn objects into edges with labels: where the synapses are and which object is presynaptic at each one, and what kind of cell each object is. Both are learned from the same EM voxels, and both carry errors that propagate into every downstream analysis of the wiring diagram.

## Synapse detection as partner assignment

Detecting a synapse is not the hard part; assigning its partners is. A chemical synapse in EM is recognizable from vesicle clusters, a presynaptic release site (a T-bar in *Drosophila*, an active zone in mammals) and a postsynaptic density, but a detection marks a location, and a location adjacent to several processes does not say which two are connected.

**Synful** (Buhmann, Sheridan, Malin-Mayor, Schlegel, Gerhard, Kazimiers, Krause, Nguyen, Heinrich, Lee, Wilson, Saalfeld, Jefferis, Bock, Turaga, Cousin and Funke, *Nat. Methods* 18:771–774, 2021) solves assignment directly. A 3D U-Net (~22M parameters) predicts two things per voxel: a postsynaptic-site mask, and a 3D vector pointing from that site to its presynaptic partner. Postprocessing thresholds connected components of the mask, sums the mask values inside each component into a **connection score**, takes the site location from the distance-transform maximum, and finds the presynaptic partner by adding the predicted vector at that point and reading the segment id there. Partner assignment therefore reduces to a regression, and no pairwise candidate enumeration is needed.

```python
import numpy as np
from scipy import ndimage


def extract_connections(post_mask, direction, segmentation, voxel_nm,
                        mask_threshold=0.5, score_threshold=20.0):
    """Synful-style partner extraction.

    post_mask:    (Z, Y, X) float, P(voxel is a postsynaptic site).
    direction:    (3, Z, Y, X) float, nm offset from postsynaptic site to the
                  presynaptic site, in (z, y, x).
    segmentation: (Z, Y, X) int neuron ids.
    voxel_nm:     (dz, dy, dx) voxel size in nm.

    Returns a list of (pre_id, post_id, score, post_voxel) connections.
    """
    binary = post_mask >= mask_threshold
    labels, n = ndimage.label(binary)
    if n == 0:
        return []

    # connection score: integrated mask probability over the component
    scores = ndimage.sum_labels(post_mask, labels, index=np.arange(1, n + 1))

    # site location: the most interior voxel of the component
    edt = ndimage.distance_transform_edt(binary, sampling=voxel_nm)
    sites = ndimage.maximum_position(edt, labels, index=np.arange(1, n + 1))

    out = []
    for score, site in zip(scores, sites):
        if score < score_threshold:
            continue
        z, y, x = site
        post_id = int(segmentation[z, y, x])
        offset = direction[:, z, y, x] / np.asarray(voxel_nm)
        pre = np.round(np.array(site) + offset).astype(int)
        if np.any(pre < 0) or np.any(pre >= np.array(segmentation.shape)):
            continue
        pre_id = int(segmentation[tuple(pre)])
        if pre_id == 0 or post_id == 0 or pre_id == post_id:
            continue
        out.append((pre_id, post_id, float(score), (int(z), int(y), int(x))))
    return out
```

Reported accuracy is modest in absolute terms and close to the human ceiling. On FAFB the connection-level f-score under the CREMI metric was 0.73 in the calyx, 0.68 in the lateral horn, 0.66 in the ellipsoid body and 0.59 in the protocerebral bridge. On three densely reconstructed 9 µm<sup>3</sup> cubes, agreement between pairs of human annotators was 0.79, 0.83 and 0.73; the network reached 0.70, 0.73 and 0.73 on the same cubes, matching human–human agreement on one of them. Inference over ~50 teravoxels took three days on 80 workers and produced 244 million putative connections.

Two consequences follow. First, a connectome edge supported by a single predicted synapse is near the noise floor, which is why connection thresholds exist (Ch. 295). Second, the human agreement figures bound what further proofreading can achieve: synapse annotation is a judgement about subtle 3D cues, and standardizing it requires explicit operational criteria rather than more annotators.

## Neurotransmitter prediction from ultrastructure

The sign of an edge is not in the wiring diagram. It can be predicted from the EM image at the synapse, because vesicle size, cleft density and T-bar appearance covary with transmitter identity. Eckstein, Bates, Champion, Du, Yin, Schlegel, Lu, Rymer, Finley-May, Paterson, Parekh, Costa, Shinomiya, Hartenstein, Bock, Rubin, Jefferis, Funke et al. (*Cell* 187:2574–2594, 2024) trained a 3D VGG-style network on 640 nm cubes centred on each presynapse to classify six transmitters — acetylcholine, glutamate, GABA, serotonin, dopamine, octopamine — splitting train and test by whole neuron.

Per-synapse accuracy was 87% on FAFB (4 nm lateral, manually placed markers, 211,564 synapses from 3,025 neurons) and 78% on the hemibrain (8 nm lateral, automatically predicted presynapses, 840,535 synapses from 5,902 neurons). Majority vote over neurons with more than 30 test presynapses raised this to 94% and 91% respectively, which is the number that matters, since a neuron releases one transmitter in the usual case and the per-synapse classifier is a weak learner aggregated over hundreds of sites.

The per-class picture is uneven, and it is the part worth carrying forward. At cell-type level on FAFB-FlyWire and the hemibrain: GABA 96%/97%, glutamate 91%/95%, acetylcholine 91%/91%, dopamine 90%/85%, octopamine 85%/100%, **serotonin 33%/38%**. Characteristic failures are glutamate confused for GABA (the commonest error, worse on the hemibrain), antennal lobe and sensory neurons predicted serotonergic rather than cholinergic, Kenyon cells predicted dopaminergic, and roughly 20 large neuropeptidergic neurons absorbed into the serotonin class. Histamine, tyramine, glycine and all neuropeptides are outside the label set and are therefore assigned to one of the six regardless.

Counterfactual CycleGAN images and attribution masks, verified against manual segmentation of 222 synapses, identify some of what the network uses: acetylcholinergic clefts are brighter than GABAergic and glutamatergic ones (p ≤ 0.0001), glutamatergic vesicles are larger than GABAergic (p ≤ 0.001), and glutamatergic T-bars are darker than cholinergic (p ≤ 0.001). These features do not account for the network's performance — a logistic regression on three of them reaches 0.52 balanced accuracy — so the model is using ultrastructural statistics that have not been named. For a reader building a signed circuit model, the usable rule is: trust GABA, glutamate and acetylcholine calls at cell-type level; treat serotonin predictions as a flag for manual review, not as a label; and do not assume a neuron releasing an unlisted transmitter will be marked as unknown, because it will not be.

## Morphological typing from embeddings

Cell typing in a reconstruction has to work from shape and context, since EM carries no molecular readout beyond ultrastructure. **SegCLR** (Dorkenwald, Li, Januszewski, Berger, Maitin-Shepard, Bodor, Collman, Schneider-Mizell, da Costa, Lichtman and Jain, *Nat. Methods* 2023) learns the representation self-supervisedly: a 3D ResNet-18 embeds ~4 × 4 × 4–5 µm local views masked to the segmented object at the view centre, producing a 64-dimensional vector, trained contrastively with positive pairs drawn from the same cell up to 150 µm apart along the skeleton and negatives from different cells. The positive-pair construction is the design decision that makes it work: invariance to position along an arbor is exactly the invariance a cell-type descriptor needs, and the segmentation supplies it for free.

Aggregating embeddings over a skeleton-path radius and fitting a linear classifier gives mean F1 of 0.957 on six human cortical classes at R = 10 µm and 0.967 on six mouse classes at R = 25 µm — but 0.832 at ten classes and 0.748 at thirteen. Accuracy degrades with taxonomic resolution, which is the general finding: coarse classes (excitatory, inhibitory, astrocyte, oligodendrocyte, microglia, vascular) are nearly solved, and subclass resolution is not. For subcompartment classification (axon, dendrite, soma, astrocyte process) a linear probe reached F1 0.997 (human) and 0.958 (mouse), matching a fully supervised ResNet-18's plateau with about 695 labels against 284,692 — a label-efficiency gain of roughly 400-fold, which is the practical reason to embed rather than train end-to-end for each new annotation task.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression


def aggregate_embeddings(node_emb, node_xyz_nm, skeleton_adj, radius_nm):
    """Mean embedding within a path radius of each node (SegCLR aggregation).

    node_emb:     (n_nodes, d) per-view embeddings indexed by skeleton node.
    node_xyz_nm:  (n_nodes, 3) node positions.
    skeleton_adj: {node: [neighbour, ...]} skeleton graph of one cell.
    radius_nm:    aggregation radius along the skeleton path, not Euclidean.

    The radius is the hyperparameter that sets how much morphological context
    a type call sees; 10-25 um is where reported F1 peaks, and larger radii
    begin to average over segmentation merge errors.
    """
    out = np.zeros_like(node_emb)
    for start in skeleton_adj:
        frontier, dist = [start], {start: 0.0}
        while frontier:
            u = frontier.pop()
            for v in skeleton_adj[u]:
                step = float(np.linalg.norm(node_xyz_nm[u] - node_xyz_nm[v]))
                d = dist[u] + step
                if d <= radius_nm and d < dist.get(v, np.inf):
                    dist[v] = d
                    frontier.append(v)
        idx = list(dist)
        out[start] = node_emb[idx].mean(axis=0)
    return out


def type_classifier(train_emb, train_labels, C=1.0):
    """Linear probe over frozen embeddings; the standard SegCLR readout."""
    clf = LogisticRegression(C=C, max_iter=2000, multi_class="multinomial")
    clf.fit(train_emb, train_labels)
    return clf
```

Connectome-scale typing combines morphology with connectivity: in FlyWire, more than 8,400 cell types were annotated over 114,209 neurons using morphology, neurotransmitter prediction and connectivity jointly. This introduces a circularity that has to be managed explicitly. If connectivity is a feature of the type assignment, then a subsequent claim that neurons of a type share connectivity is partly an artefact of the labelling. The defensible version holds out connectivity: type on morphology and transmitter, then measure connectivity stereotypy across individuals — which is possible in *Drosophila* now that several reconstructions of the same circuits exist, and is not yet possible in mammals.

## Transcriptomic typing, and the mismatch

The transcriptomic taxonomy is built from a different measurement and is far finer. For mouse, Yao, van Velthoven, Kunst, Zeng and colleagues (*Nature* 624:317–332, 2023) profiled ~7.0 million cells by scRNA-seq (~4.0 million passing QC) and ~4.3 million by MERFISH with a 500-gene panel, registered to the Allen Common Coordinate Framework v3, and defined a four-level hierarchy: 34 classes, 338 subclasses, 1,201 supertypes, 5,322 clusters.

The two taxonomies do not align. Thirteen morphological classes is where SegCLR's F1 falls to 0.748; the transcriptomic taxonomy has 5,322 leaves. Neither is wrong — they partition different measurements — but a claim that a connectome identifies "cell types" in the transcriptomic sense is not supported by the morphological classifier's accuracy.

The bridge is Patch-seq, which records electrophysiology, fills the cell for morphology and sequences its transcriptome. Gouwens, Sorensen, Murphy, Zeng and colleagues (*Cell* 183:935–953, 2020) applied it to cortical GABAergic neurons: 4,270 cells passing transcriptomic and electrophysiological QC, 517 with reconstructed morphology, 60 GABAergic t-types, and 28 **met-types** with congruent morphological, electrophysiological and transcriptomic properties. Their conclusion is the relevant one: correspondence between independently derived t-types and me-types is "mostly consistent but not strictly one-to-one". Most t-types associate with one met-type, and most met-types contain several t-types — a many-to-one relation, with regions where the variation is graded rather than discrete.

Three practical rules follow for anyone annotating a connectome. Morphological typing supports class and subclass statements, not cluster-level ones. A transcriptomic label transferred onto an EM-reconstructed neuron via met-type correspondence inherits that correspondence's ambiguity, and the ambiguity is largest exactly where the taxonomy is finest. And a cell-type-specific intervention designed against a transcriptomic cluster (Ch. 299) targets a population whose boundary in the connectome is not sharp, which bounds how specific the resulting manipulation can be, independent of how specific the regulatory element is.
