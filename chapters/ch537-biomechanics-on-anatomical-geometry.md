# Chapter 537 - Biomechanics on Anatomical Geometry

- [The chain from image to stress](#the-chain-from-image-to-stress)
- [Image to mesh](#image-to-mesh)
- [Material assignment from imaging](#material-assignment-from-imaging)
- [Mesh quality and grid convergence](#mesh-quality-and-grid-convergence)
- [Solving at micro-CT resolution](#solving-at-micro-ct-resolution)
- [Boundary and muscle loads](#boundary-and-muscle-loads)
- [The stress-free configuration](#the-stress-free-configuration)
- [Segmentation variability in the output](#segmentation-variability-in-the-output)
- [Learned surrogates](#learned-surrogates)
- [Long-range dependence in the stress field](#long-range-dependence-in-the-stress-field)
- [What a surrogate transfers](#what-a-surrogate-transfers)
- [Form-function inference](#form-function-inference)

## The chain from image to stress

A finite element prediction of stress in a bone or an organ rests on a chain of decisions, each of which moves the answer: the imaging resolution, the segmentation, the meshing, the material model and its calibration, the boundary conditions, and the reference configuration assumed to be stress-free. The usual presentation reports the last link and leaves the sensitivity of the result to the earlier ones unstated. The sections below give, where the sources quantify them, the size of each contribution, because a 4% shift from a segmentation parameter is the context in which a 6% improvement from a better solver should be read.

The chapter treats the forward problem: given a geometry, what are the stresses and strains. Remodelling, in which the geometry responds to those stresses, is Ch. 538, and inference of developmental parameters from form is Ch. 539.

## Image to mesh

Resolution sets the floor. Clinical quantitative CT cannot resolve the thin cortical shell of a small-animal long bone, and mitigating partial-volume effects requires at least two voxels across the structure's thickness, so micro-CT is a requirement rather than a refinement for such models (Martinez-Weissberg, Pazner and Yosibash, arXiv:2512.24401). Their New Zealand White rabbit femurs were scanned on a Nikon XT H 225 ST at 185 kV and 88 µA, one at 40 µm and one at 20 µm; raising the resolution shrank the detector field of view, so the 20 µm specimen needed two overlapping scanning windows aligned by the known stage positions.

Segmentation (Ch. 527) is where the geometry is decided, and the paper is explicit that no uniform standard exists and that global thresholding, though popular, "can lead to inaccurate representation of structural details". They used the MIA clustering algorithm, which classifies each voxel from the grey values of its local neighbourhood, with three clusters and a local grid set slightly larger than the largest trabecular thickness to be resolved — 15 voxels at 40 µm and 25 at 20 µm, chosen against a measured average trabecular size of 0.4 mm.

Two meshing routes follow. Voxel meshing converts each bone voxel directly into a linear eight-node hexahedron, which removes every meshing decision at the cost of a staircased surface and an enormous element count: 251,302,209 elements and 811,375,038 degrees of freedom for the 20 µm femur, 39,325,803 and 132,619,929 at 40 µm. Template or atlas meshing instead fits a fixed topology to each subject, as in the 3D-DXA pipeline below, which gives every subject the same mesh connectivity and therefore vertex correspondence across a cohort (Ch. 526) — at the cost that the model can only represent anatomy the template can reach.

## Material assignment from imaging

Bone stiffness is usually assigned from image intensity through a density-to-modulus relation, so the material field is a derived image channel rather than a measurement. In the hip-fracture cohort of Sikha O K, Moslemi and colleagues, 3D-Shaper reconstructs a subject-specific three-dimensional proximal femur from a standard hip DXA scan by registering a statistical shape and appearance model, built on a quantitative CT database, to the two-dimensional image, recovering both cortical and trabecular compartments; each element then carries its mineral density and a Young's modulus derived from that density, together with a cortical/trabecular label (arXiv:2611.24274).

Soft tissue is harder, because the constitutive form matters as much as its parameters, and neither is measurable in vivo. Knee models assign isotropic or transversely isotropic Mooney–Rivlin hyperelasticity to cartilage, ligaments and menisci and carry ligament pretension explicitly (Pan, Zuo and Luo, arXiv:2603.21020); a breast model uses a neo-Hookean solid at μ = 953.96 Pa and κ = 47,379.90 Pa, equivalent to a Young's modulus near 2,843 Pa and a Poisson's ratio of about 0.49 — reduced to 0.48 for numerical stability of the forward solve (Bae, Hu, Buganza Tepole and Gomez, arXiv:2609.18109).

Calibration against measurement is rarer than assignment, and when it is done the correction is not small. Coupling the 40 µm rabbit femur model to digital image correlation at two regions of interest under a 39 N load, with 3,478 of 4,280 and 2,428 of 2,602 points matched after rigid registration, gave an almost perfect linear correlation at a slope of 0.47: the measured displacements were 47% of those the model predicted at an assumed 10 GPa, implying an effective micron-scale Young's modulus about 2.1 times larger, near 21 GPa. A factor of two in the assumed modulus is the scale of error that an uncalibrated assignment carries.

## Mesh quality and grid convergence

Two checks precede any interpretation of a stress field. The first is element quality: a skewed or inverted element produces local stresses that are artefacts of the discretization. The scaled Jacobian is the standard screen, and it is blind to a thin element whose edges remain orthogonal, so aspect ratio must be reported beside it. Voxel meshes are exempt from the first check and fail the second nowhere, which is part of their appeal.

The second is grid convergence: the quantity of interest must be shown to be approaching a limit as the mesh is refined, and the remaining discretization error bounded. The following computes both.

```python
import numpy as np

_HEX_CORNERS = [(1, 3, 4), (2, 0, 5), (3, 1, 6), (0, 2, 7),
                (7, 5, 0), (4, 6, 1), (5, 7, 2), (6, 4, 3)]
_HEX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6),
              (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]

def scaled_jacobian_hex(nodes):
    """Minimum scaled Jacobian of an 8-node hexahedron, nodes in VTK order.

    At each corner the three edge vectors to its neighbours form a parallelepiped;
    the scaled Jacobian is their triple product divided by the product of their
    lengths, so a cube gives 1.0 and a degenerate or inverted element gives <= 0.
    Solvers typically reject elements below about 0.2.
    """
    nodes = np.asarray(nodes, dtype=float)
    worst = np.inf
    for i, (a, b, c) in enumerate(_HEX_CORNERS):
        e = nodes[[a, b, c]] - nodes[i]
        n = np.linalg.norm(e, axis=1)
        if np.any(n == 0):
            return 0.0
        worst = min(worst, float(np.linalg.det(e) / np.prod(n)))
    return worst

def aspect_ratio_hex(nodes):
    """Longest edge over shortest edge. The scaled Jacobian measures skew and
    inversion and is blind to a thin element whose edges stay orthogonal, so a
    quality screen needs both numbers."""
    nodes = np.asarray(nodes, dtype=float)
    lengths = np.array([np.linalg.norm(nodes[a] - nodes[b]) for a, b in _HEX_EDGES])
    return float(lengths.max() / lengths.min()) if lengths.min() > 0 else np.inf

def mesh_quality_report(elements, min_jacobian=0.2, max_aspect=10.0):
    q = np.array([scaled_jacobian_hex(e) for e in elements])
    a = np.array([aspect_ratio_hex(e) for e in elements])
    return {"min_jacobian": float(q.min()), "max_aspect": float(a.max()),
            "n_skewed": int((q < min_jacobian).sum()),
            "n_inverted": int((q <= 0).sum()),
            "n_thin": int((a > max_aspect).sum())}

def grid_convergence_index(h, phi, safety=1.25):
    """Observed order of convergence and GCI on the finest of three nested grids.

    h is the representative cell size for the coarse, medium and fine grids in
    that order, phi the scalar quantity of interest on each. The observed order p
    solves the standard Roache relation; GCI bounds the remaining discretization
    error on the fine grid. A p far from the scheme's formal order means the grids
    are not in the asymptotic range and the extrapolation does not apply.
    """
    h3, h2, h1 = map(float, h)
    p3, p2, p1 = map(float, phi)
    r21, r32 = h2 / h1, h3 / h2
    e21, e32 = p1 - p2, p2 - p3
    s = np.sign(e32 / e21) if e21 != 0 else 1.0
    p = 2.0
    for _ in range(200):
        q = np.log((r21 ** p - s) / (r32 ** p - s))
        p = abs(np.log(abs(e32 / e21)) + q) / np.log(r21)
    extrap = (r21 ** p * p1 - p2) / (r21 ** p - 1.0)
    gci = safety * abs(e21 / p1) / (r21 ** p - 1.0)
    return {"order": float(p), "extrapolated": float(extrap), "gci_fine": float(gci)}

cube = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                 [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float)
shear = cube.copy(); shear[4:, 0] += 1.4
flat = cube.copy(); flat[4:, 2] = 0.03
print("voxel hex      ", round(scaled_jacobian_hex(cube), 3))
print("sheared hex    ", round(scaled_jacobian_hex(shear), 3))
print("near-flat hex  ", round(scaled_jacobian_hex(flat), 3),
      " aspect", round(aspect_ratio_hex(flat), 1))
print("report         ", mesh_quality_report([cube, shear, flat]))

h = [80.0, 40.0, 20.0]
phi = [11.40 + 0.0025 * x ** 2 for x in h]
print("convergence    ", {k: round(v, 4) for k, v in
                          grid_convergence_index(h, phi).items()})
```

The near-flat element returns a scaled Jacobian of 1.0 with an aspect ratio of 33.3, which is the reason the two screens are run together. On a synthetic quantity converging at second order over an 80/40/20 µm sequence, the routine recovers an observed order of 2.0, extrapolates to 11.40, and bounds the remaining error on the fine grid at 10.1% — against a true error of 8.1%, which is what a conservative index is for.

The resolution study on the rabbit femur is the empirical version of the same question. Coarsening from 20 µm to 40 µm preserved boundary displacements and principal strains with under 1% slope bias, −0.2% for the maximum principal strain and −0.1% for the minimum. At 80 µm the slope bias on the maximum principal strain reached −1.5% with the coefficient of determination falling to 0.910, and on the minimum strain to 0.932: the global response survives, the local strain field scatters. Their conclusion is that 40 µm suffices for boundary displacements and principal strains in this bone while 80 µm remains suitable only for global behaviour.

## Solving at micro-CT resolution

A model with 811 million degrees of freedom is beyond a conventional solver, and the two available formulations trade memory against time in opposite directions. Full assembly of the global stiffness matrix solved the 20 µm femur in 245.4 minutes and 840 iterations using 2,818 GB; the element-by-element formulation, which never forms the global matrix, used 692 GB but took 399.0 minutes and 2,218 iterations. At 40 µm the same trade ran 499 GB and 11.4 minutes against 159 GB and 17.5 minutes. The paper's headline is that the 811-million-degree-of-freedom model was solved with 192 MPI processes and 700 GB of memory in under five hours.

The two formulations were shown to agree rather than assumed to. Boundary displacement magnitudes and both principal strains regressed with unit slope, intercepts on the order of 10⁻¹⁰, and coefficients of determination of 1.00 across roughly 40 million paired points at 20 µm and 10 million at 40 µm. Verification against a commercial solver used a coarsened 80 µm model of 3,593,570 hexahedra and 4,646,535 nodes under a 91.4 N load: displacements agreed exactly, principal strains differed by about 2%, which the authors attribute to the two codes using different algorithms to recover a discontinuous strain field at the nodes.

A matrix-free voxel-based multigrid solver exploits the fact that every element is an identical cube. On a reduced 72,070-element femur refined three times to 1.19 × 10⁸ degrees of freedom, assembly fell from about 298 s to 3.5 × 10⁻⁴ s because only one element matrix need be formed, multigrid setup was 4.5 times faster, the conjugate-gradient solve 1.7 times faster, and peak memory 3.4 times lower at 105.4 GB against 354.6 GB. The stated caveat is that under mixed or traction boundary conditions the voxel-based coarsening converges less well, which is left to future work — and traction boundary conditions are what anatomical loading usually requires.

## Boundary and muscle loads

The loading case is a model of a physiological event, and its construction is where biomechanical judgement enters. A sideways fall on the hip is represented as a concentrated force derived from body mass and the stiffness of the soft tissue over the trochanter, applied to a reference node rigidly coupled to 316 nodes on the medial femoral head so that the resultant is distributed without altering its magnitude; the greater trochanter is constrained along the medio-lateral axis only, to represent sliding contact with the ground, and the distal shaft is fixed in all translations. The analysis is a static general step with geometric nonlinearity enabled.

In joint mechanics the loads come from an upstream musculoskeletal model rather than from a formula. Knee contact stresses during a 90° change-of-direction manoeuvre were generated by recording nine male soccer players with a 200 Hz motion-capture system and a 1000 Hz force platform, filtering at 10 Hz, solving inverse kinematics and joint reaction forces in a three-degree-of-freedom knee implemented in OpenSim, and prescribing the resulting kinematics as constraints while applying the reaction forces to a reference node at the distal femur. Every stage of that chain carries its own error, and the finite element step inherits all of it.

Zero-displacement boundaries are often anatomical rather than geometric. In the breast model the sternum and pectoralis major were segmented in 3D Slicer, rigidly registered to the breast mesh, and used to divide free tissue from tissue treated as rigid, with all nodes beyond that surface constrained — a constraint applied to a subset of the interior, not to a boundary in the mesh's sense.

## The stress-free configuration

An image shows a loaded, prestressed organ, not a stress-free one. Gravity and contact deform compliant tissue, and growth and remodelling generate residual stress (Ch. 538), so treating an imaged geometry as the reference configuration biases predicted deformation, strain and any material parameter fitted through it; in myocardial modelling, stiffness estimated from a partially loaded configuration systematically overestimates the material properties. Elastography does not resolve this, because it returns a linearized stiffness at the current deformation state.

The common fix of applying gravity in the opposite direction is wrong in principle: reversing the load is not the mathematical inverse of a hyperelastic deformation. Bae and colleagues instead formulate four configurations — an arbitrary reference domain, the unknown unloaded configuration, the predicted loaded configuration, and the observed one — and recast the weak form so that stresses are computed from the intermediate stress-free configuration while the reference domain stays fixed. Implemented in JAX-FEM, the formulation is differentiable end to end, giving exact gradients with respect to both the unloaded nodal coordinates and the material parameters, so geometry and constitutive law are optimized jointly without a problem-specific inverse solver or an explicitly assembled sensitivity matrix. Earlier joint-identification work was restricted to simple geometries parameterized by hundreds of nodes; here thousands of free nodal coordinates are optimized directly.

Three identifiability findings transfer directly to Ch. 539. Loading diversity matters more than loading magnitude: observations combining complementary deformation modes converge faster than repeated observations of one mode. Additional observed configurations help even in the same loading direction. And the result is comparatively insensitive to the initial material guess. The coupling is the difficulty — an error in the unloaded geometry can partially compensate an error in the material properties when only loaded configurations are observed — and with a tumour region ten times stiffer than the surrounding tissue, a loss weighting that leaned heavily on the deformation-gradient term produced an oscillatory plateau that never met the convergence criterion. On a patient-specific breast geometry of 21,147 tetrahedra, the reconstructed unloaded configurations reached normalized shape reconstruction errors of 3.90 × 10⁻⁶ to 7.13 × 10⁻⁶ against the known synthetic ground truth. Both observed configurations in that study were generated synthetically, because acquiring prone and supine geometries from the same patient is not standard clinical workflow, and the heterogeneous regions were assumed known.

## Segmentation variability in the output

The question is how much of the output variance the segmentation contributes, and it is answerable in two ways. Within one pipeline, the MIA local grid size — a user-chosen parameter, set to 5, 15 or 25 voxels — changed the element count only slightly, from 36.7 to 37.6 million, and the displacement magnitudes regressed against the reference grid at slopes of 0.974 and 0.984 with coefficients of determination of 1.000, but the authors conclude that this single parameter "can influence the global mechanical response by approximately 4% and should therefore be carefully selected in resolution-dependent studies".

Across operators, the comparison is between automated and human segmentation carried through to simulation. An attention-augmented 3D U-Net trained in MONAI on 47 adult zebrafish, with a Tversky loss and the best of twenty trained models reported, reached Dice 0.98 and a normalized Hausdorff score of 0.99 against the reference, which the authors state outperforms the intra-operator variation in one annotator's repeated segmentations; comparing simulated strain and stress distributions on a jaw segmented by three annotators, the lowest Kolmogorov–Smirnov statistic against the reference was the automated model's for both fields, and by Wasserstein distance its displacement field diverged less from the reference annotator's than one human annotator's model did (bioRxiv 10.1101/2025.11.06.686240, preprint). Two cautions are the paper's own: the reference annotator also produced the training labels, and only one jaw was used for the operator comparison. Its material assumptions are homogeneous and isotropic under static loading with no soft-tissue constraint or muscle wrapping, and its Methods and Discussion give different values for Poisson's ratio, 0.3 and 0.35, so the figure used in the reported simulations cannot be settled from the text. Thin structures such as the retro-articular process remain poorly delineated, and the authors note that training is not deterministic, so a retrained model performs differently.

## Learned surrogates

The computational cost is what motivates surrogates, and the cost is real: 51 minutes per patient for the proximal-femur fall simulation. The surrogate predicts, for every element, all six independent Cauchy stress components at the element centroid, which preserves directional information and allows von Mises or principal stresses to be derived afterwards without rerunning the simulation.

The representation is a graph whose nodes are elements and whose edges join face-sharing elements, matching the finite element formulation itself: 126,800 nodes and 375,240 edges per femur, average degree 5.92 ± 0.28 ranging from 4 at the boundary to 6 in the interior, a single connected component, and 99.995% sparsity. Node features are the element centroid coordinates, its mineral density, the derived Young's modulus, a cortical/trabecular label, an anatomical site label and a boundary-condition label. Three hops reach 42.47 elements on average.

The hybrid GCN–SAGE–Residual architecture, six layers at 256 hidden channels, reached a coefficient of determination of 0.8022 and mean absolute error of 2.879 MPa, against 0.7558 and 3.131 MPa for the best single-operator graph network and 0.6835 for graph attention, which the authors attribute to the hexahedral mesh being dense and nearly uniform so that there is little for attention to learn. The ablation is the informative part: adding residual connections to GraphSAGE made it *worse*, 0.7140 against 0.7294, and combining the two aggregation operators without residual connections gave 0.7507, below both single operators at the same width. The components are not independently beneficial.

The comparison that disciplines the whole exercise is against a non-graph baseline. Gradient boosting reached 0.7626 with a mean absolute error of 3.246 MPa, and the paper states the consequence plainly: "the benefit of graph-structured learning over well-tuned tabular models is real but limited, and should be interpreted accordingly rather than as a categorical advantage of GNNs over classical ML."

## Long-range dependence in the stress field

Contact stress in a joint is nonlocal: a local state depends on global geometric constraints, distal loading, inter-tissue contact and load-transfer pathways. Two mechanisms address this — progressive diffusion along the mesh topology, and token-mediated global routing with weak topological constraint — and Pan and colleagues compared five architectures spanning both under a grouped three-fold cross-subject split.

The hybrid, which diffuses along the topology and then routes globally, was significantly best on full-field error at RMSE 0.044 ± 0.005 against 0.055 ± 0.008 for standard message passing, and significantly best on the overlap of high-risk regions above the 95th stress percentile. Three negative results carry more design information. Routing alone was worse than message passing alone, at 0.059 ± 0.007. Adding a topological bias to the attention weights did not rescue it — the topology-biased router was worst of the five at 0.061 ± 0.006 — so modulating attention by graph distance is not a substitute for stepwise propagation. And hierarchical coarse-scale propagation did not beat standard message passing, at 0.058 ± 0.006, which the authors read as coarse-scale aggregation compromising the fidelity of local geometric and contact information even as it widens the receptive field.

Peak stress and full-field error behave differently. On relative error of the peak stress every pairwise difference between the five models was significant, whereas on the 95th-percentile stress neither the overall test nor the post hoc comparisons reached significance. Peak reconstruction is where architecture shows, which matters because peak-shaving — systematic underprediction of extremes — is the characteristic failure of deep surrogates and the extremes are the clinically relevant quantity.

## What a surrogate transfers

A reported speedup names the stage it measures. The femoral surrogate runs in 181.24 ms per patient, comprising 78.74 ± 5.67 ms of preprocessing, 4.05 ± 1.35 ms of host-to-device transfer and 98.45 ± 2.06 ms of inference at 2.43 GB peak memory, which is 16,884 times faster than the 51-minute simulation. The paper then withdraws the clinical reading of that number: "This measures only GNN inference. The full clinical pipeline, including 3D reconstruction, mesh generation, and material-property assignment, has not yet been timed and would be needed before claiming routine clinical use."

What transfers is narrower than the accuracy suggests, in three respects the authors state. Because every subject shares a fixed atlas-based mesh topology, generalization is "to unseen patient geometries within this topology, not to unseen graph structures". Because the fall force is derived from mass and height but never supplied as an input — and appending height, weight and age to the element features *reduced* accuracy to 0.7758, those variables being redundant with the geometry and density already present — the surrogate learns the stress response at the cohort's characteristic load level and would need explicit load conditioning and retraining to transfer to different load magnitudes, directions or dynamics. And the hotspot-detection score of 0.8368 measures agreement with finite-element stress percentiles, not fracture outcomes.

The evidence that the accuracy itself is stable is worth separating from the evidence that it means something. Bootstrapping over the 20 held-out patients across 2,000 resamples gave a coefficient of determination of 0.80 with a 95% interval of 0.75 to 0.85 and a standard deviation of 0.026, and performance held across the fracture and control subgroups at 0.797 and 0.815. Splitting the data by patient rather than by element is what makes that interval meaningful: element-level splitting would place data from the same patient in both training and test sets.

## Form-function inference

The reason to put mechanics on anatomical geometry at all is to learn which features of form matter functionally. Two routes exist. The first is counterfactual editing: generate or inpaint an altered anatomy (Ch. 536), simulate it, and attribute the difference to the edit. The second is association across a cohort, which connects back to Part LXVII — the hip-shape modes that Ch. 532 reports as causal for fracture by Mendelian randomization are the same geometric quantities a fall simulation acts on, and a simulated strength index is a candidate phenotype for the analyses of Ch. 531.

Both routes depend on the chain's error budget. A segmentation parameter contributes about 4%, a voxel-size change from 20 to 40 µm under 1% on principal strains and more at 80 µm, a solver verification discrepancy about 2%, a surrogate's residual around 20% of variance unexplained, and an uncalibrated modulus a factor near two. The measurement-validation machinery of Ch. 529 bounds the first of these; the last is bounded only by an experiment on the tissue itself.
