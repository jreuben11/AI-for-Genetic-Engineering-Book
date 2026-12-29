# Chapter 518 - Landmark-Free Shape Representations

- [Surfaces as measures](#surfaces-as-measures)
- [Deformation parameters as a shape descriptor](#deformation-parameters-as-a-shape-descriptor)
- [Point clouds](#point-clouds)
- [Implicit fields](#implicit-fields)
- [Spectral descriptors](#spectral-descriptors)
- [Functional maps](#functional-maps)
- [Choosing](#choosing)

Landmarks carry correspondence by definition, and their cost is that someone must place them and that most of a smooth surface receives none (Ch. 516). A segmented organ arrives as a mesh or a voxel mask with no labels, tessellated differently in every specimen. The representations in this chapter compare such objects directly. They differ in how they treat correspondence: some never establish it, some infer it, and some hide it inside a network.

| Representation | Correspondence | Averages | Topology change | Discards |
|---|---|---|---|---|
| Point cloud | None, or by nearest point | Not directly | Tolerated | Connectivity, orientation |
| Mesh with shared vertices | Exact | Vertexwise | Not allowed | Nothing on the surface |
| Current, varifold, normal cycle | None needed for the distance | In the dual space, not as a surface | Tolerated | Detail below the kernel width |
| Deformation of a template | Through the template | As deformations | Not allowed | What the kernel cannot express |
| Signed distance or occupancy field | None | As fields, with artefacts | Natural | Surface parametrization |
| Spectral descriptors | None | As vectors | Sensitive | Extrinsic pose |
| Functional map | Soft, in a spectral basis | Through a limit shape | Sensitive | High frequencies |

## Surfaces as measures

Two meshes with different vertices cannot be subtracted. They can both be integrated against the same test functions, and their difference is the largest discrepancy over a class of such functions. Choosing the class as the unit ball of a reproducing-kernel Hilbert space makes the supremum a closed-form double sum over triangles.

Represent a mesh by the centre $x_i$, unit normal $n_i$ and area $a_i$ of each triangle. The general inner product is

$$\langle S, S'\rangle = \sum_{i}\sum_{j} k_\sigma(x_i,x'_j)\;\gamma(n_i\cdot n'_j)\;a_i a'_j,\qquad d(S,S')^2=\langle S,S\rangle-2\langle S,S'\rangle+\langle S',S'\rangle$$

with $k_\sigma$ a Gaussian or Cauchy kernel on position. The function $\gamma$ on normals selects the representation (Kaltenmark, Charlier and Charon, *CVPR* 2017).

- **$\gamma(u)=u$: currents** (Vaillant and Glaunès, *IPMI* 2005). Linear in the normal, so opposite normals cancel. Noise spikes and thin folds contribute almost nothing, which makes the metric robust and also blind to thin anatomy such as a scapular blade or an orbital wall, whose two faces annihilate each other.
- **$\gamma(u)=u^2$: unoriented varifolds.** Flipping a normal changes nothing. No consistent orientation is required, which suits badly segmented surfaces, and nothing cancels (Charon and Trouvé, *SIAM J. Imaging Sci.* 2013). Inside and outside become indistinguishable.
- **$\gamma(u)=e^{2u/\sigma_s^2}$: oriented varifolds.** Orientation matters and cancellation is avoided. More sensitive to noise than currents.
- **$\gamma(u)=1$:** surface measure alone, equivalent to a kernel distance between area-weighted point clouds.

**Normal cycles** extend the idea to the unit normal bundle, which encodes curvature, so sharp ridges and free boundaries contribute explicitly (Roussillon and Glaunès, *SIAM J. Imaging Sci.* 2016).

```python
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

def elements(V, F):
    """Triangle centres, unit normals and areas; differentiable in V."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    N = 0.5 * jnp.cross(b - a, c - a)
    area = jnp.linalg.norm(N, axis=1)
    return (a + b + c) / 3, N / area[:, None], area

GAMMA = {"current": lambda u: u, "varifold": lambda u: u ** 2,
         "oriented": lambda u: jnp.exp(2 * u / 0.5 ** 2 - 2 / 0.5 ** 2)}

def inner(S, T, sigma, kind):
    (x, n, a), (y, m, b) = S, T
    d2 = ((x[:, None] - y[None]) ** 2).sum(-1)
    return a @ (jnp.exp(-d2 / sigma ** 2) * GAMMA[kind](n @ m.T)) @ b

def dist2(V, F, W, G, sigma=0.4, kind="varifold"):
    S, T = elements(V, F), elements(W, G)
    return (inner(S, S, sigma, kind) - 2 * inner(S, T, sigma, kind)
            + inner(T, T, sigma, kind))

def icosphere(level):
    t = (1 + 5 ** 0.5) / 2
    V = np.array([[-1,t,0],[1,t,0],[-1,-t,0],[1,-t,0],[0,-1,t],[0,1,t],
                  [0,-1,-t],[0,1,-t],[t,0,-1],[t,0,1],[-t,0,-1],[-t,0,1]], float)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    F = np.array([[0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],[1,5,9],[5,11,4],
                  [11,10,2],[10,7,6],[7,1,8],[3,9,4],[3,4,2],[3,2,6],[3,6,8],
                  [3,8,9],[4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1]])
    for _ in range(level):
        E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
        E, inv = np.unique(E, axis=0, return_inverse=True)
        a, b, c = len(V) + inv.reshape(3, -1)
        V = np.concatenate([V, V[E].mean(1)])
        F = np.concatenate([np.stack(x, 1) for x in
                            ((F[:, 0], a, c), (F[:, 1], b, a), (F[:, 2], c, b), (a, b, c))])
        V /= np.linalg.norm(V, axis=1, keepdims=True)
    return V, F

V3, F3 = icosphere(3); V2, F2 = icosphere(2)
flip = F3[:, ::-1]                                       # inside-out copy
plate = V3 * np.array([1.0, 1.0, 0.02])                  # thin blade, two faces
for kind in GAMMA:
    sq = lambda V, F: inner(elements(V, F), elements(V, F), 0.4, kind)
    rel = lambda A, B: float(dist2(*A, *B, kind=kind) / sq(V3, F3))
    print("%-9s remeshed %.4f  inside-out %.2f  blade energy per area^2 %.4f" % (
        kind, rel((V3, F3), (V2, F2)), rel((V3, F3), (V3, flip)),
        float(sq(plate, F3) / elements(plate, F3)[2].sum() ** 2)))

g = jax.grad(dist2)(jnp.asarray(V2 * 1.1), F2, jnp.asarray(V3), F3)
print("gradient of the varifold distance:", g.shape, bool(jnp.isfinite(g).all()))
```

The output shows the trade. All three metrics are nearly indifferent to remeshing. An inside-out sphere is at a large distance under currents and oriented varifolds and at zero distance under unoriented ones. The thin blade has almost no energy as a current.

Because the distance is differentiable in the vertices, it serves as the data term of a registration (Ch. 523, Ch. 526). Its scale $\sigma$ fixes what counts as a difference: features much smaller than $\sigma$ are averaged out, and pieces further apart than a few $\sigma$ do not interact, leaving no gradient to bring them together. Optimization therefore runs from coarse to fine. The double sum costs $O(NM)$ and is evaluated without storing the matrix, on a GPU through KeOps (Charlier et al., *JMLR* 2021), which handles full-resolution anatomical meshes.

## Deformation parameters as a shape descriptor

A distance alone gives a dissimilarity matrix. To obtain coordinates, register a template to every specimen by diffeomorphisms driven by a measure-type data term, and use the deformation parameters: momentum vectors at a fixed set of control points, shared by all specimens (Durrleman et al., *NeuroImage* 2014; implemented in Deformetrica). Each specimen becomes a vector of the same length, on which PCA and regression operate as on landmarks, and the control points have positions but no anatomical identity.

Two evaluations bound what this delivers.

*Within a species.* Toussaint et al. (*Development* 2021) applied the approach to skulls of the Dp1Tyb mouse model of Down syndrome, with 8 mutants and 8 wild types after exclusions, against 68 cranial and 17 mandibular landmarks. Both methods found the size reduction and brachycephaly. The landmark-free maps additionally localized changes in the mid-snout, palate and posterior mandible, where no landmarks had been placed. In 95 to 98 Diversity Outbred skulls the overall correlation between landmark-based and landmark-free shape variation was only 0.54 to 0.67, so the two do not measure the same thing even where they agree on the group contrast.

*Across mammals.* Mulqueeney, Ezard and Goswami (*BMC Ecol. Evol.* 2025) compared it with 754 landmarks and semilandmarks on skulls of 322 placental species. The first obstacle was the data, not the method: mixing open surfaces from CT with closed surfaces from surface scanners produced a spurious separation along the first component. Rebuilding every mesh as a watertight Poisson surface raised the mean Mantel correlation with landmarks from 0.285 to 0.619. After that, more control points moved results away from the landmark analysis: phylogenetic signal was 0.494 for landmarks and 0.477, 0.405 and 0.303 for kernels of 40, 20 and 10 mm. Finer deformation captures more geometry, and the added geometry carries less phylogenetic structure.

Two practices follow. Surface provenance has to be harmonized before anything else. And kernel width is an analysis parameter whose effect on the conclusion must be reported, not a resolution to be maximized.

## Point clouds

The least processed representation is a set of points sampled from the surface. Networks consume it directly, and distances such as Chamfer (mean nearest-neighbour distance in both directions) and earth mover's are cheap. As a phenotype it is weak. Chamfer distance measures proximity, not correspondence, so sliding material along the surface is invisible, and it depends on sampling density. Correspondence-learning networks trained on point clouds output ordered points that behave as learned semilandmarks. Their ordering is self-supervised, and it should be tested against manual landmarks, not against reconstruction error, for the reason given in Ch. 516.

## Implicit fields

A **signed distance function (SDF)** $f(x)$ gives the distance from $x$ to the surface, negative inside. The surface is the zero level set, $\lVert\nabla f\rVert=1$ almost everywhere, normals are $\nabla f$, and mean curvature follows from its divergence. **Occupancy** replaces the distance by an inside probability. Both can be stored as grids or as networks: DeepSDF trains a decoder $f_\theta(x,z)$ in which each shape is a latent code $z$, fitted by optimization at test time (Park et al., *CVPR* 2019).

The advantages are real. Resolution is continuous, topology is unconstrained, an observation can be partial, and a code of a few hundred numbers replaces a mesh. For morphometrics three properties are liabilities.

**Fields do not average like forms.** The mean of two SDFs is not the SDF of a mean shape. When a structure is displaced between specimens by more than its thickness, averaging erases it.

```python
ax = np.linspace(-2, 2, 81)
P = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1)
sphere = lambda x: np.linalg.norm(P - np.array([x, 0, 0]), axis=-1) - 0.5
volume = lambda f: (f < 0).mean() * 4 ** 3
for gap in (0.0, 0.3, 0.6, 0.9, 1.2):
    mean_field = 0.5 * (sphere(-gap / 2) + sphere(gap / 2))
    print("displacement %.1f diameters: volume of averaged shape %.2f of the original"
          % (gap, volume(mean_field) / volume(sphere(0.0))))
```

Two spheres of equal size average to a smaller body, and to nothing once they are displaced by a full diameter. Latent codes hide this without removing it: interpolating between codes can pass through shapes with vanishing parts. Alignment before encoding is mandatory.

**There is no correspondence.** A field says where the surface is, not which point is which. Statistical questions about location need a second field that deforms a shared template, and the deformation is supervised only near the surface. Work on placental MRI describes interior correspondences as underconstrained in template-based implicit models, and adds volumetric regularization to reduce folding (arXiv:2603.16078). An implicit model with a learned deformation to a template is an orbit model (Ch. 514) with a weaker regularizer, and should be checked for folding in the same way (Ch. 529).

**The code is relative to its training set.** A latent coordinate has no meaning across models, and an unusual specimen is projected onto the learned manifold. Reconstruction error for the specimen itself must accompany its code, because the phenotypes of interest in genetics are often the unusual ones.

Whether the nonlinear decoder earns its complexity depends on the task. In a cardiac shape-completion benchmark with 383 registered CT cases, a closed-form conditional Gaussian on PCA coefficients had a mean vertex error of 3.72 mm, against 5.25 mm for a graph variational autoencoder (arXiv:2608.19932). The authors restrict the claim to registered shapes and to the models they tested, and implicit models were not among them. With a few hundred specimens in correspondence, a linear model is the baseline to beat (Ch. 473). Generative use of these models is the subject of Ch. 536.

## Spectral descriptors

The Laplace-Beltrami operator $\Delta_S$ generalizes the Laplacian to a surface. It depends only on distances measured along the surface, so its eigenvalues $\lambda_i$ and eigenfunctions $\phi_i$ are unchanged by rigid motion and nearly unchanged by bending. The eigenvalue sequence is a global descriptor ("shape-DNA"; Reuter, Wolter and Peinecke, *Comput.-Aided Des.* 2006), and the **heat kernel signature** $\sum_i e^{-\lambda_i t}\phi_i(x)^2$ is a local one, multiscale in $t$ (Sun, Ovsjanikov and Guibas, *Comput. Graph. Forum* 2009).

Invariance to bending is an advantage for soft or articulated structures and a defect for bone, where a change of curvature along a shaft is precisely the phenotype. The descriptors are also invariant to reflection, so they do not separate left from right. And distinct surfaces can share a spectrum, so equality of descriptors does not establish equality of shape.

## Functional maps

Ovsjanikov et al. (*ACM Trans. Graph.* 2012) replace the map between points by the map it induces between functions. A correspondence $T:N\to M$ pulls a function $f$ on $M$ back to $f\circ T$ on $N$. In truncated Laplace-Beltrami bases this linear operator is a small matrix $C$, with

$$C = \Phi_N^{\dagger}\,\Pi\,\Phi_M$$

where $\Pi$ is the point-to-point assignment and $\Phi_N^\dagger=\Phi_N^\top A_N$ uses the vertex areas. Known corresponding functions, such as descriptors or heat diffused from a few landmarks, give linear constraints on $C$; near-isometry makes $C$ close to diagonal; and an area-preserving map makes it orthogonal. Correspondence becomes least squares in a few hundred unknowns instead of a combinatorial matching.

```python
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree

def laplace_beltrami(V, F, k):
    """First k eigenpairs of the cotangent Laplacian with lumped areas A."""
    n = len(V); A = np.zeros(n); I, J, S = [], [], []
    area = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) / 2
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        i, j, l = F[:, a], F[:, b], F[:, c]
        u, v = V[i] - V[l], V[j] - V[l]
        cot = (u * v).sum(1) / np.linalg.norm(np.cross(u, v), axis=1)
        I += [i, j]; J += [j, i]; S += [cot / 2, cot / 2]
        np.add.at(A, i, area / 3)
    W = coo_matrix((np.concatenate(S), (np.concatenate(I), np.concatenate(J))), (n, n)).tocsr()
    L = diags(np.asarray(W.sum(1)).ravel()) - W
    lam, Phi = eigsh(L, k, M=diags(A), sigma=-1e-6)
    return lam, Phi, A

def functional_map(M, N, marks_M, marks_N, k0=15, k1=60, step=3):
    """Dense map N -> M from a few landmarks: heat diffused from each landmark
    constrains a small C, then spectral upsampling (ZoomOut) enlarges it."""
    (lM, PM, _), (lN, PN, AN) = laplace_beltrami(*M, k1), laplace_beltrami(*N, k1)
    t = np.geomspace(4 * np.log(10) / lM[k0 - 1], 4 * np.log(10) / lM[1], 8)
    heat = lambda lam, P, m: np.concatenate(
        [np.exp(-s * lam[:k0])[:, None] * P[m, :k0].T for s in t], 1)
    A, B = heat(lM, PM, marks_M), heat(lN, PN, marks_N)
    scale = np.linalg.norm(A, axis=0); A, B = A / scale, B / scale
    commute = 1e-3 * (lM[:k0][None] - lN[:k0][:, None]) ** 2 / lM[k0 - 1] ** 2
    C = np.stack([np.linalg.solve(A @ A.T + np.diag(commute[i]), A @ B[i]) for i in range(k0)])
    to_points = lambda C: cKDTree(PM[:, :len(C)] @ C.T).query(PN[:, :len(C)])[1]
    for k in range(k0, k1, step):
        T = to_points(C)
        C = PN[:, :k + step].T @ (AN[:, None] * PM[T][:, :k + step])
    return C, to_points(C)

x, y, z = V3.T
r = 1 + 0.35 * x ** 3 + 0.25 * y * z + 0.2 * z ** 2 * x      # no symmetry
M = V3 * r[:, None] * np.array([1.6, 1.0, 0.8])
th = 0.3 * M[:, 0]                                          # twist and stretch
N0 = np.stack([1.05 * M[:, 0], M[:, 1] * np.cos(th) - M[:, 2] * np.sin(th),
               M[:, 1] * np.sin(th) + M[:, 2] * np.cos(th)], 1)
perm = np.random.default_rng(0).permutation(len(M)); inv = np.argsort(perm)
marks = np.array([0, 3, 5, 8, 10, 11])
C, T = functional_map((M, F3), (N0[perm], inv[F3]), marks, inv[marks])
edge = np.linalg.norm(M[F3[:, 0]] - M[F3[:, 1]], axis=1).mean()
print("mean correspondence error: %.2f mesh edges over %d vertices, from %d landmarks"
      % (np.linalg.norm(M[T] - M[perm], axis=1).mean() / edge, len(M), len(marks)))
```

Six landmarks give a dense map accurate to less than one mesh edge. Deep variants learn the descriptors and keep the linear algebra as a differentiable layer.

In morphology, morphVQ (Thomas et al., *PLoS Comput. Biol.* 2023) learned descriptors without supervision on 102 hominoid cuboids and summarized shape by *latent shape space differences* derived from the maps, avoiding point coordinates altogether. Classification of genus by logistic regression reached 0.982, against 0.981 for 21 manual landmarks and 0.993 for 130 semilandmarks, so the automated descriptor matched the sparse manual scheme and did not exceed the dense one. The study still depended on a prior rigid alignment to avoid symmetric mismatches.

The limitation that matters for collections is partiality. When part of one surface is missing, the functional-map layer introduces an error that, under simplifying assumptions, grows in proportion to the missing area, and matching learned features directly does better on partial benchmarks (arXiv:2310.14692). Fossils, clipped scans and fused elements are all partial shapes.

## Choosing

- **One population, one structure, an existing landmark scheme.** Keep the landmarks and add anchored semilandmarks. A landmark-free method is worthwhile as a second reading, for regions the scheme does not cover.
- **Clean closed surfaces, constant topology, a question about location.** Template deformation with a varifold data term.
- **Inconsistent orientation or fragmented segmentations.** Unoriented varifolds, or repair the surfaces first, which is usually better.
- **Soft or articulated structures.** Spectral methods.
- **Variable topology or sparse observations, prediction as the goal.** Implicit fields, with alignment and per-specimen reconstruction error reported.

Homology is the question none of these methods answers. A landmark-free correspondence is the one that minimizes an energy, and it coincides with biological homology to the extent that the energy encodes it. Within a population the difference is small. Between distant taxa a deformation will match the largest process on one bone to the largest process on another whatever their origins, and it will do so smoothly.
