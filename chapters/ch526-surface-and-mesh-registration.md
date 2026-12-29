# Chapter 526 - Surface and Mesh Registration

- [Rigid alignment and iterative closest point](#rigid-alignment-and-iterative-closest-point)
- [Non-rigid point registration](#non-rigid-point-registration)
  - [Coherent point drift](#coherent-point-drift)
  - [Template fitting](#template-fitting)
  - [Distances that avoid correspondence](#distances-that-avoid-correspondence)
- [Spherical registration of the cortex](#spherical-registration-of-the-cortex)
- [Functional maps](#functional-maps)
- [What correspondence quality means](#what-correspondence-quality-means)
  - [Surface distance does not measure it](#surface-distance-does-not-measure-it)
  - [Measures that do](#measures-that-do)
- [Correspondence error as a confound](#correspondence-error-as-a-confound)
- [Choosing a method](#choosing-a-method)

A surface scan, a segmented bone and a reconstructed cortex are triangulated surfaces with no interior signal. Registering them means deciding which point on one surface corresponds to which point on another. Distance between surfaces can be driven to zero by any map that lands on the target, so the data determine the component of motion normal to the surface and say almost nothing about motion along it. Each method below is a different way of supplying the missing tangential information, and the quality of that choice sets the quality of every vertex-wise phenotype that follows.

## Rigid alignment and iterative closest point

Iterative closest point (ICP) alternates two steps: match each point to the nearest point on the target, then solve for the rigid motion that best aligns the matched pairs (Besl and McKay, *IEEE Trans. Pattern Anal. Mach. Intell.* 1992). With matches fixed the motion has a closed form, so each step reduces the cost and the algorithm converges, to a local minimum.

Three modifications are standard. Point-to-plane residuals, $(p_i - q_i) \cdot n_i$, let surfaces slide over one another during optimization and converge in far fewer iterations. Trimming discards the worst-matched fraction, which handles partial overlap. And pre-alignment by features or a rotation search supplies the starting pose.

```python
import numpy as np
from scipy.spatial import ConvexHull, cKDTree


def sphere_mesh(n):
    """Fibonacci points on the unit sphere with outward-oriented hull triangles."""
    k = np.arange(n) + 0.5
    z, a = 1 - 2 * k / n, np.pi * (1 + 5**0.5) * k
    v = np.stack([np.sqrt(1 - z**2) * np.cos(a), np.sqrt(1 - z**2) * np.sin(a), z], 1)
    f = ConvexHull(v).simplices
    inward = np.einsum("ij,ij->i", np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), v[f[:, 0]]) < 0
    f[inward] = f[inward][:, ::-1]
    return v, f


def vertex_normals(v, f):
    n = np.zeros_like(v)
    face = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for c in range(3):
        np.add.at(n, f[:, c], face)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def cranium(s):
    """Smooth asymmetric closed surface: elongated, with a snout and two bosses."""
    bump = lambda c, w: np.exp(-((s - np.array(c) / np.linalg.norm(c)) ** 2).sum(1) / (2 * w**2))[:, None]
    r = 1 + 0.55 * bump((1, 0, -.2), .35) + 0.18 * bump((.2, .8, .6), .25) + 0.18 * bump((.2, -.8, .6), .25)
    return s * r * np.array([1.25, .85, .8])


def icp(x, y, normals, iters=60, trim=0.8):
    """Rigid point-to-plane ICP of x onto y, keeping the closest `trim` fraction."""
    R, t, tree = np.eye(3), np.zeros(3), cKDTree(y)
    for _ in range(iters):
        p = x @ R.T + t
        d, j = tree.query(p)
        keep = d <= np.quantile(d, trim)
        p, q, n = p[keep], y[j[keep]], normals[j[keep]]
        A = np.hstack([np.cross(p, n), n])                       # small-angle linearization
        w = np.linalg.lstsq(A, ((q - p) * n).sum(1), rcond=None)[0]
        a = np.linalg.norm(w[:3])
        K = np.cross(np.eye(3), w[:3] / max(a, 1e-12))
        dR = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
        R, t = dR @ R, dR @ t + w[3:]
    return R, t


def coherent_point_drift(y, x, beta=0.5, lam=2.0, outlier=0.02, iters=60):
    """Non-rigid CPD: moves template y (m, 3) toward x (n, 3) by EM."""
    m, n = len(y), len(x)
    sq = lambda a, b: ((a[:, None] - b[None]) ** 2).sum(-1)
    G, W = np.exp(-sq(y, y) / (2 * beta**2)), np.zeros_like(y)
    s2 = sq(y, x).mean() / 3
    for _ in range(iters):
        t = y + G @ W
        P = np.exp(-sq(t, x) / (2 * s2))
        P /= P.sum(0) + (2 * np.pi * s2) ** 1.5 * outlier / (1 - outlier) * m / n
        mass = P.sum(1)
        W = np.linalg.solve(mass[:, None] * G + lam * s2 * np.eye(m), P @ x - mass[:, None] * y)
        t = y + G @ W
        s2 = max((P * sq(t, x)).sum() / (3 * mass.sum()), 1e-6)
    return t
```

```python
from scipy.spatial.transform import Rotation

rng = np.random.default_rng(0)
unit, faces = sphere_mesh(1500)
fixed = cranium(unit)
normals = vertex_normals(fixed, faces)
moving = cranium(sphere_mesh(1100)[0])                           # same surface, other vertices
for degrees in (30, 60, 90, 120, 150, 180):
    success = 0
    for _ in range(12):
        a = rng.normal(size=3)
        Q = Rotation.from_rotvec(np.deg2rad(degrees) * a / np.linalg.norm(a)).as_matrix()
        x = moving @ Q.T + 0.1 * rng.normal(size=3)
        R, t = icp(x, fixed, normals)
        success += np.linalg.norm(x @ R.T + t - moving, axis=1).mean() < 0.02
    print(f"start {degrees:3d} deg off: {success:2d}/12 recovered")
```

```text
start  30 deg off: 12/12 recovered
start  60 deg off: 12/12 recovered
start  90 deg off:  5/12 recovered
start 120 deg off:  0/12 recovered
start 150 deg off:  0/12 recovered
start 180 deg off:  0/12 recovered
```

ICP is reliable within its basin and useless outside it. Specimens scanned in arbitrary orientation need a global stage first: principal axes with all proper sign choices, a rotation grid refined from the best few starts, or matching of local shape descriptors with a consensus vote. Mirror images require a decision in advance. Left and right elements are reflected to a common side before alignment and the side is recorded, since a reflected bone can align with a deceptively small residual.

The similarity version also estimates a scale. Doing so removes size, which then has to be kept as a separate variable (Ch. 517).

## Non-rigid point registration

### Coherent point drift

Coherent point drift (CPD) treats the template vertices $y_m$ as centroids of a Gaussian mixture and the scan points $x_n$ as samples from it (Myronenko and Song, *IEEE Trans. Pattern Anal. Mach. Intell.* 2010). Hard nearest-neighbour matches become posterior probabilities:

$$
P_{mn} = \frac{\exp\bigl(-\lVert x_n - t_m \rVert^2 / 2\sigma^2\bigr)}
{\sum_k \exp\bigl(-\lVert x_n - t_k \rVert^2 / 2\sigma^2\bigr) + c}, \qquad
t = y + G w, \qquad G_{ij} = e^{-\lVert y_i - y_j \rVert^2 / 2\beta^2}
$$

The constant $c$ is a uniform component that absorbs outliers. The displacement lies in the reproducing-kernel space of $G$, and the M-step solves a linear system, $(\mathrm{diag}(P\mathbf{1})\, G + \lambda \sigma^2 I)\, w = P x - \mathrm{diag}(P\mathbf{1})\, y$. The variance $\sigma^2$ is re-estimated at every iteration and shrinks as the fit improves, which gives an automatic coarse-to-fine schedule.

Two parameters express the prior: $\beta$, the distance over which vertices move together, and $\lambda$, the stiffness. The displacement field is smooth but is not guaranteed to be invertible. The same kernel used as the velocity of a flow would give the landmark LDDMM of Ch. 523. The kernel matrix is dense in the number of template vertices, so meshes above a few thousand vertices need its low-rank approximation.

CPD is the deformable step in ALPACA and related landmark-transfer tools (Ch. 516). Its failure mode is a smooth, low-residual, anatomically wrong answer when the starting pose is poor. Porto et al. replaced the generic Gaussian prior by the covariance of a statistical shape model, so that deformation along directions of high population variance is cheap and along unobserved directions is expensive (bioRxiv 10.64898/2026.09.28.755222). Under severe misalignment the median landmark error fell from between 13 and 21% of specimen size to between 1 and 3%, on mouse skulls, primate molars and squamate vertebrae. For the vertebrae the low median concealed that 28% of specimens still failed badly, and a recovery stage reduced that to 4%. A median error reported alone hides the specimens that will drive a principal component.

### Template fitting

Fitting a template mesh to raw scans adds terms that use what a mesh provides and a point cloud lacks:

$$
E(t) = \sum_m w_m \bigl( (t_m - \pi(t_m)) \cdot n_{\pi(t_m)} \bigr)^2
+ \alpha \sum_{(i,j) \in \mathcal{E}} \lVert X_i - X_j \rVert_F^2
+ \beta \sum_{l} \lVert t_l - z_l \rVert^2
$$

where $\pi$ is the closest-point projection, $X_i$ a local affine transformation at vertex $i$, $\mathcal{E}$ the mesh edges and $z_l$ any landmarks. The weight $w_m$ is set to zero where the match crosses a hole, a boundary or an incompatible normal. Optimal-step non-rigid ICP lowers the stiffness $\alpha$ in stages, solving a sparse linear system at each (Amberg, Romdhani and Vetter, CVPR 2007). The output is every specimen re-meshed with the template's connectivity, so vertex $i$ is nominally the same place in all of them.

MeshMonk applies this approach to faces. On 41 facial images, 19 landmarks transferred through the dense mesh lay on average 1.26 mm from manual placements. Expressed as a standard deviation, disagreement was 0.53 mm between automatic and manual indications against 0.40 mm between two trained observers (White et al., *Sci. Rep.* 2019). Shape GWAS of the face rests on correspondence of this kind (Ch. 532).

### Distances that avoid correspondence

Currents and varifolds compare surfaces as measures, without assigning points (Ch. 518). Used as the data term of an LDDMM flow, they give a diffeomorphic match whose correspondence is a by-product of the deformation prior. They tolerate holes, differing resolution and inconsistent meshing. The kernel width in the data term is a resolution limit: features smaller than it are averaged away, and one that is too small makes shapes that do not yet overlap look equally distant, leaving no gradient.

## Spherical registration of the cortex

The cerebral cortex is a folded sheet, and points close together in the volume can be far apart along it. Surface-based registration unfolds the problem (Fischl et al., *Hum. Brain Mapp.* 1999):

1. Reconstruct the boundary between white and grey matter and correct its topology to that of a sphere.
2. Inflate it and map it to a sphere, minimizing distortion of distance along the surface.
3. Represent folding as scalar functions on the sphere, namely sulcal depth and curvature.
4. Move vertices over the sphere until the individual's folding pattern matches the atlas average, weighting each location by the inverse of its variance across the atlas population, with penalties on metric distortion and folding.
5. Resample thickness, area and labels to the common sphere.

The tangential information comes from folding. Sulcal depth aligns the primary folds well, and because the primary folds are consistent between people and the tertiary ones are not, alignment quality varies over the cortex in a fixed spatial pattern. Later methods change the optimizer, as with spherical demons (Yeo et al., *IEEE Trans. Med. Imaging* 2010), or the features. Multimodal surface matching adds myelin and functional maps, since functional areas do not follow folds everywhere (Robinson et al., *NeuroImage* 2014).

The method extends to any organ of spherical topology for which a meaningful scalar feature exists. A vertex count is a poor measure of area after registration, because the map stretches some regions and compresses others. Surface area and volume must be resampled with the Jacobian of the map so that totals are preserved, whereas thickness is interpolated as an ordinary function.

## Functional maps

Functional maps transfer functions instead of points and reduce correspondence to a small matrix in a spectral basis; Ch. 518 gives the construction and an implementation. As a registration method their advantage is independence from pose, since the Laplace–Beltrami eigenfunctions do not change when a structure bends. Their assumption is near-isometry, which holds for one animal in two postures and fails between species with different proportions. The output is a correspondence without a deformation: neighbouring points can map to separated places, and there is no Jacobian. Using a functional map to initialize a deformable fit combines the two.

## What correspondence quality means

### Surface distance does not measure it

The experiment below deforms a template by a known smooth field and samples the result at new points. The error at each fitted vertex is divided into a component across the surface and one along it.

```python
def smooth_field(rng, amplitude, width, k=12):
    """Random smooth displacement of space: k Gaussian bumps around the surface."""
    c, a = rng.normal(size=(2, k, 3))
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    return lambda p: amplitude * np.exp(-((p[:, None] - c) ** 2).sum(-1) / (2 * width**2)) @ a


u = smooth_field(rng, 0.12, 0.6)
template = cranium(sphere_mesh(300)[0])
truth = template + u(template)                                   # where each vertex belongs
unit, faces = sphere_mesh(6000)
surface = cranium(unit) + u(cranium(unit))
normals, tree = vertex_normals(surface, faces), cKDTree(surface)
scan = surface[rng.choice(6000, 600, replace=False)] + 0.004 * rng.normal(size=(600, 3))


def report(name, fit):
    """Distance to the surface, and error to the true homologue split by direction."""
    e, n = fit - truth, normals[tree.query(truth)[1]]
    across = (e * n).sum(1, keepdims=True) * n
    size = lambda a: np.linalg.norm(a, axis=1).mean()
    print(f"{name:26s} {tree.query(fit)[0].mean():.3f}     {size(across):.3f}     {size(e - across):.3f}")


print("mean distance              to surface  normal    tangential")
report("template, unregistered", template)
report("nearest surface point", surface[tree.query(template)[1]])
for beta, lam in ((0.5, 1.0), (1.0, 3.0), (1.0, 30.0)):
    fit = coherent_point_drift(template, scan, beta, lam)
    report(f"CPD beta={beta} lambda={lam:g}", surface[tree.query(fit)[1]])
```

```text
mean distance              to surface  normal    tangential
template, unregistered     0.096     0.101     0.141
nearest surface point      0.000     0.022     0.149
CPD beta=0.5 lambda=1      0.000     0.030     0.187
CPD beta=1.0 lambda=3      0.000     0.009     0.134
CPD beta=1.0 lambda=30     0.000     0.005     0.087
```

After registration and projection every fitted vertex lies on the target, and the normal error is small. The tangential error is a different matter: the stiffest prior removes about 40% of it, the intermediate one almost none, and the flexible one adds to it. The most flexible setting gives the least faithful correspondence, since a flexible prior lets vertices drift to wherever sampling density pulls them. Reporting only surface distance would rank all four fitted rows as equally perfect.

### Measures that do

- **Held-out landmarks:** Anatomical points placed manually and not used in the fit, with error divided into normal and tangential parts. Points must include flat regions, where the error is, as well as corners.
- **Synthetic specimens** with known vertex correspondence, produced from a shape model of the same structure. This is the only direct measure on smooth areas; Ch. 516 describes its use to test sliding of semilandmarks.
- **Cycle consistency:** Map $A \to B \to C \to A$ and measure the return error. It detects inconsistency, and a template-based pipeline is consistent by construction whether or not it is right.
- **Compactness, generalization and specificity** of the resulting shape model: how few modes explain the variance, how well held-out shapes are reconstructed, and how realistic random samples are (Davies et al., *IEEE Trans. Med. Imaging* 2002). Better correspondence usually improves all three. Compactness alone rewards shrinkage toward the mean.
- **The failure tail:** The fraction of specimens above a threshold, reported beside the median.

## Correspondence error as a confound

Tangential error is not independent noise. The simulation below gives 80 specimens random smooth shape variation plus an allele whose dosage shifts a patch of surface, then runs the association on fitted vertices. In the first case the effect is normal to the surface, and in the second it is along it.

```python
def study(center, seed=5, pairs=40, step=0.12):
    """An allele moves a patch of radius ~0.45 along +x. Each random background shape is
    used at dosage 0 and at dosage 2, so genotype is independent of background."""
    rng = np.random.default_rng(seed)
    template, dense = cranium(sphere_mesh(220)[0]), cranium(sphere_mesh(4000)[0])
    patch = lambda p: np.exp(-((p - center) ** 2).sum(1) / (2 * 0.45**2))[:, None] * np.eye(3)[0]
    dose, true, scans = np.tile([0, 2], pairs), [], []
    for g in dose:
        u = smooth_field(rng, 0.05, 0.6, k=10) if g == 0 else u
        true.append(template + u(template) + step * g * patch(template))
        s = dense + u(dense) + step * g * patch(dense)
        scans.append(s[rng.choice(len(s), 400, replace=False)] + 0.004 * rng.normal(size=(400, 3)))

    def association(shapes):
        score = ((np.array(shapes) - np.mean(shapes, 0)) * patch(template)).sum((1, 2))
        return np.polyfit(dose, score, 1)[0], np.corrcoef(dose, score)[0, 1] ** 2

    slope, r2 = association(true)
    print(f"  true homologues          effect 100%   r^2 {r2:.2f}")
    for beta, lam in ((0.5, 1.0), (1.0, 3.0), (1.0, 30.0)):
        b, r2 = association([coherent_point_drift(template, s, beta, lam, iters=25) for s in scans])
        print(f"  CPD beta={beta} lambda={lam:<4g}   effect {100 * b / slope:3.0f}%   r^2 {r2:.2f}")


print("outgrowth of the snout, normal to the surface")
study(np.array([1.9, 0.0, -0.3]))
print("shift of a region across the vault, tangential")
study(np.array([0.0, 0.0, 0.8]))
```

```text
outgrowth of the snout, normal to the surface
  true homologues          effect 100%   r^2 0.89
  CPD beta=0.5 lambda=1      effect 106%   r^2 0.46
  CPD beta=1.0 lambda=3      effect 101%   r^2 0.55
  CPD beta=1.0 lambda=30     effect 106%   r^2 0.68
shift of a region across the vault, tangential
  true homologues          effect 100%   r^2 0.64
  CPD beta=0.5 lambda=1      effect  40%   r^2 0.13
  CPD beta=1.0 lambda=3      effect  36%   r^2 0.10
  CPD beta=1.0 lambda=30     effect  51%   r^2 0.24
```

An outgrowth is recovered at full size within the simulation's sampling error of about 10%, but the variance explained by genotype falls, because correspondence error adds noise to the score. A displacement of tissue within the surface loses about half its size under the stiffest prior and more under the others, and between 60% and 85% of its variance explained. What survives is the part of the patch's motion that also changes the outline. Where the outline is the same before and after, no method that sees geometry alone can recover the motion. Texture, sutures, vessel foramina or landmarks are needed.

Consequences for genetic and comparative studies follow.

- **Null results are asymmetric.** Failure to find an effect in a dense-mesh study excludes changes in outline and says little about the relative position of regions on a smooth surface.
- **Maps of association are displaced.** A signal at a vertex belongs to a neighbourhood whose size is the tangential error, typically larger on the vault than along ridges.
- **Template choice enters as a covariate.** Specimens unlike the template are fitted less well, so error correlates with ancestry, species, age or genotype whenever these correlate with distance from the template (Ch. 528).
- **Batch differences in meshing propagate.** Two scanners with different point density give different drift under a flexible prior. Meshes are resampled to common density before fitting.
- **Integration is inflated.** A smoothing prior makes neighbouring vertices covary, which appears as morphological integration unless compared with a null registration of simulated independent variation (Ch. 534).

## Choosing a method

| Situation | Method |
|---|---|
| Same specimen, or pose only | Trimmed point-to-plane ICP after global initialization |
| One species, landmarks available | Landmark-anchored template fit |
| One species, no landmarks, many specimens | CPD or non-rigid ICP with a shape-model prior; check the tail |
| Meshes with holes or inconsistent topology | Varifold data term with an LDDMM or stiff template prior |
| Cortex | Spherical registration, with multimodal features if available |
| Articulated or bent soft structures | Functional map, then deformable refinement |
| Statistics on deformations wanted | LDDMM surface matching (Ch. 523) |

In all cases the stiffness should be set on held-out correspondence, kept identical across the cohort, and the analysis repeated at a second stiffness. An effect that depends on the setting describes the prior.
