# Chapter 522 - Intensity-Based Registration

- [The objective](#the-objective)
- [Similarity measures](#similarity-measures)
  - [Local cross-correlation and its cost](#local-cross-correlation-and-its-cost)
- [Transformation models](#transformation-models)
- [Regularization](#regularization)
- [Optimization](#optimization)
  - [Multi-resolution schedules](#multi-resolution-schedules)
  - [Initialization](#initialization)
  - [Descent method](#descent-method)
- [Interpolation artefacts](#interpolation-artefacts)
  - [Asymmetry as a source of false biology](#asymmetry-as-a-source-of-false-biology)
- [Failure modes](#failure-modes)
- [Choosing a configuration](#choosing-a-configuration)

Registration estimates a coordinate map $\phi$ that carries each point of a fixed image $F$ to the corresponding point of a moving image $M$. Everything downstream that compares anatomy voxel by voxel, propagates labels or measures local volume change reads its answer out of $\phi$. The intensity-based approach never identifies corresponding structures explicitly: it chooses the map that makes $M \circ \phi$ resemble $F$, and accepts whatever correspondence that implies. Resemblance is observable and correspondence is not, and most of the failures below come from the gap between them.

## The objective

$$
\hat\phi = \arg\min_{\phi \in \mathcal{T}} \; D(F,\, M \circ \phi) + \lambda\, R(\phi)
$$

Four choices define a method: the dissimilarity $D$, the transformation family $\mathcal{T}$, the regularizer $R$ and its weight, and the optimizer. The optimizer belongs on the list because the objective is non-convex, so the starting point and the path taken decide which minimum is reported.

The map is defined on the fixed grid and pulls intensities back from the moving image. Pushing moving voxels forward would leave holes and collisions. The consequence is a direction that is easily reversed in practice: $\phi$ moves *points* from fixed to moving space, and moves *images* from moving to fixed space. A landmark in the moving image needs $\phi^{-1}$ to reach the fixed frame, and applying $\phi$ instead gives errors of twice the displacement, which can look like a poor registration rather than a sign error.

Optimization runs in world coordinates, with the affines of both images composed in (Ch. 521). Regularizing or stepping in voxel units on an anisotropic grid penalizes deformation differently along each axis.

## Similarity measures

Each measure is the likelihood of a particular relation between the two intensity scales. The right one is the most restrictive relation that is true of the data, because every relaxation enlarges the set of wrong alignments that score well.

| Measure | Assumed relation between intensities | Appropriate use |
|---|---|---|
| Sum of squared differences (SSD) | Equal, plus Gaussian noise | CT to CT; images already matched by a template model |
| Normalized cross-correlation (NCC) | One global linear map | Same sequence, different gain |
| Local NCC | A linear map in each small window | Same modality with bias field or regional contrast change |
| Mutual information (MI) | Any statistical dependence | Different modalities |
| Descriptors such as MIND | Equal local self-similarity | Different modalities with spatially varying contrast |

Mutual information is computed from the joint intensity histogram $p(f, m)$ of the overlapping voxels:

$$
I(F; M) = \sum_{f, m} p(f, m) \log \frac{p(f, m)}{p(f)\, p(m)}
$$

It was introduced for registration by Viola and Wells (*Int. J. Comput. Vis.* 1997) and Maes et al. (*IEEE Trans. Med. Imaging* 1997). It ignores position entirely, so it is weak where few voxels contribute to the histogram, which is why it suits rigid and affine alignment better than fine local deformation. It also changes with the size of the overlap region: moving the images apart can raise MI by altering the marginals. Normalized mutual information, $(H(F) + H(M)) / H(F, M)$, was proposed to reduce that dependence (Studholme et al., *Pattern Recognit.* 1999). MIND replaces intensities by a vector of patch self-similarities and then compares with SSD, which moves the invariance from the metric to the representation (Heinrich et al., *Med. Image Anal.* 2012).

The implementation below estimates a rigid map by gradient descent through the interpolator, with each measure interchangeable.

```python
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.ndimage import map_coordinates
from scipy.ndimage import gaussian_filter


def ssd(a, b):
    return jnp.mean((a - b) ** 2)


def ncc(a, b, eps=1e-8):
    """1 - r^2: unchanged by b -> s*b + o, including contrast inversion."""
    a, b = a - a.mean(), b - b.mean()
    return 1 - jnp.sum(a * b) ** 2 / (jnp.sum(a * a) * jnp.sum(b * b) + eps)


def neg_mi(a, b, bins=32):
    """Negative mutual information from a Parzen-window joint histogram. Each
    sample is spread over neighbouring bins, so MI is differentiable."""
    c = jnp.linspace(0.0, 1.0, bins)

    def window(x):
        w = jnp.exp(-0.5 * ((x.ravel()[:, None] - c) * (bins - 1)) ** 2)
        return w / w.sum(1, keepdims=True)

    joint = window(a).T @ window(b) / a.size
    pa, pb = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    return -jnp.sum(joint * (jnp.log(joint + 1e-12) - jnp.log(pa * pb + 1e-12)))


def rigid_warp(img, p):
    """Pull back through p = (angle, ty, tx) about the image centre."""
    yx = jnp.stack(jnp.meshgrid(*[jnp.arange(s, dtype=jnp.float32) for s in img.shape],
                                indexing="ij"))
    c = jnp.array([(s - 1) / 2 for s in img.shape])[:, None, None]
    y, x = yx - c
    ct, st = jnp.cos(p[0]), jnp.sin(p[0])
    q = jnp.stack([ct * y - st * x + p[1], st * y + ct * x + p[2]]) + c
    return map_coordinates(img, list(q), order=1, mode="nearest")


def register_rigid(fixed, moving, metric, sigmas=(8, 4, 2, 0), steps=120, p0=(0., 0., 0.)):
    """Coarse-to-fine Adam. Pre-smoothing at each level widens the capture range."""
    p, scale = jnp.array(p0), jnp.array([0.02, 0.5, 0.5])   # radians against pixels
    grad = jax.jit(jax.grad(lambda q, f, m: metric(f, rigid_warp(m, q))))
    for s in sigmas:
        f, m = (jnp.asarray(gaussian_filter(np.asarray(i), s)) for i in (fixed, moving))
        a = b = jnp.zeros(3)
        for t in range(1, steps + 1):
            d = grad(p, f, m)
            a, b = 0.9 * a + 0.1 * d, 0.99 * b + 0.01 * d**2
            p = p - scale * (a / (1 - 0.9**t)) / (jnp.sqrt(b / (1 - 0.99**t)) + 1e-9)
    return np.asarray(p)


def phantom(n=96):
    """Head-like slice: bright rim, grey body, off-centre ventricle and nodule."""
    y, x = np.mgrid[:n, :n] / (n - 1) * 2 - 1
    e = lambda cy, cx, ry, rx: ((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2 < 1
    im = np.zeros((n, n), np.float32)
    for region, value in ((e(0, 0, .75, .6), 1.), (e(0, 0, .67, .52), .55),
                          (e(-.15, .15, .28, .12), .1), (e(.3, -.2, .1, .14), .8)):
        im[region] = value
    return gaussian_filter(im, 0.8)


def displacement_error(p, q, n=96, radius=30):
    """Mean distance in pixels between two rigid maps over a disc of anatomy."""
    y, x = np.mgrid[:n, :n] - (n - 1) / 2
    pts = np.stack([y, x])[:, y**2 + x**2 < radius**2]
    f = lambda a, ty, tx: (np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
                           @ pts + np.array([[ty], [tx]]))
    return np.linalg.norm(f(*p) - f(*q), axis=0).mean()
```

Three versions of the same target show what each assumption buys. The true motion is a 20 degree rotation with an 8.6 pixel shift.

```python
rng = np.random.default_rng(0)
noisy = lambda im: jnp.asarray(np.clip(im + rng.normal(0, .02, im.shape), 0, 1), jnp.float32)
base, truth = phantom(), (0.35, 7.0, -5.0)                  # 20 degrees, 8.6 pixels
moved = np.asarray(rigid_warp(jnp.asarray(base), jnp.array(truth)))
contrasts = {"same contrast": moved, "gain and offset": 0.5 * moved + 0.3,
             "other modality": np.interp(moved, [0, .1, .55, .8, 1], [0, .95, .35, .1, .6])}
for name, target in contrasts.items():
    f, m = noisy(target), noisy(base)
    e = [displacement_error(register_rigid(f, m, k), truth) for k in (ssd, ncc, neg_mi)]
    print(f"{name:16s} SSD {e[0]:5.2f}   NCC {e[1]:5.2f}   MI {e[2]:5.2f} px")
```

```text
same contrast    SSD  0.01   NCC  0.01   MI  0.02 px
gain and offset  SSD  0.04   NCC  0.02   MI  0.02 px
other modality   SSD  7.58   NCC  6.04   MI  0.02 px
```

SSD survives a gain change here only because the outline of the head dominates the cost, and a gain change does not move an outline. Under a non-monotone contrast both SSD and NCC converge smoothly to an answer several pixels wrong and report no problem. Mutual information recovers the motion in all three cases, and pays for that generality with a flatter, noisier cost surface when samples are few.

### Local cross-correlation and its cost

Local NCC computes $r^2$ in a window around every voxel and averages. It is the default for same-modality deformable registration in ANTs and a standard training loss for learned registration (Ch. 525), because it tolerates residual bias fields that N4 leaves behind (Ch. 521). A direct implementation visits $(2r+1)^3$ samples per voxel per iteration. Each statistic is a box sum, and box sums are separable and can be maintained as running totals, so the cost is independent of the radius. This is an inner loop worth writing in a compiled language.

```rust
/// Running-sum box filter along one axis of a row-major volume: O(n) for any radius.
fn box_axis(v: &[f64], dims: [usize; 3], axis: usize, r: usize) -> Vec<f64> {
    let stride = [dims[1] * dims[2], dims[2], 1][axis];
    let (n, mut out) = (dims[axis], vec![0.0; v.len()]);
    for start in (0..v.len()).filter(|i| (i / stride) % n == 0) {
        let at = |k: usize| v[start + k * stride];
        let mut sum: f64 = (0..=r.min(n - 1)).map(at).sum();
        for k in 0..n {
            out[start + k * stride] = sum;
            if k + r + 1 < n { sum += at(k + r + 1); }
            if k >= r { sum -= at(k - r); }
        }
    }
    out
}

fn box3(v: &[f64], dims: [usize; 3], r: usize) -> Vec<f64> {
    (0..3).fold(v.to_vec(), |acc, ax| box_axis(&acc, dims, ax, r))
}

/// Squared local correlation at every voxel of two volumes. Five box sums replace
/// the (2r+1)^3 samples a direct window visits per voxel.
pub fn local_cc(f: &[f64], m: &[f64], dims: [usize; 3], r: usize) -> Vec<f64> {
    let zip = |g: fn(f64, f64) -> f64| -> Vec<f64> {
        f.iter().zip(m).map(|(&a, &b)| g(a, b)).collect()
    };
    let n = box3(&vec![1.0; f.len()], dims, r);
    let (sf, sm) = (box3(f, dims, r), box3(m, dims, r));
    let sff = box3(&zip(|a, _| a * a), dims, r);
    let smm = box3(&zip(|_, b| b * b), dims, r);
    let sfm = box3(&zip(|a, b| a * b), dims, r);
    (0..f.len())
        .map(|i| {
            let cov = sfm[i] - sf[i] * sm[i] / n[i];
            let vf = sff[i] - sf[i] * sf[i] / n[i];
            let vm = smm[i] - sm[i] * sm[i] / n[i];
            if vf * vm > 1e-10 { cov * cov / (vf * vm) } else { 0.0 }
        })
        .collect()
}
```

On a $96^3$ volume of random texture whose copy has a gain and offset varying smoothly with depth, global $r^2$ is 0.07 while mean local $r^2$ is 0.92 at $r = 2$, 0.82 at $r = 4$ and 0.64 at $r = 8$. The run time is the same at each radius. The window sets a trade: a small one ignores bias but holds too few samples to be specific, and a large one drifts back toward global NCC.

## Transformation models

| Model | Degrees of freedom in 3D | Use |
|---|---|---|
| Rigid | 6 | Same subject, same shape |
| Similarity | 7 | Specimens differing in size and pose |
| Affine | 12 | Initialization between subjects |
| B-spline free-form deformation | 3 per control point | Smooth local deformation |
| Dense displacement field | 3 per voxel | Fine local deformation, held together by $R$ |

Scale is a decision about biology. An affine step removes overall size and global shear from the residual deformation, so a deformation-based measure computed after it describes shape relative to body or head size, and the discarded affine determinant must be retained if absolute volume matters. Which of the two is wanted depends on how allometry enters the question (Ch. 517).

Free-form deformation places a lattice of control points at spacing $h$ and interpolates displacement with cubic B-splines (Rueckert et al., *IEEE Trans. Med. Imaging* 1999):

$$
u(x) = \sum_{i, j, k} \beta^3\!\left(\tfrac{x}{h} - i\right) \beta^3\!\left(\tfrac{y}{h} - j\right) \beta^3\!\left(\tfrac{z}{h} - k\right) c_{ijk}
$$

Each basis function has compact support, so moving one control point changes a neighbourhood of $4h$ and the gradient is cheap. The spacing is itself a regularizer: deformation finer than $h$ is not representable. Small control-point displacements relative to $h$ guarantee an invertible map and large ones do not, which is why B-spline methods compose several small deformations or add a Jacobian penalty.

## Regularization

The similarity term says nothing about motion inside a uniform region, and at an edge it constrains only the component along the intensity gradient. $R$ supplies everything else, so in most voxels of most images the reported displacement is the regularizer's.

- **Diffusion,** $\int \lVert \nabla u \rVert^2$: penalizes any gradient, including those of an affine map.
- **Bending energy,** $\int \lVert \nabla^2 u \rVert^2$: penalizes curvature only, leaving affine motion free.
- **Linear elasticity:** separate penalties on shear and on volume change; energy grows with displacement, which limits large deformations.
- **Fluid regularization:** smooths the update instead of the accumulated field, permitting large deformation, and leads to the flow-based methods of Ch. 523.

All of these are quadratic penalties on displacement, equivalent to a Gaussian prior on the field. None forbids folding, meaning points where $\det D\phi \le 0$ and the map stops being one-to-one. A family in which folding is impossible requires the construction in Ch. 523.

```python
def bspline_matrix(n, spacing):
    """Rows: pixels. Columns: control points. Uniform cubic B-spline weights."""
    k = int(np.ceil((n - 1) / spacing)) + 3
    t = np.abs(np.arange(n)[:, None] / spacing - (np.arange(k) - 1))
    w = np.where(t < 1, 2/3 - t**2 + t**3 / 2, np.where(t < 2, (2 - t)**3 / 6, 0))
    return jnp.asarray(w, jnp.float32)


def warp(img, u):
    y, x = jnp.mgrid[:img.shape[0], :img.shape[1]]
    return map_coordinates(img, [y + u[0], x + u[1]], order=1, mode="nearest")


def jacobian_det(u):
    """det D(x + u) by central differences; values <= 0 mark folding."""
    dy, dx = jnp.gradient(u, axis=1), jnp.gradient(u, axis=2)
    return (1 + dy[0]) * (1 + dx[1]) - dx[0] * dy[1]


def register_ffd(fixed, moving, spacing, lam, steps=400, lr=0.1):
    """Minimise SSD + lam * bending energy over the control-point lattice."""
    By, Bx = (bspline_matrix(n, spacing) for n in fixed.shape)
    field = lambda c: jnp.einsum("yi,dij,xj->dyx", By, c, Bx)

    def loss(c):
        u = field(c)
        uy, ux = jnp.gradient(u, axis=1), jnp.gradient(u, axis=2)
        bend = (jnp.gradient(uy, axis=1)**2 + 2 * jnp.gradient(uy, axis=2)**2
                + jnp.gradient(ux, axis=2)**2)
        return jnp.mean((fixed - warp(moving, u))**2) + lam * bend.mean()

    @jax.jit
    def step(state, t):
        c, a, b = state
        g = jax.grad(loss)(c)
        a, b = 0.9 * a + 0.1 * g, 0.999 * b + 0.001 * g**2
        c = c - lr * (a / (1 - 0.9**t)) / (jnp.sqrt(b / (1 - 0.999**t)) + 1e-8)
        return (c, a, b), None

    z = jnp.zeros((2, By.shape[1], Bx.shape[1]))
    (c, _, _), _ = jax.lax.scan(step, (z, z, z), jnp.arange(1, steps + 1))
    return field(c)
```

Registering a head-like slice to a copy deformed by a known smooth field makes the role of $\lambda$ measurable.

```python
moving = jnp.asarray(phantom())
y, x = np.mgrid[:96, :96] / 95 * 2 - 1
head = (y / .75) ** 2 + (x / .6) ** 2 < 1
rng = np.random.default_rng(1)
u_true = np.stack([gaussian_filter(rng.normal(size=(96, 96)), 10) for _ in range(2)])
u_true = jnp.asarray(5 * u_true / np.abs(u_true).max(), jnp.float32)
fixed = warp(moving, u_true) + jnp.asarray(rng.normal(0, .03, (96, 96)), jnp.float32)
error = lambda u: float(np.linalg.norm(np.asarray(u - u_true), axis=0)[head].mean())
print(f"no registration: field error {error(0 * u_true):.2f} px")
for lam in (0.0, 1e-3, 1e-1, 1e1, 1e3):
    u = register_ffd(fixed, moving, spacing=4, lam=lam)
    print(f"lam {lam:7.0e}  SSD {float(jnp.mean((fixed - warp(moving, u))**2)):.5f}  "
          f"field error {error(u):.2f} px  folded {100 * float((jacobian_det(u) <= 0).mean()):.1f}%")
```

```text
no registration: field error 1.22 px
lam   0e+00  SSD 0.00083  field error 1.18 px  folded 1.1%
lam   1e-03  SSD 0.00084  field error 0.49 px  folded 0.0%
lam   1e-01  SSD 0.00086  field error 0.21 px  folded 0.0%
lam   1e+01  SSD 0.00105  field error 0.66 px  folded 0.0%
lam   1e+03  SSD 0.00346  field error 0.99 px  folded 0.0%
```

The best image match belongs to the unregularized solution, which recovers almost none of the true field and folds. Raising $\lambda$ to 0.1 worsens the image residual by a few percent and reduces the field error more than fivefold. Beyond that the penalty suppresses real deformation. Image similarity falls monotonically along the whole sweep, so it cannot select $\lambda$, and neither can visual agreement. The weight has to be set against something the cost never saw: held-out landmarks, synthetic deformations or test–retest stability (Ch. 529).

Rohlfing made the same point adversarially. An algorithm that ignores anatomy and simply reorders pixels by intensity rank outscored B-spline and SyN registration on image similarity and on whole-tissue overlap, and only the overlap of small, localized structures exposed it (*IEEE Trans. Med. Imaging* 2012).

## Optimization

### Multi-resolution schedules

A gradient is informative only while corresponding structures overlap. Smoothing and downsampling both images widens that range, and the solution at each level starts the next. The test below registers a repeating texture with an 8 pixel period, similar to cortical folds or trabecular bone, at full resolution only and then through a four-level pyramid. It then restarts the head phantom from increasingly wrong orientations.

```python
# Repeating fold-like texture (8 px period) over a weak, broad intensity gradient.
broad = gaussian_filter(rng.normal(size=(96, 96)), 14)
folds = np.clip(0.5 + 0.12 * broad / broad.std() + 0.3 * np.sin(np.arange(96) * np.pi / 4), 0, 1)
print("final error (px), finest level only against pyramid")
for shift in (2, 6, 10, 14):
    t = (0., 0., float(shift))
    f = noisy(folds)
    m = rigid_warp(f, jnp.array([0., 0., -shift]))
    print(f"  shift {shift:3d} px     {displacement_error(register_rigid(f, m, ssd, (0,), 480), t):6.2f}"
          f"  {displacement_error(register_rigid(f, m, ssd), t):6.2f}")
f, m = noisy(moved), noisy(base)
for deg in (30, 90, 120, 180):
    start = (truth[0] + np.deg2rad(deg), 0., 0.)
    print(f"  rotation {deg:3d} deg {displacement_error(register_rigid(f, m, ncc, (0,), 480, start), truth):6.2f}"
          f"  {displacement_error(register_rigid(f, m, ncc, p0=start), truth):6.2f}")
```

```text
final error (px), finest level only against pyramid
  shift   2 px       0.01    0.01
  shift   6 px       8.11    0.05
  shift  10 px       8.13    0.08
  shift  14 px      16.17    0.13
  rotation  30 deg   0.02    0.00
  rotation  90 deg   0.01    0.00
  rotation 120 deg  42.48   42.47
  rotation 180 deg  42.47   42.47
```

At full resolution a shift of more than half a period locks onto a neighbouring fold, one or two whole periods off, with an excellent image match. The pyramid resolves this by aligning the broad gradient before the texture is visible, and it can do so only because the image has large-scale content to align. Rotation behaves differently: beyond roughly 90 degrees both schedules settle with the head upside down, because an oval matches itself at 180 degrees at every scale. No amount of smoothing removes a symmetry.

### Initialization

Global alignment is where registration fails completely instead of slightly. Jenkinson and Smith found that a local optimizer inside a standard multi-resolution scheme was not sufficient to find the global minimum reliably for brain images, and FLIRT consequently searches a coarse grid of rotations, refining several candidates (*Med. Image Anal.* 2001). Workable starting strategies, in order of preference:

1. Read the orientation from the header after checking it against the anatomy (Ch. 521). It is free and resolves the symmetric cases that images cannot.
2. Align centres of mass, or principal axes for elongated specimens. Principal axes carry a sign ambiguity per axis, so all proper combinations must be tried.
3. Search rotations on a grid at the coarsest level and refine the best few.
4. Match a small number of detected keypoints and fit the transformation in closed form (Ch. 525).

Embryos, fossils and dissected organs are placed in the scanner at arbitrary angles, so the first strategy is often unavailable and a rotation search is mandatory. Left–right mirror alignment deserves an explicit check: a reflected specimen can register with a low residual, and a study of laterality or asymmetry is then inverted.

### Descent method

Rigid and affine problems have a dozen unknowns and suit derivative-free or quasi-Newton methods. B-spline problems have $10^4$ to $10^6$ and use L-BFGS, conjugate gradient or stochastic gradients computed from a random subset of voxels, redrawn each iteration. Dense fields use preconditioned gradient descent, where smoothing the gradient is the preconditioner, or Gauss–Newton schemes.

## Interpolation artefacts

Every evaluation of $M \circ \phi$ resamples, and interpolation is a low-pass filter whose strength depends on the sub-voxel offset. Linear interpolation at an offset of half a voxel averages neighbours, and at zero offset it leaves the data untouched.

- **Grid-aligned minima:** Noise variance falls when samples are averaged, so the joint histogram sharpens or blurs periodically with translation. Mutual information acquires ripples at integer offsets when the two grids have commensurate spacing, creating false local optima. Resampling one image to an incommensurate grid, or jittering the sample points, removes them.
- **Repeated resampling:** Applying an affine map, saving, then applying a deformation blurs twice. Transformations are composed and applied once. ANTs composes its affine and deformable maps before interpolating for this reason (Avants et al., *NeuroImage* 2011).
- **Labels:** Linear interpolation of label indices creates labels that never existed between two that did. Labels need nearest-neighbour interpolation, or one-hot channels interpolated separately followed by an argmax.

### Asymmetry as a source of false biology

The filter becomes a scientific error when it is applied to one image of a pair. Yushkevich et al. estimated hippocampal atrophy from repeat scans acquired on the same day, where the true change is zero. Applying the rigid alignment to the follow-up image alone gave an apparent atrophy of about 2 to 3%, applying it to the baseline alone gave the opposite sign at a similar size, and splitting it halfway between the two removed the effect (*NeuroImage* 2010). The rigid component mattered and the symmetry of the deformable component did not. The bias was of the same order as a year of atrophy in mild cognitive impairment.

The difference between patients and controls was hardly affected, because both groups carried the same offset. Any design in which the direction of registration is confounded with the comparison, such as controls registered once and mutants registered twice, has no such protection. Longitudinal pipelines avoid the problem by registering every time point to a within-subject midpoint (Ch. 528).

## Failure modes

| Failure | Cause | Detection |
|---|---|---|
| Gross misalignment | Wrong orientation, no overlap at start | Low global similarity; outlier in the affine parameters |
| One-period error | Repeating structure with an initial shift over half a period | Landmarks; restarts from perturbed starts disagree |
| Mirrored or inverted specimen | Shape symmetry | Determinant of the affine; asymmetric internal landmarks |
| Folding | Weak regularization | Non-positive Jacobian determinants |
| Smearing at boundaries | One smooth field across a sliding interface, such as lung and chest wall | Residual concentrated at the interface |
| Forced correspondence | Structure present in one image only: lesion, missing organ, extra digit | Extreme local Jacobian next to intact tissue |
| Residual toward the start | Convergence declared early, or strong $\lambda$ | Deformation shrinks when the starting point moves nearer |

The last row is the least visible. An under-converged registration leaves each subject partly unregistered, so estimated differences shrink toward zero and correlate with how far the subject was from the template. In a genetic study that correlation is a confound: carriers of a large-effect variant are, on average, further away.

Forced correspondence is a limit of the model class. A single smooth map asserts that every point of one anatomy has a counterpart in the other. Where an allele deletes or duplicates a structure the assertion is false, and the algorithm expresses the difference as an implausible stretching of neighbouring tissue. Masking the region out of $D$ prevents the distortion, and the presence or absence of the structure must then be recorded as a separate phenotype (Ch. 533).

## Choosing a configuration

For same-modality images of different individuals: bias-correct both, initialize by header and rotation search, run rigid then affine with MI or global NCC, then deform with local NCC through three or four resolution levels. For different modalities use MI throughout, or convert to a modality-independent descriptor. For longitudinal data, treat all time points identically.

In the comparison by Klein et al. of 14 nonlinear algorithms on manually labelled brains, ART, SyN, IRTK and the SPM DARTEL toolbox ranked highest, and the ranking changed little with population, labelling protocol or overlap measure (*NeuroImage* 2009). IRTK is a B-spline free-form method; SyN and DARTEL model the deformation as a flow (Ch. 524). The choice of family matters less than whether the initialization succeeded and $\lambda$ was validated on data of the kind being analysed.
