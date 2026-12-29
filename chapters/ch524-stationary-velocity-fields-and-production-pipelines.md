# Chapter 524 - Stationary Velocity Fields and Production Pipelines

- [The exponential of a velocity field](#the-exponential-of-a-velocity-field)
  - [Scaling and squaring](#scaling-and-squaring)
  - [Composition and the logarithm](#composition-and-the-logarithm)
- [What is given up](#what-is-given-up)
- [Inverse consistency](#inverse-consistency)
- [The established methods](#the-established-methods)
  - [Demons and log-demons](#demons-and-log-demons)
  - [DARTEL](#dartel)
  - [Symmetric normalization](#symmetric-normalization)
- [Running a cohort](#running-a-cohort)
  - [Settings that matter](#settings-that-matter)
  - [Sensitivity of the biological result](#sensitivity-of-the-biological-result)
  - [Pipeline structure](#pipeline-structure)
- [Reading the Jacobian](#reading-the-jacobian)

The time-varying flows of Ch. 523 require a velocity field at every time step, or the accurate integration of a momentum equation. Holding the velocity constant in time removes both burdens. The map becomes the exponential of a single vector field, its inverse is the exponential of the negated field, and its logarithm lives in a vector space where means and regressions are ordinary arithmetic. Most registrations run at cohort scale rest on this parametrization or on a greedy flow that stores only the current map. What is lost is the metric.

## The exponential of a velocity field

A stationary velocity field (SVF) $v$ generates a one-parameter subgroup of diffeomorphisms:

$$
\frac{\partial \phi_t}{\partial t} = v \circ \phi_t, \qquad \phi_t = \exp(t v), \qquad
\exp(s v) \circ \exp(t v) = \exp((s + t) v)
$$

The log-Euclidean framework of Arsigny et al. (MICCAI 2006) uses $v$ as the coordinate of the map: statistics are computed on $v = \log \phi$ and mapped back. The name is borrowed from the matrix case, where the same construction interpolates affine transformations and diffusion tensors.

### Scaling and squaring

The subgroup property gives a fast integrator. Divide $v$ by $2^K$ so that one Euler step is accurate, then compose the result with itself $K$ times:

$$
\exp(v) = \exp(v / 2^K)^{2^K}
$$

Eight compositions replace 256 Euler steps.

```python
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.ndimage import map_coordinates

jax.config.update("jax_enable_x64", True)
N = 64
grid = jnp.stack(jnp.meshgrid(jnp.arange(N), jnp.arange(N), indexing="ij")).astype(float)


def compose(u, w):
    """Displacement of (id + u) o (id + w): w(x) + u(x + w(x))."""
    at = list(grid + w)
    return w + jnp.stack([map_coordinates(c, at, order=1, mode="nearest") for c in u])


def exp(v, squarings=7):
    """Displacement of the time-one flow of v: halve, then compose with itself."""
    u = v / 2**squarings
    for _ in range(squarings):
        u = compose(u, u)
    return u


def jacobian_det(u):
    (yy, yx), (xy, xx) = (jnp.gradient(c) for c in u)
    return (1 + yy) * (1 + xx) - yx * xy


def smooth_field(seed, amplitude, sigma=8.0):
    """Random band-limited velocity, tapered to zero at the border."""
    f = np.fft.fftfreq(N)
    low = np.exp(-2 * (np.pi * sigma) ** 2 * (f[:, None] ** 2 + f**2))
    z = np.random.default_rng(seed).normal(size=(2, N, N))
    v = np.fft.ifft2(np.fft.fft2(z) * low).real
    window = np.sin(np.pi * np.arange(N) / (N - 1)) ** 2
    v = v * window[:, None] * window
    return jnp.asarray(amplitude * v / np.abs(v).max())
```

```python
rms = lambda u: float(jnp.sqrt(jnp.mean(jnp.sum(u**2, 0))))
v = smooth_field(0, 12.0)
exact = exp(v, 14)
print(f"peak displacement {float(jnp.abs(exact).max()):.1f} px, det {float(jacobian_det(exact).min()):.2f}")
print("squarings  error (px)  inverse error (px)  min det")
for k in (0, 1, 2, 4, 6, 8):
    u = exp(v, k)
    print(f"{k:6d}     {rms(u - exact):9.4f}   {rms(compose(u, exp(-v, k))):12.4f}      {float(jacobian_det(u).min()):8.2f}")
```

```text
peak displacement 10.7 px, det 0.18
squarings  error (px)  inverse error (px)  min det
     0        1.0460         2.4375         -0.38
     1        0.4796         1.2317          0.06
     2        0.2409         0.6362          0.12
     4        0.0608         0.1693          0.16
     6        0.0152         0.0542          0.17
     8        0.0038         0.0290          0.18
```

The error halves with every added squaring, as expected from a first-order step, until interpolation dominates the round trip. With no squaring the map is an ordinary displacement field and folds. Ashburner found 6 to 7 squarings best in single precision, since each composition adds interpolation and rounding error (*NeuroImage* 2007). The number needed grows with the largest velocity: $2^K$ should be large enough that $\lVert v \rVert_\infty / 2^K$ is well below one voxel and that the first step has a positive Jacobian. A fixed $K$ applied to an unusually deformed specimen is a common source of folding in methods advertised as diffeomorphic.

### Composition and the logarithm

Composition is not addition in the log domain. The Baker–Campbell–Hausdorff series gives the correction, in terms of the Lie bracket $[v, w] = Dv \cdot w - Dw \cdot v$ for the convention $\exp(v) \circ \exp(w)$:

$$
\log\bigl( \exp(v) \circ \exp(w) \bigr) = v + w + \tfrac{1}{2} [v, w] + \tfrac{1}{12} [v, [v, w]] + \dots
$$

```python
def bracket(v, w):
    """Lie bracket Dv.w - Dw.v of two velocity fields."""
    D = lambda f, g: jnp.stack([sum(d * g[j] for j, d in enumerate(jnp.gradient(c))) for c in f])
    return D(v, w) - D(w, v)


print("|w| (px)   error of exp(v+w)   with [v,w]/2   with third-order term")
for amplitude in (1, 3, 6, 12):
    w = smooth_field(1, amplitude)
    target = compose(exp(v), exp(w))                    # exp(v) o exp(w)
    b = bracket(v, w)
    e = [rms(exp(z) - target) for z in (v + w, v + w + b / 2, v + w + b / 2 + bracket(v, b) / 12)]
    print(f"{rms(exp(w)):6.2f}   {e[0]:13.3f}   {e[1]:15.3f}   {e[2]:15.3f}")
```

```text
|w| (px)   error of exp(v+w)   with [v,w]/2   with third-order term
  0.26           0.112             0.031             0.012
  0.79           0.331             0.085             0.027
  1.58           0.649             0.175             0.066
  3.12           1.248             0.398             0.202
```

The first bracket removes about 70% of the error, and the approximation degrades as the second field grows. The sign of the bracket depends on the composition order, and sources disagree on its definition, so it should be checked numerically in the way shown. Averaging velocity fields is therefore an approximation to averaging maps, good when the fields are small or nearly commute.

Recovering $\log \phi$ for a map that was not produced as an exponential requires repeated square roots, which is slow and unstable far from the identity. Methods that need the logarithm optimize $v$ directly.

## What is given up

- **Coverage:** Every finite-dimensional matrix group element near the identity has a logarithm, but diffeomorphisms arbitrarily close to the identity exist that are not the exponential of any vector field. Ashburner lists maps that cannot be reached, and circuitous paths to maps that can, as limitations of DARTEL (2007).
- **Trajectories:** In a stationary field, every particle passing through a point follows the same onward path. Two pieces of tissue cannot traverse the same location in different directions at different times. A time-varying field has no such constraint.
- **The metric:** $\lVert v \rVert_V$ measures the energy of one particular path to $\exp(v)$, which is not in general a geodesic for the right-invariant metric. It satisfies no triangle inequality between subjects. Mang states the same trade-off for CLAIRE, whose stationary formulation reaches only a subset of diffeomorphisms (arXiv:2401.17493).
- **Invariance to the starting frame:** The estimated $v$ changes if the images are first translated.

The last point has been measured. Ashburner and Friston registered 40 brains twice, before and after a 12 mm translation, giving both runs good starting estimates. The two sets of initial velocities correlated at 0.98 under geodesic shooting and at 0.47 under DARTEL. On the overlap benchmark the two were nearly indistinguishable, with mean overlaps of 0.751 for both on the 40-subject set (*NeuroImage* 2011). An overlap score cannot detect the loss, because it concerns the coordinates of the deformation and not where the tissue boundaries end up. If $v$ is the phenotype, the loss matters; if registration only supplies label transport, it does not.

For downstream use:

| Purpose | Stationary velocity | Geodesic shooting |
|---|---|---|
| Transporting labels, resampling to a template | Sufficient | Sufficient |
| Local volume from the Jacobian | Sufficient | Sufficient |
| Fast inverse and round trips | $\exp(-v)$ | Integrate backward |
| Distances between anatomies | Not a metric | Defined |
| Principal components, regression on deformation | Usable for small deformations after affine alignment | Preferred (Ch. 520) |

## Inverse consistency

Registering $A$ to $B$ and $B$ to $A$ separately gives two maps that are not inverses of one another. The discrepancy is an error in at least one of them and is available without ground truth. Symmetric objectives remove it by estimating one velocity that serves both directions:

$$
E(v) = \mathcal{D}\bigl(F, M \circ \exp(v)\bigr) + \mathcal{D}\bigl(M, F \circ \exp(-v)\bigr) + \lambda R(v)
$$

```python
def warp(img, u):
    return map_coordinates(img, list(grid + u), order=1, mode="nearest")


def register(f, m, maps, lam=0.1, steps=400, lr=0.05):
    """Adam on a velocity. `maps(v)` returns the fixed-to-moving displacement and,
    for a symmetric objective, the moving-to-fixed one."""
    def loss(v):
        fwd, *back = maps(v)
        data = jnp.mean((f - warp(m, fwd)) ** 2) + sum(jnp.mean((m - warp(f, b)) ** 2) for b in back)
        lap = [sum(jnp.gradient(jnp.gradient(c, axis=i), axis=i) for i in (0, 1)) for c in v]
        return data / (1 + len(back)) + lam * sum(jnp.mean(l**2) for l in lap)

    def step(s, t):
        v, a, b = s
        g = jax.grad(loss)(v)
        a, b = 0.9 * a + 0.1 * g, 0.99 * b + 0.01 * g**2
        v = v - lr * (a / (1 - 0.9**t)) / (jnp.sqrt(b / (1 - 0.99**t)) + 1e-8)
        return (v, a, b), None

    z = jnp.zeros((2, N, N))
    (v, _, _), _ = jax.lax.scan(step, (z, z, z), jnp.arange(1, steps + 1))
    return maps(v)[0]
```

Two noisy lobed specimens are registered in both directions under three parametrizations with the same regularization weight.

```python
from scipy.ndimage import gaussian_filter

y, x = np.mgrid[:N, :N] - (N - 1) / 2
r, theta = np.hypot(y, x), np.arctan2(y, x)
rng = np.random.default_rng(3)


def specimen(lobes, amplitude, phase):
    radius = 20 * (1 + amplitude * np.cos(lobes * theta + phase))
    im = gaussian_filter((r < radius) * (1 - 0.5 * r / radius), 1.5)
    return jnp.asarray(im + rng.normal(0, 0.02, im.shape))


A, B = specimen(3, 0.12, 0.0), specimen(2, 0.14, 0.7)
models = {"displacement": lambda v: (v,),
          "one-way flow": lambda v: (exp(v, 6),),
          "symmetric flow": lambda v: (exp(v, 6), exp(-v, 6))}
for name, maps in models.items():
    ab, ba = register(A, B, maps), register(B, A, maps)
    round_trip = jnp.linalg.norm(compose(ba, ab), axis=0)[r < 18]
    print(f"{name:15s} SSD {float(jnp.mean((A - warp(B, ab))**2)):.4f}   round trip mean "
          f"{float(round_trip.mean()):.2f}, max {float(round_trip.max()):.2f} px   "
          f"min det {float(jacobian_det(ab).min()):5.2f}")
```

```text
displacement    SSD 0.0004   round trip mean 0.42, max 1.54 px   min det -1.24
one-way flow    SSD 0.0005   round trip mean 0.56, max 1.94 px   min det  0.15
symmetric flow  SSD 0.0005   round trip mean 0.07, max 0.24 px   min det  0.23
```

All three reach the same image match. The displacement model folds. The one-way flow does not, but its two directions still disagree by half a pixel on average, so a diffeomorphic parametrization alone does not provide consistency. The symmetric objective reduces the round-trip error by a factor of eight; the remainder comes from interpolation and from the two optimizations stopping at slightly different points. DARTEL's exponentials gave a round-trip error of 0.02 voxels RMS, against 0.15 to 0.17 for a small-deformation inverse (Ashburner 2007).

Consistency is necessary and not sufficient. The identity map is perfectly consistent, and so is a pair of maps that agree on the wrong fold.

## The established methods

### Demons and log-demons

Thirion's demons alternate an optical-flow update with Gaussian smoothing of the accumulated displacement (*Med. Image Anal.* 1998). Diffeomorphic demons compose the current map with the exponential of the update, $\phi \leftarrow \phi \circ \exp(u)$ (Vercauteren et al., *NeuroImage* 2009). Log-demons store the whole map as $v$ and update it by the series above (Vercauteren et al., MICCAI 2008). The authors found the correction terms made no significant difference in registration accuracy and recommended plain addition, $v \leftarrow v + u$, while symmetrization gave a clear improvement in distance to the true deformation at twice the run time.

Smoothing the update imitates a viscous fluid and permits large motion. Smoothing the accumulated field imitates diffusion and limits it. The two Gaussian widths are the parameters that matter.

### DARTEL

DARTEL estimates one stationary field per subject by Gauss–Newton optimization with multigrid solvers, matching grey- and white-matter probability maps instead of raw intensity. Subjects are registered to a template that is rebuilt from their average as registration proceeds, with regularization relaxed from coarse to fine (Ashburner 2007). Using tissue maps sidesteps contrast differences between scanners and makes the result dependent on the segmentation (Ch. 527). In a sex-classification test on 471 brains the velocity parametrization scored 87.7% against 87.0% for small-deformation registration, which the author considered a slight advantage that might not be significant.

### Symmetric normalization

SyN splits the deformation at its midpoint. Both images are carried along time-varying diffeomorphisms $\phi_1$ and $\phi_2$ to $t = 0.5$, compared there, and the full map is assembled by composition:

$$
E = \int_0^{0.5} \lVert v_1 \rVert_V^2 + \lVert v_2 \rVert_V^2 \, dt
+ \mathcal{D}\bigl( I \circ \phi_1(0.5),\; J \circ \phi_2(0.5) \bigr), \qquad
\phi_{I \to J} = \phi_2^{-1}(0.5) \circ \phi_1(0.5)
$$

Neither image is privileged, and each is resampled over half the distance (Avants et al., *Med. Image Anal.* 2008). The implementation in common use is greedy: each iteration computes the similarity gradient at the midpoint, smooths it, takes a sub-voxel step and composes it with the current map, maintaining an explicit inverse by fixed-point iteration. No time history is kept, so the result is a diffeomorphism built by composition but is neither a stationary exponential nor a geodesic. The original paper found that steps above 4 in its units produced non-positive Jacobians in a significant fraction of cases.

GPU implementations have changed the cost. CLAIRE solves the stationary problem by a Gauss–Newton–Krylov method in a mean of 3.8 s for a $256 \times 300 \times 256$ brain (Mang, arXiv:2401.17493). FireANTs reimplements the greedy composition with adaptive Riemannian optimization, reporting runs of about a second where ANTs took minutes on a CPU (Jena et al., arXiv:2404.01249).

## Running a cohort

### Settings that matter

The call below is the usual starting configuration for same-modality brain images in ANTs. Images are bias-corrected first (Ch. 521).

```bash
antsRegistration --dimensionality 3 --float 0 --random-seed 1 \
  --output [out/${id}_,out/${id}_warped.nii.gz] \
  --winsorize-image-intensities [0.005,0.995] \
  --initial-moving-transform [${template},${image},1] \
  --transform Rigid[0.1] --metric MI[${template},${image},1,32,Regular,0.25] \
  --convergence [1000x500x250x100,1e-6,10] --shrink-factors 8x4x2x1 --smoothing-sigmas 3x2x1x0vox \
  --transform Affine[0.1] --metric MI[${template},${image},1,32,Regular,0.25] \
  --convergence [1000x500x250x100,1e-6,10] --shrink-factors 8x4x2x1 --smoothing-sigmas 3x2x1x0vox \
  --transform SyN[0.1,3,0] --metric CC[${template},${image},1,4] \
  --convergence [100x70x50x20,1e-6,10] --shrink-factors 8x4x2x1 --smoothing-sigmas 3x2x1x0vox
CreateJacobianDeterminantImage 3 out/${id}_1Warp.nii.gz out/${id}_logjac.nii.gz 1 0
```

| Setting | Meaning | Direction of effect |
|---|---|---|
| `SyN[step, ...]` | Gradient step in voxels | Smaller is slower and usually more accurate |
| `SyN[., update, .]` | Variance of smoothing on each update | Larger gives smoother, more fluid motion |
| `SyN[., ., total]` | Variance of smoothing on the accumulated map | Non-zero adds elastic restraint |
| `CC[..., 4]` | Local correlation radius in voxels | A physical size only when voxel size is fixed |
| Shrink and sigma | Pyramid | Must be coarser for larger initial misalignment |
| `--initial-moving-transform` | Start by centre of mass | Insufficient for arbitrary orientation (Ch. 522) |

All widths are in voxels. Defaults tuned on 1 mm human brains describe a different physical scale on 50 µm mouse data.

### Sensitivity of the biological result

SAMBA, a mouse-brain pipeline built on ANTs, ran the same analysis under 24 combinations of step size, update smoothing, total smoothing and template cohort (Anderson et al., arXiv:1709.10483). The specimens carried a simulated volume change of about 14% in two structures, and a voxel-wise test on the Jacobian looked for it.

- Across the 24 settings, mean hippocampal label overlap in the study's real epilepsy-model animals stayed between about 90% and 94%.
- Over the same settings, the fraction of truly altered hippocampal voxels detected at $p < 0.05$ ranged from 53% to 93%, and in the striatum from 20% to 98%.
- Setting the total-field smoothing to 0.5 instead of 0 raised detection by 24 and 40 percentage points in the two structures, with less than one point of change in overlap.
- Run time ranged from about 7 to 187 hours.

An overlap score that barely moves is compatible with a nearly fivefold change in statistical power. Registration settings have to be tuned on the statistic that will be reported, using simulated effects in scans from the same scanner and species (Ch. 529), and then frozen before the genotypes are examined.

### Pipeline structure

1. **Quality control on input:** orientation, field of view, contrast and artefacts, before computing anything (Ch. 521).
2. **Bias correction and masking.**
3. **Template construction** from the cohort, using all groups (Ch. 528). A template from controls only makes mutants systematically further away.
4. **Registration of every specimen to the template** with identical settings, software version, thread count and seed. Multithreaded sampling of the metric is not deterministic.
5. **Derived measures:** log-Jacobian maps, propagated labels, or momenta. Store the affine determinant separately so absolute and relative volume can both be recovered.
6. **Quality control on output:** folded voxels, affine outliers, the residual image, and the round-trip error where a symmetric method was used.
7. **Statistics** with registration-quality measures as covariates or exclusion criteria fixed in advance (Ch. 530).

Failures are not random with respect to genotype. A mutant with a severe phenotype is the specimen most likely to fail registration and be excluded, which removes the largest effects from the study (Ch. 533). The exclusion rate per genotype is therefore a result to report.

## Reading the Jacobian

The determinant of the fixed-to-moving map at a template voxel is the ratio of the subject's local volume to the template's: above one, the subject is larger there. Reversing the map inverts the sign of every finding, so the direction is confirmed on a specimen of known difference before the cohort is analysed. The logarithm makes a doubling and a halving symmetric and is the appropriate scale for linear models.

Jacobian maps inherit the smoothness of the regularization. Neighbouring voxels are correlated over the kernel width, effects from a strong edge spread into adjacent uniform tissue, and the total volume within a fixed boundary is conserved, so expansion of one structure forces apparent contraction beside it. A significant voxel indicates that something nearby changed, and assigning it to a structure requires the segmentation-based measurement as a check (Ch. 527).
