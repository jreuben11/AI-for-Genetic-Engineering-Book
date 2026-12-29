# Chapter 515 - Landmarks and Shape Spaces

- [From configurations to shapes](#from-configurations-to-shapes)
- [Geometry of the quotient](#geometry-of-the-quotient)
  - [Distances](#distances)
- [Superimposition](#superimposition)
- [Where aligned coordinates live](#where-aligned-coordinates-live)
- [Tangent-space projection](#tangent-space-projection)
- [What superimposition does to local variation](#what-superimposition-does-to-local-variation)
- [Beyond the Euclidean metric](#beyond-the-euclidean-metric)

A landmark configuration is an ordered set of $k$ points in $\mathbb{R}^m$, one per named anatomical location, stored as a matrix $X\in\mathbb{R}^{k\times m}$. Its coordinates record the shape of the specimen together with where it lay in the scanner, how it was turned and how large it was. Kendall's definition removes the last three: *shape* is what remains when translation, rotation and scale are filtered out (Kendall, *Bull. London Math. Soc.* 1984). The filtering is a quotient, the quotient is a curved space, and most of what is peculiar about morphometric statistics comes from that curvature.

## From configurations to shapes

The quotient is taken in three steps, and each removes degrees of freedom.

**Translation.** Subtract the centroid: $X_c = CX$ with $C = I_k - \tfrac1k \mathbf{1}\mathbf{1}^\top$. This leaves $m(k-1)$ dimensions.

**Scale.** Divide by the **centroid size** $S(X) = \lVert CX\rVert_F$, the square root of the summed squared distances of the landmarks from their centroid. The result $Z = CX/S(X)$ is a **pre-shape**. Pre-shapes have unit norm, so they form a sphere $\mathcal{S}_m^k$ of dimension $m(k-1)-1$ and radius 1.

**Rotation.** Two pre-shapes have the same shape if $Z_2 = Z_1\Gamma$ for some $\Gamma\in SO(m)$. **Kendall's shape space** is the quotient $\Sigma_m^k = \mathcal{S}_m^k / SO(m)$, of dimension

$$\dim \Sigma_m^k = km - m - 1 - \tfrac{m(m-1)}{2}$$

that is, $2k-4$ in the plane and $3k-7$ in space. A 3D configuration of 20 landmarks has 60 coordinates and 53 shape dimensions, and the covariance matrix of its aligned coordinates has rank at most 53 whatever the sample size. Software that inverts that matrix without removing the seven null directions returns numerical noise.

Reflections are not in $SO(m)$, so left and right hands have different shapes. That is normally what is wanted. For bilaterally symmetric structures the reflection is applied explicitly, with paired landmarks relabelled (Ch. 516).

## Geometry of the quotient

In the plane, writing a centred configuration as a complex vector $z\in\mathbb{C}^{k-1}$ turns rotation and scaling into multiplication by a complex number, and $\Sigma_2^k$ is the complex projective space $\mathbb{CP}^{k-2}$ with sectional curvature between 1 and 4. For triangles this is $\mathbb{CP}^1$, an ordinary sphere of radius $\tfrac12$. The equilateral triangle and its mirror image sit at the two poles, and all degenerate (collinear) triangles lie on the equator.

In three dimensions the space is less regular. A configuration whose landmarks are collinear is unchanged by rotation about its own axis, so it has a non-trivial stabilizer and the quotient is not a manifold there. More generally the singular set consists of configurations of rank $m-2$ or less. Real 3D anatomies are not collinear, but nearly rod-like ones approach the singular set, where curvature grows without bound and tangent approximations degrade. A long bone digitized mostly along its shaft is the practical case.

### Distances

For pre-shapes $Z_1, Z_2$, let $\lambda_1\ge\dots\ge\lambda_m$ be the singular values of $Z_2^\top Z_1$, with $\lambda_m$ negated if $\det(Z_2^\top Z_1)<0$. Then the **Riemannian (Procrustes) distance** is

$$\rho(Z_1,Z_2) = \arccos\Big(\sum_{i=1}^m \lambda_i\Big)$$

It is the great-circle angle on the pre-shape sphere after optimal rotation, and is at most $\pi/2$. Two chordal versions are in use: the **partial Procrustes distance** $d_P = 2\sin(\rho/2)$, with sizes fixed at 1, and the **full Procrustes distance** $d_F = \sin\rho$, where one configuration may also be rescaled to reduce the residual. All three agree to second order at $\rho=0$ and are monotone functions of one another, so they rank pairs identically. They are not interchangeable inside a sum of squares when shapes are far apart, and published "Procrustes distances" should be checked for which was computed.

## Superimposition

**Ordinary Procrustes analysis (OPA)** aligns one configuration to another by minimizing $\lVert Z_1 - \beta Z_2\Gamma\rVert_F^2$. With $Z_2^\top Z_1 = U\Lambda V^\top$, the optimal rotation is $\Gamma = UV^\top$, with the last column of $U$ negated if needed to keep $\det\Gamma=1$, and the optimal scale is $\beta = \sum_i\lambda_i$.

**Generalized Procrustes analysis (GPA)** aligns a sample to its own mean by alternating the two steps: align every specimen to the current mean, then recompute the mean (Gower, *Psychometrika* 1975; Goodall, *J. R. Stat. Soc. B* 1991). *Partial* GPA leaves each specimen at unit centroid size; *full* GPA also applies $\beta_i=\cos\rho_i$. The iteration converges in a few steps for biological samples, because they are concentrated.

```python
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

def preshape(X):
    Xc = X - X.mean(0)
    s = jnp.linalg.norm(Xc)
    return Xc / s, s

def rotation_onto(Z, M):
    """Rotation G in SO(m) minimising |M - Z G|, and the cosine of the
    Riemannian distance between the two shapes."""
    U, S, Vt = jnp.linalg.svd(Z.T @ M)
    sign = jnp.sign(jnp.linalg.det(U @ Vt))
    flip = jnp.ones(S.shape[0]).at[-1].set(sign)      # stay in SO(m), no mirror
    return (U * flip) @ Vt, jnp.sum(S * flip)

def riemannian_distance(X1, X2):
    Z1, _ = preshape(X1); Z2, _ = preshape(X2)
    _, c = rotation_onto(Z2, Z1)
    return jnp.arccos(jnp.clip(c, -1.0, 1.0))

@jax.jit
def gpa(X, iters=50):
    """Partial GPA of X (n, k, m). Returns aligned pre-shapes, unit-size mean,
    centroid sizes and each specimen's distance rho to the mean."""
    Z, size = jax.vmap(preshape)(X)
    def step(M, _):
        G, _ = jax.vmap(rotation_onto, (0, None))(Z, M)
        M = jnp.einsum("nkm,nml->kl", Z, G)
        return M / jnp.linalg.norm(M), None
    M, _ = jax.lax.scan(step, Z[0], None, length=iters)
    G, c = jax.vmap(rotation_onto, (0, None))(Z, M)
    return jnp.einsum("nkm,nml->nkl", Z, G), M, size, jnp.arccos(jnp.clip(c, -1, 1))

key = jax.random.PRNGKey(0)
k1, k2, k3, k4 = jax.random.split(key, 4)
base = jax.random.normal(k1, (20, 3))
X = base + 0.05 * jax.random.normal(k2, (100, 20, 3))
# scramble pose and size; the aligned result must not depend on either
Q, _ = jnp.linalg.qr(jax.random.normal(k3, (100, 3, 3)))
Q = Q * jnp.linalg.det(Q)[:, None, None]             # det(-Q) = -det(Q) for m = 3
Y = jnp.einsum("nkm,nml->nkl", X, Q) * jnp.linspace(0.5, 3, 100)[:, None, None] + 7.0
A, M, size, rho = gpa(X)
B, MB, _, rhoB = gpa(Y)
print("rho invariant to pose and size:", bool(jnp.allclose(rho, rhoB, atol=1e-6)))
sv = jnp.linalg.svd((A - A.mean(0)).reshape(100, -1), compute_uv=False)
print("rank of aligned coordinates:", int((sv > 1e-3 * sv[0]).sum()), "of 60; 3k-7 =", 53)
```

The tolerance in the rank computation matters. Partial GPA places specimens on a curved surface, so the scaling direction carries a small second-order variance and the numerical rank with a strict tolerance is 54. Projection to the tangent space, below, removes it exactly.

## Where aligned coordinates live

It is common to say that Procrustes-aligned coordinates "are" points in Kendall's shape space. In general they are not (Slice, *Syst. Biol.* 2001). Aligning to a mean $M$ selects one representative of each shape, the one closest to $M$, and these representatives form a new surface. For triangles, partial GPA places them on a hemisphere of radius 1 whose pole is the mean, while full GPA places them on a sphere of radius $\tfrac12$ that is Kendall's space itself (Klingenberg, *Evol. Biol.* 2020). Distances from the pole are correct on both. Distances between two non-polar shapes are not, because each was rotated to fit $M$ and not to fit the other.

The consequence is that every coordinate-based analysis is tied to its reference. Changing the sample changes $M$, which changes the coordinates of every specimen. The pairwise distances $\rho_{ij}$ do not depend on the sample, and an analysis built on them, such as principal coordinates or a distance-based permutation test (Ch. 520), is free of the reference at the cost of having no coordinates to display.

## Tangent-space projection

Linear statistics need a linear space. The tangent space at the mean is the usual choice, and the orthogonal projection of an aligned pre-shape $z_i=\mathrm{vec}(Z_i\Gamma_i)$ onto it is

$$v_i = (I - \mu\mu^\top)\,z_i,\qquad \mu = \mathrm{vec}(M)$$

After optimal alignment $v_i$ is orthogonal to the rotation orbit as well, so it lies in the $\dim\Sigma_m^k$-dimensional horizontal space. Its length is $\sin\rho_i$. The Riemannian logarithm (Ch. 519) points the same way with length $\rho_i$, which makes it exact for distances from the mean.

The distortion has a simple size. For a specimen at distance $\rho$ from the mean, orthogonal projection shortens the distance by the relative amount $1-\sin(\rho)/\rho\approx\rho^2/6$:

| $\rho$ from mean | $1-\sin(\rho)/\rho$ |
|---|---|
| 0.03 | 0.015% |
| 0.10 | 0.17% |
| 0.30 | 1.5% |
| 0.60 | 5.9% |

Within one population $\rho$ is small: 496 mouse skulls with 55 landmarks have a mean Procrustes distance to their mean of 0.027 (Maga, bioRxiv 2026.08.28.747867). At the other end of biological disparity, across 53 skulls covering almost all living orders of mammals, Procrustes and tangent-space distances were still correlated above 0.99 (Marcus, Hingst-Zaher and Zaher, *Hystrix* 2000). Klingenberg's review reaches the same verdict for biological datasets generally. For rigid structures the tangent approximation is therefore not the weak point of an analysis, and effort is better spent on measurement error.

```python
def tangent(A, M, log=False):
    """Orthogonal (or logarithmic) tangent coordinates at the mean."""
    mu = M.ravel(); Z = A.reshape(A.shape[0], -1)
    c = Z @ mu
    V = Z - c[:, None] * mu
    if log:
        rho = jnp.arccos(jnp.clip(c, -1, 1))
        V = V * (rho / jnp.maximum(jnp.linalg.norm(V, axis=1), 1e-12))[:, None]
    return V

pair = jax.vmap(jax.vmap(riemannian_distance, (None, 0)), (0, None))

def distortion(sd):
    X = base + sd * jax.random.normal(k4, (60, 20, 3))
    A, M, _, rho = gpa(X)
    D = pair(X, X)
    iu = jnp.triu_indices(60, 1)
    out = []
    for log in (False, True):
        V = tangent(A, M, log)
        T = jnp.linalg.norm(V[:, None] - V[None], axis=-1)
        out.append(float(jnp.mean(T[iu] / D[iu]) - 1))
    return float(rho.mean()), out

for sd in (0.03, 0.15, 0.5, 1.0):
    r, (orth, lg) = distortion(sd)
    print("mean rho %.3f   pairwise error: orthogonal %+.2f%%  log %+.2f%%"
          % (r, 100 * orth, 100 * lg))
```

The two maps err in opposite directions. Orthogonal projection shortens distances. The logarithm preserves radial distances and stretches tangential ones, as an azimuthal map of the Earth stretches parallels, so distances between specimens on opposite sides of the mean come out too long.

Projection becomes a real concern in three cases: articulated structures digitized without fixing the pose, such as whole limbs; simulated or generated shapes sampled far outside the biological range; and samples containing a gross digitizing error, usually two swapped landmarks. The last is the most common and appears as a specimen with $\rho$ several times the rest, which makes a sorted list of $\rho_i$ the first diagnostic to print.

## What superimposition does to local variation

Least squares spreads error. If one landmark varies and the rest do not, the alignment shifts, turns and rescales the whole configuration to share the discrepancy, and every landmark appears to vary. This is called the Pinocchio effect: lengthening the nose moves the ears (von Cramon-Taubadel, Frazier and Lahr, *Am. J. Phys. Anthropol.* 2007).

```python
k = 12
ang = jnp.linspace(0, 2 * jnp.pi, k, endpoint=False)
ring = jnp.stack([jnp.cos(ang), 0.7 * jnp.sin(ang)], 1)
noise = jnp.zeros((400, k, 2)).at[:, 0, 0].set(
    0.25 * jax.random.normal(key, (400,)))            # only landmark 0 moves
A2, M2, _, _ = gpa(ring + noise)
v = ((A2 - A2.mean(0)) ** 2).sum(-1).mean(0)
print("share of variance at the one moving landmark: %.2f" % float(v[0] / v.sum()))
print("share spread over the eleven fixed landmarks: %.2f" % float(v[1:].sum() / v.sum()))
```

The shape difference as a whole is still correctly measured; what fails is its attribution to a location. Three rules follow. Variances and vectors at single landmarks after Procrustes alignment are not evidence that a landmark moved. Covariances between landmarks include a component created by the alignment, which bears directly on tests of modularity (Ch. 534). And a genotype effect should be displayed as a deformation of the whole form, not as arrows on points.

Where location is the question, there are alternatives:

- **Inter-landmark distances.** The matrix of all pairwise distances is invariant to translation and rotation with no superimposition. Euclidean distance matrix analysis tests ratios of mean distances between groups (Lele and Richtsmeier, *Am. J. Phys. Anthropol.* 1991). The variables are redundant, $k(k-1)/2$ of them for $3k-6$ degrees of freedom, but each has an anatomical meaning.
- **Baseline registration.** Bookstein coordinates fix two landmarks at $(0,0)$ and $(1,0)$ and read the others relative to them. Error at the baseline is transferred to all other points, so the method suits triangles and structures with a natural axis.
- **Resistant fitting.** Medians in place of means let a few landmarks deviate without dragging the rest, at the loss of the quotient's metric.
- **Deformation.** The thin-plate spline or a diffeomorphism between two configurations localizes change through its Jacobian, which is defined pointwise (Ch. 516, Ch. 523).

## Beyond the Euclidean metric

Kendall's metric treats landmarks as independent points. Its geodesics allow two landmarks to pass through each other, displacement of neighbouring points in opposite directions costs no more than displacement in the same direction, and the metric belongs to a particular number of landmarks, so results from a 20-point and a 40-point scheme are in different spaces.

Metrics induced from diffeomorphisms (Ch. 519, Ch. 523) repair all three and lose the clean removal of pose, which in practice is handled by a rigid pre-alignment. Joshi, Michor and Sommer (arXiv:2607.28064) construct a kernel whose operator vanishes exactly on infinitesimal rigid motions. The induced landmark space forbids collisions, comes from a metric on the ambient space and so does not depend on the number of points, and has rigid motions quotiented out as in Kendall's construction. For kernels that are smooth enough the geodesics exist for all time. The construction dates from 2026 and has no track record in population studies, so for routine morphometrics the Euclidean quotient remains the default, and its cost is known.
