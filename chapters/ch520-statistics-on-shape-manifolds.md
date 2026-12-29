# Chapter 520 - Statistics on Shape Manifolds

- [The Fréchet mean](#the-fréchet-mean)
  - [The mean shape is a biased template](#the-mean-shape-is-a-biased-template)
  - [Uncertainty of the mean](#uncertainty-of-the-mean)
- [Principal components](#principal-components)
- [Regression](#regression)
- [Testing hypotheses](#testing-hypotheses)
  - [Where the difference is](#where-the-difference-is)
- [More variables than specimens](#more-variables-than-specimens)
- [What to report](#what-to-report)

Two things separate shape statistics from ordinary multivariate analysis. The data lie on a curved space, so means, variances and regressions have to be redefined. And there are nearly always more variables than specimens. The literature gives most of its attention to the first problem. In typical biological samples the second does most of the damage.

## The Fréchet mean

On a metric space the mean is defined by the property it has on a line: it minimizes the sum of squared distances,

$$\hat\mu=\arg\min_{x\in\mathcal M}\ \frac1n\sum_{i=1}^n d(x,y_i)^2$$

The gradient at $x$ is $-\tfrac2n\sum_i\log_x(y_i)$, which gives the standard algorithm: average the logarithms at the current estimate, step along the exponential, repeat. On manifolds of non-negative curvature, such as Kendall's spaces, a unit step is appropriate.

**Existence and uniqueness are not automatic.** Two antipodal points on a sphere have a whole great circle of means. If the data lie in a ball of radius

$$r<\tfrac12\min\{\mathrm{inj}(\mathcal M),\ \pi/\sqrt{\Delta}\}$$

where $\mathrm{inj}$ is the injectivity radius and $\Delta$ an upper bound on sectional curvature, the mean exists, is unique and lies inside the ball (Afsari, *Proc. Am. Math. Soc.* 2011). For planar shape space, with curvature at most 4 and injectivity radius $\pi/2$, the bound is $\pi/4$ in Procrustes distance, far larger than any single-structure sample. Uniqueness fails in practice for unaligned poses, mixed left and right sides, and mislabelled landmarks.

The consensus of a generalized Procrustes analysis (Ch. 515) minimizes squared chordal distances instead of squared arc lengths. For concentrated data the two means are indistinguishable.

```python
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

def preshape(X):
    X = X - X.mean(-2, keepdims=True)
    return X / jnp.linalg.norm(X, axis=(-2, -1), keepdims=True)

def align(Z, M):
    """Rotate pre-shape Z onto M within SO(m)."""
    U, S, Vt = jnp.linalg.svd(Z.T @ M)
    flip = jnp.ones(S.shape[0]).at[-1].set(jnp.sign(jnp.linalg.det(U @ Vt)))
    return Z @ ((U * flip) @ Vt)

def shape_log(M, Z):
    """Kendall logarithm: horizontal tangent vector at M pointing to [Z]."""
    A = align(Z, M)
    c = jnp.clip(jnp.sum(A * M), -1.0, 1.0)
    H = A - c * M
    return H * (jnp.arccos(c) / jnp.maximum(jnp.linalg.norm(H), 1e-14))

def shape_exp(M, V):
    t = jnp.linalg.norm(V)
    return jnp.cos(t) * M + jnp.sinc(t / jnp.pi) * V

@jax.jit
def frechet_mean(Z, iters=30):
    step = lambda M, _: (shape_exp(M, jax.vmap(shape_log, (None, 0))(M, Z).mean(0)), None)
    return jax.lax.scan(step, Z[0], None, length=iters)[0]

key = jax.random.PRNGKey(0)
k, m, n = 15, 3, 80
base = preshape(jax.random.normal(key, (k, m)))
Z = preshape(base + 0.03 * jax.random.normal(jax.random.PRNGKey(1), (n, k, m)))
mu = frechet_mean(Z)
V = jax.vmap(shape_log, (None, 0))(mu, Z)
print("residual gradient %.1e" % float(jnp.linalg.norm(V.mean(0))))
print("mean distance to mean %.3f" % float(jnp.linalg.norm(V.reshape(n, -1), axis=1).mean()))
```

### The mean shape is a biased template

Averaging in a quotient space has a systematic error. Suppose the observations are a true form plus noise in the *ambient* space, then randomly posed. Aligning them minimizes the residuals, part of the noise is absorbed by the alignment, and the estimated mean converges to something other than the true form however large the sample. To leading order the bias is $-\tfrac{\sigma^2}{2}H$, with $H$ the mean curvature vector of the template's orbit (Miolane, Holmes and Pennec, arXiv:1610.01502). It pushes the estimate away from symmetric or degenerate configurations. For large noise the bias grows linearly in $\sigma$ (Devilliers et al., arXiv:1703.01232).

The smallest case can be checked by hand. Two landmarks at distance $\delta$ in $\mathbb R^m$, modulo rotation and translation, have one shape parameter, the distance. If the difference vector carries noise of variance $\sigma^2$ per coordinate, the expected observed distance is

$$\mathbb E\,\lVert \delta e_1+\varepsilon\rVert \approx \delta + \frac{(m-1)\,\sigma^2}{2\delta}$$

```python
r = jax.random.normal(jax.random.PRNGKey(2), (400_000, 3))
for sigma in (0.1, 0.3, 0.6):
    d = jnp.linalg.norm(jnp.array([1.0, 0, 0]) + sigma * r, axis=1)
    print("sigma %.1f: bias %.3f, first-order prediction %.3f"
          % (sigma, float(d.mean()) - 1, sigma ** 2))
```

Landmarks that nearly coincide are pushed apart by digitizing error alone. At the noise levels of good morphometric data the effect is small. Miolane et al. estimated a shift below 1 µm in a study of optic nerve head shape and concluded that the study was unaffected. It matters for templates built from noisy images, and whenever two groups differ in measurement quality, since the one with more noise acquires a different mean.

### Uncertainty of the mean

On a flat space the variance of a mean falls as $1/n$. On positively curved spaces it can fall more slowly over a long range of sample sizes, known as **finite-sample smeariness**, because the objective flattens as data spread toward the cut locus. The inflation increases with dimension and with the support of the data. In simulations on a 36-dimensional sphere with 2,500 observations, a test using ordinary tangent-space covariance rejected a true null 93% of the time, against 5% after correction by the Hessian of the objective (arXiv:2603.20974). For highly concentrated landmark data in the same paper the correction was negligible. The check is cheap: bootstrap the mean and compare its spread with the tangent-space standard error.

## Principal components

**Tangent PCA** takes the logarithms at the mean and applies ordinary PCA to them. **Principal geodesic analysis** instead seeks geodesics through the mean along which the projected data vary most (Fletcher et al., *IEEE Trans. Med. Imaging* 2004), and exact and nested versions drop further approximations. For shapes within a species the results coincide to plotting accuracy, and tangent PCA is the default.

Interpretation needs more care than computation.

- **The number of components is bounded** by $\min(n-1,\dim\mathcal M)$. With 30 specimens there are at most 29 axes whatever the number of landmarks, and they describe the sample as much as the population.
- **A component is a direction of variance, not a biological factor.** Rotation of the axes within a nearly equal-variance subspace is arbitrary, and a developmental mechanism spreads over several components.
- **Selection by explained variance discards signal.** Genetic effects can lie in low-variance directions (Ch. 531). Test in the full space and use components for display.
- **Retained dimension should be judged against a null,** by permuting landmarks' residuals between specimens or by comparison with random-matrix expectations, not against a fixed percentage.

## Regression

**Geodesic regression** fits $y_i=\exp(\exp(p,x_iv),\varepsilon_i)$, estimating an intercept $p$ on the manifold and a velocity $v$ (Fletcher, *Int. J. Comput. Vis.* 2013). The common shortcut regresses the logarithms at a base point on $x$. A geodesic through the base point is a straight line in those coordinates however long it is, so for one trajectory and a base at the sample mean the shortcut loses almost nothing. It fails when the trajectory passes at a distance from the base, as happens when several groups or species are analysed in one tangent space and each has its own offset. The path then appears curved in the chart, and the curvature is an artefact of the projection.

```python
def geodesic_regression(Z, x, at, iters=3000, lr=0.3):
    """Fit pre-shapes Z on a scalar x (a) linearly in the tangent space at
    `at`, (b) by a geodesic. Returns both residuals and the geodesic (p, v)."""
    x = x - x.mean()
    sq = lambda pred: jax.vmap(lambda a, b: jnp.sum(shape_log(a, b) ** 2))(pred, Z).mean()
    V = jax.vmap(shape_log, (None, 0))(at, Z)
    a, b = V.mean(0), jnp.einsum("n,nkm->km", x, V) / (x @ x)
    linear = sq(jax.vmap(lambda t: shape_exp(at, a + t * b))(x))
    def loss(theta):
        P = preshape(theta[0]); W = theta[1] - jnp.sum(theta[1] * P) * P
        return sq(jax.vmap(lambda t: shape_exp(P, t * W))(x))
    th = (shape_exp(at, a), b); g = jax.grad(loss)
    step = lambda th, _: (jax.tree.map(lambda u, w: u - lr * w, th, g(th)), None)
    th = jax.lax.scan(step, th, None, length=iters)[0]
    return float(linear), float(loss(th)), th

unit = lambda V: V / jnp.linalg.norm(V)
rand = lambda i: jax.random.normal(jax.random.PRNGKey(i), (k, m))
age = jnp.linspace(-1, 1, n)
for offset in (0.0, 0.1, 0.4):                            # base-to-trajectory distance
    U = unit(shape_log(base, preshape(base + 0.01 * rand(3))))
    start = shape_exp(base, offset * U)
    W = shape_log(start, preshape(start + 0.01 * rand(6)))
    W = unit(W - jnp.sum(W * shape_log(start, base)) * shape_log(start, base)
             / jnp.maximum(offset, 1e-9) ** 2)            # perpendicular to the offset
    path = jax.vmap(lambda t: shape_exp(start, 0.4 * t * W))(age)
    Y = preshape(path + 0.002 * jax.random.normal(jax.random.PRNGKey(4), (n, k, m)))
    lin, geo, _ = geodesic_regression(Y, age, at=base)
    print("offset %.1f: mean squared residual, linear / geodesic = %.2f" % (offset, lin / geo))
```

Covariates, repeated measures and family structure enter in the tangent space as in any linear mixed model. Subject-specific trajectories require transporting velocities to a common point (Ch. 519).

## Testing hypotheses

The classical tests each fail for a reason tied to shape data. **Goodall's $F$** compares Procrustes sums of squares with an $F$ distribution and requires isotropic, uncorrelated variation. **Hotelling's $T^2$** and MANOVA need an invertible covariance matrix, hence more residual degrees of freedom than shape dimensions. Reducing to a few components first restores invertibility and tests only what those components contain.

The solution in general use keeps the distance-based statistic and replaces its reference distribution by permutation. For a linear model with full design $X_f$ and reduced design $X_r$, the statistic is

$$F=\frac{(\mathrm{RSS}_r-\mathrm{RSS}_f)/(\mathrm{rank} X_f-\mathrm{rank}X_r)}{\mathrm{RSS}_f/(n-\mathrm{rank}X_f)},\qquad \mathrm{RSS}=\sum_i\lVert v_i-\hat v_i\rVert^2$$

What is permuted matters. Shuffling the raw shapes tests the hypothesis that *nothing* in the model has an effect. To test one term given the others, permute the **residuals of the reduced model** and add them back to its fitted values, which preserves the effects of the other terms under the null (Freedman and Lane, *J. Bus. Econ. Stat.* 1983; for shape, the residual randomization procedure of Collyer, Sekora and Adams, *Heredity* 2015). Expressing the observed statistic as a standard deviate $Z$ of its permutation distribution gives an effect size comparable between studies with different numbers of landmarks and specimens, which neither $F$ nor $R^2$ is.

```python
def rrpp(V, Xr, Xf, n_perm=1999, seed=0, blocks=None):
    """Residual randomisation test of the terms in Xf that are not in Xr.
    V (n, p) tangent coordinates; p may exceed n. blocks: permute only within
    exchangeability blocks (litter, scanner, family)."""
    n = V.shape[0]
    Q = lambda X: jnp.linalg.svd(X, full_matrices=False)[0]
    Qr, Qf = Q(Xr), Q(Xf)
    dfm, dfe = Qf.shape[1] - Qr.shape[1], n - Qf.shape[1]
    fit = Qr @ (Qr.T @ V); E = V - fit
    def stat(perm):
        Y = fit + E[perm]; tot = jnp.sum(Y ** 2)
        a, b = jnp.sum((Qr.T @ Y) ** 2), jnp.sum((Qf.T @ Y) ** 2)
        return ((b - a) / dfm) / ((tot - b) / dfe)
    blk = jnp.zeros(n) if blocks is None else jnp.asarray(blocks, float)
    def draw(key):                                       # shuffle inside blocks
        u = jax.random.uniform(key, (n,))
        out = jnp.zeros(n, int).at[jnp.argsort(blk, stable=True)].set(
            jnp.lexsort((u, blk)))
        return stat(out)
    null = jax.lax.map(jax.jit(draw), jax.random.split(jax.random.PRNGKey(seed), n_perm))
    F = stat(jnp.arange(n)); lf = jnp.log(jnp.append(null, F))
    return {"F": float(F), "p": float((1 + (null >= F).sum()) / (n_perm + 1)),
            "Z": float((jnp.log(F) - lf.mean()) / lf.std())}

n2, p2 = 40, 150                                          # variables exceed specimens
kk = jax.random.split(jax.random.PRNGKey(5), 3)
scale = 1 / jnp.sqrt(jnp.arange(1, p2 + 1))               # anisotropic noise
noise = jax.random.normal(kk[0], (n2, p2)) * scale
geno = jnp.tile(jnp.array([0.0, 1.0]), n2 // 2)
size = jax.random.normal(kk[1], (n2,)) + 1.5 * geno       # genotype also changes size
allom = jax.random.normal(kk[2], (p2,)) * scale
one = jnp.ones(n2)
Y = noise + 0.8 * jnp.outer(size, allom)                  # no direct effect
print("genotype alone       ", rrpp(Y, one[:, None], jnp.stack([one, geno], 1)))
print("genotype given size  ", rrpp(Y, jnp.stack([one, size], 1), jnp.stack([one, size, geno], 1)))
```

The genotype changes size, size changes shape, and there is no other effect. The two tests answer different questions, a distinction whose causal reading is discussed in Ch. 517.

**Exchangeability is the assumption that remains.** Permutation is valid when residuals could have been swapped under the null. Littermates, repeated scans, twins, related individuals and species are not exchangeable. Remedies are restricting permutations to blocks, permuting whole clusters, or whitening by the known covariance first, as for phylogeny (Ch. 534). In animal work the litter is the usual missing block, and treating pups as independent when treatment was assigned to dams is pseudoreplication that no permutation of pups repairs.

### Where the difference is

A global test says that forms differ. Localizing the difference means one test per landmark, vertex or voxel, with strong spatial correlation. The permutation framework extends directly: record the **maximum** statistic over the surface in each permutation and compare every location with that distribution. This controls the family-wise error while adapting to the correlation. False discovery rate control (Appendix A) is less stringent and suited to exploratory maps. Vertexwise maps of Procrustes-aligned coordinates inherit the smearing described in Ch. 515, so local inference should use quantities defined locally, such as thickness, log-Jacobian or distances.

## More variables than specimens

A configuration of 500 semilandmarks has 1,493 shape dimensions, and a study may have 40 specimens. Methods that look for group differences will find them, in noise.

The clearest case is **between-group PCA**, in which axes are fitted to the group means and individuals are projected onto them. The number of axes is $g-1$, so the plot is always readable. With $p$ uncorrelated variables of equal variance, $n$ specimens in $g$ groups and **no true difference**, the expected share of variance between groups in that plot is close to

$$R^2 \approx \frac{p}{p+n-g}$$

because each group mean carries noise in all $p$ dimensions while within-group scatter is seen in only $g-1$. The value rises toward one as variables are added. Cardini, O'Higgins and Rohlf (*Evol. Biol.* 2019) documented the effect on simulated and real morphometric samples, reporting 0.747 in simulation for $p=80$, $g=3$ and ten specimens per group, where the expression gives 0.748. Strong covariance between variables reduces it, because the effective dimension is smaller, but does not remove it.

```python
def bg_pca_r2(p, per_group, g=3, reps=200, seed=0, cross_validate=False):
    """Variance between groups in the between-group PCA plane, for pure noise."""
    n = g * per_group; lab = jnp.repeat(jnp.arange(g), per_group)
    onehot = jax.nn.one_hot(lab, g)
    def one(key):
        X = jax.random.normal(key, (n, p))
        def scores(w):                                   # axes from rows with w = 1
            mw = (onehot * w[:, None]).T @ X / (onehot.T @ w)[:, None]
            U = jnp.linalg.svd(mw - mw.mean(0), full_matrices=False)[2][:g - 1]
            return X - mw.mean(0), U
        if cross_validate:                               # axes never see the specimen
            full = scores(jnp.ones(n))[1]
            def held(i):
                C, U = scores(jnp.ones(n).at[i].set(0.0))
                return (C[i] @ U.T) @ (U @ full.T)       # back to common axes
            S = jax.vmap(held)(jnp.arange(n))
        else:
            C, U = scores(jnp.ones(n)); S = C @ U.T
        S = S - S.mean(0); mg = onehot.T @ S / per_group
        return per_group * jnp.sum(mg ** 2) / jnp.sum(S ** 2)
    return float(jax.lax.map(one, jax.random.split(jax.random.PRNGKey(seed), reps)).mean())

for p_, q in ((20, 40), (80, 10), (500, 10)):
    print("p=%3d, 3 groups of %2d: apparent R2 %.2f, formula %.2f, leave-one-out %.2f"
          % (p_, q, bg_pca_r2(p_, q), p_ / (p_ + 3 * q - 3),
             bg_pca_r2(p_, q, cross_validate=True)))
```

Discriminant and canonical variates analysis overfit more severely, since they also invert the within-group covariance. The same mechanism affects partial least squares, supervised embeddings and any classifier evaluated on its training data.

Rules that follow:

1. **Test in the full space first,** with a permutation test valid for $p>n$, and draw a group plot only if the test supports a difference.
2. **Show cross-validated scores,** with every fitted step, alignment included, repeated without the held-out specimen (Ch. 14, Ch. 516).
3. **State $p$, $n$ per group and the effective dimension,** for example $(\sum\lambda_i)^2/\sum\lambda_i^2$ from the covariance eigenvalues.
4. **Shrink covariance estimates** wherever an inverse is needed.
5. **Do not add variables for power without a reason.** Permutation tests remain valid as $p$ grows, and they gain power only if the added variables carry the effect.

## What to report

A shape analysis is reproducible from five items: the metric and any kernel widths, the reference shape and how it was estimated, the dimension of the space tested, the permutation scheme including blocks, and an effect size with its uncertainty. For a genetic study, two more allow the result to be used downstream: the effect as a displacement vector in released coordinates, and the reliability of the phenotype (Ch. 514, Ch. 529).
