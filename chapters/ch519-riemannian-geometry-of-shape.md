# Chapter 519 - Riemannian Geometry of Shape

- [Two places to put a metric](#two-places-to-put-a-metric)
  - [Quotients](#quotients)
- [Any metric from its cometric](#any-metric-from-its-cometric)
- [When distance vanishes](#when-distance-vanishes)
- [Elastic metrics on curves and surfaces](#elastic-metrics-on-curves-and-surfaces)
- [Comparing vectors at different points](#comparing-vectors-at-different-points)
- [Curvature and its consequences](#curvature-and-its-consequences)
- [Choosing and reporting a metric](#choosing-and-reporting-a-metric)

Statistics needs a distance, an average and a direction. On a vector space they come free and consistent with one another. Spaces of shapes are not vector spaces: the midpoint of two surfaces, taken coordinate by coordinate, need not be a surface of the same kind. A Riemannian metric restores all three by assigning a cost to infinitesimal deformations and deriving everything else from it. The metric is a modelling choice with biological content, since it declares which deformations are small.

The exponential and logarithm maps and geodesic interpolation are defined in Appendix A. This chapter covers what is specific to shape: where the metric comes from, how it can fail in infinite dimension, how vectors are compared between points, and what curvature does to an analysis.

## Two places to put a metric

**Outer metrics** charge for deforming the ambient space. A right-invariant metric on diffeomorphisms, $\lVert v\rVert_V^2=\int\langle Lv,v\rangle\,dx$ with $L$ a differential operator, prices a velocity field $v$. The cost of moving a shape is the cheapest field that moves it. Tissue between and around structures takes part, structures cannot interpenetrate, and several organs are handled together. This is the metric of LDDMM (Ch. 523).

**Inner metrics** charge for deforming the object itself, as a thin elastic sheet or rod with nothing around it. Stretching, shearing and bending of the surface are priced separately. Two parts of the surface may pass through each other, because the metric does not see the space between them.

The difference is biological. Growth of an organ embedded in resisting tissue resembles the outer model. Bending of a free sheet, or change of a bone's surface through deposition, resembles the inner one. Neither is a mechanical simulation, and both are used mainly because they yield geodesics.

### Quotients

Either way, the space of interest is a quotient: configurations modulo rotation, parametrized surfaces modulo reparametrization, or diffeomorphisms modulo those that fix the template. If the metric upstairs is invariant under the group, it descends. At each point the tangent space splits into the **vertical** directions, along the group orbit, and the **horizontal** directions, orthogonal to it. Geodesics that start horizontal stay horizontal and project to geodesics of the quotient. Computation is therefore done upstairs with horizontal vectors, where formulas are simple. For Kendall's space the vertical part of a tangent vector $W$ at pre-shape $Z$ is $ZA$, with $A$ antisymmetric and determined by a Sylvester equation $Z^\top Z A + A Z^\top Z = Z^\top W - W^\top Z$.

## Any metric from its cometric

A finite-dimensional shape metric is often easiest to specify through its inverse. For landmarks $q=(q_1,\dots,q_k)$ moved by fields with reproducing kernel $\kappa$, the cheapest field matching velocities $\dot q$ gives

$$\langle \dot q,\dot q\rangle_q=\dot q^\top \mathbf{K}(q)^{-1}\dot q,\qquad \mathbf{K}(q)_{ij}=\kappa(q_i,q_j)\,I_m$$

With $p=\mathbf K(q)^{-1}\dot q$ the momentum, geodesics are the trajectories of the Hamiltonian $H(q,p)=\tfrac12 p^\top \mathbf K(q)\,p$, namely $\dot q=\partial_pH$ and $\dot p=-\partial_qH$. No Christoffel symbols are needed, and automatic differentiation supplies both derivatives. The following code takes any cometric and returns its exponential and logarithm.

```python
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

def make_geometry(cometric, steps=40):
    """exp and log for the Riemannian metric whose inverse is cometric(q)."""
    H = lambda q, p: 0.5 * p @ cometric(q) @ p
    Hq, Hp = jax.grad(H, 0), jax.grad(H, 1)
    field = lambda s: (Hp(*s), -Hq(*s))
    h = 1.0 / steps
    shift = lambda s, k, c: jax.tree.map(lambda a, b: a + c * b, s, k)

    def rk4(s, _):
        k1 = field(s); k2 = field(shift(s, k1, h / 2))
        k3 = field(shift(s, k2, h / 2)); k4 = field(shift(s, k3, h))
        return jax.tree.map(lambda a, b, c, d, e: a + h / 6 * (b + 2 * c + 2 * d + e),
                            s, k1, k2, k3, k4), None

    def exp(q, v):
        p = jnp.linalg.solve(cometric(q), v)
        return jax.lax.scan(rk4, (q, p), None, length=steps)[0][0]

    def log(q, y, iters=12):
        """Newton shooting: solve exp_q(v) = y. Valid inside the injectivity
        radius; beyond it the root found need not be the shortest path."""
        J = jax.jacfwd(exp, 1)
        newton = lambda v, _: (v - jnp.linalg.solve(J(q, v), exp(q, v) - y), None)
        return jax.lax.scan(newton, y - q, None, length=iters)[0]

    norm = lambda q, v: jnp.sqrt(v @ jnp.linalg.solve(cometric(q), v))
    return jax.jit(exp), jax.jit(log), jax.jit(norm)

def landmark_cometric(m, sigma=1.0):
    def K(q):
        x = q.reshape(-1, m)
        d2 = ((x[:, None] - x[None]) ** 2).sum(-1)
        return jnp.kron(jnp.exp(-d2 / (2 * sigma ** 2)), jnp.eye(m))
    return K

exp, log, norm = make_geometry(landmark_cometric(2))
q0 = jnp.array([0.0, 0.0, 1.0, 0.0, 0.3, 1.0])        # three planar landmarks
q1 = jnp.array([0.4, -0.2, 1.3, 0.5, 0.1, 1.4])
v = log(q0, q1)
print("exp inverts log to", float(jnp.abs(exp(q0, v) - q1).max()))
print("distance forward %.6f, backward %.6f" % (norm(q0, v), norm(q1, log(q1, q0))))
```

The logarithm is a boundary-value problem and is the expensive half. For images and dense surfaces, the exact constraint is relaxed to a data term and solved by gradient descent on the initial momentum, which is registration by geodesic shooting (Ch. 523).

## When distance vanishes

In finite dimension distinct points are always a positive distance apart. For curves, surfaces and diffeomorphisms this can fail. The most natural inner metric on curves, the reparametrization-invariant $L^2$ metric $\int\langle h,h\rangle\,ds$, gives distance **zero** between any two curves (Michor and Mumford, *Doc. Math.* 2005; *J. Eur. Math. Soc.* 2006). The construction moves the curve while making it zigzag finely. Motion along the curve is free, so the normal speed falls in proportion to the added length and, being squared, the total cost can be made arbitrarily small. An optimizer working with this metric on ever finer meshes finds ever shorter nonsense paths.

Penalizing derivatives removes the problem. For right-invariant Sobolev metrics $H^s$ on diffeomorphisms, geodesic distance is positive for $s\ge1$ and vanishes for $s<\tfrac12$. On a closed manifold of dimension $d$ the space is geodesically complete for $s\ge(d+3)/2$, so geodesics can be shot for any time without breaking down (Bauer, Bruveris and Michor, arXiv:1305.1150). In practice a kernel at least once continuously differentiable is what guarantees that landmark or image geodesics exist and that points never collide. Michor and Mumford conjectured that vanishing distance goes with unbounded sectional curvature. The relation has been proved in special cases, and one direction holds for Banach manifolds with locally bounded curvature that admit local geodesic balls (arXiv:2611.20941), but the general statement remains open.

The practical test for any implementation is mesh refinement: a distance that keeps falling as the mesh is refined does not have a positive limit to converge to.

## Elastic metrics on curves and surfaces

For curves, a first-order metric with particular weights on stretching and bending becomes flat under the **square-root velocity** transform $c\mapsto \dot c/\sqrt{\lVert\dot c\rVert}$, so geodesics for parametrized curves are straight lines, and only the optimal reparametrization has to be found, by dynamic programming (Srivastava et al., *IEEE Trans. Pattern Anal. Mach. Intell.* 2011).

The surface analogue, the **square-root normal field** $\sqrt{a}\,n$, is fast to compute and is not injective, so distinct surfaces can have identical fields. Its distance is a first-order approximation to a geodesic distance and can degenerate. Second-order metrics repair this. The family of Hartman et al. (*Int. J. Comput. Vis.* 2023; arXiv:2204.04238) has the form

$$G = a_0\,(\text{displacement}) + a_1(\text{shear}) + b_1(\text{area change}) + c_1(\text{normal bending}) + d_1(\text{parameter rotation}) + a_2\lVert\Delta h\rVert^2$$

with non-negative weights. The Laplacian term prevents the spikes that first-order matching produces. Unregistered meshes are handled by replacing the endpoint constraint with a varifold term (Ch. 518), and spatially varying weights allow a structure present in only one of the two surfaces to be removed instead of shrunk to nothing.

The weights are the biology in the model. Large $b_1$ with small $c_1$ describes a sheet that bends easily and resists growth, large $c_1$ with small $b_1$ one that expands without folding. Distances under the two rank specimens differently, and default weights are not neutral.

## Comparing vectors at different points

A growth vector estimated for one individual lives in the tangent space at that individual's baseline shape. Averaging growth vectors over individuals, or applying a mean change to a new baseline, requires moving vectors between tangent spaces. **Parallel transport** along a geodesic does this without stretching or rotating the vector relative to the metric.

Closed forms are rare. **Pole ladder** needs only exp and log. To carry $u$ from $x_0$ to $x_1$, shoot to $\exp_{x_0}(u)$, reflect that point through the midpoint of the geodesic from $x_0$ to $x_1$, and take $-\log_{x_1}$ of the image. Repeating over $n$ segments gives error $O(1/n^2)$, and the scheme is exact in one step on symmetric spaces such as spheres (Guigui and Pennec, *Found. Comput. Math.* 2022; arXiv:2007.07585). The older Schild's ladder has the same order at about twice the cost, and Jacobi-field (fanning) schemes converge as $1/n$.

```python
def pole_ladder(exp, log, x0, x1, u, n):
    """Parallel transport of u along the geodesic x0 -> x1 with n rungs."""
    w = log(x0, x1)
    p = exp(x0, u / n)
    for i in range(n):
        mid = exp(x0, w * (2 * i + 1) / (2 * n))
        p = exp(mid, -log(mid, p))                      # reflect through mid
    return (-1) ** n * n * log(x1, p)

u = jnp.array([0.3, 0.1, -0.2, 0.2, 0.1, -0.3])
ref = pole_ladder(exp, log, q0, q1, u, 64)
print("norm before %.6f, after transport %.6f" % (norm(q0, u), norm(q1, ref)))
for n in (1, 2, 4, 8):
    e = jnp.linalg.norm(pole_ladder(exp, log, q0, q1, u, n) - ref)
    print("rungs %d  error %.1e" % (n, e))
```

The norm is preserved, and each doubling of the rungs divides the error by about four.

Two warnings apply. Transport depends on the path, so moving vectors from each subject to a template along subject-to-template geodesics differs from going through an intermediate atlas, by an amount set by the curvature. And transport preserves the metric's idea of size, not anatomy's. A vector describing 5% thickening of a cortex, transported to a subject with a cortex twice as thick, is not a 5% thickening there. When the biological quantity is a relative volume change, transporting the scalar log-Jacobian is the better-defined operation.

## Curvature and its consequences

**Sectional curvature** $K$ measures how geodesics leaving a point spread. For unit orthogonal directions $u,w$ and small $t$,

$$d\big(\exp_x(tu),\exp_x(tw)\big)^2 = 2t^2-\tfrac{K}{3}t^4+O(t^5)$$

Positive curvature makes geodesics converge, so tangent-space distances overestimate true ones, and negative curvature does the opposite.

The two landmark geometries differ in sign. Kendall's shape spaces have positive curvature: the pre-shape sphere has curvature 1, and passing to a quotient can only raise it (O'Neill's formula), up to 4 in the planar case and without bound near singular configurations in space. Landmark spaces with a diffeomorphism metric have both signs. For two landmarks on a line at separation $\rho$, with kernel $\gamma$ and $\gamma_0=\gamma(0)$, Micheli, Michor and Mumford (*SIAM J. Imaging Sci.* 2012) give

$$K(\rho)=\frac{\gamma_0-\gamma(\rho)}{\gamma_0+\gamma(\rho)}\,\gamma''(\rho)-\frac{2\gamma_0-\gamma(\rho)}{(\gamma_0+\gamma(\rho))^2}\,\gamma'(\rho)^2$$

The definition by spreading geodesics turns this into a test of the code above:

```python
def curvature(exp, log, norm, G, x, u, w, t=0.05):
    """Sectional curvature of span(u, w) from the spread of two geodesics."""
    ip = lambda a, b: a @ jnp.linalg.solve(G(x), b)
    u = u / jnp.sqrt(ip(u, u)); w = w - ip(u, w) * u; w = w / jnp.sqrt(ip(w, w))
    a, b = exp(x, t * u), exp(x, t * w)
    return 3 * (2 * t ** 2 - norm(a, log(a, b)) ** 2) / t ** 4

G1 = landmark_cometric(1); e1, l1, n1 = make_geometry(G1)
g = lambda r: jnp.exp(-r ** 2 / 2)
g1, g2 = jax.grad(g), jax.grad(jax.grad(g))
for r in (0.5, 1.0, 1.53, 2.5):
    exact = (1 - g(r)) / (1 + g(r)) * g2(r) - (2 - g(r)) / (1 + g(r)) ** 2 * g1(r) ** 2
    K = curvature(e1, l1, n1, G1, jnp.array([0.0, r]), jnp.array([1.0, 0.0]),
                  jnp.array([0.0, 1.0]))
    print("separation %.2f sigma: numerical K %+.4f, closed form %+.4f" % (r, K, exact))
```

Curvature is negative for landmarks closer than about 1.5 kernel widths and positive beyond. The positive part has an interpretation. Two distant points that must travel the same way can either move independently or draw together, share the cost of one flow, and separate at the end. When the two strategies cost the same, two geodesics join the same shapes, and the registration has two equally good answers. In three dimensions a second source appears when points must pass around each other and can do so on any side.

Four consequences matter in analysis.

**The logarithm is not always unique.** Beyond the cut locus several shortest paths exist, and nearby data give discontinuously different vectors. Large deformations with small kernels are where this occurs, and the symptom is a registration whose result depends on initialization.

**Means may not be unique.** The Fréchet mean is guaranteed unique only if the data lie in a ball whose radius is bounded by the curvature (Ch. 520).

**Linearization errors depend on direction.** Tangent PCA at the mean distorts distances between specimens far from the mean and from each other, by the relative amount $K t^2/12$ for two specimens at distance $t$ in orthogonal directions.

**Negative curvature amplifies.** Geodesics diverge, so a small error in initial momentum grows along the path, and extrapolating a growth trajectory beyond the data is less reliable than its fit suggests.

## Choosing and reporting a metric

| Question | Metric | Main free parameter |
|---|---|---|
| Homologous points, small variation | Procrustes (Ch. 515) | None |
| Volumes or several structures together | Right-invariant Sobolev or kernel (Ch. 523) | Kernel width $\sigma$ |
| Curves: sutures, outlines, tracts | Square-root velocity | Relative cost of bending |
| Single surfaces, varied tessellation | Second-order elastic | Weights $a_i,b_1,c_1,d_1$ |
| Mechanics is the question | Elasticity, not a shape metric (Ch. 537) | Measured moduli |

A result that holds for one metric only is a result about that metric. The parameter with the largest effect is almost always a length scale, because it sets the boundary between local and global change, and it should be varied over a factor of two in each direction before a conclusion is stated. Metric values have no absolute meaning and are comparable only under identical settings, which excludes comparing distances across published studies that used different kernels.
