# Chapter 517 - Size, Allometry and Growth

- [Measuring size](#measuring-size)
- [Two definitions of allometry](#two-definitions-of-allometry)
- [Allometric scores and the common allometric component](#allometric-scores-and-the-common-allometric-component)
- [Removing size](#removing-size)
- [Three allometries](#three-allometries)
- [Growth trajectories](#growth-trajectories)
  - [Longitudinal data](#longitudinal-data)
- [Reporting an engineered size change](#reporting-an-engineered-size-change)

Large animals are not scaled copies of small ones, and adults are not scaled copies of juveniles. *Allometry* is the dependence of shape on size. In most samples it is the largest single axis of shape variation and in many genetic studies it is a nuisance: a variant that makes a mouse smaller also changes its skull shape, simply because small skulls have the shape small skulls have. Whether that shape change should be reported as an effect of the variant is a causal question, and the usual technical answer, regressing out size, settles it implicitly and sometimes wrongly.

## Measuring size

**Centroid size** $S$, the root summed squared distance of the landmarks from their centroid (Ch. 515), is the standard size measure in landmark work for one statistical reason. Under small, isotropic and independent variation of landmarks around a mean form, it is the only size measure uncorrelated with shape (Bookstein, *Stat. Sci.* 1986). An observed correlation between $S$ and shape is then evidence of allometry and not an artefact of the definition.

That property is relative to a landmark scheme. Centroid size weights regions by how many landmarks they carry, so two schemes on the same specimens give different sizes and different allometries. When the question concerns the whole organism, an external measure such as body mass is better, and "size" should be named accordingly. Logarithms are the default, since growth is multiplicative and a proportional change should count equally at every scale.

## Two definitions of allometry

The morphometric literature contains two traditions, compared by Klingenberg (*Dev. Genes Evol.* 2016).

The **Gould-Mosimann** view separates size from shape and defines allometry as their covariation. Its implementation is multivariate regression of shape on log size.

The **Huxley-Jolicoeur** view keeps them together. Measurements all contain size information and covary because of it, and allometry is the first principal component of log measurements, the generalization of $y=bx^{\alpha}$. In landmark data the corresponding object is the first component of **form space**, obtained by appending $\log S$ to the shape coordinates (Mitteroecker et al., *J. Hum. Evol.* 2004), or of size-and-shape (conformation) space, obtained by superimposing without scaling.

For tangent coordinates $v_i$ the regression is

$$v_i = \alpha + \beta\,(\log S_i-\overline{\log S}) + e_i,\qquad \hat\beta = \frac{\sum_i (\log S_i-\overline{\log S})\,v_i}{\sum_i(\log S_i-\overline{\log S})^2}$$

where $\beta$ is a vector in shape space, the direction of allometric change per unit log size, and $\lVert\hat\beta\rVert^2\,\mathrm{Var}(\log S)$ over the total shape variance is the fraction explained.

Klingenberg (*Evol. Ecol.* 2022) compared the estimators on simulated data with a known allometric vector. With no residual variation all agree. With isotropic residuals, regression did as well as or better than the first component of shape space. With structured residual variation the first component of shape space degraded sharply, while regression remained stable, and the conformation-space component performed well in nearly all conditions. The recommendation is to regress when working in shape space, and to use the first component only in a space that contains size. A first principal component of *shape* should never be labelled allometry without checking its correlation with size.

## Allometric scores and the common allometric component

$\hat\beta$ is a vector and needs a scalar summary for plotting. The **regression score** projects each shape onto the direction of $\hat\beta$, $s_i = v_i^\top\hat\beta/\lVert\hat\beta\rVert$ (Drake and Klingenberg, *Proc. R. Soc. B* 2008). It retains the residual scatter along that direction, so a plot of $s_i$ against $\log S_i$ shows fit and scatter together. Plotting fitted values instead shows only the fit and always looks good.

With several groups, pooling them confounds two things: change of shape with size inside groups, and differences between groups that happen to differ in size. The **common allometric component (CAC)** is the direction estimated from pooled *within-group* covariance, after each group is centred on its own mean. It is a valid summary only if the groups share a slope.

```python
import numpy as np

def allometry(V, logS, group=None):
    """Multivariate regression of tangent coordinates V (n, p) on log size.
    With group labels, estimates the pooled within-group (common) direction."""
    g = np.zeros(len(V), int) if group is None else np.asarray(group)
    x, Vc = logS.astype(float).copy(), V.copy()
    for k in np.unique(g):
        x[g == k] -= x[g == k].mean(); Vc[g == k] -= Vc[g == k].mean(0)
    beta = x @ Vc / (x @ x)
    r2 = (x @ x) * (beta @ beta) / (Vc ** 2).sum()
    unit = beta / np.linalg.norm(beta)
    return {"beta": beta, "R2_within": r2, "score": (V - V.mean(0)) @ unit,
            "residual": V - np.outer(logS - logS.mean(), beta)}

def angle(a, b):
    c = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))

rng = np.random.default_rng(0)
p, n = 50, 60
a = rng.normal(size=p); a /= np.linalg.norm(a)            # true allometric direction
d = rng.normal(size=p); d -= (d @ a) * a; d /= np.linalg.norm(d)
g = np.repeat([0, 1], n)
logS = rng.normal(0, 0.10, 2 * n) + 0.25 * g               # group 1 is larger ...
V = np.outer(logS, 0.3 * a) + 0.15 * np.outer(g, d) + 0.004 * rng.normal(size=(2 * n, p))
print("angle to true direction: pooled over groups %.0f deg, within groups %.0f deg"
      % (angle(allometry(V, logS)["beta"], a), angle(allometry(V, logS, g)["beta"], a)))
```

The pooled regression is dominated by the group difference, a direction orthogonal to allometry here by construction, and the within-group estimate recovers the allometric direction.

## Removing size

Size correction takes the residuals from the regression, or equivalently adds log size as a covariate. The operation is trivial and its interpretation depends on assumptions that should be checked each time.

**Slopes may differ.** If groups have different allometric directions or rates, no common correction exists, and the group difference depends on the size at which it is evaluated. Two trajectories may cross, diverge or run parallel. Test the size-by-group interaction before anything else. If it is present, compare predicted shapes at a stated size, within the range where both groups have data.

**Ranges may not overlap.** Correcting a mutant whose largest individual is smaller than the smallest wild type extrapolates both regressions. The data contain no information on what a wild type of mutant size looks like at that stage. A younger wild type of matching size is a different comparison, and usually the more informative one.

**Size may be on the causal path.** If a genotype changes growth and growth changes shape, size mediates the effect. Unadjusted estimates give the total effect, and adjusted estimates the part not passing through size. Both are legitimate. The adjusted estimate is not "the effect corrected for a confounder", because size is not a confounder of genotype and shape: it is not a cause of genotype.

**Size may be a collider.** When genotype affects size, and other causes influence both size and shape, conditioning on size opens a path between genotype and shape that did not exist. In genome-wide association, adjusting outcome $Y$ for a heritable covariate $C$ biases the estimated effect by approximately $-\beta_C\,\rho_{CY}$, where $\beta_C$ is the variant's effect on the covariate and $\rho_{CY}$ the correlation of covariate and outcome (Aschard et al., *Am. J. Hum. Genet.* 2015). The same analysis suggested that about half of the reported associations with waist-hip ratio adjusted for body mass index were influenced by the variant's association with body mass index. A shape GWAS adjusted for size (Ch. 531) will therefore report size loci as shape loci with the opposite sign. The safeguard is to report adjusted and unadjusted results side by side, together with each lead variant's effect on size.

```python
def shape_effect(n=200_000, b_size=0.10, b_shape=0.0, u=0.6, seed=1):
    """Variant affects size only. U (nutrition, polygenic background) affects
    size and shape. Returns the variant's estimated effect on shape without and
    with adjustment for size, and the predicted bias -b_size * rho."""
    r = np.random.default_rng(seed)
    g = r.normal(size=n); U = r.normal(size=n)
    size = b_size * g + u * U + np.sqrt(1 - b_size**2 - u**2) * r.normal(size=n)
    shape = b_shape * g + u * U + np.sqrt(1 - b_shape**2 - u**2) * r.normal(size=n)
    raw = g @ shape / (g @ g)
    D = np.stack([g, size], 1)
    adj = np.linalg.lstsq(D, shape, rcond=None)[0][0]
    return raw, adj, -b_size * np.corrcoef(size, shape)[0, 1]

print("unadjusted %.3f, size-adjusted %.3f, predicted bias %.3f" % shape_effect())
```

The variant has no effect on shape, and adjustment creates one of the predicted size.

**Size is measured with error.** Error in the covariate flattens the slope, and some allometric shape variation stays in the residuals. The groups then still differ along the allometric direction after correction, in proportion to their size difference.

A practical sequence covers these cases: test for heterogeneous slopes, inspect the overlap of ranges, report the effect on size, report shape effects with and without adjustment, and state the angle between the genotype effect and the allometric vector. A genotype whose shape effect lies at a small angle to $\hat\beta$ is adequately described as a growth phenotype.

## Three allometries

| Level | Variation across | Estimates |
|---|---|---|
| Static | Individuals at one developmental stage | Covariation of size and shape within a population |
| Ontogenetic | Stages of growth | The path individuals follow |
| Evolutionary | Species or population means | Covariation across divergence |

They are often assumed to coincide and need not. A static sample of adults mixes individuals that differ in growth rate, growth duration and starting point, and its slope is an average over those causes. Substituting it for ontogeny is a cross-sectional estimate of a longitudinal quantity. Evolutionary allometry needs phylogenetic correction as well, because species means are not independent (Ch. 534).

## Growth trajectories

With staged or repeated measurements, a group is described by an ordered set of mean shapes, a path in shape space. Phenotypic trajectory analysis compares three attributes of such paths (Collyer and Adams, *Hystrix* 2013): **magnitude**, the path length, meaning how much change; **direction**, the angle between first principal axes or between start-to-end vectors; and **shape**, the Procrustes distance between the paths treated as configurations themselves.

These map onto developmental hypotheses. Extension or truncation of a shared path is a change in the duration or rate of growth, the classical heterochronies. Parallel offset paths place the divergence before the first sampled stage. A difference in direction means that growth itself has changed and cannot be reduced to timing. Across 268 crania of humans and four great apes, Mitteroecker et al. (2004) found human infants already markedly different from the apes around birth, while the apes overlapped at that age and diverged postnatally, and concluded that heterochrony alone explains neither pattern.

Angles need care in high dimension. Two random directions in $p$ dimensions are nearly perpendicular, with $\cos\theta$ of standard deviation $1/\sqrt p$, so an angle of 60° between two 53-dimensional vectors is strong evidence of similarity and not of difference. Noise acts in the opposite sense. Estimation error adds independent random components to each vector and widens the angle, so two groups with *identical* trajectories show a substantial angle in small samples. An angle is interpretable only against its null distribution, obtained by permuting residuals from a model with a shared trajectory.

```python
def trajectory_test(V, stage, group, n_perm=999, seed=0):
    """Compare the start-to-end shape change of two groups. Null model: a common
    stage effect plus a group offset; residuals of that model are permuted.
    Returns observed angle and magnitude difference with permutation p-values."""
    r = np.random.default_rng(seed)
    st = (stage == stage.max()).astype(float); gr = group.astype(float)
    X0 = np.stack([np.ones(len(V)), st, gr], 1)
    F = X0 @ np.linalg.lstsq(X0, V, rcond=None)[0]; E = V - F
    def stat(Y):
        v = [Y[(group == k) & (st == 1)].mean(0) - Y[(group == k) & (st == 0)].mean(0)
             for k in (0, 1)]
        return angle(*v), abs(np.linalg.norm(v[0]) - np.linalg.norm(v[1]))
    obs = np.array(stat(V))
    null = np.array([stat(F + E[r.permutation(len(V))]) for _ in range(n_perm)])
    pval = (1 + (null >= obs).sum(0)) / (n_perm + 1)
    return obs, np.median(null, 0), pval

m = 12                                                     # specimens per cell
group = np.repeat([0, 1], 2 * m); stage = np.tile(np.repeat([0, 1], m), 2)
grow = rng.normal(size=p); grow *= 0.06 / np.linalg.norm(grow)
noise = lambda: 0.02 * rng.normal(size=(4 * m, p))
same = np.outer(stage, grow) + noise()
turned = 0.7 * grow + 0.7 * 0.06 * d
diff = np.where(group[:, None] == 1, np.outer(stage, turned), np.outer(stage, grow)) + noise()
for name, Y in (("same trajectory", same), ("rotated trajectory", diff)):
    o, med, pv = trajectory_test(Y, stage, group)
    print("%-18s angle %.0f deg (null median %.0f), p = %.3f" % (name, o[0], med[0], pv[0]))
```

The first case shows a large angle with identical true trajectories, and the permutation distribution shows it to be unremarkable.

### Longitudinal data

Cross-sectional stages estimate the mean path. Repeated scans of the same individuals estimate the distribution of paths, which is the quantity a growth intervention changes. Two additions are needed: random effects for individual level and rate, and an explicit time alignment, because individuals pass through the same stages at different ages. Age is a poor clock in development, and staging by shape itself is an alternative (Ch. 535). In deformation-based analyses the same decomposition is expressed as a parallel transport of each individual's growth vector to a common reference (Ch. 519).

## Reporting an engineered size change

A construct that alters growth, such as an *Igf1r* allele or a growth-plate enhancer edit, needs four numbers reported together: the change in centroid size, the angle between its shape effect and the wild-type ontogenetic direction, the residual shape distance from wild types matched on size, and the residual distance from wild types matched on age. If the shape effect is aligned with ontogeny and vanishes under size matching, the edit scales or delays growth. If it survives both matchings, the edit has changed the pattern of growth, and the interpretation passes to developmental mechanism (Ch. 443, Ch. 535).
