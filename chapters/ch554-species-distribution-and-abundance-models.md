# Chapter 554 - Species Distribution and Abundance Models

- [N-mixture models](#n-mixture-models)
- [Presence-only data](#presence-only-data)
- [Methods and benchmarks](#methods-and-benchmarks)
- [Remote-sensing covariates](#remote-sensing-covariates)
- [Validation](#validation)
- [What forecasts can support](#what-forecasts-can-support)

A distribution model relates records of a species to environmental conditions and predicts where else it may occur. Four quantities are routinely confused in its output: abundance, probability of occupancy, relative intensity of occurrence, and relative intensity of *records*. Which one a model estimates is decided by how the data were collected, and no algorithm changes it.

| Data | Estimable without further assumptions |
|---|---|
| Presences only, unknown effort | relative intensity of records |
| Presences only, effort modelled | relative intensity of individuals, up to a constant |
| Detection/non-detection, one visit | occupancy multiplied by detection |
| Detection/non-detection, repeat visits | occupancy and detection |
| Repeat counts, unmarked | an abundance index; abundance only under strong assumptions |
| Marked individuals or distances | abundance and density |

Occupancy likelihoods with imperfect detection, multi-scale designs and false positives are developed in Ch. 101. Density from marked or identified individuals is in Ch. 550, and from camera encounter rates in Ch. 549.

## N-mixture models

Counting is cheaper than marking, and the N-mixture model (Royle, *Biometrics* 2004, 60:108) offers abundance from counts alone. Site *i* holds N<sub>i</sub> ~ Poisson(λ<sub>i</sub>) individuals, each detected independently with probability *p* on every visit, so counts are binomial draws from a fixed N<sub>i</sub>. Repeat visits separate λ from *p* because binomial sampling fixes how much visits to one site should vary: a high mean with little variation implies high detection.

That information is entirely in the variance, and anything else that affects variance is read as low detection.

```python
import functools
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln, logsumexp

jax.config.update("jax_enable_x64", True)


@functools.partial(jax.jit, static_argnums=2)
def nmix_nll(par, y, K):
    """Marginal negative log likelihood; y has shape sites x visits."""
    lam, p = jnp.exp(par[0]), jax.nn.sigmoid(par[1])
    N = jnp.arange(K + 1.0)
    log_prior = N * jnp.log(lam) - lam - gammaln(N + 1)
    ok = N[None, None] >= y[..., None]
    d = jnp.where(ok, N[None, None] - y[..., None], 0.0)
    lb = (gammaln(N + 1)[None, None] - gammaln(y + 1)[..., None] - gammaln(d + 1)
          + y[..., None] * jnp.log(p) + d * jnp.log1p(-p))
    return -logsumexp(log_prior + jnp.where(ok, lb, -jnp.inf).sum(1), axis=1).sum()


def fit_nmix(y, K=250):
    """Damped Newton on (log lambda, logit p), using |H| to guarantee descent."""
    g = jax.jit(jax.value_and_grad(nmix_nll), static_argnums=2)
    H = jax.jit(jax.hessian(nmix_nll), static_argnums=2)
    par = jnp.array([jnp.log(y.mean() / 0.4), jnp.log(0.4 / 0.6)])
    for _ in range(40):
        v, gr = g(par, y, K)
        w, V = jnp.linalg.eigh(H(par, y, K))
        step = V @ ((V.T @ gr) / jnp.maximum(jnp.abs(w), 1e-3))
        t = 1.0
        while nmix_nll(par - t * step, y, K) > v and t > 1e-4:
            t /= 2
        par = par - t * step
        if jnp.abs(t * step).max() < 1e-6:
            break
    return float(jnp.exp(par[0])), float(jax.nn.sigmoid(par[1]))


rng = np.random.default_rng(1)
sites, visits, lam, p = 150, 5, 30.0, 0.4
def simulate(kind):
    N = rng.poisson(lam, sites)[:, None]
    if kind == "detection varies":                        # sd 0.05 between visits
        pv = np.clip(rng.normal(p, 0.05, (sites, visits)), 0.01, 0.99)
        return rng.binomial(N, pv)
    y = rng.binomial(N, p, (sites, visits))
    return y + rng.binomial(y, 0.05) if kind == "5% counted twice" else y


for kind in ("assumptions hold", "detection varies", "5% counted twice"):
    est = np.array([fit_nmix(jnp.asarray(simulate(kind), float)) for _ in range(8)])
    print(f"{kind:17s} abundance {np.median(est[:, 0]):5.1f} (true 30) "
          f"detection {np.median(est[:, 1]):.2f} (true 0.40)")
```

The perturbations are too small to notice in the field. Link et al. (*Biometrics* 2018, 74:1547) quantified this: with 100 individuals per site and three visits, counting 2% of individuals twice, or detection varying between visits with a standard deviation of 0.02, each added close to 20% to estimated abundance, while a goodness-of-fit test had power near 0.2 to notice. Barker et al. (*Biometrics* 2018, 74:369) showed that models without a detection process can be practically indistinguishable from N-mixture models on the same counts, and recommended treating counts as indices of relative abundance unless auxiliary data, such as marks or recaptures, inform detection. A screen of 137 Swiss bird datasets reached a more favourable conclusion about the narrower question of numerical identifiability: Poisson and zero-inflated Poisson versions were almost always identifiable, while negative binomial versions failed in about a quarter of cases, often with the lowest AIC and very high abundance estimates (Kéry, *Ecology* 2018, 99:281). Identifiability given the assumptions and robustness to their failure are separate properties, and field counts need both.

## Presence-only data

Most records of most species are presences without a protocol: museum specimens, atlas entries, app photographs. The natural model is an inhomogeneous Poisson point process with log intensity α + β<sup>⊤</sup>x(s). MaxEnt, the most widely used method, is the same model. Its maximum-entropy solution equals the Poisson likelihood solution, with an intercept that depends on grid resolution and diverges as cells shrink (Renner and Warton, *Biometrics* 2013, 69:274). It follows that background points are quadrature points for an integral, that their number should be increased until the likelihood stabilizes, and that raw outputs are never probabilities of presence.

Records are a thinned version of the true pattern. If an individual at *s* is recorded with probability b(s) = exp(γ + δ<sup>⊤</sup>z(s)), the observed intensity is

log λ<sub>obs</sub>(s) = (α + γ) + β<sup>⊤</sup>x(s) + δ<sup>⊤</sup>z(s).

Only the sum of the intercepts is identified, so absolute abundance is out of reach. Slopes are identified only for covariates that act on one process. Distance to road may be avoided by the animal and favoured by the observer, and presence-only data cannot divide the effect. Changing the link function for thinning can make the intercepts formally identifiable, but simulations at low detection still gave intercept biases that sometimes exceeded 100% (arXiv:2610.29365).

Three corrections are used. Effort covariates can be included in fitting and held constant in prediction. Target-group background replaces random background with the locations of records of similar species collected by the same people, so that shared bias cancels. And structured survey data can be fitted jointly, with a common β and a bias term in the presence-only part alone.

```python
def smooth_field(n, length, rng):
    f = np.fft.fftfreq(n)
    k2 = f[:, None] ** 2 + f[None] ** 2
    z = np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n)))
                     * np.exp(-2 * (np.pi * length) ** 2 * k2)).real
    return (z - z.mean()) / z.std()


def poisson_glm(X, y, w=None):
    """Point-process fit on a grid, by iteratively reweighted least squares.
    w is the quadrature weight, here the background effort in each cell."""
    w = np.ones(len(y)) if w is None else w
    X = np.c_[np.ones(len(y)), X]; b = np.zeros(X.shape[1])
    b[0] = np.log(y.sum() / w.sum())
    for _ in range(30):
        mu = w * np.exp(X @ b)
        b = b + np.linalg.solve(X.T @ (mu[:, None] * X), X.T @ (y - mu))
    return b[1:]


n = 120
x = smooth_field(n, 6, rng)                                        # rainfall
road = 0.6 * x + 0.8 * smooth_field(n, 6, rng)                     # access, correlated
beta, delta = 0.7, 1.2
draw = lambda b, total: rng.poisson(total * np.exp(b * x + delta * road)
                                    / np.exp(b * x + delta * road).sum()).ravel()
focal = draw(beta, 800)
others = sum(draw(b, 1500) for b in rng.normal(0.0, 0.5, 20))      # target group
xf, rf = x.ravel(), road.ravel()
print("rainfall effect, true %.2f" % beta)
print("  random background        %.2f" % poisson_glm(xf[:, None], focal)[0])
print("  access as a covariate    %.2f" % poisson_glm(np.c_[xf, rf], focal)[0])
print("  target-group background  %.2f" % poisson_glm(xf[:, None], focal, others + 1e-9)[0])
wet = sum(draw(b, 1500) for b in rng.normal(0.8, 0.3, 20))
print("  target group of wet-habitat species  %.2f"
      % poisson_glm(xf[:, None], focal, wet + 1e-9)[0])
```

Target-group background estimates preference relative to the group. When the group shares the focal species' preference, the correction removes the signal with the bias. It also cannot tell an inaccessible area from one where the whole group is scarce (Fithian et al., *Methods Ecol. Evol.* 2015, 6:424). Those authors pooled presence-only and survey data for 36 eucalypt species under the assumption that observer bias is proportional across species. The fitted bias varied by a factor of about 10,000 between Sydney and the inland, and pooling helped most where a species' own survey data were few. Adding biased records without modelling the bias can make a survey-based model worse.

## Methods and benchmarks

The standard comparison trains on presence-only records and tests on independent presence–absence surveys for 225 species in six regions. In the 2022 rerun of 21 approaches, an ensemble of tuned lasso, additive, MaxEnt, boosted-tree and down-sampled random-forest models ranked first, and down-sampled random forest second (Valavi et al., *Ecol. Monogr.* 2022, 92:e01486). The handling of class imbalance mattered as much as the algorithm: down-sampling background points raised random forest from 0.648 to 0.730 in mean AUC, against a mean of 0.709 over all methods. Tuning MaxEnt gave no significant gain over defaults on that benchmark.

Tabular foundation models have reached the same plateau. An untuned TabPFN scored 0.732, the same as the five-model ensemble, against 0.728 for MaxEnt, with a difference that was not significant; a version fine-tuned on the other regions scored 0.736. Its calibration was better, with a median slope of 0.78 against 0.33. On virtual species with environmentally biased records it was worse than MaxEnt by 0.05 to 0.07 (2026, bioRxiv 10.64898/2026.11.06.765003). A narrow band of scores across very different learners indicates a limit set by the data.

Deep multi-species networks learn one representation for thousands of species, so that rare ones borrow strength from common ones. In a benchmark with 89.8 million plant records for 5,771 species and 53,336 expert vegetation plots for testing, an optimized network and per-species random forests tied at 85.8% and 85.9% AUC. The network needed thinning, subsampling and target-group weighting to get there, up from 83.3%, and its largest gains were for the most data-deficient species. Random forests stayed ahead for species in poorly sampled regions that are recorded often when anyone visits (arXiv:2609.31082). Averages over species hide these differences, so results should be reported by strata of record number and sampling effort.

## Remote-sensing covariates

Interpolated climate surfaces are smooth and coarse, and for many species the missing predictor is habitat. Optical and radar imagery supplies land cover, phenology and vegetation structure at 10–30 m, and spaceborne lidar samples canopy height. Learned embeddings compress a year of multi-sensor imagery into a vector per pixel. In a model of about 100,000 species trained on 2 billion thinned records, adding 64-dimensional satellite embeddings to coordinates raised extrapolation skill in held-out spatial blocks from 0.076 to 0.115 in normalized ranking score. Embeddings alone beat bioclimatic variables alone, 0.090 against 0.062, and adding climate to the embeddings gave no measurable improvement (arXiv:2611.00284).

Three cautions apply. Covariate resolution must match the positional error of the records, since a 10 m pixel is meaningless for a specimen georeferenced to the nearest village. Imagery from 2024 does not describe the habitat of a 1987 record. And an embedding describes the present surface with no future values, so a model that depends on it can map and cannot project. The authors of the 100,000-species model state that it represents no temporal dynamics.

Remote-sensing products are often themselves model outputs with spatially structured errors, trained on some of the same covariates. Treating a predicted land-cover class as an observation propagates those errors without trace.

## Validation

Nearby sites resemble each other in environment, species and sampling. Under random cross-validation a flexible model can score well by interpolating, whatever its covariates mean.

```python
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier

n = 90


def cv_auc(X, y, ii, jj, scheme):
    score = np.zeros(len(y))
    fold = (rng.integers(0, 9, len(y)) if scheme == "random"
            else (ii // 30) * 3 + jj // 30)
    for f in range(9):
        train = fold != f
        if scheme == "buffered":                    # drop sites within 15 cells
            a, b = divmod(f, 3)
            di = np.maximum(a * 30 - ii, ii - a * 30 - 29)
            dj = np.maximum(b * 30 - jj, jj - b * 30 - 29)
            train = np.maximum(di, dj) > 15
        knn = KNeighborsClassifier(15, weights="distance").fit(X[train], y[train])
        score[fold == f] = knn.predict_proba(X[fold == f])[:, 1]
    return roc_auc_score(y, score)


auc = []
for _ in range(20):                                 # twenty species
    species = smooth_field(n, 6, rng) + 0.4 * rng.normal(size=(n, n)) > 0.3
    meaningless = np.stack([smooth_field(n, 6, rng) for _ in range(8)], -1)
    ii, jj = rng.integers(0, n, (2, 900))
    X, y = meaningless[ii, jj], species[ii, jj].astype(int)
    auc.append([cv_auc(X, y, ii, jj, s) for s in ("random", "blocks", "buffered")])
print("covariates unrelated to the species | mean AUC: random folds %.2f, "
      "adjacent blocks %.2f, buffered blocks %.2f" % tuple(np.mean(auc, 0)))
```

The covariates are random fields with no connection to the species, so the correct answer is 0.5. Adjacent blocks still leak across their borders, and only a buffer wider than the correlation range removes the apparent skill. For real data, a map of central African forest biomass fell from an R² of 0.53 under random cross-validation to 0.14 under spatial cross-validation, with near-zero skill more than about 100 km from training data (Ploton et al., *Nat. Commun.* 2020, 11:4540). For 190 North American land birds, environmental models explained 32% of the variance in abundance on average, less than the 43% explained by averaging neighbouring survey routes with no environmental data at all (Bahn and McGill, *Glob. Ecol. Biogeogr.* 2007, 16:733). Beating spatial interpolation is therefore the minimum evidence that a model has learned a niche.

Spatial blocking answers a different question and is not automatically correct. Wadoux et al. (*Ecol. Model.* 2021, 457:109692) sampled a known biomass map 500 times and compared estimated with true map error. Random cross-validation was nearly unbiased when samples were spread over the map and too optimistic when they were clustered; spatial and buffered schemes were too pessimistic, buffered leave-one-out severely so. The choice follows from the use:

- **Error of this map over this area:** an independent probability sample, which needs no assumption about autocorrelation.
- **Filling gaps among existing sites:** folds whose prediction distances match the gaps, or validation losses reweighted to the target distribution (arXiv:2603.29981).
- **Prediction in a new region:** leave whole regions out, and report the covariate range that lies outside the training data.
- **Prediction at another time:** hold out time, as below.

Metrics have their own traps. AUC rises when the background is extended into plainly unsuitable areas, so it is not comparable between species with different study extents. It is also insensitive to calibration, which matters whenever predicted values are summed or thresholded. With presence-only test data, every metric scores agreement with the sampling pattern as well as with the species.

## What forecasts can support

Projecting a model onto a future climate assumes that the correlation learned across space is causal, that the species is at equilibrium with climate, that no new combinations of conditions arise, and that dispersal and biotic interactions stay out of the way. Static validation tests none of these.

The direct test compares predicted with observed change. A joint model of 120 Nordic bird species trained on 1975–1999 predicted the 2013–2016 distribution with a mean correlation of 0.54 for occurrence. The same predictions of local *change* between 1996–1999 and 2013–2016 correlated with observed change at 0.024, and at 0.003 for abundance (Piirainen et al., *Divers. Distrib.* 2023, 29:654). Persistence explains the first number.

```python
S = 4000
climate = rng.normal(size=S)
habitat = rng.normal(size=S)                                 # static, unmeasured cause
warming = rng.normal(0.5, 0.4, S)
occ = lambda c: 1 / (1 + np.exp(-(1.2 * c + 1.5 * habitat)))
y0 = rng.random(S) < occ(climate)
turnover = rng.random(S) < 0.15                              # sites redrawn
y1 = np.where(turnover, rng.random(S) < occ(climate), y0)    # warming has no effect

b = np.zeros(2); A = np.c_[np.ones(S), climate]
for _ in range(25):
    q = 1 / (1 + np.exp(-A @ b))
    b += np.linalg.solve(A.T @ ((q * (1 - q))[:, None] * A), A.T @ (y0 - q))
pred = lambda c: 1 / (1 + np.exp(-(b[0] + b[1] * c)))
now, future = pred(climate), pred(climate + warming)
print("later distribution: AUC %.2f | local change: correlation %.2f"
      % (roc_auc_score(y1, future), np.corrcoef(future - now, y1 * 1.0 - y0)[0, 1]))
print("predicted net change %+.3f, observed %+.3f" % ((future - now).mean(), y1.mean() - y0.mean()))
```

In this world warming has no effect at all, and the model still predicts the later distribution respectably while forecasting a gain that does not happen. Accuracy at a later date is not evidence for the forecast unless it beats the null model of no change.

Models with explicit dynamics help in part. Dynamic occupancy models estimate colonization γ and local extinction ε, so that occupancy follows ψ<sub>t+1</sub> = ψ<sub>t</sub>(1 − ε<sub>t</sub>) + (1 − ψ<sub>t</sub>)γ<sub>t</sub>, and need no equilibrium assumption. For 69 Swiss birds they predicted population trends better than static models, which did very poorly, while flexible static models were better at the spatial pattern. No model identified well the sites where change would occur (Briscoe et al., *Glob. Change Biol.* 2021, 27:4269).

Observed shifts are themselves heterogeneous. Across 315 studies, 46.6% of temperature-related range-shift estimates were in the expected direction: 49.7% for latitude, 42.9% for elevation and 36.3% for depth, with the remainder counting both no detected shift and movement the other way (Rubenstein et al., *Environ. Evid.* 2023, 12:7). Average rates were still poleward, at 11.8 km per decade, and upslope, at 9 m per decade. Averages over many species are predictable to a degree that individual species at individual sites are not.

Much of the uncertainty in projections comes from modelling choices. For about 11,500 vertebrates, the choice of distribution model contributed more than ten times as much variation to projected change in suitability under limited dispersal as climate model and emission scenario combined; for projected loss with no dispersal, emission scenario came first and distribution model second (Thuiller et al., *Nat. Commun.* 2019, 10:1446). An ensemble mean over algorithms conceals this, and shared assumptions make agreement among its members weak evidence.

The claims these models support can be ordered by strength:

1. **Interpolation:** where the species occurs now, within the sampled region and conditions. Well supported when bias is handled and validation matches the use.
2. **Survey guidance:** where to look next. Tolerant of error and testable at once, since new surveys return the answer.
3. **Exposure:** which populations will face conditions outside those now occupied. This is a statement about climate, and the model adds a description of the current niche.
4. **Regional or multi-species trend:** supported when hindcasts beat the no-change model.
5. **Local gain or loss by a stated year:** not supported by correlative models in the direct tests above.

Repeated standardized surveys are what turn the last two into testable quantities. A forecast issued with its uncertainty, for a named monitoring scheme and date, can be scored when the date arrives, and each scored forecast constrains the next one.
