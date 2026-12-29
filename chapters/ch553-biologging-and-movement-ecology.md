# Chapter 553 - Biologging and Movement Ecology

- [What tags measure](#what-tags-measure)
- [Behaviour from acceleration](#behaviour-from-acceleration)
- [State-switching movement models](#state-switching-movement-models)
- [Habitat selection](#habitat-selection)
- [Range and migration](#range-and-migration)
- [Effects of the tag](#effects-of-the-tag)
- [What the tracks can support](#what-the-tracks-can-support)

A tag carried by a free-living animal records what no observer can follow: position across an ocean, acceleration at tens of hertz for months, depth, temperature and heart rate. The data are dense in time and sparse in animals. A project may hold ten million fixes from twelve individuals, and most of the statistical errors in the field come from treating the first number as the sample size.

## What tags measure

Satellite positioning gives locations accurate to metres when the sky is visible, at a battery cost that forces a choice between frequency and duration. Argos Doppler positions, used for marine animals that surface briefly, carry errors from hundreds of metres to many kilometres with a reported error class. Light-level geolocators weigh under a gram and infer latitude from day length, with errors of tens to hundreds of kilometres that grow near the equinoxes. Fixes also fail selectively, under canopy and in deep valleys, so habitat use inferred from successful fixes is biased against the places where the tag cannot see the sky.

Accelerometers measure the sum of gravity and movement on three axes. Low-pass filtering separates a static component, which gives posture, from a dynamic component, which reflects effort. Dynamic body acceleration summed over axes is the usual proxy for energy expenditure and requires calibration against respirometry within species before it supports statements in joules (Ch. 555). Loggers with magnetometers and pressure sensors allow dead reckoning between fixes, with drift that accumulates until the next absolute position.

## Behaviour from acceleration

Classifying behaviour from acceleration is supervised time-series classification with labels from video or direct observation, often of captive or habituated animals. The Bio-logger Ethogram Benchmark, BEBE, assembled nine datasets with 1,654 hours from 149 individuals, from rattlesnakes to humpback whales, and split them so that no individual appears in two folds (Hoffman et al., arXiv:2305.10740). Deep networks beat random forests on hand-made features in all nine, by 0.072 in F1 on average. Features from a network pretrained on human wrist accelerometry gave the best result on five of nine datasets with full training data and on all nine when training data were cut to a fifth. The transfer from human wrists to whales and gulls mirrors the transfer from birds to whales in audio (Ch. 547): a large, varied source task matters more than taxonomic proximity.

Validation is where the literature is weak. A review of 119 papers using supervised learning on animal accelerometry found that 79% did not validate in a way that could reveal overfitting (Wilson et al., *J. Anim. Ecol.* 2025, 94:1322). The common fault is a random split of windows from the same animals. Consecutive windows are nearly identical, and each animal has its own gait, tag position and orientation.

```python
import numpy as np


def simulate_accel(n_ind, per_bout, n_bouts, rng):
    """Window features for four behaviours. Individuals differ by a tag-
    placement offset and by how each performs every behaviour."""
    means = rng.normal(0, 1.0, (4, 8))
    X, y, who = [], [], []
    for i in range(n_ind):
        style = rng.normal(0, 0.9, (4, 8)); offset = rng.normal(0, 0.8, 8)
        for _ in range(n_bouts):
            k = rng.integers(4)
            bout = rng.normal(0, 0.5, 8)
            X.append(means[k] + style[k] + offset + bout
                     + rng.normal(0, 0.4, (per_bout, 8)))
            y += [k] * per_bout; who += [i] * per_bout
    return np.vstack(X), np.array(y), np.array(who)


def knn(Xtr, ytr, Xte, k=5):
    d = ((Xte[:, None] - Xtr[None]) ** 2).sum(-1)
    votes = ytr[np.argpartition(d, k, axis=1)[:, :k]]
    return np.array([np.bincount(v, minlength=4).argmax() for v in votes])


def cross_validate(X, y, fold):
    hit = np.zeros(len(y), bool)
    for f in np.unique(fold):
        te = fold == f
        hit[te] = knn(X[~te], y[~te], X[te]) == y[te]
    return hit.mean()


rng = np.random.default_rng(0)
X, y, who = simulate_accel(12, 10, 25, rng)
print("accuracy: random windows %.2f | leave-one-individual-out %.2f" % (
    cross_validate(X, y, rng.integers(0, 10, len(y))), cross_validate(X, y, who)))
```

Only the second number describes a newly tagged animal. Global scores also hide the classes that matter. In wild vervet monkeys, moving from the best classical model to a convolutional time-series model raised recall for allogrooming from 0.32 to 0.61 and for self-scratching from 0.13 to 0.31, and some night-time predictions remained biologically implausible, because the training labels contained little sleep (2026, bioRxiv 10.64898/2026.02.16.706143). Activity budgets from classified behaviour need the misclassification correction of Ch. 552 and a check against independent observation.

## State-switching movement models

Without labels, behaviour can be inferred from the shape of the track. A hidden Markov model assumes that the animal switches between a few unobserved states, each with its own distribution of step length and turning angle: short steps with frequent reversals for area-restricted search, long steps with little turning for travel. The likelihood is computed by the forward algorithm, and covariates can act on the switching probabilities.

```python
import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln, i0e, logsumexp
from jax.scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)


def unpack(p):
    """Two states: gamma step length (mean, shape), von Mises turning angle
    centred on zero, and switching probabilities."""
    m1 = jnp.exp(p[0]); mean = jnp.array([m1, m1 + jnp.exp(p[1])])
    shape, kap = jnp.exp(p[2:4]), jnp.exp(p[4:6])
    q = jax.nn.sigmoid(p[6:8])
    G = jnp.array([[1 - q[0], q[0]], [q[1], 1 - q[1]]])
    return mean, shape, kap, G


def log_emission(p, step, turn):
    mean, shape, kap, _ = unpack(p)
    rate = shape / mean
    s = step[:, None]
    lg = shape * jnp.log(rate) - gammaln(shape) + (shape - 1) * jnp.log(s) - rate * s
    lv = kap * (jnp.cos(turn)[:, None] - 1) - jnp.log(2 * jnp.pi * i0e(kap))
    return lg + lv


def nll(p, step, turn):
    G = unpack(p)[3]
    lB, lG = log_emission(p, step, turn), jnp.log(G)
    start = jnp.log(jnp.array([G[1, 0], G[0, 1]]) / (G[1, 0] + G[0, 1])) + lB[0]
    f = lambda a, b: (logsumexp(a[:, None] + lG, axis=0) + b, None)
    return -logsumexp(jax.lax.scan(f, start, lB[1:])[0])


def viterbi(p, step, turn):
    lB, lG = np.asarray(log_emission(p, step, turn)), np.log(np.asarray(unpack(p)[3]))
    v, back = lB[0], []
    for b in lB[1:]:
        s = v[:, None] + lG
        back.append(s.argmax(0)); v = s.max(0) + b
    z = [int(v.argmax())]
    for bk in back[::-1]:
        z.append(int(bk[z[-1]]))
    return np.array(z[::-1])


def track(T, rng):
    z = np.zeros(T, int)
    for t in range(1, T):
        z[t] = z[t - 1] ^ (rng.random() < [0.06, 0.12][z[t - 1]])
    step = np.where(z == 0, rng.gamma(1.5, 0.05 / 1.5, T), rng.gamma(5.0, 0.60 / 5, T))
    turn = np.where(z == 0, rng.vonmises(0, 0.3, T), rng.vonmises(0, 5.0, T))
    return z, step, turn


z, step, turn = track(1500, rng)
args = (jnp.asarray(step), jnp.asarray(turn))
p0 = jnp.array([jnp.log(0.1), jnp.log(0.5), 0.5, 0.5, 0.0, 1.0, -2.0, -2.0])
fit = minimize(lambda p: nll(p, *args) / len(step), p0, method="BFGS")
mean, shape, kap, G = unpack(fit.x)
print("mean step (km)", np.round(mean, 3), "| concentration", np.round(kap, 2),
      "| switching", np.round([G[0, 1], G[1, 0]], 3),
      "| states recovered %.2f" % (viterbi(fit.x, *args) == z).mean())
```

A state is a cluster of movement statistics at the chosen sampling interval. Calling the slow one "foraging" is a hypothesis, since resting, incubating and waiting produce short steps too. The states also change with the interval. In a simulated hierarchical process, decoded states matched the fine-scale behaviours at sampling intervals up to five time units and matched the coarse-scale ones from six upward; step lengths, turning concentrations, transition probabilities and covariate effects all shift with resolution (arXiv:2510.03958). Results from collars at one-hour and four-hour intervals are therefore not comparable without subsampling to a common rate, and dividing step length by the interval does not repair the comparison.

Two further cautions are standard. Information criteria favour more states than biology warrants, because extra states absorb departures from the assumed distributions, so the number of states should be set by interpretability and residual checks. And discrete-time models need regular intervals and small measurement error. For irregular or noisy positions the track should be modelled in continuous time, with location error in the observation equation, as a state-space model whose filtered path and uncertainty are passed on, preferably as several imputed tracks.

## Habitat selection

Use of a habitat depends on both preference and access. Step-selection functions handle access by comparing each observed step with alternatives the animal could have taken from the same place. The model is a product of a movement kernel and an exponential selection function,

p(x<sub>t+1</sub> | x<sub>t</sub>, x<sub>t−1</sub>) ∝ φ(step, turn) · exp(β<sup>⊤</sup> h(x<sub>t+1</sub>))

and is fitted by conditional logistic regression on observed steps and sampled ones. Sampling from a kernel estimated on the observed track is biased, since observed steps already reflect selection. Integrated step-selection analysis (Avgar et al., *Methods Ecol. Evol.* 2016, 7:619) corrects for this by including step length, its logarithm and the cosine of the turn as covariates, whose coefficients then adjust the tentative kernel: for a gamma kernel with shape *k* and scale *q*, the updated shape is *k* + β<sub>ln s</sub> and the updated scale is 1/(1/*q* − β<sub>s</sub>).

```python
def field(xy):
    """Smooth habitat covariate, e.g. standardized vegetation cover."""
    x, y = xy[..., 0], xy[..., 1]
    return np.sin(x / 1.7) + np.cos(y / 1.3) + 0.5 * np.sin((x + y) / 0.9)


def propose(pos, head, n, shape, scale, kappa, rng):
    s = rng.gamma(shape, scale, n)
    a = rng.vonmises(0, kappa, n)
    return pos + s[:, None] * np.c_[np.cos(head + a), np.sin(head + a)], s, a


def simulate_ssf(T, beta, rng, shape=2.0, scale=0.4, kappa=1.0):
    pos, head, P = np.zeros(2), 0.0, [np.zeros(2)]
    for _ in range(T):
        c, _, a = propose(pos, head, 400, shape, scale, kappa, rng)
        w = np.exp(beta * field(c)); j = rng.choice(400, p=w / w.sum())
        pos, head = c[j], head + a[j]; P.append(pos)
    return np.array(P)


def fit_issa(P, m, rng):
    d = np.diff(P, axis=0); s = np.hypot(*d.T); h = np.arctan2(d[:, 1], d[:, 0])
    turn = (np.diff(h) + np.pi) % (2 * np.pi) - np.pi
    shape = s.mean() ** 2 / s.var(); scale = s.var() / s.mean()     # tentative kernel
    kappa = 0.5
    Z = []
    for t in range(1, len(d)):
        c, sa, aa = propose(P[t], h[t - 1], m, shape, scale, kappa, rng)
        end = np.vstack([P[t + 1], c])
        sl, ta = np.r_[s[t], sa], np.r_[turn[t - 1], aa]
        Z.append(np.c_[field(end), sl, np.log(sl), np.cos(ta)])
    Z = jnp.asarray(np.array(Z))

    def loss(b):
        eta = Z @ b
        return (logsumexp(eta, axis=1) - eta[:, 0]).mean()

    b = minimize(loss, jnp.zeros(4), method="BFGS").x
    se = jnp.sqrt(jnp.diag(jnp.linalg.inv(jax.hessian(loss)(b) * len(Z))))
    return dict(beta=(float(b[0]), float(se[0])), shape=(shape, float(shape + b[2])),
                scale=(scale, float(1 / (1 / scale - b[1]))),
                kappa=(kappa, float(kappa + b[3])))


P = simulate_ssf(1200, 0.8, rng)
r = fit_issa(P, 32, rng)
print("selection %.2f +/- %.2f (true 0.8)" % r["beta"])
for k, v in (("shape", 2.0), ("scale", 0.4), ("kappa", 1.0)):
    print(f"  {k}: tentative {r[k][0]:.2f} -> updated {r[k][1]:.2f} (true {v})")
```

The number of sampled steps controls Monte Carlo error. In simulated tracks of 1,000 steps, 32 alternatives per observed step kept relative error in the effect below 5% in most replicates, homogeneous landscapes or short tracks needed 64 to 128, and no class of track was served by fewer than 16 (2026, bioRxiv 10.64898/2026.08.29.748012).

Interpretation is where most mistakes are made. exp(β) compares two locations that differ by one unit and are otherwise equally accessible; it is a relative selection strength and not a probability of use (Fieberg et al., *J. Anim. Ecol.* 2021, 90:1027). A negative coefficient for forest can accompany heavy use of forest if forest is everywhere. The selection surface alone is a poor map of space use, because long-run use depends on movement as well as selection, so predicted distributions have to be simulated from the fitted model (Signer et al., *Methods Ecol. Evol.* 2024). Different frameworks can also disagree on the same track. In a worked example with one ringed seal, a resource selection function on the full data found a significant positive association with prey diversity that vanished on thinned data and in step-selection models, and the authors attribute the first result to autocorrelation (arXiv:2401.17389).

Inference about a population needs variation among animals. The animal is the replicate, so coefficients should vary by individual, through random slopes or a two-stage analysis, and the standard error should shrink with the number of animals. Pooling all steps gives very narrow intervals about the dozen animals that happened to be caught.

## Range and migration

A home range is the area an animal uses in its routine movements, and estimating it from a track means estimating a distribution from autocorrelated samples. Conventional kernel density estimation assumes independent points. With frequent fixes it produces a tight contour around the path already travelled.

The scale of the error is known. Over 369 tracked individuals of 27 species, autocorrelated kernel density estimates of 95% ranges averaged about twice the area of conventional ones, and in cross-validation contained 95.3% of held-out locations at the median (Noonan et al., *Ecol. Monogr.* 2019, 89:e01344). More fixes did not help. The information is set by the number of range crossings, the effective sample size, and while 72% of datasets held more than 1,000 locations, only 4% had an effective size above 1,000 and 30% fell below 30.

```python
def ou_track(T_days, tau_days, sd, fixes_per_day, rng):
    n = int(T_days * fixes_per_day)
    a = np.exp(-1 / (fixes_per_day * tau_days))
    x = np.empty((n, 2)); x[0] = rng.normal(0, sd, 2)
    e = rng.normal(0, sd * np.sqrt(1 - a * a), (n, 2))
    for t in range(1, n):
        x[t] = a * x[t - 1] + e[t]
    return x


area95 = lambda var: -2 * np.log(0.05) * np.pi * var          # bivariate normal
def naive_area(x): return area95(x.var(0, ddof=1).mean())
def ou_area(x):
    """Exact Gaussian AR(1) likelihood in (mean, variance, correlation),
    profiled over the correlation, with generalized least squares mean."""
    best = (np.inf, None)
    n = len(x)
    for a in 1 - np.logspace(-4, -0.3, 80):
        w0, r = 1 - a * a, x[1:] - a * x[:-1]
        mu = (w0 * x[0] + (1 - a) * r.sum(0)) / (w0 + (n - 1) * (1 - a) ** 2)
        q = (w0 * (x[0] - mu) ** 2).sum() + ((r - (1 - a) * mu) ** 2).sum()
        v = q / (2 * (n - 1)) / w0                            # REML-style divisor
        obj = 2 * (n - 1) * np.log(v * w0) - 2 * np.log(w0) \
            + 2 * np.log(w0 + (n - 1) * (1 - a) ** 2)
        if obj < best[0]:
            best = (obj, v)
    return area95(best[1])


true = area95(1.0)
for per_day in (4, 48):
    R = np.array([[f(x) / true for f in (naive_area, ou_area)] for x in
                  (ou_track(60, 12.0, 1.0, per_day, rng) for _ in range(150))])
    print(f"{per_day:2d} fixes/day for 60 days, ~5 range crossings | median area / truth:"
          f" independent {np.median(R[:, 0]):.2f}, autocorrelated {np.median(R[:, 1]):.2f}")
```

Raising the fix rate twelvefold changes nothing. A longer deployment would.

Migration is usually classified by fitting curves to net squared displacement from a starting point: flat for residents, a double sigmoid for a round trip, a single one for dispersal (Bunnefeld et al., *J. Anim. Ecol.* 2011, 80:466). An evaluation on 489 moose trajectories found that 73 of 299 animals classed as migratory were resident on inspection, mostly those moving less than 10 km, and that a start date falling during migration corrupted the result (Singh et al., *PLoS ONE* 2016, 11:e0149594). Automated classifications should therefore be reviewed against the plotted track.

## Effects of the tag

The measurement alters the animal, and the effect size is a design parameter. A phylogenetically controlled meta-analysis of 214 bird studies found small but significant negative effects of tagging on survival, reproduction and parental care, and longer foraging trips, with attachment method and position as important moderators (Bodey et al., *Methods Ecol. Evol.* 2018, 9:946). For geolocators on birds under 100 g, combining published and unpublished studies, the average effect on apparent survival was weak and not significant after phylogenetic control, and it grew with relative load and with elastic harnesses (Brlík et al., *J. Anim. Ecol.* 2020, 89:207).

The common rule that a tag should weigh under 3% or 5% of body mass ignores movement. Force is mass times acceleration, and a tag bounces with the animal. In four carnivore species a tag of 3% of body mass exerted forces equivalent to 4–19% of body mass during movement, and up to 54% in a hunting cheetah. Holding the force below 3% of body weight for 95% of active time gives mass limits between 1.6% and 2.98% depending on athleticism (Wilson et al., *Proc. R. Soc. B* 2021, 288:20212005). In water, drag replaces weight as the constraint. Computational fluid dynamics put one seal tag's additional drag at about 16% and a redesigned one's at under 9%, and trained seals swam roughly 5% slower with the first than without it; the trials used five or six animals each (McKnight et al., *Proc. R. Soc. B* 2024, PMC11538984).

Capture itself has a transient. Across 1,585 terrestrial mammals of 42 species, altered activity and displacement returned to long-term levels within about four to seven days, and the authors advise tracking well beyond a week (Stiegler et al., *Nat. Commun.* 2024, 15:8079). Early data should be discarded by a rule fixed in advance. Recovery to the animal's own later baseline does not show that the baseline equals that of an untagged animal, and only untagged controls, matched on condition, can address that. Survivorship compounds the problem, because archival tags are read only from animals that return.

## What the tracks can support

Movement data are strong evidence about where tagged animals went and what the environment was there. They support inference about selection given a stated availability, about behaviour given validated labels, and about populations given enough individuals drawn in a known way. They become inputs to distribution models (Ch. 554) and to estimates of transport cost (Ch. 556). The recurring errors share one source: fixes are cheap, and animals, range crossings and behavioural transitions are the units that carry the information.
