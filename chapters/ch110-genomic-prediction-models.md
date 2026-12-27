# Chapter 110 - Genomic Prediction Models

- [Ridge regression and GBLUP](#ridge-regression-and-gblup)
  - [One model, two parameterisations](#one-model-two-parameterisations)
  - [Data that enter the regression](#data-that-enter-the-regression)
- [Single-step GBLUP](#single-step-gblup)
- [The Bayesian alphabet](#the-bayesian-alphabet)
  - [Priors](#priors)
  - [A BayesR sampler and what it buys](#a-bayesr-sampler-and-what-it-buys)
  - [Software](#software)
- [Kernels and Gaussian processes](#kernels-and-gaussian-processes)
- [What bounds accuracy](#what-bounds-accuracy)
  - [The deterministic formula](#the-deterministic-formula)
  - [The three regimes](#the-three-regimes)
  - [Ceilings in reporting](#ceilings-in-reporting)
- [Human polygenic scores](#human-polygenic-scores)
  - [From summary statistics](#from-summary-statistics)
  - [Different population, different limits](#different-population-different-limits)
- [Validation](#validation)

Genomic prediction regresses a phenotype on genome-wide marker genotypes and uses the fit to rank individuals that have genotypes and no records. Meuwissen, Hayes and Goddard (2001, Genetics 157:1819) proposed it for livestock when dense marker panels did not yet exist. The regression has more covariates than observations, $m\gg n$, and strongly correlated covariates, so the model is defined by its prior. Every method below is a choice of prior on marker effects or, equivalently, of covariance between individuals.

The notation follows Ch. 109: $\mathbf y$ is a vector of $n$ adjusted phenotypes, $\mathbf Z$ the centred genotype matrix with $m$ SNPs, $\mathbf A$ and $\mathbf G$ the pedigree and marker relationship matrices. Accuracy is $r=\mathrm{cor}(\hat g,g)$ with the true genetic value. Predictive ability is $\mathrm{cor}(\hat g,y)$ with a phenotype. For genomic predictions of additive value on independent records, $r \approx \mathrm{cor}(\hat g,y)/h$, with $h$ the square root of the heritability of the validation phenotype on the same basis.

Two applications share this mathematics and little else. A breeding programme predicts within a closed population of small effective size, where training individuals are parents, siblings and cousins of the candidates, the environment is partly controlled, and predictions are used for one or two generations before retraining. Human polygenic prediction concerns nominally unrelated people from large populations. The accuracy theory below explains why results do not carry over from one to the other.

## Ridge regression and GBLUP

### One model, two parameterisations

Ridge regression BLUP (RR-BLUP) gives every SNP the same Gaussian prior:

$$\mathbf y=\mathbf 1\mu+\mathbf Z\boldsymbol\beta+\mathbf e,\quad \boldsymbol\beta\sim N(\mathbf 0,\mathbf I\sigma_\beta^2),\qquad \hat{\boldsymbol\beta}=(\mathbf Z'\mathbf Z+\lambda\mathbf I_m)^{-1}\mathbf Z'\tilde{\mathbf y},\quad \lambda=\sigma_e^2/\sigma_\beta^2.$$

Genetic values $\mathbf g=\mathbf Z\boldsymbol\beta$ then have covariance $\mathbf Z\mathbf Z'\sigma_\beta^2$, so the model is also a Gaussian process with a linear kernel. Genomic BLUP (GBLUP) solves it in that form:

$$\hat{\mathbf g}_*=\mathbf Z_*\mathbf Z'(\mathbf Z\mathbf Z'+\lambda\mathbf I_n)^{-1}\tilde{\mathbf y}.$$

The matrix identity $(\mathbf Z'\mathbf Z+\lambda\mathbf I)^{-1}\mathbf Z'=\mathbf Z'(\mathbf Z\mathbf Z'+\lambda\mathbf I)^{-1}$ makes the two predictions identical. The $m\times m$ form suits few markers and many records; the $n\times n$ form suits the reverse. SNP effects are recovered from GBLUP as $\hat{\boldsymbol\beta}=\mathbf Z'(\mathbf Z\mathbf Z'+\lambda\mathbf I)^{-1}\tilde{\mathbf y}$, so a new candidate can be scored without refitting.

The simulated population used in this chapter descends from 100 parents per generation for 40 generations, which creates the long-range LD of a closed breeding nucleus. Markers and causal loci (QTL) are disjoint sets.

```python
import numpy as np, jax, jax.numpy as jnp
from functools import partial
from scipy.optimize import minimize_scalar
rng = np.random.default_rng(3)
C, L = 20, 300                                           # chromosomes of 1 Morgan, loci per chromosome

def meiosis(H, parents, rng):
    """One recombinant gamete per entry of parents; H has shape (n, 2, C, L)."""
    n = len(parents); r = 0.5 * (1 - np.exp(-2 / (L - 1)))
    sw = rng.random((n, C, L)) < r; sw[:, :, 0] = rng.random((n, C)) < 0.5
    phase = np.cumsum(sw, axis=2) % 2 == 0
    return np.where(phase, H[parents, 0], H[parents, 1])

def random_mate(H, n, rng):
    half = len(H) // 2
    s, d = rng.integers(0, half, n), rng.integers(half, len(H), n)
    return np.stack([meiosis(H, s, rng), meiosis(H, d, rng)], axis=1), s, d

p0 = rng.beta(1, 1, (C, L)).clip(0.05, 0.95)
pop = (rng.random((100, 2, C, L)) < p0).astype(np.int8)
for _ in range(40): pop, _, _ = random_mate(pop, 100, rng)     # drift and LD at Ne = 100
gen0, sire0, dam0 = random_mate(pop, 1300, rng)
gens = [gen0[1000:]]                                          # validation: same generation, then descendants
cur = gen0[:200]
for _ in range(5):
    cur, _, _ = random_mate(cur, 200, rng); gens.append(cur)
seg = (gen0.sum(1).mean(0) / 2 > 0.05) & (gen0.sum(1).mean(0) / 2 < 0.95)
is_marker = np.zeros((C, L), bool); is_marker[:, ::2] = True
mk, qt = np.flatnonzero((seg & is_marker).ravel()), np.flatnonzero((seg & ~is_marker).ravel())
count = lambda H: H.sum(1).reshape(len(H), -1).astype(float)
Xtr = count(gen0[:1000]); Xva = [count(h) for h in gens]
print(len(mk), "markers,", len(qt), "candidate QTL")
```
```text
2215 markers, 2210 candidate QTL
```

```python
mu, sd = Xtr[:, mk].mean(0), Xtr[:, mk].std(0)
Z = (Xtr[:, mk] - mu) / np.sqrt(len(mk)); Zv = [(x[:, mk] - mu) / np.sqrt(len(mk)) for x in Xva]

def simulate(nq, h2=0.5):
    q = rng.choice(qt, nq, replace=False); b = rng.normal(size=nq)
    g = Xtr[:, q] @ b; m, s = g.mean(), g.std()
    y = np.sqrt(h2) * (g - m) / s + rng.normal(0, np.sqrt(1 - h2), 1000)
    return y, [(x[:, q] @ b - m) / s for x in Xva], q, b

def reml_lambda(y, K):
    lam, U = np.linalg.eigh(K); yr, x = U.T @ y, U.T @ np.ones(len(y))
    def nll(h):
        v = h * lam + 1 - h; b = (x * yr / v).sum() / (x * x / v).sum()
        s2 = ((yr - x * b)**2 / v).sum() / (len(y) - 1)
        return (len(y) - 1) * np.log(s2) + np.log(v).sum() + np.log((x * x / v).sum())
    h = minimize_scalar(nll, bounds=(1e-3, 0.999), method="bounded").x
    return (1 - h) / h                                   # sigma_e^2 / sigma_u^2

y, gv, _, _ = simulate(1000)
G = Z @ Z.T; lam = reml_lambda(y, G); yc = y - y.mean()
b_rr = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ yc)      # m x m
a_gb = np.linalg.solve(G + lam * np.eye(1000), yc)                        # n x n
print("max |RR-BLUP - GBLUP| on validation:", np.abs(Zv[0] @ b_rr - Zv[0] @ Z.T @ a_gb).max())
```
```text
max |RR-BLUP - GBLUP| on validation: 2.7755575615628914e-15
```

`reml_lambda` estimates the shrinkage from the training data by the eigen-rotation of Ch. 109. Cross-validating $\lambda$ gives nearly the same value and costs more.

### Data that enter the regression

Most of the practical gain in a breeding data set comes before this model. Raw records carry trial, block, herd, age and spatial effects. The two-stage approach fits those effects first and passes adjusted entry means with weights equal to their inverse error variances, or deregressed breeding values with effective record contributions in animals (Garrick, Taylor and Fernando 2009, Genet Sel Evol 41:55). The single-stage approach fits everything jointly. Ignoring the weights treats a line with one plot as being as informative as a check with forty.

In a sweet sorghum panel of 250 lines and 28,785 SNPs (bioRxiv 10.64898/2026.06.15.731123), moving from one to four field replicates raised predictive ability for grain yield from 0.22 to 0.41, 0.27 to 0.53 and 0.16 to 0.38 in three environments. Replication accounted for 53 to 88% of the variation in predictive ability, training-population size for 12 to 39%, and choice of model for little. Part of that gain is arithmetic: a better-replicated validation phenotype raises $\mathrm{cor}(\hat g,y)$ with no change in $\hat g$, which is why predictive ability has to be divided by $h$ before designs are compared.

## Single-step GBLUP

Breeding populations have decades of phenotyped animals with pedigree and no DNA. Single-step GBLUP (ssGBLUP; Legarra, Aguilar and Misztal 2009, J Dairy Sci 92:4656; Christensen and Lund 2010, Genet Sel Evol 42:2) combines both groups in one covariance matrix. Partition individuals into ungenotyped (1) and genotyped (2). Take $\mathbf G$ as the covariance of the genotyped, and propagate it to the ungenotyped by the pedigree regression $\mathbf A_{12}\mathbf A_{22}^{-1}$. The resulting $\mathbf H$ is dense, but its inverse is simple:

$$\mathbf H^{-1}=\mathbf A^{-1}+\begin{bmatrix}\mathbf 0&\mathbf 0\\ \mathbf 0&\mathbf G^{-1}-\mathbf A_{22}^{-1}\end{bmatrix}.$$

```python
# pedigree and marker relationships of all 1,300 members of gen0
A0 = 0.25 * ((sire0[:, None] == sire0) * 1.0 + (dam0[:, None] == dam0))   # parents taken as unrelated founders
np.fill_diagonal(A0, 1.0)
W = (count(gen0)[:, mk] - mu) / sd; G0 = W @ W.T / len(mk)
iu = np.triu_indices(1300, 1)

def single_step_Hinv(A, G, geno, w=0.05):
    A22 = A[np.ix_(geno, geno)]; Gg = G[np.ix_(geno, geno)]; off = ~np.eye(len(geno), dtype=bool)
    b = (A22.diagonal().mean() - A22[off].mean()) / (Gg.diagonal().mean() - Gg[off].mean())
    Gt = b * Gg + (A22[off].mean() - b * Gg[off].mean())       # match mean diagonal and off-diagonal of A22
    Gt = (1 - w) * Gt + w * A22                                # polygenic residual; also makes Gt invertible
    Hinv = np.linalg.inv(A); Hinv[np.ix_(geno, geno)] += np.linalg.inv(Gt) - np.linalg.inv(A22)
    return Hinv

def blup(y, rec, Kinv, h2):
    """Henderson's mixed-model equations with an intercept; rec indexes the individuals with records."""
    n = len(Kinv); o = np.zeros(n); o[rec] = 1; rhs = np.zeros(n); rhs[rec] = y
    C = np.block([[np.array([[o.sum()]]), o[None]], [o[:, None], np.diag(o) + (1 - h2) / h2 * Kinv]])
    return np.linalg.solve(C, np.r_[rhs.sum(), rhs])[1:]

phen, geno, cand = np.arange(1000), np.arange(600, 1300), np.arange(1000, 1300)
Ainv, Hinv = np.linalg.inv(A0), single_step_Hinv(A0, G0, geno)
Gginv = np.linalg.inv(0.95 * G0[np.ix_(geno, geno)] + 0.05 * A0[np.ix_(geno, geno)])
R = []
for _ in range(20):
    y, gv, _, _ = simulate(300)
    preds = (blup(y, phen, Ainv, 0.5)[cand], blup(y[600:], np.arange(400), Gginv, 0.5)[400:], blup(y, phen, Hinv, 0.5)[cand])
    R.append([np.corrcoef(v, gv[0])[0, 1] for v in preds])
for lab, v in zip(("pedigree BLUP, 1,000 records", "GBLUP, 400 genotyped records", "single-step, 1,000 records"), np.mean(R, 0)):
    print(f"{lab:30s} accuracy {v:.2f}")
```
```text
pedigree BLUP, 1,000 records   accuracy 0.60
GBLUP, 400 genotyped records   accuracy 0.56
single-step, 1,000 records     accuracy 0.64
```

The candidates have no records. GBLUP discards 600 phenotyped but ungenotyped animals; pedigree BLUP uses them but assigns full siblings the same value; the single step uses both sources.

$\mathbf G$ and $\mathbf A_{22}$ must describe the same base population. $\mathbf G$ centred on current allele frequencies has mean near zero, whereas $\mathbf A_{22}$ in a selected population has a positive mean, and the mismatch biases genotyped against ungenotyped animals. The rescaling in the code matches means of diagonals and off-diagonals. Misztal, Lourenco and Legarra (2020, J Anim Sci 98:skaa101) review the remaining issues: a weight $\omega<1$ on $\mathbf A_{22}^{-1}$ compensates for incomplete pedigree and ignored inbreeding; unknown parent groups assign different means to missing ancestors by birth year or breed; and metafounders generalise these to related, inbred pseudo-ancestors with a covariance matrix estimated from genotypes.

Inverting $\mathbf G$ costs $O(n_g^3)$ and stops being feasible above about $10^5$ genotyped animals. The algorithm for proven and young (APY; Misztal 2016, Genetics 202:401) selects a core set $c$ and treats the others as conditionally independent given it, which leaves one dense block of core size and a diagonal remainder. This is the sparse Gaussian-process approximation known in machine learning as FITC. It works because $\mathbf G$ has low effective rank. Pocrnic et al. (2019, Genet Sel Evol 51:75) report that halving the optimal core reduced reliability by less than 2% in simulated and field data, and quote 10,000 to 15,000 effective dimensions for cattle and about 4,000 for pigs and chickens. A random core is adequate.

## The Bayesian alphabet

### Priors

Equal-variance shrinkage spreads the effect of a large QTL over every marker correlated with it. The Bayesian alphabet replaces the Gaussian prior with heavier tails or a point mass at zero.

| Model | Prior on $\beta_j$ | Behaviour |
|---|---|---|
| BRR, RR-BLUP | $N(0,\sigma_\beta^2)$ | uniform shrinkage |
| BayesA (Meuwissen et al. 2001) | scaled $t$ | large effects shrunk less, none removed |
| BayesB (Meuwissen et al. 2001) | $\pi\delta_0+(1-\pi)\,t$ | selection plus heavy tails |
| BayesC$\pi$ (Habier et al. 2011, BMC Bioinformatics 12:186) | $\pi\delta_0+(1-\pi)N(0,\sigma_\beta^2)$, $\pi$ estimated | selection, common slab variance |
| Bayesian LASSO (Park and Casella 2008) | Laplace | intermediate |
| BayesR (Erbe et al. 2012, J Dairy Sci 95:4114) | mixture of $N(0,\gamma_k\sigma_g^2)$, $\gamma=(0,10^{-4},10^{-3},10^{-2})$ | separates null, small, medium and large |
| PRS-CS (Ge et al. 2019, Nat Commun 10:1776) | global-local (Strawderman-Berger) | continuous, blockwise updates |

Gianola et al. (2009, Genetics 183:347) showed that in BayesA and BayesB the marker-specific variance has one more degree of freedom than its prior regardless of $n$, so its scale hyperparameter is never overwhelmed by data. Estimating the mixture proportions and a common variance, as BayesC$\pi$ and BayesR do, avoids most of that sensitivity.

### A BayesR sampler and what it buys

The single-site Gibbs sampler draws the mixture component with $\beta_j$ integrated out, then $\beta_j$ given the component, and updates the residual in place. The comparison varies the number of QTL at fixed $h^2=0.5$ and validates in unphenotyped members of the training generation (gen0) and in descendants one and five generations later, with no retraining.

```python
@partial(jax.jit, static_argnames=("n_iter", "burn"))
def bayes_r(key, X, y, s2g, n_iter=800, burn=200, gam=jnp.array([0, 1e-4, 1e-3, 1e-2])):
    """Gibbs sampler, y = mu + X'b + e with X stored SNP by individual and b_j ~ sum_k pi_k N(0, gam_k s2g)."""
    m, n = X.shape; K = gam.size; xtx = (X**2).sum(1); v = gam[1:] * s2g
    def snp(carry, inp):
        r, s2e, pi = carry; x, xx, bj, u, z = inp
        r = r + x * bj; rhs = x @ r; c = xx + s2e / v                    # posterior precision times s2e
        logp = jnp.log(pi) + jnp.r_[0.0, 0.5 * jnp.log(s2e / (v * c)) + 0.5 * rhs**2 / (c * s2e)]
        k = jnp.argmax(logp + u); ck = c[jnp.maximum(k - 1, 0)]          # Gumbel-max draw of the component
        b = jnp.where(k > 0, rhs / ck + jnp.sqrt(s2e / ck) * z, 0.0)
        return (r - x * b, s2e, pi), (b, k)
    def sweep(state, i):
        r, b, s2e, pi, key = state; key, k1, k2, k3, k4, k5 = jax.random.split(key, 6)
        draws = (X, xtx, b, jax.random.gumbel(k1, (m, K)), jax.random.normal(k2, (m,)))
        (r, _, _), (b, k) = jax.lax.scan(snp, (r, s2e, pi), draws)
        r = r - r.mean() + jnp.sqrt(s2e / n) * jax.random.normal(k3)     # intercept
        s2e = (r @ r) / (2 * jax.random.gamma(k4, n / 2))
        pi = jax.random.dirichlet(k5, 1.0 + jnp.bincount(k, length=K))
        return (r, b, s2e, pi, key), (b * (i >= burn), pi * (i >= burn))
    init = (y - y.mean(), jnp.zeros(m), y.var() / 2, jnp.array([0.95, 0.02, 0.02, 0.01]), key)
    _, (bs, pis) = jax.lax.scan(sweep, init, jnp.arange(n_iter))
    return bs.sum(0) / (n_iter - burn), pis.sum(0) / (n_iter - burn)

Xs = jnp.asarray(((Xtr[:, mk] - mu) / sd).T, jnp.float32)
print("QTL   GBLUP: gen0 gen1 gen5   BayesR: gen0 gen1 gen5   P(b=0)")
for nq in (10, 50, 300, 1500):
    res = []
    for rep in range(4):
        y, gv, _, _ = simulate(nq); lam = reml_lambda(y, G)
        a = np.linalg.solve(G + lam * np.eye(1000), y - y.mean())
        b, pi = bayes_r(jax.random.key(rep), Xs, jnp.asarray(y, jnp.float32), y.var() / (1 + lam))
        b = np.asarray(b) / sd * np.sqrt(len(mk))
        res.append([np.corrcoef(Zv[t] @ Z.T @ a, gv[t])[0, 1] for t in (0, 1, 5)] +
                   [np.corrcoef(Zv[t] @ b, gv[t])[0, 1] for t in (0, 1, 5)] + [float(pi[0])])
    print(f"{nq:4d}   " + "  ".join(f"{v:.2f}" for v in np.mean(res, 0)[:6]) + f"   {np.mean(res, 0)[6]:.2f}")
```
```text
QTL   GBLUP: gen0 gen1 gen5   BayesR: gen0 gen1 gen5   P(b=0)
  10   0.70  0.55  0.35  0.79  0.71  0.61   0.83
  50   0.69  0.61  0.37  0.72  0.64  0.46   0.69
 300   0.67  0.61  0.32  0.68  0.61  0.34   0.66
1500   0.67  0.66  0.36  0.68  0.66  0.35   0.62
```

GBLUP accuracy hardly depends on the number of QTL. In gen0 BayesR gains 0.09 with 10 QTL, 0.03 with 50, and 0.01 with 300 or more. The advantage under a sparse architecture grows with distance from the training set, 0.61 against 0.35 after five generations, because BayesR places effects on markers close to the QTL while GBLUP spreads them over whole shared segments. Estimated $P(\beta=0)$ falls from 0.83 to 0.62 and does not recover the true sparsity, since correlated markers share each QTL.

The pattern is the one derived by Daetwyler et al. (2010, Genetics 185:1021): BayesB beats GBLUP when the number of QTL is below the number of independent chromosome segments and loses to it otherwise. Real traits show both regimes. In a multi-breed dairy analysis, Kemper et al. (2015, Genet Sel Evol 47:29) found a 17% advantage of BayesR over GBLUP for milk fat percentage, which has loci of large effect, and an average of 7% over milk traits in across-breed prediction.

Habier, Fernando and Dekkers (2007, Genetics 177:2389) separate the two sources of accuracy. Markers capture relationships whether or not they are near a QTL, and that part halves with each generation from training. LD between markers and QTL persists; they report its loss as 0.003 to 0.004 per generation. In their simulations the LD component in generation 11 was 0.457 for RR-BLUP and 0.583 for BayesB, out of totals of 0.64 and 0.69. A cross-validation that scatters full siblings over folds measures the first source, and a breeding programme that skips retraining relies on the second.

### Software

```r
library(BGLR)
data(wheat)                                     # 599 lines, 1,279 DArT markers, grain yield in 4 environments
X <- scale(wheat.X); G <- tcrossprod(X) / ncol(X); y <- wheat.Y[, 1]
test <- which(wheat.sets == 1); yNA <- y; yNA[test] <- NA      # missing phenotypes are predicted
models <- list(GBLUP  = list(list(K = G, model = "RKHS")),
               BayesB = list(list(X = X, model = "BayesB")),
               BayesC = list(list(X = X, model = "BayesC")),
               AplusG = list(list(K = wheat.A, model = "RKHS"), list(K = G, model = "RKHS")))
for (k in names(models)) {
  fit <- BGLR(y = yNA, ETA = models[[k]], nIter = 12000, burnIn = 2000, verbose = FALSE,
              saveAt = paste0(k, "_"))
  cat(k, cor(fit$yHat[test], y[test]), "\n")
}
```

BGLR (Pérez and de los Campos 2014, Genetics 198:483) covers the alphabet and arbitrary kernels in R. BLUPF90 and MiXBLUP run national single-step evaluations, JWAS (Julia) fits single-step Bayesian regression, and GCTB fits BayesR and its annotated extension to individual-level or summary data.

## Kernels and Gaussian processes

Replacing $\mathbf{ZZ}'$ by another positive-definite kernel gives reproducing kernel Hilbert space (RKHS) regression (Gianola and van Kaam 2008, Genetics 178:2289), which is Gaussian process regression under another name. Kernels in use:

- **Gaussian:** $K_{ij}=\exp(-\theta D_{ij}^2/\mathrm{median}(D^2))$. Expanding the exponential gives a weighted sum of Hadamard powers $\mathbf G,\ \mathbf G\circ\mathbf G,\dots$, so it contains epistasis of all orders with weights that decay at a rate set by $\theta$.
- **Hadamard products:** $\mathbf G\circ\mathbf G$ and $\mathbf G\circ\mathbf D$ isolate particular orders (Ch. 109).
- **Arc-cosine:** the infinite-width limit of a one-layer ReLU network (Cuevas et al. 2019, G3 9:2913).
- **Multi-kernel sums:** separate variance components for chromosomes, annotation classes, environments, or several values of $\theta$.

The marginal likelihood selects among kernels without a validation split, and is asymptotically consistent with cross-validation when the kernel family is adequate.

```python
def profile(y, K):
    """Maximum REML log-likelihood and h2 for one kernel."""
    lam, U = np.linalg.eigh(K); yr, x = U.T @ y, U.T @ np.ones(len(y))
    def nll(h):
        v = h * lam + 1 - h; b = (x * yr / v).sum() / (x * x / v).sum()
        s2 = ((yr - x * b)**2 / v).sum() / (len(y) - 1)
        return 0.5 * ((len(y) - 1) * np.log(s2) + np.log(v).sum() + np.log((x * x / v).sum()))
    o = minimize_scalar(nll, bounds=(1e-3, 0.999), method="bounded"); return o.x, -o.fun

D2 = np.add.outer((W**2).sum(1), (W**2).sum(1)) - 2 * W @ W.T; D2 /= np.median(D2[iu])
kernels = {"linear": G0, "exp(-D2)": np.exp(-D2), "exp(-4 D2)": np.exp(-4 * D2)}
for arch in ("additive", "A x A only"):                         # broad-sense heritability 0.7 in both
    res = []
    for _ in range(8):
        q = rng.choice(qt, 300, replace=False); b = rng.normal(size=300)
        S = (count(gen0)[:, q] - Xtr[:, q].mean(0)) / Xtr[:, q].std(0)
        g = S @ b if arch == "additive" else (S[:, :150] * S[:, 150:]) @ b[:150]
        g = (g - g.mean()) / g.std(); y = (np.sqrt(0.7) * g + rng.normal(0, np.sqrt(0.3), 1300))[:1000]
        row = []
        for K in kernels.values():
            h, ll = profile(y, K[:1000, :1000])
            a = np.linalg.solve(K[:1000, :1000] + (1 - h) / h * np.eye(1000), y - y.mean())
            row.append((np.corrcoef(K[1000:, :1000] @ a, g[1000:])[0, 1], ll))
        res.append(row)
    m = np.mean(res, 0)
    print(f"{arch:11s}", "  ".join(f"{k}: r={v[0]:.2f}, dlogL={v[1]-m[0][1]:+.1f}" for k, v in zip(kernels, m)))
```
```text
additive    linear: r=0.71, dlogL=+0.0  exp(-D2): r=0.71, dlogL=+1.8  exp(-4 D2): r=0.67, dlogL=-63.8
A x A only  linear: r=0.23, dlogL=+0.0  exp(-D2): r=0.24, dlogL=+0.8  exp(-4 D2): r=0.28, dlogL=+1.8
```

On an additive trait a smooth Gaussian kernel loses nothing, because at $\theta=1$ it is nearly linear over the range of distances between relatives, while the sharper kernel loses 0.04 and 64 units of log-likelihood. When 70% of phenotypic variance is purely additive-by-additive, every kernel is poor. The non-linear one improves accuracy from 0.23 to 0.28, against 0.71 for an additive trait of the same broad-sense heritability. Pairwise relationships enter squared, and squared values of 0.05 to 0.25 leave little for a record to say about anyone but close relatives. Non-additive variance that exists is not thereby predictable.

Kernel models are more useful in inbred line panels, where relationships are larger, epistatic variance is fully expressed among lines, and gains over GBLUP on data such as the `wheat` set are regularly reported at a few hundredths of correlation. Such gains need the paired testing described in Ch. 111.

## What bounds accuracy

### The deterministic formula

Consider estimating $M_e$ independent effects, each explaining $h^2/M_e$ of phenotypic variance, from $N$ records. The regression reliability is

$$r^2=\frac{N h^2}{N h^2+M_e}$$

(Daetwyler et al. 2008, PLoS ONE 3:e3395; Goddard 2009, Genetica 136:245). $M_e$, the effective number of chromosome segments, summarises how many independent quantities the genome presents. Goddard's approximation is $M_e=2N_eL/\ln(4N_eL)$ for effective population size $N_e$ (the size of an idealised population with the same drift; Ch. 97) and genome length $L$ in Morgans. It can be estimated from data as the inverse variance of realised around expected relationships.

```python
def daetwyler(N, h2, Me):
    return np.sqrt(N * h2 / (N * h2 + Me))

Ne, M = 100, 20
me_theory = 2 * Ne * M / np.log(4 * Ne * M)
unrel = A0[iu] == 0
me_emp = 1 / G0[iu][unrel].var()
print(f"Me = {me_theory:.0f} from Ne and genome length, {me_emp:.0f} from the variance of G")
for N in (125, 250, 500, 1000):
    r = []
    for _ in range(12):
        y, gv, _, _ = simulate(300); K = G[:N, :N]; lam = reml_lambda(y[:N], K)
        a = np.linalg.solve(K + lam * np.eye(N), y[:N] - y[:N].mean())
        r.append(np.corrcoef(Zv[0] @ Z[:N].T @ a, gv[0])[0, 1])
    print(f"N={N:5d}  simulated {np.mean(r):.2f}  predicted {daetwyler(N, 0.5, me_theory):.2f} and {daetwyler(N, 0.5, me_emp):.2f}")
```
```text
Me = 445 from Ne and genome length, 535 from the variance of G
N=  125  simulated 0.40  predicted 0.35 and 0.32
N=  250  simulated 0.49  predicted 0.47 and 0.44
N=  500  simulated 0.58  predicted 0.60 and 0.56
N= 1000  simulated 0.69  predicted 0.73 and 0.70
```

The formula tracks the simulation within 0.05 at the marker-based $M_e$ except for the smallest $N$, where close relatives help more than the formula allows. It is a planning tool: published approximations for the same inputs disagree widely. For $N_e=100$ and $L=30$, Pocrnic et al. (2019) tabulate 12,000 from $4N_eL$, 6,000 from $2N_eL$ and 600 from Goddard's logarithmic form.

### The three regimes

The expression has no term for the algorithm. Four quantities set accuracy, and each belongs to the trait, the population or the budget:

1. **Heritability of the training phenotype.** Replication raises $h^2$ per record at the cost of $N$. With $h^2=0.05$ it takes ten times the records needed at $h^2=0.5$.
2. **Training size.** For $Nh^2\ll M_e$ accuracy grows as $\sqrt N$, and for $Nh^2\gg M_e$ it saturates.
3. **$M_e$,** which depends on relatedness between training and target sets. Within one full-sib family segments are long and $M_e$ falls to the order of a hundred. A closed cattle or maize population has hundreds to thousands. Outbred humans have tens of thousands or more.
4. **Marker capture.** If markers tag a fraction $c=h^2_{SNP}/h^2$ of additive variance, accuracy is multiplied by $\sqrt c$ and $h^2$ in the formula by $c$. More records do not repair that ceiling; denser genotyping, or closer relatives, do.

Trait architecture enters through $h^2$, $c$, the number of loci relative to $M_e$, and the share of $V_G$ that is non-additive. An algorithm can convert only the third into accuracy, by replacing $M_e$ with an effective number of non-zero effects. That is the source of the BayesR gain above, and it vanishes for polygenic traits. A different algorithm on the same $N$, $h^2$ and $M_e$ usually moves accuracy by hundredths, while doubling $N$ or going from one plot to three moves it by tenths when far from saturation.

### Ceilings in reporting

Three different maxima get conflated. $\mathrm{cor}(\hat g,y)$ cannot exceed $H$ of the validation phenotype, so 0.6 may be near-perfect for a single-plot yield record. $R^2$ of a linear SNP score cannot exceed $h^2_{SNP}$ in the target population. And accuracy among selection candidates is less than accuracy in a random sample, since pre-selection removes variance: animals chosen on parent average show lower validation correlations than the population would.

Bias is reported alongside accuracy as the slope of phenotype on prediction. A slope below one means inflated predictions, which over-rank young genomically selected animals against proven ones, and is a common finding when selection was not modelled or $\mathbf G$ and $\mathbf A_{22}$ were incompatible.

## Human polygenic scores

### From summary statistics

Individual-level biobank data are rarely shareable, so human methods work with marginal regression estimates $\hat{\mathbf b}$, their standard errors, and an LD correlation matrix $\mathbf R$ from a reference sample. For standardised genotypes $E[\hat{\mathbf b}\mid\boldsymbol\beta]=\mathbf R\boldsymbol\beta$, and the Gaussian prior gives

$$\hat{\boldsymbol\beta}=\Big(\mathbf R+\frac{m}{N h^2_{SNP}}\mathbf I\Big)^{-1}\hat{\mathbf b},$$

which is RR-BLUP again. LDpred2 (Privé, Arbel and Vilhjálmsson 2020, Bioinformatics 36:5424) uses the BayesC spike-and-slab prior, PRS-CS a continuous shrinkage prior, SBayesR (Lloyd-Jones et al. 2019, Nat Commun 10:5086) the BayesR mixture, and SBayesRC (Zheng et al. 2024, Nat Genet, 10.1038/s41588-024-01704-y) a mixture whose proportions depend on functional annotation (Ch. 115). The additional failure mode is mismatch between $\mathbf R$ and the GWAS sample, which makes the Gibbs sampler diverge or return inflated effects. Clumping and thresholding, which keeps the strongest SNP per LD block below a $P$-value cutoff, remains the baseline.

### Different population, different limits

With $M_e$ in the tens of thousands and no relatives in training, accuracy depends on hundreds of thousands to millions of participants. Height is the best case. In Yengo et al. (2022, Nature, 10.1038/s41586-022-05275-y), 12,111 independent genome-wide significant SNPs reach an $R^2$ of about 0.40 in people of European ancestries, 80% of $h^2_{SNP}$, and combining the score with parental height exceeds 0.54.

The second limit is ancestry (Ch. 100). In people of predominantly African ancestries the same height score reaches about 0.10. Privé et al. (2022, Am J Hum Genet; bioRxiv 10.1101/2021.02.05.21251061) trained scores for 245 traits on 391,124 UK participants and measured partial $r^2$ relative to a held-out UK group: 94% in people born in Poland, 72% in Iran, 65% in India, 49% in China, 25% in the Caribbean and 18% in Nigeria, close to linear in genetic distance. The formula for $r^2$ given above assumes that training and target individuals come from one population. When they do not, allele frequencies differ, LD between the scored SNP and the causal variant differs, and predictions weaken even if every causal effect is identical. Yengo et al. attribute up to about 84% of the European to African loss for height to those two factors. Ch. 115 treats transfer in detail.

A third difference is confounding. Breeding trials randomise genotypes to plots. A human score also absorbs population stratification, assortative mating and the effect of parental genotype on the rearing environment. Mostafavi et al. (2020, eLife 9:e48376) report that accuracy varies within a single ancestry group by age, sex and socioeconomic status, and that scores derived from sibling comparisons predict less than standard ones for social traits. A breeder needs $\mathrm{cor}(\hat g,g)$ among candidates raised together. A clinician needs calibrated absolute risk in people unlike the training sample, and the first does not deliver the second.

## Validation

The split decides which quantity is estimated.

| Split | Information available to the model | Question answered |
|---|---|---|
| Random individuals | siblings and cousins in training | prediction of untested members of tested families |
| Leave-family-out | population LD, distant relationship | new crosses within the germplasm |
| Forward in time | parents and grandparents | next cycle, including decay through selection |
| Leave-population-out | shared LD phase only | transfer to another breed or ancestry |

Ch. 14 covers splits for sequence models generally. Three additional rules apply here. Any step that uses phenotypes, including marker selection by GWAS and the computation of adjusted entry means across trials, has to be repeated inside each training fold. Correlations should be computed within families or environments and then averaged when selection acts within them, since a pooled correlation rewards predicting group means. And the pedigree model belongs in every table: the gain attributable to DNA is the difference from pedigree BLUP, which costs nothing to genotype.
