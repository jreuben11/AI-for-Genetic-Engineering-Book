# Chapter 111 - Machine Learning for Complex Traits

- [The empirical record](#the-empirical-record)
  - [Benchmarks across species](#benchmarks-across-species)
  - [Why linearity is hard to beat](#why-linearity-is-hard-to-beat)
- [Phantom non-linearity](#phantom-non-linearity)
  - [Joint tagging](#joint-tagging)
  - [Structure](#structure)
- [Where non-linearity helps](#where-non-linearity-helps)
  - [A controlled comparison](#a-controlled-comparison)
  - [Conditions found in real data](#conditions-found-in-real-data)
- [Designing the comparison](#designing-the-comparison)
  - [Baseline and controls](#baseline-and-controls)
  - [Splits and metrics](#splits-and-metrics)
  - [Uncertainty](#uncertainty)
  - [Reporting predictions against the ceiling](#reporting-predictions-against-the-ceiling)
- [Practical choices](#practical-choices)

Neural networks, tree ensembles and transformers have been applied to genotype-to-phenotype prediction since the early 2000s, and the comparison with penalised linear regression keeps returning the same answer. For most traits, at the sample sizes that exist, the linear model is as good or better. The exceptions are real and have identifiable causes. A third category, apparent exceptions produced by linkage disequilibrium, population structure or an uneven comparison, is larger than the second. This chapter assumes the models and the accuracy theory of Ch. 110.

## The empirical record

### Benchmarks across species

| Study | Data | Finding |
|---|---|---|
| Bellot, de los Campos and Pérez-Enciso 2018, Genetics 210:809 | 102,221 UK Biobank participants, 5 traits | linear models ahead for height; convolutional networks comparable for bone mineral density; differences never large |
| Azodi et al. 2019, G3 9:3691 | 18 traits in 6 plant species | no algorithm best throughout; networks below other non-linear methods and more variable between replicates; averages of 5 or 11 algorithms best or tied for best on 12 of 18 traits |
| Quesada-Traver et al. 2025, BMC Genomics 26:953 (EasyGeSe) | 10 species | mean $r=0.62$; random forest +0.014, LightGBM +0.021, XGBoost +0.025 over the other models, with 100 tuning trials each |
| Kelemen et al. 2025, Nat Commun 16:5122 | 28 UK Biobank traits | networks reach 93 to 95% of the $r^2$ of linear baselines |
| GPBench 2026, bioRxiv 10.64898/2026.10.31.762999 | 16 species, 57 traits, 21 methods | mixed-model and Bayesian methods competitive and stable; tree ensembles lead in several species; sequence-based networks highly variable |

Predictive ability in the EasyGeSe set ranges from $-0.08$ to 0.96 between species and traits. A gain of 0.02 from the choice of method sits inside a range of one unit due to the data, as the formula of Ch. 110 implies.

Pretrained and foundation models have not altered the pattern. An untuned tabular foundation model, TabPFN-3.5, was compared with GBLUP, RKHS and elastic net on identical splits of 18 traits (Flagel 2026, bioRxiv 10.64898/2026.11.03.764067). It scored higher on 12, significantly so on four, and significantly lower on one; the largest significant gain was 0.047 in correlation, for rice flowering time. Kim et al. (2026, arXiv:2612.07703) used embeddings from plant genomic language models, GPN, PlantCaduceus and AgroNT, as predictors. GBLUP reached 0.76 against 0.57 to 0.60 in Arabidopsis and 0.51 against 0.36 to 0.37 in maize. In rice the embeddings gave correlations from $-0.015$ to 0.022, below a random projection of the genotypes, and GBLUP 0.21. The language models were not fine-tuned in that study. Their role as variant-effect predictors is a separate question (Ch. 121).

### Why linearity is hard to beat

Four reasons combine.

**Variance is mostly additive.** The linear projection already contains most of the signal of dominant and interacting loci at typical allele frequencies (Ch. 109).

**What is left is spread over many terms.** With $m$ SNPs there are $m(m-1)/2$ pairs. Interaction variance that is distributed over thousands of pairs has a very large effective number of parameters, and the reliability formula applied to it gives values near zero at any available $N$.

**The predictors are exchangeable.** Images and text have locality, translation symmetry and compositional structure that convolution and attention encode. The columns of a genotype matrix have only LD, which a covariance matrix summarises. An architecture prior on a SNP vector encodes nothing true about it.

**Sample size is counted in individuals.** Breeding sets have $10^2$ to $10^4$ genotypes, and the thousands of plots behind them replicate the same genotypes. Biobanks have $10^5$ to $10^6$ people and a genetic signal of low variance per person.

## Phantom non-linearity

### Joint tagging

A non-linear model can beat a linear one on a trait with purely additive genetics. The markers in the model are not the causal variants. Two markers that each tag one additive variant imperfectly carry information in their combination, because the haplotype identifies the causal allele better than either marker does. The example computes population $R^2$ exactly from haplotype frequencies.

```python
import numpy as np

def best_r2(hap, freq):
    """hap: haplotypes over (marker 1, causal, marker 2). Exact R2 of linear and saturated predictors from markers."""
    n = len(hap); g, m1, m2, w = [], [], [], []
    for i in range(n):
        for j in range(n):
            d = hap[i] + hap[j]; m1.append(d[0]); g.append(d[1]); m2.append(d[2]); w.append(freq[i] * freq[j])
    g, m1, m2, w = map(np.array, (g, m1, m2, w)); g = g - w @ g; vg = w @ g**2
    def r2(cols):
        X = np.column_stack(cols).astype(float); b = np.linalg.lstsq(X * np.sqrt(w)[:, None], g * np.sqrt(w), rcond=None)[0]
        return 1 - w @ (g - X @ b)**2 / vg
    one = np.ones(len(g))
    return r2([one, m1, m2]), r2([one, m1, m2, m1 * m2]), r2([(m1 == a) & (m2 == b) for a in range(3) for b in range(3)])
hap = np.array([[1, 1, 1], [1, 0, 0], [0, 0, 1], [0, 0, 0]])
print("additive causal variant tagged by two markers: linear %.3f, +product %.3f, saturated %.3f" % best_r2(hap, np.array([0.2, 0.2, 0.2, 0.4])))
```
```text
additive causal variant tagged by two markers: linear 0.643, +product 0.818, saturated 0.833
```

The causal variant acts additively and there is one of it, but the product of the two markers raises $R^2$ from 0.64 to 0.82. A regression with an interaction term would declare epistasis, and a neural network would report a gain from non-linearity.

Kelemen et al. (2025) measured this in UK Biobank data. Their networks improved $r^2$ by a median of 6.86% over the same networks with linear activation functions, which looked like evidence for epistasis. In simulations with purely additive traits the non-linear network still gained 3.7%, and the gain fell to 0.2% ($P=0.40$) once SNP dosages were weighted by effects that account for LD. The same non-linear networks remained below ordinary linear polygenic scores. The authors conclude that the expectation that networks would outperform additive models for polygenic scores has not yet been realised.

Three controls detect joint tagging: use sequence or densely imputed genotypes so that causal variants are present; test interactions only between loci on different chromosomes; or supply haplotype alleles to the linear model (Ch. 115). If the advantage disappears it was LD. For prediction inside one population a tagging gain is still a gain. It is not evidence about biology, and it will not transfer to a population with different LD.

### Structure

A flexible model can also learn which family or subpopulation an individual belongs to and predict its mean. On a random split that is rewarded.

```python
from sklearn.ensemble import RandomForestRegressor
def biparental_panel(n_fam, n_per, m, rng):
    """Inbred lines, each from one of n_fam crosses between two unrelated inbred parents."""
    p = rng.beta(0.6, 0.6, m); P1, P2 = rng.random((2, n_fam, m)) < p
    fam = np.repeat(np.arange(n_fam), n_per); n = len(fam)
    start = rng.random((n, 1)) < 0.5; sw = rng.random((n, m)) < np.where(np.arange(m) % 50 == 0, 0.5, 0.02)
    from_first = (np.cumsum(sw, 1) + start) % 2 == 0                     # 50 markers per 1-Morgan chromosome
    return 2.0 * np.where(from_first, P1[fam], P2[fam]), fam

def gblup(Xtr, ytr, Xte, h2):
    mu = Xtr.mean(0); s = np.sqrt(((Xtr - mu)**2).sum() / len(Xtr)); Z, Zt = (Xtr - mu) / s, (Xte - mu) / s
    return Zt @ Z.T @ np.linalg.solve(Z @ Z.T + (1 - h2) / h2 * np.eye(len(Z)), ytr - ytr.mean()) + ytr.mean()

def within(p, y, f):
    return np.mean([np.corrcoef(p[f == k], y[f == k])[0, 1] for k in np.unique(f) if (f == k).sum() > 5])

rng = np.random.default_rng(2)
X, fam = biparental_panel(12, 100, 1000, rng)
g = X[:, rng.choice(1000, 200, replace=False)] @ rng.normal(size=200); g = (g - g.mean()) / g.std()
y = np.sqrt(0.5) * g + rng.normal(0, np.sqrt(0.5), len(g))
print("share of genetic variance between families: %.2f" % np.mean([(g[fam == f].mean())**2 for f in range(12)]))
order = rng.permutation(1200); fo = rng.permutation(12)
splits = {"random lines": [np.isin(np.arange(1200), order[i::4]) for i in range(4)],
          "whole families": [np.isin(fam, fo[i::4]) for i in range(4)]}
for lab, folds in splits.items():
    out = []
    for te in folds:
        tr = ~te; fm = np.array([y[tr & (fam == f)].mean() if (tr & (fam == f)).any() else y[tr].mean() for f in fam[te]])
        pg = gblup(X[tr], y[tr], X[te], 0.5)
        rf = RandomForestRegressor(200, max_features=0.1, min_samples_leaf=3, n_jobs=2, random_state=0).fit(X[tr], y[tr]).predict(X[te])
        out.append([np.corrcoef(fm, y[te])[0, 1] if fm.std() > 0 else np.nan] + [np.corrcoef(p, y[te])[0, 1] for p in (pg, rf)] + [within(p, y[te], fam[te]) for p in (pg, rf)])
    m = np.mean(out, 0)
    print(f"{lab:14s} pooled r: family mean {m[0]:.2f}, GBLUP {m[1]:.2f}, random forest {m[2]:.2f} | within-family r: GBLUP {m[3]:.2f}, random forest {m[4]:.2f}")
```
```text
share of genetic variance between families: 0.55
random lines   pooled r: family mean 0.55, GBLUP 0.65, random forest 0.62 | within-family r: GBLUP 0.40, random forest 0.36
whole families pooled r: family mean nan, GBLUP 0.35, random forest 0.24 | within-family r: GBLUP 0.29, random forest 0.14
```

With lines split at random, the training mean of a line's own family correlates 0.55 with phenotype, using no marker at all; for new families that predictor is constant and its correlation undefined (`nan`). Within-family accuracy of GBLUP is 0.40, and it falls to 0.29 when the families are new. The random forest drops from 0.62 to 0.24 in pooled correlation. Its partitions identify families in the first case and have no matching ones in the second.

Flagel (2026) shows the same in 5,014 soybean nested-association lines. On random splits GBLUP reached 0.467, 0.480 and 0.655 for height, maturity and yield, and on held-out families 0.139, 0.066 and 0.352. TabPFN led on random splits by up to 0.044, but the between-family correlation was 0.92 to 0.98 and the within-family correlation 0.03 to 0.19. Adding family as a fixed effect to GBLUP gave 0.519, 0.532 and 0.699, equal to TabPFN with the same term (0.533, 0.530, 0.696). The apparent advantage was a different amount of shrinkage applied to family means.

## Where non-linearity helps

### A controlled comparison

The simulation holds LD, sample size and $H^2=0.6$ fixed and changes the architecture. The first trait has 60 additive loci. In the second, half of the genetic variance comes from four loci that act through logical rules, one pair requiring both alleles and the other cancelling when both are present. The network is run twice, with rectified and with identity activations; the second is a linear model with the network's optimiser and implicit regularisation, so the difference between them isolates non-linearity from training procedure.

```python
import jax, jax.numpy as jnp
from functools import partial
from sklearn.ensemble import HistGradientBoostingRegressor
rng = np.random.default_rng(0)
def genotypes(n, m, rng, block=10, rho=0.9):
    """Unrelated individuals; LD within blocks from a thresholded first-order autoregression."""
    out = np.zeros((n, m)); thr = rng.normal(0, 0.7, m)
    for _ in range(2):
        z = rng.normal(size=(n, m))
        for j in range(m):
            if j % block: z[:, j] = rho * z[:, j-1] + np.sqrt(1 - rho**2) * z[:, j]
        out += z < thr
    return out

@partial(jax.jit, static_argnames=("linear", "steps", "width"))
def fit_mlp(key, X, y, Xv, yv, Xt, l2, linear=False, steps=1200, width=32):
    act = (lambda u: u) if linear else jax.nn.relu
    k1, k2, k3, key = jax.random.split(key, 4); m = X.shape[1]
    P = {"W1": jax.random.normal(k1, (m, width)) / jnp.sqrt(m), "b1": jnp.zeros(width),
         "W2": jax.random.normal(k2, (width, width)) / jnp.sqrt(width), "b2": jnp.zeros(width),
         "w3": jnp.zeros(width), "b3": 0.0}
    f = lambda P, X: act(act(X @ P["W1"] + P["b1"]) @ P["W2"] + P["b2"]) @ P["w3"] + P["b3"]
    loss = lambda P, X, y: jnp.mean((f(P, X) - y)**2) + l2 * sum((P[k]**2).sum() for k in ("W1", "W2", "w3"))
    zeros = jax.tree.map(jnp.zeros_like, P)
    def step(s, i):
        P, mt, vt, best, Pb, key = s; key, k = jax.random.split(key)
        idx = jax.random.choice(k, X.shape[0], (256,)); g = jax.grad(loss)(P, X[idx], y[idx])
        mt = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, mt, g); vt = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, vt, g)
        c1, c2 = 1 - 0.9**(i + 1), 1 - 0.999**(i + 1)
        P = jax.tree.map(lambda p, a, b: p - 1e-3 * (a / c1) / (jnp.sqrt(b / c2) + 1e-8), P, mt, vt)
        ev = jax.lax.cond(i % 25 == 0, lambda: jnp.mean((f(P, Xv) - yv)**2), lambda: jnp.inf); better = ev < best
        Pb = jax.tree.map(lambda a, b: jnp.where(better, a, b), P, Pb)           # early stopping on validation
        return (P, mt, vt, jnp.where(better, ev, best), Pb, key), None
    s, _ = jax.lax.scan(step, (P, zeros, zeros, jnp.inf, P, key), jnp.arange(steps))
    return f(s[4], Xt), s[3]
```

```python
def ridge(X, y, Xv, yv, Xt, l2):
    w, V = np.linalg.eigh(X.T @ X); c = V.T @ (X.T @ (y - y.mean()))
    betas = [V @ (c / (w + l)) for l in l2]; k = np.argmin([np.mean((Xv @ b + y.mean() - yv)**2) for b in betas])
    return Xt @ betas[k] + y.mean()

def compare(arch, n, rep, m=300, h2=0.6):
    r = np.random.default_rng([rep, n]); X = genotypes(n + 2000, m, r); S = (X - X.mean(0)) / X.std(0)
    q = r.permutation(m); poly = S[:, q[:60]] @ r.normal(size=60); poly /= poly.std()
    a, b, c, d = (X[:, j] > 0 for j in q[60:64])
    big = (a & b).astype(float) - (c ^ d).astype(float); big = (big - big.mean()) / big.std()
    g = {"additive": poly, "additive + 4-locus epistasis": np.sqrt(0.5) * poly + np.sqrt(0.5) * big}[arch]
    y = np.sqrt(h2) * g / g.std() + r.normal(0, np.sqrt(1 - h2), n + 2000)
    nv = n // 5; tr, va, te = slice(0, n - nv), slice(n - nv, n), slice(n, None)
    sp = (S[tr], y[tr], S[va], y[va], S[te]); js = [jnp.asarray(v, jnp.float32) for v in sp]
    pred = {"ridge / GBLUP": ridge(*sp, np.geomspace(10, 1e5, 20))}
    for lab, lin in (("MLP, linear act.", True), ("MLP, ReLU", False)):
        fits = [fit_mlp(jax.random.key(rep), *js, l2, linear=lin) for l2 in (1e-3, 1e-2)]
        pred[lab] = np.asarray(min(fits, key=lambda f: float(f[1]))[0])
    gb = [HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, max_leaf_nodes=l).fit(S[tr], y[tr]) for l in (4, 12)]
    pred["boosted trees"] = min(gb, key=lambda f: np.mean((f.predict(S[va]) - y[va])**2)).predict(S[te])
    return {k: np.corrcoef(p, g[te])[0, 1] for k, p in pred.items()}

for arch in ("additive", "additive + 4-locus epistasis"):
    for n in (500, 2000, 8000):
        res = [compare(arch, n, rep) for rep in range(3)]
        print(f"{arch:29s} n={n:5d} " + "  ".join(f"{k} {np.mean([r[k] for r in res]):.2f}" for k in res[0]))
```
```text
additive                      n=  500 ridge / GBLUP 0.80  MLP, linear act. 0.75  MLP, ReLU 0.70  boosted trees 0.75
additive                      n= 2000 ridge / GBLUP 0.94  MLP, linear act. 0.92  MLP, ReLU 0.88  boosted trees 0.89
additive                      n= 8000 ridge / GBLUP 0.98  MLP, linear act. 0.98  MLP, ReLU 0.95  boosted trees 0.94
additive + 4-locus epistasis  n=  500 ridge / GBLUP 0.65  MLP, linear act. 0.53  MLP, ReLU 0.49  boosted trees 0.78
additive + 4-locus epistasis  n= 2000 ridge / GBLUP 0.80  MLP, linear act. 0.78  MLP, ReLU 0.75  boosted trees 0.91
additive + 4-locus epistasis  n= 8000 ridge / GBLUP 0.84  MLP, linear act. 0.83  MLP, ReLU 0.84  boosted trees 0.95
```

On the additive trait ridge leads or ties the linear network, which leads the ReLU network at every $n$, and the distances shrink with data, so the penalty for unneeded flexibility is a sample-size effect. On the epistatic trait boosted trees win by 0.11 to 0.13 at every $n$, because a shallow tree is the right prior for a few thresholded interactions among large effects. The ReLU network, which can represent the same function, only draws level with ridge at 8,000 individuals. Representational capacity was never the constraint.

### Conditions found in real data

- **Few loci of large effect with dominance.** Bell et al. (2025, medRxiv 10.1101/2025.10.10.25337750) compared an additive score, a dominance-adjusted score, a neural network and XGBoost on ten UK Biobank traits, given the same SNPs. All four agreed for height. For nine traits with known dominance loci the flexible models were ahead, by 0.211 in $R^2$ for lipoprotein(a), a trait controlled largely by one locus, and by 0.081 for alkaline phosphatase. In their simulations the advantage required high heritability and low polygenicity, and at $h^2=0.10$ with 1,000 causal SNPs the additive score won.
- **Purely epistatic architectures among large effects.** Howard, Carriquiry and Beavis (2014, G3 4:1027) simulated F2 populations with interaction and no marginal effects. At heritability 0.70 parametric models scored between $-0.01$ and 0.09, against 0.29 to 0.35 for kernel and support-vector methods. With additive genetics the parametric models scored about 0.80 to 0.83 and the non-parametric ones 0.67 to 0.78. Both scenarios are extremes.
- **Inputs other than SNPs.** Weather sequences, images, spectra and gene expression have structure that networks exploit. In multi-environment prediction the gains from deep models came from the environment term (Ch. 112), and image-derived traits are a measurement problem for which convolutional networks are standard (Ch. 113).
- **Many correlated outputs.** Joint prediction of thousands of expression traits or spectra benefits from shared factors, which can be linear (Runcie et al. 2021, Genome Biol 22:213).

Combining methods is a cheaper source of gain than replacing them. Averages of a linear mixed model with a tree ensemble or kernel model were consistently near the top in Azodi et al. (2019), since their errors are partly independent. A useful construction fits GBLUP first and trains the flexible model on its out-of-fold residuals, so that the second stage can add signal and cannot lose the first.

## Designing the comparison

### Baseline and controls

1. **Tune the linear model as hard as the network.** Variance components by REML or cross-validated shrinkage, a sparse alternative (BayesR or elastic net), and an RKHS kernel. A comparison with a single untuned ridge penalty is not informative.
2. **Give both models the same information.** Fixed effects for family, trial and ancestry components, the same SNPs, the same preprocessing. A network given raw location codes against a GBLUP given none measures the codes.
3. **Include the linear-activation twin.** It separates non-linearity from initialisation, early stopping and dropout.
4. **Include trivial predictors:** family mean, environment mean, nearest relative.
5. **Simulate an additive trait on the real genotypes** at the estimated heritability. Any advantage the flexible model shows there is joint tagging or structure, and is the null value for the real trait.
6. **Freeze the test set** before tuning begins. Hyperparameter search inside the outer loop with a hundred trials per fold on 300 lines selects noise.

Published numbers cannot stand in for a re-run baseline. In Flagel's benchmark a GBLUP run on new splits also ranked first on 5 of 18 traits when set against the published table of ten methods.

### Splits and metrics

The split must match the deployment: new lines of tested families, new families, a later cycle, or a new environment (Ch. 110, Ch. 14). Correlations should be reported within family and within environment as well as pooled.

Metric choice changes conclusions. Lv et al. (2026, bioRxiv 10.64898/2026.10.03.756375) evaluated 22 metrics on entries to the 2022 maize Genomes to Fields competition. Ranking teams by RMSE and by within-environment Pearson correlation reversed 27% of team pairs, and 94 to 95% of the pooled correlation was carried by environment means. If selection happens within an environment, the within-environment rank correlation is the relevant measure. RMSE is relevant to forecasting absolute yield.

### Uncertainty

Repeated random splits share training data, so their score differences are correlated, and a paired $t$-test across them is badly miscalibrated. Nadeau and Bengio (2003, Mach Learn 52:239) replace the variance factor $1/J$ by $1/J+n_{test}/n_{train}$.

```python
from scipy import stats

def corrected_t(d, n_train, n_test):
    """Nadeau-Bengio test for J paired score differences from overlapping resampled splits."""
    d = np.asarray(d); J = len(d); se = np.sqrt((1 / J + n_test / n_train) * d.var(ddof=1))
    t = d.mean() / se; return d.mean(), 2 * stats.t.sf(abs(t), J - 1)

def pair_diffs(rng, J=25, n=300, frac=0.2):
    """Two equally good models, each given half of the predictors, scored on J random splits."""
    X = rng.normal(size=(n, 20)); y = 0.3 * X.sum(1) + 2 * rng.normal(size=n); d = []
    for _ in range(J):
        te = rng.permutation(n)[: int(frac * n)]; tr = np.setdiff1d(np.arange(n), te); r = []
        for c in (slice(0, 10), slice(10, 20)):
            b = np.linalg.lstsq(X[tr][:, c], y[tr], rcond=None)[0]; r.append(np.corrcoef(X[te][:, c] @ b, y[te])[0, 1])
        d.append(r[0] - r[1])
    return d
rej = np.array([[stats.ttest_1samp(d, 0).pvalue < 0.05, corrected_t(d, 240, 60)[1] < 0.05] for d in (pair_diffs(rng) for _ in range(400))])
print("false positive rate at 0.05: naive paired t %.2f, corrected %.2f" % tuple(rej.mean(0)))
```
```text
false positive rate at 0.05: naive paired t 0.51, corrected 0.09
```

The naive test declares a winner between two equal models about half of the time. The corrected version is close to nominal. Even with a valid test, a test set of 200 lines gives a correlation a standard error near $(1-r^2)/\sqrt{200}\approx 0.05$, larger than most reported gains, although paired differences are more precise than either score. For the maize competition Lv et al. put the resolvable difference in mean within-environment correlation at 0.04 to 0.12, and the two leading teams were separated by 0.003.

Claims should therefore be made over traits and data sets as the unit of replication, with the number of traits won, lost and tied, and the size of the median difference. A method that wins on 12 of 18 traits has a one-sided sign-test $P$ of 0.12.

### Reporting predictions against the ceiling

A predictive ability of 0.45 can be close to perfect or poor, depending on the reliability of the phenotype. Dividing by $h$ of the validation records gives accuracy for additive predictions. For a non-linear model that captures $V_D$ and $V_I$ the divisor is $H$, and the gain may be useless to the breeder, since a predictor of total genetic value ranks potential clones or hybrids correctly and potential parents less well. The two uses need separate targets: breeding value for parents, genotypic value for varieties.

## Practical choices

| Situation | First model | Worth adding |
|---|---|---|
| Closed breeding population, $n<5{,}000$, polygenic trait | GBLUP or single-step | RKHS; ensemble average |
| Known or suspected major genes | BayesR, or GBLUP with major loci as fixed effects | boosted trees on selected loci plus the GBLUP prediction |
| Hybrids from inbred parents | general plus specific combining ability kernels | dominance kernel |
| Many environments with weather | reaction-norm mixed model (Ch. 112) | network or trees for the environmental mean |
| Human trait from summary statistics | SBayesR, LDpred2 or an annotated prior | explicit dominance and HLA terms for biomarkers and immune disease |
| Images, spectra or sequence as input | pretrained encoder, then a linear mixed model on its outputs | end-to-end training when labels exceed about $10^4$ |

A linear model also provides what a breeding or clinical pipeline needs downstream: marker effects that can be stored and applied to a new array, calibrated prediction-error variances, a decomposition by chromosome or annotation, and an update rule when new records arrive. A flexible model that gains 0.01 in correlation has to repay the loss of those properties.
