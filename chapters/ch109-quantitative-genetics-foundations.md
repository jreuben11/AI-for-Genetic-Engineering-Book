# Chapter 109 - Quantitative Genetics Foundations

- [From effects to variances](#from-effects-to-variances)
  - [One locus](#one-locus)
  - [Several loci](#several-loci)
- [Heritability and breeding value](#heritability-and-breeding-value)
  - [Definitions](#definitions)
  - [Resemblance between relatives](#resemblance-between-relatives)
- [Relationship matrices](#relationship-matrices)
  - [From pedigree](#from-pedigree)
  - [From markers](#from-markers)
  - [Dominance and epistatic relationship matrices](#dominance-and-epistatic-relationship-matrices)
- [Estimating variance components](#estimating-variance-components)
  - [The mixed model and REML](#the-mixed-model-and-reml)
  - [Production software](#production-software)
- [Pedigree and SNP heritability estimate different things](#pedigree-and-snp-heritability-estimate-different-things)
- [Non-additive variance in practice](#non-additive-variance-in-practice)
- [Accuracy, reliability and what heritability does not give](#accuracy-reliability-and-what-heritability-does-not-give)

A quantitative trait is a measurement such as height, grain yield or milk protein that varies continuously because many genomic positions and many environmental inputs each move it slightly. Quantitative genetics predicts and manipulates such traits without identifying the positions. Its central objects are variances and covariances between relatives, and its central computation is a Gaussian mixed model whose covariance matrix is known up to scale from genealogy or from DNA.

The biology required is small. A diploid organism carries two copies of each chromosome, one inherited from each parent. At a biallelic site the two alternative sequences are alleles, and an individual's genotype is coded as the count $x \in \{0,1,2\}$ of one designated allele. When a parent makes a gamete it transmits one of its two copies at every site, chosen by a process that switches between the copies at a few random crossover points per chromosome, so neighbouring sites travel together and sites on different chromosomes are transmitted independently. An individual is homozygous at a site if its two alleles match and heterozygous if they differ. In a large randomly mating population with allele frequency $p$, genotype counts are binomial$(2,p)$, a state called Hardy-Weinberg equilibrium.

## From effects to variances

### One locus

Write the genotypic values of the three genotypes at a locus as $-a$, $d$ and $+a$ around the midpoint of the homozygotes. The gene action is additive if $d=0$, completely dominant if $|d|=a$. Regressing genotypic value on allele count over the population gives the average effect of an allele substitution, with $q=1-p$:

$$\alpha = a + d(q-p), \qquad V_A = 2pq\,\alpha^2, \qquad V_D = (2pq\,d)^2.$$

$V_A$ is the variance of the fitted regression and $V_D$ the variance of its residual. Additive variance is therefore a statement about a least-squares fit in a population with given allele frequencies. It is not a statement about gene action, because $d$ enters $\alpha$.

```python
import numpy as np

def one_locus(p, a, d):
    q = 1 - p
    f = np.array([q*q, 2*p*q, p*p]); g = np.array([-a, d, a]); x = np.array([0, 1, 2])
    mu = f @ g; vx = f @ (x - 2*p)**2
    alpha = f @ ((x - 2*p) * (g - mu)) / vx          # least-squares slope on allele count
    va = alpha**2 * vx; vg = f @ (g - mu)**2
    return alpha, va, vg - va

for p in (0.05, 0.2, 0.5, 0.8):
    alpha, va, vd = one_locus(p, a=1.0, d=1.0)
    print(f"p={p:.2f}  alpha={alpha:.2f}  V_A={va:.4f}  V_D={vd:.4f}  V_A/V_G={va/(va+vd):.2f}")
```
```text
p=0.05  alpha=1.90  V_A=0.3430  V_D=0.0090  V_A/V_G=0.97
p=0.20  alpha=1.60  V_A=0.8192  V_D=0.1024  V_A/V_G=0.89
p=0.50  alpha=1.00  V_A=0.5000  V_D=0.2500  V_A/V_G=0.67
p=0.80  alpha=0.40  V_A=0.0512  V_D=0.1024  V_A/V_G=0.33
```

A completely dominant locus yields 97% additive variance when the dominant allele is rare and 33% when it is common. The same arithmetic applies between loci.

### Several loci

With $x_1$ and $x_2$ at two unlinked loci, genotypic value decomposes orthogonally into additive (A), dominance (D), and interaction terms: additive-by-additive (AA), additive-by-dominance (AD) and dominance-by-dominance (DD). Interaction of effects between loci is epistasis. Each component is again a projection, so its share depends on frequency.

```python
def two_locus_fractions(p1, p2, w):
    f1 = np.array([(1-p1)**2, 2*p1*(1-p1), p1**2]); f2 = np.array([(1-p2)**2, 2*p2*(1-p2), p2**2])
    f = np.outer(f1, f2).ravel(); g = w.ravel()
    def basis(p):
        x = np.array([0., 1., 2.]); q = 1 - p
        return x - 2*p, np.array([-2*p*p, 2*p*q, -2*q*q])
    (a1, d1), (a2, d2) = basis(p1), basis(p2); one = np.ones(3)
    terms = {"A": [(a1, one), (one, a2)], "D": [(d1, one), (one, d2)],
             "AA": [(a1, a2)], "AD+DD": [(a1, d2), (d1, a2), (d1, d2)]}
    vg = f @ (g - f @ g)**2; out = {}
    for name, pairs in terms.items():
        cols = [np.outer(u, v).ravel() for u, v in pairs]
        out[name] = sum((f @ (c*g))**2 / (f @ c**2) for c in cols) / vg
    return out

x = np.arange(3.)
for lab, w in {"x1*x2": np.outer(x, x), "both carried": np.outer(x > 0, x > 0).astype(float)}.items():
    for p in (0.1, 0.5, 0.9):
        print(f"{lab:13s} p={p}", {k: round(float(v), 2) for k, v in two_locus_fractions(p, p, w).items()})
```
```text
x1*x2         p=0.1 {'A': 0.31, 'D': 0.0, 'AA': 0.69, 'AD+DD': 0.0}
x1*x2         p=0.5 {'A': 0.8, 'D': 0.0, 'AA': 0.2, 'AD+DD': 0.0}
x1*x2         p=0.9 {'A': 0.97, 'D': 0.0, 'AA': 0.03, 'AD+DD': 0.0}
both carried  p=0.1 {'A': 0.3, 'D': 0.02, 'AA': 0.61, 'AD+DD': 0.07}
both carried  p=0.5 {'A': 0.57, 'D': 0.29, 'AA': 0.06, 'AD+DD': 0.08}
both carried  p=0.9 {'A': 0.18, 'D': 0.81, 'AA': 0.0, 'AD+DD': 0.0}
```

The purely multiplicative function $x_1x_2$ is 31% additive variance at $p=0.1$ and 97% at $p=0.9$. Averaged over the U-shaped allele-frequency distribution expected for mutations drifting in a finite population, Hill, Goddard and Visscher (2008, PLoS Genet, 10.1371/journal.pgen.1000008) derive an additive share of 0.8 for a completely dominant locus and 0.92 for an additive-by-additive pair at $N=1000$. Their duplicate-factor model with very many loci is a counterexample, with a share that tends to zero.

Two consequences are used throughout Part XIII. A small estimate of non-additive variance does not show that genes act additively (Huang and Mackay 2016, PLoS Genet 12:e1006421). Conversely, abundant molecular interaction does not imply that a linear predictor on allele counts will do badly, because the linear part of the interaction is already in $V_A$.

## Heritability and breeding value

### Definitions

For a phenotype $P = G + E$ with independent genetic and environmental parts,

$$V_P = V_A + V_D + V_I + V_E, \qquad H^2 = \frac{V_A+V_D+V_I}{V_P}, \qquad h^2 = \frac{V_A}{V_P}.$$

$H^2$ is broad-sense and $h^2$ narrow-sense heritability. Both are ratios for one population, in one range of environments, on one measurement protocol. Averaging $r$ replicate plots divides the plot-error variance by $r$ and raises $H^2$ with no genetic change, so a heritability from a plant trial has to be quoted with its basis: single plot, or entry mean over a stated design.

The breeding value of an individual is the sum over loci of its allele counts times $\alpha$, expressed as a deviation from the population mean. A parent transmits half its breeding value on average, because a gamete carries one allele per locus. Dominance deviations are properties of allele pairs, which meiosis breaks up, so they are not transmitted. $h^2$ therefore governs response to selection among sexually reproduced candidates (Ch. 114), whereas $H^2$ governs the value of a genotype that is copied unchanged: a clone of potato or cassava, an inbred line, or an F1 hybrid remade from the same two inbred parents.

An offspring's breeding value is

$$a_i = \tfrac12 a_s + \tfrac12 a_d + m_i, \qquad \mathrm{Var}(m_i) = \tfrac12\Big(1 - \tfrac{F_s+F_d}{2}\Big)V_A,$$

where $s$ and $d$ are sire and dam, $F$ is the inbreeding coefficient, and $m_i$ is the Mendelian sampling term generated by which parental alleles were drawn. For non-inbred parents half of the additive variance is regenerated within families each generation. Parent-average prediction cannot see it. Markers can, and that is the origin of the advantage of genomic over pedigree selection of young candidates.

### Resemblance between relatives

Two alleles are identical by descent (IBD) if they are copies of one ancestral allele. If relatives share a fraction $\phi$ of their additive genome IBD and have probability $\delta$ of sharing both alleles IBD at a locus, their genetic covariance is $\phi V_A + \delta V_D$ plus interaction terms with coefficients $\phi^2$, $\phi\delta$ and $\delta^2$.

| Pair | $\phi$ | $\delta$ | Covariance (no epistasis) | Usual contaminant |
|---|---|---|---|---|
| Parent and offspring | 1/2 | 0 | $V_A/2$ | shared household, maternal effect |
| Half siblings | 1/4 | 0 | $V_A/4$ | small if they share only the sire |
| Full siblings | 1/2 | 1/4 | $V_A/2 + V_D/4$ | litter, nest, plot or household |
| Monozygotic twins, clones | 1 | 1 | $V_A + V_D$ | shared environment, vegetative carry-over |

Classical estimators equate these to observed covariances. Regressing offspring on mid-parent has slope $h^2$. Four times the sire variance component in a half-sib design estimates $V_A$ with little dominance or maternal contamination, which is why it became the default in livestock. Twin designs estimate $h^2$ from $2(r_{MZ}-r_{DZ})$ and inherit the assumption that monozygotic and dizygotic pairs share environments equally.

## Relationship matrices

### From pedigree

Collect the additive coefficients $\phi$ for every pair of individuals in the numerator relationship matrix $\mathbf A$, with $A_{ii}=1+F_i$, so that $\mathrm{Var}(\mathbf a)=\mathbf A V_A$. Ordering individuals so that parents precede offspring gives a recursion: the row of $i$ is the mean of its parents' rows, and $F_i = A_{sd}/2$.

Mixed-model equations need $\mathbf A^{-1}$, which would cost $O(n^3)$ if formed from $\mathbf A$. Henderson (1976, Biometrics 32:69) noted that the recursion for $a_i$ above is a sparse triangular factorisation $\mathbf A = \mathbf T\mathbf D\mathbf T'$, so $\mathbf A^{-1}$ is assembled directly by adding at most nine numbers per individual. Conditional on its parents an animal's breeding value is independent of all other non-descendants, and the zeros in $\mathbf A^{-1}$ encode that conditional independence.

```python
def tabular_A(sire, dam):
    n = len(sire); A = np.zeros((n, n))
    for i in range(n):
        s, d = sire[i], dam[i]                            # -1 marks an unknown parent
        row = 0.5 * ((A[s, :i] if s >= 0 else 0) + (A[d, :i] if d >= 0 else 0))
        A[i, :i] = A[:i, i] = row
        A[i, i] = 1 + (0.5 * A[s, d] if s >= 0 and d >= 0 else 0)
    return A

def henderson_Ainv(sire, dam, F):
    n = len(sire); Ainv = np.zeros((n, n))
    for i in range(n):
        ps = [p for p in (sire[i], dam[i]) if p >= 0]
        dii = 1 - sum(0.25 * (1 + F[p]) for p in ps)      # Mendelian sampling variance / V_A
        idx = np.array([i] + ps); w = np.array([1.0] + [-0.5] * len(ps))
        Ainv[np.ix_(idx, idx)] += np.outer(w, w) / dii
    return Ainv

# 0,1 founders; 2,3 full sibs; 4 half sib of 2 and 3; 5 = 2 x 3, hence inbred
sire = np.array([-1, -1, 0, 0, 0, 2]); dam = np.array([-1, -1, 1, 1, -1, 3])
A = tabular_A(sire, dam); print(A)
Ainv = henderson_Ainv(sire, dam, np.diag(A) - 1)
print("max |A Ainv - I| =", np.abs(A @ Ainv - np.eye(6)).max())
```
```text
[[1.   0.   0.5  0.5  0.5  0.5 ]
 [0.   1.   0.5  0.5  0.   0.5 ]
 [0.5  0.5  1.   0.5  0.25 0.75]
 [0.5  0.5  0.5  1.   0.25 0.75]
 [0.5  0.   0.25 0.25 1.   0.25]
 [0.5  0.5  0.75 0.75 0.25 1.25]]
max |A Ainv - I| = 2.220446049250313e-16
```

A dense array is used here for legibility; national evaluations store the nine contributions per animal in a sparse structure and compute $F$ without forming $\mathbf A$.

### From markers

$\mathbf A$ holds expectations given a genealogy. The realised sharing between two individuals differs from expectation because meiosis is random, and marker genotypes measure it. Let $\mathbf X$ be $n\times m$ allele counts and $\mathbf Z=\mathbf X-2\mathbf p'$. VanRaden (2008, J Dairy Sci 91:4414) gives two scalings:

$$\mathbf G_1 = \frac{\mathbf Z\mathbf Z'}{\sum_j 2p_jq_j}, \qquad \mathbf G_2 = \frac1m\sum_j \frac{\mathbf z_j\mathbf z_j'}{2p_jq_j}.$$

They correspond to different priors on SNP effects. $\mathbf G_1$ is the covariance implied by effects of equal variance per allele copy, so common variants explain more. $\mathbf G_2$, the default in GCTA and in PLINK 2's `--make-rel`, implies equal variance explained per SNP, so rare alleles have larger effects. LD-adjusted schemes such as LDAK (Speed et al. 2012, Am J Hum Genet 91:1011) implement a third assumption in which SNPs in regions of high linkage disequilibrium count less.

Linkage disequilibrium (LD) is the correlation of allele counts between sites. It arises because ancestral haplotypes are broken up slowly by recombination, and it lets a genotyped marker stand in for an ungenotyped causal variant nearby (Ch. 100).

The entries of $\mathbf G$ are relative to the allele frequencies used to centre it. Frequencies from the current sample make the average relationship about zero, and many pairs come out negative. Frequencies of the pedigree founders put $\mathbf G$ on the scale of $\mathbf A$, which is required before the two are combined in single-step models (Ch. 110). The code below drops founder haplotypes through a pedigree with explicit crossovers and compares the two matrices.

```python
rng = np.random.default_rng(1)
N_CHR, L_PER_CHR, MORGANS = 20, 500, 1.0                 # expected crossovers per chromosome = Morgans

def gamete(h, rng):
    """h: (2, chrom, locus) parental haplotypes. Crossovers without interference (Haldane)."""
    r = 0.5 * (1 - np.exp(-2 * MORGANS / (L_PER_CHR - 1)))
    sw = rng.random((N_CHR, L_PER_CHR)) < r
    sw[:, 0] = rng.random(N_CHR) < 0.5                    # chromosomes segregate independently
    return np.where(np.cumsum(sw, axis=1) % 2 == 0, h[0], h[1])

def founders(n, rng, n_anc=60):
    """Each founder haplotype is a mosaic of ancestral haplotypes, which creates local LD."""
    p = rng.beta(0.8, 0.8, (N_CHR, L_PER_CHR)).clip(0.05, 0.95)
    anc = (rng.random((n_anc, N_CHR, L_PER_CHR)) < p).astype(np.int8)
    out = np.empty((n, 2, N_CHR, L_PER_CHR), np.int8)
    for i in range(n):
        for k in range(2):
            sw = rng.random((N_CHR, L_PER_CHR)) < 0.04; sw[:, 0] = True
            seg = np.maximum.accumulate(np.where(sw, np.arange(L_PER_CHR), 0), axis=1)
            src = np.take_along_axis(rng.integers(n_anc, size=(N_CHR, L_PER_CHR)), seg, axis=1)
            out[i, k] = np.take_along_axis(anc, src[None], axis=0)[0]
    return out

def vanraden(X, p=None):
    p = X.mean(0) / 2 if p is None else p
    keep = (p > 0.01) & (p < 0.99); Z = X[:, keep] - 2 * p[keep]
    return Z @ Z.T / (2 * p[keep] * (1 - p[keep])).sum()

# 20 sires, 5 dams per sire, 5 offspring per dam
F0 = founders(120, rng)
sire = np.r_[-np.ones(120, int), np.repeat(np.arange(20), 25)]
dam = np.r_[-np.ones(120, int), np.repeat(np.arange(20, 120), 5)]
H = np.concatenate([F0, np.stack([np.stack([gamete(F0[s], rng), gamete(F0[d], rng)])
                                  for s, d in zip(sire[120:], dam[120:])])])
X = H.sum(1).reshape(len(H), -1).astype(float)
A = tabular_A(sire, dam); G = vanraden(X, p=X[:120].mean(0) / 2)
iu = np.triu_indices(620, 1)
for a in (0.0, 0.25, 0.5):
    g = G[iu][np.isclose(A[iu], a)]
    print(f"A={a:.2f}  pairs={g.size:6d}  mean G={g.mean():+.3f}  sd G={g.std():.3f}")
fs = (sire[iu[0]] == sire[iu[1]]) & (dam[iu[0]] == dam[iu[1]]) & (sire[iu[0]] >= 0)
print(f"full sibs: mean {G[iu][fs].mean():.3f}, sd {G[iu][fs].std():.3f}")
```
```text
A=0.00  pairs=184890  mean G=-0.008  sd G=0.013
A=0.25  pairs=  5000  mean G=+0.241  sd G=0.037
A=0.50  pairs=  2000  mean G=+0.493  sd G=0.037
full sibs: mean 0.493, sd 0.051
```

Realised relationships centre on their pedigree expectations with a spread set by genome length and crossover count. In 4,401 human sibling pairs genome-wide IBD sharing had mean 0.498, standard deviation 0.036 and range 0.374 to 0.617 (Visscher et al. 2006, PLoS Genet, 10.1371/journal.pgen.0020041). Species with fewer or shorter chromosomes have more spread, and so more within-family information for a marker model to use.

### Dominance and epistatic relationship matrices

Non-additive kernels follow the same construction with a different coding. For orthogonality to the additive term under Hardy-Weinberg proportions, the dominance covariate for genotypes 0, 1, 2 is $-2p^2$, $2pq$, $-2q^2$, and $\mathbf D = \mathbf W\mathbf W'/\sum(2p_jq_j)^2$ (Vitezica et al. 2013, Genetics 195:1223). Coding heterozygotes as 1 and homozygotes as 0 instead gives a matrix of genotypic, not statistical, dominance, whose variance component absorbs part of $V_A$. Epistatic kernels are Hadamard products, $\mathbf G\circ\mathbf G$ for AA and $\mathbf G\circ\mathbf D$ for AD, rescaled to unit mean diagonal (Vitezica et al. 2017, Genetics 206:1297).

Fitting these terms is easy and interpreting them is not. Tong, Yang and Li (bioRxiv 10.64898/2026.11.26.769574) simulated autotetraploid traits with no digenic dominance, and the standard additive-plus-dominance model still assigned a share of 0.37 to 0.38 of genetic variance to the dominance kernel. Across 11 public polyploid data sets the two kernels were nearly collinear (cosine 0.90 to 0.99), and none met the authors' criteria for a biological dominance claim, although adding the kernel raised predictive ability in alfalfa from 0.174 to 0.226. Prediction gain and variance interpretation have to be argued separately.

## Estimating variance components

### The mixed model and REML

With fixed effects $\mathbf b$ (means, trial, sex, age) and one genetic term,

$$\mathbf y = \mathbf{Xb} + \mathbf u + \mathbf e, \quad \mathbf u\sim N(\mathbf 0,\mathbf K\sigma_u^2),\quad \mathbf e\sim N(\mathbf 0,\mathbf I\sigma_e^2),$$

where $\mathbf K$ is $\mathbf A$ or $\mathbf G$. This is Gaussian process regression with a linear kernel and learned amplitudes. Restricted maximum likelihood (REML; Patterson and Thompson 1971, Biometrika 58:545) maximises the likelihood of contrasts of $\mathbf y$ that are free of $\mathbf b$, which removes the downward bias from treating estimated fixed effects as known. Rotating by the eigenvectors of $\mathbf K$ diagonalises the covariance, so after one $O(n^3)$ decomposition each likelihood evaluation costs $O(n)$.

Haseman-Elston regression is the moment alternative: for standardised phenotypes $E[y_iy_j] = h^2K_{ij}$, so $h^2$ is the slope of phenotype cross-products on relationship. It needs no matrix inversion, extends to biobank scale through randomised trace estimates, and is less efficient. The best linear unbiased predictor (BLUP) of $\mathbf u$ is the posterior mean at the estimated variances, $\hat{\mathbf u}=\sigma_u^2\mathbf K\mathbf V^{-1}(\mathbf y-\mathbf X\hat{\mathbf b})$.

```python
from scipy.optimize import minimize_scalar

def reml(y, K, X=None):
    """y = Xb + u + e, u ~ N(0, K s2u). Eigen-rotation, then one-dimensional profile REML in h2."""
    n = len(y); X = np.ones((n, 1)) if X is None else X
    lam, U = np.linalg.eigh(K); yr, Xr = U.T @ y, U.T @ X
    def fit(h2):
        v = h2 * lam + (1 - h2); XtV = Xr.T / v
        C = XtV @ Xr; b = np.linalg.solve(C, XtV @ yr); r = yr - Xr @ b
        s2 = (r**2 / v).sum() / (n - X.shape[1])
        ll = -0.5 * ((n - X.shape[1]) * np.log(s2) + np.log(v).sum() + np.linalg.slogdet(C)[1])
        return ll, s2, b, r / v
    h2 = minimize_scalar(lambda h: -fit(h)[0], bounds=(1e-4, 0.9999), method="bounded").x
    _, s2, b, vr = fit(h2)
    return {"h2": h2, "s2p": s2, "b": b, "blup": h2 * K @ (U @ vr)}

def haseman_elston(y, K):
    z = (y - y.mean()) / y.std(); i, j = np.triu_indices(len(y), 1)
    k = K[i, j] - K[i, j].mean()
    return k @ (z[i] * z[j]) / (k @ k)

rows = []
for rep in range(40):                                    # true h2 = 0.40 in the founders
    qtl = rng.choice(X.shape[1], 300, replace=False)
    g = X[:, qtl] @ rng.normal(size=300); g = (g - g.mean()) / g[:120].std()
    fam = np.r_[rng.normal(size=120), np.repeat(rng.normal(size=100), 5)]   # shared rearing environment
    y0 = np.sqrt(0.4) * g + rng.normal(0, np.sqrt(0.6), 620)
    y1 = np.sqrt(0.4) * g + np.sqrt(0.2) * fam + rng.normal(0, np.sqrt(0.4), 620)
    fA, fG = reml(y0, A), reml(y0, G)
    rows.append([fA["h2"], fG["h2"], haseman_elston(y0, G), reml(y1, A)["h2"], reml(y1, G)["h2"],
                 np.corrcoef(fA["blup"], g)[0, 1], np.corrcoef(fG["blup"], g)[0, 1], np.corrcoef(y0, g)[0, 1]])
names = ["h2 REML, A", "h2 REML, G", "h2 Haseman-Elston, G", "h2 REML, A, shared env", "h2 REML, G, shared env",
         "accuracy BLUP, A", "accuracy BLUP, G", "accuracy own phenotype"]
for name, m, sd in zip(names, np.mean(rows, 0), np.std(rows, 0)):
    print(f"{name:24s} {m:.2f}  (sd {sd:.2f})")
```
```text
h2 REML, A               0.41  (sd 0.07)
h2 REML, G               0.42  (sd 0.06)
h2 Haseman-Elston, G     0.44  (sd 0.13)
h2 REML, A, shared env   0.46  (sd 0.06)
h2 REML, G, shared env   0.46  (sd 0.06)
accuracy BLUP, A         0.74  (sd 0.03)
accuracy BLUP, G         0.75  (sd 0.03)
accuracy own phenotype   0.64  (sd 0.03)
```

Three observations. The moment estimator has about twice the sampling standard deviation of REML here. A family environment that explains 20% of phenotypic variance inflates $h^2$ under both matrices, because within one generation it is aligned with the relationships; replacing $\mathbf A$ by $\mathbf G$ does not remove confounding that a design created. BLUP improves on an individual's own phenotype by borrowing from relatives, and $\mathbf G$ adds little to $\mathbf A$ when the individuals being ranked already have records. The marker advantage appears for candidates without phenotypes (Ch. 110).

The repair for confounding is an explicit random term. In the birth-weight example of the Wild Animal Models tutorial (wam-tutorial.github.io) adding a maternal effect lowers the estimated heritability from about 0.46 to 0.15. Where litters are cross-fostered, or lines are replicated in randomised plots, the environmental covariance between relatives is broken by design, which no model substitutes for.

### Production software

```bash
# PLINK 2: LD-prune, screen relatives, write a GCTA-format relationship matrix (GRM)
plink2 --bfile panel --maf 0.01 --geno 0.05 --indep-pairwise 200 50 0.2 --out prune
plink2 --bfile panel --extract prune.prune.in --make-king-table --king-table-filter 0.0884 --out kin
plink2 --bfile panel --maf 0.01 --make-grm-bin --out gcta

# GCTA: GREML in nominally unrelated people, then partitioned by allele frequency
gcta64 --grm gcta --grm-cutoff 0.05 --make-grm --out unrel
gcta64 --reml --grm unrel --pheno trait.phen --qcovar pcs.txt --out h2_snp
gcta64 --reml --mgrm maf_bins.txt --pheno trait.phen --qcovar pcs.txt --out h2_maf
```

`maf_bins.txt` lists one GRM prefix per allele-frequency bin. In plant and animal work the same likelihood is fitted with pedigree or genomic inverses, spatial residuals and multi-trait structures in ASReml-R:

```r
library(asreml)
ainv <- ainverse(pedigree)                       # sparse, from columns id, sire, dam
fit <- asreml(fixed = weight ~ sex + year,
              random = ~ vm(id, ainv) + idv(dam),   # additive plus maternal environment
              residual = ~ idv(units),
              data = records, na.action = na.method(x = "omit", y = "omit"))
summary(fit)$varcomp
```

`sommer` (Covarrubias-Pazaran 2016, PLoS ONE 11:e0156744) is the open R counterpart for dense $\mathbf G$ and unstructured covariances, and the BLUPF90 family handles pedigrees of millions.

## Pedigree and SNP heritability estimate different things

Swapping $\mathbf A$ for $\mathbf G$ changes the estimand, not only the precision.

**Pedigree heritability** uses close relatives. They share long IBD segments, so every causal variant in a segment is shared regardless of its frequency or of whether anything near it was genotyped. The estimate covers all additive variation, and also anything else that covaries with close relationship: common environment, maternal effects, part of $V_D$ and $V_I$ in full sibs and twins, and assortative mating.

**SNP heritability**, $h^2_{SNP}$, uses nominally unrelated people, with one member of each pair removed above a cutoff such as 0.025 or 0.05. Sharing is then over short ancestral segments, and $G_{ij}$ reflects sharing at a causal variant only to the extent that genotyped SNPs tag it. It is the variance explained by the best linear predictor on that SNP set. Shared household environment is largely excluded, and so is the contribution of variants poorly tagged by the panel, mainly rare ones. It depends on the genotyping platform and on the assumed relation between effect size, frequency and LD, neither of which appears in the definition of $h^2$.

The simulation applies one marker panel, common SNPs only, to two samples and two architectures with a true $h^2$ of 0.5.

```python
base = founders(1600, rng, n_anc=400); pf = base.sum(1).reshape(1600, -1).mean(0) / 2
common = np.flatnonzero((pf > 0.05) & (pf < 0.95)); rare = np.flatnonzero((pf > 0.001) & (pf < 0.05))
kids = np.stack([np.stack([gamete(base[2*(i//4)], rng), gamete(base[2*(i//4)+1], rng)]) for i in range(1600)])

def estimate(geno, causal, n_rep=20):
    Xg = geno.sum(1).reshape(1600, -1).astype(float); K = vanraden(Xg[:, common]); out = []
    for _ in range(n_rep):
        g = Xg[:, rng.choice(causal, 200, replace=False)] @ rng.normal(size=200)
        out.append(reml(g / g.std() * np.sqrt(0.5) + rng.normal(0, np.sqrt(0.5), 1600), K)["h2"])
    return np.mean(out), np.std(out)

for lab, geno in (("unrelated", base), ("400 full-sib families of 4", kids)):
    for cl, c in (("common", common), ("rare", rare)):
        print(f"{lab:27s} causal {cl:6s}: h2 from common-SNP G = %.2f (sd %.2f)" % estimate(geno, c))
```
```text
unrelated                   causal common: h2 from common-SNP G = 0.48 (sd 0.08)
unrelated                   causal rare  : h2 from common-SNP G = 0.06 (sd 0.06)
400 full-sib families of 4  causal common: h2 from common-SNP G = 0.49 (sd 0.04)
400 full-sib families of 4  causal rare  : h2 from common-SNP G = 0.41 (sd 0.04)
```

With rare causal variants the same marker matrix returns 0.06 in unrelated individuals and 0.41 in families. The markers and the trait did not change. In families, $\mathbf G$ measures linkage within pedigrees; in unrelated individuals it measures population LD. A genomic heritability from a breeding population of close relatives is therefore nearer to a pedigree quantity than to a human $h^2_{SNP}$, and the two should not be tabulated side by side.

The human literature shows the size of the gap. Using 294,831 SNPs in 3,925 unrelated individuals, Yang et al. (2010, Nat Genet; PMC3232052) attributed 0.45 (s.e. 0.08) of height variance to common SNPs, 0.54 after correcting for incomplete LD with causal variants of similar frequency, against a full-sib IBD estimate of 0.80 with 95% interval 0.46 to 0.85 (Visscher et al. 2006). In 417,060 UK Biobank participants Kemper et al. (2021, Nat Commun, 10.1038/s41467-021-21283-4) obtained 0.538 (s.e. 0.004) for height from common SNPs in unrelated pairs, 0.66 (0.07) from realised sharing between full sibs, and 0.819 (0.035) from close relatives in general. Over 32 traits common SNPs captured one to two thirds of the close-relative figure, and the authors state that estimates from different designs cannot be directly compared.

Whole-genome sequencing closes most of the gap by genotyping the rare variants. In 347,630 unrelated UK Biobank participants of European ancestry, Wainschtein et al. (2025, Nature, 10.1038/s41586-025-09720-6) estimated a mean sequence-based heritability of 0.284 (s.e. 0.002) over 34 traits, about 88% of the pedigree-based narrow-sense value, with 0.063 from variants below 1% frequency. For height the sequence estimate was 0.709 (0.006). Their pedigree comparison modelled assortative mating and non-additive effects explicitly, which matters because an unadjusted twin estimate would have made the residual gap look larger.

| | Pedigree $h^2$ | SNP $h^2$ | Sequence $h^2$ | Sib-IBD $h^2$ |
|---|---|---|---|---|
| Information source | expected sharing, close relatives | realised sharing, distant relatives | as SNP, all variants | variation in sharing around 1/2 |
| Variants covered | all | tagged by the panel | sequenced and callable | all |
| Shared environment | confounded unless modelled | mostly excluded | mostly excluded | constant within pair type, so excluded |
| Main assumptions | environmental covariance model, random mating | effect-size, frequency and LD model; no structure | as SNP, plus rare-variant stratification control | additive variance dominates sharing regression |
| Limiting factor | design | panel | sample size, call quality | sample size |

Population structure affects the SNP estimate specifically. If ancestry correlates with both environment and genotype, leading eigenvectors of $\mathbf G$ carry environmental variance, so principal components enter as fixed effects and samples are restricted in ancestry (Ch. 100). Variance explained by rare variants is more exposed, because recent local structure is not captured by common-variant components.

## Non-additive variance in practice

In outbred human populations the non-additive components are small on the variance scale. Hivert et al. (2021, Am J Hum Genet; bioRxiv 10.1101/2020.11.09.375501) fitted additive, dominance and additive-by-additive GRMs to 70 traits in 254,679 unrelated UK Biobank participants. The additive mean was 0.207 (s.e. 0.001), dominance 0.001 (0.001) and additive-by-additive 0.058 (0.032), not significantly different from zero, with an upper bound near 0.12. Tagging works against these estimates: with marker-causal correlation $r$, additive variance is captured in proportion to $r^2$ and dominance and additive-by-additive variance in proportion to $r^4$. The authors put the sample needed for useful power on the epistatic term at about two million.

These figures describe human populations mating nearly at random, and three features of breeding material change the picture. Directional dominance, in which heterozygotes are better on average, produces inbreeding depression and heterosis (the superiority of a cross over its parents), which act on means and can be large while $V_D$ is small. Inbred parents crossed between heterotic groups are chosen for complementary alleles, so the hybrid's value separates into general combining ability of each parent, which is additive, and specific combining ability of the pair, which is not. Clonal crops are selected on total genotypic value, so $V_D$ and $V_I$ are usable rather than nuisance terms. In selfing and doubled-haploid populations every locus is homozygous, $V_D$ vanishes, among-line additive variance doubles relative to the outbred base, and additive-by-additive variance is fully exploitable among lines.

A genotype-coding error commonly follows from mixing these cases. Inbred lines coded 0/2 have $\mathbf G$ diagonals near 2 when centred on an outbred base. Feeding such a matrix and an outbred-scaled one to the same formula for $h^2 = \sigma_u^2/(\sigma_u^2+\sigma_e^2)$ gives values that differ by the mean of the diagonal. The comparable quantity multiplies $\sigma_u^2$ by the average of $\mathrm{diag}(\mathbf K)$ minus the average of $\mathbf K$, the expected sample variance of $\mathbf u$ (Legarra 2016, Theor Popul Biol 107:26).

## Accuracy, reliability and what heritability does not give

The accuracy of a predicted breeding value is $r=\mathrm{cor}(\hat a,a)$ and its reliability is $r^2$. From the mixed model, reliability for individual $i$ is $1-\mathrm{PEV}_i/(K_{ii}\sigma_u^2)$, where PEV is the prediction error variance, the posterior variance of $u_i$. The accuracy of an own phenotype is $h$. For a sire evaluated on $n$ half-sib offspring it is $\sqrt{n/(n+\lambda)}$ with $\lambda=(4-h^2)/h^2$, so 100 daughters give 0.94 at $h^2=0.3$ and 0.75 at $h^2=0.05$. Progeny testing raised accuracy for lowly heritable traits in this way at the price of waiting years for daughters, and genomic prediction competes with it on time (Ch. 114).

Reliability computed from PEV assumes the model's covariance is right. It is not validated accuracy. Forward validation, in which predictions made without the newest records are compared with those records, is the check used in practice.

Heritability is often asked to answer questions outside its definition:

- It does not measure how far a mean can be changed by the environment. A trait can have $h^2=0.8$ and a mean that shifts by several standard deviations with nutrition.
- It says nothing about differences between populations. Within-group variance ratios carry no information on the cause of a between-group difference.
- A low $h^2$ need not mean low genetic variance. Fertility and other fitness-related traits often have low heritability and a high coefficient of additive variation $\sqrt{V_A}/\bar P$, or evolvability (Houle 1992, Genetics 130:195), because their environmental variance is large.
- It does not indicate the number of causal variants, their effect sizes, or whether they can be found.
- It bounds prediction from genotype only for the population and design in which it was estimated. $h^2_{SNP}$ bounds the $R^2$ of any linear score on that SNP set in that population; $h^2$ bounds additive scores in general; $H^2$ bounds any function of genotype.

The last bound is the one that prediction methods meet, and Ch. 110 derives how far training-set size and genome structure keep them below it.
