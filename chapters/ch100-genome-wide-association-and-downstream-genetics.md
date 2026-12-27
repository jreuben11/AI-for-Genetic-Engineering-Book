# Chapter 100 - Genome-Wide Association and Downstream Genetics

- [The per-variant model](#the-per-variant-model)
  - [The 5e-8 threshold and what it assumes](#the-5e-8-threshold-and-what-it-assumes)
  - [Binary traits and case-control imbalance](#binary-traits-and-case-control-imbalance)
- [Structure and relatedness](#structure-and-relatedness)
  - [Proximal contamination](#proximal-contamination)
  - [Correction is not complete](#correction-is-not-complete)
- [BOLT-LMM and REGENIE](#bolt-lmm-and-regenie)
- [Heritability and genetic correlation from summary statistics](#heritability-and-genetic-correlation-from-summary-statistics)
- [Fine-mapping](#fine-mapping)
  - [LD mismatch](#ld-mismatch)
- [Colocalization with molecular QTLs](#colocalization-with-molecular-qtls)
- [Mendelian randomization](#mendelian-randomization)
- [Polygenic scores](#polygenic-scores)
- [Portability](#portability)
  - [Separating the causes](#separating-the-causes)
  - [Methods for multi-ancestry prediction, and what they recover](#methods-for-multi-ancestry-prediction-and-what-they-recover)
- [Biobank-scale pipeline engineering](#biobank-scale-pipeline-engineering)

A genome-wide association study measures, for each of several million genetic variants, the statistical dependence between an individual's genotype at that variant and a measured trait. Nothing in the design identifies a causal variant, a gene, a mechanism or a treatment. Everything downstream — fine-mapping, colocalization, Mendelian randomization, polygenic scores — is an attempt to extract one of those from a table of marginal regression coefficients, and each inherits the confounders of the original design while adding its own. Additive variance, narrow- and broad-sense heritability, breeding values and relationship matrices are defined in Ch. 109; genomic prediction as a breeding-value problem is Ch. 110, with machine learning on genotypes in Ch. 111. Phasing and imputation, which determine which variants are testable at all, are Ch. 46.

## The per-variant model

For a quantitative trait, the association test is an ordinary least-squares regression of phenotype on genotype dosage with covariates:

$$y_i = \mu + \sum_k c_{ik}\gamma_k + g_{ij}\beta_j + \epsilon_i$$

where $g_{ij} \in [0, 2]$ is the count of the alternate allele carried by individual $i$ at variant $j$ (a hard call from a genotype array, or an imputed posterior dosage), and $c_{ik}$ are covariates. The additive coding makes $\beta_j$ the expected difference in trait value per additional copy of the alternate allele; the model assumes the heterozygote sits midway between the homozygotes, which is a modelling choice and not a biological fact, and which costs power at recessive loci and loses dominance variance entirely.

What $\beta_j$ means is narrower than it looks: it is a *marginal* effect, the coefficient from a regression on variant $j$ alone, conditioning on no other variant. Because variants in linkage disequilibrium carry correlated genotypes, one causal variant with effect $\beta$ induces nonzero marginal coefficients at every correlated variant, of magnitude approximately $r\beta$. A GWAS returns not a list of causal variants but a list of LD blocks containing at least one.

```bash
# Quantitative trait, PGEN input, dosage-aware, with PCs as covariates.
plink2 --pfile ukb_chr1 \
  --glm hide-covar cols=+a1freq,+machr2,+beta,+se,+p \
  --pheno pheno.tsv --pheno-name standing_height \
  --covar covar.tsv --covar-name age,sex,PC1-PC20 \
  --covar-variance-standardize \
  --mac 20 --geno 0.02 --hwe 1e-15 \
  --out height_chr1
```

The `--mac 20` floor is not cosmetic. At minor allele count below roughly 20 the asymptotic distribution of the Wald statistic is a poor approximation and the resulting p-values are not interpretable at genome-wide thresholds; `--hwe 1e-15` removes variants whose genotype frequencies are so far from equilibrium that genotyping error is the likeliest explanation, at a threshold loose enough not to discard genuine signal under selection (Ch. 96).

### The 5e-8 threshold and what it assumes

The conventional threshold is a Bonferroni correction at $\alpha = 0.05$ over an assumed one million independent tests. The number comes from the effective dimensionality of common-variant LD in European-ancestry samples, not from the number of variants tested. Dudbridge and Gusnanto (2008, *Genet. Epidemiol.* 32:227) estimated the effective number of independent tests by permutation on Wellcome Trust Case-Control Consortium controls, extrapolating to infinite marker density: "the estimated asymptote was 651,550, which increases to 693,138 assuming that the autosomes comprise 94% of the total genome length", giving "the genomewide significance threshold to be about 7.2 × 10−8" with a bootstrap interval of (6.3–8.9) × 10⁻⁸. The round 5 × 10⁻⁸ is the same calculation with a million tests.

Three assumptions in that number fail routinely. First, it is specific to common variants: sequencing tests many more effectively independent rare variants, and Xu et al. (*Genet. Epidemiol.* 2014, 10.1002/gepi.21797) derive, from UK European-descent sequence data, that for a combined single-variant and window-based strategy the threshold "can be expected to be between 0.6 × 10⁻⁸ and 1.5 × 10⁻⁸", with "1 × 10⁻⁸ ... a reasonable choice" at MAF thresholds of 1% or larger. Second, it is specific to European LD structure: shorter haplotype blocks in African-ancestry samples mean more effectively independent tests and a stricter correct threshold, and Dudbridge and Gusnanto declined to estimate it, noting "Strictly speaking, our results apply only to the UK Caucasian population". The field has continued to apply the European number regardless. Third, Bonferroni controls the family-wise error rate for one trait; a phenome-wide scan over thousands of phecodes is a different multiplicity problem, in which 5 × 10⁻⁸ controls nothing.

### Binary traits and case-control imbalance

For a binary trait the test is logistic regression, and the score test is preferred over Wald because it requires fitting only the null model. The score statistic is $U = \mathbf{g}^\top(\mathbf{y} - \hat{\boldsymbol{\mu}})$ with $\hat{\boldsymbol\mu}$ the null fitted probabilities, and the usual procedure compares $U^2 / \mathrm{Var}(U)$ to $\chi^2_1$, using only the first two moments of $U$'s null distribution. Under balanced case-control ratios and common variants that is adequate. Under imbalance it is not: $U$ is a weighted sum of Bernoulli variables whose weights concentrate on a few carriers, and the resulting distribution is strongly skewed. Zhou et al. (2018, *Nat. Genet.* 50:1335) state in the Methods that "the underlying distribution of Tadj can be substantially different from Gaussian distribution" when case-control ratios are unbalanced and minor allele count is low. The consequence is inflated type I error specifically in the tail, where every genome-wide claim lives — the bulk of the distribution, and so $\lambda_{GC}$ computed at the median, can look perfectly calibrated.

SAIGE replaces the normal approximation with a saddlepoint approximation, which uses the full cumulant generating function of the adjusted score statistic rather than its first two cumulants, falling back to the normal distribution within two standard deviations of the mean where the two agree. The problem it fixes is large: in UK Biobank colorectal cancer at a case-control ratio of 1:84, the genomic inflation factor at the 0.001 percentile for variants with MAF < 0.01 was 1.68 and 1.71 under SAIGE without the correction and under BOLT-LMM, against 0.99 for SAIGE; in thyroid cancer at 1:1138, λ was approximately 4 to 5. Zhou et al. report that "most binary phenotypes based on PheCodes (1,431 out of 1,688; 84.8%) have case-control ratio lower than 1:100", making the uncorrected regime the common one in biobank phenome-wide analysis. Firth's penalized likelihood addresses the complementary problem — separation and finite-sample bias in the effect-size estimate, which a score test does not supply at all — and because the penalized fit is expensive, REGENIE applies it only to variants passing a screening p-value threshold.

## Structure and relatedness

Population structure is the standing confounder. If allele frequencies differ between subpopulations and trait means also differ between them for any reason — genetic or environmental — then every variant differentiated between those subpopulations acquires a marginal association with the trait, with no causal relationship whatever. The effect is not small and not confined to continental comparisons.

Principal components of the genotype matrix, included as covariates, remove the linear component of trait variation aligned with the leading axes of genotypic variation — a low-dimensional, globally smooth, linear signal, and nothing else. They do not absorb structure finer than the retained components resolve, structure that is not linear in the trait, family relatedness (a sib pair's shared genotype is high-dimensional and specific to them, not a global axis), or assortative mating. PCs on LD-pruned common variants also behave badly when a long-range LD region or an inversion dominates a component, which is why the standard protocol excludes the MHC and the chromosome 8 and 17 inversions first.

The linear mixed model addresses relatedness and residual structure in one object:

$$\mathbf{y} = \mathbf{X}\mathbf{b} + \mathbf{g} + \boldsymbol{\epsilon}, \qquad \mathbf{g} \sim N(\mathbf{0}, \sigma_g^2 \mathbf{K}), \quad \boldsymbol{\epsilon} \sim N(\mathbf{0}, \sigma_e^2 \mathbf{I})$$

with $\mathbf{K}$ a genomic relationship matrix (Ch. 109). The random effect $\mathbf{g}$ gives correlated phenotypes to genetically similar individuals, at every scale $\mathbf{K}$ resolves simultaneously: close relatives appear as large off-diagonal entries, continental structure as block structure, and fine within-country structure as a continuous gradient. One variance component absorbs all of it, which is why the LMM handles cryptic relatedness that no number of PCs corrects.

The test is a score test on $\beta$ in $\mathbf{y} = \mathbf{X}\mathbf{b} + \mathbf{w}\beta + \mathbf{g} + \boldsymbol\epsilon$, with variance components fitted once under the null. Writing $\mathbf{V} = \sigma_g^2\mathbf{K} + \sigma_e^2\mathbf{I}$ and the covariate-projection matrix

$$\mathbf{P} = \mathbf{V}^{-1} - \mathbf{V}^{-1}\mathbf{X}(\mathbf{X}^\top\mathbf{V}^{-1}\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{V}^{-1},$$

the generalized least squares estimate and its variance are $\hat\beta = (\mathbf{w}^\top\mathbf{P}\mathbf{w})^{-1}\mathbf{w}^\top\mathbf{P}\mathbf{y}$ and $\mathrm{Var}(\hat\beta) = (\mathbf{w}^\top\mathbf{P}\mathbf{w})^{-1}$, so the statistic is $T = (\mathbf{w}^\top\mathbf{P}\mathbf{y})^2 / (\mathbf{w}^\top\mathbf{P}\mathbf{w}) \sim \chi^2_1$. The cost is dominated by $\mathbf{V}^{-1}$, which a single eigendecomposition of $\mathbf{K}$ amortizes across all variants: with $\mathbf{K} = \mathbf{Q}\boldsymbol\Lambda\mathbf{Q}^\top$, rotating $\mathbf{y}$, $\mathbf{X}$ and $\mathbf{w}$ by $\mathbf{Q}^\top$ makes $\mathbf{V}$ diagonal and every subsequent operation $O(n)$ per variant.

```python
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

def fit_null(y, X, K):
    """REML fit of h2 = sigma_g^2/(sigma_g^2+sigma_e^2) in the rotated basis."""
    lam, Q = np.linalg.eigh(K)
    lam = np.clip(lam, 0.0, None)
    yr, Xr = Q.T @ y, Q.T @ X
    n, c = Xr.shape

    def neg_reml(h2):
        d = h2 * lam + (1.0 - h2)                 # diag(V) / total variance
        XtVX = (Xr.T / d) @ Xr
        sign, logdet_XtVX = np.linalg.slogdet(XtVX)
        beta = np.linalg.solve(XtVX, (Xr.T / d) @ yr)
        resid = yr - Xr @ beta
        rss = float(resid @ (resid / d))
        sigma2 = rss / (n - c)                    # profiled out
        return 0.5 * (np.sum(np.log(d)) + logdet_XtVX
                      + (n - c) * np.log(sigma2) + (n - c))

    h2 = minimize_scalar(neg_reml, bounds=(1e-6, 1 - 1e-6),
                         method="bounded").x
    d = h2 * lam + (1.0 - h2)
    XtVX = (Xr.T / d) @ Xr
    beta = np.linalg.solve(XtVX, (Xr.T / d) @ yr)
    resid = yr - Xr @ beta
    sigma2 = float(resid @ (resid / d)) / (n - c)
    return {"Q": Q, "d": d * sigma2, "Xr": Xr, "yr": yr,
            "XtVX_inv": np.linalg.inv(XtVX / sigma2), "h2": h2}

def score_test(null, W):
    """Score test for each column of W (n x m genotype dosages)."""
    Q, d, Xr, yr = null["Q"], null["d"], null["Xr"], null["yr"]
    Wr = Q.T @ W                                  # n x m
    Vi_W, Vi_y, Vi_X = Wr / d[:, None], yr / d, Xr / d[:, None]
    # P = Vi - Vi X (X' Vi X)^-1 X' Vi, applied without forming P
    XtViW = Xr.T @ Vi_W                           # c x m
    XtViy = Xr.T @ Vi_y
    A = null["XtVX_inv"] @ XtViW                  # c x m
    wPy = Wr.T @ Vi_y - XtViW.T @ (null["XtVX_inv"] @ XtViy)
    wPw = np.einsum("ij,ij->j", Wr, Vi_W) - np.einsum("ij,ij->j", XtViW, A)
    beta = wPy / wPw
    stat = wPy**2 / wPw
    return beta, np.sqrt(1.0 / wPw), chi2.sf(stat, 1)

rng = np.random.default_rng(0)
n, m = 800, 3000
G = rng.binomial(2, rng.uniform(0.05, 0.5, m), size=(n, m)).astype(float)
Gs = (G - G.mean(0)) / G.std(0)
tested = np.arange(5)                             # "chromosome" under test
rest = np.setdiff1d(np.arange(m), tested)
K = Gs[:, rest] @ Gs[:, rest].T / rest.size       # leave-one-chromosome-out
u = Gs[:, rest[:300]] @ rng.normal(0, 1, 300)
y = 0.4 * Gs[:, 0] + u / u.std() * 1.2 + rng.normal(0, 1, n)
X = np.column_stack([np.ones(n), rng.normal(size=n)])
null = fit_null(y, X, K)
b, se, p = score_test(null, Gs[:, tested])
print(null["h2"], b[0], se[0], p[0])   # beta near 0.43; p ~ 8e-14
```

Building `K` from all variants instead, including the tested ones, drops the
recovered coefficient by more than half: the random effect absorbs the signal
the fixed effect is being tested for.

### Proximal contamination

The same genotypes appear in $\mathbf{K}$ and in $\mathbf{w}$. When the tested variant, or any variant in LD with it, contributes to $\mathbf{K}$, the random effect already explains part of the signal the fixed effect is being tested for: the effect is modelled twice and the score shrinks. Loh et al. (2015, *Nat. Genet.* 47:284) state that the candidate SNP and those in LD with it "should be excluded" from the relationship matrix, and both BOLT-LMM and REGENIE therefore compute leave-one-chromosome-out quantities, building the genetic term for a variant on chromosome $c$ from the other 21 autosomes only. LOCO assumes no long-range LD across chromosomes — adequate in outbred human samples, false in structured populations and in crops with heavy linkage.

### Correction is not complete

A well-executed LMM with twenty PCs does not guarantee that residual stratification is absent at the precision downstream analyses demand. The canonical demonstration is the collapse of the polygenic-adaptation signal for human height. Height-increasing allele frequencies computed from GIANT meta-analysis effect sizes showed a strong north-south gradient across Europe, read for several years as evidence of polygenic selection. Sohail et al. (2019, *eLife* 8:e39702) recomputed the same statistics using UK Biobank effect sizes — a single large homogeneous cohort rather than a meta-analysis of many — and report that "This analysis resulted in a dramatic attenuation of differences in polygenic height scores": the POPRES $Q_x$ statistic for sub-genome-wide-significant scores fell from 1100 ($P = 1\times10^{-220}$) to 64 ($P = 5\times10^{-7}$), and the within-UK tSDS correlation that was "significant for GIANT (Spearman r = 0.078, p=1.55×10⁻⁶⁵)" was not significant for UK Biobank. Their Discussion states that population differences "can only be robustly seen at highly significant SNPs, because any signal at less significant P values is dominated by the effect of residual population stratification", and that "it is difficult to arrive at any quantitative conclusion regarding the proportion of the population differences that are due to statistical biases". Berg et al. (2019, *eLife* 8:e39725) reached the same conclusion independently in the same issue. Two points carry: the GIANT studies corrected for principal components by the standards of their time and residual stratification survived, and the bias was invisible at genome-wide-significant variants while dominating the sub-threshold signal that polygenic statistics aggregate. Any method summing over thousands of sub-threshold effects — every polygenic score included — is exposed to exactly this.

## BOLT-LMM and REGENIE

The standard LMM places an infinitesimal prior on variant effects: every variant contributes a normally distributed effect of the same variance. Real architectures are not infinitesimal. BOLT-LMM replaces the prior with a spike-and-slab mixture of two Gaussians, effects drawn from $N(0, \sigma^2_{\beta,1})$ with probability $p$ and $N(0, \sigma^2_{\beta,2})$ otherwise, total mixture variance constrained to the infinitesimal $\sigma_g^2/M$ and parameters chosen from a grid of 18 $(f_2, p)$ pairs by cross-validated prediction $R^2$. Because the Bayesian residual absorbs large-effect loci better than a single Gaussian can, the residual phenotype against which each variant is tested is cleaner and power rises. Loh et al. report up to a 10% increase in effective sample size for lipid traits in the Women's Genome Health Study relative to PCA-corrected analysis and 9% relative to standard mixed-model analysis at known loci, and in simulation a 25% gain in mean $\chi^2$ "corresponding to a 25% increase in effective sample size" for the sparsest architecture. The gain is architecture-dependent and vanishes as the trait becomes more polygenic; BOLT-LMM falls back to the infinitesimal statistic when the mixture's cross-validated accuracy does not exceed the infinitesimal model's, and calibrates the statistic so that its LD score regression intercept matches the calibrated infinitesimal statistic's.

REGENIE reaches the same correction by replacing the random effect with a fitted covariate. Step 1 is a two-level ridge regression. The genome is cut into consecutive blocks of $B$ markers; within each block, ridge regression of the phenotype on that block's genotypes runs at each of $J$ shrinkage values, out-of-fold under $K$-fold cross-validation, giving $J$ predictors per block — with 500,000 markers, $B = 1000$ and $J = 5$, a reduction of the genome to 2,500 level-0 predictors. The second level is a cross-validated ridge regression of the phenotype on those predictors, yielding one fitted polygenic prediction per individual; splitting it by chromosome gives LOCO predictors, which enter step 2 as ordinary covariates, after which each variant is tested by plain linear or logistic regression. Mbatchou et al. (2021, *Nat. Genet.* 53:1097) justify LOCO because it "avoids proximal contamination, which can reduce association test power".

```python
import numpy as np

def regenie_step1(G, y, chrom, block_size=1000,
                  lam0=(0.01, 0.1, 0.5, 0.9, 0.99), K=5, seed=0):
    """Two-level ridge whole-genome regression with LOCO predictions."""
    n, m = G.shape
    G = (G - G.mean(0)) / G.std(0)
    y = y - y.mean()
    folds = np.resize(np.arange(K), n)
    np.random.default_rng(seed).shuffle(folds)
    blocks = [(s, min(s + block_size, m)) for s in range(0, m, block_size)]

    # Level 0: out-of-fold ridge predictions, J per block.
    W = np.zeros((n, len(blocks) * len(lam0)))
    block_of_col, chrom_of_col = [], []
    for bi, (s, e) in enumerate(blocks):
        Gb, p = G[:, s:e], e - s
        for k in range(K):
            tr, te = folds != k, folds == k
            Gt = Gb[tr]
            gram = Gt.T @ Gt
            rhs = Gt.T @ y[tr]
            for ji, f in enumerate(lam0):
                # shrinkage parameterised as in regenie: lambda = p*(1-f)/f
                ridge = p * (1.0 - f) / f
                coef = np.linalg.solve(gram + ridge * np.eye(p), rhs)
                W[te, bi * len(lam0) + ji] = Gb[te] @ coef
        for _ in lam0:
            block_of_col.append(bi)
            chrom_of_col.append(chrom[s])
    W /= W.std(0)
    chrom_of_col = np.asarray(chrom_of_col)

    # Level 1: ridge on the level-0 predictors, shrinkage by CV.
    q = W.shape[1]
    f1 = np.array([0.01, 0.25, 0.5, 0.75, 0.99])
    lam1 = q * (1.0 - f1) / f1
    errs = np.zeros(len(lam1))
    for k in range(K):
        tr, te = folds != k, folds == k
        gram, rhs = W[tr].T @ W[tr], W[tr].T @ y[tr]
        for li, L in enumerate(lam1):
            c = np.linalg.solve(gram + L * np.eye(q), rhs)
            errs[li] += np.sum((y[te] - W[te] @ c) ** 2)
    L = lam1[int(np.argmin(errs))]
    w1 = np.linalg.solve(W.T @ W + L * np.eye(q), W.T @ y)

    loco = {}
    for c in np.unique(chrom):
        keep = chrom_of_col != c
        loco[c] = W[:, keep] @ w1[keep]
    return loco

rng = np.random.default_rng(1)
n, m = 2000, 6000
G = rng.binomial(2, rng.uniform(0.05, 0.5, m), size=(n, m)).astype(float)
chrom = np.repeat(np.arange(1, 7), m // 6)
Gs = (G - G.mean(0)) / G.std(0)
y = Gs[:, ::50] @ rng.normal(0, 0.1, m // 50) + rng.normal(0, 1, n)
loco = regenie_step1(G, y, chrom)
print({c: round(float(np.corrcoef(v, y)[0, 1]), 3) for c, v in loco.items()})
```

The practical difference is cost. For 50 quantitative traits on UK Biobank, Mbatchou et al. report that "REGENIE is 151x faster than BOLT-LMM in elapsed time for Step 1 and 11.5x faster for Step 2", at 12.9 GB maximum memory against BOLT-LMM's 50 GB; for 50 binary traits, step 1 "was about 350 times faster (777 vs 275,070 CPU hours)" than SAIGE, at 19.5 GB against 49 GB, with fastGWA more frugal still at 2 GB. The choice is rarely about statistical properties: BOLT-LMM's non-infinitesimal prior gives real power on sparse quantitative architectures in large non-ascertained cohorts; REGENIE's Firth and saddlepoint machinery make it the default for the imbalanced binary traits that dominate phenome-wide analysis, where BOLT-LMM is miscalibrated; fastGWA wins when memory binds.

```bash
regenie --step 1 --bed ukb_cal_qc --phenoFile pheno.tsv --covarFile covar.tsv \
  --bsize 1000 --lowmem --lowmem-prefix /scratch/regenie_tmp \
  --bt --out fit_bin

regenie --step 2 --bgen ukb_imp_chr1.bgen --sample ukb.sample \
  --phenoFile pheno.tsv --covarFile covar.tsv \
  --bsize 400 --bt --firth --approx --pThresh 0.01 \
  --pred fit_bin_pred.list --minMAC 5 --out assoc_chr1

bolt --bfile=ukb_cal_qc --phenoFile=pheno.tsv --phenoCol=standing_height \
  --covarFile=covar.tsv --qCovarCol=PC{1:20} --covarCol=sex \
  --lmmForceNonInf --LDscoresFile=LDSCORE.1000G_EUR.tab.gz \
  --bgenFile=ukb_imp_chr{1:22}.bgen --sampleFile=ukb.sample \
  --statsFileBgenSnps=height.bgen.stats.gz --statsFile=height.stats.gz
```

## Heritability and genetic correlation from summary statistics

LD score regression estimates the heritability tagged by common variants from summary statistics alone. Bulik-Sullivan et al. (2015, *Nat. Genet.* 47:291) derive

$$E[\chi^2_j \mid \ell_j] = \frac{N h^2 \ell_j}{M} + Na + 1$$

where $\ell_j = \sum_k r^2_{jk}$ is the LD score, "which measures the amount of genetic variation tagged by j", $M$ is the number of variants, and $a$ "measures the contribution of confounding biases, such as cryptic relatedness and population stratification". Regressing $\chi^2$ on LD score gives $h^2$ from the slope and confounding from the intercept, because polygenicity inflates test statistics in proportion to how much variation each variant tags while stratification inflates them uniformly.

The intercept is the diagnostic that distinguishes an inflated-but-real polygenic signal from an inflated-and-confounded one, which $\lambda_{GC}$ cannot do. Bulik-Sullivan et al. show two simulations with identical $\lambda_{GC} = 1.32$ and visually "indistinguishable patterns of inflation": under stratification the intercept was 1.30, under polygenicity 1.006. In real data, for height, mean $\chi^2$ was 1.802 and $\lambda_{GC}$ 1.478 while the intercept was 1.149 (SE 0.021); for rheumatoid arthritis the intercept was 0.980 (SE 0.007). What the intercept does *not* distinguish is which kind of confounding is present — cryptic relatedness, stratification and sample overlap between two studies all raise it alike — and it is biased upward by attenuation bias, which the authors note makes it "conservative as a correction factor" when used to deflate statistics.

Stratified LD score regression (Finucane et al., 2015, *Nat. Genet.* 47:1228) partitions heritability across overlapping functional annotations by replacing the single LD score with per-category scores $\ell(j,C)$ and regressing on all of them jointly, so that $\mathrm{Var}(\beta_j) = \sum_{C \ni j} \tau_C$. Enrichment is "the proportion of SNP heritability in the category divided by the proportion of SNPs in that category". The joint fit is not optional: in simulation "two-category estimators were not robust to model misspecification", overestimating DHS enrichment badly when the true causal category was omitted, which is why a cell-type annotation is tested by adding it to the 53-category baseline rather than fitted alone. Their headline result — conserved regions comprising "2.6% of SNPs explaining an estimated 35% of SNP heritability on average across traits" — is why conservation is a strong prior for variant interpretation (Ch. 48, Ch. 121).

```bash
munge_sumstats.py --sumstats height.stats.gz --N 458303 \
  --merge-alleles w_hm3.snplist --out height

ldsc.py --h2 height.sumstats.gz --ref-ld-chr eur_w_ld_chr/ \
  --w-ld-chr eur_w_ld_chr/ --out height_h2

ldsc.py --rg height.sumstats.gz,bmi.sumstats.gz \
  --ref-ld-chr eur_w_ld_chr/ --w-ld-chr eur_w_ld_chr/ --out height_bmi_rg

ldsc.py --h2 height.sumstats.gz --ref-ld-chr baselineLD_v2.2. \
  --w-ld-chr weights.hm3_noMHC. --overlap-annot \
  --frqfile-chr 1000G.EUR.QC. --out height_partitioned
```

$h^2_{\mathrm{SNP}}$ from LD score regression is a lower bound on narrow-sense heritability (Ch. 109) for reasons that compound: the regression is run on a filtered common-variant set, so rare and structural variation contributes nothing; imperfect tagging of causal variants by genotyped or imputed markers attenuates the slope; and the model assumes effect sizes are "drawn independently from distributions with variance proportional to 1/(p(1 – p))", which is a specific frequency–effect coupling that does not hold for all traits. The reference-panel requirement is the hard practical constraint — the authors state the EUR panel was "adequate for studies in outbred populations of predominantly northern European ancestry" and that other populations need "a different reference panel", with admixed populations left as future work, a limitation that has only partly been resolved since.

## Fine-mapping

LD makes the causal variant unidentifiable from marginal association statistics alone. Within a block where all variants are in perfect LD, every variant has an identical marginal statistic and the data contain zero information about which is causal; at $r^2 < 1$ the information is positive but small, and the resolution achievable scales with sample size and with the dispersion of $r^2$ within the block, not with the significance of the lead variant. Fine-mapping is therefore a Bayesian variable-selection problem whose honest output is a set, not a variant.

FINEMAP (Benner et al., 2016, *Bioinformatics* 32:1493) places a prior on the number of causal variants $k \le K$ in a region, assumes "the same probability for each configuration with k causal SNPs", and computes each configuration's Bayes factor against the null from the z-score vector and an LD matrix, using only the causal submatrix $\mathbf{R}_{CC}$ in the numerator. The configuration space is combinatorial, so FINEMAP searches it by shotgun stochastic search: each iteration scores every configuration reachable by "deleting, changing or adding a causal SNP" — $k$, $k(m-k)$ and $m-k$ neighbours — then samples the next from that neighbourhood in proportion to its unnormalized posterior, memoizing scores in a hash table. On an 8,612-variant region with up to five causal variants FINEMAP "completes in less than 30 s" where CAVIARBF's exhaustive search is "estimated to run over 300 years on these data", with maximum absolute differences in inclusion probabilities under 0.11.

SuSiE (Wang, Sarkar, Carbonetto and Stephens, 2020, *J. R. Statist. Soc. B* 82:1273) reformulates the problem so that credible sets fall out of the model rather than being read off a posterior sample. The sum-of-single-effects model writes the effect vector as a sum of $L$ vectors each containing exactly one nonzero entry:

$$\mathbf{b} = \sum_{l=1}^{L}\mathbf{b}_l, \quad \mathbf{b}_l = \gamma_l\beta_l, \quad \gamma_l \sim \mathrm{Mult}(1, \boldsymbol\pi), \quad \beta_l \sim N(0, \sigma^2_{0l})$$

where $L = 1$ "recovers the SER model" — the single-effect regression, which has a closed-form posterior obtainable from the $p$ univariate regressions. Iterative Bayesian stepwise selection fits the model by coordinate ascent over single effects: subtract the expected contribution of all other effects, fit one SER to the residual, repeat.

```python
import numpy as np
from scipy.optimize import minimize_scalar

def ser(X, r, s2, xtx, prior_var=None, pi=None):
    """Single-effect regression posterior (Wakefield ABF)."""
    p = X.shape[1]
    pi = np.full(p, 1.0 / p) if pi is None else pi
    bhat = (X.T @ r) / xtx                      # univariate OLS slopes
    s2j = s2 / xtx                              # their variances
    z2 = bhat**2 / s2j

    def log_abf(v0):
        return 0.5 * (np.log(s2j / (s2j + v0)) + z2 * v0 / (s2j + v0))

    if prior_var is None:                       # empirical Bayes on log scale
        obj = lambda lv: -(np.log(np.sum(pi * np.exp(
            log_abf(np.exp(lv)) - log_abf(np.exp(lv)).max())))
            + log_abf(np.exp(lv)).max())
        lv = minimize_scalar(obj, bounds=(-15.0, 5.0), method="bounded").x
        v0 = np.exp(lv)
        if obj(lv) > -np.log(np.sum(pi)):       # null beats any v0 > 0
            v0 = 0.0
    else:
        v0 = prior_var
    if v0 == 0.0:
        return np.zeros(p), np.zeros(p), np.zeros(p), 0.0
    lbf = log_abf(v0) + np.log(pi)
    w = np.exp(lbf - lbf.max())
    alpha = w / w.sum()
    post_var = 1.0 / (1.0 / s2j + 1.0 / v0)
    post_mean = post_var * bhat / s2j
    return alpha, post_mean, post_var, v0

def susie(X, y, L=10, s2=None, max_iter=200, tol=1e-6):
    """IBSS: iterative Bayesian stepwise selection."""
    n, p = X.shape
    X = X - X.mean(0)
    y = y - y.mean()
    xtx = np.einsum("ij,ij->j", X, X)
    s2 = float(np.var(y)) if s2 is None else s2
    alpha = np.zeros((L, p))
    mu = np.zeros((L, p))
    b = np.zeros((L, p))                        # alpha * mu, per effect
    fitted = np.zeros(n)
    for it in range(max_iter):
        prev = fitted.copy()
        for l in range(L):
            r = y - (fitted - X @ b[l])         # residual excluding effect l
            a, m, _, v0 = ser(X, r, s2, xtx)
            alpha[l], mu[l] = a, m
            new = a * m
            fitted += X @ (new - b[l])
            b[l] = new
        if np.max(np.abs(fitted - prev)) < tol:
            break
    return alpha, mu, b, fitted

def credible_sets(alpha, X, rho=0.95, purity=0.5):
    """Level-rho credible sets, filtered by minimum absolute correlation."""
    Xc = (X - X.mean(0)) / X.std(0)
    out = []
    for a in alpha:
        order = np.argsort(-a)
        k = int(np.searchsorted(np.cumsum(a[order]), rho)) + 1
        idx = np.sort(order[:k])
        if len(idx) == 0 or a.sum() < 1e-8:
            continue
        sub = idx if len(idx) <= 100 else np.random.choice(idx, 100, False)
        C = np.abs(np.corrcoef(Xc[:, sub], rowvar=False)) if len(sub) > 1 \
            else np.ones((1, 1))
        if float(np.min(C)) >= purity:
            out.append((idx, float(np.min(C))))
    return out

rng = np.random.default_rng(3)
n, p = 1500, 400
Z = rng.normal(size=(n, 20))
X = Z[:, rng.integers(0, 20, p)] + rng.normal(0, 0.35, (n, p))  # LD blocks
y = 0.5 * X[:, 7] - 0.4 * X[:, 250] + rng.normal(0, 1.0, n)
alpha, mu, b, fit = susie(X, y, L=5)
for idx, pur in credible_sets(alpha, X):
    print(len(idx), idx[:8], round(pur, 2))
```

A level-$\rho$ credible set is defined as "a subset of variables that has probability $\rho$ or greater of containing at least one effect variable" — not the probability that any named variant is causal, and not a confidence interval. A 95% credible set of 40 variants is a correct and informative result: the causal variant is almost certainly one of those 40 and the data cannot narrow it further. The purity filter discards sets whose members are not mutually correlated, as artefacts of the variational fit rather than single tagged signals; purity is "the smallest absolute correlation between all pairs of variables within the credible set", thresholded at 0.5. Wang et al. report that "inferences are generally robust to overstating L", because surplus effects spread their mass into impure sets the filter removes, but also that "IBSS may converge to poor local optima" on strongly structured designs — a limitation of the algorithm, not the model.

### LD mismatch

Every summary-statistic fine-mapping method takes the LD matrix as given. Benner et al. state plainly that "Summary data based fine-mapping methods require a high-quality correlation estimate" and that ideally "the correlation matrix is computed from the same genotype data from which the z-scores originate". When it is not — when a reference panel stands in for in-sample LD, or when the z-scores come from a meta-analysis whose contributing cohorts have different LD and different per-cohort sample sizes at each variant — the method is fitting a likelihood with the wrong covariance and produces confidently wrong credible sets.

Kanai et al. (2022, *Cell Genomics* 2:100210) quantified this with SLALOM, which flags loci where observed z-scores are inconsistent with the reported LD given the lead variant. In simulations of meta-analysis heterogeneity the false-discovery rate for high-posterior variants reached "as high as 37% for the most heterogeneous configurations" against an expected 2%. On real data, "SLALOM identified that 272 loci (67%) were suspicious loci for fine-mapping" among the 407 Global Biobank Meta-analysis Initiative loci with maximum PIP > 0.1, and "8,137 loci (28%) were predicted suspicious" in the GWAS Catalog. The gap between true and reported causal proportion for high-PIP variants was 20% in simulation and 45% in the Catalog for suspicious loci, against 4% and 15% for the rest. Their recommendation — "We thus urge extreme caution when interpreting PIPs computed from meta-analyses" — names two remedies: complete synchronization of study design and pipeline across cohorts, or reliance on biobank-internal fine-mapping with in-sample LD, functional annotations, or molecular QTLs.

```bash
# FINEMAP requires an LD matrix in the same variant order as the z-file.
plink --bfile ref_panel --extract locus.snps --r square --out locus
awk 'NR>1{print $1, $2, $3, $4, $5, $6, $7, $8}' locus.z > finemap.z
finemap --sss --in-files master --n-causal-snps 5 --n-iterations 100000
```

## Colocalization with molecular QTLs

A credible set in a non-coding region names variants, not genes. Colocalization asks whether the trait association and a molecular QTL at the same locus — expression, splicing, protein abundance, chromatin accessibility — are driven by the same causal variant, which if true nominates the QTL's gene. GTEx and the eQTL Catalogue as resources are Ch. 13.

coloc (Giambartolomei et al., 2014, *PLoS Genet.* 10:e1004383) enumerates five hypotheses for a region: H0, "No association with either trait"; H1, "Association with trait 1, not with trait 2"; H2, the converse; H3, "Association with trait 1 and trait 2, two independent SNPs"; H4, "Association with trait 1 and trait 2, one shared SNP". Posterior probabilities follow from per-variant Wakefield approximate Bayes factors and three priors: $p_1 = p_2 = 1\times10^{-4}$ that a variant is associated with either trait alone, and $p_{12} = 1\times10^{-6}$ that one variant is associated with both. PP4 is the quantity usually reported, and it is sensitive to $p_{12}$ in exactly the cases that matter: the paper notes a locus where "PP4 drops from 91% to 49% if one uses p12~10⁻⁶ instead of p12~10⁻⁵". A reported PP4 without its prior is uninterpretable.

The structural limitation is the assumption "that at most one association is present for each trait in the genomic region of interest", with the companion assumption that if multiple causal variants exist, all are shared. Given two independent signals, coloc considers only the strongest; the paper's simulations found PP4 affected mainly when the two explain similar proportions of variance. coloc-SuSiE (Wallace, 2021, *PLoS Genet.* 17:e1009440) removes the assumption by running `susie_rss()` on each trait and coloc on each pair of credible sets, so that "the colocalisation algorithm is run $L_1 \times L_2$ times", returning a matrix of pairwise H4 probabilities. With one causal variant per trait, single-signal coloc "generally performed best" and the SuSiE version "appeared to lose a little power"; with two, "SuSiE outperformed all other methods in terms of accurately calling" the distinct-signal case. eCAVIAR instead multiplies per-variant inclusion probabilities from independent fine-mapping of the two traits, which avoids the single-variant assumption but requires both fine-mappings to be calibrated and so inherits the LD-mismatch problem twice.

```r
library(coloc)
library(susieR)

D1 <- list(beta = gwas$beta, varbeta = gwas$se^2, snp = gwas$rsid,
           type = "cc", s = 0.12, N = 400000, LD = ld)
D2 <- list(beta = eqtl$beta, varbeta = eqtl$se^2, snp = eqtl$rsid,
           type = "quant", sdY = 1, N = 838, LD = ld)

single <- coloc.abf(D1, D2, p12 = 1e-5)
print(single$summary)

s1 <- runsusie(D1, L = 10)
s2 <- runsusie(D2, L = 10)
print(coloc.susie(s1, s2, p12 = 1e-5)$summary)   # one row per signal pair

sensitivity(single, rule = "H4 > 0.8")           # PP4 across p12
```

The power limits are not in the method. Molecular QTL studies are small — GTEx tissues number in the hundreds of donors against biobank GWAS in the hundreds of thousands — so a region can fail H4 simply because the QTL was not detected, and bulk tissue averages over the cell types and contexts in which a regulatory effect may be confined. Sample size is not the whole story. Mostafavi, Spence, Naqvi and Pritchard (2023, *Nat. Genet.* 55:1866) report that "only 43% of GWAS hits (median 21% of hits per trait) were colocalized with eQTLs", and that "only 11% of heritability is estimated to be mediated by gene expression in GTEx tissues". Their explanation is selective rather than statistical: cis-eQTLs are enriched for promoter-proximal variants of large regulatory effect at genes under weak constraint — "43% of eQTLs lie within 10 kb of the nearest TSS, compared with 23% for control SNPs" — whereas GWAS hits sit further out, with a median distance to the nearest TSS of 36 kb against 13 kb for eQTLs, and near genes under stronger constraint. They argue that "eQTLs with large effects on constrained genes are purged by selection", so the two assays are "powered to identify different types of variant" and the discrepancy is structural.

The sharpest version of the negative result comes from Connally et al. (2022, *eLife* 11:e74970), who inverted the usual design: instead of testing all GWAS peaks, they assembled 220 gene–trait pairs where a protein-coding variant already establishes that the gene affects the trait, so failure to colocalize is a meaningful negative. For coloc, "We found support for the colocalization of trait and eQTL association for only 7 genes out of 147 (4.8%)", with 6.8% for JLIM and 5.4% for eCAVIAR, and "18/220 putatively causative genes (8.2%)" supported across all methods — a rate the authors describe as "not obviously better than random chance". Their Discussion concludes that the failure "argues against the idea that the causative GWAS variants exert their effects via the homeostatic or blended effects" captured by bulk-tissue eQTLs, and proposes a "missing regulation" component involving context-dependent, non-steady-state or buffered expression. They also name the "red herring" failure mode directly: a gene genuinely causal for the trait can have a strong eQTL that does not colocalize with the GWAS signal, so a non-colocalizing eQTL is evidence of nothing in either direction.

## Mendelian randomization

Mendelian randomization uses genetic variants as instrumental variables for an exposure, on the argument that genotype is fixed at conception and so cannot be caused by the outcome or by post-natal confounders. Bowden, Davey Smith and Burgess (2015, *Int. J. Epidemiol.* 44:512) state the three conditions as: IV1, "The genetic variant is independent of confounders $U$"; IV2, "The genetic variant is associated with the exposure $X$"; IV3, "The genetic variant is independent of the outcome $Y$ conditional on the exposure $X$ and confounders $U$."

With a single variant, the causal estimate is the Wald ratio $\hat\theta_j = \hat\Gamma_j / \hat\gamma_j$, the outcome association divided by the exposure association. With many variants, inverse-variance weighting pools them, which is algebraically the weighted regression of $\hat\Gamma$ on $\hat\gamma$ through the origin:

$$\hat\theta_{\mathrm{IVW}} = \frac{\sum_j \hat\gamma_j\hat\Gamma_j / \sigma^2_{Yj}}{\sum_j \hat\gamma_j^2 / \sigma^2_{Yj}}$$

IV2 is the only testable assumption and the only one with a standard diagnostic: the instrument-strength F-statistic, conventionally required to exceed 10. Weak instruments bias the estimate, and the direction depends on the design — Bowden et al. note that in two-sample MR "weak instrument bias is in the direction of the null", whereas in a one-sample design the estimate is "biased in the direction of the observational association", which is the worse failure because it manufactures agreement with the confounded observational estimate it was meant to check. Overlapping samples between the exposure and outcome GWAS interpolate between these regimes, so sample overlap must be reported.

IV3, the exclusion restriction, is the one that fails in practice and cannot be tested. Horizontal pleiotropy — a variant affecting the outcome through a path other than the exposure — violates it directly, and genome-wide significant variants are pleiotropic as a rule rather than an exception. Every robust-MR method substitutes an assumption about the *distribution* of pleiotropic effects for the untestable assumption that they are zero:

| Method | Substituted assumption |
|---|---|
| IVW | no pleiotropy, or pleiotropic effects summing to zero (balanced) |
| MR-Egger | InSIDE: pleiotropic effects uncorrelated with instrument strength |
| Weighted median | at least 50% of weight from valid instruments |
| Weighted mode | the largest cluster of variant-wise estimates is the valid one |
| MR-PRESSO | fewer than 50% invalid instruments, plus InSIDE |

MR-Egger relaxes the through-the-origin constraint: the intercept "can be interpreted as an estimate of the average pleiotropic effect across the genetic variants" and the slope "is a consistent estimate of the causal effect" under InSIDE, "Instrument Strength Independent of Direct Effect". InSIDE is itself untestable and is violated by the most common real mechanism, a variant acting through a confounder of exposure and outcome, which makes the pleiotropic effect proportional to the instrument's strength exactly as InSIDE forbids. MR-Egger also has low power and wide intervals, so a null MR-Egger slope alongside a significant IVW estimate is weak evidence either way.

MR-PRESSO (Verbanck et al., 2018, *Nat. Genet.* 50:693) operationalizes outlier removal in three parts: "detection of horizontal pleiotropy (MR-PRESSO global test)", "correction for horizontal pleiotropy via outlier removal (MR-PRESSO outlier test)", and "testing of significant differences in the causal estimates before and after correction for outliers". Its measurement of how widespread the problem is matters more than the method: the global test was significant in 48.69% (93 of 191) of significant IVW causal relationships, and across all 4,250 tests in 21.69%. The abstract reports that pleiotropy introduced distortions "that ranged on average from −131% to 201%", though at a Bonferroni-corrected threshold significant distortion was confined to 2 of 81 relationships, at −93% and 35%. The method's own stated limit is that it is "best suited when horizontal pleiotropy occurs in <50% of instruments", with the outlier test requiring "that at least 50% of the variants are valid instruments" — and the Discussion concedes that correction "could not completely remove horizontal pleiotropy" in some cases.

```python
import numpy as np
from scipy.stats import norm, chi2

def mr_suite(gx, se_gx, gy, se_gy):
    w = 1.0 / se_gy**2
    ivw = np.sum(w * gx * gy) / np.sum(w * gx**2)
    se_ivw = np.sqrt(1.0 / np.sum(w * gx**2))
    q = np.sum(w * (gy - ivw * gx) ** 2)         # Cochran's Q
    # MR-Egger: weighted regression with intercept
    Xd = np.column_stack([np.ones_like(gx), gx])
    WX = Xd * w[:, None]
    coef = np.linalg.solve(Xd.T @ WX, WX.T @ gy)
    resid = gy - Xd @ coef
    dof = len(gx) - 2
    s2 = max(float(resid @ (w * resid)) / dof, 1.0)   # SIMEX-free inflation
    cov = s2 * np.linalg.inv(Xd.T @ WX)
    # Weighted median of variant-wise ratio estimates
    ratios = gy / gx
    wr = gx**2 / se_gy**2
    order = np.argsort(ratios)
    cw = np.cumsum(wr[order]) / np.sum(wr)
    k = int(np.searchsorted(cw, 0.5))
    med = np.interp(0.5, cw[max(k - 1, 0):k + 1], ratios[order][max(k - 1, 0):k + 1])
    f = np.mean(gx**2 / se_gx**2)
    return {"ivw": ivw, "se_ivw": se_ivw,
            "p_ivw": 2 * norm.sf(abs(ivw / se_ivw)),
            "Q": q, "p_Q": chi2.sf(q, len(gx) - 1),
            "egger_slope": coef[1], "egger_se": np.sqrt(cov[1, 1]),
            "egger_intercept": coef[0],
            "p_intercept": 2 * norm.sf(abs(coef[0] / np.sqrt(cov[0, 0]))),
            "weighted_median": med, "mean_F": f}

rng = np.random.default_rng(7)
m = 60
gx = np.abs(rng.normal(0.05, 0.02, m))
se_gx = np.full(m, 0.004)
pleio = np.where(rng.random(m) < 0.3, rng.normal(0.004, 0.002, m), 0.0)
se_gy = np.full(m, 0.006)
gy = 0.35 * gx + pleio + rng.normal(0, se_gy)
print(mr_suite(gx, se_gx, gy, se_gy))
```

Two further failure modes are independent of pleiotropy, and neither is detectable from summary statistics. Reverse causation enters when the exposure variants in fact act on the outcome first; Steiger filtering partially addresses it by discarding variants more strongly associated with outcome than exposure, at the cost of its own selection. Selection bias enters through the sample: UK Biobank participants are healthier and more educated than the population, and conditioning on participation opens collider paths between any two traits that influence it, so an MR estimate from a volunteer cohort is not an estimate of a population causal effect.

## Polygenic scores

A polygenic score is a weighted sum of genotypes, $\mathrm{PGS}_i = \sum_j \hat{w}_j g_{ij}$, with weights derived from GWAS summary statistics. Because marginal coefficients are inflated by LD — each absorbing the effects of correlated neighbours — using them directly double-counts. Every PGS method is a scheme for undoing that, and all sit on a shrinkage spectrum between ridge and spike-and-slab.

Clumping and thresholding keeps the lead variant in each LD clump below a p-value cutoff and uses its marginal coefficient, the cutoff tuned in a validation set: a hard-thresholding estimator with no shrinkage of retained effects, which does well on sparse architectures and poorly on polygenic ones. lassosum (Mak et al., 2017, *Genet. Epidemiol.*) solves an $\ell_1$-penalized regression from summary statistics and a reference LD block structure. LDpred2 (Privé, Arbel and Vilhjálmsson, 2020, *Bioinformatics*) places a point-normal prior with a fitted polygenicity parameter and samples the posterior by Gibbs over LD blocks, with an auto mode estimating $h^2$ and polygenicity jointly. PRS-CS (Ge et al., 2019, *Nat. Commun.*) uses a continuous shrinkage prior whose heavy tails shrink small effects hard and large effects barely, avoiding LDpred2's grid search over polygenicity. SBayesR (Lloyd-Jones et al., 2019, *Nat. Commun.*) uses a finite mixture of normals and is notoriously sensitive to LD matrix quality and to summary statistics filtered or meta-analysed inconsistently.

Evaluation is incremental: fit a covariates-only model, add the score, report the increase in $R^2$ for quantitative traits or AUC for binary ones. A reported AUC that includes age and sex is not comparable to one that does not, nor across studies with different age structures, because age and sex alone give large AUCs for most diseases — an AUC of 0.72 for score plus age and sex can correspond to an incremental contribution from the score of a few thousandths. Incremental $R^2$ on the liability scale, with the covariate baseline stated, is the only comparable form. Sample overlap between discovery and target inflates the result directly, and is leakage of exactly the kind Ch. 14 treats: an individual in both sets has had their phenotype used to fit the weights being tested on them. Relatedness between discovery and target individuals does the same thing less visibly.

```bash
plink2 --pfile target --score ldpred2_weights.tsv 1 4 6 header \
  cols=+scoresums,-scoreavgs list-variants --out target_pgs

# Clumping-and-thresholding baseline, for reference.
plink2 --pfile ref --clump gwas.tsv --clump-p1 1 --clump-r2 0.1 \
  --clump-kb 250 --clump-id-field SNP --clump-p-field P --out clumped
```

## Portability

Polygenic scores lose most of their accuracy when applied to individuals genetically distant from the sample the GWAS was run in. This is the central quantitative fact about them, not a limitation appended to it, and it has been measured repeatedly with consistent results.

Martin et al. (2019, *Nat. Genet.* 51:584) computed PGS accuracy in UK Biobank across ancestry groups, with weights from predominantly European-ancestry discovery GWAS. Relative to European-ancestry individuals, accuracy was "1.6-fold lower in Hispanic/Latino Americans, 1.7-fold lower in South Asians, 2.5-fold lower in East Asians" and "4.9-fold lower in Africans on average". Their Discussion states that "African descent populations, which already endure many of the largest health disparities globally, are often predicted marginally better, if at all, compared to random". They attribute the pattern to discovery composition: according to the GWAS Catalog at the time, "~79% of all GWAS participants are of European descent" "despite making up only 16% of the global population", and "the fraction of non-European individuals in GWAS has stagnated or declined since late 2014".

Privé et al. (2022, *Am. J. Hum. Genet.* 109:12) reframed the pattern as continuous rather than categorical by deriving 245 scores in UK Biobank and applying them to nine ancestry groups within the same cohort, measuring each group's distance from the training set as a Euclidean distance between geometric medians of the first 16 principal components — a quantity that is "approximately proportional to $F_{ST}$ between populations". Relative to performance within Northwest Europe, phenotypic variance explained was "93.8% in the 'Poland' ancestry group (Northeast Europe)", "85.6% in 'Italy' (South Europe), 72.2% in 'Iran' (Middle East)", 64.7% in South Asia, "48.6% in East Asia ('China')", 85.7% for the Ashkenazi Jewish group, "25.2% in the 'Caribbean,' 18% in 'Nigeria' (West Africa)". Their result is that "relative predictive performance decreases approximately linearly with PC distance to the training set", and that decay "already decreases within Europe with only ∼94% for Northeast Europe". Deriving and applying the scores in a single cohort removes cross-cohort phenotyping and genotyping differences as explanations, and "the portability issue remains strong even when PGSs are derived and applied in the same cohort".

Ding et al. (2023, *Nature* 618:774) pushed the reframing to the individual, defining a per-individual genetic distance and reporting a "Pearson correlation of −0.95 between GD and PGS accuracy averaged across 84 traits". Within individuals of European ancestry in the ATLAS cohort — a group a labelled-ancestry analysis treats as homogeneous — "individuals in the furthest GD decile have 14% lower accuracy relative to the closest decile". Their conclusion is that "Grouping individuals into discrete GIA clusters obscures the impact of individual variation on PGS accuracy".

### Separating the causes

The decay has several candidate causes, and they are not equally well quantified.

**Discovery sample composition.** The dominant and least interesting cause. A score's weights are fitted where the data are; a GWAS run in one population estimates effects in that population's LD, frequency and environmental context. The fourfold-plus gap for African-ancestry targets is first of all a statement about who was sequenced. Every methods paper that has tested it reaches the same conclusion: Ruan et al. (2022, *Nat. Genet.* 54:573) state that methods alone "will not be able to overcome the current Eurocentric biases in GWAS"; Weissbrod et al. (2022, *Nat. Genet.* 54:450) that "larger non-European GWAS are the best way to further improve PRS accuracy in non-European populations"; Zhang et al. (2023, *Nat. Genet.* 55:1757) that "bridging the PRS performance gap across populations required greater parity in GWAS sample sizes".

**Linkage disequilibrium structure.** A GWAS weight attaches to a tag variant, and its usefulness depends on the tag retaining its correlation with the causal variant in the target population. African-ancestry samples have shorter haplotypes and lower average $r^2$, so tags transfer worse. The mechanism is well established; its contribution relative to the others is not cleanly partitioned in any study. Wang et al. (*Nat. Commun.* 2026; preprint bioRxiv 2024.08.20.608703) state that the effect of genetic distance on LD with causal variants is "less straightforward" and did not test it directly.

**Allele frequency.** Variants common in the discovery population may be rare or absent in the target, contributing nothing; variants at lower heterozygosity contribute less variance to the score even at identical effect size. Wang et al. identify this as the main driver for height specifically: lower heterozygosity at PGS marker variants reduces the genetic variance the score can capture.

**Causal effect-size heterogeneity through GxE and GxG.** Asserted far more often than measured. The indirect evidence is suggestive — Wang et al. report that for lymphocyte count "31.7% of index SNPs changed sign between the original and closer GWAS, versus 9.6% for triglycerides", and find that for several immunity-related traits "prediction accuracy drops near zero even at intermediate genetic distances" — but the sign-change rate confounds true effect heterogeneity with winner's curse and sampling noise, and the authors frame heterogeneous immune selection as a hypothesis "not yet tested".

**Phenotype and environment differences.** This is where the categorical-ancestry framing most clearly misleads, because the same decay appears along axes with no genetic content. Mostafavi et al. (2020, *eLife* 9:e48376) measured PGS accuracy within the white British UK Biobank group alone and found it "about 1.15-fold higher for females than for males" for diastolic blood pressure, "1.4-fold higher for BMI in the youngest quartile compared to the oldest", and "2-fold higher for years of schooling in the lowest SES quartile compared to the highest" — variation "on the same order as reported for different continental ancestries within the UK Biobank". Their Discussion concludes that accuracy differences between groups of distinct ancestry "cannot be interpreted exclusively or even primarily in terms of population genetic parameters". Wang et al. corroborate this at the individual level: genetic distance explained only 0.51% of the variance in individual squared prediction error for height even with a flexible spline, the Townsend Deprivation Index explained 0.02% to 0.53% across traits, and for 11 of 15 traits squared prediction error rose steadily across deprivation quantiles. Their conclusion — "portability cannot be understood through global ancestry groupings alone" — is the current state of the question.

Wang et al. add a third complication: the metric changes the answer. For type 2 diabetes, precision stayed roughly constant across medium and large genetic distances while recall generally increased, so the same score read as degrading or improving with distance depending on which number is reported.

### Methods for multi-ancestry prediction, and what they recover

Four lines of work attack the gap from the weights rather than the data.

**PRS-CSx** (Ruan et al., 2022, *Nat. Genet.* 54:573) couples PRS-CS's continuous shrinkage prior across populations: the global and per-variant shrinkage parameters are shared across discovery GWAS while effect sizes and LD matrices stay population-specific, and the per-population scores are combined by linear regression in a validation set. Median $R^2$ gains over the best single-discovery PRS-CS were 32.9% for East Asian targets in UK Biobank, 16.9% for African and 5.2% for European targets, 39.5% in Taiwan Biobank; for schizophrenia in East Asian cohorts median liability $R^2$ rose from 0.043 to 0.063, a 45.4% relative gain, and adding PAGE summary statistics gave a further median 28.1% for African-ancestry targets. The Discussion states that "the gap in the prediction accuracy between European and non-European populations remains considerable".

**PolyPred** (Weissbrod et al., 2022, *Nat. Genet.* 54:450) combines a European-trained BOLT-LMM predictor with PolyFun-pred, which uses posterior causal effects rather than tagging weights, on the reasoning that causal effects transfer across LD structures where tagging weights do not; PolyPred+ adds a target-population-trained predictor, mixing weights estimated by non-negative least squares on 500 target individuals. Gains over BOLT-LMM on UK Biobank traits were "+7.5% in non-British Europeans", "+6.8% in South Asians", "+11% in East Asians" and "+32% in Africans", with "+13% in Biobank Japan"; PolyPred+ gave "+24% improvement vs. BOLT-LMM" in UK Biobank East Asians.

**BridgePRS** (Hoggart et al., 2024, *Nat. Genet.* 56:180) treats European effect sizes as priors updated by the smaller target-population GWAS, retaining all variants within loci rather than fine-mapping to a minimal set. In Bio*Me* out-of-cohort validation for African-ancestry targets it reached median $R^2$ 0.044 against PRS-CSx's 0.027, "a 61% higher median R2" ($P = 6\times10^{-5}$). Its advantage grows "as the uncertainty increases" — lower heritability, higher polygenicity, greater between-population divergence, smaller target GWAS, causal variants absent from the data — while PRS-CSx wins at high heritability with sparse architecture and causal variants present. The authors "recommend applying both methods until it is known which offers greater power in the given setting".

**CT-SLEB** (Zhang et al., 2023, *Nat. Genet.* 55:1757) combines two-dimensional clumping and thresholding, empirical-Bayes coefficient calibration across populations, and a super-learner over scores from multiple thresholds. Its comparison with PRS-CSx is trait- and population-dependent: averaged performance ratios against PRS-CSx were 144% for African, 88.5% for East Asian, 103% for Latino and 92.1% for South Asian targets, at "almost 25× faster than PRS-CSx" with two discovery populations.

The figure that matters from that paper is not the method comparison but the residual. Averaged over 13 traits in 23andMe data, relative $R^2$ against European performance was "0.50, 0.76, 0.77 and 0.79" for African, East Asian, Latino and South Asian targets — that is, after the best available multi-ancestry method, African-ancestry prediction retains about half of European accuracy. Their simulations put a number on what would close it: at a cross-population genetic correlation of 0.8, "the gap is mostly eliminated for all populations except AFR when the sample size reaches between 45% and 80% of the EUR population", with African requirements varying "dramatically depending on the genetic architecture of traits".

Enlarging and diversifying the discovery data works, but not monotonically. Tsuo et al. (bioRxiv 2024.08.06.606846) compared All of Us and UK Biobank discovery data across target groups: "individuals in the AFR target group benefited most from AoU data", with "more than 4-fold increase in accuracy over PRS-UKB-EUR in the AFR group" for four blood-panel traits, while "AoU discovery data did not significantly improve PRS accuracy in other ancestry groups". Their headline caution is that maximizing sample size by pooling across biobanks "is not the optimal approach" for some phenotypes, particularly African-ancestry targets, where All of Us alone did better — for neutrophil count, "0.055 vs. 0.035 using AoU vs. cross-biobank meta-analysis, respectively". Pooling heterogeneously phenotyped cohorts imports the heterogeneity with the sample size.

For admixed individuals, whose genomes are mosaics of segments with different ancestries, the global-ancestry framing fails outright. GAUDI (Sun et al., 2024, *Nat. Commun.* 15:1016, 10.1038/s41467-024-45135-z) models ancestry-differential effects explicitly using local ancestry calls, fitting per-ancestry effect sizes with a fused-lasso penalty that shrinks them toward each other where the data do not support a difference.

## Biobank-scale pipeline engineering

The analyses above are not compute-bound by their statistics. They are bound by how genotype data is laid out on disk.

The major resources differ in scale, access model and format. UK Biobank holds roughly 500,000 participants with array genotypes imputed to about 96 million variants in BGEN v1.2 (8-bit dosages), plus exome and whole-genome sequence, accessible only inside its Research Analysis Platform. All of Us holds a similarly sized and far more diverse cohort with short-read whole genomes, delivered as Hail VariantDataset and PLINK exports inside its Researcher Workbench. FinnGen pairs array genotypes with national registry phenotypes in an isolated population enriched for founder variants, which makes it disproportionately powerful for rare high-impact alleles; Biobank Japan and the Million Veteran Program supply the East Asian and US-veteran anchors; Our Future Health is recruiting a larger UK cohort by a design aimed at diversity. None distributes individual-level genotypes for download — analysis happens in the provider's cloud under per-project access approval, which makes the environment part of the method (Ch. 16, Ch. 18).

The format question reduces to one axis: variant-major or sample-major storage. BGEN, PGEN, VCF and Hail MatrixTable are all variant-major — the genotypes for one variant are contiguous, the genotypes for one sample are strided across the entire file. Variant-major is exactly right for per-variant association testing, which streams one variant at a time and accumulates independent statistics, and exactly wrong for anything that needs all variants for one sample at once. REGENIE's step 1 ridge regression, PCA, relationship-matrix construction and polygenic scoring all want sample-major access, which is why they read in blocks: load a block of variants across all samples, do the dense linear algebra, discard, advance. Block size is the tunable that trades memory against the number of passes, and it is the reason `--bsize` exists in REGENIE and why BOLT-LMM's memory footprint is what it is.

Dosages versus hard calls matters in both directions. Imputed dosages retain imputation uncertainty (Ch. 46) and give better-powered tests at poorly imputed variants, at roughly 2 bytes per genotype against PGEN's 2 bits — a 16-fold storage difference across 500,000 samples and tens of millions of variants. Hard-calling at a posterior threshold discards power and biases allele frequencies downward for rare variants, whose posterior rarely clears the threshold. The usual compromise is hard calls for relationship matrices, PCA and step-1 fitting, where common well-imputed variants suffice, and dosages for the per-variant tests.

```bash
# Convert imputed BGEN to PGEN, dosages preserved, filtered on INFO and MAF.
plink2 --bgen ukb_imp_chr1.bgen ref-first --sample ukb.sample \
  --extract-col-cond mfi_chr1.txt 8 --extract-col-cond-min 0.8 \
  --maf 0.001 --make-pgen --out chr1_qc --threads 16 --memory 64000

# LD-pruned common set for PCA and the relationship matrix.
plink2 --pfile chr1_qc --maf 0.01 --indep-pairwise 1000 100 0.1 --out prune
plink2 --pfile chr1_qc --extract prune.prune.in --make-king-table \
  --king-table-filter 0.0442 --out kinship      # 3rd-degree and closer
plink2 --pfile chr1_qc --extract prune.prune.in --pca approx 20 --out pcs
```

Hail, Glow and PLINK2 sit at different points on the same tradeoff. PLINK2 is a single-node C++ program with hand-written SIMD kernels over bit-packed genotypes; for a fixed analysis on data that fits one machine's disk nothing is close, and its weakness is that whatever it does not implement, it cannot do. Hail is a distributed Python/Scala system whose MatrixTable abstraction makes arbitrary per-entry and per-row computation expressible and whose optimizer handles partitioning, at a large constant-factor cost against PLINK2 on the operations both support and the operational burden of a Spark cluster. Glow sits on Spark with Delta Lake storage, for the case where genotypes must join against large clinical tables. The working pattern is Hail for QC, joining and phenotype construction, where the logic is irregular and the data must be reshaped; export to PGEN or BGEN for the association run; summary statistics back out for everything downstream.

```python
import hail as hl

hl.init(default_reference="GRCh38")
mt = hl.read_matrix_table("gs://bucket/aou_exome.mt")
mt = hl.variant_qc(mt)
mt = mt.filter_rows((mt.variant_qc.AF[1] > 0.001)
                    & (mt.variant_qc.call_rate > 0.98)
                    & (mt.variant_qc.p_value_hwe > 1e-15))
pheno = hl.import_table("gs://bucket/pheno.tsv", key="s",
                        types={"bmi": hl.tfloat64, "age": hl.tint32})
mt = mt.annotate_cols(pheno=pheno[mt.s])
_, scores, _ = hl.hwe_normalized_pca(mt.GT, k=20)
mt = mt.annotate_cols(pcs=scores[mt.s].scores)
hl.export_plink(mt, "gs://bucket/export/aou_qc", ind_id=mt.s)
```

The cost drivers are not where a single-machine intuition puts them. Egress is usually prohibited outright, so the question never arises. Storage of intermediates dominates when a pipeline materializes a filtered copy of the genotype matrix at each stage — a 500,000-sample dosage matrix is tens of terabytes, and three intermediates are a budget. Compute is dominated by step-1 fitting and by any operation that forces a Spark shuffle. The effective optimization is to avoid materializing genotype intermediates at all: filter at read time with column-condition filters and fuse QC into the same pass as the export.

The inner loop that resists all of this is the dense accumulation over packed genotypes — computing $\mathbf{G}^\top\mathbf{y}$, $\mathbf{G}^\top\mathbf{G}$ or a score sum across millions of variants. Two-bit packing lets four genotypes share a byte; the sufficient statistics for a marginal test are accumulated in one pass over those bytes, with missingness handled by dropping the sample from every sum rather than by imputing to the mean, so that the phenotype is centred on the same subset as the genotype.

```rust
/// Dot products of 2-bit-packed genotypes against a phenotype vector.
/// Layout: variant-major, 4 samples per byte, codes 0,1,2 with 3 = missing.
pub struct PackedVariants {
    pub data: Vec<u8>,       // n_variants * bytes_per_variant
    pub n_samples: usize,
    pub bytes_per_variant: usize,
}

impl PackedVariants {
    pub fn new(n_variants: usize, n_samples: usize) -> Self {
        let bytes_per_variant = n_samples.div_ceil(4);
        Self { data: vec![0u8; n_variants * bytes_per_variant],
               n_samples, bytes_per_variant }
    }

    #[inline]
    pub fn set(&mut self, variant: usize, sample: usize, code: u8) {
        let off = variant * self.bytes_per_variant + sample / 4;
        let shift = 2 * (sample % 4);
        self.data[off] = (self.data[off] & !(0b11 << shift))
            | ((code & 0b11) << shift);
    }
}

/// Sufficient statistics over the samples with a non-missing genotype.
#[derive(Default)]
pub struct Moments {
    pub xy: f64, pub sx: f64, pub sxx: f64,
    pub sy: f64, pub syy: f64, pub n: usize,
}

impl PackedVariants {
    /// Accumulates moments for one variant against a phenotype vector.
    /// Samples whose genotype is missing are dropped from every sum, so the
    /// phenotype is centred on the same subset the genotype is.
    pub fn moments(&self, variant: usize, y: &[f64]) -> Moments {
        debug_assert_eq!(y.len(), self.n_samples);
        let start = variant * self.bytes_per_variant;
        let bytes = &self.data[start..start + self.bytes_per_variant];
        let mut m = Moments::default();
        for (bi, &byte) in bytes.iter().enumerate() {
            let base = bi * 4;
            let lanes = (base + 4).min(self.n_samples) - base;
            for lane in 0..lanes {
                let code = (byte >> (2 * lane)) & 0b11;
                if code == 3 { continue; }       // missing
                let g = code as f64;
                let yi = unsafe { *y.get_unchecked(base + lane) };
                m.xy += g * yi;
                m.sx += g;
                m.sxx += g * g;
                m.sy += yi;
                m.syy += yi * yi;
                m.n += 1;
            }
        }
        m
    }
}

/// Marginal slope and its standard error, on complete observations only.
pub fn marginal_beta(pv: &PackedVariants, variant: usize, y: &[f64])
    -> Option<(f64, f64)> {
    let m = pv.moments(variant, y);
    if m.n < 20 { return None; }
    let nf = m.n as f64;
    let sxx_c = m.sxx - m.sx * m.sx / nf;
    if sxx_c <= 1e-9 { return None; }            // monomorphic in this subset
    let sxy_c = m.xy - m.sx * m.sy / nf;
    let syy_c = m.syy - m.sy * m.sy / nf;
    let beta = sxy_c / sxx_c;
    let rss = (syy_c - beta * sxy_c).max(0.0);
    Some((beta, (rss / ((nf - 2.0) * sxx_c)).sqrt()))
}
```

Ancestral recombination graph methods (Ch. 97) offer a different association framework: testing inferred genealogical branches rather than genotyped variants tests the latent haplotype classes that variants only tag, which in principle sidesteps both the tagging loss that limits cross-population transfer and the multiple-testing count that fixes the 5 × 10⁻⁸ threshold. ARG inference at biobank scale is now tractable; association testing on ARGs is not yet standard practice, and its calibration under the same residual stratification that defeats PC correction has not been established.
