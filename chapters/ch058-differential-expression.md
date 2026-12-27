# Chapter 58 - Differential Expression

- [The count model](#the-count-model)
- [Dispersion estimation](#dispersion-estimation)
  - [edgeR: weighted likelihood empirical Bayes](#edger-weighted-likelihood-empirical-bayes)
  - [DESeq2: log-normal prior and MAP shrinkage](#deseq2-log-normal-prior-and-map-shrinkage)
- [limma-voom](#limma-voom)
- [Design matrices](#design-matrices)
- [Multiple testing](#multiple-testing)
- [Power and replicate count](#power-and-replicate-count)
- [Where it fails](#where-it-fails)

Differential expression testing asks whether the expected count of a gene differs between conditions after accounting for sequencing depth, and whether the observed difference exceeds what biological and technical variation would produce by chance. The hard part is the second clause. With three replicates per group a gene's variance is estimated from two residual degrees of freedom, which is not enough to distinguish a real effect from a noisy one. Every method in current use is a scheme for borrowing variance information across genes, and the schemes differ in what they shrink, how far, and whether the resulting uncertainty is propagated into the test statistic.

## The count model

Let $K_{gj}$ be the count for gene $g$ in sample $j$, $s_j$ a size factor (Ch. 57), $x_j$ the design row, and $\beta_g$ the coefficient vector on the log scale. The generalized linear model is

$$K_{gj} \sim \mathrm{NB}(\mu_{gj}, \phi_g), \qquad \log \mu_{gj} = \log s_j + x_j^\top \beta_g,$$

with the negative binomial parameterized by its variance function

$$\mathrm{Var}(K_{gj}) = \mu_{gj} + \phi_g \mu_{gj}^2.$$

The negative binomial arises as a Gamma-Poisson mixture: conditional on a cell-population-level rate $\lambda_{gj} \sim \mathrm{Gamma}(\phi_g^{-1}, \phi_g \mu_{gj})$, counts are Poisson. The Poisson term $\mu_{gj}$ is sampling noise from the library, and the quadratic term $\phi_g \mu_{gj}^2$ is biological variation between replicates: $\sqrt{\phi_g}$ is the biological coefficient of variation, the asymptotic relative standard deviation as depth increases. A Poisson model (no $\phi$) is correct for technical replicates of the same library and badly wrong for biological replicates; fitting it produces false-positive rates of tens of percent because the variance is underestimated by the entire biological component.

The log-likelihood for gene $g$ is

$$\ell_g(\beta_g, \phi_g) = \sum_j \left[ \log \Gamma\!\left(K_{gj} + \phi_g^{-1}\right) - \log \Gamma\!\left(\phi_g^{-1}\right) - \log K_{gj}! + K_{gj}\log\frac{\phi_g \mu_{gj}}{1 + \phi_g\mu_{gj}} - \phi_g^{-1}\log\left(1 + \phi_g \mu_{gj}\right)\right].$$

Given $\phi_g$, $\hat\beta_g$ is obtained by iteratively reweighted least squares with weights $w_{gj} = \mu_{gj} / (1 + \phi_g\mu_{gj})$. The difficulty is $\phi_g$.

## Dispersion estimation

The maximum-likelihood estimate of $\phi_g$ is biased downward because $\beta_g$ is estimated from the same data, and the bias is severe when the residual degrees of freedom are few. Cox-Reid adjusted profile likelihood corrects it by penalizing the curvature of the likelihood in $\beta$:

$$\mathrm{APL}_g(\phi) = \ell_g\!\left(\hat\beta_g(\phi), \phi\right) - \tfrac{1}{2}\log\det\!\left(X^\top W_g(\phi) X\right), \qquad W_g = \mathrm{diag}\!\left(\frac{\mu_{gj}}{1 + \phi\mu_{gj}}\right).$$

This is the common starting point for edgeR (McCarthy et al., *Nucleic Acids Res.* 2012) and DESeq2 (Love et al., *Genome Biol.* 2014). The methods diverge in what they do next.

### edgeR: weighted likelihood empirical Bayes

edgeR maximizes a weighted sum of the gene's own adjusted profile likelihood and the average adjusted profile likelihood across all genes, evaluated on a shared grid of dispersion values and interpolated by spline:

$$\mathrm{APL}_g(\phi) + G_0 \cdot \overline{\mathrm{APL}}(\phi),$$

where the prior weight $G_0$ is set from a prior degrees-of-freedom parameter divided by the residual degrees of freedom. The consequence is that the amount of shrinkage adapts to the experiment: with two residual degrees of freedom the prior dominates and estimates collapse toward the common trend, while with twenty the gene's own data dominates. edgeR fits a trended dispersion as a function of average abundance (locally weighted APL over bins of average log-CPM) and shrinks toward that trend rather than toward a single global value, because dispersion decreases with abundance in essentially every dataset.

The quasi-likelihood pipeline (`glmQLFit`/`glmQLFTest`, Lund et al., *Stat. Appl. Genet. Mol. Biol.* 2012) adds a second layer. The trended NB dispersion is treated as fixed and absorbs the mean-variance shape; a gene-specific **quasi-dispersion** $\sigma_g^2$ is then estimated from the residual deviance of the fitted GLM, $\sigma_g^2 = D_g / \mathrm{df}_g$, and these are shrunk toward their own trend by `squeezeVar`, Smyth's empirical Bayes variance moderation, giving

$$\tilde{\sigma}_g^2 = \frac{d_0 \sigma_0^2 + \mathrm{df}_g\, \sigma_g^2}{d_0 + \mathrm{df}_g}.$$

Testing uses an $F$-statistic with denominator degrees of freedom $\mathrm{df}_g + d_0$. This is the structural difference that matters: the uncertainty in the dispersion estimate appears explicitly in the null distribution, so a gene whose variance was estimated from little information gets a wider null and a larger $p$-value, rather than being treated as though its shrunken dispersion were known exactly.

### DESeq2: log-normal prior and MAP shrinkage

DESeq2 computes the gene-wise Cox-Reid MLE $\phi_g^{\mathrm{MLE}}$, fits a parametric trend to the gene-wise estimates by a gamma-family GLM,

$$\phi_{\mathrm{tr}}(\bar\mu) = \frac{a_1}{\bar\mu} + a_0,$$

and places a log-normal prior $\log\phi_g \sim \mathcal{N}(\log \phi_{\mathrm{tr}}(\bar\mu_g), \sigma_{\mathrm{lr}}^2)$ around it, with $\sigma^2_{\mathrm{lr}}$ estimated from the median absolute deviation of log residuals minus the expected sampling variance of a log-dispersion estimate on $m - p$ degrees of freedom. The reported dispersion is the maximum a posteriori value, maximizing $\mathrm{APL}_g(\phi) - (\log\phi - \log\phi_{\mathrm{tr}})^2/(2\sigma^2_{\mathrm{lr}})$.

Two details make the behaviour acceptable in practice. The functional form $a_1/\bar\mu + a_0$ has the right asymptotics: at low counts the dispersion estimate is dominated by Poisson noise and the $a_1/\bar\mu$ term absorbs it, while $a_0$ is the asymptotic biological CV squared. And genes whose MLE exceeds the trend by more than two residual standard deviations are declared dispersion outliers and **not** shrunk, keeping their MLE, because shrinking a genuinely hypervariable gene toward the trend converts it into a false positive with a tight confidence interval.

| | edgeR classic/GLM | edgeR quasi-likelihood | DESeq2 |
|---|---|---|---|
| Dispersion target | trended APL across genes | trend of quasi-dispersions | parametric trend $a_1/\bar\mu + a_0$ |
| Shrinkage mechanism | weighted likelihood, prior weight $\propto 1/\mathrm{df}$ | `squeezeVar` empirical Bayes on $\log\sigma^2_g$ | log-normal prior, MAP |
| Outlier dispersions | robust option down-weights them | robust option inflates their prior df | not shrunk, MLE retained |
| Test | likelihood-ratio or exact test | $F$-test, denominator df $= \mathrm{df}_g + d_0$ | Wald on $\hat\beta/\mathrm{se}$, or LRT |
| Dispersion uncertainty in the test | no | yes | no |
| Count outliers | not handled explicitly | not handled explicitly | Cook's distance filtering/replacement |

DESeq2's compensating mechanism is on the coefficient side. Outlying counts are detected by Cook's distance and, when $m \ge 7$, replaced by the trimmed mean before refitting; with fewer samples the gene is filtered instead. And log fold changes are themselves shrunk, originally under a zero-centred normal prior, now by default with `apeglm`, a heavy-tailed Cauchy prior (Zhu et al., *Bioinformatics* 2019) that shrinks noisy low-count estimates toward zero while leaving large effects nearly untouched, which a normal prior does not. Shrunken log fold changes are for ranking and visualization; the $p$-value comes from the unshrunken Wald test unless `lfcThreshold` is set, in which case the test becomes a genuine interval null $|\beta| \le \tau$ rather than a point null.

A minimal JAX implementation of the core, Cox-Reid dispersion with trend fitting and prior shrinkage:

```python
import jax, jax.numpy as jnp
from jax.scipy.special import gammaln
from functools import partial

def nb_loglik(counts, mu, phi):
    r = 1.0 / phi
    return jnp.sum(
        gammaln(counts + r) - gammaln(r) - gammaln(counts + 1.0)
        + counts * jnp.log(mu / (mu + r)) + r * jnp.log(r / (mu + r))
    )

def irls_fit(counts, X, offset, phi, n_iter=40):
    """IRLS for a log-link NB GLM with known dispersion. Returns beta."""
    p = X.shape[1]
    beta = jnp.zeros(p).at[0].set(jnp.log(jnp.maximum(counts.mean(), 0.1)))

    def step(beta, _):
        eta = X @ beta + offset
        mu = jnp.exp(jnp.clip(eta, -30.0, 30.0))
        w = mu / (1.0 + phi * mu)                       # NB IRLS weight
        z = eta - offset + (counts - mu) / jnp.maximum(mu, 1e-10)
        XtW = X.T * w
        beta_new = jnp.linalg.solve(XtW @ X + 1e-8 * jnp.eye(p), XtW @ z)
        return beta_new, None

    beta, _ = jax.lax.scan(step, beta, None, length=n_iter)
    return beta

def cox_reid_apl(counts, X, offset, log_phi):
    """Cox-Reid adjusted profile likelihood at a given log-dispersion."""
    phi = jnp.exp(log_phi)
    beta = irls_fit(counts, X, offset, phi)
    mu = jnp.exp(jnp.clip(X @ beta + offset, -30.0, 30.0))
    w = mu / (1.0 + phi * mu)
    fisher = (X.T * w) @ X
    sign, logdet = jnp.linalg.slogdet(fisher)
    return nb_loglik(counts, mu, phi) - 0.5 * logdet

@partial(jax.jit, static_argnums=(3,))
def genewise_dispersion(counts, X, offset, grid_size=80):
    """Grid + golden-section-free refinement of the CR-APL over log phi."""
    grid = jnp.linspace(jnp.log(1e-4), jnp.log(20.0), grid_size)
    apl = jax.vmap(lambda lp: jax.vmap(cox_reid_apl, in_axes=(0, None, None, None))(
        counts, X, offset, lp))(grid)                   # [grid_size, n_genes]
    return jnp.exp(grid[jnp.argmax(apl, axis=0)])

def fit_trend(disp_mle, base_mean, n_iter=10):
    """Gamma-family GLM for alpha_tr(mu) = a1/mu + a0, IRLS on identity link."""
    Z = jnp.stack([1.0 / base_mean, jnp.ones_like(base_mean)], axis=1)
    a = jnp.array([1.0, 0.1])

    def step(a, _):
        fitted = jnp.maximum(Z @ a, 1e-8)
        w = 1.0 / fitted**2                             # gamma variance
        ZtW = Z.T * w
        return jnp.linalg.solve(ZtW @ Z, ZtW @ disp_mle), None

    a, _ = jax.lax.scan(step, a, None, length=n_iter)
    return jnp.maximum(Z @ a, 1e-8)

def shrink_dispersion(counts, X, offset, disp_mle, base_mean):
    """DESeq2-style MAP dispersion under a log-normal prior about the trend."""
    trend = fit_trend(disp_mle, base_mean)
    log_resid = jnp.log(disp_mle) - jnp.log(trend)
    m, p = X.shape
    # MAD-based prior variance, minus expected sampling variance of log(disp)
    mad = 1.4826 * jnp.median(jnp.abs(log_resid - jnp.median(log_resid)))
    sigma_lr2 = jnp.maximum(mad**2 - 2.0 / jnp.maximum(m - p, 1), 0.25)

    def map_one(y, tr):
        def obj(lp):
            return -(cox_reid_apl(y, X, offset, lp)
                     - (lp - jnp.log(tr))**2 / (2.0 * sigma_lr2))
        grid = jnp.linspace(jnp.log(tr) - 4.0, jnp.log(tr) + 4.0, 60)
        return jnp.exp(grid[jnp.argmin(jax.vmap(obj)(grid))])

    disp_map = jax.vmap(map_one)(counts, trend)
    resid_sd = jnp.sqrt(sigma_lr2)
    is_outlier = log_resid > 2.0 * resid_sd            # keep MLE, do not shrink
    return jnp.where(is_outlier, disp_mle, disp_map), trend
```

The Wald statistic follows from the fitted model: $\mathrm{se}(\hat\beta_{gk}) = \sqrt{[(X^\top W_g X)^{-1}]_{kk}}$ and $z = \hat\beta_{gk}/\mathrm{se}$ compared to a standard normal.

## limma-voom

limma-voom (Law et al., *Genome Biol.* 2014) abandons the count likelihood and models transformed counts as Gaussian with observation-specific precision. The response is $y_{gj} = \log_2\!\big((K_{gj} + 0.5)/(N_j + 1) \times 10^6\big)$. A preliminary unweighted linear model gives fitted values and residual standard deviations $s_g$; a lowess curve is fitted to $\sqrt{s_g}$ against mean log-count $\bar{y}_g$ (the square root stabilizes the lowess fit); then for each observation the predicted log-count $\lambda_{gj} = x_j^\top\hat\beta_g + \log_2(N_j+1) - \log_2 10^6$ is mapped through the curve to a predicted standard deviation, and the weight is $w_{gj} = \mathrm{lo}(\lambda_{gj})^{-4}$. The weighted linear model is then fitted and tested with limma's moderated $t$, which applies the same `squeezeVar` moderation to the residual variances.

Weighting per observation, rather than per gene, is what lets a Gaussian model handle count data: a gene expressed highly in one group and near zero in the other has very different precision in the two groups, and a single gene-level variance would misrepresent both.

The normal approximation is defensible when the counts entering the model are not small and library sizes are comparable. Concretely: after filtering to genes with a reasonable count in at least a group's worth of samples (`filterByExpr` implements the standard rule, requiring roughly 10 counts in the smallest group scaled to the library sizes), and with library sizes within a factor of about three of each other. It is not defensible for very low counts, where the delta-method variance underestimates the true variance of $\log_2$ of a small integer, nor for a design with one or two replicates per group where the lowess trend is fitted to almost no information. Where it is defensible, voom brings the whole linear-model apparatus: arbitrary designs, `duplicateCorrelation` for repeated measures with a consensus intra-block correlation, `voomWithQualityWeights` for sample-level outlier down-weighting, and `limma::treat` for testing against a fold-change threshold with correct type-I error, which a post-hoc fold-change filter does not provide.

## Design matrices

The design encodes the comparison; a wrong design produces a well-calibrated test of the wrong hypothesis.

```r
# Two groups, treatment-contrast parameterization. coef 2 is treated vs control.
group  <- factor(c("ctrl","ctrl","ctrl","trt","trt","trt"), levels=c("ctrl","trt"))
design <- model.matrix(~ group)

# Means parameterization. Every comparison via an explicit contrast.
design <- model.matrix(~ 0 + group)
colnames(design) <- levels(group)
con <- limma::makeContrasts(trt - ctrl, levels = design)

# Paired design: six subjects, each sampled before and after. Subject is a
# blocking factor, so the treatment effect is estimated within subject and the
# between-subject variance is removed from the residual.
subject   <- factor(rep(1:6, each = 2))
treatment <- factor(rep(c("pre","post"), 6), levels = c("pre","post"))
design    <- model.matrix(~ subject + treatment)   # last coef = paired effect

# Interaction: does the genotype change the treatment response?
genotype  <- factor(rep(c("wt","ko"), each = 6), levels = c("wt","ko"))
treatment <- factor(rep(rep(c("veh","drug"), each = 3), 2), levels = c("veh","drug"))
design <- model.matrix(~ genotype * treatment)
# coefficients: (Intercept), genotypeko, treatmentdrug, genotypeko:treatmentdrug
# The interaction coefficient is the difference of differences; testing it is
# the only correct test of "the response differs by genotype". Comparing which
# of the two within-genotype tests passed a threshold is not that test.

# Continuous covariate alongside factors
age       <- c(34, 51, 29, 62, 45, 38, 57, 41, 33, 66, 48, 30)
sex       <- factor(rep(c("F","M"), 6))
condition <- factor(rep(c("ctrl","case"), each = 6), levels = c("ctrl","case"))
design    <- model.matrix(~ age + sex + condition)
```

Three recurring errors. **Testing the wrong coefficient in an interaction model**: with `~ genotype * treatment`, `treatmentdrug` is the drug effect in the reference genotype only, not an average effect. **Confounding by batch**: if every control was processed in batch 1 and every treated sample in batch 2, `~ batch + condition` is rank-deficient and the condition effect is not estimable; no software can separate them, and a design that produces a singular matrix should be read as a diagnosis, not an error to work around by dropping the batch term. **Using a paired design without the blocking factor**, which leaves between-subject variance in the residual and typically costs more power than the extra parameters consume. For a paired design with many subjects and few genes of interest, `duplicateCorrelation` (limma) or a random intercept trades parameters for a single estimated correlation; for a handful of subjects the fixed-effect blocking factor is preferable.

## Multiple testing

Twenty thousand tests at $\alpha = 0.05$ yield a thousand false positives under the global null. Benjamini-Hochberg controls the false discovery rate, the expected proportion of false positives among rejections: order $p_{(1)} \le \dots \le p_{(m)}$, find the largest $k$ with $p_{(k)} \le kq/m$, reject the first $k$. Control holds under independence and under positive regression dependence, which is the plausible assumption for genes in a co-expressed module; it does not hold for arbitrary dependence, where the Benjamini-Yekutieli $\log$-factor correction is required and is usually too conservative to be useful.

Two refinements raise power without breaking control.

**Independent filtering**, DESeq2's default, removes genes with low mean normalized count before applying BH, reducing $m$. The validity condition is that the filter statistic is independent of the $p$-value under the null, which mean count satisfies because the null distribution of the Wald statistic does not depend on the mean. The threshold is selected to maximize the number of rejections, which is itself data-dependent, and the resulting slight anticonservatism is accepted in practice.

**Independent hypothesis weighting** (Ignatiadis et al., *Nat. Methods* 2016) generalizes this from a binary filter to a weight. Hypotheses are stratified into bins by a covariate independent of the null $p$-value distribution but informative about power (mean count, number of exons, variance of a related assay), a weight $w_b \ge 0$ is learned per bin subject to $\frac{1}{m}\sum_i w_i = 1$ by maximizing the number of rejections, and BH is applied to $p_i / w_i$. Overfitting the weights to the data would break FDR control, so IHW cross-weights: hypotheses are split into folds and each fold's weights are learned from the other folds. Where the covariate is uninformative, the learned weights converge to 1 and IHW reduces to BH, so the method costs little when it does not help.

## Power and replicate count

Under the NB GLM with $n$ samples per group, equal depth, and a gene with mean count $\mu$ per sample and biological coefficient of variation $\sigma$ (so $\phi = \sigma^2$), the delta-method variance of the estimated log fold change is

$$\mathrm{Var}\!\left(\widehat{\log \mathrm{FC}}\right) \approx \frac{2}{n}\left(\frac{1}{\mu} + \sigma^2\right).$$

The required sample size for a two-sided test at level $\alpha$ with power $1-\beta$ to detect fold change $\Delta$ is therefore

$$n \ge \frac{2\left(z_{1-\alpha/2} + z_{1-\beta}\right)^2 \left(\mu^{-1} + \sigma^2\right)}{(\log \Delta)^2}$$

(Hart et al., *J. Comput. Biol.* 2013). The published worked example, $\mu = 20$, $\sigma = 0.6$, twofold change, 90% power at $\alpha = 0.05$, gives 18 samples per group.

The structure of the expression determines where effort should go. Depth enters only through $1/\mu$, so once $\mu^{-1} \ll \sigma^2$, additional reads buy essentially nothing and additional replicates are the only lever; Hart et al. place that crossover at roughly a tenfold ratio. The dispersion enters linearly, and the empirical values are large: edgeR's suggested defaults are a biological CV of 0.1 for inbred model organisms and 0.4 for human subjects, and the observed $\sigma_{90}$ (the value below which 90% of genes fall) was 0.19 and 0.26 in zebrafish and ranged from 0.32 to 0.74 with median 0.43 across human datasets (Hart et al., 2013). Human cohorts therefore need roughly an order of magnitude more replicates than inbred lines for the same effect, and no amount of sequencing substitutes.

The best empirical check on these formulas is the 48-replicate yeast experiment of Schurch et al. (*RNA* 2016), which sequenced 48 biological replicates each of wild-type and $\Delta snf2$ *S. cerevisiae* (42 and 44 retained after QC, about 889M aligned reads) and bootstrapped subsets from 2 to 40 replicates per condition. At three replicates with no fold-change threshold, most tools recovered only about 20-40% of the genes called significantly differentially expressed from the full data. Genes changing more than fourfold were detected at above 85% even with three replicates. Recovering more than 85% of significantly differentially expressed genes irrespective of fold change required more than 20 replicates. The authors recommend at least six replicates per condition generally and at least twelve where identifying the majority of differentially expressed genes matters; for edgeR's exact test, reaching 85% true-positive rate required about 9, 11 and 26 replicates at fold-change thresholds of $2^1$, $2^{0.3}$ and none. Among tools, DESeq, DESeq2, EBSeq, edgeR and limma held the false-positive rate near or below 5% across replicate counts, while DEGSeq showed a median false-positive rate near 50%. The caveat the authors state is that this is a best case: replicate correlation exceeded 0.97 and yeast has a simple transcriptome, so a mammalian experiment needs more, not fewer, replicates for the same recovery.

## Where it fails

**Three replicates with a point null.** The dominant practice, $n = 3$ against $H_0: \beta = 0$, has power only for large effects, and the gene list it produces is a sample from the high-effect tail rather than a description of the response. Testing against an interval null ($\mathrm{lfcThreshold}$, `limma::treat`, rMATS-style $|\Delta| > c$ in Ch. 59) is better calibrated to what the design can actually support, and shrinks the list honestly: in Schurch et al., DESeq2 with a 0.5 log2 fold-change threshold at $n = 10$ returned 1,277 calls against 3,470 with a point null.

**Composition-driven false positives.** Size-factor estimation assumes most genes are unchanged (Ch. 57). Where that fails, a global shift is absorbed into $s_j$ and reappears as apparent differential expression of the opposite sign in the unaffected genes. Spike-ins are the only data-level remedy.

**Dispersion shrinkage toward a wrong trend.** All three methods assume dispersion is a smooth function of abundance across the transcriptome. A dataset containing a subpopulation (contaminating tissue, variable cell composition in bulk) has a genuinely bimodal dispersion distribution, and shrinking the high mode toward the trend inflates significance for exactly those genes. DESeq2's outlier rule and edgeR's `robust=TRUE` detect the extreme cases; they do not detect a broad second mode.

**Confounded batches.** Removing a batch effect with `removeBatchEffect` or ComBat and then testing on the corrected matrix double-counts the correction: the degrees of freedom spent on the batch are not accounted for, and the resulting $p$-values are anticonservative. The batch belongs in the design matrix.

**Interpretation at the gene set level.** Gene-length and expression-level bias make longer and more highly expressed genes more likely to reach significance at a given effect size, because $\mu$ is larger and the variance smaller. An enrichment test on the resulting list inherits the bias, which is what GOseq's probability weighting function (Young et al., *Genome Biol.* 2010) corrects and what an unweighted hypergeometric test does not.
