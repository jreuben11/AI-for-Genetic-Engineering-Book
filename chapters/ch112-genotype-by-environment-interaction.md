# Chapter 112 - Genotype-by-Environment Interaction

- [Quantifying interaction](#quantifying-interaction)
  - [Variance components](#variance-components)
  - [Scale and rank](#scale-and-rank)
- [Models of the interaction](#models-of-the-interaction)
  - [Joint regression](#joint-regression)
  - [Factor-analytic models](#factor-analytic-models)
  - [Reaction norms and covariance kernels](#reaction-norms-and-covariance-kernels)
- [Four prediction problems](#four-prediction-problems)
  - [Field evidence](#field-evidence)
- [Envirotyping](#envirotyping)
  - [From weather to covariates](#from-weather-to-covariates)
  - [Crop models as feature extractors](#crop-models-as-feature-extractors)
  - [Reducing dimension](#reducing-dimension)
- [Predicting environments never sampled](#predicting-environments-never-sampled)
  - [Which part of the prediction is wrong](#which-part-of-the-prediction-is-wrong)
  - [Validation design](#validation-design)
  - [Extrapolation](#extrapolation)
- [Design consequences](#design-consequences)
- [Interaction in livestock and humans](#interaction-in-livestock-and-humans)

Genotype-by-environment interaction (GxE) is variation in the difference between genotypes from one environment to another. A cultivar trial at one site in one year estimates performance there, and growers need performance on their own farms in years that have not happened. GxE therefore sets how many environments a programme must test in, whether it should breed for one target region or several, and how much of prediction accuracy survives outside the trials used for training. The mixed-model machinery is that of Ch. 109 and Ch. 110 with a second axis.

An environment means one site in one season under one management. The set of environments for which varieties are bred is the target population of environments (TPE), and a multi-environment trial (MET) is a sample from it.

## Quantifying interaction

### Variance components

For line $i$ in environment $j$ with replicate $k$,

$$y_{ijk}=\mu+E_j+G_i+(GE)_{ij}+\varepsilon_{ijk}.$$

The environmental main effect is typically the largest component and is irrelevant to selection, because it shifts all candidates equally. For grain yield of hybrids in the maize Genomes to Fields (G2F) project, Potze et al. (2025, bioRxiv 10.1101/2025.09.05.674546) estimate 59.5% of variance for environment, 5.2% for genotype, 9.2% for GxE and 26.2% for residual. Interaction variance exceeds the genotypic main effect.

Site and season parts of GxE are treated differently. Interaction with location is repeatable: a site with acid soil has it every year, so varieties can be targeted. Interaction with year, and with location within year, cannot be known at sowing and is noise for the breeder unless it can be tied to conditions with known frequencies. Entry-mean heritability for selection across the TPE is

$$H^2=\frac{V_G}{V_G+V_{GL}/l+V_{GY}/t+V_{GLY}/(lt)+V_\varepsilon/(ltr)}$$

for $l$ locations, $t$ years and $r$ replicates. More replicates reduce only the last term, which is why resources go to locations first and why single-replicate trials at many sites are normal.

### Scale and rank

Interaction has two forms. Under scale interaction (heterogeneity of variance) lines keep their order and differences are larger in some environments. Under crossover interaction the order changes. Only the second alters which line should be selected, and it corresponds to a genetic correlation between environments below one. With $\sigma_{g_j}$ the genetic standard deviation in environment $j$ and $r_{jj'}$ the genetic correlation, a balanced two-way analysis gives

$$V_{GE}=\tfrac12\overline{(\sigma_{g_j}-\sigma_{g_{j'}})^2}+\overline{\sigma_{g_j}\sigma_{g_{j'}}(1-r_{jj'})},$$

averaged over pairs of environments (Robertson 1959, Biometrics 15:469). Selecting in environment 1 for performance in environment 2 gives a correlated response with accuracy $r_{12}\,h_1$, so a managed-stress nursery with low error and moderate correlation to the target can beat testing in the target itself.

## Models of the interaction

### Joint regression

Finlay and Wilkinson (1963, Aust J Agric Res 14:742) regress each line's yield on the environment mean. The slope $b_i$ describes responsiveness, and the residual variance describes unpredictability. The environment mean stands in for all environmental variables, so the model works to the extent that environments differ along one axis. It often explains a small part of $V_{GE}$, and slopes estimated from the same data as the means are biased when lines are few.

### Factor-analytic models

The most general description is an unstructured covariance between environments: treat performance in each environment as a separate trait with genetic covariance matrix $\mathbf G_e$. It has $J(J+1)/2$ parameters and cannot be estimated for more than a few environments. The factor-analytic (FA) model imposes low rank (Piepho 1997, Biometrics 53:761; Smith, Cullis and Thompson 2001, Biometrics 57:1138):

$$u_{ij}=\sum_{k=1}^{K}\lambda_{jk}f_{ik}+\delta_{ij},\qquad \mathbf G_e=\boldsymbol\Lambda\boldsymbol\Lambda'+\boldsymbol\Psi.$$

It is a multiplicative latent-variable model. $\lambda_{jk}$ is a latent property of the environment, $f_{ik}$ the line's sensitivity to it, and $\delta_{ij}$ lack of fit. If the first factor has loadings of one sign it captures scale-type variation, and further factors capture crossover.

Smith and Cullis (2018, Euphytica 214:143) derive selection criteria from it. Overall performance is the first factor score times its mean loading. Instability is the root mean square of what the remaining factors add across environments.

```python
import numpy as np

rng = np.random.default_rng(0)

def anova_two_way(Y):
    """Variance components from a complete line x environment table of single observations."""
    n, J = Y.shape; gm = Y.mean(); gi, ej = Y.mean(1), Y.mean(0)
    ms_g = J * ((gi - gm)**2).sum() / (n - 1); r = Y - gi[:, None] - ej + gm
    ms_r = (r**2).sum() / ((n - 1) * (J - 1))
    return {"V_G": (ms_g - ms_r) / J, "V_GE+V_e": ms_r, "V_E": ej.var(ddof=1) - ms_r / n}

def finlay_wilkinson(Y):
    """Regress each line on the environment mean; returns slope and residual variance per line."""
    ej = Y.mean(0) - Y.mean(); b = (Y - Y.mean(1, keepdims=True)) @ ej / (ej @ ej)
    res = Y - Y.mean(1, keepdims=True) - np.outer(b, ej); return b, (res**2).sum(1) / (Y.shape[1] - 2)

def factor_analytic(Y, k, n_iter=2000):
    """EM for Cov(lines' values across environments) = Lam Lam' + diag(Psi); rows of Y are lines."""
    Yc = Y - Y.mean(0); n, J = Yc.shape; S = Yc.T @ Yc / n
    w, U = np.linalg.eigh(S); Lam = U[:, -k:] * np.sqrt(w[-k:]); Psi = np.diag(S) - (Lam**2).sum(1) + 1e-3
    for _ in range(n_iter):
        B = np.linalg.solve(Lam @ Lam.T + np.diag(Psi), Lam)                   # J x k regression of factors on data
        Ezz = np.eye(k) - Lam.T @ B + B.T @ S @ B
        Lam = S @ B @ np.linalg.inv(Ezz); Psi = np.maximum(np.diag(S - Lam @ B.T @ S), 1e-4)
    F = Yc @ np.linalg.solve(Lam @ Lam.T + np.diag(Psi), Lam)
    R = np.linalg.svd(Lam, full_matrices=False)[2].T               # principal-axis rotation
    Lam, F = Lam @ R, F @ R; sg = np.sign(Lam.mean(0)); return Lam * sg, F * sg, Psi


n, J = 200, 16
lam = np.column_stack([rng.uniform(0.5, 1.3, J), rng.normal(0, 0.7, J)]); f = rng.normal(size=(n, 2))
env = rng.normal(8, 3, J); Y = env + f @ lam.T + rng.normal(0, 0.9, (n, J))
print({k: round(float(v), 2) for k, v in anova_two_way(Y).items()})
b, s2 = finlay_wilkinson(Y); print("Finlay-Wilkinson slopes: mean %.2f, sd %.2f" % (b.mean(), b.std()))
Lam, F, Psi = factor_analytic(Y, 2)
C = Lam @ Lam.T; Ge = C + np.diag(Psi)
share = (Lam**2).sum(0) / np.trace(Ge); print("variance share of factors 1, 2: %.2f %.2f" % tuple(share))
rg = C / np.sqrt(np.outer(np.diag(C), np.diag(C))); off = rg[np.triu_indices(J, 1)]
print("common-factor genetic correlation between environments: min %.2f, median %.2f, max %.2f" % (off.min(), np.median(off), off.max()))
op = F[:, 0] * Lam[:, 0].mean(); rmsd = np.sqrt(((F[:, 1:] @ Lam[:, 1:].T)**2).mean(1))   # overall performance, instability
print("correlation of overall performance with the true mean across environments: %.2f" % np.corrcoef(op, (f @ lam.T).mean(1))[0, 1])
```
```text
{'V_G': 0.82, 'V_GE+V_e': 1.17, 'V_E': 7.35}
Finlay-Wilkinson slopes: mean 1.00, sd 0.09
variance share of factors 1, 2: 0.47 0.14
common-factor genetic correlation between environments: min -0.31, median 0.86, max 1.00
correlation of overall performance with the true mean across environments: 0.97
```

The code uses EM on a complete table to expose the algebra. Finlay-Wilkinson slopes carry almost no information here because the interaction in the simulation does not follow the environment mean. The FA fit finds environments whose genetic correlation is negative, which a variance component $V_{GE}$ averages away. Field data are unbalanced and spatially correlated, so production fits put both genetic and spatial structure in one REML analysis:

```r
library(asreml)
fit <- asreml(fixed    = yield ~ env,
              random   = ~ fa(env, 2):vm(id, Ginv) + env:block,
              residual = ~ dsum(~ ar1(row):ar1(col) | env),   # autoregressive rows and columns in each trial
              data     = met)
summary(fit)$varcomp
```

`Ginv` is the inverse genomic matrix with row names matching `id`. The Kronecker covariance $\mathbf G_e\otimes\mathbf G$ shares information both between relatives and between environments. A dense FA fit scales poorly past a few dozen environments; MegaLMM (Runcie et al. 2021, Genome Biol 22:213) uses a Bayesian factor model to handle thousands of traits or trials.

### Reaction norms and covariance kernels

A reaction norm is a genotype's phenotype as a function of an environmental variable. With $q$ covariates $\mathbf w_j$ measured in environment $j$, line-specific linear responses $g_{ij}=g_i+\mathbf w_j'\mathbf b_i$, and SNP effects behind every slope, the covariance between any two records follows directly (Jarquín et al. 2014, Theor Appl Genet 127:595):

$$\mathrm{Cov}(g_{ij},g_{i'j'})=\sigma_g^2\,G_{ii'}+\sigma_{gw}^2\,G_{ii'}\Omega_{jj'}+\sigma_{ge}^2\,G_{ii'}\mathbb 1[j=j'],\qquad \boldsymbol\Omega=\mathbf{WW}'/q.$$

The interaction kernel is the Hadamard product of a genomic and an environmental similarity. Two records inform one another if the lines are related and the environments are alike. The third term absorbs interaction that the covariates do not describe. Omitting it forces that variance into $\sigma_{gw}^2$ and overstates what the covariates do.

Covariates enable the one prediction that latent factors cannot make. An FA loading exists only for an observed environment, while $\Omega_{jj'}$ can be computed for a future one from its forecast or historical weather. Tolhurst et al. (2022, Theor Appl Genet 135:3393) combine them: known covariates and latent factors in the same model, fitted to 72 cotton trials in 24 environments with 208 genotypes. Measured covariates explained 34.4% of genetic variance, latent factors a further 40.5%, and accuracy for the following year's environments was 0.06 to 0.24 above that of conventional random regressions.

## Four prediction problems

| Scheme | Line | Environment | Breeding use |
|---|---|---|---|
| CV2 | tested elsewhere | tested with other lines | filling a sparse trial |
| CV1 | untested | tested | ranking new crosses for current sites |
| CV0 | tested | untested | advancing lines to next season |
| CV00 | untested | untested | new lines, next season |

The simulation gives interaction a variance of 1.5 times the main effect. 60% of it responds linearly to three of twelve measured covariates, and the rest is specific to each environment. 30% of line-by-environment cells are observed. Variance components are set to their true values so that differences reflect information, not estimation error.

```python
rng = np.random.default_rng(4)

def simulate_met(n_line, n_env, rng, v_g=1.0, v_gw=0.9, v_gr=0.6, v_env=10.0, q=12, relevant=3, m=800):
    """Genetic value of line i in environment j = main effect + sum_k slope_ik * w_jk + residual interaction."""
    p = rng.beta(1, 1, m).clip(0.05, 0.95); fam = rng.integers(0, 15, n_line)
    par = rng.random((15, 2, m)) < p; pick = rng.random((n_line, m)) < 0.5
    X = 2.0 * np.where(pick, par[fam, 0], par[fam, 1]); Z = X - X.mean(0); Z /= np.sqrt((Z**2).sum() / n_line)
    scaled = lambda M, v: (M - M.mean(0)) * np.sqrt(v / (M - M.mean(0)).var())
    W = rng.normal(size=(n_env, q))                                           # standardised environmental covariates
    main = scaled(Z @ rng.normal(size=(m, 1)), v_g)
    slopes = Z @ rng.normal(size=(m, relevant))
    gw = slopes @ W[:, :relevant].T; gw = (gw - gw.mean(0)) * np.sqrt(v_gw / (gw - gw.mean(0)).var())
    gr = scaled(Z @ rng.normal(size=(m, n_env)), v_gr)                         # not explained by any covariate
    return Z @ Z.T, W, main + gw + gr, rng.normal(0, np.sqrt(v_env), n_env)

def reaction_norm_blup(G, W, line, env, y, L, E, var, use_cov=True):
    """Within-environment genetic values for (L, E) from y = env mean + g + g:w + g:env + e."""
    v_g, v_gw, v_gr, v_e = var; Om = W @ W.T / W.shape[1]
    def cov(l1, e1, l2, e2):
        g = G[np.ix_(l1, l2)]; same = e1[:, None] == e2
        return g * (v_g + (v_gw * Om[np.ix_(e1, e2)] if use_cov else v_gw * same) + v_gr * same)
    V = cov(line, env, line, env) + v_e * np.eye(len(y))
    ue, idx = np.unique(env, return_inverse=True); D = np.eye(len(ue))[idx]    # fixed environment means
    ViD = np.linalg.solve(V, D); b = np.linalg.solve(D.T @ ViD, ViD.T @ y)
    return cov(L, E, line, env) @ np.linalg.solve(V, y - D @ b)

def within_env_r(pred, truth, env):
    return np.mean([np.corrcoef(pred[env == e], truth[env == e])[0, 1] for e in np.unique(env)])

var = (1.0, 0.9, 0.6, 2.0); n_line, new_l, new_e = 120, 24, 10
print("training envs | with covariates: CV2  CV1  CV0  CV00 | without: CV2  CV1  CV0  CV00")
for n_env in (10, 30, 90):
    rows = []
    for rep in range(8):
        G, W, g, mu = simulate_met(n_line, n_env + new_e, rng)
        l, e = np.meshgrid(np.arange(n_line), np.arange(n_env + new_e), indexing="ij"); l, e = l.ravel(), e.ravel()
        old = (l >= new_l) & (e < n_env); tested = old & (rng.random(l.size) < 0.3)      # sparse testing, 30% of cells
        y = mu[e] + g[l, e] + rng.normal(0, np.sqrt(var[3]), l.size)
        sets = [old & ~tested, (l < new_l) & (e < n_env), (l >= new_l) & (e >= n_env), (l < new_l) & (e >= n_env)]
        row = []
        for uc in (True, False):
            for s in sets:
                p = reaction_norm_blup(G, W, l[tested], e[tested], y[tested], l[s], e[s], var, uc)
                row.append(within_env_r(p, g[l[s], e[s]], e[s]))
        rows.append(row)
    m = np.mean(rows, 0)
    print(f"{n_env:13d} |                  " + "  ".join(f"{v:.2f}" for v in m[:4]) + " |          " + "  ".join(f"{v:.2f}" for v in m[4:]))
print("ceiling for a perfect main effect in a new environment: %.2f" % np.sqrt(1.0 / 2.5))
```
```text
training envs | with covariates: CV2  CV1  CV0  CV00 | without: CV2  CV1  CV0  CV00
           10 |                  0.59  0.44  0.53  0.34 |          0.57  0.43  0.51  0.32
           30 |                  0.68  0.45  0.65  0.40 |          0.64  0.42  0.59  0.32
           90 |                  0.76  0.54  0.74  0.50 |          0.69  0.50  0.62  0.41
ceiling for a perfect main effect in a new environment: 0.63
```

The number of environments decides whether covariates help. At 10 they add 0.02 in CV0, because twelve covariates cannot be resolved with ten points even though thousands of plots were grown. At 90 they add 0.12 and carry CV0 past 0.63, the correlation that a perfectly known main effect would achieve in a new environment. The sample size for learning environmental response is the number of environments. CV00 remains the hardest at every size, and CV1 is limited by genomic relationship to the tested lines.

### Field evidence

Real covariates are worse than simulated ones, and results are correspondingly modest.

- Rogers and Holland (2022, G3 12:jkab440) found that GxE terms did not improve prediction for untested environments in G2F maize, and improved it by 2.7% when cells were masked at random. The similarity of the target environment to the training environments affected accuracy strongly, and genetic similarity did not.
- Hu, Rincent and Runcie (2025, Genetics 229:iyae171) applied MegaLMM with environmental priors to 4,402 G2F hybrids in 302 experiments. Correlations for new trials, states and testers were mostly significantly above GBLUP. For new genotypes in a new year they fell to 0.080 to 0.264, with no significant advantage for grain yield or plant height. The identity of the tester parent was more useful than weather, and the authors suggest that hundreds of experiments are needed for reliable GxE in new environments.
- In winter wheat, 3,196 lines in 33 environments gave 0.50 for yield in CV2, 0.41 in CV1 and at most 0.20 for any trait in CV00 (bioRxiv 10.64898/2026.05.05.722758).
- Potze et al. (2025) trained a sparse neural network on more than 100,000 G2F interaction records. The correlation of predicted and observed interaction in new environments was about 0.07, the same as a GxE BLUP, against a ceiling near 0.51 set by plot error. They attribute this to there being only 217 unique environments.

The G2F 2022 competition is the largest open test. Teams trained on 2014 to 2021 and predicted yield in 2022, when only 8% of hybrids had been tested before (Washburn et al. 2025, Genetics 229:iyae195). 128 teams took part and 30 submitted final entries. The winner had an RMSE of 2.329 Mg/ha and a mean within-environment correlation of 0.357, and the top ten lay within 0.215 Mg/ha. Among 27 teams that described their methods, 63% used classical machine learning, 52% linear or BLUP models and 33% deep learning, and the organisers conclude that no single strategy was greatly superior. Averages of several models did well, and extreme environments were predicted worst.

## Envirotyping

### From weather to covariates

Envirotyping characterises environments quantitatively: soil texture and water capacity, daily weather, management, and quantities simulated from these. Calendar-month averages are poor covariates because the same date falls at different developmental stages in different trials. Plants develop approximately in proportion to accumulated temperature above a base, so windows are defined in thermal time, in growing degree days (GDD).

```python
def covariates(tmin, tmax, rad, rain, t_base=8.0, t_cap=30.0, stages=(0, 350, 750, 1150, 1700)):
    """Aggregate daily weather from sowing into thermal-time windows; stages are cumulative degree days."""
    tt = (np.minimum(tmax, t_cap) + np.maximum(np.minimum(tmin, t_cap), t_base)) / 2 - t_base
    gdd = np.cumsum(np.maximum(tt, 0)); out = {}
    vpd = 0.6108 * (np.exp(17.27 * tmax / (tmax + 237.3)) - np.exp(17.27 * tmin / (tmin + 237.3))) / 2   # kPa, dewpoint = tmin
    for k, (lo, hi) in enumerate(zip(stages[:-1], stages[1:])):
        d = (gdd > lo) & (gdd <= hi)
        out |= {f"S{k}_days": d.sum(), f"S{k}_ptq": rad[d].sum() / tt[d].sum(), f"S{k}_heat_days": (tmax[d] > 32).sum(),
                f"S{k}_rain": rain[d].sum(), f"S{k}_vpd": vpd[d].mean()}
    return out

day = np.arange(150); warm = 4.0 * np.sin(np.pi * day / 150)
for site, shift in (("cool", -2.0), ("hot", 4.0)):
    tmax = 25 + shift + warm + rng.normal(0, 3, 150); tmin = tmax - rng.uniform(8, 14, 150)
    c = covariates(tmin, tmax, rng.gamma(9, 2.2, 150), rng.binomial(1, 0.3, 150) * rng.gamma(1.2, 9, 150))
    print(site, {k: round(float(v), 1) for k, v in c.items() if k[:2] == "S2"})
```
```text
cool {'S2_days': 29.0, 'S2_ptq': 1.5, 'S2_heat_days': 2.0, 'S2_rain': 98.9, 'S2_vpd': 0.8}
hot {'S2_days': 22.0, 'S2_ptq': 1.2, 'S2_heat_days': 16.0, 'S2_rain': 91.3, 'S2_vpd': 1.2}
```

The third stage, around flowering, lasts 29 days at the cool site and 22 at the hot one, with 2 and 16 days above 32 °C. The photothermal quotient (radiation per degree of development, `ptq`) falls with the shorter window and is related to kernel number in cereals. Vapour pressure deficit (`vpd`) tracks atmospheric water demand.

Data sources that need no instruments on site are NASA POWER (daily meteorology on a grid of about half a degree, with radiation at one degree), ERA5-Land reanalysis at about 9 km, and SoilGrids at 250 m. The R package EnvRtype (Costa-Neto et al. 2021, G3 11:jkab040) downloads POWER data, computes stage-wise covariates and builds $\boldsymbol\Omega$. Gridded weather smooths local rainfall, the variable that matters most in rainfed trials, and irrigation or sowing density are missing unless the trial metadata carry them.

### Crop models as feature extractors

A process-based crop model such as APSIM or DSSAT integrates weather, soil and phenology into daily water supply and demand. The simulated stress index at flowering is a better covariate than raw rainfall because it accounts for stored soil water and the crop stage. Running the model over several decades of historical weather at each site also gives the frequency of each stress pattern, and hence weights for the TPE: a trial year of a rare type should count little in selection. A second use makes genotype-specific parameters of the crop model the genetic traits, predicts those from markers, and lets the simulator generate GxE for yield (Technow et al. 2015, PLoS ONE 10:e0130855). Interaction then arises from non-linear integration of parameters that have none. The approach depends on parameters being identifiable from yield and a few intermediate traits.

### Reducing dimension

With $J$ environments, at most $J-1$ covariate dimensions can be distinguished, and stage-by-variable combinations soon exceed that. Options are a kernel over all covariates (as in $\boldsymbol\Omega$, equal weight to each), covariates selected by an environment-wide association with FA loadings, or a search for one stage window whose mean temperature or day length best explains environment means, as in CERIS (Li et al. 2018, PNAS 115:6679). A window search over hundreds of candidates with 10 environments has the multiplicity problem of any genome scan at a sample size of 10. It has to be validated on held-out environments, never on held-out lines from the same environments.

## Predicting environments never sampled

### Which part of the prediction is wrong

The prediction for a new environment has three components with different difficulty: the environment mean, genetic main effects, and interaction. They should be scored separately.

- RMSE is dominated by the mean. A weather model that forecasts site yield well will win on RMSE with a poor ranking of hybrids. In the comparison of Potze et al. their network had an RMSE of 2.41 against 2.91 for a GxE BLUP, with an identical genetic accuracy of 0.38. The gain lay in the environmental part.
- Pooled correlation is likewise dominated by environment means; Lv et al. (2026, bioRxiv 10.64898/2026.10.03.756375) assign them 94 to 95% of it in G2F entries.
- Selection depends on the within-environment ranking, reported as the mean of per-environment correlations with its standard error over environments. The 2024 G2F competition ranked teams by mean within-environment Pearson correlation (Chen et al. 2026, BMC Res Notes 19:113).

The unit of replication is the environment. Ten thousand test plots in twelve environments yield twelve correlations.

### Validation design

Leave-one-environment-out within the same years shares season effects between training and test sets, and usually shares sites and hybrids too. Leave-one-year-out is the test that corresponds to deployment, and accuracy is lower. If training environments of the same site are retained, site identity can be memorised, so sites should be held out when the question is about new locations. Observed weather for the target season may be used in a retrospective evaluation of the biology but is unavailable at sowing. A selection decision made before the season has to integrate over historical or forecast weather, and the predictive variance from that integration belongs in the result.

### Extrapolation

A linear reaction norm extrapolates linearly. Yield response to temperature rises and then falls, so environments beyond the training range are where the model is least reliable and where warming moves the target. Checks include the distance of the new $\mathbf w$ from the training cloud, using the diagonal of the conditional covariance of the environmental kernel, and a comparison with a model that has no covariates. A Gaussian kernel on $\mathbf w$ reverts to the main effect far from the data, which is the safer failure.

## Design consequences

**Sparse testing.** If the covariance model links environments and relatives, not every line needs to be grown everywhere. Splitting lines over sites, with overlap through genomic relationship and common checks, keeps the plot count fixed and raises the number of lines or environments. In the simulation above 30% of cells give a CV2 accuracy of 0.76 at 90 environments. MegaLMM's CV2 advantage in the G2F analysis vanished when sets of trials shared no lines, so some connectivity is required.

**Number of environments against replication.** Because covariate models learn from environments, a programme that means to predict new ones should prefer more sites and years with fewer plots per site, and should archive weather, soil and management for all of them. Historical trials are valuable for this purpose even with obsolete varieties, given genotypes.

**Mega-environments.** If the FA or covariate analysis finds groups of sites with high genetic correlation within groups and low correlation between them, and the grouping repeats across years, splitting the programme raises $h^2$ within each at the cost of dividing resources. The threshold is approximate: with equal heritabilities, dividing is favoured once the genetic correlation falls clearly below the ratio of accuracy with half the resources to accuracy with all of them.

**Stability as a selection target.** Low instability is not desirable by itself, since a variety that yields poorly everywhere is stable. An index of overall performance and responsiveness to favourable conditions, weighted by the frequency of environment types, expresses the preference explicitly (Ch. 114).

## Interaction in livestock and humans

Dairy evaluations handle GxE with the character-state model: the same trait in different countries is treated as different traits with genetic correlations below one, combined across national evaluations by Interbull. Elsewhere reaction norms on herd production level or temperature-humidity index are fitted by random regression. Artificial insemination spreads a sire's daughters across hundreds of herds, which gives replication across environments that plant trials pay for.

In humans the environment is not assigned, and measured exposures correlate with genotype through ancestry, family background and behaviour. Interaction appears instead as variation in polygenic-score accuracy between groups. Mostafavi et al. (2020, eLife 9:e48376) report that prediction of body mass index was about 1.4 times more accurate in the youngest quartile than in the oldest and that a score for years of schooling was about twice as accurate in the lowest as in the highest socioeconomic group. Such differences can come from differing environmental variance with constant genetic effects, which is scale interaction, and do not by themselves show that the ranking of genotypes changes. The replicated, randomised designs that separate the two in plants are not available.
