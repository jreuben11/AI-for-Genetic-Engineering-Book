# Chapter 78 - Quantification and Statistics

- [What the number is](#what-the-number-is)
- [MaxLFQ: delayed normalisation and pairwise ratios](#maxlfq-delayed-normalisation-and-pairwise-ratios)
- [Ratio compression in isobaric labelling](#ratio-compression-in-isobaric-labelling)
- [Missing values and why imputation defaults are wrong](#missing-values-and-why-imputation-defaults-are-wrong)
- [Normalisation](#normalisation)
- [Testing](#testing)
- [Plasma proteomics at cohort scale](#plasma-proteomics-at-cohort-scale)
- [Batch effects, and why biomarkers do not replicate](#batch-effects-and-why-biomarkers-do-not-replicate)

A mass spectrometer does not measure protein abundance. It measures ion current at a mass-to-charge ratio over a retention-time window, for whichever peptides happened to be selected for fragmentation or fell inside an isolation window, after a sample-preparation process that destroys the protein and recovers a sequence-dependent fraction of its peptides. Every number downstream is an inference built on that measurement, and the inference carries three structural problems that no amount of instrument performance removes: the signal is not comparable across peptides, the missing values are not missing at random, and the technical variation is confounded with how the experiment was laid out.

## What the number is

Ionisation efficiency varies by orders of magnitude between peptides of the same protein. Two peptides from one protein in one sample routinely differ hundredfold in MS1 signal, which means that absolute intensity is uninformative about absolute abundance, while the *ratio* of the same peptide's signal between two samples is informative. Quantification therefore works on ratios, and every method below is a way of combining peptide ratios into a protein-level quantity.

**Label-free, MS1-based.** The extracted ion chromatogram (XIC) of a precursor is the MS1 signal at its *m/z*, integrated over its elution profile. The XIC area, summed over charge states and isotope peaks, is the primary measurement. Precursor identity comes from a fragmentation event in the same or another run; transferring an identification across runs by aligned retention time and accurate mass ("match between runs") raises coverage and also raises the false-transfer rate, which is a quantification error that looks like a biological one.

**Spectral counting.** The number of MS2 spectra assigned to a protein is a crude but monotone function of abundance, with a floor (zero counts are uninformative) and a ceiling (acquisition saturates). It has been superseded for differential analysis but survives in normalised forms such as NSAF.

**Within-sample estimates.** iBAQ divides summed peptide intensity by the number of theoretically observable tryptic peptides, and Top3 averages the three most intense peptides, both aiming at relative molar abundance *within* a sample. These are the quantities that produce "copies per cell" figures, and they inherit the ionisation-efficiency problem directly; their rank correlation with absolute abundance is good, their individual values are not.

**Isobaric labelling.** TMT and iTRAQ tag peptides from different samples with reagents of identical total mass but different isotope distribution between a reporter group and a balance group. Labelled peptides co-elute and co-isolate as one precursor; fragmentation releases reporter ions at distinct low masses whose relative intensities give the relative abundance across channels. Multiplexing (up to 18 channels with TMTpro) collapses run-to-run variation and missing values, at the price described below.

**SILAC.** Metabolic incorporation of heavy-isotope lysine and arginine during cell culture means the samples are mixed before lysis, so every subsequent step affects all channels equally. It is the most accurate relative quantification available and the least applicable: it requires culturable, dividing cells and near-complete label incorporation, ruling out tissue, plasma and most clinical material.

DIA quantification (Ch. 76) uses fragment-level rather than precursor-level areas and is analysed with the same statistical machinery.

## MaxLFQ: delayed normalisation and pairwise ratios

Summing peptide intensities per protein fails whenever the set of observed peptides differs between samples, because the sum then compares different peptide sets. MaxLFQ solves this by never comparing anything but the same peptide in two samples (Cox et al., *Mol. Cell. Proteomics* 13:2513–2526, 2014). Its three parts:

1. **Delayed normalisation.** Intensities are summed across fractions with per-run normalisation factors left as free variables, then the factors are chosen to minimise the summed squared log fold changes of all peptides across all samples, by Levenberg–Marquardt optimisation. No spike-in standards and no housekeeping proteins are needed. The assumption is that a majority of peptides change minimally between samples.
2. **Pairwise protein ratios.** For each protein and each pair of samples, only peptides observed in *both* contribute, and the protein's pairwise ratio is the **median** of those peptide ratios, which bounds the influence of a single misquantified peptide. A minimum number of shared peptide ratios is required, two by default.
3. **Least-squares profile reconstruction.** The pairwise ratios overdetermine the abundance profile, which is recovered by least squares and then rescaled so the total across samples matches the summed raw peptide intensity.

On a HeLa/*E. coli* mixture at 1:1 against 3:1, MaxLFQ gave the narrowest ratio distributions of the methods compared and recovered the threefold change best; a Welch-corrected *t*-test on its output recalled 72% of *E. coli* proteins at 98% precision and 88% at 95% precision. Across two orders of magnitude of UPS1/UPS2 spike-in, its ratios tracked the expected values with increasing scatter but no systematic bias.

```python
import numpy as np


def simulate_lfq(n_prot=300, n_samp=6, rng=None, true_lfc=1.0, n_changed=60):
    """Peptide log2 intensities with per-run loading offsets and a true effect."""
    rng = rng or np.random.default_rng(0)
    load = rng.normal(0.0, 0.35, n_samp)
    group = np.array([0] * (n_samp // 2) + [1] * (n_samp - n_samp // 2))
    abund = rng.normal(22.0, 2.5, n_prot)
    effect = np.zeros(n_prot)
    effect[:n_changed // 2] = true_lfc                 # balanced up and down
    effect[n_changed // 2:n_changed] = -true_lfc
    peptides = []
    for i in range(n_prot):
        offs = rng.normal(0.0, 1.2, rng.integers(3, 10))   # ionisation efficiency
        X = (abund[i] + offs[:, None] + effect[i] * group[None, :]
             + load[None, :] + rng.normal(0.0, 0.25, (offs.size, n_samp)))
        peptides.append(X)
    return peptides, group, effect, load


def censor(X, limit, rng, p_mcar=0.02):
    obs = X.copy()
    obs[X < limit] = np.nan                      # MNAR: below the detection limit
    obs[rng.random(X.shape) < p_mcar] = np.nan   # MCAR: sporadic loss
    return obs


def delayed_normalisation(peptide_sets):
    """Per-run offsets minimising the summed squared log2 fold changes of all
    peptides across all sample pairs. No standards, no housekeeping proteins."""
    n = peptide_sets[0].shape[1]
    A, b = [], []
    for X in peptide_sets:
        for p in X:
            obs = np.flatnonzero(np.isfinite(p))
            for a in range(len(obs)):
                for c in range(a + 1, len(obs)):
                    i, j = obs[a], obs[c]
                    row = np.zeros(n)
                    row[i], row[j] = 1.0, -1.0
                    A.append(row)
                    b.append(p[i] - p[j])
    A.append(np.ones(n))                          # fix the mean offset at zero
    b.append(0.0)
    fac, *_ = np.linalg.lstsq(np.vstack(A), np.array(b), rcond=None)
    return fac


def maxlfq_profile(pep_log2, min_ratios=2):
    """Pairwise median peptide ratios, then a least-squares abundance profile."""
    n = pep_log2.shape[1]
    rows, rhs, wts = [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            both = np.isfinite(pep_log2[:, i]) & np.isfinite(pep_log2[:, j])
            if both.sum() < min_ratios:
                continue
            row = np.zeros(n)
            row[i], row[j] = 1.0, -1.0
            rows.append(row)
            rhs.append(np.median(pep_log2[both, i] - pep_log2[both, j]))
            wts.append(both.sum())
    if not rows:
        return np.full(n, np.nan)
    A = np.vstack(rows + [np.ones(n)])
    w = np.sqrt(np.array(wts + [len(rows)], float))
    profile, *_ = np.linalg.lstsq(A * w[:, None],
                                  np.array(rhs + [0.0]) * w, rcond=None)
    total = np.nansum(2.0 ** pep_log2, axis=0)
    if (total > 0).all():
        profile += np.log2(total.sum()) - np.log2((2.0 ** profile).sum())
    return profile


def summed_profile(pep_log2):
    total = np.nansum(2.0 ** pep_log2, axis=0)
    return np.where(total > 0, np.log2(np.maximum(total, 1e-30)), np.nan)


rng = np.random.default_rng(1)
peptides, group, effect, load = simulate_lfq(rng=rng)
observed = [censor(X, 19.5, rng) for X in peptides]

fac = delayed_normalisation(observed)
print('load offsets  true:', np.round(load - load.mean(), 3))
print('             fitted:', np.round(fac, 3))
norm = [X - fac[None, :] for X in observed]


def fold_change(profiles):
    M = np.vstack(profiles)
    return M[:, group == 1].mean(1) - M[:, group == 0].mean(1)


for name, fn in (('MaxLFQ-style', maxlfq_profile),
                 ('summed intensity', summed_profile)):
    est = fold_change([fn(X) for X in norm])
    ch, un = est[effect != 0], est[effect == 0]
    print(f'{name:17s} |changed| {np.nanmedian(np.abs(ch)):.3f} (true 1.000)  '
          f'unchanged {np.nanmedian(un):+.3f}  sd {np.nanstd(un):.3f}')

# The normalisation assumes most peptides change little. Break it: make every
# changed protein go up, so the fitted offsets absorb part of the real effect.
eff_up = np.where(effect < 0, 1.0, effect)
peps_up = [X + (eff_up[i] - effect[i]) * group[None, :]
           for i, X in enumerate(peptides)]
obs_up = [censor(X, 19.5, np.random.default_rng(2)) for X in peps_up]
fac_up = delayed_normalisation(obs_up)
est_up = fold_change([maxlfq_profile(X - fac_up[None, :]) for X in obs_up])
print(f'one-sided change: unchanged median {np.nanmedian(est_up[eff_up == 0]):+.3f} '
      f'(should be 0.000), changed {np.nanmedian(est_up[eff_up > 0]):+.3f}')
```

The run recovers the per-run loading offsets to within about 0.03 log2 units and halves the spread of the unchanged proteins relative to naive summed intensity, which is MaxLFQ's actual advantage: precision rather than accuracy. The final block is the assumption failing. When every regulated protein moves in the same direction — a secretome, an enrichment experiment, a proteasome-inhibitor time course, anything where the sample composition genuinely shifts — the least-squares normalisation absorbs part of the biology into the loading factors and biases the unchanged proteins in the opposite direction, here by about 0.2 log2 units. Spike-in standards or an external total-protein measurement are the only fixes; no internal normalisation can distinguish a global shift from a loading difference.

## Ratio compression in isobaric labelling

Isobaric quantification has one dominant systematic error. The precursor isolation window is wide enough (typically 0.4–2 Th) to admit co-eluting peptides of similar *m/z*; those contaminants are co-isolated and co-fragmented, and their reporter ions add to the target's channels. Since most contaminants come from proteins that do not change, the added signal is approximately equal across channels and drags every ratio toward 1:1. The effect is called ratio compression or ratio distortion, and it is multiplicative in the fraction of co-isolated signal.

The size is large. In a two-proteome design where yeast peptides were spiked at known ratios into a constant human background, MS2-based quantification compressed an expected 10:1 ratio by a median factor of 3.2 and an expected 4:1 by 2.2 (Ting et al., *Nat. Methods* 8:937–940, 2011). The fix is to separate identification from quantification across scan stages: MS2 by CID identifies the peptide, the most intense MS2 fragment is isolated, and HCD of that fragment produces an MS3 spectrum in which the reporter ions are measured. Because the selected fragment is specific to the target peptide, contaminant reporter signal is largely excluded. With MS3, median measured ratios were 10.5 with human-peptide interference present and 11.7 without (expected 10), and 4.4 and 4.7 for the expected 4:1. Synchronous precursor selection (SPS-MS3) co-isolates up to ten MS2 fragments to recover the sensitivity that single-fragment MS3 loses.

The practical consequences: report the *isolation interference* or *precursor purity* per PSM and filter on it; expect compressed fold changes from MS2-based TMT and do not compare them quantitatively with LFQ or SILAC fold changes; and remember that compression attenuates effects toward the null, so it costs power rather than producing false positives.

## Missing values and why imputation defaults are wrong

Classify the mechanism before choosing a method.

- **MCAR** — missing completely at random: the probability of missingness is independent of the value and of everything else. Sporadic acquisition failures and chromatographic dropouts.
- **MAR** — missing at random: missingness depends on observed variables but not on the unobserved value itself. A run that failed quality control; a batch processed with a different column.
- **MNAR** — missing not at random: missingness depends on the value. In bottom-up proteomics the dominant mechanism, because a peptide below the instrument's detection limit produces no signal, so missingness is *left-censoring* at an abundance threshold.

The mechanisms coexist, in proportions that depend on acquisition mode: DDA adds a stochastic precursor-selection layer on top of censoring, while DIA and isobaric multiplexing reduce it. Lazar et al. therefore parameterise the MNAR fraction rather than fixing it, sweeping it from 0% to 100% at missing rates from 2% to 52% (Lazar et al., *J. Proteome Res.* 15:1116–1125, 2016).

Their conclusions are not the ones usually cited. Averaged over all their scenarios, the MCAR/MAR-devoted methods (kNN, SVDimpute, maximum likelihood) outperform the MNAR-devoted ones (MinDet, MinProb), so when the mechanism is unknown they recommend an MCAR/MAR method; the MNAR-devoted methods win once roughly 70% or more of missing values are MNAR. They also recommend imputing at the peptide level rather than the protein level, because protein-level aggregation performs an implicit mean imputation of its own.

What makes mean and kNN imputation dangerous is not average accuracy but *directional* bias on exactly the proteins an experiment is looking for. A protein that is genuinely absent in one condition is censored there; filling that cell with the row mean, or with values borrowed from co-abundant proteins, replaces a true low value with a high one, and the estimated fold change collapses toward zero.

```python
import numpy as np


def simulate_protein_matrix(n_prot=800, n_samp=8, lfc=1.5, frac_changed=0.25,
                            rng=None, noise=0.3):
    rng = rng or np.random.default_rng(0)
    group = np.array([0] * (n_samp // 2) + [1] * (n_samp // 2))
    base = rng.normal(21.0, 2.0, n_prot)
    effect = np.zeros(n_prot)
    k = int(frac_changed * n_prot)
    effect[:k // 2], effect[k // 2:k] = lfc, -lfc
    X = (base[:, None] + effect[:, None] * group[None, :]
         + rng.normal(0, noise, (n_prot, n_samp)))
    return X, group, effect


def censor_left(X, q=0.25, p_mcar=0.01, rng=None):
    rng = rng or np.random.default_rng(1)
    limit = np.quantile(X, q)
    obs = X.copy()
    obs[X < limit] = np.nan
    obs[rng.random(X.shape) < p_mcar] = np.nan
    return obs, limit


def impute_mean(X):
    """Row mean - an MCAR-devoted method, and the field's most common default."""
    out, fin = X.copy(), np.isfinite(X)
    glob = X[fin].mean()
    row_sum, row_n = np.where(fin, X, 0.0).sum(1), fin.sum(1)
    mu = np.where(row_n > 0, row_sum / np.maximum(row_n, 1), glob)
    i, j = np.where(~fin)
    out[i, j] = mu[i]
    return out


def impute_knn(X, k=10):
    out, fin = X.copy(), np.isfinite(X)
    for i in range(X.shape[0]):
        miss = np.flatnonzero(~fin[i])
        if miss.size == 0 or not fin[i].any():
            continue
        shared = fin & fin[i]
        n_sh = shared.sum(1)
        d = np.where(shared, (X - X[i]) ** 2, 0.0).sum(1)
        d = np.where(n_sh > 1, d / np.maximum(n_sh, 1), np.inf)
        d[i] = np.inf
        for j in miss:
            cand = np.flatnonzero(fin[:, j] & np.isfinite(d))
            nn = cand[np.argsort(d[cand])[:k]]
            out[i, j] = X[nn, j].mean() if nn.size else X[fin].mean()
    rest = ~np.isfinite(out)
    out[rest] = X[fin].mean()          # rows with no observation at all
    return out


def impute_min_prob(X, q=0.01, scale=0.3, rng=None):
    """MinProb: a stochastic draw near the low quantile of the observed data."""
    rng = rng or np.random.default_rng(2)
    obs = X[np.isfinite(X)]
    m = ~np.isfinite(X)
    out = X.copy()
    out[m] = rng.normal(np.quantile(obs, q), scale * obs.std(), m.sum())
    return out


def impute_qrilc(X, q=0.05, rng=None):
    """Per-run truncated draw below that run's own low quantile."""
    rng = rng or np.random.default_rng(3)
    out = X.copy()
    for j in range(X.shape[1]):
        col, m = X[:, j], ~np.isfinite(X[:, j])
        obs = col[np.isfinite(col)]
        thr, sd = np.quantile(obs, q), obs.std()
        out[m, j] = thr - np.abs(rng.normal(0.0, 0.3 * sd, m.sum()))
    return out


rng = np.random.default_rng(0)
X, group, effect = simulate_protein_matrix(rng=rng)
obs, limit = censor_left(X, rng=rng)
mask = ~np.isfinite(obs)
print(f'detection limit {limit:.2f} log2; {mask.mean():.1%} of values missing, '
      f'{np.mean(X[mask] < limit):.1%} of them left-censored')
affected = mask.any(1)


def lfc(M):
    return M[:, group == 1].mean(1) - M[:, group == 0].mean(1)


true_lfc = lfc(X)
for name, fn in (('mean', impute_mean), ('kNN', impute_knn),
                 ('MinProb', impute_min_prob), ('QRILC', impute_qrilc)):
    F = fn(obs.copy())
    e = F[mask] - X[mask]
    d = lfc(F) - true_lfc
    down = affected & (effect < 0)
    print(f'  {name:8s} imputed-value bias {e.mean():+5.2f}  '
          f'RMSE {np.sqrt((e ** 2).mean()):4.2f}  '
          f'log2FC shrinkage, censored down-regulated {np.median(d[down]):+.3f}')
```

With about a quarter of values censored, mean imputation places the missing values 2.79 log2 units too high and shrinks the fold change of censored down-regulated proteins by 1.43 of the true 1.5 — the effect is all but erased. kNN is marginally worse, because the neighbours it borrows from are also above the detection limit. The left-censored methods halve both errors. None of them is unbiased, because a single observation cannot recover a value the instrument never saw.

The better answer is not a better imputation method but a model that treats missingness as data. MSstats fits a linear mixed model to feature-level intensities with run and feature effects, and treats intensities below the detection limit as censored observations under a survival-analysis formulation rather than filling them in ad hoc (Choi et al., *Bioinformatics* 30:2524–2526, 2014). MSqRobSum fits, per protein, a robust M-estimation regression of log2 peptide intensities on sample and peptide effects — so a peptide that ionises badly is corrected for rather than averaged in, and an outlying peptide is down-weighted rather than allowed to set the median — then tests the sample-level coefficients with robust ridge regression and limma's empirical Bayes variance estimate (Sticker et al., *Mol. Cell. Proteomics* 19:1209–1219, 2020; the `msqrob2` package, with `msqrob2TMT` for labelled designs). On an *E. coli*-in-human spike-in benchmark it outperformed summarisation-based pipelines, and the authors' criticism of MaxLFQ is precisely that heuristic pairwise ratios discard information and give biased fold changes and imprecise summaries when few peptides are shared between samples. Both approaches make the number of observations per protein an explicit part of the uncertainty instead of hiding it behind an imputed matrix. When imputation is unavoidable — a downstream method that cannot accept missing values, such as PCA or most clustering — impute at the peptide level, use a left-censored model, report the fraction imputed per protein, and never report a fold change for a protein whose evidence in one group is entirely imputed.

## Normalisation

Four families, in increasing order of what they assume.

- **Median or mean centring** subtracts a per-run location statistic. Assumes equal loading and that the bulk of the distribution is unchanged. Robust, weakest, usually sufficient.
- **Quantile normalisation** forces every run's intensity distribution to a common reference. Assumes the *shape* of the distribution is identical across runs, which fails when the samples genuinely differ in complexity — plasma against tissue, or depleted against undepleted plasma.
- **Variance-stabilising normalisation (VSN)** fits an arsinh transform whose parameters make variance approximately independent of mean, handling the additive-plus-multiplicative noise structure that log transformation handles only at high intensity (Huber et al., *Bioinformatics* 18:S96–S104, 2002). Useful precisely where the log transform misbehaves: near the detection limit.
- **Cyclic loess** regresses each pair of runs' log ratios against their average intensity and removes the fitted trend, correcting intensity-dependent bias that a single location shift cannot. Assumes the ratio–intensity trend is technical.

The decision rule is about intensity dependence. Plot log ratio against average log intensity (an MA plot) for every pair of runs; a flat cloud means median centring suffices, a trend means loess or VSN, and a trend that differs by group means the "technical" correction will remove biology.

## Testing

With three to six replicates per group, the per-protein variance estimate has three or four degrees of freedom and is therefore terrible: a protein that happens to draw a small residual variance gets a large *t* statistic and ranks at the top. Empirical-Bayes moderation fixes this by fitting a scaled inverse chi-square prior to the distribution of residual variances across all proteins and shrinking each protein's variance toward it, which also adds the prior's degrees of freedom to the test (Smyth, *Stat. Appl. Genet. Mol. Biol.* 3:Article 3, 2004; Ritchie et al., *Nucleic Acids Res.* 43:e47, 2015).

```python
import numpy as np


def digamma(x):
    x = np.asarray(x, float).copy()
    r = np.zeros_like(x)
    while np.any(x < 6):
        m = x < 6
        r[m] -= 1.0 / x[m]
        x = np.where(m, x + 1, x)
    f = 1.0 / (x * x)
    return r + np.log(x) - 0.5 / x - f * (1 / 12 - f * (1 / 120 - f / 252))


def trigamma(x):
    x = np.asarray(x, float).copy()
    r = np.zeros_like(x)
    while np.any(x < 6):
        m = x < 6
        r[m] += 1.0 / (x[m] * x[m])
        x = np.where(m, x + 1, x)
    f = 1.0 / (x * x)
    return r + (1.0 / x) * (1 + 0.5 / x + f * (1 / 6 - f * (1 / 30 - f / 42)))


def trigamma_inverse(y, iters=60, h=1e-5):
    """Newton solve of trigamma(x) = y, as in limma's trigammaInverse."""
    x = 0.5 + 1.0 / np.asarray(y, float)
    for _ in range(iters):
        t = trigamma(x)
        dt = (trigamma(x + h) - trigamma(x - h)) / (2 * h)   # tetragamma
        step = t * (1 - t / y) / dt
        x = x + step
        if np.all(np.abs(step) < 1e-10 * np.maximum(x, 1e-8)):
            break
    return x


def moderated_t(X, group):
    """limma's empirical-Bayes moderated t: shrink each protein's residual
    variance towards a prior fitted from the whole variance distribution."""
    g0, g1 = X[:, group == 0], X[:, group == 1]
    n0, n1 = g0.shape[1], g1.shape[1]
    beta = g1.mean(1) - g0.mean(1)
    df = n0 + n1 - 2
    ss = ((g0 - g0.mean(1, keepdims=True)) ** 2).sum(1)
    ss += ((g1 - g1.mean(1, keepdims=True)) ** 2).sum(1)
    s2 = ss / df
    # moment-match log s2 against a scaled inverse chi-square prior
    z = np.log(s2) - digamma(np.array([df / 2.0]))[0] + np.log(df / 2.0)
    var_z = z.var(ddof=1) - float(trigamma(np.array([df / 2.0]))[0])
    if var_z <= 0:                              # prior has infinite d.f.
        d0, s0_2 = np.inf, float(np.exp(z.mean()))
        s_tilde2 = np.full_like(s2, s0_2)
    else:
        d0 = 2.0 * float(trigamma_inverse(np.array([var_z]))[0])
        s0_2 = float(np.exp(z.mean() + digamma(np.array([d0 / 2.0]))[0]
                            - np.log(d0 / 2.0)))
        s_tilde2 = (d0 * s0_2 + df * s2) / (d0 + df)
    se = np.sqrt(s_tilde2 * (1.0 / n0 + 1.0 / n1))
    return beta / se, beta / np.sqrt(s2 * (1.0 / n0 + 1.0 / n1)), d0, s0_2


rng = np.random.default_rng(0)
X, group, effect = simulate_protein_matrix(n_prot=2000, n_samp=6, lfc=1.0,
                                           frac_changed=0.10, noise=0.45, rng=rng)
noisy = rng.random(X.shape[0]) < 0.10        # a tenth are genuinely much noisier
X[noisy] += rng.normal(0, 1.1, (noisy.sum(), X.shape[1]))

tmod, tord, d0, s0_2 = moderated_t(X, group)
print(f'fitted prior: d0 = {d0:.1f} extra d.f., s0^2 = {s0_2:.3f} '
      f'(residual d.f. per protein = {X.shape[1] - 2})')
truth = effect != 0
for name, stat in (('ordinary t', tord), ('moderated t', tmod)):
    top = np.argsort(-np.abs(stat))[:200]
    print(f'  {name:12s} true positives in top 200: {truth[top].sum():3d} / 200  '
          f'(genuinely noisy proteins among them: {noisy[top].sum():3d})')
```

The prior contributes 7.5 extra degrees of freedom to each protein's four, and the top-200 list goes from 91 true positives to 121. The cost is visible in the same output: moderation shrinks large variances downward as well as small ones upward, so the genuinely high-variance proteins become *more* likely to appear, rising from 15 to 49 of the top 200. The assumption is a common prior variance across proteins, and it is violated in proteomics more than in microarray data, because a protein quantified from one peptide and a protein quantified from twenty have systematically different measurement variance. Variance trends fitted against mean intensity or against peptide count (limma's `trend=TRUE`, or a peptide-level model) address this directly.

Two further points of practice. Multiple testing is controlled by Benjamini–Hochberg over proteins, but the protein list itself depends on the inference step (Ch. 75), so proteins supported by shared peptides are not independent tests; report the peptide evidence alongside the *q*-value. And a paired design — the same subject before and after, or the same TMT plate carrying both conditions — removes between-subject and between-plate variance from the comparison and is almost always worth the loss of a degree of freedom.

## Plasma proteomics at cohort scale

Plasma is where proteomics meets epidemiology, and where its measurement problems become most consequential, because the output is a biomarker claim about disease.

**The dynamic range problem.** Plasma protein concentrations span roughly ten to twelve orders of magnitude, from albumin at tens of milligrams per millilitre to tissue-leakage proteins and cytokines at picograms per millilitre. A mass spectrometer's usable dynamic range within one run is four to five orders. Undepleted plasma analysed by shotgun MS therefore returns the same few hundred abundant proteins in every sample, and the clinically interesting low-abundance fraction is invisible without depletion of abundant proteins, fractionation, nanoparticle-based enrichment or targeted assays — each of which adds a sample-handling step that varies between samples.

**Affinity platforms.** Two dominate large cohorts. Olink's proximity extension assay uses pairs of antibodies carrying complementary oligonucleotides; binding to the same target brings the oligos together, and the resulting amplicon is read out by qPCR or sequencing, so specificity requires two independent epitopes. SomaScan uses SOMAmer aptamers, modified single-stranded DNA selected for binding, read out on a microarray. Both scale to thousands of analytes and tens of thousands of samples; neither measures a mass.

**They do not agree.** In 485 Fenland participants measured on both platforms, 871 unique protein targets covered by 937 reagent pairs had a median correlation of 0.38 (IQR 0.08–0.64) on normalised SomaScan data, ranging from 0.95 for leptin to −0.48 for heat shock protein beta-1 (Pietzner et al., *Nat. Commun.* 12:6822, 2021). Targets orthogonally validated by mass spectrometry or immunoassay agreed better, median 0.57 against 0.27 for the rest. Genetic effect sizes correlated at 0.41 for *cis*-pQTLs and 0.34 for *trans*-pQTLs, and of 479 region–protein associations powered to replicate, 306 (63.9%) were shared across platforms.

The causes are instructive because they are biological as much as technical. An aptamer may depend on a conserved three-dimensional epitope, so a coding variant that changes conformation changes the readout without changing abundance: for YKL-40 the cross-platform correlation rose from 0.45 overall to 0.96 in carriers of a minor allele; for *PILRA* G78R the aptamer appears to detect a soluble isoform; for GDF-15 p.H202D the authors suggest altered proteoform recognition. Low correlation also tracked aptamer binding affinity and protein features such as transmembrane domains. An affinity reagent measures *epitope availability*, which equals abundance only when the epitope is accessible in every proteoform present — and proteoform heterogeneity (Ch. 79) guarantees that it sometimes is not.

**Scale and its covariates.** The UK Biobank Pharma Proteomics Project profiled 54,219 participants on Olink Explore 3072, 2,941 analytes covering 2,923 unique proteins across eight 384-plex panels, and reported 14,287 primary pQTL associations in the discovery cohort (1,955 *cis*, 12,332 *trans*), rising to 29,420 independent fine-mapped signals (Sun et al., *Nature* 622:329–338, 2023). Read the covariate list as the specification of what has to be controlled: age, age², sex and their interactions, batch, assessment centre, genotyping array, **time between blood sampling and measurement**, and 20 genetic principal components. The study reported no global batch or plate effect — under 10% of variability attributable to batch for 100% of proteins and to plate for 99.5% — but achieved that with 8 control samples on every 96-well plate used to standardise within-plate levels, and still excluded one batch for excess variability.

## Batch effects, and why biomarkers do not replicate

A plate is a spatial object with a thermal gradient. In a 96-well targeted plasma assay, peptide yields differed systematically between edge and centre wells: average RSD across the plate was 38.7% against an acceptance criterion under 15%, with per-peptide RSDs from 27.5% to 45.0%, and mean corner-well peak area about 2.9 times the centre-well value. Infrared imaging traced it to heating gradients during reduction and digestion — outer wells reached 56.2 °C against about 48 °C inside. Heating in a thermal cycler removed the effect, and normalising to a spiked BSA surrogate peptide cut average RSD to 4.2 (Maxwell et al., *J. Am. Soc. Mass Spectrom.* 34:1065–1072, 2023). If samples are loaded onto plates in group order, that gradient is the group effect.

Pre-analytical handling produces larger and more insidious artefacts, because the contaminating proteins are themselves plausible biomarkers. Geyer et al. defined three contamination panels of about 30 proteins each and showed they behave as quantitative indices: an erythrocyte panel (HBA1, HBB, CA1, CA2) tracking cell counts at R = 0.98, a platelet panel (TLN1, MYH9, ACTN1) at R = 0.99, and a coagulation panel dominated by fibrinogen chains, which fall more than fortyfold in serum relative to plasma while platelet-associated proteins rise two- to fivefold. In a weight-loss cohort, platelet proteins varied more than 5,000-fold across samples and fibrinogens up to 20-fold; 12 of 318 measurements were flagged, and a significant group-level shift at one time point was traced to a change in blood-collection equipment (Geyer et al., *EMBO Mol. Med.* 11:e10427, 2019).

Then the figure that should govern how plasma biomarker papers are read: of 210 mass-spectrometry-based plasma biomarker studies published between 2002 and April 2018, **113 (54%) reported at least one of those contamination proteins as a biomarker candidate**; 22 (11%) reported two and 23 (11%) reported three or more. Haemoglobin, fibrinogen and platelet proteins are not biomarkers of disease in those studies. They are biomarkers of how long the tube sat before centrifugation, and they differ between cases and controls because cases and controls were collected in different clinics, on different days, by different people.

The design requirements follow directly, and none of them is statistical:

1. **Randomise sample-to-plate and sample-to-run assignment** with respect to every variable of interest and every variable that correlates with it (collection site, collection date, age, sex). Blocking by group is the single most common fatal design error.
2. **Include process replicates and bridge samples** on every plate and in every batch, so batch effects are estimable rather than inferred. In isobaric designs, a common reference channel in every plex makes plexes comparable; it costs one channel and is worth it.
3. **Compute and report the contamination indices** as covariates or exclusion criteria, not as results.
4. **Record pre-analytical metadata** — tube type, time to centrifugation, freeze–thaw count, storage duration — and test candidate markers against them before testing them against disease.
5. **Correct batch effects within the model where possible, and diagnose before correcting.** Removing a batch effect with ComBat and then testing on the corrected matrix understates residual uncertainty and inflates significance when batch is partly confounded with group; putting batch in the design matrix avoids that. Where explicit correction is needed, Čuklina et al. (*Mol. Syst. Biol.* 17:e10240, 2021) give the workflow: inject a pooled control roughly every 10–15 samples, diagnose with PCA, hierarchical clustering and principal variance component analysis on normalised data, fit and subtract a per-peptide LOESS curve for continuous signal drift before any discrete correction, adjust at peptide or fragment level rather than protein level, keep batches to at least 25 samples to avoid overcorrection, and validate with negative controls (batch clustering gone, within-batch correlation no longer exceeding between-batch) and positive controls (replicate CVs down, replicate correlations up). They specifically warn against judging a correction by whether clusters look better or by how many differentially abundant proteins it produces.
6. **Replicate in an independent cohort collected by a different protocol.** A marker that survives a protocol change has a chance of being biological.

The deeper point for anyone building models on this data (Ch. 14, Ch. 15): a classifier trained on a cohort where plate correlates with outcome will achieve excellent cross-validated performance by learning the plate, and its features will be a biologically coherent story about coagulation or erythrocyte biology. Cross-validation does not detect it. Only a held-out cohort with a different handling protocol does.
