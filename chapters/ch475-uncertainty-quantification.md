# Chapter 475 - Uncertainty Quantification

- [The decomposition](#the-decomposition)
- [Ensembles, implemented correctly](#ensembles-implemented-correctly)
- [Conformal prediction](#conformal-prediction)
- [Calibration under shift, and the remedy](#calibration-under-shift-and-the-remedy)
- [Measuring calibration](#measuring-calibration)
- [Communicating uncertainty to experimentalists](#communicating-uncertainty-to-experimentalists)
- [The standard to hold](#the-standard-to-hold)

A prediction without an uncertainty is not usable for a decision. The design loops of Part LVII consume uncertainty directly — as an exploration bonus, a conservatism penalty, or a stopping criterion — and an experimentalist deciding whether to build a design needs to know whether the prediction is worth acting on. The methods are standard; their correct implementation and their calibration on biological data are where the failures are.

## The decomposition

**Aleatoric** uncertainty is irreducible noise in the measurement: assay variance, biological variability between replicates, sequencing depth. More data does not reduce it; more *replicates of the same input* estimate it.

**Epistemic** uncertainty is the model's ignorance: what it has not seen. More data reduces it, and it is the quantity an acquisition function should target.

The distinction determines what an uncertainty estimate is for. An exploration bonus should use epistemic uncertainty, because measuring where the noise is large teaches nothing. A decision about whether a predicted improvement exceeds the assay's resolution needs aleatoric uncertainty. Conflating them produces an optimizer that repeatedly measures the noisiest region.

## Ensembles, implemented correctly

Deep ensembles are the most reliable practical method, and the most commonly implemented wrongly. The error is specific and measurable: forming an interval as μ̂ ± z·sd(member means) uses only the epistemic spread and omits the predictive-noise term. In a controlled audit on 55,603 CRISPR efficacy measurements, that recipe gave coverage **0.024 at nominal 0.90** with a mean interval width of 0.95 on a 0-100 scale whose label standard deviation is 21.8 — a number forced by arithmetic, not by the method (Ch. 423).

Implemented as their source papers specify, the same methods work. With Gaussian negative-log-likelihood heads and the mixture predictive variance of Lakshminarayanan et al. (2017), a five-member ensemble covered at **0.911**; MC-dropout with the observation-noise term of Gal and Ghahramani (2016) covered at **0.919**. Split conformal on the same predictors covered at **0.903** and, with a variance-normalized score, at 0.905 with the narrowest interval of all arms.

The honest summary is therefore that conformal prediction needs no distributional assumption and gives competitive width — not that it repairs a broken competitor. The competitor was mis-implemented.

```python
import jax, jax.numpy as jnp, flax.linen as nn

class GaussianHead(nn.Module):
    """Predict mean and log-variance: the aleatoric term the naive recipe omits."""
    @nn.compact
    def __call__(self, h):
        mu = nn.Dense(1)(h).squeeze(-1)
        log_var = nn.Dense(1)(h).squeeze(-1)
        return mu, jnp.clip(log_var, -10.0, 10.0)

def gaussian_nll(mu, log_var, y):
    """Heteroscedastic NLL. Training with this is what makes the variance real."""
    return jnp.mean(0.5 * jnp.exp(-log_var) * (y - mu) ** 2 + 0.5 * log_var)

def ensemble_predictive(members_mu, members_log_var):
    """Mixture predictive mean and variance (Lakshminarayanan et al. 2017).

    Var = E[sigma^2] + Var[mu]: aleatoric plus epistemic. Dropping the first
    term is the error that produced 0.024 coverage at nominal 0.90.
    """
    mu = members_mu.mean(axis=0)
    aleatoric = jnp.exp(members_log_var).mean(axis=0)
    epistemic = ((members_mu - mu) ** 2).mean(axis=0)
    return mu, aleatoric + epistemic, aleatoric, epistemic
```

The separate return of the two components is not decoration: the acquisition functions of Ch. 454 should use `epistemic` and the act-or-measure decision of Ch. 470 should use the total.

## Conformal prediction

Split conformal prediction gives distribution-free marginal coverage under exchangeability: with a calibration set of size *n*, a prediction set built from the (⌈(n+1)(1−α)⌉)-th order statistic of the calibration non-conformity scores satisfies P(*Y* ∈ *C*(*X*)) ≥ 1 − α, with an upper bound of 1 − α + 1/(n+1) when scores are almost surely distinct.

The guarantee is sound and the practical constraints are three. Discrete scores tie, and conservative tie-breaking preserves the lower bound while voiding the upper one — so a conformal interval on integer-valued scores is conservative by an unquantified amount. The guarantee is *marginal*: coverage holds on average over the distribution, not for any particular input, so a conformal interval does not say that this prediction is reliable. Conditional coverage requires stronger assumptions, and Mondrian conformal prediction gives validity conditional on a declared taxonomy — assay of origin, cell type, sequence family — which is usually what a biological application wants. And the calibration set has a hard minimum size of ⌈1/α⌉ − 1, because the required order statistic does not exist below it: 19 points at α = 0.05, 9 at α = 0.1. Below that the construction returns an unbounded interval and the guarantee is vacuous, which is the binding constraint on per-stratum Mondrian calibration.

For classification the construction returns prediction *sets* rather than intervals, and the degenerate sets are informative outputs rather than failures: an empty set means the input conforms to no class and is out of the model's competence, a full set means the classes are not separable at this input. Collapsing either to a single argmax label discards the only signal the construction added.

```python
import numpy as np

def split_conformal(cal_pred, cal_y, test_pred, alpha=0.1, sigma_cal=None,
                    sigma_test=None):
    """Split conformal intervals, optionally variance-normalised.

    The normalised score |y - mu| / sigma gives adaptive widths and was the
    narrowest arm in the CRISPR audit; it requires a sigma estimate, which the
    Gaussian head above supplies.
    """
    if len(cal_y) < int(np.ceil(1.0 / alpha)) - 1:
        raise ValueError(f"need >= {int(np.ceil(1.0 / alpha)) - 1} calibration "
                         f"points for alpha={alpha}; below that the quantile "
                         f"does not exist and the interval is unbounded")
    if sigma_cal is None:
        scores = np.abs(cal_y - cal_pred)
        q = np.quantile(scores, np.ceil((len(scores) + 1) * (1 - alpha)) / len(scores),
                        method="higher")
        return test_pred - q, test_pred + q
    scores = np.abs(cal_y - cal_pred) / np.maximum(sigma_cal, 1e-9)
    q = np.quantile(scores, np.ceil((len(scores) + 1) * (1 - alpha)) / len(scores),
                    method="higher")
    return test_pred - q * sigma_test, test_pred + q * sigma_test

def mondrian_conformal(cal_pred, cal_y, cal_group, test_pred, test_group, alpha=0.1):
    """Per-stratum quantiles: validity conditional on a declared taxonomy.

    Marginal coverage can hold while one assay or cell type is covered at 0.5
    and another at 0.99. Stratifying is what makes the guarantee usable.
    """
    lo, hi = np.empty_like(test_pred), np.empty_like(test_pred)
    for g in np.unique(test_group):
        m_cal, m_test = cal_group == g, test_group == g
        if m_cal.sum() < 20:                       # too few to calibrate: fall back
            s = np.abs(cal_y - cal_pred)
        else:
            s = np.abs(cal_y[m_cal] - cal_pred[m_cal])
        q = np.quantile(s, np.ceil((len(s) + 1) * (1 - alpha)) / len(s), method="higher")
        lo[m_test], hi[m_test] = test_pred[m_test] - q, test_pred[m_test] + q
    return lo, hi
```

## Calibration under shift, and the remedy

The failure that matters in practice is not miscalibration in distribution but under shift, and the CRISPR efficacy panel measures it precisely. A wild-type-calibrated conformal predictor under-covers badly on engineered nucleases and other cell lines: **0.182** (eSpCas9), **0.509** (SpCas9-HF1), **0.105** (HeLa), **0.085** (HCT116), **0.133** (HL-60), and 0.010-0.083 for Sniper-Cas9, SpCas9-NG and xCas9, all at nominal 0.90.

Two findings about why, and one about the fix.

**Covariate-shift weighting does not apply to the largest panels.** eSpCas9 and SpCas9-HF1 share 93.7% and 95.4% of their guide sets with the wild-type calibration data, so the density ratio is 1 and weighted conformal reduces to split conformal. A domain classifier reports chance discrimination (AUC 0.506) once its split is sequence-disjoint; higher apparent accuracy reflects duplicated sequences, not detectable shift. These panels are matched-input, shifted-label — **concept shift**, which no covariate reweighting addresses. The genuinely covariate-shifted panels are the cell lines (3.5-4.3% guide overlap, domain AUC 0.85-0.94).

**The effective remedy is a small in-domain calibration set.** Recalibrating the conformal quantile on **50 target-domain labels** restores coverage to **0.899-0.906 in every panel**, shifted inputs or not. Fifty labels is a plate, and it is the deployment recommendation the data support — not reweighting.

```python
def recalibrate(cal_scores_source, cal_scores_target, alpha=0.1, n_min=30):
    """Pool or replace: a small in-domain calibration set fixes coverage.

    With >= n_min target labels, calibrate on them alone; the source quantile
    is wrong under concept shift and pooling dilutes the correction.
    """
    s = cal_scores_target if len(cal_scores_target) >= n_min else np.concatenate(
        [cal_scores_source, cal_scores_target])
    q = np.quantile(s, np.ceil((len(s) + 1) * (1 - alpha)) / len(s), method="higher")
    return {"quantile": float(q), "calibrated_on": "target" if
            len(cal_scores_target) >= n_min else "pooled", "n": len(s)}
```

## Measuring calibration

Coverage at the nominal level is the primary check and it must be reported, stratified, with an interval.

```python
def coverage_report(lo, hi, y, groups=None, nominal=0.9):
    """Marginal and per-stratum coverage with widths. Report both: marginal
    coverage at nominal while one stratum sits at 0.1 is a failure."""
    import numpy as np
    cov = (y >= lo) & (y <= hi)
    out = {"marginal": float(cov.mean()), "nominal": nominal,
           "mean_width": float(np.mean(hi - lo)),
           "median_width": float(np.median(hi - lo))}
    if groups is not None:
        out["per_group"] = {str(g): {"coverage": float(cov[groups == g].mean()),
                                     "n": int((groups == g).sum()),
                                     "width": float(np.mean((hi - lo)[groups == g]))}
                            for g in np.unique(groups)}
        out["worst_group_coverage"] = min(v["coverage"] for v in out["per_group"].values())
    return out
```

## Communicating uncertainty to experimentalists

Four translations that work, and one that does not.

**"Is this prediction worth measuring?"** Compare the interval width to the assay's own replicate variance. An interval wider than the effect the assay can resolve means the prediction cannot inform the decision, whatever its centre (Ch. 470's prediction card).

**"Which of these should I build?"** The probability that candidate *i* outranks candidate *j*, computed from the posterior. Experimentalists reason about this readily; a standard deviation they do not.

**"How many should I build to find one that works?"** The expected number of successes in a batch, from the predicted success probabilities. This is a budget question and it is answerable.

**"Is this outside what the model knows?"** A binary out-of-distribution flag with the distance that produced it. Blunt, honest and actionable.

**What does not work:** a confidence score on an unstated scale. "85% confident" invites the reader to supply a meaning the number does not have, and in this field the number is frequently a softmax output with no calibration behind it.

## The standard to hold

An uncertainty claim is reportable with: the method, implemented as its source specifies, with the aleatoric term present; measured coverage at the nominal level, marginal and stratified, with interval widths; the behaviour under the shifts the application will encounter, named; and, where shift is present, the size of the in-domain calibration set used to correct it. The CRISPR panel's numbers are the template for what such a report looks like, and the reason it is the template is that its authors measured the failure rather than asserting the guarantee.
