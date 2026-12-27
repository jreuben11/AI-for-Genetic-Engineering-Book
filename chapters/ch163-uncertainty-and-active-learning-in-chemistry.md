# Chapter 163 - Uncertainty and Active Learning in Chemistry

- [Decomposing the uncertainty](#decomposing-the-uncertainty)
- [Estimators](#estimators)
  - [Deep ensembles](#deep-ensembles)
  - [Mean–variance networks](#meanvariance-networks)
  - [Evidential regression](#evidential-regression)
  - [Gaussian processes with a Tanimoto kernel](#gaussian-processes-with-a-tanimoto-kernel)
  - [MC dropout and Bayesian last layers](#mc-dropout-and-bayesian-last-layers)
- [Calibration](#calibration)
- [Conformal prediction](#conformal-prediction)
- [Active learning](#active-learning)
  - [Acquisition functions](#acquisition-functions)
  - [Cost-aware selection](#cost-aware-selection)
  - [Does it help?](#does-it-help)
- [Reporting](#reporting)

A molecular property model's point prediction is only half the output a project can use. The other half is how much to trust it, because the decision it feeds — synthesize or not, measure or not — is a decision under a budget, and a compound selected on an overconfident prediction costs a synthesis slot that a better-calibrated model would have spent elsewhere.

## Decomposing the uncertainty

Predictive variance splits into an aleatoric term, $\mathbb{E}_\theta[\sigma^2(x;\theta)]$, and an epistemic term, $\mathrm{Var}_\theta[\mu(x;\theta)]$ (Ch. 475). The chemistry-specific content is what each term is made of. Aleatoric uncertainty here is assay noise and label error, which for public bioactivity data runs at 0.5–0.7 log units (Ch. 157) and sets the floor on achievable RMSE; no amount of additional ChEMBL data moves it. Epistemic uncertainty is reducible by labelling the right compounds, and it is the only term active learning can exploit — acquiring compounds in a region with high aleatoric noise buys nothing, which is why the estimators below are judged on whether they separate the two rather than on whether they produce a number.

## Estimators

### Deep ensembles

Train $M$ models with different initializations (and ideally different data orderings); use the mean and variance of their predictions. $M = 5$ captures most of the benefit. This is the strongest general-purpose baseline and the one that most often wins uncertainty benchmarks, at $M\times$ the cost.

```python
import numpy as np

def ensemble_predict(models, X):
    P = np.stack([m.predict(X) for m in models])        # [M, N]
    return P.mean(axis=0), P.var(axis=0, ddof=1)        # epistemic variance
```

A random forest gives a free ensemble variance from its trees, but tree variance under bagging is not the same object as deep-ensemble variance — it reflects bootstrap resampling, not model-class uncertainty, and it is systematically too small off-distribution because every tree extrapolates to the same boundary value.

### Mean–variance networks

Add a second head predicting $\log \sigma^2(x)$ and train with the Gaussian negative log-likelihood:

$$\mathcal{L} = \frac{1}{2}\left[\frac{(y - \mu(x))^2}{\sigma^2(x)} + \log \sigma^2(x)\right].$$

This captures aleatoric uncertainty only. Combined with an ensemble over such networks, it decomposes both terms, which is the standard deep-ensemble-with-NLL construction.

```python
import jax.numpy as jnp

def gaussian_nll(mu, logvar, y, beta=0.5):
    """beta-NLL: scaling the loss by sigma^{2*beta} (detached) fixes the
    known pathology where NLL under-fits high-noise regions."""
    var = jnp.exp(logvar)
    nll = 0.5 * ((y - mu) ** 2 / var + logvar)
    return (jax.lax.stop_gradient(var ** beta) * nll).mean()
```

The $\beta$-NLL correction matters: plain Gaussian NLL down-weights the gradient on high-variance points, so the mean head under-fits exactly where the data is noisiest, which is where ADMET data lives.

### Evidential regression

Place a normal-inverse-gamma prior over $(\mu, \sigma^2)$ and have the network output its four parameters $(\gamma, \nu, \alpha, \beta)$, giving aleatoric and epistemic terms in a single forward pass:

$$\mathbb{E}[\mu] = \gamma, \qquad \underbrace{\mathbb{E}[\sigma^2] = \frac{\beta}{\alpha-1}}_{\text{aleatoric}}, \qquad \underbrace{\mathrm{Var}[\mu] = \frac{\beta}{\nu(\alpha-1)}}_{\text{epistemic}}.$$

Cheap and popular. The caveat, which is well established, is that the regularizer is heuristic and the resulting "epistemic" term is not a posterior variance; evidential models are frequently miscalibrated and their uncertainty can be non-monotonic in distance from the training data. They are useful as a cheap ranking signal and should not be used as a probability without recalibration. Test-time neighbour fusion — correcting each prediction using the measured labels of the most similar training molecules — improves evidential networks without retraining (arXiv:2607.11091), which is effectively admitting that a $k$-NN term carries information the network's uncertainty head misses.

### Gaussian processes with a Tanimoto kernel

The MinMax kernel on count fingerprints (Ch. 157) is PSD, so exact GP regression applies: posterior mean and variance in closed form, with the variance genuinely a function of distance from the training set in kernel space. Calibrated essentially out of the box, and the right choice below ~5000 compounds.

```python
import numpy as np

def gp_fit_predict(X_tr, y_tr, X_te, noise=0.25, jitter=1e-8):
    K = tanimoto_gram(X_tr, X_tr) + (noise + jitter) * np.eye(len(X_tr))
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_tr - y_tr.mean()))
    Ks = tanimoto_gram(X_te, X_tr)
    mu = Ks @ alpha + y_tr.mean()
    v = np.linalg.solve(L, Ks.T)
    var = np.maximum(1.0 - (v ** 2).sum(axis=0), 0.0) + noise
    return mu, var
```

`noise` here is the aleatoric variance and should be set from the assay's known reproducibility rather than optimized, when that figure is available — optimizing it on a small dataset drives it toward zero and produces overconfident intervals.

### MC dropout and Bayesian last layers

MC dropout is cheap and reliably under-estimates epistemic uncertainty; its variance depends on the dropout rate, which is a regularization hyperparameter, not a prior. A Bayesian last layer (exact Bayesian linear regression on frozen features) is better behaved, nearly free, and a good default when a single large model must be reused.

## Calibration

An uncertainty estimate is *calibrated* if its stated intervals cover at the stated rate. Raw ensemble variance never is.

Diagnostics:

- **Calibration curve / reliability diagram**: for nominal coverage $p$, plot observed coverage of the $p$-interval. The summary statistic is expected calibration error, $\mathrm{ECE} = \int_0^1 |{\hat c}(p) - p|\,dp$, estimated on a grid.
- **Spearman correlation between $\sigma$ and $|{\text{error}}|$**: measures whether the uncertainty *ranks* errors, which is what active learning needs even if the magnitudes are wrong.
- **Negative log predictive density** on held-out data: a proper scoring rule, sensitive to both sharpness and calibration.

Post-hoc fixes: variance scaling (fit a single multiplier $a$ and offset $b$ on $\sigma^2 \mapsto a\sigma^2 + b$ by NLL on a calibration split), isotonic regression on the probability-integral transform, and conformal scaling (below).

```python
import numpy as np
from scipy.stats import norm

def calibration_curve(mu, sigma, y, grid=np.linspace(0.05, 0.95, 19)):
    z = np.abs(y - mu) / np.maximum(sigma, 1e-9)
    # Two-sided interval of nominal coverage p has half-width z_{(1+p)/2}.
    return grid, np.array([(z <= norm.ppf((1 + p) / 2)).mean() for p in grid])

def fit_variance_scaling(mu, sigma, y):
    """Single multiplicative recalibration by NLL; closed form for a=E[z^2]."""
    z2 = ((y - mu) / np.maximum(sigma, 1e-9)) ** 2
    return float(np.mean(z2))        # sigma_cal = sigma * sqrt(a)
```

A study of calibrated uncertainty across 22 TDC ADMET datasets (arXiv:2611.09373) asked which endpoints admit resolvable uncertainty at all, and found the answer endpoint-dependent — on some, no method separates confident from unconfident predictions better than chance. Reporting ECE without that stratification hides this.

## Conformal prediction

Split conformal prediction converts any point predictor into intervals with a finite-sample marginal coverage guarantee under exchangeability, and the variance-normalized score $s_i = |y_i - \hat\mu(x_i)| / \hat\sigma(x_i)$ is the form to deploy, since constant-width intervals carry no triage information (Ch. 475). Mondrian stratification by scaffold, cluster or predicted-uncertainty bin is the chemistry-appropriate taxonomy, and it is where the minimum calibration size per stratum binds.

The assumption is what chemistry breaks. A calibration set drawn from a screening library and a test set from a new series are not exchangeable, and the failure is not subtle: coverage on a novel scaffold can sit far below nominal while marginal coverage is exact. Conformal prediction under covariate and label shift requires reweighting, and the molecular-property formulation is developed in arXiv:2608.17678.

## Active learning

Active learning selects which compounds to measure. The chemistry-specific constraints that distinguish it from the textbook setting:

- **Batches, not single points.** Assays run in plates; a batch of 96 or 384 is selected at once, so diversity within the batch matters and sequential greedy selection over-concentrates.
- **Non-uniform cost.** Synthesizing a compound from the make-on-demand catalogue costs $10^2$; one requiring custom synthesis costs $10^4$ and three months. Acquisition must be cost-aware.
- **Availability is a constraint, not a preference.** The acquisition pool is a tangible library (Ch. 156), not $\mathbb{R}^d$.
- **The objective is usually optimization, not model accuracy.** A project wants the most potent compound, not the best model. These are different objectives and they call for different acquisition functions.

### Acquisition functions

For **model improvement** (building a predictive model):
- *Uncertainty sampling*: maximize $\hat\sigma(x)$, epistemic only.
- *Query by committee*: maximize ensemble disagreement.
- *Expected model change / BAIT / BADGE*: maximize the expected gradient norm or its Fisher-information analogue; handles batching natively by selecting a diverse spanning set in gradient space.

For **optimization** (finding the best compound), the standard acquisitions — greedy exploitation, upper confidence bound, expected improvement, Thompson sampling — and the batch constructions that keep them from collapsing onto one point are treated in Ch. 454. Two bear on chemistry specifically. Greedy exploitation is hard to beat at the budget a pharma project actually has, so it is the baseline any acquisition must clear. And Thompson sampling is the method of choice for synthon-space search at scale (Ch. 169), because $B$ posterior draws give a batch of $B$ with no further machinery and the pool is far too large to optimize an acquisition surface over.

```python
import numpy as np
from rdkit import DataStructs

def batch_select(mu, sigma, fps, k=96, kappa=1.0, div_thresh=0.7):
    """UCB with a diversity constraint: no two picks above `div_thresh` Tanimoto."""
    score = mu + kappa * sigma
    order = np.argsort(-score)
    picked = []
    for i in order:
        if len(picked) >= k:
            break
        if all(DataStructs.TanimotoSimilarity(fps[i], fps[j]) < div_thresh
               for j in picked):
            picked.append(int(i))
    return picked
```

The diversity constraint is doing most of the work in practice: a batch of 96 nearest neighbours of the current best compound teaches the model almost nothing and makes almost the same compound 96 times.

### Cost-aware selection

With per-compound cost $c(x)$ and budget $B$, the acquisition becomes a knapsack: maximize $\sum_{x \in S} a(x)$ subject to $\sum_{x \in S} c(x) \le B$. Greedy on the ratio $a(x)/c(x)$ is the standard approximation and is usually adequate. The cost model should include synthesis success probability: a compound with 50% synthesis probability has effective cost $2c(x)$ and contributes its acquisition value only on success.

### Does it help?

The evidence is mixed and endpoint-dependent. A multi-endpoint ADMET benchmark asked when active learning improves prediction (bioRxiv 10.64898/2026.10.26.761649) and found the gains conditional on endpoint and starting-set size rather than universal. Two failure modes recur:

1. **Uncertainty sampling on a noisy endpoint** acquires high-aleatoric compounds and learns nothing. Use epistemic-only uncertainty, which requires the decomposition above.
2. **The pool is not the deployment distribution.** Active learning over a screening library optimizes model accuracy on that library, which may not be where the project's chemistry goes.

Reported cost reductions from ML-boosted docking campaigns — a consistent 10–100×, and three orders of magnitude only with aggressive settings on large libraries (Ch. 169) — are the strongest active-learning results in the field, and they come from the optimization setting rather than the model-improvement setting, with a cheap and abundant oracle (docking) rather than an expensive one (assay).

## Reporting

For any model that will feed a selection decision:

- Calibration curve and ECE on a held-out temporal or scaffold split, not the calibration split.
- Spearman $\rho$ between $\sigma$ and absolute error.
- Conformal interval width at $\alpha = 0.1$ and realized coverage, broken out by applicability-domain bin.
- The fraction of test compounds for which the model declines to predict, under whatever abstention rule is deployed — and the accuracy on the accepted subset, since a model that abstains on everything hard will look excellent on what remains.

For an active-learning claim: the baseline must be random selection from the same pool under the same budget, with multiple seeds, and the reported quantity should be the number of experiments to reach a target (potency, model RMSE) rather than performance at a fixed experiment count.
