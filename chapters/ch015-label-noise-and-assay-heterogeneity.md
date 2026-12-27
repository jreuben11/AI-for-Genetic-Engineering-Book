# Chapter 15 - Label Noise and Assay Heterogeneity

- [What differs between assays](#what-differs-between-assays)
- [Censoring and qualified values](#censoring-and-qualified-values)
- [Hierarchical formulation](#hierarchical-formulation)
- [Multi-task formulation](#multi-task-formulation)
- [Label noise in classification](#label-noise-in-classification)
- [Calibration across sources](#calibration-across-sources)
- [What to record](#what-to-record)

Ch. 14 governs how data is split. This chapter governs what happens when the labels come from more than one source, which is the normal case: a useful training set for almost any biological property is an aggregation of measurements made in different labs, on different instruments, with different readouts, at different times.

## What differs between assays

Pooling two datasets that measure "the same" property pools quantities that differ along several axes at once.

**Measurement type.** Binding affinity reported as $K_d$, $K_i$, IC50 or EC50 are not interchangeable: IC50 depends on substrate concentration through the Cheng-Prusoff relation, EC50 is a cellular response rather than a binding constant, and $K_i$ requires a specific assay design. ChEMBL's `standard_type` field exists so these can be kept apart; pooling them produces a label that is a mixture of physical quantities.

**Dynamic range and saturation.** Every assay has a floor and a ceiling. A growth selection reports nothing above the point where growth is maximal; a fluorescence readout saturates the detector; a deep mutational scan's enrichment is bounded by the selection's stringency. Variants beyond the bounds are recorded at the bound, which makes the label **censored**, not noisy. Fitting a regression to censored values biases the model toward the bound and destroys the ranking at the top — exactly the region a design campaign cares about (Ch. 9).

**Scale and direction.** Some assays report log-scale, some linear; some report activity, some report its inverse. Sign errors in aggregated datasets are common and are detectable by checking whether known-inactivating mutations score as inactive.

**Noise magnitude.** Replicate correlation varies by more than an order of magnitude across published datasets of the same nominal property. A pooled dataset weights all observations equally unless told otherwise, so the noisiest study dominates the loss in proportion to its size.

**Batch and covariate structure.** Assay conditions (temperature, pH, expression host, construct boundaries, tag position) shift measured values systematically. In deep mutational scanning, the construct's boundaries determine which positions are measurable at all, and the selection pressure determines what "fitness" means.

**Ascertainment.** Which entities were measured is not random. A DMS library covers one protein's single mutants; a medicinal-chemistry series covers a scaffold's neighbourhood; a clinical dataset covers variants someone thought worth testing. Pooling changes the covariate distribution, and a model fitted on the pool is calibrated for none of the sources.

## Censoring and qualified values

Handle censoring explicitly rather than by dropping or clipping. For right-censored observations (reported as `>` a bound) the likelihood contribution is the survival function rather than the density; a Tobit-style formulation covers both tails.

```python
import jax.numpy as jnp
from jax.scipy.stats import norm

def tobit_nll(pred, y, lo, hi, sigma):
    """Negative log-likelihood under two-sided censoring.
    Observations at the bound contribute P(Y <= lo) or P(Y >= hi);
    interior observations contribute the Gaussian density.
    pred, y: (N,). lo, hi: scalars or (N,) per-assay bounds."""
    z = (y - pred) / sigma
    interior = -norm.logpdf(z) + jnp.log(sigma)
    left = -jnp.log(jnp.clip(norm.cdf((lo - pred) / sigma), 1e-12, 1.0))
    right = -jnp.log(jnp.clip(norm.sf((hi - pred) / sigma), 1e-12, 1.0))
    return jnp.where(y <= lo, left, jnp.where(y >= hi, right, interior))
```

In practice the bounds are per-assay and must come from the assay's own documentation or be estimated from the pile-up of values at the extremes. A histogram of any aggregated activity dataset shows the censoring immediately: spikes at round numbers and at the panel's reporting limits.

## Hierarchical formulation

The right default for merging assays is a hierarchical model: one latent property per entity, and per-assay parameters that map the latent property onto each assay's observed scale. This keeps the shared signal shared and the assay-specific distortion assay-specific, instead of averaging them into the label.

```python
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
import jax

def hierarchical_assay_model(assay_idx, entity_idx, y, n_assays, n_entities,
                             censored_lo=None):
    """Latent property per entity; per-assay affine calibration and noise.

    y_ij ~ Normal(a_j + b_j * theta_i, sigma_j)

    a_j is assay offset, b_j assay scale (dynamic-range compression),
    sigma_j assay noise. Partial pooling on a, b, sigma keeps assays with
    few observations from fitting their own arbitrary calibration."""
    mu_a = numpyro.sample("mu_a", dist.Normal(0.0, 1.0))
    tau_a = numpyro.sample("tau_a", dist.HalfNormal(1.0))
    mu_log_b = numpyro.sample("mu_log_b", dist.Normal(0.0, 0.5))
    tau_log_b = numpyro.sample("tau_log_b", dist.HalfNormal(0.5))
    mu_log_s = numpyro.sample("mu_log_s", dist.Normal(-1.0, 1.0))
    tau_log_s = numpyro.sample("tau_log_s", dist.HalfNormal(0.5))

    with numpyro.plate("assay", n_assays):
        a = numpyro.sample("a", dist.Normal(mu_a, tau_a))
        log_b = numpyro.sample("log_b", dist.Normal(mu_log_b, tau_log_b))
        log_s = numpyro.sample("log_s", dist.Normal(mu_log_s, tau_log_s))

    with numpyro.plate("entity", n_entities):
        # theta is fixed to unit scale: the latent property's scale is not
        # identifiable separately from b, so it must be pinned here.
        theta = numpyro.sample("theta", dist.Normal(0.0, 1.0))

    loc = a[assay_idx] + jnp.exp(log_b)[assay_idx] * theta[entity_idx]
    scale = jnp.exp(log_s)[assay_idx]

    if censored_lo is None:
        numpyro.sample("obs", dist.Normal(loc, scale), obs=y)
    else:
        obs_dist = dist.Normal(loc, scale)
        bound = censored_lo[assay_idx]
        log_p_cens = jnp.log(jnp.clip(obs_dist.cdf(bound), 1e-12, 1.0))
        log_lik = jnp.where(y <= bound, log_p_cens, obs_dist.log_prob(y))
        numpyro.factor("obs", jnp.sum(log_lik))

def fit(assay_idx, entity_idx, y, n_assays, n_entities, seed=0):
    kernel = NUTS(hierarchical_assay_model, target_accept_prob=0.9)
    mcmc = MCMC(kernel, num_warmup=1000, num_samples=1000, num_chains=4,
                progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), assay_idx, entity_idx, y,
             n_assays, n_entities)
    return mcmc
```

Two structural points about this model. The latent scale is not identifiable jointly with the per-assay scale $b_j$, so one of them must be pinned — here $\theta$ is fixed to unit variance. And entities measured in only one assay contribute nothing to that assay's calibration; the calibration is identified by the **overlap** between assays. If two assays share no entities, their relative scale is unidentifiable and the model will silently impute it from the prior. Checking the overlap graph for connectivity, before fitting, is the step that prevents this.

```python
import networkx as nx
from collections import defaultdict

def assay_overlap_graph(assay_idx, entity_idx, min_shared: int = 5):
    """Assays are calibratable against each other only through shared
    entities. Disconnected components cannot be put on a common scale."""
    by_assay = defaultdict(set)
    for a, e in zip(assay_idx, entity_idx):
        by_assay[int(a)].add(int(e))
    G = nx.Graph()
    G.add_nodes_from(by_assay)
    for i in by_assay:
        for j in by_assay:
            if i < j:
                shared = len(by_assay[i] & by_assay[j])
                if shared >= min_shared:
                    G.add_edge(i, j, weight=shared)
    return G, list(nx.connected_components(G))
```

Where full Bayesian inference is too slow — which it is at library scale — the same structure fits as a mixed-effects model (`lme4`-style), or as a neural network with a shared trunk and per-assay affine output heads, which is the deep-learning spelling of the same idea.

## Multi-task formulation

When the assays measure genuinely different but related properties — activity, stability, solubility, expression — the right structure is multi-task: a shared representation with one head per task, trained on the union with a masked loss so each example contributes only to the tasks it has labels for.

```python
import jax.numpy as jnp
from flax import linen as nn

class MultiAssayHead(nn.Module):
    n_tasks: int
    hidden: int = 256

    @nn.compact
    def __call__(self, x):                       # x: shared trunk features
        h = nn.relu(nn.Dense(self.hidden)(x))
        mean = nn.Dense(self.n_tasks)(h)
        log_var = nn.Dense(self.n_tasks)(h)      # per-task aleatoric noise
        return mean, log_var

def masked_heteroscedastic_loss(mean, log_var, y, mask, y_se=None):
    """mask: (B, T) bool, true where a label exists.
    y_se: known per-observation standard error, added to the learned variance
    so that a noisy measurement cannot dominate the gradient."""
    var = jnp.exp(log_var)
    if y_se is not None:
        var = var + y_se ** 2
    nll = 0.5 * (jnp.log(var) + (y - mean) ** 2 / var)
    return jnp.sum(jnp.where(mask, nll, 0.0)) / jnp.maximum(jnp.sum(mask), 1)
```

Predicting per-observation variance (the `log_var` head) is what makes a multi-task model robust to mixed label quality: the model can attribute unexplained variance to assay noise rather than forcing the mean to fit it. Adding the *known* standard error in quadrature, where the dataset reports it (DMS scores do, Ch. 7), is strictly better than learning it from scratch.

Negative transfer is the failure mode: a task with abundant noisy labels can degrade a task with scarce clean labels through the shared trunk. Mitigations are per-task loss weighting (uncertainty weighting, GradNorm), gradient-conflict handling (PCGrad), or simply pretraining on the large task and fine-tuning on the small one, which is often as good and much simpler.

## Label noise in classification

For discrete labels, the standard model is a **noise transition matrix**: the observed label $\tilde{y}$ is a corrupted version of the true label $y$, with $T_{ij} = P(\tilde{y} = j \mid y = i)$. If $T$ is known or estimable, training with the corrected loss recovers the clean-label classifier.

```python
def forward_corrected_loss(logits, y_noisy, T):
    """Forward correction (Patrini et al., CVPR 2017): compose the model's
    clean-label posterior with the known noise process, then score the
    observed label against that. T: (C, C) row-stochastic."""
    p_clean = jax.nn.softmax(logits, axis=-1)
    p_noisy = p_clean @ T
    return -jnp.log(jnp.clip(jnp.take_along_axis(
        p_noisy, y_noisy[:, None], axis=-1).squeeze(-1), 1e-12, 1.0))
```

Estimating $T$ requires either anchor points (examples confidently of one class) or a clean validation subset. In biology, the clean subset usually exists and is small: expert-reviewed Swiss-Prot entries against automatic TrEMBL annotations, multi-star ClinVar entries against single-submitter ones, orthogonally validated interactions against high-throughput screens. The practical pattern is to train on the large noisy set and calibrate and select on the small clean one — never the reverse, and never to report the headline number on the noisy set.

Asymmetric noise is the norm. Positive-unlabelled structure (Ch. 14) is extreme asymmetry: false negatives are abundant, false positives are rare. Under PU structure, standard accuracy is misleading and the appropriate estimators are class-prior-corrected.

## Calibration across sources

A model trained on pooled sources is calibrated for the pooled distribution and for no individual source. If predictions will be used as probabilities — triaging variants, ranking candidates against a threshold, feeding a decision rule — calibrate per deployment context, on data from that context.

```python
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

def platt_scale(logits_val, y_val):
    """Parametric, two parameters, robust with few hundred points."""
    lr = LogisticRegression(C=1e10, solver="lbfgs")
    lr.fit(logits_val.reshape(-1, 1), y_val)
    return lambda z: lr.predict_proba(z.reshape(-1, 1))[:, 1]

def isotonic_calibrate(p_val, y_val):
    """Non-parametric, monotone; needs more data and can overfit below ~1000."""
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(p_val, y_val)
    return iso.predict

def expected_calibration_error(p, y, n_bins: int = 15) -> float:
    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = 0.0, 1.0
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi)
        if m.sum():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)
```

Use equal-frequency bins, not equal-width: predictions in this field pile up near 0 and 1, so equal-width bins leave most bins nearly empty and report a misleadingly small calibration error.

Two field-specific calibration hazards. Prevalence differs between training and deployment — a pathogenicity model trained on a balanced set applied to a clinical panel where the true positive rate is under 1% will over-call by orders of magnitude, and the fix is prior shift correction on the logit, not retraining. And model-derived labels (Ch. 13) make calibration circular: calibrating a variant-effect predictor against ClinVar entries whose classification used a related predictor measures agreement, not accuracy.

## What to record

A merged dataset is only interpretable if the merge is documented. Per observation: the source accession, the assay identifier, the measurement type and units, the reported uncertainty, whether the value is censored and at which bound, and the date. Per assay: the dynamic range, the replicate correlation, the construct and conditions, and which entities it shares with other assays. This is the content of a dataset card (Ch. 18), and it is what allows a later reader to refit the calibration rather than inherit yours.

The single most valuable number to compute and report is the **assay's replicate correlation**, because it is the ceiling, and because its absence is what allows a model to be described as accurate when it is already at the noise floor.
