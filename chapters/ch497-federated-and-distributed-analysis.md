# Chapter 497 - Federated and Distributed Analysis

- [Federated GWAS versus meta-analysis](#federated-gwas-versus-meta-analysis)
- [Federated learning and what it does not protect](#federated-learning-and-what-it-does-not-protect)
- [Heterogeneity as a statistical problem](#heterogeneity-as-a-statistical-problem)
- [Trusted research environments and data visiting](#trusted-research-environments-and-data-visiting)
- [What federation is and is not for](#what-federation-is-and-is-not-for)

Federation moves the computation to the data. Each site keeps its records, runs a local step, and returns only an aggregate; a coordinator combines the aggregates into the global result. The motivation is legal and jurisdictional rather than cryptographic — data-residency rules, national biobank access conditions and institutional review constraints frequently forbid transfer outright, so federation is what makes an analysis possible at all. Whether it also makes it private is a separate question, answered by the cryptographic layer (Ch. 496) and the output-privacy layer (Ch. 495) rather than by federation itself.

## Federated GWAS versus meta-analysis

Meta-analysis is the field's existing federated method: each cohort runs its own GWAS and publishes summary statistics, and a fixed- or random-effects model combines them. It requires no new infrastructure and is the basis of essentially every large consortium result. It is also lossy, and the loss concentrates exactly where cohorts differ.

sPLINK (Nasirigerdeh et al., *Genome Biol.* 2022, 23:32) quantifies the gap. It computes chi-square, linear and logistic association tests federated across sites using additive secret sharing with noise that cancels on aggregation, and produces results numerically equal to pooled analysis: against PLINK on SHIP (3,699 individuals split into four cohorts), p-value correlation about 0.99 with the largest discrepancy 0.162 in $-\log_{10} p$ attributable to floating-point precision, and the same SNPs passing $p < 5\times10^{-8}$. On COPDGene under six splits of increasing heterogeneity, sPLINK's correlation with pooled analysis stayed near 1.0 in every scenario and it recovered all four significant SNPs with no false positives, while PLINK-based meta-analysis, METAL and GWAMA degraded as phenotype imbalance or confounder heterogeneity rose — finding no significant SNPs at all in the highly and severely imbalanced scenarios, and missing them again when a confounder was heterogeneous across sites. On a FinnGen split the meta-analysis tools reported 14–88 false positives. Runtimes on COPDGene across three splits were about 8 minutes for chi-square, 20 for linear regression and 75 for logistic regression, with 0.97, 2.49 and 11.06 GB of total network traffic respectively; the logistic case is expensive because it iterates, and each iteration is a round.

The conclusion is specific and worth keeping separate from the privacy argument: federated computation of the exact statistic is statistically superior to meta-analysis when sites are heterogeneous, independently of any privacy benefit. A case/control imbalance across sites biases a meta-analytic combination in a way a pooled logistic regression with site covariates does not, and federation reproduces the pooled model.

```python
import numpy as np

def federated_linear_regression(site_blocks, n_features, ridge=0.0):
    """Exact pooled OLS from per-site sufficient statistics.

    Each site returns only (X^T X, X^T y, y^T y, n) for its own records. These
    are aggregates over the site's rows; for a single-row site they are that
    row, so a minimum cohort size must be enforced at the protocol level.
    """
    xtx = np.zeros((n_features, n_features))
    xty = np.zeros(n_features)
    yty, n = 0.0, 0
    for block in site_blocks:
        xtx += block["xtx"]; xty += block["xty"]
        yty += block["yty"]; n += block["n"]
    beta = np.linalg.solve(xtx + ridge * np.eye(n_features), xty)
    rss = yty - beta @ xty
    dof = n - n_features
    sigma2 = rss / dof
    cov = sigma2 * np.linalg.inv(xtx + ridge * np.eye(n_features))
    se = np.sqrt(np.diag(cov))
    return {"beta": beta, "se": se, "t": beta / se, "n": n, "dof": dof}

def site_sufficient_statistics(X, y, min_n=50):
    X = np.asarray(X, float); y = np.asarray(y, float)
    if X.shape[0] < min_n:
        raise ValueError(f"site below minimum cohort size ({X.shape[0]} < {min_n})")
    return {"xtx": X.T @ X, "xty": X.T @ y, "yty": float(y @ y), "n": X.shape[0]}
```

Linear models, chi-square tests, PCA via the covariance matrix and any other method expressible through sufficient statistics federate exactly, in one round. Logistic regression and mixed models require iteration, so they cost one round per Newton or gradient step; mixed-effects models with federated variance-component estimation are the current frontier (bioRxiv 10.64898/2025.12.16.693409), as is federated differential expression, where `FedEdgeR` reproduces edgeR's dispersion estimation across sites (bioRxiv 10.64898/2026.09.17.752480) and `FPLIER` federates pathway-level matrix factorization (arXiv:2605.29587).

Running this across jurisdictions requires an execution standard, not just an algorithm. Federated meta-analysis over GA4GH Task Execution Service endpoints is the current approach to making a global analysis portable across national infrastructures without per-site bespoke engineering (arXiv:2609.02227).

## Federated learning and what it does not protect

For models with no sufficient-statistic form, federated learning runs local SGD and averages parameters (FedAvg) or gradients. Two distinct leakage channels remain, and neither is closed by federation alone.

Gradients and parameter updates leak the data they were computed from. Gradient-inversion attacks reconstruct training examples from updates, and membership inference against the final model succeeds at measurable rates (Ch. 494). Federation changes who holds the raw data; it does not change what the model discloses. Securing the updates requires secure aggregation — a protocol in which the server learns only the sum of client updates, typically by pairwise masks that cancel — and securing the *output* requires DP on top of that.

The empirical calibration comes from the 2025 NIST genomics privacy-preserving federated learning red-teaming event, where a stacked ensemble membership attack against federated genomic models reached 53.42% accuracy with no DP, 38.36% at $\varepsilon = 200$ and 24.66% at $\varepsilon = 10$ on a 73-record challenge set against baselines near 26% (arXiv:2604.12737). Federation without DP left a measurable leak; DP at a defensible budget closed it. Studies of accuracy, performance and privacy trade-offs for federated learning specifically on genetic data reach the same structural conclusion (arXiv:2402.14527), and inference attacks on federated genomic models have been demonstrated directly (arXiv:2505.07188).

```python
def secure_aggregation_masks(n_clients, dim, rng):
    """Pairwise masks that cancel in the sum. The server sees only the total;
    each individual update is uniformly masked. Dropout handling (recovering
    the masks of clients that disconnect mid-round) is the hard part of real
    protocols and is omitted here."""
    masks = [np.zeros(dim) for _ in range(n_clients)]
    for i in range(n_clients):
        for j in range(i + 1, n_clients):
            m = rng.standard_normal(dim)
            masks[i] += m
            masks[j] -= m
    return masks

def masked_update(local_update, mask):
    return local_update + mask
```

## Heterogeneity as a statistical problem

Sites differ in ancestry composition, case definition, genotyping platform, assay protocol, missingness pattern and case/control ratio. Federated optimization literature treats this as non-IID data and attacks it with algorithmic fixes — FedProx-style proximal terms, personalization layers, knowledge personalization (arXiv:2605.00698), domain-aware representations (arXiv:2209.04007). Those help with convergence. They do not address the inferential problem, which is that the between-site variation is partly biological signal and partly batch effect, and the two are not separable from the federated aggregates alone.

The statistical treatment is to model site explicitly: site as a fixed covariate, random intercepts and slopes, or site-stratified analysis with a test for heterogeneity. This is the same problem as batch correction in single-cell integration (Ch. 12), with the additional constraint that the per-site data cannot be inspected. A federated pipeline therefore needs federated diagnostics — per-site allele frequency comparison against a reference, per-site missingness and Hardy-Weinberg statistics, per-site phenotype distribution summaries — because without them a site with a systematically different genotyping platform silently distorts the global result and nobody can see it. Several of these diagnostics are themselves the aggregate statistics that Ch. 494's attacks consume, which is the standing tension in federated QC design.

A consistent finding across healthcare federated-learning evaluations is that the evaluation protocol, rather than the aggregation algorithm, determines the reported ranking: when the split, the per-site test sets and the tuning budget are held fixed, differences between aggregation strategies shrink substantially (arXiv:2610.17265). Comparisons of federated algorithms on heterogeneous clinical data without a controlled protocol are not informative, which is the same methodological point as Ch. 473 in a different setting.

## Trusted research environments and data visiting

The dominant real-world architecture is neither pure federation nor data transfer but **data visiting**: the data stays in one controlled environment and approved researchers bring their code to it, running analyses inside a secure processing environment with no egress except through an output-checking step. UK Biobank's Research Analysis Platform, the All of Us Researcher Workbench, Genomics England's research environment and the national TREs built under the UK's Five Safes framework all follow this pattern.

The security properties are different from federation's. Raw data is visible to the environment operator and, inside the environment, to the researcher; the control is that the researcher cannot take it out. Egress control is therefore the whole defence, and it is enforced by human output checking against disclosure rules — minimum cell counts, no individual-level records, no exportable model weights where those are considered disclosive. This is where the attacks of Ch. 494 bite in practice: a trained model or a set of embeddings requested for export is a disclosure of the training data at a rate the output checker generally cannot quantify, and most output-checking rulebooks were written for contingency tables rather than for neural networks.

Deployment studies in regulator-audited secure processing environments report the operational reality: the bottleneck is governance throughput — approvals, audits, output checks — rather than compute or algorithms (bioRxiv 10.64898/2026.09.15.26363093). A technical privacy improvement that does not reduce the governance burden does not reduce the time to a result, which is the main reason cryptographic methods have been slower to displace TREs than their guarantees would suggest.

## What federation is and is not for

Federation solves a legal problem well and a privacy problem partially. It makes an analysis possible where transfer is forbidden, and for sufficient-statistic methods it is exactly equivalent to pooled analysis and strictly better than meta-analysis under heterogeneity. It does not, by itself, prevent the coordinator from reconstructing site data from aggregates, prevent an adversary from inferring membership from the released model, or remove the need to choose and report a privacy budget. A federated pipeline that claims privacy without secure aggregation and without output privacy is claiming the benefit of two layers it has not built.
