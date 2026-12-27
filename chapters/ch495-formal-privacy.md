# Chapter 495 - Formal Privacy

- [The definition and what it buys](#the-definition-and-what-it-buys)
- [Sensitivity for genomic statistics](#sensitivity-for-genomic-statistics)
- [What DP costs at biobank scale](#what-dp-costs-at-biobank-scale)
- [DP in model training](#dp-in-model-training)
- [Choosing and reporting a budget](#choosing-and-reporting-a-budget)

The attacks of Ch. 494 all exploit the same structure: an aggregate statistic shifts by a small, predictable amount when one person is added to the cohort, and an adversary sums those shifts over many statistics. Differential privacy (DP) bounds that shift directly, which is why it is the only defence in this area with a guarantee that does not depend on what the adversary knows.

## The definition and what it buys

A randomized mechanism $\mathcal{M}$ is $(\varepsilon, \delta)$-differentially private if for any two datasets $D, D'$ differing in one individual's record and any output set $S$,

$$\Pr[\mathcal{M}(D) \in S] \le e^{\varepsilon} \Pr[\mathcal{M}(D') \in S] + \delta.$$

The guarantee is about the mechanism, not the data, and it holds against an adversary with arbitrary auxiliary information — including, crucially, the target's own genotypes and a matched reference panel, which is exactly the adversary the Homer and beacon attacks assume. It bounds the likelihood ratio the attacker's test can achieve, so it caps attack power at every false-positive rate: at privacy budget $\varepsilon$ the maximum achievable true-positive rate at false-positive rate $\alpha$ is $\min(e^{\varepsilon}\alpha + \delta,\, 1)$.

Two properties do the work in practice. **Post-processing**: any function of a DP output is DP with the same budget, so once a quantity is privatized it can be reused freely. **Composition**: $k$ mechanisms with budgets $\varepsilon_i$ compose to $\sum_i \varepsilon_i$ in the basic case, and to roughly $\sqrt{2k\ln(1/\delta')}\,\varepsilon + k\varepsilon(e^{\varepsilon}-1)$ under advanced composition — which is the formal statement of the accumulation problem from Ch. 494, and the reason an unbounded query interface cannot be made private at any useful budget.

## Sensitivity for genomic statistics

The noise scale is set by sensitivity: how much the statistic can change when one person changes. For an allele frequency over $N$ diploid individuals, one person can change the alternate-allele count by at most 2, so $\Delta_1 = 1/N$ per SNP. Releasing $m$ frequencies under basic composition multiplies the budget by $m$, or equivalently divides the per-SNP budget by $m$, and at $m = 10^6$ the noise swamps the signal at any defensible total $\varepsilon$.

```python
import numpy as np

def dp_allele_frequency(alt_counts, n_diploid, eps_total, n_snps=None, mechanism="gaussian",
                        delta=1e-6, seed=0):
    """Release allele frequencies under DP. Budget is split across SNPs, which is
    what makes naive per-SNP release unusable at genome scale."""
    rng = np.random.default_rng(seed)
    m = n_snps if n_snps is not None else len(alt_counts)
    freq = np.asarray(alt_counts, dtype=float) / (2.0 * n_diploid)
    l1_per_snp = 1.0 / n_diploid                       # one person shifts count by <=2

    if mechanism == "laplace":
        eps_each = eps_total / m                        # basic composition
        scale = l1_per_snp / eps_each
        noisy = freq + rng.laplace(0.0, scale, size=freq.shape)
    else:
        # Gaussian over the whole vector: L2 sensitivity sqrt(m)*l1_per_snp is wrong;
        # one person changes every SNP, so L2 sensitivity is sqrt(m) * l1_per_snp only
        # if the per-SNP change is simultaneous and maximal. Use that bound.
        l2 = np.sqrt(m) * l1_per_snp
        sigma = l2 * np.sqrt(2.0 * np.log(1.25 / delta)) / eps_total
        noisy = freq + rng.normal(0.0, sigma, size=freq.shape)

    return np.clip(noisy, 0.0, 1.0)

def max_attack_tpr(eps, delta, fpr):
    """Upper bound on any membership attack's TPR at this FPR under (eps, delta)-DP.
    This is the quantity to compare an empirical attack against: an attack far
    below the bound says the implementation is loose, not that it is safe."""
    return min(np.exp(eps) * fpr + delta, 1.0)

def advanced_composition(eps_each, k, delta_prime):
    return (np.sqrt(2 * k * np.log(1 / delta_prime)) * eps_each
            + k * eps_each * (np.exp(eps_each) - 1))
```

The remedy that makes genome-scale release tractable is to privatize an object whose size does not grow with the number of variants. Because the association statistics at every SNP are a function of the phenotype vector given fixed genotypes, privatizing the *phenotypes* once allows the release of statistics for all variants at no additional privacy cost, by post-processing. This is the design behind GOPHER (Nandi, Neel and Cho, arXiv:2512.04225): rather than adding noise to the output statistics, it solves an optimization that randomizes binned phenotype values to directly minimize expected error in the resulting GWAS statistics, and it sharpens the randomization with personalized priors from a predictive model (PRS-CS) trained privately on a held-out subset.

## What DP costs at biobank scale

GOPHER's evaluation is the clearest available measurement of the utility cost, because it reports a standard accuracy metric against the non-private result on real biobank data. On 100,000 white British UK Biobank participants and 500,000 SNPs, with phenotypes binned into 80 bins and $\varepsilon_1 = 0.1$ reserved for privately estimating the phenotype mean and variance, the Pearson correlation between privatized and ground-truth GWAS t-statistics is:

| $\varepsilon$ | mechanism | HDL-C ($\hat{h}^2_g = 0.23$) | LDL-C (0.09) | TG (0.18) |
|---|---|---|---|---|
| 1.0 | Laplace | 0.06 | 0.07 | 0.07 |
| 1.0 | randomized response | 0.02 | 0.01 | 0.01 |
| 1.0 | GOPHER-MultiQP | 0.91 | 0.80 | 0.74 |
| 3.0 | Laplace | 0.22 | 0.24 | 0.24 |
| 3.0 | GOPHER-MultiQP | 0.87 | 0.86 | 0.85 |
| 5.0 | Laplace | 0.36 | 0.38 | 0.39 |
| 5.0 | GOPHER-MultiQP | 0.94 | 0.95 | 0.93 |

Three readings. First, the textbook mechanisms are unusable on this problem at any budget in the conventional range: $r \approx 0.06$ at $\varepsilon = 1$ means the released statistics carry essentially no association signal. Second, the cost is not intrinsic to DP but to the mechanism — a mechanism designed against the structure of the problem recovers most of the signal at the same budget. Third, utility tracks heritability: on simulated phenotypes at $h^2_g = 0.8$, GOPHER-MultiQP reaches $r = 0.83$ at $\varepsilon = 1$ against $r = 0.74$ at $h^2_g = 0.2$, because a weaker signal is harder to preserve through noise. The traits where DP hurts most are the low-heritability traits that need the largest cohorts — which is the uncomfortable interaction, since those are the studies with the strongest argument for data sharing.

Synthetic genotype release faces the same structure. Because SNPs are correlated through LD, independent per-SNP noise destroys the haplotype structure that makes a synthetic cohort useful; sequence models over genotype states, such as differentially private time-inhomogeneous HMMs over SNP sequences (arXiv:2510.05777), privatize a generative model instead and then sample from it, which preserves local correlation at a stated budget.

## DP in model training

For model training the mechanism is DP-SGD: clip each per-example gradient to a fixed $L_2$ norm, add Gaussian noise proportional to that clipping bound, and account the accumulated budget over steps with the moments accountant or a numerically tight privacy-loss-distribution accountant. The unit of privacy must be chosen explicitly and is often wrong in genomic settings: per-example DP on a dataset with multiple records per donor — multiple cells, tissues or timepoints — guarantees nothing at the person level. Group privacy inflates the budget by the group size, so a donor contributing 1,000 cells under per-example $\varepsilon$ has person-level $1000\varepsilon$. User-level DP requires clipping at the donor level, which both costs more utility and is the only guarantee that matches the threat model, since the attacks in Ch. 494 target individuals.

The empirical calibration is worth stating alongside the theory. The 2025 NIST Genomics privacy-preserving federated learning red-teaming event evaluated a stacked ensemble membership attack against federated models at three privacy tiers (arXiv:2604.12737). On a 73-record challenge set the attack reached 53.42% accuracy against the undefended CNN, 38.36% at $\varepsilon = 200$ and 24.66% at $\varepsilon = 10$, against baselines near the 26% chance level. Two things follow. A budget of $\varepsilon = 200$ carries no meaningful formal guarantee — $e^{200}$ is not a bound on anything — yet it measurably degraded a strong attack, which is the usual empirical finding that loose budgets provide real but unquantified protection. And at $\varepsilon = 10$ the best attack fell to chance, so the formal and empirical pictures agree at budgets that are defensible, with the formal bound remaining much looser than observed attack performance.

## Choosing and reporting a budget

There is no principled universal $\varepsilon$. Practice has converged on reporting rather than prescribing: state the unit of privacy (person, not row), the total budget and $\delta$, the composition accountant, the number of queries or epochs the budget covers, and whether the budget is per release or cumulative across all releases from the dataset.

The last item is where deployments usually fail. DP's guarantee is over the lifetime of the data, so a biobank that grants each of 200 approved projects its own $\varepsilon = 1$ has released the data at $\varepsilon = 200$ in aggregate unless the projects are over disjoint individuals. Running a genuine global privacy budget requires an institutional accountant that no major genomic resource currently operates, which means published per-study budgets overstate the realized guarantee. The honest description of current practice is that DP is deployed for specific high-volume release channels — aggregate statistics, beacons, published summary statistics — while the main access route remains controlled access under legal agreement (Ch. 493), and the two are not composed.

A second limitation is more fundamental and specific to this field. DP protects the *participation* of an individual, not the information their relatives disclose. If a sibling participates, the target's genotypes are disclosed at the relevant loci to a substantial degree regardless of the mechanism's guarantee, because the protected quantity — the influence of one row on the output — is not the quantity at risk. Formal privacy for correlated data requires a different definition, and no generally accepted one exists; this is the open problem that makes genomic DP weaker in substance than its $\varepsilon$ suggests.
