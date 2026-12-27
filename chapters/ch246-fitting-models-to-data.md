# Chapter 246 - Fitting Models to Data

- [Maximum-entropy and Bayesian reweighting](#maximum-entropy-and-bayesian-reweighting)
  - [The role of *θ*](#the-role-of-theta)
  - [Measured behaviour](#measured-behaviour)
- [Overfitting diagnostics](#overfitting-diagnostics)
- [Replica-averaged restrained simulation](#replica-averaged-restrained-simulation)
- [When experiments disagree](#when-experiments-disagree)
- [A reporting standard](#a-reporting-standard)

Every method in this Part produces an ensemble, and every experiment in Ch. 245 produces an average over one. Reconciling them is an inverse problem: find the ensemble consistent with the data and with prior physical knowledge, without letting the data's limited information content dictate more than it can support. The machinery is reweighting, and its central difficulty is that the fit always improves and the ensemble does not always get better.

## Maximum-entropy and Bayesian reweighting

Given a prior ensemble of $N$ structures with reference weights $w^0_\alpha$ — from simulation, or from a generative model (Ch. 209) — reweighting finds new weights $w_\alpha$ that reproduce $M$ experimental observables while departing minimally from the prior.

BioEn formulates this as maximizing a posterior combining a Gaussian likelihood with a Kullback-Leibler prior relative to the reference weights, equivalently minimizing

$$L = \chi^2 - \theta S, \qquad S = -S_{\text{KL}} = -\sum_\alpha w_\alpha \ln \frac{w_\alpha}{w^0_\alpha}$$

with $\sigma_i^2 = \sigma_{i,\text{exp}}^2 + \sigma_{i,\text{calc}}^2$ for uncorrelated errors (Köfinger, Stelzl, Reuter, Allande, Reuter and Hummer, *J. Chem. Theory Comput.* 2019, 15(5):3390-3401, generalizing EROS). Weights are positive and normalized, the Hessian is positive definite, and therefore **the optimum is unique and interior to the simplex** — the problem is convex and has no local minima.

Two parameterizations are available: log-weights, setting $g_N = 0$ for $N-1$ free variables, and generalized forces, with $M$ force variables, which is efficient when $M \ll N$.

### The role of $\theta$

$\theta$ sets the confidence in the prior. In the paper's own words, large values of $\theta$ express high confidence and the optimal weights stay close to the reference weights; small $\theta$ moves further from the reference and makes optimization harder.

The limits connect the method to its neighbours. As $\theta \to 0^+$, BioEn approaches classical maximum entropy with strict constraints ($\chi^2 = 0$) where that solution exists. $\theta = 1$ reproduces the Cesari et al. solution. The Gull-Daniell method is equivalent to requiring reduced $\chi^2 = 1$, which fixes a particular $\theta$.

Selection is by **L-curve analysis**: plot $\chi^2$ or $\chi^2/M$ against $S_{\text{KL}}$ and take the elbow, where further reduction in $\chi^2$ costs disproportionate departure from the prior. Note that BioEn and EROS differ by a factor of one-half on $\chi^2$, which is equivalent to rescaling $\theta$ — so a $\theta$ value is not portable between implementations.

### Measured behaviour

On synthetic problems with $M = 10^2$ to $10^4$ and $N = 10^2$ to $10^6$, at $\sigma = 0.5$ and $\theta = 0.01$ over 180 datasets: the forces method achieved $r > 0.99$ on 91% of samples and log-weights on 95%, with fewer than 10 of 180 below $r = 0.9$. At $N = 10^6$ and $M = 100$, runtime was about 12 s for log-weights against about 4 minutes for forces on one node.

On Ala$_5$ at pH 2 (AMBER99SB*-ildn-q, 1 µs, 50,000 structures, 28 J-couplings): the optimal $\theta$ was **6.65**, with $S_{\text{KL}} \approx 0.5$ and $\chi^2/M \approx 1.0$ before refinement, and refinement shifted population toward polyproline-II.

The most important single statistic from that case: **the top 20% of structures carry about 60% of the weight and about 20% contribute negligibly.** Weight concentration of this kind is the characteristic outcome of reweighting, and it is what the overfitting diagnostics below measure.

```python
"""Maximum-entropy reweighting of an ensemble against experiment.

The objective is convex, so the optimum is unique. The difficulty is choosing
theta, and the diagnostic is effective sample size rather than chi-squared.
"""
import numpy as np
from scipy.optimize import minimize


def reweight(predicted, experimental, errors, theta, reference_weights=None):
    """Minimize chi^2 - theta*S with S the negative KL divergence to the prior.

    predicted: (n_structures, n_observables) forward-model values per structure.
    """
    p = np.asarray(predicted, float)
    y = np.asarray(experimental, float)
    s = np.asarray(errors, float)
    n = p.shape[0]
    w0 = np.full(n, 1.0 / n) if reference_weights is None else np.asarray(reference_weights, float)
    w0 = w0 / w0.sum()

    def unpack(g):
        logw = np.concatenate([g, [0.0]]) + np.log(w0)
        logw -= logw.max()
        w = np.exp(logw)
        return w / w.sum()

    def objective(g):
        w = unpack(g)
        chi2 = np.sum(((p.T @ w - y) / s) ** 2)
        kl = np.sum(w * np.log(np.clip(w / w0, 1e-300, None)))
        return chi2 + theta * kl

    result = minimize(objective, np.zeros(n - 1), method="L-BFGS-B",
                      options={"maxiter": 20000, "maxfun": 50000})
    w = unpack(result.x)
    chi2 = float(np.sum(((p.T @ w - y) / s) ** 2))
    kl = float(np.sum(w * np.log(np.clip(w / w0, 1e-300, None))))
    return {
        "weights": w,
        "chi_squared": chi2,
        "reduced_chi_squared": chi2 / len(y),
        "kl_divergence": kl,
        "relative_ess": float(1.0 / (n * np.square(w).sum())),
        "converged": bool(result.success),
    }


def l_curve(predicted, experimental, errors, thetas, reference_weights=None):
    """Chi^2 against KL divergence over a range of theta. The elbow is the
    operating point: beyond it, chi^2 falls only by departing far from the prior."""
    results = {}
    for t in thetas:
        r = reweight(predicted, experimental, errors, t, reference_weights)
        results[t] = {"reduced_chi_squared": r["reduced_chi_squared"],
                      "kl_divergence": r["kl_divergence"],
                      "relative_ess": r["relative_ess"]}
    return results


def cross_validate_restraints(predicted, experimental, errors, theta, n_folds=5,
                              reference_weights=None, rng=None):
    """Hold out restraints, reweight on the rest, and score the held-out ones.

    This is the only test that distinguishes a refined ensemble from an
    overfitted one: a reweighting that improves held-out chi^2 learned something,
    and one that worsens it absorbed noise.
    """
    rng = np.random.default_rng() if rng is None else rng
    p = np.asarray(predicted, float)
    y = np.asarray(experimental, float)
    s = np.asarray(errors, float)
    n_obs = len(y)
    folds = np.array_split(rng.permutation(n_obs), n_folds)

    prior_scores, refined_scores = [], []
    n = p.shape[0]
    w0 = np.full(n, 1.0 / n) if reference_weights is None else np.asarray(reference_weights, float)

    for held in folds:
        train = np.setdiff1d(np.arange(n_obs), held)
        r = reweight(p[:, train], y[train], s[train], theta, w0)
        refined = np.sum(((p[:, held].T @ r["weights"] - y[held]) / s[held]) ** 2) / len(held)
        prior = np.sum(((p[:, held].T @ (w0 / w0.sum()) - y[held]) / s[held]) ** 2) / len(held)
        refined_scores.append(refined)
        prior_scores.append(prior)

    return {
        "held_out_reduced_chi2_prior": float(np.mean(prior_scores)),
        "held_out_reduced_chi2_refined": float(np.mean(refined_scores)),
        "improvement": float(np.mean(prior_scores) - np.mean(refined_scores)),
        "overfitting": bool(np.mean(refined_scores) > np.mean(prior_scores)),
    }
```

## Overfitting diagnostics

$\chi^2$ always falls as $\theta$ decreases, so it cannot detect overfitting. Three diagnostics can.

**Effective sample size.** The Kish ESS of the refined weights (Ch. 206) reports how many structures actually carry the ensemble. An ESS of a few percent means the refined ensemble is effectively a handful of structures selected to match the data, which is a fit rather than an ensemble. The weight-concentration figure above — the top 20% carrying 60% of the weight — is the mild and acceptable case.

**Held-out restraints.** Reweight on a subset of observables and score the remainder. This is the only test that distinguishes refinement from noise absorption, and it is the one most often omitted.

**Independent observables.** The BioEn work used held-out checks rather than formal cross-validation: chemical shifts and PDB Ramachandran statistics, neither used in refinement, were compared before and after, and removing a suspect $^3J_{\text{CC}'}$ coupling left the ensemble essentially unchanged. Robustness to removing one restraint is a cheap and informative check.

Two notes for anyone tracing the primary literature. The BioEn paper does **not** define or use the Kish effective sample size or $\phi_{\text{eff}} = \exp(S)$, and does not derive the equivalence between replica-averaged restrained MD and maximum entropy; it cites replica approaches as alternative regularization, noting that replica sampling can still return a result when strict maximum entropy has no solution. For $\phi_{\text{eff}}$ and the formal maximum-entropy justification of replica-averaged restrained MD, the sources are Bottaro, Bengtsen and Lindorff-Larsen's BME work (*Methods Mol. Biol.* 2112:219, 2020) and Hummer and Köfinger (*J. Chem. Phys.* 2015, 143:243150; arXiv:1509.04447), neither of which was read for this chapter.

## Replica-averaged restrained simulation

The alternative to post-hoc reweighting is to restrain during simulation, applying the restraint to an average over $n$ replicas rather than to each replica. The justification is that in the limit of many replicas this is equivalent to maximum-entropy reweighting with the experimental data as constraints — restraining the average rather than the instantaneous value is what makes the result an ensemble rather than a single compromise structure.

Restraining each replica individually produces a structure that satisfies every restraint simultaneously, which may be a structure that exists in no member of the true ensemble. This is the single most common error in restrained modelling, and it is why a structure that fits all the NMR data at once should be viewed with suspicion when the data report averages over a heterogeneous population.

## When experiments disagree

The decade-long disagreement between SAXS and FRET over the dimensions of denatured and disordered proteins is the model example, and its resolution is the generalizable part (Riback et al., *Science* 2017, 358:238-241; Best, Zheng, Borgia, Schuler et al., *Science* 2018, 361:eaar7101).

FRET generally showed denaturant-induced expansion; most SAXS studies found no statistically significant $R_g$ change. The SAXS analysis reported $\nu \approx 1/2$ in water rising to about 3/5 in denaturant — measured $\nu$ in water and low denaturant of 0.48-0.54 — with $R_g$ increasing 10-20%, and argued that hydrophobic fluorophores compact the chain. The rebuttal noted those $\nu$ values fall within the range already obtained by ensemble refinement of prior FRET data; that earlier SAXS underestimated expansion because the unfolded state of a foldable sequence is only accessible above a denaturant threshold and Guinier $R_g$ extraction for disordered chains is difficult; and that **polymer models overstate $\Delta R_g$ because $R_g$ changes less than the end-to-end distance FRET reports**. Only extremely hydrophobic dyes cause extra compaction; the hydrophilic dyes in common use give results consistent with SAXS. The stated consensus is that after ensemble refinement, SAXS and FRET on the same proteins give consistent distributions within statistical error.

The systems involved were PNt and the P domain for the SAXS work; ACTR and destabilized spectrin R17 plus a further IDP set for the FRET-SAXS comparisons; and PEG, RNase A and ubiquitin as references.

Why this case generalizes: **the disagreement was about forward models and observable-to-ensemble inversion, not about raw data.** Both experiments measured correctly. The dispute concerned what each measurement implies about the ensemble, and resolving it required making each inversion explicit and comparing like with like.

The procedure that follows for any disagreement. Identify what each experiment averages and over what window (Ch. 245). Identify each forward model and its parameters. Ask whether a single ensemble can reproduce both within their stated errors — fitting both jointly answers this directly. If it cannot, the disagreement is in the forward models or in the stated errors, not in the ensemble, and one of them is wrong. And resist the temptation to pick the experiment that agrees with the simulation.

## A reporting standard

For a refined ensemble: the prior ensemble and how it was generated; every restraint with its forward model, parameters and uncertainty; the regularization parameter and how it was chosen; the effective sample size after refinement; held-out restraint performance; and at least one independent observable not used in refinement.

For the prior-versus-posterior question specifically: state how far the refinement moved. An ensemble whose KL divergence from the prior is large has been substantially rewritten by the data, which is either a strong result or an overfit, and the ESS and held-out scores are what distinguish them. An ensemble whose divergence is near zero was already consistent with the data, which is a different and weaker claim than having been validated by it.
