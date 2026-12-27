# Chapter 478 - Causality

- [Why the distinction bites here](#why-the-distinction-bites-here)
- [The identification problem](#the-identification-problem)
- [Instrumental variables and Mendelian randomization](#instrumental-variables-and-mendelian-randomization)
- [Causal representation learning](#causal-representation-learning)
- [What follows for practice](#what-follows-for-practice)

Engineering is intervention, so every design claim is causal. The models in this book are fitted overwhelmingly to observational data, and the gap between what they learn and what a design needs is the subject of this chapter. It is the structural reason behind several of Part LIX's measured failures: a model that learns P(Y | X) from covariance cannot predict P(Y | do(X)) except where the two coincide.

## Why the distinction bites here

Three concrete consequences.

**Pretraining has no interventions.** Masked gene prediction over expression atlases learns the covariance structure. Nothing in that objective distinguishes "A regulates B" from "A and B are both downstream of C", so a pretrained representation carries no causal information, which is the structural account of why single-cell foundation models help least on the perturbation tasks they are advertised for (Ch. 437, Ch. 439).

**Correlational regulatory networks are not intervention maps.** The gap between inferred and mechanistic networks (Ch. 441) is this gap.

**Observational association does not identify a target.** A gene whose expression correlates with a phenotype may be a cause, a consequence, or a shared effect. Target selection from association alone is where this costs most (Ch. 485), and the predictive ceiling it imposes is quantified in Ch. 368.

## The identification problem

Given observational data alone, many causal structures imply the same joint distribution. Constraint-based discovery (PC, FCI) recovers the *Markov equivalence class* — the set of structures with the same conditional independences — which for a dense biological network is large, and the orientation of most edges is undetermined.

Interventions break equivalence: a structure where A causes B predicts that intervening on A changes B and that intervening on B does not change A, which distinguishes it from the reverse. With enough single-variable interventions the full structure is identifiable in principle. The practical obstacle is power: a genome-scale perturbation screen at 100-200 cells per perturbation (Ch. 440) detects only strong effects, so most interventions yield no confident differential expression and orient no edges.

```python
import numpy as np

def orient_from_interventions(expr_ctrl, expr_pert: dict, alpha=0.01, min_lfc=0.5):
    """Orient edges from intervention data.

    expr_pert: {perturbed_gene: expression matrix}
    If knocking down A changes B and knocking down B does not change A,
    orient A -> B. Asymmetry is the evidence; symmetric responses indicate a
    shared cause or a feedback loop and are left unoriented.
    """
    from scipy.stats import mannwhitneyu
    def responds(target, mat):
        a, b = expr_ctrl[:, target], mat[:, target]
        if abs(np.log2((b.mean() + 1e-9) / (a.mean() + 1e-9))) < min_lfc:
            return False
        return mannwhitneyu(a, b).pvalue < alpha
    edges = {}
    genes = list(expr_pert)
    for a in genes:
        for b in genes:
            if a == b:
                continue
            a_to_b = responds(b_index := genes.index(b), expr_pert[a])
            b_to_a = responds(genes.index(a), expr_pert[b])
            if a_to_b and not b_to_a:
                edges[(a, b)] = "directed"
            elif a_to_b and b_to_a:
                edges[(a, b)] = "bidirected (shared cause or feedback)"
    return edges

def interventional_power(n_cells, mean_counts, dispersion=0.5, alpha=0.01, power=0.8):
    """What effect size a screen can orient. Below this, an edge is unoriented
    not because it is absent but because the screen could not see it."""
    from scipy.stats import norm
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    var = 1.0 / (n_cells * mean_counts) + dispersion / n_cells
    return {"min_detectable_log2fc": float(z * np.sqrt(2 * var) / np.log(2))}
```

Reporting the power alongside the network is the discipline that distinguishes "no edge" from "no evidence".

## Instrumental variables and Mendelian randomization

When a controlled intervention is impossible — human biology, most of the time — a natural experiment can substitute. An instrument *Z* must satisfy three conditions: **relevance**, *Z* predicts the exposure *X*; **independence**, *Z* shares no confounder with the outcome *Y*; and the **exclusion restriction**, *Z* affects *Y* only through *X*. Given one, the causal effect of *X* on *Y* is the Wald ratio of the two marginal associations,

$$\hat{\beta}_{\text{IV}} = \frac{\hat{\beta}_{Z \to Y}}{\hat{\beta}_{Z \to X}},$$

combined across instruments by inverse-variance weighting. The first two conditions are checkable from data; the third is not, and it is where the design fails.

**Mendelian randomization** uses germline genetic variants as instruments, on the argument that alleles are randomized at meiosis and precede the outcome. It is the best-developed causal-inference method in human genetics and its assumptions fail in identifiable ways.

**Pleiotropy** is the main one: a variant affecting the outcome through a path other than the exposure violates the exclusion restriction. Multiple instruments allow detection — under the null of no pleiotropy, per-instrument effect ratios should agree — and the robust estimators each make a different assumption about the pleiotropy's distribution: MR-Egger allows a directional component and estimates it as an intercept; the weighted median is consistent if over half the weight comes from valid instruments; the mode-based estimator if the largest cluster is valid; MR-PRESSO tests individual instruments for outlying ratios, removes them and re-estimates, which assumes the outliers are the pleiotropic ones and not the informative ones. None of these is a free check — MR-Egger in particular has very low power with few instruments, so a non-significant intercept from five instruments is not evidence that the exclusion restriction holds.

**Population stratification** creates variant-outcome associations through ancestry; **linkage disequilibrium** means the instrument may tag a different causal variant, and correlated instruments also violate the independence that inverse-variance weighting assumes, so the generalized estimator with the LD matrix in the weighting is required or the precision is overstated; **winner's curse** inflates instrument-exposure effects estimated in the same sample as the instrument's discovery, biasing the ratio.

```python
import numpy as np

def mr_estimators(beta_zx, se_zx, beta_zy, se_zy):
    """Inverse-variance-weighted, Egger and weighted-median MR, with diagnostics.

    Report all three plus the heterogeneity statistic: agreement across
    estimators is the evidence that the exclusion restriction holds, and no
    single estimate carries it.
    """
    w = 1.0 / (se_zy ** 2 / beta_zx ** 2)
    ratios = beta_zy / beta_zx
    ivw = float(np.sum(w * ratios) / np.sum(w))
    se_ivw = float(np.sqrt(1.0 / np.sum(w)))

    # MR-Egger: regress beta_zy on beta_zx with an intercept; the intercept
    # estimates directional pleiotropy and a nonzero value invalidates IVW.
    X = np.c_[np.ones_like(beta_zx), beta_zx]
    W = np.diag(1.0 / se_zy ** 2)
    coef = np.linalg.solve(X.T @ W @ X, X.T @ W @ beta_zy)

    order = np.argsort(ratios)
    cw = np.cumsum(w[order]) / np.sum(w)
    median = float(ratios[order][np.searchsorted(cw, 0.5)])

    # Cochran's Q: heterogeneity across instruments.
    Q = float(np.sum(w * (ratios - ivw) ** 2))
    from scipy.stats import chi2
    return {"ivw": ivw, "ivw_se": se_ivw,
            "egger_slope": float(coef[1]), "egger_intercept": float(coef[0]),
            "weighted_median": median,
            "cochran_q": Q, "q_pvalue": float(chi2.sf(Q, len(ratios) - 1)),
            "heterogeneity_flag": bool(chi2.sf(Q, len(ratios) - 1) < 0.05),
            "f_statistic": float(np.mean(beta_zx ** 2 / se_zx ** 2)),
            "weak_instrument": bool(np.mean(beta_zx ** 2 / se_zx ** 2) < 10)}
```

The *F*-statistic check matters: instruments with *F* below about 10 are weak, and weak-instrument bias drives the estimate toward the confounded observational association — the direction that makes a false positive look like a confirmation.

## Causal representation learning

The ambition is to learn latent variables that are causal — such that intervening on a latent corresponds to a real intervention — rather than merely predictive. For perturbation prediction this would mean a representation in which a gene knockdown is a sparse, localized change, so unseen perturbations and their combinations compose.

**Sparse mechanism shift** is the operative assumption and is biologically motivated: a perturbation should affect few latent factors. SAMS-VAE and related models encode it explicitly (Ch. 438), representing a perturbation as a sparse intervention on latent variables rather than as an arbitrary shift.

Identifiability is the theoretical catch. Latent causal variables are identifiable only under assumptions — enough diverse interventions, known intervention targets, sparsity — and real screens satisfy them partially at best. The honest position is that these models encode a useful inductive bias whose identifiability guarantees do not hold in the data regime they are applied to, and the delta-gap analysis (Ch. 439) locates a substantial part of the remaining error in the geometry of the perturbation representation, which is exactly this problem.

```python
def sparse_shift_penalty(latent_ctrl, latent_pert, l1=1.0):
    """Penalise dense latent shifts: a perturbation should move few factors.

    The measured sparsity of the learned shift is a checkable property of the
    fitted model, and a model whose 'sparse' shifts are dense has not encoded
    the assumption regardless of its loss term.
    """
    import jax.numpy as jnp
    shift = latent_pert.mean(0) - latent_ctrl.mean(0)
    return l1 * jnp.abs(shift).sum(), {
        "l0_approx": float((jnp.abs(shift) > 0.1 * jnp.abs(shift).max()).sum()),
        "fraction_of_latents_moved": float(
            (jnp.abs(shift) > 0.1 * jnp.abs(shift).max()).mean())}
```

## What follows for practice

**Interventional data are worth more per sample than observational data**, by a margin that justifies their cost. A screen with a few thousand well-powered perturbations supports claims that an atlas of millions of cells does not.

**Orientation needs power, and power must be reported.** An unoriented edge from an underpowered screen is not evidence of no effect.

**Mendelian randomization needs its diagnostics.** An MR result without the heterogeneity statistic, the Egger intercept and the *F*-statistic is an association with a causal label.

**Causal structure is cell-type specific.** A network inferred in one context does not transfer (Ch. 441), and neither does an intervention effect (Ch. 476).

**For design, prefer the intervention that was measured.** The most reliable causal claim available in this field is "this perturbation had this effect in this system", measured directly. Every inferential route to a causal claim in Track H has a documented failure rate, and the design strategies that work — targeting loci with large, mechanistically characterized effects (Ch. 444), measuring rather than predicting combinations (Ch. 440) — are the ones that substitute measurement for inference wherever the budget allows.
