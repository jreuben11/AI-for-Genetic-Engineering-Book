# Chapter 580 - Optimizing Differentiation Protocols

- [What makes the assay different](#what-makes-the-assay-different)
- [Multi-fidelity, batched, mixed-variable](#multi-fidelity-batched-mixed-variable)
- [Robotic execution and the order of operations](#robotic-execution-and-the-order-of-operations)
- [In-line and non-destructive readouts](#in-line-and-non-destructive-readouts)
- [What a protocol transfers to](#what-a-protocol-transfers-to)

A directed differentiation protocol is a schedule: which pathway agonists and antagonists at which concentrations over which windows, starting from how many cells. The search space is large, the response surface is non-linear with strong interactions between pathways, and a single evaluation costs two weeks of culture and a flow cytometry run. This is the setting Bayesian optimization and active learning were built for (Ch. 454, Ch. 455), and the transfer is not automatic: the assay is slow, the evaluations are noisy in a structured way, and the thing being optimized — differentiation efficiency on one cell line — is not the thing anyone wants, which is a protocol that works on the next line too.

## What makes the assay different

Three properties distinguish protocol optimization from the black-box problems of Part LVII.

The noise has batch structure. Measurements of the same condition on different days differ more than measurements on the same day (Ch. 578), so the residual is not independent across runs. A surrogate that models observation noise as i.i.d. will attribute a day effect to the parameter that happened to be varied that day, and an acquisition function that trusts the resulting posterior will chase it. The practical consequence is that variance must be characterized before optimization starts, not inferred during it.

The assay comes at several scales and prices. Microtiter plates, microbioreactors and pilot reactors all measure something related to the quantity of interest at different cost and fidelity, and the standard industrial practice is a funnel: screen broadly at the cheapest scale, carry the winner forward, then exploit locally at the most expensive one. The funnel's defect is that information flows only forward and only through the single condition selected at each stage.

The readout is usually destructive. Immunocytochemistry and expression analysis require fixing or dissociating the culture, so each evaluation ends the sample that produced it, which rules out the within-sample paired designs that reduce variance in longitudinal imaging.

## Multi-fidelity, batched, mixed-variable

Martens and colleagues formalized the funnel as a multi-fidelity batch Bayesian optimization problem and compared it against industrial design-of-experiments baselines in simulation (arXiv:2508.10970). The fidelity level enters as an additional input dimension of the Gaussian process rather than as a separate model per scale, so the kernel's length scale along that dimension is a learned parameter and information propagates across scales rather than only through the selected condition. Discrete scales are placed on a continuous fidelity axis by expected information quality — with a microbioreactor treated as a reasonably accurate scale-down of the pilot and positioned at 7 on a [0, 10] axis — and the spacing encodes similarity in system behaviour, not absolute quality.

Three acquisition functions were compared: a multi-point upper confidence bound (qUCB), multi-point log expected improvement (qLogEI), and GIBBON, an information-theoretic acquisition that supports arbitrary batch sizes and multiple fidelities natively. At each iteration a batch is optimized separately per fidelity level under that level's constraints, and the batches compete on a cost-adjusted score. The lowest-fidelity level is the awkward one: microtiter plates take large batches but cannot vary temperature between wells, fix pH per plate and in practice support no diverse feeding regimes, which makes the joint selection of a large categorical clone set and batch-wide continuous parameters a mixed-integer non-linear program that standard batch methods optimize poorly. The workaround is a grid search over temperature–pH combinations with Latin hypercube sampling for clone selection, which also keeps low-fidelity evaluations competitive against the purely DoE baselines.

The clone representation turned out to matter as much as the acquisition function. Against one-hot encoding, an intrinsic coregionalization kernel learns covariances between clones directly while entity embeddings map clones into a Euclidean space whose distances reflect behavioural similarity. On one clone distribution over 10 runs, GIBBON reached a final cumulative maximum endpoint concentration of 66 ± 12 mg/L with a three-dimensional entity embedding against 54 ± 15 mg/L with the coregionalization kernel; qLogEI preferred the kernel at 58 ± 12 mg/L over 51 ± 16 for the two-dimensional embedding; qUCB preferred the two-dimensional embedding at 61 ± 12. No representation wins across acquisition functions, and the sensitivity to representation differs by acquisition function.

GIBBON's failure mode is instructive because it is a coupling between the acquisition function and the experimental constraints rather than a property of either. Its information-theoretic diversity term penalizes the constrained microtiter batches, which are assembled by a selection procedure rather than by continuous optimization, so it systematically scored them below the natively optimized high-fidelity batches and over-prioritized expensive experiments. The authors' recommendations follow from the three profiles: GIBBON with a three-dimensional embedding for maximum yield at higher cumulative cost, qLogEI for a balanced profile that mixes fidelities and cuts scale-up cost, qUCB when cost is the binding constraint.

The limits are stated plainly. This is a simulation study on a custom Chinese hamster ovary model with 30 clones against the 100-plus of real campaigns, the microtiter scale was deliberately modelled as relatively uninformative so cross-scale correlations are lower than real plate-to-pilot correlations, and applying the pipeline to real development data is named as the crucial next step.

```python
# Multi-fidelity Gaussian process with a cost-adjusted batch acquisition, and
# an explicit per-run batch term in the observation model. The batch term is the
# point: with run-to-run offsets absorbed into i.i.d. noise, the surrogate's
# posterior mean tracks whichever parameter was varied on a good day, and a
# greedy acquisition then spends the budget confirming it.
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def ard_rbf(x1, x2, log_ls, log_amp):
    """RBF kernel with a separate length scale per input dimension, fidelity
    included. The fidelity length scale is what the model learns in place of a
    hand-set correlation between scales."""
    s = jnp.exp(log_ls)
    d = (x1[:, None, :] - x2[None, :, :]) / s
    return jnp.exp(2.0 * log_amp) * jnp.exp(-0.5 * jnp.sum(d**2, axis=-1))


def posterior(x_train, y_train, run_ids, x_test, log_ls, log_amp,
              log_noise, log_batch_sd):
    """GP posterior with a random intercept per experimental run, implemented as
    an added block-diagonal covariance rather than as extra latent parameters,
    so the batch variance is marginalized rather than fitted per run."""
    k = ard_rbf(x_train, x_train, log_ls, log_amp)
    same_run = (run_ids[:, None] == run_ids[None, :]).astype(k.dtype)
    k = k + jnp.exp(2.0 * log_batch_sd) * same_run
    k = k + jnp.exp(2.0 * log_noise) * jnp.eye(x_train.shape[0])

    chol = jnp.linalg.cholesky(k)
    alpha = jax.scipy.linalg.cho_solve((chol, True), y_train)

    # Predictions are for a new run, so the batch term contributes to the
    # predictive variance but not to the cross-covariance with past runs.
    k_s = ard_rbf(x_train, x_test, log_ls, log_amp)
    mean = k_s.T @ alpha
    v = jax.scipy.linalg.solve_triangular(chol, k_s, lower=True)
    prior_var = jnp.exp(2.0 * log_amp) + jnp.exp(2.0 * log_batch_sd)
    var = jnp.clip(prior_var - jnp.sum(v**2, axis=0), 1e-12)
    return mean, var


def nll(params, x_train, y_train, run_ids):
    """Negative log marginal likelihood, for fitting the hyperparameters. The
    batch standard deviation is fitted alongside the kernel, which is how the
    run effect is separated from the response surface rather than assumed away."""
    log_ls, log_amp, log_noise, log_batch_sd = (
        params["log_ls"], params["log_amp"], params["log_noise"],
        params["log_batch_sd"],
    )
    k = ard_rbf(x_train, x_train, log_ls, log_amp)
    same_run = (run_ids[:, None] == run_ids[None, :]).astype(k.dtype)
    k = (k + jnp.exp(2.0 * log_batch_sd) * same_run
         + jnp.exp(2.0 * log_noise) * jnp.eye(x_train.shape[0]))
    chol = jnp.linalg.cholesky(k)
    alpha = jax.scipy.linalg.cho_solve((chol, True), y_train)
    return 0.5 * (y_train @ alpha) + jnp.sum(jnp.log(jnp.diag(chol)))


def select_batch(candidates, fidelity_of, cost_of, x_train, y_train,
                 run_ids, params, n_runs, batch_sizes, beta=2.0):
    """Greedy batch selection per fidelity level, then one cost-adjusted
    comparison across levels. Candidates are scored by an upper confidence bound
    on the *target* fidelity, and the within-batch redundancy is handled by
    fantasizing the posterior mean at already-selected points, which is cheaper
    than a joint acquisition and adequate for the batch sizes a plate imposes."""
    best_score, best_batch, best_fid = -jnp.inf, None, None

    for fid, q in batch_sizes.items():
        idx = jnp.where(fidelity_of == fid)[0]
        xc = candidates[idx]
        xs, ys, rs = x_train, y_train, run_ids
        chosen = []
        for _ in range(q):
            mean, var = posterior(xs, ys, rs, xc, params["log_ls"],
                                  params["log_amp"], params["log_noise"],
                                  params["log_batch_sd"])
            ucb = mean + beta * jnp.sqrt(var)
            if chosen:
                ucb = ucb.at[jnp.array(chosen)].set(-jnp.inf)
            pick = int(jnp.argmax(ucb))
            chosen.append(pick)
            # Kriging-believer update: append the posterior mean as if observed,
            # in a new run so the batch term is not shared with the training set.
            xs = jnp.concatenate([xs, xc[pick][None, :]])
            ys = jnp.concatenate([ys, mean[pick][None]])
            rs = jnp.concatenate([rs, jnp.array([n_runs])])

        mean, var = posterior(x_train, y_train, run_ids, xc[jnp.array(chosen)],
                              params["log_ls"], params["log_amp"],
                              params["log_noise"], params["log_batch_sd"])
        score = jnp.max(mean + beta * jnp.sqrt(var)) / cost_of[fid]
        if score > best_score:
            best_score, best_batch, best_fid = score, idx[jnp.array(chosen)], fid

    return best_fid, best_batch, best_score
```

## Robotic execution and the order of operations

Adachi and colleagues at Astellas applied the same machinery to an embryoid-body protocol for haematopoietic progenitor cells, and their sequencing is the part worth copying (2026, bioRxiv 10.64898/2026.04.07.716925). A dual-arm robotic platform was programmed to seed cells into microwell plates and perform the staged half-medium exchanges driving posterior primitive streak and lateral plate mesoderm, endothelium, haemogenic endothelium and progenitors — the robot replaces the manual operations that introduce intra- and inter-operator variability, with the explicit aim of making each observation maximally informative for the surrogate.

Variability was assessed before optimization, not after. Replicates under identical conditions showed consistent cell-population distributions both within and across experiments despite varying proportions between conditions, which is the precondition for trusting the surrogate: high experimental noise makes the model overexplore noisy regions, misread fluctuations as structure, and settle around false optima.

Ten parameters were selected as independent variables — cells per embryoid body, BMP4, CHIR99021 and Activin A in the mesoderm medium, Wnt-C59 and SB431542 in the endothelial medium, VEGF and bFGF shared across both, and VEGF and SCF in the haematopoietic medium — with SCF in the first two media and BMP4 in the last two held constant. Constraining the search space to 10 parameters is what makes a few iterations sufficient. The objective was the proportion of CD43-positive cells, read by flow cytometry at day 14 and scaled by viability.

The campaign ran three iterations: 100 randomly sampled conditions, then 78 and 72 proposed by batch Bayesian optimization, giving 246 unique conditions across 300 samples. Two results bear on how such a campaign should be read. The random first iteration already contained several conditions with a surprisingly large hematopoietic fraction, while most conditions failed to beat the standard protocol — so a good condition found in round one is evidence about the response surface's shape, not about the optimizer. And after three iterations most proposed conditions gave near-optimum outcomes, with conditions reaching roughly 90% efficiency, after which further sampling did not improve outcomes significantly. That plateau is the honest stopping criterion; iteration counts alone are not.

The campaign also returned biology rather than only a protocol. Unsupervised clustering of the flow cytometry data separated two divergent routes to CD43-positive cells, and the high-performing conditions showed distinct parameter patterns across phenotypic groups. Analysis of day-8 embryoid bodies linked the productive conditions to elongation and polarized SOX17 and RUNX1 expression downstream of CDX2, with both removal of CHIR and an increased CHIR concentration failing to induce CDX2 and elongation — an appropriate level of WNT activity, not a monotone more-is-better relationship. And the need for exogenous Activin A specifically in conditions with smaller aggregates connects to the gastruloid observation that endogenous Nodal activity rises with initial aggregate size (McNamara et al., *Nat. Cell Biol.* 2024): the supplement plausibly compensates for lower endogenous Nodal in small aggregates rather than driving a different fate. Reading an optimizer's output through a developmental framework is how a parameter set becomes a hypothesis.

## In-line and non-destructive readouts

The destructive readout is the binding constraint on iteration count, which motivates label-free measurement. Chung, Veret and colleagues applied confocal Raman microscopy to early otic induction, where the optimum is cell-line-specific because endogenous BMP4 differs between lines: too little drives neural fate, too much drives surface epidermis, and the otic window is in between (2026, bioRxiv 10.64898/2026.06.24.734338).

Three hiPSC lines with qPCR-confirmed differences in endogenous BMP4 were differentiated across 0–5 ng/mL exogenous BMP4. The spread in outcome is the headline figure: the proportion of PAX2-positive otic progenitors ranged from roughly 9% to 77% across lines and conditions, with 1–2 ng/mL optimal for all three lines by immunostaining and expression. Raman spectra were analysed by principal component analysis and then by intensity ratios grouped into nucleic-acid, protein, lipid and collagen features, normalized to stable reference bands to reduce dependence on absolute intensity.

The result should be read at the strength the authors give it, which is modest. The variance explained by the discriminating components was low — 17.44% for PC1 in the most separable line, 8.19% in the second, and in the third only PC4 at 1.9% showed limited separation — and the authors say the separation should be interpreted cautiously and, in the third line, as weak. One feature was consistent across all three lines: nucleic-acid-associated signals rose with BMP4 concentration, with the otic window at intermediate levels. The protein, lipid and collagen features moved in opposite directions between lines, so they are line-specific signatures rather than universal markers of differentiation. Collagen assignments were inferred from spectral features rather than measured directly. The cells were fixed before imaging, so the non-destructive claim is not yet demonstrated in live cultures returned to culture, and the predictive performance of a Raman-based classifier has not been evaluated — the authors name larger datasets and supervised methods as future work.

That is roughly the state of in-line readouts for this problem: enough signal to discriminate conditions within a line, not yet a validated surrogate objective that an optimizer can run on.

## What a protocol transfers to

The optimization target is efficiency on the lines in hand, and three independent lines of evidence say that target does not generalize.

Line and clone identity is a large effect. Kidney organoid work found two of seven stem-cell lines producing no organoids at all, including one of two clonal lines from the same patient while the other succeeded (Ch. 293). In otic induction the optimal exogenous BMP4 differs by line because the endogenous level does. In the haematopoietic campaign, generalization across lines was something to be demonstrated rather than assumed, and the optimized conditions were checked on multiple hiPSC lines for that reason.

Whether a line effect is even detectable depends on culture conditions unrelated to the line. In the kidney organoid models, cell line was significant for spheroids started from 100,000–200,000 cells and not for those started from 2,000–50,000, where experiment and seeding number dominated instead (Ch. 293). A protocol comparison that finds no line effect may have been run in the regime where the line term is not identifiable.

And fidelity to the target tissue does not move together with efficiency. A protocol can produce the expected cell type at high yield while that population remains transcriptionally immature or mismatched in regional identity, and across cardiac organoid protocols the per-cell-type rankings for maturity and for transcriptional identity did not agree (Ch. 578). Optimizing a marker-positive fraction optimizes the marker-positive fraction.

The corollary for experimental design is that the quantity to optimize should be stated as a scalar over the properties that matter — yield, maturity, regional identity, and transfer to at least one held-out line — rather than as marker positivity alone, which puts protocol optimization in the multi-objective setting of Ch. 459 rather than the single-objective one. Where a single objective is used anyway, held-out lines are the only check that distinguishes a protocol from a line-specific fit, and they belong in the campaign rather than after it.
