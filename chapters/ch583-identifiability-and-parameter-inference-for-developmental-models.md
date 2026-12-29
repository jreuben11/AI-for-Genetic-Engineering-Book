# Chapter 583 - Identifiability and Parameter Inference for Developmental Models

- [Two kinds of identifiability, and a third](#two-kinds-of-identifiability-and-a-third)
- [Model selection breaks before inference does](#model-selection-breaks-before-inference-does)
- [Inference when the likelihood is intractable](#inference-when-the-likelihood-is-intractable)
- [Diagnosing an unidentifiable fit](#diagnosing-an-unidentifiable-fit)

A developmental model is fitted to data of a particular kind: a handful of time points, often from fixed samples, with a readout that is a projection of the state rather than the state itself. The parameters of interest — diffusion coefficients, production and degradation rates, adhesion energies, proliferation rates — are mostly not measured directly, and the question of whether the available data could determine them even in principle is separate from, and prior to, the question of whether a particular fitting procedure finds them.

The parameter problem for reaction-diffusion models is raised in Ch. 288 and the measurement and modelling chapters of this track (Ch. 564 through Ch. 577) supply the data these models are fitted to. This chapter is about the inference itself: what structural and practical identifiability mean for these models, what happens to model selection when they fail, how inference proceeds when the likelihood is intractable, and how to recognize a fit that has not determined what it appears to have determined.

## Two kinds of identifiability, and a third

*Structural* identifiability asks whether distinct parameter values produce identical observable dynamics, and so remain indistinguishable given unlimited noiseless data. It is a property of the model and the choice of observables, settled by algebra rather than by data. *Practical* identifiability asks whether parameters can be reliably estimated from the finite, noisy data actually available. Structural identifiability is the precondition: it should be assessed before practical identifiability analysis and before any fitting (Loman, Browning and Baker, arXiv:2606.30289).

The differential algebra approach makes the structural question concrete by eliminating unobserved state variables through repeated differentiation and substitution, producing an input-output equation in the observed variables, their derivatives, and the unknowns. Normalizing so that the highest-order derivative has coefficient one, the coefficients of that equation are taken to be identifiable, and whatever combinations of parameters they contain are what the data can determine. For
$$\dot{X}_1 = -aX_1 + bX_2, \qquad \dot{X}_2 = cX_1 - dX_2$$
with only $X_1$ observed, elimination gives $\ddot{X}_1 + (a+d)\dot{X}_1 + (ad - bc)X_1 = 0$, so $a + d$ and $ad - bc$ are identifiable and the four individual parameters are not. Knowing $d$ makes $a$ identifiable, and the product $bc$, but still not $b$ and $c$ separately.

Which variable is observed decides the answer. In a mutual activation loop
$$\dot{X}_1 = f(X_2) - cX_1, \qquad \dot{X}_2 = X_1 - dX_2$$
observing only $X_1$ makes $f$, $c$ and $d$ all identifiable provided $f$ is locally invertible, $d \neq 0$ and $f$ is non-affine; observing only $X_2$ leaves $f$ non-identifiable, with only $c + d$ and $f(X_2) - cdX_2$ recoverable. Non-identifiability of this kind can be resolved without new dynamic data: if only $X_2$ is observed but the initial conditions of both variables are known, everything becomes identifiable. This is the most useful practical consequence of a structural analysis — it says what else to measure, and sometimes the answer is an initial condition rather than a time course.

The third kind matters because developmental modelling increasingly embeds learned functions inside mechanistic equations (Ch. 447). *Functional* identifiability asks whether an unknown function, not a parameter, can be recovered. The generalization is not a change of dimensionality: it introduces failure modes with no parametric analogue, including entanglement between an unknown function and a parameter, entanglement between two unknown functions, and non-identifiability when the only unknown is a single function.

The result that bears directly on hybrid modelling practice is the simplest. For a scalar model $\dot{X} = f(X) + g(X; p)$ with $f$ unknown and $g$ a known form with at least one unknown parameter, $f$ is structurally non-identifiable: for any admissible $(f_1, p_1)$, the choice $f_2(X) = f_1(X) + g(X; p_1) - g(X; p_2)$ with any $p_2$ gives identical dynamics, because the unknown function absorbs arbitrary changes in the parametric term. Data constrain only the sum. Meanwhile a neural ODE, in which every right-hand side is an unknown function of the full state, is structurally identifiable if and only if the full state vector is observable. Putting these together: in several fully observed non-identifiable hybrid models, the identifiable expressions are exactly the right-hand-side expressions, so "proposing a hybrid formulation therefore contributes no mechanistic knowledge at all: fitting the ODE model incorporating unknown functions to data is equivalent to fitting a fully data-driven neural ODE." A hybrid model that cannot be distinguished from a black box has bought interpretability on paper only, and functional identifiability analysis is what tells the two cases apart.

Two further forms are worth recognizing in a diagnostic context. A function can be identifiable only up to a scaling of its argument — for $\dot{X}_1 = f(X_2) - X_1$, $\dot{X}_2 = (X_1 - 1)X_2$ with only $X_1$ observed, $f_2(X_2) = f_1(X_2/k)$ gives identical dynamics for any non-zero $k$. And global and local identifiability differ for functions as they do for parameters: in $\dot{X} = f(X) + 1/f(X)$, $f$ is determined pointwise only up to the two-element class $\{f, 1/f\}$, which smoothness constrains but does not resolve. The authors note that automated tooling exists for structural parameter identifiability but not yet for the functional case, and that how the differential algebra approach scales to larger models is unclear.

## Model selection breaks before inference does

The consequence of non-identifiability that is most often missed is not a wide confidence interval but a wrong model.

Foo and colleagues tested whether standard Bayesian model selection survives practical non-identifiability (arXiv:2605.19807). The Bayesian information criterion approximates the model evidence under assumptions that non-identifiability violates twice over: its derivation drops terms of order one on the assumption that the number of observations is large, which biological datasets rarely satisfy, and practical non-identifiability is typically associated with near-zero eigenvalues of the Hessian, so ignoring the log eigenvalues compromises the approximation. Both the BIC and the Laplace approximation rest on the posterior being approximately Gaussian, and non-identifiable posteriors are characteristically funnel- and ridge-shaped.

The coral regrowth example makes it concrete. Three sigmoid growth models — logistic, Gompertz and Richards' — were fitted to 11 time-course measurements of hard coral cover over a decade. Under the logistic model, posterior densities are peaked and the priors are near constant over the posterior's effective domain. Under Richards', the posterior and prior densities are similar over the posterior's effective domain for $r$, $C(0)$ and $\beta$, and the 95% probability region of the Laplace approximation misses large parts of the bivariate posterior marginals involving those parameters. The BIC overestimated the posterior probability of the logistic model, plausibly because it underestimates the evidence of the Gompertz and Richards' models for exactly this reason.

The second study generalizes it. Across 2,816 dataset-model pairs from an insect life-stage model, the proportion of log-evidence estimates within 0.1 of a bridge-sampling gold standard was 38% for Laplace importance sampling, 55% for standard adaptive multiple importance sampling and 98% for the authors' robust variant; in total variation distance from the gold-standard model posterior, standard AMIS averaged 0.11 and robust AMIS 0.013. Quantifying identifiability as the maximum ratio of posterior to prior parameter standard deviation, bias in evidence estimation grew and effective sample size fell as that ratio rose. About half the pairs had ratios between 0.5 and 0.6, which the authors read as one-sided identifiability, noting that a standard half-normal has standard deviation 0.6. The directional conclusion is the one to carry: BIC, Laplace importance sampling and standard AMIS all underestimate the posterior probability of models whose parameters are poorly identified, and since probabilities sum to one, correspondingly overestimate models whose parameters are well identified. Model selection is biased toward identifiable models, which is a bias toward simpler mechanisms regardless of the evidence.

Their practical recommendations are short. Check identifiability before trusting a BIC-based ranking. Where cost allows, use an evidence estimator that explores the posterior properly, such as bridge sampling with MCMC. Diagnose importance-sampling runs by effective sample size, while remembering that ESS is imperfect — if a poorly covered region is never sampled at all, the reported ESS can be misleadingly large. And note that a non-identifiable model can still have predictive power provided the uncertainty in its non-identifiable parameters is propagated correctly, so preferring identifiable models is a choice to be made explicitly rather than smuggled in through an information criterion.

```python
# Practical identifiability diagnostics for a fitted model: the profile
# likelihood for each parameter, the posterior-to-prior standard deviation ratio
# as a cheap screen, and the Hessian eigenvalue spectrum. These answer different
# questions and disagreeing answers are informative: a flat profile with a
# well-conditioned Hessian means the non-identifiability is non-local.
import jax
import jax.numpy as jnp
import jax.scipy.optimize as jopt

jax.config.update("jax_enable_x64", True)


def profile_likelihood(nll_fn, theta_hat, index, grid, max_iter=200):
    """Profile the negative log likelihood along one parameter: fix theta[index]
    at each grid value and re-optimize the rest. A profile that stays flat as the
    parameter moves far from its estimate is the signature of non-identifiability,
    and it is visible here while a single Hessian at the optimum can miss it,
    because the flat direction need not be a straight line in parameter space.

    Returns the profile and the threshold for a (1 - alpha) confidence interval
    from the chi-squared approximation with one degree of freedom."""
    mask = jnp.arange(theta_hat.shape[0]) != index

    def partial_nll(free, fixed_value):
        theta = jnp.zeros_like(theta_hat).at[index].set(fixed_value)
        theta = theta.at[jnp.where(mask, size=theta_hat.shape[0] - 1)].set(free)
        return nll_fn(theta)

    free0 = theta_hat[mask]

    def one_point(value):
        res = jopt.minimize(partial_nll, free0, args=(value,), method="BFGS",
                            options={"maxiter": max_iter})
        return res.fun

    return jax.vmap(one_point)(grid)


def profile_flatness(profile, nll_hat, threshold=1.92):
    """Fraction of the profiled grid that stays within the 95% threshold
    (1.92 = 0.5 * chi2_{1, 0.95}). A value near 1 means the data do not
    constrain the parameter over the range examined; a value near 0 means the
    grid was too narrow to say anything and should be widened before concluding
    the parameter is identifiable."""
    inside = (profile - nll_hat) <= threshold
    return jnp.mean(inside.astype(jnp.float64))


def posterior_prior_sd_ratio(posterior_samples, prior_sd):
    """Per-parameter ratio of posterior to prior standard deviation. Near 1 the
    data were uninformative about that parameter; the maximum over parameters is
    the single number to report beside any model-selection result, because
    evidence estimators degrade as it approaches 1."""
    post_sd = jnp.std(posterior_samples, axis=0, ddof=1)
    return post_sd / prior_sd


def hessian_spectrum(nll_fn, theta_hat):
    """Eigenvalues of the Hessian at the optimum, with the sloppiness ratio.
    Near-zero eigenvalues are the local signature of non-identifiability and are
    exactly what the BIC's derivation discards, which is why a BIC-based ranking
    should not be trusted when this spectrum is wide."""
    h = jax.hessian(nll_fn)(theta_hat)
    h = 0.5 * (h + h.T)
    eig = jnp.linalg.eigvalsh(h)
    pos = jnp.clip(eig, 1e-30)
    return {
        "eigenvalues": eig,
        "condition_number": pos.max() / pos.min(),
        "n_nonpositive": jnp.sum(eig <= 0),
        # Direction of the flattest mode, which names the parameter combination
        # the data leave undetermined.
        "flattest_direction": jnp.linalg.eigh(h)[1][:, 0],
    }
```

## Inference when the likelihood is intractable

Spatial and stochastic developmental models have no tractable likelihood: the simulator is stochastic, the state is high-dimensional, and the observable is a low-dimensional projection. Inference therefore proceeds by comparing simulated to observed summaries, and the choice of summary is where most of the information is gained or lost.

Ramirez-Sierra and Sokolowski compared a deep-learning and a classical workflow on exactly this problem, inferring parameters of spatial-stochastic gene regulation models of inner cell mass lineage differentiation in the mouse blastocyst (arXiv:2407.10938). The system is a good test case: epiblast and primitive endoderm proportions emerge reproducibly at a roughly 2:3 ratio, driven by Nanog and Gata6 self-activation with mutual repression plus an FGF4-mediated feedback loop, with no positional information stored in the pattern and no maternal cues, and the proportioning has been observed to be robust in vivo, in vitro and in organoids. The simulator is event-driven, built on the Next Subvolume Method under the reaction-diffusion master equation formalism, with cells as well-mixed reaction voxels coupled by stochastic diffusive jumps of FGF4. Two models were fitted: a four-parameter cell-autonomous variant without cell-cell communication, and the 19-parameter biologically relevant variant that relies on it. Priors were multivariate uniform with ranges set from the literature and from similar systems — which is the usual honest position, since most of these biochemical parameters have been experimentally inaccessible.

On summary statistics the authors are explicit about the trade-off. Raw high-dimensional trajectories are unusable for inference, and automatic feature extraction by PCA or neural embedding offers no assurance of finding necessary and sufficient statistics, so they handcraft a pattern-score function from three empirical characteristics of the system and condense it to a single meta score. The cost is that the posterior is conditioned on a designed summary rather than on the data, which is the same caveat that applies to the topological descriptors used for organoid morphology (Ch. 578), where sufficiency for shape is at least provable.

At equal compute — four rounds, 100,000 simulations per round, two independent runs of each workflow — both methods recovered parameter sets reproducing the target proportioning behaviour. The simulated-annealing workflow had an accuracy edge on the toy model with precision identical; on the 19-parameter model, both found solutions reproducing the target behaviour but their inferred parameter sets and posteriors were perceptibly distinct, even between runs of the same workflow, with intra- and inter-method distances between parameter sets correlating strongly with distances between marginal posteriors. That is the finding to carry forward: two correct-looking fits of the same spatial-stochastic model to the same data can occupy different regions of parameter space, and the discrepancy between runs is a property of the posterior rather than of the optimizer.

The advantage of the neural workflow is in what it returns. The annealing workflow collected roughly 50,000 posterior samples out of a million per run consistent with high optimality scores, so the high-dimensional posterior is characterized by a restricted sample; the neural density estimator acts as a surrogate for the simulator and supplies effectively unlimited posterior samples once trained, which is what makes compensation mechanisms between parameters and estimation uncertainty measurable at negligible marginal cost. For developmental models, where compensating parameters are the normal case rather than the exception, that is usually the deciding consideration.

## Diagnosing an unidentifiable fit

The practical question is how to tell, for a fit in hand, whether the parameters are determined. Four checks cover most cases, and they are complementary rather than redundant.

Compare the posterior with the prior. Where the data are uninformative over a range, the likelihood varies slowly and the posterior density is approximately proportional to the prior, so similarity between the two over the posterior's effective domain is the Bayesian signature of practical non-identifiability. Reported as the maximum ratio of posterior to prior standard deviation across parameters, it is one number, it costs nothing once samples exist, and it is the number that predicts whether evidence estimates can be trusted.

Profile the likelihood. Fixing one parameter and re-optimizing the rest traces the data's constraint on that parameter along a curve rather than along a straight line, which is what distinguishes it from reading off a Hessian at the optimum. A profile that remains flat over a wide range says the parameter is not determined; a profile that is flat only in one direction says it is one-sidedly determined, which is the commonest case in practice.

Look at the Hessian spectrum. Near-zero eigenvalues are the local signature, the eigenvector of the flattest mode names the undetermined parameter combination, and the width of the spectrum is the quantity whose neglect makes the BIC unreliable.

Check whether a trajectory would resolve it. In the pancreatic organoid inference of Ch. 578, cell-cycle time and osmotic pressure trade off compensatorily from a single morphological snapshot — a young organoid with a short cycle resembles an older one with a longer cycle — and using the full developmental trajectory resolves much of the ambiguity. Before adding parameters or changing inference methods, it is worth asking whether the non-identifiability is a property of the model or of the experimental design, because a structural analysis will sometimes answer that an initial condition is what is missing.

Two cautions attach to all four. Effective sample size can be misleadingly large when a poorly covered region of the posterior is never sampled, so it is a necessary and not a sufficient diagnostic. And none of these checks is a substitute for the structural analysis, which should come first: a parameter that is structurally non-identifiable will not become identifiable with more data, and discovering that after a large simulation campaign is the expensive way to learn it.
