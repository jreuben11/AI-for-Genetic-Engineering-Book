# Chapter 275 - Conditional and Personalized Hybrid Models

- [Three ways to handle between-individual variation](#three-ways-to-handle-between-individual-variation)
- [The platelet case, in detail](#the-platelet-case-in-detail)
  - [The result, which is a result about data availability](#the-result-which-is-a-result-about-data-availability)
- [Glycemic dynamics](#glycemic-dynamics)
- [Covariates, parameters and causation](#covariates-parameters-and-causation)
- [Choosing](#choosing)

A hybrid model fitted to one subject describes that subject. The clinical and population problems need more: a model that holds across individuals while admitting that individuals differ, and that predicts a new individual's trajectory from sparse data on that individual. Three constructions address this, and which one works depends almost entirely on how much data each individual supplies.

## Three ways to handle between-individual variation

**Per-individual models.** Fit a separate model to each subject, with regularization toward population values to keep parameters physiologically plausible. Maximum flexibility per subject; requires enough data per subject; no information is shared except through the regularizer.

**Mixed-effects models.** The pharmacometric standard: parameters are individual draws from a population distribution, $\theta_i = \theta_{\mathrm{pop}} \cdot e^{\eta_i}$ with $\eta_i \sim \mathcal{N}(0, \Omega)$, and covariates enter as fixed effects on $\theta_{\mathrm{pop}}$. Information is shared, sparse individuals shrink toward the population, and the variance components are themselves estimates of how much individuals differ. Extending this to hybrid models gives *deep nonlinear mixed-effects* modelling, in which a learned component replaces an uncertain mechanistic term while the random-effects structure is retained; Martensen and colleagues used exactly this to replace the feedback mechanism in an acute myeloid leukaemia model and then applied symbolic regression to the learned term (bioRxiv 2024.06.17.599366). Nonparametric variants place Gaussian-process priors on the individual deviations rather than assuming a parametric random-effects distribution (arXiv:2605.13088), which matters when the population is multimodal.

**Conditional hybrid models.** One model for the whole population, with the learned component taking individual covariates as additional inputs: $U(x, c; \phi)$ where $c$ is age, dose, genotype, baseline measurement. The network learns how the uncertain mechanism varies across individuals. This shares information maximally and succeeds only to the extent that the recorded covariates actually carry the between-individual variation — if the relevant variation is unmeasured, the conditional model learns the population average and the residual variation becomes noise.

The three are combinable: a conditional learned term plus mechanistic random effects is the construction that scales to a cohort while retaining per-individual fit.

```python
import jax
import jax.numpy as jnp
import equinox as eqx
import diffrax as dfx

jax.config.update("jax_enable_x64", True)


class ConditionalHybrid(eqx.Module):
    """Population hybrid model: a covariate-conditioned learned term plus
    log-normal random effects on the mechanistic parameters.

    The learned term sees (state, covariates); the random effects absorb the
    between-individual variation the covariates do not explain. Fitting both
    without a penalty on eta lets the random effects absorb everything, so the
    population prior on eta is load-bearing, not decoration.
    """
    net: eqx.nn.MLP
    log_theta_pop: jnp.ndarray          # population mechanistic parameters
    log_omega: jnp.ndarray              # random-effect scales (one per parameter)
    eta: jnp.ndarray                    # (n_subjects, n_params) individual deviations
    a_pos: float                        # non-negativity factor

    def __init__(self, key, n_subjects, n_params, n_states, n_cov,
                 width=16, depth=2, a_pos=0.005):
        self.net = eqx.nn.MLP(n_states + n_cov, 1, width, depth,
                              activation=jnp.tanh, key=key)
        self.log_theta_pop = jnp.zeros(n_params)
        self.log_omega = jnp.full(n_params, jnp.log(0.3))
        self.eta = jnp.zeros((n_subjects, n_params))
        self.a_pos = a_pos

    def theta(self, i):
        return jnp.exp(self.log_theta_pop + self.eta[i])

    def learned_term(self, state, cov):
        """Multiplying by tanh(a * x) forces the learned term to vanish as the
        state approaches zero, which keeps the state non-negative without a
        penalty term (the n-UDE construction)."""
        raw = self.net(jnp.concatenate([state, cov]))[0]
        return jnp.tanh(self.a_pos * state[0]) * raw

    def rhs_factory(self, i, cov, drug):
        theta = self.theta(i)

        def rhs(t, y, args):
            P, T1, T2, T3, C = y
            k_tr, gamma, C0 = theta[0], theta[1], theta[2]
            e = drug(t)
            feedback = k_tr * P * (1.0 - e) * (C0 / C) ** gamma
            dP = feedback - k_tr * P + self.learned_term(y, cov)
            return jnp.array([dP,
                              k_tr * (P - T1),
                              k_tr * (T1 - T2),
                              k_tr * (T2 - T3),
                              k_tr * T3 - k_tr * C])
        return rhs


def smoothed_mse(pred, obs, ts_pred, ts_obs, w=0.3):
    """Compare the prediction at t-1, t and t+1 against the observation at t.

    Clinical records frequently lack exact measurement times, so penalizing a
    prediction that is right but offset by a day is penalizing the record, not
    the model. Weights are 1.0 at t and w at the neighbours.
    """
    idx = jnp.searchsorted(ts_pred, ts_obs)
    idx = jnp.clip(idx, 1, ts_pred.size - 2)
    at = pred[idx]
    before = pred[idx - 1]
    after = pred[idx + 1]
    return jnp.mean((obs - at) ** 2
                    + w * ((obs - before) ** 2 + (obs - after) ** 2))


def population_objective(model, subjects, simulate, lam_net=1.0):
    """Data term over subjects, plus the random-effect prior and network penalty."""
    data = 0.0
    for i, s in enumerate(subjects):
        pred = simulate(model.rhs_factory(i, s["cov"], s["drug"]), s["y0"], s["ts"])
        data += smoothed_mse(jnp.log(pred[:, 4]), s["log_obs"], s["ts"], s["ts_obs"])
    omega = jnp.exp(model.log_omega)
    eta_prior = 0.5 * jnp.sum((model.eta / omega) ** 2
                              + 2.0 * model.log_omega)
    leaves = jax.tree_util.tree_leaves(eqx.filter(model.net, eqx.is_array))
    n_nn = sum(x.size for x in leaves)
    net_pen = sum(jnp.sum(x ** 2) for x in leaves) / n_nn
    return data + eta_prior + lam_net * net_pen
```

The `tanh(a * state)` factor in `learned_term` is the non-negative-UDE construction (Philipps et al., *IFAC-PapersOnLine* 2024): the learned contribution is forced to vanish as the state goes to zero, so no network output can push the state negative. The factor $a$ is a hyperparameter; in the platelet application below it was set to 0.005 by hyperparameter optimization.

## The platelet case, in detail

Chemotherapy-induced thrombocytopenia is the best-documented test of personalized hybrid modelling, because the mechanistic baseline is standard, the inter-patient variability is the clinical problem, and a large trial cohort exists.

Steinacker, Kheifetz and Scholz (arXiv:2505.21204) built hybrid and purely data-driven models for individual platelet trajectories under CHOP-like chemotherapy and compared them against established mechanistic models on 360 patients from the NHL-B trial, comprising 52,800 individual measurements.

**The mechanistic base** is the Friberg model (*Journal of Clinical Oncology* 2002): a proliferating compartment $P$, three transit compartments representing maturation, and circulating cells $C$, with feedback $(C_0/C)^\gamma$ from circulating cells onto proliferation, drug effect as a step function proportional to dose, and all rate constants set equal to reduce the parameter count. Its restricted dynamics — a decline followed by a recovery — is the limitation: it cannot represent long-term cumulative toxicity or irregular trajectories.

**The hybrid variants** target the feedback term, on the argument that it is the mechanism least well understood:

$$\frac{dP}{dt} = k_p P (1 - E_{\mathrm{drug}})\left(\frac{C_0}{C}\right)^\gamma - k_{\mathrm{tr}}P + \tanh(aP)\,\mathrm{NN}(P, C, E_{\mathrm{drug}}) \quad \text{(UDE-add)}$$

$$\frac{dP}{dt} = \tanh(aP)\,\mathrm{NN}(P, C, E_{\mathrm{drug}})(1 - E_{\mathrm{drug}}) - k_{\mathrm{tr}}P \quad \text{(UDE-rep)}$$

**The training strategy differs between them**, and the difference is instructive. For UDE-add the patient-specific Friberg parameters transfer directly, so the procedure is: fit Friberg, then train the network with the mechanistic parameters included for joint refinement. For UDE-rep the Friberg parameters do not transfer, because the term they parameterize no longer exists — so the network is first trained on the *Friberg model's own solution* for that patient, as synthetic data, and then fine-tuned on the real measurements. Pretraining the learned term against the mechanistic term it replaces (Ch. 273) is here a necessity rather than a convenience.

**The data-driven comparator** is a NARX network with gated recurrent units, pretrained on multiple simulated therapy scenarios generated from the patient-specific Friberg model and then fine-tuned on real data.

**The objective** is a smoothed mean squared error that compares predictions at $t-1$, $t$ and $t+1$ against the observation at $t$ with weights 1 and 0.3, because exact measurement times are frequently unavailable in clinical records.

### The result, which is a result about data availability

Patients were stratified by cycle duration (14 versus 21 days, with 14-day schedules producing more strongly fluctuating dynamics) and by data density, giving four groups: De14 ($N=62$), De21 ($N=73$), Sp14 ($N=96$) and Sp21 ($N=129$). Models were trained on one to five cycles and evaluated on the subsequent cycles.

- **With dense data, the purely data-driven model won.** ARX-GRU outperformed everything on De14, significantly from three training cycles onward, and on De21 from three cycles onward. The margin was largest for the high-risk patients with deep nadirs and irregular trajectories — precisely the patients the mechanistic models fail on, and precisely the patients who matter clinically.
- **With sparse data or few cycles, mechanistic and hybrid models won.** For Sp14 the refined Henrich mechanistic model was generally superior; for one or two training cycles across groups, mechanistic or hybrid models were best. With one cycle the ARX-GRU, under its regularization, predicted a near-constant trajectory.
- **The hybrids outperformed the plain Friberg model and matched the refined mechanistic models** — and did so *without the additional biological assumptions* those refinements introduce. That is the hybrid's actual contribution here: it bought the performance of a hand-refined mechanism without having to commit to the refinement.
- **The data requirement for the data-driven model is concrete**: at least two, preferably three, treatment cycles with at least three measurements per cycle, covering the initial decline, the nadir and the recovery.

The authors' stated limitation is the one to carry forward: because both hybrids are minor modifications of the Friberg structure, their solutions remain close to Friberg's, especially under sparse data. A learned term attached to one mechanism inherits that mechanism's restricted dynamics.

**The compute is worth recording** as a realistic estimate of what this costs. Per patient and data scenario: minutes for a mechanistic fit, 15–20 minutes for a hybrid (up to three hours in extreme cases). In total across 360 patients and all scenarios: 182 core hours for all mechanistic models, 1.4k for UDE-add, 3.1k for UDE-rep, 1.5k for ARX-GRU — and **101k core hours in total including hyperparameter optimization and failed attempts**. The multi-start and hyperparameter search of Ch. 273 is where the compute goes, by a factor of roughly twenty over the final fits.

## Glycemic dynamics

The same architecture appears in type 1 diabetes, where a compartmental model of insulin and glucose kinetics is standard and the uncertain parts are the individual's insulin sensitivity, meal absorption and exercise response. Physiological-model-based neural networks retain the compartmental structure and learn the uncertain response functions (arXiv:2610.15456); physiologically constrained network twins impose the same constraints on a generative simulator of glucose trajectories (arXiv:2508.05705).

The structural situation differs from the platelet case in a way that changes the trade-off: continuous glucose monitoring supplies measurements every five minutes, so the data density is three to four orders of magnitude higher per individual. That moves the problem into the regime where the data-driven model wins, which is consistent with the platelet finding rather than contradicting it. Where the mechanistic structure continues to earn its place is in enforcing physiological consistency — glucose cannot go negative, insulin on board decays at a known rate, a bolus has a known absorption profile — which a free-form forecaster will violate in exactly the excursions that matter.

## Covariates, parameters and causation

A conditional hybrid model learns a mapping from covariates to behaviour. Whether that mapping is causal is a separate question with practical consequences.

A covariate that *predicts* an individual's parameter supports prediction for a new individual with that covariate value. A covariate that *causes* the parameter additionally supports intervention: changing it changes the trajectory. Dose is causal by construction, since it was assigned. Baseline platelet count is not: it is a consequence of the same underlying marrow state that determines the response, so a model conditioned on it predicts well and cannot be used to reason about what would happen if the baseline were different.

Hybrid causal modelling keeps the distinction explicit by separating assigned interventions from observed covariates in the model's structure, and by restricting counterfactual queries to the intervention arguments. The full treatment of what a causal estimate and a simulated trajectory each establish is Ch. 306.

## Choosing

| Situation | Construction |
|---|---|
| Many measurements per individual, few individuals | Per-individual hybrid, or a purely data-driven model |
| Few measurements per individual, many individuals | Mixed-effects hybrid, with shrinkage |
| Prediction for a new individual from covariates alone | Conditional hybrid |
| Between-individual variation not captured by recorded covariates | Random effects, not conditioning |
| Need to reason about intervention | Mechanistic parameters on the intervention path; learned terms elsewhere |

The decision rule that the platelet study establishes empirically: count the measurements per individual that cover the dynamic feature of interest. Below roughly three per cycle, mechanistic structure is carrying the prediction and a learned component should be minor and constrained. Above it, the learned component earns its flexibility, and for the irregular individuals it is the only thing that works.
