# Chapter 305 - QSP Meets Machine Learning

- [Surrogates](#surrogates)
- [Learned generation of virtual populations](#learned-generation-of-virtual-populations)
- [Hybrid models](#hybrid-models)
- [Differentiability as the enabling change](#differentiability-as-the-enabling-change)
- [Why the two communities have not merged](#why-the-two-communities-have-not-merged)

Three distinct couplings get called "QSP plus ML" and they have different purposes, different failure modes and different evidentiary standing. A **surrogate** replaces the ODE solver with a function approximator and changes nothing about the model. A **learned generator** replaces the sampling-and-selection machinery of virtual-population construction with amortized inference. A **hybrid model** puts a learned term inside the mechanistic equations, which changes the model itself. Only the third alters what the model claims.

## Surrogates

The motive is repeated evaluation. Virtual-population generation needs one optimization per plausible patient and 10<sup>5</sup>–10<sup>6</sup> of them (Ch. 302); trial simulation needs a full cohort per replicate and thousands of replicates (Ch. 304); global sensitivity analysis and optimal experimental design need more again. A QSP model that takes a second to integrate is unusable in all three.

The design question is what to emulate. Mapping parameters to a full trajectory is the general answer; mapping parameters directly to the scalar the decision depends on is the narrow one. **HyperSBINN** (Soukarieh, Hessler, Minoux, Mohr, Schmidt, Wenzel, Barbillon, Gangloff and Gloaguen; Sanofi and Paris-Saclay, arXiv:2408.14266) takes the general route for cardiac safety: a hypernetwork generates the weights of a systems-biology-informed network that solves a 14-state cardiac action-potential model for any drug configuration — five inputs, IC<sub>50</sub> values from 0.1 to 100 µM across ion channels and concentration from 0 to 4 µM — trained on 200,000 collocation times and 200,000 sampled configurations. Reconstructing a solution curve takes 1.8 × 10<sup>−2</sup> s against 3.2 × 10<sup>−1</sup> s for the ODE solver, roughly 20-fold. APD<sub>90</sub> extracted from the predicted voltage curve lies within 3.5 ms of the solver's for 75% of test configurations.

Two findings in that paper are more useful than the speedup. First, accuracy is not uniform over the input space: uniform collocation sampling leaves configurations where the prediction is poor, and the authors suggest adaptive sampling targeting high-ODE-loss regions. A surrogate's mean error over a uniform test set says nothing about its error where the downstream search will actually go. Second, the authors note that a random forest trained directly on APD<sub>90</sub> performs well at the biomarker task, because extracting APD<sub>90</sub> from a voltage curve requires accurate peak, trough and decay rate simultaneously, and errors in all three compound. If the decision depends on one scalar, emulate the scalar.

A twentyfold speedup is also worth reading plainly: it makes a one-second model a 50-millisecond model, which helps, and does not by itself make an intractable workflow tractable. Claims of several orders of magnitude generally come from emulating a scalar rather than a trajectory, or from comparing against an unoptimized solver.

```python
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel


class GatedSurrogate:
    """Emulator with a predictive-variance gate and solver fallback.

    The gate is what makes a surrogate safe in a pipeline: queries where the
    emulator is extrapolating are routed to the true solver instead of being
    answered confidently. Without it, surrogate error becomes a silent bias
    in whatever the surrogate feeds, and virtual-population tails are exactly
    where the emulator has least training support.
    """

    def __init__(self, solver, sd_threshold, kernel=None):
        self.solver = solver
        self.sd_threshold = sd_threshold
        self.kernel = kernel or (ConstantKernel() * Matern(nu=2.5) + WhiteKernel())
        self.gp = None
        self.X, self.y = [], []
        self.n_surrogate, self.n_fallback = 0, 0

    def fit(self, X, y):
        self.X, self.y = list(X), list(y)
        self.gp = GaussianProcessRegressor(kernel=self.kernel, normalize_y=True,
                                           n_restarts_optimizer=2)
        self.gp.fit(np.asarray(self.X), np.asarray(self.y))
        return self

    def __call__(self, theta, refit_every=200):
        mu, sd = self.gp.predict(np.atleast_2d(theta), return_std=True)
        if sd[0] <= self.sd_threshold:
            self.n_surrogate += 1
            return float(mu[0]), False

        value = float(self.solver(theta))     # fallback and learn from it
        self.n_fallback += 1
        self.X.append(np.asarray(theta))
        self.y.append(value)
        if self.n_fallback % refit_every == 0:
            self.fit(self.X, self.y)
        return value, True

    def calibrate_threshold(self, X_val, y_val, max_error):
        """Set the gate from a validation set, not by intuition.

        Picks the largest predictive SD at which the empirical error of
        surrogate-answered queries stays under max_error.
        """
        mu, sd = self.gp.predict(np.asarray(X_val), return_std=True)
        err = np.abs(mu - np.asarray(y_val))
        order = np.argsort(sd)
        best = 0.0
        for k in range(1, len(order) + 1):
            idx = order[:k]
            if err[idx].mean() <= max_error:
                best = float(sd[order][k - 1])
            else:
                break
        self.sd_threshold = best
        return best
```

The same gate makes a surrogate usable inside virtual-population generation without biasing the result: screen candidates with the emulator, confirm accepted candidates with the solver, and discard any whose true output falls outside the plausible region. Screening is lossless as long as confirmation is exhaustive on the accepted set, because the emulator can only cause false acceptances (which confirmation removes) and false rejections (which cost yield, not correctness). An emulator used *without* confirmation changes the plausible region to the emulator's version of it.

## Learned generation of virtual populations

The sampling literature in Ch. 302 solves an inference problem by repeated optimization. Amortized inference solves it once: train a network to map a target distribution, or a set of observations, directly to the posterior over parameters or trajectories, then evaluate it in a forward pass for any new study.

**Prior-Fitted Functional Flows** (Ojeda, Hartung, Huisinga, Jahn, Kavwele, Klose, Kumar, Sánchez and Faroughy; Potsdam, TU Berlin, FU Berlin, Bonn and Rutgers, arXiv:2604.17670) implement this for pharmacokinetics as a generative model over concentration *functions* rather than parameters. A flow-matching objective learns a transport vector field, parameterized by continuum-attention neural operators so that trajectories can be queried at arbitrary times, conditioned at two levels: study-level context (the whole cohort's sparse, irregular observations, entering through attention) and optionally an individual's observed prefix. With no prefix it synthesizes a virtual cohort; with a prefix it forecasts that individual's continuation with calibrated uncertainty. It is reported to outperform per-study nonlinear mixed-effects fitting, NODE-PK and the AICMET transformer on real datasets.

Two structural facts govern how to read this. Pretraining is on synthetic studies drawn from a hierarchical prior over compartmental PK models with stochastic time-varying parameters — so the learned prior *is* the mechanistic prior, and the contribution is amortizing inference under it, not adding biology. The authors state the limitation themselves. And the physiological realism of that synthetic prior was validated against a literature-mined corpus: 200 candidate bioequivalence publications from PubMed Central triaged to 114 clinical trials with structured extraction. That validation is what distinguishes the approach from asserting a prior; it is also the step most likely to be skipped when the method is reused.

The circularity to avoid is specific. Training a generator on a QSP model's own simulator output and then using it to produce virtual populations for that model reproduces the model's assumptions with extra variance and no additional constraint from data. The generator is informative only where the target distribution enters — through the conditioning context, as here, or through a likelihood on real observations.

## Hybrid models

Putting a learned term inside the equations is covered in Part XXXII; the pharmacology-specific instances and their failure mode belong here. Universal differential equations (Ch. 271) retain the known terms and learn only the uncertain ones, which in a QSP model almost always means the drug-effect term — exactly the position where a Hill function already sits as an admitted approximation. Universal physics-informed networks have been used to learn chemotherapy drug action in this slot (arXiv:2404.08019); inverse PINNs have been applied to PBPK brain models to recover parameters (arXiv:2509.12666); and multi-scale physiologically informed deep learning (arXiv:2602.18472) and dynamic graph networks over the PBPK compartment graph (arXiv:2510.22096) replace larger parts of the structure.

The honest reading of a learned drug-effect term is that it is a flexible dose–response surface with more parameters than a Hill function and no mechanistic interpretation, fitted to the same data. That is often an improvement in fit and occasionally in extrapolation, and it is not a mechanistic claim. The condition under which a hybrid model supports one at all is set out in Ch. 276, and the test that matters for QSP is extrapolation to a dose or regimen outside the training set, reported against the Hill-function baseline rather than against an unparameterized alternative.

Agentic equation discovery has begun to be applied to this problem — APOD (arXiv:2610.06227) uses reasoning-guided search to propose population ODEs for pharmacological digital twins — with the caveat from Ch. 274 that a recovered equation is not a mechanism.

## Differentiability as the enabling change

The practical bridge between the two fields is not a model but a property. Once a QSP model is written in a framework with automatic differentiation, calibration gets gradients, global sensitivity gets exact derivatives rather than finite differences, optimal experimental design becomes a tractable optimization, and surrogate training can use the solver's own Jacobian as a target. TenQSP (bioRxiv 10.64898/2026.11.25.769345) extends this to the structured-population PDE models common in pharmacometrics, where quantities are distributed over age, tissue position or phenotype rather than being well mixed, with verified differentiable implementations. The JAX and Julia SciML stacks (Ch. 301) provide the same property for ODE-based models, and adopting them is what makes everything above possible; it is also what moves the work out of the file formats and audit trails that regulatory submission expects.

## Why the two communities have not merged

ICH M15 lists AI/ML among the methods it covers (Ch. 304), so there is no formal barrier. The practical barrier is that the two fields hold models to incompatible standards. A machine-learning result is established by held-out predictive accuracy on a benchmark. A model-informed drug development submission is established by the M15 structure: a stated question of interest and context of use, a model-influence and model-risk rating, verification that the code is error-free, validation and applicability assessment proportionate to risk, and a Model Analysis Plan written before the analysis with a Model Analysis Report after it. Held-out accuracy is one input to the validation step and does not substitute for the rest.

Two consequences follow. A surrogate is the easiest coupling to submit, because the question of interest and context of use are unchanged and the evaluation reduces to showing that the emulator's error is small relative to the decision's tolerance over the region actually queried — which is what the gate above documents. A hybrid model is the hardest, because it changes the model structure and therefore the mechanistic argument, raising model influence without a corresponding increase in mechanistic justification. The empirical state of play matches: the PBPK virtual-twin review in Ch. 302 found no use of machine learning at all across its 22 studies, in a subfield where surrogate and amortized-inference methods have been available for years.
