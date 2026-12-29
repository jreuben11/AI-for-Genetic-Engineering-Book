# Chapter 585 - Development as a Design Target

- [What is controllable](#what-is-controllable)
- [The precision budget](#the-precision-budget)
- [What the organoid scale fixes and what it does not](#what-the-organoid-scale-fixes-and-what-it-does-not)
- [What is out of reach](#what-is-out-of-reach)

Ch. 510 sets out what an organismal CAD system would need — a parameterization of form that development can reach, a forward model with an uncertainty estimate, an inverse method that respects locality, and a validation path — and concludes that where the programme is already operating is at the tissue and organoid scale, where form is simple enough to measure, the developmental programme short enough to simulate, and the experiment takes days rather than years. Ch. 539 poses the inverse problem for anatomical shape. This chapter audits the four requirements against what the preceding chapters of this track actually supply, and states what the resulting precision is.

The short version is that the parameterization exists and is narrow, the forward model exists and its uncertainty estimate is the honest part, the inverse method works by search over a small handle set rather than by gradient, and the validation path is the one component the tissue scale genuinely fixes.

## What is controllable

Three distinct control results are available, and they do not agree about how hard the problem is, because they address different objects.

The expression level of a single regulatory factor is controllable, and the gain from controlling it is large but bounded. The pluripotency network analysis of Ch. 581 shows why indiscriminate overexpression is not a weak version of the right intervention: for a monotone network, a constant input can provably drive the state to the maximal state in the component-wise partial order but not necessarily to any other, and for the parameter configuration analysed no constant input exists that reaches the intermediate-Oct4 pluripotent state at all. High-gain feedback that holds the factor at a set point inside the target basin repairs this in principle, and in practice the best controller variant beat conventional overexpression roughly two-fold. But the efficiency achieved remained under 1% against the roughly 30% expected from cells that held the target level, because the population composition drifted as cells with higher Oct4 divided less often. Single-cell control was achieved; population control was not, and the gap between them was most of the outcome.

A spatial length scale is controllable, and predictably so. The synthetic patterning circuits of Ch. 579 produce a characteristic spacing that moves as designed: substituting a contact-dependent activator for a diffusible one compressed the spacing roughly 1.7-fold, raising inhibitor production reduced mean domain diameter from about 150 µm to about 50 µm, and shortening the inhibitor's diffusive reach reduced it from about 80 µm to about 50 µm. Those are three independent design handles acting on one output with the predicted sign, which is the strongest demonstration of design control anywhere in this track. What is not controllable in the same systems is long-range positional order: the patterns have a dominant spacing with limited order, and transcriptional heterogeneity alone is sufficient to reproduce that in simulation. A designer can specify how big the domains are and not where they are.

The route to a target structure is controllable through the kinetics rather than the endpoint. The core-shell results of Ch. 579 show a system whose global energy minimum is the target structure converging to it in only 11 of 100 simulated realizations and 6 of 40 experimental trials under constitutive adhesion, against 60 of 100 and 30 of 40 when adhesion is induced gradually by contact signalling. Specifying the target and the interaction strengths is not enough; the schedule by which the interactions are switched on decides whether the target is reached. This generalizes beyond adhesion as a design principle: where the landscape is rugged, the controllable variable is the rate at which it becomes rugged.

## The precision budget

What tolerance a design can be held to is set by three error sources that compose, and all three have measured values in this track.

Biological variance in the controlled quantity is small where the quantity is self-organized. Gastruloid pattern boundary positions have a positional error of 2–4% of system length, one to two cell diameters at an effective diameter of 13.5 µm, with proportions scaling with size so that relative position is preserved across a 2.3-fold length range (Ch. 578). That is the floor, and it is a good floor: a design specifying relative position along an emergent axis is specifying something the system controls to roughly single-cell precision.

Biological variance in the uncontrolled quantities is large and has structure. Shape and absolute size are not reproducible in the same systems, absolute size tracks the seeding number rather than self-regulating, and the between-experiment term never vanishes — same-day replicate plates are substantially more self-similar than experiments on different days (Ch. 578). Across kidney organoid protocols the technical variation exceeded the genotypic effect of the lines being compared, and whether a line effect is detectable at all depends on seeding density (Ch. 293). A design tolerance stated without a batch term is stated in the wrong units.

Model error is the term that fails first, and it fails discontinuously at the training boundary. The best-documented developmental predictor keeps its accuracy under rollout inside its training atlas and loses about half of it in held-out organoid systems; for perturbations held out entirely it did not beat the average effect of the training perturbations and gave sign-inverted predictions for two of five genes; for a dose level absent from training it was beaten by copying the response at the neighbouring dose; and over a short interval it was beaten by returning its input unchanged (Ch. 584). Inside the sampled space the forward model is usable. Outside it, the error is not merely larger — the sign is not reliable, which is the property that matters for design, because a design step needs a direction.

Parameter error compounds with measurement design rather than with sample size. In the organoid inference of Ch. 578, cell-cycle time and osmotic pressure trade off compensatorily from a single morphological snapshot and the ambiguity largely resolves on a trajectory; nearest-neighbour recovery on a parameter grid landed within one grid step for 52–57% of test images. A forward model parameterized from snapshots carries a compensating-parameter uncertainty that no amount of additional snapshots removes (Ch. 583).

```python
# An error budget for a morphological design target. The question it answers is
# not "how accurate is the model" but "given this model error, this batch
# structure and this many build-test cycles, what tolerance can the design be
# held to, and how many replicates does it take to see the designed effect".
# A design specification without these three terms is not a specification.
import jax.numpy as jnp
from jax.scipy.stats import norm


def achievable_tolerance(sigma_bio, sigma_batch, sigma_model, n_replicates,
                         n_batches, z=1.96):
    """Half-width of the interval the realized feature can be held within.

    sigma_bio is within-batch biological variation of the controlled feature,
    in the feature's own units -- for a pattern boundary, cell diameters.
    sigma_batch is the between-batch offset, which averages down with the number
    of independent batches and not with replicates inside one batch; this is why
    40 organoids on one plate buy less than 10 on each of four.
    sigma_model is the forward model's error on held-out predictions of the same
    feature, which does not average down at all, because it is a bias for a
    given design point rather than noise."""
    se = jnp.sqrt(
        sigma_bio**2 / n_replicates
        + sigma_batch**2 / n_batches
        + sigma_model**2
    )
    return z * se


def replicates_for_effect(effect, sigma_bio, sigma_batch, n_batches,
                          alpha=0.05, power=0.8):
    """Replicates per batch needed to detect a designed difference of `effect`.

    Model error is excluded here on purpose: it biases the predicted effect but
    not the measured comparison between two built designs, so a design can be
    tested far more precisely than it can be predicted. That asymmetry is the
    argument for building rather than for simulating further."""
    z_a = norm.ppf(1.0 - alpha / 2.0)
    z_b = norm.ppf(power)
    var_batch = sigma_batch**2 / n_batches
    need = 2.0 * (z_a + z_b) ** 2 * sigma_bio**2 / jnp.clip(
        effect**2 - 2.0 * (z_a + z_b) ** 2 * var_batch, 1e-12
    )
    # A non-positive denominator means the between-batch term alone exceeds the
    # effect: no number of replicates suffices and more batches are required.
    return jnp.where(
        effect**2 > 2.0 * (z_a + z_b) ** 2 * var_batch, jnp.ceil(need), jnp.inf
    )


def cycles_to_target(initial_error, target_error, per_cycle_gain):
    """Design-build-test cycles to bring the gap to target below tolerance,
    assuming each cycle multiplies the remaining error by per_cycle_gain.

    The useful output is usually the infinity: with a forward model whose error
    floor exceeds the tolerance, no number of cycles reaches it, and the budget
    says so before the cycles are spent."""
    return jnp.where(
        (per_cycle_gain < 1.0) & (target_error > 0),
        jnp.ceil(jnp.log(target_error / initial_error) / jnp.log(per_cycle_gain)),
        jnp.inf,
    )


def design_feasible(sigma_bio, sigma_batch, sigma_model, n_replicates,
                    n_batches, tolerance):
    """Report which term dominates, because that names the next experiment:
    model error means more training data at the design point, batch error means
    more independent runs, biological variance means more samples per run."""
    terms = {
        "biological": sigma_bio**2 / n_replicates,
        "batch": sigma_batch**2 / n_batches,
        "model": sigma_model**2,
    }
    tol = achievable_tolerance(sigma_bio, sigma_batch, sigma_model,
                               n_replicates, n_batches)
    dominant = max(terms, key=lambda k: float(terms[k]))
    return {
        "achievable_tolerance": tol,
        "feasible": bool(tol <= tolerance),
        "variance_terms": terms,
        "dominant_term": dominant,
    }
```

## What the organoid scale fixes and what it does not

Ch. 510's fourth requirement is a validation path, and its objection is that a morphological design is verified only by growing the organism, which takes a generation and cannot be parallelized the way a protein assay can. The tissue scale genuinely answers this. An organoid or gastruloid experiment takes days, hundreds run in parallel on a plate, and the readout is quantitative in a defined coordinate frame (Ch. 578). The cycle time problem is solved at this scale.

The other three requirements are only partly met. The parameterization that development can reach is, at this scale, a short list of handles rather than a space: initial cell number, morphogen identity and dose, the production rate and diffusive reach of a synthetic inhibitor, the schedule on which adhesion is induced. Each has a measured effect on a measured output. The list is not a parameterization of form, and whether these handles span anything a designer would want is exactly as unestablished here as Ch. 510 says it is for regulatory handles generally.

The forward model with an uncertainty estimate exists in two forms, and their uncertainty estimates are of different kinds. Mechanistic models of patterning and lumen formation come with posteriors that honestly report compensating parameters (Ch. 583), and their failure mode is identifiability rather than extrapolation. Learned developmental models come with held-out accuracy and fail at the training boundary (Ch. 584). Neither gives a calibrated predictive interval on a form.

The inverse method is search, as Ch. 510 anticipates. The clone library of Ch. 579 is a search over integration-site and copy-number variation that samples the parameter space nobody can dial directly — roughly 300 clones pre-screened to 13 in one case, 251 screened and 85 characterized in another. The protocol optimization of Ch. 580 is a search over a 10-parameter schedule, 246 unique conditions across 300 samples, reaching a plateau after three iterations. Both are the right method for a space with a handful of dimensions and no gradient. Neither scales to a parameterization of form, and the developmental-encoding locality result that Ch. 510 cites is the reason to expect it will not.

## What is out of reach

Five things, stated so that a reader can check whether they have changed.

Specifying where, rather than how big. Synthetic patterning produces a characteristic scale without long-range positional order, and the modelling says ordinary cell-to-cell expression heterogeneity is enough to account for that, so the natural order seen in development requires error-correcting mechanisms beyond the core circuit (Ch. 579). Until those are built, a design can specify a wavelength and not a layout.

Designing against a perturbation nobody has measured. The forward models extend a perturbation observed at some stages to stages where it was not observed. They do not predict the effect of a gene never perturbed in training, a morphogen dose absent from training, or a system outside the training distribution, and in the tested cases they do not merely lose accuracy but lose the sign (Ch. 584). Every design step therefore has to stay inside the measured envelope, which means the model prioritizes which of the measured combinations to try next rather than proposing new ones.

Controlling a population rather than a cell. The one case where single-cell control was engineered and measured left a roughly 30-fold gap between the efficiency achievable with the factor held at its target level and the efficiency achieved, because composition drifted (Ch. 581). Population-level control — growth-rate equalization, or coupling a state threshold to apoptosis — is named as what would close it and has not been demonstrated in this context.

Predicting a form rather than an expression profile. The benchmarks score transcriptomic agreement; the quantity a morphological design needs is whether a structure forms with the specified geometry, and no benchmark measures it (Ch. 584). Mechanistic inference recovers physical parameters from shape (Ch. 578), which is the inverse direction, and its forward simulator is expensive enough that approximate Bayesian computation with rejection was chosen specifically so one simulation library could be reused.

Anything about developmental potential. The governance criteria of Ch. 582 turn on whether a construct would develop further, and the available computational measurements are similarities to reference stages. A similarity is not a potential, the experiment that would establish potential for human material is prohibited, and no amount of atlas comparison substitutes. This is the one item on the list that is not a capability gap to be closed by better models.

What follows from the audit is narrower than Ch. 510's programme and firmer than it. At the tissue scale, with a handful of handles, a measured output, a forward model used inside its envelope and a build-test cycle of days, a quantity like a domain diameter or a pattern wavelength can be designed to a tolerance set mostly by the batch term. That is a real capability and it is what this track supports. The step from there to designing a form is the step Ch. 510 describes, and nothing in the measurements reported here shortens it.
