# Chapter 556 - Animal Biomechanics and Locomotion

- [Forces, forms and the inverse problem](#forces-forms-and-the-inverse-problem)
- [Musculoskeletal models](#musculoskeletal-models)
  - [Hill-type muscle-tendon units](#hill-type-muscle-tendon-units)
  - [Muscle redundancy and static optimization](#muscle-redundancy-and-static-optimization)
  - [Building a model from imaging data](#building-a-model-from-imaging-data)
- [From tracked video to joint kinematics](#from-tracked-video-to-joint-kinematics)
- [Gait, dynamic similarity and the cost of transport](#gait-dynamic-similarity-and-the-cost-of-transport)
- [Locomotion as a constraint on viable morphology](#locomotion-as-a-constraint-on-viable-morphology)
- [Learned surrogates and differentiable simulation](#learned-surrogates-and-differentiable-simulation)
- [What validates a biomechanical model](#what-validates-a-biomechanical-model)

Biomechanics is where a genome's effect on morphology becomes a consequence for the animal. A skeletal proportion, a muscle insertion, a tendon's compliance or a cuticle's thickness changes what forces an animal can produce and survive, and therefore which movements remain available to it. For design work the relevant question is rarely whether a morphology can be built; it is whether the built morphology can move, bear load and feed itself. Simulation answers that question before an animal exists.

## Forces, forms and the inverse problem

A musculoskeletal model is a multibody system: rigid segments connected by joints, actuated by muscle-tendon units that span one or more joints, subject to gravity and contact forces. Two directions of analysis are used.

*Inverse dynamics* takes measured kinematics and external forces and computes the net joint torques that must have produced them. It requires no muscle model and no assumption about control, which makes it the most defensible step in the pipeline, and it is sensitive to segment inertial parameters and to differentiation noise in the kinematics.

*Forward dynamics* takes muscle activations and integrates the equations of motion to produce movement. It requires a complete muscle model and a controller, and it is the only direction that can predict the behaviour of a morphology that has never been measured — which is exactly what a design programme needs.

Between the two sits the indeterminacy that defines the field. A joint with one rotational degree of freedom may be spanned by several muscles, so net torque does not determine activation. Resolving activations from kinematics requires an additional criterion, and the choice of criterion is a modelling commitment rather than a measurement.

## Musculoskeletal models

### Hill-type muscle-tendon units

The Hill-type model represents a muscle-tendon unit as a contractile element in parallel with an elastic element, in series with a tendon. Active force is the product of activation, maximum isometric force, a force-length factor and a force-velocity factor. This structure captures the two nonlinearities that dominate behaviour: force falls away from optimal fibre length, and force falls as shortening velocity rises.

```python
import jax
import jax.numpy as jnp


def force_length(l_norm):
    """Active force-length curve, normalized fibre length -> fraction of F_max.

    A Gaussian in normalized length is the standard tractable approximation to
    the sarcomere overlap curve. Width 0.45 reproduces the usual plateau and
    descending limb; force is negligible below 0.5 and above 1.5 l_opt.
    """
    return jnp.exp(-((l_norm - 1.0) ** 2) / (2.0 * 0.45**2))


def force_velocity(v_norm):
    """Hill force-velocity curve, normalized by maximum shortening velocity.

    v_norm < 0 is shortening. Shortening follows the hyperbolic Hill relation
    with curvature a_f; lengthening saturates at f_ecc times isometric force,
    which is why eccentric contraction generates more force than the muscle can
    ever produce concentrically.
    """
    a_f, f_ecc = 0.25, 1.4
    shortening = (1.0 + v_norm) / (1.0 - v_norm / a_f)
    lengthening = f_ecc - (f_ecc - 1.0) * (1.0 - v_norm) / (1.0 + 7.56 * a_f * v_norm)
    return jnp.where(v_norm <= 0.0, jnp.clip(shortening, 0.0, None), lengthening)


def passive_force(l_norm, strain_at_fmax: float = 0.6):
    """Parallel elastic force: exponential above slack length, zero below.

    This term is what makes a limb hold a posture without activation, and it is
    the reason a model with correct active properties and no passive properties
    needs implausible co-contraction to stay still.
    """
    e = (l_norm - 1.0) / strain_at_fmax
    return jnp.where(l_norm <= 1.0, 0.0, (jnp.exp(5.0 * e) - 1.0) / (jnp.exp(5.0) - 1.0))


def mtu_force(activation, l_mt, v_mt, p):
    """Rigid-tendon muscle-tendon force in newtons.

    p: dict with f_max (N), l_opt (m), l_slack (m), v_max (l_opt/s),
    pennation (rad). The rigid-tendon assumption removes a stiff differential
    equation per muscle and costs accuracy mainly where tendon strain energy
    matters, which is precisely in bouncing gaits of large animals.
    """
    cos_a = jnp.cos(p["pennation"])
    l_fibre = (l_mt - p["l_slack"]) / cos_a
    l_norm = l_fibre / p["l_opt"]
    v_norm = (v_mt / cos_a) / (p["v_max"] * p["l_opt"])
    active = activation * force_length(l_norm) * force_velocity(v_norm)
    return p["f_max"] * (active + passive_force(l_norm)) * cos_a


def activation_dynamics(a, u, dt, tau_act: float = 0.01, tau_deact: float = 0.04):
    """First-order activation dynamics from neural excitation u to activation a.

    Deactivation is slower than activation in vertebrate muscle, which low-pass
    filters a controller's output and limits achievable movement frequency
    independently of any neural limit.
    """
    tau = jnp.where(u > a, tau_act, tau_deact)
    return a + dt * (u - a) / tau


mtu_force_batched = jax.vmap(mtu_force, in_axes=(0, 0, 0, None))
```

Maximum isometric force is the parameter that most determines model behaviour, and it is almost never measured directly. It is estimated from physiological cross-sectional area multiplied by a specific tension. That constant is species- and tissue-specific: a *Drosophila* leg model adopted 28 mN/mm², chosen to fall between measured values for fly jump muscle (37 mN/mm²) and indirect flight muscle (9 mN/mm²) (Özdil, Ning et al., 2025, arXiv:2509.06426). A fourfold uncertainty in specific tension propagates directly into every predicted force.

### Muscle redundancy and static optimization

Given joint torques from inverse dynamics, static optimization distributes them among muscles by minimizing a cost, conventionally the sum of squared or cubed activations, subject to the torque constraint. The cubed form is preferred on the argument that it approximates fatigue minimization and better reproduces measured activation onsets; neither form is derived from physiology.

```python
import numpy as np
from scipy.optimize import minimize


def static_optimization(tau, moment_arms, f_max, exponent: int = 3):
    """Distribute joint torques among muscles at one instant.

    tau: (n_dof,) net joint torques from inverse dynamics (N m).
    moment_arms: (n_dof, n_mus) moment arm of each muscle about each DoF (m),
        signed, from the model's geometry at the current pose.
    f_max: (n_mus,) force each muscle can produce at this pose, i.e. f_max
        already scaled by the force-length and force-velocity factors.

    Returns activations in [0, 1]. Infeasibility means the pose cannot generate
    the measured torque with the modelled muscles, which indicates an error in
    the geometry, the strength parameters or the kinematics, and is a more
    informative result than a converged fit.
    """
    n_mus = f_max.size
    A = moment_arms * f_max  # torque contributed per unit activation

    def cost(a):
        return float(np.sum(a**exponent))

    def jac(a):
        return exponent * a ** (exponent - 1)

    cons = [{"type": "eq", "fun": lambda a: A @ a - tau,
             "jac": lambda a: A}]
    res = minimize(cost, np.full(n_mus, 0.1), jac=jac, constraints=cons,
                   bounds=[(0.0, 1.0)] * n_mus, method="SLSQP",
                   options={"maxiter": 300, "ftol": 1e-9})
    return {"activation": res.x, "feasible": bool(res.success), "cost": res.fun}
```

Static optimization is instantaneous and therefore cannot represent tendon energy storage, co-contraction for stability, or history dependence. Where those matter, dynamic optimization over a whole movement cycle replaces it, at much greater cost.

### Building a model from imaging data

A model's geometry comes from imaging: micro-computed tomography or synchrotron X-ray for small animals, magnetic resonance imaging and dissection for large ones. Segmentation yields bone or cuticle meshes, joint centres and muscle attachment points and fibre paths. The remaining physiological parameters are optimized to reproduce measured kinematics.

The *Drosophila* foreleg model illustrates both the method and its honesty about uncertainty. Fifteen muscle-tendon units per foreleg — seven in the thorax, six in the coxa, two in the femur — covered twelve of the nineteen anatomically identified muscle groups, actuating seven degrees of freedom across three joints, with tibial and trochanteral muscles omitted because the imaging did not resolve them or their function was unclear. Parameters were fitted with a multi-objective genetic algorithm across two behaviours jointly, walking and antennal grooming, specifically to avoid overfitting to one; a three-degree-of-freedom joint required roughly eight hours of optimization and the full foreleg about twenty on a desktop processor. The authors report that the fitted moment arms reproduced opposing signs for flexors and extensors and identified the known dominant contributors to each joint motion, and they state as limitations both the scarcity of physiological measurements and the omission of contact forces, which means predicted activations do not reflect the demands of untethered locomotion (Özdil, Ning et al., 2025, arXiv:2509.06426). Similar models exist for rodents, primates, horses and ostriches; the fly is distinctive in having a complete connectome alongside the biomechanics (Ch. 557).

Models are increasingly moved between simulators, because OpenSim is the standard for model construction while MuJoCo is the standard for learning. Conversion is not lossless: it requires translating wrapping surfaces, coordinate couplings and muscle paths into a different formalism, and validated conversion of even lower-limb models is a reported contribution in its own right (`osim2mujoco`, arXiv:2612.12688). A converted model should be re-validated against the source model's moment arms and isometric forces before results from it are believed.

## From tracked video to joint kinematics

Behaviour is measured as video and turned into kinematics by a pipeline: markerless keypoint detection in each camera view, multi-view triangulation with temporal smoothing, then inverse kinematics onto the skeletal model. Tracking methods and their failure modes are covered in detail elsewhere (Ch. 551); what matters here is what the kinematics must satisfy for downstream dynamics to mean anything.

Three requirements are routinely violated. Keypoints must correspond to anatomical landmarks with defined relationships to joint centres, not merely to visually salient features, because inverse kinematics maps keypoint error into joint-angle error with a gain set by segment length. Sampling must resolve the fastest movement of interest; the fly model recorded at 100 Hz and interpolated to 500 Hz for simulation stability, which smooths rather than recovers fast transients. And the skeletal model's degrees of freedom must be sufficient: the same work found that adding a third degree of freedom at the coxa-trochanter joint tracked the limb equally well while eliminating implausibly large thorax-coxa rotations during grooming, meaning the original joint definition had been absorbing an unmodelled motion.

Ground reaction forces are the other half of inverse dynamics and cannot be inferred from kinematics alone during stance, when the system is overdetermined by contact. Force plates, instrumented treadmills and, for small animals, deformable-substrate methods supply them. Where they are absent, inverse dynamics is restricted to the flight phase or replaced by forward simulation with a contact model.

## Gait, dynamic similarity and the cost of transport

Gait is characterized by duty factor — the fraction of a cycle each limb spends in stance — and by the phase relationships among limbs. Walking gaits have duty factors above one half and exchange potential and kinetic energy out of phase, like an inverted pendulum. Running and trotting gaits have duty factors below one half and store elastic energy, which is well described by the spring-loaded inverted pendulum: a point mass on a massless leg spring. Hexapods add the alternating tripod as the canonical fast gait, with slower gaits grading toward metachronal waves.

Dynamic similarity relates gaits across size. Two animals move in a dynamically similar way when the Froude number, $Fr = v^2 / (g h)$ with $h$ the hip height, matches; animals of very different size change gait at approximately the same Froude number, around 0.5 for the walk-run transition in bipeds and quadrupeds (Alexander and Jayes, 1983). This is the single most useful scaling result in locomotion, because it lets a gait measured in one species be transposed to another of different size, and it is also the clearest example of a relation that holds for geometrically similar animals and degrades for those that are not.

Cost of transport — energy per unit mass per unit distance — declines with body mass with a negative exponent, so large animals travel more cheaply per kilogram. Within a species, cost of transport as a function of speed has a minimum for running animals and declines monotonically for walking ones, which is why a horse's preferred speed within a gait is near the local minimum and why gait transitions occur near the speeds where the minima cross. Any modification that changes limb length, limb inertia or tendon compliance moves these curves, and the direction is predictable from the model while the magnitude is not.

## Locomotion as a constraint on viable morphology

The design-relevant conclusion is that morphology space is far larger than viable-morphology space, and locomotion is one of the strongest filters.

**Stress limits.** Muscle force scales with cross-sectional area, body weight with volume. Under geometric similarity, larger animals are weaker relative to their weight by the one-third power of mass. Real large animals compensate with more upright posture, which reduces the moment arm of the ground reaction force about each joint, and with positively allometric bone cross-sections. A design that scales an animal up without these compensations produces a morphology whose bones fail in routine activity. Finite-element analysis of anatomical geometry is the standard tool for checking this, and it is developed as such elsewhere (Ch. 537).

**Actuator sufficiency.** A limb's muscles must generate the required torque at the required length and velocity simultaneously. Static optimization infeasibility at any point in a gait cycle is a sufficient condition to reject a morphology. Because the force-velocity relation cuts force sharply at high shortening velocity, this constraint binds hardest in fast movement, where a model fitted only to slow behaviour appears adequate.

**Stability.** A morphology may be strong enough and still uncontrollable: passive dynamics determine whether a perturbation grows. Passive joint properties are not a detail here. Adding damping and stiffness to a fly leg model measurably improved the speed with which an imitation-learning policy could be trained to reproduce real kinematics, which is evidence that the passive mechanics do part of the control work (Özdil, Ning et al., 2025, arXiv:2509.06426).

**Development and growth.** Load-bearing structures remodel in response to load, so a morphology that is viable as an adult may be unreachable through a growth trajectory where the intermediate forms are not. This couples biomechanics to developmental mechanism (Ch. 559).

## Learned surrogates and differentiable simulation

High-fidelity neuromechanical simulation is expensive, and the costs reported above — tens of hours to fit one leg, around four days to train an imitation policy for seven degrees of freedom — are for a single insect limb. Three strategies reduce that cost.

**Reinforcement and imitation learning** train a policy to produce muscle activations that reproduce reference kinematics, giving a controller where static optimization gives only an instantaneous solution. Interposing the musculoskeletal model between policy output and physical action constrains the action space to physically realizable movements, which is itself a reason the approach trains efficiently (Özdil, Ning et al., 2025, arXiv:2509.06426). Whole-body muscle-actuated policies at human scale have reached the point where open models with anatomy-matched motion data are released as benchmarks (MuscleMimic, arXiv:2603.25544).

**Differentiable simulation** makes the simulator's output differentiable with respect to its parameters and controls, so gradients replace black-box search. This changes both control synthesis, where first-order methods need far fewer samples than policy-gradient methods, and calibration, where model parameters can be fitted by gradient descent against measured trajectories (DiffNeuSim, arXiv:2611.41579). Reported recommendations for differentiable calibration of neuromusculoskeletal models emphasize that gradient-based fitting finds parameter sets matching the data better than manual scaling, and that the improvement in fit does not by itself establish that the parameters are physiological (arXiv:2611.34428).

**Learned surrogates** replace a simulator component with a network. The useful targets are the expensive, repeatedly evaluated maps: muscle-tendon equilibrium, contact resolution, and finite-element stress fields over a parameterized geometry. A surrogate trained on one morphology family does not extrapolate outside it, so the training distribution must cover the design space being searched. Conditioning a single policy on morphology rather than retraining per subject is the current approach to that problem (arXiv:2610.36535).

```python
import jax
import jax.numpy as jnp
import flax.linen as nn


class StressSurrogate(nn.Module):
    """Predict peak von Mises stress from a parameterized skeletal geometry.

    Inputs are shape parameters (segment lengths, cortical thickness, cross
    sectional second moments) concatenated with the load case (force magnitude
    and direction at the distal end). The surrogate stands in for a
    finite-element solve inside an outer design loop; the solver remains the
    arbiter, and candidate designs the surrogate ranks highly are re-solved.
    """
    hidden: int = 256

    @nn.compact
    def __call__(self, x):
        for _ in range(3):
            x = nn.gelu(nn.Dense(self.hidden)(x))
        # Predict log stress: stress spans orders of magnitude across load cases
        # and a linear head systematically underweights the low-load regime.
        return nn.Dense(1)(x).squeeze(-1)


def design_objective(params, surrogate_apply, shape, load_cases, yield_stress):
    """Mass penalty plus a hinge on predicted stress exceeding yield.

    Minimizing mass subject to a stress constraint is the standard skeletal
    design problem; the hinge keeps gradients informative once a candidate is
    already feasible, where a hard constraint gives none.
    """
    x = jnp.concatenate([jnp.broadcast_to(shape, (load_cases.shape[0], shape.size)),
                         load_cases], axis=-1)
    log_stress = surrogate_apply(params, x)
    violation = jnp.maximum(jnp.exp(log_stress) - yield_stress, 0.0)
    mass = jnp.sum(shape[:3] * shape[3:6])  # length x cross-section proxy
    return mass + 10.0 * jnp.mean(violation)


design_grad = jax.jit(jax.grad(design_objective, argnums=2))
```

## What validates a biomechanical model

A musculoskeletal model can reproduce measured kinematics and still be wrong about force, because kinematic agreement is achievable with compensating errors in geometry and strength. Validation requires measurements the model was not fitted to.

- **Moment arms** measured by tendon excursion, compared against the model's geometry across the joint's range. Sign errors and range-dependent discrepancies show up here and nowhere else.
- **Measured activations** from electromyography, compared against predicted activations by onset timing and relative amplitude rather than absolute magnitude.
- **Measured forces** from tendon buckles or instrumented implants, where available. These are rare and are the strongest available evidence.
- **Held-out behaviours.** Parameters fitted to one behaviour should reproduce another. Fitting across behaviours jointly, as in the fly model, is a weaker version of the same control.
- **Infeasibility as signal.** A model that never reports an infeasible static optimization across a varied dataset is probably over-strong.

Reporting kinematic root-mean-square error alone is insufficient, and remains common. The failure mode it conceals — correct movement produced by incorrect forces — is exactly the one that matters when the model is used to predict whether a novel morphology will work.
