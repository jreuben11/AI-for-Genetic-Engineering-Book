# Chapter 600 - Musculoskeletal Dynamics and Muscle Models

- [The multibody skeleton](#the-multibody-skeleton)
- [Inverse and forward dynamics](#inverse-and-forward-dynamics)
- [Muscle as an actuator](#muscle-as-an-actuator)
  - [Hill-type units and their calibration](#hill-type-units-and-their-calibration)
  - [Cross-bridge kinetics](#cross-bridge-kinetics)
- [Resolving redundancy](#resolving-redundancy)
- [Platforms](#platforms)
- [What bounds a joint-moment estimate](#what-bounds-a-joint-moment-estimate)

## The multibody skeleton

A musculoskeletal model is a constrained multibody system: rigid segments joined by idealized kinematic pairs, loaded by gravity, by contact with the environment, and by muscle-tendon units that wrap over bone and span one or more joints. Its state is a generalized coordinate vector $q$, and its dynamics follow from the Lagrangian $L(q,\dot q) = T(q,\dot q) - V(q)$:

$$M(q)\,\ddot q + c(q,\dot q) + g(q) = \tau + J_c(q)^{\top} f_c$$

$M$ is the configuration-dependent mass matrix, $c$ collects Coriolis and centripetal terms, $g$ the gravitational generalized force, $\tau$ the net joint torques, and $J_c^{\top} f_c$ the generalized force from external contact. Nothing in this equation is biological. The biology enters in three places: the segment inertial parameters, the joint definitions that decide which relative motions are admissible, and the map from muscle activation to $\tau$.

Writing the equations by hand for a twenty-segment model is error-prone, and the standard robotics recursions obscure where parameter sensitivity enters. Differentiating the energy directly is both shorter and differentiable end to end, which matters once the model is embedded in an optimization (Ch. 607).

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

# Planar chain: segment lengths, centre-of-mass offsets along the segment,
# masses, and centroidal moments of inertia. Relative joint angles, so the
# absolute orientation of segment i is the cumulative sum of q[:i+1].
L_SEG = jnp.array([0.43, 0.43, 0.20])          # thigh, shank, foot (m)
D_COM = jnp.array([0.19, 0.19, 0.08])          # proximal joint -> segment COM
MASS = jnp.array([9.8, 3.9, 1.2])              # kg
INERTIA = jnp.array([0.145, 0.052, 0.006])     # kg m^2 about the COM
G = 9.80665


def com_positions(q, l_seg=L_SEG, d_com=D_COM):
    """Planar forward kinematics: COM of every segment, base at the origin."""
    theta = jnp.cumsum(q)
    seg = jnp.stack([jnp.cos(theta), jnp.sin(theta)], axis=1)      # unit vectors
    joints = jnp.cumsum(seg * l_seg[:, None], axis=0)
    proximal = jnp.concatenate([jnp.zeros((1, 2)), joints[:-1]], axis=0)
    return proximal + seg * d_com[:, None]


def kinetic(q, qd, mass=MASS, inertia=INERTIA):
    jac = jax.jacobian(com_positions)(q)                # (n_seg, 2, n_dof)
    v = jnp.einsum("sij,j->si", jac, qd)
    omega = jnp.cumsum(qd)                              # absolute angular rates
    return 0.5 * jnp.sum(mass * jnp.sum(v * v, axis=1)) + 0.5 * jnp.sum(inertia * omega**2)


def potential(q, mass=MASS):
    return G * jnp.sum(mass * com_positions(q)[:, 1])


def mass_matrix(q, qd_shape):
    # T is quadratic in qd, so its Hessian in qd is M(q) exactly.
    return jax.hessian(lambda v: kinetic(q, v))(jnp.zeros(qd_shape))


def inverse_dynamics(q, qd, qdd):
    """Net joint torques that produce (q, qd, qdd), Christoffel form."""
    M = mass_matrix(q, qd.shape)
    dM = jax.jacobian(lambda x: mass_matrix(x, qd.shape))(q)        # dM[i,j,k] = dM_ij/dq_k
    coriolis = jnp.einsum("ijk,j,k->i", dM, qd, qd) \
        - 0.5 * jnp.einsum("jki,j,k->i", dM, qd, qd)
    return M @ qdd + coriolis + jax.grad(potential)(q)


q = jnp.array([0.35, -0.60, 0.15])
qd = jnp.array([1.2, -2.4, 0.3])
qdd = jnp.array([-3.0, 6.0, -0.5])
print(inverse_dynamics(q, qd, qdd))            # N m at hip, knee, ankle
```

Three-dimensional models replace the planar kinematics with a spatial tree and the cumulative angle sums with rotation composition, but the structure of the computation is identical, and the mass matrix is still the Hessian of the kinetic energy in the generalized velocities.

## Inverse and forward dynamics

*Inverse dynamics* evaluates the equation above on measured kinematics and measured external forces to recover $\tau$. It assumes no muscle model and no theory of control, which makes it the least committed step in the pipeline and the one most often reported. Its weakness is that it differentiates measured positions twice: noise in the marker trajectories is amplified by the second derivative, and the filter cutoff that controls that amplification also attenuates real acceleration peaks.

*Forward dynamics* integrates the equation from activations and initial conditions. It requires a complete actuator model and a controller, and it is the only direction that can say anything about a morphology or a condition that has never been measured. Predictive gait simulations, design studies and the perturbation experiments that are unethical in vivo are all forward problems.

Between the two sits the residual problem. Inverse dynamics applied to a floating-base model does not close: the measured ground reaction force and the measured kinematics are inconsistent, because the model's inertial parameters are wrong and the markers do not follow the bones. The leftover generalized force on the six unactuated base coordinates is the *residual*, and reporting it is the minimum honesty check on an inverse-dynamics result. Residual reduction algorithms absorb the inconsistency by adjusting segment masses and the model's marker set, which makes the residuals small at the cost of making the inertial parameters subject-specific fictions.

## Muscle as an actuator

### Hill-type units and their calibration

The Hill-type muscle-tendon unit — a contractile element with force-length and force-velocity dependence, a parallel elastic element, and a series tendon — is the standard actuator, and its force-generating curves are set out in Ch. 556. What matters at organ scale is that the model has four parameters per unit that are not measurable in vivo: maximum isometric force, optimal fibre length, tendon slack length and pennation angle at optimal length. Optimal fibre length and tendon slack length jointly set where on the force-length curve the muscle operates through the range of motion, and they are poorly identifiable from joint-level data: compensating shifts in the pair leave joint moment nearly unchanged while moving fibre operating range substantially. Scaling a generic model to a subject by segment length alone leaves these parameters at their cadaver values, and the resulting operating ranges are not subject-specific in any meaningful sense.

Differentiable formulations have made gradient-based calibration of these parameters tractable against measured moments and EMG. A controlled comparison of four addable modules in a differentiable upper-limb calibration pipeline — estimating deep-muscle excitations by synergy extrapolation, learning bone inertial parameters, optimizing muscle wrap-object geometry, and adding kinematic-constraint torques — reports that synergy extrapolation reduced held-out joint-torque loss by 23.6% on average and bone-parameter optimization by 10.9%, that wrap-object geometry gave 1.4% at the cost of roughly half an hour of extra calibration time, and that adding the constraint torque made the held-out loss slightly worse despite a prior simulation study arguing it was necessary (Sanderink, Zhou, Luo and Fang, 2026, arXiv:2611.34428). The baseline calibration itself took a median of 258 s, which is the practical argument for differentiating the model rather than searching it stochastically.

### Cross-bridge kinetics

The Hill model is phenomenological: its force-velocity curve is a fit to Hill's 1938 heat measurements, not a consequence of anything. The mechanistic alternative models the population of attached cross-bridges directly. In Huxley's two-state formulation, $n(x,t)$ is the fraction of cross-bridges attached with their elastic element strained by $x$, and it obeys

$$\frac{\partial n}{\partial t} - v\,\frac{\partial n}{\partial x} = f(x)\,[1 - n(x,t)] - g(x)\,n(x,t)$$

where $v$ is the shortening velocity, $f$ the strain-dependent attachment rate and $g$ the detachment rate. Force is the first moment of $n$ in $x$ times the cross-bridge stiffness. At constant velocity the time derivative vanishes and the steady state can be solved directly, which is the cheapest way to see what the model implies.

```python
import jax
import jax.numpy as jnp
from jax import lax

jax.config.update("jax_enable_x64", True)

H = 1.0                       # cross-bridge reach, the unit of strain x
F1, G1, G2 = 43.3, 10.0, 209.0    # Huxley's rate constants, s^-1
X = jnp.linspace(2.0, -1.5, 1401)  # descending: the direction strain is swept


def rates(x, f1=F1, g1=G1, g2=G2, h=H):
    """Huxley's two-state attachment and detachment rates."""
    f = jnp.where((x > 0.0) & (x < h), f1 * x / h, 0.0)
    g = jnp.where(x < 0.0, g2, g1 * x / h)
    return f, g


def attached_fraction(v, x=X):
    """Steady-state n(x) at constant shortening velocity v, in units of h per second.

    Shortening sweeps attached bridges toward smaller x, so the steady state of
    v dn/ds = f - (f+g) n, with s = -x, integrates from large x, where nothing
    is attached, downward. The step is implicit, so n stays in [0,1] at any spacing.
    """
    f, g = rates(x)
    v_eff = jnp.maximum(jnp.abs(v), 1e-12)

    def step(n, k):
        ds = x[k - 1] - x[k]            # positive: x descends along the grid
        n_next = (n + ds * f[k] / v_eff) / (1.0 + ds * (f[k] + g[k]) / v_eff)
        return n_next, n_next

    _, swept = lax.scan(step, 0.0, jnp.arange(1, x.size))
    isometric = jnp.where(f + g > 0.0, f / jnp.where(f + g > 0.0, f + g, 1.0), 0.0)
    return jnp.where(jnp.abs(v) < 1e-9, isometric, jnp.concatenate([jnp.zeros(1), swept]))


def active_force(v):
    """Force is the first moment of the attached distribution in strain."""
    return jnp.abs(jnp.trapezoid(X * attached_fraction(v), X))


iso = active_force(0.0)
for v in (0.0, 10.0, 25.0, 50.0, 75.0, 100.0):
    print(f"v = {v:6.1f} h/s   F/F_iso = {active_force(v) / iso:.3f}")
```

The hyperbolic decline this produces is not fitted: it falls out of the competition between attachment, which populates positive strain, and the sweep of shortening, which carries bridges into the negative-strain region where Huxley's $g_2$ detaches them two orders of magnitude faster than $g_1$. The isometric plateau and the unloaded shortening velocity are both consequences of the three rate constants and the reach $h$ rather than inputs, and the solution is grid-converged in the table above at 1,401 and 5,601 points.

The model also predicts history dependence — force enhancement after active stretch, force depression after active shortening — which the Hill model cannot produce at all, because Hill force depends on instantaneous length and velocity and on nothing that happened earlier. Those effects are real in single fibres and in whole muscle, so a Hill-based model of a movement with large eccentric phases is wrong in a known direction, though how much that matters at joint level is not settled.

Solving a PDE per muscle per time step is intractable in a whole-body model. The standard reduction assumes $n(x,t)$ is approximately Gaussian in $x$ and tracks only its zeroth, first and second moments, closing the system to three ordinary differential equations per muscle whose closure integrals are expressible in error functions for the two-state rates above. The cost is then roughly three extra stiff states per muscle, which is why cross-bridge actuators appear in single-muscle and cardiac work (Ch. 601) far more often than in whole-body gait models.

## Resolving redundancy

A joint spanned by more muscles than it has degrees of freedom does not determine activation from torque. The resolution is always an extra criterion, and the criterion is a modelling commitment rather than a measurement.

*Static optimization* solves the problem independently at each time frame, minimizing a cost in activations subject to the moment equality, and is treated in Ch. 556. Its appeal is speed and its defect is that it cannot represent any dynamics that cross frames: activation and deactivation time constants, tendon elasticity storing and returning energy, or a muscle whose force at one instant is constrained by its length history.

*Optimal control*, by contrast, posts the whole trajectory as one problem. Direct collocation discretizes states and controls on a mesh, enforces the dynamics as algebraic defect constraints, and hands the result to a sparse nonlinear programming solver; it is what makes predictive simulation of a novel movement feasible at all, and OpenSim Moco is its standard implementation in biomechanics ("OpenSim Moco: Musculoskeletal optimal control", bioRxiv 10.1101/839381, 2019). The optimum depends on the objective — minimize metabolic cost, muscle activation squared, joint loading, or a weighted combination — and different objectives produce visibly different gaits from the same model, so the objective is a hypothesis about control that the simulation tests rather than a neutral choice.

*EMG-informed* approaches sidestep the criterion by taking measured excitations as input and fitting only the parameters that map excitation to force, accepting that EMG is available for superficial muscles alone and that its amplitude is not proportional to force except under restrictive normalization assumptions.

Reinforcement learning on muscle-actuated models is the third route, and the one most exposed to simulator choice. A controlled comparison of two motion-imitation pipelines, one on SCONE with the HyFyDy simulator and one on MyoSim with MuJoCo, trained both on the same walking clip and scored the resulting activations against the participant's surface EMG (Ahmad, Borden and Tucker, 2026, arXiv:2609.21909). Both tracked hip flexion reasonably and the ankle poorly; on muscle activation the HyFyDy pipeline reached a pooled RMSE of 0.164 with Pearson $r = 0.40$ against measured EMG, and the MuJoCo pipeline 0.312 with $r = 0.16$ in the direct two-dimensional comparison. The paper's abstract and summary table give 0.344 and $r = 0.11$ for the same model, an inconsistency in the paper itself rather than between sources, so both numbers should be quoted with their provenance. Neither pipeline was faithful at muscle level: several muscles showed weak or negative correlation, and the MuJoCo policies learned not to activate gluteus medius, vastus lateralis and gluteus maximus at all. Scaling the model to the participant made both kinematics and activations worse, and the three-dimensional variants did not walk stably after 32 to 36 hours of training. Kinematic agreement therefore does not establish that a learned controller recruits muscle the way the subject does.

## Platforms

OpenSim is the reference implementation for human musculoskeletal models and the de facto interchange format (Seth et al., *PLoS Comput. Biol.* 2018), with Moco for optimal control. MuJoCo is substantially faster and is the engine of choice when a learning loop needs millions of rollouts, which has made OpenSim-to-MuJoCo conversion a recurring engineering problem: the conversion has to reconcile different muscle-path representations, different contact models and different joint parameterizations, and the published converters report the residual discrepancy rather than claiming equivalence ("Converting Biomechanical Models from OpenSim to MuJoCo", arXiv:2006.10618, 2020; "osim2mujoco", arXiv:2612.12688, 2026). SCONE and HyFyDy target predictive simulation specifically, MyoSuite packages musculoskeletal environments for reinforcement learning, and AnyBody is the commercial option used in industrial ergonomics.

Which platform a result came from is part of the result. The muscle-path wrapping surfaces, the contact formulation and the integrator tolerance are all platform choices that change moment arms and hence forces, and none of them is reported by convention.

## What bounds a joint-moment estimate

A joint moment is not measured. It is computed from marker trajectories, force-plate signals, a scaled skeleton and an assumed joint axis, and each of those carries error that propagates into the result.

Markerless capture changes the error budget rather than removing it. Pose estimation from synchronized video, as OpenCap and comparable pipelines do it, eliminates marker placement as a source of between-operator variance and makes collection feasible outside a laboratory, at the cost of a keypoint-localization error that is larger than marker error and is correlated with the subject's appearance and the camera geometry. Pipelines that combine learned pose estimates with musculoskeletal simulation report improved dynamics estimates over video alone (bioRxiv 10.64898/2025.12.19.695562, 2025), and torque estimation directly from pixels has been demonstrated (arXiv:2608.09083, 2026), but neither removes the dependence on the underlying model: both are trained against, or constrained by, a musculoskeletal model whose own error they inherit.

Soft-tissue artefact — skin markers moving relative to the underlying bone — is the dominant kinematic error source, and it is not noise: it is correlated with the movement itself, so filtering does not remove it and averaging over trials does not either. Joint centre location is the dominant static error: a displaced hip centre changes every moment arm distal to it and changes the ground reaction force's moment arm about the joint directly. Segment inertial parameters come from regression equations fitted to small cadaver series — the standard source remains a 1975 Aerospace Medical Research Laboratory report on the inertial properties of the human body — and the populations behind those regressions are not the populations the models are applied to. Most widely used musculoskeletal geometries derive from adult male specimens, and a sensitivity study of sex-specific pelvis and lower-limb geometry reports that gait variables respond measurably to that choice ("Sensitivity of gait variables to sex-specific pelvis and lower limb geometries in musculoskeletal models", bioRxiv 10.64898/2026.12.11.771086, 2026).

The practical consequence is that a moment estimate quoted without a propagated interval is uninterpretable. Propagating the interval is straightforward in a differentiable formulation: linearize the inverse-dynamics map about the nominal parameters and push a parameter covariance through the Jacobian.

```python
import jax
import jax.numpy as jnp


def torque_from_params(params, q, qd, qdd):
    """Inverse dynamics as an explicit function of the uncertain parameters."""
    mass, inertia, d_com = params[:3], params[3:6], params[6:9]

    def com(x):
        theta = jnp.cumsum(x)
        seg = jnp.stack([jnp.cos(theta), jnp.sin(theta)], axis=1)
        joints = jnp.cumsum(seg * L_SEG[:, None], axis=0)
        proximal = jnp.concatenate([jnp.zeros((1, 2)), joints[:-1]], axis=0)
        return proximal + seg * d_com[:, None]

    def kin(x, v):
        jac = jax.jacobian(com)(x)
        vel = jnp.einsum("sij,j->si", jac, v)
        return 0.5 * jnp.sum(mass * jnp.sum(vel * vel, axis=1)) \
            + 0.5 * jnp.sum(inertia * jnp.cumsum(v) ** 2)

    def M(x):
        return jax.hessian(lambda v: kin(x, v))(jnp.zeros_like(x))

    dM = jax.jacobian(M)(q)
    cor = jnp.einsum("ijk,j,k->i", dM, qd, qd) - 0.5 * jnp.einsum("jki,j,k->i", dM, qd, qd)
    grav = jax.grad(lambda x: G * jnp.sum(mass * com(x)[:, 1]))(q)
    return M(q) @ qdd + cor + grav


def moment_interval(params, cov, q, qd, qdd):
    """First-order propagated standard deviation on each joint moment."""
    J = jax.jacobian(torque_from_params)(params, q, qd, qdd)
    return jnp.sqrt(jnp.diag(J @ cov @ J.T))


params = jnp.concatenate([MASS, INERTIA, D_COM])
# 5% relative sd on masses and inertias, 1 cm sd on COM location: the
# published regression residuals are of this order, not smaller.
sd = jnp.concatenate([0.05 * MASS, 0.05 * INERTIA, jnp.full(3, 0.01)])
print(torque_from_params(params, q, qd, qdd))
print(moment_interval(params, jnp.diag(sd**2), q, qd, qdd))
```

The interval this produces covers inertial parameters only. It omits soft-tissue artefact, joint-axis error and force-plate alignment, all of which are larger, and it is first-order, so it understates the effect of parameters entering nonlinearly. It is nevertheless a floor: a reported moment difference between two conditions smaller than this floor is not evidence of a difference, and comparisons at that scale appear routinely in the applied literature.

The same argument constrains what a learned estimator can claim. Data-driven joint-moment estimators are trained against musculoskeletal-model outputs, not against measured moments, so their ceiling is the model's accuracy and their error is reported relative to a label that is itself an estimate ("A Unified Kinematic Representation Enables Reusable Biological Joint Moment Estimation", arXiv:2610.09150, 2026). Where instrumented implants provide a direct measurement of joint contact force, the comparison becomes meaningful, and pipelines validated that way report the discrepancy against in vivo loads rather than against simulation output ("SiMPLeSENSE", bioRxiv 10.64898/2026.11.03.763565, 2026).
