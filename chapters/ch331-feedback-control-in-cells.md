# Chapter 331 - Feedback Control in Cells

- [Why integral action is the target](#why-integral-action-is-the-target)
- [The antithetic integral controller](#the-antithetic-integral-controller)
- [Leaky integration: the implementation's central problem](#leaky-integration-the-implementations-central-problem)
- [Stability, performance and their trade-off](#stability-performance-and-their-trade-off)
- [What the controller costs](#what-the-controller-costs)
- [Where it works and where it does not](#where-it-works-and-where-it-does-not)

The control-theoretic formalism — transfer functions, stability margins, the internal model principle — is Part XXXI. This chapter is the genetic hardware that realizes it and the cost it imposes.

## Why integral action is the target

Proportional feedback reduces the effect of a disturbance but cannot eliminate it: with loop gain $L$, a disturbance is attenuated by $1/(1+L)$, so perfect rejection needs infinite gain, which in a biological circuit means infinite expression. Integral feedback eliminates steady-state error at finite gain by driving the integral of the error to zero, so the output returns *exactly* to its setpoint after any constant disturbance — **robust perfect adaptation (RPA)**.

The internal model principle makes this a structural requirement rather than a tuning choice: a controller achieves RPA to a class of disturbances if and only if it contains a model of those disturbances. For constant disturbances the model is an integrator, so a cell that adapts perfectly to step disturbances must contain a molecular integrator, however it is implemented.

## The antithetic integral controller

The construction that realizes a molecular integrator (Briat, Gupta and Khammash, *Cell Syst.* 2016; arXiv:1410.6064). Two controller species $z_1$ and $z_2$ annihilate each other:

$$\dot{z}_1 = \mu - \eta z_1 z_2, \qquad \dot{z}_2 = \theta x - \eta z_1 z_2$$

with $z_1$ actuating the plant (activating production of the output $x$) and $x$ driving production of $z_2$. Subtracting:

$$\frac{d}{dt}(z_1 - z_2) = \mu - \theta x$$

so $z_1 - z_2$ is the time integral of the error $\mu - \theta x$. At steady state the derivative is zero, giving

$$x^* = \mu/\theta$$

independent of every parameter of the plant. The setpoint is set by the ratio of two controller rate constants and by nothing else — which is what makes it robust: the plant can change arbitrarily (different host, different growth rate, different load) and the output returns to $\mu/\theta$.

Molecular realizations of the annihilation: a sigma factor and its cognate anti-sigma factor binding irreversibly; a sense and antisense RNA pair; a protease and its substrate; two proteins forming an inactive heterodimer. Sigma/anti-sigma is the one with the cleanest irreversible sequestration and the one used in the bacterial implementations.

```python
import jax, jax.numpy as jnp
import diffrax

def antithetic_plant(t, y, args):
    """Antithetic integral controller around a two-stage gene expression plant.

    z1 activates x1; x2 (the controlled output) drives z2; z1+z2 annihilate.
    """
    mu, theta, eta, k1, k2, g1, g2, gz, dist_fn = args
    z1, z2, x1, x2 = y
    d = dist_fn(t)
    dz1 = mu - eta * z1 * z2 - gz * z1
    dz2 = theta * x2 - eta * z1 * z2 - gz * z2
    dx1 = k1 * z1 - (g1 + d) * x1
    dx2 = k2 * x1 - g2 * x2
    return jnp.array([dz1, dz2, dx1, dx2])

def adaptation_error(gz=0.0, mu=1.0, theta=1.0, step_at=60.0, step_size=1.0):
    """Steady-state error after a step disturbance, with and without
    controller dilution/degradation gz."""
    dist = lambda t: jnp.where(t < step_at, 0.0, step_size)
    args = (mu, theta, 100.0, 1.0, 1.0, 1.0, 1.0, gz, dist)
    y0 = jnp.array([0.1, 0.1, 1.0, 1.0])
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(antithetic_plant), diffrax.Kvaerno5(),
        t0=0.0, t1=400.0, dt0=1e-3, y0=y0, args=args,
        stepsize_controller=diffrax.PIDController(rtol=1e-9, atol=1e-11),
        max_steps=10**6,
        saveat=diffrax.SaveAt(ts=jnp.array([step_at - 1.0, 399.0])))
    before, after = float(sol.ys[0, 3]), float(sol.ys[1, 3])
    return dict(setpoint=mu / theta, before=before, after=after,
                relative_error=abs(after - before) / before)

for gz in (0.0, 0.01, 0.05, 0.2):
    r = adaptation_error(gz=gz)
    print(f"gz={gz:4.2f}  pre={r['before']:.4f}  post={r['after']:.4f}  "
          f"error={r['relative_error']:.2%}")
```

## Leaky integration: the implementation's central problem

The derivation of RPA assumed the controller species are removed *only* by annihilation. In a growing cell every species is diluted at rate $\mu_{\text{growth}}$ and most are also degraded. Adding $-\gamma_z z_i$ to both controller equations gives

$$\frac{d}{dt}(z_1 - z_2) = \mu - \theta x - \gamma_z (z_1 - z_2),$$

which is a *leaky* integrator: a first-order lag rather than a pure integrator, with steady-state error proportional to $\gamma_z$. The `adaptation_error` function above quantifies this directly — adaptation degrades smoothly as $\gamma_z$ rises, and perfect adaptation is recovered only in the limit $\gamma_z \to 0$.

This is not a minor correction. Dilution by growth is unavoidable in a dividing cell, so $\gamma_z \geq \mu_{\text{growth}}$ always, and the question is whether the annihilation rate $\eta z_1 z_2$ dominates it. Mitigations:

- **Fast, high-affinity sequestration.** Make $\eta$ as large as possible so annihilation outcompetes dilution; this is the main argument for irreversible sigma/anti-sigma binding.
- **Stable controller species.** No degradation tags, so $\gamma_z = \mu_{\text{growth}}$ exactly.
- **Operate in slow growth or non-growing states.** Removes the floor, at the cost of restricting the application.
- **Accept near-perfect adaptation.** With $\gamma_z/\eta$ small, error is small but nonzero; the honest claim is quasi-integral control, and the relevant metric is the measured steady-state error after a characterized disturbance, not the structural claim of RPA.

Alternative architectures pursue the same objective differently: autocatalytic feedback arranged across multiple layers can realize integral action in the presence of resource competition (bioRxiv 10.1101/2024.08.22.609155), and combining positive with negative regulation (bioRxiv 10.1101/2024.03.22.586143) gives architectures whose robustness to disturbances is less dependent on exact sequestration kinetics.

## Stability, performance and their trade-off

An integral controller around a plant with delay and multiple stages can oscillate. The design question is the controller gain $\theta$ (or $\mu$ at fixed ratio): higher gain gives faster rejection and smaller transient error, and above a critical value the loop goes unstable through a Hopf bifurcation.

Stability analysis for antithetic feedback has been developed well beyond the original construction: first-order plants are globally asymptotically stable under antithetic feedback, with an explicit convex Lyapunov function (arXiv:2610.06608); boundedness of solutions for broader nonlinear plant classes has been characterized (arXiv:2604.27290); and certified design regions can be computed under parametric plant uncertainty (bioRxiv 10.64898/2026.10.08.757569), which is the practically relevant form, since kinetic parameters in engineered circuits are known within intervals and are not precisely tunable. That last point reframes controller synthesis correctly: the designer chooses a *set* of gains guaranteed to work over the parameter box, not a point gain tuned to a nominal model.

```python
import numpy as np

def antithetic_stability_margin(plant_poles, theta_range, eta=100.0, mu=1.0):
    """Root-locus-style check: for which theta does the closed loop stay stable?

    plant_poles: open-loop plant poles (negative reals / complex pairs).
    Linearization about the setpoint gives an integrator in series with the
    plant, closed by gain theta.
    """
    stable = []
    for theta in theta_range:
        # closed-loop characteristic polynomial: s * prod(s - p_i) + theta*K = 0
        plant = np.poly(plant_poles)
        char = np.convolve([1.0, 0.0], plant)          # multiply by s
        char[-1] += theta                               # integral feedback
        roots = np.roots(char)
        stable.append(bool(np.all(roots.real < 0)))
    return dict(theta=list(theta_range), stable=stable,
                theta_max=max((t for t, s in zip(theta_range, stable) if s),
                              default=None))
```

Gain trades against variance as well as against stability: stochastic analyses of antithetic feedback show that raising the controller gain tightens the mean on the setpoint while increasing output fluctuations, so a circuit validated on population means can have wide single-cell spread at unchanged adaptation quality.

The performance side has its own bounds. Antithetic control's performance depends primarily on the speed of relaxation and recovery of the controller, and information-theoretic analysis establishes bounds and costs (arXiv:2611.40524): a controller that is itself fluctuating cannot suppress the plant's fluctuations below a limit set by how much information it acquires about the plant, and that information costs molecular turnover. The practical reading is that the species counts and turnover rates required for tight regulation are substantial, and that a controller built from few molecules is noisy regardless of its topology. Evaluating controllers on steady-state adaptation alone therefore misses most of what matters; dynamic performance metrics (settling time, overshoot, disturbance-frequency response) are the appropriate measures (bioRxiv 10.64898/2026.09.17.752162).

## What the controller costs

Every term in the controller is expressed protein or RNA, so the controller competes for the same resources as the plant it regulates (Ch. 313). Three specific costs:

1. **Expression burden.** Two controller species plus actuator at levels high enough for fast sequestration. In circuits where $\eta z_1 z_2$ must dominate dilution, the required $z$ levels are not small.
2. **Resource-mediated coupling.** The controller's demand changes free ribosome availability, which changes the plant's gain — so the "plant" the controller regulates is itself a function of the controller's own activity. Multi-layer autocatalytic and recombinase-based feedback/feedforward architectures (bioRxiv 10.1101/2025.05.13.653855) are designed specifically to decouple resources rather than only to regulate output.
3. **Growth feedback.** Controller burden slows growth, which changes $\gamma_z$, which changes the adaptation quality — a loop from the controller's cost to the controller's correctness.

## Where it works and where it does not

Demonstrated: RPA to step disturbances in bacterial gene expression with a sigma/anti-sigma antithetic controller in *E. coli* (Aoki et al., *Nature* 2019), which is the field's cleanest evidence that a control-theoretic design principle transfers to a living system; set-point regulation of a growth-coupled output; disturbance rejection against changes in plasmid copy number and in inducer level. Reported adaptation is good but not exact, consistent with leaky integration.

Not demonstrated: exact RPA in a fast-growing cell, regulation of a setpoint that must itself be adjustable over orders of magnitude (changing $\mu/\theta$ means changing a promoter, so the setpoint is a build-time rather than run-time parameter), and controllers that hold across a host change without re-tuning — which is the claim RPA appears to make and which the dilution term takes back.

The honest framing: antithetic feedback is the first molecular controller with a *structural* argument for robustness rather than a tuning argument, and its implementations are limited by one term that biology adds to the mathematics. The theory community's recent focus on boundedness, certified design regions and information-theoretic cost reflects that the remaining questions are about what happens between the structure and the implementation.
