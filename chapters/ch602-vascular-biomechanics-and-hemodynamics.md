# Chapter 602 - Vascular Biomechanics and Hemodynamics

- [What makes arterial flow its own problem](#what-makes-arterial-flow-its-own-problem)
- [Three model classes, nested](#three-model-classes-nested)
- [Waves](#waves)
- [Outflow boundary conditions](#outflow-boundary-conditions)
- [Wall shear stress as an endpoint](#wall-shear-stress-as-an-endpoint)
- [Wall mechanics and rupture risk](#wall-mechanics-and-rupture-risk)
- [Computed fractional flow reserve](#computed-fractional-flow-reserve)
- [Software and the reproducibility problem](#software-and-the-reproducibility-problem)

## What makes arterial flow its own problem

Arterial flow is pulsatile, the vessel carrying it is compliant, and the fluid is a suspension. Each of those forces a departure from textbook pipe flow.

Pulsatility is characterized by the Womersley number $\mathrm{Wo} = R\sqrt{\omega\rho/\mu}$, the ratio of transient inertial to viscous forces at angular frequency $\omega$. When $\mathrm{Wo} \ll 1$ the velocity profile is quasi-static and parabolic, following the instantaneous pressure gradient; when $\mathrm{Wo} \gg 1$ inertia dominates, the core moves as a plug, the viscous effects are confined to a thin wall layer, and the flow lags the pressure gradient by up to a quarter cycle. In the human aorta at resting heart rate $\mathrm{Wo}$ is on the order of 10 to 20, falling through the arterial tree to below unity in arterioles. The consequence that matters is that wall shear stress cannot be inferred from flow rate by a Poiseuille relation anywhere in the large arteries: the profile shape is a function of frequency, and the harmonic content of the waveform propagates into the shear.

Blood is shear-thinning, because erythrocytes aggregate into rouleaux at low shear and disaggregate and deform at high shear. Casson and Carreau-Yasuda models capture the viscosity curve, and the practical question is where it matters. In the large arteries, shear rates through most of the cycle are high enough that the viscosity is near its asymptotic value and a Newtonian model is defensible; in regions of recirculation and stasis — exactly the regions implicated in thrombosis and atherosclerosis — shear rates fall into the shear-thinning range, so the non-Newtonian correction is largest precisely where the clinical question is. Blood is also not a continuum at small scale: the Fåhræus-Lindqvist effect, the fall in apparent viscosity in vessels below roughly 300 μm as cells migrate to the axis, means a continuum viscosity is a vessel-size-dependent fiction in the microcirculation.

## Three model classes, nested

Vascular models come in a hierarchy, and the useful question is not which is most accurate but which resolves the quantity being asked for.

*Lumped-parameter (zero-dimensional)* models replace a vascular bed with an electrical analogue: resistance for viscous loss, capacitance for compliance, inductance for inertia. The three-element Windkessel — a proximal resistance in series with a parallel resistor and capacitor — reproduces the aortic pressure waveform and the diastolic decay with three parameters. It has no spatial dimension, so it cannot produce a wave, a pressure gradient along a vessel or a shear stress.

*One-dimensional* models retain axial position and produce wave propagation. Cross-sectional area $A(x,t)$ and flow $Q(x,t)$ obey mass and momentum conservation closed by a tube law relating pressure to area:

$$\frac{\partial A}{\partial t} + \frac{\partial Q}{\partial x} = 0, \qquad \frac{\partial Q}{\partial t} + \frac{\partial}{\partial x}\!\left(\frac{Q^2}{A}\right) + \frac{A}{\rho}\frac{\partial p}{\partial x} = -2(\zeta+2)\frac{\pi\mu Q}{\rho A}$$

with $p(A) = p_{\mathrm{ext}} + \beta(\sqrt{A} - \sqrt{A_0})/A_0$ and $\beta = \tfrac{4}{3}\sqrt{\pi}\,E h$ for a thin elastic wall. The friction term's coefficient encodes an assumed velocity profile through the exponent $\zeta$, which is the point at which the one-dimensional model's Womersley problem is swept under the rug: $\zeta = 2$ is parabolic, and values near 9 are used to mimic the flatter profiles of pulsatile flow.

*Three-dimensional* models solve Navier-Stokes on a reconstructed lumen, with or without wall motion. They are the only class that produces a spatially resolved shear field, which is the only reason to pay for them.

The classes couple. A three-dimensional segment is almost always terminated by lumped-parameter outlets, because truncating the domain at a vessel's end and imposing a traction-free condition there is equivalent to asserting zero downstream resistance, which gives flow splits that are wrong by large factors.

## Waves

The one-dimensional system is hyperbolic, with characteristic speeds $u \pm c$, where $c = \sqrt{\beta/(2\rho A_0)}\,A^{1/4}$ is the local wave speed. At the reference area this reduces to the Moens-Korteweg speed $c_0 = \sqrt{Eh/(2\rho R_0)}$.

```python
import jax
import jax.numpy as jnp
from jax import lax

jax.config.update("jax_enable_x64", True)

RHO, MU = 1060.0, 4.0e-3           # blood density (kg/m^3), viscosity (Pa s)
R0, H0, E = 5.0e-3, 5.0e-4, 4.0e5  # reference radius, wall thickness, Young's modulus
ZETA = 9.0                         # velocity-profile exponent in the friction term
A0 = jnp.pi * R0**2
BETA = 4.0 / 3.0 * jnp.sqrt(jnp.pi) * E * H0
LENGTH, NX = 0.40, 801
DX = LENGTH / (NX - 1)
C0 = float(jnp.sqrt(BETA / (2 * RHO * A0)) * A0**0.25)
DT = 0.2 * DX / C0                 # CFL on the fast characteristic


def pressure(A):
    """Tube law for a thin-walled elastic cylinder, linear in radius."""
    return BETA * (jnp.sqrt(A) - jnp.sqrt(A0)) / A0


def flux(U):
    A, Q = U
    return jnp.stack([Q, Q**2 / A + BETA / (3.0 * RHO * A0) * A**1.5])


def friction(U):
    A, Q = U
    return jnp.stack([jnp.zeros_like(A),
                      -2.0 * (ZETA + 2.0) * jnp.pi * MU * Q / (RHO * A)])


def richtmyer(U, q_in):
    """Two-step Lax-Wendroff on the conservative (A, Q) system."""
    F, S = flux(U), friction(U)
    Uh = (0.5 * (U[:, 1:] + U[:, :-1])
          - DT / (2 * DX) * (F[:, 1:] - F[:, :-1])
          + DT / 4.0 * (S[:, 1:] + S[:, :-1]))
    Fh, Sh = flux(Uh), friction(Uh)
    Un = U.at[:, 1:-1].set(U[:, 1:-1]
                           - DT / DX * (Fh[:, 1:] - Fh[:, :-1])
                           + DT * 0.5 * (Sh[:, 1:] + Sh[:, :-1]))
    Un = Un.at[1, 0].set(q_in).at[0, 0].set(Un[0, 1])     # inlet: prescribed flow
    return Un.at[:, -1].set(Un[:, -2])                    # outlet: extrapolated


def inflow(t, t0=0.02, width=0.008, q_peak=7.85e-5):
    return q_peak * jnp.exp(-0.5 * ((t - t0) / width) ** 2)


def propagate(t_end):
    n = int(t_end / DT)
    U = jnp.stack([jnp.full(NX, A0), jnp.zeros(NX)])
    return lax.fori_loop(0, n, lambda i, u: richtmyer(u, inflow(i * DT)), U), n


for t_end in (0.04, 0.06):
    U, n = propagate(t_end)
    p = pressure(U[0])
    x_crest = float(jnp.argmax(p)) * DX
    print(f"t = {n * DT:.3f} s  peak dp = {float(p.max()) / 133.322:4.1f} mmHg  "
          f"crest at x = {x_crest:.3f} m  speed = {x_crest / (n * DT - 0.02):.2f} m/s")
print(f"linear wave speed c0 = {C0:.2f} m/s")
```

The crest of a 34 mmHg pulse in this vessel travels at 6.0 m/s against a linear wave speed of 5.02 m/s, and the two figures are consistent: at that pressure the tube law gives $A/A_0 = 1.18$, so $c = c_0 (A/A_0)^{1/4} \approx 5.2$ m/s, and the peak fluid velocity of roughly 0.8 m/s adds to it. Systolic pressure therefore arrives before the linear estimate predicts, and the crest steepens as it travels, which is the mechanism behind the peaking and steepening of the pressure waveform moving distally in the real arterial tree.

This also explains why pulse wave velocity is a useful clinical stiffness measure and a treacherous one. Measured from the foot of the waveform, where the amplitude is small, it approximates $c_0$ and so reports $\sqrt{Eh/2\rho R}$. Measured any other way, it conflates stiffness with pressure amplitude, because $c$ depends on $A$ and $A$ depends on pressure. A stiffness inferred from pulse wave velocity in a hypertensive patient is partly a measurement of their blood pressure.

## Outflow boundary conditions

Prescribing the inflow waveform is straightforward; everything downstream is not. Three options are in use, and they are not interchangeable.

A *resistance* outlet sets $p = RQ$, which fixes the flow split between branches but imposes a pressure and flow in phase, so it cannot produce the diastolic pressure decay. A *three-element Windkessel* adds the compliance and reproduces the decay; its three parameters must be tuned per outlet, and the tuning target is usually a measured brachial pressure that was not measured at that outlet. *Structured-tree* and impedance outlets derive the terminal impedance from an assumed self-similar branching morphology, which replaces free parameters with assumptions about vessels that were never imaged.

Whichever is used, the outlet parameters are fitted, and they are fitted to the same data the model is then validated against. A coronary model tuned to reproduce a measured pressure and then reported as predicting that pressure has demonstrated nothing. The defensible pattern is to tune on one quantity and compare on another, and it is not the common pattern.

## Wall shear stress as an endpoint

The reason to run a three-dimensional simulation at all is usually a shear-derived quantity. The standard set is defined from the instantaneous wall shear stress vector $\boldsymbol{\tau}_w(t)$ over a cardiac cycle of period $T$:

$$\mathrm{TAWSS} = \frac{1}{T}\int_0^T \lVert \boldsymbol{\tau}_w \rVert\,dt, \qquad \mathrm{OSI} = \frac{1}{2}\left(1 - \frac{\lVert \int_0^T \boldsymbol{\tau}_w\,dt \rVert}{\int_0^T \lVert \boldsymbol{\tau}_w \rVert\,dt}\right), \qquad \mathrm{RRT} = \frac{1}{(1-2\,\mathrm{OSI})\,\mathrm{TAWSS}}$$

OSI is zero for unidirectional shear and one half for shear that reverses with zero net direction; relative residence time combines low magnitude with high oscillation. These are kinematic descriptors of a computed field, not measurements, and each inherits every modelling choice above it.

The evidence linking them to disease is genuinely contested, and the contest is not a matter of one side being wrong. For intracranial aneurysms, studies associate rupture with low wall shear stress and studies associate it with high wall shear stress, and both bodies of work are substantial. The most cited reconciliation proposes that the two findings reflect two distinct biological pathways rather than a measurement error: low shear with a high oscillatory shear index triggers inflammatory-cell-mediated destructive remodelling, characteristic of large, thick-walled atherosclerotic aneurysms, while high shear with a positive spatial shear gradient triggers mural-cell-mediated destructive remodelling, characteristic of small, thin-walled aneurysms and secondary blebs; high shear with a positive gradient also initiates aneurysms, and the two pathways may switch or coexist as the geometry changes (Meng, Tutino, Xiang and Siddiqui, *AJNR Am. J. Neuroradiol.* 35(7):1254-1262, 2014). The practical implication is that a study reporting a shear-rupture association without stratifying by aneurysm phenotype is averaging over two opposite effects.

A separate and more tractable problem is that wall shear stress is a derived quantity whose numerical evaluation is itself a modelling choice. It is a tangential traction at a boundary, and how it is extracted from a finite-element solution — by $L^2$ projection of the traction onto a continuous or discontinuous space, or by a boundary-flux method — changes the answer. A systematic comparison on Poiseuille flow and on patient-specific geometry finds that the boundary-flux and $P_1$-projection methods agree for a stabilized $P_1/P_1$ element, that for $P_2/P_1$ the boundary-flux method converges faster for shear but is more sensitive to pressure-field error, and that projecting discontinuous results into continuous spaces introduces artefacts, concluding that "it becomes crucial to carefully select the finite element space for boundary stress calculations" (Brunátová, Valen-Sendstad, Dokken and Hron, 2025, arXiv:2501.02987). In their Poiseuille benchmark the observed shear convergence rates, between 0.99 and 1.55 depending on method, sit below the velocity rates of 1.88 and 1.98, which the authors attribute partly to the analytical solution and to the linear tetrahedral approximation of a curved boundary rather than advancing it as a general result. Two groups can therefore obtain different shear values from the same geometry, the same mesh and the same boundary conditions.

## Wall mechanics and rupture risk

Treating the wall as rigid is defensible for a shear-stress question in a stiff vessel and indefensible for a wall-stress question anywhere. Arterial wall is a fibre-reinforced composite: an elastin-dominated media and a collagen-dominated adventitia with two helically arranged fibre families, which is what the Holzapfel-Gasser-Ogden model represents (Ch. 587). The wall is also residually stressed, so the opened-up configuration of an excised ring is not stress-free either, and ignoring residual stress produces a transmural stress gradient that is qualitatively wrong — high at the lumen rather than nearly uniform.

Aneurysm rupture risk is where this bites. A peak wall stress computed from an image-derived geometry with a population-average material model and no residual stress is a number whose relation to the patient's rupture risk is mediated by wall strength, which is not imaged at all and varies several-fold between specimens. Rupture-potential indices that divide computed stress by an estimated strength make the dependence explicit and do not remove it. Fluid-structure interaction adds wall motion to the flow problem — coupling the Navier-Stokes solve on a moving domain to the wall's elastodynamics, either monolithically or by partitioned iteration, where the added-mass effect makes naive staggered coupling unstable for a wall of density comparable to blood — and studies that compare it with rigid-wall simulations in the carotid report that the compliance changes the shear indices as well as the wall stress, with the outlet boundary condition entangled in the comparison (arXiv:2609.26038, 2026).

Growth and remodelling models go further and treat the wall as adapting rather than fixed: a constrained-mixture formulation lets elastin, collagen and smooth muscle be deposited and removed at stress-dependent rates, each with its own deposition stretch, so the wall evolves toward a homeostatic stress. That is the only framework in which aneurysm *enlargement* rather than aneurysm *stress* can be predicted, and its calibration needs longitudinal imaging of the same vessel rather than a single scan.

## Computed fractional flow reserve

The one vascular simulation that has become routine clinical practice is computed fractional flow reserve. Invasive fractional flow reserve is the ratio of distal to proximal pressure across a coronary stenosis at maximal hyperaemia, measured with a pressure wire, and it is the reference standard for deciding whether a stenosis is functionally significant. The computed version reconstructs the coronary tree from a CT angiogram, imposes a hyperaemic microvascular resistance at each outlet, solves the flow problem, and reports the same ratio. HeartFlow's implementation received FDA De Novo clearance in November 2014, making it the first computational fluid dynamics result cleared as a diagnostic in cardiovascular medicine.

What made it succeed where wall shear stress has not is instructive, and it is not that the physics is better. The output is a pressure ratio, which is an integral quantity far less sensitive to near-wall discretization than a shear gradient. It has an invasive reference standard, so the model could be validated against a measurement of the same quantity in the same patient. And the clinical decision it informs — revascularize or not — was already being made on that quantity, so the context of use was defined before the model existed. Shear-stress endpoints have none of these three properties.

## Software and the reproducibility problem

SimVascular is the open-source reference pipeline, covering segmentation, model construction, meshing and solution, with svMultiPhysics as its current solver (arXiv:2607.19631, 2026); the associated Vascular Model Repository distributes curated anatomical models with boundary conditions, which is the closest thing the field has to a benchmark set. CRIMSON, HemeLB — whose lattice-Boltzmann implementation has been scaled to full-human arterial trees (arXiv:2611.07840, 2026) — and commercial finite-volume codes occupy the rest of the space.

The field's own assessment of its reproducibility is the uncomfortable part. Inter-laboratory comparisons in which several groups simulate the same geometry from the same images produce substantial spread in shear-derived quantities, with the spread attributable to segmentation, meshing, boundary conditions and solver settings rather than to any single dominant cause. The response has been to propagate the uncertainty rather than suppress it: frameworks that generate one-dimensional vascular models while carrying forward the uncertainty in the network extracted from the images (arXiv:2309.08779, 2024), and global sensitivity analyses of patient-specific coronary hemodynamics that rank which inputs actually drive the outputs under unsteady conditions (arXiv:2611.31594, 2026), are the constructive form of the finding. A single deterministic shear map, reported without that analysis, overstates what the image supports.
