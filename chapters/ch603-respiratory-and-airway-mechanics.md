# Chapter 603 - Respiratory and Airway Mechanics

- [The tree and how it is built](#the-tree-and-how-it-is-built)
- [Laminar, turbulent, and neither](#laminar-turbulent-and-neither)
- [Parenchymal mechanics and surfactant](#parenchymal-mechanics-and-surfactant)
- [Ventilation heterogeneity](#ventilation-heterogeneity)
- [Recruitment and ventilator-induced injury](#recruitment-and-ventilator-induced-injury)
- [Mucociliary clearance](#mucociliary-clearance)
- [Deposition and inhaled delivery](#deposition-and-inhaled-delivery)

## The tree and how it is built

The conducting airways are a branching tree of roughly 16 generations ending in terminal bronchioles, followed by seven or so generations of respiratory bronchioles, alveolar ducts and sacs where gas exchange occurs. CT resolves the first eight to ten generations in vivo; the rest is below voxel size and has to be supplied by a generator.

Generators come in two families. *Tabulated* models assign a diameter and length to each generation from morphometric measurement — Weibel's symmetric model A, and Horsfield's asymmetric ordering, are the reference tables — and are used when only a mean regional answer is wanted. *Space-filling algorithms* grow a tree into a lobe volume segmented from the patient's own CT, bifurcating toward the centroids of successively subdivided subvolumes, so the distal tree is patient-specific in its branching pattern if not in its individual airways. Reproducible parametric generators that produce analysis-ready lumen geometry, and deterministic reconstruction of CT airway masks into port-matched editable surfaces, exist precisely because the cleanup near bifurcations is otherwise the step that consumes the effort and that nobody reports (arXiv:2606.19169, 2026; arXiv:2611.16980, 2026).

An idealized version of the tree yields a result worth having before any solver is opened. If the tree is self-similar with a homothety ratio $h$ between successive generations, space-filling in the Murray sense gives $h = 2^{-1/3}$, and each generation then contributes the *same* Poiseuille resistance, because the fourth-power fall in individual conductance is exactly cancelled by the doubling of parallel paths.

```python
import jax.numpy as jnp

MU_AIR, RHO_AIR = 1.81e-5, 1.2       # Pa s, kg/m^3
D0, ASPECT, N_GEN = 0.018, 3.0, 16   # tracheal diameter, length/diameter, conducting generations
H = 2.0 ** (-1.0 / 3.0)              # space-filling homothety ratio
PA_PER_CMH2O = 98.0665


def geometry(n_gen=N_GEN):
    z = jnp.arange(n_gen + 1)
    d = D0 * H**z
    return d, ASPECT * d, 2.0**z     # diameter, length, number of tubes


def poiseuille_resistance():
    """Resistance of each generation, its parallel tubes already combined."""
    d, l, n = geometry()
    return 128.0 * MU_AIR * l / (jnp.pi * d**4) / n


def reynolds(q):
    d, l, n = geometry()
    u = q / (n * jnp.pi * d**2 / 4.0)
    return RHO_AIR * u * d / MU_AIR


def pedley_factor(q, gamma):
    """Entrance-effect correction: developing flow after each bifurcation raises
    dissipation above the fully developed Poiseuille value by a factor scaling
    as sqrt(Re d / l). gamma is an empirical constant of order 0.3."""
    d, l, n = geometry()
    return jnp.maximum(1.0, gamma * jnp.sqrt(reynolds(q) * d / l))


def total_resistance(q, gamma=None):
    r = poiseuille_resistance()
    if gamma is not None:
        r = r * pedley_factor(q, gamma)
    return float(r.sum()) * 1e-3 / PA_PER_CMH2O     # cmH2O s/L


for q in (5.0e-4, 1.0e-3):                          # 0.5 and 1.0 L/s
    print(f"Q = {q * 1e3:.1f} L/s")
    print(f"  per-generation Poiseuille R (Pa s/m^3): "
          f"{[round(float(x), 1) for x in poiseuille_resistance()[:4]]} ...")
    print(f"  Reynolds number by generation: {[round(float(x)) for x in reynolds(q)[:6]]}")
    print(f"  Poiseuille total: {total_resistance(q):.3f} cmH2O s/L")
    for gamma in (0.2, 0.327, 0.5):
        print(f"  gamma = {gamma}: {total_resistance(q, gamma):.3f} cmH2O s/L")
```

Every generation of the ideal tree contributes 379.4 Pa s/m$^3$, and sixteen of them total 0.066 cmH$_2$O s/L. That is an order of magnitude or more below the airway resistance measured by body plethysmography in a healthy adult, and the discrepancy is the useful output. Part of it is the entrance correction: Reynolds number in the trachea is above two thousand at a resting flow of 0.5 L/s, flow never becomes fully developed before the next bifurcation, and the Pedley correction multiplies the first generation's resistance by between five and fourteen depending on the empirical constant. Even taking the upper end, the corrected intrathoracic total reaches only about a third of a cmH$_2$O s/L, and it is flow-dependent, which Poiseuille resistance is not. The remainder sits in the extrathoracic airway — nose, pharynx, larynx — which this tree does not contain at all. A model that predicts airway resistance from an intrathoracic tree alone is predicting a minority of the quantity.

## Laminar, turbulent, and neither

The flow regime changes through the tree. In the trachea and main bronchi, Reynolds number in the thousands and a jet emerging from the glottis produce transitional and locally turbulent flow with large-scale secondary motions. By the tenth generation Reynolds number is in the tens, flow is laminar, and inertia is negligible. In between, flow is laminar but never fully developed, because the entrance length exceeds the segment length: each bifurcation resets the profile, generating paired counter-rotating secondary vortices in the daughter branches.

For simulation this means no single turbulence treatment covers the tree. Large-eddy simulation in the upper airway and laminar solution distally is the consistent combination; a Reynolds-averaged model applied throughout imposes a turbulent viscosity where there is no turbulence, and under-resolves the laryngeal jet where there is. Direct numerical simulation of inhalation through a 23-generation model shows the progressive regularization of flow with depth explicitly, with the lower Reynolds number in deeper generations recovering laminar behaviour while mass conservation couples it to the proximal flow (arXiv:2506.14729, 2025).

## Parenchymal mechanics and surfactant

The lung's pressure-volume relation is dominated not by tissue elasticity but by the air-liquid interface. Surface tension at the alveolar lining would, with a clean water interface, make small alveoli collapse into large ones by the Laplace relation $p = 2\gamma/r$. Pulmonary surfactant prevents this by making $\gamma$ area-dependent: compressed during expiration, the monolayer lowers surface tension far below the water value, so smaller alveoli have lower tension and the instability is removed. This is why the surfactant model, not the tissue model, sets the shape of the pressure-volume curve and its hysteresis.

Parenchyma itself behaves as a nonlinear, nearly incompressible, strain-stiffening solid with interdependence: an alveolus cannot deform independently of its neighbours, because they share septal walls. Continuum models of parenchyma therefore use a hyperelastic law (Ch. 587) with the surfactant-dependent surface term added, and models that resolve individual alveoli exist mainly to calibrate those continuum laws rather than to be run at organ scale.

## Ventilation heterogeneity

Regional ventilation follows from the distribution of time constants, not from the mean. Each terminal unit sees a series airway resistance $R_i$ and has a compliance $C_i$, giving a first-order filling response with time constant $\tau_i = R_i C_i$. Under sinusoidal driving at angular frequency $\omega$, unit $i$ receives a tidal volume $C_i \Delta p/(1 + i\omega\tau_i)$, so the whole lung's dynamic compliance is a sum over complex admittances and falls below the static value as frequency rises.

```python
import jax
import jax.numpy as jnp

N_UNITS = 2048
C_UNIT, R_UNIT = 5.0e-10, 4.0e8      # m^3/Pa and Pa s/m^3 per terminal unit;
                                     # in parallel these give whole-lung values


def sample_units(key, sigma_r=0.8, sigma_c=0.4, obstructed_frac=0.0, severity=8.0):
    """Log-normal resistance and compliance, optionally with an obstructed subset."""
    k1, k2, k3 = jax.random.split(key, 3)
    R = R_UNIT * jnp.exp(sigma_r * jax.random.normal(k1, (N_UNITS,)) - 0.5 * sigma_r**2)
    C = C_UNIT * jnp.exp(sigma_c * jax.random.normal(k2, (N_UNITS,)) - 0.5 * sigma_c**2)
    obstructed = jax.random.uniform(k3, (N_UNITS,)) < obstructed_frac
    return jnp.where(obstructed, R * severity, R), C, obstructed


def unit_volumes(R, C, f):
    """Steady-state tidal volume per unit at frequency f, per unit driving pressure."""
    return jnp.abs(C / (1.0 + 1j * 2.0 * jnp.pi * f * R * C))


key = jax.random.key(0)
cases = [("homogeneous", dict(sigma_r=0.0, sigma_c=0.0)),
         ("heterogeneous", dict(sigma_r=0.8, sigma_c=0.4)),
         ("20% obstructed", dict(sigma_r=0.8, sigma_c=0.4, obstructed_frac=0.2))]

for label, kw in cases:
    R, C, obstructed = sample_units(key, **kw)
    tau, c_static = R * C, jnp.sum(C)
    print(f"{label}: tau 5-95th pct = {float(jnp.percentile(tau, 5)):.3f}"
          f"-{float(jnp.percentile(tau, 95)):.3f} s")
    for f in (0.25, 1.0, 4.0):
        v = unit_volumes(R, C, f)
        line = (f"  f = {f:4.2f} Hz   Cdyn/Cstat = "
                f"{float(jnp.abs(jnp.sum(C / (1 + 1j * 2 * jnp.pi * f * R * C))) / c_static):.3f}"
                f"   CV of unit volume = {float(jnp.std(v) / jnp.mean(v)):.3f}")
        if obstructed.any():
            line += f"   share to obstructed units = {float(jnp.sum(v[obstructed]) / jnp.sum(v)):.3f}"
        print(line)
```

Three results follow, and the third is the one that matters for delivery.

A homogeneous lung with $\tau = 0.2$ s retains 95% of its static compliance at a resting 15 breaths per minute, which is why frequency dependence of compliance is not seen in health. Spreading the time constants over a 5th-to-95th-percentile range of 0.03 to 0.57 s makes unit tidal volumes uneven — a coefficient of variation of 0.40 at resting frequency rising to 0.64 at 4 Hz — while making dynamic compliance *less* frequency-dependent than the homogeneous case at high frequency, because the short-time-constant units keep filling after the long ones have stopped. Heterogeneity and lengthening are therefore distinguishable, and only lengthening produces the classical clinical signature.

The obstructed case is the clinically realistic one: give a fifth of the units eight times the resistance and they receive 12.3% of the tidal volume at resting frequency, falling to 4.0% at 4 Hz. The regions with the most disease receive the least ventilation, and the deficit worsens with respiratory rate. Any inhaled therapy aimed at those regions is fighting that distribution, and a deposition calculation performed on a uniformly ventilated tree will not show it.

Imaging-derived regional ventilation is how the distribution is measured rather than assumed. Registering inspiratory to expiratory CT gives a Jacobian field whose determinant is local volume change; hyperpolarized gas MRI images the gas directly; electrical impedance tomography gives low-resolution regional ventilation at the bedside. These supply the spatial field a lumped model parameterizes, and multi-scale models that take lung envelope and large-airway geometry from CT while generating the smaller airways reconstruct spatio-temporal ventilation distributions on that basis (arXiv:2602.17265, 2026).

## Recruitment and ventilator-induced injury

Mechanical ventilation makes the model clinically consequential. An alveolar unit that collapses at end-expiration and reopens during inspiration subjects its walls to repeated opening stress; a unit that stays open and is over-distended at end-inspiration suffers volutrauma. Both appear in the same lung simultaneously, because the distribution of opening and closing pressures is wide in injured lungs.

Models represent recruitment either by a population of units with distributed critical opening and closing pressures, which makes the pressure-volume curve sigmoidal and hysteretic, or by resolving the airway-reopening problem as a fluid mechanics problem in its own right, where a liquid plug is driven along a flexible airway and the local stress on the epithelium during plug rupture — rather than the global pressure — is the injurious quantity. The second gives a mechanism; the first gives something that can be fitted to a patient.

Validation here is unusually tractable because the device supplies the measurement. A computational respiratory-system model developed for in-silico clinical trials of automated ventilation systems was validated against a mechanical test lung under controlled ventilator settings, which is a bench comparison of exactly the kind Ch. 605 calls for and which most physiological models cannot obtain (arXiv:2607.06210, 2026).

## Mucociliary clearance

The airway lumen is lined by a periciliary layer in which cilia beat and an overlying mucus layer they propel. Clearance velocity depends on the depth of the periciliary layer, because cilia that cannot extend fully do not couple to the mucus. In cystic fibrosis, defective CFTR-mediated anion and fluid secretion dehydrates the surface liquid, the periciliary layer collapses, mucus concentration and viscosity rise sharply, and clearance fails — which is the mechanical chain from a single gene to the organ phenotype, and it is one of the few such chains in this book that is quantitatively modelled end to end.

Models couple a two-layer film with concentration-dependent rheology to a representation of ciliary forcing, and they predict the steeply nonlinear dependence of clearance on hydration that makes osmotic therapies work. For aerosol delivery this layer is also the destination: particles deposit onto mucus and must diffuse through it, and mucus mesh size relative to particle size determines whether they do (arXiv:2502.01883, 2025).

## Deposition and inhaled delivery

Where an inhaled particle lands is set by three mechanisms acting on different size ranges. Inertial impaction dominates for particles above a few micrometres, where the Stokes number $\mathrm{Stk} = \rho_p d_p^2 U C_c / (18\mu D_{\mathrm{airway}})$ is large and particles cannot follow streamlines around a bifurcation. Gravitational sedimentation dominates in the micrometre range in the slow-moving distal airways, where residence time is long. Brownian diffusion dominates below about a tenth of a micrometre. Deposition efficiency therefore has a minimum between roughly 0.1 and 1 μm, where no mechanism is effective, which is why that size range is both the hardest to deliver and the most able to reach the periphery.

The engineering target follows: an aerodynamic diameter of a few micrometres, large enough to sediment distally but small enough to clear the oropharynx. Reaching it requires controlling the particle's aerodynamic diameter $d_a = d_p\sqrt{\rho_p/\rho_0}$ rather than its geometric size, which is how large porous particles achieve distal deposition at a geometric size that resists macrophage clearance.

Two findings complicate the picture a simple model gives. Distal airway constrictions change deposition *non-locally*: narrowing a peripheral airway redistributes flow upstream and alters deposition in generations far from the constriction, so a deposition prediction cannot be localized to the diseased region (arXiv:2404.03760, 2024). And airway walls move: coupling airway deformation to the gas-particle flow changes deposition relative to a rigid-wall calculation (bioRxiv 10.64898/2026.10.15.759419, 2026).

For nucleic-acid therapeutics the delivery question is the subject of Part LIV, which covers the formulation and vector side; what mechanics adds is the locally delivered dose, which is the quantity formulation work assumes and almost never measures. Whole-lung in-silico models exist specifically to predict it, on the argument that the dose at the site of action is unmeasurable even retrospectively and is strongly subject-specific (arXiv:2307.04757, 2023). The step that has kept such models out of routine use is not the physics but the labour: every stage from CT to solved flow field has required a specialist, which is what agentic pipelines for population-scale airway simulation are now attempting to remove (arXiv:2612.13594, 2026).

That automation changes the cost of running the calculation and not the credibility of its output. A deposition field computed on an automatically generated mesh with automatically assigned boundary conditions carries the same validation burden as one built by hand, and the heterogeneity result above says what that burden is: the delivered dose in the region of interest depends on a ventilation distribution that the geometry alone does not determine.
