# Chapter 604 - Specimen- and Patient-Specific Model Pipelines

- [The pipeline and where its error lives](#the-pipeline-and-where-its-error-lives)
- [Segmentation and what it propagates into](#segmentation-and-what-it-propagates-into)
- [Meshing and mesh quality](#meshing-and-mesh-quality)
- [Material assignment and fibre estimation](#material-assignment-and-fibre-estimation)
- [Recovering a reference configuration](#recovering-a-reference-configuration)
- [Boundary conditions as a personalization target](#boundary-conditions-as-a-personalization-target)
- [Parameter estimation](#parameter-estimation)
- [Virtual populations](#virtual-populations)
- [Automation, provenance and the digital-twin claim](#automation-provenance-and-the-digital-twin-claim)

## The pipeline and where its error lives

A specimen- or patient-specific model is produced by a chain: acquire an image, segment the structure of interest, build a surface, mesh a volume, assign material properties and fibre directions, recover a reference configuration, impose boundary conditions, estimate the parameters that remain free, and solve. Each stage consumes the output of the previous one and adds its own error, and the chain's total error is not dominated by the solver, which is the only stage most papers verify.

The ordering of error magnitudes is roughly the reverse of the ordering of attention. Discretization error can be driven to a few per cent by refinement (Ch. 605). Segmentation error, material-property uncertainty and boundary-condition choice cannot be reduced by any amount of computation, and each is capable of changing a predicted stress by tens of per cent. A pipeline paper that reports a mesh-convergence study and no segmentation sensitivity has measured the smallest of its errors.

## Segmentation and what it propagates into

Segmentation converts voxel intensities into a boundary. Manual tracing has inter-observer variability; threshold and level-set methods have parameter dependence; learned segmentation has training-distribution dependence and fails in ways that are hard to see from a Dice score, because Dice is dominated by the interior of a large structure while mechanics is dominated by its boundary.

The propagation into stress is algebraic and sobering. For a thin-walled pressurized vessel the Laplace relation gives hoop stress $\sigma = pr/h$, so the relative stress error is

$$\frac{\delta\sigma}{\sigma} = \frac{\delta r}{r} - \frac{\delta h}{h}$$

With a 0.5 mm isotropic voxel, a half-voxel boundary error on a 10 mm radius contributes 5%. The same half-voxel error on a 1 mm wall contributes 50%, and the inner and outer surfaces are segmented independently so their errors do not cancel. Wall thickness is the quantity that governs predicted stress and is the quantity imaging determines worst, because it is comparable to the voxel size. This is why reported peak wall stresses from image-based models carry an uncertainty that is rarely stated and rarely below tens of per cent, and why a study comparing peak stress between two patient groups needs to establish that the difference exceeds the thickness-driven error before it means anything.

For a cardiac model the equivalent problem is that the blood-pool segmentation is reliable and the epicardial surface is not, so wall thickness is again the weak quantity. For musculoskeletal models it is the joint surface and the cartilage layer.

## Meshing and mesh quality

Volume meshing of a segmented surface is largely automatic and largely unreported, which is a mistake, because element quality controls both solvability and accuracy. The quantities that matter are the scaled Jacobian, which must stay positive for the element map to be invertible, and the aspect ratio, which controls conditioning. A single inverted element stops a nonlinear solve; a layer of badly stretched elements at a thin wall produces locally wrong stress without stopping anything.

Thin walls are where this concentrates. Resolving a 1 mm arterial wall or a 0.3 mm valve leaflet through its thickness with well-shaped elements requires either an anisotropic boundary-layer mesh or a shell formulation that avoids resolving the thickness at all. Shell formulations are the practical answer for leaflets, and GPU-accelerated differentiable shell finite elements with contact have been applied to patient-specific aortic-valve simulation for exactly this reason (arXiv:2610.38075, 2026). Anatomical finite-element models built from shape and image data face the same meshing constraints (Ch. 537).

## Material assignment and fibre estimation

Material properties are almost never measured in the specimen being modelled. The usual practice is to assign a literature-derived constitutive law with population-average parameters, which makes the model geometry-specific rather than patient-specific. Where imaging carries some material information — CT attenuation correlating with bone density, elastography giving a shear modulus, T1 mapping indicating myocardial fibrosis — it can be mapped onto the mesh, and then the question becomes how the imaging quantity maps to the constitutive parameter, which is a calibration with its own scatter.

Fibre directions are a separate problem with the same structure. Diffusion tensor imaging measures them, usually ex vivo at a resolution clinical imaging does not reach, so organ models assign them by rule from a transmural coordinate (Ch. 601 for myocardium) or from a measured dispersion distribution fitted to histology. Fibre direction enters anisotropic stiffness directly, so this assignment is not a detail: it sets which direction the tissue is stiff in.

## Recovering a reference configuration

Every image is acquired under load. A coronary CT angiogram shows an artery at diastolic pressure; a cardiac MRI shows a ventricle with a cavity pressure; a weight-bearing knee MRI shows cartilage already compressed. A hyperelastic constitutive law requires a stress-free reference configuration, and the imaged configuration is not it.

Two errors follow from ignoring this. The computed strain is measured from the wrong origin, so the material is evaluated on the wrong part of its stress-strain curve. And the imaged geometry is larger than the reference, so inflating it from zero gives a body larger than the patient.

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

P_LOAD = 13332.0                       # 100 mmHg in Pa
A_IMG, B_IMG = 10.0e-3, 11.0e-3        # imaged inner and outer radii, already loaded


def inflation_pressure(A, B, a, mu, n=4001):
    """Internal pressure for an incompressible neo-Hookean tube in plane strain,
    deformed from reference inner radius A to current inner radius a.
    Incompressibility fixes the current outer radius and the radial map:
    r^2 - a^2 = R^2 - A^2, so lambda_theta = r/R and lambda_r = R/r."""
    b = jnp.sqrt(a**2 + B**2 - A**2)
    r = jnp.linspace(a, b, n)
    R = jnp.sqrt(r**2 - a**2 + A**2)
    return jnp.trapezoid(mu * ((r / R) ** 2 - (R / r) ** 2) / r, r)


def bisect(f, lo, hi, n_iter=80):
    """f must be increasing on the bracket. Returns the root and whether the
    bracket held: hitting an endpoint means no root was enclosed."""
    def body(_, s):
        lo, hi = s
        mid = 0.5 * (lo + hi)
        return jax.lax.cond(f(mid) > 0.0, lambda: (mid, hi), lambda: (lo, mid))
    lo_f, hi_f = jax.lax.fori_loop(0, n_iter, body, (lo, hi))
    root = 0.5 * (lo_f + hi_f)
    enclosed = (root > lo + 1e-9) & (root < hi - 1e-9)
    return root, enclosed


def hoop_stress_at_lumen(A, B, a, mu):
    """Cauchy hoop stress at the inner surface, where sigma_rr = -p_internal."""
    return mu * ((a / A) ** 2 - (A / a) ** 2) - P_LOAD


for mu in (1.0e5, 3.0e5, 1.0e6):
    # Inverse problem: which reference radius, inflated to 100 mmHg, gives the image?
    A, ok = bisect(lambda A: inflation_pressure(
        A, jnp.sqrt(B_IMG**2 - A_IMG**2 + A**2), A_IMG, mu) - P_LOAD, 1.0e-3, 9.999e-3)
    B = jnp.sqrt(B_IMG**2 - A_IMG**2 + A**2)
    # Naive alternative: treat the image as stress-free and inflate it.
    a_naive, ok_naive = bisect(
        lambda a: P_LOAD - inflation_pressure(A_IMG, B_IMG, a, mu), A_IMG, 40.0e-3)
    print(f"mu = {mu / 1e3:6.0f} kPa  unloaded A = {float(A) * 1e3:5.2f} mm  "
          f"lumen stretch = {A_IMG / float(A):.3f}")
    if bool(ok_naive):
        print(f"               naive: a = {float(a_naive) * 1e3:5.2f} mm "
              f"({100 * (float(a_naive) / A_IMG - 1):.1f}% too large), lumen hoop stress "
              f"{float(hoop_stress_at_lumen(A_IMG, B_IMG, a_naive, mu)) / 1e3:.0f} kPa "
              f"against {float(hoop_stress_at_lumen(A, B, A_IMG, mu)) / 1e3:.0f} kPa")
    else:
        print("               naive: no equilibrium below 40 mm — the tube passes a "
              "limit point and inflates without bound")
```

At $\mu = 300$ kPa the unloaded inner radius is 8.79 mm against an imaged 10.0 mm, a lumen stretch of 1.14. Treating the image as stress-free and inflating it to the same pressure gives a lumen of 11.86 mm, 18.6% too large, and a lumen hoop stress of 195 kPa against the correct 142 kPa — a 37% overestimate. At $\mu = 1$ MPa the stretch is only 1.04 and the stress error falls to 8%. The error therefore scales with how much the tissue actually distends, which means the softer the tissue the more the unloading step matters, and soft tissue is the case of interest.

At $\mu = 100$ kPa the naive calculation finds no equilibrium at all: the neo-Hookean tube passes a limit point and inflates without bound. That is not a numerical failure but a property of the law — a neo-Hookean artery has no collagen recruitment to arrest distension, which is why fibre-reinforced strain-stiffening laws are used for arteries and why a neo-Hookean fit to small-strain data cannot be extrapolated to physiological pressure.

The standard algorithms for the general problem are the backward-displacement method, which iterates the forward solve while updating the reference geometry until the loaded solution matches the image, and inverse elastostatics, which reformulates the equilibrium problem with the loaded configuration as the known domain. Both assume the material parameters are known, which they are not, so reference configuration and material parameters are properly estimated jointly — and fully differentiable frameworks that identify geometry and material parameters together, specifically to determine the stress-free configuration of soft tissue, exist for this reason (arXiv:2609.18109, 2026).

For the heart the equivalent step is unloading the end-diastolic geometry to the zero-pressure state, which every organ-scale electromechanics pipeline performs and which changes the computed end-diastolic fibre stress substantially.

## Boundary conditions as a personalization target

Boundary conditions are where the unmodelled remainder of the body enters, and they are usually the largest free parameters in the pipeline. A truncated arterial tree needs outlet impedances (Ch. 602); a ventricle needs pericardial constraint and a circulation; a bone needs muscle and joint loads (Ch. 600); a segment of airway needs a distal ventilation distribution (Ch. 603).

These are fitted. The fitting data is usually a small number of measured scalars — a cuff pressure, a stroke volume, a flow split — and the parameters outnumber them, so the fit is underdetermined and the chosen solution depends on regularization and initialization. The honest way to report this is as a set of parameter combinations consistent with the data rather than one calibrated model, which is what uncertainty-aware pipelines do: one-dimensional vascular model generation that carries forward the uncertainty in the network extracted from the images (arXiv:2309.08779, 2024), and global sensitivity analysis that identifies which inputs the output actually depends on before the fit is attempted (arXiv:2611.31594, 2026).

## Parameter estimation

Three approaches dominate, and they answer different questions.

*Adjoint-based optimization* computes the gradient of a misfit functional with respect to all parameters at the cost of roughly one extra solve, independent of parameter count, by solving the adjoint equations backwards. It is the right tool when the parameter count is large — a spatially varying stiffness field, for instance — and it returns a point estimate with no uncertainty. Differentiable solvers make the adjoint automatic rather than hand-derived (Ch. 607).

*Sequential Bayesian filtering* — the unscented and ensemble Kalman filters are the usual forms for nonlinear mechanics — assimilates a time series and returns a running estimate with a covariance, which is what makes it the natural method when a model is to be updated as new data arrives. Its covariance is only as meaningful as its Gaussian approximation.

*Full Bayesian inference* by Markov chain Monte Carlo returns the posterior, including its multimodality and its correlations, and costs thousands of forward solves, which is why it is almost always run on a surrogate (Ch. 608) rather than the solver. Hierarchical formulations extend it to populations, inferring a distribution over specimen-level laws from a few specimens each tested a few times (arXiv:2611.17892, 2026) — which is the structure the soft-tissue literature needs, because specimens vary more than repeat tests do.

Identifiability limits all three. Structural non-identifiability means two parameters enter the model only through a combination, so no amount of data separates them; practical non-identifiability means the available data is too sparse or too noisy to separate them. Neither is cured by a better optimizer, and both are detectable before fitting — by rank analysis of the sensitivity matrix, or by profile likelihood — which is cheaper than discovering them afterwards.

## Virtual populations

A virtual population replaces one specimen with a synthesized cohort whose parameters are sampled to reproduce a target distribution of observable outputs. The method is to sample widely, run the model, and accept the samples whose outputs fall within physiologically plausible ranges, iterating until the accepted set reproduces the observed output distribution.

This is the structure that makes mechanistic models usable as evidence about a population rather than about an individual (Ch. 606), and its weakness is the acceptance criteria. A cohort accepted on normal output ranges will have normal outputs; the parameter distribution it ends up with is a consequence of the acceptance step, not a measurement of inter-individual variability, and it is rarely checked against any independent measurement of that variability. Statistical shape modelling supplies the geometric half of the problem more defensibly, because shape variation can be measured from a population of images directly (Ch. 520).

## Automation, provenance and the digital-twin claim

Every stage above involves choices, and a result is not reproducible unless the choices are recorded. Provenance means the image series identifier, the segmentation method and its parameters, the mesh and its quality metrics, the constitutive law and its parameter values with their source, the reference-configuration algorithm, the boundary conditions and what they were fitted to, the solver and its tolerances, and the code version. Workflow managers (Ch. 18) carry this if they are used; the field's own reproducibility assessments (Ch. 602, Ch. 605) say what happens when they are not.

The phrase *digital twin* is applied across this whole range, and it is worth being precise about what distinguishes a twin from a personalized model. A personalized model is fitted once to one dataset. A twin is updated as new data arrives, so it carries a state that tracks the physical system over time. The distinction is operational: for any model called a twin, the question is which quantities are updated from data, how often, and what happens to the model when an update conflicts with it. Most published cardiovascular and musculoskeletal digital twins are personalized models under the broader term, and the distinction matters because the evidentiary claim differs. A model that was fitted to a patient's data last month predicts that patient's state last month.
