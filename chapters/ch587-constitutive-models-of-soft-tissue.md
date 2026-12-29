# Chapter 587 - Constitutive Models of Soft Tissue

- [What the data look like](#what-the-data-look-like)
- [Isotropic hyperelasticity](#isotropic-hyperelasticity)
- [Fibre reinforcement](#fibre-reinforcement)
  - [Conditions on the energy](#conditions-on-the-energy)
- [Time dependence](#time-dependence)
- [Experiments and what each can determine](#experiments-and-what-each-can-determine)
- [Fitting and identifiability](#fitting-and-identifiability)
  - [A defensible workflow](#a-defensible-workflow)
- [Stiffness depends on the protocol](#stiffness-depends-on-the-protocol)
- [Stiffness as a phenotype and a design variable](#stiffness-as-a-phenotype-and-a-design-variable)

The balance laws (Ch. 586) leave stress undetermined. A constitutive model supplies it as a function of deformation and its history, and all tissue-specific information in a mechanical simulation sits there. The functional forms are few and well understood. The harder problem is that the parameters fitted to them are properties of a specimen, a protocol and a model together, so a value moved from one paper into another calculation often carries less information than its decimal places suggest.

## What the data look like

Soft tissue is water, a network of collagen and elastin, proteoglycans and cells. Five features recur, and each motivates a class of model.

- **Strain stiffening.** Collagen fibres are crimped or disordered at rest and are recruited progressively, giving a compliant toe region followed by a steep rise.
- **Anisotropy.** Fibre orientation sets preferred directions: circumferential-helical in arteries, transmurally rotating in myocardium, axial in tendon.
- **Tension-compression asymmetry.** Fibres buckle in compression. Human brain, which shows no strong directional dependence, still responds differently in the two (Budday et al., *Acta Biomater.* 2017).
- **Time dependence.** Stress relaxes at held strain, and loading and unloading curves form a loop.
- **History dependence.** The first cycles differ from later ones. *Preconditioning*, cycling until the loops repeat, yields reproducible curves for one strain range, and a larger strain reopens the transient. Whether preconditioned or first-cycle data are relevant depends on the use.

## Isotropic hyperelasticity

An isotropic energy depends on $\mathbf C=\mathbf F^{\mathsf T}\mathbf F$ through its invariants, $I_1=\operatorname{tr}\mathbf C$, $I_2=\tfrac12(I_1^2-\operatorname{tr}\mathbf C^2)$ and $J$, or equivalently through the principal stretches.

| Model | Energy (incompressible) | Notes |
|---|---|---|
| Neo-Hookean | $\tfrac{\mu}{2}(I_1-3)$ | The Gaussian-chain network result; no strain stiffening |
| Mooney-Rivlin | $c_1(I_1-3)+c_2(I_2-3)$ | $\mu=2(c_1+c_2)$; $c_1$ and $c_2$ separable only with multiaxial data |
| Ogden | $\sum_p\frac{\mu_p}{\alpha_p}\big(\lambda_1^{\alpha_p}+\lambda_2^{\alpha_p}+\lambda_3^{\alpha_p}-3\big)$ | $\mu=\tfrac12\sum\mu_p\alpha_p$; negative $\alpha$ gives greater stiffness in compression |
| Fung-Demiray | $\frac{\mu}{2b}\big(e^{b(I_1-3)}-1\big)$ | Exponential stiffening with one extra parameter |
| Gent | $-\tfrac{\mu J_m}{2}\ln\!\big(1-\tfrac{I_1-3}{J_m}\big)$ | Finite extensibility at $I_1-3=J_m$ |

Conventions for $\mu_p$ differ by a factor of two between Ogden implementations, so a published pair is unusable without the energy it belongs to.

For brain, Budday et al. (*Acta Biomater.* 2017) tested the same human specimens in several modes and found that among the models considered only the modified one-term Ogden form represented the combined response, and that parameters calibrated on one mode did not predict the others.

## Fibre reinforcement

A family of fibres with reference direction $\mathbf a_0$ adds the invariants

$$I_4=\mathbf a_0\cdot\mathbf C\mathbf a_0=\lambda_f^2,\qquad I_5=\mathbf a_0\cdot\mathbf C^2\mathbf a_0 ,$$

and pairs of directions add coupling invariants such as $I_{8fs}=\mathbf f_0\cdot\mathbf C\mathbf s_0$.

**Holzapfel-Gasser-Ogden (HGO)** embeds two helical collagen families in a neo-Hookean matrix (Holzapfel et al., *J. Elast.* 2000). **Gasser-Ogden-Holzapfel (GOH)** adds in-plane or conical spread of fibre angle through one number $\kappa$ (Gasser et al., *J. R. Soc. Interface* 2006):

$$\psi=\frac c2(I_1-3)+\frac{k_1}{2k_2}\sum_{i}\Big[e^{k_2\langle E_i\rangle^2}-1\Big],\qquad E_i=\kappa(I_1-3)+(1-3\kappa)(I_{4i}-1).$$

$\kappa=0$ is perfect alignment and $\kappa=\tfrac13$ isotropy. The **Holzapfel-Ogden** model for myocardium uses separate exponentials for the isotropic part, the fibre direction, the sheet direction and the fibre-sheet shear, with eight parameters in all (Holzapfel and Ogden, *Philos. Trans. R. Soc. A* 2009). **Fung-type** models put a quadratic form in $\mathbf E$ inside a single exponential. They fit flexibly, couple all directions, and carry no interpretation of the coefficients as fibre properties.

Two ways of representing dispersion differ in more than algebra. *Generalized structure tensor* models such as GOH average the direction first and compute one strain. *Angular integration* models compute the energy of each direction and integrate, $\psi_f=\int\rho(\mathbf n)\,w(\lambda(\mathbf n))\,dA$, which switches off exactly the fibres that are compressed at the price of a quadrature at every material point. In the averaged form a single switch must decide for the whole family, so fibres in compression can contribute while the mean is in tension. In a comparison of nine anisotropic models on aneurysm, linea alba and rectus sheath data, models with dispersion ranked above purely invariant-based ones, and HGO without dispersion could not fit both directions of the aneurysm equibiaxial data (Dal et al., arXiv:2207.13985).

Fibre orientation can be measured independently by second-harmonic generation, polarized light, small-angle light or X-ray scattering, or diffusion MRI in muscle. Fixing $\gamma$ and $\kappa$ from an image removes the two parameters most entangled with the rest, as the example below shows, and turns a curve fit into a structural prediction.

### Conditions on the energy

A usable energy must do more than fit. **Polyconvexity**, convexity of $\psi$ as a function of $(\mathbf F,\operatorname{cof}\mathbf F,\det\mathbf F)$ (Ball, *Arch. Ration. Mech. Anal.* 1977), together with growth conditions guarantees that energy minimizers exist, and it implies ellipticity, the absence of spurious short-wavelength instability. $I_1$, $I_2$ and tension-only convex functions of $I_4$ satisfy it. Several Fung-type and polynomial fits satisfy it only for restricted coefficients, and an unconstrained optimizer does not respect the restriction. The practical test is to evaluate the acoustic tensor over the strain range the simulation will visit, which is usually wider than the range of the test. Learned energies obtain the property from input-convex architectures (Ch. 607).

## Time dependence

**Quasi-linear viscoelasticity (QLV)** separates strain and time (Fung, *Biomechanics: Mechanical Properties of Living Tissues*, 1993):

$$\mathbf S(t)=\int_{-\infty}^{t}G(t-\tau)\,\frac{\partial\mathbf S^{e}(\mathbf E)}{\partial\tau}\,d\tau,\qquad G(0)=1 .$$

With $G$ written as a Prony series, $G(t)=g_\infty+\sum_i g_ie^{-t/\tau_i}$, the convolution becomes one internal variable per term with an exact exponential update, which is how it is implemented in finite-element codes. The separability is an assumption with a direct test: relaxation curves at different strain amplitudes, normalized by their peak, must coincide. Where they do not, nonlinear viscoelasticity with a multiplicative split $\mathbf F=\mathbf F^e\mathbf F^v$ is needed.

Relaxation in tissue rarely has one timescale. It is close to a power law, $G\sim t^{-\beta}$, over several decades, and a **fractional element** (spring-pot) with stress proportional to a fractional derivative of strain expresses that with two parameters where a Prony series needs a term or so per decade. Prony times fitted to a power law reflect the sampled time window. They are not molecular relaxation times, and extrapolating beyond the window returns whatever the last term dictates. Cells follow similar laws (Ch. 593).

**Biphasic and poroelastic theory** attributes time dependence to water moving through the solid network. Total stress is $\boldsymbol\sigma=\boldsymbol\sigma^e-p\,\mathbf I$, fluid flux follows Darcy's law $\mathbf q=-k\nabla p$, and in one dimension displacement diffuses with

$$D=k\,H_A,\qquad t_{\rm poro}\sim a^2/D,$$

where $H_A$ is the aggregate modulus and $a$ the drainage length (Mow et al., *J. Biomech. Eng.* 1980). The length dependence is what distinguishes the mechanisms: a viscoelastic relaxation time does not change with contact radius, a poroelastic one grows as its square. Repeating an indentation with two or three probe radii therefore separates them, while one relaxation curve is fitted equally well by either. Charged tissues need a third phase, since fixed charge on proteoglycans gives cartilage an osmotic swelling pressure that carries part of the load.

**Active stress** in muscle and contractile cells is added to the passive stress along the fibre, $\mathbf S=\mathbf S^{\rm pass}+T_a\,\mathbf f_0\otimes\mathbf f_0$, or introduced as an active strain $\mathbf F=\mathbf F^e\mathbf F^a$ (Ch. 600, Ch. 601).

## Experiments and what each can determine

| Test | Constrains | Leaves open |
|---|---|---|
| Uniaxial tension | One curve, one direction | Second invariant, coupling, compression |
| Planar biaxial | In-plane coupling for the ratios tested | Shear terms, through-thickness response |
| Simple or triaxial shear | Fibre-sheet coupling, compression-shear asymmetry | Large tensile strain |
| Extension-inflation of vessels | Physiological kinematics and load | Transmural variation without the residual stress |
| Indentation | Local effective modulus, rate dependence | Anisotropy, nonlinearity (tip shape and contact assumptions enter) |
| Full-field with reaction force | Many strain states in one specimen | Whatever the geometry fails to activate |

Kinematics limit identifiability before noise does. In shear-free biaxial tests the normal stresses of a two-family model span only a rank-two set of measurements against three fibre parameters, so an asymmetry in stiffness between the families cannot be seen at any noise level, and shear or torsion has to be added (Firouzi et al., arXiv:2612.06056). The importance of in-plane shear in planar testing was recognized earlier (Sacks, *J. Biomech. Eng.* 1999).

## Fitting and identifiability

**Structural identifiability** asks whether noise-free data from the protocol determine the parameters. **Practical identifiability** asks whether the noise at hand does. Both are computed before the experiment from the sensitivity matrix $\mathbf J_{ij}=\partial\sigma_i/\partial\ln\theta_j$: a null direction of $\mathbf J^{\mathsf T}\mathbf J$ is structural non-identifiability, and a small eigenvalue is practical non-identifiability. Its inverse gives the Cramér-Rao bound on relative error.

The program below takes a GOH tissue with known parameters, evaluates three biaxial designs, and then refits one noisy dataset with $\kappa$ held at a series of wrong values.

```python
import jax, jax.numpy as jnp, numpy as np
from scipy.optimize import least_squares
jax.config.update("jax_enable_x64", True)

NAMES = ["c", "k1", "k2", "kappa", "gamma"]
TRUE = jnp.array([10.0, 20.0, 5.0, 0.12, 40.0])      # kPa, kPa, -, -, degrees

def W(l1, l2, th):
    """GOH energy, incompressible, two fibre families at +-gamma to axis 1."""
    c, k1, k2, kap, gam = th
    g = jnp.radians(gam)
    I1 = l1**2 + l2**2 + 1 / (l1 * l2)**2
    I4 = (l1 * jnp.cos(g))**2 + (l2 * jnp.sin(g))**2
    E = jnp.maximum(kap * (I1 - 3) + (1 - 3 * kap) * (I4 - 1), 0.0)
    return 0.5 * c * (I1 - 3) + k1 / k2 * (jnp.exp(k2 * E**2) - 1)

def stress(th, X):
    """Cauchy stresses (n, 2) flattened, for in-plane stretches X (n, 2)."""
    dW = jax.vmap(jax.grad(W, (0, 1)), (0, 0, None))(X[:, 0], X[:, 1], th)
    return (X * jnp.stack(dW, 1)).ravel()

def protocol(ratios, emax=0.20, n=15):
    e = jnp.linspace(0.01, emax, n)[:, None]
    return jnp.concatenate([1 + e * jnp.array(r) / max(r) for r in ratios])

noise = 1.0                                          # kPa
for name, r in {"1:1 only": [(1, 1)],
                "1:1, 2:1, 1:2": [(1, 1), (2, 1), (1, 2)],
                "plus 4:1, 1:4": [(1, 1), (2, 1), (1, 2), (4, 1), (1, 4)]}.items():
    J = jax.jacfwd(stress)(TRUE, protocol(r)) * TRUE / noise
    sd = jnp.sqrt(jnp.diag(jnp.linalg.inv(J.T @ J)))
    print(f"{name:14s} relative s.d. " + ", ".join(f"{k} {100 * s:.0f}%" for k, s in zip(NAMES, sd)))

X = protocol([(1, 1), (2, 1), (1, 2)])
rng = np.random.default_rng(0)
y = np.array(stress(TRUE, X)) + noise * rng.normal(size=2 * len(X))
f = jax.jit(stress)
for kap in (0.0, 0.1, 0.2, 0.3):
    th = lambda q: jnp.array([q[0], q[1], q[2], kap, q[3]])
    fits = [least_squares(lambda q: np.array(f(th(q), X)) - y, x0,
                          bounds=([0, 0, 0.01, 0], [100, 500, 100, 90]))
            for x0 in [(5, 10, 2, 30), (20, 50, 10, 45), (10, 5, 20, 40)]]
    b = min(fits, key=lambda s: s.cost)
    R2 = 1 - 2 * b.cost / ((y - y.mean())**2).sum()
    print(f"kappa fixed at {kap:.1f}: c {b.x[0]:4.1f}  k1 {b.x[1]:4.1f}  k2 {b.x[2]:4.1f}"
          f"  gamma {b.x[3]:4.1f}  R2 {R2:.4f}"
          f"  equibiaxial stress at stretch 1.3: {f(th(b.x), jnp.array([[1.3, 1.3]]))[0]:.0f} kPa")
print(f"true value at stretch 1.3: {f(TRUE, jnp.array([[1.3, 1.3]]))[0]:.0f} kPa")
```

Under the equibiaxial test alone, every fibre parameter except the angle has a relative standard deviation above 300%. Three ratios bring $k_1$ to 51% and $\kappa$ to 74%. The refits make the same point without linearization: with $\kappa$ fixed anywhere from 0 to 0.3 the coefficient of determination stays between 0.985 and 0.986, while the fitted $k_1$ runs from 10.5 to 63 kPa, $k_2$ from 3.3 to 14.9 and the fibre angle from 41° to 19°. The predicted stress at a stretch 50% beyond the fitted range moves by less than 10% across all of them. The parameters are nearly arbitrary and the prediction is not.

Three conclusions follow, and published fits bear each out.

**A high $R^2$ says nothing about the parameters.** Fitting single biaxial ratios of one ovine carotid specimen, 2:1, 1:1 and 1:2, gave $k_1$ of 8.2, 8.9 and 43.8 kPa and $k_2$ of 5.51, 4.45 and 0.88 (Vervenne et al., bioRxiv 10.1101/2025.07.17.665394).

**Poor identifiability does not imply poor prediction, within the tested regime.** In synthetic full-field tests of myocardium, the shear-coupling parameters of the Holzapfel-Ogden model lost practical identifiability at a displacement noise of 1 µm, while predicted energies kept $R^2\ge0.9$ (Krijnen et al., arXiv:2510.09498). A parameter comparison between genotypes and a stress prediction for a device place different demands on the same fit.

**Outside the regime, equally good fits diverge.** A one-term Ogden energy reproduced uniaxial, biaxial and shear curves generated by a two-term one to 0.105% normalized error, yet differed from it by up to 32.5% at a multiaxial state inside the same stretch domain, and four compatible families separated by 36.4% at a stretch of 2.5 (Asadi and Laksari, bioRxiv 10.64898/2026.10.12.758616).

### A defensible workflow

1. Compute the sensitivity matrix for the planned protocol and drop, fix or measure independently whatever it cannot resolve.
2. Fit all modes and ratios jointly, weighting residuals by their measured variance. Unweighted least squares on an exponential curve fits the last few points.
3. Fit a **hierarchical model** across specimens, treating specimen parameters as draws from a population. Averaging curves before fitting smears the toe region and gives the parameters of no specimen.
4. Report the posterior or profile likelihood and not only the optimum. Where a comparison between groups is the aim, compare derived quantities that are well determined, such as stress or tangent stiffness at a stated physiological state.
5. Hold out a *mode of loading*, not random points of a curve. Adjacent points on one curve are not independent evidence.
6. Check polyconvexity or ellipticity over the range that will be simulated.

## Stiffness depends on the protocol

The most quoted property of a tissue is its stiffness, and reported values for nominally the same tissue disagree by orders of magnitude. Brain is the best-documented case. A review found stiffness values that vary by an order of magnitude or more between studies, with shear modulus on the order of 1 kPa, moduli that double when indentation rate rises by two orders of magnitude, in vivo values about 31% above in vitro ones in rat, stress relaxation of up to 80% within 300 s, and a ranking of grey against white matter that reverses with loading rate (Budday et al., *Arch. Comput. Methods Eng.* 2019).

The reasons combine: strain and strain rate, preconditioning, time after death, temperature and hydration, test mode, specimen size against heterogeneity, contact and slip assumptions, and the definition of modulus. The tangent of an exponential curve varies by orders of magnitude along that curve, so two correct measurements at different strains disagree by construction.

Test mode matters even with one specimen and one model. In five ovine carotids, GOH fitted planar biaxial data with $R^2>0.8$ and fitted pressure-diameter data as well, but never both with one parameter set. The biaxially calibrated model underestimated vessel diameter and overestimated relative stretch, and in one specimen refitting to extension-inflation raised $k_1$ by nearly two orders of magnitude and $k_2$ from 0.09 to 11.4. None of the biaxial tests had reached the stretches of the pressurized vessel (Vervenne et al., bioRxiv 10.1101/2025.07.17.665394).

A usable material parameter therefore travels with six items: the energy function, species and site, specimen preparation, strain and rate range, mode of loading, and between-specimen spread. For simulation, a range propagated as uncertainty (Ch. 605) is more honest than a mean, and calibrating on data in the regime of use is better than either.

## Stiffness as a phenotype and a design variable

Mechanical readouts enter genetic engineering in two directions. Edits to collagen, elastin, crosslinking enzymes, titin or lamin change tissue mechanics, and the constitutive parameter is a quantitative phenotype whose measurement error must be known before a group size can be set. In the other direction, engineered tissue, hydrogel and decellularized matrix are specified by mechanical targets, and cell state responds to them (Ch. 594).

Three rules carry over from the identifiability results. Compare genotypes on stress or tangent stiffness at a matched physiological state and not on $k_1$ or $k_2$. Separate geometry from material: a thicker wall is stiffer as a structure with an unchanged constitutive law. And specify matrix targets by the full curve and relaxation time, since two gels of equal small-strain modulus can differ in strain stiffening and in how fast stress relaxes, and cells respond to viscoelasticity as well as stiffness (Chaudhuri et al., *Nature* 2020).
