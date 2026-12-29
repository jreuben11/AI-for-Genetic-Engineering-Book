# Chapter 586 - Continuum Mechanics for Biology

- [When a continuum is justified](#when-a-continuum-is-justified)
- [Kinematics](#kinematics)
  - [Strain measures](#strain-measures)
  - [Measuring deformation](#measuring-deformation)
- [Stress](#stress)
- [Balance laws](#balance-laws)
  - [Two constraints on constitutive laws](#two-constraints-on-constitutive-laws)
- [The weak form](#the-weak-form)
- [Near-incompressibility](#near-incompressibility)
- [Residual stress and the missing reference configuration](#residual-stress-and-the-missing-reference-configuration)
- [Where the small-strain assumption breaks](#where-the-small-strain-assumption-breaks)
- [Checks before trusting a calculation](#checks-before-trusting-a-calculation)

A tissue is a discrete object: cells of about 10 µm, collagen fibrils of tens to hundreds of nanometres, water and ions. Continuum mechanics replaces it with fields of deformation, stress and flux defined at every point. The replacement buys a closed set of balance laws that hold for any material, leaving biology to enter through one place, the constitutive law (Ch. 587). Tissue differs from the engineering solids for which most software was tuned in four ways that shape every calculation: strains are large, the material is nearly incompressible, it is built and rebuilt under load so that no stress-free configuration is available, and it is alive, exchanging mass and generating stress of its own.

## When a continuum is justified

A field value at a point is an average over a **representative volume element (RVE)**, a volume large enough that the average no longer depends on its size and small enough that the macroscopic fields hardly vary across it. With $\ell$ the microstructural length and $L$ the length over which deformation varies, the requirement is

$$\ell \ll \ell_{\rm RVE} \ll L .$$

Arterial wall of millimetre thickness made of micrometre-scale lamellae satisfies this through its circumference and only marginally through its thickness. A trabecular bone core a few trabeculae wide, an epithelium one cell thick in the normal direction, and a fibrous matrix probed by a single cell do not. In a fibre network the relevant $\ell$ is not the mesh size but the distance over which non-affine deformation decays, and near the rigidity threshold that distance grows large. When the inequality fails there are three options: resolve the microstructure explicitly, use a discrete model such as a vertex or agent-based model (Ch. 285, Ch. 288), or use a generalized continuum with an internal length.

The diagnostic is computational and simple. Compute the averaged property on nested windows of a microstructural image or simulation and look for a plateau. No plateau means that the number being reported belongs to the window and not to the material.

## Kinematics

Material points are labelled by position $\mathbf X$ in a reference configuration and move to $\mathbf x=\boldsymbol\varphi(\mathbf X,t)$. Everything local follows from the **deformation gradient**

$$\mathbf F=\frac{\partial \mathbf x}{\partial \mathbf X},\qquad J=\det\mathbf F>0,$$

which maps line elements by $d\mathbf x=\mathbf F\,d\mathbf X$, volumes by $dv=J\,dV$ and oriented areas by Nanson's formula $\mathbf n\,da=J\mathbf F^{-\mathsf T}\mathbf N\,dA$. The polar decomposition $\mathbf F=\mathbf R\mathbf U$ separates a rotation from a stretch whose eigenvalues $\lambda_i$ are the principal stretches. Rates are carried by the spatial velocity gradient $\mathbf l=\dot{\mathbf F}\mathbf F^{-1}$, whose symmetric part $\mathbf d$ is the strain rate and antisymmetric part the spin.

### Strain measures

Strain is a function of $\mathbf F$ chosen to vanish under rigid motion, and several choices are in use.

| Measure | Definition | Uniaxial value | Where it appears |
|---|---|---|---|
| Small (infinitesimal) | $\boldsymbol\varepsilon=\tfrac12(\mathbf F+\mathbf F^{\mathsf T})-\mathbf I$ | $\lambda-1$ | Linear elasticity, ultrasound and optical elastography |
| Green-Lagrange | $\mathbf E=\tfrac12(\mathbf F^{\mathsf T}\mathbf F-\mathbf I)$ | $\tfrac12(\lambda^2-1)$ | Hyperelasticity, cardiac strain imaging |
| Hencky (logarithmic) | $\ln\mathbf U$ | $\ln\lambda$ | Growth rates, additive along a coaxial path |
| Almansi | $\mathbf e=\tfrac12(\mathbf I-\mathbf F^{-\mathsf T}\mathbf F^{-1})$ | $\tfrac12(1-\lambda^{-2})$ | Quantities referred to the deformed image |

Strain values are comparable across papers only when the measure and the reference configuration are both stated. A stretch of 1.5 is a strain of 50%, 62.5% or 41% depending on the row.

The small strain fails in two separate ways. It is inaccurate at large stretch, which is well known, and it is not zero under rotation, which is more often forgotten. A pure rotation by $\theta$ gives $\varepsilon_{11}=\cos\theta-1$.

```python
import numpy as np
from scipy.linalg import logm

def strains(F):
    C = F.T @ F
    return {"small": 0.5 * (F + F.T) - np.eye(2),
            "Green-Lagrange": 0.5 * (C - np.eye(2)),
            "Hencky": 0.5 * logm(C).real}

rot = lambda t: np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
for lam, deg in [(1.01, 0), (1.10, 0), (1.50, 0), (1.00, 10), (1.00, 30)]:
    F = rot(np.radians(deg)) @ np.diag([lam, 1 / lam])
    print(f"stretch {lam:.2f}, rotation {deg:2d} deg: "
          + "  ".join(f"{k} {v[0, 0]:+.4f}" for k, v in strains(F).items()))
```

An unstretched element turned by 10° reports a compression of 1.5%, and one turned by 30° a compression of 13%. Slender structures such as valve leaflets, tendons, axons and epithelial sheets rotate far more than they stretch, so linear elasticity misreports them even where the material strain is tiny. Bone is the main tissue for which small strain is safe in both respects at the material level, although a whole slender bone in bending can still require the geometrically exact form.

### Measuring deformation

Displacement fields come from digital image or volume correlation, tagged and displacement-encoded MRI, speckle tracking, particle tracking in gels and image registration (Ch. 522, Ch. 523). Strain is a derivative of displacement, so noise is amplified: with displacement noise $\sigma_u$ on a grid of spacing $h$, central differences give strain noise of about $\sigma_u/(\sqrt2\,h)$. Smoothing buys precision with spatial resolution, and a registration regularizer is a prior on the strain field. A strain map should therefore be reported with its effective resolution, and with the result of applying the same pipeline to two undeformed images.

## Stress

Traction $\mathbf t$ is force per area on an imagined cut, and Cauchy's theorem makes it linear in the normal, $\mathbf t=\boldsymbol\sigma\mathbf n$. The **Cauchy stress** $\boldsymbol\sigma$ is force per current area, and it is what cells and fibres in the deformed tissue experience. Two others are used because the reference configuration is the convenient domain for computation:

$$\mathbf P = J\boldsymbol\sigma\mathbf F^{-\mathsf T},\qquad \mathbf S=\mathbf F^{-1}\mathbf P=J\mathbf F^{-1}\boldsymbol\sigma\mathbf F^{-\mathsf T}.$$

The **first Piola-Kirchhoff stress** $\mathbf P$ is current force per reference area. A testing machine dividing load by initial cross-section measures $P$, and for an incompressible specimen the Cauchy stress is $\sigma=\lambda P$: at a stretch of 1.5 the two differ by half. The **second Piola-Kirchhoff stress** $\mathbf S$ is symmetric and has no direct physical reading. It exists because it is work-conjugate to $\mathbf E$. The conjugate pairs

$$J\,\boldsymbol\sigma:\mathbf d=\mathbf P:\dot{\mathbf F}=\mathbf S:\dot{\mathbf E}$$

all give the same power per reference volume. A modulus is the slope of one of these stresses against one of the strains, so "Young's modulus of 100 kPa" taken from a nonlinear curve is incomplete without the pair, the strain at which the slope was taken and the test (Ch. 587).

## Balance laws

The laws hold for any material. In reference form, with density $\rho_0$, body force $\mathbf b$, heat flux $\mathbf q_0$, internal energy $e$ and entropy $s$ per mass:

$$\begin{aligned}
\text{mass:}&\quad \rho J=\rho_0\\
\text{linear momentum:}&\quad \rho_0\ddot{\mathbf x}=\nabla_{\!X}\!\cdot\mathbf P+\rho_0\mathbf b\\
\text{angular momentum:}&\quad \boldsymbol\sigma=\boldsymbol\sigma^{\mathsf T}\\
\text{energy:}&\quad \rho_0\dot e=\mathbf P:\dot{\mathbf F}-\nabla_{\!X}\!\cdot\mathbf q_0+\rho_0 r\\
\text{entropy:}&\quad \mathcal D=\mathbf P:\dot{\mathbf F}-\dot\psi-\rho_0 s\dot T-\tfrac1T\mathbf q_0\cdot\nabla_{\!X}T\ \ge 0
\end{aligned}$$

with $\psi$ the Helmholtz free energy per reference volume.

Three modifications bring them to living tissue. *Inertia is usually negligible.* The ratio of inertial to elastic stress is $(L/cT)^2$ for wave speed $c$ and loading time $T$. Shear waves in soft tissue travel at metres per second, so a centimetre-scale organ loaded over a second is quasi-static, while a blow to the head or a heart-valve closure is not. *Mass is not conserved when tissue grows.* A source term appears and, in the usual kinematic treatment, $\mathbf F=\mathbf F^e\mathbf F^g$ (Ch. 288, Ch. 599). *Several constituents interpenetrate.* Mixture and poroelastic theories write one set of balances per constituent with exchange terms (Ch. 587).

At the cellular scale both inertia and body force drop out and force balance reads $\nabla\cdot\boldsymbol\sigma=\mathbf 0$ or, for a layer sliding on a substrate, $\nabla\cdot\boldsymbol\sigma=\mathbf f$ with $\mathbf f$ the friction or traction density. That equation is the basis of stress inference from images (Ch. 595) and of cortical-flow models (Ch. 592).

### Two constraints on constitutive laws

**Objectivity** requires that a superposed rigid rotation $\mathbf Q$ change nothing but orientation, $\psi(\mathbf Q\mathbf F)=\psi(\mathbf F)$, which holds exactly when $\psi$ depends on $\mathbf F$ through $\mathbf C=\mathbf F^{\mathsf T}\mathbf F$. A neural network taking raw $\mathbf F$ as input violates it unless trained on augmented rotations, and then only approximately. Taking $\mathbf C$ or its invariants enforces it by construction (Ch. 607).

**Dissipation** requires $\mathcal D\ge0$ for every process. For an elastic isothermal material this forces $\mathbf P=\partial\psi/\partial\mathbf F$: stress is the gradient of a scalar, three-dimensional stress follows from one function, and a closed strain cycle produces no net work. A regression fitted from strain to stress without that structure can generate energy around a loop, and a simulation that uses it can become unstable for that reason alone. Actively contracting tissue legitimately does positive work around a loop, and in that case the extra power has to be represented as chemical input, not absorbed into $\psi$.

## The weak form

Finite-element codes do not solve the pointwise momentum balance. Multiplying by a test displacement $\delta\mathbf u$ that vanishes where displacement is prescribed and integrating by parts gives the principle of virtual work,

$$\int_{\Omega_0}\mathbf P:\nabla_{\!X}\delta\mathbf u\;dV=\int_{\Omega_0}\rho_0(\mathbf b-\ddot{\mathbf x})\cdot\delta\mathbf u\;dV+\int_{\partial\Omega_0^t}\bar{\mathbf T}\cdot\delta\mathbf u\;dA .$$

One derivative has moved from stress to test function, so piecewise-linear displacement is admissible, and prescribed traction $\bar{\mathbf T}$ appears naturally in the surface term. For a hyperelastic body under conservative loads the equation is the stationarity condition of the total potential energy, which is why a differentiable-programming framework can solve small problems by minimizing energy directly. In practice Newton's method is applied, and it needs the consistent tangent $\partial\mathbf P/\partial\mathbf F$. Automatic differentiation supplies that from an energy function, removing the most error-prone step in implementing a new material. Tissue-scale solution is covered in Ch. 596 and meshing of anatomy in Ch. 537.

A pressure that follows the deforming surface, such as blood on an endocardium, is not a dead load: its direction and area change with $\mathbf F$ through Nanson's formula. Treating it as fixed in the reference configuration is a common source of error in cardiac and vascular models.

## Near-incompressibility

Most soft tissue is largely water, whose bulk modulus is about 2.2 GPa, while its shear modulus ranges from hundreds of pascals to megapascals. On timescales too short for fluid to leave, volume is conserved to high accuracy and deformation is shear-dominated. The energy is split into isochoric and volumetric parts, $\psi=\bar\psi(\bar{\mathbf C})+U(J)$ with $\bar{\mathbf C}=J^{-2/3}\mathbf C$, or, for an exact constraint, a Lagrange multiplier is introduced:

$$\boldsymbol\sigma=-p\,\mathbf I+2\,\mathbf F\frac{\partial\bar\psi}{\partial\mathbf C}\mathbf F^{\mathsf T}.$$

The pressure $p$ is not determined by the deformation. It follows from equilibrium and boundary conditions, so two bodies with identical strain fields can carry different pressures, and no strain measurement recovers absolute stress without a boundary condition on force.

Numerically, a low-order displacement element cannot satisfy $J=1$ at each quadrature point without suppressing legitimate modes. The mesh then responds far too stiffly, which is **volumetric locking**. Its signature is displacement that rises steadily under refinement with a checkerboard pressure. Mixed displacement-pressure elements that satisfy an inf-sup condition, or reduced and selective integration, avoid it (Ch. 596).

Two cautions apply. Incompressibility is a statement about a timescale: a cartilage plug compressed for an hour loses fluid and volume, and is poroelastic. And the additive split applied to anisotropic fibre terms lets a sphere under hydrostatic load remain spherical whatever its fibres, so fibre energies are commonly written with the full and not the isochoric invariants.

## Residual stress and the missing reference configuration

Hyperelasticity measures strain from a stress-free state. An excised artery with no load on it is not in one. Cut radially, it springs open into a sector, showing that the closed ring carried compressive circumferential stress on its inner side and tensile on its outer. Chuong and Fung (*J. Biomech. Eng.* 1986) took the cut sector as the stress-free configuration and showed that including it sharply reduces the predicted gradient of hoop stress across the pressurized wall.

The calculation is one-dimensional and shows the effect directly. An incompressible sector with half-angle $\Theta_0=\pi-\alpha$, where $\alpha$ is the opening angle, is closed and pressurized. The hoop stretch at reference radius $R$ is $\lambda_\theta=\pi r/(\Theta_0R)$, and radial equilibrium gives the luminal pressure as $p=\int(\sigma_\theta-\sigma_r)\,dr/r$. The energy is an isotropic exponential with a dimensionless stiffening coefficient of 2, and stress is in units of the small-strain shear modulus. It stands for no particular vessel.

```python
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

def W(lam, b=2.0):
    """Exponential isotropic energy, in units of the small-strain shear modulus."""
    return (jnp.exp(b * (jnp.sum(lam ** 2) - 3)) - 1) / (2 * b)

def deviator(lt, lz):
    """sigma_theta - sigma_r for an incompressible material."""
    lam = jnp.array([1 / (lt * lz), lt, lz])
    s = lam * jax.grad(W)(lam)
    return s[1] - s[0]

def tube(opening_deg, p, H=0.4, mid=1.0, lz=1.0, n=400):
    """Cut wall of thickness H and mid-line length 2*pi*mid, closed and pressurized."""
    T0 = jnp.pi - jnp.radians(opening_deg)
    Rm = jnp.pi * mid / T0
    R = jnp.linspace(Rm - H / 2, Rm + H / 2, n)
    def fields(ri):
        r = jnp.sqrt(ri ** 2 + T0 * (R ** 2 - R[0] ** 2) / (jnp.pi * lz))
        d = jax.vmap(deviator, (0, None))(jnp.pi * r / (T0 * R), lz)
        f = d / r
        cum = jnp.concatenate([jnp.zeros(1),
                               jnp.cumsum(0.5 * (f[1:] + f[:-1]) * jnp.diff(r))])
        return cum, d
    lo, hi = 0.2, 3.0
    for _ in range(60):                      # bisect the inner radius on radial balance
        ri = 0.5 * (lo + hi)
        cum, d = fields(ri)
        lo, hi = (ri, hi) if cum[-1] < p else (lo, ri)
    return d + cum - p                       # sigma_theta, using sigma_r = cum - p

for a in (0, 40, 80, 120):
    s0, s1 = tube(a, 0.0), tube(a, 1.0)
    print(f"opening angle {a:3d}: unloaded {s0[0]:+.2f} to {s0[-1]:+.2f}, "
          f"pressurized {s1[0]:.2f} to {s1[-1]:.2f}, inner/outer {s1[0] / s1[-1]:.2f}")
```

Without residual stress the inner wall carries 6.7 times the hoop stress of the outer wall. An opening angle of 40° reduces that to 2.9, 80° nearly equalizes the wall at 1.15, and 120° overcorrects, leaving the outer wall more loaded. Residual stresses of a few tenths of the shear modulus in the unloaded ring are enough to rearrange loaded stresses many times larger, because the exponential law amplifies small differences in stretch. Omitting them does not add a small error. It puts the peak stress in the wrong place.

A single cut does not settle the matter. In 17 human common carotids from donors of mean age 80.7 years, the intact wall opened by 53 ± 36° after 16 hours, but once the layers were separated the media with intima had a median opening angle of 42° and the adventitia closed further, at −5 ± 30° (Hrubanová et al., bioRxiv 10.1101/2024.10.15.618414). The authors conclude that neither the uniform-strain nor the uniform-stress hypothesis describes the residual stress correctly, and that residual stress computed from the opening angle of the intact wall does not either: a stress-free state requires separating the layers. The spread is as informative as the mean. An opening angle borrowed from the literature is a weak constraint on a particular vessel.

Four strategies are used where the stress-free state cannot be measured.

- **Inverse elastostatics or fixed-point iteration** finds the unloaded geometry that deforms into the imaged one under the known in vivo load. It removes the error of treating a pressurized scan as unloaded, and assumes that the unloaded state is stress-free.
- **Prestress or prestrain fields** assign a deformation from a fictitious stress-free state to the imaged configuration, often constituent by constituent, and adjust until equilibrium holds.
- **Constrained mixtures** deposit each constituent at a homeostatic stretch, so that residual stress emerges from turnover (Ch. 599).
- **Growth models** generate it as the elastic accommodation of incompatible growth, the mechanism invoked for cortical folding and tubular buckling (Ch. 538, Ch. 573).

The first is the minimum for any model built from in vivo images. A finite-element model that loads the diastolic geometry with the full pressure counts the diastolic deformation twice.

## Where the small-strain assumption breaks

The table orders tissues by working strain and gives the consequence for modelling.

| Tissue and setting | Working strain | Small strain adequate? |
|---|---|---|
| Cortical bone, habitual loading | Very small | Yes, except for large rotation of slender elements |
| Tendon | Small, with a crimped toe region | Marginal: the response is nonlinear although the strain is small |
| Articular cartilage | Moderate, large locally | No; also time-dependent through fluid flow |
| Myocardium, arteries | Large, cyclic | No |
| Skin, bladder, lung parenchyma | Large to very large | No |
| Embryonic epithelia | Large, accumulated by flow and rearrangement | No; the elastic reference itself fades |

The last row marks the limit of solid mechanics. When cells exchange neighbours, the material forgets its reference configuration and accumulated $\mathbf F$ from an early time no longer determines stress. The description must then be a fluid, a viscoelastic fluid or a rate form in $\mathbf d$ with an elastic part that relaxes. Which one applies depends on the ratio of the relaxation time to the observation time, the **Deborah number**, and the same embryo is solid to a probe lasting seconds and fluid over hours (Ch. 573, Ch. 593).

## Checks before trusting a calculation

1. Superpose a finite rigid rotation on a deformed state and confirm that the invariants of stress are unchanged.
2. Confirm that $\int\mathbf P:d\mathbf F$ around a closed strain cycle vanishes for a law declared elastic.
3. Run a patch test, uniform strain on an irregular mesh, and recover uniform stress to solver tolerance.
4. Refine the mesh and track both displacement and pressure, since stress converges more slowly than displacement and peaks at re-entrant corners do not converge at all.
5. State reference configuration, strain measure, stress measure and units with every reported number.
6. Repeat the analysis with and without residual stress. If the conclusion depends on it, the residual stress has become a primary input and needs a measurement.

Formal verification, validation and uncertainty quantification for organ-scale models are treated in Ch. 605.
