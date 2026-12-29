# Chapter 589 - Membrane Mechanics and Biophysics

- [The Helfrich energy](#the-helfrich-energy)
- [Vesicle shapes](#vesicle-shapes)
- [Measuring the bending modulus](#measuring-the-bending-modulus)
- [Computational descriptions](#computational-descriptions)
- [Proteins that bend and sense curvature](#proteins-that-bend-and-sense-curvature)
- [Wrapping and uptake of particles](#wrapping-and-uptake-of-particles)
- [Membranes in cells](#membranes-in-cells)

A lipid bilayer is about 4 nm thick and can enclose a cell of 20 µm. Over that range of scales its chemistry collapses into a few elastic constants: the sheet resists bending weakly, resists stretching strongly and, being fluid, does not resist in-plane shear at all. That description predicts the shapes of vesicles, the force needed to pull a tube and the adhesion needed to engulf a particle. Molecular simulation of bilayers, permeation and channels is covered in Ch. 221. This chapter treats the membrane as a surface.

## The Helfrich energy

At each point a surface has two principal curvatures $c_1,c_2$. The most general energy to second order in curvature for a fluid sheet is (Helfrich, *Z. Naturforsch. C* 1973)

$$E=\int\Big[\frac{\kappa}{2}\,(c_1+c_2-c_0)^2+\bar\kappa\,c_1c_2\Big]dA+\gamma A+\Delta p\,V .$$

| Symbol | Name | Meaning |
|---|---|---|
| $\kappa$ | Bending modulus | An energy, tens of $k_BT$ for phospholipid bilayers |
| $\bar\kappa$ | Gaussian modulus | Couples to topology |
| $c_0$ | Spontaneous curvature | Preferred curvature from leaflet asymmetry, inserted or bound protein |
| $\gamma$ | Tension | Force per length, or the multiplier that fixes area |
| $\Delta p$ | Pressure difference | Or the multiplier that fixes volume |

Three consequences need no further calculation.

**Bending energy is scale-free.** A sphere of any radius costs $8\pi\kappa$, plus the Gaussian term. At $\kappa=20\,k_BT$ that is about 500 $k_BT$, the same for a 50-nm vesicle and a cell. Small vesicles are not harder to make because they are small, but the area available to pay for them, by adhesion or a coat, scales as $R^2$.

**The Gaussian term is topological.** By the Gauss-Bonnet theorem $\int c_1c_2\,dA=4\pi(1-g)$ for a closed surface of genus $g$, a constant while topology is fixed. It is invisible in shape and fluctuation measurements and becomes decisive at fission and fusion. In a coarse-grained lipid model the closure of membrane patches gave $\bar\kappa/\kappa=-0.95\pm0.1$ (Hu et al., *Biophys. J.* 2012). With that value a closed vesicle costs $4\pi(2\kappa+\bar\kappa)$, about half of what bending alone suggests.

**Tension sets a length.** Bending dominates below $\lambda=\sqrt{\kappa/\gamma}$ and tension above it. Bilayers rupture at a few percent of area strain, so real area change is small and what is called stretching at low tension is the smoothing of thermal undulations.

## Vesicle shapes

A closed membrane has nearly fixed area, because lipids do not leave, and nearly fixed volume, because osmolytes do not. Shape then depends on one dimensionless number, the **reduced volume**

$$v=\frac{6\sqrt\pi\,V}{A^{3/2}},$$

equal to 1 for a sphere, and on $c_0$ or the area difference between leaflets. Minimizing the energy at fixed $A$ and $V$ gives the shape equation, a nonlinear equation in the mean curvature. For axisymmetric shapes it is easier to minimize directly. The program expands the tangent angle of the contour in sine modes and follows three families of solutions with $c_0=0$.

```python
import jax, jax.numpy as jnp, numpy as np
from scipy.optimize import minimize
jax.config.update("jax_enable_x64", True)

M, K = 400, 16
u = (jnp.arange(M) + 0.5) / M                       # fraction of arc length
n = jnp.arange(1, K + 1)[:, None]

def vesicle(a):
    """Tangent angle psi(u) = pi u + sum a_n sin(n pi u); contour length 1.
    Returns bending energy / (8 pi kappa), reduced volume, closure error."""
    psi = jnp.pi * u + a @ jnp.sin(n * jnp.pi * u)
    dpsi = jnp.pi + a @ (n * jnp.pi * jnp.cos(n * jnp.pi * u))
    r = (jnp.cumsum(jnp.cos(psi)) - 0.5 * jnp.cos(psi)) / M
    area = 2 * jnp.pi * r.mean()
    vol = jnp.pi * (r**2 * jnp.sin(psi)).mean()
    bend = jnp.pi * ((dpsi + jnp.sin(psi) / r) ** 2 * r).mean()
    return bend / (8 * jnp.pi), 6 * jnp.pi**0.5 * vol / area**1.5, jnp.cos(psi).mean()

energy = jax.jit(jax.value_and_grad(lambda a: vesicle(a)[0]))
con = jax.jit(lambda a: jnp.stack(vesicle(a)[1:]))
dcon = jax.jit(jax.jacobian(con))

def branch(seed, volumes):
    """Follow one family of stationary shapes through a list of reduced volumes."""
    a, out = np.r_[seed, np.zeros(K - len(seed))], []
    for v in volumes:
        s = minimize(lambda x: tuple(np.array(q, float) for q in energy(x)), a, jac=True,
                     method="SLSQP", bounds=[(-4, 4)] * K, options=dict(maxiter=300, ftol=1e-10),
                     constraints=dict(type="eq", fun=lambda x: np.array(con(x)) - [v, 0.0],
                                      jac=lambda x: np.array(dcon(x))))
        a = s.x if s.success else a
        out.append(s.fun if s.success else np.nan)
    return np.array(out)

print("sphere: E / 8 pi kappa = %.4f" % vesicle(jnp.zeros(K))[0])
v = np.round(np.arange(0.52, 0.96, 0.01), 2)
E = {"prolate": branch([0, 0.4], v[::-1])[::-1],
     "oblate": branch([0, -0.4], v[::-1])[::-1],
     "stomatocyte": branch([1.97, -1.21, 0.21, 0.30, -0.23], np.r_[0.43:0.52:0.01, v])[-len(v):]}
for w in (0.90, 0.80, 0.70, 0.62, 0.55):
    i = np.argmin(abs(v - w))
    print(f"v = {w:.2f}  " + "  ".join(f"{k} {e[i]:.3f}" for k, e in E.items()))
def crossing(p, q, lo, hi):
    d = (E[p] - E[q])[(v >= lo) & (v <= hi)]; x = v[(v >= lo) & (v <= hi)]
    ok = np.isfinite(d); d, x = d[ok], x[ok]
    i = np.flatnonzero(np.sign(d[1:]) != np.sign(d[:-1]))[0]
    return x[i] - d[i] * (x[i + 1] - x[i]) / (d[i + 1] - d[i])
print("prolate-oblate transition at v = %.3f" % crossing("prolate", "oblate", 0.60, 0.80))
print("oblate-stomatocyte transition at v = %.3f" % crossing("oblate", "stomatocyte", 0.54, 0.64))
```

As a vesicle deflates it goes from a prolate to an oblate discocyte, the outline of a red cell, and then to a cup-shaped stomatocyte. The computed transitions, at $v=0.651$ and $0.588$, can be compared with 0.6515 and 0.5915 from an independent triangulated-surface minimization (Sahu et al., arXiv:2502.10767). Near the first transition the two branches have nearly equal energy although their shapes are quite different, so a modest spontaneous curvature, or thermal fluctuation, decides which appears. The stomatocyte branch, which breaks up-down symmetry, exists only at low volume, and above about $v=0.66$ the program's third family has relaxed back to the oblate. The full phase diagram with $c_0$ is due to Seifert et al. (*Phys. Rev. A* 1991).

The stomatocyte energy tends to 2 in these units as the volume falls: two nested spheres joined by a neck of negligible energy. A cup is therefore a natural intermediate of engulfment and autophagosome closure.

Shape is a poor source of absolute parameters. Rescaling $\kappa$ leaves every shape unchanged at $c_0=0$, so an equilibrium outline yields ratios such as $c_0R$ and $\gamma R^2/\kappa$ and never $\kappa$ itself. An absolute value requires a known force or a known temperature, as in the next section.

## Measuring the bending modulus

**Fluctuation spectra.** Thermal energy supplies the scale. For a nearly flat patch of area $A$, equipartition gives

$$\langle|h_{\mathbf q}|^2\rangle=\frac{k_BT}{A\,(\kappa q^4+\gamma q^2)} ,$$

so a plot of the inverse spectrum divided by $q^2$ against $q^2$ is a line whose slope is $\kappa$ and intercept $\gamma$. In flicker microscopy the finite exposure time suppresses fast modes and the finite focal depth integrates along the optical axis. Both must enter the model of the measurement. In simulation the relation holds only for wavelengths well above the bilayer thickness, and tilt and protrusion modes contaminate it below.

**Tethers.** Pulling a tube balances bending against tension, giving

$$R_t=\sqrt{\frac{\kappa}{2\gamma}},\qquad f=2\pi\sqrt{2\kappa\gamma}.$$

At $\kappa=20\,k_BT$ and $\gamma=0.01$ mN/m the radius is 64 nm and the force 8 pN, inside the range of optical tweezers (Ch. 591). In cells the same measurement returns an *effective* tension that includes adhesion of the membrane to the cortex, often its larger part.

**Micropipette aspiration, X-ray diffuse scattering and neutron spin echo** complete the set.

The methods do not agree. At 30 °C the modulus of DOPC in units of $k_BT$ was collected as 18.2 ± 2.7 from X-ray scattering, 19.1 ± 2.2 from micromechanical aspiration, 16 ± 2 and 23 ± 5 from tethers and 26.5 ± 2.7 from shape analysis. The ratio of shape-analysis to aspiration values reached about 2.3 for DMPC, values for one lipid differed by about twofold even within a method, and sugar in the medium lowered aspiration values (Nagle, *Faraday Discuss.* 2013). The proposed explanations, including a molecular tilt degree of freedom, are described there as speculative. A bending modulus quoted to calibrate a simulation should carry its method, temperature, lipid and medium.

Cholesterol illustrates why generic statements mislead: in the same compilation it stiffened DMPC, SOPC and POPC and not DOPC.

## Computational descriptions

| Level | Degrees of freedom | Captures | Tools |
|---|---|---|---|
| Atomistic | All atoms | Chemistry, protein-lipid contacts | Ch. 221 |
| Coarse-grained lipid | A few beads per lipid | Sorting, insertion, fusion intermediates | Martini (Ch. 221) |
| Solvent-free or one-bead-thick | One particle per nm-scale patch | Topology change, budding at 100 nm | Cooke-Deserno, YLZ-type models |
| Triangulated surface, Monte Carlo | Vertices with bond flips for fluidity | Fluctuations, protein inclusions, wrapping | FreeDTS |
| Continuum, deterministic | Mesh or contour | Equilibrium shapes, coupled signalling | Mem3DG, shape-equation solvers |

FreeDTS (Pezeshkian and Ipsen, *Nat. Commun.* 2024) and Mem3DG (Zhu et al., arXiv:2111.04460) are the main open implementations of the last two rows. On a triangulated surface the integrated mean curvature at a vertex comes from the cotangent Laplacian, which converges on regular meshes and is noisy on distorted ones. Bond flipping keeps the mesh well shaped and represents lipid flow. Deterministic solvers need remeshing for the same purpose.

Choosing between the levels has measurable consequences. For wrapping of particles, a shape-equation solver, triangulated Monte Carlo and a particle-based membrane model agreed qualitatively on the phase diagram, but the continuum solution at zero tension jumped directly from free to wrapped where thermal simulations showed partial wrapping, and an axisymmetric solver could not represent the rotation of an elongated particle during uptake (Sillano et al., arXiv:2611.03310). For a one-bead-thick model, the modulus obtained from tether radius differed noticeably from that obtained from the fluctuation spectrum, and finite patches did not reach the theoretical plateau (Muñoz-Basagoiti et al., arXiv:2502.09798). A coarse-grained membrane should therefore be calibrated with the observable that the application will rely on.

Three checks catch most errors: a sphere must return $8\pi\kappa$ at every radius, the energy of a relaxed shape must converge with mesh refinement, and a flat patch must reproduce the $q^{-4}$ spectrum with the modulus that was put in.

## Proteins that bend and sense curvature

A protein with an intrinsically curved binding face, such as a BAR domain dimer, couples to membrane in two regimes. At low density it partitions to regions whose curvature already matches, which is **sensing**. At high density it imposes curvature, which is **generation**. The simplest model makes spontaneous curvature proportional to the bound fraction, $c_0=\bar c\,\phi$, and adds the binding and mixing free energy:

$$\frac{E}{A}=\frac{\kappa}{2}(c-\bar c\,\phi)^2+\frac{k_BT}{a}\big[\phi\ln\phi+(1-\phi)\ln(1-\phi)\big]-\mu\phi .$$

Minimizing over $\phi$ at fixed $c$ gives curvature-dependent enrichment, and minimizing over $c$ at fixed $\phi$ gives a tube. Sensing and generation are one coupling read in two directions, and a protein's label as one or the other describes the experimental density and tension as much as the molecule. The transition between regimes depends on tension, coverage and protein-protein interaction (Simunovic et al., *Trends Cell Biol.* 2015).

Other mechanisms reach the same end. Shallow insertion of an amphipathic helix expands one leaflet. Polymerizing coats such as clathrin impose their own shape and rigidity. Crowding of bound protein on one side generates pressure without any curved face, so tubulation in a high-density assay is weak evidence for a specific scaffold. ESCRT-III acts from inside the neck, constricting it for budding away from the cytosol. Fission itself needs the highly curved neck to pass through non-bilayer intermediates, for which the Helfrich energy sets the starting cost and a molecular model the barrier.

A scale argument is a useful filter for design. A scaffold that bends a membrane to radius $R$ must supply about $\kappa/2R^2$ per area for a cylinder. At $\kappa=20\,k_BT$ and $R=10$ nm that is 0.1 $k_BT$ per nm², or roughly 5 $k_BT$ for a protein covering 50 nm². Ordinary electrostatic binding energies suffice, which is why many proteins can deform membranes at high enough coverage and why controls at physiological density matter.

## Wrapping and uptake of particles

For a spherical particle of radius $R$ adhering with energy $w$ per area to a tensionless membrane, wrapping to any degree costs $2\kappa/R^2$ per area and gains $w$. The membrane wraps completely when

$$w>\frac{2\kappa}{R^2},$$

and not at all below it. Tension adds a cost that grows with particle size, turning the sharp transition into free, partially wrapped and fully wrapped states separated by an energy barrier (Deserno, *Phys. Rev. E* 2004). Three design rules follow.

- **There is a lower size limit.** At $\kappa=20\,k_BT$ a 40-nm-radius particle needs 0.025 $k_BT$ per nm², and a 20-nm one four times that. Small particles are taken up only when clustered or assisted by a coat.
- **More ligand is not monotonically better.** Wrapping requires receptors to diffuse to the contact zone, so uptake rate passes through a maximum in size and ligand density: a particle that engages too many receptors depletes them.
- **Shape and orientation matter.** An elongated particle lowers its bending cost by attaching along its side and pays more to close over its tips, so it may stall half wrapped or rotate.

Lipid nanoparticles (Ch. 433) enter by endocytosis, and their therapeutic step comes later, when the particle's lipid merges with the endosomal membrane. That step is a topology change governed by $\bar\kappa$, monolayer spontaneous curvature and the preference of protonated ionizable lipid with anionic endosomal lipid for inverted, negatively curved phases. A lipid with a small headgroup and splayed tails lowers the cost of the fusion stalk, a trend that the monolayer version of the Helfrich energy captures through $c_0$. Rates of escape are not predicted by it. They depend on local composition, protonation, protein corona and trafficking time, and structure-activity models trained on delivery data remain the practical tool (Ch. 203).

## Membranes in cells

A plasma membrane departs from a model bilayer in four ways that affect interpretation.

- **It is attached.** The actin cortex underneath carries most of the mechanical load. Fluctuation spectra of cells contain active, non-thermal contributions, so an effective temperature or modulus fitted with the equilibrium formula is an apparent value (Ch. 592).
- **It is asymmetric and crowded.** Leaflets differ in composition, protein occupies a substantial area fraction, and local $\kappa$ and $c_0$ vary.
- **It is regulated.** Reservoirs in folds and caveolae buffer tension, and tension is sensed by channels whose gating couples to it through the change in their membrane footprint (Ch. 239, Ch. 594).
- **Its tension need not be uniform.** Flow of lipid past anchored proteins is slow, so a tether pulled at one side of a cell may report only a local value.

For an engineered cell, the relevant mechanical phenotypes, such as fragility in a bioreactor, vesicle yield, receptor clustering and uptake capacity, depend on reservoir and cortex as much as on lipid composition. A lipid-synthesis edit should be assessed by measured tension, tether force or osmotic fragility, not inferred from the modulus of a purified lipid.
