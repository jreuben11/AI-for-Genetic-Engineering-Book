# Chapter 288 - Morphogenesis and Pattern Formation

- [Reaction-diffusion and its parameter problem](#reaction-diffusion-and-its-parameter-problem)
- [Positional information as inference](#positional-information-as-inference)
- [Mechanical feedback](#mechanical-feedback)
- [Growth and remodelling](#growth-and-remodelling)
- [Jamming and the rigidity transition](#jamming-and-the-rigidity-transition)
- [What the data constrain](#what-the-data-constrain)

Morphogenesis is where tissue models are asked to do something harder than reproduce a growth curve: produce a specific spatial arrangement, repeatedly, from an initially unstructured one. Three explanatory frameworks compete and increasingly combine. Reaction-diffusion makes pattern an instability of a chemical system. Positional information makes it a readout of a pre-existing gradient. Mechanics makes it a consequence of forces, with chemistry along for the ride. Each is identifiable from different data, and the standard failure is to fit one and claim to have excluded the others.

## Reaction-diffusion and its parameter problem

Turing's mechanism is a diffusion-driven instability: a homogeneous steady state stable to spatially uniform perturbations becomes unstable to perturbations of some finite wavelength when the inhibitor diffuses faster than the activator. For two species with kinetics $f, g$ and diffusivities $D_u, D_v$, linearizing about $(u^*,v^*)$ and substituting $\exp(\lambda t + ikx)$ gives

$$\lambda^2 - \lambda\!\left(f_u + g_v - (D_u + D_v)k^2\right) + \left(D_u k^2 - f_u\right)\!\left(D_v k^2 - g_v\right) - f_v g_u = 0$$

and the Turing conditions are that the uniform state be stable ($f_u + g_v < 0$, $f_u g_v - f_v g_u > 0$) while $\text{Re}\,\lambda(k) > 0$ for some $k \ne 0$, which requires $D_v f_u + D_u g_v > 0$ and $(D_v f_u + D_u g_v)^2 > 4 D_u D_v (f_u g_v - f_v g_u)$. The biological reading is local activation with long-range inhibition (LALI), which is more general than the two-species Turing case and covers mechanisms built from cell-cell contact or mechanics rather than diffusion.

```python
# Turing-space test: for a given kinetics and diffusivity ratio, does a finite-
# wavelength instability exist, and at what wavelength? This is a dispersion
# relation computed from the Jacobian, not a simulation, so it is cheap enough
# to scan over parameter space.
import jax
import jax.numpy as jnp


def dispersion(f, params, u_star, Du, Dv, k2):
    """Max growth rate Re(lambda) over the two branches, at wavenumbers^2 k2.

    f(u, params) -> (2,) reaction rates; u_star the homogeneous steady state.
    Returns (len(k2),) array of max Re(lambda).
    """
    J = jax.jacobian(f)(u_star, params)                 # (2, 2)
    D = jnp.array([Du, Dv])

    def at_k2(q):
        A = J - jnp.diag(D) * q
        tr, det = jnp.trace(A), jnp.linalg.det(A)
        disc = tr * tr - 4.0 * det
        root = jnp.sqrt(jnp.abs(disc) + 0.0j) * jnp.where(disc >= 0, 1.0, 1.0j)
        return jnp.max(jnp.real(0.5 * (tr + jnp.array([root, -root]))))

    return jax.vmap(at_k2)(k2)


def is_turing(f, params, u_star, Du, Dv, k2_grid):
    """True when the uniform state is stable but some k != 0 grows."""
    rates = dispersion(f, params, u_star, Du, Dv, k2_grid)
    uniform_stable = dispersion(f, params, u_star, Du, Dv, jnp.zeros(1))[0] < 0
    finite_k_grows = jnp.max(rates[k2_grid > 0]) > 0
    return uniform_stable & finite_k_grows, k2_grid[jnp.argmax(rates)]
```

Running that scan is how the mechanism's central weakness becomes visible. Turing-unstable regions occupy narrow, often disconnected regions of high-dimensional parameter space — "Turing islands" — which means a Turing model that patterns does so because its parameters were chosen to, and a biological system claimed to use the mechanism needs an account of how evolution found and holds such a region. Recent work frames this as an exploration problem, with common limit-cycle regimes acting as the route by which rare Turing islands are reached, which at least converts the objection into a hypothesis about accessibility rather than a bare implausibility. A synthetic LALI circuit built in mammalian cells is the cleaner test, because it decouples the mechanism from the entangled regulation of natural systems: if an engineered activator-inhibitor pair patterns, the mechanism is sufficient regardless of whether any particular embryo uses it.

Scalar reaction-diffusion equations on convex domains admit no stable non-uniform steady states, which is why the textbook treatment needs two species. Single-morphogen patterning is nonetheless possible through nonlinear layering, and temperature-scaling experiments in ectotherms — where developmental tempo changes substantially while the pattern does not — provide a handle on whether patterning is reaction-dominated or diffusion-dominated, because the two limits scale differently with temperature.

## Positional information as inference

Wolpert's positional information is the alternative: cells read a gradient and commit to a fate according to the concentration they see. The modern formulation, due to Tkačik, Gregor, Bialek and colleagues, makes this quantitative by defining positional information as the mutual information between position and morphogen level,

$$\text{PI} := I(X;G) = \int\! dx\, P(x) \int\! dg\, P(g|x)\log_2\frac{P(g|x)}{P(g)}$$

so that $I$ bits suffice to specify about $2^I$ distinguishable fates, and $\text{PI} = \log_2 N$ means every one of $N$ cells is uniquely specified. The decoding view is equivalent under mild conditions: a cell computes the maximum *a posteriori* estimate $\hat x = \arg\max_{x^*} P(x^*|g)$, and when posteriors are unimodal and noise is small,

$$\text{PI} \simeq I(X;\hat X) \simeq -\left\langle \log_2 \frac{\sqrt{2\pi e\, \sigma_x^2(x)}}{L}\right\rangle_x$$

with $L$ the embryo length and $\sigma_x^2(x) = \langle (x - x^*)^2\rangle_{P(x^*|x)}$ the positional error. For Gaussian fluctuations the Cramér-Rao bound gives $\sigma_x^2(x) \ge I_F^{-1}(x)$ with Fisher information $I_F(x) \simeq \bar g'(x)^2/\sigma_g^2(x)$: positional precision is the gradient's local slope divided by its local noise. This is the quantity to compute from imaging data, and it is what makes the framework testable rather than rhetorical.

The framework as usually applied assumes each cell decodes independently from its own local readout, which neglects spatially correlated fluctuations. Zhang, Mateu Hoyos, Brückner and Tkačik show what relaxing that assumption buys. Two morphogen ensembles can have identical mean profiles, identical local variance, and therefore identical PI and identical decoding maps, yet differ in their *correlational information*,

$$\text{CI} := \frac{1}{N} D_{\text{KL}}\!\left[P(\mathbf{g}|\mathbf{x})\,\big\|\,\prod_{i=1}^{N}P(g_i|x_i)\right]$$

which vanishes for independent fluctuations and grows with correlation strength and range. A cell with access to neighbours' readouts can exploit that.

The decisive finding is that the gain depends on what a cell can assume about where its neighbours are — the *structural prior* $P(x^*_{\neg i}|x^*_i)$ — and the two limiting assumptions behave oppositely. Under a Relative Locations Prior, where the cell knows the offsets $d_{ij}$ exactly, the positional error becomes

$$\sigma^2_{x,\text{RLP}}(x_i) \simeq \left(\sum_{j,k\in\mathcal{N}_i} \bar g'(x_j)\,[C^{-1}_{\mathcal{N}_i}]_{jk}\,\bar g'(x_k)\right)^{-1}$$

and the gain is *largest when fluctuations are uncorrelated*, because correlations make pooled neighbour readouts redundant. Under an Absolute Locations Prior, where the neighbours' absolute positions are known, $\sigma^2_{x,\text{ALP}}(x_i) \simeq (\bar g'(x_i)^2 [C^{-1}_{\mathcal{N}_i}]_{ii})^{-1}$ and

$$\Delta \text{PI}_{\text{ALP}} = \frac{1}{2N}\sum_{i=1}^{N}\left(\log_2 [C_{\mathcal{N}_i}]_{ii} + \log_2 [C^{-1}_{\mathcal{N}_i}]_{ii}\right)$$

which *improves with stronger correlations*, because they reduce the effective number of degrees of freedom and so let the collective signal be used to undo the shared fluctuation. Correlations are neither good nor bad for precision; which they are depends on the prior the cells have evolved to use.

The algorithmic consequence is concrete. In the uncorrelated limit, optimal RLP decoding reduces to local decoding of a uniformly pooled effective readout $g^{\text{eff}}_i \propto \sum_{j\in\mathcal{N}_i} g_j$ — spatial convolution, with the gain maximized at an intermediate kernel radius matched to the fluctuation scale, and only mild dependence on kernel shape. In the long-correlation limit with fluctuation magnitude scaling as the mean, as expected for extrinsic noise in source-diffusion-degradation models, optimal ALP decoding reduces to $g^{\text{eff}}_i \propto g_i/\sum_j g_j$ — divisive normalization, with optimal radius the whole system. Applied in sequence, in either order, the two always beat each applied alone, and across a range of CI they are synergistic. That these are the same two primitives that appear in sensory neural coding is not a coincidence the authors can explain, but it does make multi-layered developmental cascades look like successive refinement of positional information rather than redundancy. A minimal reaction-diffusion network with two diffusible normalizer species implements both.

The reported figures are for a 100-cell one-dimensional lattice, where $\log_2 N \approx 6.6$ bits is perfect specification, at an extrinsic-to-intrinsic noise ratio $\sigma_E/\sigma_I = 15$. Both bounds assume error-free communication and perfectly reproducible cell positioning; real transmission noise and real positional jitter in the lattice reduce the attainable gain by an amount the theory does not yet quantify.

## Mechanical feedback

Mechanics enters morphogenesis in two distinct ways, and conflating them causes confusion. The weak version is that chemistry patterns and mechanics executes: a gradient specifies where cells constrict, and constriction folds the sheet. The strong version is that mechanics is itself the patterning instability, with chemistry modulating it (Ch. 592).

Digit patterning is the system where the strong version has displaced the weak one. The textbook account is a Turing mechanism in the limb bud mesenchyme producing a periodic prepattern of digit condensations, with Shh from the zone of polarizing activity setting digit identity. Work on digit-forming organoids instead identifies self-organized mechanochemical instabilities: cell traction biases cell-cell interactions, and the resulting aggregation is a phase-separation problem rather than a chemical-wavelength problem. Reduced to a continuum, it becomes a one-sided degenerate Cahn-Hilliard equation with anisotropic traction flux — degenerate because the mobility vanishes where cell density does, one-sided because traction acts only in compression — whose fingering dynamics produce digit-like protrusions. The analytical work on existence of weak solutions and on structure-preserving discretization for that equation matters here because a Cahn-Hilliard system with degenerate mobility is easy to discretize in a way that violates mass conservation or positivity, and a simulation that loses either produces spurious morphologies.

Treating the two accounts as rivals is the error. A traction-driven instability and a reaction-diffusion instability can both produce periodic condensations at the same wavelength, and distinguishing them requires perturbing the mechanics and the chemistry separately. Mechanochemical models that couple morphogen dynamics to tissue mechanics explicitly, and whose bifurcation structure is computed rather than asserted (Ch. 265), are where this is being settled.

Mechanochemical coupling also propagates signals faster than diffusion alone. Cell-size heterogeneity in epithelia extends the reach of mechanochemical signals, and the connectivity of the epithelial network matters: percolation of the connected cell network reshapes collective mechanochemical dynamics and changes which mode of competitive cell elimination operates. A tissue with intermittent gaps — repair, ageing, tumorigenesis — is not a slightly perturbed confluent tissue but one on the other side of a percolation threshold.

## Growth and remodelling

A growing tissue is not an elastic body with extra material added. The standard kinematic device is the multiplicative decomposition of the deformation gradient (Ch. 586),

$$\mathbf{F} = \mathbf{F}_e\,\mathbf{F}_g$$

where $\mathbf{F}_g$ maps the reference configuration to a grown, generally incompatible intermediate configuration and $\mathbf{F}_e$ is the elastic deformation that restores compatibility. Incompatibility is the point: $\mathbf{F}_g$ need not be the gradient of any map, so growing a tissue differentially generates residual stress even with no external load, and that residual stress is what bends, buckles and folds. Stress drives further growth through a growth law $\dot{\mathbf{F}}_g = \mathbf{G}(\mathbf{F}_e, \boldsymbol{\sigma}, \ldots)$, which closes the mechanical feedback loop at tissue scale. Growth laws are phenomenological and almost never identified from data; the usual practice is to pick a form that produces the observed shape, which makes the shape evidence for little (Ch. 538).

Branching morphogenesis admits a complementary lattice treatment, where stochastic occupation and morphogen control yield branched structures whose morphology and topology are controlled by a few parameters, and mean-field models for morphogenetic processes handle tissue compartmentalization at the level of chemical profiles.

## Jamming and the rigidity transition

The mechanical state of an epithelium is not fixed. A confluent tissue has packing fraction exactly one, so the density-driven glass transition of self-propelled particle models cannot explain liquid-to-solid transitions in it; zebrafish explants show caging and viscoelasticity at constant density, with ectoderm relaxing more slowly than mesendoderm at the same density.

Bi, Lopez, Schwarz and Manning identified the missing control parameter in the vertex model. With cell energy $E_i = \beta_i(A_i - A_{i0})^2 + \xi_i P_i^2 + \gamma_i P_i$, completing the square gives an effective target perimeter $P_{i0} = -\gamma_i/(2\xi_i)$, and non-dimensionalizing the tissue energy yields

$$\varepsilon = \sum_i\left[(\tilde a_i - 1)^2 + \frac{(\tilde p_i - p_0)^2}{r}\right]$$

with $\tilde a_i = A_i/A_0$, $\tilde p_i = P_i/\sqrt{A_0}$, inverse perimeter modulus $r = \beta A_0^2/\xi$ and *target shape index* $p_0 = P_0/\sqrt{A_0}$, a preferred perimeter-to-area ratio. Since $\gamma_i$ is set by cortical tension competing with cell-cell adhesion, $p_0$ encodes single-cell properties.

Measuring the energy barrier $\Delta\varepsilon$ to T1 neighbour exchange across all possible T1 paths in 10 disordered 64-cell samples, minimized with Surface Evolver, the barrier distribution collapses onto a universal $k$-gamma form with $k = 2.2 \pm 0.2$ once scaled by its mean, so the mean barrier characterizes the mechanics completely. The mean barrier is finite for $p_0 \lesssim 3.8$ and vanishes near 3.8. The scaling ansatz $r\overline{\Delta\varepsilon} = |p_0 - p_0^*|^\beta f_\pm(r/|p_0-p_0^*|^\Delta)$ collapses onto two branches with $\Delta = 4.0\pm0.4$, $\beta = 1.0\pm0.2$ and

$$p_0^* = 3.813 \pm 0.005$$

The same critical point appears in the vibrational spectrum — Debye scaling $N(\omega)\sim\omega^2$ below $p_0^*$, a finite low-frequency plateau of floppy modes above it, and a boson peak shifting to lower frequency on approach — and in the shear modulus, which collapses with $\beta = 1.0\pm0.2$ and $\phi = 5.0\pm0.5$.

The value has a geometric explanation. At a T1 transition two of the four cells are momentarily pentagons, and a regular pentagon has $p_0^{\text{pent}} = 2\sqrt{5}(5-2\sqrt5)^{1/4} \approx 3.812$; for $p_0$ below that, pentagons cost energy and the rearrangement has a barrier, while above it they are free. An isostaticity count gives the same answer: Euler's formula with $E = Nz/2$ gives $V = N(z/2-1)$, so $M_{\text{dof}} = 2V$ degrees of freedom against $M_c = 3N$ constraints (force balance in two directions plus torque per cell) yields $z_{\text{iso}} = 5$ and $p_0^* \simeq 3.812$ — though that count assumes constraints apply per cell rather than per vertex, which is an assumption and not a derivation.

Two consequences matter for anyone building tissue models. First, the observed median shape index $\bar p = P/\sqrt A$ measured from segmented images is itself the order parameter, so the jamming state of a real epithelium is readable from a micrograph without any mechanical measurement; this was confirmed in primary human airway cultures in an asthma context. Second, the model predicts that confluent tissues become *more liquid-like* as adhesion increases, since adhesion raises $p_0$, which is the opposite of the particulate intuition where adhesion drives gelation. The earlier ordered-to-disordered transition at $p_0^{\text{hex}} = 2\sqrt2\,\sqrt[4]{3}\approx 3.722$ found by Staple et al. from ground states is measurably distinct from the rigidity transition and should not be quoted for it.

Later work extends the picture: stress-alignment feedback produces soft elasticity and active yielding in vertex models, adhesion-driven rigidification can trigger epithelial polarity, shear banding gives fluid-solid pattern formation with strain localization, curvature shifts the transition in curved tissues, and jamming transitions shape regulatory protein gradients — which closes the loop back to positional information, since a tissue's mechanical state changes the gradient it presents to its own cells.

## What the data constrain

The three frameworks are distinguished by different interventions, and morphology alone distinguishes none of them.

*Reaction-diffusion* is constrained by the wavelength's dependence on domain size and on diffusivity, and the decisive evidence is a synthetic circuit or a diffusivity perturbation, not a fit. How a pattern's dependence on domain size behaves when the domain is itself growing is taken up in Ch. 574. A model that reproduces a pattern tells you the parameter set is in a Turing island, which the scan above shows is a weak statement.

*Positional information* is the best-constrained of the three, because positional error is computable from replicate imaging without fitting a mechanism: $\sigma_x^2 = \sigma_g^2/\bar g'^2$ needs only the mean profile and its variance across embryos. What is not constrained is the structural prior, and the RLP/ALP result shows the inferred gain from cell-cell communication flips sign depending on it. Measuring the prior — estimating $P(\mathbf{x})$ from the true nuclear positions across an ensemble of embryos — is possible in *Drosophila* and is the measurement this theory asks for.

*Mechanics* is the worst-constrained. Growth laws, traction coefficients and remodelling rates are almost always chosen to reproduce the target shape; what an observed form can identify is taken up in Ch. 539, the inference of mechanical parameters from imaging in Ch. 573, and the discipline of testing a fitted model against a perturbed embryo rather than against the wild type in Ch. 577. The jamming result is the exception and shows what a well-posed mechanical claim looks like: a dimensionless control parameter with a predicted critical value, measurable directly from segmented images, with a prediction (adhesion fluidizes) that runs against intuition and can therefore be wrong.
