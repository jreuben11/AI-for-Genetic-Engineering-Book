# Chapter 592 - Active Matter and Cytoskeletal Mechanics

- [Active stress](#active-stress)
- [Hydrodynamics of an active nematic](#hydrodynamics-of-an-active-nematic)
  - [The generic instability](#the-generic-instability)
  - [Defects and active turbulence](#defects-and-active-turbulence)
- [Biological nematics](#biological-nematics)
- [Actomyosin networks](#actomyosin-networks)
  - [Where contraction comes from](#where-contraction-comes-from)
  - [Filament simulators](#filament-simulators)
- [The cell cortex and its flows](#the-cell-cortex-and-its-flows)
  - [What can be measured](#what-can-be-measured)
- [Learning active hydrodynamics](#learning-active-hydrodynamics)
- [Engineering activity](#engineering-activity)

A passive material left alone relaxes to equilibrium and stops. The cytoskeleton, a cell monolayer or a bacterial film does not, because each constituent consumes fuel and exerts force. Materials driven at the scale of their own components are called active matter. They flow without a pressure gradient, contract without a load, and organize into patterns with no equilibrium counterpart. The theory is an extension of liquid-crystal hydrodynamics by a single term, and it describes phenomena from the polarization of a zygote to cell extrusion from an epithelium. Individual motors are treated in Ch. 236 and Ch. 590, the mechanics of whole embryonic tissues in Ch. 573.

## Active stress

A motor pulling on two filaments applies equal and opposite forces, since nothing external pushes on the pair. The leading term in the far field is therefore a **force dipole**, and a density of dipoles aligned with a local axis $\mathbf n$ gives an average stress

$$\boldsymbol\sigma^{a}=-\alpha\,\mathbf Q,\qquad \mathbf Q=S\big(\mathbf n\otimes\mathbf n-\tfrac1d\mathbf I\big),$$

with $\mathbf Q$ the orientational order tensor and $S$ its magnitude. With this sign $\alpha>0$ is **extensile**: units push outwards along their axis, as kinesin-driven microtubule bundles do. $\alpha<0$ is **contractile**, as in most actomyosin. An isotropic part, $\zeta\,\mathbf I$ with $\zeta>0$ for contraction, acts as an active tension and is the main effect in a disordered cortex. Sign conventions differ between papers and must be checked before a parameter is reused.

This stress cannot be derived from a free energy. In terms of Ch. 590 its presence means broken detailed balance at the scale of the field.

Two order parameters are in use. **Polar** order distinguishes the head from the tail of $\mathbf n$, as in a migrating cell sheet or an array of aligned filaments of one polarity. **Nematic** order does not, as in antiparallel bundles or elongated cells. Active systems are also classed as *wet*, when momentum is conserved and flow is long-ranged, or *dry*, when a substrate absorbs it.

## Hydrodynamics of an active nematic

Three equations close the description. The order tensor is advected, rotated and aligned by flow and relaxes through a molecular field $\mathbf H=-\delta\mathcal F/\delta\mathbf Q$:

$$\partial_t\mathbf Q+\mathbf v\cdot\nabla\mathbf Q=\lambda S\,\mathbf E+[\mathbf Q,\boldsymbol\omega]+\Gamma\,\mathbf H,$$

where $\mathbf E$ and $\boldsymbol\omega$ are strain rate and vorticity and $\lambda$ the flow-alignment parameter. The flow follows from incompressible Stokes balance,

$$\eta\nabla^2\mathbf v-\nabla p+\nabla\cdot(\boldsymbol\sigma^{a}+\boldsymbol\sigma^{\rm el})-\xi\mathbf v=\mathbf 0,\qquad \nabla\cdot\mathbf v=0,$$

with elastic stress $\boldsymbol\sigma^{\rm el}$ and substrate friction $\xi$. Comparing active stress with elasticity $K$ gives the **active length**

$$\ell_a=\sqrt{K/|\alpha|},$$

and comparing viscosity with friction the **hydrodynamic length** $\ell_h=\sqrt{\eta/\xi}$, beyond which flow is screened.

### The generic instability

A uniformly aligned active nematic is unstable. A slight bend in an extensile material drives a shear flow that increases the bend. For a perturbation of wavenumber $k$ along the axis the growth rate, with unit order and without friction or elastic back-stress, is

$$s=\frac{\alpha(1+\lambda)}{2\eta}-\Gamma Kk^2 .$$

Long wavelengths always grow in an infinite sample, however small $\alpha$ is. Confinement cuts off the smallest $k$ and restores a finite threshold, so the same extract can be quiescent in a narrow channel and flowing in a wide one. Contractile material is unstable instead to splay, with $1-\lambda$ in place of $1+\lambda$. The consequence for engineering is that order cannot be made stable by better alignment. It requires confinement, friction or lower activity.

### Defects and active turbulence

Growth of the bend ends in pairs of **topological defects**, points around which the axis turns by $+\tfrac12$ or $-\tfrac12$ of a full revolution. Total charge is conserved, so they are created and destroyed in pairs. The two differ in symmetry. A $-\tfrac12$ defect has threefold symmetry and no preferred direction. A $+\tfrac12$ defect has a head and a tail, and in an active medium the stress around it drives a flow through its core: it propels itself, towards its head if extensile and its tail if contractile. The direction of motion thus reports the sign of activity from a movie alone.

The resulting state is chaotic flow at vanishing Reynolds number, called **active turbulence**. In simulations vortex areas follow an exponential distribution whose scale is set by $\ell_a^2$, and vorticity grows linearly with activity (Giomi, *Phys. Rev. X* 2015). Unlike inertial turbulence, it has a characteristic size.

The program solves the equations with elastic back-stress and friction omitted, in units where $\eta=\Gamma=K=1$, using Fourier transforms on a periodic domain. It first compares the growth of a small perturbation with the formulas above, which validates signs and coefficients, and then counts defects in the chaotic state.

```python
import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)

N, L, DT = 128, 64.0, 0.01
k1 = 2 * jnp.pi * jnp.fft.fftfreq(N, L / N)
KX, KY = jnp.meshgrid(k1, k1, indexing="ij")
K2 = KX**2 + KY**2; IK2 = jnp.where(K2 > 0, 1 / jnp.where(K2 > 0, K2, 1), 0.0)
DEALIAS = (abs(KX) < 2/3 * k1.max()) & (abs(KY) < 2/3 * k1.max())
fwd = lambda a: jnp.fft.fft2(a) * DEALIAS
inv = lambda a: jnp.fft.ifft2(a).real

def flow(Qxx, Qxy, alpha, eta=1.0):
    """Incompressible Stokes flow driven by the active stress -alpha Q."""
    a, b = fwd(Qxx), fwd(Qxy)
    fx = -alpha * 1j * (KX * a + KY * b)
    fy = -alpha * 1j * (KX * b - KY * a)
    div = (KX * fx + KY * fy) * IK2
    return (fx - KX * div) * IK2 / eta, (fy - KY * div) * IK2 / eta

def step(state, alpha, K=1.0, C=1.0, lam=0.7):
    Qxx, Qxy = state
    ux, uy = flow(Qxx, Qxy, alpha)
    vx, vy = inv(ux), inv(uy)
    Exx, Exy = inv(1j * KX * ux), inv(0.5j * (KY * ux + KX * uy))
    w = inv(1j * (KX * uy - KY * ux))
    S2 = 4 * (Qxx**2 + Qxy**2)
    def advance(q, source):
        h = fwd(q); adv = vx * inv(1j * KX * h) + vy * inv(1j * KY * h)
        rhs = h + DT * fwd(-adv + source + C * (1 - S2) * q)
        return inv(rhs / (1 + DT * K * K2))               # implicit elasticity
    return (advance(Qxx, lam * Exx - w * Qxy), advance(Qxy, lam * Exy + w * Qxx))

run = jax.jit(lambda s, alpha, n: jax.lax.fori_loop(0, n, lambda _, z: step(z, alpha), s))
aligned = lambda th: (0.5 * jnp.cos(2 * th), 0.5 * jnp.sin(2 * th))
rms_flow = lambda s, alpha: float(jnp.sqrt(sum((inv(u) ** 2).mean() for u in flow(*s, alpha))))

def defects(Qxx, Qxy):
    """Winding of the director angle around each plaquette: +1/2 and -1/2 counts."""
    th = 0.5 * np.arctan2(Qxy, Qxx)
    ring = [th, np.roll(th, -1, 0), np.roll(np.roll(th, -1, 0), -1, 1), np.roll(th, -1, 1)]
    d = sum((b - a + np.pi/2) % np.pi - np.pi/2 for a, b in zip(ring, ring[1:] + ring[:1]))
    q = np.round(d / np.pi).astype(int)
    return (q == 1).sum(), (q == -1).sum()


x = jnp.arange(N) * L / N
for alpha, axis, name, sign in ((0.25, 0, "extensile, bend  ", 1), (-0.5, 1, "contractile, splay", -1)):
    wave = 1e-4 * jnp.sin(4 * jnp.pi * x / L)
    s0 = aligned(jnp.broadcast_to(wave[:, None] if axis == 0 else wave[None, :], (N, N)))
    s1 = run(s0, alpha, 2000); s2 = run(s1, alpha, 1000)
    got = float(jnp.log(jnp.abs(s2[1]).max() / jnp.abs(s1[1]).max())) / (1000 * DT)
    want = abs(alpha) * (1 + sign * 0.7) / 2 - (4 * jnp.pi / L) ** 2
    print(f"{name} growth rate {got:.4f}, linear theory {want:.4f}")

rng = np.random.default_rng(0)
for alpha in (1.0, 2.0, 4.0):
    s = run(aligned(0.05 * jnp.array(rng.normal(size=(N, N)))), alpha, 5000)
    plus, minus, speed = [], [], []
    for _ in range(12):
        s = run(s, alpha, 250)
        p, m = defects(*map(np.array, s)); plus.append(p); minus.append(m); speed.append(rms_flow(s, alpha))
    print(f"alpha {alpha:.0f}: +1/2 {np.mean(plus):4.1f}, -1/2 {np.mean(minus):4.1f}, rms flow {np.mean(speed):.2f}")
```

Measured growth rates agree with theory to better than 1% for the bend of the extensile case and the splay of the contractile one. In the chaotic state the counts of the two defect types are equal at all times, as topology requires on a periodic domain and as any solver must reproduce. Defects multiply with activity, from about 2 pairs to 9 to 42 as $\alpha$ doubles twice, while the flow speeds up. At the lowest activity the box holds so few that its size affects the count. The coarse grid resolves each defect core with only a few points, so counts at the highest activity should be checked for convergence before use.

Production solvers use the same structure with adaptive time steps, or lattice-Boltzmann methods for the flow where boundaries are complex, and finite elements on curved surfaces.

## Biological nematics

**Reconstituted microtubules and kinesin** at an oil-water interface were the first system in which persistent creation and annihilation of defects was filmed (Sanchez et al., *Nature* 2012), and they remain the quantitative test bed because activity can be set by ATP concentration.

**Epithelia** show nematic order when cells are elongated. In monolayers of MDCK and other lines, cell extrusions occurred preferentially at $+\tfrac12$ defects, appearing about 100 minutes after the defect. Isotropic stress inferred from traction measurements was compressive at the head of the defect, YAP was cytoplasmic there in more cells, and the flow pattern was that of an extensile nematic. Star-shaped confinement placed defects at the tips and moved extrusions there, whereas laser-induced apoptosis did not create defects, which argues that the defect precedes the death and not the reverse (Saw et al., *Nature* 2017).

An individual epithelial cell contracts, and yet the monolayer behaves as extensile. Activity in the continuum equation is a coarse-grained quantity that includes neighbour forces and traction. Its sign cannot be inferred from the contractility of the unit, and a knockdown of myosin need not simply scale $\alpha$.

**Neural progenitor cultures** accumulate cells at $+\tfrac12$ defects and lose them from $-\tfrac12$ ones (Kawaguchi et al., *Nature* 2017), showing that defect geometry can also direct cell density.

Three cautions apply to any claim that a tissue is an active nematic. Orientation computed from an image always contains defects, noise included, so the number should be compared with that from shuffled or synthetic orientations at the same smoothing scale. The defect density depends on that scale. And colocalization of an event with defects should be tested against a null that preserves cell density and orientation, since defects also mark places where cells are rounder or less crowded.

## Actomyosin networks

### Where contraction comes from

A motor sliding two randomly oriented filaments is as likely to extend as to contract them. Contraction of a disordered network therefore needs a broken symmetry. The main candidate is the nonlinearity of the filament: it supports tension and buckles under compression, so extensile configurations are relieved and contractile ones transmit force. Motors that dwell at filament ends and treadmilling provide others. Crosslinking has an intermediate optimum. Too few links and force is not transmitted, too many and filaments cannot rearrange.

Simulations make the connection to continuum parameters. In Cytosim networks of 5,000 flexible filaments, contractile stress rose linearly with filament density, and its dependence on motor speed and stall force followed a mean-field estimate that combines the motor's force-velocity relation with viscous drag of the network. Viscosity scaled with density in the same way, so contraction rate was independent of density and density fluctuations grew at the same rate as the mean, a marginally stable state (Alexandre et al., arXiv:2601.02164). These simulations were two-dimensional and omitted steric repulsion, hydrodynamic coupling and filament turnover. The last of these sets the steady state in living cortex.

### Filament simulators

| Code | Representation | Strength |
|---|---|---|
| Cytosim (Nedelec and Foethke, *New J. Phys.* 2007) | Inextensible bendable fibres, implicit Langevin dynamics, discrete motors | Spindles, asters, contractile rings; broad set of ready components |
| MEDYAN (Popov et al., *PLoS Comput. Biol.* 2016) | Mechanics coupled to stochastic reaction-diffusion | Turnover, chemistry and force-sensitive kinetics |
| AFINES (Freedman et al., *Biophys. J.* 2017) | Bead-spring filaments, motors, crosslinkers | Network architecture and transport |
| aLENS (Yan et al., arXiv:2109.08206) | Rigid filaments, sterics as constraints | Dense systems, up to $10^5$ filaments and beyond |

The last entry shows where the cost lies. Hard-core repulsion through a potential forces tiny time steps. aLENS solves non-overlap as a constrained optimization at each step and takes steps one to two orders of magnitude longer than pairwise potentials permit. Its binding kinetics obey detailed balance in the passive limit, a property worth testing in any code: with motor speed set to zero, crosslinker occupancy and filament statistics must be those of equilibrium. A violation there appears later as spurious activity.

Parameters are the binding and unbinding rates, their dependence on force, step speed, stall force, stiffness and copy number. Only some have been measured for a given isoform, and usually in a different geometry. A simulation should report which conclusions survive variation of those that were guessed.

## The cell cortex and its flows

The cortex is a thin actomyosin layer beneath the membrane. On timescales longer than turnover it is a viscous active film. In one dimension along an axis, tension and force balance are

$$T=\zeta(c)+\eta\,\partial_xv,\qquad \partial_xT=\xi v,$$

where $\zeta(c)$ is active tension set by myosin concentration $c$. Flow runs towards higher contractility over a distance $\ell_h=\sqrt{\eta/\xi}$.

The *C. elegans* zygote is the reference case. Laser cuts of the cortex showed tension about twice as high in the anterior as in the posterior when measured across the long axis, and no detectable gradient along it. The film model driven by the measured myosin distribution reproduced the flow with a hydrodynamic length of about 14 µm, long enough for a local contraction to move cortex over much of the embryo (Mayer et al., *Nature* 2010). The same measurement warns against a common inference. Flow does not point from low to high tension; tension along the flow was uniform, and the *gradient of active stress* was balanced by viscous stress.

The cortex also generates torque. The two halves of the zygote counter-rotate at about 3 µm/min, and an active chiral film fits this with a ratio of torque to tension of 0.58 ± 0.09. Mild changes in Rho signalling altered chiral flow with little effect on flow along the axis, and at the four-cell stage changed the skew of the axis that sets left and right (Naganathan et al., *eLife* 2014). Cortical chirality thus connects a molecular handedness to body plan.

Myosin is carried by the flow it generates. This **mechanochemical feedback** concentrates it further, and above a critical contractility the uniform cortex breaks into pulses, rings or a single cap without any chemical patterning. Turnover opposes the instability and sets a minimum duration for a pattern. The equations have the form of an advected reaction-diffusion system (Ch. 288), and coupling them to a polarity network such as the PAR proteins gives the standard model of zygotic polarization.

### What can be measured

Particle image velocimetry on labelled actin or myosin gives $\mathbf v$. Laser ablation gives initial recoil velocity, proportional to tension with a drag coefficient that is not measured, so recoil supports ratios between directions and conditions and not absolute tension. Fluorescence recovery gives turnover. Microrheology gives apparent moduli (Ch. 593).

From velocity alone, $\zeta/\eta$ and $\ell_h$ are the identifiable combinations. A mutant with slower flow may have lower contractility or higher viscosity, and velocity data cannot say which. Separating them needs one absolute force, and a design that manipulates only one, such as optogenetic recruitment of a Rho activator to a defined region.

## Learning active hydrodynamics

Activity and elasticity are hard to measure directly and enter observable statistics together, which makes this a natural inverse problem. Three approaches have been demonstrated.

**Parameter regression from simulation.** A network trained on lattice-Boltzmann simulations labelled with $\alpha$ and $K$ was applied to movies of microtubule-kinesin nematics. It inferred that activity rises and elasticity falls with ATP, and simulations rerun with the inferred values matched the measured correlation length and defect density, a check on statistics that were not the training target. It also mapped light-controlled activity in actomyosin in space and time. A second network forecast the director field directly from image sequences. Agreement pixel by pixel is meaningful only within the Lyapunov time, estimated at 3.6 defect lifetimes, and beyond that the comparison has to be statistical (Colen et al., *PNAS* 2021).

**Parameter and model inference from flow.** Where orientation is not visible, the time-resolved kinetic-energy spectrum was sufficient in simulation to recover activity and elasticity, and to tell active nematics from a scalar active fluid by resimulating with the parameters fitted under each. Of 100 test cases per model all of one and 97 of the other were assigned correctly (Mohapatra et al., arXiv:2607.20100). Test data came from the same equations as training data, on a restricted parameter range and without measurement noise.

**Sparse regression of the equations.** Candidate terms are evaluated on measured fields and a sparse combination is selected, so that the output is a partial differential equation whose coefficients can be compared with theory (Joshi et al., *Phys. Rev. Lett.* 2022; Golden et al., *Sci. Adv.* 2023). Derivatives amplify noise, and a weak formulation that integrates against test functions is the usual remedy.

All three inherit the hydrodynamic model as an assumption or a library. A regressor returns values of $\alpha$ and $K$ for any movie, a nematic or not. The guard is the one these studies used: resimulate with the inferred parameters and compare statistics held out from the fit, and permit the answer that no candidate fits.

## Engineering activity

Active materials assembled from purified filaments and motors, and cells with altered contractility, are both design targets. The theory gives a short list of handles.

| Handle | Effect | Implementation |
|---|---|---|
| Activity $\alpha$ | Defect density, flow speed | ATP, motor concentration or variant; light-gated motors |
| Active length against system size | Quiescent, laminar or chaotic flow | Channel width, droplet radius, micropatterns |
| Friction $\xi$ | Screens flow, damps chaos | Substrate, depth of the surrounding fluid |
| Boundary orientation | Fixes total defect charge | Patterned adhesion, curvature |
| Turnover | Limits pattern lifetime | Actin regulators, degradation tags |

Topology provides the most robust of these. Tangential alignment on a sphere forces a total charge of +2, so a nematic shell must carry defects whatever its composition, and a designed confinement determines how many and roughly where. Quantities that depend on the magnitude of $\alpha$ need calibration in each preparation. For a genetic perturbation of the cytoskeleton the useful measurement plan is a ratio of tensions from ablation, a flow field, a turnover time and one absolute force. With these the change can be assigned to contractility, viscosity, friction or turnover, and without them it can only be described as a change in shape.
