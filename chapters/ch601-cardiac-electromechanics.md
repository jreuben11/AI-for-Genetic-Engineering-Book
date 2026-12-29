# Chapter 601 - Cardiac Electromechanics

- [Two conductivity fields](#two-conductivity-fields)
- [Ionic models](#ionic-models)
- [Propagation and re-entry](#propagation-and-re-entry)
- [Coupling excitation to contraction](#coupling-excitation-to-contraction)
  - [Active tension or active strain](#active-tension-or-active-strain)
- [The cost of a whole heart](#the-cost-of-a-whole-heart)
- [What validates a cardiac model](#what-validates-a-cardiac-model)
- [Solvers, cohorts and variants](#solvers-cohorts-and-variants)

## Two conductivity fields

Cardiac tissue is a syncytium: myocytes are electrically coupled through gap junctions into an intracellular space that is continuous over centimetres, and that space is interleaved with an extracellular space carrying its own current. The bidomain model treats both as overlapping continua, each with its own potential and its own anisotropic conductivity tensor, exchanging current across the membrane that separates them:

$$\nabla\cdot(\sigma_i \nabla \phi_i) = \chi\!\left(C_m \frac{\partial V_m}{\partial t} + I_{\mathrm{ion}}\right), \qquad \nabla\cdot(\sigma_i \nabla \phi_i) + \nabla\cdot(\sigma_e \nabla \phi_e) = 0$$

with $V_m = \phi_i - \phi_e$, $\chi$ the membrane surface-to-volume ratio and $C_m$ the specific membrane capacitance. The second equation enforces current conservation over both spaces and is elliptic, so every time step requires a global linear solve.

The monodomain model drops the extracellular degree of freedom. It is exact only when the two conductivity tensors are proportional, $\sigma_e = \lambda \sigma_i$ — the *equal anisotropy ratio* assumption — in which case the system collapses to a single reaction-diffusion equation

$$\chi\!\left(C_m \frac{\partial V_m}{\partial t} + I_{\mathrm{ion}}(V_m, \mathbf{s})\right) = \nabla\cdot(\sigma_m \nabla V_m) + I_{\mathrm{stim}}, \qquad \sigma_m = \sigma_i(\sigma_i + \sigma_e)^{-1}\sigma_e$$

The harmonic-mean tensor $\sigma_m$ is what makes monodomain conduction velocities match bidomain ones when the assumption holds. Measured myocardium does not satisfy it: the ratio of longitudinal to transverse conductivity differs between the intracellular and extracellular spaces, and the discrepancy is what produces the "virtual electrode" polarization pattern around a stimulating electrode. The practical rule follows from that. Monodomain is adequate for propagation driven by the tissue's own excitation — sinus activation, ectopic beats, re-entry — and inadequate for anything driven by an externally applied extracellular field, which is to say defibrillation and extracellular pacing, where the bidomain's ability to produce simultaneous depolarization and hyperpolarization at different points is the phenomenon under study.

Bidomain's cost is the elliptic solve, and its conditioning degrades with mesh refinement, so preconditioning is the whole engineering problem. Partitioned schemes that decouple the two subproblems have been developed specifically for ventricular fibrillation, where the fine spatial structure makes monolithic solves expensive ("Novel bidomain partitioned strategies for the simulation of ventricular fibrillation dynamics", arXiv:2510.27447, 2025), and balancing-domain preconditioners have been ported to GPUs for the same reason ("BDDC Preconditioning on GPUs for Cardiac Simulations", arXiv:2410.14786, 2024).

## Ionic models

$I_{\mathrm{ion}}$ is a sum of currents through channels, pumps and exchangers, each with its own gating. The lineage runs from Hodgkin and Huxley's squid axon formalism through Beeler and Reuter's 1977 ventricular model and the Luo-Rudy family to the models in current use: ten Tusscher and Panfilov's 2006 human ventricular model (TP06), O'Hara and Rudy's 2011 human ventricular model (ORd), and Tomek and colleagues' 2019 revision of it (ToR-ORd), which was built specifically to behave correctly under the drug-block and ionic-perturbation conditions where ORd did not. Atrial electrophysiology uses its own models, Courtemanche-Ramirez-Nattel and Nygren among them, because the atrial action potential has a different shape and a different repolarizing current balance.

The choice is not cosmetic. A comparison of TP06 and ToR-ORd in stratified three-dimensional ventricles reports that rate-dependent behaviour — the response that matters for arrhythmia risk — differs between them, so the ionic model is a determinant of the prediction rather than an interchangeable component ("A High-Fidelity Cardiac Digital Twin for Assessing Rate-Dependent Responses", arXiv:2611.14995, 2026).

These models are stiff. Gating variables have time constants spanning microseconds to seconds, and an explicit step on the full system is limited by the fastest of them. The standard remedy is operator splitting: integrate the reaction term pointwise, integrate the diffusion term globally, and alternate. Within the reaction step, gating variables of the Hodgkin-Huxley form $\dot g = (g_\infty(V) - g)/\tau_g(V)$ are integrated by the Rush-Larsen method, which treats $V$ as frozen over the step and uses the resulting exact exponential solution:

$$g^{n+1} = g_\infty(V^n) + \left(g^n - g_\infty(V^n)\right)e^{-\Delta t/\tau_g(V^n)}$$

This is unconditionally stable in the gating variables and keeps them in $[0,1]$ at any step size, which is why it, and not a generic stiff ODE solver, is what cardiac codes use.

## Propagation and re-entry

The depolarization wavefront in myocardium is on the order of half a millimetre wide, and resolving it is what sets the mesh. Under-resolving it does not merely blur the front: it slows conduction velocity, because the discrete diffusion operator under-represents the current sink ahead of the wave, and a model with too coarse a mesh will reproduce a measured activation time only by having its conductivity tuned to compensate. A conductivity calibrated that way is mesh-dependent and does not transfer.

Re-entry is the mechanism behind most sustained arrhythmia: a wavefront that re-excites tissue it has already passed, because that tissue has recovered. In homogeneous tissue it appears as a rotating spiral in two dimensions and a scroll wave in three, and it is initiated experimentally and computationally by the same S1-S2 protocol — a conditioning wave, then a premature stimulus placed in the recovering tail where part of the tissue is excitable and part is not. The wave breaks at that boundary and the free end curls.

```python
import jax
import jax.numpy as jnp
from jax import lax

# Aliev-Panfilov: a two-variable dimensionless excitable medium. It is not an
# ionic model -- u is a scaled transmembrane potential and v a lumped recovery
# variable -- but it reproduces the upstroke, the plateau, refractoriness and
# restitution, which is what re-entry depends on, at a hundredth of the cost.
K, A, EPS0, MU1, MU2, B = 8.0, 0.15, 0.002, 0.2, 0.3, 0.15
D, DX, DT, N = 1.0, 0.5, 0.05, 200          # isotropic diffusion, uniform grid


def laplacian(u, dx=DX):
    """Five-point Laplacian with zero-flux (no-current) boundaries."""
    p = jnp.pad(u, 1, mode="edge")
    return (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
            - 4.0 * p[1:-1, 1:-1]) / dx**2


def ionic(u, v):
    du = -K * u * (u - A) * (u - 1.0) - u * v
    eps = EPS0 + MU1 * v / (MU2 + u)        # makes recovery voltage-dependent
    dv = eps * (-v - K * u * (u - B - 1.0))
    return du, dv


def step(state, _):
    u, v = state
    du, dv = ionic(u, v)
    return (u + DT * (D * laplacian(u) + du), v + DT * dv), None


def run(u, v, n_steps):
    (u, v), _ = lax.scan(step, (u, v), None, length=n_steps)
    return u, v


def s1_s2(s2_step=1300, after=10000, n=N):
    """S1 plane wave, then a cross-field S2 in its recovering tail."""
    u = jnp.zeros((n, n)).at[:, :5].set(1.0)       # S1 along the left edge
    v = jnp.zeros((n, n))
    u, v = run(u, v, s2_step)                      # let the front reach mid-tissue
    u = u.at[:n // 2, :].set(1.0)                  # S2 over half the tissue
    return run(u, v, after)


u, v = s1_s2()
print("peak u:", float(u.max()))
print("fraction of tissue depolarized:", float(jnp.mean(u > 0.3)))
```

At $t = 65$ in model time the S1 front sits near the middle of the slab, and an S2 covering half the domain breaks against its refractory tail. Five hundred model time units later the activity has not died: roughly a third of the tissue is depolarized at any instant and the peak remains near unity, which is sustained rotation rather than a decaying transient. Moving S2 earlier or later by ten time units initiates re-entry too, so the vulnerable window here is wide; in tissue with realistic restitution it is narrow, and locating it is itself the computation.

What this does *not* establish is arrhythmia risk for a patient. A two-variable medium on a square slab has no fibre architecture, no transmural heterogeneity, no scar and no Purkinje system, and each of those changes where re-entry can anchor. The clinically motivated version of this computation runs the same protocol from many pacing sites on a patient's reconstructed ventricular geometry and asks how many of them induce sustained re-entry, which is a different and much more expensive question.

## Coupling excitation to contraction

Depolarization opens L-type calcium channels, the resulting calcium entry triggers release from the sarcoplasmic reticulum, and cytosolic calcium binds troponin C, which permits cross-bridge cycling. Active tension therefore follows the calcium transient with a delay and with its own dynamics. The cross-bridge formalism of Ch. 600 is the mechanistic route, and cardiac models use it far more often than skeletal models do, because cardiac contraction is calcium-regulated rather than activation-regulated and the length dependence of calcium sensitivity — the cellular basis of the Frank-Starling relation — has no analogue in the Hill picture.

Coupling runs in both directions. *Mechano-electric feedback* returns deformation to the electrical problem through stretch-activated channels, through length-dependent calcium buffering, and through the advection of the potential field by a deforming domain. Whether it matters for a given prediction is a quantitative question: a study of cellular mechano-calcium feedback in numerical electromechanics models isolates its effect on the coupled solution and reports where neglecting it is defensible ("Influence of cellular mechano-calcium feedback in numerical models of cardiac electromechanics", arXiv:2504.03447, 2025). Neglecting it is the default in most organ-scale work, and the default is usually not justified in the paper that makes it.

### Active tension or active strain

There are two ways to put contraction into the mechanics, and they are not equivalent. The *active tension* approach adds an active stress along the fibre direction to the passive Cauchy stress, $\sigma = \sigma_{\mathrm{pas}}(F) + T_a\,\mathbf{f}\otimes\mathbf{f}$, so the total stress is additive and $T_a$ comes from the cell model. The *active strain* approach instead splits the deformation gradient multiplicatively, $F = F_e F_a$, with $F_a$ a prescribed contraction along the fibre, and evaluates the passive law on the elastic part $F_e$ alone, the same multiplicative structure used to separate growth from elastic deformation in remodelling theories. Active strain guarantees a positive-definite elasticity tensor and is therefore better behaved numerically; active tension maps more directly onto the measured force-calcium relation and is what cell models output. The two give different stresses for the same contraction, and which one a paper used belongs in its methods.

The passive side is orthotropic hyperelasticity on a fibre-sheet-normal architecture, with the Holzapfel-Ogden form the usual choice; the constitutive machinery is Ch. 587, and the nonlinear finite-element formulation is a mixed displacement-pressure discretization, which near-incompressible myocardium requires to avoid volumetric locking. Two things are specific to the heart.

First, fibre architecture. Myocardial fibre orientation rotates through the wall from roughly $-60°$ at the epicardium to $+60°$ at the endocardium, and that rotation is what makes the ventricle wring rather than merely squeeze. Diffusion tensor imaging measures it ex vivo, but patient images do not carry it, so organ models assign it by rule: solve a Laplace problem between the endocardial and epicardial surfaces to get a transmural coordinate, then interpolate helix and sheet angles along it. Laplace-Dirichlet rule-based methods are now the default, and the angles they interpolate between are themselves parameters, usually taken from a handful of ex vivo hearts.

Second, loading. A ventricle is not loaded by prescribed tractions: it is loaded by a cavity pressure that depends on the volume it is ejecting into a circulation that depends in turn on the ventricle. Closing that loop requires coupling each chamber to a lumped circulatory model with valve states switching between isovolumic and ejection phases, and the resulting pressure-volume loop is the quantity most often compared against measurement. The unloaded reference configuration is a further problem: the imaged geometry is pressurized, so the stress-free state has to be recovered before any stress is meaningful (Ch. 604).

## The cost of a whole heart

Organ-scale electromechanics has three nested costs: the ionic ODEs at every node at every step, the diffusion solve, and the nonlinear mechanics solve. Historically that meant CPU clusters, which is why calibration and uncertainty analysis — both of which need many runs — were effectively out of reach.

GPU implementations have changed the arithmetic. A PyTorch-based finite-element framework reports a four-chamber electromechanics and closed-circulation simulation with 1.66 million displacement unknowns completing five cardiac cycles in 2.4 hours on a single NVIDIA GeForce RTX 5090, with twelve-lead ECGs matching a reference simulation at a mean correlation coefficient of 1.00 and four-chamber pressure-volume loops reproduced to within 0.95 mL and 1.01 mmHg in every chamber (Zhou et al., 2026, arXiv:2612.17709). The figure comes with a condition that is easy to lose: the excitation in that run is reaction-eikonal, not full monodomain.

That substitution is the main lever on cost. The eikonal model abandons the reaction-diffusion description and solves instead for activation time $T(\mathbf{x})$ directly, as a static Hamilton-Jacobi equation $\sqrt{\nabla T^{\top} M \nabla T} = 1$ with $M$ built from the conduction-velocity tensor. One solve replaces thousands of time steps. The price is that an eikonal model has no repolarization, no refractoriness and therefore no re-entry: it cannot represent the phenomenon that most arrhythmia studies exist to study. Extensions that restore re-excitability recover part of that capability at a fraction of monodomain cost ("An eikonal model with re-excitability for fast simulations in cardiac electrophysiology", arXiv:2410.22583, 2024), and reaction-eikonal schemes graft a reaction term onto eikonal-prescribed activation to recover an action-potential shape without paying for front propagation.

The choice between them is therefore a choice about which question is being asked. Pressure-volume loops, ECG morphology and mechanical function tolerate eikonal excitation. Arrhythmia induction, defibrillation and conduction block do not, and a paper reporting a cheap whole-heart run should be read for which of these it used.

## What validates a cardiac model

Benchmarks exist for the pieces. The N-version monodomain propagation benchmark fixed a geometry, a stimulus and an ionic model so that independent codes could be compared on activation times, and community mechanics benchmarks do the same for passive inflation and active contraction. Clearing them establishes that a code solves the stated equations, which is code verification (Ch. 605) and not validation.

Validation against a patient is harder, because the quantities a model predicts best are not the quantities that are measured. Activation times are measurable by electroanatomic mapping in patients who are already undergoing an ablation procedure, which is a selected population. Twelve-lead ECG is universally available but is a heavily filtered projection of the activation sequence through a torso whose conductivity is itself modelled, so ECG agreement constrains the model weakly — and the heart-torso coupling has to be solved to make the comparison at all (arXiv:2402.06308, 2024). Chamber volumes and strain come from imaging with their own measurement error. Intracellular calcium, active tension and fibre stress — the variables that carry the model's mechanistic content — are not measurable in vivo at all.

The honest statement of what a personalized cardiac model has been shown to do is therefore usually narrower than the statement made for it, and generative and surrogate approaches that reduce the calibration burden (arXiv:2612.19380, 2026) change the cost of fitting without changing what the fit is evidence for.

## Solvers, cohorts and variants

openCARP is the open-source reference for cardiac electrophysiology and carries the ionic-model library and the limpet cell-model compiler with it; svMultiPhysics is Stanford's finite-element solver for coupled cardiac and vascular problems and the successor to svFSI (arXiv:2607.19631, 2026); life$^{\mathrm{x}}$ implements the Politecnico di Milano electromechanics stack; and simcardems couples FEniCS-based mechanics to cell models for simulations at cell-to-organ scale. These differ in which couplings they close, not merely in speed, and a result is not portable between them without re-verification.

A *virtual cohort* replaces the single personalized model with a population: sample the parameters that vary between individuals, discard the samples that fail physiological acceptance criteria, and report the distribution of outcomes rather than one trajectory. This is the structure that makes a mechanistic cardiac model usable as evidence at all, because it converts a point prediction with unquantified error into a distribution whose spread reflects the parameters the model was never going to pin down. Its weakness is that the acceptance criteria do the work: a cohort calibrated to reproduce normal electrophysiology will reproduce normal electrophysiology, and the sampling distribution is almost never derived from measured inter-individual variability.

Two applications are where cardiac simulation has the strongest claim. *Variant modelling* maps a channelopathy or sarcomere mutation onto the parameters of the ionic or contraction model — a gain-of-function in the late sodium current for a long-QT type 3 variant, a change in calcium sensitivity for a hypertrophic cardiomyopathy sarcomere variant — and asks what the cell and tissue do under that perturbation. The step from a variant to a parameter change is the weak link: it requires patch-clamp or myofilament characterization of that specific variant, which exists for a small minority of them, and in its absence the mapping is an assumption rather than a measurement (Ch. 121 covers variant effect prediction, which does not supply this).

*Drug-induced arrhythmia prediction* is the application with regulatory traction. The CiPA initiative reframed proarrhythmia assessment away from the hERG-block-and-QT surrogate towards mechanistic simulation: characterize a compound's block of several currents in vitro, put those blocks into a human ventricular ionic model, and score the resulting action potential for a proarrhythmia marker. Its appeal is that it addresses the known defect of the surrogate, which is that multi-channel blockers can be safe despite hERG block. What it inherits is the ionic model's own dependence on parameters, and the ToR-ORd model was built in part because the earlier ORd model misbehaved under exactly the drug-block perturbations this application applies to it.
