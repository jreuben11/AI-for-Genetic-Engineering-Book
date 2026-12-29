# Chapter 538 - Growth, Remodelling, and Form Optimization

- [Two kinematics of growth](#two-kinematics-of-growth)
- [Residual stress and incompatibility](#residual-stress-and-incompatibility)
- [Growth as motion of a surface](#growth-as-motion-of-a-surface)
- [The mechanostat](#the-mechanostat)
- [A setpoint that adapts](#a-setpoint-that-adapts)
- [Topology optimization and trabecular architecture](#topology-optimization-and-trabecular-architecture)
- [Designing a scaffold the bone will accept](#designing-a-scaffold-the-bone-will-accept)
- [Pareto fronts in morphospace](#pareto-fronts-in-morphospace)
- [When optimality selects its own mechanism](#when-optimality-selects-its-own-mechanism)
- [What optimality does not explain](#what-optimality-does-not-explain)

## Two kinematics of growth

Growth adds mass, and the mass has to go somewhere. Two kinematic descriptions divide the field. Volumetric growth generates material throughout the bulk, and is represented by multiplying the deformation gradient into elastic and growth parts, F = F_e F_g, a decomposition borrowed from finite plasticity and applied to growing tissue by Rodriguez, Hoger and McCulloch (*J. Biomech.* 27:455, 1994) after the analytical description of growth by Skalak and colleagues (*J. Theor. Biol.* 94:555, 1982); the standard accounts are Goriely (*The Mathematics and Mechanics of Biological Growth*, Springer, 2017) and Taber (*Continuum Modeling in Mechanobiology*, Springer, 2020). Surface growth deposits material at a moving boundary and is described by a kinetic relation for the accretion velocity.

In linearized elasticity the multiplicative decomposition becomes additive: a symmetric growth strain or eigenstrain ε_g shifts the stress-free state, the elastic strain is ε(u) − ε_g, and the trace of ε_g measures the local volume added. The two pictures are usually treated as separate modelling traditions, which is the first thing the optimality formulations below put in question.

Internal and external remodelling are a parallel distinction, drawn on whether a density field or a surface is the object that changes. For internal remodelling the governing equation is ρ_t = F; for external remodelling it is C_t = F N, the surface moving along its normal at rate F. The two have different consequences. A void can form inside a trabecula in internal remodelling, disconnected from the marrow space; in external remodelling it cannot (Besler, Kemp, Forkert and Boyd, arXiv:2111.04935).

## Residual stress and incompatibility

A growth field need not be compatible: there may be no displacement field whose symmetric gradient equals it. The incompatible part generates stress even with no external load, which is why cutting a growing tissue makes it spring open. The geometric reading replaces the growing body with a Riemannian manifold carrying an evolving metric, internal stress appearing as nontrivial curvature, and this construction is closely related to the multiplicative decomposition.

Residual stress matters practically because it is the reason an imaged geometry is not a reference configuration (Ch. 537). It also means that the stress field a remodelling law responds to is not the stress a naive simulation on the imaged geometry computes. Where the growth law is written in terms of a homeostatic stress, the target itself has geometric structure (Erlich and Zurlo, *J. Mech. Phys. Solids* 201:106155, 2025).

## Growth as motion of a surface

Bone adaptation happens at the interface between marrow and bone tissue. Granting that the surface is orientable and locally smooth, adaptation becomes an extrinsic geometric flow, C_t = F N, and the whole apparatus of level-set methods applies: the surface is the zero level set of an embedding φ satisfying φ_t + F|∇φ| = 0, and topological change is handled without special treatment. That matters because topological change is the characteristic event of trabecular remodelling — rods disconnect, plates develop holes. The consequence for method choice is stated bluntly: "Any algorithm that cannot handle topological changes, such as those assuming diffeomorphisms, are not appropriate for modeling adaptation", which is why the registration machinery of Ch. 523 succeeds on brains and not on bone microarchitecture within a single subject.

The quantity F, which Besler and colleagues name the adaptation function, carries the entire biology. It is Frost's mechanostat graph, it is the continuous summary of osteoblast and osteoclast activity in a dynamical-systems reading, and it is the emergent rule in a cellular-automaton reading. The specific model they analyse is curvature-based bone adaptation, F = a − bκ, with a an advection constant and b a positive curvature constant, which they show is the continuous limit of the discrete simulated bone atrophy method. Thin, highly curved connections resorb first. Rewriting as F = b(⟨κ⟩ − κ) with ⟨κ⟩ = a/b gives the stopping condition: adaptation halts when the surface has constant mean curvature everywhere, which is the Young–Laplace equation of soap films, and connects directly to the minimal-surface families used for tissue scaffolds.

Two simulations on ten 10 mm cubes of bovine trabecular bone imaged at 20 µm make the point about measurement. With a = −1 µm yr⁻¹ and b = 100 µm² yr⁻¹, eroding a 100 µm rod at roughly 2 µm yr⁻¹, bone mineral density fell almost linearly and at nearly the same rate across subjects while the connectivity-density response was subject-specific. Setting a/b equal to each subject's own surface-average mean curvature — which ranged from −0.13 to 2.21 mm⁻¹ across the ten — makes the flow volume-preserving: bone mineral density barely changes while surface area falls and the structure model index rises. Bone health can therefore change in ways that areal or volumetric bone mineral density fundamentally cannot measure, which requires structure-level imaging to detect.

The authors are explicit that the specific model is not predictive: curvature-based adaptation and its predecessor are "unlikely to accurately predict in vivo bone microarchitectural changes", because the link to surface tension gives bubble-like architectures if the model runs beyond about 30 years. Their appendix also corrects the field's connectivity-density convention, which used the two-dimensional Euler-characteristic relation χ = 1 − n where three dimensions require χ = 2 − 2g, so published connectivity densities are half their true value; their recommendation is not a backwards-incompatible change but a note in the margins.

## The mechanostat

Frost's mechanostat (*Anat. Rec.* 219:1, 1987; *J. Bone Miner. Metab.* 18:305, 2000) posits a setpoint: bone forms where the mechanical stimulus exceeds it and resorbs where it falls below, with a lazy zone in between where neither happens. Attempts have been made to measure the adaptation function experimentally and to establish whether the lazy zone exists.

The following integrates the simplest model that carries the idea, treating bone as a cellular solid whose effective modulus scales as the square of the volume fraction, so that under load F the strain energy density goes as F²/f².

```python
import numpy as np

def adapt(force, years, f0=0.85, setpoint0=None, gain=0.02,
          setpoint_rate=0.0, dt=0.05):
    """Integrate a one-compartment bone-adaptation model.

    The tissue is a cellular solid whose effective modulus scales as the square
    of the bone volume fraction f, so under a load of magnitude F the strain
    energy density is U proportional to F^2 / f^2. Volume fraction changes in
    proportion to the departure of U from a setpoint. With setpoint_rate = 0 the
    setpoint is fixed, which is Frost's mechanostat. With setpoint_rate > 0 the
    setpoint drifts toward the current stimulus, but only while bone is being
    formed, which is the osteostat hypothesis that newly formed osteocytes encode
    the load they are born into. Parameters are illustrative, not fitted.
    """
    force = np.asarray(force, dtype=float)
    f = f0
    s = setpoint0 if setpoint0 is not None else 1.0 / f0 ** 2
    n = int(years / dt)
    out_f, out_s = np.empty(n), np.empty(n)
    for i in range(n):
        F = float(np.interp(i * dt, np.arange(len(force)), force))
        u = F ** 2 / f ** 2
        df = gain * (u - s) * dt
        f = float(np.clip(f + df, 1e-3, 1.0))
        if df > 0:
            s += setpoint_rate * df * (u - s)
        out_f[i], out_s[i] = f, s
    return np.arange(n) * dt, out_f, out_s

years, hold = 60.0, 30.0
for label, level in [("mild (65%)", 0.65), ("severe (30%)", 0.30)]:
    schedule = np.where(np.arange(int(years)) < hold, level, 1.0)
    for name, rate in [("mechanostat", 0.0), ("osteostat", 2.0)]:
        t, f, s = adapt(schedule, years, setpoint_rate=rate)
        print(f"{label:13s} {name:12s} f(30y)={f[int(hold / 0.05) - 1]:.3f}  "
              f"f(60y)={f[-1]:.3f}  setpoint x{s[-1] / s[0]:.2f}")
```

## A setpoint that adapts

The osteostat hypothesis places the setpoint in the osteocytes rather than in the mechanics, on the argument that "A setpoint is not an inherent mechanical property of matter" (bioRxiv 10.64898/2026.06.23.734120, preprint). Its central assumption is that newly formed osteocytes are adapted to the loads prevailing at their birth, so the setpoint drifts toward the current stimulus during formation and not during resorption; osteocyte death lowers the total signal, which scales with osteocyte density, without moving the setpoint.

The consequence is an asymmetry between loss and recovery, and the simulation above reproduces its direction. Under mild unloading the two models agree during the unloaded period and nearly agree on recovery, reaching volume fractions of 0.826 and 0.776 at sixty years. Under severe unloading they agree during the loss phase, 0.355 against 0.353 at thirty years, and diverge sharply afterwards: the fixed-setpoint model returns to 0.818 while the adapting one reaches only 0.586, its setpoint having risen 2.10-fold. Bone loss then depends on loading history rather than on the percentage load change alone, which the authors state matches experimental observation, and apparent lazy-zone signatures emerge from setpoint adaptation rather than from a genuine dead band.

The illustrative model carries real limits, most of them the paper's own. There is no direct experimental evidence that a mechanical setpoint is encoded in osteocytes; the formulation has no spatial dependence, no osteocyte network topology, no microarchitecture, no fluid-flow signal propagation, no matrix damage and no mineralization; and because mechanically driven apoptosis is excluded, it does not reproduce the observed fall in osteocyte density during unloading. Anosteocytic bone, which adapts mechanically without osteocytes, is named as the test that could falsify the theory.

## Topology optimization and trabecular architecture

Topology optimization asks which material distribution minimizes compliance under a volume constraint, and early results on prescribed mechanical competence produced structures remarkably similar to a section through the humeral head. That resemblance is the formal content of Wolff's intuition, and it is also the trap: a resemblance between an optimum and an anatomy is evidence about the optimization problem one chose, not about the biology.

The useful version of the question runs in the other direction. Rather than asking whether bone is optimal, one asks what objective would make the observed architecture the optimum — the question Besler and colleagues close on by invoking Huiskes: if bone is the answer, then what is the question? Deriving the mechanostat as the Euler–Lagrange equation of some Lagrangian would answer it, and that has not been done.

## Designing a scaffold the bone will accept

The engineering version of the problem is better posed, because the objective is stated rather than inferred. An orthopedic scaffold too stiff for its host redistributes load away from bone and invites resorption, too compliant and it fails structurally, and matching effective stiffness alone ignores that bone is anisotropic and physiological loading is directional. Batley and Saha therefore condition a rectified-flow generative model on all nine independent components of an orthotropic stiffness tensor, the volume fraction and a normalized fifth-percentile feature thickness, then refine the sampled unit cell in latent space using exact finite-element homogenization adjoints (arXiv:2610.25565).

Three results separate the roles of generation and refinement. The best of 256 printable generated cells missed the prescribed moduli of a cancellous bone target by 12.5%; exact adjoint refinement of those same cells closed to within 0.8–1.0% from every start; and the identical refinement initialized from random latents never improved on its 31–41% starting error within 400 steps under the thickness floor. Generation supplies a geometrically admissible topology, not merely a faster start. Refining with gradients from a learned property predictor instead of the exact homogenization reduced the *predicted* error below 0.03% while the exact error of the decoded cells stayed at 12–13%, unchanged from initialization: a surrogate gradient optimizes the surrogate.

On the distal rabbit femur benchmark the designed cell matched all six engineering moduli within 1% at the prescribed 156 µm feature size, where nearest-library lookup missed by 59% and thickness-tuned I-graph-wrapped and gyroid minimal-surface cells by 139% and 119%, both also violating the thickness floor at 94 and 62 µm. Assembled into implants, the designed scaffold reproduced intact whole-femur compliance within 0.1% and regional strain energy within 0.35% under axial, two bending and torsional loads. The comparison that matters for remodelling is the local one: graded baseline lattices recovered whole-femur compliance within 2.6% while leaving element-wise strain-energy errors of 11–22%, 34–62% and 40–84%, against 0.8–0.9% for the designed cell. Since bone adaptation is governed by local stimuli such as strain-energy density rather than whole-structure stiffness, a design that matches global compliance has not matched what the mechanostat responds to.

The human femoral applications show the remaining gap. A cortical mid-shaft scaffold reached 63% porosity within the 2% whole-femur compliance band, but because only aggregate compliance was constrained the implant region carried 15–16% more strain energy than the cortex it replaced, with the element-wise deviation averaging the same value because nearly all elements deviated in the same direction. A proximal cancellous scaffold reached 84% porosity with regional strain-energy deviations below 0.25%, and that result is sensitive to how the cortical–cancellous boundary is resolved: resampling the bone model at 1.0 mm changed the intact regional energy by 13–15%. The authors note that local deviations lie within the remodelling dead zone assumed in strain-energy-based adaptation models, and that a genuinely local constraint would likely reduce the achievable porosity — which, if the setpoint adapts rather than resting in a dead zone, is the wrong assumption to lean on.

## Pareto fronts in morphospace

Where form serves several incompatible functions, optimality predicts a geometry rather than a point. If an organism performs k tasks, each with a single-peaked performance function that declines with distance from its own optimum, then the set of non-dominated phenotypes is a convex polytope whose vertices are the archetypes — the forms optimal for one task alone — and every trade-off phenotype is a weighted average of them (Shoval et al., *Science*, 2012). Two tasks give a line segment, three a triangle, four a tetrahedron, and an individual's position states how heavily its habitat weights each task.

The morphological examples carry the argument. Molar area ratios across 29 rodent species fall approximately on a line, herbivores with equal-sized molars at one end and carnivores at a 2:1:0 ratio at the other, omnivores between. Five beak and body traits of Darwin's finches reduce to two principal components carrying 99% of the variation and fill a triangle at p < 10⁻⁴. Bat wings fill a triangle at p < 3 × 10⁻², with archetypes identified as gleaning insects from vegetation, hawking aerial insects, and taking large prey. Relaxing the distance metric to differently shaped ellipses preserves the topology with mildly curved edges, at a mean root-mean-square deviation from a straight line of 21%.

This is the strongest available account of why morphospace occupancy is low-dimensional and polyhedral, and Ch. 534's disparity and integration measures are describing the same geometry from the inside. Its caveats are stated by its authors: the fitness function is usually unknown, the prediction assumes evolution has had time and genetic variance to reach the front, the distribution of points along the front depends on second derivatives the theory does not specify, archetype task assignments are inferred from the behaviour of nearby organisms, and the Pareto front "need not be the only or generic explanation" for lines and triangles, particularly where non-selective constraints operate. Three refutation tests are offered, all requiring performance rather than fitness to be measured: a mid-front form outperforming a vertex-near form on that vertex's own task, a mutant beating existing forms on every task at once, or an off-front mutant failing to evolve toward the front in the laboratory.

## When optimality selects its own mechanism

A recent reformulation makes optimality the generator of the growth law rather than a property checked afterwards. Instead of prescribing an evolution equation for the growth strain, Abeyaratne, Paroni and Picchi Scardaoni determine its increment at each step by constrained minimization: the unknowns are the displacement and the growth strain, subject to equilibrium, a prescribed mass increment imposed globally or pointwise, and an irreversibility condition requiring the increment to be positive semidefinite everywhere so that material fibres never shorten (arXiv:2605.13609). The objective encodes the driving mechanism — minimizing the external work for mechanical adaptation, or the perimeter for a geometric one. A quadratic penalty on departure from the previous configuration regularizes the step, in the manner of De Giorgi's minimizing movements, and the time-continuous limit is a constrained gradient flow; after finite element discretization the displacement is eliminated and the evolution reads as a projected gradient descent in the space of inelastic strains. Prestress from accretion can destroy the convexity of the compliance functional, in which case the increment stops being unique and growth may localize.

The outcomes are predictions rather than inputs: loaded beams grow so as to stiffen themselves, and a free body under perimeter minimization evolves toward a circle, which the isoperimetric principle would have led one to expect. For the doubly clamped beam the closed-form solution and the full numerical minimizer agree to an objective value of 0.00092 against 0.00091 after thirty iterations, with the L² norm of the difference between minimizers at 0.0152.

The follow-on result is the striking one. Minimizing external work under a mass constraint, the optimal growth distribution is not distributed at all: it is singular, converging in the sense of measures to a Dirac mass at the point where the axial force is least (arXiv:2606.17774). For a bar under uniform load that point is the free end, so volumetric growth becomes indistinguishable from surface accretion; for a load changing sign across the span it is an interior point, an internal source of expansion. In an annulus under uniform positive body force the radial growth strain concentrates at both boundaries with the hoop component zero, under inward loading the hoop strain concentrates at the inner boundary alone, and under a sign-changing radial load the growth localizes at an intermediate radius. Which component and which location is selected follows from whichever of the two no-growth stress fields attains the smaller minimum. Surface growth thus emerges as the optimal realization of volumetric growth rather than being imposed as a separate model, giving a variational version of Di Carlo's suggestion that the two are one phenomenon, and a reason why growth is so often observed at boundaries and interfaces. The analysis is linear-elastic, static in the reduced form studied, and one- or two-dimensional, and the nonlinear extension is stated as in preparation.

## What optimality does not explain

Three limits bound what any of this licenses about real anatomy. The first is that an optimum is defined by an objective, and the objective is the modeller's choice; a structure matching one optimum will fail to match another, and the resemblance of trabecular architecture to a compliance optimum is not evidence that compliance is what evolution minimized. The second is reachability: a form can be optimal and developmentally unreachable, which is the constraint Ch. 535 supplies and the one Ch. 539 has to formalize for any design to be actionable. The third is that assumptions about the adaptation function propagate directly into a design — a scaffold validated against a dead-zone tolerance is not validated if the setpoint adapts instead.

Where the objective is genuinely stated, as in an implant brief, optimization is the right tool and the scaffold results above show how far it reaches. Where the objective is inferred from the anatomy it supposedly explains, the reasoning is circular, and the honest residue is Huiskes's question rather than an answer to it. The alternative hypothesis for trabecular patterning that Besler and colleagues raise — a reaction–diffusion mechanism, by analogy with Turing patterns and with the Allen–Cahn equation's convergence to mean curvature flow — is not an optimality account at all, and would explain the architecture through developmental dynamics (Ch. 288) rather than through a minimized functional.
