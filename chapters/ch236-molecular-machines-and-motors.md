# Chapter 236 - Molecular Machines and Motors

A molecular motor converts chemical free energy into directed mechanical work in an environment where thermal forces dominate inertia. The design problem nature solved is rectification: biasing Brownian motion using a chemical cycle, rather than pushing against viscosity. Understanding the rectification mechanism is what distinguishes a mechanochemical model from a description.

## The physical setting

At the scale of a motor domain, the Reynolds number is about $10^{-5}$: inertia is irrelevant and motion stops the instant force is removed. The relevant comparison is between the work per step and $k_BT$. ATP hydrolysis under cellular conditions releases roughly 20 $k_BT$ — about 12 kcal/mol — and a motor stepping 8 nm against 5 pN performs about 10 $k_BT$ of work, so efficiencies near 50% are typical and are achieved against a background of thermal fluctuations comparable to the work itself.

Tight versus loose coupling distinguishes mechanisms. A tightly coupled motor takes exactly one step per ATP; a loosely coupled one slips. Measuring the coupling ratio requires simultaneous single-molecule observation of stepping and of nucleotide turnover.

## Rotary motors

F$_1$-ATPase is the best-characterized rotary motor. The $\gamma$ subunit rotates within an $\alpha_3\beta_3$ ring in 120° steps, resolved at low ATP into an 80° substep associated with ATP binding and ADP release and a 40° substep associated with hydrolysis and phosphate release. Reported stall torque is about 40 pN·nm, with near-100% thermodynamic efficiency, and the motor is reversible: forced rotation synthesizes ATP. These are standard literature values and were not verified against primary sources here.

Reversibility near 100% efficiency is the property that makes F$_1$ the reference system for stochastic thermodynamics, and that is where the 2025-2026 work sits. A minimal chemo-mechanical Markov model for rotary catalysis has been developed (bioRxiv 2025.06.26.661389); the lower $\gamma$ region has been argued to ensure unidirectional rotation and torque generation in the latter half of the 80° substep (10.64898/2026.05.07.723410); a distortion-push mechanism has been proposed (bioRxiv 2025.02.03.636200); and optimal-control work addresses efficiently driving the motor by suppressing nonequilibrium variation (arXiv:2505.01101).

That last line is the conceptually significant one. Treating a motor as a system to be driven optimally, and asking what protocol minimizes dissipation, is a different question from asking how the motor works, and it connects motor biophysics to the thermodynamics of computation and control.

## Linear motors

Kinesin-1 takes 8 nm hand-over-hand steps, one ATP per step, with a stall force of about 5-7 pN and roughly 100 steps per processive run. Myosin V takes 36 nm steps matched to the actin helical repeat; myosin II has a working stroke of about 5-10 nm. Unverified standard values.

Processivity requires gating: the two heads must not both detach, which is achieved by strain-dependent communication through the neck linker — the leading head's nucleotide state is influenced by tension from the trailing head, so ADP release is accelerated in one and suppressed in the other. This is a mechanochemical coupling in the strict sense: a mechanical variable, intramolecular strain, modulates a chemical rate.

The 2026 literature extends the thermodynamic framing to linear motors as well: energy conversion, fluctuation suppression and information transfer in kinesin's thermodynamic performance (arXiv:2607.18905), information-driven stepping in dimeric transport motors (arXiv:2607.27495), and structural insights into the mechanical coupling of kinesin-3 motors (10.64898/2026.12.10.772913).

## Helicases and polymerases

Helicases translocate on nucleic acid and unwind duplex. Reported step sizes range from 1 bp (hepatitis C NS3) to bursts of about 4 bp, with frequent backward and diffusive excursions, which is why a continuous-time random walk is a better description than a clock-like stepper (arXiv:2503.15064, from magnetic and optical tweezer data). An explicit case of mechanochemical decoupling has been characterized: the L405D mutation in SARS-CoV-2 nsp13 separates ATP hydrolysis from RNA translocation (10.64898/2026.05.18.726016).

Polymerase fidelity is the clearest instance of a kinetic mechanism achieving what thermodynamics cannot. Base-pairing free-energy differences between correct and incorrect nucleotides would support an error rate near $10^{-2}$; measured rates before proofreading are $10^{-4}$ to $10^{-6}$ and after proofreading $10^{-7}$. The gap is closed by induced fit — the O-helix closes only around a correctly paired nucleotide, and closure is the kinetic checkpoint that gates catalysis — and by proofreading, which is Hopfield-Ninio kinetic proofreading: fidelity is improved beyond the equilibrium discrimination at the cost of ATP consumption on an irreversible rejection step.

The structural parallel with Cas9's HNH docking (Ch. 234) is exact: bind permissively, commit selectively through a conformational checkpoint. It is the general solution to the problem that binding free-energy differences are too small to deliver the required discrimination.

```python
"""Kinetic proofreading and conformational-checkpoint discrimination.

The Hopfield-Ninio result is that n proofreading stages square, cube or
otherwise raise the equilibrium discrimination to the nth power, at the cost of
driving each rejection irreversibly.
"""
import numpy as np

KT_KCAL = 0.001987204259 * 310.0


def equilibrium_discrimination(delta_g_kcal, kT=KT_KCAL):
    """Ratio of correct to incorrect occupancy from a binding free-energy
    difference alone. This is the ceiling without proofreading."""
    return float(np.exp(delta_g_kcal / kT))


def proofreading_error_rate(delta_g_kcal, n_stages=1, dissipation_per_stage=np.inf,
                            kT=KT_KCAL):
    """Error rate after n proofreading stages.

    With infinite driving each stage multiplies discrimination by the full
    equilibrium factor; with finite driving the gain per stage is reduced.
    """
    f = equilibrium_discrimination(delta_g_kcal, kT)
    if np.isinf(dissipation_per_stage):
        gain = f
    else:
        # Finite driving: the reverse flux through the rejection step erodes the gain.
        reverse = np.exp(-dissipation_per_stage / kT)
        gain = f / (1.0 + reverse * (f - 1.0))
    return float(1.0 / (f * gain ** n_stages))


def checkpoint_discrimination(k_cat_correct, k_cat_incorrect, k_off_correct, k_off_incorrect):
    """Discrimination from a conformational checkpoint: the ratio of commitment
    probabilities, not of binding affinities.

    This is the Cas9-HNH and polymerase-induced-fit mechanism: both substrates
    bind, and the difference is whether the complex proceeds.
    """
    p_correct = k_cat_correct / (k_cat_correct + k_off_correct)
    p_incorrect = k_cat_incorrect / (k_cat_incorrect + k_off_incorrect)
    return {
        "commitment_correct": float(p_correct),
        "commitment_incorrect": float(p_incorrect),
        "discrimination": float(p_correct / p_incorrect),
        "binding_only_discrimination": float(k_off_incorrect / k_off_correct),
    }


def stall_force_from_step(work_per_step_kt, step_nm, temperature=310.0):
    """Maximum force a motor can work against, from the free energy per step."""
    kt_pn_nm = 1.380649e-23 * temperature * 1e21
    return float(work_per_step_kt * kt_pn_nm / step_nm)


def coupling_ratio(steps_observed, atp_consumed):
    """Steps per ATP. Significantly below 1 indicates futile hydrolysis;
    above 1 indicates diffusive steps between hydrolysis events."""
    return float(steps_observed / atp_consumed)
```

The contrast in `checkpoint_discrimination` between `discrimination` and `binding_only_discrimination` is the quantitative statement of why affinity-based off-target prediction fails for Cas9: the two can differ by orders of magnitude when $k_{\text{cat}}$ is the discriminating step.

## Simulating single-molecule observables

The obstacle is a gap of roughly nine orders of magnitude between a molecular dynamics timestep and a motor step. Three partial responses.

*Coarse-grained and structure-based models* reach microseconds to milliseconds on the motor domain and reproduce large conformational transitions at the cost of chemical detail.

*Markov state models* (Ch. 207) assemble the long timescale from short simulations and are the natural formalism, since a mechanochemical cycle is literally a Markov chain over states.

*Explicit modelling of the measurement apparatus.* Force-probe coupled steered MD (fp-SMD) models the bead, tether and handle assembly rather than pulling on an atom (10.64898/2026.09.27.754810). This matters because the measured observable is the bead position, filtered through the compliance of the tether, and comparing a simulated atomic displacement to a measured bead displacement conflates the two.

The steered-MD artefact deserves a statement because it is routinely underweighted. Pulling velocities in SMD are 0.1 to 10 m/s, six to nine orders above AFM and optical-tweezer loading rates. Rupture forces are inflated by hundreds of piconewtons, and the unfolding pathway itself can change — shear to unzip — so linear extrapolation of SMD rupture forces to experimental loading rates is unjustified across that many decades. The mitigations are Jarzynski or Crooks reconstruction, infrequent metadynamics for rates (arXiv:2112.03249), and the explicit apparatus modelling above. This is treated further in Ch. 239, where the same problem appears for force spectroscopy of unfolding.
