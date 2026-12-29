# Chapter 606 - Mechanics in Drug and Device Evaluation

- [What simulation is being asked to do](#what-simulation-is-being-asked-to-do)
- [Device simulation by device class](#device-simulation-by-device-class)
- [In-silico trials and virtual cohorts](#in-silico-trials-and-virtual-cohorts)
- [Where mechanical evidence has actually been accepted](#where-mechanical-evidence-has-actually-been-accepted)
- [The qualification route and what it requires](#the-qualification-route-and-what-it-requires)
- [Reading a simulation-supported claim](#reading-a-simulation-supported-claim)

## What simulation is being asked to do

In device and drug evaluation a mechanical model is evidence, and evidence is judged by what decision it supports. Three roles are distinguishable, and they carry very different burdens.

A model can *replace* a physical test, so that the submission contains a simulation where it would otherwise contain a bench result. It can *reduce* testing, by narrowing the design space so that fewer physical specimens are built, with the surviving tests still performed. Or it can *extend* testing to conditions no bench test reaches — an anatomy that cannot be manufactured, a patient population that cannot be recruited, a loading history longer than any rig can run.

The third role is where mechanical simulation has the strongest intrinsic case and the weakest evidentiary standing, because there is nothing to compare the answer against. The credibility framework of Ch. 605 exists precisely to make that burden explicit: the question of interest, the context of use, and the model risk determine how much evidence the role requires, and the risk is highest when the model is the sole support for a safety claim.

## Device simulation by device class

*Endovascular stents and frames* are the most mature case. The questions are radial force and apposition at deployment, fatigue over hundreds of millions of cardiac cycles, and the interaction between device and vessel. Nitinol's superelasticity makes the problem strain-controlled rather than stress-controlled, so fatigue is assessed on a constant-life diagram in alternating against mean strain rather than a stress-based Goodman relation. Deployment itself is increasingly simulated rather than assumed: workflows that prescribe a pre-seated device geometry omit the deployment mechanics that determine apposition, and contact-resolved and mechanics-based deployment models for braided flow diverters and intrasaccular devices in patient-specific aneurysms address exactly that gap (arXiv:2607.13972, 2026; arXiv:2612.24313, 2026).

*Heart valves* are a contact-and-flow problem. Leaflet coaptation, stress concentration at the commissures, and the flow field through and behind the valve all depend on fluid-structure interaction with large leaflet deformation and self-contact, which is among the harder problems in computational mechanics. The validation route here is unusually good: a pulse duplicator is a bench rig that reproduces physiological pressure and flow on a real valve, so a simulation can be compared against measurement of the same quantity on the same device. Fluid-structure interaction frameworks for surgical bioprosthetic valves have been extended to transcatheter valves and validated against a pulse duplicator on that basis (arXiv:2610.03297, 2026), and differentiable GPU shell formulations with contact make patient-specific leaflet studies tractable (arXiv:2610.38075, 2026).

*Orthopaedic implants* are a load-transfer and durability problem: stress shielding when an implant carries load the bone used to carry, micromotion at the bone-implant interface, and wear of the bearing surface. Wear is where simulation contributes most, because a hip simulator runs millions of cycles over months while a model runs them in hours, and because wear depends on the kinematics the patient actually produces rather than on a standardized gait. Embedding wear assessment inside a musculoskeletal simulation, so that joint dynamics, contact mechanics and progressive surface evolution are solved together rather than separately, is the direction this is moving (bioRxiv 10.64898/2026.08.31.748225, 2026), and the joint loads it needs come with the uncertainty Ch. 600 describes. ASTM F543, the standard for metallic medical bone screws, is one of the specific test standards against which computational evidence has been positioned.

*Drug-eluting devices* add transport to mechanics. The drug must elute from a coating, cross the lumen boundary or be delivered directly into the wall, and distribute through a tissue whose transport properties are anisotropic and whose convective component is driven by the transmural pressure gradient. The mechanical state matters because strut-induced wall injury and the local flow pattern both change where the drug goes, which couples the deployment result to the delivery result. Pharmacokinetics at the organ and body level is Ch. 291's subject, and what mechanics adds is the local concentration field that compartment models assume.

*Injection and needle mechanics* governs whether a delivered dose arrives where intended. The quantities are insertion force and tissue puncture, needle deflection in heterogeneous tissue, backflow along the needle track during infusion, and the pressure field generated by injecting an incompressible fluid into a poroelastic solid. For intraparenchymal delivery of gene-therapy vectors the backflow fraction is the difference between a dose delivered to the target and a dose delivered to the cerebrospinal fluid, and it is a mechanics problem that the formulation literature of Part LIV treats as a given.

## In-silico trials and virtual cohorts

An in-silico trial replaces or augments a physical cohort with a simulated one: synthesize a population of models, apply the intervention in each, and report the distribution of outcomes. Its appeal is direct — it reaches anatomies and conditions that recruitment cannot, it has no safety risk, and it can be rerun when the device changes.

Its conclusion, however, is determined by two choices that the simulation itself does not make: the distribution the cohort is sampled from, and the threshold the outcome is judged against.

```python
import jax
import jax.numpy as jnp


def bending_strain(t_strut, d_vessel, fractional_diameter_change):
    """Peak surface bending strain in a curved strut when its ring changes diameter.
    A ring of diameter d has curvature 2/d; a fractional diameter change delta
    moves it to 2/(d(1+delta)), and the strut surface at half-thickness t/2 from
    the neutral axis therefore strains by (t/2) * (2/d) * |delta| / (1+delta)."""
    delta = fractional_diameter_change
    return 0.5 * t_strut * (2.0 / d_vessel) * jnp.abs(delta) / (1.0 + delta)


def virtual_cohort(key, n=400_000, spread=1.0):
    """Four sampled quantities: vessel diameter from imaging, strut thickness from
    manufacturing tolerance, oversizing from the sizing decision, and pulsatile
    distension from the patient's arterial compliance. `spread` scales every
    dispersion at once, holding the medians fixed."""
    k = jax.random.split(key, 4)
    d_vessel = 6.0e-3 * jnp.exp(spread * 0.15 * jax.random.normal(k[0], (n,)))
    t_strut = 2.0e-4 * jnp.exp(spread * 0.10 * jax.random.normal(k[1], (n,)))
    oversize = jnp.clip(0.15 + spread * 0.06 * jax.random.normal(k[2], (n,)), 0.02, 0.60)
    distension = jnp.clip(0.055 + spread * 0.025 * jax.random.normal(k[3], (n,)), 0.005, 0.20)
    return d_vessel, t_strut, oversize, distension


def fail_fraction(e_alt, e_mean, endurance, knockdown, mean_strain_scale=0.08):
    """Constant-life criterion: the admissible alternating strain falls linearly
    with mean strain when knockdown > 0, and is mean-strain-independent at 0."""
    return float(jnp.mean(e_alt > endurance * (1.0 - knockdown * e_mean / mean_strain_scale)))


key = jax.random.key(1)
for spread in (0.5, 1.0, 2.0):
    d, t, oversize, distension = virtual_cohort(key, spread=spread)
    e_mean = bending_strain(t, d, oversize)          # sustained, from oversizing
    e_alt = bending_strain(t, d, distension)         # cyclic, from the pulse
    print(f"cohort spread x{spread}:  mean strain "
          f"{100 * float(jnp.median(e_mean)):.3f}% (95th {100 * float(jnp.percentile(e_mean, 95)):.3f}%)"
          f"   alternating {100 * float(jnp.median(e_alt)):.3f}% "
          f"(95th {100 * float(jnp.percentile(e_alt, 95)):.3f}%)")
    for endurance in (0.002, 0.004, 0.006):
        row = "   ".join(
            f"knockdown {kd}: {100 * fail_fraction(e_alt, e_mean, endurance, kd):6.3f}%"
            for kd in (0.0, 0.5))
        print(f"   endurance limit {100 * endurance:.1f}%   {row}")
```

The cohort's median mean strain is 0.43% and its median alternating strain 0.17%, both in the range a nitinol frame operates in. At a 0.4% alternating-strain endurance limit and the nominal cohort, 0.79% of the virtual population exceeds the limit. Halving the limit to 0.2% raises that to 36%. Holding the limit at 0.4% and doubling the dispersion of every input — the same medians, a wider population — raises it to 10.5%.

Those three numbers are the whole argument about in-silico trials. The physics is identical in all of them; the device is identical; the simulation is identical. What changed is a material limit taken from coupon testing and a population spread taken from an assumption about who receives the device. A reported failure fraction without both of those stated, and without a sensitivity to both, is a number whose provenance the reader cannot reconstruct. The mean-strain knockdown barely moves the result here, which is the kind of finding that justifies not pursuing it further — and is reportable only because it was checked.

A virtual cohort built by accept-reject calibration (Ch. 604) has a further circularity: the parameter distribution is a consequence of the acceptance criteria rather than a measurement of inter-individual variability, so the cohort reproduces the physiology it was filtered on. Where the geometric variation can be measured from a population of images instead of assumed, statistical shape modelling (Ch. 520) gives a defensible sampling distribution for at least the geometry.

## Where mechanical evidence has actually been accepted

Acceptance has come in narrow, well-defined places, and the pattern in them is instructive.

*Computed fractional flow reserve* is the clearest case: a computational fluid dynamics result cleared by FDA under the De Novo pathway in November 2014 and now in routine clinical use. Ch. 602 sets out why it succeeded where shear-stress endpoints have not — the output is an integral quantity rather than a near-wall gradient, it has an invasive reference standard measuring the same quantity in the same patient, and the clinical decision it informs was already being made on that quantity.

*Proarrhythmia assessment* by cardiac simulation under the CiPA initiative is the drug-side analogue, and Ch. 601 covers both its mechanism and the dependence it inherits from the ionic model it runs on.

*Device fatigue and durability* is where simulation most often reduces rather than replaces testing: computational fatigue analysis narrows the design space and identifies the worst-case condition, and the physical test is then run on that condition rather than on a grid of them. This is the least glamorous role and probably the largest in volume.

What has not been accepted is a mechanical model as the sole evidence for a clinical outcome claim. Peak wall stress has not displaced maximum diameter as the criterion for aneurysm repair, despite three decades of argument that it should; mechanical endpoints in fibrosis and muscle disease have not become registrational endpoints; and engineered-tissue potency assays based on contractile force remain characterization rather than release criteria. In each case the obstacle is not that the mechanics is wrong but that the chain from the mechanical quantity to the clinical outcome has not been established with the quantity measured prospectively in the population the claim covers. That is the evidentiary structure Part LII describes for clinical development generally, and mechanical endpoints are subject to it like any other biomarker (Ch. 411).

## The qualification route and what it requires

Two mechanisms exist for establishing a model's standing before it is used in a submission. A *qualified medical device development tool* is accepted by FDA for a specified context of use so that each subsequent submission need not re-establish it; EMA operates an analogous qualification process. Both require the evidence package the credibility framework describes, assembled once.

The regulatory vocabulary across these routes has converged, as Ch. 605 sets out: ASME V&V 40's question of interest, context of use and model risk reappear in FDA's November 2023 device guidance, in ICH M15 as adopted at Step 4 on 29 January 2026, and in FDA's still-draft January 2025 guidance on artificial intelligence supporting regulatory decision-making, whose own footnotes attribute the concepts to V&V 40. IEC 63719 is in development to harmonize them internationally. A review of the state of this landscape argues that the assessment stops at the executable model while the error lives in the surrounding pipeline, that a regulatory risk distinct from model risk needs proactive management, and that "International harmonisation of standards and guidance is urgently needed to enable predictable regulatory pathways" (Horner, Amar, Frangi, De Cunha Maluf-Burgman, Marchal and Pappalardo, *Brief. Bioinform.* 27(4), 2026, bbag442). Appendix H covers the regulatory regimes themselves.

What the qualification route demands in practice is the thing mechanical modelling is worst at supplying: a bench or in vivo comparator for the specific quantity in the specific context. The device classes above are ordered roughly by how well they can supply one. Valves have pulse duplicators. Implants have wear simulators. Ventilators have test lungs, which is why a respiratory-system model intended for in-silico trials of automated ventilation could be validated against one (Ch. 603). Patient-specific vascular and musculoskeletal models have, for most of their outputs, nothing — which is why credibility pilots in those areas report subject-wise evaluation and inference latency against an explicit credibility checklist rather than against a measurement (arXiv:2608.28371, 2026).

## Reading a simulation-supported claim

Four questions separate a claim with evidentiary content from one without.

What exactly was predicted, and was it measured independently? A model compared against the data it was calibrated on has been fitted, not validated.

What is the context of use, and does the application fall inside it? The gap between the context of use in a paper's methods and the claim in its discussion is where unearned credibility accumulates.

If the result is a population statistic, where did the population come from? The cohort calculation above shows that the answer moves by an order of magnitude on cohort construction alone.

What role does the model play in the decision? A model that narrows a design space before physical testing carries a different burden from one that replaces the test, and the second carries a different burden from one that supports a clinical claim directly. Conflating them is how the first role's track record gets cited in support of the third.
