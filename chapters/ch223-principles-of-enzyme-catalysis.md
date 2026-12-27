# Chapter 223 - Principles of Enzyme Catalysis

- [Transition-state stabilization](#transition-state-stabilization)
- [Electrostatic preorganization](#electrostatic-preorganization)
- [Near-attack conformations](#near-attack-conformations)
- [Tunnelling](#tunnelling)
- [The dynamics controversy](#the-dynamics-controversy)
- [Decomposing a catalytic effect](#decomposing-a-catalytic-effect)
- [What this implies for design](#what-this-implies-for-design)

An enzyme accelerates a reaction by $10^6$ to $10^{17}$ over the uncatalysed rate in water. Under transition state theory the entire effect appears as a reduction in the activation free energy, since $k \propto e^{-\beta \Delta G^\ddagger}$ and a factor of $10^{17}$ is about 23 kcal/mol at 298 K. The question is where that 23 kcal/mol comes from, and the answer determines what a designer should optimize.

## Transition-state stabilization

Pauling's formulation (1946, 1948) is that an enzyme binds the transition state more tightly than the ground state, so the rate enhancement equals the ratio of dissociation constants $K_S/K_{TS}$. A $10^{17}$-fold enhancement implies a transition-state dissociation constant of $10^{17}$ times smaller than the substrate's — femtomolar or below, which is why transition-state analogues are among the tightest-binding inhibitors known and why their affinity is diagnostic evidence for a proposed mechanism.

The formulation is a thermodynamic identity rather than a mechanism. It says that differential binding is the whole of catalysis; it does not say what interaction provides the differential.

## Electrostatic preorganization

Warshel's answer is that the active site is a pre-organized polar environment whose dipoles are already oriented for the transition state's charge distribution. In water, the reorganization free energy $\lambda$ — the cost of reorienting solvent to accommodate the changed charge distribution — is large; in a preorganized active site it is small, because the reorientation has already been paid for during folding. Within the empirical valence bond framework, the activation free energy depends on $\lambda$ and the reaction free energy, so lowering $\lambda$ lowers the barrier directly.

Three testable consequences follow. Catalysis should correlate with the active-site electric field projected on the bond being made or broken, which is measurable by vibrational Stark spectroscopy. Mutations should change the barrier by changing the field and the reorganization energy, not by changing the ground-state geometry. And the preorganization is a property of the folded protein, which means the cost appears as reduced stability — the structural basis for the stability-activity tension in Ch. 218.

The design program that follows is to maximize the field at the reacting bond, and it is now an explicit target (Świderek and Tuñón, *ACS Catal.* 2015, doi 10.1021/cs501904w; Vaissier Welborn and Head-Gordon, *Curr. Opin. Struct. Biol.* 2022; Warshel, *Curr. Opin. Chem. Biol.* 2014).

## Near-attack conformations

Bruice's proposal is that part of catalysis comes from populating ground-state geometries in which the reacting atoms are already close and correctly aligned — near-attack conformations — so that less of the approach has to be paid for at the transition state.

Warshel's counter is that NAC population is a *consequence* of transition-state stabilization rather than an independent cause: an active site that stabilizes the transition state necessarily stabilizes geometries resembling it, so an observed NAC enrichment is a correlate of the electrostatic effect, not an additional contribution. The two positions make the same prediction about NAC frequency and differ on the causal arrow, which is why the dispute has resisted resolution by structural observation.

The practical content: NAC frequency is a useful descriptor for screening conformations in a QM/MM campaign, since reactive conformations are what the barrier calculation needs, and it is not an independent design objective.

## Tunnelling

Hydrogen transfer can proceed by nuclear tunnelling, which produces kinetic isotope effects far above the semiclassical limit of about 7 for H/D at room temperature. Soybean lipoxygenase-1 is the canonical case, with a reported room-temperature H/D KIE near 81 with weak temperature dependence (Knapp, Rickert and Klinman, *JACS* 2002, 124:3865, doi 10.1021/ja012205t), and double active-site mutants reported to give KIEs in the hundreds, attributed to increased barrier width (Hu, Sharma and Klinman, *JACS* 2014, 136:8157, doi 10.1021/ja502726s). Both figures were taken from the abstracts and citations rather than verified in the full texts.

The interpretive framework is that tunnelling probability depends on the donor-acceptor distance, which fluctuates. A weakly temperature-dependent KIE with a large magnitude indicates tunnelling from a narrow distribution of donor-acceptor distances; a strongly temperature-dependent KIE indicates that the distance distribution must be sampled thermally to reach a tunnelling-competent geometry.

## The dynamics controversy

The standing dispute is whether protein motions contribute to catalysis beyond what the free-energy surface already encodes.

The promoting-motion position (Klinman, Schwartz, and in a different form Hammes-Schiffer) holds that the temperature dependence of KIEs requires an explicit donor-acceptor-distance sampling coordinate, and that specific sub-picosecond, reaction-coupled protein vibrations compress that distance.

The electrostatic position (Warshel) holds that mutational effects are fully accounted for by changes in reorganization free energy, with no separable dynamical term. Empirical valence bond calculations on dihydrofolate reductase and mutants were presented as attributing all mutational effects to reorganization (Adamczyk, Cao, Kamerlin and Warshel, *PNAS* 2011, 108:14115).

The quantitative middle ground is where the dispute has actually settled on one of its two questions. For thymidylate synthase, the transmission-coefficient (recrossing) contribution to catalysis is below 0.5 kcal/mol, and across that laboratory's enzymes the dynamical lowering of the free-energy barrier was always below 1 kcal/mol (Moliner, *PNAS* 2011, 108:15013, doi 10.1073/pnas.1112014108). The quoted conclusion: catalysis may have a signature in some motions, but it is not caused by them.

The resolution to carry forward: both camps now largely agree that the TST-recrossing term is of order 1 kcal/mol or less, which is 1-2% of a typical catalytic effect. What remains disputed is whether donor-acceptor-distance sampling and tunnelling-promoting motion constitute a separable dynamical contribution or are simply part of the free-energy surface in a coordinate that includes that distance. This is partly a question about coordinate choice rather than about physics, which is why it has persisted.

For a designer the consequence is unambiguous: optimize the free-energy surface — preorganization, transition-state complementarity, the reaction free energy — and do not attempt to engineer a promoting vibration. Nothing in the dynamical literature supports a design handle worth more than about 1 kcal/mol.

## Decomposing a catalytic effect

The total effect can be written as a sum of contributions relative to the uncatalysed reaction in water, each estimable independently:

$$\Delta\Delta G^\ddagger_{\text{cat}} = \Delta\Delta G^\ddagger_{\text{elec}} + \Delta\Delta G^\ddagger_{\text{desolv}} + \Delta\Delta G^\ddagger_{\text{strain}} + \Delta\Delta G^\ddagger_{\text{entropy}} + \Delta\Delta G^\ddagger_{\text{dyn}}$$

Electrostatic preorganization typically dominates. Substrate desolvation contributes where the reaction involves charge neutralization. Ground-state strain is usually small and was historically overestimated. Entropic contribution from pre-organizing two substrates in a bimolecular reaction can be large — the effective-concentration argument from Ch. 215 applied to catalysis. The dynamical term is bounded near 1 kcal/mol by the result above.

```python
"""Catalytic quantities from measured kinetics.

These conversions are where mechanistic claims meet data: a proposed mechanism
must reproduce the measured barrier, and a measured KIE above the semiclassical
limit is the evidence for tunnelling.
"""
import numpy as np

R_KCAL = 0.001987204259
KB_OVER_H = 2.083664e10  # s^-1 K^-1


def barrier_from_rate(k_per_s, temperature=298.15, transmission=1.0):
    """Activation free energy (kcal/mol) from a first-order rate via TST."""
    k = np.asarray(k_per_s, float)
    return -R_KCAL * temperature * np.log(k / (transmission * KB_OVER_H * temperature))


def rate_from_barrier(dg_kcal, temperature=298.15, transmission=1.0):
    return transmission * KB_OVER_H * temperature * np.exp(-np.asarray(dg_kcal, float)
                                                           / (R_KCAL * temperature))


def catalytic_proficiency(kcat_per_s, km_molar, k_uncat_per_s):
    """(kcat/Km)/k_uncat, the transition-state affinity in M^-1, and the
    corresponding transition-state dissociation constant."""
    proficiency = (kcat_per_s / km_molar) / k_uncat_per_s
    return {"proficiency_per_molar": float(proficiency),
            "k_ts_molar": float(1.0 / proficiency)}


def semiclassical_kie_limit(temperature=298.15, nu_cm=2900.0):
    """Maximum H/D primary KIE from zero-point energy difference alone.
    A measured KIE above this requires tunnelling."""
    h_c_over_kt = 1.4388 / temperature  # cm K / K -> dimensionless per cm^-1
    dzpe = 0.5 * nu_cm * (1.0 - 1.0 / np.sqrt(2.0))
    return float(np.exp(dzpe * h_c_over_kt))


def swain_schaad(kie_hd, kie_dt):
    """Swain-Schaad exponent. Values well above the semiclassical ~3.3 indicate
    tunnelling in the hydrogen transfer step."""
    return float(np.log(kie_hd) / np.log(kie_dt))
```

`catalytic_proficiency` is the number that disciplines a mechanistic proposal: a computed mechanism must produce a barrier consistent with the measured $k_{\text{cat}}$, and Ch. 227 covers how far computed barriers typically sit from that constraint.

## What this implies for design

Three consequences organize Ch. 229.

The design target is the free-energy surface, specifically electrostatic complementarity to the transition-state charge distribution and the active-site field at the reacting bond.

Geometry alone is insufficient. A theozyme — an arrangement of functional groups that stabilizes a quantum-chemically computed transition state — specifies positions and not the surrounding field, and the history of designed enzymes is largely a history of correct geometry with the wrong electrostatics.

The gains available from dynamics are bounded near 1 kcal/mol, which is roughly a five-fold rate change. Measured de novo design campaigns gain orders of magnitude from directed evolution after design, and the mechanism of those gains, where it has been examined, is a change in ground-state conformational populations that raises basicity and the active-site field (Lear, Bunzel and Mulholland, bioRxiv 10.64898/2026.09.09.750330) — preorganization again, arrived at by selection rather than by design.
