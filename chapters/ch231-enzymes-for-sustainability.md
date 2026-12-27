# Chapter 231 - Enzymes for Sustainability

- [PET hydrolases](#pet-hydrolases)
- [Carbonic anhydrase for carbon capture](#carbonic-anhydrase-for-carbon-capture)
- [RuBisCO](#rubisco)
- [Nitrogenase](#nitrogenase)
- [What the four cases show](#what-the-four-cases-show)

Four targets recur: depolymerizing plastic, fixing carbon, fixing nitrogen, and the enzymes that make each possible. Each has had a substantial computational campaign mounted on it, and the outcomes differ in a way that is instructive about where protein engineering helps and where the constraint lies elsewhere.

## PET hydrolases

Polyethylene terephthalate is hydrolysable by cutinase-family serine hydrolases. The binding constraint is thermal: PET's glass transition is 65-75 °C, and below it the polymer chains are immobile enough that only the amorphous surface is accessible. An enzyme that survives above $T_g$ attacks a substrate with mobile chains, which is why thermostability rather than $k_{\text{cat}}$ has been the engineering target.

The engineering record, compiled across campaigns (Stockinger et al., *Comput. Struct. Biotechnol. J.* 2025, PMC11946493):

| Variant | $T_m$ or $\Delta T_m$ |
|---|---|
| Wild-type *Is*PETase | 49 °C |
| ThermoPETase | $\Delta T_m$ +10 °C |
| DuraPETase | $\Delta T_m$ +30 °C |
| FAST-PETase | 67 °C (+18 °C) |
| HotPETase | 82.5 °C |

FAST-PETase came from a machine-learning-guided campaign with five mutations, N233K/R224Q/S121E/D186H/R280A (Lu et al., *Nature* 2022, 604:662, doi 10.1038/s41586-022-04599-z). It releases more than twice the monomer (terephthalic acid plus mono-hydroxyethyl terephthalate) of ThermoPETase or DuraPETase in 24 h at 50 °C, where wild-type *Is*PETase loses activity after 24 h at 37 °C. HotPETase came from directed evolution (Bell et al., *Nat. Catal.* 2022).

Mechanistically, QM/MM gives an acylation barrier of 12.1 kcal/mol for FAST-PETase against 16.5 for wild type (García-Meseguer et al., cited in Stockinger et al.). That figure sits against the whole-system machine-learned potential result in Ch. 225, which gives PETase acylation at 79.03 ± 4.2 kJ/mol — about 18.9 kcal/mol — against 75.19 ± 0.4 kJ/mol from $k_{\text{cat}}$, and finds the reaction to be two-step through tetrahedral intermediates rather than concerted. Two methods on the same reaction differ by 7-10 kJ/mol and disagree on whether the mechanism is concerted, which is the context any single barrier belongs in.

The counter-narrative is worth stating because it bears on how the campaign is read: a 2025 analysis argues the reported gains are mainly thermal stability rather than intrinsic catalytic improvement (PMC12396890). Both readings are consistent with the data, and they imply different next steps — more stabilization against a genuinely better active site.

Recent computational work continues in both directions: computer-guided engineering of PET hydrolases (bioRxiv 10.1101/2025.11.26.689686) and graph-plus-meta-learning for activity at elevated temperature (*Cell Rep. Phys. Sci.* 2025, S2666-3864(25)00636-8).

```python
"""Depolymerization progress from monomer release.

Surface-limited kinetics, not Michaelis-Menten: the substrate is a solid, so
the rate depends on accessible surface area and on product inhibition, and
fitting a kcat to bulk monomer release is a category error.
"""
import numpy as np
from scipy.optimize import curve_fit


def surface_limited_release(t, v_max, k_decay, baseline=0.0):
    """Monomer concentration under a decaying surface-area model:
    dP/dt = v_max * exp(-k_decay * t), integrated.

    k_decay absorbs both enzyme inactivation and the loss of accessible
    amorphous surface as depolymerization proceeds; the two are not separable
    from a single release curve.
    """
    return baseline + (v_max / k_decay) * (1.0 - np.exp(-k_decay * np.asarray(t, float)))


def fit_release(times_h, monomer_mm, p0=(1.0, 0.1)):
    popt, pcov = curve_fit(
        surface_limited_release, np.asarray(times_h, float), np.asarray(monomer_mm, float),
        p0=(*p0, 0.0), maxfev=20000,
    )
    perr = np.sqrt(np.diag(pcov))
    return {
        "v_max_mM_per_h": float(popt[0]), "v_max_sd": float(perr[0]),
        "k_decay_per_h": float(popt[1]), "k_decay_sd": float(perr[1]),
        "half_life_h": float(np.log(2) / popt[1]),
        "plateau_mM": float(popt[0] / popt[1] + popt[2]),
    }


def thermal_operating_window(tm_celsius, glass_transition_celsius=70.0, margin=10.0):
    """Whether a variant can operate above the polymer glass transition, which is
    the condition under which chain mobility makes bulk PET accessible."""
    usable_max = tm_celsius - margin
    return {
        "tm": tm_celsius,
        "usable_max_temperature": usable_max,
        "above_glass_transition": bool(usable_max >= glass_transition_celsius),
        "margin_to_tg": float(usable_max - glass_transition_celsius),
    }
```

## Carbonic anhydrase for carbon capture

Carbonic anhydrase II catalyses CO$_2$ hydration at $k_{\text{cat}} \sim 10^6$ s$^{-1}$, among the fastest known enzymes, and the reaction it accelerates is exactly the rate-limiting step in amine-based CO$_2$ absorption.

The engineering target is not $k_{\text{cat}}$. It is survival: absorber conditions are hot, strongly alkaline and amine-rich, and the native enzyme is destroyed. Work therefore concentrates on alkali- and thermostability and on immobilization (*Environ. Sci. Technol.* 2024, doi 10.1021/acs.est.4c04291, on a thermo- and alkali-stable carbonic anhydrase found by enzyme mining; reviews in *Carbon* 2025, 8(3):63 and 8(6):215).

Enzyme mining rather than design is the operative method here, which is itself the finding: the property needed is one that evolution has produced somewhere, and searching sequence space for it is cheaper than engineering it.

No techno-economic figure in dollars per tonne of CO$_2$ was verifiable for this chapter, and none should be quoted. The qualitative economics are that the enzyme is a rate accelerator in a process whose cost is dominated by the energy of solvent regeneration, so an enzyme that permits a lower-energy solvent is worth more than one that is merely faster.

## RuBisCO

Ribulose-1,5-bisphosphate carboxylase/oxygenase fixes CO$_2$ and is slow — single-digit turnovers per second — and promiscuous, also fixing O$_2$ in a photorespiratory side reaction that wastes fixed carbon. It is the most abundant protein on Earth because its inefficiency must be compensated by mass.

The engineering obstacle is a documented trade-off between specificity for CO$_2$ over O$_2$ and turnover rate: variants that discriminate better are slower. The usual interpretation is that both properties derive from the stability of the enediolate intermediate, so tightening the transition state for carboxylation also tightens the ground state and slows turnover.

Consequently the practical routes avoid changing the enzyme: directed evolution in *E. coli* to explore the trade-off surface, transplanting CO$_2$-concentrating mechanisms, and installing carboxysomes so that the local CO$_2$ concentration overcomes the specificity problem (Qin et al., *J. Integr. Plant Biol.* 2025, doi 10.1111/jipb.13825). This is the clearest case in the chapter where the enzyme is not the right intervention point.

## Nitrogenase

Nitrogenase reduces N$_2$ to ammonia at ambient temperature and pressure, against the Haber-Bosch process's several hundred degrees and hundreds of atmospheres. Two obstacles separate that from an application.

**Oxygen sensitivity.** The FeMo cofactor and the P-cluster are irreversibly oxidized by O$_2$. The mitigations that exist in nature are physiological rather than structural — respiratory protection, conformational protection by the FeSII Shethna protein, spatial separation in heterocysts — not protein engineering. There is no known variant of the cofactor that tolerates oxygen, and the reason is that the low-potential chemistry required to reduce N$_2$ is intrinsically oxidizable.

**Computational intractability.** FeMo-co is arguably the hardest open problem in computational bioinorganic chemistry: an interstitial carbide, seven iron and one molybdenum, an $S = 3/2$ resting state, and genuine multireference character. Active spaces of roughly 54 electrons in 54 orbitals have been attempted with DMRG and CASPT2, and the mechanism remains unsettled. Everything in Ch. 230 about spin states and broken-symmetry DFT applies here at maximum severity, and this is the system most often cited as a target for quantum computing resource estimates (Ch. 197).

## What the four cases show

PET hydrolases are the success, and the engineered property was thermostability — a scaffold property that computational and machine-learning methods predict comparatively well (Ch. 218), rather than a catalytic one.

Carbonic anhydrase needed robustness, and the method that delivered it was mining natural diversity rather than design.

RuBisCO has a mechanistic trade-off that engineering has not broken, and the productive interventions are at the level of cellular organization.

Nitrogenase is limited by chemistry that no protein engineering addresses, and by an electronic structure problem that current methods cannot solve.

The pattern: computational enzyme engineering delivers where the target is stability, expression or substrate scope, and has not yet delivered a fundamental catalytic improvement on a natural enzyme that evolution has already optimized. The de novo design results of Ch. 229 are the complementary case — building new activity from nothing, reaching three orders of magnitude below natural enzymes, which is a different and in some ways more encouraging position.
