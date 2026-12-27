# Chapter 215 - The Thermodynamics of Binding

- [The quantity](#the-quantity)
- [Enthalpy-entropy decomposition and compensation](#enthalpy-entropy-decomposition-and-compensation)
- [Solvation and the hydrophobic effect](#solvation-and-the-hydrophobic-effect)
- [Structured water and the cost of displacing it](#structured-water-and-the-cost-of-displacing-it)
- [Cooperativity and multivalency](#cooperativity-and-multivalency)
- [Where the decomposition is used and where it misleads](#where-the-decomposition-is-used-and-where-it-misleads)

Binding affinity is a free energy, and every design decision that depends on affinity depends on a quantity that decomposes into terms which largely cancel. The cancellation is the subject of this chapter: enthalpy and entropy each run to tens of kcal/mol while their difference is a few, so a method that computes either accurately and the other crudely is worse than useless.

## The quantity

For $P + L \rightleftharpoons PL$ at equilibrium,

$$K_d = \frac{[P][L]}{[PL]}, \qquad \Delta G^\circ = k_B T \ln \frac{K_d}{C^\circ} = \Delta H^\circ - T\Delta S^\circ$$

The standard-state concentration $C^\circ$, conventionally 1 M, is not cosmetic: it fixes the translational entropy reference, and an absolute binding free energy computed without an explicit standard-state correction is off by several kcal/mol. At 298 K, 1.36 kcal/mol is a factor of ten in $K_d$, so the full span from millimolar fragment to picomolar drug is about 9 kcal/mol.

Three practical consequences. A method with 1 kcal/mol error cannot rank two compounds that differ by less than about 5-fold. The dynamic range of the whole problem is roughly six times the error bar of the best available method. And relative free energies between similar ligands are easier than absolute ones because the common terms cancel, which is why the field's workhorse is relative rather than absolute (Ch. 222).

## Enthalpy-entropy decomposition and compensation

Isothermal titration calorimetry measures $\Delta H^\circ$ directly and $\Delta G^\circ$ from the binding isotherm, giving $-T\Delta S^\circ$ by difference. The recurring observation is compensation: chemical modifications that improve $\Delta H$ worsen $-T\Delta S$ by a comparable amount, leaving $\Delta G$ nearly unchanged.

A measured case carries the argument. In the A$_{2A}$ adenosine receptor, 3-deazaadenosine, which loses an N3 hydrogen bond to an ordered water, binds at $K_i$ 39 µM; compound 4, which displaces that water and replaces its hydrogen bonds with a hydroxyl, binds at $K_i$ 103 nM — about 380-fold, roughly 3.5 kcal/mol (Matricon et al., *Chem. Sci.* 2020, doi 10.1039/d0sc04938g). The decomposition at 300 K: $\Delta\Delta H = -10.3 \pm 0.3$ kcal/mol against $-T\Delta\Delta S = +4.6 \pm 0.4$ kcal/mol. The gain is enthalpy-driven and over half of it is given back as entropy. Breaking that out further, ligand internal energy contributed $+4.3 \pm 0.8$ against surroundings $-14.6 \pm 0.9$ kcal/mol.

Two readings of compensation circulate. The physical reading: tighter binding means a more ordered complex, and ordering costs entropy, so the effects are mechanistically linked through the same interactions. The statistical reading: $\Delta H$ and $-T\Delta S$ are both derived from $\Delta G$ and $\Delta H$, so error in $\Delta H$ propagates with opposite sign into $-T\Delta S$, manufacturing a correlation. Both are real, and separating them requires error bars on $\Delta H$ that calorimetry can supply and that are often not reported. Treat a compensation plot without error bars as uninformative.

For design, the operational consequence is that optimizing an enthalpic interaction in isolation frequently buys nothing. The A$_{2A}$ case is the counterexample where it worked, and it worked because the hydroxyl replaced the displaced water's hydrogen bonds rather than merely removing the water.

## Solvation and the hydrophobic effect

Burying nonpolar surface releases ordered interfacial water and is the dominant favourable term in most protein-ligand and protein-protein association. The modern framing is the small- and large-length-scale crossover: below about 1 nm, water reorganizes around a solute without breaking hydrogen bonds and the free-energy cost scales with volume and is entropically dominated; above about 1 nm, water cannot maintain its hydrogen-bond network and a vapour-like interface forms, so the cost scales with area and is enthalpically dominated. Protein-ligand interfaces sit near the crossover, which is why simple buried-surface-area terms both work approximately and fail unpredictably.

Water-density fluctuations near a surface, rather than mean density, are the predictive quantity: surfaces with enhanced low-density fluctuations dewet readily and are effectively more hydrophobic than their chemical composition suggests. This is the physical basis for treating hydration sites as displaceable with varying cost.

## Structured water and the cost of displacing it

Grid inhomogeneous solvation theory (GIST), WaterMap and 3D-RISM all estimate per-site hydration thermodynamics on a solute, and all are used to decide whether a water can be displaced profitably.

A 2025 result changes how those estimates should be read. GIST solvation *energies* were computed on rigid versus flexible (apo-MD) binding cavities for 34 DUD-E systems with OPC water and ff14SB over 80 ns of analysed trajectory (Ji et al., *J. Chem. Inf. Model.* 2025, doi 10.1021/acs.jcim.5c01432). Over the whole 10 Å cavity, the rigid structure is less favourable by 14.43 kcal/mol on average — 7.51 against −6.92 — but only 0.17 kcal/mol per water, −12.09 against −12.26. In the 3 Å displacement region the totals are 2.90 kcal/mol and 0.23 kcal/mol per water. The range across systems runs from −3.82 kcal/mol (PPAR-$\delta$) to 47.00 kcal/mol (ACE), and per-water from 0.02 (XIAP) to 0.58 (SAHH).

The authors' conclusion is that building hydration maps on rigid structures vastly overestimates the solvation displacement contribution to binding affinity, and that hydration-site positions and thermodynamics themselves shift between rigid and flexible cavities. The underlying reason is stated as a fundamental caveat: inhomogeneous solvation theory, on which GIST, SSTMap and WaterMap rest, applies to a rigid conformation of the solute. Applied to a flexible one, the results lose their rigorous thermodynamic footing.

The practical rule: a per-water displacement number quoted from a crystal structure is an upper bound on a quantity whose true value depends on the receptor ensemble, and the aggregate over a cavity can be wrong by tens of kcal/mol while the per-water value is nearly right. This is a case where the normalization chosen determines whether the method looks accurate.

```python
"""Thermodynamic bookkeeping for binding data.

Converts between Kd, Ki, IC50 and free energy with explicit standard state,
and decomposes ITC output. Every conversion here is a place where published
numbers are silently incompatible: check the assay before combining datasets.
"""
import numpy as np

R_KCAL = 0.001987204259  # kcal/(mol*K)


def dg_from_kd(kd_molar, temperature=298.15, standard_state_molar=1.0):
    """Standard binding free energy in kcal/mol. Negative for favourable binding."""
    return R_KCAL * temperature * np.log(np.asarray(kd_molar, float) / standard_state_molar)


def kd_from_dg(dg_kcal, temperature=298.15, standard_state_molar=1.0):
    return standard_state_molar * np.exp(np.asarray(dg_kcal, float) / (R_KCAL * temperature))


def ki_from_ic50(ic50, substrate_conc, km):
    """Cheng-Prusoff for competitive inhibition. Combining IC50 values measured at
    different substrate concentrations without this correction is a common error."""
    return np.asarray(ic50, float) / (1.0 + np.asarray(substrate_conc, float) / km)


def itc_decomposition(kd_molar, dh_kcal, temperature=298.15):
    """Returns (dG, dH, -T dS), all kcal/mol. The third is obtained by difference,
    so it carries the summed error of the first two."""
    dg = dg_from_kd(kd_molar, temperature)
    minus_tds = dg - dh_kcal
    return dg, dh_kcal, minus_tds


def compensation_slope(dh_values, minus_tds_values):
    """Slope of -T dS against dH. A slope near -1 with no error bars is
    uninformative: correlated errors produce it for free."""
    dh = np.asarray(dh_values, float)
    tds = np.asarray(minus_tds_values, float)
    return float(np.polyfit(dh, tds, 1)[0])
```

## Cooperativity and multivalency

Two ligands binding one receptor, or one ligand bridging two proteins, raise free-energy additivity. For a bivalent ligand with linker,

$$\Delta G_{\text{biv}} = \Delta G_1 + \Delta G_2 + \Delta G_{\text{link}}$$

where $\Delta G_{\text{link}}$ collects the entropic cost of restricting the linker and the loss of one set of translational and rotational degrees of freedom, usually expressed as an effective concentration. The effective concentration of the second binding site, given the first is engaged, can exceed molar for a well-matched linker, which is why avidity delivers affinity gains unobtainable monovalently.

The same arithmetic governs ternary complexes, which is where it becomes a design variable rather than a bookkeeping convenience. In targeted protein degradation (Ch. 200), cooperativity $\alpha = K_d^{\text{binary}} / K_d^{\text{ternary}}$ quantifies whether the two proteins stabilize each other's interaction with the degrader; $\alpha > 1$ is positive cooperativity, and it is the property that distinguishes a degrader from a bifunctional molecule that merely binds both partners. A predicted ternary structure establishes neither $\alpha$ nor selectivity nor degradation.

## Where the decomposition is used and where it misleads

Decomposition is diagnostic, not predictive. Knowing that a lead is enthalpy-driven suggests where to optimize and does not predict what the next analogue will do, because compensation is not a conservation law and its slope varies by series.

The one decomposition that is structurally load-bearing is the separation of the solute-solute and solvation contributions, because they are computed by different approximations with different failure modes: force-field errors dominate the first and water-model plus sampling errors the second. A reported $\Delta G$ should name both.

The chapters that follow take up the components in turn: protonation and electrostatics (Ch. 216), the kinetic rather than thermodynamic view (Ch. 217), stability as the same free energy applied to folding (Ch. 218), and the estimators themselves with their convergence pathologies (Ch. 222).
