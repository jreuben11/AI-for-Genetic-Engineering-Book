# Chapter 224 - QM/MM Methods

- [Partitioning schemes](#partitioning-schemes)
- [Embedding tiers](#embedding-tiers)
- [Boundary treatments](#boundary-treatments)
- [QM region convergence](#qm-region-convergence)
- [Free energies from QM/MM](#free-energies-from-qmmm)
- [Level of theory and its cost](#level-of-theory-and-its-cost)
- [The setup burden](#the-setup-burden)

Bond making and breaking requires a quantum treatment; a solvated enzyme requires $10^5$ atoms. QM/MM partitions the system so that the reacting region is quantum and the rest is molecular mechanics. The partition is the method's strength and the source of every one of its errors.

## Partitioning schemes

**Subtractive (ONIOM-style):**

$$E = E_{\text{MM}}(\text{real}) + E_{\text{QM}}(\text{model}) - E_{\text{MM}}(\text{model})$$

The MM calculation on the model region cancels the double counting. This requires MM parameters for the QM region — including for a transition state, where they do not exist — which is the scheme's principal liability. ONIOM-EE adds electrostatic embedding.

**Additive:**

$$E = E_{\text{MM}}(\text{outer}) + E_{\text{QM}}(\text{inner}) + E_{\text{QM/MM}}(\text{coupling})$$

No MM parameters are needed for the QM region, but the coupling term must be written explicitly, including the van der Waals interaction between QM and MM atoms, which is assigned from MM parameters and is a known weak point for reacting atoms whose character changes along the reaction coordinate.

## Embedding tiers

**Mechanical embedding** omits MM point charges from the QM Hamiltonian; the QM region sees only the MM region's sterics and the electrostatics are handled classically on both sides with fixed charges.

**Electrostatic embedding** places MM point charges in the QM one-electron operator, so the QM density polarizes in response to the environment. The MM region does not polarize back.

**Polarizable embedding** allows mutual polarization, using Drude particles, induced dipoles or Thole-type models on the MM side.

The embedding penalty has been measured. Against a B3LYP/6-31G(d)/MM reference barrier, mechanical embedding errs by +6.7 kcal/mol in water and +4.6 kcal/mol in *E. coli* choline oxidase; fixed-charge embedding using product charges errs by +7.3 and +4.4 kcal/mol on barriers and by about 9-10.5 kcal/mol on reaction energies (Gradisteanu et al., *Chem. Sci.* 2026, doi 10.1039/D6SC01156J, Table 1).

Those numbers set the floor. A 5-7 kcal/mol error from embedding alone exceeds the difference between most mechanistic hypotheses, so mechanical embedding is not usable for enzyme barriers. The cost of electrostatic embedding over mechanical is small, and there is no methodological reason to use the latter.

## Boundary treatments

Cutting a covalent bond at the QM/MM boundary leaves a dangling valence. Three treatments:

**Link atoms** cap the QM fragment with a hydrogen placed along the broken bond. Simple, widely implemented, and introduces an atom that does not exist, with the attendant question of how nearby MM charges interact with it — usually resolved by charge deletion, shifting or redistribution near the boundary, each a separate approximation.

**Pseudobonds** replace the boundary atom with a parameterized effective core potential reproducing the electronic behaviour of the severed bond (Zhang and Yang), avoiding the extra atom at the cost of needing parameters per bond type.

**Localized orbital schemes** (LSCF, GHO) place frozen localized orbitals on the boundary bond, which is the most rigorous and the least widely available.

The practical rule is to cut only nonpolar single bonds, as far from the reacting centre as the QM budget allows, and never across a bond whose polarization changes during the reaction.

## QM region convergence

How large must the QM region be? The systematic answer uses charge-shift analysis: compute the reaction in a reference region, then measure how far out partial charges still change, flagging residues whose Voronoi deformation density charge shifts by more than about 0.04-0.05 electrons; Fukui shift analysis complements it by tracking reactivity indices (Karelina and Kulik, *JCTC* 2017, 13:563; arXiv:1701.00427).

The findings, on catechol O-methyltransferase, cytochrome P450cam and hen egg-white lysozyme: radial reference regions of 900-1000 atoms (940 for COMT); radially converged regions typically need about 500-600 atoms or more; and **CSA/FSA-selected non-contiguous regions converge at 200-300 atoms** (COMT 296, HEWL 297, P450cam 271).

The widely quoted "500-1000 atoms" is the radial result. The paper's own contribution is that a well-chosen non-contiguous region — selected residues plus their coordinating waters, not everything within a sphere — converges at under a third of that. For practical campaigns this is the difference between a feasible and an infeasible calculation, and it means the QM region should be chosen by a charge-shift criterion rather than by a distance cutoff.

An unconverged QM region does not fail loudly. It yields a barrier that looks reasonable and shifts by several kcal/mol when the region is enlarged. A published barrier without a region-convergence test is a number with an unknown systematic error.

## Free energies from QM/MM

A single-point barrier on one optimized path is a potential-energy barrier, not a free-energy barrier, and the difference is the subject of Ch. 227. Three routes to a free energy:

**Direct QM/MM free-energy sampling** — umbrella sampling, metadynamics or the string method with the QM/MM Hamiltonian evaluated at every step. Rigorous and expensive: DFT/MM MD is limited to tens of picoseconds per window, which is rarely enough to converge the environmental degrees of freedom.

**QM/MM-FEP** (Yang and coworkers) optimizes the QM region in a fixed MM environment, then computes the free-energy change from MM sampling with the QM region held fixed, separating the two timescales.

**Reference-potential (indirect) schemes** sample at a cheap level — semi-empirical or MM — and perturb or reweight to the high level. The free energy is exact if the overlap between the two Hamiltonians is sufficient, which is the same effective-sample-size question as in Ch. 212. The modern machine-learned version of this idea appears as hierarchical distillation of quantum Hamiltonians (arXiv:2509.10967), and the learned-potential approach of Ch. 225 is in effect a reference-potential scheme where the low level is trained to match the high one.

```python
"""QM region selection by charge-shift analysis, and a convergence test.

Selecting by distance cutoff is the standard practice and converges at ~2-3x the
atom count of a charge-shift-selected non-contiguous region.
"""
import numpy as np
import MDAnalysis as mda


def radial_qm_region(universe, centre_selection: str, radius: float = 8.0):
    """Whole residues with any atom within `radius` of the reacting centre."""
    core = universe.select_atoms(centre_selection)
    shell = universe.select_atoms(f"byres (around {radius} group core)", core=core)
    region = core + shell
    return region, len(region)


def charge_shift_region(charges_reference, charges_reactant, atom_residues, threshold=0.04):
    """Residues whose atomic charges shift by more than `threshold` electrons
    between reactant and transition-state electronic structures.

    charges_*: per-atom charges from the same QM calculation at two points on the
    reaction coordinate. atom_residues: per-atom residue identifier.
    """
    dq = np.abs(np.asarray(charges_reference, float) - np.asarray(charges_reactant, float))
    residues = np.asarray(atom_residues)
    selected = {}
    for res in np.unique(residues):
        mask = residues == res
        selected[res] = float(dq[mask].max())
    return sorted((r for r, v in selected.items() if v > threshold),
                  key=lambda r: -selected[r]), selected


def region_convergence(barriers_by_size: dict[int, float], tolerance: float = 1.0):
    """Smallest region size beyond which the barrier changes by less than
    `tolerance` kcal/mol. Returns None if the series has not converged."""
    sizes = sorted(barriers_by_size)
    largest = barriers_by_size[sizes[-1]]
    for s in sizes:
        if all(abs(barriers_by_size[t] - largest) < tolerance for t in sizes if t >= s):
            return s
    return None
```

## Level of theory and its cost

The QM method sets the barrier's accuracy ceiling, and the hierarchy runs from coupled cluster as the reference through DFT as the workhorse (both Ch. 192) to the semi-empirical and tight-binding methods used where sampling dominates.

For enzyme reactions the practical constraint is that a free-energy calculation needs $10^5$-$10^6$ energy evaluations, which rules out anything above DFT and, for DFT, restricts basis sets to double-zeta plus polarization. The resulting systematic error is examined in Ch. 227, where functional sensitivity and sampling error are compared directly.

Semi-empirical and tight-binding methods are cheap enough to sample properly and carry their own documented failures in this setting. GFN2-xTB was rejected outright as a base method for a nucleic-acid-enzyme $\Delta$-machine-learning potential because of SCF convergence failures on the hepatitis delta virus ribozyme and under-sampling of highly negative regions, and raw DFTB3 force RMSE on nucleic-acid-enzyme reactions was 5.22 kcal/mol/Å against 0.25 for the corrected potential (McCarthy et al., *JCTC* 2026, 22(20):11037, doi 10.1021/acs.jctc.6c01635). The broader review position is more measured: AM1, PM6 and SCC-DFTB have been used with a good degree of success and are not universally transferable (Neves et al., *Chem. Sci.* 2026, 17:16108, doi 10.1039/d6sc02180h).

## The setup burden

A QM/MM campaign on a new enzyme requires choosing the protonation states (Ch. 216), the QM region and its convergence, the boundary cuts and their treatment, the level of theory, the reaction coordinate, the sampling protocol, and the set of starting conformations (Ch. 227). Each is a judgement call, each affects the barrier by kcal/mol, and the combination is why a QM/MM mechanism takes months and is difficult to reproduce across groups.

That burden is the direct motivation for the learned reactive potentials of Ch. 225: once trained, they remove the QM region, the boundary and the level-of-theory choice from the per-system work, leaving the sampling and conformational problems, which are the ones that dominate the remaining error.
