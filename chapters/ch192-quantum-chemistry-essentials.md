# Chapter 192 - Quantum Chemistry Essentials

- [The electronic-structure problem](#the-electronic-structure-problem)
- [Wavefunction methods](#wavefunction-methods)
- [Density functional theory](#density-functional-theory)
- [Basis sets](#basis-sets)
- [What a dataset encodes](#what-a-dataset-encodes)
- [Running a reference calculation](#running-a-reference-calculation)
- [Accuracy targets](#accuracy-targets)

A machine-learned potential reproduces its training labels. Those labels come from an electronic-structure calculation, and every systematic error in that calculation is inherited exactly. A potential trained on a functional that underestimates barrier heights by 4 kcal mol⁻¹ will reproduce that underestimate with an RMSE of 0.02 kcal mol⁻¹ and report excellent accuracy. The reference method is the ceiling (Ch. 194, Ch. 195).

## The electronic-structure problem

For fixed nuclei (Born–Oppenheimer), the electronic Schrödinger equation

$$\hat{H}_e \Psi = \left[-\tfrac{1}{2}\sum_i \nabla_i^2 - \sum_{i,A} \frac{Z_A}{|\mathbf{r}_i - \mathbf{R}_A|} + \sum_{i<j}\frac{1}{|\mathbf{r}_i - \mathbf{r}_j|}\right]\Psi = E\Psi$$

is exactly solvable only for one electron. Everything else is an approximation, and the methods differ in how they handle the electron–electron repulsion — specifically the *correlation* between electron positions that a single-determinant picture misses.

**Hartree–Fock** replaces the two-electron term with each electron's interaction with the mean field of the others, in a single Slater determinant. It recovers roughly 99% of the total energy and essentially none of the chemistry: it is the definition of zero correlation energy, and the correlation energy is what binds molecules. HF is a starting point, never an answer.

Two families build on it.

## Wavefunction methods

**Møller–Plesset perturbation theory (MP2)** adds second-order correlation. Scales as $O(N^5)$ and is useful for conformer energies and non-covalent interactions, though it overestimates dispersion-dominated binding.

**Coupled cluster** applies an exponential excitation operator $e^{\hat{T}}$ to the HF determinant. **CCSD(T)** — singles, doubles, and perturbative triples — reproduces experimental thermochemistry to roughly 1 kcal mol⁻¹ at the complete-basis-set limit for well-behaved closed-shell systems, which is why it is called the gold standard. Its cost is $O(N^7)$: a 20-heavy-atom molecule in a triple-zeta basis is at the edge of routine, and nothing of protein size is reachable.

Coupled cluster fails where the HF reference is qualitatively wrong — bond dissociation, biradicals, transition metals with near-degenerate d states. The $T_1$ diagnostic flags this: values above about 0.02 for closed-shell systems mean multireference character and that CCSD(T) is not a reference at all. Strongly correlated systems need CASSCF/CASPT2, DMRG, or quantum Monte Carlo, with an active space chosen by the user — a step that does not automate and is the main reason transition-metal datasets are small and inconsistent.

Local approximations (DLPNO-CCSD(T)) bring near-gold-standard accuracy to a few hundred atoms by exploiting the locality of correlation, at the cost of threshold parameters that must be reported.

## Density functional theory

DFT replaces the many-electron wavefunction with the electron density and solves for Kohn–Sham orbitals in an effective potential. The exact exchange–correlation functional exists and is unknown; practical DFT is a ladder of approximations:

| Rung | Ingredients | Examples | Typical use |
|---|---|---|---|
| LDA | $\rho$ | SVWN | obsolete for molecules |
| GGA | $\rho$, $\nabla\rho$ | PBE, BLYP, RPBE | solids, large systems, most materials datasets |
| meta-GGA | $+\ \tau$ | SCAN, r²SCAN, M06-L | solids with better energetics |
| hybrid | $+$ exact exchange | B3LYP, PBE0, ωB97X | molecular thermochemistry |
| double hybrid | $+$ MP2-like correlation | ωB97M(2), DSD-PBEP86 | near-CCSD(T) for small molecules |

Known failure modes, each with a standard patch:

- **No dispersion.** Semi-local functionals have no $-C_6/R^6$ tail, so stacked aromatics and folded conformers are unbound. Fixed by an additive correction (D3(BJ), D4) or a non-local functional (VV10). A dataset computed without a dispersion correction is unusable for conformational or non-covalent work.
- **Self-interaction error.** An electron repels itself in approximate functionals, delocalizing charge, underestimating barrier heights by several kcal mol⁻¹, and giving spurious charge-transfer states. Exact exchange reduces it; range-separated hybrids (ωB97X, CAM-B3LYP) fix the long-range part, which matters for anions and charge transfer.
- **Strong correlation.** No standard functional handles it; DFT on a transition-metal cluster is a result, not a reference.

The energy ordering of functionals is not universal. GMTKN55 (Goerigk et al. 2017, Phys. Chem. Chem. Phys. 19:32184) assembles 55 benchmark subsets covering thermochemistry, barriers, and non-covalent interactions, and ranks functionals against high-level references; the top-performing double hybrids and ωB97M-V sit well below the popular B3LYP-D3 on overall weighted error. Choose a functional by a benchmark on the relevant property class, not by habit.

## Basis sets

Orbitals are expanded in Gaussian functions. Nomenclature that matters:

- **Zeta count**: double-zeta (6-31G*, def2-SVP), triple-zeta (def2-TZVP, cc-pVTZ), quadruple-zeta. Minimum for energies is triple-zeta; double-zeta is for geometries and screening.
- **Polarization functions** (`*`, `(d,p)`, the `P` in def2-TZVPP) allow angular distortion; mandatory.
- **Diffuse functions** (`+`, `aug-`) extend the tail; mandatory for anions, excited states, and weak interactions.
- **Correlation-consistent** families (cc-pVnZ) are designed for systematic extrapolation to the complete basis set limit; Karlsruhe (def2-) families are a good cost/accuracy default for DFT.

Two artefacts:

- **Basis set superposition error.** In a dimer, each monomer borrows the other's functions, artificially stabilizing the complex — tens of percent of the interaction energy in a double-zeta basis. Removed by counterpoise correction or by using a large basis.
- **Plane waves and pseudopotentials.** Periodic codes (VASP, Quantum ESPRESSO) use plane waves with a cutoff and replace core electrons with PAW or pseudopotentials. Cutoff, $k$-point mesh, and pseudopotential set are all part of the "level of theory", and comparing energies across different choices is meaningless.

## What a dataset encodes

Every learned potential inherits a specific functional, basis, dispersion treatment, and code. Knowing which is a prerequisite to using the model.

| Dataset | Reference level | Domain |
|---|---|---|
| QM9 | B3LYP/6-31G(2df,p) | 134k small organics, equilibrium geometries only |
| ANI-1x / ANI-2x | ωB97X/6-31G* | CHNO (+ S, F, Cl in 2x), off-equilibrium |
| SPICE / SPICE-2 | ωB97M-D3(BJ)/def2-TZVPPD | drug-like molecules, peptides, ions; the default for biomolecular potentials |
| Transition1x | ωB97X/6-31G(d) | reaction paths and saddle points |
| MPtrj | PBE / PBE+U (VASP, Materials Project settings) | inorganic crystals, relaxation trajectories |
| Alexandria / OMat24 | PBE, PBEsol | large-scale materials |
| OC20 / OC22 | RPBE | catalytic surfaces and adsorbates |
| MAD / PET-MAD training set | PBEsol | deliberately diverse: molecules, surfaces, amorphous, defects |

Consequences that are routinely missed:

- **QM9 contains only equilibrium geometries.** A model trained on it has never seen a force and cannot run dynamics. QM9 property regression is not potential-energy learning.
- **ANI-1x's 6-31G\* basis** is double-zeta without diffuse functions. Conformer energies and barriers from an ANI model carry that basis error, not just the model error.
- **MPtrj's PBE+U** uses element-specific Hubbard corrections and spin settings; energies are not on a common scale with any molecular dataset, which is why a universal potential trained on it is not a molecular potential (Ch. 194).
- **Mixing levels is fatal.** Concatenating two datasets computed at different levels injects a systematic offset the model learns as geometry dependence. Either refer them to a common level or train separate output heads.

The isolated-atom reference energies $E_0$ are part of the level of theory, and getting them wrong dominates fine-tuning failures: a model whose per-element references are fitted by averaging rather than computed at the target level shows force errors several times larger and unstable dynamics, even when its in-distribution metrics look fine (Ch. 194).

## Running a reference calculation

```python
import numpy as np
from pyscf import gto, dft, cc

def reference_energies(xyz, charge=0, spin=0):
    """Single-point energies at increasing cost. xyz: atom string or file.
    Returns energies in Hartree; multiply by 627.5095 for kcal/mol."""
    out = {}
    # DFT with a range-separated hybrid and dispersion: the molecular workhorse.
    mol = gto.M(atom=xyz, basis="def2-tzvp", charge=charge, spin=spin, verbose=0)
    mf = dft.RKS(mol) if spin == 0 else dft.UKS(mol)
    mf.xc = "wb97x_d"
    out["dft"] = mf.kernel()

    # CCSD(T) on top of HF, same basis. O(N^7): check the size first.
    if mol.nao < 300:
        hf = mol.RHF().run()
        mycc = cc.CCSD(hf).run()
        out["ccsd"] = mycc.e_tot
        out["ccsd_t"] = mycc.e_tot + mycc.ccsd_t()
        # T1 diagnostic = ||t1||_F / sqrt(n_correlated_electrons).
        # > 0.02 (closed shell) means the single-reference picture is unsafe.
        n_corr = 2 * mycc.t1.shape[0]          # doubly occupied correlated orbitals
        out["t1"] = float(np.linalg.norm(mycc.t1) / np.sqrt(n_corr))
    return out
```

The $T_1$ value must be read before quoting a CCSD(T) number as a reference. For CBS extrapolation, compute HF and correlation energies in cc-pVTZ and cc-pVQZ and extrapolate separately — HF exponentially, correlation as $X^{-3}$ — rather than extrapolating total energies.

## Accuracy targets

| Property | Useful accuracy | Method that reaches it |
|---|---|---|
| Atomization / reaction energy | 1 kcal mol⁻¹ | CCSD(T)/CBS; good double hybrids approach it |
| Conformer energy | 0.2–0.3 kcal mol⁻¹ (to order a Boltzmann ensemble) | DLPNO-CCSD(T), ωB97M-V with a large basis |
| Barrier height | 1–2 kcal mol⁻¹ (a factor of 5–30 in rate) | CCSD(T); range-separated hybrids with caution |
| Non-covalent interaction | 0.1–0.5 kcal mol⁻¹ | CCSD(T)/CBS with counterpoise; SAPT for decomposition |
| Lattice energy / formation enthalpy | ~1–2 kcal mol⁻¹ (20–40 meV atom⁻¹) | r²SCAN, RPA; PBE insufficient |

A 2 kcal mol⁻¹ error in a barrier is a factor of 30 in rate at 298 K, which is the difference between an enzyme mechanism that works and one that does not. This is why enzyme-mechanism work (Ch. 224) uses QM/MM with a hybrid or double-hybrid functional on the active site rather than a semi-local functional on everything, and why the reference level is the first thing to state when reporting a computed barrier.
