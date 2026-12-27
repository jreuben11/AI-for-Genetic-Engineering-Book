# Chapter 230 - Cofactors, Metals, and Radicals

- [Spin states and multireference character](#spin-states-and-multireference-character)
- [Cofactor parameterization](#cofactor-parameterization)
- [Radical chemistry](#radical-chemistry)
- [Excited states and photoenzymes](#excited-states-and-photoenzymes)
- [What this means for the rest of Track D](#what-this-means-for-the-rest-of-track-d)

Roughly a third of enzymes use a metal or an organic cofactor, and these are the systems where the methods of Ch. 224-227 are least reliable. The reason is electronic: a 3d transition metal in an enzyme has near-degenerate spin states and genuine multireference character, so single-reference DFT — the entire basis of practical QM/MM — is operating outside its domain of validity.

## Spin states and multireference character

An octahedral Fe(II) centre has high-spin ($S = 2$) and low-spin ($S = 0$) states whose energy separation depends on the ligand field. In a protein the field is weak enough that several states lie within a few kcal/mol, and the catalytically competent state is not always the ground state.

The computational difficulty is that DFT spin-state splittings vary by tens of kcal/mol with the fraction of Hartree-Fock exchange in the functional. This is the same delocalization-error mechanism as in Ch. 227, amplified: exact exchange stabilizes high-spin states with localized, exchange-stabilized open-shell d electrons relative to low-spin ones, so the ordering can invert across the functional ladder. A specific benchmark figure was not verified for this chapter; Kulik's and Neese's spin-splitting benchmarks are the standard sources and any quoted number should come from them directly.

The practical consequence: a metalloenzyme mechanism computed with a single functional, on a single spin surface, is one hypothesis among several, and the functional choice may have selected it. A credible study reports barriers on every accessible spin surface and across at least two functionals with different exchange fractions.

**Multireference character** is the deeper problem. A single Slater determinant is inadequate when several configurations contribute comparably — antiferromagnetically coupled multi-metal centres, bond homolysis, biradicals. Diagnostics such as the $T_1$ and $D_1$ coupled-cluster amplitudes or natural-orbital occupations flag it; the remedy is CASSCF/CASPT2 or DMRG, whose active-space requirements grow combinatorially.

**Broken-symmetry DFT** is the standard workaround for coupled multi-metal centres — Fe$_2$, Fe$_4$S$_4$, the Mn$_4$CaO$_5$ cluster of photosystem II. It converges a single determinant with opposing spins localized on each metal, which is not a spin eigenstate; energies require Yamaguchi or Noodleman spin projection. Exchange couplings $J$ from broken-symmetry DFT are routinely wrong by about a factor of two, which bounds what the method can establish about magnetic structure.

## Cofactor parameterization

A classical simulation of a metalloenzyme needs parameters for the metal site, and there is no transferable set.

**Bonded models** treat metal-ligand coordination as covalent bonds with harmonic terms. MCPB.py builds them from a quantum calculation of the metal cluster, deriving bond, angle and charge parameters by the Seminario method (Li and Merz, *JCIM* 2016, 56:599, doi 10.1021/acs.jcim.5b00674). ZAFF supplies pre-built bonded parameters for common zinc coordination motifs (Peters, Moriarty, Merz et al., 2010, PMID 20856692). The limitation is structural: a bonded model fixes the coordination number and geometry, so it cannot describe ligand exchange, water association or dissociation, or a coordination change during the reaction — which is frequently the mechanism.

**Nonbonded models** treat the metal as a charged Lennard-Jones sphere, permitting exchange but reproducing coordination geometry poorly. The 12-6-4 model adds an $r^{-4}$ term representing charge-induced-dipole interaction, which substantially improves ion-water and ion-protein distances for divalent and trivalent cations over 12-6.

For exotic cofactors the parameterization burden is the dominant cost of a project, and tools such as `metallicious` automate parts of it.

```python
"""Metal-site analysis before parameterization: coordination number, geometry
and whether a bonded model is admissible.

A bonded model fixes coordination. If the coordination changes along the
reaction coordinate, the model is wrong by construction, so this check belongs
before parameter generation rather than after a failed simulation.
"""
import numpy as np
import MDAnalysis as mda

COORDINATING = "name O* N* S* or element O N S"


def coordination_shell(universe, metal_selection: str, cutoff: float = 2.6):
    """Ligating atoms within cutoff of the metal, with distances."""
    metal = universe.select_atoms(metal_selection)
    if len(metal) != 1:
        raise ValueError(f"expected one metal atom, got {len(metal)}")
    shell = universe.select_atoms(
        f"({COORDINATING}) and around {cutoff} group metal", metal=metal
    )
    d = np.linalg.norm(shell.positions - metal.positions[0], axis=1)
    order = np.argsort(d)
    return [
        {"name": shell[i].name, "resname": shell[i].resname,
         "resid": int(shell[i].resid), "distance": float(d[i])}
        for i in order
    ]


def coordination_geometry(universe, metal_selection: str, cutoff: float = 2.6):
    """Classify by ligand count and the distribution of L-M-L angles."""
    metal = universe.select_atoms(metal_selection)
    shell = universe.select_atoms(
        f"({COORDINATING}) and around {cutoff} group metal", metal=metal
    )
    v = shell.positions - metal.positions[0]
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    angles = [
        float(np.degrees(np.arccos(np.clip(np.dot(v[i], v[j]), -1, 1))))
        for i in range(len(v)) for j in range(i + 1, len(v))
    ]
    n = len(shell)
    label = {4: "tetrahedral/square-planar", 5: "trigonal-bipyramidal/square-pyramidal",
             6: "octahedral", 7: "pentagonal-bipyramidal"}.get(n, f"{n}-coordinate")
    return {"n_ligands": n, "label": label,
            "min_angle": float(min(angles)) if angles else None,
            "mean_angle": float(np.mean(angles)) if angles else None}


def coordination_stability(topology, trajectory, metal_selection: str,
                           cutoff: float = 2.6, stride: int = 10):
    """Coordination number over a trajectory. Variation means a bonded model is
    inadmissible and a nonbonded or QM treatment is required."""
    u = mda.Universe(topology, trajectory)
    metal = u.select_atoms(metal_selection)
    counts = []
    for _ in u.trajectory[::stride]:
        counts.append(len(u.select_atoms(
            f"({COORDINATING}) and around {cutoff} group metal", metal=metal
        )))
    c = np.array(counts)
    return {"mean": float(c.mean()), "mode": int(np.bincount(c).argmax()),
            "changed_fraction": float((c != np.bincount(c).argmax()).mean()),
            "bonded_model_admissible": bool((c == np.bincount(c).argmax()).mean() > 0.95)}
```

## Radical chemistry

Radical SAM enzymes generate a 5′-deoxyadenosyl radical by reductive cleavage of S-adenosylmethionine at a [4Fe-4S]$^+$ cluster, then use it to abstract a hydrogen from an unactivated substrate. The computational difficulty is simultaneous: the cluster's spin manifold and an open-shell organic radical in the same calculation, with the radical's spin density coupled to the cluster. Both broken-symmetry DFT's weaknesses and single-reference DFT's radical-stability errors apply at once. The area has an active review literature (*Sci. Sin. Vitae* 2025, doi 10.1360/SSV-2025-0201) with no verified benchmark figures.

## Excited states and photoenzymes

Photoenzymes use light to drive chemistry that thermal catalysis cannot, which requires excited-state methods.

Fatty acid photodecarboxylase (CvFAP) is the best-characterized case computationally. The experimental mechanism was established in Sorigué et al., *Science* 2021, 372:eabd5687; the current treatment of the radical-termination step uses TD-DFT with an optimally tuned $\omega$B97X-D functional in a polarizable AMOEBA environment, with the QM region comprising the substrate fragment, CO$_2$, the R451, C432 and Y466 side chains and waters within 5 Å, from 4 × 250 ns of classical MD seeding 80 QM/AMOEBA trajectories across 20 frames per replica (Londi and Mennucci, *JACS* 2026, doi 10.1021/jacs.6c07143).

The finding: termination is proton-coupled electron transfer, with back electron transfer from FAD$^{\bullet-}$ triggering proton transfer from protonated R451 within tens of femtoseconds. Of 72 reactive trajectories, **60 (about 83%) proceeded via R451**, 7 (about 10%) via the C432 thiol, 4 (about 6%) via Y466 and 1 (about 1%) via bicarbonate. The CO$_2$ release barrier is about 2 kcal/mol; R451 reprotonation by C432 is about 10 kcal/mol, placing it on a microsecond timescale beyond simulation reach.

Two methodological disclosures in that work are the ones to carry forward. A **systematic TD-DFT blue shift of 0.41 eV (62 nm)** had to be applied to all computed spectra — a concrete statement of excited-state method error that is usually left implicit. And 8 of 80 trajectories were discarded, with the authors stating that statistical sampling of the proton transfer remains limited.

CASSCF/CASPT2 was not used, and the reason is cost: an active space adequate for a flavin plus a substrate radical pair exceeds routine feasibility. This is the general situation for photoenzymes — the method that would be correct is unaffordable, and TD-DFT with a tuned range-separated functional plus an empirical shift is the working compromise.

## What this means for the rest of Track D

The machine-learned reactive potentials of Ch. 225 inherit all of the above and add a restriction. The whole-system potential work states explicitly that it is untested on strong charge transfer or multiple spin and electronic states, and OMol25-class training data covers closed-shell organic chemistry far better than open-shell transition-metal chemistry. A universal potential applied to a metalloenzyme is operating outside its training distribution in the dimension that matters most, and the failure mode from Ch. 225 — structurally distorted configurations rather than energy errors — applies.

For a metalloenzyme or radical enzyme project today: establish the spin state experimentally where possible (EPR, Mössbauer, magnetic circular dichroism) rather than computationally; report barriers on every accessible spin surface; check multireference character with a $T_1$ diagnostic before trusting a single-reference barrier; verify that coordination number is constant before using a bonded model; and treat any excited-state energy as carrying a few tenths of an eV of systematic error unless it has been calibrated against a measured spectrum.
