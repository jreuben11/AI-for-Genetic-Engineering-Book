# Chapter 190 - Classical Force Fields and Molecular Dynamics

- [The functional form](#the-functional-form)
- [The force-field families](#the-force-field-families)
  - [Small-molecule parameterization](#small-molecule-parameterization)
  - [Polarizable force fields](#polarizable-force-fields)
- [Integration](#integration)
- [Thermostats and barostats](#thermostats-and-barostats)
- [Long-range electrostatics and solvation](#long-range-electrostatics-and-solvation)
- [A production protocol](#a-production-protocol)
- [The accuracy–cost frontier](#the-accuracycost-frontier)

Molecular dynamics integrates Newton's equations for a system of atoms under a parameterized potential. It is the workhorse of biomolecular simulation, the engine under free-energy calculation (Ch. 168, Ch. 191), and the reference against which machine-learned potentials (Ch. 193) are measured on cost and against which they are an improvement on accuracy.

## The functional form

A classical biomolecular force field writes the potential energy as a sum of bonded and non-bonded terms:

$$
U = \underbrace{\sum_{\text{bonds}} k_b (r - r_0)^2 + \sum_{\text{angles}} k_\theta (\theta - \theta_0)^2 + \sum_{\text{dihedrals}} \sum_n \frac{V_n}{2}\left[1 + \cos(n\phi - \gamma)\right]}_{\text{bonded}}
+ \underbrace{\sum_{i<j} 4\epsilon_{ij}\left[\left(\frac{\sigma_{ij}}{r_{ij}}\right)^{12} - \left(\frac{\sigma_{ij}}{r_{ij}}\right)^{6}\right] + \sum_{i<j}\frac{q_i q_j}{4\pi\varepsilon_0 r_{ij}}}_{\text{non-bonded}}
$$

Every term is an approximation with a known defect:

- **Harmonic bonds and angles** cannot break. A classical force field cannot model a reaction, which is the fundamental reason MLIPs exist.
- **The cosine dihedral series** is fitted to quantum torsion scans, and it is the term that most often goes wrong for drug-like chemistry — a mis-parameterized torsion shifts the conformer population and hence every downstream result.
- **Lennard-Jones $r^{-12}$ repulsion** has no physical basis (the true form is exponential); it was chosen because $r^{-12} = (r^{-6})^2$ was cheap on 1960s hardware.
- **Fixed atomic point charges** cannot polarize. The charge on a carbonyl oxygen is the same in water and in a lipid bilayer, which it is not in reality.
- **Pairwise additivity** omits many-body dispersion and induction.

The 1-4 interactions (atoms separated by three bonds) are double-counted between the dihedral and non-bonded terms, so they are scaled by force-field-specific factors (AMBER: 1/1.2 electrostatic, 1/2.0 Lennard-Jones; CHARMM uses explicit 1-4 parameters). Mixing parameters between force fields without matching these scalings produces a silently wrong potential.

## The force-field families

| Family | Protein | Nucleic acid | Lipid | Small molecule | Water |
|---|---|---|---|---|---|
| AMBER | ff14SB, ff19SB | OL3 (RNA), OL15/bsc1 (DNA) | Lipid21 | GAFF2, OpenFF | TIP3P, OPC |
| CHARMM | CHARMM36m | CHARMM36 | CHARMM36 | CGenFF | TIP3P (modified) |
| OPLS | OPLS-AA/M, OPLS4 | — | — | OPLS4 | TIP4P |
| GROMOS | 54A7 | — | — | ATB | SPC |
| OpenFF | (uses AMBER protein) | — | — | Sage, Parsley | TIP3P |

Two points of practice. **Force fields are parameterized as a set**, including the water model: ff19SB was fitted with OPC, and running it with TIP3P changes the result. **Protein and ligand parameters come from different sources** — a protein from ff14SB and a ligand from GAFF2 — which is standard, accepted and a genuine inconsistency, since the two were fitted to different data with different protocols.

### Small-molecule parameterization

An arbitrary drug-like molecule has no parameters until they are assigned. Two routes:

**Atom-typing (GAFF2, CGenFF)**: match each atom to a type by substructure rules, look up bonded and Lennard-Jones parameters, assign charges by AM1-BCC (a semi-empirical calculation with bond-charge corrections). Fast, fully automated, and the parameters for unusual chemistry are assigned by analogy with a reported penalty score — a CGenFF penalty above ~50 means the parameters are guesses and the torsions should be refitted.

**Direct chemical perception (OpenFF)**: assign parameters by SMIRKS patterns over the molecular graph rather than by discrete atom types, with parameters fitted directly to quantum and physical-property data. Fewer parameters, no typing ambiguity, and the fitting is reproducible from released infrastructure.

```python
from openff.toolkit import Molecule, ForceField, Topology
from openff.units import unit
import openmm, openmm.app as app

def parameterize_ligand(smiles: str, forcefield: str = "openff-2.2.0.offxml"):
    """Assign small-molecule parameters and build an OpenMM system."""
    mol = Molecule.from_smiles(smiles)
    mol.generate_conformers(n_conformers=1)
    mol.assign_partial_charges(partial_charge_method="am1bcc")   # needs AmberTools/OpenEye
    ff = ForceField(forcefield)
    interchange = ff.create_interchange(mol.to_topology(), charge_from_molecules=[mol])
    return interchange.to_openmm(), mol

def torsion_scan_check(mol, qm_energies, mm_system, dihedral_indices):
    """Compare MM and QM torsion profiles. A >1 kcal/mol discrepancy in the
    barrier is the signal to refit that torsion before trusting any ensemble."""
    import numpy as np
    mm = np.array([mm_energy_at_dihedral(mm_system, mol, dihedral_indices, a)
                   for a in range(0, 360, 15)])
    qm = np.asarray(qm_energies)
    mm -= mm.min(); qm -= qm.min()
    return {"rmse_kcal": float(np.sqrt(((mm - qm) ** 2).mean())),
            "barrier_error_kcal": float(abs(mm.max() - qm.max()))}
```

The torsion check is the single most valuable validation step for a ligand parameter set and is routinely skipped.

### Polarizable force fields

AMOEBA, CHARMM Drude and the polarizable OPLS variants add induced dipoles or Drude oscillators, so charge distribution responds to environment. They are 3–10× slower, harder to parameterize, and measurably better for ions, metal sites, cation–π interactions and anything where polarization matters. They are not the default and should be reached for when the physics requires them.

## Integration

Velocity Verlet, which is symplectic (it conserves a shadow Hamiltonian, so energy does not drift secularly) and time-reversible:

$$v(t + \tfrac{\Delta t}{2}) = v(t) + \frac{F(t)}{2m}\Delta t, \qquad r(t+\Delta t) = r(t) + v(t+\tfrac{\Delta t}{2})\Delta t, \qquad v(t+\Delta t) = v(t+\tfrac{\Delta t}{2}) + \frac{F(t+\Delta t)}{2m}\Delta t$$

The timestep is bounded by the fastest motion, which is X–H bond vibration at ~10 fs period, giving $\Delta t = 1$ fs. Standard accelerations:

- **Constrain X–H bonds** (SHAKE, RATTLE, LINCS, or SETTLE for water): $\Delta t = 2$ fs.
- **Hydrogen mass repartitioning**: move mass from heavy atoms to the hydrogens they bear, slowing hydrogen motion without changing the total mass or the equilibrium thermodynamics. $\Delta t = 4$ fs. Now standard and nearly free.
- **Multiple timestepping** (RESPA): evaluate expensive long-range forces less often.

## Thermostats and barostats

Sampling the canonical (NVT) or isothermal–isobaric (NPT) ensemble requires coupling to a bath, and the coupling choice determines whether the sampled distribution is the right one.

- **Berendsen thermostat**: rescales velocities toward the target. Does *not* sample the canonical ensemble, suppresses fluctuations, and causes the "flying ice cube" artefact in which kinetic energy drains into translation. Acceptable for equilibration, never for production. It remains in use through old input files.
- **Langevin / stochastic dynamics**: adds friction and noise, samples the canonical ensemble correctly, and is the robust default. The friction coefficient $\gamma$ trades thermostatting strength against perturbed dynamics; 1 ps⁻¹ is conventional, and kinetic quantities should be computed at low $\gamma$ or with NVE.
- **Nosé–Hoover (chains)**: deterministic, correct canonical ensemble, can be non-ergodic for small or stiff systems, which chains fix.
- **Monte Carlo barostat**: periodic volume-change moves accepted by Metropolis. Correct by construction and the best default. **Parrinello–Rahman** allows anisotropic box changes, needed for membranes and crystals. **Berendsen barostat** has the same defect as its thermostat.

## Long-range electrostatics and solvation

Coulomb interactions decay as $r^{-1}$ and cannot be truncated: cutting them produces artefacts in every charged system. **Particle mesh Ewald** splits the sum into a short-range real-space part and a long-range reciprocal-space part evaluated on an FFT grid, at $O(N \log N)$. PME requires periodic boundary conditions and a net-neutral system (a uniform neutralizing background otherwise, which introduces a known finite-size artefact in charge-changing free-energy calculations, Ch. 168).

Lennard-Jones is truncated with a long-range dispersion correction to the energy and pressure, or with LJ-PME where accuracy matters (membrane simulations particularly).

**Explicit solvent** — TIP3P, TIP4P-Ew, OPC, SPC/E — is the standard. The water model matters: TIP3P has too-fast diffusion and too-low viscosity, which inflates apparent dynamics; OPC reproduces bulk water properties substantially better and is the better choice with ff19SB.

**Implicit solvent** (Generalized Born, Poisson–Boltzmann) replaces water with a dielectric continuum, giving a 10–100× speedup. It omits water-mediated hydrogen bonds, hydrophobic effects are modelled by a surface-area term, and salt bridges are systematically over-stabilized. Adequate for coarse conformational sampling and for MMPBSA-style endpoint scoring (Ch. 168); inadequate for anything in which specific waters participate.

## A production protocol

```python
import openmm as mm
import openmm.app as app
from openmm import unit

def build_and_equilibrate(pdb_path, ff_files, out_prefix,
                          padding=1.0*unit.nanometer, ionic=0.15*unit.molar):
    pdb = app.PDBFile(pdb_path)
    ff = app.ForceField(*ff_files)                       # e.g. amber14/protein.ff14SB.xml
    model = app.Modeller(pdb.topology, pdb.positions)
    model.addHydrogens(ff, pH=7.4)                       # pH matters: His tautomers
    model.addSolvent(ff, model="tip3p", padding=padding,
                     ionicStrength=ionic, neutralize=True)

    system = ff.createSystem(
        model.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=1.0*unit.nanometer,
        constraints=app.HBonds,
        hydrogenMass=4*unit.amu,                         # HMR enables a 4 fs step
        rigidWater=True)
    system.addForce(mm.MonteCarloBarostat(1*unit.bar, 300*unit.kelvin, 25))

    integrator = mm.LangevinMiddleIntegrator(
        300*unit.kelvin, 1/unit.picosecond, 4*unit.femtoseconds)
    sim = app.Simulation(model.topology, system, integrator)
    sim.context.setPositions(model.positions)

    sim.minimizeEnergy(maxIterations=5000)

    # Restrained heating: release heavy-atom restraints gradually.
    restraint = mm.CustomExternalForce("k*periodicdistance(x,y,z,x0,y0,z0)^2")
    restraint.addGlobalParameter("k", 10.0*unit.kilocalories_per_mole/unit.angstrom**2)
    for p in ("x0", "y0", "z0"):
        restraint.addPerParticleParameter(p)
    for atom in model.topology.atoms():
        if atom.element.symbol != "H" and atom.residue.name not in ("HOH", "NA", "CL"):
            restraint.addParticle(atom.index, model.positions[atom.index])
    system.addForce(restraint)
    sim.context.reinitialize(preserveState=True)

    for k in (10.0, 5.0, 2.0, 1.0, 0.5, 0.0):
        sim.context.setParameter("k", k*unit.kilocalories_per_mole/unit.angstrom**2)
        sim.step(50_000)                                  # 200 ps per stage

    sim.reporters.append(app.DCDReporter(f"{out_prefix}.dcd", 25_000))
    sim.reporters.append(app.StateDataReporter(
        f"{out_prefix}.log", 25_000, step=True, potentialEnergy=True,
        temperature=True, density=True, speed=True))
    return sim
```

Minimization, restrained heating with gradual release, then unrestrained equilibration before any production data is collected. Skipping the restrained stages gives a trajectory whose first nanoseconds are a relaxation artefact, and those frames routinely appear in published analyses.

## The accuracy–cost frontier

| Method | Cost per atom-step | System size | Timescale | Accuracy |
|---|---|---|---|---|
| Coarse-grained (MARTINI) | $10^{-2}\times$ MM | $10^6$ beads | μs–ms | qualitative |
| Classical MM | 1 | $10^5$–$10^7$ atoms | μs (routine), ms (specialized hardware) | ~1 kcal/mol for parameterized chemistry, cannot react |
| Polarizable MM | 3–10× | $10^4$–$10^5$ | 100 ns–μs | better electrostatics |
| MLIP (Ch. 193) | $10^2$–$10^4\times$ | $10^3$–$10^6$ | ns–μs | near-DFT, reactive |
| Semi-empirical QM (GFN2-xTB) | $10^4$–$10^5\times$ | $10^2$–$10^3$ | ps | qualitative electronic structure |
| DFT (AIMD) | $10^6$–$10^8\times$ | $10^2$ | ps | the MLIP reference |
| QM/MM | mixed | QM region $10^1$–$10^2$ | ns | reactive in the QM region only |

Specialized hardware changes the picture at one point: Anton's purpose-built machines reach millisecond trajectories for single systems, which is how the folding and binding pathway studies that define the field were produced.

The practical reading: classical MD is the only method that reaches biologically relevant timescales for a solvated protein, its limitations are chemical (no bond breaking, fixed charges, fitted torsions), and the methods of Ch. 191 exist because even microsecond trajectories do not sample the events that matter.
