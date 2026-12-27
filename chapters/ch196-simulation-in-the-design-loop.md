# Chapter 196 - Simulation in the Design Loop

Generative models (Ch. 173–181, and Part XVI for proteins) propose; something has to dispose. Simulation is the only oracle in the loop that is grounded in physics rather than in a correlation learned from the same literature the generator was trained on, which makes it the natural filter — and its cost per candidate determines where in the funnel it can sit.

## 1. Where simulation fits

| Stage | Candidates | Budget per candidate | Method |
|---|---|---|---|
| Generation | $10^5$–$10^9$ | milliseconds | learned scores, docking (Ch. 164) |
| Geometric triage | $10^3$–$10^5$ | seconds | strain and geometry audit (Ch. 178), foundation-potential minimization |
| Ensemble filter | $10^2$–$10^3$ | GPU-hours | short replicate MD |
| Quantitative ranking | $10$–$10^2$ | GPU-days | FEP (Ch. 168), enhanced sampling (Ch. 191) |
| Mechanism | $1$–$10$ | GPU-weeks | reactive ML potential, QM/MM |

A filter that is 10× more expensive and removes the same candidates as a cheaper one is worthless, so the question for each stage is what it rejects that the stage above does not.

## 2. MD as a filter on designed proteins

A design model outputs one structure; a protein is an ensemble. Short MD tests whether the designed structure is a free-energy minimum rather than a plausible-looking single frame, and it rejects designs that unfold, that have a core packing defect, or whose designed loop is in fact disordered.

What to measure, and what each catches:

- **Cα RMSD from the design model** over replicate trajectories. A drift beyond 2–3 Å for a small single-domain design means the model's structure is not the ensemble's centre. This is the single most informative number.
- **Per-residue RMSF**, which localizes the problem to a segment rather than reporting a global failure.
- **Secondary-structure retention** per designed element.
- **Radius of gyration and buried surface**, catching slow expansion that RMSD alone can miss.
- **Interface persistence** for a designed binder: contact maps and buried surface across the trajectory, rather than at frame zero.

Replicates matter more than length: three to five independent 100 ns trajectories from different velocity seeds distinguish designs better than one 500 ns trajectory, because a single trajectory's failure or survival is partly luck.

```python
import numpy as np
import mdtraj as md

def design_md_filter(traj_paths, topology, design_pdb,
                     rmsd_cut=3.0, rmsf_cut=4.0, ss_cut=0.75, equil_ns=20):
    """Triage designed structures from replicate MD. Returns per-replicate metrics
    and a verdict. Distances in angstroms."""
    ref = md.load(design_pdb)
    ca = ref.topology.select("name CA")
    ss_ref = md.compute_dssp(ref, simplified=True)[0]
    structured = np.isin(ss_ref, ["H", "E"])
    results = []
    for p in traj_paths:
        t = md.load(p, top=topology)
        skip = int(equil_ns * 1000 / (t.timestep or 1.0))   # drop equilibration
        t = t[skip:] if skip < len(t) else t[len(t) // 2:]
        t.superpose(ref, atom_indices=ca)
        rmsd = md.rmsd(t, ref, atom_indices=ca) * 10.0
        rmsf = md.rmsf(t, t, atom_indices=ca) * 10.0
        ss = md.compute_dssp(t, simplified=True)
        retained = (ss[:, structured] == ss_ref[structured]).mean()
        results.append({
            "rmsd_mean": float(rmsd.mean()),
            "rmsd_max": float(rmsd.max()),
            "rmsf_max": float(rmsf.max()),
            "rmsf_worst_residue": int(np.argmax(rmsf)),
            "ss_retained": float(retained),
            "rg_drift": float(md.compute_rg(t)[-1] - md.compute_rg(t)[0]) * 10.0,
        })
    passes = sum(
        r["rmsd_mean"] < rmsd_cut and r["rmsf_max"] < rmsf_cut
        and r["ss_retained"] > ss_cut for r in results
    )
    return {"replicates": results, "n_pass": passes, "n_total": len(results),
            "verdict": "pass" if passes >= (len(results) + 1) // 2 else "fail"}
```

Two limits. MD filters *stability*, not function: a design can be perfectly stable and bind nothing. And the force field is the usual one (Ch. 190), so a design dominated by unusual chemistry — non-canonical residues, metals, extreme charge — is being judged by parameters that may not cover it.

Design against a *target ensemble* rather than a single structure is the deeper fix. Ensemble-IF (arXiv:2612.08313) conditions inverse folding on target conformational populations, which matters for antibodies and GPCRs where the functional object is a population; and conformational landscapes themselves can now be design targets, as in computational design of metamorphic proteins that switch between folds (bioRxiv 10.64898/2026.10.13.758820).

Because MD is expensive even as a filter, learned surrogates for the dynamics are being built: ProtWorld (arXiv:2612.18259) is an action-conditioned world model of protein MD aimed at the metastable-state transitions that femtosecond integration reaches only at great cost, and learned solvation models now replace the generalized-Born approximation with a trained Poisson–Boltzmann surrogate usable inside MD (arXiv:2612.14467).

## 3. Ligands: strain, pose, and residence

For small molecules the cheapest meaningful physics is strain (Ch. 178 §2), and foundation potentials have made it accurate: UMA-M reports ligand-strain errors approaching the DFT reference (Ch. 194), which is enough to reject a generated pose whose internal energy is implausible without running any dynamics.

Above that, short MD of the complex tests pose stability — whether the docked or co-folded pose (Ch. 165, Ch. 166) survives solvation and thermal motion, measured as ligand RMSD from the docked pose and persistence of the key contacts. This rejects poses that score well and are not minima, which is a large fraction of them.

Residence time and unbinding paths need rare-event machinery (Ch. 191 §8): weighted ensemble or infrequent metadynamics for rates, τ-RAMD for ranking. Enumerating transport pathways through a protein, rather than assuming a single channel, is itself a design-relevant question and is now addressed with dedicated tooling (bioRxiv 10.64898/2026.10.07.757317).

End-to-end thermodynamic observables are reachable: hydration free energies and crystalline solubility for drug-like molecules have been computed with MACE (arXiv:2611.33408), putting a learned potential directly on a property that formulation chemistry acts on.

## 4. Reactive ML potentials and enzyme mechanism

Catalysis requires bond breaking, which classical force fields cannot represent, so this was QM/MM territory: a small quantum region, a classical remainder, and a boundary — each a modelling choice requiring expert judgement, with results sensitive to the quantum region's size and to whether solvent molecules are included in it, and trajectories limited to picoseconds.

A foundation potential trained at a high molecular level of theory removes the partition. Gao, Shayesteh Zadeh et al. (arXiv:2609.09293) applied eSEN-omol — the UMA base model, trained on OMol25 at ωB97M-V/def2-TZVPD — to complete enzymes in explicit solvent, up to 54,000 atoms, with no system-specific parameterization, at roughly 1000× the speed of typical QM/MM and about 1.0 µs of aggregate sampling on 8–32 H200 GPUs.

The validation chain is the part worth copying. Forces on chorismate-mutase active-site clusters of about 350 atoms matched the reference DFT with $R^2 = 0.9998$ and MAE 0.006 eV Å⁻¹; unbiased multi-nanosecond simulations of three full enzymes stayed folded at Cα RMSD below 2 Å; and the implicitly encoded long-range electrostatics were checked by reproducing an NMR structure for a highly charged peptide, dipole correlations in bulk water against Ewald-summed models, and the NaCl potential of mean force in water and hexane, recovering a hexane dielectric constant of 1.87 ± 0.17.

Coupled to off-the-shelf enhanced sampling (Ch. 191), the results on three reaction classes:

- **Chorismate mutase, Claisen rearrangement.** Gas-phase barrier 169.0 kJ mol⁻¹ against 169.8 from QM. In water, $\Delta G^\ddagger = 119.81 \pm 6.24$ kJ mol⁻¹ against an experimental 102.55; in the enzyme, $75.21 \pm 2.72$ against 64.43. Rate constants from OPES flooding gave an enzymatic acceleration of $3.2\times10^7$, consistent with the experimental $10^6$–$10^7$.
- **PETase, ester hydrolysis.** Acylation rate-limiting at $79.03 \pm 4.2$ kJ mol⁻¹ against $75.19 \pm 0.4$ implied by the experimental $k_{\text{cat}}$, deacylation at $60.72 \pm 3.0$. Both half-reactions proceeded through two steps with enzyme-stabilized tetrahedral intermediates, agreeing with the higher-level QM/MM studies and against those that found a concerted step.
- **Nucleoside diphosphate kinase, phosphoryl transfer.** A two-step path — proton transfer from doubly protonated His122 at $27.49 \pm 1.05$ kJ mol⁻¹, then rate-limiting $\mathrm{S_N}2$-like phosphoryl transfer at $73.05 \pm 1.86$ — rather than the previously hypothesized concerted mechanism, whose transition state sat near 100 kJ mol⁻¹. Against the experimental $k_{\text{cat}}$-implied 55.6 kJ mol⁻¹ this is about a fivefold reduction in deviation from a previous AM1 cluster model's 148.4. The Mg²⁺ adopted octahedral hexacoordination spontaneously, with no ion-specific empirical correction.

Read the numbers carefully: absolute barriers run roughly 10–17 kJ mol⁻¹ above experiment in every case, which is a factor of 50–1000 in rate. What transfers is the *relative* barrier — the enzyme's 45 kJ mol⁻¹ reduction over water, the ordering of acylation against deacylation, the discrimination of a two-step mechanism from a concerted one. That is the right use: mechanism and ranking, not absolute $k_{\text{cat}}$.

The authors' own limits are the limits of Ch. 194 and Ch. 195 restated in a biological setting. The model inherits its reference functional's systematic error; it is untested where significant charge transfer or multiple spin states matter; long-range electrostatics and induced polarization are implicit and therefore not adjustable; and it is still far slower than a classical force field, so enhanced sampling remains mandatory.

Narrower routes exist and remain useful. ML potentials with explicit electrostatic embedding reproduce Kemp eliminase reactivity (bioRxiv 10.64898/2026.09.14.751485), the benchmark reaction for de novo enzyme design, and high-throughput physics-based enzyme engineering (bioRxiv 10.64898/2026.09.15.751901) targets the accuracy–cost trade-off that has kept physically grounded rational design out of screening-scale campaigns.

## 5. Simulation as a generative oracle

Three ways to put physics into the generator rather than after it:

**Rejection and reranking.** Generate, filter by simulation, keep what survives. Trivially correct, wastes everything rejected, and is the default.

**Active learning.** Use simulation on an informative subset to train a cheap surrogate, then generate against the surrogate and simulate again — the loop of Ch. 163 and Ch. 169 with a physics oracle in place of a docking score. Cost is dominated by how few simulations the surrogate needs, which is where uncertainty estimates (Ch. 195 §6) pay for themselves.

**Differentiable simulation.** Backpropagate through the trajectory to the design parameters. Correct in principle and unstable in practice: gradients through a chaotic dynamical system diverge with trajectory length, so the usable forms either truncate the window, differentiate a free-energy estimator rather than the trajectory, or use reweighting so that one ensemble serves many parameter values.

**Direct co-design** couples the generative model and the simulation in one loop rather than alternating (arXiv:2612.16718), and reaction-grounded enzyme co-design conditions all-atom generation on catalytic specifications derived from the reaction itself (R2E, arXiv:2612.23698), which is the structural form of the same idea: put the physics in the conditioning rather than in a downstream filter. Generative models of the reaction process, including transition states (ZymPro, arXiv:2612.34323), move the target from a structure to a mechanism.

A related line learns kinetics rather than thermodynamics from MD: the committor — the probability of reaching products before reactants — is the exact reaction coordinate, and learning it from trajectory data (arXiv:2609.17736) gives a mechanistic quantity that a static score cannot.

## 6. Failure modes of a simulation filter

- **Trusting absolute numbers.** Barriers, binding free energies, and solubilities carry systematic error from the force field or reference functional. Rank, differentiate, compare to a control in the same series.
- **Insufficient sampling presented as a result.** A 10 ns trajectory that stays folded says the design did not unfold in 10 ns. Replicates and a convergence check (Ch. 191 §7) are the difference between evidence and anecdote.
- **The force field outside its domain.** A non-canonical residue, a metal centre, an unusual protonation state — check parameters before interpreting the trajectory (Ch. 190 §2), and check the potential before interpreting a learned one (Ch. 195 §7).
- **Filtering on what the generator already optimized.** If the generator was trained with a strain or clash term, a strain filter removes nothing. The filter must be orthogonal to the generator's objective or it only measures the generator's compliance with itself.
- **Protonation states.** Set by a predictor at pH 7 by default, wrong often enough to matter, and determinative for a mechanism. A catalytic histidine's tautomer changes the answer.
- **Survivorship in the evaluation.** Reporting metrics only on the designs that passed makes every filter look good. Report the pass rate and what was rejected (Ch. 181).
