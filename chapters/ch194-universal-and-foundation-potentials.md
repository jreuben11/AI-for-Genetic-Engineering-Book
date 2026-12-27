# Chapter 194 - Universal and Foundation Potentials

- [The models](#the-models)
- [Multiple levels of theory in one model](#multiple-levels-of-theory-in-one-model)
- [Capacity without inference cost](#capacity-without-inference-cost)
- [Fine-tuning](#fine-tuning)
- [Beyond the energy](#beyond-the-energy)
- [What to check before trusting one](#what-to-check-before-trusting-one)

A system-specific MLIP (Ch. 193) needs a bespoke dataset: hundreds to thousands of reference calculations on configurations resembling the intended simulation. A foundation potential is trained once on a large, chemically broad dataset and applied to arbitrary compositions without new reference data. The change is practical rather than conceptual — the architectures are those of Ch. 193 — but it moves the bottleneck from data generation to knowing when the model is out of its depth (Ch. 195).

## The models

| Model | Training data / reference level | Scope |
|---|---|---|
| MACE-MP-0 (Batatia et al. 2024, arXiv:2401.00096) | MPtrj, PBE / PBE+U (VASP) | inorganic materials, the ~89 elements of MPtrj |
| MACE-OFF (Kovács et al., arXiv:2312.15211) | SPICE subset, ωB97M-D3(BJ)/def2-TZVPPD | organic molecules over H, C, N, O, F, P, S, Cl, Br, I; S/M/L sizes |
| GRACE (Bochkarev, Lysogorskiy and Drautz, arXiv:2508.17936) | MPtrj, sAlex, OMat24 | materials; graph ACE, linear and nonlinear variants |
| UMA (Wood et al., arXiv:2506.23971) | ~500M structures / >30B atoms across five datasets, five DFT settings | materials, molecules, catalysis, molecular crystals, MOFs |
| PET-MAD (Mazitov et al., arXiv:2503.14118) | MAD dataset, PBEsol | deliberately diverse: molecules, surfaces, amorphous phases, defects |
| NEP89 (arXiv:2504.21286) | broad, 89 elements | throughput-oriented; descriptor-based, for large-scale MD |
| DPA4 (arXiv:2606.02419) | multi-domain | materials and molecules; SO(2) equivariant convolution |
| ORB, eSEN, SevenNet, MatterSim | MPtrj / OMat24 variants | materials; several trade conservativity for speed |

The common structure is a published checkpoint, an ASE calculator interface, and a LAMMPS or OpenMM binding. Matbench Discovery is the leaderboard for the materials models, ranking by F1 on predicting thermodynamic stability of unseen compounds plus separate phonon and elastic metrics; the headline ranking is a weak predictor of simulation behaviour, which is the subject of Ch. 195.

```python
from mace.calculators import mace_off, mace_mp
from ase.io import read
from ase.optimize import LBFGS

atoms = read("ligand.xyz")
# Pick the model by chemistry, not by recency: MACE-OFF is trained at a molecular
# level of theory, MACE-MP-0 at a materials one, and their energies are not
# comparable (Ch. 192 section 5).
atoms.calc = mace_off(model="medium", default_dtype="float64", device="cuda")
LBFGS(atoms).run(fmax=0.01)
print(atoms.get_potential_energy())          # eV, at the wB97M-D3(BJ) reference
```

## Multiple levels of theory in one model

The datasets in the table above were computed at incompatible levels: PBE+U for MPtrj, RPBE for OC20, ωB97M-V for OMol25, PBE+D3 for the crystal and MOF sets. Naively concatenating them injects a systematic offset the model absorbs as spurious geometry dependence (Ch. 192). UMA handles this by taking the DFT task as a model input alongside total charge and spin multiplicity, embedding it, and adding it to the degree-0 channels of every layer — so the model learns five related surfaces with shared representation rather than one averaged surface. Energies are referenced through a heat-of-formation scheme that brings the levels onto a comparable baseline.

The practical consequence: a prediction from such a model is only meaningful once the task label is set correctly, and energies obtained under different task labels cannot be subtracted. The same holds across models — a MACE-OFF energy and a MACE-MP-0 energy for the same geometry differ by far more than their respective errors.

Charge and spin as explicit inputs matter for anything ionic or open-shell, and they are also a documented generalization limit: UMA reports degraded behaviour for charges and spin states absent from training.

## Capacity without inference cost

Scaling laws for MLIPs follow the log-linear form familiar from language and vision within the ranges tested, and UMA's analysis puts the compute-optimal dense model at roughly 700M parameters for an $O(10^{22})$ FLOP budget, with training held to two or three epochs because longer training overfits. But MD needs $10^6$–$10^9$ force evaluations, so parameter count is paid millions of times over; a model that is 10× more accurate and 10× slower is usually worse.

**Mixture of linear experts (MoLE)** is UMA's answer. Instead of sparse nonlinear experts, it takes a weighted sum of *linear* experts, $y = \sum_k \alpha_k (W_k x)$, with the mixing weights $\alpha_k$ determined only by time-invariant global information — composition, charge, spin, task. Three properties follow: linearity preserves rotational equivariance inside the equivariant convolution; the energy surface varies smoothly across tasks rather than discontinuously; and because the $\alpha_k$ do not change during a trajectory, the merged weights $W^* = \sum_k \alpha_k W_k$ can be precomputed once per system, making inference cost that of a dense model of the *active* size. UMA-M carries 1.4 billion total parameters with about 50 million active per structure. The measured benefit is roughly the accuracy of a dense model 2.5× larger, narrowing at very large sizes, and the gain transfers across backbones (eSEN and EquiformerV2).

Throughput is the number to compare, not parameters: UMA-S runs 1,000 atoms at 16 steps per second — about 1.4 ns per day — and fits 100,000-plus atoms on one 80 GB GPU.

The inference bottleneck has attracted its own literature: TurboMACE (arXiv:2612.15932) reduces memory and time for MACE kernels, architecture-preserving inference optimizes equivariant foundation models without retraining (arXiv:2610.01036), and ILMlip (arXiv:2611.33538) targets the accuracy/cost frontier directly, observing that the Matbench Discovery leader is also among the most expensive to run. For domain-decomposed MD across many GPUs, the deep globally coupled architectures fit the classical spatial decomposition poorly (arXiv:2611.03892), which is the structural argument for strictly local models such as Allegro (Ch. 193).

## Fine-tuning

Zero-shot accuracy is rarely sufficient for a quantitative observable, and fine-tuning on a few hundred system-specific calculations is the standard remedy. A systematic study on MACE (arXiv:2606.12704) found that the choice among fine-tuning strategies matters less than one preliminary step.

**Isolated-atom energies dominate.** If the per-element references $E_0$ are obtained by averaging or linear regression over the new dataset rather than computed at the target level, force RMSE is 2–3× worse and dynamics fails within 50 ps at 100 K. Model-aware reestimation of $E_0$ cut the mean absolute error in the references from 3.13 eV to 0.33 eV on SPICE. This is the first thing to check when a fine-tune behaves badly.

**Strategy, given correct references.** Naive fine-tuning — continue training the whole model on the new data — gives the best in-distribution accuracy. It also erodes what the model knew: the repulsive wall degrades and holes open in the surface, both invisible to held-out metrics and fatal in a hot trajectory. **Multihead replay**, which interleaves a sample of the original pretraining data under a separate output head, preserves the repulsive wall and prevents those holes, at 3–15× the training cost. The choice is between best in-distribution numbers and a model that survives a long simulation.

Two further findings from the same study: weight decay must be set to zero, because the usual value pulls the fine-tuned weights away from the pretrained solution; and LoRA on an MLIP acts as capacity control — a regularizer that limits how far the model can move — rather than as parameter-efficient training in the language-model sense.

**Frozen transfer.** Pretrained internal representations can be used as features for downstream regression without updating the backbone. Studies of what those embeddings encode (arXiv:2611.21116, on ORB-v3 and UMA-S; arXiv:2612.21444) find substantial decodable physical and chemical information, which is what makes frozen-embedding transfer competitive in the small-data regime, and is also the right default when the downstream dataset is too small to fine-tune safely.

```python
# Multihead-replay fine-tuning with mace-torch. Recomputing E0 at the target level
# is the step that decides whether this works.
# $ mace_run_train \
#     --name=ft_system \
#     --foundation_model=medium \
#     --train_file=system.xyz \
#     --E0s="average"            # <-- do NOT do this
#
# Instead: compute isolated-atom energies at the model's own reference level.
import json
from pyscf import gto, dft

SPIN = {1: 1, 6: 2, 7: 3, 8: 2}        # unpaired electrons in the atomic ground state

def isolated_atom_energies(elements, xc="wb97m_v", basis="def2-tzvppd"):
    """E0 per element, in eV, at the target level of theory and correct spin state."""
    ha_to_ev = 27.211386245988
    e0 = {}
    for z, sym in elements.items():
        mol = gto.M(atom=f"{sym} 0 0 0", basis=basis, spin=SPIN[z], verbose=0)
        mf = dft.UKS(mol)
        mf.xc = xc
        e0[z] = mf.kernel() * ha_to_ev
    return e0

E0S = isolated_atom_energies({1: "H", 6: "C", 7: "N", 8: "O"})
# $ mace_run_train \
#     --name=ft_system --foundation_model=medium \
#     --train_file=system.xyz --valid_fraction=0.1 \
#     --E0s="$(python -c 'print(json.dumps(E0S))')" \
#     --multiheads_finetuning=True --weight_decay=0.0 \
#     --lr=0.001 --forces_weight=100 --energy_weight=1 \
#     --max_num_epochs=100 --default_dtype=float64
```

The `E0s` values must come from single-point calculations of the isolated atoms at the model's own level of theory, in the correct spin state — not from a table, and not from the fit.

## Beyond the energy

The local decomposition of Ch. 193 omits long-range electrostatics by construction, and several lines of work add it back.

**Learned charges with explicit Coulomb.** Predict per-atom charges or Born effective charges equivariantly and evaluate the Coulomb sum (or Ewald/PME) outside the cutoff. GRACE augmented with learned Born effective charges (arXiv:2612.36891) is a current instance; the general pattern is a short-range learned term plus a physically explicit long-range term, which is also how dispersion is handled.

**Polarizable electrostatics** goes further, making the charges respond to the field, which is what charge transfer across a long distance requires. Charge-conditioned architectures (EquiFiLM, arXiv:2607.05559) address the related problem that foundation models assume a neutral ground state.

**Property-specific foundation models.** The same equivariant machinery predicts tensorial properties directly: dipole moments (an $l=1$ output) and anisotropic polarizabilities (an $l=2$ output) give infrared and Raman spectra from a trajectory without finite differences, which is the MACE-MDP line of work. Dielectric response, NMR shieldings, and Born charges follow the same pattern — the output head's degree is set by the property's rank.

**Solvation.** Universal potentials trained at a higher reference level for liquid-phase chemistry (arXiv:2612.26332, r²SCAN) target the conformational sampling, ion–dispersion balance, and bond-breaking that solution chemistry needs and that PBE-level training does not deliver. Hydration free energies and crystalline solubility for drug-like molecules have been computed end to end with MACE (arXiv:2611.33408), which is the clearest demonstration so far that these models reach pharmaceutically relevant observables.

## What to check before trusting one

The diatomic problem is the canonical illustration: UMA versions 1 and 1.1 produced qualitatively unphysical diatomic potential-energy curves, and the released 1.2 fixed this only after diatomic configurations were explicitly added to training. Nothing in a benchmark leaderboard revealed it, and the same failure mode affects every model whose training set contains only near-equilibrium condensed-phase geometries.

Before a foundation potential is used for anything quantitative:

1. **Match the level of theory to the question** (Ch. 192). A PBE-trained model cannot give a conformer energy to 0.3 kcal mol⁻¹, however good its force RMSE.
2. **Confirm conservativity.** Several fast models predict forces directly. The consequences are documented (Bigi et al., arXiv:2412.11569): non-conservative force fields break energy conservation and corrupt observables that depend on it, while showing competitive force errors. UMA's own recipe pre-trains with direct forces for speed and then fine-tunes to conservative forces and stresses by autodifferentiation precisely to avoid this.
3. **Scan the pair curves** for every element pair in the system, including compression well inside equilibrium.
4. **Reproduce one known observable** of the target system — a lattice constant, a density, a phonon spectrum, a torsion barrier.
5. **Run longer and hotter than production** and watch the total energy.
6. **Decide whether to fine-tune** on a few hundred calculations, and if so, recompute $E_0$.
