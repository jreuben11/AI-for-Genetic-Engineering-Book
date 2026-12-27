# Chapter 165 - Machine-Learning Scoring and Pose Prediction

- [Learned scoring functions](#learned-scoring-functions)
  - [Formulations](#formulations)
  - [The training-data problem](#the-training-data-problem)
- [Geometric deep learning for binding structure](#geometric-deep-learning-for-binding-structure)
  - [EquiBind](#equibind)
  - [DiffDock](#diffdock)
  - [Subsequent variants](#subsequent-variants)
- [The audits](#the-audits)
  - [PoseBusters](#posebusters)
  - [Fair-comparison studies](#fair-comparison-studies)
  - [Memorization](#memorization)
  - [Where AI genuinely wins](#where-ai-genuinely-wins)
- [What to use](#what-to-use)
- [Reading a pose-prediction claim](#reading-a-pose-prediction-claim)

Learned models replaced the hand-fitted terms of Ch. 164's scoring functions, and then replaced the search algorithm too. The reported results were large; the subsequent audits were larger. This chapter covers the architectures, the benchmarks that exposed their failure modes, and what survives.

## Learned scoring functions

### Formulations

**Grid/voxel CNNs.** Discretize the pocket into a 3D grid with channels for atom types, apply a 3D convolutional network. `gnina` (the successor to smina, itself a Vina fork) is the production example: a CNN rescorer trained on docked poses with both pose-classification and affinity-regression heads, used to rescore and optionally to drive minimization. Voxel grids are not rotation-invariant, so training requires rotation augmentation and inference requires averaging over rotations.

**Graph/geometric networks on the complex.** Build a graph over protein and ligand atoms within a cutoff, with edges typed by distance and interaction. Equivariant message passing follows Ch. 158 and Ch. 193. Examples span PotentialNet, GraphDTA-class models, and the current generation of interaction-aware networks.

**Interaction-fingerprint models.** Encode the pose as a structural interaction fingerprint (per-residue bit vector of contact types — hydrophobic, hydrogen bond donor/acceptor, ionic, aromatic, water-bridged) and learn on that. Interpretable, cheap, and surprisingly competitive, because it encodes exactly the features a medicinal chemist reads off a pose.

```python
# Protein-ligand interaction fingerprint with ProLIF (RDKit + MDAnalysis).
import prolif as plf
from rdkit import Chem

def interaction_fingerprint(protein_pdb: str, pose_sdf: str):
    prot = plf.Molecule(Chem.MolFromPDBFile(protein_pdb, removeHs=False))
    lig_iter = plf.sdf_supplier(pose_sdf)
    fp = plf.Fingerprint(["Hydrophobic", "HBDonor", "HBAcceptor", "Anionic",
                          "Cationic", "PiStacking", "CationPi", "XBDonor",
                          "MetalAcceptor"])
    fp.run_from_iterable(lig_iter, prot)
    return fp.to_dataframe()        # columns: (ligand, residue, interaction)
```

**Structure-free affinity models.** Predict affinity from sequence and SMILES alone with no structure (STORM, Savant). They perform competitively with structure-based models on standard affinity benchmarks, which is a finding about the benchmarks: if a model with no structural input matches one with structure, the benchmark is not testing structural reasoning.

### The training-data problem

Every learned scoring function is trained on PDBbind or a derivative: ~20,000 crystallographic complexes with associated affinities, of which the "refined set" (~5,000) and "core set" (~300, the CASF benchmark) are the curated subsets.

The defects are structural, not incidental:

- **Affinities are heterogeneous.** PDBbind mixes $K_d$, $K_i$ and IC₅₀ from different assays, labs and decades. The label noise is ~1 log unit, setting a hard ceiling.
- **Protein redundancy.** A handful of target families (HIV protease, carbonic anhydrase, trypsin, kinases) dominate. A random split puts the same protein on both sides.
- **The size shortcut.** Affinity correlates with ligand size in the dataset, so a model that counts heavy atoms achieves respectable $R^2$. Published ablations have shown networks trained on PDBbind whose predictions are nearly unchanged when the protein is removed entirely or scrambled — the model learned a ligand-only QSAR.
- **Systematic leakage across the standard splits.** A 2026 analysis identified and quantified systematic data leakage in protein–ligand affinity benchmarks and showed that corrected splits substantially reduce reported performance (bioRxiv 10.64898/2026.06.29.735309). MIRAGE (arXiv:2609.14491) measures interpolation and redundancy directly, and finds that co-folding affinity results reported as approaching FEP accuracy sit largely inside the interpolation regime. PLABench (Wang and Cheng, bioRxiv 10.64898/2026.09.17.752433) supplies the controlled measurement: with PDBbind v2020 refined as the training corpus (CASF and CSAR-HiQ overlaps removed) and a ChEMBL35 test set stripped of every ligand within ECFP4 Tanimoto 0.85 of training, the best of nine methods reaches Pearson $r = 0.392$ (Ch. 167).

The diagnostic every reader should demand, and every developer should run:

```python
def protein_ablation_check(model, complexes):
    """A scoring function that is insensitive to the protein is a ligand QSAR."""
    real = model.predict(complexes)
    scrambled = model.predict([c.with_protein(other.protein)
                               for c, other in zip(complexes, shuffled(complexes))])
    ligand_only = model.predict([c.without_protein() for c in complexes])
    return {"r_real_vs_scrambled": pearsonr(real, scrambled)[0],
            "r_real_vs_ligand_only": pearsonr(real, ligand_only)[0]}
```

High correlation under scrambling means the protein is decorative.

## Geometric deep learning for binding structure

### EquiBind

EquiBind (2022) was the first to pose docking as direct regression: an SE(3)-equivariant network predicts the ligand's bound coordinates in one shot, with no search. It is extremely fast — milliseconds per complex against seconds to minutes for search-based docking — and its reported top-1 accuracy appeared competitive with Vina and Glide.

The regression formulation has a structural problem. The conditional distribution of poses is multimodal; regression to a single output under an $L_2$ loss returns a conditional mean, which for a multimodal target is a geometry that is not any of the modes. In practice EquiBind returns distorted ligands.

### DiffDock

DiffDock reframes docking as generative modelling over the pose manifold: a diffusion process on the product space of ligand translation $\mathbb{R}^3$, rotation $SO(3)$ and torsion angles $\mathbb{T}^m$ — the same decomposition as torsional diffusion (Ch. 160), plus rigid-body degrees of freedom. The score model is an SE(3)-equivariant network; a separate confidence model ranks the sampled poses. Sampling returns a distribution, which respects the multimodality, and the top-1-of-40 result on PDBBind was reported at 38% within 2 Å against ~23% for Vina on the same set.

This is the architecture the field converged on, and it was also the one the audits hit hardest.

### Subsequent variants

DeltaDock separates pocket identification from pose refinement; BridgeDock uses a diffusion bridge from a co-folding prior; harmonic torsional diffusion replaces generic Euclidean torsion heads with periodic ones; curriculum learning addresses flexible (apo-structure) docking; reinforcement learning is used to teach physical validity to the sampler (Ch. 178's analogue for docking, bioRxiv 10.64898/2026.03.25.714128); DiffDock-Glide and similar hybrids use the generative model to propose and a physics function to score, which is the pattern that works.

## The audits

### PoseBusters

Buttenschoen, Morris and Deane (2023) constructed a test set of complexes released after the models' training cut-offs and applied a battery of physical-validity checks (listed in Ch. 164). Findings, which reset the field's expectations:

- Deep-learning docking methods produced **physically invalid poses** at high rates — broken bond geometry, internal clashes, non-planar aromatic rings, steric overlap with the protein.
- When accuracy was conditioned on validity (correct *and* physically plausible), classical docking outperformed the learned methods.
- The learned methods **did not generalize to novel protein sequences**: performance on proteins dissimilar to training targets collapsed.

The paper's title states the conclusion directly, and the PoseBusters suite became the standard gate: a pose-prediction result reported without PB-validity is no longer publishable as state of the art.

### Fair-comparison studies

A separate line examined whether the comparisons themselves were fair. Deep-learning docking methods were benchmarked against conventional workflows under matched preparation and matched knowledge of the binding site (arXiv:2412.02889, from Optibrium and Relay), finding that much of DiffDock's reported margin over conventional docking disappeared when the conventional workflow was given the same information and run competently. A related assessment (arXiv:2405.14108) reached compatible conclusions across methods and settings.

The mechanism is mundane: published comparisons often ran Vina or Glide with default parameters, a single pose, no site restriction, or an unprepared receptor, against a learned method given a curated pocket.

### Memorization

Co-folding and ML docking success tracks structural similarity to training complexes. Adversarial tests make this vivid: mutating binding-site residues to fill the pocket — so that the ligand physically cannot bind — still produces confident poses from co-folding models. The models have learned a mapping from sequence-and-ligand to a plausible complex, not a physical interaction.

### Where AI genuinely wins

The picture is not uniformly negative. PoseX (arXiv:2505.01700) evaluated **cross-docking** — the practically relevant scenario in which the receptor structure came from a different ligand — and found AI approaches outperforming physics-based ones there, in contrast to the self-docking setting where classical docking holds up. This is the expected place for learned methods to win, because cross-docking requires receptor reorganization that rigid docking cannot do.

Benchmarking on drug-design-relevant data rather than PDBBind (Bento, bioRxiv 10.64898/2025.12.30.696741) and the consensus-rescoring study on LIT-PCBA (arXiv:2605.01681) both find practical utility that is real but much smaller than headline numbers suggest, and strongly dependent on the comparison protocol.

## What to use

**For pose prediction with a good receptor structure and a ligand resembling known chemotypes**: classical docking with a validated protocol (Ch. 164), rescored with `gnina` or a consensus. This is the highest-accuracy, most predictable option.

**For cross-docking or apo receptors**: a learned method or co-folding (Ch. 166), with mandatory validity filtering and physics-based refinement of the surviving poses.

**For hit-list rescoring**: consensus of a physics score and a learned score, which is justified because their errors are substantially independent — a point the Mac1 prospective study makes explicitly (Ch. 167).

**For affinity regression**: nothing in this chapter. See Ch. 167 for what the evidence supports and Ch. 168 for the method that works when accuracy matters more than throughput.

A mandatory post-process regardless of method — relax the pose in the pocket with a force field or an ML potential, so that bond geometry and clashes are repaired before the pose is scored or shown to a chemist:

```python
from rdkit import Chem
from rdkit.Chem import AllChem

def relax_in_pocket(pose_sdf: str, pocket_pdb: str, out_sdf: str,
                    pocket_radius: float = 8.0, max_iters: int = 500):
    """Constrained MMFF minimization of the ligand inside a frozen pocket."""
    lig = Chem.MolFromMolFile(pose_sdf, removeHs=False)
    poc = Chem.MolFromPDBFile(pocket_pdb, removeHs=False, sanitize=False)
    combo = Chem.CombineMols(poc, lig)
    Chem.SanitizeMol(combo, Chem.SanitizeFlags.SANITIZE_SETAROMATICITY |
                            Chem.SanitizeFlags.SANITIZE_ADJUSTHS)
    mp = AllChem.MMFFGetMoleculeProperties(combo)
    ff = AllChem.MMFFGetMoleculeForceField(combo, mp, ignoreInterfragInteractions=False)
    for i in range(poc.GetNumAtoms()):          # freeze every protein atom
        ff.AddFixedPoint(i)
    ff.Minimize(maxIts=max_iters)
    frag = Chem.GetMolFrags(combo, asMols=True, sanitizeFrags=False)[-1]
    Chem.MolToMolFile(frag, out_sdf)
    return ff.CalcEnergy()
```

For production, replace MMFF with OpenMM plus a GAFF2/OpenFF ligand parameterization and restrained protein heavy atoms; MMFF on a PDB-derived pocket is adequate for clash repair and not for energetics.

## Reading a pose-prediction claim

1. **Is the test set post-cut-off?** Any complex in the PDB before the training cut-off may be memorized. Report the cut-off date and the test-set release dates.
2. **Is PoseBusters validity reported, and is accuracy conditioned on it?** "38% within 2 Å" and "38% within 2 Å and PB-valid" are different numbers, sometimes by half.
3. **What did the baseline get, and how was it run?** Baseline preparation, pocket definition, exhaustiveness, number of poses, and whether the baseline had the same site information.
4. **Self-docking or cross-docking?** They have different answers and the practical case is cross-docking.
5. **Protein-similarity stratification.** Performance on targets with < 30% sequence identity to anything in training is the number that matters for a new target.
6. **Protein-ablation check** for any affinity head.
7. **Decoy construction** for any screening claim: DUD-E numbers are not comparable with LIT-PCBA numbers.

The field's trajectory on this is instructive. A method was reported to beat classical docking by a wide margin; the margin was shown to depend on physically invalid poses, a weak baseline, and memorization of training complexes; the subsequent generation was built with validity constraints and post-cut-off evaluation; and the honest current position is that learned pose prediction is competitive with, and in cross-docking better than, classical docking, while learned *scoring* has not displaced physics for anything requiring quantitative accuracy.
