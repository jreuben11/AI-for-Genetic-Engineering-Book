# Chapter 178 - The Physical Validity Problem

- [What PoseCheck measured](#what-posecheck-measured)
  - [Agreement with docking](#agreement-with-docking)
  - [Hydrogen bonds](#hydrogen-bonds)
  - [Steric clashes](#steric-clashes)
  - [Strain energy](#strain-energy)
- [Why diffusion models produce bad geometry](#why-diffusion-models-produce-bad-geometry)
- [The fixes, and whether they worked](#the-fixes-and-whether-they-worked)
- [Physics-based refinement as mandatory post-processing](#physics-based-refinement-as-mandatory-post-processing)
- [The evaluation protocol for 3D generation](#the-evaluation-protocol-for-3d-generation)
- [The general lesson](#the-general-lesson)

A generated 3D molecule must be a molecule that can exist in that geometry. The first three generations of structure-based generative models produced geometries that could not, and the field did not notice for several years because the standard evaluation discarded the generated pose and redocked it before measuring anything. PoseCheck removed that cover, and its findings reorganized the subfield.

## What PoseCheck measured

Harris et al. (arXiv:2308.07413, Cambridge) evaluated five structure-based generative models — LiGAN, 3DSBDD, Pocket2Mol, TargetDiff and DiffSBDD — all trained on CrossDocked2020 with the Pocket2Mol 30%-sequence-identity split, 100 test targets, 100 molecules sampled per target. Four measurements, each on generated poses and on the same molecules after redocking with QuickVina2.

### Agreement with docking

Median RMSD between the generated pose and the redocked pose:

| Method | Median RMSD (Å) |
|---|---|
| Pocket2Mol | 2.57 |
| 3DSBDD | 2.83 |
| DiffSBDD | 2.83 (σ 1.54) |
| TargetDiff | 3.19 |
| LiGAN | 3.27 |
| CrossDocked test set, redocked | 3.07 |

No method achieved a median below 2 Å. A carbon–carbon bond is 1.54 Å, so a 2.8 Å median displacement is a different pose, and flips of the whole molecule on redocking were not uncommon. The CrossDocked reference's own 3.07 Å is a necessary caveat — it indicates either dataset quality problems or a docking-program mismatch (CrossDocked used smina, the ML community uses QuickVina2) — and is the reason this particular metric is the weakest of the four.

### Hydrogen bonds

The clearest result. In the CrossDocked reference, the modal number of hydrogen-bond acceptors and donors is 1, with means of 2.23 and 1.66. In generated poses, across all models and both before and after redocking, **the modal count is 0** — means of 0.68–1.73 for acceptors and 0.39–0.85 for donors. The best model was 0.50 acceptors and 0.81 donors below the baseline.

Van der Waals and hydrophobic contact counts were close to baseline. So the models learned to fill the pocket with atoms and did not learn to make the directional, geometrically demanding interactions that actually confer affinity and selectivity. Redocking did not fix this, which means the generated interactions were not near-misses — they were absent.

### Steric clashes

With a generous 0.5 Å tolerance on the van der Waals sum:

| Method | Mean clashes, generated | After redocking |
|---|---|---|
| CrossDocked reference | 4.59 (upper quartile 6, max 17) | — |
| LiGAN | 3.40 | — |
| 3DSBDD | 3.79 | — |
| Pocket2Mol | 5.62 | 2.98 |
| TargetDiff | 9.08 (worst case 264) | 5.79 |
| DiffSBDD | 15.33 (upper quartile 18) | 3.61 |

The diffusion models — the ones reported as state of the art on mean docking score — were the worst. The models that constrain placement explicitly did best: 3DSBDD places atoms in a discretized voxel grid, LiGAN applies an explicit clash loss.

### Strain energy

UFF energy of the generated conformer minus the relaxed conformer, median over the sample:

| Method | Median strain (kcal mol⁻¹) |
|---|---|
| CrossDocked reference | 102.5 |
| Pocket2Mol | 194.9 |
| 3DSBDD | 592.2 |
| TargetDiff | 1241.7 |
| DiffSBDD | 1243.1 |
| LiGAN | 18693.8 |

Means ranged from $10^4$ to $10^{15}$ kcal mol⁻¹. For scale, the combustion of TNT releases about 815 kcal mol⁻¹. These numbers are not physical energies — they are UFF evaluated on geometries far outside the force field's domain — and that is precisely the finding: the geometries are so far off that the force field has nothing sensible to say about them.

Note that even the CrossDocked reference's 102.5 kcal mol⁻¹ is high; UFF strain computed this way is not a calibrated quantity and should be read comparatively. Perola and Charifson's analysis of ligand reorganization in crystal structures puts real bound-ligand strain at 1–9 kcal mol⁻¹.

## Why diffusion models produce bad geometry

The paper's hypothesis, which subsequent work supports: the sampler injects noise at every step except the last, so the model cannot construct the precise bond lengths and angles that require sub-0.1 Å accuracy. Diffusion is good at placing atoms approximately and bad at the final refinement, and molecular geometry is almost entirely a final-refinement problem — bond lengths vary by ±0.02 Å, angles by a few degrees, and ring planarity is exact.

Three structural contributors:

1. **No explicit geometric supervision.** The training loss is a denoising objective on coordinates; nothing penalizes a 1.9 Å C–C bond specifically.
2. **Bonds perceived post hoc.** TargetDiff and DiffSBDD generate a point cloud and infer connectivity from distances with OpenBabel. A geometry that is slightly off produces a different molecule than intended, and the strain is then measured against a connectivity the model never committed to.
3. **Implicit hydrogens.** Hydrogen atoms are omitted on the assumption that the network reasons over them implicitly. The hydrogen-bond result says it does not: hydrogen-bond geometry is a property of the hydrogen's position, and a model that does not represent hydrogens cannot place them.

## The fixes, and whether they worked

PoseCheck's recommendations were specific, and the subsequent generation implemented them.

**Reduced-noise sampling.** Low-temperature sampling and scaled-down injected noise, as in protein-design models (Chroma's low-temperature regime, FrameDiff's noise scaling), trading diversity for sample quality.

**Penalize clashes during training.** Explicit loss terms: a distogram loss, or LiGAN's clash loss, or direct supervision on bond lengths and angles. FLOWR.root's loss includes bond-length MSE and bond-angle Huber terms (Ch. 175), which is this recommendation taken literally.

**Represent hydrogens explicitly.** Costly and, on the evidence of the hydrogen-bond result, necessary for any model expected to design directional interactions.

**Generate bonds explicitly** rather than perceiving them, which flow-matching models with categorical bond variables now do.

The measured outcome: FLOWR.root reports PoseBusters validity 0.97 and mean strain energy 50–67 kcal mol⁻¹ on CrossDocked and SPINDR, against FLOWR's 88 and PILOT's 110, and against the first generation's ~1240 medians. Unconditional GEOM-DRUGS generation reaches a median relaxation energy of 3.65 kcal mol⁻¹ and a median relaxation RMSD of 0.07 Å, which is physically reasonable geometry. The problem PoseCheck identified has been substantially solved by explicit geometric supervision and explicit bond generation.

What has not been shown to be solved is the hydrogen-bond deficit, because the recent papers report validity and strain rather than interaction counts against the reference distribution. That comparison — mean hydrogen-bond donors and acceptors versus the reference ligands for the same pockets — should be reported and usually is not.

## Physics-based refinement as mandatory post-processing

Whatever the generator, relax the output. Three levels:

**Force-field relaxation in the pocket** (Ch. 165): fast, repairs bond geometry and clashes, uses MMFF or GAFF2/OpenFF with the protein restrained. The minimum.

**ML interatomic potential relaxation**: an MLIP (Ch. 193) provides near-DFT forces at force-field cost and has no parameterization gap for unusual chemistry. MLIPDiff (arXiv:2610.33315) goes further and uses the MLIP *during* denoising as a guidance term, which is the principled version — the guidance gradient is a real energy gradient rather than a heuristic penalty.

**RL for physical validity**: fine-tune the sampler with physical-plausibility rewards. Applied to docking diffusion (bioRxiv 10.64898/2026.03.25.714128, "teaching diffusion models physics") and to structure-based ligand design with curriculum-scheduled multi-objective RL including physical-plausibility terms (arXiv:2612.30414), whose motivation is stated exactly: models propose molecules that score well on predicted affinity but carry strained torsions and high internal energy, and such geometry rarely survives refinement.

```python
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms

def strain_energy(mol, conf_id=0, ff="MMFF", max_iters=1000):
    """Energy of the given conformer minus the relaxed conformer, same force field.
    Report the median over a sample; the mean is dominated by outliers."""
    work = Chem.Mol(mol)
    if ff == "MMFF":
        props = AllChem.MMFFGetMoleculeProperties(work)
        if props is None:
            return float("nan")
        get = lambda m, cid: AllChem.MMFFGetMoleculeForceField(m, props, confId=cid)
    else:
        get = lambda m, cid: AllChem.UFFGetMoleculeForceField(m, confId=cid)

    e_pose = get(work, conf_id).CalcEnergy()
    relaxed = get(work, conf_id)
    relaxed.Minimize(maxIts=max_iters)
    return float(e_pose - relaxed.CalcEnergy())

def geometry_audit(mol, conf_id=0):
    """Bond lengths and ring planarity: the checks that catch generated geometry."""
    conf = mol.GetConformer(conf_id)
    bad_bonds = []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        d = rdMolTransforms.GetBondLength(conf, i, j)
        # Crude but effective: any heavy-atom bond outside 1.1-1.9 A is wrong.
        if not (1.10 <= d <= 1.90):
            bad_bonds.append((i, j, round(d, 3)))

    nonplanar = []
    ri = mol.GetRingInfo()
    pos = conf.GetPositions()
    for ring in ri.AtomRings():
        if all(mol.GetAtomWithIdx(a).GetIsAromatic() for a in ring):
            p = pos[list(ring)]
            p = p - p.mean(0)
            # Smallest singular value = out-of-plane extent.
            if np.linalg.svd(p, compute_uv=False)[-1] > 0.1:
                nonplanar.append(tuple(ring))
    return {"bad_bonds": bad_bonds, "nonplanar_aromatic_rings": nonplanar}
```

## The evaluation protocol for 3D generation

**GenBench3D** (arXiv:2407.04424, Cambridge and CCDC) formalizes conformation-quality assessment for 3D generative models, with the thesis stated in its subtitle: ligand conformation quality matters. **PoseBusters** (Ch. 164) supplies the validity battery. Together they define the gate.

Report, for every 3D generative claim:

1. **PoseBusters validity** on the generated pose, before any relaxation or redocking, with the chemical-identity check against the intended molecule.
2. **Median strain energy** with the force field and protocol named, compared against the reference ligands for the same pockets computed identically.
3. **Steric clash counts** against the pocket, with the tolerance stated, compared against the reference.
4. **Interaction counts** — hydrogen-bond donors and acceptors, hydrophobic contacts, van der Waals contacts — against the reference distribution. This is the metric most often omitted and the one PoseCheck showed to be most badly failed.
5. **Generated-versus-redocked RMSD.** If the generated pose disagrees with docking by 3 Å, the model's binding-mode hypothesis is not the one being scored.
6. **Metrics on generated poses, not redocked ones.** Redocking masks clashes (DiffSBDD's mean clash count falls from 15.3 to 3.6) and hides which component of the pipeline failed. Report both, separately.
7. **Ligand efficiency** rather than raw docking score (Ch. 173).

## The general lesson

The sequence is worth stating plainly because it recurs. A generative method was evaluated on properties of the 2D molecules it produced; its 3D output was discarded and replaced by a docking program's before anything was measured; on those metrics it appeared to beat both its predecessors and the reference crystallographic ligands; a benchmark that looked at the discarded output found steric clashes in the hundreds, strain energies three orders of magnitude above reference, and a modal hydrogen-bond count of zero.

The methodological rule that follows: **evaluate the artefact the model produces, not the artefact after a different method has fixed it.** This applies equally to generated molecules passed through a standardizer, generated routes passed through a chemist's revision, and generated poses passed through a minimizer. Where a post-process is part of the deployed pipeline, report both the raw and the processed output, so that it is visible which step is doing the work.
