# Chapter 160 - Conformers and 3D Structure

- [The conformational problem](#the-conformational-problem)
- [Distance-geometry generation: ETKDG](#distance-geometry-generation-etkdg)
- [Systematic and semi-empirical search: CREST](#systematic-and-semi-empirical-search-crest)
- [Learned conformer generation](#learned-conformer-generation)
  - [The benchmark problem](#the-benchmark-problem)
- [Ensembles as model input](#ensembles-as-model-input)
- [When 3D actually helps](#when-3d-actually-helps)
- [Protocol](#protocol)

A molecular graph has no geometry. Any 3D model must first choose one, and that choice is usually the dominant error term — larger than the architecture, larger than the training-set size. This chapter covers how conformers are generated, how ensembles are weighted, how generators are scored, and the narrow conditions under which 3D information improves a property model.

## The conformational problem

A molecule with $n$ rotatable bonds has a potential energy surface over $\mathbb{R}^{3N}$ whose minima are conformers. The accessible set is the Boltzmann ensemble: conformer $i$ with energy $E_i$ has population

$$p_i = \frac{g_i e^{-E_i/k_BT}}{\sum_j g_j e^{-E_j/k_BT}},$$

with $g_i$ the degeneracy (symmetry-equivalent copies). At 298 K, $k_BT = 0.593$ kcal mol⁻¹, so a 1 kcal mol⁻¹ energy gap is roughly a 5:1 population ratio and a 3 kcal mol⁻¹ gap is ~160:1. The practical cutoff for "accessible" is 3–6 kcal mol⁻¹ above the global minimum.

Three facts shape everything downstream:

1. **The number of minima grows roughly exponentially in rotatable bonds.** A ligand with 8 rotatable bonds can have $10^3$–$10^5$ distinct minima. Enumerating them is not the goal; covering the populated ones is.
2. **The bioactive conformer is often not the global minimum.** Strain energies of 1–5 kcal mol⁻¹ relative to the free-ligand minimum are routine in crystal structures, and strain up to ~9 kcal mol⁻¹ has been reported for high-affinity ligands. A model using only the lowest-energy conformer is using the wrong one for binding.
3. **Energies depend on the method.** MMFF94, GFN2-xTB, ωB97X-D/6-31G* and DLPNO-CCSD(T) rank conformers differently, and the disagreement between a force field and DFT on relative conformer energies is routinely 1–3 kcal mol⁻¹ — the entire range that matters. Ch. 190 covers the force-field and semi-empirical levels and Ch. 192 the ab initio ones.

## Distance-geometry generation: ETKDG

RDKit's ETKDG (Experimental-Torsion Knowledge Distance Geometry) is the workhorse and the correct default for drug-like molecules.

The algorithm: build a distance-bounds matrix from the graph — 1-2 distances from bond lengths, 1-3 from bond angles, 1-4 from torsion preferences derived from a CSD-mined torsion library, and looser bounds beyond — smooth the bounds by triangle inequality, sample a distance matrix within the bounds, embed it in 3D by metric-matrix (eigenvalue) decomposition, then refine against the bounds plus chirality constraints and torsional preference terms. The "ET" contribution is the knowledge-based torsion terms; "K" adds basic chemistry rules (planarity of conjugated systems, ring geometry).

```python
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign
import numpy as np

def generate_conformers(smiles: str, n_conf: int = 0, prune: float = 0.25,
                        ff: str = "MMFF", seed: int = 0xf00d):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    n_rot = Chem.rdMolDescriptors.CalcNumRotatableBonds(mol)
    if n_conf == 0:                      # heuristic: 50/200/300 by flexibility
        n_conf = 50 if n_rot <= 3 else (200 if n_rot <= 7 else 300)

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.pruneRmsThresh = prune        # RMSD prune during embedding
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True  # essential for rings > 8
    params.numThreads = 0
    cids = AllChem.EmbedMultipleConfs(mol, numConfs=n_conf, params=params)
    if len(cids) == 0:                   # embedding failure: retry unconstrained
        params.useRandomCoords = True
        cids = AllChem.EmbedMultipleConfs(mol, numConfs=n_conf, params=params)

    if ff == "MMFF" and AllChem.MMFFHasAllMoleculeParams(mol):
        res = AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=0, maxIters=2000)
    else:
        res = AllChem.UFFOptimizeMoleculeConfs(mol, numThreads=0, maxIters=2000)
    energies = np.array([e for _, e in res])          # kcal/mol
    converged = np.array([c for c, _ in res]) == 0
    return mol, list(cids), energies, converged
```

Three details that bite:

- **`AddHs` before embedding.** Embedding without explicit hydrogens produces geometries with wrong hydrogen placement that then get "optimized" into wrong heavy-atom geometry.
- **Macrocycle torsions.** ETKDGv3 added macrocycle-specific terms; without `useMacrocycleTorsions` the generator produces badly strained large rings. Macrocycles remain the hardest case and ETKDG is not reliable above ~12-membered rings.
- **Non-convergence.** `MMFFOptimizeMoleculeConfs` returns a convergence flag per conformer; non-converged geometries have meaningless energies and should be dropped or re-optimized, not averaged in.

Post-generation, prune by heavy-atom RMSD after optimization (pruning before optimization leaves duplicates that converge together), and apply an energy window:

```python
def prune_ensemble(mol, cids, energies, rms_thresh=0.5, e_window=6.0):
    order = np.argsort(energies)
    keep = []
    for i in order:
        if energies[i] - energies[order[0]] > e_window:
            break
        cid = cids[i]
        if all(rdMolAlign.GetBestRMS(mol, mol, prbId=cid, refId=cids[j]) > rms_thresh
               for j in keep):
            keep.append(i)
    return [cids[i] for i in keep], energies[keep]
```

`GetBestRMS` accounts for molecular symmetry by enumerating automorphisms; plain `AlignMol` does not, and will report two symmetry-equivalent geometries as different. On highly symmetric molecules `GetBestRMS` is expensive — substitute `GetBestRMS` on the heavy-atom substructure or use torsion-fingerprint deviation (TFD) instead.

## Systematic and semi-empirical search: CREST

For small molecules where conformer energies matter quantitatively — NMR prediction, thermochemistry, reaction barriers — CREST performs metadynamics-driven conformer–rotamer ensemble search at the GFN*n*-xTB level, with genetic structure crossing and systematic torsion scans, then reoptimizes and sorts by energy. It explores far more thoroughly than distance geometry and produces semi-empirically consistent energies.

The cost is severe. One CREST 3.0.2 search of a 274-atom gallium(III)–peptide complex took 321.5 hours on 32 CPU threads (arXiv:2611.28599, which reports GPU acceleration of exactly this bottleneck). For drug-sized molecules CREST runs in hours, not minutes, which rules it out for library-scale work and makes it the reference rather than the production method.

The practical pattern: ETKDG + MMFF for anything at library scale; CREST or ETKDG + xTB reoptimization for the handful of molecules whose energetics you need to be right.

```bash
# Typical CREST invocation: GFN2-xTB, implicit water, 6 kcal/mol window.
crest input.xyz --gfn2 --alpb h2o --ewin 6.0 -T 32 > crest.out
# crest_conformers.xyz holds the ensemble, crest.energies the relative energies.
```

```python
# Cheap middle ground: reoptimize an ETKDG ensemble with GFN2-xTB via ASE.
from ase.io import read, write
from ase.optimize import LBFGS
from tblite.ase import TBLite          # GFN2-xTB calculator

def xtb_refine(mol, cids, solvent="water"):
    out = []
    for cid in cids:
        Chem.MolToXYZFile(mol, f"/tmp/c{cid}.xyz", confId=cid)
        atoms = read(f"/tmp/c{cid}.xyz")
        atoms.calc = TBLite(method="GFN2-xTB", accuracy=1.0, solvation=("alpb", solvent))
        LBFGS(atoms, logfile=None).run(fmax=0.05, steps=500)
        out.append((atoms, atoms.get_potential_energy()))   # eV
    return out
```

## Learned conformer generation

**Torsional diffusion** (Jing et al., 2022) is the architecture that first beat cheminformatics methods and still defines the design. The insight: bond lengths and angles are tightly constrained and well predicted by a force field, so a learned model should only handle what is genuinely flexible. The generative process is therefore a diffusion on the hypertorus $\mathbb{T}^m$ of $m$ rotatable torsion angles, conditioned on a local structure from RDKit. This cuts the dimensionality from $3N$ to $m$, makes the model exactly equivariant to rotation and translation by construction, and lets it produce ensembles in a few denoising steps. It also supplies a likelihood on the torus, from which Boltzmann weights can be estimated by importance sampling.

Successors attack the remaining costs. Diffusion transformers over atom coordinates trade the torsional inductive bias for scale (arXiv:2506.15378). SO(3)-averaged flow matching with reflow reduces sampling to very few steps by averaging the flow target over the rotation group rather than relying on data augmentation (arXiv:2507.09785). Flow-matching refiners take an ETKDG ensemble as the source distribution and learn only the correction to low-energy geometries, which is the cheapest formulation that works (arXiv:2510.04878). Torsional-GFN samples torsions with a GFlowNet so that the sampling distribution matches the Boltzmann distribution by construction rather than by reweighting. EVA-Flow extends generation to environment-aware conformations — crystal, solvent, condensed phase — which is where single-molecule generators are least applicable.

### The benchmark problem

Learned generators are scored on GEOM-DRUGS by coverage and matching against a reference ensemble:

$$\mathrm{COV\text{-}R}(\delta) = \frac{1}{|S_r|}\left|\{r \in S_r : \exists\, g \in S_g,\ \mathrm{RMSD}(r,g) < \delta\}\right|,\qquad \mathrm{MAT\text{-}R} = \frac{1}{|S_r|}\sum_{r \in S_r} \min_{g \in S_g} \mathrm{RMSD}(r,g),$$

with precision variants swapping the roles of generated $S_g$ and reference $S_r$. $\delta$ is conventionally 0.75 Å for GEOM-DRUGS.

This evaluation treats the reference set as ground truth, and it is not. GEOM-DRUGS references were produced by CREST at a specific semi-empirical level; a 2026 analysis found that GEOM-DRUGS is **missing low-energy conformers on its own energy surface** — conformers that are lower in energy under the very method used to build the reference (arXiv:2610.12523). A generator that finds them is penalized by COV-R. Consequences:

- COV/MAT numbers measure agreement with CREST-at-that-setting, not physical correctness.
- Report energy-based metrics alongside: the ensemble's minimum energy, the mean energy, and the error in predicted Boltzmann-weighted observables, evaluated with a consistent potential.
- For downstream use, the metric that matters is the downstream metric: docking enrichment, predicted property error, NMR shift error.

```python
def coverage_matching(gen_mol, gen_cids, ref_mol, ref_cids, delta=0.75):
    """COV-R and MAT-R with symmetry-corrected RMSD."""
    d = np.empty((len(ref_cids), len(gen_cids)))
    for i, r in enumerate(ref_cids):
        for j, g in enumerate(gen_cids):
            d[i, j] = rdMolAlign.GetBestRMS(gen_mol, ref_mol, prbId=g, refId=r)
    best = d.min(axis=1)
    return float((best < delta).mean()), float(best.mean())
```

## Ensembles as model input

Three ways to feed geometry to a property model, in increasing cost:

**Single conformer.** Lowest-energy, or the first ETKDG embedding. Cheap, and it makes conformer choice a silent hyperparameter: re-running with a different random seed changes the prediction. If a paper reports a 3D model without stating which conformer, the result is not reproducible.

**Ensemble with pooling.** Generate $k$ conformers, run the model on each, pool the molecular embeddings or predictions. Mean pooling approximates an unweighted ensemble average; Boltzmann-weighted pooling uses $p_i$ from the force-field or xTB energies, which is more principled and inherits the energy method's errors. Attention pooling over conformers lets the model learn the weights, which works when there is enough data to learn them and overfits when there is not.

**Ensemble statistics as features.** Compute descriptors per conformer and summarize the distribution — mean, variance, quantiles of radius of gyration, principal moments of inertia (PMI), solvent-accessible surface area (SASA), ultrafast shape recognition (USR) moments, dipole, TPSA-weighted shape. Cheap and interpretable.

```python
from rdkit.Chem import rdMolDescriptors as rdmd, rdFreeSASA

def ensemble_shape_features(mol, cids, energies, T=298.15):
    kT = 0.0019872041 * T                              # kcal/mol
    w = np.exp(-(energies - energies.min()) / kT); w /= w.sum()
    rows = []
    radii = rdFreeSASA.classifyAtoms(mol)
    for cid in cids:
        rows.append([
            rdmd.CalcNPR1(mol, confId=cid),            # normalized PMI ratios
            rdmd.CalcNPR2(mol, confId=cid),
            rdmd.CalcRadiusOfGyration(mol, confId=cid),
            rdmd.CalcAsphericity(mol, confId=cid),
            rdmd.CalcSpherocityIndex(mol, confId=cid),
            rdFreeSASA.CalcSASA(mol, radii, confIdx=cid),
        ])
    X = np.asarray(rows)
    return np.concatenate([w @ X, X.std(axis=0), X.min(axis=0), X.max(axis=0)])
```

## When 3D actually helps

The honest answer is: narrowly, and predictably.

A systematic study across ~1,000 experiments covering 13 model configurations, 14 regression targets and 2 classification targets over MoleculeNet, QM9 and MARCEL (arXiv:2606.08825) found **selective complementarity**. Conformer-ensemble statistics gave statistically significant RMSE reductions on solvation-dependent properties — ESOL −11.0% ($p < 10^{-9}$), FreeSolv −13.5% ($p < 3\times10^{-5}$), over 10-seed paired validation — and *no* benefit on electronic or steric tasks. The improvement was larger under scaffold splits than random splits (+11.9% vs +8.5% on ESOL), concentrated on large flexible molecules (+18.9% for the heaviest quartile), and grew monotonically with training-set size, which together argue the effect is physical rather than a statistical artefact.

The same study established a four-tier hierarchy that is worth memorizing because it inverts the usual expectation:

> end-to-end 3D GNNs (SchNet, PaiNN; 21–42% better than fingerprints) ≈ engineered physicochemical descriptors (PMI / SASA / USR) > Morgan fingerprints + XGBoost > all neural conformer-ensemble methods.

Neural ensemble methods came last, bottlenecked by their reliance on pre-computed features. Hand-built shape descriptors matched end-to-end 3D networks. If you want geometry in a property model, the cheap route is competitive with the expensive one.

Where 3D is not optional:

- **Quantum properties** (QM9-style: HOMO/LUMO, dipole, polarizability, atomization energy) are functions of geometry. There is no 2D formulation.
- **Interatomic potentials and forces** (Ch. 193).
- **Shape-based virtual screening and scaffold hopping**, where the whole method is a 3D overlay (ROCS-class Gaussian shape/colour similarity).
- **Anything that enters a pocket** — docking, co-folding, structure-based generation (Part XIX, Ch. 175). There the conformer problem becomes the pose problem and is handled by the pocket model rather than by pre-generation.
- **Macrocycles and other conformationally restricted series**, where 2D descriptors cannot distinguish members.

Where 3D is usually not worth it:

- Bioactivity QSAR within a congeneric series. The 2D fingerprint already encodes the substitution pattern, and the conformer noise exceeds the geometric signal.
- Any task with $<10^3$ labels: the extra input dimensions cost more in variance than the geometry adds in signal.

## Protocol

For a production pipeline, fix and record:

1. Toolkit and version; ETKDG version; random seed.
2. Hydrogens added before embedding; macrocycle and small-ring torsion flags.
3. Number of conformers requested, as a function of rotatable-bond count.
4. Force field, optimization convergence criterion, and the handling of non-converged conformers.
5. Prune RMSD threshold, whether symmetry-corrected, and energy window.
6. Whether downstream use is single-conformer, pooled, or Boltzmann-weighted, and at which energy level the weights were computed.

Conformer generation is the step where irreproducibility enters a 3D pipeline most often, and it is entirely avoidable by writing the six items above into the dataset card.
