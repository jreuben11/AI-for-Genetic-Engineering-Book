# Chapter 164 - Docking

- [Organic chemistry for the structure-based modeller](#organic-chemistry-for-the-structure-based-modeller)
  - [Atoms, valence, hybridization](#atoms-valence-hybridization)
  - [Functional groups](#functional-groups)
  - [Acids, bases and ionization](#acids-bases-and-ionization)
  - [Non-covalent interactions](#non-covalent-interactions)
  - [Binding thermodynamics](#binding-thermodynamics)
- [The docking problem](#the-docking-problem)
  - [Rigid versus flexible](#rigid-versus-flexible)
- [Search algorithms](#search-algorithms)
  - [Preparation is most of the result](#preparation-is-most-of-the-result)
- [Scoring functions](#scoring-functions)
  - [Force-field based](#force-field-based)
  - [Empirical](#empirical)
  - [Knowledge-based (statistical potentials)](#knowledge-based-statistical-potentials)
  - [Consensus](#consensus)
- [What docking is good at, and the scoring problem](#what-docking-is-good-at-and-the-scoring-problem)
- [Pose validity checks](#pose-validity-checks)
- [Protocol](#protocol)

Docking predicts how a small molecule sits in a protein binding site and scores how well it fits. It is the oldest structure-based method still in production, the computational engine behind every ultra-large virtual screen (Ch. 169), and the method whose limitations are most consistently misreported. This chapter covers search, scoring, and the specific sense in which docking works and does not.

Part XIX assumes no organic chemistry, so the organic chemistry below supplies what the rest of Track C needs. A reader with a chemistry background should skip to the docking problem itself.

---

## Organic chemistry for the structure-based modeller

### Atoms, valence, hybridization

Carbon forms four bonds, nitrogen three (plus a lone pair), oxygen two (plus two lone pairs), and halogens one. Formal charge shifts this: ammonium nitrogen (N⁺) forms four bonds, carboxylate oxygen (O⁻) forms one. This bookkeeping — the *valence model* — is what a molecular graph encodes and what a toolkit's sanitization checks.

Carbon's bonding geometry follows its hybridization:

| Hybridization | Geometry | Bond angle | Example |
|---|---|---|---|
| sp³ | tetrahedral | 109.5° | methane, cyclohexane carbons |
| sp² | trigonal planar | 120° | alkene, carbonyl, aromatic ring carbons |
| sp | linear | 180° | alkyne, nitrile |

The practical content: an sp² centre and everything attached to it is **planar and rigid**, while an sp³ centre is tetrahedral and the bonds around it rotate. A molecule's flexibility is therefore the count of rotatable single bonds between sp³ or conjugated centres, which is why rotatable-bond count is a descriptor and why conformer generation (Ch. 160) is a problem about torsions.

**Aromaticity**: a planar ring with $4n+2$ delocalized π electrons (Hückel's rule) is aromatic — benzene, pyridine, furan, imidazole. Aromatic rings are flat, rigid, electron-rich or electron-poor depending on their heteroatoms, and participate in the stacking interactions set out under non-covalent interactions below. Aromatic nitrogen comes in two kinds that behave completely differently: **pyridine-type** (two ring bonds, lone pair in the ring plane, basic, a hydrogen-bond acceptor) and **pyrrole-type** (two ring bonds plus an N–H, lone pair donated to the π system, not basic, a hydrogen-bond donor). Imidazole contains one of each, which is why histidine does what it does.

### Functional groups

A functional group is a substructure whose chemistry is roughly transferable between molecules. The ones that matter for binding:

- **Hydroxyl** (–OH): donor and acceptor. **Ether** (–O–): acceptor only.
- **Carbonyl** (C=O): strong acceptor. In an **aldehyde** (CHO), **ketone** (C(=O)C), **ester** (C(=O)O–), **amide** (C(=O)N), **carboxylic acid** (C(=O)OH).
- **Amine** (–NH₂, –NHR, –NR₂): donor, and basic — protonated at physiological pH, hence cationic. **Amide** N–H is a donor but *not* basic, because the nitrogen lone pair is delocalized into the carbonyl; this also makes the amide bond planar and partially double, which is why peptide backbones are rigid.
- **Carboxylic acid** (–COOH): deprotonated to carboxylate (–COO⁻) at pH 7.4, hence anionic.
- **Nitrile** (–C≡N), **sulfonamide** (–SO₂N), **sulfone** (–SO₂–): acceptors, metabolically robust, common in drugs.
- **Halogens** (F, Cl, Br, I): F blocks metabolism and tunes pKa and lipophilicity without adding bulk; Cl, Br and I can form halogen bonds.
- **Heterocycles**: pyridine, pyrimidine, imidazole, pyrazole, triazole, thiazole, oxazole, indole, quinoline, piperidine, piperazine, morpholine, tetrahydropyran. Most drug scaffolds are assemblies of these, and the choice among them is largely a choice of pKa, donor/acceptor pattern and metabolic stability.

The **peptide bond** and the twenty proteinogenic side chains are the protein side of the interface; Ch. 5 covers protein structure, and the side-chain chemistry you need is: Asp/Glu are anionic carboxylates, Lys/Arg are cationic, His is a titratable imidazole near physiological pH, Ser/Thr/Tyr carry hydroxyls, Asn/Gln carry amides, Cys carries a thiol (nucleophilic — see Ch. 171), and Phe/Tyr/Trp carry aromatic rings.

### Acids, bases and ionization

The acid dissociation constant sets the charge state:

$$\mathrm{pH} = \mathrm{p}K_a + \log_{10}\frac{[\mathrm{A^-}]}{[\mathrm{HA}]}.$$

At pH = pK$_a$ the species is half ionized; one pH unit away it is 91% one form, two units 99%.

Representative values: carboxylic acid pK$_a$ ≈ 4–5 (anionic at pH 7.4), aliphatic amine pK$_a$ ≈ 9–10 (cationic), aniline ≈ 4.6 (neutral), pyridine ≈ 5.2 (neutral), imidazole ≈ 7.0 (mixed), phenol ≈ 10 (neutral), sulfonamide N–H ≈ 10 (neutral), tetrazole ≈ 4.9 (anionic, and hence a classic carboxylate bioisostere).

Substituents shift pK$_a$ predictably: electron-withdrawing groups (F, CF₃, NO₂, C=O) stabilize the anion, so they lower pK$_a$ — making acids stronger and amines less basic. Adding fluorines beta to an amine is the standard way to drop its basicity by 1–2 units, which is done constantly to reduce hERG liability (Ch. 161).

Why this dominates docking: **the charge state determines the interaction pattern, and the input file determines the charge state.** A docking run with a neutral carboxylic acid and a neutral lysine will produce poses that make no sense. Protonation assignment is a preprocessing step with real consequences, and it is where most bad docking comes from.

### Non-covalent interactions

Binding affinity is the sum of these, minus the desolvation cost of forming them.

**Hydrogen bond.** D–H···A, with D and A electronegative (N, O, occasionally S, F). Optimal geometry: H···A distance 1.8–2.2 Å, D···A 2.6–3.2 Å, D–H···A angle near 180°. Strength 1–5 kcal mol⁻¹ in a protein interior, but the *net* contribution to binding is often near zero because both partners were hydrogen-bonded to water before binding. A hydrogen bond gains affinity mainly when it is buried and when the alternative is an unsatisfied buried polar atom — an unpaired buried donor or acceptor costs several kcal mol⁻¹ and is the single most useful thing to check in a predicted pose.

**Salt bridge / ionic interaction.** A charged pair (carboxylate–ammonium, carboxylate–guanidinium) at 2.7–4 Å. Strong in vacuum, heavily attenuated by water; buried salt bridges contribute more than surface ones, and a buried *unpaired* charge is strongly destabilizing.

**Hydrophobic effect.** Burying apolar surface releases ordered water, which is entropically favourable. Empirically about 25–30 cal mol⁻¹ Å⁻² of buried apolar surface — roughly 0.7 kcal mol⁻¹ per buried methylene. This is the largest single contributor to most drug binding and the reason potency correlates with lipophilicity, which is also why lipophilicity must be controlled for (ligand-lipophilicity efficiency, Ch. 379).

**π-stacking.** Between aromatic rings: parallel-displaced (offset face-to-face, ~3.4–3.8 Å interplanar) and T-shaped (edge-to-face, ~5 Å centroid separation) are the favourable geometries; exact face-to-face is not. 1–3 kcal mol⁻¹.

**Cation–π.** A cation (Lys, Arg, or a ligand's protonated amine) over an aromatic face, 3–5 Å. 2–5 kcal mol⁻¹, stronger than often assumed, and a recurring feature of acetylcholine-binding and kinase hinge sites.

**Halogen bond.** The σ-hole: a region of positive electrostatic potential on the outer face of a polarized Cl, Br or I, which accepts electron density from a carbonyl oxygen or other Lewis base. Nearly linear C–X···A, ~3.0–3.5 Å. 1–3 kcal mol⁻¹, increasing I > Br > Cl, absent for F. Most empirical scoring functions model this badly or not at all, since it requires anisotropic charge.

**Metal coordination.** Zn²⁺ (metalloproteases, carbonic anhydrase, HDACs), Mg²⁺ (kinases, polymerases), Fe (cytochromes). Coordination geometry is strict (tetrahedral or octahedral), distances 2.0–2.3 Å, and the interaction is strong (5–15 kcal mol⁻¹). Force fields and scoring functions handle metals poorly; metalloenzyme docking usually needs a target-specific protocol.

**Water-mediated contacts.** A bridging water that both ligand and protein hydrogen-bond to. Common, often conserved across a target's crystal structures, and routinely decisive. Docking into a structure with waters stripped loses it; docking with waters retained constrains the pose. Which waters to keep is a judgement call and a known source of protocol-dependence.

### Binding thermodynamics

$$\Delta G = \Delta H - T\Delta S = -RT \ln K_a = RT \ln K_d.$$

At 298 K, $RT = 0.593$ kcal mol⁻¹ and $RT\ln 10 = 1.36$ kcal mol⁻¹ per log unit, so:

- $K_d = 1$ mM → $\Delta G \approx -4.1$ kcal mol⁻¹ (a fragment hit)
- $K_d = 1$ μM → $-8.2$ kcal mol⁻¹ (a screening hit)
- $K_d = 1$ nM → $-12.3$ kcal mol⁻¹ (a lead)
- $K_d = 1$ pM → $-16.4$ kcal mol⁻¹ (an optimized drug)

The entire useful range of drug discovery is about 12 kcal mol⁻¹, and a 10-fold potency gain is 1.36 kcal mol⁻¹. Set against that, individual interaction energies of 1–5 kcal mol⁻¹ and the typical error of any scoring function (1.5–3 kcal mol⁻¹) explain why rank-ordering within a series is hard: **the signal is smaller than the error.** This is the single most important number in structure-based design and it frames every claim in Ch. 165–Ch. 169.

Two further terms:

- **Enthalpy–entropy compensation.** Tightening an interaction (enthalpy) usually rigidifies the complex (entropy cost). Net gains are smaller than either term.
- **Conformational strain.** The ligand binds in a conformer that may be 1–5 kcal mol⁻¹ above its free-solution minimum (Ch. 160); that strain is paid out of the binding free energy, and most scoring functions ignore it.

---

## The docking problem

Given a protein structure and a ligand, find the ligand pose — position, orientation, and conformation — that minimizes a scoring function, and report the score. Two separable subproblems, with separable failure modes:

1. **Search**: can the algorithm find the correct pose? Measured by the fraction of cases where the top pose is within 2 Å RMSD of the crystallographic pose (the conventional, and generous, threshold).
2. **Scoring**: given correct poses, does the score rank compounds by affinity? Measured by correlation with measured $K_d$ or by enrichment in a screen.

Search is largely solved for rigid receptors and drug-sized ligands. Scoring is not solved, has not materially improved in two decades of effort, and is the binding constraint.

### Rigid versus flexible

The standard formulation holds the protein rigid and the ligand flexible. This is wrong — proteins reorganize on binding, with side-chain rotations, loop movements and occasional domain shifts — but it is tractable, and *cross-docking* performance (docking a ligand into a structure solved with a different ligand) is where the approximation shows: self-docking success rates of 70–90% drop to 40–60% on cross-docking, which is the condition every prospective campaign is actually in.

Partial remedies: soft-core potentials that tolerate small clashes; explicit side-chain flexibility for selected residues (Glide IFD, RosettaLigand); ensemble docking across multiple receptor conformations from crystal structures or MD (Ch. 190); and co-folding, which reorganizes both partners by construction (Ch. 166).

## Search algorithms

**Systematic / incremental construction.** Fragment the ligand at rotatable bonds, place an anchor fragment, and grow the rest, pruning by score. DOCK and FlexX use this; Glide's funnel is a staged variant — exhaustive rigid placement on a grid, then torsional refinement, then scoring with progressively more expensive functions.

**Stochastic.** Monte Carlo, simulated annealing, genetic algorithms. AutoDock4 uses a Lamarckian genetic algorithm; GOLD uses a GA with a chemistry-aware scoring function. AutoDock Vina uses iterated local search with a Broyden–Fletcher–Goldfarb–Shanno optimizer over a smoothed, precomputed grid, which is why it is an order of magnitude faster than AutoDock4 at comparable accuracy and why it became the default for large-scale screening.

**Shape matching.** Pre-generate conformers and match them rigidly into the site by shape and pharmacophore complementarity (FRED, ROCS-based workflows). Extremely fast, because the conformational search is offline; the cost is that the conformer library must contain the bioactive geometry.

**GPU implementations.** AutoDock-GPU, Vina-GPU, Uni-Dock and Glide's GPU path have moved throughput from ~1 CPU-core-minute per compound to $10^2$–$10^3$ compounds per GPU-second, which is what makes billion-compound screens affordable (Ch. 169).

```python
# Vina via its Python API: grid box from a reference ligand, then dock.
from vina import Vina
import numpy as np
from rdkit import Chem

def box_from_ligand(sdf_path, pad=5.0):
    mol = Chem.MolFromMolFile(sdf_path, removeHs=False)
    xyz = mol.GetConformer().GetPositions()
    centre = xyz.mean(axis=0)
    size = (xyz.max(axis=0) - xyz.min(axis=0)) + 2 * pad
    return centre.tolist(), np.maximum(size, 16.0).tolist()

def dock(receptor_pdbqt, ligand_pdbqt, centre, size, exhaustiveness=32, n_poses=9):
    v = Vina(sf_name="vina", cpu=0, seed=0xC0FFEE)
    v.set_receptor(receptor_pdbqt)
    v.set_ligand_from_file(ligand_pdbqt)
    v.compute_vina_maps(center=centre, box_size=size)
    v.dock(exhaustiveness=exhaustiveness, n_poses=n_poses)
    return v.energies(), v.poses()
```

`exhaustiveness` trades search thoroughness for time; the default of 8 is too low for flexible ligands and 32 is a reasonable production value. Fix the seed: Vina is stochastic and unseeded runs are not reproducible, which is a common and avoidable source of irreproducible screens.

### Preparation is most of the result

Receptor preparation — add hydrogens at the right pH, assign His tautomers (HID/HIE/HIP), flip Asn/Gln/His amides where the crystallographic assignment is ambiguous, decide which waters to keep, assign metal coordination, cap truncated termini — determines more of the outcome than the choice of docking program. Tools: PDB2PQR/PROPKA, Schrödinger's Protein Preparation Wizard, Reduce, `pdbfixer`.

Ligand preparation — enumerate protonation states at the assay pH, enumerate tautomers, enumerate unspecified stereocentres, generate a starting 3D geometry (Ch. 160) — multiplies the number of docking runs per compound by 2–10 and is routinely skipped at library scale, which biases screens against compounds whose bioactive form is a minor microstate.

## Scoring functions

### Force-field based

Sum molecular-mechanics terms — Lennard-Jones, Coulomb with a distance-dependent dielectric — plus a desolvation model. Examples: DOCK's energy score, AutoDock4's semi-empirical free energy function, Rosetta's `ref2015`/`beta_nov16` with its ligand-specific terms. Physically interpretable; dominated by the (large, poorly cancelling) electrostatic and desolvation terms.

### Empirical

A weighted sum of interaction-count terms, with weights regressed against measured affinities of crystallographic complexes. Vina's function is the canonical example:

$$\Delta G_{\text{pred}} = \frac{\sum_{i<j} c_{ij}}{1 + w_{\text{rot}} N_{\text{rot}}},$$

where $c_{ij}$ sums steric (Gaussian attraction and a repulsion term), hydrophobic and hydrogen-bond contributions over heavy-atom pairs as functions of surface distance, with five fitted weights. Glide's GlideScore and ChemScore are richer versions of the same idea.

The Vina denominator is the only entropy model: a flat penalty per rotatable bond. This is why empirical functions systematically over-score large flexible ligands — the enthalpic terms grow with size while the entropy penalty is linear and small, giving the well-documented **molecular-weight bias**: docking scores correlate with heavy-atom count more strongly than with affinity.

### Knowledge-based (statistical potentials)

Derive pairwise atom-type potentials from the distance distributions observed in the PDB via an inverse-Boltzmann relation, $w(r) = -k_BT \ln[g(r)/g_{\text{ref}}(r)]$. DrugScore, PMF, ITScore. The reference state $g_{\text{ref}}$ is the free parameter and the method's weakness: there is no principled choice, and different choices give different potentials.

### Consensus

Average or rank-combine several functions. Consistently improves enrichment in retrospective benchmarks by a modest amount, and is standard practice. The mechanism is error averaging rather than added physics, so the gain saturates with two or three functions.

## What docking is good at, and the scoring problem

**Docking reproduces poses well.** On self-docking benchmarks with well-prepared structures, the top pose is within 2 Å for 60–85% of cases depending on the program and set; cross-docking is substantially worse.

**Docking does not rank-order affinity.** This is the oldest and most reproduced negative result in the field. Across comparative assessments — CASF/PDBbind scoring benchmarks, the community docking challenges (SAMPL, D3R GC) — scoring functions achieve Pearson $r$ of roughly 0.4–0.6 on heterogeneous complex sets and near zero within a congeneric series, which is the case that matters for lead optimization. The CASF "scoring power" numbers are measured on a diverse set whose affinity range spans many log units, and most of the apparent correlation is explained by molecular size.

Why:

- The signal (1.36 kcal mol⁻¹ per log unit) is below the error (1.5–3 kcal mol⁻¹).
- Desolvation, the largest and most variable term, is modelled crudely or implicitly.
- Configurational entropy is a rotatable-bond count.
- Explicit water networks are absent.
- Ligand strain is unaccounted.
- The training data are crystallographic complexes with affinities from heterogeneous assays, at a scale ($10^4$ complexes) that cannot support fitting a general free-energy function.

**Docking does enrich.** It reliably ranks actives above random library members, which is a weaker claim than ranking affinity and a sufficient one for screening: a typical prospective large-library campaign reports hit rates of 10–40% at the tested concentration against a baseline library hit rate of 0.1–1%. That is the operational justification for Ch. 169.

**The decoy-bias caveat.** Retrospective benchmarks built with property-matched decoys (DUD-E) or with naive decoys overstate performance, because the model can separate actives from decoys on physicochemical property alone. Analyses of how bias shapes scoring-function leaderboards (bioRxiv 10.64898/2026.07.27.740774) find that ML scoring functions' reported superiority over classical ones is substantially attributable to dataset bias. Use LIT-PCBA, which is built from experimental actives and inactives from the same assays, and expect much lower absolute numbers than DUD-E reports.

## Pose validity checks

A docking score is meaningless if the pose is physically impossible, and ML docking methods in particular produce such poses (Ch. 165). Check every pose that will inform a decision:

```python
# PoseBusters: the standard physical-validity battery.
# pip install posebusters
from posebusters import PoseBusters

buster = PoseBusters(config="dock")      # "mol", "dock", or "redock"
df = buster.bust(["pose.sdf"], "ligand_ref.sdf", "receptor.pdb")
print(df.T)
```

The checks, which are worth knowing independently of the tool: chemical identity preserved against the input SMILES; valid valences and no disconnected fragments; stereochemistry preserved; bond lengths and angles within tolerance of expected values; no internal steric clash; aromatic rings planar; no double-bond stereo inversion; ligand inside the pocket volume; no clash with protein heavy atoms; no clash with crystallographic waters or cofactors; and distance to the reference ligand.

Manual checks a reviewer should perform on any pose presented as a design hypothesis:

- Are all buried polar atoms — protein and ligand — hydrogen-bonded? An unsatisfied buried donor is the most common tell of a wrong pose.
- Is the hydrogen-bond geometry reasonable, or are the angles bent to 110°?
- Is the pose consistent with the known SAR? If a substituent that kills activity points into solvent, the pose is wrong.
- Is the ligand conformer strained? Compute the energy difference against the relaxed conformer (Ch. 160) and be suspicious above ~5 kcal mol⁻¹.
- Does the pose reproduce the binding mode of known ligands of the same chemotype?

## Protocol

For a campaign that will inform synthesis:

1. **Validate the protocol before using it.** Re-dock the co-crystallized ligand; require < 2 Å. Cross-dock a few known ligands from other structures of the same target; expect worse. Run a retrospective enrichment check with known actives and experimentally confirmed inactives for this target. If the protocol cannot recover known actives, it will not find new ones.
2. **Prepare the receptor explicitly** and record every decision: protonation, His tautomers, retained waters, metals, which structure (and why that one).
3. **Enumerate ligand microstates** at assay pH.
4. **Fix seeds and record versions.**
5. **Dock, then filter by pose validity, then rescore** with a second function and with physics where the compound count allows (Ch. 168).
6. **Report enrichment against a realistic baseline**, not AUROC against decoys.
7. **Treat the score as a classifier, not a regressor.** Use it to choose what to test; do not use it to predict how potent something will be, and never report a docking score in kcal mol⁻¹ as a predicted affinity.
