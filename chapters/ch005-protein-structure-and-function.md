# Chapter 5 - Protein Structure and Function

- [Levels of structure](#levels-of-structure)
- [Folding thermodynamics](#folding-thermodynamics)
- [Domains and architecture](#domains-and-architecture)
- [Working with coordinates](#working-with-coordinates)
- [Catalysis](#catalysis)
- [Allostery](#allostery)
- [Post-translational modification](#post-translational-modification)
- [Why sequence-to-structure became tractable](#why-sequence-to-structure-became-tractable)

## Levels of structure

**Primary structure** is the amino acid sequence, written N-terminus to C-terminus. The backbone repeats N-Cα-C(=O); each residue contributes one side chain at Cα. The 20 standard residues partition by side-chain chemistry, and the partition is what drives folding:

| Group | Residues | Property that matters |
|---|---|---|
| Hydrophobic aliphatic | A, V, L, I, M | buried in the core, drive collapse |
| Aromatic | F, W, Y | core packing, stacking, Y also polar/phosphorylatable |
| Polar uncharged | S, T, N, Q | hydrogen bonding, S/T/Y phosphorylation sites |
| Charged | D, E (−), K, R (+), H (pKa ≈ 6, context-dependent) | salt bridges, catalysis, surface solubility |
| Special | G (no side chain, backbone flexibility), P (cyclic, breaks helices, cis/trans isomerism), C (disulfides, metal coordination, nucleophilic catalysis) | local geometry and covalent chemistry |

**Secondary structure** is local backbone hydrogen bonding. The α-helix (3.6 residues per turn, i→i+4 H-bonds, 1.5 Å rise per residue) and the β-strand (extended, paired into parallel or antiparallel sheets) account for most ordered structure; turns, loops and polyproline-II make up the rest. Assignment from coordinates is conventionally by DSSP, which classifies into eight states collapsed to three (H/E/C) for most machine learning purposes. Secondary-structure propensity is a weak local function of sequence — the same pentapeptide can occur as helix in one protein and strand in another — which is why three-state prediction plateaued around 80-85% accuracy for decades and why the problem was only resolved by methods that use evolutionary covariation and global context.

**Tertiary structure** is the full 3D fold. It is stabilized by the hydrophobic effect (the dominant term: burying nonpolar surface releases ordered water, an entropically driven process), backbone and side-chain hydrogen bonds, van der Waals packing in a core with essentially crystalline density, salt bridges and, in secreted and extracellular proteins, disulfide bonds.

**Quaternary structure** is the assembly of multiple chains. Homodimers and higher oligomers are extremely common; symmetry is usually cyclic or dihedral. Assembly state is functional, not incidental: many enzymes are only active as oligomers, cooperativity requires it, and a large share of disease mutations act by disrupting interfaces rather than folds. Note that a crystallographic asymmetric unit is not the biological assembly; PDB entries annotate the biological assembly separately, and using the wrong one is a routine error in structure-based datasets.

## Folding thermodynamics

Folding is a reversible equilibrium for small single-domain proteins: ΔG_fold = ΔH − TΔS, with the native state favoured by only 5-15 kcal/mol over the unfolded ensemble — the difference between a few hydrogen bonds. Proteins are therefore marginally stable, and that marginality is likely selected for, since it permits regulated degradation and conformational change.

Levinthal's paradox — that random search over conformational space would take longer than the universe's age — is resolved by a funnelled energy landscape: native-like contacts are on average stabilizing, so the ensemble descends toward the native basin without exhaustive search. Folding kinetics proceed through collapsed intermediates and molten globules; some proteins fold in microseconds by two-state kinetics, others require chaperones (Hsp70, the GroEL/GroES and TRiC chambers) to avoid aggregation. Aggregation into cross-β amyloid is a competing, often thermodynamically more stable state, and is the basis of the amyloid diseases and of prion propagation (Ch. 1).

**Intrinsically disordered regions** do not fold. They constitute roughly a third of the residues in the human proteome, are enriched in charged and proline residues and depleted in bulky hydrophobics, and are concentrated in signalling and transcription proteins. Many fold upon binding; many mediate liquid-liquid phase separation and condensate formation. They are invisible in crystal structures, are predicted with high confidence as low-confidence by structure predictors (low AlphaFold pLDDT is a usable disorder predictor), and they break any analysis that assumes one sequence maps to one conformation.

**Stability prediction** (ΔΔG of a point mutation) is a long-standing benchmark with a long-standing pathology: datasets are dominated by destabilizing mutations in a few well-studied proteins, forward and reverse mutations are not both present, and published accuracies collapse under antisymmetry tests and under homology-aware splits. Mega-scale proteolysis-based measurements (Tsuboyama et al., *Nature* 2023, ~776,000 folding stability measurements across small domains) changed the data situation materially and are now the reference training and evaluation set.

## Domains and architecture

Proteins are modular. A **domain** is an independently folding, often independently functional unit, typically 50-250 residues, that recurs across proteins in different combinations. Domain classification is the organizing abstraction of structural bioinformatics:

- **Pfam** (now in InterPro) defines families and clans by profile HMMs over sequence.
- **SCOP** and **CATH** classify by structure into hierarchies (class, architecture, topology/fold, homologous superfamily).
- **ECOD** emphasizes evolutionary relationships across folds.

Domain architecture — the linear order of domains in a chain — is a strong functional predictor and is the basis for most annotation transfer. Fold space itself is not uniformly populated: a few superfolds (TIM barrel, Rossmann, immunoglobulin, ferredoxin-like) account for a large fraction of known structures, and the number of distinct folds appears to be bounded in the low thousands, which is why structure-based search generalizes so much further than sequence-based search.

Structural comparison is by TM-align or DALI for pairs, and by Foldseek for database-scale search — Foldseek's 3Di structural alphabet reduces structure comparison to sequence comparison over a 20-letter alphabet, which is what made searching the hundreds of millions of predicted structures in AlphaFold DB and the ESM Atlas tractable (Ch. 81).

## Working with coordinates

The backbone conformation of a residue is captured by three dihedral angles: φ (C−N−Cα−C), ψ (N−Cα−C−N) and ω (Cα−C−N−Cα, near 180° except for cis-proline). The φ/ψ distribution — the Ramachandran plot — is strongly constrained by steric clash, and deviations from it are the primary structure-validation signal.

```python
import numpy as np

def dihedral(p0, p1, p2, p3) -> float:
    """Signed dihedral in degrees for four (3,) coordinates."""
    b0, b1, b2 = p1 - p0, p2 - p1, p3 - p2
    b1 /= np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1       # b0 projected off b1
    w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return float(np.degrees(np.arctan2(y, x)))

def backbone_torsions(N, CA, C):
    """N, CA, C: (L, 3) arrays in residue order. Returns phi, psi in degrees,
    NaN where undefined at the chain termini."""
    L = len(CA)
    phi = np.full(L, np.nan)
    psi = np.full(L, np.nan)
    for i in range(L):
        if i > 0:
            phi[i] = dihedral(C[i - 1], N[i], CA[i], C[i])
        if i < L - 1:
            psi[i] = dihedral(N[i], CA[i], C[i], N[i + 1])
    return phi, psi

def contact_map(CB: np.ndarray, threshold: float = 8.0) -> np.ndarray:
    """Cβ-Cβ contact map (glycine uses Cα). Standard 8 Å convention."""
    d = np.linalg.norm(CB[:, None, :] - CB[None, :, :], axis=-1)
    return (d < threshold) & ~np.eye(len(CB), dtype=bool)
```

Loading coordinates is done with `biotite`, `gemmi` or MDAnalysis rather than hand-parsing PDB; mmCIF is the current canonical format and PDB format cannot represent large structures.

```python
import biotite.structure.io.pdbx as pdbx
import biotite.structure as struc

f = pdbx.CIFFile.read("1ubq.cif")
atoms = pdbx.get_structure(f, model=1)
chain = atoms[struc.filter_amino_acids(atoms) & (atoms.chain_id == "A")]
phi, psi, omega = struc.dihedral_backbone(chain)
sse = struc.annotate_sse(chain)          # three-state secondary structure
```

Representation choices for learned models — coordinates, distance maps, torsions, SE(3) frames, point clouds, graphs — and their equivariance properties are the subject of Ch. 11.

## Catalysis

Enzymes accelerate reactions by factors of 10^6-10^17 relative to the uncatalysed rate. The mechanism, in the formulation that has survived testing, is **transition-state stabilization**: the active site is complementary not to the substrate but to the transition state, so binding lowers the activation barrier. The direct evidence is that transition-state analogues bind with affinities many orders of magnitude tighter than substrates, and that catalytic antibodies raised against such analogues show catalysis.

Contributing effects: proximity and orientation of reactants, general acid-base chemistry by side chains with tuned pKa, covalent catalysis through nucleophilic residues (Ser, Cys, Lys), metal-ion and cofactor chemistry (Zn, Fe, Mg, heme, flavin, PLP, NAD), electrostatic preorganization of a dipole field complementary to the transition state, and desolvation. The relative weight of these is still argued; electrostatic preorganization has the strongest quantitative support from computational studies. Dynamic contributions beyond conformational sampling remain contested.

A **catalytic triad** such as Ser-His-Asp in serine proteases is the archetype: histidine deprotonates serine, which attacks the carbonyl, and aspartate orients and polarizes the histidine. Catalytic sites are the most conserved positions in an enzyme family, which is both the basis of functional-site prediction (M-CSA is the curated reference) and the reason that mutating them is the standard negative control. Mechanistic modelling — QM/MM for barriers, free-energy methods for pathways — is the subject of Track D.

## Allostery

Binding at one site changes activity at another. Two limiting models, both still used: **MWC/concerted**, in which an oligomer switches between tense and relaxed states while preserving symmetry (the classical account of haemoglobin cooperativity, with Hill coefficient ~2.8 for O₂ binding), and **KNF/sequential**, in which ligand binding induces change subunit by subunit. The modern view extends both: allostery is a redistribution of a pre-existing conformational ensemble, and it can occur with no observable conformational change at all, purely through altered dynamics (entropic allostery, demonstrated in catabolite activator protein).

Allostery is the main druggable alternative to orthosteric inhibition — allosteric sites are less conserved across paralogues, so allosteric drugs can be more selective — and allosteric site prediction remains hard, with coevolution-based and MD-based approaches both in use. Engineered allostery (inserting a sensing domain to make an output conditional) is a standard synthetic-biology technique (Track F).

## Post-translational modification

Over 400 modification types are catalogued; a handful dominate biology and data.

- **Phosphorylation** on S/T/Y by ~500 human kinases, reversed by ~200 phosphatases. The principal signalling currency; over 100,000 human sites are reported, with a long tail of low-stoichiometry sites whose function is unestablished. Kinase-substrate assignment from sequence motif plus context is a standing prediction problem.
- **Ubiquitination** on lysine. Chain topology encodes the outcome: K48 chains target the proteasome, K63 chains signal in trafficking and DNA repair, and linear M1 chains act in NF-κB signalling. The E1/E2/E3 cascade and its subversion is the basis of targeted protein degradation (PROTACs, molecular glues, Ch. 200).
- **Glycosylation**, N-linked on the `N-X-S/T` sequon (X ≠ P) and O-linked on S/T. It is the most structurally complex modification, is non-templated and therefore heterogeneous, and is critical to antibody effector function and to the half-life of therapeutic proteins (Ch. 82).
- **Acetylation** on lysine, prominently on histone tails (Ch. 3) and extensively on metabolic enzymes.
- **Methylation**, **SUMOylation**, **lipidation** (myristoylation, palmitoylation, prenylation — membrane anchoring), **proteolytic maturation** (zymogen activation, signal-peptide cleavage), and **disulfide formation** in the oxidizing environment of the secretory pathway.

Modification state makes the proteome combinatorially larger than the genome and is largely absent from sequence-based models, which is one reason protein language models predict structure far better than they predict function (Ch. 79).

## Why sequence-to-structure became tractable

The decisive signal was **evolutionary covariation**: residues in contact co-vary across a protein family because a destabilizing substitution at one position is compensated at its partner. Extracting direct couplings from a multiple sequence alignment, after removing transitive correlations (direct coupling analysis, pseudo-likelihood methods), yields contact predictions accurate enough to fold a protein. That established the information was present in alignments; AlphaFold2 (Jumper et al., *Nature* 2021) then showed that an architecture which reasons jointly over the MSA and a pairwise representation, with an SE(3)-equivariant structure module and end-to-end training on coordinates, could reach experimental accuracy on most single-domain targets at CASP14.

Two consequences shape everything downstream. First, MSA depth is the dominant determinant of accuracy, so orphan proteins, designed proteins and fast-evolving regions are where predictors are weakest — and single-sequence models (ESMFold and successors) trade accuracy for speed and for independence from alignment availability (Ch. 22 for why the MSA itself is a bottleneck). Second, high-accuracy static structures do not deliver function: predicted structure has not translated into comparable gains in predicting binding affinity, catalytic activity, or the effect of a mutation on function, because those depend on ensembles, dynamics and chemistry that a single predicted conformation does not contain.
