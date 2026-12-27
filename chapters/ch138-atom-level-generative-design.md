# Chapter 138 - Atom-Level Generative Design

- [What the frame representation cannot say](#what-the-frame-representation-cannot-say)
- [RFdiffusion2: atomized, unindexed motifs](#rfdiffusion2-atomized-unindexed-motifs)
- [RFdiffusion3: free-atom diffusion](#rfdiffusion3-free-atom-diffusion)
- [Latent and search-based extensions](#latent-and-search-based-extensions)
- [Practical pipeline](#practical-pipeline)

## What the frame representation cannot say

A catalytic site is a statement about atoms: this histidine's N$\epsilon$2 is 3.0 Å from that serine's O$\gamma$, which is 2.7 Å from the substrate's carbonyl carbon. A backbone-frame generator (Ch. 137) represents residues, not atoms, so such a specification must be converted into a backbone specification before it can be used — which requires choosing a rotamer for each catalytic residue (so that a backbone position implies the desired side-chain atom position) and choosing which sequence index each catalytic residue occupies in the designed protein. Both choices are combinatorial, both are made outside the model, and both are usually wrong.

RFdiffusion2 and RFdiffusion3 remove each of these requirements in turn.

## RFdiffusion2: atomized, unindexed motifs

RFdiffusion2 (bioRxiv 2025.04.09.648075) makes two changes to the motif specification.

**Atomization.** Residues are represented either as backbone frames or as *atomized* heavy-atom coordinates, and for atomized residues the model learns the distribution of side-chain poses. At inference the user supplies coordinates for the individual functional-group atoms — the atomic motif — with no inverse rotamer sampling. The specification is now the thing the chemistry actually requires.

**Unindexed motifs.** During training some residues are duplicated with their index features removed, creating *unindexed* residues; at inference the model infers sequence indices, so the user need not assign the catalytic residues to positions in the designed chain. The matching emerges over the generative trajectory: C$\alpha$ distances between unindexed atomized residues and the backbone residues they eventually superimpose on shrink over the flow trajectory until they coincide, learned with no auxiliary loss for the matching.

This is the conceptual advance. Earlier pipelines made motif-to-position assignment a discrete search before generation; RFdiffusion2 makes it part of the continuous generative process, so the model decides where in the chain each catalytic atom should sit while deciding what the chain is.

**Training.** Flow matching rather than DDPM: Gaussian probability paths for $\mathbb{R}^3$ atoms and Riemannian flow matching on SE(3) frames following FrameFlow (Ch. 139). The model trains stably from random initialisation with no auxiliary losses and no self-conditioning — notable against RFdiffusion, which needed both plus RoseTTAFold pretraining. Training data are PDB protein, small-molecule, metal and covalently-modified complexes, with motifs resampled every step. *Stochastic centering* adds a small random translation to the centred structure so the model can refine motif placement rather than assume it is already correct, and an ORI pseudo-atom sets the approximate scaffold centre of mass. Ligand relative-solvent-accessibility labels are supplied 50% of the time, giving optional control over how buried the ligand is. Training took 17 days on 24 A100 GPUs.

**The AME benchmark.** 41 active sites from M-CSA cross-referenced with PARITY, spanning EC classes 1-5, with protein components taken as random connected atom subsets from the catalytic residues. For each case 100 backbones are generated, LigandMPNN designs 8 sequences per backbone, and Chai-1 predicts structures. Success requires catalytic-residue heavy-atom RMSD below 1.5 Å after backbone alignment for at least one sequence, and no ligand clashes under 1.5 Å.

RFdiffusion2 solves 41 of 41; the RFdiffusion baseline — sampling inverse rotamers and indices, with the ligand replaced by an attractive-repulsive potential — solves 16 of 41. Difficulty tracks the number of disconnected residue islands in the motif, and RFdiffusion2 handles up to 7. Successful designs have TM-scores of about 0.5-0.6 to their closest PDB structures, so the scaffolds are novel rather than retrieved.

An ablation on four cases establishes the counterintuitive result that *inferring* rotamers and indices works better than supplying the native ones, with naive sampling worst and producing no successes at 4 islands. The model's inferred assignment beats the crystallographic ground truth, because the native rotamer and index are optimal in the native scaffold and the design is a different scaffold.

**Experimental results** across four reactions, which are the numbers that matter for calibrating what atom-level scaffolding buys:

| Reaction | Theozyme source | Designs tested | Functional | Best $k_{\mathrm{cat}}/K_M$ |
|---|---|---|---|---|
| Retroaldolase | PDB 5AN7 | 96 (IVTT) | 4 | - |
| Cysteine hydrolase | PDB 1PPN | 48 | - | ~248 M$^{-1}$s$^{-1}$ |
| Zinc hydrolase, 4MU-butyrate | DFT theozyme | - | 3 | 77 M$^{-1}$s$^{-1}$ |
| Zinc hydrolase, 4MU-phenylacetate | DFT theozyme | - | 5 | 16,000 M$^{-1}$s$^{-1}$ |
| Zinc hydrolase + Glu general base | DFT theozyme | 96 | 11 | 53,000 M$^{-1}$s$^{-1}$ |

The most active design for each reaction is structurally distinct from anything in the PDB. The last row is the informative one: adding a glutamate general base to the theozyme raised functional designs from a handful to 11 of 96 and $k_{\mathrm{cat}}/K_M$ to 53,000 M$^{-1}$s$^{-1}$. The change was to the *specification*, not to the model. The authors' stated limitation is the same point from the other side: designed enzymes remain far less active than natural ones, and theozymes may omit interactions needed for high activity. The binding constraint on enzyme design has moved from whether a scaffold can hold a given set of atoms — now solved — to whether the right atoms are known to specify (Ch. 141).

## RFdiffusion3: free-atom diffusion

RFdiffusion3 (Butcher et al., bioRxiv 2025.09.18.676967) generates protein structures in the context of ligands, nucleic acids and arbitrary non-protein constellations of atoms, modelling all polymer atoms explicitly. Because everything is atoms, conditioning on complex sets of atom-level constraints is both simpler and more effective than in the frame-based formulation, including for enzyme design. The authors report better performance than prior methods on several in-silico benchmarks at one-tenth the computational cost, and experimentally characterise designed DNA-binding proteins and cysteine hydrolases.

The architectural trajectory across the three generations is the same one AlphaFold2 to AlphaFold3 took (Ch. 130), for the same reason. A residue-frame representation is an excellent inductive bias for proteins and cannot express anything that is not a residue. Once the design problem includes ligands, metals, nucleic acids and covalent modifications, the representation has to become atoms, and the architecture has to become something that can diffuse a variable-size set of typed atoms. The cost is losing the backbone-geometry prior that frames encode for free; the compensation is that the model can be told exactly what it must build around.

Designed DNA-binding proteins are the direct consequence for this book: a protein-DNA interface is a set of atom-level constraints between amino-acid side chains and specific bases, which the frame representation could not express at all (Ch. 144).

## Latent and search-based extensions

Three directions extend the same machinery.

**Latent reasoning.** RFD4-Proteina (bioRxiv 10.64898/2026.11.12.766037) performs design in a learned latent space rather than directly in coordinate space, which increases the complexity of problems that can be posed to a design model by making the generative trajectory cheaper per step. Latent generative search (bioRxiv 10.64898/2026.09.12.751118) is the related approach for designing binders to polar, solvent-exposed epitopes and small flexible ligands — the target classes where surface-complementarity design fails because the surface is hydrated and mobile.

**Proposal-verification search.** ProteoCraft (arXiv:2611.03963) reframes design as search with explicit proposal and verification steps rather than as single-shot sampling plus filtering, which exposes the compute-versus-quality trade-off as a search budget. This is the same structural insight as Evo 2's epigenome design result (Ch. 119) — design quality improves with inference compute on a measurable curve — and it makes the filtering stack (Ch. 136) part of the generative loop rather than a post-process.

**Reinforcement post-training.** Adapting a pretrained all-atom generator toward biophysical objectives by RL is expensive because every gradient step requires rolling out a long denoising trajectory, and the methods that make it affordable — endpoint rewards and supervision on designs found by reward-guided search — are what currently steers atom-level generators toward measured objectives (Ch. 143).

## Practical pipeline

```python
import subprocess, json, glob, os

def scaffold_atomic_motif(motif_pdb, ligand_sdf, out_dir, n_backbones=100,
                          n_seqs_per_bb=8, buried_frac=0.8):
    """Atom-level scaffolding: motif atoms specified directly, indices inferred.
    The ligand is present as real atoms, not as an external potential."""
    os.makedirs(out_dir, exist_ok=True)
    subprocess.run([
        "python", "run_inference.py",
        f"inference.input_pdb={motif_pdb}",
        f"inference.ligand={ligand_sdf}",
        f"inference.num_designs={n_backbones}",
        f"inference.output_prefix={out_dir}/bb",
        f"contigmap.contigs=[60-120]",              # scaffold length range, motif unindexed
        f"potentials.ligand_rasa={1.0 - buried_frac}",
    ], check=True)

    designs = []
    for bb in sorted(glob.glob(f"{out_dir}/bb_*.pdb")):
        subprocess.run(["python", "run_ligandmpnn.py", "--pdb_path", bb,
                        "--model_type", "ligand_mpnn",
                        "--batch_size", str(n_seqs_per_bb),
                        "--fixed_residues_from_pdb", motif_pdb,
                        "--out_folder", f"{out_dir}/seqs"], check=True)
        designs += [{"backbone": bb, "seq": r["seq"]}
                    for r in json.load(open(f"{out_dir}/seqs/seqs.json"))]
    return designs

def ame_pass(pred_coords, motif_atoms, ligand_atoms,
             motif_rmsd_cut=1.5, clash_cut=1.5):
    """The active-site scaffolding criterion: catalytic heavy-atom RMSD after
    backbone alignment, plus no ligand clash. Both conditions, not either."""
    import numpy as np
    rmsd = float(np.sqrt(((pred_coords[motif_atoms["idx"]] -
                           motif_atoms["xyz"]) ** 2).sum(1).mean()))
    d = np.linalg.norm(pred_coords[:, None] - ligand_atoms[None], axis=-1)
    return {"motif_rmsd": rmsd, "min_ligand_dist": float(d.min()),
            "pass": rmsd < motif_rmsd_cut and d.min() >= clash_cut}
```

The ligand relative-solvent-accessibility control is worth exposing as a parameter in any wrapper. A fully buried ligand gives the tightest active site and the worst substrate access; a partially exposed one allows turnover. Enzyme design requires a bound state *and* a path in and out, and burial fraction is the only handle the generator offers on the second.
