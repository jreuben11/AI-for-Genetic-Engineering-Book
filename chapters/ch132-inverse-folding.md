# Chapter 132 - Inverse Folding

- [The problem](#the-problem)
- [ProteinMPNN](#proteinmpnn)
- [LigandMPNN](#ligandmpnn)
- [ESM-IF](#esm-if)
- [The design loop](#the-design-loop)
- [Current directions](#current-directions)

## The problem

Given a backbone — the N, C$\alpha$, C, O coordinates of every residue, with no side chains and no sequence — produce an amino acid sequence that folds to it. This is the second half of every structure-based design pipeline: a generative model proposes a backbone (Ch. 137, Ch. 138), and an inverse folding model supplies the sequence that will realise it.

The problem is better posed than folding. Many sequences fold to the same backbone, so the model estimates $p(\text{sequence} \mid \text{backbone})$ over a large solution set rather than searching for a unique answer, and sampling from that distribution is the design operation.

## ProteinMPNN

ProteinMPNN (Dauparas et al., *Science* 2022) is a message-passing neural network with 3 encoder layers, 3 decoder layers and 128 hidden dimensions, operating on a graph of residues connected to their 32-48 nearest C$\alpha$ neighbours — performance saturates in that range.

**Features.** Interatomic distances between N, C$\alpha$, C, O and a **virtual C$\beta$** placed from the other backbone atoms by ideal geometry. The virtual C$\beta$ is the single most consequential feature choice: it points in the direction the side chain will go, so the network reasons about where a residue's bulk must fit without needing a side chain to exist. Replacing earlier C$\alpha$-only distances, frame orientations and dihedrals with this distance set raised native sequence recovery from 41.2% to 49.0% in the published ablation. Multi-chain inputs add relative positional encoding capped at $\pm$32 residues plus a binary same-chain/different-chain indicator.

**Decoding.** Autoregressive and order-agnostic: the decoding order is sampled uniformly from all permutations. This is what makes the model usable for design rather than only for benchmark recovery. A fixed left-to-right decoder cannot condition on residues to the right, so a partially specified sequence — a fixed catalytic residue, a conserved interface, a tag — cannot be used as context. With random decoding order, any subset of positions can be fixed and the rest generated conditioned on them. Positions can also be tied across chains or repeats, with unnormalised probabilities averaged before sampling, which is how symmetric oligomers and repeat proteins are designed with sequence identity enforced between copies.

**Backbone noise.** Gaussian noise of std 0.02 Å during training improved recovery on AlphaFold-predicted backbones while reducing it on unperturbed PDB structures; larger noise (0.3 Å) produced more sequences that AlphaFold folds back to the target. This is the central practical trade-off of the model. Designed and predicted backbones have geometry that is slightly off from crystallographic ideality, and a model trained on exact PDB coordinates learns to exploit sub-angstrom detail that a designed backbone does not have. Training with noise forces reliance on coarser, more robust features. For designed backbones the higher-noise checkpoints are the correct default, despite scoring worse on the benchmark.

**Data.** Single-chain models trained on 19,700 high-resolution PDB chains split 80/10/10 by CATH topology; the main model on PDB assemblies as of Aug 2021, X-ray or cryo-EM better than 3.5 Å, under 10,000 residues.

**Recovery.** On 402 monomer backbones, 52.4% native sequence recovery against Rosetta's 32.9%, at ~1.2 s versus 258.8 s per CPU for a 100-residue protein.

**Experimental validation** is what established the method, and it is unusually direct. Of 96 ProteinMPNN designs on hallucinated AlphaFold backbones expressed in *E. coli*, 73 were soluble and 50 had the target oligomeric state by SEC; the original AlphaFold-generated sequences for the same backbones were mostly insoluble, with median soluble yield 9 mg/L against 247 mg/L after redesign. A redesigned 130-residue $\alpha/\beta$ monomer (PDB 8CYK) matched its design model at 2.35 Å RMSD with a CD spectrum essentially unchanged at 95 °C. Of 18 C5/C6 cyclic oligomer designs, 88% were soluble and 27.7% had the correct oligomeric state, against 0 of 10 for Rosetta. For tetrahedral nanoparticles, 13 of 76 sequences across 27 backbones assembled at the expected ~1 MDa, with one crystal structure matching at 1.2 Å C$\alpha$ RMSD over two subunits. A ProteinMPNN redesign of a Rosetta SH3-binding scaffold bound Grb2 strongly by biolayer interferometry, abolished by mutating two asparagines to aspartates.

The 27-fold yield improvement is the number that matters. The backbones were unchanged; only the sequence design method differed. Sequence design, not backbone generation, was the binding constraint on experimental success for that generation of methods.

## LigandMPNN

ProteinMPNN sees only protein backbone atoms, so a residue lining a binding pocket is designed as though the pocket were empty — which produces a well-packed protein core where a ligand should be. LigandMPNN (Dauparas et al., *Nat. Methods* 2025) adds non-protein context: small molecules, nucleotides, metals and other non-protein atoms.

**Encoding.** Ligand atoms are graph nodes initialised with one-hot chemical element types, with edges carrying interatomic distances. Each residue attends to its 25 closest ligand atoms measured from the virtual C$\beta$. Protein-ligand edges encode distances between backbone atoms (N, C$\alpha$, C, O, C$\beta$) and ligand atoms. Two protein-ligand encoder blocks first update the ligand graph, then pass information into the protein graph, with ligand influence limited to roughly 10 Å. Element identity alone, without bond topology or partial charges, is a deliberately thin chemical representation — enough to distinguish a metal from a carbon, not enough to reason about hydrogen-bond donors and acceptors, which is where its accuracy limit sits.

Training adds 0.1 Å Gaussian coordinate noise to limit memorisation of native sequence from backbone geometry, uses PDB assemblies better than 3.5 Å with 30% sequence-identity clustering, and optionally provides side-chain atoms from 2-4% of residues as extra context — a mechanism that at inference time pins known functional-site side chains while the rest is designed.

**Side-chain packing.** A separate network predicts four $\chi$ angles per residue after sequence design, outputting a mixture of three circular normal distributions per angle plus side-chain coordinates with log-probability scores. Predicting a mixture rather than a point estimate is correct for rotamers, which are genuinely multimodal.

**Recovery near context** (median, residues within 5 Å):

| Context | LigandMPNN | ProteinMPNN | Rosetta |
|---|---|---|---|
| Small molecules | 63.3% | 50.4% | 50.4% |
| Nucleotides | 50.5% | 34.0% | 35.2% |
| Metals | 77.5% | 40.6% | 36.0% |

The metal row is the clearest demonstration. A metal site is a precise geometric arrangement of histidines, cysteines, aspartates and glutamates; without the metal present there is nothing in the backbone to indicate that such an arrangement is required, and both ProteinMPNN and Rosetta recover ~40% and ~36%. Told the metal is there, LigandMPNN recovers 77.5%. The nucleotide row is what makes protein-DNA interface design feasible (Ch. 144): recovery rises from ~34% to 50.5%.

$\chi_1$ recovery within 10° of native near small molecules is 86.1% against Rosetta's 76.0%; $\chi_3$ and $\chi_4$ remain difficult for all methods. Most packing accuracy comes from protein context — the ligand-free variant performs only slightly worse — so the packing network is largely solving a rotamer problem, not a ligand-recognition problem.

**Validation.** Over 100 designed protein-DNA and protein-small-molecule interfaces were shown experimentally to bind their targets, with crystal structures close to the design models. A Rosetta-designed rocuronium binder that showed no binding was rescued by redesign, and a cholic acid binder's affinity improved roughly 100-fold. LigandMPNN runs about 250$\times$ faster than Rosetta and needs no custom energy-function parameters for new compounds — the latter being the practical reason it displaced Rosetta for ligand-binding design, since parameterising a novel ligand for a physics-based force field is slow expert work.

The authors' stated caution — be careful with ligands containing elements rarely or never seen in the PDB — follows directly from the one-hot element encoding. An element the model has not seen has no meaningful embedding.

## ESM-IF

ESM-IF (Hsu et al., ICML 2022) takes the data-scarcity problem head on. The PDB holds ~$10^5$ structures; ESM-IF trains on ~12 million AlphaFold2-predicted structures for UniRef50 sequences, a hundredfold larger structural corpus obtained by accepting predicted rather than experimental geometry. The architecture is a geometric vector perceptron GNN encoder feeding a sequence-to-sequence transformer, with native recovery around 51%, comparable to ProteinMPNN's 52.4% on a different evaluation set.

The lesson is the same as AlphaFold2's self-distillation and Boltz-2's distillation (Ch. 129, Ch. 130): where structural data are the bottleneck, high-confidence predicted structures are a usable substitute, and the resulting model is robust to the kind of imperfect geometry that designed backbones have — for the straightforward reason that its training set consisted of imperfect geometry.

## The design loop

Inverse folding is run as a sampler, not as a predictor, and its output is filtered by refolding.

```python
import numpy as np, subprocess, json

def design_and_filter(pdb_path, n=64, temperature=0.1, fixed=None, ligand=True):
    """Sample sequences for a backbone, then keep those that refold to it.
    The self-consistency filter, not the recovery metric, is what predicts success."""
    cmd = ["python", "run.py", "--pdb_path", pdb_path,
           "--model_type", "ligand_mpnn" if ligand else "protein_mpnn",
           "--number_of_batches", str(n // 8), "--batch_size", "8",
           "--temperature", str(temperature), "--out_folder", "out"]
    if fixed:                                  # e.g. "A12 A45 A103" catalytic residues
        cmd += ["--fixed_residues", fixed]
    subprocess.run(cmd, check=True)
    return [r["seq"] for r in json.load(open("out/seqs.json"))]

def self_consistency(seqs, target_coords, fold_fn, ca_rmsd_fn):
    """scTM / scRMSD: fold each design and compare to the target backbone.
    scRMSD < 2 A and pLDDT > 80 is the conventional pass for a designed monomer."""
    out = []
    for s in seqs:
        pred = fold_fn(s)                      # ESMFold for throughput, AF2 for accuracy
        out.append({"seq": s,
                    "plddt": float(np.mean(pred["plddt"])),
                    "scrmsd": ca_rmsd_fn(pred["coords"], target_coords)})
    return sorted(out, key=lambda r: (r["scrmsd"], -r["plddt"]))
```

Sampling temperature sets the quality-diversity trade-off. Temperature 0.1 gives near-argmax sequences with high refolding success and low diversity; 0.3 and above gives diversity at the cost of pass rate. For a campaign testing $10^2$ constructs, low temperature with many backbones beats high temperature on few.

**Recovery is not success.** Native sequence recovery measures agreement with one solution to a problem that has many, and a design that recovers 40% of the native sequence may fold and function better than one that recovers 60%. The metrics that predict experimental outcomes are self-consistency (does a structure predictor fold the designed sequence back to the target) and the wet-lab pass rates quoted above. The circularity in this is real and discussed in Ch. 136: a design scored by refolding is scored by a model, and designer and oracle are both trained on the PDB.

## Current directions

Several limitations of the MPNN formulation are under active attack. Autoregressive decoding over $L$ positions takes $O(L)$ sequential steps, which assignment flow matching (arXiv:2612.22708) and Dirichlet flow matching (Ch. 139) replace with a fixed number of parallel refinement steps. The sparse $k$-nearest-neighbour ligand graph discards geometry that a dense pair encoder retains, which is UMA-Inverse's argument for distogram-supervised dense pair encoding (arXiv:2607.07866). Complexes need joint reasoning over all components, which ComplexMPNN targets (arXiv:2612.27676). Designing for a conformational *population* rather than a single structure — necessary for antibodies and GPCRs — is Ensemble-IF's objective (arXiv:2612.08313). And evolutionary priors can be combined with structural ones, which is SymFold's approach (arXiv:2609.01353) and the inverse-folding analogue of Ch. 128's conclusion that alignments and learned priors are complements rather than substitutes.
