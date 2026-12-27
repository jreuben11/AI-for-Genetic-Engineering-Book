# Chapter 130 - All-Atom and Complex Prediction

- [Why the monomer formulation had to change](#why-the-monomer-formulation-had-to-change)
- [AlphaFold3](#alphafold3)
- [The open ecosystem](#the-open-ecosystem)
- [Model disagreement](#model-disagreement)
- [Cost](#cost)
- [Consequences for engineering protein-nucleic acid interfaces](#consequences-for-engineering-protein-nucleic-acid-interfaces)

## Why the monomer formulation had to change

AlphaFold2 predicts a protein chain's atoms (Ch. 129). Most biology of engineering interest is not a single chain in vacuum: a transcription factor bound to DNA, an enzyme with its substrate and a metal ion, an antibody on an antigen, a ribonucleoprotein, a phosphorylated kinase. Each requires entities the monomer formulation cannot represent — nucleic acid chains, small molecules with arbitrary topology, ions, covalent modifications — and a residue-frame representation cannot express a ligand, which has no backbone to build frames from.

The second-generation co-folding models replace the frame-based structure module with a generative model over raw atom coordinates, which accommodates any chemical entity.

## AlphaFold3

AlphaFold3 (Abramson et al., *Nature* 2024) makes three changes to AlphaFold2.

**Reduced MSA processing.** The 48-block Evoformer is replaced by a shallower MSA module feeding a **Pairformer** stack that operates on the pair and single representations only. The MSA is still used but no longer dominates the computation, which reflects the empirical finding that most of the alignment's value is extracted early and the remainder of the work is geometric reasoning in the pair representation. The triangle operations (Ch. 129) are retained — metric consistency on the pair representation remains the architectural core.

**Diffusion structure head.** Coordinates are produced by a denoising diffusion model over atom positions, conditioned on the trunk's representations, run for roughly 200 denoising steps. The diffusion formulation is what generalises across chemistry: a ligand atom, a nucleotide atom and a protein side-chain atom are all just atoms with types, so there is no need for entity-specific geometric machinery. It also makes the model generative — sampling repeatedly gives multiple structures, which is a crude but real handle on conformational uncertainty that AlphaFold2 lacked.

**Cross-distillation.** A diffusion head trained on coordinates will confidently generate plausible-looking atoms in regions where the true structure is disordered — a diffusion model's job is to produce samples from the data distribution, and the data distribution contains no "absent" state. Training on predictions from AlphaFold2-class models, which mark disorder with low pLDDT and extended geometry, teaches the diffusion model to render disorder as disorder rather than as spurious structure. Hallucination in structured regions where none exists is the characteristic failure mode of diffusion-based structure prediction and the reason this step exists.

## The open ecosystem

AlphaFold3's weights were not initially released under terms permitting general use, which produced a set of open reimplementations and extensions: Boltz-1 and Boltz-2 (bioRxiv 2025.06.14.659707), Chai-1, Protenix, OpenFold3, ESMFold2. These are not merely clones — Boltz-2 in particular adds a capability AlphaFold3 does not have.

**Boltz-2** has four components: a trunk, a denoising module with steering, a confidence module, and an affinity module. Engineering choices in the trunk address the $O(N^3)$ triangle cost directly: bfloat16 mixed precision, the `trifast` triangle-attention kernel, and training crops scaled to 768 tokens.

*The affinity module* takes the predicted protein-ligand coordinates and the trunk's pair representation, refines them through a Pairformer focused on protein-ligand and intra-ligand interactions, and outputs a binding likelihood and an affinity value on a log10 µM, "IC50-like" scale. Training uses regression data from PubChem, ChEMBL and BindingDB ($K_i$, $K_d$, IC50, EC50), binary data from PubChem HTS screens, a CeMM fragment dataset and MIDAS, plus synthetic decoys at Tanimoto similarity below 0.3, with a Huber loss on absolute values and, weighted more heavily, on pairwise intra-assay differences, focal loss for classification, gradients detached from the trunk, and pocket cropping.

Weighting intra-assay pairwise differences above absolute values is the right response to the data: affinity measurements from different assays are not on a common scale (Ch. 15), so a model trained to predict absolute values learns inter-assay offsets, while a model trained to rank within an assay learns chemistry. Detaching gradients from the trunk prevents the affinity objective from degrading the structural representation.

*Reported affinity results.* Average Pearson $r = 0.66$ on the FEP+ 4-target subset (CDK2, TYK2, JNK1, P38), described as beating inexpensive physics methods and ML baselines and approaching FEP accuracy; approaching OpenFE performance on the 876-measurement OpenFE hit-to-lead set; outperforming all top-ranking CASP16 affinity participants out of the box on 140 pairs across two targets; $r > 0.55$ on 3 of 8 Recursion internal assays and limited on the other 5; over 1000$\times$ faster than FEP. On virtual screening, average precision nearly doubles against prior ML, ipTM and docking on MF-PCBA, with an enrichment factor of 18.4 at 0.5%; on a TYK2 screen, 8 of the top 10 hit-to-lead compounds and all 10 kinase-library compounds are predicted binders by ABFE estimates, with screen scores correlating with ABFE at $|R| = 0.74$.

The 3-of-8 result on internal assays is the one to weight. Public benchmarks are enriched for well-studied targets with abundant training data; a prospective internal series is the honest test, and there the model works for some targets and not others with no advance indication of which (Ch. 167).

*Structure accuracy.* Boltz-2 matches or moderately improves on Boltz-1 while lagging behind AlphaFold3 on the unseen PDB set and on antibodies; it beats Boltz-1 and the top challenge entries on Polaris-ASAP without fine-tuning or relaxation, and improves most on RNA and protein-DNA complexes.

*Other innovations.* Distillation from high-confidence AlphaFold2 monomer and Boltz-1 predictions across RNA, protein-DNA, ligand-protein and MHC complexes. Ensemble training on NMR and MD ensembles (MISATO, ATLAS, md-CATH) with aggregated distogram supervision, which is the first direct attack on the single-conformation limitation of Ch. 129. Per-token B-factor supervision from the trunk's final representation. Boltz-steering, which applies physics-based potentials during inference (Boltz-2x) to improve physical plausibility. And controllability: conditioning on experimental method (X-ray, NMR, MD), template conditioning with optional strict enforcement and native multimeric template support, and contact or pocket distance constraints.

Constraint conditioning is what makes these models usable for engineering rather than only for prediction. A design problem usually comes with known constraints — this residue contacts that ligand atom, these two chains form an interface — and a model that can be told them directly is far more useful than one that must be coaxed by MSA manipulation.

## Model disagreement

No single co-folding model is best across all complex types. Combining representations from several (AlphaFold3, Protenix, ESMFold2, OpenDDE; arXiv:2609.15552) outperforms any one of them, which is the standard signature of models with different, partially independent error modes.

Failures are also chemistry-specific in ways that averages conceal. On a benchmark of kinase-rich phosphoprotein crystal structures (bioRxiv 10.64898/2026.11.30.770179), Boltz-2's top-ranked sample contained a distorted phosphate group at 60 of 93 phosphosites, against 2 for Chai-1, 2 for Protenix-v1, 0 for OpenFold3, and 3 among the crystal structures themselves. A model with competitive aggregate accuracy can be systematically wrong about one chemical group, and if that group is the one a project cares about, the aggregate number is worthless.

```python
# Multi-model consensus with per-entity confidence. Run several co-folding models and
# treat disagreement as the uncertainty estimate the individual confidences understate.
import numpy as np
from itertools import combinations

def consensus_report(predictions: dict[str, dict]):
    """predictions: {model_name: {"coords": (A,3), "plddt": (A,), "iptm": float}}
    Assumes a common atom ordering. Pairwise RMSD after Kabsch superposition is the
    cross-model agreement; low agreement with high individual confidence is the
    diagnostic for a shared-architecture artefact or a genuinely ambiguous pose."""
    def kabsch_rmsd(P, Q):
        Pc, Qc = P - P.mean(0), Q - Q.mean(0)
        U, _, Vt = np.linalg.svd(Pc.T @ Qc)
        d = np.sign(np.linalg.det(U @ Vt))
        R = U @ np.diag([1, 1, d]) @ Vt
        return float(np.sqrt(((Pc @ R - Qc) ** 2).sum(1).mean()))

    names = list(predictions)
    pair = {f"{a}|{b}": kabsch_rmsd(predictions[a]["coords"], predictions[b]["coords"])
            for a, b in combinations(names, 2)}
    return {"pairwise_rmsd": pair,
            "max_disagreement": max(pair.values()) if pair else 0.0,
            "mean_iptm": float(np.mean([predictions[n]["iptm"] for n in names])),
            "min_plddt": float(min(predictions[n]["plddt"].min() for n in names))}
```

## Cost

Diffusion structure heads run ~200 denoising steps, which dominates inference. Few-step distilled samplers (Blitz, arXiv:2610.23703, for the AlphaFold3 and Boltz-2 diffusion modules) compress this substantially, and the distinction matters for screening: ranking $10^5$ ligands with a 200-step diffusion model is infeasible, which is why practical pipelines use docking to generate poses and reserve co-folding for rescoring a shortlist (BoltzDock, bioRxiv 10.64898/2026.12.18.775133; Ch. 164).

## Consequences for engineering protein-nucleic acid interfaces

The direct relevance to this book is that co-folding models predict protein-DNA and protein-RNA complexes, and Boltz-2 improves most on exactly those classes. Designing a DNA-binding protein (Ch. 144) requires scoring whether a designed protein binds a specified DNA sequence in a specified register, which was not possible with AlphaFold2 and is now possible with measurable if imperfect accuracy.

Three cautions carry into that use. Protein-nucleic acid accuracy remains lower than protein-protein, which is itself lower than monomer. Base-specific recognition — whether the protein reads this base rather than that one — depends on hydrogen-bond geometry at a precision near the models' error. And the predicted complex is one conformation of a system that in reality samples many registers along the DNA, so the prediction answers "can this complex exist" rather than "is this the dominant bound state".
