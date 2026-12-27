# Chapter 166 - Co-Folding Models

- [Architecture](#architecture)
- [What co-folding changes](#what-co-folding-changes)
- [The generalization audit: Runs N' Poses](#the-generalization-audit-runs-n-poses)
- [Confidence, and why structural agreement beats it](#confidence-and-why-structural-agreement-beats-it)
- [Known failure modes](#known-failure-modes)
- [Where co-folding belongs in a workflow](#where-co-folding-belongs-in-a-workflow)

Docking (Ch. 164) places a ligand into a fixed receptor. Co-folding predicts the protein and the ligand together from sequence and SMILES, so both reorganize. The architecture is AlphaFold's, extended to arbitrary chemical components; the open question is whether the resulting predictions carry information about *this* complex or reproduce complexes seen in training.

## Architecture

AlphaFold3 (Abramson et al., 2024) generalized AlphaFold2 to protein, nucleic acid, ligand, ion and modified-residue inputs. The changes from AF2 that matter:

- **The structure module is replaced by a diffusion module** operating directly on atom coordinates, rather than on residue frames with a separate side-chain predictor. This is what allows arbitrary chemistry: a ligand is just more atoms.
- **The Evoformer is replaced by a lighter Pairformer** with reduced MSA processing; the MSA is used in a shallower module and the pair representation carries more of the load.
- **Training uses a diffusion loss over randomly cropped structures**, with cross-distillation from AF2 predictions to suppress hallucinated disorder.
- **Confidence heads** predict pLDDT, PAE, PDE and pTM/ipTM, plus a ligand-specific LDDT-PLI analogue.

The open reimplementations and successors:

- **Boltz-1** (MIT, 2025): open weights and open training code, architecture close to AF3. **Boltz-1x** adds inference-time *diffusion steering* — physical potentials applied during sampling — which substantially improves physical validity. **Boltz-2** scales training data and adds explicit affinity heads (Ch. 167) plus support for conditioning on experimental method and template.
- **Chai-1** (Chai Discovery, 2024): similar architecture, strong on protein–ligand, supports restraint conditioning.
- **Protenix** (ByteDance, 2025): open AF3 reproduction with its own training recipe.
- **RoseTTAFold All-Atom** (Baker lab): an earlier all-atom formulation with a different backbone.

```python
# Boltz: a YAML job specification, one protein chain plus one ligand.
# pip install boltz
yaml_spec = """
version: 1
sequences:
  - protein:
      id: A
      sequence: MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ...
  - ligand:
      id: L
      smiles: 'CC(=O)Oc1ccccc1C(=O)O'
properties:
  - affinity:
      binder: L
"""
# boltz predict job.yaml --use_msa_server --diffusion_samples 25 --recycling_steps 3
```

Run $\ge 5$ seeds $\times$ 5 diffusion samples. The treatment of confidence below explains why this is not optional.

## What co-folding changes

**Reciprocal reorganization.** Docking cannot open a cryptic pocket or rotate a gatekeeper side chain. Co-folding can, in principle, because the protein coordinates are free. The practical question is whether it does.

The prospective Mac1 study (Ch. 167) answers it for one well-characterized case: across 551 ligands bound to the SARS-CoV-2 NSP3 macrodomain, with 489 of sufficient quality to score and all determined after the models' training cut-offs, AF3, Boltz-2 and Chai-1 each reproduced **more than 50% of ligand poses to better than 2 Å RMSD**. But the conformational rearrangements that actually stabilize ligand binding in this system — a peptide flip and a large loop opening — were **not recapitulated**. The models get the ligand roughly right in the conformation they already know and do not predict the receptor's response.

Targeted fine-tuning can teach ligand-induced conformational states (bioRxiv 10.64898/2026.09.21.752570), and a parallel benchmark found modern predictors show inconsistent recovery of alternative conformations generally (bioRxiv 10.64898/2026.07.10.737860). The capability is in the architecture; it is not in the trained weights by default.

**No pocket definition required.** Docking needs a binding site. Co-folding takes sequence and SMILES. This is a genuine operational advantage for targets with no structure and no obvious site, and a liability when the model places the ligand at a surface site that happens to resemble a training complex — the Mac1 and 3CLPro evaluations both report substantial fractions of ligands placed away from the native site (Ch. 167).

**Cost.** Co-folding runs at roughly $10^1$–$10^2$ seconds per complex per GPU, against $10^{-2}$–$10^0$ CPU-seconds for docking. One to four orders of magnitude slower depending where in each range the comparison falls, which excludes it from primary screening and admits it for hit-list rescoring at the $10^3$–$10^4$ scale (Ch. 169 discusses the hybrid designs, e.g. BoltzDock, that combine docking-generated poses with co-folding scoring).

## The generalization audit: Runs N' Poses

The benchmark that settled how to evaluate these models is Runs N' Poses (Škrinjar et al.), hosted on Polaris. Construction, which is the part worth copying:

- 2,600 protein–ligand systems covering 3,047 proper ligands (ions and crystallization artefacts excluded).
- Built by the PLINDER ingestion pipeline from PDB entries released **after 30 September 2021** — the training cut-off of the evaluated methods — up to 9 January 2025.
- Filters: X-ray, resolution ≤ 3.5 Å, R-free ≤ 0.45, 3–50 PLIP interactions, no covalent ligands.
- Clustered at 80% sequence identity, one system per redundancy cluster.
- Success defined as ligand RMSD < 2 Å **and** LDDT-PLI > 0.8.
- 25 models per system (5 seeds × 5 diffusion samples) for AF3, Chai-1, Protenix and Boltz-1; additionally AF3 without templates, Boltz-1x, RoseTTAFold All-Atom, and Boltz-2 (whose cut-off is 1 June 2023).

Findings:

- **Accuracy correlates with similarity to the training set** for all four main methods. AF3 had a slight edge; the trend was identical across methods.
- **More data did not fix it.** Boltz-2, trained on more than 25,000 additional PDB entries, did not generalize better than Boltz-1.
- **Data scarcity is the mechanism.** After removing prevalent ligands — those with more than 100 analogous occurrences in training — success rose more linearly with similarity, and the successes in the low-similarity bins were mostly cofactor-like, amino-acid-like or nucleotide-like ligands.
- **The benchmarks are mostly familiar territory.** 75% of Runs N' Poses system ligands have SuCOS–pocket similarity above 50 to the training set; for PoseBusters the figure is 87%.
- **The pocket is not the bottleneck.** Pocket residues were usually recovered correctly; failures are wrong ligand poses in correctly identified, familiar pockets.
- **Sampling and ranking both limit accuracy.** The top-ranked model was usually not much better than a random pick from the 25, and even the best-scored model did not flatten the accuracy-versus-similarity curve — the correct pose was often never sampled.
- **Physical validity is similar across similarity bins** (67.2% vs 72.2% of successful predictions PB-valid in the 0–50 and 50–100 similarity bins). Boltz-1x's diffusion steering greatly improved physical validity without changing the memorization trend.
- **The conventional similarity thresholds are inadequate.** Neither 40% sequence identity nor 85% Morgan-fingerprint similarity catches the memorization cases.
- **A template transplant is competitive.** Simply transplanting the ligand from the most similar training complex performed close to AF3 in the higher-similarity bins.

That last point is the benchmark that any co-folding claim must beat, and it is the one most often omitted:

```python
def template_transplant_baseline(query_seq, query_smiles, training_complexes):
    """Find the most similar training complex and copy its ligand pose over.
    Any co-folding result that does not beat this is consistent with memorization."""
    best = max(training_complexes,
               key=lambda c: (seq_identity(query_seq, c.sequence),
                              tanimoto(query_smiles, c.ligand_smiles)))
    return align_and_transplant(best, query_seq, query_smiles)
```

## Confidence, and why structural agreement beats it

Co-folding models emit confidence scores — pLDDT, PAE, pTM, ipTM, and ligand-specific variants — and users rank predictions by them. The evidence says this barely helps.

Broster et al. (arXiv:2611.27058, Oxford and CCDC) evaluated seven co-folding models and found:

- **Confidence-based selection offers little improvement over picking a prediction at random.** For roughly three-quarters of structures, the predictions in an ensemble are either all correct or all incorrect, so ranking cannot change the outcome.
- **High confidence does not reliably separate correct top-ranked predictions from incorrect ones.**
- **Structural agreement among predictions is a better indicator.** Their CORE Score (Concentration of Repeated Ensembles) combines cluster tightness with ensemble support and achieves mean ROC AUC of **0.866** for top-1 success and **0.838** for oracle success, against **0.757** and **0.759** for ipTM.
- CORE Score also beats training-set similarity measures — ligand Tanimoto, protein sequence identity, and Runs N' Poses similarity — and requires no experimental ligand pose and no separately trained uncertainty model.

Independent work on Boltz-2's confidence distributions found them compressed to the point of uselessness: across 16,780 3CLPro ligands and 21,702 TNKS2 ligands, *all* scored above 0.8 and ~90% above 0.9, with discriminatory power only above a 0.95 threshold (Ch. 167).

The operational conclusion: **run an ensemble and measure its self-consistency.** This is cheap, model-agnostic, and currently the best available reliability signal.

```python
import numpy as np
from itertools import combinations

def ensemble_agreement(poses, aligner):
    """Mean pairwise symmetry-corrected ligand RMSD over an ensemble of predictions.
    Tight clusters (low value) predict success far better than ipTM does."""
    rms = [aligner(a, b) for a, b in combinations(poses, 2)]
    rms = np.asarray(rms)
    return {"mean_pairwise_rmsd": float(rms.mean()),
            "frac_within_2A": float((rms < 2.0).mean()),
            "largest_cluster_frac": largest_cluster_fraction(poses, aligner, 2.0)}
```

## Known failure modes

- **Hallucinated complexes.** Adversarial mutation of binding-site residues to fill the pocket — so that binding is physically impossible — still yields confident poses. The model is not evaluating the interaction.
- **Ligand chemistry drift.** Boltz-2 predicted ligand geometries systematically deviate in saturation state from the input SMILES: ring systems become more unsaturated (saturated pyrrolidinyl rendered as aromatic pyrrolyl), aliphatic chains more saturated (vinyl rendered as ethyl). Attributed to training-set geometry priors — planar conjugated rings, relaxed tetrahedral chains. This changes shape, sterics, electrostatics and hydrogen-bonding capacity, and it means a co-folded pose must be checked against its input chemistry before use (PoseBusters' identity check does exactly this).
- **Conformational-change blindness**, as above.
- **Macrocycles and peptides** are a distinct regime; cyclic-peptide evaluations on curated target sets find published performance figures optimistic (PRETZEL, arXiv:2611.31708).
- **Apo pockets collapse.** Co-folding a target with no bound ligand often yields an occluded site, so co-folding is not a reliable substitute for an apo structure.
- **Cofactors and metals** are frequently misplaced unless supplied explicitly; supply them as explicit components.

## Where co-folding belongs in a workflow

**Use it for:**
- Generating a complex hypothesis when no structure exists and docking has no site to aim at.
- Rescoring a docking hit list at the $10^3$–$10^4$ scale, where its errors are substantially independent of the docking score's (Ch. 167).
- Systems with multiple components — protein, nucleic acid, ion, cofactor, modified residue — which docking cannot represent.
- Producing receptor conformations to feed ensemble docking.

**Do not use it for:**
- Primary screening at library scale (too slow; see Ch. 169's hybrid designs instead).
- Any quantitative claim about a target dissimilar to its training distribution, unless the ensemble agrees tightly.
- Apo-structure prediction.
- Replacing an experimental structure. A co-folded pose is a hypothesis with a measurable reliability indicator, and the indicator is ensemble agreement, not the model's own confidence.

**Protocol.** Supply all cofactors, metals and known waters explicitly. Run $\ge 5$ seeds $\times$ 5 diffusion samples. Compute ensemble agreement and use it, not ipTM, to gate. Run PoseBusters on every pose, including the chemical-identity check against the input SMILES. Compare against a template-transplant baseline and report training-set similarity. Relax the final pose with physics (Ch. 165) before using it for design.
