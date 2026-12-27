# Chapter 208 - Generative Ensemble Prediction

- [Retraining the predictor as a generative model](#retraining-the-predictor-as-a-generative-model)
  - [AlphaFlow and ESMFlow](#alphaflow-and-esmflow)
  - [ConfDiff](#confdiff)
- [Eliciting alternative states from an unmodified predictor](#eliciting-alternative-states-from-an-unmodified-predictor)
  - [MSA clustering: AF-Cluster](#msa-clustering-af-cluster)
  - [Reduced-MSA and targeted perturbation](#reduced-msa-and-targeted-perturbation)
  - [Seeding physics: AF2RAVE](#seeding-physics-af2rave)
- [State-specific complex prediction](#state-specific-complex-prediction)
- [Choosing among these](#choosing-among-these)

Three routes convert a single-structure predictor into an ensemble generator: perturb the input so one model emits several answers, retrain the model as a generative process over conformations, or use the predictor only to seed physics. All three are in production use and they fail differently.

## Retraining the predictor as a generative model

### AlphaFlow and ESMFlow

AlphaFlow repurposes AF2 as a *denoiser* inside a flow-matching model (Jing et al., arXiv:2402.04845, ICML 2024). Noisy C$\beta$ coordinates plus a time embedding enter through a template-embedding-style input module prepended to the folding trunk, so the pretrained trunk is reused rather than replaced. Three design decisions carry the method.

The prior is *harmonic*, not isotropic Gaussian: noise is drawn from a polymer-like distribution in which consecutive residues are coupled, so even the noisiest sample is chain-like. An isotropic prior would require the network to spend capacity learning connectivity it already knows.

Interpolation is defined on the quotient space $\mathbb{R}^{3N}/SE(3)$ — superpose by RMSD, then interpolate linearly — because a Euclidean path between two structures in arbitrary frames passes through physically meaningless intermediates.

The regression target is the Fréchet mean under squared FAPE loss rather than a Euclidean expectation, since the latter is not well defined on the quotient space.

Training is two-stage: fine-tune on the PDB, then on molecular dynamics. The MD corpus is ATLAS — 1,390 proteins, three 100 ns replicates each, split 1,265 train / 39 validation / 82 test. A `+Templates` variant conditions on a static structure; a distilled variant predicts the denoised structure in one pass.

Medians across the 82 test ensembles (Jing et al., Table 1):

| Metric | AlphaFlow-MD | MSA subsampling (32 / 48 / 64 / 256) | AlphaFlow-MD+Templates |
|---|---|---|---|
| Pairwise RMSD Pearson $r$ ↑ | 0.48 | 0.03 / 0.12 / 0.22 / 0.15 | **0.94** |
| Global RMSF $r$ ↑ | 0.60 | 0.13 / 0.23 / 0.29 / 0.26 | **0.91** |
| Per-target RMSF $r$ ↑ | 0.85 | 0.51 / 0.52 / 0.51 / 0.55 | 0.90 |
| Root mean $W_2$ distance ↓ | 2.61 | 6.15 / 5.32 / 4.28 / 3.62 | **1.95** |
| Joint PCA $W_2$ distance ↓ | 2.25 | 5.51 / 4.51 / 3.57 / 3.02 | **1.58** |
| % targets with PC cosine similarity > 0.5 ↑ | 44 | 15 / 18 / 21 / 21 | 44 |
| Weak contacts Jaccard ↑ | 0.62 | 0.40 / 0.40 / 0.37 / 0.30 | 0.62 |
| Transient contacts Jaccard ↑ | 0.41 | 0.23 / 0.26 / 0.27 / 0.27 | **0.47** |
| Exposed-residue Jaccard ↑ | 0.50 | 0.34 / 0.37 / 0.37 / 0.33 | 0.50 |
| Exposed-residue MI matrix Spearman $\rho$ ↑ | 0.25 | 0.14 / 0.11 / 0.10 / 0.06 | 0.25 |

The `+Templates` column deserves attention beyond its headline numbers. Conditioning on a static experimental structure nearly doubles the pairwise-RMSD correlation (0.48 to 0.94) and cuts the Wasserstein distance by a quarter, while leaving the two hardest metrics — collective-mode overlap at 44% of targets and the exposure mutual-information correlation at 0.25 — exactly unchanged. Conditioning fixes the *scale* of the predicted fluctuations and does nothing for their *coupling*. This is the empirical case for predicting displacements from a reference structure rather than folding de novo, which is the design choice Gibbs makes explicitly (Ch. 209), and it bounds what that choice buys.

Distillation costs accuracy on every metric. Inference is about 70 s per structure against 4 s for MSA subsampling.

The authors state the governing limitation plainly: evaluation is bounded by ATLAS timescales and they do not assess whether the model captures slower conformational changes. A model trained on 100 ns replicates has seen the fast end of the ensemble and nothing else.

### ConfDiff

ConfDiff runs SE(3) diffusion over residue frames in a FrameDiff-style architecture — invariant point attention, transformer, edge transitions, frame updates — with two additions (Wang et al., arXiv:2403.14088, ICML 2024). Classifier-free guidance mixes sequence-conditional and unconditional scores, $s = \gamma s(\mathbf{x}, t, \text{seq}) + (1-\gamma) s(\mathbf{x}, t)$. An intermediate force-guidance network approximates $\nabla_\mathbf{x} E_t$ at each diffusion time, trained against AMBER forces and applied as $\nabla \log p_t = s_\theta - \eta \nabla_\mathbf{x} E_t$; guiding on an approximated force at intermediate noise is more stable numerically than optimizing the energy of the final sample, where the gradient is stiff.

Benchmarks are the twelve DESRES fast-folding proteins by Jensen-Shannon divergence against reference MD, BPTI metastable clusters, and an apo-holo set. The authors report that apo-holo performance, which is the large-conformational-change case, leaves room for improvement, and that results are bounded by the accuracy of the underlying force field used for the force guidance — the guidance can only push samples toward the AMBER basin, correct or not.

## Eliciting alternative states from an unmodified predictor

### MSA clustering: AF-Cluster

AF-Cluster assumes that an MSA mixing two functional subfamilies produces coevolutionary signals for two folds, and that AF2 returns the fold supported by the dominant signal. Clustering the MSA separates the signals (Wayment-Steele et al., *Nature* 2024). Sequences with more than 25% gaps are dropped, DBSCAN is run on edit distance with $\epsilon$ swept from 3 to 20 in steps of 0.5, $\epsilon_{\max}$ is taken at the peak in cluster count, AF2 is run per cluster, and models are ranked by pLDDT.

On KaiB_TE, top models for both folds landed within 3 Å RMSD of their crystal structures, where uniform subsampling gave 1 of 500 models within 3 Å of the ground state at MSA depth 10 and 0 of 500 at depth 100. A prospective test on KaiB_TV-4 produced CS-Rosetta models 1.8 ± 0.3 Å from the AF-Cluster prediction and an NMR structure (PDB 8UBH) at 1.89 ± 0.13 Å. For engineered GA/GB switches the method identified the correct most-stable fold for 10 of 12 variants against 8 of 12 for default AF2. A screen of 628 families narrowed to 10 tested in depth, of which 6 sampled an analogous alternative fold in a DALI homologue.

The failures are as informative. pLDDT is not a free energy: for KaiB the thermodynamically disfavoured fold-switched state scored higher. Models per state track sequence abundance in the MSA, not Boltzmann weight. Oligomeric switches — Selecase, lymphotactin, CLIC1 — failed, because the alternative state's determinants are intermolecular and absent from a monomeric prediction.

A published rebuttal argues that sequence clustering confounds AF2 (Porter et al., *Nature* 2024 Matters Arising, bioRxiv 2024.01.05.574434). The sharpest reported figure in the surrounding review literature is that AF-Cluster's success for RfaH and Mad2 came from 12 of 345 clusters, about 4%, and that re-running those same clusters through CFold produced 0 of 1,200 structures matching experiment (Lee and Porter, arXiv:2601.01740). Read as a screening method with a low hit rate and expensive downstream validation, AF-Cluster is useful; read as a predictor of which state a sequence occupies, it is not.

### Reduced-MSA and targeted perturbation

Uniformly subsampling the MSA to depths of 8 to 64 raises output variance and sometimes surfaces a second state (del Alamo et al., *eLife* 2022, on transporters and GPCRs). It is cheap, requires no clustering, and is the baseline that AlphaFlow's Table 1 beats on every metric.

SPEACH_AF perturbs the signal rather than the depth: it substitutes alanine at contact residues across every sequence in the MSA, using an 11-residue sliding window over contacts closer than 4 Å and more than four apart in sequence, generating 15 models per window from three seeds, then filters by MolProbity and PCA outlier detection (Stein and Mchaourab, *PLoS Comput. Biol.* 2022). On adenylate kinase, whose two crystal states differ by 7.2 Å RMSD and TM 0.68, 330 models from 21 mutated sets spanned the range. Mutating the interface of PfMATE flipped every model from outward-open to inward-open.

No aggregate success rate is reported, and the documented failures matter for deployment: CGRPR yielded only one state, SERT did not fully reach the second experimental state, misfolded $\beta \to \alpha$ models must be filtered, and results shift with the AF2 parameter version. Any pipeline built on input perturbation inherits a dependence on the weights release.

### Seeding physics: AF2RAVE

AF2RAVE accepts that a structure predictor cannot assign populations and uses it only for initial conditions (Vani et al., *J. Chem. Inf. Model.* 2024). Reduced-MSA AF2 at depths 8, 16 and 32 generates candidate structures; regular-space clustering picks centres; short unbiased MD runs from each; the State Predictive Information Bottleneck learns a two-dimensional collective variable from about 40 inter-residue distances with three pruning rounds dropping features below 0.25 of the maximum weight; well-tempered metadynamics on that CV then yields the free-energy surface, classified by Dunbrack DFG geometry and reweighted.

On DDR1 with wild type plus D671N, Y755A and Y759A, five trajectories each and 5-20 ns of biased simulation, the free-energy differences in $k_B T$ were 0.5 ± 0.23 (WT), −0.2 ± 0.12 (D671N), −0.42 ± 0.29 (Y755A) and −0.13 ± 0.11 (Y759A). The sign flip reproduces the reported change in DFG preference. Reduced-MSA AF2 alone gives near-identical populations for all four sequences and the wrong mutant ordering — the clearest single demonstration that structure-prediction output frequencies are not populations.

The caveats are substantial: the scope is one kinase; several $\Delta G$ values are about one standard deviation from zero; there is no experimental comparison; torsional restraints on $\alpha$C residues 65-81 were required; and the wild-type bias was frozen and reused for the mutants, an assumption the authors flag as unvalidated. Without AF2 seeds the learned CVs lead to a non-productive DFG-down state, so the seeding is doing real work.

```python
"""Reduced-MSA AF2 ensemble generation with ColabFold, then clustering of the output.

Requires a local colabfold installation and an MSA in a3m format.
"""
import subprocess
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering


def reduced_msa_predictions(a3m: Path, out: Path, depths=(8, 16, 32), seeds=5):
    for d in depths:
        subprocess.run(
            ["colabfold_batch", str(a3m), str(out / f"depth{d}"),
             "--max-msa", f"{d}:{2 * d}",
             "--num-seeds", str(seeds),
             "--num-models", "5",
             "--use-dropout"],
            check=True,
        )


def kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    p = p - p.mean(0)
    q = q - q.mean(0)
    v, s, wt = np.linalg.svd(p.T @ q)
    d = np.sign(np.linalg.det(v @ wt))
    r = v @ np.diag([1.0, 1.0, d]) @ wt
    return float(np.sqrt(np.mean(np.sum((p @ r - q) ** 2, axis=1))))


def cluster_structures(ca_coords: list[np.ndarray], cutoff: float = 2.0):
    """Agglomerative clustering of predicted models on pairwise CA RMSD."""
    n = len(ca_coords)
    d = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d[i, j] = d[j, i] = kabsch_rmsd(ca_coords[i], ca_coords[j])
    model = AgglomerativeClustering(
        n_clusters=None, distance_threshold=cutoff, metric="precomputed", linkage="average"
    ).fit(d)
    return model.labels_, d
```

## State-specific complex prediction

A ligand that binds only one conformer is a conditioning signal, and co-folding models exploit it: given the ligand, the model is being asked for the state competent to bind it rather than the apo mode. In practice this works when the holo state is in the training distribution and fails when it is not, which is the same boundary as apo-holo generation.

The honest read is that conditioning narrows the output distribution without establishing that the conditioned state is populated in the absence of the ligand. For drug design this distinction is the difference between a pocket that exists and a pocket that a ligand can pay to create; the energetic cost of that payment is the subject of Ch. 213 and Ch. 215, and the only methods that estimate it are physics-based.

## Choosing among these

| Goal | Method | Cost per structure | What it will not give |
|---|---|---|---|
| Fast-timescale fluctuation amplitudes | AlphaFlow-MD | ~70 s | Slow motions; collective modes on most targets |
| Cheap output diversity | Reduced-MSA AF2 | ~4 s | Any population estimate; reproducibility across weight releases |
| Candidate alternative folds for screening | AF-Cluster | AF2 run per cluster | Which fold is favoured; oligomeric switches |
| A targeted second state of a transporter or GPCR | SPEACH_AF | 15 models per window | An aggregate success rate; unfiltered usable models |
| Populations of two known states of one system | AF2RAVE | Days, with biased MD | Transferability of the bias; anything beyond the chosen CV |
| Approximate equilibrium ensembles at scale | BioEmu, Gibbs (Ch. 209) | Seconds | Verified Boltzmann weights (Ch. 210) |

The recurring decision is whether the application needs a conformation or a population. Generation is cheap and populations are not, and every method above that reports a credible population does so by passing samples to physics.
