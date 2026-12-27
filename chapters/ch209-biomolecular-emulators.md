# Chapter 209 - Biomolecular Emulators

- [BioEmu](#bioemu)
- [BioEmu2](#bioemu2)
- [Gibbs](#gibbs)
- [What an emulator is for](#what-an-emulator-is-for)

An *emulator* is trained to reproduce the output distribution of molecular dynamics without integrating equations of motion. It emits structures in seconds that MD would take GPU-months to produce. What it does not emit is a likelihood, so its samples cannot be reweighted toward the Boltzmann distribution; whether they already approximate it is an empirical question, and Ch. 210 answers it unfavourably in specific cases.

## BioEmu

BioEmu is a sequence-conditioned denoising diffusion model over a coarse backbone representation (Lewis et al., *Science* 2025, doi 10.1126/science.adv9817; bioRxiv 2024.12.05.626885). The training strategy is the contribution: three sources of supervision, each supplying something the others cannot.

Pretraining on a clustered AlphaFold DB teaches what protein backbones look like. Fine-tuning on over 200 ms of aggregate all-atom molecular dynamics for small-to-medium proteins — of which 46 ms is dedicated to 1,100 CATH domains — teaches what the fluctuations around those backbones look like. Fine-tuning on over 750,000 experimental measurements from the MEGAscale dataset (Ch. 218) teaches the relative free energy of folded and unfolded states, which is information no amount of short MD contains, because MD of a stable domain never unfolds it.

Reported accuracy, with the quantity each figure actually measures:

- **0.74 kcal/mol** mean error between the MD and model **two-dimensional free-energy landscapes** for the DESRES fast folders. This is a landscape comparison in a projected space, not a per-macrostate $\Delta G$ error.
- **0.91 kcal/mol** free-energy mean error over the converged CATH test set, which is the 17 CATH systems with more than 100 µs of simulation time.
- **Below 0.8 kcal/mol** mean absolute error against MEGAscale stability.

Validation included 34 curated cases of experimentally validated cryptic-pocket formation, plus Complexin II (134 residues, disordered) and ACE2 (614 residues).

Cost: 10,000 independent structures within minutes to a few hours on a single GPU; for the fast folders specifically, under 1 GPU-minute for chignolin to about 1 GPU-hour for $\lambda$-repressor, against MD costs from 2,000 GPU-hours for chignolin to more than 100,000 for NTL9 — a speedup of four to five orders of magnitude.

Those free-energy errors are the central claim and the projection matters for reading them. An error computed between two-dimensional landscapes is an average over a projected surface, and a model can match a projected landscape while misordering states that the projection collapses together. They are not evidence that the full distribution is Boltzmann-weighted, and Ch. 210 documents systems where it is not.

Three structural limitations shape what BioEmu v1.0 can be used for. It models the backbone, with side chains added post hoc by a packer, so side-chain-governed heterogeneity is outside the model. It handles no protein-protein or protein-ligand interactions. And it emits samples without weights, so any population read off sample frequency is a claim about the model's calibration rather than a measurement.

## BioEmu2

BioEmu2 unifies structure prediction, room-temperature equilibrium sampling and *time propagation* to an arbitrary lag $\tau$ in one atomistic framework, covering proteins, DNA, RNA, modified residues, ligands and ions at heavy-atom resolution (Gastegger et al., arXiv:2611.27924). The time-propagation capability is the qualitative change: a model that emits $p(\mathbf{x}_{t+\tau} \mid \mathbf{x}_t)$ can be composed into trajectories and used as an MSM input, which an equilibrium-only sampler cannot.

Reported figures: free-energy error 0.7-1.2 kcal/mol among sampled states; coverage of about 50% of MD-found states for proteins and complexes, and on average more than 100% for protein-ligand systems; context parallelism scaling to about 16,000 residues across 1, 4 and 16 B200 GPUs.

The metrics are defined explicitly, which matters because "free-energy error" means different things in different papers. BioEmu2 uses

$$\text{MAE}_F = \frac{k_B T}{M} \sum_{n=1}^{M} \left| \ln q_{\theta,n} - \ln q_{\text{eq},n} \right|$$

over metastable states found in a two-dimensional TICA projection, with state coverage normalized by the expected coverage of an equally sized reference sample. Two consequences follow. The error is computed only over states the model found, so a missed state contributes nothing to MAE$_F$ — coverage and accuracy must be read together. And the TICA projection is itself a modelling choice, so the state definition is not unique.

Control is available through contact conditioning, inference-time steering with user bias potentials, and enhanced sampling with reweighting back to the base ensemble. The authors state that several capabilities remain experimental, particularly slow kinetics.

## Gibbs

Gibbs takes the opposite architectural stance: rather than folding de novo, it predicts *displacements from a reference structure* under all-atom conditional flow matching (Verma et al., NE47 Bio and Simons Machine Learning Center, 2026; hosted at openprotein.ai/papers/gibbs-preprint.pdf, no arXiv identifier at the time of writing). Frozen PoET-2 sequence embeddings are fused with reference-structure features by a triangular-attention combiner; a temperature-conditioned flow block generates displacements; encoder outputs are cached so samples are drawn i.i.d. in parallel. Random masking of structural regions during training enables constrained generation, which is how the model is pointed at an allosteric question.

Training spans roughly 6,000 MD simulations: ATLAS (1,390 chains, 300 K, three 100 ns replicates), mdCATH (5,398 domains, 320-450 K) and EDRES (278 proteins, 300-381 K replica exchange, about 485 µs aggregate).

Reported results, with the comparisons that make them interpretable:

- ATLAS: C$\alpha$ W-RMSD 3.13 Å, all-atom 3.62 Å, statistically indistinguishable from independent MD replicates (Wilcoxon $p = 0.55$) and better than REST2. A generative model matching the replicate-to-replicate spread of the data it was trained on is at the ceiling that dataset can certify.
- 202 unseen NMR ensembles: C$\alpha$ 4.02 Å, all-atom 4.65 Å; at a 4 Å threshold, recall 82% and precision 80% against REST2's 76% and 62%.
- Throughput about 7 conformations per second on one H100, roughly 25,000 per GPU-hour for a 250-residue protein.
- Multimers (395 complexes, trained on monomers only): C$\alpha$ W-RMSD reported as 107% better than BioEmu2 and 154% better than Boltz-2.
- Allostery: constrained training lowers unconstrained-region RMSD from 6.63 to 6.47 Å, a median gain of 0.15 Å at $p = 0.03$ — statistically real and practically small. The striking result is conditional: for PTP1B, an open-state constraint produces an open-like L16 loop in 58% of samples against 2% under the closed constraint.
- c-Src: 93.9% of 1,769 MSM states are closer to a Gibbs sample than to a BioEmu2 sample.
- Cryptic pockets (1,292 apo-holo pairs): 97.5% within 2 Å C$\alpha$, 86.1% within 1.5 Å, 76.5% within 2 Å all-atom. LIGSITE run on Gibbs ensembles reaches ROC-AUC 0.933 against 0.878 for AE-PocketMiner (Ch. 213) — generating the open state and then detecting the pocket geometrically beats predicting the pocket from the closed state.
- Stability: zero-shot Spearman 0.60 on MGnify, 0.83 supervised; Megascale 28,172 substitutions at Spearman 0.67 and RMSE 0.73 kcal/mol.

The authors' own limitations are the structural ones. Conditioning on a known fold can miss states behind large kinetic barriers, which is exactly the fold-switching boundary. The model inherits MD biases, and replica-exchange restraints make the high-temperature ensembles look over-stable. The allostery gain is small. Non-canonical residues are modelled as their parent amino acids.

```python
"""Comparing a generated ensemble to a reference ensemble.

W-RMSD is the Wasserstein-2 distance between the two distributions under an
optimal matching of samples by RMSD, which penalizes both missing states and
spurious ones; mean RMSD-to-nearest does not.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def kabsch_rmsd_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise RMSD between two sets of structures, each (n, n_atoms, 3)."""
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    out = np.empty((len(a), len(b)))
    for i, p in enumerate(a):
        for j, q in enumerate(b):
            v, _, wt = np.linalg.svd(p.T @ q)
            d = np.sign(np.linalg.det(v @ wt))
            r = v @ np.diag([1.0, 1.0, d]) @ wt
            out[i, j] = np.sqrt(np.mean(np.sum((p @ r - q) ** 2, axis=1)))
    return out


def w_rmsd(generated: np.ndarray, reference: np.ndarray) -> float:
    """Wasserstein-2 RMSD under an optimal one-to-one matching (equal sizes)."""
    cost = kabsch_rmsd_matrix(generated, reference)
    rows, cols = linear_sum_assignment(cost**2)
    return float(np.sqrt(np.mean(cost[rows, cols] ** 2)))


def coverage_and_precision(generated, reference, threshold=4.0):
    """Recall: reference structures with a generated structure within threshold.
    Precision: generated structures within threshold of some reference structure."""
    cost = kabsch_rmsd_matrix(generated, reference)
    recall = float((cost.min(axis=0) <= threshold).mean())
    precision = float((cost.min(axis=1) <= threshold).mean())
    return recall, precision
```

## What an emulator is for

The emulators are fast enough to change which questions are askable. Screening 10,000 proteins for a cryptic pocket is tractable; so is generating 500 starting configurations for every member of a mutant panel. Both are *exploration* tasks, where the cost of a false positive is a downstream simulation and the cost of a false negative is a missed candidate.

They are not yet instruments for measuring populations. The operational test: if the conclusion changes when the free energy shifts by 1 kcal/mol, do not read it off sample frequencies. Pass the samples to physics (Ch. 211), or use a method with a tractable likelihood (Ch. 212).
