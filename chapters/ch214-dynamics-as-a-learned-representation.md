# Chapter 214 - Dynamics as a Learned Representation

- [Tokenizing an ensemble](#tokenizing-an-ensemble)
- [World models for biomolecular dynamics](#world-models-for-biomolecular-dynamics)
- [Learned coarse-grained dynamics](#learned-coarse-grained-dynamics)
- [Long-timescale surrogates](#long-timescale-surrogates)
- [Causal inference of protein dynamics](#causal-inference-of-protein-dynamics)
- [What this buys](#what-this-buys)

The preceding chapters treat an ensemble as the output. A different use treats it as an *input representation*: compress the dynamics into features that downstream models consume, so that a predictor of function, stability or binding sees motion rather than a single structure. The appeal is that one static structure plus a learned dynamics embedding may carry most of what an expensive ensemble carries, at inference cost close to zero.

## Tokenizing an ensemble

ENSEMBITS maps a conformational ensemble to one token per residue using a residual vector-quantized autoencoder trained with a frame-distillation objective, so that the dynamics tokens are predictable from a single static structure (arXiv:2605.13789). The design intent is the interesting part: a discrete per-residue alphabet of dynamic behaviour, usable in the same way a structural alphabet is used, and recoverable without running the simulation.

The reported claims are best RMSF prediction among tokenizer baselines, a token-conditioned ANOVA on per-residue motion amplitude, and competitive performance on EC number, GO term, binding-site and affinity tasks plus zero-shot mutation effects, with far less pretraining data than ESM3 or AminoAseed. The abstract carries no numbers and the training corpus is described only as a large molecular dynamics corpus, so the magnitude of those claims is not assessable from the published summary.

The structural question a tokenizer raises is whether a discrete code can represent what matters. Vector quantization imposes a finite vocabulary of dynamic motifs; if the functional distinction between two residues is a continuous difference in the population of a rare state, a tokenizer that assigns both to the same code has discarded it. Conversely, a discrete code is exactly what makes downstream transfer cheap, and RMSF-level behaviour is plausibly low-dimensional.

## World models for biomolecular dynamics

OriDynamics frames all-atom ensemble generation for monomers and complexes — protein-small molecule and protein-protein — as a biomolecular world model (arXiv:2611.11958). Two design elements: latent ensemble decomposition, which does broad conformational exploration in a compact structural latent space and then local all-atom sampling around the proposals; and ensemble-level supervision on mean atomic positions, fluctuation amplitudes and the joint coordinate covariance both within and between partners.

The covariance term is the substantive one. Supervising on mean positions and RMSF trains a model to reproduce marginals; supervising on the covariance trains it to reproduce *coupling*, which is the quantity that matters for allostery and the one where AlphaFlow is weakest (PCA cosine similarity above 0.5 on 44% of targets, Ch. 208). Cross-partner covariance is how an interface communicates. As with ENSEMBITS, the published abstract gives no numbers and names no training datasets, so the claims of superior conformational coverage, atomic-fluctuation fidelity and interaction geometry are not independently checkable from it.

A companion framing exists in ProtWorld, an action-conditioned world model of protein molecular dynamics (arXiv:2612.18259), which makes the control dimension explicit: conditioning on an action rather than only on a state.

## Learned coarse-grained dynamics

Coarse-graining replaces atoms with beads and the force field with an effective potential. The machine-learned version force-matches a network onto the bead coordinates, reproducing the potential of mean force of the atomistic model rather than fitting experimental targets.

CGnet and its SchNet-based successor CGSchNet combine a learned network with physical prior terms — bonded and excluded-volume baselines that keep the model from producing unphysical geometries far from training data — force-matched onto C$\alpha$ or C$\alpha$/C$\beta$ beads (Husic et al., *J. Chem. Phys.* 2020). The knowledge-based alternative, fitted to measured dimensions rather than to atomistic forces, is Ch. 237, whose caveat that coarse-grained time is not physical time applies to force-matched models equally. The transferable successor is a chemically transferable bottom-up coarse-grained force field that recovers folded structures, intermediates, metastable folded and unfolded basins, and IDP fluctuations, several orders of magnitude faster than all-atom (Majewski, Charron et al., arXiv:2310.18278; *Nat. Chem.* 2025, doi 10.1038/s41557-025-01874-0). Quantitative results were not retrievable for this chapter and should be checked in the journal version before being quoted.

Two properties of force-matched coarse-graining are worth stating because they are frequently misunderstood. The effective potential is a free energy, not an energy: integrating out degrees of freedom converts energy into free energy, so the coarse model's "potential" is temperature-dependent and transferring it across temperatures is not valid without retraining or an explicit temperature dependence. And coarse-grained time is not physical time, because removing fast degrees of freedom removes the friction they supplied; the rescaling factor is system-dependent and, for condensates specifically, differs between dilute and condensed phases (bioRxiv 10.64898/2026.09.01.748708, discussed in Ch. 238). A coarse-grained rate quoted without a stated rescaling is uninterpretable.

## Long-timescale surrogates

A surrogate learns the propagator $p(\mathbf{x}_{t+\tau} \mid \mathbf{x}_t)$ at a lag far longer than an MD timestep, so that trajectories are generated by composition rather than integration.

**ITO** (Implicit Transfer Operator learning) trains a conditional diffusion model over several lag times simultaneously with time-resolution conditioning, so one model serves multiple $\tau$ (Schreiner et al., NeurIPS 2023, arXiv:2305.18046).

**Timewarp** is covered in Ch. 212, where the Metropolis-Hastings correction makes it asymptotically exact at the cost of sub-1% acceptance.

**MDGen** generates trajectories as a $T \times L$ token array under flow matching with a Scalable Interpolant Transformer (Jing et al., NeurIPS 2024, arXiv:2409.17808). Each residue frame is tokenized as SE(3)-invariant roto-translation offsets relative to key frames plus torsions; IPA conditioning carries the key frames and amino-acid identity; a DiT-style trunk alternates attention across residues and across time; Dirichlet flow matching handles sequence inpainting; a Hyena operator replaces time attention for very long rollouts.

Training used about 3,100 explicit-solvent tetrapeptide trajectories (100 ns, frames every 100 fs, model $\Delta t$ = 10 ps), 100 validation and 100 test, plus 2,646 implicit-solvent for upsampling and 5,195 pentapeptide trajectories, and ATLAS for proteins. Results: backbone torsion JSD 0.130 against 0.145 for a 10 ns MD replicate, 0.212 at 1 ns and 0.311 at 100 ps; side-chain torsion JSD 0.093; TICA-0 JSD 0.230; MSM flux-matrix Spearman 0.67 ± 0.01; about 60 GPU-seconds per 100 ns-equivalent trajectory against about 3 GPU-hours for MD, on different hardware. Decorrelation-time speedup of 10× to 1000× for 78 of 100 peptides, with the appendix reporting 74 of 100 for TIC-0 — the two counts are not reconciled in the paper.

Three capabilities beyond plain generation follow from the trajectory-as-array formulation. *Upsampling* recovers 100 fs dynamics from 10 ps frames, a 100× temporal super-resolution. *Inpainting* fills in sequence given dynamics: recovery for the inner two residues is 52.1% on high-flux paths and 62.0% random, against DynMPNN's 17.4% and 24.5% and structure-MPNN's 16.3% and 13.5% — the dynamics carry sequence information that static structure does not. *Interpolation* fills in trajectory given endpoints.

The limitations are structural. MDGen cannot generate unconditionally, requiring key frames, and cannot inpaint roto-translations. It is markedly weaker on protein monomers than on peptides: on ATLAS, pairwise RMSD correlation 0.48 ties AlphaFlow but per-target RMSF correlation is 0.71 against AlphaFlow's 0.85, at 0.2 s per structure against 70 s. The tokenization is polypeptide-specific. Long-context Hyena results are proof-of-concept and no error bars are reported.

```python
"""Features that summarize an ensemble for a downstream predictor.

A static structure plus these features is the cheap stand-in for an ensemble.
Each is a different kind of information: amplitude, coupling, and the
occupancy of a rare state.
"""
import numpy as np


def rmsf(coords: np.ndarray) -> np.ndarray:
    """Per-residue RMSF from superposed coordinates, (n_frames, n_residues, 3)."""
    mean = coords.mean(axis=0)
    return np.sqrt(np.mean(np.sum((coords - mean) ** 2, axis=-1), axis=0))


def dynamic_cross_correlation(coords: np.ndarray) -> np.ndarray:
    """DCCM: normalized covariance of residue displacements. Captures coupling."""
    d = coords - coords.mean(axis=0)
    cov = np.einsum("tia,tja->ij", d, d) / len(d)
    s = np.sqrt(np.diag(cov))
    return cov / np.outer(s, s)


def contact_occupancy(coords: np.ndarray, cutoff: float = 8.0, min_sep: int = 3):
    """Fraction of frames in which each residue pair is in contact.

    Occupancies strictly between 0 and 1 are the transient contacts; these,
    not the permanent ones, distinguish ensembles.
    """
    n = coords.shape[1]
    i, j = np.triu_indices(n, k=min_sep)
    d = np.linalg.norm(coords[:, i, :] - coords[:, j, :], axis=-1)
    occ = (d < cutoff).mean(axis=0)
    return np.stack([i, j]).T, occ


def exposure_mutual_information(exposure: np.ndarray, bins: int = 2) -> np.ndarray:
    """Pairwise mutual information between per-residue exposure time series.

    exposure: (n_frames, n_residues) of SASA or a binary buried/exposed indicator.
    Detects coupling that linear correlation misses.
    """
    x = np.asarray(exposure)
    disc = np.apply_along_axis(
        lambda c: np.digitize(c, np.quantile(c, np.linspace(0, 1, bins + 1)[1:-1])), 0, x
    )
    n_res = disc.shape[1]
    mi = np.zeros((n_res, n_res))
    for a in range(n_res):
        for b in range(a + 1, n_res):
            joint = np.histogram2d(disc[:, a], disc[:, b], bins=bins)[0]
            joint = joint / joint.sum()
            pa, pb = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
            nz = joint > 0
            mi[a, b] = mi[b, a] = float((joint[nz] * np.log(joint[nz] / (pa @ pb)[nz])).sum())
    return mi
```

## Causal inference of protein dynamics

Causal language appears regularly in this area — which motion drives which, whether a mutation's effect propagates through a named pathway — and the methods behind it are usually correlational. Transfer entropy and Granger-style tests on simulation trajectories measure predictive, not interventional, dependence; attention weights measure what a network attended to; dynamic cross-correlation measures covariance. None of these identify a cause without an intervention, and in this setting the intervention is a mutation followed by a measurement.

The honest form of a dynamics-based mechanistic claim is therefore: a predicted coupling, the simulation or model it came from, and the mutational test that would falsify it. AE-PocketMiner's authors state this correctly for their attention read-out — correlational, with a case (V327) where the implicated side chain points away from the pocket (Ch. 213). No specific verified publication establishing causal inference of protein dynamics was identified for this chapter.

## What this buys

The case for learned dynamics representations rests on two measured results. Dynamics carry sequence information that static structure does not, by MDGen's inpainting margin of roughly three-fold over structure-only baselines. And a temporal surrogate reaches a JSD indistinguishable from an MD replicate on tetrapeptides at a hundredth of the cost.

The case against is scale. Every quantitative result in this chapter that is verifiable comes from peptides or from ATLAS-scale 100 ns protein simulations, and the protein-scale numbers are worse than the dedicated ensemble models of Ch. 208. The representations are promising as inputs to function prediction, where RMSF-level information plausibly suffices, and are not yet substitutes for the ensemble itself.
