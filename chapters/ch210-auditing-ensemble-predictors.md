# Chapter 210 - Auditing Ensemble Predictors

- [What the audits found](#what-the-audits-found)
  - [Fluctuation amplitudes transfer; populations do not](#fluctuation-amplitudes-transfer-populations-do-not)
  - [Backbone heterogeneity is not sufficient](#backbone-heterogeneity-is-not-sufficient)
  - [Comparative and boundary cases](#comparative-and-boundary-cases)
- [Designing an audit](#designing-an-audit)
- [The standing of the class](#the-standing-of-the-class)

The claims made for ensemble generators are population claims, and population claims are falsifiable. This chapter collects the published audits of BioEmu, which is the most thoroughly tested member of the class, and extracts the evaluation design the audits imply.

## What the audits found

### Fluctuation amplitudes transfer; populations do not

A systematic assessment on 50 ATLAS proteins found RMSF Pearson correlation above 0.7 in 39 of 50, dynamic cross-correlation matrix MAE below 0.25 in 40 of 50, and contact maps preserved at 2 Å in 43 of 50 (Int. J. Mol. Sci. 2026, 27(6):2896; PMC13026764). Against long reference trajectories — a 100 µs N-tail, 22.5 µs EGFR, 10 µs ACE2 — all correlations exceeded 0.7, but flexibility was consistently *underestimated*. Low-correlation cases concentrated in proteins below 100 or above 400 residues, the two ends where the training distribution thins.

On ten apo-holo pairs, both states were sampled in nine of ten (ARF6 the exception at 3 Å), but the ensembles were **biased toward the less stable holo conformation**. The authors attribute this to AlphaFold DB pretraining — the PDB over-represents ligand-bound states — and argue that the MD and stability fine-tuning did not steer the model to a Boltzmann-weighted distribution. This is the documented higher-energy-conformation preference: the model finds the right states and gets their order wrong.

The consequence for the obvious application was measured. Ensemble docking across ten DUD targets, membrane proteins excluded, improved AUC in six of ten and degraded it in three; enrichment factor at 1% improved in only three; top-50 hits improved in one. Three rounds of 500 ns conventional MD improved none of them either, so this is a statement about ensemble docking as much as about BioEmu. On cancer mutations in FGFR2, FGFR4 and MLH1, the method produced no separation between drivers and passengers, with some passengers giving larger KL divergence than drivers — the authors describe the shifts as unspecific and noise-like.

### Backbone heterogeneity is not sufficient

A second audit built a hybrid workflow and, in doing so, measured where the generative step adds and subtracts (bioRxiv 10.64898/2026.01.07.698041). BioEmu v1.0 generated about 500 backbones, H-packer added side chains, slow feature analysis on C$\alpha$-C$\alpha$ contacts plus k-means picked 50 seeds, and 50 × 100 ns = 5 µs of MD followed, with a PyEMMA MSM for populations. The control was reduced-MSA AF2 seeding at 8 µs over 80 structures.

BioEmu-seeded MD captured the DFG-in to DFG-out transition in apo BRAF and CDK2, where reduced-MSA AF2 seeding stayed DFG-in throughout. Two cases went the other way. For GlyT1, the BioEmu-based ensemble sampled outward and occluded states but only partially the inward state and Y62 flipping, where reduced-MSA AF2 seeding captured the full inward-occluded-outward cycle plus Y62 flipping. For plasmepsin II, BioEmu did not capture Trp41-mediated cryptic-pocket opening as well as reduced-MSA AF2.

Both failures share a cause the authors name: BioEmu does not model side-chain orientations, and post-hoc packing limits side-chain diversity, so heterogeneity governed by a side chain — a flipping tyrosine, a tryptophan gating a pocket — is not in the generated distribution and cannot be recovered by seeding from it. Their summary is that predicting backbone heterogeneity alone is not sufficient.

### Comparative and boundary cases

Gibbs reports BioEmu2 as worse than Gibbs on multimers (Ch. 209); this is a developer comparison and should be read as such.

Fold-switching proteins are the boundary case for the whole class. Across roughly 300,000 structures generated for 92 fold switchers whose alternative conformations were in the training set, AlphaFold-based sampling succeeded in about 35%; outside the training set, 1 of 7. CFold, an AF2 architecture retrained on a conformational split, reached 57%. SimpleFold failed KaiB and Mad2; AF2 and AF3 failed pro-IL-18, MP20 and BCCIP$\alpha$ (Lee and Porter, arXiv:2601.01740). On the physics side the same review reports a roughly 3 kcal/mol barrier between PopP2 conformations from metadynamics — a barrier that size is why generative models conditioned on one fold do not cross it.

## Designing an audit

The audits above generalize into a protocol. Each test isolates one claim, and a method can pass the early tests while failing the ones that matter for a given application.

**Amplitude.** Per-residue RMSF correlation against reference MD. Nearly every method passes. Treat a reported RMSF correlation as a sanity check, not a result.

**Coverage.** Fraction of reference metastable states with a generated structure within a threshold. Reports whether the states exist in the output distribution at all. Must be reported alongside any free-energy error, since error computed over found states is blind to missed ones.

**Population.** Free-energy error over macrostates, with the state definition stated and the reference's own convergence established. The apo-holo ordering test is the cheapest diagnostic with teeth: does the model rank two states whose relative stability is independently known?

**Mechanism.** Does the generated ensemble reproduce the coupling, not just the marginals? Dynamic cross-correlation matrices, mutual information between exposed residues, and collective-mode overlap all test this; AlphaFlow's PCA cosine similarity above 0.5 on 44% of targets is the honest state of that metric.

**Side-chain-governed heterogeneity.** Specifically test a case where a rotamer gates the functional change — plasmepsin II Trp41, GlyT1 Y62. Backbone-only models fail here by construction.

**Downstream utility.** Ensemble docking enrichment, cryptic-pocket detection AUC, variant discrimination. These are the claims users actually make, and they fail more often than the structural metrics suggest.

**Dynamics, separately from thermodynamics.** Agreement with an equilibrium ensemble does not reveal whether a generator reproduces dynamics; this is argued directly in bioRxiv 10.64898/2026.09.02.748111 and is the sharpest current framing of the evaluation gap. A model can place every state correctly and get every rate wrong.

```python
"""State-resolved audit of a generated ensemble against a reference MSM.

Assigns generated structures to reference macrostates by nearest cluster centre,
then reports coverage and free-energy error. Coverage must be read with the error:
MAE computed over found states ignores missed ones.
"""
import numpy as np

KT_KCAL = 0.001987204259 * 298.15


def assign_to_reference_states(generated_features, centres, labels_of_centres):
    """Nearest-centre assignment in the reference feature space."""
    d = np.linalg.norm(generated_features[:, None, :] - centres[None, :, :], axis=-1)
    return labels_of_centres[d.argmin(axis=1)], d.min(axis=1)


def audit(generated_features, centres, labels_of_centres, reference_pi, kT=KT_KCAL,
          assign_cutoff=np.inf):
    """reference_pi: dict macrostate -> equilibrium population from the reference MSM."""
    assigned, dist = assign_to_reference_states(generated_features, centres, labels_of_centres)
    keep = dist <= assign_cutoff
    assigned = assigned[keep]

    states = np.array(sorted(reference_pi))
    counts = np.array([(assigned == s).sum() for s in states], dtype=float)
    found = counts > 0
    coverage = float(found.mean())

    p_gen = counts / counts.sum()
    p_ref = np.array([reference_pi[s] for s in states], dtype=float)
    p_ref = p_ref / p_ref.sum()

    g_gen = -kT * np.log(np.clip(p_gen[found], 1e-300, None))
    g_ref = -kT * np.log(np.clip(p_ref[found], 1e-300, None))
    g_gen -= g_gen.min()
    g_ref -= g_ref.min()

    return {
        "coverage": coverage,
        "n_missed": int((~found).sum()),
        "missed_states": states[~found].tolist(),
        "free_energy_mae_kcal_per_mol": float(np.abs(g_gen - g_ref).mean()),
        "spearman_ordering": float(np.corrcoef(
            np.argsort(np.argsort(g_gen)), np.argsort(np.argsort(g_ref))
        )[0, 1]) if found.sum() > 2 else float("nan"),
        "unassigned_fraction": float((~keep).mean()),
    }
```

The `assign_cutoff` argument matters: without it, every generated structure is forced into some reference state, and a model that generates garbage scores the same coverage as one that does not. Report the unassigned fraction.

## The standing of the class

Taken together, the audits support a narrow and useful claim. Emulators generate conformations that reference MD also visits, at four to five orders of magnitude less compute, with fluctuation amplitudes that correlate well and are biased low. They do not currently deliver Boltzmann-weighted populations: the apo-holo ordering is documented wrong on a test set, the bias traces to the structural-database pretraining, and the architectural limitation that produces the clearest failures — backbone-only generation with post-hoc side chains — is being addressed in successor models rather than patched.

For any application whose conclusion turns on a free-energy difference, the generated ensemble is an input to a physics-based estimate, not a substitute for one. That workflow is Ch. 211.
