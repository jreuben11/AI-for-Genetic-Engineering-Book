# Chapter 233 - RNA Structure and Folding

- [Secondary structure thermodynamics](#secondary-structure-thermodynamics)
- [Three-dimensional prediction](#three-dimensional-prediction)
- [Coarse-grained RNA models](#coarse-grained-rna-models)
- [Riboswitch conformational switching](#riboswitch-conformational-switching)

RNA folds hierarchically: secondary structure forms first and is stable in isolation, tertiary contacts form on top of it. The hierarchy is why secondary-structure prediction is tractable and tertiary prediction is not, and it is why the field's progress has been so uneven between the two.

## Secondary structure thermodynamics

The nearest-neighbour model assigns free energy to stacked base-pair steps rather than to pairs, since the stability comes from stacking and from the hydrogen bonds together. A helix's free energy is the sum of its stacks plus initiation and terminal-mismatch penalties, with loops contributing destabilizing entropic terms that scale logarithmically with length. The Turner 2004 parameter set is the standard; a Watson-Crick stack is of order 1-3 kcal/mol.

Given an additive energy model with these locality properties, the minimum-free-energy structure is computable by dynamic programming in $O(N^3)$ time and $O(N^2)$ memory (Zuker-Stiegler), and the full partition function and base-pair probabilities by the same recursion structure (McCaskill). ViennaRNA and RNAstructure are the reference implementations.

**Pseudoknots break the recursion.** A pseudoknot — a pairing between a loop and a region outside its enclosing helix — violates the nesting property that makes the dynamic program possible. The exact extension is $O(N^6)$ (Rivas-Eddy), and practical tools use restricted classes or heuristics: IPknot, HotKnots, pKiss.

MFE prediction accuracy plateaus around 60-70% base-pair sensitivity on benchmark sets. The ceiling has two sources: parameter error, and the fact that the MFE structure is not the only populated one. Reporting the partition function's base-pair probabilities rather than the MFE structure is the better practice, since a probability of 0.6 for a helix is information that the MFE structure discards.

```python
"""Secondary structure with ViennaRNA: ensemble quantities rather than the MFE
structure alone, because MFE accuracy plateaus near 60-70% and the ensemble
carries the confidence information.
"""
import RNA
import numpy as np


def fold_with_ensemble(sequence: str, temperature_c: float = 37.0):
    md = RNA.md()
    md.temperature = temperature_c
    fc = RNA.fold_compound(sequence, md)

    mfe_structure, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    pf_structure, ensemble_free_energy = fc.pf()
    centroid_structure, centroid_distance = fc.centroid()
    mea_structure, mea = fc.MEA()

    return {
        "mfe_structure": mfe_structure,
        "mfe_kcal_per_mol": float(mfe),
        "ensemble_free_energy_kcal_per_mol": float(ensemble_free_energy),
        "mfe_ensemble_gap": float(mfe - ensemble_free_energy),
        "mfe_probability": float(np.exp((ensemble_free_energy - mfe) / (0.0019872 * (temperature_c + 273.15)))),
        "centroid_structure": centroid_structure,
        "centroid_distance": float(centroid_distance),
        "mea_structure": mea_structure,
        "ensemble_diversity": float(fc.mean_bp_distance()),
    }


def base_pair_probabilities(sequence: str, temperature_c: float = 37.0):
    """Upper-triangular matrix of pair probabilities from the partition function."""
    md = RNA.md()
    md.temperature = temperature_c
    fc = RNA.fold_compound(sequence, md)
    _, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    fc.pf()
    n = len(sequence)
    bpp = np.zeros((n, n))
    matrix = fc.bpp()
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            bpp[i - 1, j - 1] = matrix[i][j]
    return bpp


def positional_entropy(bpp: np.ndarray) -> np.ndarray:
    """Shannon entropy of each position's pairing partner distribution.
    High entropy marks structurally ambiguous regions - the ones an MFE
    structure reports with false confidence."""
    n = bpp.shape[0]
    full = bpp + bpp.T
    unpaired = np.clip(1.0 - full.sum(axis=1), 0.0, 1.0)
    out = np.zeros(n)
    for i in range(n):
        p = np.append(full[i][full[i] > 0], unpaired[i])
        p = p[p > 0]
        out[i] = float(-(p * np.log(p)).sum())
    return out
```

## Three-dimensional prediction

The state of this field is best read from CASP16, and the assessment is unambiguous (Kretsch et al., bioRxiv 2025.05.06.652459). Scope: 42 targets, 65 groups from 46 laboratories.

The findings:

- **No prediction of a previously unseen natural RNA structure achieved a TM-score above 0.8.**
- All top-performing groups were **human expert** predictors — Vfold, GuangzhouRNA-human, KiharaLab. Automated servers improved but did not win.
- Accuracy generally depended on the availability of closely related 3D templates, with little to no success when a similar structure was unavailable.
- Accounting for template availability, **there has not been a notable increase in nucleic acid modelling accuracy between previous blind challenges and CASP16** — CASP15 to CASP16 was not a step change.
- Global *secondary* structure (Watson-Crick-Franklin and wobble pairs) was predicted to high accuracy. **Crossed and singlet base pairs, non-canonical pairs, pseudoknots and tertiary motifs such as A-minor were not recovered.**
- The acceptable-fold threshold used was TM-score > 0.45. Representative hard-target values: best TM-score 0.376 for R1283, the target with the deepest MSA, against 0.284 for R1252.
- One template-free success: the global fold of OLE RNA was predicted correctly, with tertiary and quaternary contacts not.
- The first blind assessment of RNA-ligand, RNA-protein, DNA-protein and RNA-RNA complexes found performance generally poor unless 3D templates were available.
- AlphaFold3's server participated blindly as a baseline with five models per target, with assessors blinded to it; its RNA ranking is in a companion paper (bioRxiv 2025.04.10.648174) and was not verified here.

The riboswitch targets make the template-dependence concrete: ZTP riboswitch targets R1261 and R1262 showed *lower* TM-scores than their own templates — the predictions were worse than the structures they were built from. Refinement past a template remains unsolved.

The structural reason for the protein-RNA accuracy gap is the one from Ch. 128: coevolutionary signal. Protein structure prediction works because deep MSAs encode contact information; RNA families have far fewer sequences, the alignments are harder to build, and much of RNA's tertiary structure is stabilized by divalent cations and backbone contacts that leave weaker covariation signatures.

Follow-up work continues in both directions. A hierarchical breakdown of CASP16 performance finds reliable local helices and speculative multimer assembly (10.64898/2026.04.22.720187). An assessment of AlphaFold3 across more than 1,300 protein-RNA complexes and about 2,000 RNA structures addresses when its confidence can be trusted (10.64898/2026.11.02.763690). Nucleo claims improved global accuracy (10.64898/2026.12.07.771142). And a blind code competition with more than 1,700 teams has established a benchmark format alongside CASP and RNA-Puzzles (10.64898/2025.12.30.696949), which is a different and useful kind of evaluation: the entrants submit code rather than models, so the result is reproducible.

## Coarse-grained RNA models

SimRNA is knowledge-based with five beads per nucleotide; IsRNA and IsRNA2 are similar in spirit; oxRNA is the oxDNA counterpart, parameterized on duplex thermodynamics; HiRE-RNA uses six to seven beads with explicit hydrogen bonding.

The shared failure mode is consistent: all reproduce helices well and tertiary packing poorly, and none predicts pseudoknot topology reliably without secondary-structure restraints. This is the same hierarchy showing through — the models capture the layer that the nearest-neighbour thermodynamics already describes and not the layer above it.

## Riboswitch conformational switching

A riboswitch is a cis-regulatory RNA whose aptamer binds a metabolite and whose expression platform adopts a terminator or antiterminator depending on whether the aptamer is occupied. The aptamer and the expression platform compete for a shared sequence, so the switch is a two-state competition rather than an induced fit.

Three features make equilibrium MFE prediction the wrong tool. Folding is **co-transcriptional**: the 5′ end folds while the 3′ end is still being synthesized, so the accessible structures depend on the transcription rate and on pause sites, and the functional structure may be a kinetic trap rather than the global minimum. Tertiary docking is usually **Mg$^{2+}$-dependent**, and nearest-neighbour parameters do not include divalent cations. And the decision is often **kinetic** — whether the terminator forms before RNA polymerase passes the decision point — rather than thermodynamic.

The correct framing is a co-transcriptional kinetic model: a sequence of folding landscapes over a growing chain, with transition rates between structures and a competing polymerase position. Equilibrium predictions on the full-length sequence answer a question the riboswitch does not ask.

```python
"""Co-transcriptional folding: the structure accessible to a growing chain is not
the equilibrium structure of the full-length sequence.

Folds successive 5' prefixes and reports where the predicted structure changes,
which identifies the transcription positions at which a kinetic decision is made.
"""
import RNA


def cotranscriptional_profile(sequence: str, start: int = 20, step: int = 1,
                              temperature_c: float = 37.0):
    md = RNA.md()
    md.temperature = temperature_c
    profile = []
    previous = None
    for n in range(start, len(sequence) + 1, step):
        fc = RNA.fold_compound(sequence[:n], md)
        structure, energy = fc.mfe()
        changed = previous is not None and structure[: len(previous)] != previous
        profile.append({
            "length": n,
            "structure": structure,
            "mfe_kcal_per_mol": float(energy),
            "refolded_5_prime": bool(changed),
        })
        previous = structure
    return profile


def refolding_positions(profile, min_rearrangement: int = 3):
    """Transcript lengths at which the 5' structure rearranged substantially.
    These are the positions where a pause site would change the outcome."""
    events = []
    for a, b in zip(profile, profile[1:]):
        shared = a["structure"]
        differing = sum(1 for x, y in zip(shared, b["structure"][: len(shared)]) if x != y)
        if differing >= min_rearrangement:
            events.append({"length": b["length"], "positions_changed": differing})
    return events
```
