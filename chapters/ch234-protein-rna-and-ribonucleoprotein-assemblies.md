# Chapter 234 - Protein-RNA and Ribonucleoprotein Assemblies

- [Recognition modules](#recognition-modules)
- [Ribosome and spliceosome](#ribosome-and-spliceosome)
- [Assembly pathways](#assembly-pathways)
- [CRISPR effector conformational dynamics](#crispr-effector-conformational-dynamics)
- [What generalizes](#what-generalizes)

RNA-binding proteins recognize single-stranded RNA by stacking and hydrogen bonding to exposed base edges, and double-stranded RNA by its backbone. Individual domains bind weakly — micromolar is typical — and specificity in vivo comes from multivalency and from the structural context the RNA presents. The assemblies built this way include the ribosome, the spliceosome and the CRISPR effectors, and in each the functional question is conformational rather than static.

## Recognition modules

| Family | Fold | Footprint | Mechanism |
|---|---|---|---|
| RRM | $\beta\alpha\beta\beta\alpha\beta$, two RNP submotifs | 2-8 nt | Aromatic stacking on the $\beta$-sheet surface; low intrinsic specificity, multivalency-dependent |
| KH | $\beta\alpha\alpha\beta\beta\alpha$, GXXG loop | ~4 nt | Hydrophobic groove |
| PUF | 8 helical repeats | 8 nt | Modular, one repeat per base |
| dsRBD | $\alpha\beta\beta\beta\alpha$ | ~12-16 bp | Reads the A-form minor groove and backbone; sequence-agnostic |

PUF is the only genuinely programmable family: each repeat contacts one base through a two-residue recognition code plus a stacking residue, so specificity can be reprogrammed by changing repeats. That modularity is what makes PUF the scaffold of choice for engineered RNA-binding proteins, and the reason the other families resist the same treatment is that their recognition surface is a $\beta$-sheet or a groove reading several bases at once, with no one-to-one mapping to decompose.

The dsRBD case illustrates the general principle from Ch. 220 in reverse: A-form duplex presents a major groove too narrow and deep for side-chain insertion, so the only accessible features are backbone geometry and 2′-OH positions, which are sequence-independent. A protein that must distinguish RNA from DNA but not one RNA from another uses this fold.

## Ribosome and spliceosome

Both are large enough that all-atom simulation is a specialist exercise and both have a conformational cycle that is the functional object.

For the ribosome, the standard computational anchors are all-atom and structure-based (SMOG) simulations of tRNA accommodation, which addressed how a tRNA moves from the A/T state into the A site through the accommodation corridor. No figures from these were verified for this chapter.

For the spliceosome, the system is compositionally dynamic rather than merely conformationally dynamic — subunits join and leave between catalytic steps — so the relevant computation is cryo-EM-restrained flexible fitting across the states rather than simulation of one. The spliceosome's appearance in the cryo-EM heterogeneity literature (Ch. 243) is as the canonical test case for continuous conformational variability, and it earns that place because its SF3b and helicase modules move as semi-rigid bodies around a core.

## Assembly pathways

A ribonucleoprotein assembles in an order, and that order is information. Hierarchical assembly maps — which proteins bind first, which are dependent on others — were originally established for the ribosome by reconstitution. The modern computational analogue is inference from cryo-EM: a dataset of particles frozen mid-assembly contains the intermediates, and a heterogeneity method that separates them by composition recovers the pathway.

This is what cryoDRGN-AI's recovery of the assembling bacterial large ribosomal subunit demonstrates (Ch. 243): compositional states recovered in a single ab initio pass from the deposited particle stack, including particles the original workflow had discarded. The assembly pathway is read out as a trajectory through the compositional latent space, with the caveats in Ch. 244 about reading pathways off latent trajectories.

## CRISPR effector conformational dynamics

Cas9 is the worked example that connects this Part to genome editing (Part LIII), and its mechanism is a conformational checkpoint rather than a binding-affinity discrimination.

The established picture, from single-molecule FRET and from NMR plus molecular dynamics (Sternberg et al., bioRxiv 10.1101/167627; *Mechanism of R-loop formation and conformational activation of Cas9*, bioRxiv 2021.09.16.460614; Palermo et al., bioRxiv 10.1101/660613):

PAM recognition licenses local duplex unwinding. The R-loop then propagates directionally from a PAM-proximal seed, with guide RNA displacing the target strand base pair by base pair. Once the R-loop is complete, the HNH nuclease domain docks into a scissile-phosphate-competent position, and that docking gates RuvC activity on the non-target strand — the two nuclease domains are allosterically coupled so that both cut or neither does.

The specificity consequence is the important one. **Mismatch discrimination occurs at HNH docking, not at binding.** A guide with PAM-distal mismatches still binds its target stably; what fails is the conformational transition that activates cleavage. This is why off-target profiles do not track predicted binding affinity, and why a thermodynamic model of guide-target hybridization mispredicts specificity.

Specific HNH rotation angles and FRET state populations circulate in secondary sources and were not verified for this chapter.

Recent work extends this in three directions that matter for design. A nonequilibrium stepwise base-pair-resolved model of R-loop formation treats propagation as a kinetic process rather than an equilibrium (arXiv:2611.30527). CRISPRzip is a mechanistic free-energy and kinetic model that predicts sequence- and context-dependent Cas9 activity (bioRxiv 10.64898/2025.12.12.691775), which is the clearest available bridge from biophysics to an editing outcome. And DNA shape affects target interrogation: Cas9-bound DNA mini-circle structures show shape effects on interrogation (bioRxiv 10.64898/2026.05.20.726649), while supercoiling alters off-target discrimination for nicking and cleaving (bioRxiv 10.64898/2026.04.01.715559) — both linking Ch. 232's mechanics to editing specificity.

```python
"""R-loop propagation as a one-dimensional nonequilibrium process.

Each guide-target base pair is a step with a sequence-dependent free energy.
Discrimination at the conformational checkpoint, rather than at binding, means
the quantity that matters is the probability of reaching the final state, not
the equilibrium occupancy of the bound state.
"""
import numpy as np

KT_KCAL = 0.001987204259 * 310.0

# Illustrative per-step free energies: RNA-DNA hybrid formation minus DNA-DNA
# duplex disruption. Replace with a measured or fitted parameter set.
MATCH_DG = -1.2   # kcal/mol, favourable per matched base pair
MISMATCH_DG = 2.5  # kcal/mol, penalty for a mismatched base pair


def rloop_landscape(guide: str, target: str, pam_proximal_first: bool = True,
                    match_dg=MATCH_DG, mismatch_dg=MISMATCH_DG):
    """Cumulative free energy along R-loop propagation, PAM-proximal first."""
    pairs = list(zip(guide.upper(), target.upper()))
    if not pam_proximal_first:
        pairs = pairs[::-1]
    steps = [match_dg if g == t else mismatch_dg for g, t in pairs]
    return np.concatenate([[0.0], np.cumsum(steps)])


def completion_probability(landscape, kT=KT_KCAL):
    """Probability of reaching the complete R-loop before reverting, for a
    one-dimensional random walk with absorbing boundaries, from the standard
    first-passage solution with position-dependent rates.
    """
    g = np.asarray(landscape, float)
    # Kramers rates between adjacent states from the free-energy differences.
    forward = np.exp(-np.clip(np.diff(g), 0, None) / kT)
    backward = np.exp(-np.clip(-np.diff(g), 0, None) / kT)
    ratios = backward / forward
    # P(absorb at N | start at 0) = 1 / (1 + sum_k prod_{j<=k} ratio_j)
    cumulative = np.cumprod(ratios)
    return float(1.0 / (1.0 + cumulative.sum()))


def mismatch_scan(guide: str, target: str, kT=KT_KCAL):
    """Completion probability for a single mismatch at each position.

    The PAM-proximal seed dominates: a mismatch there blocks propagation,
    while a PAM-distal mismatch leaves a stably bound but cleavage-incompetent
    complex, which is the conformational-checkpoint behaviour.
    """
    base = completion_probability(rloop_landscape(guide, target), kT)
    out = {"perfect_match": base, "by_position": {}}
    bases = "ACGT"
    for i, g in enumerate(guide.upper()):
        alt = next(b for b in bases if b != target.upper()[i])
        mutated = target[:i] + alt + target[i + 1:]
        out["by_position"][i + 1] = completion_probability(
            rloop_landscape(guide, mutated), kT
        )
    return out
```

The `completion_probability` formulation is the point: a thermodynamic model asks whether the complex is bound, and a kinetic model asks whether propagation completes. Only the second distinguishes a seed mismatch from a distal one, because both leave the complex bound and only the first prevents the R-loop from reaching the state that licenses HNH docking.

## What generalizes

Three patterns recur across these assemblies.

Individual recognition domains are weak and promiscuous; specificity is an assembly property. Predicting an RNA-binding protein's targets from one domain's motif overpredicts, which is the RNA counterpart of the in vitro versus in vivo gap in Ch. 220.

The functional state is reached through a checkpoint, not selected by affinity. Cas9's HNH docking is the clearest case, and the same logic — bind permissively, commit selectively — appears in polymerase fidelity (Ch. 236) and spliceosome proofreading.

Composition and conformation change together, so a method that resolves only one gives a partial picture. This is why the cryo-EM heterogeneity benchmarks in Ch. 243 keep compositional and conformational heterogeneity separate, and why they note that combining them remains untested.
