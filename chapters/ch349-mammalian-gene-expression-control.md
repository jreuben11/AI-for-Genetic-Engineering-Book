# Chapter 349 - Mammalian Gene Expression Control

- [What is different about mammalian cells](#what-is-different-about-mammalian-cells)
- [Mitigating silencing](#mitigating-silencing)
- [CRISPR-based synthetic transcription](#crispr-based-synthetic-transcription)
- [Dosage-invariant control](#dosage-invariant-control)
- [Inducible systems and circuit architecture](#inducible-systems-and-circuit-architecture)
- [What to measure](#what-to-measure)

## What is different about mammalian cells

Bacterial circuit engineering contends with resource competition and growth feedback (Ch. 313). Mammalian circuit engineering contends with those plus four mechanisms that have no bacterial counterpart:

| Mechanism | Consequence for a circuit |
|---|---|
| Chromatin and epigenetic silencing | a transgene's expression declines over days to weeks, irreversibly |
| Delivery and copy-number heterogeneity | a transfected or transduced population has a wide, uncontrolled distribution of construct dosage |
| Nuclear–cytoplasmic separation | transcription and translation are decoupled in space and time; mRNA export and nonsense-mediated decay intervene |
| Dense endogenous signalling | an introduced kinase, phosphatase or TF perturbs endogenous pathways |

Silencing is the recurring failure mode and the one that determines whether a circuit survives to be useful. Its mechanisms — CpG methylation of the promoter, H3K9 and H3K27 methylation of the locus, position effects from neighbouring heterochromatin, and repeat-induced silencing of concatemeric integrations — act on different timescales and respond to different mitigations.

## Mitigating silencing

| Mitigation | Mechanism | Cost |
|---|---|---|
| CpG-free or CpG-depleted promoter and transgene | removes methylation substrate | restricts codon and promoter choice |
| Ubiquitous chromatin opening elements (UCOE), A/T-rich MARs, insulators (cHS4) | maintain an open chromatin state around the locus | large elements; increase construct size |
| Safe-harbour integration (AAVS1, CLYBL, H11, ROSA26) | locus selected for permissiveness (Ch. 312) | still silences in some lines and differentiation states |
| Single-copy integration | avoids repeat-induced silencing | lower expression; requires site-specific integration |
| Episomal maintenance (S/MAR, EBNA1/oriP) | avoids genomic position effects | replication and partitioning are imperfect; loss over divisions |
| Continuous selection | removes silenced cells from the population | not available in a therapeutic setting; masks the problem |

The last row is the methodological trap: a construct maintained under antibiotic selection shows stable expression because silenced cells are removed, and the same construct in an unselected population or in vivo silences. A stability claim therefore requires measurement without selection over the relevant number of divisions.

```python
import numpy as np

def silencing_kinetics(f0, k_silence_per_division, divisions,
                       reactivation_rate=0.0, selection=False):
    """Fraction of cells still expressing after n divisions.

    k_silence_per_division : probability a cell's locus silences per division
    reactivation_rate      : probability a silenced locus reactivates per division
    selection              : if True, silenced cells are removed each division
    """
    expressing = [f0]
    f = f0
    for _ in range(divisions):
        silenced = 1.0 - f
        f = f * (1 - k_silence_per_division) + silenced * reactivation_rate
        if selection:
            f = f / max(f, 1e-12)            # silenced cells removed
            f = min(f, 1.0)
        expressing.append(f)
    return expressing

def half_life_divisions(k_silence_per_division):
    return float(np.log(0.5) / np.log(1 - k_silence_per_division))

for k in (0.005, 0.02, 0.05):
    traj = silencing_kinetics(1.0, k, 40)
    print(f"k={k:.3f}/division: half-life {half_life_divisions(k):5.1f} divisions, "
          f"expressing after 40 divisions = {traj[-1]:.3f} "
          f"(with selection: {silencing_kinetics(1.0, k, 40, selection=True)[-1]:.3f})")
```

The contrast between the two final columns is the quantitative form of the trap: under selection the expressing fraction stays at 1 regardless of $k$, so the measurement carries no information about stability.

## CRISPR-based synthetic transcription

The platform that has displaced TF-based regulation in mammalian circuits. dCas9 (or dCas12a) fused to an activation domain (VP64, VPR, p65-HSF1, SAM) or a repression domain (KRAB, KRAB-MeCP2) is targeted by a guide RNA to a synthetic promoter containing designed operator motifs.

Why it dominates:

- **The operator is designed, not discovered.** A synthetic promoter carries an array of 20 bp target sites chosen to be absent from the human genome, so a guide targeting them has no endogenous off-target. This removes the orthogonality problem that limits TF-based circuits.
- **Tunability by site number and spacing.** Output scales with the number of operator sites and their distance from the TATA box, giving a continuous expression dial set at design time.
- **Characterized libraries.** Building the platform from a characterized guide RNA library, with the guides' relative strengths measured, makes the promoter strength predictable from the guide-and-site combination rather than requiring each construct to be calibrated.

The resulting platforms give predictable and tunable expression across a wide range from a small set of parts, which is what the TF-based approach could not supply in mammalian cells because mammalian-orthogonal TFs are few.

The residual problems:

- **Shared dCas9 pool.** Every guide competes for the same protein (Ch. 328). In mammalian cells this is more severe than in bacteria because dCas9 expression is harder to raise without toxicity.
- **Near-unity cooperativity.** A single-site dCas9 repressor gives a Hill coefficient near 1, so the gate does not restore logic levels and circuits stay shallow. Multiple operator sites recover some cooperativity.
- **Guide RNA dosage.** Pol III expression of guides is high and variable, and guide abundance sets the effective dCas9 occupancy.
- **Silencing of the synthetic promoter.** The synthetic operator array is a repeat, so it is itself a silencing substrate.

## Dosage-invariant control

The problem: delivery gives a copy-number distribution spanning one to two orders of magnitude across a population, so a circuit whose output is proportional to copy number produces an output distribution just as wide. For a therapeutic this is a dosing problem — the same administered vector gives very different per-cell activity.

The solution is an incoherent feedforward loop (Ch. 330) acting on copy number. The construct encodes both the output and a repressor of the output from the same locus, so increasing copy number increases both proportionally and the output's steady state is copy-number-independent:

$$y \propto \frac{N \cdot k_y}{N \cdot k_w} = \frac{k_y}{k_w}$$

Realizations use a microRNA or an endoribonuclease (Csy4) encoded on the construct and targeting the output transcript, or a TAL/dCas9 repressor encoded on the construct and targeting its own promoter. Measured outputs become approximately invariant over a substantial copy-number range, with the invariance breaking at both extremes — at low copy number because stochastic effects dominate, and at high copy number because the repressor saturates.

```python
import numpy as np
from scipy.optimize import brentq

def ifl_dosage_response(copy_numbers, k_y=1.0, k_w=1.0, K_w=1.0, n_w=2.0,
                        alpha=1.0, leak=0.02):
    """Output versus copy number for an incoherent feedforward dosage controller."""
    out = []
    for N in copy_numbers:
        w = N * k_w / alpha
        y = (N * k_y / alpha) / (1.0 + (w / K_w) ** n_w) + leak
        out.append(y)
    out = np.asarray(out)
    return dict(copy_numbers=list(copy_numbers), output=out.tolist(),
                fold_variation=float(out.max() / out.min()),
                cv=float(out.std() / out.mean()))

def compare_open_loop(copy_numbers, k_y=1.0, alpha=1.0):
    out = np.asarray([N * k_y / alpha for N in copy_numbers])
    return dict(fold_variation=float(out.max() / out.min()))

cn = [1, 2, 5, 10, 20, 50, 100]
print("open loop :", compare_open_loop(cn))
print("IFL       :", {k: v for k, v in ifl_dosage_response(cn).items()
                      if k in ("fold_variation", "cv")})
```

The output quantifies the trade: the open loop varies by the full 100-fold copy-number range, and the feedforward loop compresses it substantially at the cost of lower absolute output, because the repressor is always present.

## Inducible systems and circuit architecture

Small-molecule-inducible systems (tet-on/tet-off, cumate, abscisic acid and rapamycin-based dimerizers, and the destabilizing-domain and degron systems of Ch. 333) remain the workhorses for external control. Their performance depends on architecture as much as on the regulator chemistry: the same regulator in a different circuit topology gives different fold induction, leak and dynamic range, and inducible-system performance has been examined explicitly as a function of circuit architecture rather than of regulator identity (bioRxiv 10.64898/2026.08.06.743186).

The architectural choices that matter:

| Choice | Effect |
|---|---|
| Activator versus repressor topology | activators give low leak and lower maximum; repressors the reverse |
| Regulator expression level | too low gives leak, too high gives squelching and toxicity |
| Number and position of operator sites | sets both maximum and cooperativity |
| Self-regulation of the regulator | reduces cell-to-cell variation in regulator level |
| Degron on the output | shortens response time; lowers steady-state level (Ch. 333) |

## What to measure

A mammalian expression-control claim needs, at minimum: the full dose–response in calibrated units (Ch. 309), the single-cell distribution rather than a mean, the copy-number distribution of the population, expression stability over the relevant number of divisions *without* selection, and the cell type and differentiation state. The common reporting practice — fold induction of a population mean in a transiently transfected HEK293 line at 48 hours — answers none of those questions, and transient transfection in particular sidesteps silencing entirely because the construct never integrates.
