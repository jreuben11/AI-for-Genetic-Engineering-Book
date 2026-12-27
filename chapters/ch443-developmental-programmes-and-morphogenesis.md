# Chapter 443 - Developmental Programmes and Morphogenesis

- [Positional information](#positional-information)
- [Learned models of developmental dynamics](#learned-models-of-developmental-dynamics)
- [Agentic charting of in-vivo maturation](#agentic-charting-of-in-vivo-maturation)
- [Where this bounds engineering ambition](#where-this-bounds-engineering-ambition)

Development converts a one-dimensional genome into a three-dimensional organism. The conversion is computational in a literal sense: cells read positional information, make state decisions, move, divide and die, and the aggregate is a body plan. For genetic engineering this is the layer at which the most ambitious design goals sit — altering an organ's size, a limb's proportion, a plant's architecture — and the layer with the weakest predictive models.

## Positional information

**Morphogen gradients.** A diffusible signal produced at a source and degraded elsewhere establishes a concentration profile; cells read local concentration and adopt a fate by threshold. The canonical steady-state solution of production-diffusion-degradation gives an exponential profile with a characteristic length λ = √(D/k), and the French-flag model partitions it by thresholds.

The problem the simple model fails to explain is precision. Gradient amplitudes vary between embryos by tens of percent, while boundary positions vary by a single cell diameter. Resolutions include self-enhanced degradation, which makes the profile shape robust to source strength; spatial averaging across a cell's receptors or between neighbours; cross-repression between downstream genes, which sharpens a graded input into a boundary; and reading several gradients jointly. The gap-gene system in *Drosophila* is the quantitatively characterized case: the joint readout of four maternal gradients by the gap genes, analysed in information-theoretic terms, carries close to the information needed to specify position to single-cell precision — one of the few places where an information-theoretic account of a developmental decision is quantitative rather than metaphorical (Ch. 512).

```python
import numpy as np
from scipy.integrate import solve_ivp

def morphogen_steady_state(L=100.0, n=400, D=1.0, k=0.01, source_width=5.0, j0=1.0):
    """1D production-diffusion-degradation; returns x and concentration.

    Decay length lambda = sqrt(D/k) sets the gradient's reach. Linear
    degradation gives an exponential; self-enhanced degradation (k ~ c)
    gives a power law, which is less sensitive to source amplitude.
    """
    x = np.linspace(0, L, n); dx = x[1] - x[0]
    src = j0 * (x < source_width)
    # Solve to steady state by relaxation.
    def rhs(t, c):
        lap = np.zeros_like(c)
        lap[1:-1] = (c[2:] - 2 * c[1:-1] + c[:-2]) / dx ** 2
        lap[0] = (c[1] - c[0]) / dx ** 2                  # no-flux
        lap[-1] = (c[-2] - c[-1]) / dx ** 2
        return D * lap - k * c + src
    sol = solve_ivp(rhs, (0, 50 / k), np.zeros(n), method="BDF", t_eval=[50 / k])
    return x, sol.y[:, -1]

def positional_error(c, x, threshold, amplitude_cv=0.2, n_draw=2000, rng=None):
    """How far a threshold boundary moves under source-amplitude variability.

    This is the quantity robustness mechanisms are measured against: a naive
    exponential gradient converts a 20% amplitude change into a boundary shift
    of lambda * ln(1.2), which is many cell diameters.
    """
    rng = rng or np.random.default_rng(0)
    pos = []
    for a in rng.lognormal(0.0, amplitude_cv, n_draw):
        cc = a * c
        i = np.argmax(cc < threshold)
        pos.append(x[i])
    return {"mean": float(np.mean(pos)), "sd_um": float(np.std(pos))}
```

**Hox logic.** Anterior-posterior identity is specified by nested Hox gene expression domains that are colinear with their genomic order, maintained by Polycomb and Trithorax chromatin states, and read by posterior prevalence — the most posterior Hox gene expressed in a cell determines its identity. The genomic colinearity is the striking feature and is mechanistically tied to sequential chromatin opening across the cluster, which makes the Hox cluster a case where genome architecture (Ch. 2) is directly functional rather than incidental. For engineering, Hox genes are the clearest available lever on segment identity and the clearest demonstration that a single regulatory change produces a discrete morphological change.

**Reaction-diffusion patterning.** Turing's mechanism — a slowly diffusing activator and a rapidly diffusing inhibitor producing spontaneous periodic patterns — accounts for several real systems (digit number, hair follicle spacing, palatal rugae) where the pattern's wavelength is set by kinetics rather than by a pre-pattern. Its signature is that perturbing the kinetics changes the *number* of repeats, which is the experimental test that distinguishes Turing patterning from a morphogen pre-pattern.

## Learned models of developmental dynamics

Four approaches, in increasing data requirement.

**Trajectory inference from static snapshots.** Pseudotime orders cells along a presumed developmental axis from a single time point. It assumes the population contains all intermediate states simultaneously, which holds for continuously renewing tissues and fails for synchronized development.

**Dynamics from time-series single-cell data.** With samples at multiple time points, the problem becomes inferring a transport between consecutive distributions — a natural optimal-transport formulation, since cells are destroyed on measurement and no cell is tracked. Waddington-OT and its successors estimate ancestor-descendant couplings this way and have produced the clearest data-driven developmental landscapes. The coupling is identified only under a regularity assumption (cells move a bounded distance between samples), which fails when sampling is sparse relative to the dynamics.

**Lineage tracing.** CRISPR-based recorders write heritable edits into a barcode array, so a cell's accumulated edits encode its lineage; sequencing reconstructs a phylogeny over cells, which with simultaneous transcriptome capture couples lineage to state. This converts the transport problem from an inference to a measurement for the lineage component, and it is the single most informative experimental advance for developmental modelling. The phylogenetic reconstruction is a well-posed problem with its own literature (Cassiopeia and related solvers), and the design problem — recorder editing rate, array length, saturation — is an information-capacity calculation.

```python
def recorder_capacity(n_sites: int, n_states: int, edit_rate: float, n_divisions: int):
    """Information capacity of a CRISPR lineage recorder, and saturation risk.

    A recorder is informative only while unedited sites remain. Too fast and it
    saturates early, recording only the first divisions; too slow and most
    cells are unmarked. The optimum ties edit rate to the division count.
    """
    import math
    p_unedited = (1 - edit_rate) ** n_divisions
    expected_edited = n_sites * (1 - p_unedited)
    bits = expected_edited * math.log2(n_states) if n_states > 1 else 0.0
    return {"expected_edited_sites": expected_edited,
            "fraction_saturated": 1.0 - p_unedited,
            "bits_recorded": bits,
            "sufficient_for_n_cells": 2 ** bits}
```

**Agent-based and mechanical models.** Development is mechanical as well as genetic: tissue folding, convergent extension and branching depend on forces. Vertex models, cell-centre models and continuum tissue mechanics (Track E's PhysiCell, CompuCell3D, Morpheus) simulate these, and their parameters are measured, not fitted, because the data to fit them do not exist. Coupling a mechanical simulation to a learned regulatory model is the natural synthesis and is at the stage of individual demonstrations.

## Agentic charting of in-vivo maturation

A recent direction applies agentic systems (Ch. 464, Ch. 465) to the problem of charting maturation trajectories *in vivo* — orchestrating the measurement, analysis and follow-up experiment selection for a developmental time course rather than modelling it from a fixed dataset. The motivation is practical: developmental datasets are expensive and their value depends on sampling the right times and tissues, which is an active-learning problem over a schedule (Ch. 455). The claims to watch are about what was independently decided versus scripted (Ch. 468).

## Where this bounds engineering ambition

The design target in a developmental programme is not an expression profile but a geometry, and the forward model from genotype to geometry does not exist at useful resolution for any vertebrate. What exists: knowledge of which genes, when perturbed, produce which qualitative morphological change, assembled from decades of mutant phenotypes; quantitative models of specific sub-processes (a gradient, a Turing wavelength, a branching rule) in specific organisms; and measured cross-species morphometric variation, which bounds what the developmental programme can produce without saying how to produce it.

What does not exist: a differentiable simulator that maps a regulatory perturbation to a three-dimensional shape. This absence is the limiting gap for any CAD-for-organisms programme (Ch. 510), it is a known gap rather than a conjectural one, and building a 3D differentiable developmental simulator is a multi-year effort with no demonstrated prototype at vertebrate scale. Design efforts in this space therefore work with the developmental programme's *output* — a shape coordinate, a morphometric landmark configuration — as the object being modelled, rather than with the programme itself, and treat the genotype as an input constraint whose mapping to that output is learned from cross-species variation rather than simulated.
