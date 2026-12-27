# Chapter 325 - Molecular Computing

- [What a molecular computer is for](#what-a-molecular-computer-is-for)
- [Logic circuits from strand displacement](#logic-circuits-from-strand-displacement)
- [Molecular neural networks](#molecular-neural-networks)
- [Computation embedded in diagnostics](#computation-embedded-in-diagnostics)
- [Throughput and reusability](#throughput-and-reusability)

## What a molecular computer is for

Not speed. A DNA circuit's gate delay is minutes to hours, against nanoseconds for silicon, and its energy per operation is worse by any measure. The argument for molecular computation rests on three properties silicon does not have: it operates in aqueous biochemical environments where electronics cannot, its inputs can be the molecules themselves rather than a transduced signal, and its output can be a molecular action — releasing a drug, cleaving a substrate, triggering a transcription event — rather than a number. A molecular classifier that reads a panel of nucleic acid markers directly from a sample and outputs a therapeutic strand is doing something no electronic classifier can, however fast.

## Logic circuits from strand displacement

The seesaw architecture (Ch. 324) with dual-rail logic, thresholding and catalysis provides a complete gate set. Published circuits have reached scales of tens of logic gates built from a few hundred distinct strands, implementing square-root circuits over four-bit inputs and similar digital functions. The scaling constraints, in order of severity:

1. **Leak compounding.** Each layer's leak becomes the next layer's input, and thresholding costs signal, so depth is bounded by the leak-to-signal ratio (Ch. 324).
2. **Orthogonal sequence supply.** Every species must be orthogonal to every other; the practical ceiling on mutually orthogonal domains is in the low hundreds (Ch. 322).
3. **Time.** A cascade's completion time is roughly the sum of its stages' times, so a 10-layer circuit runs for hours.
4. **Single use.** Gates are consumed. A circuit computes once and must be reassembled to compute again.

Points 1 and 4 are structural rather than engineering limitations: strand displacement is driven by the free energy of net base-pair gain, so the computation is a one-way relaxation of a prepared high-energy state. "Reusable" DNA logic requires either an external energy source that regenerates gates (enzymatic, such as polymerase–exonuclease–nickase (PEN) DNA toolbox systems) or a fundamentally different mechanism.

Adder circuits illustrate how the field pushes on gate count: ternary rather than binary encoding reduces the number of gates needed for a given arithmetic word size, and competitive blocking circuits (arXiv:2603.11684) provide the signal-restoration behaviour that cascading adders requires. The motivation is always the same — do more computation per species, because species are the scarce resource.

## Molecular neural networks

A neural network maps better onto molecular substrates than Boolean logic does, because a weighted sum is naturally implemented by stoichiometry: a weight is a concentration, a sum is mixing, and the nonlinearity can be a threshold reaction.

**Linear-threshold networks.** Early DNA neural networks implemented Hopfield-style associative memory, limited to four patterns of four molecules each.

**Winner-take-all.** The architecture of Cherry and Qian (*Nature* 2018) scaled this substantially. A WTA circuit implements the nonlinearity by *competitive annihilation*: each class has a species, and species from different classes annihilate pairwise, so the class with the largest initial amount survives and all others are driven to zero. The implementation extended the seesaw motif with a component promoting the cooperative hybridization used to select the winner. The realized network classified 10 × 10 (100-bit) patterns into up to nine categories corresponding to handwritten digits 1–9, with each pattern encoded by 20 distinct DNA molecules drawn from a set of 100 representing the 100 bits, and correctly classified test patterns with up to 30 of the 100 bits flipped relative to the trained digit patterns. The paper's argument is that WTA capacity does not depend on the number or complexity of the stored patterns, unlike the linear-threshold and Hopfield circuits that preceded it.

The architecture in computational terms:

```python
import numpy as np
from scipy.integrate import solve_ivp

def wta_classifier(weights, x, k_weight=1e5, k_annihilate=5e5,
                   report_conc=200e-9, t_end=28800):
    """Simulate a winner-take-all molecular classifier.

    weights : (n_classes, n_features) non-negative weight concentrations
    x       : (n_features,) input concentrations (present/absent bits)
    Each class accumulates sum_j w_ij x_j, then classes annihilate pairwise
    until one survives.
    """
    n_c, n_f = weights.shape

    def rhs(t, y):
        z = y[:n_c]                      # class species
        xx = y[n_c:n_c + n_f]            # remaining input
        dz = np.zeros(n_c)
        dxx = np.zeros(n_f)
        # weighted-sum stage: input consumed, class species produced
        for i in range(n_c):
            flux = k_weight * weights[i] * xx
            dz[i] += flux.sum()
            dxx -= flux
        # annihilation stage: pairwise, symmetric
        for i in range(n_c):
            for j in range(n_c):
                if i != j:
                    dz[i] -= k_annihilate * z[i] * z[j]
        return np.concatenate([dz, dxx])

    y0 = np.concatenate([np.zeros(n_c), x])
    sol = solve_ivp(rhs, (0, t_end), y0, method="LSODA", rtol=1e-8, atol=1e-18)
    final = sol.y[:n_c, -1]
    winner = int(np.argmax(final))
    margin = float(final[winner] / (np.sort(final)[-2] + 1e-18))
    return dict(winner=winner, margin=margin, final=final, sol=sol)

def train_wta_weights(patterns, labels, n_classes):
    """Weights as class-conditional bit frequencies, the scheme a molecular
    implementation can realize (weights must be non-negative concentrations)."""
    n_f = patterns.shape[1]
    W = np.zeros((n_classes, n_f))
    for c in range(n_classes):
        members = patterns[labels == c]
        W[c] = members.mean(axis=0) if len(members) else 0.0
    return W
```

Two constraints the simulation makes explicit. Weights must be non-negative, because a concentration cannot be negative, so the learning rule cannot use subtraction directly; negative weights require a dual-rail encoding that doubles the species count. And the annihilation stage must be slower than the weighted-sum stage, or classes annihilate before the sum has accumulated; this ordering is enforced by rate constants, which means by toehold lengths, which is why the timing of a molecular network is a sequence-design problem.

**Other molecular learning substrates.** Work beyond strand displacement explores: chemical reaction networks that implement learning rather than only inference, including gradient-descent-like dynamics (Neural CRNs, arXiv:2409.00034; Deep Molecular Programming, arXiv:2003.13720); sequestration-based networks operating out of equilibrium, where the nonlinearity comes from molecular titration rather than from annihilation; competitive dimerization networks (arXiv:2506.14006), where a shared pool of binding partners produces a trainable nonlinearity and learning can be evolutionary; reservoir computing, where a fixed random DNA interaction network provides the nonlinear expansion and only a readout is trained, with directed evolution used to select networks capable of multiple tasks (arXiv:2509.04000); and translation of modern architectures to molecular substrates (arXiv:2612.28996), which confronts the fact that networks designed for GPUs assume operations (subtraction, division, high-precision multiplication) that molecules do not supply cheaply.

## Computation embedded in diagnostics

The application where molecular computation's advantages are decisive. A diagnostic circuit takes nucleic acid or small-molecule inputs from a sample and computes a function of them directly — a logical combination of several markers, a weighted score, a classification — with no instrument between the sample and the computation.

Concrete realizations: toehold-switch-based sensors coupled to strand displacement logic so that the readout is a logical function of several targets rather than one (Ch. 332, Ch. 337); cell-free biosensors whose outputs are interfaced to displacement circuits for signal processing and amplification; and circuits reading multiple miRNA levels and outputting a single decision.

The design constraints that diagnostics impose and buffer-based demonstrations do not:

| Constraint | Consequence |
|---|---|
| Sample matrix (serum, saliva, lysate) contains nucleases | backbone modification, or genetically encoded circuits (Ch. 324) |
| Endogenous nucleic acids compete for circuit domains | sequence design must avoid complementarity to the transcriptome; non-natural base pairs help |
| Target concentration is picomolar or lower | amplification stage required before logic |
| Low Mg²⁺ in physiological buffers | circuits tuned at 12.5 mM Mg²⁺ run far slower |
| Readout must be instrument-free | fluorescence needs a reader; colorimetric and lateral-flow outputs need a different output transducer |
| Time to answer under ~30 min | restricts depth to one or two layers |

The last row is the binding one. A circuit deep enough to implement an interesting classifier takes hours; a diagnostic that takes hours is a laboratory assay, which has cheaper alternatives. The published instrument-free diagnostics are therefore shallow — one sensing layer and one logic operation — and the molecular-neural-network work has not yet been reduced to that depth.

## Throughput and reusability

Three limits that bound what molecular computing can be:

**Throughput.** One computation per tube per preparation. Parallelism across tubes is possible, and parallelism *within* a tube is not, because all species share one well-mixed volume: running two different computations simultaneously requires two orthogonal species sets, so the circuit size, not the volume, is what is divided.

**Reusability.** Gate consumption is thermodynamic, not incidental. Enzymatic systems (PEN toolbox, polymerase–nickase–exonuclease networks) are genuinely reusable because the enzymes continuously regenerate the substrates from dNTPs, at the cost of requiring active enzymes, a dNTP supply and waste removal — which makes them a different engineering object, closer to a cell-free reaction (Ch. 335) than to a DNA circuit.

**Precision.** Concentrations are the state variables, pipetting error is a few percent, and circuit output is read as a fluorescence level. The effective precision of a molecular analogue computation is therefore a handful of bits, which rules out applications needing numerical accuracy and favours classification and thresholding, where the answer is categorical.

Taken together these say what molecular computing is: a way to put a small, slow, single-use, low-precision, categorical decision procedure inside a biochemical environment. Every successful application fits that description, and the ones that do not fit it — general-purpose computation, speed, energy efficiency — are the ones the field has quietly stopped claiming.
