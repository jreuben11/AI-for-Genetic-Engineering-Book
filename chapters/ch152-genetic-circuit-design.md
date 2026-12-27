# Chapter 152 - Genetic Circuit Design

- [Circuits as composed parts](#circuits-as-composed-parts)
- [Part characterisation and its limits](#part-characterisation-and-its-limits)
- [Where machine learning contributes](#where-machine-learning-contributes)
- [The design-build-test-learn loop for circuits](#the-design-build-test-learn-loop-for-circuits)

## Circuits as composed parts

A genetic circuit implements a computation or a dynamic behaviour from regulatory parts. The canonical devices:

**Logic gates.** A NOT gate is a repressor driving an output promoter; a NOR gate is two repressors on one promoter, and NOR is functionally complete, so any Boolean function is realisable from NOR gates plus wiring. Each gate consumes an orthogonal repressor-promoter pair, and the available pool of well-characterised orthogonal pairs — TetR-family repressors, CRISPRi guides, recombinases — bounds circuit size.

**Toggle switch.** Two repressors each repressing the other's promoter gives bistability, with the two stable states separated by an unstable fixed point. Bistability requires cooperativity (Hill coefficient $n > 1$) and approximately balanced strengths; the analysis is a two-dimensional phase portrait and the design problem is placing the nullclines so they intersect three times.

**Oscillator.** The repressilator is three repressors in a cycle; the relaxation oscillator couples a positive and a negative feedback loop. Oscillation requires delay around the loop and sufficient nonlinearity, and period is set by protein degradation rates — which is why degradation tags are a primary design variable in oscillators.

**Feedback controller.** Negative feedback reduces sensitivity to parameter variation and to resource competition. Integral feedback, realised by an antithetic motif (Briat et al., *Cell Syst.* 2016) in which two species annihilate each other, gives robust perfect adaptation — the output returns exactly to setpoint after a step disturbance, independent of parameter values, which is the strongest robustness guarantee available in this field.

```python
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

def toggle(t, y, a1, a2, n1, n2, d=1.0):
    """Two mutually repressing genes. Bistable when both Hill coefficients exceed 1
    and the production rates are comparable."""
    u, v = y
    return [a1 / (1 + v ** n1) - d * u,
            a2 / (1 + u ** n2) - d * v]

def fixed_points(a1, a2, n1, n2, d=1.0, grid=20000):
    """Fixed points of the toggle, found by root-finding on the reduced 1-D equation.
    Substituting v = ((a1/(d u)) - 1)**(1/n1) from du/dt = 0 into dv/dt = 0 leaves
    g(u) = 0. Three roots means bistable: two stable states and one unstable."""
    lo, hi = 1e-9, a1 / d - 1e-9
    def g(u):
        v = ((a1 / (d * u)) - 1.0) ** (1.0 / n1)
        return a2 / (1.0 + u ** n2) - d * v
    us = np.linspace(lo, hi, grid)
    gs = np.array([g(u) for u in us])
    roots = []
    for i in range(grid - 1):
        if gs[i] == 0.0:
            roots.append(us[i])
        elif gs[i] * gs[i + 1] < 0:
            roots.append(brentq(g, us[i], us[i + 1]))
    return roots

def is_bistable(a1, a2, n1, n2, d=1.0):
    """Bistable iff the nullclines intersect three times. Leakiness lifts both
    nullclines and can collapse three intersections to one."""
    return len(fixed_points(a1, a2, n1, n2, d)) == 3

def repressilator(t, y, a=50.0, a0=0.2, n=2.0, beta=5.0):
    """Three-gene ring with mRNA and protein for each. Oscillates when a is large,
    leakiness a0 is small and the Hill coefficient exceeds ~1.5."""
    m, p = y[:3], y[3:]
    dm = [a / (1 + p[(i - 1) % 3] ** n) + a0 - m[i] for i in range(3)]
    dp = [beta * (m[i] - p[i]) for i in range(3)]
    return dm + dp
```

The `is_bistable` nullcline count is the whole design calculation for a toggle switch, and it shows why leakiness matters: adding a basal term $a_0$ to each production rate lifts both nullclines and can destroy the third intersection, which is how a bistable design becomes monostable when built with leaky promoters (Ch. 151).

## Part characterisation and its limits

A circuit designed by composing characterised parts works only if the characterisation holds in composition, and it frequently does not.

**Retroactivity.** Connecting a downstream module loads the upstream one: a transcription factor bound to downstream operator sites is sequestered from its own dynamics, which changes the upstream module's response time and amplitude. The effect is a function of downstream binding-site concentration and affinity, so a module's behaviour depends on what is connected to it — the circuit analogue of the loading problem in electronics, and the reason insulation devices exist.

**Resource competition.** RNA polymerase, ribosomes, tRNAs, degradation machinery and ATP are shared. Expressing one gene strongly reduces the output of every other, producing apparent couplings between nominally independent parts, and in extreme cases growth-rate reduction that feeds back on everything through dilution (Ch. 313).

**Context effects.** Transcriptional read-through from upstream, mRNA structure formed between an RBS and the preceding sequence, and plasmid copy number all shift a part's apparent strength (Ch. 147).

**Host state.** Growth rate, medium and stress response change the available polymerase and ribosome pools, so a circuit characterised in exponential phase behaves differently in stationary phase.

The engineering responses are insulation (ribozyme-based 5' UTR cleavage to a defined sequence, strong terminators, spacers), negative feedback (reduces sensitivity to all of the above at the cost of gain), and characterisation in context rather than in isolation.

## Where machine learning contributes

Circuit design is a composition problem rather than a sequence-generation problem, so the methods differ from those in Ch. 149 and Ch. 150.

**Part selection and property prediction.** Choosing from a library of characterised parts to meet a specification is combinatorial search over a discrete catalogue, with learned models supplying the part properties — promoter strength, RBS strength, repressor $K_d$ and Hill coefficient, terminator efficiency. The RBS Calculator's thermodynamic model (Salis et al., *Nat. Biotechnol.* 2009) is the longstanding example and remains competitive with learned alternatives because its mechanism is computable (Ch. 311).

**Part generation to specification.** Where the library lacks a part with the required strength, the methods of Ch. 149-151 generate one, which turns an infeasible composition into a feasible one. This is the main contribution of generative regulatory design to circuit engineering: not designing circuits, but filling gaps in the part catalogue.

**Context-effect prediction.** Predicting a part's behaviour in a specific construct, given the flanking parts, is a sequence-to-function problem on the composed construct rather than on the part — which is what a model trained on full constructs rather than on isolated parts can address, and what most part characterisation data cannot support.

**Surrogate models for circuit behaviour.** Where the ODE model is expensive or the parameters are unknown, a learned surrogate from construct composition to measured dynamics replaces simulation in the design loop, at the cost of needing measured circuits to train on.

**Automated design tools.** Cello (Nielsen et al., *Science* 2016) compiles a Verilog specification into a DNA sequence by assigning characterised gates to a logic netlist and checking predicted signal levels against gate transfer functions. It is not a learned method, and it remains the reference for what systematic part characterisation plus constraint satisfaction achieves; learned components enter as improved transfer-function predictions and as generated parts when the assignment is infeasible.

## The design-build-test-learn loop for circuits

Circuit design is iterative because the first build rarely meets specification (Ch. 9). The characteristic failures and their diagnostics:

| Symptom | Likely cause | Fix |
|---|---|---|
| Output high in all states | Leaky promoter, insufficient repressor | Stronger repressor, lower basal expression (Ch. 151) |
| Output low in all states | Insufficient activation, resource limitation | Stronger promoter, reduce competing load |
| Correct logic, wrong levels | Gate transfer functions mismatched | Re-match gates; tune RBS strengths |
| Works in isolation, fails in composition | Retroactivity, read-through, resource competition | Insulate; add negative feedback |
| Bistability lost | Leakiness lifting the nullclines | Reduce basal expression; raise cooperativity |
| Oscillation damps out | Insufficient delay or nonlinearity | Add degradation tags; increase Hill coefficient |
| Works in one strain, not another | Host-dependent part behaviour | Re-characterise in target host |

Tuning RBS strength is the most common remedy because it is the cheapest to vary: a small library of RBS variants spanning two orders of magnitude, combinatorially assembled across the circuit's genes, usually contains a working configuration where rational tuning of one part does not. Library-based tuning substituting for exact prediction is the practical state of circuit engineering, and it is the reason that part-property prediction models are useful without being accurate: they narrow the library, and the library resolves the residual error.
