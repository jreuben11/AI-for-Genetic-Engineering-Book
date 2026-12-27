# Chapter 310 - Genetic Design Automation

- [The compilation problem](#the-compilation-problem)
- [Logic synthesis is the easy part](#logic-synthesis-is-the-easy-part)
- [Technology mapping: graph colouring with a physical objective](#technology-mapping-graph-colouring-with-a-physical-objective)
- [The user constraints file](#the-user-constraints-file)
- [Placement and design rule checking](#placement-and-design-rule-checking)
- [Round-tripping and what gets lost](#round-tripping-and-what-gets-lost)
- [Beyond combinational logic](#beyond-combinational-logic)
- [Where the flow stops being predictive](#where-the-flow-stops-being-predictive)

## The compilation problem

Genetic design automation takes a behavioural specification and emits DNA. For combinational logic the specification is a Boolean function of sensor inputs; the output is a sequence that, transformed into a host, produces the specified truth table. The pipeline mirrors electronic design automation, and Cello (Nielsen et al., *Science* 2016; Cello 2.0, Jones et al., *Nat. Protoc.* 2022) is its reference implementation:

1. **Logic synthesis** — Verilog to a gate-level netlist (Cello calls out to Yosys).
2. **Technology mapping** — assign a physical gate from a characterized library to each netlist node.
3. **Placement** — order parts and transcription units on DNA subject to design rules.
4. **Export** — emit SBOL, sequence files, and the predicted response.

Cello supports most of Verilog 2005, including `assign`, conditionals and loops; feedback and cycles are rejected, so only combinational logic is modelled. Sequential behaviour (memory, state machines, oscillators) is designed by hand or with different tools (Ch. 329, Ch. 330).

## Logic synthesis is the easy part

Yosys does standard Boolean minimization and technology-independent mapping, then maps to a cell library containing only NOR and NOT, because those are the gate types that transcriptional repressors naturally implement: a promoter driven by one repressor is a NOT; a promoter with two repressor operator sites, or two tandem promoters each repressed, is a NOR. Any Boolean function has a NOR-only realization, so the library is functionally complete.

```verilog
module majority(output out, input a, b, c);
  assign out = (a & b) | (b & c) | (a & c);
endmodule
```

Yosys will reduce this and emit a NOR/NOT netlist. The cost that matters biologically is not gate count in the abstract but *number of distinct repressors required*, because each repressor must be orthogonal to every other repressor in the circuit, and orthogonal repressor families are small (Ch. 328). A netlist needing twelve gates from a library of twelve orthogonal repressors has exactly one assignment up to symmetry and no margin for signal matching.

## Technology mapping: graph colouring with a physical objective

Each netlist node must receive a library gate, and no two nodes may receive the same gate — assigning the same repressor twice creates unintended cross-wiring. That constraint alone makes the problem graph colouring. What makes it a search rather than a feasibility question is the objective: the assignment also has to produce separated logic levels at the output.

The score Cello optimizes is, in essence, the worst-case ratio of ON to OFF output activity over the truth table:

$$S = \min_{i \in \text{ON states}} y_i \Big/ \max_{j \in \text{OFF states}} y_j$$

where each $y$ is obtained by propagating input activities through the assigned gates' Hill functions. Because every gate in a candidate assignment changes every downstream gate's input, the score is not decomposable and the search is combinatorial; Cello uses simulated annealing.

A working implementation of the core loop:

```python
import json, math, random
import numpy as np
from itertools import product

def load_ucf(path):
    """Minimal UCF reader: gate name -> Hill parameters, plus the gate's group."""
    blocks = json.load(open(path))
    params, groups = {}, {}
    for b in blocks:
        if b.get("collection") == "models":
            name = b["name"].replace("_model", "")
            p = {d["name"]: d["value"] for d in b["parameters"]}
            params[name] = dict(ymin=p["ymin"], ymax=p["ymax"], K=p["K"], n=p["n"])
        if b.get("collection") == "gates":
            groups[b["name"]] = b.get("group", b["name"])
    return params, groups

def hill(x, ymin, ymax, K, n):
    return ymin + (ymax - ymin) / (1.0 + (x / K) ** n)

def propagate(netlist, assignment, params, input_rpu):
    """netlist: node -> (type, [fan-in node names]). Inputs are leaves.
    Returns activity (RPU) at every node for one input state."""
    act = dict(input_rpu)
    order = topological(netlist)
    for node in order:
        ntype, fanin = netlist[node]
        if ntype == "input":
            continue
        total = sum(act[f] for f in fanin)          # additive input composition
        if ntype == "output":
            act[node] = total
        else:
            act[node] = hill(total, **params[assignment[node]])
    return act

def topological(netlist):
    seen, order = set(), []
    def visit(n):
        if n in seen: return
        seen.add(n)
        for f in netlist[n][1]:
            visit(f)
        order.append(n)
    for n in netlist: visit(n)
    return order

def circuit_score(netlist, assignment, params, input_levels, truth_table, out_node):
    on, off = [], []
    for state, expected in truth_table.items():
        rpu = {name: input_levels[name][bit] for name, bit in zip(input_levels, state)}
        y = propagate(netlist, assignment, params, rpu)[out_node]
        (on if expected else off).append(y)
    if not on or not off:
        return 0.0
    return min(on) / max(off)

def assign_gates(netlist, params, groups, input_levels, truth_table, out_node,
                 iters=20000, T0=10.0, seed=0):
    rng = random.Random(seed)
    nodes = [n for n, (t, _) in netlist.items() if t == "gate"]
    pool = list(params)
    assignment = dict(zip(nodes, rng.sample(pool, len(nodes))))
    best = dict(assignment)
    s = circuit_score(netlist, assignment, params, input_levels, truth_table, out_node)
    best_s = s
    for it in range(iters):
        T = T0 * (1.0 - it / iters) + 1e-9
        node = rng.choice(nodes)
        cand = rng.choice(pool)
        if cand in assignment.values():                 # swap to keep injectivity
            other = next(k for k, v in assignment.items() if v == cand)
            assignment[node], assignment[other] = cand, assignment[node]
        else:
            prev = assignment[node]
            assignment[node] = cand
            other = None
        # reject assignments that reuse a repressor family (cross-talk)
        used = [groups.get(g, g) for g in assignment.values()]
        if len(set(used)) != len(used):
            s_new = 0.0
        else:
            s_new = circuit_score(netlist, assignment, params,
                                  input_levels, truth_table, out_node)
        delta = math.log(max(s_new, 1e-12)) - math.log(max(s, 1e-12))
        if delta > 0 or rng.random() < math.exp(delta / T):
            s = s_new
            if s > best_s:
                best_s, best = s, dict(assignment)
        else:
            if other is None:
                assignment[node] = prev
            else:
                assignment[node], assignment[other] = assignment[other], assignment[node]
    return best, best_s
```

Three details in that code carry most of the engineering. Annealing on $\log S$ rather than $S$ makes the acceptance probability scale-free, which matters because scores span orders of magnitude. The injectivity-preserving move (swap rather than overwrite) keeps the search inside the feasible set instead of spending most proposals on infeasible assignments. The group check rejects assignments that use two members of the same repressor family, whose operator sites cross-react even though the proteins are nominally different gates.

## The user constraints file

Cello's UCF is a JSON document that holds everything library-specific: gate architectures built from nested parts, response-function parameters, part sequences, placement rules, and integration sites. Optional sections carry an input-composition function, cytometry distributions per gate state, and a toxicity table mapping input activity to relative OD600. The `Eco1C2G2T2` library replaces additive input composition with a weighted sum, modelling transcriptional roadblocking between adjacent tandem promoters. Five libraries ship with Cello 2.0 (Jones et al., *Nat. Protoc.* 2022), spanning *E. coli*, *S. cerevisiae* and *Bacteroides thetaiotaomicron*.

Separating the UCF from the compiler is the design decision that makes the tool reusable: retargeting to a new host is writing a new UCF, not modifying the compiler. It also localizes the compiler's blind spots. Cello does not model the effect of gate ordering on the DNA, so permutation-dependent behaviour (Ch. 308) is outside what any UCF can express.

## Placement and design rule checking

Placement orders transcription units and parts into a linear sequence subject to rules written in Eugene, a constraint language with primitives for adjacency, orientation, counting and forbidden pairs:

```text
Rule r1( ON circuit: SOME_AFTER pTac );
Rule r2( ON circuit: FORBID [pBAD, pBAD] );          // no repeated promoter
Rule r3( ON circuit: pSrpR BEFORE srpR_cds );
Rule r4( ON circuit: ALL_FORWARD );                   // single orientation
```

Design rule checks that matter in practice and that a competent flow enforces:

| Rule | Reason | Consequence of violation |
|---|---|---|
| No repeated sequence > ~100 bp with high identity | homologous recombination | construct deletes itself in days (Ch. 356) |
| Terminator between every transcription unit | read-through | gates leak in the OFF state; dynamic range collapses |
| Insulating ribozyme between promoter and RBS | 5′ UTR context | translation rate varies with upstream promoter (Ch. 311) |
| Convergent transcription avoided | supercoiling and collisions | expression drops unpredictably on both sides |
| Restriction sites for the assembly standard excluded | assembly failure | cloning fails silently or drops a fragment |
| Codon usage and GC window constraints | synthesis and expression | sequence fails synthesis vendor screening or expresses poorly |

Repeat avoidance is the rule most often violated by automated placement, because reusing a well-characterized terminator or RBS across several transcription units is exactly what a part library encourages. The standard remedy is a set of functionally equivalent, sequence-divergent terminators and RBSs — the reason terminator libraries such as the L3S series exist in multiple variants with the same measured strength and low pairwise identity.

## Round-tripping and what gets lost

A specification-to-construct round trip is: Verilog in, SBOL and sequence out, construct built, measured, and the measurements fed back to update the UCF. The loop closes only if the measurement is in the same units the UCF uses, which is the practical reason calibration (Ch. 309) is a prerequisite for design automation rather than an adjunct to it.

What survives the trip: sequences, hierarchy, part roles, and ordering constraints expressed as SBOL `Constraint` objects. What is lost: library-specific response parameters that are not in SBOL's data model, Eugene rules beyond simple precedence, and the provenance linking a gate's parameters to the experiment that produced them. Designs therefore tend to live in the tool that produced them, and cross-tool interoperability remains partial despite a shared format.

## Beyond combinational logic

Other tools in the GDA space target what Cello does not:

- **iBioSim, SBOLDesigner, Phoenix** — design entry, model generation and analysis over SBOL, including sequential circuits.
- **Eugene, Pigeon, Owl** — constraint specification and visualization.
- **CellMincer-class and RBS/promoter design tools** — part-level sequence design against a predictor rather than selection from a library (Ch. 311), which turns technology mapping from discrete selection into continuous optimization.
- **d-Tailor, DNA Chisel** — multi-objective sequence optimization under hard constraints (restriction sites, repeats, GC, codon usage), the step every flow needs before synthesis.

```python
from dnachisel import (DnaOptimizationProblem, AvoidPattern, EnforceGCContent,
                       EnforceTranslation, AvoidHairpins, UniquifyAllKmers)

problem = DnaOptimizationProblem(
    sequence=cds_sequence,
    constraints=[
        AvoidPattern("BsaI_site"),
        AvoidPattern("BsmBI_site"),
        EnforceGCContent(mini=0.40, maxi=0.60, window=50),
        EnforceTranslation(),
        AvoidHairpins(stem_size=20, hairpin_window=200),
        UniquifyAllKmers(k=15),             # repeat avoidance for recombination
    ],
    objectives=[],
)
problem.resolve_constraints()
optimized = problem.sequence
```

`UniquifyAllKmers` is the constraint that enforces the repeat rule above, and it is the one that most often conflicts with `EnforceTranslation` in GC-extreme hosts; when the solver cannot satisfy both, the honest resolution is to relax the GC window rather than the repeat constraint, because a repeat is a failure mode that appears after the experiment has started.

## Where the flow stops being predictive

The compiler predicts a truth table and a quantitative response. Nielsen et al. (*Science* 2016) built 60 compiled circuits in *E. coli* NEB 10-beta against the `Eco1C1G1T1` constraints file, each as the software specified with no additional tuning. 45 of the 60 performed correctly in every output state, and across all circuits 412 output states were measured of which 92% matched prediction; the largest circuits used up to 10 regulators and 55 parts. The reported causes of the failures are specific and are the same list a designer confronts today:

- repressors that became toxic above an expression threshold, with two circuits showing a growth defect;
- transcriptional roadblocking by a promoter in the downstream position of a NOR gate reducing upstream transcription;
- gate responses that did not connect as predicted, that is, signal mismatch after composition;
- unexpected behaviour from one input sensor (the aTc sensor, in seven circuits) and from one gate (AmtR, in two);
- genetic instability from homologous recombination between reused parts, addressed by moving to sequence-diverse terminators and insulators.

A transient fault state was observed in one four-layer circuit. No multi-generation stability data accompanies the correctness figures, so "45 of 60 correct" is a statement about behaviour at the time of measurement and not about persistence (Ch. 356).

Cello 2.0's own documentation defers its accuracy discussion to its manual and states that the tool does not model gate ordering. The failure modes, in the order they are encountered:

1. **Toxicity.** A gate assignment with a good logic score expresses a repressor at a level the host does not tolerate. UCF toxicity tables are the mitigation, and they are measured per gate in isolation, so combined toxicity is underestimated.
2. **Signal mismatch after composition.** Resource competition shifts thresholds (Ch. 308, Ch. 313); the compiler assumes they are fixed.
3. **Retroactivity.** Fan-out greater than one loads the driving gate; the compiler models fan-out as free.
4. **Evolutionary instability.** A high-burden circuit mutates during the growth required to measure it (Ch. 356).

A circuit-level predictor that incorporates (2) and (3) requires a host-aware model with parameters that are not in any current UCF. Ch. 334 takes up the measurement side of this gap.
