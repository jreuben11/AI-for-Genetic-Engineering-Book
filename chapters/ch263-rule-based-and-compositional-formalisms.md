# Chapter 263 - Rule-Based and Compositional Formalisms

- [Combinatorial complexity](#combinatorial-complexity)
- [BioNetGen](#bionetgen)
- [Kappa](#kappa)
- [Petri nets](#petri-nets)
- [Process algebras and bigraphs](#process-algebras-and-bigraphs)
- [Choosing](#choosing)

Writing a reaction network by hand fails for systems with combinatorial state. A receptor with four phosphosites, two adaptor binding sites and a dimerization interface has more distinguishable states than a modeller will enumerate, and most of them are never populated. Rule-based languages specify the *rules* a reaction obeys and let the reaction network be generated, or never generated at all.

## Combinatorial complexity

A protein with $n$ independently modifiable sites has $2^n$ internal states; a complex of $k$ such proteins has up to $\prod 2^{n_k}$ states, multiplied again by bond configurations. Published EGFR and FcεRI models reach $10^6$–$10^{23}$ distinct species from a few dozen rules. The point is not that the number is large but that it is mostly irrelevant: at any moment a tiny fraction of species has non-zero copy number, and the reachable set depends on the initial condition.

Three responses: enumerate the network and accept the size (feasible to $10^4$–$10^6$ species), restrict the model by hand to the states believed relevant (introduces an unstated assumption at every omission), or simulate without ever building the network.

## BioNetGen

BNGL declares molecule types with named components and allowed component states, then rules as transformations on *patterns* — partial specifications matched against the species present.

```
begin model
begin parameters
  NA        6.022e23
  V         1e-12       # litres
  R_tot     1e4         # receptor copies
  L_tot     1e4
  kp1       1e-6/(NA*V) # ligand binding, per-molecule
  km1       0.01
  kp2       1e-7/(NA*V) # dimerisation
  km2       0.1
  k_phos    1.0
  k_dephos  0.2
  kp_ad     1e-6/(NA*V)
  km_ad     0.05
end parameters

begin molecule types
  L(r)
  R(l, d, Y1~0~P, Y2~0~P)
  Adaptor(sh2)
end molecule types

begin seed species
  L(r)                       L_tot
  R(l, d, Y1~0, Y2~0)        R_tot
  Adaptor(sh2)               5e3
end seed species

begin reaction rules
  # 1. Ligand binding, independent of receptor phosphorylation state
  L(r) + R(l) <-> L(r!1).R(l!1)                       kp1, km1

  # 2. Only ligand-bound receptors dimerise
  L(r!+).R(l!+,d) + L(r!+).R(l!+,d) <-> \
      L(r!+).R(l!+,d!3).R(l!+,d!3).L(r!+)             kp2, km2

  # 3. Trans-phosphorylation within a dimer: the pattern requires a d bond
  R(d!+, Y1~0) -> R(d!+, Y1~P)                        k_phos
  R(d!+, Y2~0) -> R(d!+, Y2~P)                        k_phos

  # 4. Dephosphorylation anywhere
  R(Y1~P) -> R(Y1~0)                                  k_dephos
  R(Y2~P) -> R(Y2~0)                                  k_dephos

  # 5. Adaptor recruitment to either phosphosite
  R(Y1~P) + Adaptor(sh2) <-> R(Y1~P!1).Adaptor(sh2!1) kp_ad, km_ad
  R(Y2~P) + Adaptor(sh2) <-> R(Y2~P!1).Adaptor(sh2!1) kp_ad, km_ad
end reaction rules

begin observables
  Molecules  pY1        R(Y1~P!?)
  Molecules  Dimers     R(d!+)
  Molecules  Recruited  Adaptor(sh2!+)
end observables
end model

generate_network({overwrite=>1, max_iter=>20})
simulate({method=>"ssa", t_end=>120, n_steps=>240})
```

Rule 3 is the construction that the formalism exists for: `R(d!+, Y1~0)` matches any receptor with *some* bond at `d` and an unphosphorylated Y1, irrespective of Y2's state, ligand occupancy or what is bound to its partner. One rule covers what would be dozens of reactions.

Two semantics matter. `!+` means "bound to anything", `!?` means "bound or not", `!1` names a specific bond; confusing `!+` and `!?` in an observable silently changes what is counted. And rules are applied with multiplicity: a rule matching a symmetric complex in two ways fires at twice the rate unless the symmetry factor is handled, which BioNetGen does automatically and hand-written networks usually do not.

**Network-free simulation.** NFsim (Sneddon, Faeder and Emonet, *Nature Methods* 2011) never builds the network: it maintains a population of molecule instances, indexes them by the patterns that match, and fires rules on sampled instances. Cost scales with molecule count rather than species count, so it handles models whose network is unenumerable. The trade-off is that cost now scales with copy number, so a model with $10^8$ molecules of a simple species is cheaper to run by network generation.

## Kappa

Kappa is a site-graph rewriting language with the same purpose and tighter semantics: agents have sites, sites bear internal states and at most one bond, and rewriting is on graphs rather than on strings. Rules are rigid — a rule's left-hand side must be matched exactly as a connected pattern — which makes the rewriting theory clean and supports static analysis.

Two capabilities distinguish it:

**Static analysis.** KaSa computes site-graph invariants without simulating: which sites can ever be bound to which, which internal states are reachable, which rules can never apply. On a large model this finds dead rules and impossible contacts, which are modelling errors, before any compute is spent.

**Causal analysis.** Kappa can extract the causal history of a chosen event — the minimal set of prior rule applications necessary for it, compressed into a "story". This answers "why did this complex form in this trajectory", which no concentration time course does, and is the formalism's unique contribution. For a signalling model it produces the mechanistic narrative that would otherwise be asserted.

## Petri nets

A Petri net is places (species) holding tokens, transitions (reactions), and weighted arcs. The incidence matrix is the stoichiometric matrix, and the classical invariant analysis is the same linear algebra as metabolic network analysis under different names:

- **P-invariants** are non-negative left null vectors $y^\top N = 0$: conserved moieties (Ch. 248).
- **T-invariants** are non-negative right null vectors $N x = 0$: steady-state flux modes, the same objects as elementary flux modes.

Computing the non-negative basis, rather than any null-space basis, is the content: biological invariants must have non-negative coefficients to be interpretable as conserved pools or realizable flux modes.

```python
import numpy as np
from itertools import combinations

def minimal_p_invariants(N, tol=1e-9, max_support=None):
    """Non-negative minimal P-invariants (conserved moieties) of N (species x
    reactions), by the Fourier-Motzkin / double-description style elimination
    used for Petri-net invariants.  Returns rows y with y^T N = 0, y >= 0."""
    m = N.shape[0]
    # Start from the identity: each row is a candidate with its own support.
    Y = np.eye(m)
    A = N.astype(float).copy()
    for col in range(A.shape[1]):
        pos = [i for i in range(A.shape[0]) if A[i, col] > tol]
        neg = [i for i in range(A.shape[0]) if A[i, col] < -tol]
        zer = [i for i in range(A.shape[0]) if abs(A[i, col]) <= tol]
        rows_A, rows_Y = [A[i] for i in zer], [Y[i] for i in zer]
        for p in pos:
            for n in neg:
                a, b = A[p, col], -A[n, col]
                newY = b * Y[p] + a * Y[n]
                if max_support and np.count_nonzero(newY > tol) > max_support:
                    continue
                g = np.gcd.reduce(np.round(newY).astype(np.int64)) if \
                    np.allclose(newY, np.round(newY)) else 1.0
                if g and g != 0:
                    newY = newY / g
                rows_A.append(b * A[p] + a * A[n])
                rows_Y.append(newY)
        A, Y = np.array(rows_A), np.array(rows_Y)
        if len(Y) == 0:
            return np.zeros((0, m))
        # Drop non-minimal supports: keep y whose support contains no other's.
        supports = [frozenset(np.flatnonzero(y > tol)) for y in Y]
        keep = [i for i, s in enumerate(supports)
                if not any(j != i and supports[j] < s for j in range(len(Y)))]
        A, Y = A[keep], Y[keep]
    return Y

# Enzyme mechanism: E + S <-> ES -> E + P.  Species E, S, ES, P.
N = np.array([[-1,  1,  1],      # E
              [-1,  1,  0],      # S
              [ 1, -1, -1],      # ES
              [ 0,  0,  1]])     # P
print(minimal_p_invariants(N))
# -> E + ES (total enzyme) and S + ES + P (total substrate), as expected.
```

Extensions in use: stochastic Petri nets (transitions with rates, equivalent to the CME of Ch. 250), continuous Petri nets (equivalent to the ODE system), hybrid nets mixing both, and coloured Petri nets, where tokens carry data so that one net describes a family of structurally similar subsystems — the natural representation for a pathway replicated across compartments or cell types. Snoopy and Charlie are the standard tools; the practical value is that one coloured hybrid net can be unfolded into Boolean, stochastic and continuous instances for comparison, which is otherwise three separate models.

## Process algebras and bigraphs

Process algebras (π-calculus and its biological variants, Bio-PEPA) model molecules as communicating processes, with binding as channel communication. They brought compositional reasoning and bisimulation equivalence into systems biology and have largely been superseded for modelling practice by rule-based languages, which express the same things more directly.

**Bigraphs** (Milner) remain relevant for a different reason: they separate two orthogonal structures over the same nodes — a *place graph* giving containment (molecule in compartment in cell in tissue) and a *link graph* giving connectivity (bonds, signals, shared variables) — with rewriting rules acting on both. This is exactly the structure a multiscale biological model needs, because biological nesting and biological interaction are not the same relation and most frameworks conflate them.

The `process-bigraph` and `bigraph-schema` implementations behind Vivarium (Ch. 281) make this concrete: a model is a hierarchy of *stores* (the place graph) and *processes* with typed ports *wired* to stores (the link graph), each process declaring the types it reads and writes. A simulator is then a process; coupling two simulators is wiring their ports to shared stores and letting the engine reconcile updates. The composition is checked against a type schema, so a mismatch between a metabolic process emitting fluxes and a growth process expecting concentrations is a load-time error rather than a silent unit bug.

```python
# Vivarium-style composite: the wiring, not the solvers, is the model.
composite = {
    "metabolism": {
        "_type": "process",
        "address": "local:FBAProcess",
        "config": {"model": "iJO1366", "objective": "BIOMASS_Ec_iJO1366_core_53p95M"},
        "inputs":  {"external": ["environment", "metabolites"],
                    "internal": ["cytoplasm", "metabolites"]},
        "outputs": {"fluxes": ["cytoplasm", "fluxes"],
                    "growth_rate": ["cell", "growth_rate"]},
    },
    "expression": {
        "_type": "process",
        "address": "local:StochasticExpression",
        "config": {"genes": ["lacZ", "lacY"], "timestep": 1.0},
        "inputs":  {"growth_rate": ["cell", "growth_rate"]},
        "outputs": {"proteins": ["cytoplasm", "proteins"]},
    },
    "division": {
        "_type": "step",
        "address": "local:DivisionTrigger",
        "inputs":  {"mass": ["cell", "mass"]},
        "outputs": {"trigger": ["cell", "divide"]},
    },
}
```

The `["cytoplasm", "metabolites"]` paths are place-graph addresses; two processes writing the same address are coupled by construction, and the engine's update semantics (apply, then reconcile) decide what happens when both write in one step. That reconciliation policy — absolute set versus delta accumulation versus a custom updater per type — is the part that determines whether a composition is correct, and it is a declared property of the schema rather than a convention in the solver.

## Choosing

| Situation | Formalism |
|---|---|
| Combinatorial site states, network unenumerable | BNGL with NFsim, or Kappa |
| Need the causal history of an event | Kappa stories |
| Need static checks on a large mechanism | Kappa (KaSa) |
| Conserved moieties and flux modes from stoichiometry | Petri net invariants |
| One mechanism replicated across compartments or cell types | Coloured Petri nets |
| Coupling heterogeneous simulators across scales | Bigraph composition (Vivarium) |

The common property of the first four is that they trade simulation speed for analysability: a rule set can be checked, a network cannot. The common failure is treating a rule-based model as cheaper than the reaction network it denotes — it is cheaper to *write* and, in the enumerated case, exactly as expensive to simulate, because it is the same network.
