# Chapter 281 - Simulation Engines and Composition

- [The engines](#the-engines)
- [Vivarium: ports, stores and updaters](#vivarium-ports-stores-and-updaters)
- [The coupling problems](#the-coupling-problems)
- [Registries and reuse](#registries-and-reuse)
- [A practical sequence](#a-practical-sequence)

No single solver covers a whole cell. Metabolism wants a linear program, gene expression wants a stochastic simulation, diffusion wants a reaction–diffusion master equation, mechanics wants a physics engine. Composition is the engineering problem of running them together such that the result means something, and it is where most multiscale projects fail.

## The engines

| Engine | Formalism | Spatial representation | Notes |
|---|---|---|---|
| Lattice Microbes | RDME, GPU | Cubic voxel lattice with site types | Underlies the 4D whole-cell models of Ch. 280; `pyLM` for construction, VMD plugin for visualization |
| STEPS | RDME + deterministic | Tetrahedral mesh | Couples to electrophysiology; the choice for dendritic geometry |
| MCell | Particle, Monte Carlo | Triangulated surfaces | Ray-marching on meshes; dominant for synaptic geometry |
| Smoldyn, ReaDDy | Brownian dynamics particles | Continuous space | Single-molecule trajectories; ReaDDy adds particle interactions |
| VCell | ODE, stochastic, PDE | Compartmental or image-derived geometry | Imports SBML and BioNetGen; long-running curated model database |
| COPASI | ODE, stochastic, hybrid | None | The reference tool for ODE/CME systems analysis |
| libRoadRunner / Tellurium | ODE, stochastic | None | Fast SBML simulation with an embeddable C API |
| AMICI | ODE with sensitivities | None | Forward and adjoint sensitivities for SBML models (Ch. 269) |
| PySB, BioNetGen | Rule-based | None or via NFsim | Model written as Python/BNGL rules (Ch. 263) |

Choosing among them is mostly determined by the spatial representation the question needs, because that is the hardest property to change after the fact. Everything else — formalism, language, solver — is replaceable.

## Vivarium: ports, stores and updaters

Vivarium (Agmon, Spangler and colleagues, *Bioinformatics* 2022) separates the interface from the engine. A **process** is a unit of dynamics that declares a `ports_schema` naming the state variables it reads and writes, with a type, a default and — critically — an **updater** per variable. A **store** holds state in a hierarchical tree. A **composite** wires processes' ports to store paths; two processes wired to the same path are coupled by construction.

The engine advances processes with their own time steps, synchronizes at the shortest, collects each process's requested update, and applies it through the declared updater. That last step is where correctness lives: whether a process's output is an absolute value to set or a delta to accumulate determines what happens when two processes write the same variable, and it is a declared property rather than a convention in the solver.

```python
from vivarium.core.process import Process, Step
from vivarium.core.engine import Engine
from vivarium.core.composer import Composer
import numpy as np
from scipy.optimize import linprog


class MetabolismFBA(Process):
    """Constraint-based metabolism. Reads external metabolites and the enzyme
    state; writes exchange deltas and a growth rate.

    Exchange fluxes are 'accumulate' because several cells draw on the same pool;
    growth_rate is 'set' because this process owns it.
    """
    defaults = {"time_step": 1.0, "S": None, "exchange_idx": None,
                "biomass_idx": None, "kcat": None}

    def ports_schema(self):
        return {
            "external": {
                met: {"_default": 0.0, "_updater": "accumulate", "_emit": True}
                for met in self.parameters["exchange_metabolites"]
            },
            "enzymes": {
                enz: {"_default": 0.0, "_updater": "set"}
                for enz in self.parameters["enzyme_names"]
            },
            "cell": {
                "growth_rate": {"_default": 0.0, "_updater": "set", "_emit": True},
                "mass": {"_default": 1.0, "_updater": "accumulate", "_emit": True,
                         "_divider": "split"},
            },
        }

    def next_update(self, timestep, states):
        S = self.parameters["S"]
        # Enzyme capacity bounds, recomputed from the current proteome each step.
        ub = np.array([states["enzymes"].get(e, 0.0) * k
                       for e, k in zip(self.parameters["enzyme_names"],
                                       self.parameters["kcat"])])
        lb = np.where(self.parameters["reversible"], -ub, 0.0)
        for i, met in enumerate(self.parameters["exchange_metabolites"]):
            if states["external"][met] <= 0.0:
                lb[self.parameters["exchange_idx"][i]] = 0.0

        c = np.zeros(S.shape[1]); c[self.parameters["biomass_idx"]] = -1.0
        res = linprog(c, A_eq=S, b_eq=np.zeros(S.shape[0]),
                      bounds=list(zip(lb, ub)), method="highs")
        if not res.success:
            return {"cell": {"growth_rate": 0.0}}

        v = res.x
        mu = v[self.parameters["biomass_idx"]]
        exchange = {met: float(v[j] * states["cell"]["mass"] * timestep)
                    for met, j in zip(self.parameters["exchange_metabolites"],
                                      self.parameters["exchange_idx"])}
        return {
            "external": exchange,                      # accumulated into the pool
            "cell": {"growth_rate": float(mu),
                     "mass": float(states["cell"]["mass"] * mu * timestep)},
        }


class StochasticExpression(Process):
    """Gene expression by tau-leaping, on a much shorter step than metabolism.

    Protein counts are 'accumulate' and divide binomially at cell division, which
    is the correct divider for discrete molecules and the wrong one for
    concentrations.
    """
    defaults = {"time_step": 0.1}

    def ports_schema(self):
        return {
            "proteins": {
                g: {"_default": 0, "_updater": "accumulate",
                    "_divider": "binomial", "_emit": True}
                for g in self.parameters["genes"]
            },
            "cell": {"growth_rate": {"_default": 0.0}},     # read only
        }

    def next_update(self, timestep, states):
        rng = np.random.default_rng()
        mu = states["cell"]["growth_rate"]
        update = {}
        for g in self.parameters["genes"]:
            n = states["proteins"][g]
            synth = self.parameters["k_synth"][g]
            dilute = (self.parameters["k_deg"][g] + mu) * n
            births = rng.poisson(max(synth * timestep, 0.0))
            deaths = rng.poisson(max(dilute * timestep, 0.0))
            update[g] = int(births - min(deaths, n))
        return {"proteins": update}


class DivisionTrigger(Step):
    """A Step runs after processes within a time step, not on its own clock.
    Division restructures the hierarchy, so it must observe a settled state."""

    def ports_schema(self):
        return {"cell": {"mass": {"_default": 1.0}},
                "trigger": {"_default": False, "_updater": "set"}}

    def next_update(self, timestep, states):
        return {"trigger": states["cell"]["mass"] >= self.parameters["threshold"]}


class CellComposer(Composer):
    def generate_processes(self, config):
        return {"metabolism": MetabolismFBA(config["metabolism"]),
                "expression": StochasticExpression(config["expression"])}

    def generate_steps(self, config):
        return {"division": DivisionTrigger(config["division"])}

    def generate_topology(self, config):
        return {
            "metabolism": {"external": ("environment", "metabolites"),
                           "enzymes": ("cytoplasm", "proteins"),
                           "cell": ("cell",)},
            "expression": {"proteins": ("cytoplasm", "proteins"),
                           "cell": ("cell",)},
            "division": {"cell": ("cell",), "trigger": ("cell", "divide")},
        }
```

Three details in that listing are the whole of composition correctness. The **updater** on `external` is `accumulate`, so several cells drawing on one pool sum their draws rather than overwriting each other — had it been `set`, the last cell to run would silently win. The **divider** on protein counts is `binomial`, which is right for discrete molecules and wrong for a concentration, which should be `set`. And **division is a `Step`, not a `Process`**: it runs after the processes within a time step, on the settled state, because a structural change applied mid-step leaves half the processes writing into a store that no longer exists.

## The coupling problems

**Time-step reconciliation.** Processes have different natural steps — microseconds for diffusion, seconds for metabolism, minutes for division. Synchronizing at the shortest wastes work on the slow ones; letting each run freely means a fast process sees a stale slow state. Vivarium's engine advances each process at its own step and makes the slow state constant between its updates, which is a first-order approximation whose error is the splitting error of Ch. 267. Convergence must be checked by halving the coupling interval.

**Update semantics.** Absolute set, accumulate, or a custom updater. The failure case is two processes both believing they own a variable.

**Conservation across the boundary.** A flux leaving metabolism must arrive in the environment. Instrument the total and assert on it during development; a slow drift is a double-count or a dropped flux (Ch. 267).

**State representation mismatch.** Counts, concentrations, fluxes, and mass fractions are all used, and the conversion requires a volume that may itself be a dynamic variable. A typed schema makes this a load-time error; an untyped dictionary makes it a wrong answer.

**Structural change.** Division, death, differentiation and movement change the hierarchy at runtime. Every process holding state for a cell must have a declared divider, and the ones that do not will quietly carry the parent's value into both daughters.

**Serialization cost.** At colony scale the engine spends substantial time moving state between processes rather than computing. The *E. coli* colony work (Ch. 279) stored simulation state in MongoDB on a 224-core machine for exactly this reason — the data volume is the bottleneck before the dynamics are.

## Registries and reuse

Composition presupposes that the components can be found and run. **BioSimulators** (Ch. 268) provides this at the tool level: containerized simulators with a standard command-line interface taking a COMBINE archive and a machine-readable declaration of which formats, SED-ML features and KiSAO algorithms each supports, which makes simulator selection a query rather than a literature search. **BioModels** provides the models. Together they make a composition reproducible by a reader who has neither the code nor the environment.

The gap is between tool-level and process-level reuse. A containerized simulator can be invoked; it cannot be wired into a composite at sub-second granularity, because the container boundary is too coarse. Process-level reuse requires the processes to share a type system, which is what the `bigraph-schema` and `process-bigraph` successors to Vivarium provide (Ch. 263): a declared type per port, checked at composition time, so that a metabolic process emitting fluxes and a growth process expecting concentrations fail to compose rather than composing wrongly.

## A practical sequence

1. **Decide the spatial representation first.** It is the hardest property to change and it eliminates most engines.
2. **Validate each component standalone** against its own reference, with the others held at a constant consistent state.
3. **Declare the interface explicitly**: variables, units, types, ownership, updater, divider.
4. **Instrument conservation** across every boundary and assert on it in the test suite.
5. **Run the time-step convergence check** and report it; a coupled solver without a convergence table is unvalidated.
6. **Profile before scaling.** Serialization, not dynamics, is usually the limit, and the fix is restructuring the state tree rather than optimizing a solver.
