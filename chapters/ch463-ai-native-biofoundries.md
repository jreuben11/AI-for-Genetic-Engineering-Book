# Chapter 463 - AI-Native Biofoundries

- [The cloud-edge architecture](#the-cloud-edge-architecture)
- [Natural language as the campaign specification](#natural-language-as-the-campaign-specification)
- [Active learning coupled to automated execution](#active-learning-coupled-to-automated-execution)
- [Autonomous enzyme-engineering campaigns](#autonomous-enzyme-engineering-campaigns)
- [What is genuinely new, and what is not](#what-is-genuinely-new-and-what-is-not)

An AI-native biofoundry inverts the design of Ch. 461: instead of automation controlled by scripts with a model bolted on, the facility is built so that a language-model agent is the primary interface and the DBTL cycle is specified in natural language. The architecture that has emerged is cloud-edge — planning and reasoning in the cloud, instrument control at the edge, coupled by a tool protocol — and the claims made for it are the ones in this Part most in need of careful reading.

## The cloud-edge architecture

The split is dictated by latency and reliability. Instrument control requires deterministic, low-latency, locally-resilient execution: a pipetting step cannot wait for a network round trip, and an instrument must fail safe if connectivity drops. Planning requires large models, large context and access to literature and databases, which live in the cloud.

```
 cloud                          |  edge (facility)
 ------------------------------ | ---------------------------------
 agent / planner (LLM)          |  orchestrator (deterministic)
 literature + database access   |  instrument drivers
 design models (Part LVII)      |  local provenance store
 campaign state and history     |  safety interlocks
        |  MCP tool calls, async, idempotent, with campaign-scoped scope
        +-------------------------------------------------------------
```

Three properties of the interface determine whether this works.

**Idempotence.** A tool call that times out must be safely retryable. A pipetting operation is not naturally idempotent — retrying it dispenses twice — so the protocol must carry an operation id and the edge must deduplicate.

**Asynchrony with handles.** A 48-hour culture cannot be a blocking call. The tool returns a handle; the agent polls or is notified.

**Scoped authority.** The agent's tool scope must be bounded by the campaign: which instruments, which reagents, which volumes, which total spend. The bound is enforced at the edge, not requested of the agent, because an agent's compliance with an instruction is not a safety mechanism (Ch. 502).

```python
from dataclasses import dataclass, field
import hashlib, json

@dataclass
class CampaignScope:
    """Authority bound enforced at the edge. The agent cannot widen it."""
    allowed_instruments: frozenset[str]
    allowed_reagents: frozenset[str]
    max_volume_ul: float
    max_plates: int
    max_spend_usd: float
    spent_usd: float = 0.0
    plates_used: int = 0

    def authorise(self, op: dict) -> tuple[bool, str]:
        if op["instrument"] not in self.allowed_instruments:
            return False, f"instrument {op['instrument']} outside campaign scope"
        for r in op.get("reagents", []):
            if r not in self.allowed_reagents:
                return False, f"reagent {r} outside campaign scope"
        if op.get("volume_ul", 0.0) > self.max_volume_ul:
            return False, "volume exceeds per-operation limit"
        if self.plates_used + op.get("plates", 0) > self.max_plates:
            return False, "plate budget exhausted"
        if self.spent_usd + op.get("cost_usd", 0.0) > self.max_spend_usd:
            return False, "spend budget exhausted"
        return True, "ok"

def operation_id(op: dict) -> str:
    """Stable id for deduplication: a retried call must not dispense twice."""
    return hashlib.sha256(json.dumps(op, sort_keys=True).encode()).hexdigest()[:16]

class IdempotentEdge:
    def __init__(self, scope: CampaignScope, drivers: dict):
        self.scope, self.drivers, self.seen = scope, drivers, {}

    async def execute(self, op: dict):
        oid = operation_id(op)
        if oid in self.seen:
            return {"op_id": oid, "status": "already_executed", **self.seen[oid]}
        ok, reason = self.scope.authorise(op)
        if not ok:
            return {"op_id": oid, "status": "refused", "reason": reason}
        result = await self.drivers[op["instrument"]].call(op["method"], **op["params"])
        self.scope.spent_usd += op.get("cost_usd", 0.0)
        self.scope.plates_used += op.get("plates", 0)
        self.seen[oid] = {"status": "done", "result": result}
        return {"op_id": oid, **self.seen[oid]}
```

## Natural language as the campaign specification

The claim is that a researcher states an objective — "improve the titer of this pathway in this host" — and the system plans and executes the cycle. What this requires beyond Ch. 462's components:

**Objective grounding.** The stated objective must become a measurable quantity with an assay, a readout, a success threshold and a budget. This translation is where ambiguity is resolved, and the resolution is a scientific decision: "improve titer" leaves open whether it means specific productivity, final titer, or titer at a fixed time, which are different objectives with different optima.

**Design-space construction.** The agent must determine what can be varied — which parts are available in the facility's inventory, which assemblies are constructible, what the combinatorial space is. This is the step where an agent's output is most checkable, because the space is enumerable and the constraints are explicit.

**Method selection.** Which optimizer, which batch size, how many rounds. The simulated-DBTL findings of Ch. 460 apply, and they are the kind of knowledge an agent can apply correctly from the literature.

The failure mode specific to natural-language specification is silent reinterpretation: the agent runs a valid campaign against an objective subtly different from the one intended, produces a coherent report, and nothing in the output reveals the substitution. The mitigation is to require the agent to emit the grounded objective as an explicit, checkable artefact — the assay, the readout, the threshold, the budget — before any execution, and to have a human sign that artefact rather than the natural-language request.

```python
@dataclass
class GroundedObjective:
    """The artefact a human signs, not the natural-language request.

    Every field here is a decision the agent made in translating the request,
    and each is a place where a valid campaign can answer the wrong question.
    """
    quantity: str                 # "final titer", "specific productivity", ...
    assay: str                    # the measurement, named
    units: str                    # absolute, calibrated
    timepoint: str                # when measured
    success_threshold: float
    comparator: str               # parent strain / best measured / library mean
    design_space: dict            # the enumerable variables and their levels
    budget: dict                  # designs per round, rounds, total spend
    constraints: list[str]        # thresholds that must hold, not be traded

    def checklist(self) -> list[str]:
        return [f"Measuring {self.quantity} by {self.assay} in {self.units} at {self.timepoint}",
                f"Success: >= {self.success_threshold} vs {self.comparator}",
                f"Space: {sum(len(v) for v in self.design_space.values())} levels "
                f"over {len(self.design_space)} variables",
                f"Budget: {self.budget}", f"Hard constraints: {self.constraints}"]
```

## Active learning coupled to automated execution

The combination that makes the architecture worth building: the planner's acquisition function (Ch. 454, Ch. 455) emits a batch, the orchestrator builds and measures it, and the model refits — with the whole cycle specified once rather than per round.

Where this genuinely helps is the bookkeeping, which is substantial and error-prone: mapping designs to wells, tracking which construct in which plate corresponds to which design, propagating sequence-verification results back into the training set, and handling the partial failures that make a built batch differ from a designed one. A system that does this correctly removes the most common source of silent data corruption in manual campaigns.

Where it does not help is the planning itself. The acquisition functions are a few hundred lines and work; the agent's contribution is orchestration, not optimization.

## Autonomous enzyme-engineering campaigns

Enzyme engineering is the most-reported application, for the reasons given in Ch. 450: the assay is quantitative and parallelizable, the design space is a protein, and the objective is unambiguous. Published autonomous campaigns run a library-design, build, assay and refit loop over several rounds with limited human intervention and report improvements in activity or stability over a parent.

Reading such a report requires the Ch. 453 decomposition — improvement over parent, over round-zero best, and against a random library at the same budget — plus the Ch. 462 autonomy accounting. The campaigns that report all of these show real but modest gains with non-trivial human intervention; the ones that report only the improvement over the parent are not comparable to them.

## What is genuinely new, and what is not

**New:** the integration cost of adding an instrument to a loop has fallen substantially, because a tool schema replaces a bespoke driver integration. This is a real and large change in what a small group can build.

**New:** the bookkeeping and provenance burden of a multi-round campaign can be automated reliably, which removes a known source of corruption.

**New:** a campaign can be specified at a higher level, so the human's time goes to the scientific decisions rather than to the plate maps.

**Not new:** the optimization. The methods are Part LVII's and predate the agents.

**Not new:** the throughput. The cycle time is biological (Ch. 461), and no architecture changes it.

**Not demonstrated:** autonomy in the sense of a system making a scientific judgement — recognizing that an experiment failed for a reason not anticipated, that an assay has stopped reporting what it was meant to, or that the objective as grounded is not the objective that matters. These are the judgements that constitute the scientist's contribution, and the benchmarks of Ch. 467 and Ch. 468 measure how far from them current systems are.
