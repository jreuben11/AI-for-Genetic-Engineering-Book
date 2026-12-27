# Chapter 462 - Self-Driving Labs

- [Architecture](#architecture)
- [Orchestration frameworks](#orchestration-frameworks)
- [What has been demonstrated](#what-has-been-demonstrated)
- [The gap between demonstration and generalization](#the-gap-between-demonstration-and-generalization)
- [What to build](#what-to-build)

A self-driving lab closes the loop in software: a planner proposes experiments, an orchestrator executes them on instruments, results return to the planner, and the cycle repeats without a human in the loop. The components exist and the integration is the hard part. The honest state of the field is that demonstrations work on the problems they were built for and generalize poorly, and the literature has begun to say so.

## Architecture

Four layers, each with a distinct failure mode.

**Planner.** The optimization or active-learning algorithm (Part LVII) that selects the next batch. Fails by proposing designs that cannot be built, by exploiting a reward model's error, or by converging prematurely.

**Orchestrator.** Translates a batch of designs into a schedule of instrument operations, dispatches them, handles errors, and collects results. Fails by deadlocking, by mis-scheduling a time-critical step, or by silently continuing after a failed operation.

**Driver layer.** Per-instrument control. Fails at the interface: vendor APIs differ, some instruments have no API, and a driver that works for one firmware version does not for the next.

**Data layer.** Provenance, parsing of instrument output, and the join back to designs (Ch. 461). Fails by losing the mapping between a well and a design, which silently corrupts every downstream model.

```python
import asyncio
from dataclasses import dataclass
from enum import Enum

class State(Enum):
    PLANNED = "planned"; QUEUED = "queued"; RUNNING = "running"
    DONE = "done"; FAILED = "failed"

@dataclass
class Operation:
    op_id: str
    instrument: str
    method: str
    params: dict
    depends_on: tuple[str, ...] = ()
    deadline_s: float | None = None          # time-critical steps: a cell culture
    state: State = State.PLANNED             # cannot wait for a free plate reader

class Orchestrator:
    """Dependency-aware dispatch with explicit failure propagation.

    The two behaviours a research orchestrator must get right and often does
    not: never start an operation whose dependency failed, and never silently
    exceed a biological deadline.
    """
    def __init__(self, drivers: dict):
        self.drivers, self.ops, self.results = drivers, {}, {}

    def submit(self, ops: list[Operation]):
        for o in ops:
            self.ops[o.op_id] = o

    def _ready(self):
        return [o for o in self.ops.values()
                if o.state is State.PLANNED
                and all(self.ops[d].state is State.DONE for d in o.depends_on)]

    def _poisoned(self):
        """Mark operations unreachable because an ancestor failed."""
        changed = True
        while changed:
            changed = False
            for o in self.ops.values():
                if o.state is State.PLANNED and any(
                        self.ops[d].state is State.FAILED for d in o.depends_on):
                    o.state = State.FAILED; changed = True

    async def _run_one(self, o: Operation):
        o.state = State.RUNNING
        try:
            coro = self.drivers[o.instrument].call(o.method, **o.params)
            if o.deadline_s:
                self.results[o.op_id] = await asyncio.wait_for(coro, o.deadline_s)
            else:
                self.results[o.op_id] = await coro
            o.state = State.DONE
        except Exception as exc:                       # includes TimeoutError
            o.state = State.FAILED
            self.results[o.op_id] = {"error": repr(exc)}

    async def run(self):
        while any(o.state in (State.PLANNED, State.QUEUED, State.RUNNING)
                  for o in self.ops.values()):
            self._poisoned()
            batch = self._ready()
            if not batch:
                if not any(o.state is State.RUNNING for o in self.ops.values()):
                    break                               # deadlock or all terminal
                await asyncio.sleep(0.5); continue
            await asyncio.gather(*(self._run_one(o) for o in batch))
        return {k: (v.state.value, self.results.get(k)) for k, v in self.ops.items()}
```

Marking downstream operations as failed when an ancestor fails — the `_poisoned` pass — is the behaviour that distinguishes a usable orchestrator from a demonstration. Without it, a failed assembly step is followed by a culture of nothing, an assay of nothing, and a measurement that enters the dataset as a real zero.

## Orchestration frameworks

**ChemOS 2.0** is the reference orchestration platform for self-driving laboratories, integrating experiment planning, instrument control and data management, with a lineage in the Ada and self-driving-lab work from the chemistry side. Its contribution is the separation of concerns: the planner is an interchangeable component, the orchestrator handles scheduling and provenance, and the drivers are per-instrument.

**MCP-based controllers.** The Model Context Protocol provides a uniform interface between a language-model agent and a tool, and controllers such as NIMO expose instruments and analysis routines as MCP tools so that an agent can plan and execute without bespoke integration per instrument. The attraction is that the integration burden — the driver layer, historically the dominant engineering cost — becomes a matter of writing a tool schema. The risk is that an agent composing tool calls has no model of physical constraints: it will schedule an operation on a busy instrument, exceed a biological deadline, or dispatch a step whose prerequisite failed, unless the orchestrator enforces those invariants beneath it. The division of labour that works puts planning in the agent and *invariants* in the orchestrator.

**Minimal working examples.** A body of work deliberately builds the smallest possible complete self-driving-lab testbed — a cheap pump, a cheap spectrometer, a simple objective — to separate the loop's logic from the facility's complexity. These are valuable out of proportion to their scientific content, because they let orchestration and planning methods be debugged without consuming a biofoundry's capacity, and because they make the loop's logic reproducible by groups without a facility.

## What has been demonstrated

Closed-loop autonomous experimentation has produced genuine results in chemistry and materials — self-optimizing reactions, autonomous discovery of catalysts and formulations — where the experiment is a liquid handling plus a spectroscopic readout and the cycle time is minutes to hours. In biology, demonstrations exist for growth-based optimization, media design, enzyme assays and strain screening, and the cycle time is days to weeks (Ch. 461).

The pattern across demonstrations: the loop runs, the objective improves, the improvement is modest and is comparable to what a competent human would achieve with the same number of experiments. The claim that distinguishes a self-driving lab from automation plus a scientist is that it operates without human judgement in the loop, and the evidence for that claim is thinner than the demonstrations suggest, because most published loops involved substantial human intervention that the paper does not detail.

## The gap between demonstration and generalization

The specific findings, which are now being measured rather than asserted.

**Task transfer fails.** Agentic self-driving microscopy benchmarks report that systems support qualification on the tasks they were configured for and fail to generalize to unseen tasks (Ch. 468). The same pattern appears across self-driving-lab demonstrations: the loop is tuned to its objective, its instruments and its failure modes, and moving it to a new objective is a re-engineering project, not a configuration change.

**Error recovery is the unsolved component.** A human scientist notices that a culture looks wrong, that a plate was sealed badly, that a reagent precipitated. An automated loop measures what it was told to measure. The failure modes an automated loop cannot see are the ones that corrupt data silently, and building in the checks requires anticipating them — which is exactly what a novel experiment precludes.

**The honest accounting of autonomy.** A useful discipline for reading or writing a self-driving-lab paper: report how many human interventions occurred per campaign, of what kind, and how long the longest unattended stretch was. Papers that report this show numbers far from zero; papers that do not report it should be assumed similar.

```python
def autonomy_report(campaign_log):
    """The metrics a self-driving-lab claim should carry."""
    interventions = [e for e in campaign_log if e["type"] == "human_intervention"]
    runs = [e for e in campaign_log if e["type"] == "operation"]
    failures = [e for e in runs if e.get("state") == "failed"]
    gaps, last = [], None
    for e in sorted(campaign_log, key=lambda x: x["t"]):
        if e["type"] == "human_intervention":
            if last is not None:
                gaps.append(e["t"] - last)
            last = e["t"]
    return {
        "n_human_interventions": len(interventions),
        "intervention_kinds": sorted({e["reason"] for e in interventions}),
        "longest_unattended_hours": max(gaps, default=0.0) / 3600.0,
        "operation_failure_rate": len(failures) / max(len(runs), 1),
        "interventions_per_round": len(interventions) /
                                   max(len({e["round"] for e in runs}), 1),
    }
```

## What to build

For a group adding a closed loop to an existing biofoundry, the order that works: first the data layer with verified-sequence keying and full provenance (Ch. 461), because every later component consumes it; then the orchestrator with dependency and deadline invariants, which is where silent corruption originates; then protocol execution for one workflow end to end, measured for reproducibility against a human-executed control; then the planner, which is the component most papers start with and the least likely to be the bottleneck.

The planner is last because the methods of Part LVII are mature and interchangeable, while the three layers beneath them are bespoke per facility and are where campaigns actually fail. A correct planner over a corrupted data layer produces designs optimized against noise.
