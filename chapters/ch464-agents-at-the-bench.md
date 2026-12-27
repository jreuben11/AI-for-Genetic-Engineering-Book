# Chapter 464 - Agents at the Bench

- [Grounding](#grounding)
- [The clearest reported closed-loop result](#the-clearest-reported-closed-loop-result)
- [Measurement-grounded, resource-efficient frameworks](#measurement-grounded-resource-efficient-frameworks)
- [Semantic representations and agentic self-play](#semantic-representations-and-agentic-self-play)
- [The safety boundary](#the-safety-boundary)

An agent at the bench is a language-model system whose actions cause physical events: a liquid transfer, an incubation, a measurement. The gap between that and an agent that writes analysis code is the gap between a wrong answer and a wasted plate — or, with the wrong reagent, a hazard. This chapter covers what grounding an agent in laboratory robotics requires, the clearest reported closed-loop results, and the frameworks for making the loop resource-efficient and safe.

## Grounding

Grounding is the correspondence between the agent's representation and the physical state of the laboratory. Four components, each of which is a source of error when absent.

**Inventory state.** What reagents exist, in what quantity, at what location, with what expiry and lot. An agent that plans a protocol against an assumed inventory produces a protocol that halts mid-run.

**Instrument state.** What is busy, what is calibrated, what is in an error state, what consumables are loaded. Scheduling against stale instrument state is the most common cause of a failed overnight run.

**Physical plausibility.** Volumes within vessel capacity, dead volumes accounted for, temperature and time within what the chemistry allows, no transfer from an empty well. These are checkable deterministically and must be checked by the orchestrator rather than trusted to the agent (Ch. 463).

**Observation.** What actually happened, as opposed to what was commanded. A dispense that failed, a plate that was not sealed, a culture that did not grow. Closing this loop requires instrumented feedback — liquid-level sensing, weight verification, plate imaging — and most facilities have little of it.

```python
from dataclasses import dataclass

@dataclass
class PhysicalCheck:
    ok: bool
    reason: str = ""

def validate_transfer(src_well, dst_well, volume_ul, labware) -> PhysicalCheck:
    """Deterministic plausibility checks the orchestrator owns, not the agent.

    Each of these has caused a real failed run: dead volume ignored, capacity
    exceeded, transfer from a well never filled, volume below the instrument's
    accurate range.
    """
    src_cap = labware[src_well.plate].well_capacity_ul
    dst_cap = labware[dst_well.plate].well_capacity_ul
    dead = labware[src_well.plate].dead_volume_ul
    if src_well.volume_ul - volume_ul < dead:
        return PhysicalCheck(False, f"{src_well} would drop below dead volume {dead} uL")
    if dst_well.volume_ul + volume_ul > dst_cap:
        return PhysicalCheck(False, f"{dst_well} would exceed capacity {dst_cap} uL")
    if volume_ul < labware[src_well.plate].min_accurate_ul:
        return PhysicalCheck(False, f"{volume_ul} uL below accurate range")
    if src_well.contents is None:
        return PhysicalCheck(False, f"{src_well} is empty")
    return PhysicalCheck(True)

def validate_protocol(ops, labware, inventory, instruments):
    """Simulate the protocol against tracked state before any instrument moves."""
    state = {k: v.copy() for k, v in labware.items()}
    problems = []
    for i, op in enumerate(ops):
        if op["instrument"] not in instruments or not instruments[op["instrument"]].available:
            problems.append((i, f"instrument {op['instrument']} unavailable"))
            continue
        if op["kind"] == "transfer":
            chk = validate_transfer(state[op["src"]], state[op["dst"]],
                                    op["volume_ul"], state)
            if not chk.ok:
                problems.append((i, chk.reason)); continue
            state[op["src"]].volume_ul -= op["volume_ul"]
            state[op["dst"]].volume_ul += op["volume_ul"]
        elif op["kind"] == "reagent_draw":
            have = inventory.get(op["reagent"], 0.0)
            if have < op["volume_ul"]:
                problems.append((i, f"insufficient {op['reagent']}: "
                                    f"{have} < {op['volume_ul']} uL"))
            inventory[op["reagent"]] = have - op["volume_ul"]
    return problems
```

Running this simulation before dispatch catches most plan errors at zero cost, and it is the single highest-value component in a bench agent's stack — far more valuable than improving the planner.

## The clearest reported closed-loop result

The most concrete demonstration of agent-driven molecular design closing on a hard target is in small-molecule design against cancer targets, where closed-loop cycles coupling generative design, synthesis and assay have reported binders reaching **single-digit nanomolar** potency. That is a meaningful endpoint: single-digit nanomolar is a lead-quality affinity, and reaching it through a loop rather than through a medicinal-chemistry campaign is the claim.

What to check in such a report, in order: how many cycles and how many compounds were synthesized and assayed in total; what the best compound in cycle one was, which separates the loop's contribution from the generator's prior; whether the target had known chemical matter in the training data, since reproducing a known chemotype is a different achievement from finding a novel one; whether the potency is a biochemical or a cellular measurement; and what fraction of the design, synthesis and assay decisions were made by the system rather than by chemists. Published loops of this kind involve substantial human medicinal-chemistry judgement, and the strongest results are best described as human-in-the-loop acceleration rather than autonomy.

## Measurement-grounded, resource-efficient frameworks

A bench agent spends reagents, instrument time and consumables, and a planning error costs real money. Frameworks for safe and resource-efficient agentic experimentation address this by making resources explicit in the agent's objective and in the orchestrator's enforcement:

**Budget as a first-class constraint.** The campaign scope of Ch. 463 — plates, spend, instrument hours — enforced at execution rather than requested in a prompt.

**Measurement grounding.** Every claim the agent makes must trace to a measurement in the provenance store. A report asserting a result that no recorded measurement supports is a detectable error, and the check is mechanical.

**Dry-run by default.** The protocol is simulated (above) and, for a novel protocol, executed once at small scale before the full batch.

```python
def measurement_grounded(claims, provenance):
    """Every quantitative claim must resolve to a recorded measurement.

    Catches the failure mode where an agent reports a plausible number that
    no experiment produced — the bench analogue of a fabricated citation
    (Ch. 483).
    """
    unresolved = []
    for c in claims:
        rec = provenance.lookup(design_id=c["design_id"], assay=c["assay"])
        if rec is None:
            unresolved.append({**c, "problem": "no measurement for this design/assay"})
        elif abs(rec.value - c["value"]) > 1e-6:
            unresolved.append({**c, "problem": f"claimed {c['value']}, recorded {rec.value}"})
        elif not rec.verified:
            unresolved.append({**c, "problem": "construct not sequence-verified"})
    return unresolved
```

## Semantic representations and agentic self-play

A line of work develops semantic representations of laboratory procedures and state so that agents can practise in simulation — self-play over an automated laboratory's action space, learning which action sequences achieve which state changes without consuming reagents. The motivation is sample complexity: an agent that must learn laboratory competence from real experiments cannot afford to.

The condition for this to transfer is that the simulator's state representation captures what matters, which for wet-lab work means capturing the failure modes rather than the successes. A simulator in which every dispense succeeds teaches an agent nothing about the skill that matters at the bench, which is noticing and recovering from the thing that went wrong. This is the same sim-to-real gap as in Ch. 452's process control, with the additional difficulty that the relevant physics — a precipitate, a bad seal, a contaminated culture — is not modelled by anyone.

## The safety boundary

An agent whose actions are physical requires a different safety analysis from one that writes code, and the structure is the same as for any privileged automation: the enforcement lives below the agent.

**Hard interlocks** on quantities and combinations that are hazardous regardless of intent — incompatible reagent pairs, volumes or concentrations outside the protocol's validated range, operations on biological material outside its containment level (Ch. 503). Enforced by the orchestrator against a static list, not inferred.

**Scope limits** on what the campaign may use (Ch. 463), enforced at the edge.

**Human approval gates** for irreversible or consequential steps — disposing of a sample, releasing material from containment, ordering synthesis of a new sequence (Ch. 500).

**Provenance** sufficient to reconstruct what was done, which is what makes an incident analysable.

The design principle is that an agent's instruction-following is not a control. A prompt saying "do not exceed 40 °C" is a preference; a thermocycler driver that refuses a setpoint above 40 °C is a control. Every constraint that matters belongs in the second category, and the biosecurity literature's conclusions about model-level versus infrastructure-level mitigation (Ch. 502) apply unchanged to physical automation.
