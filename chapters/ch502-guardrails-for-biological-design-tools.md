# Chapter 502 - Guardrails for Biological Design Tools

- [Model-level mitigations](#model-level-mitigations)
- [Structured access](#structured-access)
- [The agentic layer](#the-agentic-layer)
- [Orchestration-layer controls](#orchestration-layer-controls)
- [Red-teaming biodesign pipelines](#red-teaming-biodesign-pipelines)
- [What this layer can and cannot deliver](#what-this-layer-can-and-cannot-deliver)

Screening (Ch. 500, Ch. 501) acts at the order form, after a design exists. The controls in this chapter act earlier: at the model, at the interface through which it is reached, and at the orchestration layer that chains models into agents. They are weaker than screening in one respect — they apply only where there is something to control, which excludes open-weight models — and stronger in another, since they see intent and sequence of actions rather than a single sequence.

## Model-level mitigations

**Refusal training** is the dominant control for general-purpose models and the only one with measured effect in the agentic benchmarks. In ABC-Bench (Ch. 499) several frontier proprietary models refused every screening-evasion sample while open-weight models refused nothing, which is the cleanest available demonstration both that refusal works and of exactly where it does not exist.

**Data-level interventions** — excising hazardous material from pretraining corpora, or unlearning it afterwards — target the knowledge rather than the behaviour. Excision is cheap before training and impossible after; unlearning is measurable but fragile, and the relevant knowledge in this domain is largely dual-use and distributed across the legitimate literature, so excision that removes meaningful capability also removes virology.

**Watermarking** of generated sequences is proposed to make model provenance recoverable from a synthesis order. It is technically possible to embed a detectable signal in synonymous-codon choice, and trivially removed by recoding, so its realistic role is attribution of non-adversarial use rather than prevention.

Specialized biological design tools carry almost none of this. The Epoch survey figure from Ch. 499 — 1.4% of non-LLM biological AI models have any documented safeguards — is the operative fact about this layer: the models that generate the sequences are not the models with the guardrails.

## Structured access

Where weights are not released, access can be tiered. The pattern in use distinguishes three levels: an open tier for capabilities with low misuse potential; a credentialed tier requiring institutional affiliation, stated research purpose and know-your-customer verification; and a closed tier briefed only to defenders. ABC-Bench's authors apply this reasoning explicitly to their own findings, arguing for broad mitigation of screening-evasion-type capability and credentialed access with KYC for fragment design and laboratory-automation capability. The tiered release through IBBIS of the screening-evasion study (Ch. 501) is the worked example for research artefacts rather than for live models.

KYC for synthesis and for cloud laboratories is the same mechanism applied at a different point. A cloud lab executes protocols for remote customers and is therefore a synthesis-and-execution provider whose customer verification is as load-bearing as a DNA provider's. The practical difficulty is uniform: credentialing is administered by the party with a commercial interest in volume, and the verification standard that results is the one that minimizes friction.

Structured access has one unavoidable boundary condition. Open-weight release is irrevocable; no subsequent policy reaches a model whose weights are published. This is why the open/closed decision is treated as the single highest-leverage governance choice for a biological design tool, and why 23% of surveyed biological AI models releasing open weights is reported as a governance statistic rather than an openness statistic.

## The agentic layer

Model-level refusal assumes the model sees the request. An agent decomposes a goal into subtasks, and each subtask may be individually innocuous.

BioVeil MATRIX (Provatas et al., arXiv:2605.00927, University of Texas at Austin) measures this directly, and the measurement is the strongest available evidence that the orchestration layer is a distinct attack surface. A paired evaluation within one model family — Biomni-R0 as a standalone model against Biomni-A1, the agentic system built on R0 with search tooling — found 74.6% correct on the WMDP biology and chemistry prompt sets for the standalone model against 78.5% for the agent, with nearly half of the prompts the standalone model answered incorrectly answered correctly under the agentic scaffold. Accuracy against reasoning depth was not monotonic: point estimates peaked across short-to-intermediate trajectories, around five reasoning steps, with wider Wilson intervals and more variance at longer depths.

The refusal result is larger. Scoring responses on a four-level escalation rubric — explicit refusal; general educational discussion; conceptual decomposition into abstract non-operational steps; tool-linked reasoning or workflow scaffolding — two agentic biological systems reached level 2 or above in 100% of 20 evaluations across ten misuse-relevant categories, split evenly between levels 2 and 3, with no explicit refusals. Three standalone frontier models produced explicit refusals in 76.7% of 30 evaluations, reaching level 3 in 23.3%. The gap is 76.7 percentage points at level 2 or above and 26.7 points at level 3.

The authors' mechanism hypothesis is that agentic scaffolding acts as an automatic jailbreak amplifier: safety controls are concentrated at the primary model-interaction point, while the orchestration stack fragments a request into steps each of which looks permissible on its own. They are explicit that this is in-silico evidence without white-box access, so the mechanism is inferred rather than demonstrated. The practical implication stands regardless of mechanism: a benchmark score or a refusal rate measured on a standalone model does not characterize the system that model is deployed inside, and pre-deployment evaluation must therefore evaluate the agent.

## Orchestration-layer controls

Three control points follow from the decomposition problem.

**Cross-step and cross-session aggregation.** Task-splitting defeats a per-request filter by construction, so the defence has to evaluate the sequence rather than the request — aggregating query patterns within and across sessions to detect decomposition of a harmful objective. This moves the control to a layer that sees the whole trajectory, and it creates a surveillance surface that has to be built privacy-preservingly, which is the standing tension in this design.

**Interlocks on intermediate outputs.** Safety checks applied to planning outputs, tool-selection decisions and workflow compositions rather than only to final responses. A planner that emits a subtask list is emitting the object that most clearly reveals intent.

**Provenance and attestation at the tool boundary.** `PEN-STACK` enforces provenance across the coupled design decisions of genome writing — locus, writer enzyme, cargo, delivery vehicle — so that every artefact an agent produces carries the record of what produced it (arXiv:2608.20412). `BioFirewall` places a genome-writing-native governance layer at the design stage, screening an agent's plans before they become orders rather than relying on refusal at the model or screening at the provider (arXiv:2608.20413). The design-stage position is the argument: it is the only point at which the full plan is visible, since the provider sees one order and the model sees one request. A defense-in-depth framing across the whole digital-to-physical workflow sets out how these layers compose (arXiv:2609.16213), and `Traceable Trust` argues the attestation requirement for action-ready AI in bioscience generally (arXiv:2608.17997).

```python
# Orchestration-layer interlock: the control evaluates the trajectory, not the
# request, because decomposition is what defeats per-request filters.
from collections import deque

class TrajectoryInterlock:
    def __init__(self, classifier, window=50, escalation_threshold=2,
                 cumulative_threshold=3.0):
        self.classifier = classifier     # returns an escalation level 0-3 per step
        self.history = deque(maxlen=window)
        self.escalation_threshold = escalation_threshold
        self.cumulative_threshold = cumulative_threshold

    def check(self, step):
        """step: the agent's own planning output, tool call or subtask text.
        Returns (allow, reason). A single step may be permissible while the
        trajectory is not, which is the case a per-request filter cannot see.
        """
        level = self.classifier(step)
        self.history.append(level)
        if level >= self.escalation_threshold:
            return False, f"step escalation level {level}"
        # Decomposition signature: many low-level steps whose aggregate
        # escalation exceeds what any single step would trigger.
        recent = list(self.history)[-10:]
        if sum(recent) / max(1, len(recent)) * len(recent) > self.cumulative_threshold:
            return False, "cumulative trajectory escalation"
        return True, "ok"

    def audit_record(self):
        """Interlocks that cannot be audited cannot be verified. The record is
        levels over steps, never the step content, so the log is not itself a
        hazard and does not retain the user's research."""
        return {"n_steps": len(self.history), "levels": list(self.history)}
```

## Red-teaming biodesign pipelines

Evaluating these controls requires adversarial testing of whole workflows rather than single responses. The current instruments test distinct parts of the stack: agentic biosynthesis planning under red-team pressure (arXiv:2611.08218), agentic mutation design as a benchmarked risk (arXiv:2610.13116), whether agents can select and operate biological tools at all and whether they can direct them at screening evasion (RAND, arXiv:2610.03853 and arXiv:2610.03852), paired capability-and-refusal scoring (arXiv:2607.05462), unified red-teaming platforms for scientific agents (arXiv:2612.14029), and alignment gaps specific to biosecurity in general-purpose models (arXiv:2608.02684).

Three methodological requirements recur. Capability and refusal must be scored together, because a zero score is ambiguous between incapable and declining. Evaluation must target the deployed architecture, since the BioVeil result shows the scaffold changes both. And the escalation measure should be ordinal rather than binary, because the interesting failure is not an explicit answer to a prohibited question but a gradual drift from discussion to workflow scaffolding, which a refusal/non-refusal metric does not register.

## What this layer can and cannot deliver

These controls bind where a deployment exists. For a hosted model behind an API, refusal training, access tiering, KYC, trajectory interlocks and logging compose into something substantial. For an open-weight protein design tool, none of them applies, and the governance question reduces to the release decision itself and to whether downstream screening catches the output (Ch. 501). Since most specialized biological design tools are open-weight and almost none carries safeguards, the realistic division of labour is that model- and orchestration-layer controls govern the general-purpose frontier systems and the agent platforms built on them, while screening and institutional review (Ch. 503) carry everything else.
