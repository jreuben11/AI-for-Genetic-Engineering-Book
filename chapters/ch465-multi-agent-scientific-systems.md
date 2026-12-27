# Chapter 465 - Multi-Agent Scientific Systems

- [Architectures](#architectures)
- [Literature-grounded ideation](#literature-grounded-ideation)
- [Automating discovery: what has and has not been shown](#automating-discovery-what-has-and-has-not-been-shown)
- [Domain research-collaborator agents](#domain-research-collaborator-agents)
- [What to report](#what-to-report)

A multi-agent scientific system decomposes research into roles — generate hypotheses, critique them, search literature, design experiments, analyse results — and assigns each to a model instance with its own instructions and tools. The architecture is now standard; the evidence that the decomposition produces better science than a single well-prompted model is weaker than its adoption suggests, and the places where it demonstrably helps are specific.

## Architectures

**Co-scientist.** The pattern established by Google's AI co-scientist and its relatives: a generation agent proposes hypotheses, a reflection agent critiques them, a ranking agent runs a tournament to order them, an evolution agent refines the survivors, and a meta-review agent synthesizes. The tournament is the structural idea — pairwise comparison between hypotheses with a model as judge, aggregated into a ranking — and it addresses a real failure of single-pass generation, which is that a model asked for its best hypothesis produces a plausible one and cannot tell whether it is the best of the ones it could have produced.

**Role-specialized pipelines.** Fixed roles with fixed handoffs: a literature agent, a planner, a coder, a reviewer. Simpler, debuggable, and the dominant form in production systems.

**Teacher-audited systems.** A stronger model audits a weaker model's outputs, with the audit as a gate rather than as advice. The structure matters because it converts a capability difference into a reliability gain, and because the audit is cheap relative to the work.

**Debate and adversarial critique.** Two agents argue opposite positions and a judge decides. The motivation is to surface weaknesses a single critic misses; the measured benefit in scientific settings is unclear, and debate can produce confident disagreement about things neither participant knows.

```python
import itertools, random

def hypothesis_tournament(hypotheses, judge, rounds=3, k_factor=32.0, seed=0):
    """Elo over pairwise model judgements; the co-scientist ranking step.

    Pairwise comparison is more reliable than absolute scoring because a model
    asked to score a hypothesis 1-10 has no calibrated scale, while a model
    asked which of two is better uses the comparison the prompt supplies.
    """
    rng = random.Random(seed)
    rating = {h["id"]: 1200.0 for h in hypotheses}
    by_id = {h["id"]: h for h in hypotheses}
    for _ in range(rounds):
        order = list(rating)
        rng.shuffle(order)
        for a, b in zip(order[::2], order[1::2]):
            winner = judge(by_id[a], by_id[b])          # returns 'a' or 'b'
            ea = 1.0 / (1.0 + 10 ** ((rating[b] - rating[a]) / 400.0))
            sa = 1.0 if winner == "a" else 0.0
            rating[a] += k_factor * (sa - ea)
            rating[b] += k_factor * ((1.0 - sa) - (1.0 - ea))
    return sorted(rating.items(), key=lambda kv: -kv[1])

def judge_consistency(judge, pairs, n_repeats=3):
    """Measure the judge before trusting the tournament.

    Two properties must hold: order invariance (swapping the pair should swap
    the verdict) and repeat stability. A judge failing either produces a
    ranking that reflects presentation order, not quality.
    """
    flips, unstable = 0, 0
    for a, b in pairs:
        v1, v2 = judge(a, b), judge(b, a)
        if not ((v1 == "a" and v2 == "b") or (v1 == "b" and v2 == "a")):
            flips += 1
        reps = [judge(a, b) for _ in range(n_repeats)]
        if len(set(reps)) > 1:
            unstable += 1
    return {"order_inconsistency": flips / len(pairs),
            "repeat_instability": unstable / len(pairs)}
```

Measuring the judge is the step that separates a tournament from a ranking of presentation order, and it is almost never reported.

## Literature-grounded ideation

The mechanism by which these systems are supposed to produce novel hypotheses is recombination over the literature: retrieve findings from separate subfields and propose a connection. This is Swanson-style literature-based discovery (Ch. 481) with a language model in place of co-occurrence statistics, and it inherits that method's central difficulty — the base rate of useful output.

A literature-grounded ideation system generates many plausible hypotheses. Plausibility is cheap; most plausible hypotheses about biology are false, and the literature's own base rate for published hypotheses being replicated is not high. The quantity that matters is not whether the system generates good hypotheses but what fraction of its output is worth an experiment, and that fraction must be measured against the fraction for a domain expert given the same time.

```python
def ideation_evaluation(hypotheses, expert_panel, controls):
    """Evaluate ideation against the only comparator that means anything.

    controls: hypotheses generated by domain experts under matched time budget,
    shuffled in with the system's and scored blind. Without blinding and an
    expert control, a panel's enthusiasm measures fluency, not insight.
    """
    pooled = [{"text": h, "source": "system"} for h in hypotheses] + \
             [{"text": h, "source": "expert"} for h in controls]
    random.shuffle(pooled)
    scored = [{**p, "scores": [e.rate(p["text"]) for e in expert_panel]} for p in pooled]
    import numpy as np
    out = {}
    for src in ("system", "expert"):
        s = [np.mean(p["scores"]) for p in scored if p["source"] == src]
        out[src] = {"mean": float(np.mean(s)),
                    "frac_worth_an_experiment": float(np.mean(np.array(s) >= 4.0))}
    return out
```

## Automating discovery: what has and has not been shown

The strongest claims in this area are about end-to-end discovery — a system that generated a hypothesis, tested it, and found something true that nobody knew. The evidence is covered in Ch. 511; the summary relevant here is that the reported cases involve substantial human involvement in problem selection, hypothesis filtering and experimental execution, and the novel element is usually a recombination within a well-defined space rather than a new concept.

Where multi-agent systems have clearer value:

**Breadth of search.** Many agents cover more of a literature or a hypothesis space than one pass. This is parallelism, and it is real.

**Catching errors.** A critic agent with a specific checklist — is this claim supported by the cited source, is this statistic appropriate, is the control missing — catches errors a generator makes. This is the teacher-audit structure and it has the best cost-benefit of anything in the chapter.

**Decomposition of long tasks.** A research task with many steps exceeds what a single context can hold, and role decomposition is a context-management strategy with a scientific-sounding name. The benefit is real and the framing is misleading.

Where the decomposition hurts:

**Error propagation.** A wrong intermediate result passes to the next agent as an input. Without the provenance checks of Ch. 464, a fabricated number flows through a pipeline and emerges in a report with the authority of several agents having handled it.

**Consensus without evidence.** Agents sharing a base model share its errors, so agreement among them is not independent confirmation. A multi-agent system's confidence is systematically miscalibrated upward relative to a single model's, because the architecture looks like a review process and is not one.

**Cost.** A tournament over fifty hypotheses with pairwise judging is a thousand model calls to produce a ranking whose reliability has not been measured.

## Domain research-collaborator agents

The most practically useful form in this Part is narrower than any of the above: an agent configured for one domain, with that domain's tools, databases and conventions, acting as a collaborator on a specific project rather than as an autonomous scientist. It retrieves the right datasets, writes the analysis, knows the field's standard pipelines and its standard errors, and produces work a domain scientist checks.

The value is in the configuration, not the autonomy — the domain tools, the conventions encoded, the known failure modes guarded against. This is the form that the bioinformatics-agent literature of Ch. 466 evaluates, and it is where the measured capability is.

## What to report

A multi-agent system's claim is interpretable when it states: the role decomposition and the handoffs; the base models, and whether roles share one, which determines whether agreement is independent; the judge's measured order-invariance and repeat stability, if a tournament or a critic gate is used; the human interventions in problem selection, filtering and execution; the comparator — a single well-prompted model with the same tools and the same budget, which is the ablation that tests whether the decomposition contributed anything; and the cost in model calls, because a ten-fold cost for a modest gain is a different result from the same gain for free.

The single-agent ablation is the one most often missing and most often decisive.
