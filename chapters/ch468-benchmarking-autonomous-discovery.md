# Chapter 468 - Benchmarking Autonomous Discovery

- [Autonomous Science Bench](#autonomous-science-bench)
- [Self-driving microscopy](#self-driving-microscopy)
- [Wet-lab task evaluations](#wet-lab-task-evaluations)
- [Nature as the final verifier](#nature-as-the-final-verifier)
- [Reading a discovery claim](#reading-a-discovery-claim)

Analysis benchmarks (Ch. 467) give an agent a dataset. Discovery benchmarks give it a budget and a laboratory, and ask it to decide what to measure. The difference is the one that matters for the closed loops of Part LVII: an agent that analyses well may still choose the wrong experiments, and an agent that chooses well may still fail to learn from the results.

## Autonomous Science Bench

Autonomous Science Bench (Wen and Liu on behalf of the OpenSSI Team, Northwestern University, arXiv:2610.18449) is the first benchmark to evaluate budgeted design-build-test-learn campaigns against real measurements rather than simulations.

**Construction.** Version 0.1 comprises **six budgeted DBTL campaigns grounded in published experiments across biology, chemistry and materials science**. An agent selects batches of designs, receives measurements from a lab service, and uses the results to guide subsequent batches before delivering a predictive model.

**The two gates.** Success requires passing both of two calibrated gates:

- The **discovery gate** evaluates the designs the agent *measured* — did it find good designs.
- The **learning gate** evaluates its model's ranking of *held-out* designs — did it learn the landscape.

**Results.** In a pilot of ten agent-model configurations across **180 trials**, the best configuration succeeds in **72% of trials**, while **the hardest campaign is solved in only 5 of 30 attempts**.

**The finding the gates expose.** The two gates reveal different weaknesses: some agents build accurate rankings but find too few promising designs, while others find promising designs but fail to predict which unseen designs will perform well. These differences are obscured by overall success rates alone.

That decomposition is the benchmark's main contribution and it maps exactly onto Ch. 453's and Ch. 455's distinction between optimization and learning. An agent that only exploits satisfies a user who wants a design and fails a user who wants a model; an agent that only explores does the reverse. Reporting them separately is what makes a campaign result interpretable, and it is a requirement that transfers to any real closed loop.

```python
import numpy as np

def two_gate_evaluation(measured_designs, measured_values, model, heldout_designs,
                        heldout_values, discovery_threshold, learning_threshold):
    """Discovery and learning gates, scored separately.

    discovery: quality of what the agent chose to measure.
    learning:  rank correlation of its final model on designs it never saw.
    A campaign that passes one and fails the other has a diagnosable problem;
    a single success rate hides which.
    """
    best_found = float(np.max(measured_values))
    pred = model.predict(heldout_designs)
    r = np.corrcoef(np.argsort(np.argsort(pred)),
                    np.argsort(np.argsort(heldout_values)))[0, 1]
    return {
        "discovery_best": best_found,
        "discovery_pass": bool(best_found >= discovery_threshold),
        "learning_spearman": float(r),
        "learning_pass": bool(r >= learning_threshold),
        "success": bool(best_found >= discovery_threshold and r >= learning_threshold),
        "failure_mode": ("none" if best_found >= discovery_threshold and r >= learning_threshold
                         else "explored_but_did_not_find" if r >= learning_threshold
                         else "found_but_did_not_learn" if best_found >= discovery_threshold
                         else "neither"),
    }

def budget_accounting(campaign_log, total_budget):
    """Spent budget by round and by purpose. A campaign that exhausts its
    budget in round one is not doing DBTL regardless of its final score."""
    spent = [len(r["designs"]) for r in campaign_log]
    return {"per_round": spent, "total": sum(spent),
            "budget_respected": sum(spent) <= total_budget,
            "front_loaded_fraction": spent[0] / max(sum(spent), 1)}
```

## Self-driving microscopy

Agentic self-driving microscopy benchmarks evaluate an agent controlling an imaging instrument: choosing fields, magnifications, channels and timepoints to answer a question. The reported finding is the one that recurs: such systems **support qualification on the tasks they were configured for and fail to generalize to unseen tasks**.

"Support qualification" is a careful phrase and the right one. The systems can be validated for a defined task — demonstrated to perform it to a standard, repeatedly — which is what a laboratory needs for routine work. They cannot be handed a task they were not built for. That is a useful capability and it is not autonomy, and conflating the two is how the field's claims inflate.

## Wet-lab task evaluations

Benchmarks in which an agent's output is executed at the bench are the most expensive and the most informative. The design constraints are severe: each trial costs reagents and days, so trial counts are small; the ground truth is a measurement with its own noise; and a failed trial may fail for reasons unrelated to the agent's decisions.

What makes such an evaluation interpretable:

**A matched human control.** A competent scientist given the same budget, the same instruments and the same question. Without it, a success rate is uninterpretable — 72% of trials succeeding means something different if a human succeeds 95% of the time than if a human succeeds 60% of the time.

**Reported intervention.** Every human action taken during the agent's campaign, with reason (Ch. 462).

**Separated design and execution failures.** A campaign can fail because the agent chose badly or because the protocol it emitted did not execute. These require different fixes and are frequently conflated.

**The budget actually spent**, not the budget allotted.

## Nature as the final verifier

The phrase names the principle this whole Part depends on: a computational claim about biology is settled by a measurement, and every benchmark short of one is a proxy. The practical consequences are three.

**Simulated and retrospective benchmarks measure a different thing.** A simulated campaign (Ch. 460) measures the loop's logic under a known oracle; a retrospective benchmark measures whether an agent recovers a published analysis. Neither measures whether the agent would discover something. Both are useful for development and neither substitutes for a prospective trial.

**Prospective is the standard.** The design is simple to state and expensive to run: fix the question, fix the budget, let the system choose and execute, measure the outcome against a pre-registered success criterion, and report the human control. Few results in this literature meet it.

**Scale is the obstacle, not rigour.** A prospective wet-lab benchmark with the statistical power to distinguish two systems needs tens of campaigns, which is a facility's annual capacity. This is why the field's evidence is thin and will remain thin, and why benchmarks grounded in *published* experiments — as Autonomous Science Bench is — are the practical compromise: the measurements already exist, the agent's choices are evaluated against them, and the cost is a lab service rather than a laboratory.

## Reading a discovery claim

A checklist, assembled from the above and from Ch. 462's autonomy accounting.

1. What was held constant between the agent and its comparator — budget, instruments, question, prior data?
2. Is there a human control at the same budget?
3. Are discovery and learning scored separately?
4. How many trials, and what is the variance across them? A 72% success rate over 180 trials and the same rate over 5 are different claims.
5. How many human interventions, of what kind, and what was the longest unattended stretch?
6. Was the task one the system was configured for, or one it had not seen?
7. Was the success criterion pre-registered?
8. Could the agent have known the answer — is the campaign's target in its training data, and was that audited (Ch. 467)?

Question 8 is specific and decisive for any benchmark grounded in published experiments: an agent that has read the paper the campaign is drawn from can select the designs the paper reported without learning anything. Auditing this requires either held-out unpublished measurements or an explicit check that performance survives the entity being anonymized.
