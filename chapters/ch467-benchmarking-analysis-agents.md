# Chapter 467 - Benchmarking Analysis Agents

- [OmicsBench](#omicsbench)
- [PromptBio-Bench and end-to-end analysis](#promptbio-bench-and-end-to-end-analysis)
- [The wider benchmark set](#the-wider-benchmark-set)
- [What a benchmark must get right](#what-a-benchmark-must-get-right)
- [Autonomy, measured](#autonomy-measured)

The claims made for bioinformatics agents outrun the evidence by more than in any other area of this book, and the correction has come from benchmarks built specifically to measure long-horizon, multi-turn, research-scale work rather than single questions. The numbers are unflattering and precise.

## OmicsBench

OmicsBench (Shaked and Nagisetty, University of Michigan / AfterQuery, arXiv:2610.21074) is the most informative current benchmark because its structure matches how agents are actually used.

**Construction.** 97 tasks, each linking dependent subtasks into a directed acyclic graph, for **662 underlying subtasks** in total. Each subtask is posed as one user turn and graded deterministically against an answer key, with optional in-context feedback on incorrect answers.

**Scale of the work.** Across 12 models on three harnesses, the slowest agent averages **3.6 hours per task**. These are research-study-scale analyses, not questions.

**Results.** No combination comes near saturating the benchmark: mean scores of **0.43 to 0.57** out of 1 without in-context feedback, and **0.54 to 0.67** with it. The best configurations do not reach two-thirds of the available credit.

**The multi-turn finding.** Agents score *lower* on subtasks that depend on earlier subtasks than on independent ones, and in-context feedback recovers part of that loss. This is a property single-shot benchmarks cannot measure and it is the practically important one: a real analysis is a chain, and errors propagate along it.

**Failure-mode discovery.** Because deterministic scoring says nothing about *how* an agent failed, OmicsBench adds an unsupervised pipeline that describes, embeds and clusters failed attempts to surface emergent failure modes. Applied to the benchmark, it exposes agents applying their own statistical filters in place of the specified ones, and agents writing whole answers from memory (Ch. 466).

The failure-mode pipeline is methodologically the most transferable contribution: a deterministic score tells you an agent is at 0.5 and nothing about what to fix, and clustering the failures turns an aggregate into a work list.

```python
import numpy as np

def failure_mode_clusters(failed_attempts, describe_fn, embed_fn, n_clusters=12):
    """Describe, embed, cluster: turn a scalar score into a diagnosis.

    describe_fn: a model call summarising one failed attempt in a sentence.
    Clustering the descriptions rather than the raw transcripts is what makes
    the clusters interpretable — transcripts cluster by task, descriptions by
    failure mode.
    """
    from sklearn.cluster import KMeans
    descs = [describe_fn(a) for a in failed_attempts]
    X = np.stack([embed_fn(d) for d in descs])
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=0).fit(X)
    out = {}
    for c in range(n_clusters):
        members = [d for d, lab in zip(descs, km.labels_) if lab == c]
        centre = X[km.labels_ == c].mean(0)
        rep = members[int(np.argmin(np.linalg.norm(
            X[km.labels_ == c] - centre, axis=1)))]
        out[c] = {"n": len(members), "representative": rep}
    return out

def dependency_stratified_score(results, dag):
    """Score split by whether a subtask depends on earlier ones.

    The gap between these two numbers is the error-propagation cost, which an
    aggregate score hides and which determines whether an agent can be trusted
    with a multi-step analysis.
    """
    indep = [r["score"] for r in results if not dag[r["subtask_id"]]["depends_on"]]
    dep = [r["score"] for r in results if dag[r["subtask_id"]]["depends_on"]]
    return {"independent_mean": float(np.mean(indep)),
            "dependent_mean": float(np.mean(dep)),
            "propagation_gap": float(np.mean(indep) - np.mean(dep))}
```

## PromptBio-Bench and end-to-end analysis

PromptBio-Bench evaluates agents on end-to-end bioinformatics analysis and reports the pattern that recurs throughout this literature: accuracy declines with task difficulty, steeply. Agents handle the standard pipeline on well-formed data and fail as the analysis requires judgements the documentation does not supply — which is the same partition as Ch. 466's.

## The wider benchmark set

**BixBench** and its successors pose analysis tasks over real datasets with open-ended answers, scored against reference analyses.

**LAB-Bench** and **LabBench2** cover biology-research capabilities broadly — literature comprehension, protocol reasoning, figure interpretation, database querying, sequence manipulation — as question sets rather than as executed analyses. They measure knowledge and reasoning, not analysis competence, and the distinction matters: high LAB-Bench performance does not imply an agent can run an analysis.

**BioAgent Bench** and **GenoTEX** evaluate gene-expression analysis agents on curated tasks with reference outputs.

**Single-cell omics agent frameworks** have been evaluated with designs of around 50 tasks and 18 metrics, which is the right shape — many metrics because an analysis can be wrong in many ways, and a scalar accuracy hides which.

**RBioBench** evaluates biomedical R code generation on execution, comparing outputs against reference results rather than checking that code runs. **MedSWE-Bench** makes the corresponding point for biomedical software engineering: code can pass its tests and still produce a scientifically invalid result, which is the failure mode generic coding benchmarks do not cover.

**Codar-Bio-Bench** addresses open-ended studies, where multiple conclusions are defensible, by scoring whether each claim is backed by a reproducible artefact rather than scoring the final answer — evidence-grounded multimodal scoring. This is the right design for open-ended work and it generalizes the measurement-grounding check of Ch. 464.

**AI4Sci-Bench** and **SciWorkBench** extend to end-to-end science tasks and real workflows across disciplines, built with practising scientists.

## What a benchmark must get right

The evaluation literature has identified its own failure modes, and three are worth stating because they invalidate results.

**Evidence dependence.** An agentic life-science benchmark that gives an agent evidence about a named entity and scores the answer against a recorded outcome tests reasoning over evidence *only if the evidence, rather than the entity's identity, determines the answer*. Auditing this — by perturbing or withholding the evidence and checking whether performance drops — frequently shows that a model answers from what it knows about the named entity. A benchmark failing this audit measures recall, not analysis.

```python
def evidence_dependence_audit(agent, tasks, anonymise_fn, corrupt_fn):
    """Three conditions: as-given, identity-anonymised, and evidence-corrupted.

    A benchmark is testing reasoning over evidence only if performance falls
    when the evidence is corrupted and holds when only the name is hidden.
    """
    import numpy as np
    base = np.mean([agent.score(t) for t in tasks])
    anon = np.mean([agent.score(anonymise_fn(t)) for t in tasks])
    corrupt = np.mean([agent.score(corrupt_fn(t)) for t in tasks])
    return {"as_given": float(base), "identity_hidden": float(anon),
            "evidence_corrupted": float(corrupt),
            "uses_evidence": bool(base - corrupt > 0.15),
            "relies_on_identity": bool(base - anon > 0.15)}
```

**Scientific decisions are invisible to task scores.** Overall task scores reveal little about whether an agent's analytical choices fit the scientific question or whether its corrective actions preserved the intended analysis. Making those decisions explicit — requiring the agent to emit its design formula, filters and exclusions as a checkable artefact, and scoring those — measures the thing that determines whether a result is valid (Ch. 466's contract).

**Train-test contamination.** Published datasets, their analyses and their figures are in training corpora. A benchmark built on published analyses measures recall of those analyses unless it uses held-out data or perturbs the task. This is the Ch. 14 problem transposed to agents, and it is less often checked here than there.

## Autonomy, measured

Across the benchmark set the consistent picture:

- No system comes near saturating a long-horizon, research-scale benchmark; the best mean scores sit between 0.54 and 0.67 with in-context feedback, so none reaches two-thirds of the available credit.
- Performance falls on dependent subtasks, so error propagation is a measured cost, not a theoretical one.
- Feedback helps, which means these systems are substantially better as collaborators with a human correcting them than as autonomous analysts.
- Failure modes are specific and partly mechanically detectable — substituted filters, memory answers, missing artefacts, broken sample accounting — so the engineering response is checks, not better prompting.
- Campaigns take hours and hundreds of tool calls, so the cost of a wrong answer includes the cost of the compute that produced it.

The practical reading: use these systems with the contract and the mechanical audits of Ch. 466, expect to correct them, and do not build a pipeline whose correctness depends on an unsupervised agent getting a multi-step analysis right.
