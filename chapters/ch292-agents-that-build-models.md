# Chapter 292 - Agents That Build Models

- [The autonomous modelling loop](#the-autonomous-modelling-loop)
- [What the results say](#what-the-results-say)
- [Keeping generation and evaluation apart](#keeping-generation-and-evaluation-apart)
- [Searching over model space](#searching-over-model-space)
- [Verifying machine-authored models](#verifying-machine-authored-models)
- [What the data constrain](#what-the-data-constrain)

Everything in Part XXXIV so far has been built by people. Building a multiscale virtual tissue model requires abstracting observations into assumptions, casting them in a mathematical framework, implementing them in a simulator, and checking the output against expected behaviour — four steps needing four kinds of expertise, which is why the models are few and slow to appear. The question this chapter addresses is whether a language-model agent can run that loop without a human in it, what it needs in order to, and how anyone would know whether the result is any good.

## The autonomous modelling loop

Chandratre, Sharma, Bürger Michaelis, Jahn, Starruß, Brusch and Syga answered the first two questions concretely. Their agents — MorpheusAI — were given the Morpheus simulator (Ch. 285) and asked to build models for 15 benchmark studies spanning cell migration, morphogenesis, pattern formation, development, cancer and regeneration, with no human intervention during a run and every attempt kept for audit.

The choice of simulator is the design decision that makes the rest work. A Morpheus model is a single declarative MorpheusML file validated against a schema, covering space, time, cell types, cell behaviours, cellular Potts dynamics, ODEs, PDEs and output analysis, runnable from a command line without recompilation and reopenable in a GUI. Every revision is therefore a short, schema-checked artefact whose simulation the agent can run and inspect within minutes, and whose correctness a human can audit without reading simulation code. The authors expect simulators with that property to suit agents particularly well, and the mechanism is clear: it collapses the edit-compile-run-interpret cycle to edit-validate-run.

Ten of the 15 studies describe a computational model built in other software or custom code, none in Morpheus; two of those are off-lattice force-based models, a formalism Morpheus lacks, so the agent had to translate the mechanism rather than port it. The remaining five report only experimental observations, so the agent had to formulate the mechanism itself.

Five tool setups mimic the common ways people use language models:

| Setup | Tools | Can run Morpheus |
|---|---|---|
| Web | web search + Python, like a chatbot | no |
| CLI | + Morpheus command line, like a general agentic harness | yes |
| Docs | CLI + MorpheusML reference and a minimal template, no web | yes |
| Skill | CLI + packaged instructions, docs and 43 curated validated example models | yes |
| MCP | Skill + an MCP server exposing typed tools | yes |

Each study had three to ten weighted criteria (median five), which the agents never saw, and the score is the fraction of total weight met. Runs used two OpenAI models at maximum reasoning effort with a 4 h wall-clock budget, individual simulations capped at 60 min: GPT-6.1 Sol three times per study (225 runs) and the smaller GPT-6 Luna five times (375 runs), through the Codex SDK, with Morpheus 2.4.1.

## What the results say

Every setup that could run Morpheus reached a mean score of 0.83–0.86 with the frontier model, after 105–110 min of active agent time at an average of US$3.74 per run. Median active time was 70 min for Sol and 44 min for Luna; 4 of 225 Sol runs and none of 375 Luna runs hit the time limit.

The decisive variable is execution, not knowledge. Agents that could only write MorpheusML without running it scored 0.55 with Sol and 0.11 with Luna, against 0.83–0.86 and 0.60–0.73 for the setups that could simulate — a gain of 0.29–0.31 and 0.49–0.62, with Holm-adjusted $p \le 0.002$ on every paired comparison. Without execution the agents also stopped sooner, 58 min rather than 105–110 min with Sol and 27 rather than 64–82 min with Luna, because they had no simulation output to revise against.

The model mattered more than the tooling. Sol outscored Luna in every setup (0.85 against 0.66 across the Morpheus-running setups, $p \le 0.006$) at 10.8 times the cost per run (geometric-mean ratio, 95% CI 8.9–12.7; US$3.74 against US$0.32). With Sol, the four Morpheus-running setups were statistically indistinguishable in score, time and cost (Friedman $p = 0.89$, 0.58, 0.65), and the agent reached 0.83 with no web search at all, working only from the MorpheusML documentation and a template. The smaller model was sensitive to its tools ($p = 0.011$): worst without web search (Docs, 0.60), best with the plain CLI and web access (0.73), and no better with the curated reference library (0.65–0.67). A capable model needs an executable simulator and a specification; a weaker one needs help, and the curated examples were not the help it needed.

Two qualitative results matter more than the aggregate. First, the five studies *without* a published model scored about as well as the ten with one (0.83 against 0.86) even though their criteria set numeric targets such as four to six pattern wavelengths in the limb bud — so the agent formulated new mechanisms about as well as it re-implemented published ones. Second, the agents adapted models to what the simulator can represent: for *C. elegans* germ-line development they translated a three-dimensional off-lattice model into a cellular Potts model in a U-shaped gonad domain the agent built itself, with proliferative, meiotic, sperm and oogenic populations, reproducing germ-cell counts close to the published ones at every published time point reached. For human embryo implantation, a study with no model at all, the agent formalized reported ligand-receptor interactions as trophectoderm-epithelium adhesion, let trophectoderm differentiate into extravillous trophoblast after 24 h of epithelial contact in the presence of FGF2 and stromal-gland signalling, and had the trophoblast secrete MMP to degrade matrix; the simulation showed apposition, adhesion and implantation, with the blastocyst crossing the epithelial surface after 8 days post-fertilization against *in vitro* implantation by day 8 and penetration by day 10. In one study the agent's model went beyond the published one, forming the target rosette pattern from random initial noise where the published simulations needed a weak rosette-shaped pre-pattern.

## Keeping generation and evaluation apart

Audits of autonomous research pipelines have found data leakage, metric misuse and post-hoc selection bias in trace logs and code, so the evaluation design is not a formality. MorpheusAI's is worth copying.

The deliverable is a single model file in a standardized format. After the agent finishes, that file is **re-executed in Morpheus without the agent**, and that canonical attempt is what gets scored. A separate scoring agent receives the criteria, the canonical model and its outputs including time-ordered images, in a read-only workspace with no network, and returns a verdict, an observed value and the evidence for each criterion. The agent never saw the criteria or their weights. Runs whose canonical simulation failed or produced no scoreable output got zero without invoking the scorer. The agent's filesystem sandbox could read and write only its own workspace; other runs, the criteria and the benchmark code were inaccessible. The agent also rated its own attempts on a 0–8 rubric to guide refinement, and those self-scores were not used for evaluation.

The scorer itself was validated: three authors hand-scored 225 runs of an earlier round with the same criteria, and automated against manual agreed exactly in 139 of 225 (62%), with mean absolute difference 0.059, mean bias +0.012, Pearson $r = 0.93$, and an OLS fit of automated on manual with slope 0.95, intercept 0.04, $R^2 = 0.86$. The scorer is also fallible in a specific way: in one study it passed a criterion requiring a ratio between 10 and 1 000 for two runs whose ratios were 1 756 and 2 861. The authors report the raw scorer output anyway and exclude the affected repetition only when selecting a representative run — which is the right call, because silently correcting a scorer makes its error rate unmeasurable.

```python
# Harness for scoring machine-authored models with generation and evaluation
# kept apart. Three properties the harness must have: the generator cannot
# read the criteria, the artefact is re-executed independently of the agent,
# and a run that produces nothing scores zero rather than being dropped.
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path


def canonical_run(model_path, simulator, timeout_s, workdir):
    """Re-execute the delivered model with no agent in the loop.

    Returns (ok, out_dir). A failed or empty run is a result, not an error:
    the caller scores it zero rather than excluding it.
    """
    out_dir = Path(workdir) / "canonical"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(
            [simulator, "--file", str(model_path), "--outdir", str(out_dir)],
            capture_output=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        (out_dir / "status.txt").write_text("timeout")
        return False, out_dir
    (out_dir / "status.txt").write_text(f"exit {proc.returncode}")
    produced = [p for p in out_dir.iterdir() if p.suffix in {".csv", ".png"}]
    return proc.returncode == 0 and len(produced) > 0, out_dir


def score(criteria, out_dir, judge):
    """Weighted fraction of criteria met. `judge` sees criteria and outputs,
    never the generation transcript; it returns per-criterion verdict,
    observed value and evidence."""
    total = sum(c["weight"] for c in criteria)
    report = judge(criteria=criteria, outputs=out_dir)   # read-only, no net
    passed = sum(c["weight"] for c, r in zip(criteria, report)
                 if r["verdict"] == "pass")
    return passed / total, report


def run_task(agent, task_bundle, criteria, simulator, workdir,
             sim_timeout_s=3600):
    """One benchmark task end to end. `criteria` is never passed to `agent`."""
    with tempfile.TemporaryDirectory(dir=workdir) as sandbox:
        # the agent sees the source material and a writable sandbox, nothing else
        model_path = agent(task_bundle=task_bundle, sandbox=Path(sandbox))
        delivered = Path(workdir) / "model.xml"
        delivered.write_bytes(Path(model_path).read_bytes())

    ok, out_dir = canonical_run(delivered, simulator, sim_timeout_s, workdir)
    if not ok:
        return {"score": 0.0, "reason": "no scoreable output",
                "model_sha256": hashlib.sha256(delivered.read_bytes()).hexdigest()}

    s, report = score(criteria, out_dir, judge=make_judge())
    return {"score": s, "report": report,
            "model_sha256": hashlib.sha256(delivered.read_bytes()).hexdigest()}
```

The SHA of the delivered file is not decoration. It is what lets a later reader confirm that the scored artefact is the published one, which is the minimum a machine-authored model needs if anyone is to build on it.

## Searching over model space

Autonomous model construction is a search, and framing it that way connects it to Chapter 274. Symbolic regression searches over analytical expressions; neural architecture search searches over networks; an agent writing MorpheusML searches over a space of declarative model specifications. Skills that package agentic model discovery make the common structure explicit — propose a candidate, evaluate it, keep or revise — and the differences lie in what the candidate space is and what the evaluator measures.

Two properties of this particular search are worth noting. The space is specified by a schema, which gives free syntactic validity and makes the proposal distribution narrow enough to be useful. And the evaluator is a simulation, which is expensive relative to a symbolic-regression fitness evaluation but cheap relative to an experiment; the benchmark's 60-min cap on individual simulations is what forces the agent to reason about model cost rather than only model content, and is also why one germ-line simulation ended at about 53 h of simulated time rather than the requested 87.5 h.

Hierarchical frameworks for agentic computational science place this loop inside a larger one — automated simulation, then autonomous discovery, where results feed back into new questions. MorpheusAI explicitly did *not* test that outer loop, in which insights from the model inform new experiments. What was tested is the inner loop, and the inner loop works.

## Verifying machine-authored models

Three distinct verification problems arise, and they are easy to conflate.

**Does the model run and do what the paper says?** This is what the benchmark measures, and the measurement is sound to the extent the criteria are. Four studies scored 1.0 on every Morpheus-running frontier-model run, so the benchmark is already partly saturated and will need harder criteria and newer studies to stay discriminative — though it still separates the two models and separates setups with and without execution. Stochasticity was handled by scoring a single run per model with criteria whose ranges are wide enough that the score does not depend on seed, checked across ten seeds on a Notch-Delta model that gave high-Delta cell fractions of 0.18–0.20 and passed every run.

**Is the benchmark itself correct?** This is the problem the modelling literature has not yet confronted and the agent-benchmark literature has. Tu, Wang, Lu, Huang, Qu and Mostafavi audited two scientific agent benchmarks by cross-verifying their coupled artefacts — natural-language instruction, environment, reference gold solution, evaluation logic — and found that many apparent agent failures are benchmark failures. On ScienceAgentBench (102 tasks), validated through multiple rounds of review by its creators and nine subject-matter experts, they found 12 defects, all confirmed by the original authors, including fatal errors rendering tasks unsolvable: an instruction naming one input file while the reference solution reads another; an instruction requesting one SMILES per line while the evaluator checks for drug names. On BIXBench's independently re-reviewed Verified-50 subset, where 17 of 50 tasks had been revised by domain experts, a five-model ensemble exactly matched 83.3% of the expert revisions (20 of 24 atomic issues) and 95.8% including partial matches, where the best single model matched 54.2%. The dominant defect class is underspecified instructions and rubrics anchored to one reference implementation: a gold program silently applying an expression filter absent from the instruction, or including a sex covariate in a differential-expression design the instruction never mentioned.

Their taxonomy transfers directly to model benchmarks: **GT** (reference-solution errors: wrong logic, wrong data handling, format mismatch), **EVAL** (judge bias anchored to one implementation, specification-evaluation mismatch, incomplete coverage, wrong tolerances, unhandled non-determinism), **INST** (underspecified, self-contradictory or infeasible tasks), **ENV** (dependencies, paths, resources). Every one of those categories has an obvious analogue in a criteria-scored simulation benchmark, and EVAL-STOCHASTIC in particular is the category a stochastic simulator makes acute. A five-model audit of 50 complex tasks cost under US$15, which is negligible against the cost of publishing a benchmark with undetected measurement error. The findings require expert adjudication — confidence and severity labels are the model's self-assessment and not calibrated — but triaging a full pass took under 60 minutes.

**Is the model scientifically credible?** Neither of the first two answers this. A model meeting five weighted criteria has reproduced five features of a study; the identifiability problems of Chapters 285 to 291 apply to it unchanged, and an agent has no privileged access to whether its mechanical parameters are constrained. Where no published model existed, the agents' models state their mechanistic hypotheses explicitly in MorpheusML, which is the honest framing: the artefact is a hypothesis written down well enough to be simulated, compared with alternatives and refined before a wet-lab experiment, not an established mechanism.

One pragmatic hazard is now permanent. Because the benchmark's final models and scoring criteria are public, future runs can retrieve them instead of building their own; reruns need to block those sources, audit transcripts for retrieval, and add studies published after the models' training cutoff. The same applies to every published model-building benchmark, and it is the leakage problem of Ch. 14 in a new setting.

## What the data constrain

*That the loop works* is established for one simulator, one model provider and 15 studies, which the authors state plainly as a limit on cross-platform generality. It suffices to show that the autonomous loop functions and which ingredient it needs.

*Which ingredient* is execution. That is the strongest finding here and it is a large, consistent effect across both models and every comparison.

*How good the models are* is known only relative to criteria written by the benchmark's authors, which are three to ten features per study. A score of 0.85 means most of those features were reproduced; it does not mean the model is right, and the benchmark-auditing literature says the criteria themselves should be audited before the score is believed.

*What the agent contributes beyond re-implementation* is suggested by the five no-model studies scoring as well as the ten with models, and by the rosette case where the agent's model needed no pre-pattern. Both are single instances within a 15-study benchmark, and that is the right weight to give them.

The claim the authors make, and the one the evidence supports, is modest and still substantial: agents that can run, inspect and revise their own simulations build virtual tissue models from the literature without human help, within hours and for a few dollars per model. Whether those models are worth having is the same question asked of human-authored ones, and it is answered the same way.
