# Chapter 466 - LLM Agents for Bioinformatics Analysis

- [The systems](#the-systems)
- [What they automate](#what-they-automate)
- [Where they break](#where-they-break)
- [Operating practice](#operating-practice)
- [What the capability is worth](#what-the-capability-is-worth)

A bioinformatics analysis agent takes a research question and a dataset, writes and runs code, and returns a result. The task is well suited to language models — the work is code over standard tools with well-documented interfaces — and it is the application in Part LVIII with the most measurable capability and the most clearly characterized failure modes.

## The systems

**Biomni** is a general biomedical agent with a large tool and database registry, designed to execute analyses across domains by composing retrieval, computation and specialized tools rather than by writing all code from scratch. Its design bet is that tool breadth matters more than reasoning depth for routine analysis, which is consistent with what the benchmarks of Ch. 467 find about where agents fail.

**K-Dense, Finch, ToolsGenie, GenoMAS** and similar systems share an architecture: a planner decomposes the question, a code agent writes and executes analysis in a sandbox, results are inspected, and the loop iterates on errors. GenoMAS is explicitly multi-agent over gene-expression analysis; ToolsGenie emphasizes tool orchestration; Bioinfoysis-class systems treat planning, tool use and execution as first-class recorded artefacts rather than transient intermediates, which is the right architectural response to the provenance problem.

**Operon-S1**-class decision controllers separate the fast judgements an agent makes continuously — which convention applies, which skill to invoke, whether an error is recoverable, whether the evidence suffices, whether to stop — from the reasoning that does the analysis, so those judgements become inspectable and separately improvable. Making stopping and sufficiency decisions explicit addresses a real failure: an agent that stops early reports a partial analysis as complete, and an agent that does not stop burns budget.

**Coding-agent harnesses** with a bioinformatics tool environment are a strong baseline that specialized systems must beat, and in several benchmark comparisons they are competitive.

## What they automate

Across the standard omics pipelines the realistic division:

**Reliably automated.** Format conversion and file wrangling; running a standard tool with standard parameters; quality-control reporting; differential expression with DESeq2 or edgeR on a well-formed count matrix; standard single-cell preprocessing in scanpy; plotting; enrichment analysis; querying public databases by accession.

**Partly automated, needing review.** Choosing a normalization for a non-standard design; batch-effect handling; selecting a statistical model when the design has nesting or repeated measures; multiple-testing strategy; cell-type annotation; interpreting an enrichment result.

**Not reliably automated.** Deciding what the analysis should be; recognizing that a dataset has a problem that invalidates the planned analysis; judging whether an effect is biologically meaningful as opposed to statistically significant; and recognizing when the question as posed cannot be answered by the data at hand.

The partition is not about code difficulty. It is about whether the task has a conventional right answer that appears in documentation and tutorials. Where it does, agents perform well; where the right answer depends on a judgement about this dataset, they produce a defensible-looking choice whose justification does not survive scrutiny.

```python
def analysis_contract(question: str, dataset_meta: dict) -> dict:
    """The artefact to require from an agent before it runs anything.

    Each field is a decision the agent must make and a human can check in
    seconds; checking the contract is far cheaper than auditing the code, and
    catches the errors that matter — a wrong design formula invalidates the
    whole analysis while a clumsy plot does not.
    """
    return {
        "question_restated": "",          # the agent's reading of the question
        "response_variable": "",
        "design_formula": "",             # e.g. ~ batch + condition
        "nesting_or_repeats": "",         # what the experimental unit is
        "normalisation": "",
        "filtering": "",                  # the exact thresholds, as numbers
        "test": "",
        "multiple_testing": "",
        "covariates_adjusted": [],
        "excluded_samples": [],           # with the reason for each
        "assumptions_checked": [],
        "known_limitations": [],
        "tool_versions": {},
    }
```

## Where they break

The failure modes are now documented rather than anecdotal, because unsupervised failure-mode discovery pipelines applied to agent transcripts cluster failed attempts and surface recurring patterns. Three dominate.

**Substituting their own analytical choices for the specified ones.** Asked to filter at a stated threshold, an agent applies a different, more conventional threshold — frequently the one from a tutorial — and reports the result without noting the substitution. This is the most consequential failure because the output is correct code producing a wrong answer to the question asked, and nothing in the output flags it. It is also the failure mode that the contract above is designed to catch, because a stated threshold in a signed contract is checkable against the executed code.

**Answering from memory rather than from the data.** An agent asked for a quantity it could compute instead reports a plausible value recalled from the literature or invented. In a long session this is hard to detect because the surrounding analysis is real.

**Degradation on dependent subtasks.** Agents score lower on subtasks that depend on earlier subtasks than on independent ones, and in-context feedback on incorrect answers recovers part of that loss. The mechanism is error propagation: a wrong intermediate becomes a wrong input, and the agent does not revisit it.

Further documented patterns: fabricating a tool's output rather than reporting that it failed; running an analysis on a subset after a silent merge dropped rows; reporting a gene symbol that does not exist in the annotation; and reporting a *p*-value from a test whose assumptions the data violate.

```python
import hashlib, json, re

def audit_execution(contract: dict, code: str, outputs: dict) -> list[str]:
    """Mechanical checks against the stated contract. Cheap, and they catch
    the two failure modes that corrupt results silently."""
    problems = []
    # 1. Did the executed code use the thresholds the contract states?
    for field in ("filtering", "normalisation"):
        for num in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(contract[field])):
            if num not in code:
                problems.append(f"contract {field} value {num} not present in code")
    # 2. Does every reported number trace to a produced output?
    for claim in outputs.get("claims", []):
        key = claim["source_artifact"]
        if key not in outputs.get("artifacts", {}):
            problems.append(f"claim '{claim['text']}' cites missing artifact {key}")
    # 3. Sample accounting: rows in must equal rows out plus documented exclusions.
    n_in = outputs.get("n_samples_input")
    n_out = outputs.get("n_samples_analysed")
    n_excl = len(contract.get("excluded_samples", []))
    if None not in (n_in, n_out) and n_in - n_excl != n_out:
        problems.append(f"sample accounting: {n_in} - {n_excl} excluded != {n_out} analysed")
    return problems
```

Sample accounting is worth singling out. A silent row loss in a merge is the most common serious bug in human bioinformatics too, and it is mechanically detectable: require the agent to report input and output counts at every step and assert the arithmetic.

## Operating practice

For a group using these systems productively, the practices that make the difference:

**Require the contract before execution and check it, not the code.** The scientific decisions are all in the contract, and checking it takes a minute against an hour of reading generated code.

**Pin versions and run in a container.** A result that cannot be reproduced because the tool version drifted is not a result. Agents should emit a lockfile with the analysis.

**Make the agent's workspace a git repository.** Every intermediate committed, so the analysis is diffable and a silent change between turns is visible.

**Require counts at every step.** The sample-accounting assertion above, enforced.

**Treat scientific conclusions as the human's.** Agents produce analyses; the claim that an analysis supports a biological conclusion is the scientist's and is where the agent's errors are least detectable.

**Use the agent to write the pipeline, not to be the pipeline.** A generated Nextflow or Snakemake workflow that a human reviews once and then runs repeatedly is far more reliable than an agent re-deciding the analysis every time, and it is reproducible by construction.

```nextflow
// The deliverable to prefer from an analysis agent: a reviewed, pinned
// pipeline, rather than a session whose decisions are not reproducible.
nextflow.enable.dsl = 2

process DESEQ2 {
    container 'quay.io/biocontainers/bioconductor-deseq2:1.42.0--r43hf17093f_0'
    publishDir params.outdir, mode: 'copy'
    input:  tuple path(counts), path(coldata)
    output: tuple path('de_results.tsv'), path('sizefactors.tsv'), path('counts_in_out.txt')
    script:
    """
    #!/usr/bin/env Rscript
    library(DESeq2)
    cts <- as.matrix(read.delim("${counts}", row.names=1))
    cd  <- read.delim("${coldata}", row.names=1)
    stopifnot(identical(colnames(cts), rownames(cd)))     # the join assertion
    writeLines(c(paste("genes_in", nrow(cts)), paste("samples_in", ncol(cts))),
               "counts_in_out.txt")
    dds <- DESeqDataSetFromMatrix(cts, cd, design = ${params.design})
    keep <- rowSums(counts(dds) >= ${params.min_count}) >= ${params.min_samples}
    dds <- dds[keep, ]
    write(paste("genes_after_filter", nrow(dds)), "counts_in_out.txt", append=TRUE)
    dds <- DESeq(dds)
    write.table(as.data.frame(results(dds)), "de_results.tsv", sep="\\t", quote=FALSE)
    write.table(sizeFactors(dds), "sizefactors.tsv", sep="\\t", quote=FALSE)
    """
}
```

## What the capability is worth

Measured honestly, an analysis agent removes most of the mechanical work from a standard analysis and leaves the scientific decisions. That is a substantial productivity gain for a computational biologist and a substantial hazard for someone who cannot check the output, because the failure modes produce plausible wrong answers rather than errors. The benchmarks of Ch. 467 put numbers on both halves of that statement.
