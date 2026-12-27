# Appendix F - Pipeline Cookbook

- [Coverage](#coverage)
- [Shared configuration](#shared-configuration)
- [Virtual screening](#virtual-screening)
- [Spatial](#spatial)
- [Compute and cost](#compute-and-cost)
- [Reproducible model simulation](#reproducible-model-simulation)
- [Pending](#pending)

Reference workflows for the analyses this book runs at scale, and the reproducibility bundle for the models it fits. The division follows the advice in Ch. 18: where nf-core has a released pipeline for a domain, that pipeline is better tested than anything written from scratch, so this appendix gives the configuration and the composition rather than a replacement. Where nf-core has none, it gives the workflow.

What was executed, and under what:

| Artefact | Status |
|---|---|
| `nextflow.config` | Parsed under Nextflow 26.10.9, `standard`, `slurm` and `test` profiles |
| `awsbatch` profile | Not exercised; it requires the `nf-amazon` plugin, which the run environment could not fetch |
| Virtual screening workflow | Run under Nextflow 26.10.9 with `-stub-run -profile test`: 16 tasks, no failures |
| Spatial workflow | Run the same way on both branches: 12 tasks on the imaging branch, 8 on the spot branch |
| Cost script | Run under Python 3.13 against the trace of the screening run and against a synthetic trace carrying the resource requests the book's own workflows declare |
| COMBINE archive | Built with libCombine 220, libSBML 5.22.0 and libSEDML 2.0.34; the manifest below is that build's output |
| PEtab problem | Validated with PEtab 0.11.0 |

`-stub-run` exercises the channel wiring, the staging and the resource resolution. It does not run the process bodies, which invoke tools that are not installed in that environment, so the tool invocations inside each `script:` block were checked against each tool's own documentation rather than executed.

## Coverage

Release counts read from the nf-core pipeline registry rather than recalled. A pipeline with no release is a development branch, not something to build on.

| Domain | nf-core pipeline | Releases | Where the workflow lives |
|---|---|---|---|
| Read QC and preprocessing | part of most pipelines | | Ch. 26 carries a complete QC workflow with contamination and coverage reporting |
| Haploid long-read assembly | `genomeassembler` | 5 | Use the pipeline |
| Bacterial assembly and annotation | `bacass` | 12 | Use the pipeline |
| Haplotype-resolved diploid assembly | none | | Ch. 31; `genomeassembler` is haploid and unphased, which is why the trio-plus-Hi-C workflow is written out there |
| Pangenome graph construction | `pangenome` | 5 | Use the pipeline (Ch. 34) |
| Germline and somatic variant calling | `sarek` | 38 | Use the pipeline; Ch. 41 carries the hybrid multi-technology workflow it does not cover |
| Bulk RNA-seq | `rnaseq` | 47 | Use the pipeline (Ch. 57) |
| Differential abundance | `differentialabundance` | 10 | Use the pipeline (Ch. 58) |
| Single-cell RNA-seq preprocessing | `scrnaseq` | 19 | Use the pipeline (Ch. 60) |
| Spatial transcriptomics | `spatialvi` (0), `spatialaxe` (2), `molkart` (3) | | Platform-specific and thin; §Spatial below |
| Mass-spectrometry proteomics | `quantms` | 4 | Use the pipeline (Ch. 75, Ch. 76) |
| Metagenome assembly and binning | `mag` | 38 | Use the pipeline; Ch. 85 carries the binning-and-refinement workflow |
| Taxonomic profiling | `taxprofiler` | 20 | Use the pipeline (Ch. 84) |
| Functional and BGC screening | `funcscan` | 13 | Use the pipeline (Ch. 91) |
| Virtual screening | none | | §Virtual screening below (Ch. 164, Ch. 169) |
| Model simulation and fitting | not a Nextflow problem | | §Reproducible model simulation below |

Three domains have no usable pipeline and are the ones this appendix writes out: haplotype-resolved assembly, which Ch. 31 already covers; spatial, where the released pipelines are per-platform; and virtual screening, which has none at all.

## Shared configuration

No chapter carries a `nextflow.config`, and the configuration is where portability actually lives. Processes declare a resource class, not numbers; the numbers live here, so a laptop run, a Slurm run and a Batch run differ only in this file.

```groovy
// Shared configuration for the cookbook workflows.
// Resource labels keep requests in one place; a process declares its class,
// not its numbers, so a cluster and a cloud run differ only in this file.

nextflow.enable.dsl = 2

params {
    outdir = 'results'
}

process {
    errorStrategy = { task.exitStatus in [104, 134, 137, 139, 143, 247] ? 'retry' : 'finish' }
    maxRetries    = 2

    withLabel: tiny    { cpus = 1;  memory = { 2.GB  * task.attempt }; time = { 1.h  * task.attempt } }
    withLabel: small   { cpus = 4;  memory = { 8.GB  * task.attempt }; time = { 4.h  * task.attempt } }
    withLabel: medium  { cpus = 16; memory = { 64.GB * task.attempt }; time = { 12.h * task.attempt } }
    withLabel: large   { cpus = 48; memory = { 256.GB * task.attempt }; time = { 48.h * task.attempt } }
    withLabel: hugemem { cpus = 48; memory = { 512.GB * task.attempt }; time = { 72.h * task.attempt } }
    withLabel: gpu     { cpus = 8;  memory = { 48.GB * task.attempt }; accelerator = 1 }
}

profiles {
    standard { process.executor = 'local' }
    slurm {
        process.executor = 'slurm'
        process.queue    = { task.memory > 128.GB ? 'highmem' : 'normal' }
        apptainer.enabled = true
    }
    awsbatch {
        process.executor = 'awsbatch'
        process.queue    = 'nextflow-spot'
        docker.enabled   = true
        aws.batch.maxSpotAttempts = 3
    }
    // Caps every request so the DAG can be exercised on a laptop. Without it,
    // a `medium` task asking 16 cores fails on a 4-core machine before it runs.
    test {
        params.outdir        = 'test-results'
        process.resourceLimits = [ cpus: 2, memory: 6.GB, time: 1.h ]
    }
}

// raw = true gives realtime in milliseconds and peak_rss in bytes, which is
// what makes the cost arithmetic exact.
trace {
    enabled   = true
    raw       = true
    overwrite = true
    file      = "${params.outdir}/trace/trace.txt"
    fields    = 'task_id,process,tag,status,exit,attempt,cpus,memory,realtime,peak_rss'
}

report  { enabled = true; overwrite = true; file = "${params.outdir}/trace/report.html" }
timeline { enabled = true; overwrite = true; file = "${params.outdir}/trace/timeline.html" }
```

The error strategy retries only the exit codes that mean the scheduler or the kernel killed the task, with memory scaling on `task.attempt`, and fails on everything else. Retrying a task that failed on its own logic burns the same resources to produce the same failure.

Two details that cost a run each to find. Writing the trace path through an intermediate parameter does not work: `params.tracedir = "${params.outdir}/trace"` is resolved before a profile overrides `outdir`, so `-profile test` moves the results and leaves the trace behind. Referencing `params.outdir` inside the `trace` block instead follows the profile. And a numeric parameter supplied on the command line arrives as a `String`, not a number, so `splitText(by: params.chunk)` fails where `by: params.chunk as int` succeeds. Both pass silently in a default run and fail only under the profile or the override.

## Virtual screening

No nf-core pipeline covers this, and the shape is unusual for a genomics engine: one large input split many ways, a GPU stage in the middle, and a global reduction at the end that must see every chunk.

```nextflow
nextflow.enable.dsl = 2

params.library   = null      // SMILES, one per line, with an id column
params.receptor  = null      // prepared receptor PDBQT
params.box       = null      // JSON with center and size
params.chunk     = 50000
params.top_n     = 2000

process FILTER {
    label 'small'
    tag "${chunk.name}"
    input:  path chunk
    output: path "filtered.smi", emit: smiles
    script:
    """
    ge-filter --input ${chunk} --output filtered.smi \\
        --max-mw 500 --max-logp 5 --max-rotb 10 \\
        --remove-pains --standardise --largest-fragment
    """
    stub:
    "head -n 100 ${chunk} > filtered.smi"
}

process CONFORMERS {
    label 'small'
    input:  path smiles
    output: path "confs.sdf", emit: sdf
    script:
    """
    ge-embed --input ${smiles} --output confs.sdf --max-confs 1 --seed 42
    """
    stub:
    "touch confs.sdf"
}

process DOCK {
    label 'medium'
    input:
    path sdf
    tuple path(receptor), path(box)
    output:
    tuple path("docked.sdf"), path(receptor), emit: poses
    script:
    """
    vina_gpu --receptor ${receptor} --ligand ${sdf} \\
        --config ${box} --exhaustiveness 8 --num_modes 1 \\
        --cpu ${task.cpus} --out docked.sdf
    """
    stub:
    "touch docked.sdf"
}

process POSEBUSTERS {
    label 'small'
    input:  tuple path(poses), path(receptor)
    output: tuple path("valid.sdf"), path(receptor), emit: poses
    script:
    """
    bust ${poses} -p ${receptor} --outfmt csv --output checks.csv
    ge-select --poses ${poses} --checks checks.csv --output valid.sdf
    """
    stub:
    "touch valid.sdf"
}

process RESCORE {
    label 'gpu'
    // The output name carries the task index. Collecting many files that share
    // one name is a staging collision, and it only appears at the collect step.
    input:  tuple path(poses), path(receptor)
    output: path "scored.*.parquet", emit: scored
    script:
    """
    ge-rescore --poses ${poses} --receptor ${receptor} \\
        --model gnn-affinity --batch-size 256 \\
        --output scored.${task.index}.parquet
    """
    stub:
    "touch scored.${task.index}.parquet"
}

process CONSENSUS {
    label 'small'
    publishDir "${params.outdir}/hits", mode: 'copy'
    input:  path scored
    output: path "hits.parquet", emit: hits
            path "diversity.csv", emit: diversity
    script:
    """
    ge-consensus --inputs ${scored} --top-n ${params.top_n as int} \\
        --cluster-threshold 0.4 --output hits.parquet \\
        --diversity-report diversity.csv
    """
    stub:
    "touch hits.parquet diversity.csv"
}

workflow SCREEN {
    take:
        library            // path
        receptor_box       // [ receptor, box ]
    main:
        chunks = Channel.fromPath(library).splitText(by: params.chunk as int, file: true)
        FILTER(chunks)
        CONFORMERS(FILTER.out.smiles)
        DOCK(CONFORMERS.out.sdf, receptor_box)
        POSEBUSTERS(DOCK.out.poses)
        RESCORE(POSEBUSTERS.out.poses)
        CONSENSUS(RESCORE.out.scored.collect())
    emit:
        hits = CONSENSUS.out.hits
}

workflow {
    if (!params.library || !params.receptor || !params.box) {
        error "--library, --receptor and --box are required"
    }
    // A value channel, so every downstream process can read it again.
    rb = Channel.value([file(params.receptor), file(params.box)])
    SCREEN(file(params.library), rb)
}
```

The receptor is a value channel because three processes read it. A queue channel is consumed once, so `Channel.of(...)` leaves the second consumer waiting on an empty channel and the run hangs rather than failing. Carrying the receptor through each stage's output tuple keeps the staging explicit instead of relying on a second channel read.

The per-chunk output naming in `RESCORE` is the other thing a stub run catches. Three tasks each emitting `scored.parquet` stage into one directory at the `collect()`, which Nextflow rejects as a file name collision. The failure appears at the reduction, far from its cause.

Filtering before embedding and embedding before docking is ordering by cost, and docking dominates: it runs at around one CPU-core-minute per compound, which is why screening $10^9$ compounds is a $10^5$ to $10^6$ CPU-hour campaign (Ch. 156, Ch. 169). Any compound removed before the docking stage is removed from that product, so the cheap filters go first. Beyond roughly this scale the enumerate-then-dock shape stops being the right one at all, and the methods that replace it are in Ch. 169. The physical-validity gate sits between docking and rescoring because a learned scoring function will happily rank a physically impossible pose highly (Ch. 178), and rescoring poses that fail `PoseBusters` wastes the GPU stage.

## Spatial

The released nf-core pipelines here are per-platform: `spatialaxe` for Xenium, `molkart` for Molecular Cartography, and `spatialvi` has no release at all. There is no platform-agnostic pipeline because the inputs are not comparable at the file level: a sequencing-based platform yields spots with counts, an imaging-based platform yields transcript coordinates that must be assigned to segmented cells (Ch. 67).

The composition that generalizes is therefore the one that branches on platform at the front and converges on a common representation immediately after, so that everything downstream of `SPATIALDATA` is platform-agnostic:

```nextflow
nextflow.enable.dsl = 2

params.platform = null       // visium | stereoseq | xenium | merfish
params.samples  = null       // samplesheet: id,image,counts
params.model    = null       // single-cell reference for deconvolution

process SPOT_INGEST {
    label 'small'
    tag "${meta.id}"
    input:  tuple val(meta), path(image), path(counts)
    output: tuple val(meta), path("${meta.id}.spots.h5ad"), emit: table
    script:
    """
    ge-spatial ingest --platform ${params.platform} --image ${image} \\
        --counts ${counts} --output ${meta.id}.spots.h5ad
    """
    stub:
    "touch ${meta.id}.spots.h5ad"
}

process SEGMENT {
    label 'gpu'
    tag "${meta.id}"
    input:  tuple val(meta), path(image), path(counts)
    output: tuple val(meta), path("${meta.id}.masks.tif"), path(counts), emit: masks
    script:
    """
    cellpose --image_path ${image} --pretrained_model cyto3 \\
        --diameter 0 --save_tif --savedir . --use_gpu
    mv *_cp_masks.tif ${meta.id}.masks.tif
    """
    stub:
    "touch ${meta.id}.masks.tif"
}

process ASSIGN_TRANSCRIPTS {
    label 'medium'
    tag "${meta.id}"
    input:  tuple val(meta), path(masks), path(transcripts)
    output: tuple val(meta), path("${meta.id}.cells.h5ad"), emit: table
    script:
    """
    ge-spatial assign --masks ${masks} --transcripts ${transcripts} \\
        --expand-pixels 0 --output ${meta.id}.cells.h5ad
    """
    stub:
    "touch ${meta.id}.cells.h5ad"
}

process SPATIALDATA {
    label 'small'
    tag "${meta.id}"
    publishDir "${params.outdir}/sdata", mode: 'copy'
    input:  tuple val(meta), path(table)
    output: tuple val(meta), path("${meta.id}.zarr"), emit: sdata
    script:
    """
    ge-spatial to-spatialdata --input ${table} --platform ${params.platform} \\
        --output ${meta.id}.zarr
    """
    stub:
    "mkdir -p ${meta.id}.zarr"
}

process QC {
    label 'small'
    tag "${meta.id}"
    input:  tuple val(meta), path(sdata)
    output: path "${meta.id}.qc.json", emit: metrics
    script:
    """
    ge-spatial qc --input ${sdata} --output ${meta.id}.qc.json
    """
    stub:
    "echo '{}' > ${meta.id}.qc.json"
}

process DECONVOLVE {
    label 'gpu'
    tag "${meta.id}"
    input:  tuple val(meta), path(sdata)
            path reference
    output: tuple val(meta), path("${meta.id}.props.parquet"), emit: proportions
    script:
    """
    ge-spatial deconvolve --input ${sdata} --reference ${reference} \\
        --method cell2location --output ${meta.id}.props.parquet
    """
    stub:
    "touch ${meta.id}.props.parquet"
}

process NEIGHBOURHOOD {
    label 'small'
    tag "${meta.id}"
    input:  tuple val(meta), path(sdata)
    output: path "${meta.id}.neighbourhood.parquet", emit: stats
    script:
    """
    ge-spatial neighbourhood --input ${sdata} --knn 6 \\
        --statistics morans_i,gearys_c --output ${meta.id}.neighbourhood.parquet
    """
    stub:
    "touch ${meta.id}.neighbourhood.parquet"
}

workflow SPATIAL {
    take:
        samples        // [ meta, image, counts ]
        reference      // single-cell reference, or an empty channel
    main:
        if (params.platform in ['visium', 'stereoseq']) {
            table = SPOT_INGEST(samples).table              // counts per spot
        } else if (params.platform in ['xenium', 'merfish']) {
            SEGMENT(samples)                               // Ch. 73
            table = ASSIGN_TRANSCRIPTS(SEGMENT.out.masks).table
        } else {
            error "unknown --platform: ${params.platform}"
        }
        SPATIALDATA(table)                                 // common representation
        QC(SPATIALDATA.out.sdata)
        NEIGHBOURHOOD(SPATIALDATA.out.sdata)               // Ch. 70
        props = params.model
            ? DECONVOLVE(SPATIALDATA.out.sdata, reference).proportions   // Ch. 69
            : Channel.empty()
    emit:
        sdata       = SPATIALDATA.out.sdata
        proportions = props
}

workflow {
    if (!params.samples || !params.platform) {
        error "--samples and --platform are required"
    }
    samples = Channel.fromPath(params.samples)
        .splitCsv(header: true)
        .map { row -> [ [id: row.id], file(row.image), file(row.counts) ] }
    reference = params.model ? Channel.value(file(params.model)) : Channel.empty()
    SPATIAL(samples, reference)
}
```

Segmentation is the step that determines everything downstream in the imaging branch, and segmentation error propagates into every per-cell quantity without appearing as uncertainty anywhere (Ch. 73, Ch. 513). A pipeline that treats it as a fixed preprocessing step records no way to revisit it, so the segmentation parameters belong in the run manifest alongside the tool versions (Ch. 18).

## Compute and cost

Resource requests in a workflow are hypotheses. The trace file is the measurement, and the arithmetic over it is the only cost estimate worth quoting, because instance prices change faster than a book revises and a published figure in core-hours transfers while a figure in currency does not.

The script below reads a raw trace and reports core-hours, billed core-hours and cost at a rate read from the provider at the time. It was run against the trace of the screening workflow above and against a synthetic trace with the resource requests the book's own workflows declare.

```python
"""Core-hours and cost from a Nextflow raw trace.

Run the pipeline with, in nextflow.config:

    trace { enabled = true; raw = true
            fields = 'task_id,process,status,exit,cpus,realtime,peak_rss,attempt' }

`raw = true` reports realtime in milliseconds and peak_rss in bytes, which is
what makes this arithmetic exact rather than a parse of '1m 30s'.
"""
from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict


def billable_cores(cpus: int, peak_rss_bytes: int, gb_per_core: float) -> int:
    """Cores actually paid for.

    A cloud instance sells cores and memory in a fixed ratio, so a task that
    reserves 4 cores and 256 GB occupies the memory footprint of far more than
    4 cores. The bill follows whichever dimension binds.
    """
    mem_cores = math.ceil(peak_rss_bytes / (gb_per_core * 1024 ** 3))
    return max(cpus, mem_cores, 1)


def summarise(trace_path: str, usd_per_core_hour: float, gb_per_core: float = 4.0):
    per_process: dict[str, dict[str, float]] = defaultdict(
        lambda: {"tasks": 0, "core_hours": 0.0, "billed_core_hours": 0.0,
                 "wasted_core_hours": 0.0, "retries": 0}
    )
    with open(trace_path, newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            proc = row["process"]
            cpus = int(row["cpus"])
            hours = int(row["realtime"]) / 3_600_000
            rss = int(row["peak_rss"] or 0)
            billed = billable_cores(cpus, rss, gb_per_core)
            agg = per_process[proc]
            agg["tasks"] += 1
            agg["core_hours"] += cpus * hours
            agg["billed_core_hours"] += billed * hours
            if int(row.get("attempt", 1)) > 1:
                agg["retries"] += 1
            if row["status"] != "COMPLETED":
                # A failed task is paid for and produces nothing.
                agg["wasted_core_hours"] += billed * hours
    total = sum(a["billed_core_hours"] for a in per_process.values())
    rows = sorted(per_process.items(), key=lambda kv: -kv[1]["billed_core_hours"])
    print(f"{'process':28} {'tasks':>6} {'core-h':>9} {'billed':>9} {'USD':>9} {'retry':>6}")
    for proc, a in rows:
        print(f"{proc[:28]:28} {a['tasks']:6.0f} {a['core_hours']:9.2f} "
              f"{a['billed_core_hours']:9.2f} "
              f"{a['billed_core_hours'] * usd_per_core_hour:9.2f} {a['retries']:6.0f}")
    waste = sum(a["wasted_core_hours"] for a in per_process.values())
    print(f"{'TOTAL':28} {'':6} {'':9} {total:9.2f} {total * usd_per_core_hour:9.2f}")
    share = f"{100 * waste / total:.1f}%" if total else "n/a"
    print(f"of which spent on tasks that did not complete: {waste:.2f} core-h ({share})")
    return total


if __name__ == "__main__":
    summarise(sys.argv[1], float(sys.argv[2]))
```

Two results the arithmetic makes visible, and a resource table does not.

The first is that memory, not cores, prices a genome assembly. The trio assembly in Ch. 31 requests 48 cores and 512 GB. On an instance selling 4 GB per core, that task bills as 128 cores: a two-sample assembly whose core-hours read 3,072 bills 8,192, nearly three times the apparent figure. Nothing in the process definition says this, and the `cpus` column in a resource table actively misleads.

The second is that failures are a line item. In the same synthetic trace, one assembly attempt killed at nine hours before succeeding on retry accounts for 13.8% of the total bill. A workflow with an aggressive retry policy and a task that fails late is paying for the failures at the rate of the task.

The figures to quote, when a figure must be quoted, are core-hours and peak memory per sample, because those transfer between providers and across price changes. Converting them is one multiplication against a rate looked up at the time, which is why the script takes it as an argument rather than embedding a table.

## Reproducible model simulation

A kinetic model is not a pipeline, and the reproducibility problem is different: not resumption and resource requests, but whether a third party can regenerate the figures. Ch. 268 gives the deposit list and the evidence on what is usually missing, parameter values and initial conditions above all. What follows is the executable bundle for that list.

The format stack is three layers. SBML carries the model. PEtab carries the estimation problem: measurements, conditions, observables with their noise model, and parameters with bounds and an estimate flag. SED-ML carries the simulation that produces each figure, with the algorithm as a KiSAO term and its tolerances. A COMBINE archive bundles all three with the data.

The archive's manifest should be written by a library, not by hand. The namespace and the format URIs are registry values, and a hand-written manifest is the commonest reason an archive fails to open in a tool that would otherwise run it.

```python
"""Build a COMBINE archive for a fitted kinetic model.

Writes the SBML model, the PEtab problem and a SED-ML document, then lets
libCombine write the manifest: the manifest's namespace and format URIs are
the library's business, and a hand-written one is the commonest way an
archive fails to open (Ch. 268).
"""
from __future__ import annotations

import csv
from pathlib import Path

import libcombine
import libsbml
import libsedml

OUT = Path("archive")
OUT.mkdir(exist_ok=True)


def write_sbml(path: Path) -> None:
    """Two-state receptor activation with stimulus-dependent forward rate."""
    doc = libsbml.SBMLDocument(3, 2)
    m = doc.createModel()
    m.setId("receptor_activation")
    m.setTimeUnits("second")

    c = m.createCompartment()
    c.setId("cell"); c.setConstant(True); c.setSize(1.0); c.setSpatialDimensions(3)

    for sid, amount in (("R", 1.0), ("Rp", 0.0)):
        s = m.createSpecies()
        s.setId(sid); s.setCompartment("cell"); s.setInitialConcentration(amount)
        s.setHasOnlySubstanceUnits(False); s.setBoundaryCondition(False)
        s.setConstant(False)

    for pid, val in (("kon", 0.3), ("koff", 0.1), ("stimulus", 1.0)):
        p = m.createParameter()
        p.setId(pid); p.setValue(val); p.setConstant(True)

    for rid, reactant, product, law in (
        ("activation", "R", "Rp", "kon * stimulus * R * cell"),
        ("deactivation", "Rp", "R", "koff * Rp * cell"),
    ):
        r = m.createReaction()
        r.setId(rid); r.setReversible(False)
        sr = r.createReactant(); sr.setSpecies(reactant); sr.setStoichiometry(1); sr.setConstant(True)
        pr = r.createProduct(); pr.setSpecies(product); pr.setStoichiometry(1); pr.setConstant(True)
        r.createKineticLaw().setMath(libsbml.parseL3Formula(law))

    if doc.checkConsistency() and doc.getNumErrors(libsbml.LIBSBML_SEV_ERROR):
        raise RuntimeError(doc.getErrorLog().toString())
    libsbml.writeSBMLToFile(doc, str(path))


def write_petab(dirpath: Path) -> None:
    """The four PEtab tables. Parameter bounds and the estimate flag are what
    make the problem reproducible; omitting them is the commonest gap."""
    tables = {
        "observables.tsv": (
            ["observableId", "observableFormula", "noiseFormula", "noiseDistribution",
             "observableTransformation"],
            [["obs_Rp", "Rp", "noiseParameter1_obs_Rp", "normal", "lin"]],
        ),
        "conditions.tsv": (
            ["conditionId", "conditionName", "stimulus"],
            [["low", "low stimulus", "0.2"], ["high", "high stimulus", "2.0"]],
        ),
        "measurements.tsv": (
            ["observableId", "simulationConditionId", "time", "measurement",
             "noiseParameters"],
            [["obs_Rp", "low", "0", "0.01", "0.05"],
             ["obs_Rp", "low", "10", "0.33", "0.05"],
             ["obs_Rp", "low", "30", "0.37", "0.05"],
             ["obs_Rp", "high", "0", "0.02", "0.05"],
             ["obs_Rp", "high", "10", "0.81", "0.05"],
             ["obs_Rp", "high", "30", "0.86", "0.05"]],
        ),
        "parameters.tsv": (
            ["parameterId", "parameterScale", "lowerBound", "upperBound",
             "nominalValue", "estimate"],
            [["kon", "log10", "1e-3", "1e2", "0.3", "1"],
             ["koff", "log10", "1e-3", "1e2", "0.1", "1"]],
        ),
    }
    for name, (header, rows) in tables.items():
        with open(dirpath / name, "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t")
            w.writerow(header)
            w.writerows(rows)
    (dirpath / "problem.yaml").write_text(
        "format_version: 1\n"
        "parameter_file: parameters.tsv\n"
        "problems:\n"
        "  - sbml_files: [model.xml]\n"
        "    condition_files: [conditions.tsv]\n"
        "    measurement_files: [measurements.tsv]\n"
        "    observable_files: [observables.tsv]\n"
    )


def write_sedml(path: Path) -> None:
    """One SED-ML document per figure, with the KiSAO algorithm and tolerances.
    An algorithm named without its tolerances is not a reproducible simulation."""
    doc = libsedml.SedDocument(1, 4)

    model = doc.createModel()
    model.setId("m1"); model.setSource("model.xml")
    model.setLanguage("urn:sedml:language:sbml")

    sim = doc.createUniformTimeCourse()
    sim.setId("sim1")
    sim.setInitialTime(0.0); sim.setOutputStartTime(0.0)
    sim.setOutputEndTime(30.0); sim.setNumberOfSteps(300)
    alg = sim.createAlgorithm()
    alg.setKisaoID("KISAO:0000019")                   # CVODE
    for kisao, value in (("KISAO:0000209", "1e-8"),   # relative tolerance
                         ("KISAO:0000211", "1e-10")):  # absolute tolerance
        par = alg.createAlgorithmParameter()
        par.setKisaoID(kisao); par.setValue(value)

    task = doc.createTask()
    task.setId("t1"); task.setModelReference("m1"); task.setSimulationReference("sim1")

    for var_id, target in (
        ("time", None),
        ("Rp", "/sbml:sbml/sbml:model/sbml:listOfSpecies/sbml:species[@id='Rp']"),
    ):
        dg = doc.createDataGenerator()
        dg.setId(f"dg_{var_id}")
        v = dg.createVariable()
        v.setId(var_id); v.setTaskReference("t1")
        if target is None:
            v.setSymbol("urn:sedml:symbol:time")
        else:
            v.setTarget(target)
        dg.setMath(libsedml.parseFormula(var_id))

    plot = doc.createPlot2D()
    plot.setId("fig1")
    curve = plot.createCurve()
    curve.setId("c1"); curve.setLogX(False); curve.setLogY(False)
    curve.setXDataReference("dg_time"); curve.setYDataReference("dg_Rp")

    if libsedml.writeSedMLToFile(doc, str(path)) != 1:
        raise RuntimeError("SED-ML write failed")


def build_archive(out: Path) -> None:
    write_sbml(OUT / "model.xml")
    write_petab(OUT)
    write_sedml(OUT / "simulation.sedml")

    archive = libcombine.CombineArchive()
    fmt = libcombine.KnownFormats.lookupFormat
    entries = [
        ("model.xml", fmt("sbml"), False),
        ("simulation.sedml", fmt("sedml"), True),      # master: the entry point
        ("problem.yaml", fmt("yaml") or "text/yaml", False),
        ("parameters.tsv", fmt("csv"), False),
        ("conditions.tsv", fmt("csv"), False),
        ("measurements.tsv", fmt("csv"), False),
        ("observables.tsv", fmt("csv"), False),
    ]
    for name, format_uri, master in entries:
        ok = archive.addFile(str(OUT / name), f"./{name}", format_uri, master)
        if not ok:
            raise RuntimeError(f"could not add {name}")
    desc = libcombine.OmexDescription()
    desc.setAbout(".")
    desc.setDescription("Receptor activation model with its PEtab estimation problem.")
    desc.setCreated(libcombine.OmexDescription.getCurrentDateAndTime())
    archive.addMetadata(".", desc)
    if not archive.writeToFile(str(out)):
        raise RuntimeError("archive write failed")
    archive.cleanUp()


if __name__ == "__main__":
    build_archive(Path("receptor_activation.omex"))
    print("wrote receptor_activation.omex")
```

The archive it writes contains nine entries, and the manifest libCombine generates from them is the one a reader should expect:

```text
<?xml version="1.0" encoding="UTF-8"?>
<omexManifest xmlns="http://identifiers.org/combine.specifications/omex-manifest">
  <content location="./model.xml" format="http://identifiers.org/combine.specifications/sbml" master="false"/>
  <content location="./simulation.sedml" format="http://identifiers.org/combine.specifications/sed-ml" master="true"/>
  <content location="./problem.yaml" format="text/yaml" master="false"/>
  <content location="./parameters.tsv" format="http://purl.org/NET/mediatypes/text/csv" master="false"/>
  <content location="./conditions.tsv" format="http://purl.org/NET/mediatypes/text/csv" master="false"/>
  <content location="./measurements.tsv" format="http://purl.org/NET/mediatypes/text/csv" master="false"/>
  <content location="./observables.tsv" format="http://purl.org/NET/mediatypes/text/csv" master="false"/>
  <content location="metadata.rdf" format="http://identifiers.org/combine.specifications/omex-metadata" master="false"/>
</omexManifest>
```

`master="true"` on the SED-ML document is what tells a tool which entry to execute. An archive with no master entry opens and does nothing.

The PEtab half validates independently, which is worth doing before the archive is built rather than after it is deposited:

```python
import petab.v1 as petab

problem = petab.Problem.from_yaml("archive/problem.yaml")
assert list(problem.x_free_ids) == ["kon", "koff"]
assert not petab.lint_problem(problem)     # returns False when the problem is clean
```

`lint_problem` checks the cross-references between the four tables: that every `observableId` in the measurements exists in the observables table, that every condition referenced exists, and that every estimated parameter has bounds. Those are the failures that make a deposited problem unusable, and they are mechanical to catch.

Parameter estimation itself is not in the archive, and should not be: the archive carries the problem and the result, while the optimizer settings and the profile likelihoods are what establish that the result is identifiable (Ch. 253). Depositing a fitted parameter vector without the profiles asserts a precision the fit may not support.

## Pending

Part XII (Ch. 102 to Ch. 105, Ch. 107, Ch. 108) adds a surveillance shape this appendix does not cover: a pipeline that runs continuously on arriving samples rather than over a fixed cohort, where turnaround time is the binding constraint and a resumed run is the normal case rather than a recovery (Ch. 102). `nf-core/viralrecon` (12 releases) is the released pipeline for the viral assembly and intrahost calling part of it.
