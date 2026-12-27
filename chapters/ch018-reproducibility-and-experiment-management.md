# Chapter 18 - Reproducibility and Experiment Management

- [Environments](#environments)
- [Workflow engines](#workflow-engines)
- [Determinism](#determinism)
- [Tracking runs](#tracking-runs)
- [Model and dataset cards](#model-and-dataset-cards)
- [Wet-lab metadata](#wet-lab-metadata)
- [A workable baseline](#a-workable-baseline)

A result in this field is a function of code, data, reference assembly, annotation release, tool versions, random seeds, hardware arithmetic (Ch. 16) and wet-lab provenance. Pinning a subset of these and calling the result reproducible is the normal failure, and it is why reanalysis of published genomics frequently fails to recover the published numbers.

## Environments

The requirement is a lockfile that resolves to byte-identical packages, for a stack that mixes Python, R, C/C++ command-line tools and compiled libraries. `pip freeze` does not meet it, because bioinformatics dependencies are mostly not Python packages.

**conda/mamba with an explicit lock.** Bioconda packages essentially every tool in this book. `conda env export` is not a lock — it records versions but re-resolves builds. `conda-lock` produces a platform-specific explicit lock with exact build hashes.

```bash
conda-lock lock --file environment.yml -p linux-64 -p osx-arm64
conda-lock install --name ge-book conda-lock.yml
```

**pixi** is the current successor, with a lockfile as a first-class artefact, per-project task definitions, and multi-environment support, resolving from both conda and PyPI:

```toml
# pixi.toml
[project]
name = "ge-book"
channels = ["conda-forge", "bioconda"]
platforms = ["linux-64", "osx-arm64"]

[dependencies]
python = "3.11.*"
samtools = "1.21.*"
bcftools = "1.21.*"
minimap2 = "2.28.*"
mmseqs2 = "15.6f452.*"
nextflow = "24.10.*"

[pypi-dependencies]
jax = { version = "==0.4.38", extras = ["cuda12"] }
anndata = "==0.11.1"

[tasks]
align = "minimap2 -ax map-hifi ref.fa reads.fq | samtools sort -o aln.bam"
test = "pytest -q"

[feature.gpu.system-requirements]
cuda = "12"
```

`uv` is the fast choice for pure-Python projects and does not solve the native-tool problem. **Nix** and **Guix** give the strongest guarantee — bit-reproducible builds from source with a complete dependency closure — at a real learning cost; Guix has genuine traction in bioinformatics for exactly this reason.

**Containers** pin the whole userspace. Docker for development, **Apptainer/Singularity** on HPC because it runs unprivileged and reads the host filesystem directly. Pin by digest, never by tag:

```dockerfile
FROM mambaorg/micromamba@sha256:8d7e3b1a9c... AS base
COPY --chown=$MAMBA_USER:$MAMBA_USER conda-lock.yml /tmp/
RUN micromamba install -y -n base -f /tmp/conda-lock.yml && micromamba clean -afy
```

A `:latest` tag or a version tag is mutable; a digest is not. Record the digest in the run metadata, not just in the Dockerfile.

## Workflow engines

A pipeline over thousands of samples needs dependency resolution, resumption after failure, per-task resource requests, and portability across a laptop, a cluster scheduler and a cloud batch service. Three engines dominate.

**Nextflow** (Groovy DSL2) is the de facto standard in genomics. Dataflow semantics: processes communicate through channels, parallelism is implicit in the channel cardinality, and `-resume` restarts from cached task outputs.

```groovy
nextflow.enable.dsl=2

params.reads  = "data/*_{1,2}.fastq.gz"
params.genome = "refs/GRCh38.fa"

process ALIGN {
    tag   "$sample"
    cpus  16
    memory '32 GB'
    time  '6h'
    container 'community.wave.seqera.io/library/bwa-mem2_samtools:sha256:...'
    publishDir "results/bam", mode: 'copy'

    input:
    tuple val(sample), path(reads)
    path genome
    path index

    output:
    tuple val(sample), path("${sample}.bam"), path("${sample}.bam.bai")

    script:
    """
    bwa-mem2 mem -t ${task.cpus} -R '@RG\\tID:${sample}\\tSM:${sample}' \\
        ${genome} ${reads} \\
      | samtools sort -@ 4 -o ${sample}.bam -
    samtools index ${sample}.bam
    """
}

process CALL {
    tag  "$sample"
    cpus 8

    input:
    tuple val(sample), path(bam), path(bai)
    path genome

    output:
    path "${sample}.vcf.gz"

    script:
    """
    bcftools mpileup -Ou -f ${genome} ${bam} \\
      | bcftools call -mv -Oz -o ${sample}.vcf.gz
    """
}

workflow {
    reads = Channel.fromFilePairs(params.reads)
    genome = file(params.genome)
    index = Channel.fromPath("refs/GRCh38.fa.*").collect()

    ALIGN(reads, genome, index) | set { bams }
    CALL(bams, genome) | collect | view
}
```

**nf-core** is the community standard library of Nextflow pipelines and the conventions around them: one tool per module, versions emitted by every process and collected into a report, a linting suite, test profiles that run on tiny datasets, and a standard parameter schema. For any common analysis — `nf-core/rnaseq`, `nf-core/sarek` for variant calling, `nf-core/scrnaseq`, `nf-core/mag` for metagenome assembly — the nf-core pipeline is better tested than anything you will write, and the correct default is to use it and contribute fixes rather than to start over.

**Snakemake** (Python DSL) uses make-style rules with wildcards, which is a better fit when the work is Python-shaped and the file naming is regular. **WDL** with Cromwell or miniwdl is the standard in the clinical and Broad ecosystem, and is the format used for Terra and for many GA4GH-compliant workflow services.

All three satisfy the same requirements. The selection criterion in practice is which the collaborating group already runs.

## Determinism

Reproducing a number exactly requires more than the same code.

**Seeds.** Set them for every source of randomness — Python's `random`, NumPy's generator, the framework's, and the data loader's per-worker seeds — and record them. A seed set in one place and not another produces runs that differ for reasons nobody can find.

```python
import os, random
import numpy as np

def set_determinism(seed: int, strict: bool = False) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if strict:
            torch.use_deterministic_algorithms(True)
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
```

**Non-determinism that seeds do not fix.** Atomic floating-point accumulation on GPU reorders additions between runs, so results differ in the last bits and can diverge over a long training run. `torch.use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG` constrain this at a performance cost; XLA is deterministic by default for a fixed sharding, but changing the device count changes the reduction order. Multi-threaded tools reduce in completion order: `samtools sort -@ N`, parallel assembly and parallel clustering can all produce output that differs in ordering or in tie-breaking between runs. Tool versions change defaults silently — a minor release of an aligner can change a scoring default and shift every downstream call.

**Hardware arithmetic.** Ch. 16's Evo 2 case is the extreme illustration: the same weights and code produce near-random output on different GPU architectures, because FP8 accumulation width differs. Record the GPU architecture, driver, CUDA version and kernel library versions alongside the seed.

The practical standard is therefore not bit-identity but **documented tolerance**: state what is expected to reproduce exactly (pipeline outputs from fixed inputs with fixed tool versions), what is expected to reproduce within tolerance (model metrics across seeds, reported as a mean and spread over at least three seeds), and what is not expected to reproduce at all.

## Tracking runs

The minimum per training run: git commit of the code with a clean-tree assertion, the resolved environment lock, dataset identifiers with versions and checksums, the complete configuration, the seeds, the hardware and library versions, the metrics, and the artefact paths with checksums.

```python
import subprocess, hashlib, json, platform, datetime
from pathlib import Path

def git_state() -> dict:
    def run(*args):
        return subprocess.run(args, capture_output=True, text=True,
                              check=True).stdout.strip()
    dirty = run("git", "status", "--porcelain")
    return {"commit": run("git", "rev-parse", "HEAD"),
            "branch": run("git", "rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(dirty),
            "dirty_files": dirty.splitlines()}

def file_digest(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()

def run_manifest(config: dict, datasets: dict[str, str], seed: int) -> dict:
    """Write this next to every artefact. It is the only thing that makes a
    result re-derivable six months later."""
    import jax
    return {
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "git": git_state(),
        "config": config,
        "seed": seed,
        "datasets": {name: {"path": p, "sha256": file_digest(p)}
                     for name, p in datasets.items()},
        "platform": {
            "python": platform.python_version(),
            "os": platform.platform(),
            "jax": jax.__version__,
            "devices": [str(d) for d in jax.devices()],
            "device_kind": jax.devices()[0].device_kind,
        },
    }
```

Tools: **MLflow** (self-hostable, model registry), **Weights & Biases** (hosted, strong UI, sweeps), **Aim** and **Neptune**. For data and artefacts, **DVC** or **git-annex** keep large files out of git with pointers in it; **lakeFS** gives git-like branching over object storage, which is the right model when the dataset itself is versioned alongside code. Configuration belongs in **Hydra** or a typed dataclass hierarchy, serialized into the manifest — not in argparse flags recorded nowhere.

Assert on a dirty tree. A run from uncommitted code cannot be reproduced, and discovering that after the run is worthless.

## Model and dataset cards

A card is the structured record that lets a later reader decide whether a model or dataset applies to their problem. For this field, the generic template needs field-specific fields, and the ones that matter most are the ones Ch. 13 and Ch. 14 imply.

A **dataset card** must state: accessions and release versions; reference assembly and annotation release; the assay and platform, with the basecalling model where applicable; preprocessing with tool versions; the licence and access tier; the cohort composition and ancestry representation; the known biases; whether labels are measured or computationally derived; the assay's replicate correlation; the censoring bounds; and the deduplication key used.

A **model card** must state: the training corpus with its version and cutoff date; the split protocol, including the homology threshold and clustering method; the baselines the model was compared against, which for genomic sequence models must include the compositional k-mer baseline; the intended use and the out-of-scope uses; performance stratified by the dimensions that matter (ancestry, GC content, repeat class, sequence identity to the training set); the calibration and the deployment prevalence it is calibrated for; and the precision, kernel and hardware required to reproduce inference.

```yaml
# model_card.yaml
model:
  name: regulatory-activity-v3
  architecture: dilated-conv trunk + 4 attention layers
  parameters: 412_000_000
  context: 196_608 bp
  precision: bf16
  reproducibility:
    requires_gpu_arch: [sm_80, sm_90]
    attention_kernel: flash-attn==2.7.2
    note: not validated on sm_120

training_data:
  corpus: ENCODE DNase + ATAC, release 2026-06
  reference: GRCh38 (GCA_000001405.29)
  annotation: GENCODE v47
  cutoff_date: 2026-06-30

evaluation:
  split: chromosome holdout (test chr8, chr9) + MMseqs2 nucleotide
         clustering at 0.8 identity across the boundary
  baselines:
    kmer_6_logreg: {auprc: 0.61}
    nearest_neighbour: {auprc: 0.58}
    model: {auprc: 0.74}
  stratified:
    repeat_masked_regions: {auprc: 0.52}
    gc_above_60pct: {auprc: 0.66}
  noise_ceiling:
    replicate_auprc: 0.81

limitations:
  - trained on cell lines; not validated on primary cells
  - variant-effect ranking within a locus is substantially worse than
    cross-locus ranking; see held-out MPRA evaluation
  - calibrated at training prevalence; apply prior-shift correction for
    screening use
```

The `baselines` and `noise_ceiling` blocks are the ones that distinguish a card that is useful from one that is decoration. A card reporting 0.74 without the 0.61 baseline and the 0.81 ceiling tells a reader nothing about whether the model works.

## Wet-lab metadata

The part that purely computational practice omits and that a Design-Build-Test-Learn loop (Ch. 9) cannot do without. A measurement is attached to a physical sample with its own provenance: the construct sequence actually verified by sequencing (which is frequently not the designed sequence), the host strain and its passage number, the plasmid preparation and lot, the media and growth conditions, the induction concentration and timing, the plate and well with its position (edge effects on a plate are real and are the reason plate maps are randomized), the operator, the date, the instrument and its calibration, and the reagent lots.

Minimum reporting standards exist and are worth following: **MIAME** for microarrays, **MINSEQE** for sequencing, **MIxS** for environmental and metagenomic samples, **MIAPE** for proteomics, **MIBBI** as the registry. The **MIAPPE** standard covers plant phenotyping. For engineered constructs, SBOL is the interchange format and a repository with resolvable part identifiers (Ch. 309) is the practical mechanism.

The failure mode is specific: a design-build-test campaign that records the designed sequence rather than the verified sequence, and the phenotype without the plate position, produces a training set in which an unknown fraction of labels belong to a different molecule than the one named, with a position-dependent systematic error on top. No modelling technique recovers from that. The design-to-measurement linkage, with the verification sequencing attached, is the single most valuable piece of metadata in the loop.

## A workable baseline

For a project in this field, the configuration that holds up: `pixi.toml` with a committed lockfile; containers pinned by digest; an nf-core pipeline for the standard preprocessing, with versions emitted and collected; a workflow engine with `-resume` for anything over a few samples; Hydra configs serialized into a manifest per run; a dirty-tree assertion; MLflow or W&B for metrics with the manifest attached as an artefact; DVC or lakeFS for data versioning; dataset and model cards written at the start and updated, not written at submission; and at least three seeds reported with spread for every headline number.

None of this is novel and most of it is skipped. The cost of skipping it is paid later by whoever tries to build on the result, which in a long project is usually the same person.
