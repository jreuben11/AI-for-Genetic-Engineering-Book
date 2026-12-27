# Chapter 41 - Hybrid and Multi-Technology Calling

- [Merging callsets is not combining evidence](#merging-callsets-is-not-combining-evidence)
- [Encoding two technologies in one network](#encoding-two-technologies-in-one-network)
  - [Shared encoding: DeepVariant's hybrid model](#shared-encoding-deepvariants-hybrid-model)
  - [Structured encoding: HELLO](#structured-encoding-hello)
- [Shallow hybrid sequencing](#shallow-hybrid-sequencing)
  - [Construction](#construction)
  - [Results](#results)
  - [The shallow frontier](#the-shallow-frontier)
  - [The cost claim, and its conditions](#the-cost-claim-and-its-conditions)
- [The cost-accuracy frontier for clinical sequencing](#the-cost-accuracy-frontier-for-clinical-sequencing)
- [Pipeline](#pipeline)

## Merging callsets is not combining evidence

The default way to use two sequencing technologies on one sample is to call each separately and reconcile the VCFs. Every version of that is defective.

A union inherits both false-positive sets, and because the two technologies' artifacts are uncorrelated, the union's precision is strictly worse than either input's. An intersection inherits both false-negative sets, which defeats the purpose, since the reason to add long reads is to reach sites short reads cannot. Majority voting requires three technologies. Weighted schemes need weights that depend on genomic context, and the context-dependence is exactly what is unknown.

Two deeper problems have no fix at the VCF level. First, representation: the same biological insertion assembled from HiFi reads and from Illumina reads routinely emerges with different left-alignment, different flanking SNPs attached, and different lengths in a tandem repeat, so set operations on VCF records compare strings that are not comparable (Ch. 42 makes the same point for structural variants). Second, and decisively, a merge cannot perform the inference that motivates hybrid sequencing at all: using one technology's evidence to resolve the *other's* ambiguity at the same site. Six Illumina reads at Q35 spanning a homopolymer where thirty nanopore reads disagree about its length should settle the question, and no reconciliation rule applied to two independently produced callsets can express that, because by the time the callsets exist both have already committed to an answer.

Joint processing means one tensor containing reads from both technologies, one network, one callset, and one set of genotype likelihoods conditioned on all of the evidence.

## Encoding two technologies in one network

Two architectures answer the encoding question differently.

### Shared encoding: DeepVariant's hybrid model

The simplest approach puts reads from both technologies into the same pileup tensor with no technology indicator at all. DeepVariant's `HYBRID_PACBIO_ILLUMINA` model type is a standard 6-channel model (Ch. 39) trained on merged Illumina and PacBio BAMs. Technology identity is not encoded explicitly; it is inferable from the channel values, because a HiFi read and an Illumina read differ visibly in base quality distribution, mapping quality, and how far they span the 221-base window. The network learns the conditional reliability of each read type from data rather than from a flag.

This is less ad hoc than it sounds. The channels already encode per-read reliability (base quality, mapping quality), which is the property that technology identity is a proxy for. Adding a technology channel would let the network key on the label rather than the evidence, which generalizes worse when a third chemistry arrives. The hybrid model is production software and is used, among other things, to generate the germline calls underpinning DeepSomatic's benchmark construction.

### Structured encoding: HELLO

Ramachandran et al. (HELLO, 2021) argue the opposite: build the structure of sequencing data into the network instead of treating calling as image recognition. The architecture is three CNN stages:

1. A **read-level** CNN maps each read to a feature vector, designed to be *superposable* so that features from reads supporting the same allele can be summed.
2. An **allele-level** CNN consumes the sum of read features per allele.
3. A **comparison** stage evaluates each allele's feature against the pooled evidence from all alleles at the site.

The first two stages implement a permutation-invariant set encoder over reads, which is the correct symmetry: reads at a locus are an unordered multiset, whereas a pileup tensor imposes a row order the model must learn to ignore. Variant calls come from log-likelihood maximization over allele-status combinations rather than a learned classifier head, so the method extends to any ploidy without changing the network.

For hybrid calling, HELLO keeps separate read and allele CNNs per platform, concatenates the Illumina and PacBio allele-level and site-level features, mixes them with two small networks, and feeds the mixture to the shared comparison stage. Candidate hotspots are the union of each platform's candidates. Across 27 whole-genome experiments on GIAB data, HELLO reduced indel errors relative to a similarly trained DeepVariant pipeline by up to 18% on Illumina, 55% on PacBio, and 65% in hybrid mode, using models with 7 to 14 times fewer parameters (roughly 1.5-2.9 million against roughly 21.8 million). DeepVariant remained ahead in some settings, including several Illumina indel cases at 40x and some hybrid and PacBio SNV cases, by roughly 3-5%.

The lesson is about where to spend inductive bias. Per-allele pooling of superposable read features is a stronger prior than row-ordered convolution, and the gain is concentrated where the evidence is weakest: indels, long reads, and hybrid mixtures, which is where the network most needs structure rather than capacity.

## Shallow hybrid sequencing

The most direct test of the cost argument is Gambardella (2025, `honey_deepvariant`), which asks whether splitting a fixed sequencing budget across ONT and Illumina beats spending it all on one platform.

### Construction

The study first builds a harmonized nanopore dataset, which is the substantive prerequisite: over 100 TB of raw FAST5/POD5 for HG001-HG007 collected from GIAB, HPRC and the ONTOD project, basecalled uniformly rather than as deposited. R10.4.1 data was converted to POD5, split by channel, and basecalled with Dorado v0.7.2 in duplex mode with the super-accurate model, retaining simplex and duplex reads and excluding duplex parent reads so that allele fractions are not inflated (Ch. 40); R9.4.1 data was basecalled with Guppy v6. Alignment used minimap2 with the `lr:hqae` preset for R10.4.1 and `map-ont` for R9.4.1. Illumina reads were adapter- and quality-trimmed with bbduk, aligned with DRAGMAP, and duplicate-marked.

Hybrid BAMs are literally `samtools merge` of the two aligned files. DeepVariant 1.6.1 was retrained on them with the default six channels, chromosomes 1-19 for training and chromosome 21 for validation, with downsampled replicates as augmentation: 210,962,694 training examples for the R10.4.1 hybrid model and 258,665,415 for the R9.4.1 model, trained for 10 epochs over roughly 11 days on consumer GPUs.

The leakage control matters for reading the results. HG002 is in the training set and HG003 is its parent, so roughly 50% of HG003's variants were seen during training, and the same holds for Clair3, DeepVariant and NanoCaller, which were all trained on HG002. All HG003 metrics were computed after removing HG002-shared variants from the truth set *and* from every tool's calls.

### Results

At 30x ONT plus 20x Illumina on HG003, the hybrid model beat every ONT-only caller (DeepVariant, Clair3, NanoCaller) and every Illumina-only caller (GATK4, Strelka2) on SNV F1, true positives, false positives and false negatives, under both the GIAB v4.2.1 and Ultima Genomics truth sets, and for both nanopore chemistries. For indels, a synergistic gain appeared only with R10.4.1; with R9.4.1 the hybrid model beat ONT-only calling and performed comparably to Illumina-only calling, which the author attributes to the older chemistry's error rate preventing the model from using both read types jointly.

Stratifying HG003 into seven difficult region classes (tandem repeats of 201 bp to 10 kb, low-mappability regions, GC content below 30% or above 50%, regions of excess heterozygosity by gnomAD inbreeding coefficient, segmental duplications above 10 kb, collapsed-duplication false-positive regions, and population-CNV false-positive regions), the hybrid model either outperformed or nearly matched whichever single technology was best suited to each region. That is the central claim: the network learns per-region which technology to trust, which is the inference a VCF merge cannot make.

### The shallow frontier

Coverage was then titrated on HG002 chromosome 20 across total depths of 10x to 35x in varying short/long ratios. F1 gains become modest beyond 25-30x total coverage. Only with R10.4.1 was SNV accuracy independent of the ratio; in every other configuration the optimum sat at 15-20x Illumina plus 10-15x ONT, meaning the model had learned to lean on short reads where nanopore accuracy was insufficient.

The headline operating point: roughly 15x ONT R10.4.1 plus roughly 15x Illumina yields **SNV F1 0.9980 and indel F1 0.9454**. A controlled per-individual comparison (three models per GIAB individual, trained on chr1 and evaluated on chr21, all at 30x total with 15x+15x for the hybrid) confirmed SNV synergy, and showed the hybrid model beating ONT-only on indels while closely matching Illumina-only.

Structural variants were evaluated separately as a function of ONT depth alone: SVision reached F1 0.8129 at 15x against 0.8259 at 30x, consistently above dysgu, so 15x nanopore is near the SV saturation point too.

| Design | Small-variant accuracy | SV detection | Source |
|---|---|---|---|
| 20x Illumina alone | SNV and indel F1 below hybrid on both truth sets | poor | Gambardella 2025 |
| 30x ONT R10.4.1 alone | SNV F1 below hybrid; indel F1 far below | yes | Gambardella 2025 |
| 15x ONT + 15x Illumina | SNV F1 0.9980, indel F1 0.9454 | SVision F1 0.8129 at 15x | Gambardella 2025 |
| 35x PacBio HiFi alone | SNV F1 0.9990, indel F1 0.9944 | yes | Shafin et al. 2021 |

The last row is the comparison the hybrid study does not make, and it is the one that matters for the cost argument. HiFi alone at 35x exceeds the shallow hybrid on both SNVs and indels while also supporting SV calling and requiring one instrument and one library. The shallow hybrid's case therefore rests entirely on cost per base and on nanopore's native methylation readout, not on accuracy.

### The cost claim, and its conditions

The author's own estimate: 30x Illumina WGS costs approximately \$1,000, and a 30x hybrid split equally between platforms approximately \$800, a reduction of roughly 20%, while additionally covering large germline structural variation. ONT 30x was quoted at approximately \$850 per genome. These are the author's figures, not independently verified, and per-base pricing is vendor- and volume-specific enough that a 20% modelled saving is within the noise of a procurement negotiation.

The stated offsetting costs are more durable than the savings. Two platforms require two instruments, two library preparations, and more input DNA, which is often the binding constraint for a clinical sample. The approach is also a retrained DeepVariant rather than a native hybrid architecture, which the author identifies as a limitation and as motivation for methods designed for hybrid input from the start.

## The cost-accuracy frontier for clinical sequencing

Framed properly, the clinical question is not which design maximizes F1 but which allocation of a fixed budget maximizes diagnostic yield. In rare disease, as summarized by Gambardella (2025) from the consortium literature, 3.5% to 5.9% of the global population is affected, roughly 80% of cases are believed genetic, and only 25-35% of patients receive a definitive molecular diagnosis, so the quantity to be improved is the residual 65-75%, which is concentrated in exactly the variant classes and genomic regions that short reads handle worst.

What a marginal dollar buys differs qualitatively by platform:

- **Illumina depth** buys small-variant precision in mappable regions, especially indel precision in homopolymers, and buys nothing in regions where reads cannot be placed. Its yield curve saturates near 30x.
- **Nanopore depth** buys mappability in segmental duplications and low-complexity regions, read-based phasing, structural variants, and native methylation. Small-variant F1 plateaus above 30-40x (Ch. 40) and SV F1 plateaus near 15x.
- **HiFi depth** buys small-variant accuracy and SV detection simultaneously, at the highest cost per base and with the shortest reads of the long-read platforms.

The three saturation points are what makes 15x+15x interesting rather than merely cheap: it sits at or near the SV plateau (15x ONT), at the hybrid small-variant plateau (25-30x total), and above the minimum Illumina depth needed for homopolymer indel precision, all at once. A design that saturates three curves simultaneously is not a compromise between them.

Four considerations weigh against hybrid designs in practice, and none is about accuracy.

**Validation burden.** Clinical laboratories validate pipelines, not models. A two-technology pipeline doubles the number of wet-lab processes, instruments, basecaller versions and reference materials that must be validated and revalidated, and a retrained caller is a new analytical device requiring its own validation against reference materials, not a configuration change.

**Version coupling.** A hybrid model is trained for a specific (chemistry, basecaller, model tier) triple on each platform (Ch. 40). An ONT basecaller upgrade invalidates the hybrid model just as it invalidates a nanopore-only one, but now the retraining requires matched data on both platforms.

**Fixed costs dominate at low throughput.** Per-genome consumable savings of 20% do not pay for a second instrument, a second library-prep workflow, or the staff time to run both, until sample volume is high.

**Turnaround.** Two library preparations run in parallel still gate on the slower one, and the merge-and-call step cannot start until both finish.

The honest summary is that joint network processing is clearly the right way to *use* two technologies once both exist for a sample, with the evidence for per-region technology arbitration being strong and architecture-independent; and that whether to generate two technologies for a sample is an operational and economic question whose answer in late 2026 is usually no for a clinical laboratory and increasingly yes for research cohorts where methylation and structural variation are part of the deliverable.

## Pipeline

```bash
# Build the hybrid alignment. The two BAMs must share a reference and be
# coordinate-sorted; read groups must stay distinct so the network can see
# per-platform quality distributions.
samtools merge -@16 --write-index -o HG002.hybrid.bam \
  HG002.illumina.dragmap.bam HG002.ont.r1041.bam

# Call with the production Illumina+PacBio hybrid model
docker run -v "$PWD":/data google/deepvariant:1.9.0 \
  /opt/deepvariant/bin/run_deepvariant \
    --model_type=HYBRID_PACBIO_ILLUMINA \
    --ref=/data/GRCh38.fa \
    --reads=/data/HG002.hybrid.bam \
    --output_vcf=/data/HG002.hybrid.vcf.gz \
    --num_shards=32
```

```nextflow
#!/usr/bin/env nextflow
nextflow.enable.dsl = 2

params.ref        = 'GRCh38.fa'
params.sample     = 'HG002'
params.dv_image   = 'google/deepvariant:1.9.0'
params.dv_model   = 'HYBRID_PACBIO_ILLUMINA'
params.truth_vcf  = null
params.truth_bed  = null

process ALIGN_SHORT {
    cpus 16
    input:  tuple val(id), path(r1), path(r2)
            path ref
    output: tuple val(id), path("${id}.short.bam"), path("${id}.short.bam.bai")
    script:
    """
    dragen-os -r ${ref}.dragmap --num-threads ${task.cpus} \\
        -1 ${r1} -2 ${r2} \\
      | samtools fixmate -m -@4 - - \\
      | samtools sort -@4 -o fixed.bam
    samtools markdup -@4 fixed.bam ${id}.short.bam
    samtools index ${id}.short.bam
    """
}

process ALIGN_LONG {
    cpus 16
    input:  tuple val(id), path(ubam)
            path ref
    output: tuple val(id), path("${id}.long.bam"), path("${id}.long.bam.bai")
    script:
    """
    # Keep simplex and duplex reads, drop duplex parents (dx:i:-1)
    samtools view -h -e '[dx] != -1' ${ubam} \\
      | samtools fastq -T '*' - \\
      | minimap2 -ax lr:hqae -y -t ${task.cpus} ${ref} - \\
      | samtools sort -@4 -o ${id}.long.bam
    samtools index ${id}.long.bam
    """
}

process MERGE_HYBRID {
    cpus 8
    input:  tuple val(id), path(sbam), path(sbai), path(lbam), path(lbai)
    output: tuple val(id), path("${id}.hybrid.bam"), path("${id}.hybrid.bam.bai")
    script:
    """
    samtools merge -@${task.cpus} -o ${id}.hybrid.bam ${sbam} ${lbam}
    samtools index ${id}.hybrid.bam
    """
}

process CALL_HYBRID {
    cpus 32
    container params.dv_image
    input:  tuple val(id), path(bam), path(bai)
            path ref
    output: tuple val(id), path("${id}.hybrid.vcf.gz"), path("${id}.hybrid.g.vcf.gz")
    script:
    """
    /opt/deepvariant/bin/run_deepvariant \\
      --model_type=${params.dv_model} \\
      --ref=${ref} --reads=${bam} \\
      --output_vcf=${id}.hybrid.vcf.gz \\
      --output_gvcf=${id}.hybrid.g.vcf.gz \\
      --num_shards=${task.cpus}
    """
}

process PHASE {
    cpus 16
    input:  tuple val(id), path(vcf), path(gvcf)
            tuple val(id2), path(lbam), path(lbai)
            path ref
    output: tuple val(id), path("${id}.phased.vcf.gz"), path("${id}.haplotagged.bam")
    script:
    """
    longphase phase -s ${vcf} -b ${lbam} -r ${ref} -t ${task.cpus} \\
        --ont -o ${id}.phased
    bgzip -f ${id}.phased.vcf && tabix -p vcf ${id}.phased.vcf.gz
    longphase haplotag -s ${id}.phased.vcf.gz -b ${lbam} -t ${task.cpus} \\
        -o ${id}.haplotagged
    samtools index ${id}.haplotagged.bam
    """
}

process CALL_SV {
    cpus 16
    input:  tuple val(id), path(pvcf), path(htbam)
            path ref
    output: tuple val(id), path("${id}.sv.vcf.gz")
    script:
    """
    sniffles --input ${htbam} --reference ${ref} --threads ${task.cpus} \\
        --phase --vcf ${id}.sv.vcf.gz
    """
}

process BENCH {
    cpus 8
    input:  tuple val(id), path(vcf), path(gvcf)
            path ref
            path truth_vcf
            path truth_bed
    output: path "${id}.happy.summary.csv"
    script:
    """
    hap.py ${truth_vcf} ${vcf} -f ${truth_bed} -r ${ref} \\
        --engine vcfeval --threads ${task.cpus} -o ${id}.happy
    """
}

workflow {
    ref   = file(params.ref)
    short = Channel.fromFilePairs('fastq/*_R{1,2}.fastq.gz', flat: true)
    long_ = Channel.fromPath('ubam/*.duplex.bam').map { [params.sample, it] }

    s = ALIGN_SHORT(short, ref)
    l = ALIGN_LONG(long_, ref)
    h = MERGE_HYBRID(s.join(l))
    v = CALL_HYBRID(h, ref)
    p = PHASE(v, l, ref)
    CALL_SV(p, ref)

    if (params.truth_vcf) {
        BENCH(v, ref, file(params.truth_vcf), file(params.truth_bed))
    }
}
```

Structural variants are called from the long reads alone, after haplotagging, rather than from the merged BAM: SV callers cluster split-read and inline signatures (Ch. 42) and short reads contribute mostly noise to that clustering while inflating the depth estimates the callers use for genotype filtering. The division is characteristic of hybrid designs in general. Small variants benefit from joint processing because both technologies observe the same evidence with different error; structural variants do not, because only one technology observes the evidence at all.
