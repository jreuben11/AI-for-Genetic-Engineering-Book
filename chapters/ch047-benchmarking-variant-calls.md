# Chapter 47 - Benchmarking Variant Calls

- [GIAB truth sets](#giab-truth-sets)
- [Region stratifications](#region-stratifications)
- [Comparison semantics for small variants](#comparison-semantics-for-small-variants)
- [Comparison semantics for structural variants](#comparison-semantics-for-structural-variants)
- [Difficult regions](#difficult-regions)
- [Reference bias and what a graph removes](#reference-bias-and-what-a-graph-removes)
- [Benchmarking as practice](#benchmarking-as-practice)

A reported F1 score is the output of three independent choices: a truth set, a region over which the comparison is restricted, and a semantics for deciding when a called variant matches a true one. Changing any of the three changes the number, often by more than the difference between the callers being compared. A benchmark result without all three stated is not interpretable, and the great majority of published variant-calling comparisons omit at least one.

The quantities themselves are defined asymmetrically on purpose. With TP, FP and FN counted after matching,

$$\text{precision} = \frac{\mathrm{TP}_{\text{query}}}{\mathrm{TP}_{\text{query}} + \mathrm{FP}}, \qquad \text{recall} = \frac{\mathrm{TP}_{\text{truth}}}{\mathrm{TP}_{\text{truth}} + \mathrm{FN}}, \qquad F_1 = \frac{2\,\text{precision}\cdot\text{recall}}{\text{precision} + \text{recall}}.$$

True positives are counted twice, once in the truth representation (for recall) and once in the query representation (for precision), because one truth variant can match several query records and vice versa. True negatives and specificity are deliberately excluded from the GA4GH definitions (Krusche et al., 2019): the denominator would be every non-variant base, which makes specificity indistinguishable from 1 and uninformative. Where precision is unstable because a stratum contains few true variants, false positives per megabase is the reported alternative.

## GIAB truth sets

The Genome in a Bottle consortium distributes reference materials (cell lines and extracted DNA from the Coriell repository) alongside variant call sets and high-confidence region BEDs. Three generations coexist in current use and differ in construction, which determines what each can and cannot evaluate.

**Consensus truth sets (v3.x, v4.2.1).** Built by integrating calls from many sequencing technologies and pipelines, retaining variants supported concordantly and excluding regions where the technologies disagree. For HG002, v4.2.1 covers roughly 85.2% of the diploid genome in high-confidence regions. The construction has a structural bias: regions excluded are exactly those where short-read technologies could not produce concordant calls, so the benchmark is blind in the places where a new long-read or graph-based method has most to prove, and a method that calls correctly in an excluded region receives no credit.

**Challenging Medically Relevant Genes (CMRG v1.00).** A curated supplement covering genes of clinical importance that fall outside the main high-confidence regions, including paralogue-confounded loci. Small in extent, disproportionately informative, and the right benchmark for a diagnostic pipeline.

**Assembly-derived truth sets (Q100, T2T-HG002 v1.1).** Derived from a telomere-to-telomere diploid assembly of HG002 rather than from caller consensus. The v1.1 benchmark adds 701.4 Mb of autosomal sequence (11.7%) absent from v4.2.1, plus both sex chromosomes (216.8 Mb), together 15.3% of the genome that prior benchmarks did not cover. Excluding rDNA arrays, 99.9% of the diploid genome lies in high-confidence benchmark regions, against 85.2% for v4.2.1. Assembly quality is Merqury QV 68.9 (Q76.2 using 21-mers), 99.35% of the diploid assembly length contains no detectable error, and the 3,172 low-confidence regions cover 38.8 Mb (0.65%) of the 6.0 Gb assembly, 86.3% of which is rDNA (Hansen et al., 2025).

The assembly-derived approach inverts the old bias rather than removing it. The truth now reflects what HiFi, ultralong ONT and Hi-C could assemble (Ch. 30), so it is biased toward variation those technologies resolve and against variation they systematically miss, which includes the rDNA arrays explicitly excluded and the remaining satellite regions where the assembly's own confidence is lowest. The practical consequence is that evaluating a HiFi-based caller against a HiFi-derived truth set measures something closer to self-consistency than to accuracy in the hardest regions.

GIAB truth sets exist for seven genomes, concentrated in two trios (Ashkenazi and Han Chinese) plus HG001. This is the whole evaluable population. A caller's accuracy on a sample whose ancestry and haplotype structure differ from these, which is most samples, is extrapolation.

## Region stratifications

Aggregate accuracy on a benchmark genome is dominated by easy sequence. Stratified evaluation partitions the high-confidence region into categories and reports metrics within each. The GIAB genomic stratifications resource (Dwarshuis et al., 2024) supplies the standard BED sets for GRCh37, GRCh38 and T2T-CHM13v2.0:

| Category | Contents | Builds |
|---|---|---|
| Gene coding regions (CDS) | protein-coding exons | all three |
| Functional, technically difficult | overlap of coding and difficult regions | GRCh37/38 |
| GC content | 12 bins: ten 5% steps from 15% to 85%, plus below 15% and above 85% | all three |
| Genome specific | sample-specific difficult loci for the GIAB genomes | GRCh37/38 |
| Low complexity | homopolymers, tandem repeats by motif and length | all three |
| Other difficult | MHC, VDJ, KIR, and further curated regions | all three |
| Segmental duplications | including collapsed duplications in the reference | all three |
| Chromosome XY specific | pseudoautosomal regions, ampliconic and X-transposed regions | all three |
| Patterns of local ancestry on X | - | GRCh37 |
| Low mappability | at 100 bp and 250 bp read-length stringencies | all three |

Three exploratory categories targeted at known blind spots are under development for GRCh38: variant complexity within tandem repeats, distance between consecutive variants, and per-variant read coverage.

The measured accuracy gradients are large and ordered consistently across callers. Indel metrics are below SNV metrics in every stratum. The largest differences between reference builds appear for SNVs in segmental duplications and low-mappability regions. SNV precision and recall in tandem repeats and homopolymers are worse than in low-mappability or GC-extreme regions, which contradicts the usual intuition that mapping is the dominant problem. In regions of CHM13 that are nonsyntenic with GRCh38, the Phred-scaled accuracy gap against syntenic regions is about 5 for indels and about 15 for SNVs. HiFi-DeepVariant recall in low-mappability and segmental duplication regions is around 85% for indels and 90-95% for SNVs, with Illumina-DeepVariant lower in both. Nanopore pipeline updates gained up to 10 Phred points genome-wide but much less inside homopolymers and tandem repeats, which is the basecalling dependence of (Ch. 25) and (Ch. 44) showing through in small-variant metrics. Two exploratory findings are directly actionable: tandem repeats containing more than ten variants show false-positive and false-negative rates more than ten times those of single-variant repeats, and variants in regions below 20x coverage have precision and recall one to two orders of magnitude worse, with accuracy peaking near the 40x mean rather than rising monotonically with depth.

## Comparison semantics for small variants

Two callers can describe the same haplotype with different records. A 3 bp deletion in a repeat has multiple equivalent placements; an MNP in one callset is three SNVs in another; a complex region can be represented as one long indel or as several adjacent events. Positional matching therefore counts correct calls as errors. GA4GH defines a hierarchy of match tiers over haplotypes rather than records (Krusche et al., 2019):

**Genotype match** (the default) counts a pair as TP only if the unphased alleles and genotypes of truth and query can be assigned so as to produce the same pair of diploid haplotype sequences. Query variants outside the maximal matching subset are FP, truth variants outside it FN.

**Allele match** counts a site as TP if truth and query share any trimmed, left-shifted allele, regardless of genotype. Genotype errors (FP.GT) become TPs at this tier.

**Local match** counts variants as TP if their reference spans fall within a fixed distance, measuring neither allele nor genotype accuracy.

**Phased genotype match** is the most stringent tier and is only partially implemented, since full phase comparison requires both callsets to be phased.

The derived counts follow mechanically from the GA4GH output columns:

$$\mathrm{TP}_{\mathrm{AM}} = \mathrm{TP} + \mathrm{FP.GT}, \quad \mathrm{FP}_{\mathrm{AM}} = \mathrm{FP} - \mathrm{FP.GT}, \quad \mathrm{FN}_{\mathrm{AM}} = \mathrm{FN} - \mathrm{FP.GT},$$
$$\mathrm{TP}_{\mathrm{LM}} = \mathrm{TP} + \mathrm{FP.GT} + \mathrm{FP.AL}, \quad \mathrm{FP}_{\mathrm{LM}} = \mathrm{FP} - \mathrm{FP.GT} - \mathrm{FP.AL}.$$

Two implementation choices matter in practice. **Partial credit mode** trims, left-shifts and decomposes all query calls into atomic SNVs and indels before comparison and accounts for each independently, which resolves MNP-versus-SNV representation differences at the cost of inflating variant counts. And **stratification happens after comparison, not before**, so that representation differences are resolved on the full callset and only then assigned to regions; a deletion counts toward a stratum if any part of it overlaps, while an insertion requires both flanking bases inside.

Of the comparison engines, `hap.py`'s built-in `xcmp` implements genotype matching, and RTG's `vcfeval` compares at the level of the haplotype sequences produced, using global optimization with heuristic pruning. GA4GH recommends `vcfeval` as the comparator because it finds the most partial matches; `hap.py --engine=vcfeval` runs it with GA4GH-compliant counting and stratification on top.

The effect of sample preparation on these numbers exceeds the effect of most algorithmic changes:

| Stratum | Type | PCR-free recall | PCR-positive recall | PCR-free precision | PCR-positive precision |
|---|---|---|---|---|---|
| All | SNV | 98.4% | 98.4% | 99.9% | 99.9% |
| All | indel | 97.1% | 85.8% | 99.3% | 97.6% |
| Homopolymers and tandem repeats | indel | 96.4% | 78.2% | 99.3% | 96.3% |
| GC > 85% | indel | 97.3% | 73.2% | 97.3% | 96.5% |
| AT dinucleotide TRs, 51-200 bp | indel | 28.0% | 12.0% | 64.0% | 39.0% |

In that last stratum, 86 of 114 truth indels are compound heterozygous and 89% lie outside the high-confidence region altogether, so the reported recall is computed over a small, unrepresentative remainder.

```bash
# GA4GH-compliant small-variant comparison with stratified output.
hap.py truth.v1.1.vcf.gz query.vcf.gz \
  -f HG002_v1.1_smvar_benchmark.bed \
  -r GRCh38.fa -o eval/hg002 \
  --engine=vcfeval --engine-vcfeval-template GRCh38.sdf \
  --stratification GRCh38-all-stratifications.tsv \
  --roc QUAL --write-counts --threads 16

# vcfeval directly, for a precision-recall curve over a score field.
rtg vcfeval -b truth.v1.1.vcf.gz -c query.vcf.gz \
  -e HG002_v1.1_smvar_benchmark.bed -t GRCh38.sdf \
  -o eval/vcfeval --vcf-score-field=GQ --ref-overlap --all-records
rtg rocplot eval/vcfeval/snp_roc.tsv.gz --png snp_roc.png
```

## Comparison semantics for structural variants

Structural variants have no canonical representation at all. Breakpoints are uncertain by tens to hundreds of bases, callers emit symbolic alleles (`<DEL>`) or resolved sequence inconsistently, a tandem duplication and an insertion of the duplicated sequence describe the same event, and a single VNTR locus produces a different allele in every sample. Truvari (English et al., 2022) therefore matches by similarity rather than by position.

A candidate pair must satisfy every one of: SVTYPE equality, reference distance within a bound, reciprocal overlap, size similarity, and sequence similarity (computed with `edlib` over the shared reference context, with insertion boundaries expanded by half the insertion length on each side before computing overlap). The three continuous metrics are averaged into a **TruScore** that ranks candidates; pairs are then accepted greedily in TruScore order with each call used at most once, so the matching is one-to-one by default.

| Parameter | `truvari bench` default | `truvari collapse` default |
|---|---|---|
| Sequence similarity | 70% | 95% |
| Size similarity | 70% | 95% |
| Reference distance | 500 bp | 500 bp |
| SVTYPE | must match | must be identical |
| Reciprocal overlap | 0% | 0% |

`truvari collapse` solves the adjacent problem of redundancy within a callset: it builds an all-against-all matrix within a chunk rather than a baseline-versus-query matrix, with `--hap` preventing calls with incompatible intra-sample genotypes from merging and `--chain` allowing transitive matching through an intermediate. The representative kept per merged set is chosen by first-encountered, highest quality, or highest minor allele count.

The measured consequences of these choices:

| Merge stringency | Recall vs GIAB | SVs per sample vs exact | Het/hom ratio | TP lost : redundancy removed |
|---|---|---|---|---|
| Exact (bcftools) | 93.7% | 27,187 (baseline) | 4.9 ± 0.9 | - |
| Strict (500 bp, 95%) | 93.7% | −1,520 | 3.2 ± 0.7 | 1 : 790 |
| Loose (1000 bp, 70%) | 93.6% | −2,851 | 2.3 ± 0.5 | 1 : 141 |

Relaxing the thresholds removes thousands of redundant records at the cost of a handful of true positives, and drives the heterozygous-to-homozygous ratio from an implausible 4.9 toward the expected value, which is the diagnostic that redundancy was the problem. Across tools on the same inter-sample merge, reductions relative to exact bcftools merging (347,158 SVs on GRCh38) were 41% for Truvari, 59.8% for Jasmine, 65.2% for naive merging and 77% for SURVIVOR, with mean allele frequency rising from 0.08 to 0.17 across that range: aggressive merging inflates apparent allele frequency by collapsing distinct alleles. At 9,056 tandem repeat loci where tools disagreed, Truvari over-merged at 47.4% of loci with 1.8 missing alleles per locus, against SURVIVOR's 99.3% and 7.1. Benchmarking against the CMRG SV set, Truvari lost 1 true positive of 201 (two heterozygous insertions in *RNF213*, 538 and 580 bp, 96.2% similar) while other tools lost 5 to 41.

Every one of these numbers is a function of the matching parameters. An SV benchmark reporting F1 without the parameter set is uninterpretable, and comparing F1 values computed under different parameters is meaningless. The honest presentation is a curve over sequence-similarity threshold, or at minimum the same parameters applied to every caller in the comparison.

```bash
truvari bench -b giab_sv_truth.vcf.gz -c calls.vcf.gz \
  --includebed Tier1.bed -f GRCh38.fa -o bench/ \
  --pctseq 0.70 --pctsize 0.70 --refdist 500 --sizemin 50

# Sensitivity of the result to the matching stringency.
for S in 0.0 0.5 0.7 0.9; do
  truvari bench -b giab_sv_truth.vcf.gz -c calls.vcf.gz \
    --includebed Tier1.bed -f GRCh38.fa -o "bench_seq${S}/" \
    --pctseq "$S" --pctsize 0.70 --refdist 500 --sizemin 50
done

# Within-callset redundancy before any cross-sample comparison.
truvari collapse -i merged.vcf.gz -o collapsed.vcf.gz \
  -c removed.vcf.gz -f GRCh38.fa --pctseq 0.95 --pctsize 0.95 --keep common
```

## Difficult regions

Four region classes account for most of the residual error, each for a different reason.

**Segmental duplications.** Paralogous sequence variants, fixed differences between duplicate copies, are indistinguishable from heterozygous variants when reads from both copies pile onto one. Mapping quality collapses, callers either filter everything (losing recall) or trust the pileup (producing paralogue-derived false positives). Where the reference itself has collapsed a duplication, the correct answer requires more copies than the reference contains, which no linear-coordinate caller can represent. Clinically consequential instances include *SMN1*/*SMN2*, *PMS2*/*PMS2CL*, *CYP21A2*/*CYP21A1P*, *HBA1*/*HBA2*, *STRC*/*STRCP1* and *GBA*/*GBAP1*; these are the core of the CMRG benchmark and the reason it exists.

**The MHC.** Haplotype divergence across the MHC on chromosome 6 greatly exceeds the genome average, so an alternative haplotype aligns to the reference haplotype poorly and in places not at all. Reads are lost, variants appear in dense clusters where the aligner has placed them approximately, and the called genotypes are a function of which reference haplotype was used. GIAB places the MHC in the "other difficult" category; accurate typing requires either assembly, a graph containing the haplotype, or a dedicated HLA typer, and the first two are treated in (Ch. 30) and (Ch. 36).

**Centromeres and satellite arrays.** Present in CHM13 and in T2T assemblies, absent from GRCh38, and composed of higher-order repeat units that are near-identical across megabases. A read from a satellite array has thousands of plausible placements. These regions now have truth values in the Q100 benchmark and remain the lowest-confidence part of it.

**Tandem repeats and homopolymers.** Numerically the largest contributor, for the reasons given in (Ch. 44): error modes of the sequencing chemistry and basecaller coincide exactly with the variant class, and representational ambiguity defeats positional comparison.

## Reference bias and what a graph removes

Reference bias is the systematic preference of an alignment-based pipeline for the allele present in the reference. The mechanism is mechanical: a read carrying a non-reference allele accumulates mismatch or gap penalties against the reference, so it may align with a lower score, be assigned a lower mapping quality, be clipped, or be placed elsewhere. The effect scales with the edit distance the allele induces, so it is small for SNVs and large for indels, growing with indel length.

Two measurements quantify it. **Allelic balance at heterozygous sites**, the fraction of reads supporting the alternate allele, should be 0.5 and is systematically below it; stratifying by allele length gives the bias-versus-length curve, which is the informative form. **Simulated-read round trips** mapping reads generated from each haplotype separately and measuring differential mapping rate isolate the alignment contribution from the calling contribution.

```python
"""Reference-bias curve: alternate-allele fraction at heterozygous sites as a
function of allele length change, read from a BAM and a phased truth VCF."""

from collections import defaultdict
import numpy as np
import pysam


def allelic_balance_by_length(bam_path, vcf_path, reference, min_mapq=20,
                              min_baseq=20, region=None):
    """Return {length_change: (mean alt fraction, n sites)} over het SNVs and
    indels. Length change is len(alt) - len(ref), so 0 is an SNV."""
    bam = pysam.AlignmentFile(bam_path, reference_filename=reference)
    vcf = pysam.VariantFile(vcf_path)
    buckets = defaultdict(list)

    for rec in vcf.fetch(*(region or ())):
        if len(rec.alts or ()) != 1:
            continue
        gt = rec.samples[0].get("GT")
        if gt is None or set(gt) != {0, 1}:
            continue
        ref, alt = rec.ref, rec.alts[0]
        n_ref = n_alt = 0
        for col in bam.pileup(rec.chrom, rec.start, rec.start + 1,
                              truncate=True, min_mapping_quality=min_mapq,
                              min_base_quality=min_baseq,
                              ignore_overlaps=False, stepper="samtools"):
            for read in col.pileups:
                if read.is_del or read.is_refskip:
                    continue
                q = read.alignment.query_sequence
                i = read.query_position
                if i is None:
                    continue
                span = max(len(ref), len(alt))
                obs = q[i:i + span]
                if obs.startswith(alt):
                    n_alt += 1
                elif obs.startswith(ref):
                    n_ref += 1
        if n_ref + n_alt >= 10:
            buckets[len(alt) - len(ref)].append(n_alt / (n_ref + n_alt))

    return {k: (float(np.mean(v)), len(v)) for k, v in sorted(buckets.items())}
```

A pangenome graph attacks the mechanism rather than the symptom: if the alternate allele is a node in the graph, a read carrying it has an exact path and pays no penalty, so the asymmetry disappears for every variant the graph contains. Mapping short reads to the HPRC draft pangenome rather than to GRCh38 reduced small-variant discovery errors and increased per-haplotype structural variant detection (Liao et al., 2023). The percentages attached to that result in secondary sources vary, and they depend on the caller, the variant class and the evaluation region, so any particular figure requires the primary source and its conditions.

The quantitative anchor that can be verified comes from a controlled comparison of four alignment targets on GIAB samples (Vaddadi et al., Genome Research, 2026). For HG002, small-variant F1 was 99.62% with BWA-MEM on GRCh38, 99.72% with vg Giraffe on the HPRC graph, 99.75% on a personalized pangenome graph and 99.77% on an imputed personalized diploid reference, corresponding to error reductions of 38.73% (versus linear), 14.97% (versus the graph) and 6.05% (versus the personalized graph). Across HG001-HG005 the imputed personalized reference gave 35.5-41.9% fewer errors than BWA-MEM on GRCh38 and 6.1-15.0% fewer than pangenome approaches. Allelic balance at heterozygous sites was most even for the personalized reference and most skewed for BWA-MEM on the linear reference, with the divergence growing for longer indels. That comparison is reported as a curve over allele length rather than as a scalar, which is the correct form: a single "reference bias reduction factor" is undefined without a stated allele-length stratum, and published figures of that kind should be traced to one.

Graphs do not eliminate reference bias, they relocate it. A graph is biased toward the haplotypes it contains, so variation absent from the panel of assemblies used to build it is still penalized, and a sample from an ancestry under-represented in the graph gains little. Graph construction parameters that control complexity (Ch. 34) directly determine which alleles are present and therefore where residual bias sits. Projection of graph-space calls back to linear coordinates reintroduces representational ambiguity at exactly the loci the graph was meant to fix.

## Benchmarking as practice

Four disciplines separate a usable evaluation from a marketing number.

**Do not tune on the benchmark.** A caller whose filters, thresholds or training data were selected using HG002 cannot be evaluated on HG002. Deep learning callers are trained on GIAB genomes by construction (Ch. 39), so cross-sample and cross-technology holdout is mandatory and the holdout must exclude the trio relatives of training samples. The general treatment of leakage and split design is (Ch. 14).

**Report stratified, not aggregate.** A single genome-wide F1 compresses a two-order-of-magnitude accuracy range into one number dominated by easy sequence. The minimum reportable unit is per-stratum precision and recall for SNVs and indels separately, with the stratification version named.

**Pin the comparison.** Truth set version, region BED, comparison engine, engine parameters and normalization steps all belong in the methods, because all of them change the result. Re-running an old comparison against a new truth set changes every number in it, which is why the migration from v4.2.1 to the Q100 benchmark will reduce apparent accuracy for every caller: the added 15.3% of the genome is the hard part.

**Use orthogonal evidence where no truth set reaches.** Mendelian inconsistency rate in a trio, transmission concordance, and $k$-mer-based consistency with an assembly of the same sample, as Merqury measures it (Ch. 32), are reference-free and apply in regions where no benchmark exists. They measure self-consistency rather than correctness and are systematically optimistic about shared errors, but a caller failing them is failing regardless of its F1.

The structural limit is that truth sets exist for seven genomes from three ancestral backgrounds, all sequenced deeply by every available technology, and the regions where benchmarks are weakest are the regions where clinical interpretation most often turns on the answer. Precision and recall on HG002 do not transfer to a diagnostic laboratory's sample population, and treating them as if they did is the most common misuse of these resources.
