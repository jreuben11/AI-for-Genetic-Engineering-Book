# Chapter 40 - Long-Read Variant Calling

- [What breaks when reads get longer and worse](#what-breaks-when-reads-get-longer-and-worse)
- [PEPPER-Margin-DeepVariant](#pepper-margin-deepvariant)
  - [Reported accuracy](#reported-accuracy)
  - [Where it fails](#where-it-fails)
- [Phasing-aware calling as a statistical device](#phasing-aware-calling-as-a-statistical-device)
- [Chemistry and basecaller as part of the model identity](#chemistry-and-basecaller-as-part-of-the-model-identity)
- [Simplex versus duplex](#simplex-versus-duplex)
- [Dorado smallvar: the vendor ships the caller](#dorado-smallvar-the-vendor-ships-the-caller)
- [The residual problem](#the-residual-problem)

## What breaks when reads get longer and worse

Long reads change two things at once. They map unambiguously in segmental duplications and low-mappability regions where short reads cannot be placed, and they span enough heterozygous sites to be assigned to a haplotype directly from the data rather than from a population reference panel. Against that, nanopore reads carry base error rates one to two orders of magnitude above Illumina's, and the errors are systematic rather than random.

The systematic part is what matters. A nanopore read is base-called from the ionic current produced as a sliding window of five or six bases passes the pore, so the signal is a function of a k-mer rather than a base. In a homopolymer run longer than the window, successive translocation steps produce nearly identical current and the number of steps is poorly determined. Every read through the same homopolymer makes a correlated error, so coverage does not average it away; the per-site likelihood of Ch. 38 becomes more confident in the wrong answer as depth increases. PacBio HiFi inverts the structure: circular consensus sequencing reads the same molecule repeatedly, errors between passes are close to independent, and the consensus removes most of them, leaving a residue concentrated in homopolymers. HiFi reads reach roughly 99.8% accuracy at 15-20 kb; ONT quotes 99.75% (Q26) raw read accuracy for its latest Dorado v5 models on R10.4.1, with Kim et al. (2024) reporting above 99% single-read accuracy for that chemistry.

The immediate engineering consequence is that DeepVariant's candidate generator (Ch. 39) stops working on nanopore data. Its heuristic (two supporting reads, allele fraction $\geq 0.12$) was calibrated for a 0.1% error process; at 5% error it proposes so many candidates per genome that classifying them with an Inception-scale network is computationally intractable. Solving this is the reason PEPPER exists.

## PEPPER-Margin-DeepVariant

Shafin et al. (2021) replace the heuristic candidate generator with a learned one, insert phasing between the two, and keep DeepVariant as the final genotyper. The pipeline has five stages.

**1. PEPPER-SNP.** Reads aligned to the reference are summarized per position into base-level statistics, split by nucleotide and strand; insertions are deliberately *not* encoded at this stage. A gated recurrent unit RNN consumes the summary and emits, per position, the likelihood of the two most likely bases. Every read-reference base mismatch is scored against those likelihoods, and mismatches above a threshold become candidate SNVs. This module is tuned for high precision, and indels are excluded from its output entirely, because the SNVs are about to be used for phasing and a wrong phase assignment is more costly than a missed candidate.

**2. Margin.** A hidden Markov model phases the SNVs and haplotags the reads. Read substrings around each allelic site are aligned to the alleles to give emission likelihoods; the HMM's state space is (genotype, read bipartition) at each variant site, with transitions enforcing a consistent partition between adjacent sites. Forward-backward followed by marginalization over the posterior yields the most likely diplotype per site. Each read is then assigned to the haplotype that maximizes its likelihood, or tagged "not haplotagged" if it spans no variant or is equally likely under both. The genome is processed in 120 kb chunks with 20 kb overlap, phased independently, and stitched using the haplotype assignments of reads shared across the boundary, which is what makes the step parallel.

**3. PEPPER-HP.** The haplotagged alignment is summarized once per haplotype: haplotype 1's statistics are built from reads tagged HP-1 *plus* the untagged reads, and symmetrically for haplotype 2. Insertions are encoded here. A second GRU RNN predicts two bases per genomic position, one per haplotype, so that allele likelihoods become haplotype-specific. SNV, insertion and deletion candidates from the read alignments are then ranked by these likelihoods, and this module is tuned for high sensitivity and low precision, the opposite of PEPPER-SNP. PEPPER-HP is used only for nanopore; HiFi reads are accurate enough that DeepVariant's own heuristic candidate generator suffices.

**4. DeepVariant.** A `VcfCandidateImporter` replaces the `make_examples` candidate logic, so DeepVariant genotypes exactly the candidates PEPPER-HP proposed. Reads in the pileup tensor are sorted by haplotype tag, and the model is trained specifically for ONT data. The division of labour is the point: a small, fast RNN scans the whole genome, and a large, slow CNN sees only a tractable candidate set.

**5. Margin, again.** The DeepVariant output is re-phased, with phase sets broken where there is no read linkage between adjacent sites, where the binomial p-value for the read bipartition at a site is implausible, or where read assignments across adjacent variants are highly discordant.

### Reported accuracy

On 90x ONT HG003 and HG004:

| Caller | SNP F1 (HG003 / HG004) | Indel F1 (HG003 / HG004) |
|---|---|---|
| PEPPER-Margin-DeepVariant | 0.9969 / 0.9977 | 0.7257 / 0.7128 |
| Medaka | 0.9926 / 0.9933 | 0.7089 / 0.7128 |
| Clair | 0.9861 / 0.9860 | 0.5352 / 0.5260 |
| Longshot (SNV only) | 0.9775 / 0.9776 | - |

Across six GIAB samples (HG001, HG003-HG007) on both GRCh37 and GRCh38, SNP F1 stayed at or above 0.995 and indel F1 at or above 0.709. Comparing platforms at matched inputs (35x Illumina, 35x HiFi, 90x ONT basecalled with Guppy 4.2.2) on the GIAB v4.2.1 benchmark, which deliberately includes difficult-to-map regions, both long-read platforms beat short-read DeepVariant on SNPs (HiFi HG003 SNP F1 0.9990, ONT 0.9969, Illumina 0.9963), while ONT indel F1 (0.7257) remained far below both HiFi (0.9945) and Illumina. That 25-point indel gap is almost entirely homopolymer indels, and it is the defining limitation of nanopore small-variant calling.

For HiFi, the same pipeline is primarily a speed result: at 35x HG003, PEPPER-Margin-DeepVariant matched the then-standard DeepVariant-WhatsHap-DeepVariant pipeline (SNP F1 0.9990 vs 0.9990, indel F1 0.9944 vs 0.9942) while running 3x faster and 1.4x cheaper (5h55m / \$26.99 against 15h11m / \$36.24 on the quoted Google Cloud instances).

Phasing contiguity is the collateral benefit: across six samples, between 85% and 92% of annotated GENCODE genes were spanned by a single phase block, with phase errors in fewer than 1.5% of genes.

### Where it fails

Error propagation through the pipeline is one-directional. A variant PEPPER-SNP misses is unavailable for phasing; a region phased wrongly presents DeepVariant with a haplotype-sorted pileup that is actively misleading; a candidate PEPPER-HP does not propose is never genotyped. Each module is tuned at a fixed operating point, and the tuning is chemistry-specific. The pipeline also requires roughly 40x nanopore coverage before indel F1 stabilizes, which is double what short-read calling needs, and PEPPER's own authors report the SNP advantage over Medaka and Clair holding only above 30x.

## Phasing-aware calling as a statistical device

Why haplotype partitioning helps is worth stating precisely, because it is the single largest accuracy lever in long-read calling and it is often described only as "using more information".

Consider a site where a fraction of reads carry a non-reference base. Two hypotheses compete. Under a true heterozygous variant, the alternate allele lies on exactly one of the two haplotypes, so reads from haplotype 1 should be nearly all alternate and reads from haplotype 2 nearly all reference, up to the base error rate. Under a systematic sequencing error, the wrong base appears at a similar rate on reads from *both* haplotypes, because the error is a property of the sequence context, which both haplotypes share. Unphased, the two hypotheses predict the same marginal allele fraction near 0.5 and are nearly indistinguishable. Phased, they predict completely different partitioned counts, and the likelihood ratio is large even at modest depth.

```python
import jax.numpy as jnp
from jax.scipy.special import gammaln

def log_binom_pmf(k, n, p):
    p = jnp.clip(p, 1e-9, 1 - 1e-9)
    return (gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
            + k * jnp.log(p) + (n - k) * jnp.log1p(-p))

def phased_evidence(alt1, n1, alt2, n2, err=0.05):
    """log10 likelihood ratio, true het vs. context-driven systematic error.

    alt1/n1, alt2/n2 : alternate and total read counts on each haplotype.
    err              : per-base error rate of the platform.

    H_het : alt is fixed on one haplotype (either one), absent on the other.
    H_err : the same wrong base arises at rate f on both haplotypes, with f
            estimated by pooled maximum likelihood.
    """
    het_a = (log_binom_pmf(alt1, n1, 1.0 - err)
             + log_binom_pmf(alt2, n2, err))
    het_b = (log_binom_pmf(alt1, n1, err)
             + log_binom_pmf(alt2, n2, 1.0 - err))
    l_het = jnp.logaddexp(het_a, het_b) - jnp.log(2.0)

    f = (alt1 + alt2) / jnp.maximum(n1 + n2, 1)
    l_err = log_binom_pmf(alt1, n1, f) + log_binom_pmf(alt2, n2, f)
    return (l_het - l_err) / jnp.log(10.0)

# 30x, perfectly partitioned: overwhelming support for a real het
phased_evidence(jnp.array(15.), jnp.array(15.), jnp.array(0.), jnp.array(15.))
# 30x, alt spread evenly across both haplotypes: support for an artifact
phased_evidence(jnp.array(7.), jnp.array(15.), jnp.array(8.), jnp.array(15.))
```

The ratio is also what makes phasing useful for *somatic* calling at low allele fraction (Ch. 43): a true subclonal mutation descends from one ancestral haplotype, an error does not, and ClairS turns this into an explicit post-processing filter.

The circularity (phasing needs variants, variants benefit from phasing) is resolved by iteration in every production pipeline: call cheaply and precisely, phase, then recall with haplotagged reads. The cost is that regions containing no nearby heterozygous site cannot be phased at all, so models must be trained on both phased and unphased examples to degrade gracefully. Clair3 does this explicitly, generating two training examples per variant.

Three phasers are in use; Ch. 46 is canonical for phasing itself, and what follows concerns only its use inside a caller. WhatsHap (Patterson et al., 2015) is the reference implementation and the slowest. Margin is the chunked, parallel HMM described above. LongPhase runs roughly 15x faster than WhatsHap while producing phase blocks of similar or greater length on human samples, which is why ClairS adopted it as the default.

## Chemistry and basecaller as part of the model identity

Because nanopore errors are a deterministic function of the pore chemistry and the basecalling network, a variant-calling model is valid only for the (chemistry, basecaller, model tier) triple it was trained on. R9.4.1 to R10.4.1 was not an incremental improvement: the dual-reader pore head substantially reduced homopolymer error, and models trained on R9.4.1 data underperform badly on R10.4.1 and vice versa. The hybrid study in Ch. 41 found that an ONT-Illumina joint model showed a synergistic gain for indels only with R10.4.1, and attributed the absence of the effect on R9.4.1 to error rate alone.

Basecaller version matters almost as much, because the signal-to-sequence network is itself the error model (Ch. 25). Clair3's authors benchmarked Guppy 4 and Guppy 5 separately precisely because read accuracy differs by roughly 1.8% between them, and the ranking of callers changes. This is why Clair3's ONT models are distributed through ONT's Rerio repository under names encoding the full triple (`r1041_e82_400bps_sup_v500`), and why `dorado smallvar` selects its model automatically from the basecaller model names recorded in the BAM's `@RG` headers rather than asking the user.

The operational rule follows: pin the basecaller version and model tier, record them in the read groups, and treat a basecaller upgrade as invalidating every downstream model until the matching variant model exists. Re-basecalling archived POD5 with a newer model is the standard way to improve an old dataset, and it changes the variant calls.

## Simplex versus duplex

Kit 14 chemistry introduced duplex basecalling: when the complementary strand of a double-stranded molecule passes through the same pore immediately after the template strand, the two reads are paired and combined into a single consensus read whose error rate is substantially below simplex's, since the two strands' errors are largely independent. ONT's current public accuracy material quotes no duplex figure at all, which is itself informative about where the technology has gone.

Three practical facts govern its use.

**The yield cost is severe.** Only a fraction of molecules produce a duplex pair, so achieving a target duplex coverage requires several times the flow-cell output of the equivalent simplex coverage. For small-variant calling, where the question is whether the extra per-read accuracy buys more than the extra depth would, simplex at higher coverage usually wins.

**Duplex parent reads must be excluded.** Dorado's duplex output contains three categories: simplex reads, duplex consensus reads, and the "duplex parent" reads from which a consensus was formed. Aligning the parents alongside their consensus counts the same molecule two or three times, inflating the apparent allele fraction and biasing every downstream likelihood. The correct procedure is to retain simplex and duplex reads and drop the parents, which Dorado's duplex command annotates for exactly this purpose and which the hybrid-calling pipeline in Ch. 41 implements with a samtools filter.

**It is no longer the recommended route to accurate small variants.** With simplex SUP models reaching 99.75% (Q26), ONT's current guidance positions duplex basecalling as a tool for hemi-methylation investigation (where reading both strands of the same molecule is the point) rather than as the accuracy path, and `dorado smallvar` does not support duplex models at all. The accuracy gap that duplex was introduced to close has largely been closed by basecalling instead.

## Dorado smallvar: the vendor ships the caller

Variant calling has been folded into the basecaller toolchain. `dorado smallvar` calls diploid small variants for a sample aligned to a haploid reference, as distinct from `dorado polish`, which targets draft assemblies. Its properties, from the current documentation:

- Input is a BAM aligned with `dorado aligner`, coordinate-sorted and indexed, with read groups carrying basecaller model names; a single read group can be selected with `--RG`.
- The variant model is auto-selected from those model names, under names of the form `..._smallvar@v1.0`. The documented supported basecaller models are the R10.4.1 400 bps hac models at v5.2.0 and v6.0.0. Duplex models are not supported.
- Output with `-o <dir>` is a compressed, indexed `variants.vcf.gz` plus a `processed_regions.bed`; `--gvcf` emits all positions. Phased VCF output is not yet produced.
- GPU execution is recommended; CPU-only runs are possible.
- The documentation makes no accuracy claims, and warns that results obtained with `--model-override` are not guaranteed.

The significance is organizational rather than algorithmic. The chemistry/basecaller/caller version-matching problem described above was previously the user's to solve, across three independently versioned projects (Medaka, then Clair3, then PEPPER as ONT's successive recommendations). Shipping the caller with the basecaller collapses it into one tool whose model selection is driven by metadata the basecaller itself wrote. The absence of published benchmarks and of phased output means Clair3 and PEPPER-Margin-DeepVariant remain the comparators of record.

```bash
# PEPPER-Margin-DeepVariant, ONT R10.4.1
docker run -v "$PWD":/data kishwars/pepper_deepvariant:r0.8 \
  run_pepper_margin_deepvariant call_variant \
    -b /data/HG002.ont.bam \
    -f /data/GRCh38.fa \
    -o /data/pmdv_out \
    -p HG002 \
    -t 32 \
    --ont_r10_q20 \
    --phased_output

# PacBio HiFi: same pipeline, PEPPER-HP is skipped internally
docker run -v "$PWD":/data kishwars/pepper_deepvariant:r0.8 \
  run_pepper_margin_deepvariant call_variant \
    -b /data/HG002.hifi.bam -f /data/GRCh38.fa -o /data/pmdv_hifi \
    -p HG002 -t 32 --hifi --phased_output

# Dorado: align, then call, with the variant model chosen from @RG
dorado aligner GRCh38.fa HG002.basecalls.bam \
  | samtools sort -@8 -o HG002.aln.bam
samtools index HG002.aln.bam
dorado smallvar HG002.aln.bam GRCh38.fa -o smallvar_out --gvcf

# Duplex basecalling, keeping simplex + duplex and dropping duplex parents.
# dx:i:0 = simplex, 1 = duplex, -1 = duplex parent.
dorado duplex dna_r10.4.1_e8.2_400bps_sup@v5.2.0 pod5/ > HG002.duplex.bam
samtools view -h -e '[dx] != -1' HG002.duplex.bam -o HG002.nodup_parent.bam

# Phasing a called VCF with LongPhase (fast) or WhatsHap (reference)
longphase phase -s HG002.clair3.vcf.gz -b HG002.ont.bam \
  -r GRCh38.fa -t 16 --ont -o HG002.phased
whatshap haplotag --output-threads 8 --reference GRCh38.fa \
  HG002.phased.vcf.gz HG002.ont.bam -o HG002.haplotagged.bam
```

## The residual problem

Nanopore SNV calling is solved to a level that exceeds short reads on the same benchmark, including in regions short reads cannot address. Nanopore indel calling is not, and the deficit is structural rather than algorithmic: the information required to count the length of a long homopolymer is weakly present in the raw signal, so no amount of downstream modelling recovers it. The mitigations in use are all indirect. Chemistry changes the signal (R10.4.1's dual reader). Basecalling changes the inference from signal to sequence, and has delivered most of the recent gains. Duplex and HiFi change the molecule-level redundancy. Hybrid designs (Ch. 41) change the problem by adding a technology whose indel errors are uncorrelated with nanopore's, which is why a shallow Illumina layer buys more indel accuracy than deeper nanopore coverage does.
