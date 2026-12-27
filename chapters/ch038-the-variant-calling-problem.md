# Chapter 38 - The Variant Calling Problem

- [Calling as inference, not as counting](#calling-as-inference-not-as-counting)
- [The per-site genotype likelihood model](#the-per-site-genotype-likelihood-model)
  - [Where this model fails](#where-this-model-fails)
- [Local de novo reassembly in HaplotypeCaller](#local-de-novo-reassembly-in-haplotypecaller)
  - [Failure modes of reassembly](#failure-modes-of-reassembly)
- [The pair hidden Markov model](#the-pair-hidden-markov-model)
  - [From haplotype likelihoods to genotype likelihoods](#from-haplotype-likelihoods-to-genotype-likelihoods)
  - [Site-level filtering](#site-level-filtering)
- [GVCFs and joint calling](#gvcfs-and-joint-calling)
  - [Where joint calling breaks](#where-joint-calling-breaks)
- [The practitioner's command lines](#the-practitioners-command-lines)
- [The limit of hand-built likelihoods](#the-limit-of-hand-built-likelihoods)

## Calling as inference, not as counting

A variant caller receives reads aligned to a reference genome and must report, for every position, which alleles the sample carries. An *allele* is a specific sequence at a locus; a *genotype* is the unordered multiset of alleles on the sample's chromosome copies (two, for a diploid autosome); a *haplotype* is the sequence of a contiguous stretch of one chromosome copy. The reads are an indirect, noisy, and spatially correlated observation of two haplotypes, and the calling problem is the posterior inference

$$P(G \mid D) \propto P(D \mid G)\,P(G)$$

over genotypes $G$ given read data $D$. Everything that distinguishes callers from one another is a choice about how to factorize $P(D \mid G)$ and what to condition it on.

Naive counting fails immediately. At 30x coverage a heterozygous site carries roughly 15 alternate observations, but so does a homozygous-reference site covered by 30 reads at a position with a 50% systematic sequencing artifact, and so does a position whose reads are mismapped from a paralogue. The quantity that must be estimated is not the alternate allele fraction but the probability that the observed read set arose from each candidate genotype, with the error process modelled explicitly.

The canonical germline pipeline decomposes into five stages: candidate generation (where in the genome to spend compute), likelihood computation ($P(D \mid G)$ for each candidate), genotype assignment (combining likelihood with a prior), site-level filtering (removing systematic errors that the per-site model cannot see), and joint genotyping across a cohort. Each stage has its own failure modes, and errors made early are rarely recoverable later.

## The per-site genotype likelihood model

The model that underpins samtools/bcftools, GATK's original UnifiedGenotyper, and the "allele counting" fallback inside most modern callers treats each read's base call as an independent Bernoulli observation. For a site with observed alleles $\mathcal{A} = \{a_1, \dots, a_k\}$ ($a_1$ the reference), reads $i = 1 \dots n$ contributing base call $b_i$ with phred quality $Q_i$, the per-read error probability is $\varepsilon_i = 10^{-Q_i/10}$ and the emission probability of a read given a single haplotype allele $a$ is

$$P(b_i \mid a) = \begin{cases} 1 - \varepsilon_i & b_i = a \\ \varepsilon_i / 3 & b_i \neq a. \end{cases}$$

For diploid genotype $G = (a_j, a_l)$, each read is drawn from one of the two haplotypes with equal probability, so

$$P(D \mid G) = \prod_{i=1}^{n} \tfrac{1}{2}\left[P(b_i \mid a_j) + P(b_i \mid a_l)\right].$$

The factor of $\tfrac{1}{2}$ and the sum encode the sampling of a chromosome copy per read. This expression is the heart of the model: it is linear in the number of reads, has no free parameters beyond the base qualities, and is wrong in a specific and consequential way discussed below.

The prior is parameterized by the population heterozygosity $\theta$ (GATK default $10^{-3}$ for SNPs, $1.25 \times 10^{-4}$ for indels), giving $P(\text{het}) = \theta$, $P(\text{hom-alt}) = \theta/2$, and $P(\text{hom-ref}) = 1 - \tfrac{3}{2}\theta$ for a biallelic site. The VCF reports the result in three derived fields:

- **PL**: phred-scaled, normalized genotype likelihoods, $\mathrm{PL}_g = -10\log_{10} P(D \mid G_g) + 10\log_{10}\max_h P(D\mid G_h)$, so the most likely genotype has $\mathrm{PL} = 0$. Capped at 99.
- **GQ**: the PL of the second-most-likely genotype, which is the phred-scaled probability that the called genotype is wrong.
- **QUAL**: $-10\log_{10} P(G = \text{hom-ref} \mid D)$, the probability that the site is not variant at all. QUAL and GQ answer different questions and routinely disagree.

Genotype likelihoods are ordered in VCF by index $\binom{j+1}{2} + i$ for genotype $(a_i, a_j)$ with $i \le j$, so a $k$-allele site carries $k(k+1)/2$ values. The following computes them exactly.

```python
import jax.numpy as jnp

def genotype_log10_likelihoods(bases, quals, alleles):
    """Diploid GL vector in VCF order for one biallelic-or-multiallelic site.

    bases   : (n,)  int32, observed allele index per read (-1 = other/none)
    quals   : (n,)  float32 phred base qualities
    alleles : (k,)  int32 allele indices present at the site, alleles[0] = ref
    returns : (k*(k+1)//2,) float32 log10 P(D | G), VCF genotype order
    """
    eps = jnp.power(10.0, -quals / 10.0)                     # (n,)
    match = bases[:, None] == alleles[None, :]               # (n, k)
    p = jnp.where(match, 1.0 - eps[:, None], eps[:, None] / 3.0)

    k = alleles.shape[0]
    order = [(i, j) for j in range(k) for i in range(j + 1)]  # VCF ordering
    gl = [jnp.sum(jnp.log10(0.5 * (p[:, i] + p[:, j]))) for i, j in order]
    return jnp.stack(gl)

def pls_from_gl(gl):
    pl = -10.0 * (gl - jnp.max(gl))
    return jnp.clip(jnp.round(pl), 0.0, 99.0).astype(jnp.int32)

# 30x site, 14 reads carrying ALT at Q30, 16 carrying REF at Q30
bases = jnp.concatenate([jnp.zeros(16, jnp.int32), jnp.ones(14, jnp.int32)])
quals = jnp.full(30, 30.0)
pl = pls_from_gl(genotype_log10_likelihoods(bases, quals, jnp.array([0, 1])))
# -> [99, 0, 99]: 0/1 called with GQ 99
```

### Where this model fails

**The independence assumption is false.** Errors in next-generation sequencing are correlated across reads through the instrument, the library preparation, and above all the local reference sequence: homopolymers, dinucleotide repeats, and GGC motifs produce the same wrong base in many reads at once. Because the likelihood multiplies $n$ independent terms, a 1% correlated artifact at 30x yields a likelihood ratio that grows exponentially in coverage and the caller becomes *more* confident in a false genotype as coverage increases. This is the single most important defect of the hand-built model, and the reason GATK bolts a site-level filter onto the back of it rather than trusting QUAL.

**Base qualities are miscalibrated.** Instrument-reported qualities are systematically optimistic and depend on cycle, dinucleotide context, and read group. Base quality score recalibration (BQSR) fits an empirical table of observed mismatch rate against (read group, reported quality, cycle, context), excluding known variant sites, and overwrites the qualities. BQSR improves calibration but cannot fix correlated errors, since it adjusts marginal rates only.

**There is no indel likelihood here at all.** $P(b_i \mid a)$ is defined over single bases. An indel's evidence lives in the *alignment*, which the aligner chose independently per read, without knowing the other reads. Near a true insertion, a read-by-read aligner distributes the event across several nearby positions and sometimes converts it into clustered mismatches. No per-position model can recover from that.

**Reference bias.** Reads carrying a long non-reference allele align worse, or not at all, so the alternate allele is undercounted at exactly the sites where the alternate is most interesting.

## Local de novo reassembly in HaplotypeCaller

GATK's HaplotypeCaller addresses the alignment problem by discarding the aligner's per-read alignment in difficult regions and re-deriving it from a local assembly. The pipeline is:

**1. Active region determination.** A cheap per-locus activity score is computed from a simplified pileup likelihood: the probability that the locus is non-reference under the independent-error model, with a flat prior. The score is convolved with a Gaussian kernel (default standard deviation 17 bp) and thresholded, producing intervals of putative activity. Each interval is padded (100 bp by default) and capped in length (300 bp by default); the padded interval is the *assembly region*.

**2. Local assembly.** Reads overlapping the region are assembled into a De Bruijn graph over $k$-mers, with $k$ tried in increasing order (10 then 25 by default). A graph containing a cycle at the current $k$ is rejected and the next $k$ attempted; if all fail, the region falls back to the reference haplotype only. Low-weight edges are pruned (default: edges supported by fewer than two reads), dangling heads and tails are recovered by merging back to the reference path, and the graph is traversed to enumerate the highest-weight paths, capped at 128 haplotypes.

**3. Haplotype-to-reference alignment.** Each assembled haplotype is aligned to the reference window with Smith-Waterman using affine gap penalties tuned to prefer left-aligned, minimal-representation indels. The alignment yields the variant events that haplotype carries. Candidate alleles therefore come from assembly consensus, not from per-read mismatches, which is why HaplotypeCaller resolves clustered SNPs plus an indel into a single coherent haplotype where a position-wise caller reports a cloud of low-quality calls.

**4. Read-haplotype likelihoods.** Every read is realigned to every candidate haplotype with the pair hidden Markov model described below, giving the matrix $P(r_i \mid H_h)$.

**5. Genotyping.** Haplotype likelihoods are marginalized to allele likelihoods and the diploid genotype is assigned.

### Failure modes of reassembly

Assembly inherits the limits of De Bruijn graphs. In a tandem repeat whose unit is shorter than $k$, the graph collapses and the true copy number is unrecoverable; raising $k$ past the repeat unit requires reads long enough to span it, which short reads are not. In segmental duplications, reads from the paralogue enter the region and the assembler happily produces a haplotype that exists in neither chromosome copy. The 128-haplotype cap truncates genuinely polyallelic regions such as HLA. Events larger than the assembly region are invisible by construction, which is why HaplotypeCaller's effective indel ceiling is a few tens of base pairs rather than the hundreds that reads could in principle support. Finally, region boundaries are determined before assembly, so an event straddling a boundary is split and may be called twice, inconsistently.

## The pair hidden Markov model

The read-haplotype likelihood $P(r \mid H)$ is computed by marginalizing over all gapped alignments of the read to the haplotype. The model has three states: match/mismatch ($M$), insertion in the read ($I$), and deletion in the read ($D$). Emission in $M$ at read position $i$ against haplotype position $j$ is

$$\lambda_{ij} = \begin{cases} 1 - q_i & r_i = h_j \\ q_i/3 & r_i \neq h_j \end{cases}, \qquad q_i = 10^{-Q_i/10}.$$

Transitions out of $M$ use per-base insertion and deletion qualities $\iota_i = 10^{-Q^{\text{ins}}_i/10}$ and $\delta_i = 10^{-Q^{\text{del}}_i/10}$ (the `BI`/`BD` tags written by BQSR, or a flat default of Q45); gap continuation uses a fixed penalty, default Q10, so $\epsilon = 0.1$. The forward recurrences are

$$M_{ij} = \lambda_{ij}\left[(1 - \iota_{i-1} - \delta_{i-1})\,M_{i-1,j-1} + (1-\epsilon)\,I_{i-1,j-1} + (1-\epsilon)\,D_{i-1,j-1}\right]$$
$$I_{ij} = \iota_{i-1} M_{i-1,j} + \epsilon\, I_{i-1,j}$$
$$D_{ij} = \delta_{i-1} M_{i,j-1} + \epsilon\, D_{i,j-1}$$

with a free start ($D_{0j} = 1/n$ for all haplotype positions $j$, so the read may begin anywhere) and a free end,

$$P(r \mid H) = \sum_{j=1}^{n}\left(M_{mj} + I_{mj}\right).$$

The $D$ recurrence depends on $M$ in the *same* row, so the inner loop over $j$ is sequential; the $M$ and $I$ recurrences depend only on the previous row and vectorize across $j$. This structure is why production implementations are hand-written SIMD (AVX2/AVX-512 in GATK's `VectorLoglessPairHMM`, via the Intel Genomics Kernel Library) or hardware (the pair-HMM engine is the main fixed-function block in Illumina's DRAGEN FPGA). The pair-HMM historically consumed the majority of HaplotypeCaller wall time; its cost is $O(mn)$ per read-haplotype pair and $O(R \cdot H \cdot m \cdot n)$ per assembly region, with $H$ up to 128.

```python
import jax, jax.numpy as jnp
from jax import lax

def pair_hmm_log10(read, quals, ins_q, del_q, hap, gcp=10.0):
    """log10 P(read | haplotype) under the GATK pair-HMM, with row rescaling.

    read, hap : (m,), (n,) int32 base codes 0..3
    quals     : (m,) phred base qualities
    ins_q,del_q: (m,) phred gap-open qualities (BI/BD)
    """
    m, n = read.shape[0], hap.shape[0]
    q     = jnp.power(10.0, -quals / 10.0)
    iota  = jnp.power(10.0, -ins_q / 10.0)
    delta = jnp.power(10.0, -del_q / 10.0)
    eps   = 10.0 ** (-gcp / 10.0)
    cont  = 1.0 - eps

    same = read[:, None] == hap[None, :]                    # (m, n)
    lam  = jnp.where(same, 1.0 - q[:, None], q[:, None] / 3.0)

    M0 = jnp.zeros(n + 1)
    I0 = jnp.zeros(n + 1)
    D0 = jnp.concatenate([jnp.zeros(1), jnp.full(n, 1.0 / n)])

    def row(carry, x):
        Mp, Ip, Dp, acc = carry
        lam_i, iota_i, delta_i = x
        m2m = 1.0 - iota_i - delta_i
        Mi = lam_i * (m2m * Mp[:-1] + cont * Ip[:-1] + cont * Dp[:-1])
        Mi = jnp.concatenate([jnp.zeros(1), Mi])            # (n+1,)
        Ii = iota_i * Mp + eps * Ip
        # D_ij = delta_i * M_i,j-1 + eps * D_i,j-1  : sequential in j
        _, Dj = lax.scan(lambda d, mj: (delta_i * mj + eps * d,) * 2,
                         0.0, Mi[:-1])
        Di = jnp.concatenate([jnp.zeros(1), Dj])
        s = jnp.maximum(jnp.max(Mi + Ii + Di), 1e-300)      # rescale per row
        return (Mi / s, Ii / s, Di / s, acc + jnp.log10(s)), None

    (Mm, Im, _, acc), _ = lax.scan(row, (M0, I0, D0, 0.0),
                                   (lam, iota, delta))
    return jnp.log10(jnp.sum(Mm + Im)) + acc
```

Row rescaling is not cosmetic: the unscaled forward values underflow float32 after roughly 40 read bases, and GATK's reference implementation applies the same trick.

### From haplotype likelihoods to genotype likelihoods

Given the read-haplotype matrix, the likelihood of a diploid haplotype pair is

$$\log P(D \mid H_1, H_2) = \sum_{i} \log \tfrac{1}{2}\left[P(r_i \mid H_1) + P(r_i \mid H_2)\right],$$

the same mixture as the per-site model but with haplotypes in place of bases, which is what buys correlation-awareness within the assembly region. For each candidate allele $a$ at each variant position, the per-read allele likelihood is taken as the maximum over haplotypes carrying $a$:

$$P(r_i \mid a) = \max_{H \,:\, a \in H} P(r_i \mid H),$$

and the genotype likelihoods follow. The maximum (rather than a sum or an average) is a pragmatic choice that avoids double-counting haplotypes that differ only away from the site of interest, and it is the step where phase information present in the haplotype matrix is thrown away.

### Site-level filtering

Because the per-site likelihood is overconfident in the presence of correlated error, GATK separates *calling* from *filtering*. Variant quality score recalibration (VQSR) fits a Gaussian mixture model in the space of site annotations (`QD`, `FS`, `SOR`, `MQ`, `MQRankSum`, `ReadPosRankSum`, `DP`), using known variant sites (HapMap, Omni, 1000 Genomes, dbSNP) as a positive training set and the extreme tail as a negative set, then reports a tranche-based `VQSLOD`. VQSR requires enough variants to fit the mixture, roughly one whole genome or 30 exomes, and silently degrades below that; small cohorts use hard filters instead. GATK's later `CNNScoreVariants` replaced the GMM with a convolutional network over the read pileup and reference context, and has itself been superseded: DRAGEN-GATK ships a tuned hard-filter set plus `DRAGstr`, an STR-aware indel prior fitted per sample by `CalibrateDragstrModel`, which conditions the indel error rate on repeat unit length and repeat count instead of a single global $\theta$.

## GVCFs and joint calling

Calling each sample independently and merging VCFs loses the distinction between "reference at this site" and "no data at this site", and forfeits the statistical strength of the cohort. Joint calling restores both: a site seen convincingly in one sample licenses a lower evidence threshold in others, and the cohort allele frequency becomes a usable prior. Running HaplotypeCaller jointly over $N$ BAMs does not scale (the whole cohort must be reprocessed when sample $N+1$ arrives), so GATK splits the computation.

Each sample is called once in `-ERC GVCF` mode. The GVCF is a VCF with two additions:

1. **Reference blocks.** Runs of consecutive non-variant positions with similar confidence are collapsed into a single record with an `END` info field and a `GQ` band (default bands partition GQ into roughly 1-60 in unit steps, then coarser bands to 99). A 3 Gb genome compresses to a few hundred thousand blocks plus the variant records.
2. **The `<NON_REF>` symbolic allele.** At every record, including reference blocks, the caller computes a likelihood for "some allele not seen here", estimated from the remaining non-reference, non-candidate evidence in the pileup. This is what makes later genotyping of a site discovered in another sample possible without revisiting the reads.

`GenomicsDBImport` loads the per-sample GVCFs into a sparse 2-D array (samples x genomic positions) that supports column-wise retrieval, and `GenotypeGVCFs` re-derives, per site, the cohort allele list, the joint allele frequency, per-sample genotypes under a frequency-informed prior, and a recomputed QUAL. `ReblockGVCF` coarsens GQ banding to three bands (20/30/40) and drops `<NON_REF>` PLs before import, typically shrinking GVCFs several-fold at a small cost in genotyping precision at low-coverage sites.

### Where joint calling breaks

The genotype vector grows as $k(k+1)/2$ in the number of alleles $k$, so a site where a cohort has accumulated 20 alleles carries 210 PLs per sample. GATK caps alleles (`--max-alternate-alleles`, default 6) and discards the rest, which at population scale means the rarest alleles at hypervariable loci are systematically dropped. The PL cap of 99 truncates confidence, and because PLs are normalized per sample, a sample whose best genotype is wrong carries no record of how wrong. Representation remains unresolved: two samples carrying the same biological insertion assembled with different left-alignment or different flanking SNPs enter the database as different alleles and never merge. These are the limits that motivated GLnexus (Yun et al., 2020), which performs scalable joint genotyping over DeepVariant GVCFs with a unification step that reconciles overlapping allele representations before genotyping, and, more fundamentally, pangenome-graph genotyping (Ch. 36), where the allele set is defined once by the graph rather than discovered per cohort.

## The practitioner's command lines

```bash
# Per-sample calling, GVCF mode
gatk --java-options "-Xmx8g" HaplotypeCaller \
  -R GRCh38_full_analysis_set_plus_decoy_hla.fa \
  -I HG002.bqsr.cram \
  -O HG002.g.vcf.gz \
  -ERC GVCF \
  --dbsnp dbsnp_155.vcf.gz \
  -G StandardAnnotation -G AS_StandardAnnotation \
  --pair-hmm-implementation AVX_LOGLESS_CACHING_OMP \
  --native-pair-hmm-threads 8

# Optional: shrink GVCFs before cohort import
gatk ReblockGVCF -R GRCh38.fa -V HG002.g.vcf.gz -O HG002.rb.g.vcf.gz \
  -do-qual-approx -GQB 20 -GQB 30 -GQB 40

# Cohort database, one interval at a time
gatk GenomicsDBImport \
  --genomicsdb-workspace-path gdb/chr20 \
  --sample-name-map cohort.sample_map \
  -L chr20 --batch-size 50 --reader-threads 4

gatk GenotypeGVCFs \
  -R GRCh38.fa -V gendb://gdb/chr20 -O cohort.chr20.vcf.gz \
  -G StandardAnnotation -G AS_StandardAnnotation

# Filtering: VQSR for cohorts, hard filters for singletons
gatk VariantRecalibrator -R GRCh38.fa -V cohort.chr20.vcf.gz -mode SNP \
  --resource:hapmap,known=false,training=true,truth=true,prior=15.0 hapmap_3.3.vcf.gz \
  --resource:omni,known=false,training=true,truth=false,prior=12.0 1000G_omni2.5.vcf.gz \
  --resource:1000G,known=false,training=true,truth=false,prior=10.0 1000G_phase1.snps.vcf.gz \
  --resource:dbsnp,known=true,training=false,truth=false,prior=2.0 dbsnp_155.vcf.gz \
  -an QD -an MQ -an MQRankSum -an ReadPosRankSum -an FS -an SOR \
  -tranche 100.0 -tranche 99.9 -tranche 99.0 -tranche 90.0 \
  -O snp.recal --tranches-file snp.tranches

gatk ApplyVQSR -R GRCh38.fa -V cohort.chr20.vcf.gz -mode SNP \
  --recal-file snp.recal --tranches-file snp.tranches \
  -truth-sensitivity-filter-level 99.7 -O cohort.chr20.snp.vqsr.vcf.gz

# Benchmarking against a truth set, the only way to read any of this
hap.py HG002_GRCh38_1_22_v4.2.1_benchmark.vcf.gz cohort.chr20.snp.vqsr.vcf.gz \
  -f HG002_GRCh38_1_22_v4.2.1_benchmark_noinconsistent.bed \
  -r GRCh38.fa -o happy_out --engine vcfeval --threads 8
```

## The limit of hand-built likelihoods

Every component above is a human-specified probabilistic model of an instrument: a Bernoulli emission with a phred parameter, a three-state HMM with two gap parameters, a logistic regression for base qualities, a Gaussian mixture for site filtering. Each requires retuning when the chemistry changes, and the retuning is manual. The Ion Torrent and PacBio experience made the cost explicit: both platforms needed bespoke callers because their error processes do not resemble the one GATK's HMM encodes, and generalizing the model meant adding states and parameters rather than fitting them.

The deeper problem is the one named earlier. The per-read independence assumption is known to be false, and the correct joint likelihood over reads is not known in closed form. Poplin et al. (DeepVariant, 2018) made exactly this argument: because a convolutional network is presented with all reads at a locus simultaneously, it can approximate the dependent likelihood that no one has written down, and the resulting probabilities are better calibrated against observed error than GATK's. That reframing, from specifying $P(D \mid G)$ to fitting it, is the subject of Ch. 39.
