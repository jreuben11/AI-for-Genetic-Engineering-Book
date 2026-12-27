# Chapter 57 - Bulk RNA-seq

- [The generative model](#the-generative-model)
- [Splice-aware alignment: STAR](#splice-aware-alignment-star)
- [Selective alignment: salmon](#selective-alignment-salmon)
- [Pseudoalignment: kallisto](#pseudoalignment-kallisto)
- [The EM for transcript-level quantification](#the-em-for-transcript-level-quantification)
  - [The identifiability problem](#the-identifiability-problem)
  - [Bias models](#bias-models)
- [Normalization](#normalization)
  - [Inferential consequences](#inferential-consequences)

Bulk RNA-seq measures a pooled molar fraction. A library is a sample of cDNA fragments drawn from a population of polyadenylated (or rRNA-depleted) RNA molecules extracted from millions of cells, and the only quantity the data constrain directly is the relative frequency with which fragments originate from each transcript. Every downstream number, counts per gene, TPM, log fold change, is a transformation of that frequency under assumptions about fragment generation, and the assumptions differ between the three dominant quantification strategies in ways that change which genes are called differentially expressed.

## The generative model

Let $\mathcal{T}$ index annotated transcripts, $\ell_t$ the length of transcript $t$ in nucleotides, and $\eta_t$ its molar fraction in the sample, with $\sum_t \eta_t = 1$. A sequencer samples fragments, not molecules, and a longer transcript yields proportionally more fragments. With fragment-length distribution $P(F = f)$, the number of distinct start positions available on transcript $t$ is its effective length

$$\tilde{\ell}_t = \sum_{f=1}^{\ell_t} P(F = f)\,(\ell_t - f + 1),$$

which for a tight length distribution centred at $\mu_F$ reduces to $\tilde{\ell}_t \approx \ell_t - \mu_F + 1$ and becomes negative, hence undefined, for transcripts shorter than the typical fragment. The probability that a randomly drawn fragment came from $t$ is then

$$\theta_t = \frac{\eta_t \tilde{\ell}_t}{\sum_{s} \eta_s \tilde{\ell}_s},$$

so read counts estimate $\theta$, and recovering the molar fraction requires dividing by $\tilde{\ell}_t$ and renormalizing. That division is the whole content of TPM. It is also the step that fails silently when the annotation's transcript lengths are wrong, which they are for any transcript whose 3' end is mis-annotated.

Quantification splits into two problems: deciding which transcripts each fragment is compatible with, and allocating multi-compatible fragments among them. The first problem is where STAR, salmon and kallisto differ. The second is an expectation-maximization problem that all three solve the same way.

## Splice-aware alignment: STAR

STAR (Dobin et al., *Bioinformatics* 2013) aligns reads to the genome, not the transcriptome, and discovers the exon structure of each read from the alignment itself. Its index is an **uncompressed suffix array** of the genome, with a $k$-mer prefix lookup table (default $k = 14$) that jumps the binary search directly to the suffix-array interval for a read's first 14 bases, plus a database of annotated and, in two-pass mode, discovered junctions. The uncompressed array is why the human index is large: the STAR manual's `--limitGenomeGenerateRAM` default is 31,000,000,000 bytes, described there as enough for a human or mouse genome, against single-digit gigabytes for an FM-index mapper (Ch. 23). The payoff is that interval lookup is a pointer dereference rather than a rank query over a wavelet tree. `--genomeSAsparseD` above 1 samples the suffix array to reduce the requirement at the cost of slower mapping.

Alignment proceeds by **maximal mappable prefix** (MMP) search. For read $R$ starting at offset $i$, $\mathrm{MMP}(R, i)$ is the longest prefix of $R[i{:}]$ that occurs at least once in the genome, found by extending the suffix-array interval base by base until it becomes empty. Search then restarts at $i + |\mathrm{MMP}|$. The construction is what makes STAR splice-aware without a junction database: a read crossing an exon-exon boundary has its first MMP terminate exactly at the donor site, because no genomic substring continues past it, and the second MMP begins at the acceptor. A read with a mismatch terminates its MMP at the mismatched base and restarts one base later; a read with an adapter or poly-A tail terminates and the remainder is soft-clipped. One mechanism handles splices, mismatches, indels and clipping, distinguished only afterward by how the seeds are stitched.

Stitching anchors seeds to genomic windows (seeds with few genomic loci act as anchors), then scores every consistent stitching of seeds within a window using a local-alignment objective with separate penalties for mismatch, gap open and extension, non-canonical junction motifs, and genomic gap length. Canonical GT/AG junctions are scored above GC/AG and AT/AC, which are scored above non-canonical, so the aligner prefers biologically plausible intron boundaries where the sequence is ambiguous. Two-pass mode runs the whole alignment twice, inserting junctions discovered in pass one into the pass-two index, which raises sensitivity for splices absent from the annotation at the cost of inserting pass-one false junctions into the reference used by pass two.

```bash
STAR --runThreadN 16 \
     --genomeDir /ref/GRCh38_gencode47_star279 \
     --readFilesIn sample_R1.fq.gz sample_R2.fq.gz \
     --readFilesCommand zcat \
     --outSAMtype BAM SortedByCoordinate \
     --outSAMattributes NH HI AS nM NM MD \
     --outFilterMultimapNmax 20 \
     --outFilterMismatchNoverReadLmax 0.04 \
     --alignSJoverhangMin 8 \
     --alignSJDBoverhangMin 1 \
     --alignIntronMin 20 --alignIntronMax 1000000 \
     --alignMatesGapMax 1000000 \
     --twopassMode Basic \
     --quantMode TranscriptomeSAM GeneCounts \
     --outFileNamePrefix out/sample_
```

`--quantMode TranscriptomeSAM` projects genomic alignments onto transcript coordinates for downstream RSEM or salmon alignment-mode quantification; `GeneCounts` emits an htseq-count-equivalent table in three strandedness conventions, which is the usual input to a gene-level differential test (Ch. 58).

STAR's failure modes follow from genome-space alignment. Reads from a transcript whose intron is retained align contiguously and are indistinguishable from pre-mRNA contamination. Reads from paralogues and recent segmental duplications multi-map and are discarded by `--outFilterMultimapNmax`, removing real expression from exactly the gene families where expression is most often of interest. Short anchors on one side of a junction (fewer than `--alignSJoverhangMin` bases) are unalignable across the splice, biasing junction counts against short terminal exons. And the uncompressed suffix array makes STAR the memory-dominant step of most pipelines.

HISAT2 (Kim et al., *Nat. Biotechnol.* 2019) occupies the same niche with a hierarchical FM-index (one global index plus tens of thousands of small local indexes), trading some sensitivity for an index of a few gigabytes.

## Selective alignment: salmon

Alignment to the genome is wasted work if the question is transcript abundance: the output is immediately projected to transcript coordinates and the base-level CIGAR is discarded. Selective alignment (Srivastava et al., *Genome Biol.* 2020) keeps the scoring and discards the rest.

The index is pufferfish (Almodaresi et al., *Bioinformatics* 2018), a compacted colored de Bruijn graph over the transcriptome whose unitigs are stored once with a table mapping each $k$-mer to its unitig and offset, available in a dense variant (constant-time lookup, larger) or sparse variant (sampled positions, smaller, slower). Mapping of a fragment proceeds in five steps: collect uni-MEMs (maximal exact matches confined to a single unitig) by streaming the read's $k$-mers through the index; collect the candidate transcripts those uni-MEMs implicate; chain the uni-MEMs per transcript with the minimap2-style collinear chaining dynamic program; merge the chains of the two mates; and score each surviving candidate by banded extension alignment with ksw2.

The scoring step is what separates selective alignment from its predecessor, quasi-mapping. Only the optimal alignment **score** is computed, never the traceback, and a per-read cache memoizes identical substring extensions, so the cost is a fraction of full alignment. A candidate is retained only if its score is at least `--minScoreFraction` (default 0.65) of the maximum obtainable score for that fragment, and chains below $\tau' = 0.65$ of the best chaining score are dropped before alignment. Quasi-mapping omitted both filters, accepted mappings on the strength of exact-match agreement alone, and consequently reported mappings for fragments whose nominal transcript could not actually have produced them.

The second component is **decoys**. A fragment arising from an unannotated locus, an intron, or a genomic repeat will still find its best transcriptome match somewhere and will be assigned there. Salmon's index therefore includes decoy sequences: genomic regions similar to the transcriptome, located with MashMap at segment size 500 and minimum identity 80% over exon-masked genome, or in the common `--decoyAware` recipe the entire genome as decoy. If a fragment's best decoy score strictly exceeds its best transcriptomic score, the fragment is discarded; otherwise decoy alignments are dropped and quantification proceeds. Decoy-aligned and unaligned fragments are treated identically.

On reads simulated with Polyester from a human abundance profile, selective alignment reached Spearman correlation $0.978 \pm 0.000$ with the truth against $0.976 \pm 0.000$ for quasi-mapping and $0.976 \pm 0.001$ for Bowtie2, a difference the authors describe as small; the separation widens on a mouse reference carrying PWK strain variants ($0.931$ vs $0.930$) and sharply on a StringTie2-assembled annotation ($0.672$ vs $0.654$, against an oracle ceiling of $0.677$), where many assembled transcripts are near-duplicates (Srivastava et al., 2020). The differential-expression consequence is the more actionable result: genes that quasi-mapping failed to call at 1% FDR had mean adjusted $p$-values of 0.034, 0.069 and 0.05 across three datasets, so the misses sat just past the threshold rather than deep in the null.

```bash
# Index with the full genome as decoy (GENCODE v47 + GRCh38 primary assembly)
grep '^>' GRCh38.primary_assembly.genome.fa | cut -d ' ' -f1 | tr -d '>' > decoys.txt
cat gencode.v47.transcripts.fa GRCh38.primary_assembly.genome.fa > gentrome.fa
salmon index -t gentrome.fa -d decoys.txt -i salmon_idx_v47 -k 31 -p 16

salmon quant -i salmon_idx_v47 -l A \
    -1 sample_R1.fq.gz -2 sample_R2.fq.gz \
    --validateMappings \
    --seqBias --gcBias --posBias \
    --numGibbsSamples 20 \
    --threads 16 -o quant/sample
```

`--validateMappings` is selective alignment and has been the default since salmon 1.0. `--numGibbsSamples` replaces the point estimate with posterior draws, which is the only honest way to report a transcript-level estimate for a transcript that shares most of its sequence with a sibling.

## Pseudoalignment: kallisto

Pseudoalignment (Bray et al., *Nat. Biotechnol.* 2016) drops scoring entirely. The index is a transcriptome de Bruijn graph at $k = 31$. Each $k$-mer carries its **$k$-compatibility class**, the set of transcripts containing it. The pseudoalignment of a read is the intersection of the $k$-compatibility classes of its constituent $k$-mers:

$$C(R) = \bigcap_{x \in \mathrm{kmers}(R)} C(x).$$

Because consecutive $k$-mers within a unitig share a class, kallisto skips ahead along the unitig instead of querying every $k$-mer, which is what makes the method fast enough to quantify a human library in minutes on a laptop. The output is a set of equivalence classes with counts, nothing more: no position, no score, no verification that the read's bases actually match the transcript at the implied offset.

That omission is the failure mode. A read whose source is not in the index contributes a spurious class as long as 31-mers from it occur in some transcript, which they frequently do for intronic reads, pre-mRNA, and reads from paralogous genes carrying a few substitutions. A read with a sequencing error in the middle splits into two sets of clean $k$-mers whose classes may intersect in an unintended transcript. kallisto 0.50 added a distinguishing-flanking-$k$-mer list (`--d-list`), which plays the same role as salmon's decoys by capturing reads whose true origin is outside the transcriptome. In the Srivastava comparison kallisto had the lowest correlation with alignment-based quantification among the methods tested, and in the differential analyses behaved like quasi-mapping, calling the fewest differentially expressed transcripts.

| Method | Index | Per-fragment work | Verification | Reference frame | Discovers novel junctions |
|---|---|---|---|---|---|
| STAR | uncompressed suffix array + $k$-mer table, ~31 GB human | MMP search, window stitching, full local alignment | base-level alignment score and CIGAR | genome | yes (two-pass) |
| HISAT2 | hierarchical FM-index, single-digit GB | seed, extend, local index lookup | base-level alignment | genome | yes |
| salmon selective alignment | pufferfish cDBG + decoys | uni-MEM, chain, score-only extension | alignment score, no traceback | transcriptome + decoy | no |
| kallisto | transcriptome de Bruijn graph, $k=31$ | $k$-mer class intersection with skipping | none (D-list exclusion only) | transcriptome | no |

The inner loop of pseudoalignment is a sorted-set intersection over compatibility classes, which is where a genome-scale implementation spends its time:

```rust
/// Intersect the k-compatibility classes of a read's k-mers.
/// `classes` yields one sorted, deduplicated transcript-id slice per queried
/// k-mer, in read order. Returns the pseudoalignment, empty if incompatible.
pub fn pseudoalign<'a, I>(classes: I) -> Vec<u32>
where
    I: IntoIterator<Item = &'a [u32]>,
{
    let mut iter = classes.into_iter();
    let mut acc: Vec<u32> = match iter.next() {
        Some(first) => first.to_vec(),
        None => return Vec::new(),
    };
    let mut buf: Vec<u32> = Vec::with_capacity(acc.len());
    for cls in iter {
        buf.clear();
        let (mut i, mut j) = (0usize, 0usize);
        while i < acc.len() && j < cls.len() {
            match acc[i].cmp(&cls[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    buf.push(acc[i]);
                    i += 1;
                    j += 1;
                }
            }
        }
        std::mem::swap(&mut acc, &mut buf);
        if acc.is_empty() {
            return acc;
        }
    }
    acc
}
```

The early return on an empty accumulator is not an optimization detail. A read that intersects to nothing is discarded, and reads containing a single error-induced $k$-mer absent from the graph intersect to nothing with high probability, which is why pseudoaligners typically report mapping rates several points below an aligner on the same library.

## The EM for transcript-level quantification

Given equivalence classes $c$ with observed fragment counts $N_c$ and transcript sets $T_c$, the likelihood of the estimated read allocations $\alpha$ is multinomial over classes with class probabilities proportional to $\sum_{t \in T_c} \alpha_t / \tilde{\ell}_t$. The EM update is

$$\alpha_t^{(n+1)} = \sum_{c\,:\,t \in T_c} N_c \cdot \frac{\alpha_t^{(n)} / \tilde{\ell}_t}{\sum_{s \in T_c} \alpha_s^{(n)} / \tilde{\ell}_s},$$

with the E-step computing the per-class responsibilities and the M-step summing them. Because the class representation collapses millions of fragments into tens of thousands of classes, the whole optimization is a sparse matrix operation and converges in seconds.

```python
import jax, jax.numpy as jnp
from jax import lax

def em_quant(class_tx, class_ptr, class_counts, eff_len, n_tx, n_iter=2000):
    """EM for transcript abundance over equivalence classes (CSR layout).

    class_tx     : int32[nnz]  transcript ids, grouped by class
    class_ptr    : int32[C+1]  CSR row pointers into class_tx
    class_counts : float32[C]  fragment count per equivalence class
    eff_len      : float32[T]  effective lengths
    Returns estimated reads alpha[T] and TPM[T].
    """
    nnz = class_tx.shape[0]
    # class id for every (class, transcript) entry
    row_id = jnp.cumsum(jnp.zeros(nnz, jnp.int32).at[class_ptr[1:-1]].add(1))
    inv_len = 1.0 / eff_len

    def step(alpha, _):
        rho = alpha[class_tx] * inv_len[class_tx]            # unnormalized weights
        denom = jnp.zeros_like(class_counts).at[row_id].add(rho)
        share = rho / jnp.maximum(denom[row_id], 1e-300)
        contrib = share * class_counts[row_id]
        new_alpha = jnp.zeros(n_tx, jnp.float32).at[class_tx].add(contrib)
        return new_alpha, None

    total = class_counts.sum()
    alpha0 = jnp.full((n_tx,), total / n_tx, jnp.float32)
    alpha, _ = lax.scan(step, alpha0, None, length=n_iter)

    nu = alpha * inv_len
    tpm = 1e6 * nu / nu.sum()
    return alpha, tpm

em_quant_jit = jax.jit(em_quant, static_argnums=(4, 5))
```

Convergence to a fixed point is guaranteed; convergence to a unique optimum is not.

### The identifiability problem

Write $x_t = \alpha_t / \tilde{\ell}_t$ and let $A \in \{0,1\}^{C \times T}$ be the class-membership matrix, $A_{ct} = \mathbb{1}[t \in T_c]$. The likelihood depends on $x$ only through $Ax$. Any $v$ with $Av = 0$ therefore leaves the likelihood exactly unchanged, and if $x + \epsilon v$ stays non-negative, the EM has a flat direction (Hiller et al., *Bioinformatics* 2009, on isoform-deconvolution identifiability). The practical cases are familiar: two transcripts differing only by an unobserved region (an alternative 3' UTR beyond the fragment length, a retained intron not covered at that depth) occupy identical columns of $A$, so only their sum is estimable; and an isoform whose exon structure is the union of two others can be written as a combination of them, so its abundance trades off against theirs along a line.

The EM returns one point on that line, selected by the initialization and the stopping rule, with no indication that the likelihood was flat. Three defences exist and all three are partial. Gibbs or bootstrap posterior draws (`--numGibbsSamples`, `--numBootstraps`) expose the flat direction as a wide marginal, which is the right diagnostic but requires downstream methods that accept uncertainty, as swish and sleuth do. Variational Bayes with a sparse Dirichlet prior (salmon's `--useVBOpt`, default since 1.0) breaks ties toward sparse solutions, which is a modelling assumption and not an identification. Aggregating to gene level resolves the problem exactly when the gene's indicator vector lies in the row space of $A$, which holds for transcripts that share no classes with transcripts of other genes: this is why gene-level estimates from transcript-level quantification are reliable in a way that individual transcript estimates are not, and why transcript-level differential expression should be reported with its posterior spread or not at all.

### Bias models

Fragment generation is not uniform over the transcript. Random-hexamer priming leaves a reproducible sequence-specific bias in the first ~20 bases of each fragment; PCR amplification is GC-dependent; and degraded RNA, polyA selection and oligo-dT priming produce a 3' coverage gradient. Salmon's `--seqBias` fits a variable-length Markov model over the bases flanking fragment ends, `--gcBias` a conditional fragment-GC model, and `--posBias` a positional model, each as a ratio of observed to expected under uniformity, applied as a per-fragment weight in the EM. The corrections matter most where they are hardest to validate: GC bias differs between libraries, so uncorrected it becomes a batch effect that survives into the differential test.

## Normalization

Normalization answers two distinct questions and conflating them is the most common error in a published analysis.

**Within-sample, across features.** TPM reports molar fraction:

$$\mathrm{TPM}_t = 10^6 \cdot \frac{\alpha_t / \tilde{\ell}_t}{\sum_s \alpha_s / \tilde{\ell}_s}.$$

The sum is $10^6$ by construction, making TPM a composition: if one transcript doubles, every other transcript's TPM falls even with its molar amount unchanged. A tissue dominated by one transcript — haemoglobin in blood, albumin in liver, a viral transcript in an infected sample — depresses every other feature's TPM by the fraction the dominant one occupies, which is a property of the measurement and not of the sample's biology. FPKM, $10^9 \alpha_t / (\tilde{\ell}_t N)$, divides by the raw library size instead of the length-corrected total, so FPKM does not sum to a constant and the same FPKM value in two samples does not denote the same molar fraction (Wagner et al., *Theory Biosci.* 2012). CPM, $10^6 \alpha_t / N$, omits the length division entirely, so it is comparable across samples for one feature but not across features of different length. None of the three is a count, and none should enter a count-based model.

**Across samples, per feature.** A size factor $s_j$ absorbs library depth and composition so that $\log \mathbb{E}[K_{gj}] = \log s_j + x_j^\top \beta_g$. Two estimators dominate.

TMM (Robinson and Oshlack, *Genome Biol.* 2010) picks a reference sample $r$ — in edgeR, the sample whose upper quartile of depth-scaled counts is closest to the mean upper quartile — and computes, for each gene, the log ratio $M_g = \log_2 \frac{Y_{gj}/N_j}{Y_{gr}/N_r}$ and the mean abundance $A_g = \tfrac{1}{2}\log_2 \frac{Y_{gj} Y_{gr}}{N_j N_r}$. It trims the upper and lower 30% by $M$ and 5% by $A$, then takes a weighted mean of the surviving $M_g$ with weights equal to inverse delta-method variances. Writing the approximate asymptotic variance of $M_g$ as

$$v_g = \frac{N_j - Y_{gj}}{N_j Y_{gj}} + \frac{N_r - Y_{gr}}{N_r Y_{gr}}, \qquad \log_2 \mathrm{TMM}_j = \frac{\sum_g M_g / v_g}{\sum_g 1 / v_g},$$

and the resulting factors are rescaled to multiply to one across samples, so that no sample's depth is privileged by the choice of reference.

Median-of-ratios (Anders and Huber, *Genome Biol.* 2010) takes

$$s_j = \mathrm{median}_g \frac{K_{gj}}{\left(\prod_{v=1}^{m} K_{gv}\right)^{1/m}},$$

the median ratio of each gene's count to its geometric mean across samples. Genes with a zero in any sample have a geometric mean of zero and drop out, which removes most of the transcriptome in a sparse dataset; DESeq2's `type="poscounts"` substitutes a geometric mean over non-zero entries to recover them.

```python
import numpy as np

def median_of_ratios(counts: np.ndarray) -> np.ndarray:
    """DESeq2 size factors. counts: (genes, samples).
    Geometric-mean reference; genes with any zero are excluded."""
    with np.errstate(divide="ignore"):
        log_counts = np.log(counts)
    ref = log_counts.mean(axis=1)                       # log geometric mean
    usable = np.isfinite(ref)
    ratios = log_counts[usable] - ref[usable, None]
    return np.exp(np.median(ratios, axis=0))

def tmm(counts: np.ndarray, ref_col: int | None = None,
        logratio_trim: float = 0.3, sum_trim: float = 0.05) -> np.ndarray:
    """edgeR trimmed mean of M-values. Factors are centred to a geometric
    mean of one, so they scale library sizes rather than replace them."""
    lib = counts.sum(axis=0)
    if ref_col is None:
        p75 = np.percentile(counts / lib, 75, axis=0)
        ref_col = int(np.argmin(np.abs(p75 - p75.mean())))
    f = np.ones(counts.shape[1])
    ref = counts[:, ref_col] / lib[ref_col]
    for j in range(counts.shape[1]):
        obs = counts[:, j] / lib[j]
        keep = (counts[:, j] > 0) & (counts[:, ref_col] > 0)
        M = np.log2(obs[keep] / ref[keep])               # log fold change
        A = 0.5 * np.log2(obs[keep] * ref[keep])         # average abundance
        v = ((lib[j] - counts[keep, j]) / (lib[j] * counts[keep, j])
             + (lib[ref_col] - counts[keep, ref_col])
             / (lib[ref_col] * counts[keep, ref_col]))   # delta-method variance
        lo, hi = np.quantile(M, [logratio_trim, 1 - logratio_trim])
        slo, shi = np.quantile(A, [sum_trim, 1 - sum_trim])
        sel = (M >= lo) & (M <= hi) & (A >= slo) & (A <= shi)
        if sel.sum():
            f[j] = 2 ** (np.sum(M[sel] / v[sel]) / np.sum(1 / v[sel]))
    return f / np.exp(np.mean(np.log(f)))
```

The two outputs are not interchangeable. `tmm` returns a factor *on* the library size, so the model offset is $\log(f_j N_j)$; `median_of_ratios` returns a size factor that already absorbs depth, and the offset is $\log(s_j)$. Passing one where the other is expected rescales every sample by its depth twice or not at all, and the model still fits, so the mistake surfaces as unexplained fold changes rather than as an error.

Both estimators assume that most genes are not differentially expressed and that the non-DE majority is captured by the trimmed or median-selected set. The assumption fails in exactly the situations where normalization matters most: a global transcriptional amplification (MYC-driven, or any change in RNA content per cell), a sample dominated by one lineage, or a comparison across tissues where more than half the transcriptome differs. Nothing in the count data distinguishes "all genes doubled" from "the library was sequenced twice as deeply", so detecting global shifts requires spike-ins (ERCC, SIRVs) or a per-cell RNA-content measurement, and no software-only normalization can supply it.

### Inferential consequences

The choice propagates into the differential test in three ways.

Using TPM or FPKM as the response in a linear model destroys the mean-variance relationship the model needs. Negative-binomial variance $\mu + \phi\mu^2$ is a statement about counts; after dividing by a length and a sample-specific sum, the variance function no longer holds and the dispersion estimate is biased, with the direction depending on the library's composition. Counts with an offset is the only formulation that preserves it.

Aggregating transcript-level estimates to gene level requires a length offset, not a plain sum. The average effective length of a gene depends on which isoforms are expressed, so it varies across samples whenever isoform usage varies. `tximport` with `countsFromAbundance="lengthScaledTPM"` or, better, the per-gene per-sample average transcript length supplied as a matrix offset accounts for this (Soneson et al., *F1000Research* 2015); a plain sum of transcript counts silently attributes an isoform-usage shift to an expression change.

Finally, the mapping method's spurious assignments and the normalization's composition assumption interact. Reads mis-assigned from unannotated loci inflate counts for the transcripts that absorb them, shifting those genes' size-factor contribution and, if the mis-assignment is library-dependent (as GC-driven and degradation-driven effects are), creating a composition shift that TMM and median-of-ratios will absorb into $s_j$ as though it were depth. Decoy-aware selective alignment removes the input to that chain; nothing downstream can.
