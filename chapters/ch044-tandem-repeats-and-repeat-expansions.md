# Chapter 44 - Tandem Repeats and Repeat Expansions

- [The genotyping problem](#the-genotyping-problem)
- [Short-read genotypers](#short-read-genotypers)
- [Long-read repeat callers](#long-read-repeat-callers)
- [Basecalling-model dependence](#basecalling-model-dependence)
- [Repeat expansions as a disease class](#repeat-expansions-as-a-disease-class)
- [Low-complexity regions as a general error source](#low-complexity-regions-as-a-general-error-source)

A tandem repeat (TR) is a genomic interval composed of head-to-tail copies of a short sequence motif. Convention splits them by motif length: short tandem repeats (STRs, or microsatellites) have motifs of 1-6 bp, variable-number tandem repeats (VNTRs, or minisatellites) have motifs of 7 bp upward, and satellite arrays occupy the megabase-scale pericentromeric and acrocentric regions covered in (Ch. 29). The distinction matters operationally rather than biologically: motif length relative to read length determines which algorithm can see the locus at all.

TRs mutate by replication slippage, in which the nascent strand dissociates and reanneals out of register, inserting or deleting whole motif copies. The resulting per-locus mutation rate exceeds the point-substitution rate by orders of magnitude, which makes TRs simultaneously the most polymorphic class of common variation and the class that every short-read variant caller handles worst. Project Adotto's human TR catalogue, the reference set used in both of the long-read genotyping assessments discussed below, contains 937,122 loci (Dolzhenko et al., 2024; Ziaei Jam et al., 2024), and the Genome in a Bottle (GIAB) stratification resource treats low-complexity sequence as one of ten established difficulty categories (Dwarshuis et al., 2024).

## The genotyping problem

A TR genotype is a pair of integers, the copy number of each allele, optionally refined to the full motif composition when the array is impure. Three estimation regimes follow from the relationship between allele length $\ell$, read length $L$, and sequencing fragment length $F$:

| Regime | Evidence | Resolution |
|---|---|---|
| $\ell + 2f < L$ (needs $f$ bp of unique flank on each side) | reads spanning the whole array | exact, limited only by basecalling |
| $L < \ell < F$ | one mate anchored in flank, the other in the repeat; insert-size deficit | parametric, from the fragment-length distribution |
| $\ell > F$ | in-repeat reads (IRRs), both mates entirely repetitive | depth-based point estimate with Poisson error |

The third regime is where the clinically important expansions live and where accuracy collapses. For a haplotype carrying an array of $\ell$ bp, the number of read start positions lying entirely inside the array is $\ell - L + 1$, and at per-base depth $d$ reads begin at a rate $d/L$ per position, so

$$\mathbb{E}[n_{\mathrm{IRR}}] = \frac{d}{L}\,(\ell - L + 1), \qquad \hat{\ell} = L - 1 + \frac{L}{d}\,n_{\mathrm{IRR}}.$$

Because $n_{\mathrm{IRR}}$ is approximately Poisson, the standard error of $\hat{\ell}$ is $(L/d)\sqrt{\mathbb{E}[n_{\mathrm{IRR}}]}$. At $L = 150$, $d = 30$, a 1 kb allele yields about 170 IRRs and a standard error near 65 bp. The estimator is unbiased in principle and useless for distinguishing a 900 bp from a 1000 bp allele in practice. Every short-read report of a large expansion should be read as "above threshold", not as a size.

Two further corrections apply. IRRs must be assigned to a locus, which requires that the motif plus local sequence context be unique enough to exclude the thousands of other arrays sharing that motif; for the most common motifs (AC, AT, A) this fails, and tools either restrict IRR counting to loci with distinctive motifs or accept cross-locus contamination. And $d$ must be the local depth, not the genome-wide mean, because GC-extreme repeats are systematically under-covered.

```rust
//! Classification of reads at a tandem-repeat locus and the in-repeat-read
//! (IRR) length estimator used when the allele exceeds the fragment length.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadClass {
    /// Read crosses the whole array; payload is the observed copy number.
    Spanning(u32),
    /// Read covers one boundary; payload is copies seen on the repeat side.
    Flanking(u32),
    /// Read lies wholly inside the array.
    InRepeat,
    Uninformative,
}

/// All cyclic rotations of `motif`, as a flat table of length |motif|^2.
fn rotations(motif: &[u8]) -> Vec<Vec<u8>> {
    (0..motif.len())
        .map(|i| {
            let mut r = motif[i..].to_vec();
            r.extend_from_slice(&motif[..i]);
            r
        })
        .collect()
}

/// Longest run of consecutive in-phase motif copies, and its start offset.
/// Scans every (rotation, phase) pair; cost O(|read| * |motif|).
fn best_run(read: &[u8], motif: &[u8]) -> (usize, usize) {
    let k = motif.len();
    let rots = rotations(motif);
    let (mut best_len, mut best_start) = (0usize, 0usize);
    for rot in &rots {
        let mut i = 0usize;
        while i + k <= read.len() {
            if &read[i..i + k] == rot.as_slice() {
                let start = i;
                let mut copies = 0usize;
                while i + k <= read.len() && &read[i..i + k] == rot.as_slice() {
                    copies += 1;
                    i += k;
                }
                if copies > best_len {
                    best_len = copies;
                    best_start = start;
                }
            } else {
                i += 1;
            }
        }
    }
    (best_len, best_start)
}

/// `purity` is the fraction of the read covered by the longest in-phase run.
/// `min_flank` is the unique sequence required on each side to call Spanning.
pub fn classify(read: &[u8], motif: &[u8], min_flank: usize, purity: f64) -> ReadClass {
    let k = motif.len();
    let (copies, start) = best_run(read, motif);
    if copies == 0 {
        return ReadClass::Uninformative;
    }
    let covered = copies * k;
    let left = start;
    let right = read.len() - (start + covered);

    if covered as f64 / read.len() as f64 >= purity {
        ReadClass::InRepeat
    } else if left >= min_flank && right >= min_flank {
        ReadClass::Spanning(copies as u32)
    } else if left >= min_flank || right >= min_flank {
        ReadClass::Flanking(copies as u32)
    } else {
        ReadClass::Uninformative
    }
}

/// Expansion size in bp from IRR count, local per-base depth and read length.
/// Returns the point estimate and its Poisson standard error.
pub fn irr_length_estimate(n_irr: u32, depth: f64, read_len: u32) -> (f64, f64) {
    let scale = read_len as f64 / depth;
    let point = (read_len as f64) - 1.0 + scale * n_irr as f64;
    let se = scale * (n_irr as f64).sqrt();
    (point, se)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spanning_and_in_repeat() {
        let motif = b"CAG";
        let mut r = b"TTGCTAAGC".to_vec();
        r.extend(std::iter::repeat(b"CAG").take(10).flatten().copied());
        r.extend_from_slice(b"CAACAGCCGC");
        assert_eq!(classify(&r, motif, 6, 0.9), ReadClass::Spanning(10));

        let pure: Vec<u8> = std::iter::repeat(b"CAG").take(50).flatten().copied().collect();
        assert_eq!(classify(&pure, motif, 6, 0.9), ReadClass::InRepeat);
    }

    #[test]
    fn estimator_scales_with_depth() {
        let (len, se) = irr_length_estimate(170, 30.0, 150);
        assert!((len - 999.0).abs() < 2.0);
        assert!(se > 60.0 && se < 70.0);
    }
}
```

## Short-read genotypers

**HipSTR** (Willems et al., 2017) targets common STR variation. It realigns reads to candidate haplotypes under a learned PCR stutter model, fitting the stutter parameters per locus by EM, and reports a maximum-likelihood diploid genotype. The stutter model is the reason it is the most accurate caller for short, PCR-amplified arrays and the reason it declines to call anything it cannot span: against the SynDip-derived truth set it produced no genotype at 30,260 of 141,603 loci (21.4%) (Weisburd et al., 2023).

**ExpansionHunter** (Dolzhenko et al., 2019) models each locus as a restricted regular expression, `(CAG)*CAACAG(CCG)*` for *HTT*, `(A)*(GAA)*` for *FXN*, `(CAGG)*(CAGA)*(CA)*` for *CNBP*, compiled into a sequence graph in which a repeat is a single node with a self-loop. IUPAC degenerate symbols admit imperfect arrays, `(GCN)*` for polyalanine. Reads are realigned to the graph and classified by the paths they traverse, so spanning, flanking and in-repeat evidence enter one likelihood. Modelling adjacent repeats jointly rather than separately was the measured source of its accuracy on *HTT*. On samples with confirmed expansions it reached precision 0.91 and recall 0.99, against GangSTR at 0.88/0.83 and TREDPARSE at 0.84/0.46.

**GangSTR** (Mousavi et al., 2019) builds an explicit likelihood over the four read classes (enclosing, spanning, flanking, fragment-length-informative) with the empirical insert-size distribution as a nuisance parameter, which makes it strong in the intermediate regime.

**ExpansionHunter Denovo** and **STRling** invert the problem: instead of genotyping a catalogue, they scan for anomalous accumulations of IRRs or soft-clipped repeat-like sequence anywhere in the genome, producing a case-control statistic rather than a genotype. This is the only short-read route to a locus not already known.

| Tool | Model | Catalogue needed | Measured result | Source |
|---|---|---|---|---|
| HipSTR | haplotype realignment + per-locus EM stutter model | yes | Mendelian consistency 99.4-99.9%; call rate 94-96% at 30x; no call at 21.4% of truth loci | Oketch et al. 2024; Weisburd et al. 2023 |
| ExpansionHunter v5 | regular-expression locus graph, path likelihood | yes | precision 0.91 / recall 0.99 on confirmed expansions; highest strict accuracy on truth set; 98.5-99.2% Mendelian | Dolzhenko et al. 2019; both above |
| GangSTR | joint likelihood over 4 read classes + insert size | yes | 99.5-99.9% Mendelian; 11/13 CODIS loci correct in NA12878; 89% expansion sensitivity | Oketch et al. 2024 |
| STRetch | decoy-reference realignment, z-score vs controls | partial | 68% expansion sensitivity (65/95); fails at *FMR1* | Oketch et al. 2024 |
| EHdn | genome-wide IRR anomaly scan | no | 95% expansion sensitivity (90/95), 0/21 controls flagged; 88.9% of pure expansions ≥150 bp detected at 30x | Oketch et al. 2024; Weisburd et al. 2023 |
| STRling | soft-clip + k-mer outlier scan | no | 94% sensitivity (89/95), 2/21 controls flagged | Oketch et al. 2024 |

Failure is systematic, not random. All of the above underestimate repeat length at *DMPK*, *FMR1* and *FXN* relative to Southern blot, because these alleles exceed the fragment length by an order of magnitude. Accuracy for all three catalogue-based callers declines monotonically with allele size relative to the reference, and the direction of error differs by tool: ExpansionHunter tends to overestimate, GangSTR to underestimate (Weisburd et al., 2023). Resource profiles diverge by two orders of magnitude; in one controlled comparison ExpansionHunter in default mode failed to finish a diploid genome in 168 CPU-hours while its streaming mode completed in about 1.4 hours at roughly 71 GB of RAM, against about 10 CPU-hours and 0.04 GB for GangSTR (Oketch et al., 2024). The pragmatic composition is EHdn or STRling for discovery, a catalogue caller for the known disease loci, and orthogonal sizing (repeat-primed PCR, Southern blot, optical mapping) before any clinical statement about length.

## Long-read repeat callers

A HiFi or ultra-long ONT read that spans a 2 kb array converts the estimation problem back to regime one, where the answer is a count rather than an inference. The remaining difficulty is basecalling fidelity inside the array.

**TRGT** (Dolzhenko et al., 2024) genotypes a supplied catalogue from HiFi alignments, returning consensus allele sequences, per-allele supporting reads, and CpG methylation levels from the same reads. On the 937,122-locus Adotto catalogue it achieved 98.38% Mendelian concordance allowing a single repeat-unit difference, and detected all known expansions in six carrier samples including mosaic alleles. Because it emits sequence rather than a length, it resolves motif composition: interruption patterns, which are themselves clinically informative.

**LongTR** (Ziaei Jam et al., 2024) is the long-read successor to HipSTR and the natural point of comparison. On HG002 at 30x HiFi with the same catalogue, TRGT genotyped 99.83% of loci against LongTR's 99.18%; the two agreed on exact length at 86.0% of shared sites and within one copy at 98.5%. Length concordance with the HG002 assembly, allowing 1 bp, was 97.8% for TRGT and 98.5% for LongTR, and trio Mendelian consistency was 79% against 86%. TRGT reports no per-call quality score, which removes the option of trading recall for precision by filtering. Neither tool is uniformly better; LongTR's sequence concordance advantage grows at arrays over 500 bp.

**straglr** (Chiu et al., 2021) works from ONT data and supports both discovery and genotyping. In scan mode it collects insertions above a size threshold, runs Tandem Repeats Finder on each inserted sequence, keeps those at least 70% composed of a single motif, and confirms the motif against the flanking reference interval. In genotyping mode it extracts the inter-flank sequence from each read, sizes it with TRF, and fits a Gaussian mixture over the per-read sizes, selecting the component count by AIC and reporting each allele as its cluster median. Sensitivity rises roughly linearly with depth to about 20x and plateaus near 30x. On simulated ONT data across 17 disease loci it reached 99% sensitivity (805/817) with no false positives; sizing correlated with a diploid assembly at $R = 0.99$ over 215,894 common loci; heterozygous genotyping at 418 loci gave 87% sensitivity and 93% specificity against 40%/84% for RepeatHMM. Allele separation is the binding limit: alleles 200 bp apart separated at every base size tested, but 100 bp differences separated at only 9 of 17 loci when the shorter allele was already 2 kb.

**vamos** (Ren et al., 2023) addresses VNTRs specifically. A 25 bp motif array is not usefully summarized by a copy number, because successive copies differ; vamos annotates each array as a string over a compressed, locus-specific "efficient motif set" chosen to bound the annotation error, turning VNTR comparison into string comparison over a small alphabet. **tandem-genotypes** (Mitsuhashi et al., 2019) takes the opposite minimal approach, reading copy-number change directly off the alignment's indel content, which is fast and tolerant of poor flank mapping but discards composition.

The mixture-model step in straglr and the clustering step in TRGT share a failure mode: somatic instability produces a continuum of per-read sizes rather than two modes, and a two-component mixture fitted to a continuum returns two arbitrary points on it. For loci known to be somatically unstable (*HTT*, *DMPK*, *ATXN3*) the per-read size distribution, not the genotype, is the measurement.

## Basecalling-model dependence

Repeat length read off a nanopore read is a function of the basecaller as much as of the DNA. The canonical treatment of nanopore signal and the Dorado model tiers is (Ch. 25); the consequence specific to repeats is that homopolymer and low-complexity indel error maps directly onto copy number.

Errors in nanopore reads concentrate in exactly the sequence that TRs are made of. Indels account for 96% of errors in 1 bp repeats, 73% in 2 bp repeats and 55% in 3 bp repeats, and at 1 bp repeats 59% of reads (14,989,206 of 25,392,291) carry at least one deletion (Park et al., NanoMnT, 2025). The direction of error is consistent: ONT underestimates STR length, shifting the per-read size histogram leftward, and for 1 bp repeats no clean modal peak forms at all.

The model tier changes this materially rather than marginally. On HG002 R10.4.1 data basecalled with Dorado v8.1.0, the super-accurate (SUP) model resolved 92.99% of *A*x12 loci better than the high-accuracy (HAC) model, against 7.01% where HAC won; on older R9.4.1 data with Guppy v6.5.7 the split was 71.5%/28.5% (Park et al., 2025). The same work reports that moving from R9.4.1 to R10.4.1 chemistry improved allele estimation by 44% on average for 1 bp repeats and 23% for 2 bp repeats, and that A-repeats flanked by guanines on both sides remain consistently inaccurate regardless of model. Filtering reads by a per-read quality criterion raised *A*x10 allele accuracy from 55% to 78%, and to 85% once G-flanked loci were excluded, which is a large gain purchased with a large loss of loci.

The equivalent effect in assembly is sharper still. Across nine bacterial genomes assembled from simplex ONT reads with no polishing, total residual errors were 26,185 (Q30.8) with the fast model, 629 (Q47.0) with HAC and 173 (Q52.6) with SUP, and the residual errors under SUP are indels in homopolymers of 10 bp or more plus substitutions in methylation motifs (Wick, 2023).

Two operational consequences follow. A TR genotype is a property of the triple (sample, chemistry, basecalling model version), so repeat calls are not comparable across a cohort basecalled at different times unless the raw signal was retained and re-basecalled uniformly; POD5 and the model identifier belong in the archive alongside the BAM. And cross-platform disagreement at a repeat locus is the expected outcome, not an error to be adjudicated: HiFi and ONT have different, non-overlapping error profiles in low-complexity sequence, and agreement between them is strong evidence while disagreement localizes the problem to the repeat rather than to either caller.

## Repeat expansions as a disease class

STRchive 2.0.0 catalogues 73 disease-associated TR loci, 69 STR and 4 VNTR (Hiatt et al., 2025); 60 are represented in gnomAD, the remaining 13 including *ABCD3*, *AFF3*, *FGF14*, *MUC1*, *RFC1* adjacent loci and *ZFHX3*. Almost half are exonic trinucleotide repeats. The class is defined mechanistically by what the expanded array does, not by where it sits:

- **Loss of function by silencing.** A CGG expansion in the *FMR1* 5' UTR beyond roughly 200 copies triggers hypermethylation and transcriptional shutdown, producing fragile X syndrome. Methylation is part of the phenotype, which is why methylation-aware long-read callers answer a question short-read sizing cannot.
- **RNA gain of function.** Expanded *DMPK* CTG transcripts sequester MBNL splicing factors into nuclear foci, causing a trans-acting splicing defect in myotonic dystrophy type 1.
- **Polyglutamine toxicity.** CAG expansions in coding exons (*HTT*, the *ATXN* family) yield aggregation-prone polyQ tracts.
- **RAN translation.** Expanded arrays are translated from non-AUG start sites in multiple frames, producing dipeptide-repeat proteins; this operates alongside the other mechanisms rather than instead of them.
- **Recessive intronic expansion.** *RFC1* AAGGG expansions cause CANVAS only in specific motifs, and benign long alleles of other motifs are common.

Motif identity, not just length, determines pathogenicity at nine of the 73 loci. Across those nine, gnomAD genotyping found 63 unique motifs, of which the consequence is unknown for 47; *RFC1* alone carries 20 (Hiatt et al., 2025). A pipeline that reports copy number and discards motif composition cannot classify these loci at all.

Population frequencies of nominally pathogenic genotypes exceed clinical prevalence by large and locus-specific factors: 4.705% of gnomAD males carry a *DMD* pathogenic genotype against a disease prevalence below 1 in 10,000, and *SCA8* pathogenic genotypes appear at 0.513%, roughly a thousandfold above its literature prevalence (Hiatt et al., 2025). The gap is some mixture of reduced penetrance, incorrect thresholds, interruption-dependent stability and genotyping error, and it is not currently decomposable. Treating a size threshold crossing as a diagnosis is unsafe for most of the catalogue.

Two biological properties break the single-genotype abstraction. **Anticipation**, earlier onset in successive generations, follows from intergenerational instability, so a parental genotype does not bound the child's. **Somatic instability** means the genotype differs between tissues and over time within a tissue, with blood often the least expanded and least informative compartment.

```bash
# Short-read: catalogue genotyping plus de novo expansion scan.
ExpansionHunter \
  --reads sample.cram --reference GRCh38.fa \
  --variant-catalog variant_catalog_grch38.json \
  --sex female --analysis-mode streaming \
  --output-prefix sample.eh

ExpansionHunterDenovo profile \
  --reads sample.cram --reference GRCh38.fa \
  --output-prefix sample.ehdn --min-anchor-mapq 50 --max-irr-mapq 40
ExpansionHunterDenovo merge \
  --reference GRCh38.fa --manifest manifest.tsv --output-prefix cohort
ExpansionHunterDenovo outlier locus \
  --manifest manifest.tsv --multisample-profile cohort.multisample_profile.json \
  --output cohort.outlier_locus.tsv

# Long-read: HiFi genotyping with methylation, then per-read visualisation.
trgt genotype \
  --genome GRCh38.fa --repeats adotto_v1.2.bed \
  --reads sample.hifi.bam --karyotype XX \
  --flank-len 50 --output-prefix sample.trgt
bcftools sort -Oz -o sample.trgt.sorted.vcf.gz sample.trgt.vcf.gz
samtools sort -o sample.trgt.spanning.sorted.bam sample.trgt.spanning.bam
trgt plot --genome GRCh38.fa --repeats adotto_v1.2.bed \
  --vcf sample.trgt.sorted.vcf.gz --spanning-reads sample.trgt.spanning.sorted.bam \
  --repeat-id HTT --image HTT.waterfall.svg --plot-type waterfall

# ONT: discovery scan plus targeted genotyping.
straglr.py sample.ont.bam GRCh38.fa sample.straglr \
  --min_support 3 --min_cluster_size 2 --genotype_in_size --max_num_clusters 2 --nprocs 16
```

## Low-complexity regions as a general error source

The damage TRs do is not confined to TR genotyping. Low-complexity sequence is where small-variant callers lose most of their accuracy, which is why GIAB stratifies it separately.

Under GA4GH benchmarking of a PCR-free 50x WGS callset, indel recall was 97.1% genome-wide and 96.4% inside homopolymers and tandem repeats, but 28.0% with 64.0% precision inside AT-dinucleotide tandem repeats of 51-200 bp; 86 of 114 truth indels in that stratum are compound heterozygous and 89% fall outside the high-confidence regions entirely (Krusche et al., 2019). PCR-positive libraries are far worse, with indel recall dropping from 97.1% to 85.8% genome-wide and from 96.4% to 78.2% in repeats, because PCR stutter manufactures exactly the variant class the caller is trying to detect. SNV accuracy in tandem repeats and homopolymers is lower than in low-mappability or GC-extreme regions, and loci containing more than ten variants within one tandem repeat show false-positive and false-negative rates more than ten times those of single-variant loci (Dwarshuis et al., 2024). Benchmarking semantics for these regions are covered in (Ch. 47).

Three representational hazards follow a variant out of a repeat and into every downstream tool:

1. **Non-uniqueness.** An indel inside a homopolymer has many equivalent left-aligned and right-aligned representations, and left-alignment (`bcftools norm -f ref -m -any`) is necessary but not sufficient, because a 3 bp deletion in a CAG array can be placed at any of several in-frame positions with identical resulting haplotypes.
2. **Decomposition.** An expanded array is one allele biologically and a long indel plus several substitutions as a caller sees it. Comparison must be haplotype-aware or sequence-similarity-aware rather than positional; this is why `truvari bench` compares by sequence similarity (Ch. 47) and why `hap.py --engine vcfeval` is the correct comparator for small variants in repeats.
3. **Annotation leakage.** Frameshift annotations inside coding tandem repeats are dominated by artefacts. Any rare-disease filter that admits frameshifts without a repeat-context mask returns the same handful of polyalanine and polyglutamine loci in every sample (Ch. 48).

Masking is the usual response and it is a real cost: excluding the GIAB low-complexity strata removes a few percent of the genome and a disproportionate share of the coding repeats that cause disease. The defensible position is to call in these regions, report them separately with their own performance estimates, and require orthogonal confirmation, rather than either trusting or discarding them wholesale.
