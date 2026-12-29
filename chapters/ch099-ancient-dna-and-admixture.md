# Chapter 99 - Ancient DNA and Admixture

- [Damage geometry depends on the library protocol](#damage-geometry-depends-on-the-library-protocol)
- [Authentication, and what it can and cannot establish](#authentication-and-what-it-can-and-cannot-establish)
- [Reference bias](#reference-bias)
- [Pseudohaploid calling](#pseudohaploid-calling)
- [Capture panels and what they condition on](#capture-panels-and-what-they-condition-on)
- [The f-statistic family](#the-f-statistic-family)
- [The block jackknife](#the-block-jackknife)
- [Admixture graphs](#admixture-graphs)
- [qpAdm](#qpadm)
- [Archaic introgression mapping](#archaic-introgression-mapping)
- [What the record cannot tell you](#what-the-record-cannot-tell-you)

DNA in a dead cell is a substrate with no repair machinery. Depurination removes purines outright and the backbone breaks at the resulting abasic sites, so inserts recovered from Holocene remains are typically shorter than a standard Illumina read and from Pleistocene remains shorter still; the fragment-length distribution is a property of the sample, not of the library protocol. Hydrolytic deamination converts cytosine to uracil, which a polymerase reads as thymine, and because deamination is much faster in single-stranded DNA (Lindahl and Nyberg, 1974) the rate is concentrated in the single-stranded overhangs at fragment termini. Over both, the endogenous fraction — the proportion of molecules in an extract derived from the organism rather than from soil microbes, handlers and reagents — declines with time and temperature, often to well under one percent, so most sequencing effort on an ancient library characterises the microbial community of a bone.

The consequence that organises everything below: the damage signature is simultaneously the authentication signal and the error process. A library with no C-to-T excess at fragment ends cannot be distinguished from modern contamination, and a library with a large one carries an elevated error rate at every transition site in the genome. Removing the damage to clean the data removes the evidence that the data are ancient; using the damage to authenticate requires propagating it as noise. Read alignment is Ch. 23, duplicate marking Ch. 26, and variant calling in general Ch. 38-41.

## Damage geometry depends on the library protocol

The substitution pattern an analyst sees is a composite of post-mortem chemistry and the enzymology of library construction, and the two are routinely conflated.

In a **double-stranded library**, blunt-end repair fills in 5' overhangs with a polymerase. Where the template carries a uracil the polymerase incorporates an adenine opposite it, so a deaminated cytosine in a 3' overhang becomes an observed G-to-A mismatch near the 3' end of the aligned fragment, while one in a 5' overhang remains an observed C-to-T. The canonical double-stranded signature is therefore asymmetric: C-to-T elevated at the 5' end, G-to-A at the 3' end, decaying over the first few bases (Briggs et al., 2007, *Proc. Natl. Acad. Sci. U.S.A.* 104:14616).

In a **single-stranded library**, each strand is ligated independently and the molecule's own termini are retained. Bokelmann, Glocke and Meyer (2020, *Genome Res.* 30:1449) state that single-stranded preparation "does not involve the manipulation of molecule ends", and consequently C-to-T is elevated at *both* ends; they report 71% of 5' terminal cytosine positions in 1-nt single-stranded overhangs carrying a T, and C-to-T rates of 19.2%-20.7% at 5' termini of blunt and recessed ends against 9.1%-12.8% at 3' termini. The 3' G-to-A excess is an artefact of double-stranded fill-in, so a pipeline that tests for damage by looking for it will declare an authentic single-stranded library undamaged. Single-stranded protocols also recover nicked molecules and molecules too short for both strands to be captured, increasing yield from poorly preserved material at the cost of a higher terminal error rate.

**Uracil-DNA-glycosylase treatment** excises uracils and Endonuclease VIII cuts the resulting abasic sites. Full UDG treatment removes essentially all deamination-derived substitutions and with them the authentication signal, and reduces library complexity because every internal uracil becomes a strand break. Partial UDG treatment (Rohland et al., 2015, *Phil. Trans. R. Soc. B* 370:20130624) adds UDG inhibitor before the blunting enzymes so terminal uracils are inefficiently removed while interior ones are not: a roughly threefold reduction in terminal-base damage, from an average 27% in untreated libraries to 9%, against a roughly 26-fold reduction at the penultimate base, with median fragment lengths shortened by 5-17 bp over eight samples. Each protocol therefore carries its own authenticity threshold — Rohland et al. propose 3% terminal damage for partially UDG-treated libraries where the untreated convention is 10% — and comparing a 4% rate against the wrong one declares an authentic library fake or a contaminated one clean.

## Authentication, and what it can and cannot establish

Authentication asks whether sequenced molecules came from the individual sampled rather than from anyone who touched the bone. Four measurements are routine and they test different things.

The **damage-pattern test** reads the mismatch profile against the reference as a function of distance from the fragment end. It is sensitive to large contaminant fractions and insensitive to small ones: if 10% of molecules are modern, 90% are still damaged and the terminal rate drops by a tenth.

**Mitochondrial contamination estimation** exploits the haploidy of the mitochondrial genome, so apparent heterozygosity measures admixed molecules; `ContamMix` (Fu et al., 2013, *Curr. Biol.* 23:553) and `schmutzi` implement this on a consensus built from high-coverage mtDNA. The ratio of preserved mitochondrial to nuclear DNA varies greatly between samples, so a sample can be clean mitochondrially and heavily contaminated nuclearly, or the reverse — Rohland et al. found no significant correlation between damage rate and mitochondrial contamination estimate across their libraries, the expected result for two tests of different regimes.

**X-chromosome heterozygosity in males** measures nuclear contamination directly, since a male X is haploid. The classical estimator needs sites covered at least twice, and Huang and Ringbauer (2021, bioRxiv 10.1101/2021.12.20.473429) make the limitation quantitative: under Poisson depth, 0.1x average coverage leaves about 0.47% of sites with two or more reads, 0.05x leaves 0.12% and 0.01x leaves 0.005%, which is why `ANGSD`'s estimator is uninformative in the regime most ancient samples occupy. `hapCon` models the male X as a Li-Stephens mosaic of reference haplotypes and treats discordant reads as either error or contamination, so single-read sites contribute; it reports useful estimates down to 0.1x X coverage for 1240K data and 0.02x for shotgun, and r² = 0.855 with `ANGSD` across 149 empirical samples. Its failure mode is misspecification: Yoruba allele frequencies as the contaminant proxy for a European-contaminated sample give significant downward bias, so contaminant ancestry must be specified to continental resolution. Where the X is unavailable, `contamLD` (Nakatsuka et al., 2020, *Genome Biol.* 21:199) uses the breakdown of linkage disequilibrium that uncorrelated contaminant haplotypes introduce, which works for females and on autosomes but needs roughly 0.5x coverage for 1240K data and 0.1x for shotgun; `AuthentiCT` (Peyrégne and Peter, 2020, *Genome Biol.* 21:246) estimates the undamaged fraction from the damage process, which works at very low coverage but only on single-stranded libraries without UDG treatment and cannot detect an ancient contaminant.

The **PMD score** (Skoglund et al., 2014, *Proc. Natl. Acad. Sci. U.S.A.* 111:2229, implemented in `pmdtools`) is a per-read likelihood ratio of a post-mortem-damage model against a modern model, and restricting to high-PMD reads is the standard rescue for a contaminated library. It buys unbiased ancestry at a severe cost: the retained subset is enriched for damaged molecules and therefore for transition errors at exactly the sites it retains.

Upstream processing diverges from the standard pipeline in two places. Because the insert is usually shorter than the read, paired reads overlap and are merged into one consensus fragment before mapping (`AdapterRemoval v2`, Schubert, Lindgreen and Orlando, *BMC Res. Notes* 2016, 10.1186/s13104-016-1900-2), recovering the true molecule length and halving the error rate in the overlap; unmerged pairs are disproportionately long modern contaminants. And mapping still uses `bwa aln` with seeding disabled rather than `bwa mem`: the seed is a read's first bases, where damage is concentrated, so a seed carrying its own mismatch budget rejects authentic reads. Schubert et al. (2012, *BMC Genomics* 13:178) recommend disabling it systematically for Illumina aDNA, and Oliva et al. (2021, *Brief. Bioinform.* 22:bbab076) rank `bwa aln` above `bwa mem`, which is "optimized for reads longer than 70 bp and so it is not expected to be optimal for many aDNA studies".

```bash
AdapterRemoval --file1 R1.fq.gz --file2 R2.fq.gz --basename lib \
  --collapse --minlength 30 --minquality 20 --trimns --gzip

# -l 1024 disables the seed. Schubert et al. keep -n at the 0.04 default for
# Illumina; the relaxed -n and second gap opening are pipeline practice.
bwa aln -l 1024 -n 0.01 -o 2 -t 16 hs37d5.fa lib.collapsed.gz > lib.sai
bwa samse hs37d5.fa lib.sai lib.collapsed.gz \
  | samtools sort -o lib.bam && samtools index lib.bam

mapDamage -i lib.bam -r hs37d5.fa --rescale   # profile, and rescale base quals
pmdtools --threshold 3 --header < lib.sam | samtools view -Sb - > lib.pmd3.bam

# Male X contamination, two estimators on the same library.
angsd -i lib.bam -r X:5000000-154900000 -doCounts 1 -iCounts 1 \
      -minMapQ 30 -minQ 20 -out lib.Xcounts
contamination -a lib.Xcounts.icnts.gz -h HapMapChrX.gz -d 2 -e 20
hapCon -b lib.bam --ref 1240k --con CEU --out lib.hapcon
```

Damage authenticates a *library*, never a *read*. A single 40 bp fragment carrying one C-to-T at position 1 is equally consistent with damage and with a modern read overlapping a real C/T polymorphism, and the PMD score quantifies that ambiguity rather than resolving it. Claims about a specific allele in a specific individual — a pathogenic variant, a phenotypic SNP, a single diagnostic site — rest on reads that cannot individually be authenticated, and the library-level damage rate transfers to them only as a prior.

## Reference bias

A read carrying the non-reference allele carries one more mismatch than one carrying the reference allele, and on a 35 bp fragment that difference is a large fraction of the mismatch budget, so the reads a linear reference discards are allele-specific and the genotype is pulled toward the reference. Damage compounds it: at a C/T site the damaged C-to-T read and the real T read are indistinguishable, and at a G/A site the same holds for G-to-A. Günther and Nettelblad (2019, *PLoS Genet.* 15:e1008302) document the effect on population-genomic conclusions; mapping an extinct species to a living relative is the extreme case (Ch. 562); Martiniano et al. (2020, *Genome Biol.* 21:250) show that mapping to a sequence variation graph reduces it, which is the aDNA case for graph references (Ch. 34). The cheap mitigations — masking terminal bases, restricting to transversions, rescaling base qualities by a damage model fitted with `mapDamage` (Ginolhac et al., 2011, *Bioinformatics* 27:2153) — each remove real signal, transversion-only analysis discarding roughly two thirds of segregating sites.

## Pseudohaploid calling

At 0.1-1x coverage diploid genotype calling is not available: most covered sites carry one read, which says nothing about the second chromosome. The standard representation samples one read per target site and records the individual as homozygous for that allele. The Allen Ancient DNA Resource (Ch. 13) releases exactly this (Mallick et al., 2024, *Sci. Data* 11:182), reserving diploid calls — from `snpAD` (Prüfer, 2018, *Bioinformatics* 34:4165) or GATK — for individuals with sufficient coverage.

Sampling one read is an unbiased estimator of the individual's allele frequency at that site, which is what the f-statistic machinery needs. What it destroys, absolutely, is within-individual heterozygosity: a pseudohaploid individual is homozygous at every site by construction. The statistic inventory splits accordingly.

Statistics multilinear in allele frequencies *across different populations* survive unchanged in expectation. f4 and D take products of frequency differences between disjoint population pairs, and because sampling noise in distinct populations is independent, no sample-size correction is needed and pseudohaploid data are unbiased. This, not aesthetics, is why f4-based inference dominates archaeogenetics.

Statistics that square a frequency *within* one population acquire an upward sampling bias removable only with a term in the number of sampled alleles. f2 and f3 are of this form, as are heterozygosity, π, Tajima's D, F<sub>ST</sub>, F<sub>IS</sub> and runs of homozygosity. For these the per-site allele count n is the number of *individuals* covered there, not twice that, because a pseudohaploid individual contributes one allele; a singleton gives n = 1 at every site and the correction is undefined, which is why the f3 admixture test is unavailable for such a target and why ROH inference on such data needs a diploid call or imputation (Ch. 46). Because n also varies with missingness, the choice between computing every statistic on the sites where all its populations are covered and computing each on its own maximal site set is consequential: Maier et al. (2023, *eLife* 12:e85492) report a strict intersection over a pseudohaploid horse dataset with two groups of two individuals each — one high-coverage, one low — leaving 11,092 sites against 1,767,419 under a per-statistic algorithm.

The alternative to calling is not calling. Genotype-likelihood methods (`ANGSD`, Korneliussen et al., 2014, *BMC Bioinformatics* 15:356) carry per-site uncertainty forward and estimate the site-frequency spectrum, heterozygosity, F<sub>ST</sub> and structure by maximum likelihood over genotypes, recovering what pseudohaploidisation destroys at the cost of a model: the likelihood depends on base-quality calibration, which damage rescaling has already modified, and on an error model that excludes reference bias. Imputation against a modern haplotype panel (Ch. 46) is the third option and is now routine — Sousa da Mota et al. (2023, bioRxiv 10.1101/2022.07.19.500636) report r² > 0.90 at MAF > 2% from 0.75x coverage across 43 downsampled ancient genomes, but African genomes with heterozygous-site error up to 18%, attributed to reference-panel representation. Imputation converts a coverage problem into a panel-ancestry problem, and the populations least represented in modern panels are frequently those an ancient sample is most informative about.

A pseudohaploid caller is a genome-scale inner loop over a fixed target list; the damage-aware variant refuses transitions from reads where the putative allele sits close enough to a terminus to be plausibly deaminated.

```rust
//! Damage-aware pseudohaploid calling at a fixed biallelic target list.
//! One allele per site, sampled uniformly from eligible reads.

use std::collections::HashMap;

pub struct Target { pub pos: u32, pub reference: u8, pub alternate: u8 }

pub struct Read {
    pub start: u32,
    pub seq: Vec<u8>,
    pub qual: Vec<u8>,
    pub reverse: bool,
}

/// A base is damage-suspect when the substitution it would support is exactly
/// the one deamination produces at that end of the fragment. On a forward read
/// a C->T within `trim` of the 5' end is suspect; on a reverse read the library
/// 3' end maps to the alignment start, so G->A near the 5' end is the mirror
/// case. Single-stranded libraries need `both_ends` set, because C->T is
/// elevated at both termini and the G->A mirror does not arise.
fn damage_suspect(
    obs: u8, other: u8, offset: usize, len: usize, trim: usize,
    reverse: bool, both_ends: bool,
) -> bool {
    let from_5p = offset < trim;
    let from_3p = len.saturating_sub(offset + 1) < trim;
    if both_ends {
        return (from_5p || from_3p) && obs == b'T' && other == b'C';
    }
    if reverse {
        (from_5p && obs == b'A' && other == b'G')
            || (from_3p && obs == b'T' && other == b'C')
    } else {
        (from_5p && obs == b'T' && other == b'C')
            || (from_3p && obs == b'A' && other == b'G')
    }
}

/// xorshift64*: reproducible sampling without a dependency. The seed must be
/// derived from the site and the sample so a rerun reproduces the call set.
fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

/// Returns 0 (reference), 1 (alternate) or None (no eligible read) per target.
pub fn call_pseudohaploid(
    targets: &[Target], reads: &[Read], min_qual: u8, trim: usize,
    both_ends: bool, seed: u64,
) -> Vec<Option<u8>> {
    // Bucket reads by the target index they can cover; targets are sorted.
    let mut cover: HashMap<usize, Vec<usize>> = HashMap::new();
    for (r, read) in reads.iter().enumerate() {
        let end = read.start + read.seq.len() as u32;
        let lo = targets.partition_point(|t| t.pos < read.start);
        for (t, target) in targets.iter().enumerate().skip(lo) {
            if target.pos >= end { break; }
            cover.entry(t).or_default().push(r);
        }
    }

    targets.iter().enumerate().map(|(t, target)| {
        let mut eligible: Vec<u8> = Vec::new();
        for &r in cover.get(&t).map_or(&[][..], |v| &v[..]) {
            let read = &reads[r];
            let off = (target.pos - read.start) as usize;
            if read.qual[off] < min_qual { continue; }
            let base = read.seq[off].to_ascii_uppercase();
            let allele = if base == target.reference { 0u8 }
                         else if base == target.alternate { 1u8 }
                         else { continue };              // third allele: drop
            let other = if allele == 0 { target.alternate } else { target.reference };
            if damage_suspect(base, other, off, read.seq.len(), trim,
                              read.reverse, both_ends) { continue; }
            eligible.push(allele);
        }
        if eligible.is_empty() { return None; }
        let mut state = seed ^ (target.pos as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        if state == 0 { state = 1; }
        Some(eligible[(next_u64(&mut state) % eligible.len() as u64) as usize])
    }).collect()
}
```

## Capture panels and what they condition on

Most published ancient individuals are not shotgun-sequenced. In-solution hybridisation capture at a fixed SNP panel raises the informative fraction of sequenced molecules by orders of magnitude on a library with a 1% endogenous fraction, and roughly 70% of individuals in the AADR were produced this way (Mallick et al., 2024). Rohland et al. (2022, *Genome Res.* 32:2068) characterise the current reagents: the 1240K set at 1,233,013 SNPs after filtering, the Twist Ancient DNA panel built on 1,200,343 of those plus replacements and additions for a final 1,352,535 targets, and the Daicel Arbor Complete panel at 2,131,299.

The panel is an ascertainment. The 1240K sites were discovered in particular modern panels, so the site-frequency spectrum of a capture dataset is the spectrum of a discovery panel, not of the genome: rare variants are depleted, variants private to the ancient individual's own ancestry largely absent, and the distribution shifted toward intermediate frequencies in whichever populations were used for discovery. Any method reading allele frequencies — the SFS, Tajima's D, F<sub>ST</sub> magnitudes, demographic inference from the spectrum (Ch. 97) — is conditioned on that ascertainment and uninterpretable without an explicit ascertainment model.

f-statistics are robust to this in one specific sense, and the sense matters. Ascertainment that selects sites by frequency in a panel changes which sites enter an f4 average and the magnitude of the result, but not its *expected sign or zero point*, provided the ascertainment is symmetric with respect to the populations compared. Harney et al. (2021, *Genetics* 217:iyaa045, 10.1093/genetics/iyaa045) confirm empirically that qpAdm proportion estimates are accurate "when analyses are performed on pseudo-haploid data or on data that is subject to strong ascertainment bias". The robustness fails exactly when the symmetry does: if sites were discovered in a population that is also one of the four, or is differentially related to them, ascertainment is informative about the comparison and f4 is biased. The 1240K panel includes sites ascertained in individual modern genomes of known ancestry, so any f4 involving a close relative of a discovery individual needs the panel restricted to independently ascertained sites.

A dataset mixing assays also has a batch structure that f-statistics read as population structure: Rohland et al. report co-analysis mean Z-scores of about 3-4 for Arbor against the other assays and about 0.6 for Twist against shotgun, and a filter retaining 42% of autosomal SNPs brought every pairwise mean Z-score between 0 and 1.

## The f-statistic family

Write a<sub>j</sub> for the sample reference-allele frequency in population A at SNP j and n<sub>A,j</sub> for the number of independently sampled alleles there. The statistics are moments of frequency differences.

**f2(A, B)** is the expected squared allele-frequency difference, measuring the total drift separating A and B. The naive estimator (a − b)² is biased upward by sampling noise in both populations; the corrected form subtracts an estimate of each population's sampling variance:

f2(A, B) = (a − b)² − a(1 − a)/(n<sub>A</sub> − 1) − b(1 − b)/(n<sub>B</sub> − 1)

**f3(C; A, B)** = (c − a)(c − b), with the correction on the target only, equals (f2(A, C) + f2(B, C) − f2(A, B))/2 in the corrected f2 basis. Under a tree it is a positive branch length. A *negative* f3 cannot be produced by any tree: C's allele frequencies fall between A's and B's more often than drift from a common ancestor allows, the signature of C being admixed between lineages related to A and B. The sign test is one-directional — a significantly negative f3 is strong evidence of admixture in C, a positive f3 no evidence against it, because drift in C after admixture adds a positive term that masks the signal. It also fails if the sources are too closely related, and is unavailable for a singleton pseudohaploid target.

**f4(A, B; C, D)** = (a − b)(c − d) is zero in expectation under the unrooted topology ((A,B),(C,D)) with no gene flow between the pairs, and needs no bias correction: each population enters through two f2 terms of opposite sign and the biases cancel. Patterson's D is f4 divided by a denominator counting discordant site patterns,

D(A, B; C, D) = f4(A, B; C, D) / mean<sub>j</sub>[(a<sub>j</sub> + b<sub>j</sub> − 2a<sub>j</sub>b<sub>j</sub>)(c<sub>j</sub> + d<sub>j</sub> − 2c<sub>j</sub>d<sub>j</sub>)],

so the two differ by a positive scale factor and test the same null; the normalisation bounds D in [−1, 1] and makes it comparable across datasets at the cost of a noisy denominator in small windows. D and f<sub>d</sub> as genome-scan statistics for locating introgression are Ch. 96.

**The f4 ratio** estimates an admixture proportion without estimating any branch length. If X is a mixture of lineages related to B and C in proportions α and 1 − α, A is an outgroup to the whole system and O an outgroup to A,

α = f4(A, O; X, C) / f4(A, O; B, C),

because numerator and denominator share the drift path from A to O and the ratio cancels it. The estimate is only as good as the claim that the four non-target populations stand in the assumed topology, and its distribution is heavy-tailed when the denominator is small — which happens exactly when B and C are closely related and the estimate is most wanted.

```python
import numpy as np

def _freqs(counts, totals):
    """Allele frequencies with zero-coverage sites masked to nan."""
    totals = np.where(totals > 0, totals, np.nan)
    return counts / totals

def fstats(counts, totals):
    """Bias-corrected per-SNP f2, f3 and f4 terms for named populations.

    counts[p], totals[p] are per-SNP reference-allele counts and sampled-allele
    counts for population p. For pseudohaploid data totals[p] is the number of
    individuals covered at that SNP, not twice it.
    """
    p = {k: _freqs(counts[k], totals[k]) for k in counts}
    n = {k: np.asarray(totals[k], dtype=float) for k in counts}

    def hcorr(k):                       # sampling-variance correction term
        with np.errstate(divide="ignore", invalid="ignore"):
            return p[k] * (1.0 - p[k]) / (n[k] - 1.0)

    def f2(a, b):
        return (p[a] - p[b]) ** 2 - hcorr(a) - hcorr(b)

    def f3(c, a, b):                    # correction on the target only
        return (p[c] - p[a]) * (p[c] - p[b]) - hcorr(c)

    def f4(a, b, c, d):                 # biases cancel; no correction
        return (p[a] - p[b]) * (p[c] - p[d])

    def d_denominator(a, b, c, d):
        pa, pb, pc, pd = p[a], p[b], p[c], p[d]
        return (pa + pb - 2 * pa * pb) * (pc + pd - 2 * pc * pd)

    return f2, f3, f4, d_denominator
```

## The block jackknife

Every statistic above is an average over SNPs, and SNPs in linkage disequilibrium are not independent observations. Treating them as independent understates the variance by roughly the factor by which the SNP count exceeds the number of independently segregating blocks — one to two orders of magnitude on human autosomal data at a million SNPs. The remedy is a delete-*m* block jackknife over contiguous genomic blocks longer than the LD scale; both classic `ADMIXTOOLS` and `ADMIXTOOLS 2` default to 0.05 Morgans, that is 5 cM. Harney et al. (2021) varied the block size from 0.0001 to 1 Morgans and found admixture-proportion estimates stable throughout but the p-value distribution non-uniform at the extremes, with bias only where the block was roughly 50 times smaller or 20 times larger than the default — too small and residual between-block correlation is uncorrected, too large and the f4 standard errors rest on too few blocks. Smaller blocks buy smaller standard errors and less valid p-values.

Blocks differ in SNP count, so the unweighted jackknife is wrong and the weighted delete-*m* form (Busing, Meijer and van der Leeden, 1999) is required. A ratio statistic such as D or an f4 ratio must be recomputed from block-deleted *sums*, never averaged from per-block ratios.

```python
import numpy as np

def block_jackknife(num_terms, den_terms, blocks):
    """Weighted delete-m jackknife for a ratio of SNP-wise sums.

    num_terms, den_terms: per-SNP numerator and denominator contributions
        (pass den_terms = ones(...) for a plain mean such as f4).
    blocks: integer block label per SNP; blocks must be contiguous genomic
        windows longer than the LD scale.
    Returns (theta_hat, theta_jackknife, standard_error).
    """
    num = np.asarray(num_terms, dtype=float)
    den = np.asarray(den_terms, dtype=float)
    ok = np.isfinite(num) & np.isfinite(den)
    num, den, blk = num[ok], den[ok], np.asarray(blocks)[ok]

    labels, inv = np.unique(blk, return_inverse=True)
    g = labels.size
    m = np.bincount(inv, minlength=g).astype(float)          # SNPs per block
    n = m.sum()
    if g < 2 or np.any(m == 0):
        raise ValueError("need at least two non-empty blocks")

    num_tot, den_tot = num.sum(), den.sum()
    num_blk = np.bincount(inv, weights=num, minlength=g)
    den_blk = np.bincount(inv, weights=den, minlength=g)

    theta = num_tot / den_tot
    theta_del = (num_tot - num_blk) / (den_tot - den_blk)     # delete-one-block

    h = n / m                                                # inverse block weight
    if np.any(h <= 1.0):
        raise ValueError("a block holds every SNP; widen the block grid")
    theta_j = g * theta - np.sum((1.0 - m / n) * theta_del)
    pseudo = h * theta - (h - 1.0) * theta_del
    var = np.sum((pseudo - theta_j) ** 2 / (h - 1.0)) / g
    return theta, theta_j, float(np.sqrt(var))

rng = np.random.default_rng(0)
# 600 SNPs in 30 blocks of 20, with a per-block offset standing in for LD.
blocks = np.repeat(np.arange(30), 20)
terms = rng.normal(0.0, 0.01, 600) + np.repeat(rng.normal(0.0, 0.02, 30), 20)
theta, theta_j, se = block_jackknife(terms, np.ones(600), blocks)
naive = terms.std(ddof=1) / np.sqrt(600)
print(f"f4={theta:+.5f} jack={theta_j:+.5f} se={se:.5f} naive_se={naive:.5f}")
print(f"Z={theta / se:+.2f}  naive_Z={theta / naive:+.2f}")
```

A Z-score of 3 computed with the naive standard error is routinely below 1 under the block jackknife, so published f4 and D results without a block-resampled standard error are not interpretable.

## Admixture graphs

An admixture graph specifies the order of splits and mixtures and the drift length on each edge, and nothing else — no population sizes, no split times, no distinction between a pulse and a sustained flow — because that is all that is needed to predict allele-frequency correlations. Recovering those omitted parameters is a different inference problem requiring a simulator and a different target (Ch. 98). Fitting, in `qpGraph` (Patterson et al., 2012, *Genetics* 192:1065), chooses edge lengths and mixture weights so that graph-implied f-statistics match observed ones, scored by a covariance-weighted quadratic form in the residuals.

Goodness of fit reduces in practice to one number: the worst residual, the largest discrepancy between an observed and a fitted f-statistic in its own standard errors, with under about 3 SE conventionally called a fit. It is a weak criterion — a maximum over many correlated statistics with no multiple-testing adjustment and no calibrated null, rewarding models with enough free parameters to absorb residuals rather than models that are true.

The deeper problem is that fitting a graph is model selection over a discrete space growing super-exponentially in the number of populations and containing many near-equivalent optima. Maier et al. (2023, *eLife* 12:e85492) built `findGraphs` to search it under user-specified topology constraints and re-evaluated the published graphs of eight studies. Their abstract states that graphs "modeling more than six populations and two or three admixture events are often not unique, with many alternative models fitting nominally or significantly better than the published one", and that "strong claims about population history from admixture graphs should only be made when all well-fitting and temporally plausible models share common topological features." Their protocol section is blunter: the ideal outcome, a model or cluster of topologically similar models fitting significantly better than all alternatives of the same complexity, "is almost never achieved for graphs with more than eight populations and three admixture events in our experience". The result is also unstable under the parsimony assumption itself — relaxing the constraint on the number of admixture events "can lead to qualitatively quite different equally well fitting topologies" — and AIC- and BIC-based comparison, which ignores variability across SNPs, "tend to overestimate our ability to differentiate competing models". The constructive residue is their proposal to report shared features across the set of well-fitting, temporally plausible models rather than a single graph.

```r
library(admixtools)

# Precompute blocked f2 from packedancestrymap. blgsize is the jackknife block
# size in Morgans and is the whole content of every standard error below.
extract_f2("aadr_v54.1_1240K", outdir = "f2", maxmiss = 0.0, blgsize = 0.05)
f2 <- f2_from_precomp("f2")

fit <- qpgraph(f2, example_graph, boot = 100)
fit$score; fit$worst_residual; fit$edges

# Automated search under temporal constraints, then compare the published model
# against the best found: a non-significant difference means the published
# topology is not identified by the data.
cons <- rbind(c("Denisovan", "Mbuti"))          # admits only plausible orders
found <- find_graphs(f2, numadmix = 3, stop_gen = 100, outpop = "Mbuti",
                     admix_constraints = cons)
best <- found[[which.min(sapply(found, `[[`, "score"))]]
cmp <- qpgraph_resample_multi(f2, list(example_graph, best$edges), nboot = 500)
compare_fits(cmp[[1]]$score_test, cmp[[2]]$score_test)   # p for the difference
```

## qpAdm

qpAdm tests whether a target T can be written as a mixture of n candidate sources, using a set of right (reference, outgroup) populations to supply the constraints. Fix one left population L<sub>1</sub> and one right population R<sub>1</sub> and form the matrix

X<sub>ij</sub> = f4(L<sub>1</sub>, L<sub>i</sub>; R<sub>1</sub>, R<sub>j</sub>), i = 2..n<sub>L</sub>, j = 2..n<sub>R</sub>.

The rank of X counts the minimum number of independent gene flows separating the left set from the right set, and the maximum possible rank is n<sub>L</sub> − 1 however many right populations are added: extra right populations add columns and therefore power, not rank. qpAdm computes the rank with and without the target. If adding T raises it, T shares drift with the right set that the sources cannot account for; if not, T can be modelled as a mixture of them. The weights come from the left null space of the low-rank factorisation, w·A = 0, and the test statistic is a likelihood ratio between the rank-deficient and full-rank factorisations, residuals weighted by the covariance of the vectorised f4 statistics.

Harney et al. (2021) are explicit about what the p-value is: qpAdm's proposed models "are the null models in the likelihood ratio tests", and a model is retained by *not* being rejected, so "qpAdm identifies a set of plausible models using what would be called Type II error in a standard statistical test." P-values are consequently not posterior probabilities of models, and ranking by p-value does not rank by truth: in their simulations the correct model carried the highest p-value in only 48% of replicates with the standard reference set. Their Discussion lists where the method misleads — co-analysing ancient and present-day data, including an extremely large number of reference populations, and histories involving extended gene flow, where "qpAdm may produce plausible admixture proportion estimates and P-values in cases where the population of interest was not formed via admixture, such as the case of continuous migration" — and emphasises that a model selected by rotation is the best model *given the samples available*. Damage at *differential* rates between target and source biases proportions and makes qpAdm over-stringent, which argues for uniform processing across a dataset rather than per-sample optimisation.

Published protocols differ in two dimensions that dominate performance. A **rotating** protocol moves candidate sources in and out of the right set so every population is used as both; a **non-rotating** protocol fixes the right set. A **distal** protocol requires the target's date to be contemporaneous with or later than both sources; a **proximal** protocol does not. Harney et al. recommended rotation — "the rotating strategy is better able to distinguish between plausible and implausible models, particularly when the potential source populations are closely related" — on a mostly tree-like 16-population simulation.

Flegontova et al. (2025, *Genetics* 2025, doi:10.1093/genetics/iyaf047) tested the same protocols on 13-population random admixture graphs with ten admixture events and on two-dimensional stepping-stone landscapes. Their abstract states that "false discovery rates of high-throughput qpAdm protocols exceed 50% for many parameter combinations". The stratified numbers are in their Results: distal models tested with either protocol gave the lowest median FDR, "from 16.4 to 31.2%"; "FDRs based on proximal models tested with the rotating protocol varied from 72.5 to 100% and grew significantly with increasing amount of data"; proximal non-rotating gave "medians from 52.1 to 57.7%". Their Discussion states the conclusion as "application of the proximal rotating protocol … without any attempt at temporal stratification of the 'right' and 'left' sets and of proxy sources and targets carries a risk of an FDR above 50%", with both distal protocols "around 20%".

The mechanism is not a high false-positive rate, and the distinction changes what the result licenses. In a random sample of 400 proximal and distal rotating models, 82.3% were inappropriate by their topological criteria, giving pre-study odds of 0.215; from that they estimate the proximal rotating protocol's FPR at 0.04-2.6% and its false-negative rate at 89.9-99.8%, and state that "the principal contributor to the high FDR values compromising historical interpretation of such screens for admixture is high FNR". True two-way models are rejected because real histories violate qpAdm's topological assumptions — most often through gene flow from a left population into a right one — and the investigator, having seen the simple model rejected, tests more complex models, which fit. Their commonest false-positive class, 50.9% of all false positives under that protocol, is exactly this: a target genuinely cladal with one source, whose cladality is falsely rejected, then "explained" by a two-way model whose weights lie in (0, 1) and which PCA and unsupervised `ADMIXTURE` both appear to support. Adding those two methods does not reduce the proximal rotating FDR appreciably, while distal protocols validated the same way fall to approximately zero.

Williams et al. (2024, *Genetics*, iyae110, 10.1093/genetics/iyae110), the companion study on recent historical-period demographies, qualifies this without softening it: average false-positive rates of about 0.25-0.28 with a p-value threshold alone, falling to about 0.10 once weights are constrained to [0, 1]. Against Harney et al.'s caution they find the true model carried the largest p-value in over 60% of simple simulations and over 90% of high-coverage complex ones — but in only 16% with the lowest-coverage data — and conclude that "ranking qpAdm models by P-values can offer valuable additional information for determining the true model." Ranking is therefore a weak diagnostic whose reliability must be established per dataset rather than assumed.

```bash
# Distal rotating protocol. The right set is rebuilt per model from the
# populations not used as sources, so each model's constraint set differs,
# which is why cross-model p-value comparison is not a like-for-like test.
cat > par.qpadm <<'EOF'
genotypename:   aadr.geno
snpname:        aadr.snp
indivname:      aadr.ind
popleft:        left.txt
popright:       right.txt
details:        YES
allsnps:        YES
EOF
qpAdm -p par.qpadm > target.2way.log
```

```r
# Same screen in admixtools2, with the temporal filter applied before fitting
# rather than after, and weights constrained on output.
sources  <- c("Anatolia_N", "WHG", "Steppe_EMBA", "Iran_N", "EHG", "CHG")
rights   <- c("Mbuti.DG", "Ust_Ishim.DG", "Kostenki14.SG", "MA1.SG",
              "Han.DG", "Papuan.DG", "Onge.DG", "Villabruna")
dates    <- readRDS("sample_dates.rds")   # median calBP per group
models   <- t(combn(sources, 2))
fits <- lapply(seq_len(nrow(models)), function(k) {
  s <- models[k, ]
  if (dates[["target"]] > min(dates[s])) return(NULL)   # distal filter
  qpadm(f2, left = c("target", s), right = setdiff(rights, s), target = "target")
})
ok <- Filter(function(z) !is.null(z) &&
             all(z$weights$weight > 0 & z$weights$weight < 1), fits)
```

## Archaic introgression mapping

Locating archaic ancestry in a specific genome is a different problem from testing whether it is present, and the method set splits on whether an archaic reference genome is required. Peede, Bañuelos, Medina Tretmanis, Miyagi and Huerta-Sánchez (2026, *Genome Res.* 36:239, 10.1101/gr.278993.124) survey it.

**Reference-free** methods identify segments by their statistical anomaly against an unadmixed control panel: unusual linkage of high-frequency variants absent from the control, and unusual divergence from it. S* (Plagnol and Wall, 2006, *PLoS Genet.* 2:e105) scores haplotypes on an LD-weighted function of such variants; `Sprime` (Browning et al., 2018, *Cell* 173:53) extends the framework to unphased data at population scale; `hmmix` (Skov et al., 2018, *PLoS Genet.* 14:e1007641) and `DAIseg` use HMMs over the same contrast; `ArchIE` learns the mapping from summary statistics (Ch. 96). These can in principle find introgression from a never-sequenced lineage, which is their reason for existing, and their segments are correspondingly defined by divergence from the control rather than identity to anything: a segment called archaic by S* is a segment unlike the control panel, and what it is *like* must be established afterwards.

**Reference-based** methods compare directly against a sequenced archaic genome. The conditional random field of Sankararaman et al. (2014, *Nature* 507, 10.1038/nature12961) combines match to the archaic reference, divergence from a control panel and segment length in a sequence model. `IBDmix` (Chen et al., 2020, *Cell* 180, 10.1016/j.cell.2020.01.012) computes a per-site LOD score for identity by descent between a modern individual and the archaic genome, accumulated by dynamic programming into maximal-scoring segments, and needs no modern control panel.

The control panel is where the shared assumption breaks. Every reference-free method, and the CRF, requires a population presumed free of the archaic ancestry sought, usually an African one; Peede et al. note this is now challenged by "mounting evidence of archaic gene flow into African populations". Chen et al. quantified the damage: masking sequence shared with Yoruba removes genuine Neanderthal segments from non-Africans, and because Africans share Neanderthal sequence disproportionately with Europeans — 7.2% of European segments shared exclusively with Africans against 2% of East Asian segments — masking depresses the European estimate more. Under `IBDmix` the East Asian excess over Europeans falls to 8%; re-masking the African-shared sequence reproduces the familiar 18%, and bootstrapping the Yoruba panel up from one individual reproduces the 20% figure above ten. The long-standing result that East Asians carry about 20% more Neanderthal ancestry than Europeans is, on this analysis, substantially an artefact of the control panel. The power of a reference-free caller is a decreasing function of a segment's presence in the control panel, so it is weakest exactly where the control assumption is most wrong.

**Incomplete lineage sorting** produces the same signal: a modern haplotype that coalesces with the archaic lineage before the population split is identical by descent with the archaic genome and carries no introgression. The only information separating the two is segment length — introgressed tracts are young and therefore long, ILS tracts old and short — so every caller's length threshold trades discarding real short tracts against admitting ILS, and recombination-rate variation makes a single genome-wide threshold wrong in both directions in different regions. `IBDmix`'s own limits are stated plainly: it cannot find unsequenced lineages, it needs population allele frequencies and therefore at least ten individuals, and the authors conclude it "will be difficult to apply IBDmix to individual genomes or ancient human samples, where the sample size is limited and estimates of allele frequencies and recombination rates are imprecise" — which excludes the low-coverage ancient individuals these methods are most often wanted for. Reference divergence matters too: the introgressing Neanderthal population was a sister lineage of the sequenced Altai individual, and Chen et al. report a small power loss when a non-introgressing lineage is the reference.

Peede et al.'s verdict on choosing among them is the one to carry: because no systematic benchmarking study has compared these methods' power and precision, "it is premature to broadly recommend one method over another." Quantified caller disagreement on the same data is in Ch. 96, and validating one caller's map against another's is circular.

```bash
# Genome-wide f4/D over all quartets, jackknifed in -k blocks (Dsuite,
# Malinsky, Matschiner and Svardal, 2021, Mol. Ecol. Resour. 21:584).
Dsuite Dtrios -k 100 -t species_tree.nwk cohort.vcf.gz sets.txt

# Reference-free segment calling: Sprime needs only an outgroup it presumes
# unadmixed, and its score threshold is the whole false-positive control.
java -jar sprime.jar gt=target.vcf.gz outgroup=yri.samples \
     map=plink.chr2.GRCh37.map chrom=2 minscore=1.5e5 out=chr2.sprime

# Reference-based: IBDmix takes the archaic genome and no modern control.
ibdmix -g merged.chr2.gt -s target.samples -a AltaiNea \
       -o chr2.ibdmix -d 4 -m 50000     # LOD >= 4, segments >= 50 kb
```

## What the record cannot tell you

**The sampling is on the inference target, not the method.** DNA survives in cold, dry, stable conditions, so the record is dense in northern Eurasia, thin across the tropics and nearly absent from humid regions where large populations lived for most of the Holocene. This is not measurement error that averages out with more samples: it is a non-random sample of the populations whose history is being reconstructed, and every statement about which lineages contributed to which is conditional on which were preservable. Harney et al.'s observation that qpAdm models get revised as new populations become available — in the Levant and in Sardinia — is the symptom. A fitted model names the best available proxy, and the gap between a proxy and an actual source is unbounded and unmeasurable.

**Dates carry uncertainty that propagates into every temporal claim.** The AADR reports calibrated 95.4% radiocarbon intervals with a posterior mean and standard deviation; where no radiocarbon date exists, the entry carries an archaeological range rounded to the nearest 50 or 100 years with a mean and standard deviation assuming a uniform distribution over it (Mallick et al., 2024). Distal qpAdm protocols — the only ones with tolerable false discovery rates — condition on the target post-dating both sources, so a protocol's correctness depends on date orderings frequently within each other's confidence intervals, and the uncertainty is rarely propagated. Genetic dating is better constrained but model-dependent: Iasi et al. (2024, bioRxiv 10.1101/2024.05.13.593955) date Neanderthal gene flow under an instantaneous-pulse model to 46,364 years ago (95.5% CI 45,682-47,045) and under an extended-pulse model to a mean of about 47,124 years ago (46,872-47,404) with a duration of about 6,832 years (2,044-9,968) — tight intervals around two different quantities, the duration's spanning a factor of five.

**Reference-set dependence is not a tuning parameter.** Harney et al. name the correlative hazard behind Flegontova et al.'s 20%-to-50% FDR range: a reference population that received gene flow from a source after that source's split from the target's ancestor violates the method's assumptions, and the sets that maximise power — right populations chosen to maximise f4 deviations among the left populations — are the sets most likely to violate them, because a deviation due to a tree-like topology and one due to left-to-right gene flow are indistinguishable.

**Graph topology is under-determined.** Maier et al. found alternative topologies fitting not significantly worse than the published model, and differing in qualitatively important ways, for every study they examined except one — and that one only under a parsimony assumption with no archaeological justification.

**And a fitted model is not an event.** A qpAdm model gives proportions of ancestry from proxy sources under an assumption — that each left population is strictly cladal with one true source — that the `admixtools` documentation calls unverifiable. A two-way model with weights 0.6 and 0.4 and p = 0.3 says that two sampled populations, standing in for unknown lineages, combine in those proportions in a way the chosen right set cannot reject. Continuous migration across a landscape produces fitting two-way models with interpretable-looking weights and no admixture event at all, and Flegontova et al. show on stepping-stone landscapes that models surviving a stringent feasibility criterion are selected for geometric symmetry of sources around the target rather than for historical correspondence — so that "qpAdm models are retained based on their geometric properties, but historically attested long-distance migrations are not expected to be aligned with them."
