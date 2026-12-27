# Chapter 29 - The Telomere-to-Telomere Era

- [What a linear reference omitted](#what-a-linear-reference-omitted)
  - [Segmental duplications](#segmental-duplications)
  - [Satellite arrays](#satellite-arrays)
  - [Ribosomal DNA](#ribosomal-dna)
  - [Acrocentric short arms](#acrocentric-short-arms)
- [Why CHM13](#why-chm13)
- [The data requirements for automated T2T assembly](#the-data-requirements-for-automated-t2t-assembly)
  - [The accuracy-length tradeoff](#the-accuracy-length-tradeoff)
  - [Coverage targets](#coverage-targets)
  - [Phasing information](#phasing-information)
  - [Where the automated pipeline still fails](#where-the-automated-pipeline-still-fails)
- [Reference semantics after T2T](#reference-semantics-after-t2t)

A reference genome is a coordinate system. GRCh38 is a good one for the 92% of the human genome that can be reached with Sanger-sequenced BAC clones and short reads, and it is undefined for the rest. The undefined fraction is not randomly distributed: it is exactly the fraction where sequence is repeated, and repetition is what defeats both clone-based physical mapping and short-read assembly. T2T-CHM13 (Nurk et al., *Science*, 2022) closed that fraction for one haploid human genome, and the methods developed to do it (Ch. 24, Ch. 30) are now the standard route to any new reference-grade assembly.

## What a linear reference omitted

GRCh38 contains 120.31 Mbp of gap bases distributed over 949 contigs, plus model sequences standing in for regions whose true content was known to be repetitive but unknown in detail. Regions the GRC flagged as having potential assembly issues covered 230.43 Mbp, about 8% of the assembly. T2T-CHM13 has no gap bases, 24 contigs, and 8.18 Mbp flagged as potentially issue-bearing, about 0.3%; every chromosome except Y is gapless.

The 238 Mbp of sequence that CHM13 adds or corrects relative to GRCh38 is not uniformly distributed over those categories. By the *Science* 2022 accounting it is 76% centromeric satellite, 19% non-satellite segmental duplication, and 4% ribosomal DNA. A tighter figure is the 182 Mbp of CHM13 that has no primary alignment to GRCh38 at all, which the abstract rounds to "nearly 200 million bp". Total nuclear sequence is 3,054,815,472 bp against 2.92 Gbp for GRCh38, a 4.5% increase.

| Metric | GRCh38 | T2T-CHM13 | Source |
|---|---|---|---|
| Nuclear bases | 2.92 Gbp | 3.055 Gbp | Nurk et al. 2022, Table 1 |
| Gap bases | 120.31 Mbp | 0 | same |
| Contigs | 949 | 24 | same |
| Flagged issue regions | 230 (230.43 Mbp, ~8%) | 46 (8.18 Mbp, ~0.3%) | same |
| Segmental duplication bases | 151.71 Mbp (5.00%) | 201.93 Mbp (6.61%) | same |
| Segmental duplication count | 24,097 | 41,528 | same |
| RepeatMasker satellite bases | 76.51 Mbp | 150.42 Mbp | same |
| Genes (all biotypes) | 60,090 | 63,494 | same |
| Protein-coding genes | 19,890 | 19,969 | same |

The gene counts deserve care: 3,604 genes are CHM13-exclusive, of which only 140 are protein-coding, and most of those are putative paralogs arising inside newly resolved duplications. Within regions having no primary GRCh38 alignment there are 1,956 genes, 99 of them protein-coding. The clinical argument for T2T references is therefore not primarily "new genes" but "correct copy number and correct sequence for genes that were already annotated in collapsed or duplicated form".

### Segmental duplications

A segmental duplication (SD) is a sequence block of at least 1 kbp present in two or more genomic copies at at least 90% identity. SDs break assemblers for a specific, quantifiable reason. Two copies of an SD differ only at paralogous sequence variants (PSVs), the positions where the duplicate copies have diverged since duplication. If the per-base divergence between copies is $d$ and a read has length $\ell$, the expected number of PSVs in that read is $\ell d$, and if the read's own per-base error rate is $\varepsilon$, a PSV can be used as a marker only when $\varepsilon \ll d$. At $d = 10^{-4}$ (identity 99.99%) a 20 kbp HiFi read carries an expected two PSVs, against an expected 20 errors at QV 30. The duplication is then invisible to overlap-based methods: reads from distinct copies look like reads from the same locus, and the assembler collapses them into one, deleting a copy and inflating coverage over the survivor.

CHM13 resolved 41,528 SDs against GRCh38's 24,097, and almost all of the gain is in the high-identity tail. Loci of specific interest, including the *SMN1*/*SMN2* pair, the *TSPY* array on chrY, the *NOTCH2NL* paralogs and the chr1q21 and 16p11 regions, sit in that tail.

### Satellite arrays

Human centromeres are built from alpha satellite: a 171 bp monomer, organized into higher-order repeats (HORs) of a chromosome-specific number of monomers, those HOR units themselves tandemly repeated across megabases. Divergence between adjacent HOR copies within an active array can be below 0.1%, and the array can exceed 3 Mbp. Both terms of the resolvability condition fail at once: the repeat unit length (a few kbp) is shorter than a HiFi read so a read does not span unique flanks, and the inter-copy divergence is at or below the HiFi error rate so markers are unusable. Pericentromeric HSat1, HSat2 and HSat3 arrays behave similarly with different monomer periods.

The T2T-Y assembly (Rhie et al., *Nature*, 2023) makes the scale concrete. T2T-Y for HG002 is 62,460,029 bp with no gaps, against 57,264,655 bp for GRCh38-Y of which 30,812,366 are N. The Yq12 heterochromatic block alone holds over 20 Mbp of DYZ1 (a Y-specific HSat3 subfamily built from roughly 3.6 kbp nested tandem repeats) and 14 Mbp of DYZ2 (HSat1B, roughly 2.5 kbp unit), interspersed in 86 blocks with DYZ1 block sizes from 80 to 1,600 kbp (median 370 kbp) and DYZ2 blocks from 20 to 1,200 kbp (median 230 kbp). T2T-Y adds 110 genes, 41 protein-coding, of which 38 are additional *TSPY* copies; the *TSPY* array is 931 kbp with 45 intact protein-coding copies and a roughly 20.2 kbp composite repeat unit per gene, and copy number across 187 Simons Genome Diversity Project samples ranges from 10 to 40.

### Ribosomal DNA

The 45S rDNA unit is roughly 45 kbp and occurs in tandem arrays on the short arms of the five acrocentric chromosomes (13, 14, 15, 21, 22). CHM13 carries 219 complete rDNA copies totalling 9.9 Mbp, with array sizes from 0.7 Mbp (chr14) to 3.6 Mbp (chr13). Diploid copy number in CHM13 is roughly 400 by Illumina coverage, 409 ± 9 by droplet digital PCR, against a population mean of 315 ± 104. rDNA is the hardest of the four categories because copy number is both individual-specific and somatically variable, the unit is long enough that a HiFi read rarely spans it with unique flanks, and inter-unit divergence is low. rDNA arrays remain the single largest unresolved category in current T2T assemblies.

### Acrocentric short arms

The short arms of chromosomes 13, 14, 15, 21 and 22 carry no known protein-coding genes besides the rDNA, were represented in GRCh38 almost entirely by N, and in CHM13 total 66.1 Mbp (chr14 smallest at 10.1 Mbp, chr15 largest at 16.7 Mbp). Resolving them revealed that they are not five independent sequences: the HPRC analysis of acrocentric short arms (Guarracino et al., *Nature*, 2023) found pseudo-homologous regions shared between heterologous acrocentrics, consistent with ongoing recombination between non-homologous chromosomes. That result is only visible once the arms are assembled, and it is the clearest example of a biological finding gated entirely on assembly completeness.

## Why CHM13

CHM13hTERT is a cell line derived from a complete hydatidiform mole: a conceptus formed from a single sperm genome duplicated, carrying 46,XX and effectively no heterozygosity. The assembly problem it poses is therefore haploid. Every bubble in the assembly graph is a repeat or an error rather than a haplotype difference, so the entire question of phasing (Ch. 30) is removed and the full read depth supports a single consensus. This is why the first complete human genome was a mole and not a person, and why its completion did not by itself demonstrate that diploid T2T assembly was tractable. It also explains why CHM13 lacks a Y: T2T-CHM13v2.0 supplies chrY from HG002, assembled separately.

The input data for CHM13 were deliberately redundant: roughly 30x PacBio HiFi, roughly 120x Oxford Nanopore ultra-long, roughly 100x PCR-free Illumina, roughly 70x Illumina/Arima Hi-C, plus Bionano optical maps and Strand-seq. Observed mean coverages were 34.70 ± 7.03 for HiFi and 116.16 ± 16.96 for ONT. Estimated consensus accuracy after polishing and curation was about one error per 10 Mbp, and manual curation of v0.9 corrected 4 large and 993 small errors, which is the clearest available statement of how much of the original result was not automated.

## The data requirements for automated T2T assembly

### The accuracy-length tradeoff

The entire architecture of modern T2T assembly follows from one observation: no single sequencing technology satisfies both conditions required to resolve a repeat.

A repeat instance of length $L$ is resolved unconditionally by a read that spans it together with unique sequence on both flanks, which requires $\ell > L + 2u$ for some anchoring length $u$. When no read is that long, resolution requires markers: positions where the repeat copies differ, observable above the read error rate. Treating PSVs as a Poisson process of rate $d$ along the read, the probability that a read of length $\ell$ carries at least one marker is

$$P(\text{at least one PSV}) = 1 - e^{-\ell d},$$

and a marker is usable only when the read error rate $\varepsilon$ is low enough that an observed mismatch is more likely a PSV than an error. With $c$ reads covering a position, the posterior odds that a variant site is real rather than an error scale as $(d/\varepsilon)$ per observation, so the practical requirement is $\varepsilon \ll d$ rather than merely $\varepsilon < d$.

```python
import numpy as np

def marker_resolvable(repeat_len_kb, divergence, read_len_kb, read_err, cov):
    """Probability a read carries >=1 PSV, and whether PSVs are callable at
    the given per-base error rate and coverage.

    divergence: per-base divergence between repeat copies (PSV rate)
    read_err:   per-base read error rate (10^(-QV/10))
    """
    ell = read_len_kb * 1e3
    p_marker = 1.0 - np.exp(-ell * divergence)
    # A site is callable when the expected count of PSV-supporting reads
    # exceeds the expected count of coincident errors by a wide margin.
    # Expected true-PSV support at a divergent site: cov/2 (one copy).
    # Expected error support at a non-divergent site: cov * read_err / 3.
    snr = (cov / 2.0) / max(cov * read_err / 3.0, 1e-12)
    spanning = ell > repeat_len_kb * 1e3 + 2 * 5e3   # 5 kb anchors
    return p_marker, snr, spanning

# (repeat unit kb, divergence, read kb, read error, coverage)
CASES = {
    "HiFi 20kb Q30 / SD 99.9%":      (30,  1e-3, 20,  1e-3, 40),
    "HiFi 20kb Q30 / SD 99.99%":     (30,  1e-4, 20,  1e-3, 40),
    "HiFi 20kb Q30 / aSat HOR":      (6,   1e-4, 20,  1e-3, 40),
    "ONT-UL 150kb 2% / SD 99.9%":    (30,  1e-3, 150, 2e-2, 40),
    "ONT-UL 150kb 2% / aSat HOR":    (6,   1e-4, 150, 2e-2, 40),
    "ONT-UL 150kb 2% / rDNA unit":   (45,  1e-4, 150, 2e-2, 40),
}
for name, (lrep, d, rl, e, cov) in CASES.items():
    p, snr, span = marker_resolvable(lrep, d, rl, e, cov)
    print(f"{name:30s} P(marker)={p:.3f}  SNR={snr:6.1f}  spans_unit={span}")
```

The marker SNR in this model reduces to $3/(2\varepsilon)$ and is therefore a per-technology constant: 1500 for HiFi at QV 30, 75 for ONT at 2%. It is the ratio by which a true variant site outvotes a coincident-error site, and it sets how confidently a single mismatch can be called a PSV at all. The identity limit is set separately, by $\varepsilon \ll d$ together with $P(\text{marker})$.

The two technologies then split as follows. HiFi at 20 kbp carries an expected 20 PSVs at $d = 10^{-3}$ and an expected 2 at $d = 10^{-4}$, against $\varepsilon = 10^{-3}$, so it discriminates paralogs reliably to roughly 99.9% identity and marginally beyond. ONT-UL at 150 kbp is near-certain to carry markers at any of these divergences, but at $\varepsilon = 2 \times 10^{-2}$ the markers are two orders of magnitude below the error rate and single-read base-level discrimination of 99.9%-identical copies is unavailable.

The `spans_unit` column needs reading with care, because spanning a repeat *unit* is not spanning a repeat. A 20 kbp HiFi read does span a 6 kbp alpha-satellite HOR unit plus 5 kbp either side, and this buys nothing, because the 5 kbp either side is further HOR copies rather than unique anchors: the array is megabases of units at sub-0.1% divergence, so no read of any current length spans it with unique flanks. The anchoring condition is satisfied only at an array's boundaries. Inside the array the problem is pure marker discrimination, which is where HiFi's 1500 helps and ONT's 75 does not, and where even HiFi's $\varepsilon = 10^{-3}$ sits at or above the inter-copy divergence.

The resolution is to use each technology for the role it supports: build a base-accurate graph from HiFi, and use ONT ultra-long reads only to choose paths through that graph. Both Verkko and hifiasm (UL) implement exactly this division (Ch. 30), differing in the graph formalism (multiplex de Bruijn against double string graph) rather than in the principle. Neither technology's reads are used for the other's job, which is why T2T assembly remains a hybrid problem and why improvements in one technology alone do not collapse it.

### Coverage targets

| Assembly | HiFi | ONT-UL | Phasing data | Outcome | Source |
|---|---|---|---|---|---|
| T2T-CHM13 v1.1 | ~30x | ~120x | n/a (haploid) | gapless, ~1 error/10 Mbp, heavy manual curation | Nurk et al. 2022 |
| T2T-Y (HG002) | ~60x haploid | ~90x (>100 kb) | n/a (single-copy) | gapless 62.46 Mbp, semi-manual | Rhie et al. 2023 |
| Verkko HG002 full | 105x | 85x | trio Illumina | 27 chromosomes in single scaffolds; 20/46 diploid chromosomes gapless at 99.9997%; QV 55.77 | Rautiainen et al. 2023 |
| Verkko HG002 downsampled | 35x | 60x | Hi-C only | 9 chromosomes in single scaffolds | Rautiainen et al. 2023 |
| T2T-HG002 v1.1 (Q100) | ~170x | ~209x | trio Illumina + Strand-seq + Hi-C | 6.0 Gbp diploid, Merqury QV 68.9 (Q76.2 with 21-mers) | Hansen, Dwarshuis et al. 2025 |

The practical reading of this table is that 30-40x HiFi and 50-60x ONT-UL produce a good assembly, and that pushing to T2T completeness has historically required two to five times that, plus phasing data, plus curation. The Verkko downsampling experiment is the most useful single data point for planning, since it isolates the coverage effect: dropping from 105x/85x with trio phasing to 35x/60x with Hi-C alone took chromosomes resolved into single scaffolds from 27 to 9.

ONT-UL coverage is misleading unless the length distribution is stated. What matters is coverage in reads above a length threshold, typically 100 kbp, since reads below it contribute little that HiFi does not already provide. Reported "ultra-long coverage" figures should be read as N-fold coverage in reads >100 kbp; hifiasm (UL) benchmarking filtered to >100 kbp for high-coverage HPRC Year-2 samples and >50 kbp for lower-coverage Year-1 samples.

### Phasing information

Three sources of phasing information are in routine use, and they are not interchangeable.

**Parental short reads (trio).** Counting k-mers in each parent's Illumina data and taking the set difference yields *hapmers*, k-mers present in exactly one parent (Ch. 30). Hapmers assign graph nodes to a parental haplotype with an absolute, globally consistent label, so phase blocks never need to be stitched and switch errors are detectable against the parental data directly. This is the strongest signal available and the one behind every published Q55-plus diploid human assembly. It requires both parents to be sequenced, which rules it out for most samples, and it provides no information in regions where the child is homozygous, since no hapmer distinguishes the haplotypes there.

**Hi-C.** Proximity ligation gives long-range contact frequencies within a chromosome (Ch. 8). Phasing from Hi-C partitions graph nodes into two groups by contact affinity, which is a *relative* assignment: the two haplotypes are separated but not labelled maternal or paternal, and the partition is per-chromosome rather than genome-wide. Contact decay with genomic distance means phasing confidence falls across long homozygous tracts, and at centromeres, where contact maps are both sparse and structurally atypical, it degrades further. The Verkko paper's gfase-phased benchmarks and the hifiasm (UL) comparison both show Hi-C phasing leaving sequence unassigned to either haplotype, concentrated in sex chromosomes of male samples but present on autosomes as well.

**Strand-seq.** Single-cell template-strand sequencing recovers the parental template strand orientation of each chromosome in each cell, giving directional information that identifies inversions and misorientations and supports scaffolding across regions with no other signal. T2T-CHM13 and T2T-HG002 v1.1 both used it, the latter specifically to scaffold across rDNA arrays. It requires single-cell library preparation on dividing cells, so it does not apply to most archival samples.

A fourth input, Bionano optical mapping, provides megabase-scale label-pattern maps useful for detecting large structural errors and for scaffolding. Its role in current pipelines is validation rather than construction, since ONT-UL now covers the length scale Bionano used to own.

### Where the automated pipeline still fails

Automated T2T assembly is not yet automatic, and the places where it is not are specific.

rDNA arrays remain unresolved. In T2T-HG002 v1.1, 3,172 low-confidence regions cover 38.8 Mbp (0.65% of the 6.0 Gbp diploid assembly), and roughly 86.3% of that low-confidence sequence is rDNA arrays flagged in their entirety; excluding rDNA, 99.9% of the genome is covered by high-confidence benchmark regions. Any assembler that emits a continuous rDNA array is emitting a plausible-looking sequence with a copy number it cannot have determined from the data.

Long homozygous tracts defeat non-trio phasing. Where the two haplotypes are identical over a span longer than the phasing signal's range, there is nothing to phase, and the assembler must either emit a single collapsed path (correct, but breaks the per-haplotype scaffold) or guess. Hi-C-phased assemblies characteristically carry unassigned sequence for this reason.

Satellite arrays assemble but are not thereby correct. A gapless centromeric array in an assembly means that some path through the HOR tangle was chosen, not that it was the right one. Validation requires orthogonal data: Strand-seq orientation, coverage uniformity in ONT-UL alignments, and in CHM13's case targeted manual inspection (Ch. 32).

Consensus accuracy inside satellite is systematically worse than genome-wide figures imply. A headline QV computed over the whole assembly is dominated by the 90% of the genome that is unique sequence; the error rate in a HSat3 block is not that number. Any accuracy figure quoted for a T2T assembly needs the region stratification alongside it, which is the argument Ch. 32 develops in full.

## Reference semantics after T2T

Switching coordinate systems is not free. CHM13 coordinates are not GRCh38 coordinates, every annotation set, variant database and clinical pipeline keyed to GRCh38 positions requires liftover, and liftover fails precisely in the regions CHM13 added, since those have no GRCh38 counterpart to lift from. The practical consequence is that T2T-CHM13 has been adopted first as an *analysis* reference, used alongside GRCh38, rather than as a replacement coordinate system. The deeper consequence is that a single complete genome, however accurate, is still one sample: the regions CHM13 revealed are also the regions most variable between individuals, with rDNA copy number spanning roughly 10 to 40 copies for *TSPY* and a factor of several for 45S arrays. A complete linear reference makes the case for a graph reference stronger, not weaker, which is where Ch. 34 and Ch. 35 pick up.
