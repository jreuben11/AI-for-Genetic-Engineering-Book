# Chapter 126 - Epitranscriptomics

- [Measurement, and why the ground truth is contested](#measurement-and-why-the-ground-truth-is-contested)
- [What nanopore modification calling actually delivers](#what-nanopore-modification-calling-actually-delivers)
- [Sequence-based prediction](#sequence-based-prediction)
- [Functional consequences](#functional-consequences)

RNA carries over 170 known chemical modifications. Four matter most for current computational work: N6-methyladenosine (m6A), the most abundant internal mRNA modification, deposited by the METTL3/METTL14 complex and read by YTH-domain proteins, affecting splicing, export, translation and decay; pseudouridine ($\psi$), an isomerisation of uridine that alters base-pairing thermodynamics and is central to mRNA therapeutics; 5-methylcytosine (m5C); and adenosine-to-inosine editing (A-to-I) by ADAR, which is read as G by the ribosome and by sequencing and therefore recodes protein sequence.

For engineering the stakes are concrete. N1-methylpseudouridine (m1$\psi$) substitution in therapeutic mRNA reduces innate immune activation and increases translation, and every structure prediction and UTR design model in Ch. 123 was calibrated on unmodified RNA, so a design validated computationally may fold differently in the molecule actually manufactured.

## Measurement, and why the ground truth is contested

Three measurement classes exist, and no two of them agree closely.

**Antibody-based enrichment.** m6A-seq/MeRIP-seq immunoprecipitates fragmented RNA with an anti-m6A antibody and sequences the enriched fraction, giving ~100 nt resolution peaks rather than single sites. miCLIP adds UV crosslinking to produce single-nucleotide signatures. Antibody specificity is the limiting factor; cross-reactivity with m6Am at the cap and with other methylated adenosines is documented, and peak calling against an input control carries all the usual enrichment-assay biases.

**Chemical and enzymatic conversion.** These give single-base resolution and quantitative stoichiometry by converting the modified base to something that reads differently in sequencing. GLORI deaminates unmodified adenosines with glyoxal and nitrite, leaving m6A intact, so m6A reads as A and unmodified A reads as G; eTAM-seq achieves the same by enzymatic deamination. For pseudouridine, BID-seq uses bisulfite to induce deletions at $\psi$ sites, and PRAISE uses bisulfite with a reverse-transcription readout, both giving quantitative fractions. These are the current reference methods and are what sequence-based and nanopore methods are benchmarked against.

**Direct detection from raw nanopore signal.** A modified base perturbs the ionic current as the RNA translocates through the pore, so modifications can in principle be read directly from a native RNA molecule without conversion or amplification, simultaneously with the sequence and on the same read — which uniquely allows per-molecule co-occurrence of modifications on the same transcript, and isoform-resolved modification calling (Ch. 25).

## What nanopore modification calling actually delivers

The RNA004 chemistry and Dorado's modified-base models are the current standard, and a controlled comparison against conversion-based ground truth gives a clear picture of the regime they operate in.

Benchmarked on HEK293T against GLORI and HeLa against eTAM-seq (PMC11838592) (exonic DRACH sites, $\geq$10% modification ratio, $\geq$10$\times$ coverage), with in-vitro-transcribed RNA as a modification-free negative control:

| Metric (m6A, default thresholds) | Dorado | m6Anet v2.1.0 |
|---|---|---|
| Per-site recall | ~92% | ~52% |
| Stoichiometry Spearman $\rho$ vs. ground truth | ~0.89 | ~0.72 |
| Per-read FPR on IVT | ~3% | ~10% |
| Per-site FPR on IVT | ~7.7% | ~33% |
| Estimated per-site FDR | ~40% | ~80% |
| IVT-WT site-level correlation | 0.18-0.24 | 0.79-0.80 |

Three readings follow.

Recall and stoichiometry are good. Dorado recovers ~92% of conversion-validated sites and its stoichiometry estimates correlate at $\rho \approx 0.89$ with the chemical reference, which is enough for quantitative comparisons between conditions at known sites.

False discovery is high. At default thresholds the estimated per-site FDR is ~40%, meaning roughly two in five called sites are not real. For discovery of novel modification sites this is disqualifying without orthogonal validation; for quantifying known sites it is irrelevant, because the site list comes from elsewhere. The distinction between these two use cases decides whether the method is usable.

The IVT-WT correlation column identifies the failure mechanism. Dorado's calls on in-vitro-transcribed RNA correlate only 0.18-0.24 with its calls on wild-type RNA, so its false positives are largely random with respect to real modification. m6Anet's IVT calls correlate 0.79-0.80 with its WT calls — its false positives occur at the same sites as its true positives, which means it is responding to sequence context rather than to modification, and that its WT calls are substantially explained by motif preference. The same pattern appears in m6Anet's cross-cell-line correlation (0.87 against Dorado's 0.63): high consistency that reflects a model reading the same motifs in both cell lines rather than measuring cell-specific biology. A model whose false positives are reproducible is more dangerous than one whose false positives are noisy, because reproducibility reads as reliability.

Pseudouridine is worse. Dorado's per-read FPR on IVT is 1.77% (HEK293T) and 1.85% (HeLa) — low in absolute terms — but because true $\psi$ sites are rare in human transcriptomes, the FDR approaches 100%. This is a base-rate problem, not a model-quality problem, and no threshold adjustment fixes it: at a 2% false positive rate against a true site frequency well below 2%, calls are dominated by errors. $\psi$ discovery from nanopore signal alone is not currently viable, and the authors recommend orthogonal validation for every site.

Both tools show motif-dependent false positives, with Dorado's varying by 5-mer context and m6Anet's showing stronger motif heterogeneity. A practical post-filter is a blacklist of recurrent IVT false positives.

```python
# Operational pattern for nanopore modification calling: an IVT control is not
# optional, and the blacklist it produces is the main FDR control available.
import pysam, collections

def site_rates(bedmethyl_path, min_cov=10):
    """Parse Dorado's bedMethyl output into {(chrom, pos, strand): (frac, cov)}."""
    out = {}
    with open(bedmethyl_path) as fh:
        for line in fh:
            f = line.split()
            chrom, start, strand, cov, frac = f[0], int(f[1]), f[5], int(f[9]), float(f[10])
            if cov >= min_cov:
                out[(chrom, start, strand)] = (frac / 100.0, cov)
    return out

def ivt_blacklist(ivt_rates, frac_cut=0.05):
    """Sites called modified in in-vitro-transcribed RNA cannot be modified."""
    return {k for k, (frac, _) in ivt_rates.items() if frac >= frac_cut}

def filtered_calls(wt_rates, blacklist, frac_cut=0.10):
    return {k: v for k, v in wt_rates.items()
            if v[0] >= frac_cut and k not in blacklist}

def fdr_estimate(wt_rates, ivt_rates, frac_cut=0.10):
    """Crude site-level FDR: IVT calls over WT calls at the same threshold."""
    n_wt  = sum(1 for f, _ in wt_rates.values()  if f >= frac_cut)
    n_ivt = sum(1 for f, _ in ivt_rates.values() if f >= frac_cut)
    return n_ivt / max(n_wt, 1)
```

The IVT control must be sequenced in the same run chemistry and ideally the same flow cell batch, because the current-level deviations the model keys on are sensitive to pore chemistry and translocation speed. A published FDR figure for one chemistry does not transfer to another.

## Sequence-based prediction

Predicting modification sites from sequence alone — SRAMP, DeepM6ASeq, and more recently RNA language model heads and multi-task models such as RNA Zoo (bioRxiv 10.64898/2026.12.13.773717) and RNAProfile-Q (bioRxiv 10.64898/2026.12.09.772736) — is a different claim from measurement, and its ceiling is set by how much of modification placement sequence determines.

m6A deposition requires a DRACH consensus (D = A/G/U, R = A/G, H = A/C/U), but DRACH occurs roughly every 50 nt in the transcriptome while m6A sites number in the tens of thousands. The motif is necessary and massively insufficient. The additional determinants are secondary structure, binding of the METTL3/METTL14 complex and its cofactors, proximity to stop codons and long internal exons, transcription rate, and cell state — several of which are not inferable from the local sequence. A sequence-only model therefore predicts the *propensity* of a site to be modified in some cell type, not whether it is modified in a given sample, and its measured performance depends heavily on how the negative set was constructed: DRACH-matched negatives give far lower and far more honest numbers than random-position negatives (Ch. 122).

The stratification to demand of any such model is performance on DRACH-matched negatives within the same transcript, which removes both motif content and gene identity as explanations.

## Functional consequences

The eventual goal is predicting what a modification does, not where it is. Models attempt three readouts.

*Stability.* m6A recruits YTHDF proteins and accelerates decay; a model predicting half-life from sequence plus modification state is the standard formulation, trained on metabolic labelling data (SLAM-seq, TimeLapse-seq).

*Translation.* m6A in the 5' UTR can permit cap-independent initiation; m1$\psi$ increases translation of therapeutic mRNA. Translation-efficiency models (Ch. 123) are beginning to take modification state as an input, which is required for them to be valid on modified therapeutic constructs.

*Splicing.* m6A near splice sites modulates usage, which places epitranscriptomics in the same prediction problem as Ch. 123's splice models. None of SpliceAI, Pangolin or AlphaGenome takes modification state as an input, since all predict from DNA.

That last point is the structural limitation of the whole DNA-to-function modelling programme for this layer: modification state is not encoded in DNA, it is a property of the transcript in a particular cell at a particular time, and no sequence-to-function model trained on genomic DNA can represent it. Where it matters — therapeutic mRNA design above all — the modification must enter the model as an explicit input alongside sequence, and the training data must come from measurements on modified RNA.
