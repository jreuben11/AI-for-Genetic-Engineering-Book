# Chapter 55 - Liquid Biopsy and Residual Disease

- [How much material there is](#how-much-material-there-is)
- [Limit of detection from sampling statistics](#limit-of-detection-from-sampling-statistics)
  - [A Bayesian detection test](#a-bayesian-detection-test)
- [Fragmentomics](#fragmentomics)
  - [Fragment length](#fragment-length)
  - [End motifs](#end-motifs)
  - [Nucleosome footprints](#nucleosome-footprints)
- [Methylation-based detection](#methylation-based-detection)
- [Tumour-informed and tumour-naive MRD](#tumour-informed-and-tumour-naive-mrd)
- [Clonal haematopoiesis as the dominant confounder](#clonal-haematopoiesis-as-the-dominant-confounder)
- [Statistics of early-detection screening](#statistics-of-early-detection-screening)

Cell-free DNA (cfDNA) is the double-stranded DNA circulating in plasma, released mainly by apoptotic cells and protected from nuclease digestion by the histone octamer, which is why its length distribution peaks at the nucleosomal unit. In a person without cancer almost all of it is haematopoietic. In a person with cancer some fraction is circulating tumour DNA (ctDNA), and every clinical question about it reduces to measuring that fraction, or deciding whether it is non-zero, from a few millilitres of plasma.

Three properties set the difficulty. The quantity of material is fixed by physiology and cannot be increased by sequencing harder. cfDNA from tumour and from blood cells is chemically identical, so discrimination rests entirely on sequence, methylation or fragmentation differences. And the dominant non-tumour source, clonal haematopoiesis, carries mutations in exactly the genes that cancer panels target.

## How much material there is

A haploid human genome of roughly 3.1 Gb has a mass of about 3.3 pg: $3.1\times10^9$ base pairs at approximately 650 g/mol per base pair, divided by Avogadro's number. Plasma cfDNA concentration $c$ (ng/mL) over plasma volume $V$ (mL) therefore yields

$$N_{\mathrm{GE}} = \frac{1000\,c\,V}{3.3}$$

haploid genome equivalents. Across MRD studies the median cfDNA concentration at the first post-treatment draw ranged from 3.0 to 10.8 ng/mL with a pooled median of 4.3 ng/mL, which is about 1,303 haploid genome equivalents per millilitre (Moding et al., *Cancer Discov.* 2021, PMC8976700). A 10 mL blood collection tube yields roughly 4 to 5 mL of plasma and therefore about 4,000 to 8,000 genomes, the figure Kurtz et al. (*Nat. Biotechnol.* 2021, PMC8678141) give as the ceiling on assay input.

Not all of those molecules become sequenced observations. Ligation-based cfDNA library preparation converts a fraction $\varepsilon$ of input molecules into unique, deduplicated families, typically well under half. Duplex consensus calling, which requires both strands of the same original molecule to be observed, is far more costly: Kurtz et al. measured recovery of only about 19 percent of unique cfDNA fragments. The number of informative molecules interrogated at a given locus is $N = \varepsilon N_{\mathrm{GE}}$, and this is the quantity that bounds detection.

## Limit of detection from sampling statistics

Let $\theta$ be the mutant allele fraction in plasma at a tracked locus, related to the fraction of tumour-derived molecules by mutation multiplicity and local copy number exactly as for tissue VAF (Ch. 53); for a clonal heterozygous SNV in a diploid region $\theta$ is half the tumour fraction. Two distinct regimes limit detection, and which one binds depends on the number of tracked variants.

**Molecule-limited regime.** With $N$ informative molecules per locus and $V$ tracked loci, the number of mutant molecules available to be observed is $\mathrm{Poisson}(VN\theta)$ when the loci are independent. If a single supporting molecule sufficed, detection at 95 percent probability would require $VN\theta \ge -\ln(0.05) \approx 3.0$, so

$$\theta_{95}^{\mathrm{mol}} = \frac{3.0}{V N}.$$

This is a hard floor: no amount of sequencing depth moves it, because it is set by how many tumour molecules were in the tube. Doubling plasma volume halves it; doubling read depth does not change it at all. It is also the reason tumour-informed assays track tens to thousands of variants rather than one, since $V$ enters the floor linearly.

**Error-limited regime.** A single supporting molecule does not suffice, because sequencing and library chemistry produce false mutant observations. Write $e$ for the residual per-base error rate after consensus calling. The background count summed over tracked loci is $\mathrm{Poisson}(\Lambda_0)$ with $\Lambda_0 = VNe$, and a sample is called positive when the observed mutant count $k$ exceeds a threshold $k_\alpha$, the smallest integer with $\Pr(K \ge k_\alpha \mid \Lambda_0) \le \alpha$. The limit of detection is the $\theta$ at which $\Pr(K \ge k_\alpha \mid \Lambda_0 + VN\theta) = 0.95$. As $V$ grows, $\Lambda_0$ grows with it, the threshold rises, and the two regimes trade off: a larger panel buys molecules but also buys background.

The measured error rates fix the scale. Kurtz et al. report a single-substitution background of about $3.3 \times 10^{-5}$ for iDES-enhanced CAPP-Seq and about $1.2 \times 10^{-5}$ for duplex sequencing, against about $8.0 \times 10^{-7}$ for doublet phased variants (two substitutions on the same cfDNA fragment) and about $3.4 \times 10^{-8}$ for triplets. A **phased variant** is two or more somatic mutations in *cis* within about 170 bp, one cfDNA fragment. Requiring both non-reference bases on one molecule suppresses error multiplicatively, as duplex sequencing does, but without duplex's 81 percent loss of molecules, because both events are read from the same read pair. This is why the ordering of assay sensitivity does not follow the ordering of error rates.

```python
"""Limit-of-detection model for ctDNA assays: genome equivalents from plasma
volume, the molecule-limited floor, and the error-limited LOD95 under a
one-sided Poisson threshold test.
"""

import jax
import jax.numpy as jnp
from jax.scipy.stats import poisson

jax.config.update("jax_enable_x64", True)

PG_PER_HAPLOID_GENOME = 3.3


def genome_equivalents(conc_ng_per_ml, plasma_ml):
    """Haploid genome equivalents in a plasma aliquot."""
    return 1000.0 * conc_ng_per_ml * plasma_ml / PG_PER_HAPLOID_GENOME


def informative_molecules(conc_ng_per_ml, plasma_ml, conversion):
    return conversion * genome_equivalents(conc_ng_per_ml, plasma_ml)


def molecule_limited_lod(n_molecules, n_variants, power=0.95):
    """Smallest allele fraction at which at least one mutant molecule is
    present with probability `power`. Independent of sequencing depth."""
    return -jnp.log1p(-power) / (n_variants * n_molecules)


def _survival(k, lam):
    """Pr(K >= k) for K ~ Poisson(lam), k integer >= 0."""
    return 1.0 - poisson.cdf(k - 1, lam)


def detection_threshold(lam0, alpha=0.01, k_max=200):
    """Smallest k with Pr(K >= k | background) <= alpha."""
    ks = jnp.arange(1, k_max + 1)
    tail = jax.vmap(lambda k: _survival(k, lam0))(ks)
    ok = tail <= alpha
    return jnp.where(jnp.any(ok), ks[jnp.argmax(ok)], k_max)


def error_limited_lod(n_molecules, n_variants, error_rate,
                      alpha=0.01, power=0.95, hi=1e-2):
    """LOD95: allele fraction at which Pr(K >= k_alpha) = power, by bisection."""
    lam0 = n_variants * n_molecules * error_rate
    k = detection_threshold(lam0, alpha)

    def shortfall(theta):
        lam = lam0 + n_variants * n_molecules * theta
        return _survival(k, lam) - power

    lo, hi = 0.0, hi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = jax.lax.cond(shortfall(mid) < 0.0,
                              lambda: (mid, hi), lambda: (lo, mid))
    return 0.5 * (lo + hi), lam0, k


if __name__ == "__main__":
    # 4.3 ng/mL pooled median, 4 mL plasma from one 10 mL tube.
    ge = genome_equivalents(4.3, 4.0)
    print(f"genome equivalents in 4 mL plasma: {ge:,.0f}")

    configs = [
        ("16 SNVs, iDES CAPP-Seq",        16,   3.3e-5, 0.50),
        ("16 SNVs, duplex",               16,   1.2e-5, 0.50 * 0.19),
        ("16 phased doublets",            16,   8.0e-7, 0.50),
        ("1,000 phased doublets",       1000,   8.0e-7, 0.50),
        ("1 SNV, iDES CAPP-Seq",           1,   3.3e-5, 0.50),
    ]
    print(f"{'assay':<26}{'N/locus':>9}{'mol LOD':>11}"
          f"{'bg count':>10}{'k_alpha':>9}{'LOD95':>11}")
    for name, v, err, conv in configs:
        n = informative_molecules(4.3, 4.0, conv)
        mol = molecule_limited_lod(n, v)
        lod, lam0, k = error_limited_lod(n, v, err)
        print(f"{name:<26}{n:>9,.0f}{float(mol):>11.2e}"
              f"{float(lam0):>10.2f}{int(k):>9}{float(lod):>11.2e}")
```

From one tube of plasma the model gives about 5,200 genome equivalents, molecule-limited floors from $1.2 \times 10^{-3}$ (one tracked SNV) down to $1.2 \times 10^{-6}$ (a thousand tracked phased variants), and error-limited LOD95 values roughly 1.5 to 3 times above those floors. Three readings follow.

The duplex row makes the molecule/error trade explicit: a 2.75-fold lower error rate bought at the cost of a 5.3-fold loss of molecules is a net loss for MRD, giving a worse LOD95 than single-strand consensus at the same panel size. This is the argument for phased variants, which suppress error multiplicatively while reading both events from the same read pair.

The number of tracked variants matters more than anything else about the chemistry. Going from 1 to 16 to 1,000 phased doublets improves the modelled LOD95 by roughly an order of magnitude at each step, because $V$ enters the molecule floor linearly while $\Lambda_0$ only raises the counting threshold logarithmically.

A 16-variant panel with generic single-substitution background does not reach 0.01 percent from one tube in this model, which is informative about how assays that report that figure achieve it: by suppressing background below the generic rate with position- and substitution-specific error models and amplicon-level chemistry, and by using more plasma than a single tube provides. The parts-per-million claims require both. PhasED-Seq's projections assume 64 ng of input, roughly 19,000 genome equivalents, and its lowest measured tumour fraction was 0.000094 percent in a pretreatment NSCLC sample.

The same model explains the gap between tumour-informed and tumour-naive assays without appeal to any proprietary chemistry. Moding et al. give an illustrative comparison in which tracking 6 known tumour mutations at 5,000x reached an LOD95 of 0.01 percent, while the genotype-naive approach over the same data reached 0.2 percent: with no prior genotype, every position in the panel is a candidate, $V$ becomes the panel's base count rather than a handful of known variants, $\Lambda_0$ rises by orders of magnitude, and the threshold $k_\alpha$ rises with it.

### A Bayesian detection test

The threshold test above discards information: it treats all tracked variants symmetrically and uses only the total count. A per-variant model conditions on each locus's own depth, error rate and copy-number context, and returns a posterior probability of residual disease rather than a binary call.

For variant $i$ with $k_i$ mutant and $d_i$ total informative molecules, background error rate $e_i$, and a weight $w_i = m_i/C_i$ converting tumour fraction to expected allele fraction at that locus (multiplicity over local total copy number),

$$k_i \mid \theta \sim \mathrm{Binomial}\!\left(d_i,\; e_i + (1 - e_i)\,w_i\,\theta\right),$$

and the detection question is the model comparison between $\theta = 0$ and $\theta \sim \mathrm{Beta}$-like prior on $(0, 1)$. The Bayes factor is computed by quadrature in one dimension.

```python
"""Bayesian MRD detection: posterior probability of residual disease and
posterior tumour fraction from per-variant molecule counts."""

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from jax.scipy.stats import binom

jax.config.update("jax_enable_x64", True)


def _loglik(theta, alt, depth, err, weight):
    """Sum over variants of Binomial log-likelihood at tumour fraction theta."""
    p = err + (1.0 - err) * weight * theta
    p = jnp.clip(p, 1e-12, 1.0 - 1e-12)
    return jnp.sum(binom.logpmf(alt, depth, p))


def mrd_posterior(alt, depth, err, weight, prior_mrd=0.5,
                  log_theta_lo=-7.0, log_theta_hi=-0.3, n_grid=600):
    """Returns (P(MRD | data), posterior mean tumour fraction, log Bayes factor).

    The slab prior is log-uniform over tumour fraction, which is the
    scale-free choice when the plausible range spans five orders of magnitude.
    """
    log_theta = jnp.linspace(log_theta_lo, log_theta_hi, n_grid)
    thetas = jnp.power(10.0, log_theta)
    ll = jax.vmap(lambda t: _loglik(t, alt, depth, err, weight))(thetas)
    log_marg_slab = logsumexp(ll) - jnp.log(n_grid)          # uniform in log10
    log_marg_null = _loglik(0.0, alt, depth, err, weight)

    log_bf = log_marg_slab - log_marg_null
    log_post_odds = log_bf + jnp.log(prior_mrd) - jnp.log1p(-prior_mrd)
    p_mrd = jax.nn.sigmoid(log_post_odds)

    w = jnp.exp(ll - logsumexp(ll))
    return p_mrd, jnp.sum(w * thetas), log_bf


if __name__ == "__main__":
    key = jax.random.PRNGKey(0)
    n_var = 16
    depth = jnp.full(n_var, 2500.0)
    err = jnp.full(n_var, 3.3e-5)
    weight = jnp.full(n_var, 0.5)          # heterozygous SNV, diploid region

    for truth in (0.0, 5e-5, 2e-4, 1e-3):
        p = err + (1.0 - err) * weight * truth
        key, sub = jax.random.split(key)
        alt = jax.random.binomial(sub, depth, p).astype(jnp.float64)
        p_mrd, theta_hat, log_bf = mrd_posterior(alt, depth, err, weight)
        print(f"true AF {truth:.1e}  alt molecules {int(alt.sum()):3d}  "
              f"P(MRD)={float(p_mrd):.3f}  "
              f"theta_hat={float(theta_hat):.2e}  logBF={float(log_bf):+.2f}")
```

The model's weak point is $e_i$. Residual error after consensus calling is not uniform across positions: it depends on trinucleotide context, on whether the substitution class matches an oxidative or deamination artefact, and on the mappability of the locus. Assays that reach the parts-per-million range do so by estimating a position- and substitution-specific background from a panel of healthy donors, which is what iDES does, and by excluding positions whose background cannot be suppressed. A single scalar $e$ in the model above will be optimistic for the worst positions in the panel and pessimistic for the best.

## Fragmentomics

Mutation-based detection uses a vanishing fraction of the available molecules: a 2 Mb panel interrogates less than 0.1 percent of each genome, and only the tracked positions carry information. Fragmentomics uses the whole molecule, trading per-molecule specificity for a count of every fragment in the tube.

### Fragment length

cfDNA from a person without cancer has a median length of 167.3 bp, matching the 147 bp nucleosomal core plus a linker, with about 10.4 bp periodicity in the 100 to 160 bp range reflecting the helical turn of DNA on the histone surface (Snyder et al., *Cell* 2016, PMC4715266). Tumour-derived fragments are not uniformly shorter. At tumour-mutation loci, mutant fragments differed from wild-type in median length by an average of 6.5 bp, ranging from 30 bases shorter to 47 bases longer (Cristiano et al., *Nature* 2019, PMC6774252), and the reliable distinction is that cancer-derived cfDNA is *more variable* in length, not shorter.

DELFI turns this into a genome-wide classifier. Non-overlapping 5 Mb windows (504 windows covering about 2.6 Gb in the pilot) each contribute GC-adjusted total coverage and GC-adjusted coverage of short fragments, where short is 100 to 150 bp and long is 151 to 220 bp, plus 39 autosomal arm Z-scores and mitochondrial representation. Stochastic gradient boosting over these features, cross-validated, detected 152 of 208 cancer patients (73 percent) at a specificity set to 98 percent, with an overall AUC of 0.94, rising to 80 percent of patients at 95 percent specificity. Per-cancer-type sensitivity at 98 percent specificity ranged from 57 percent (breast) upward. Tissue of origin was assigned correctly 61 percent of the time, or 75 percent when two candidate sites were allowed.

What makes the approach work is that the length-ratio profile across 5 Mb windows tracks large-scale chromatin organisation, so a tumour contributing even a few percent of fragments shifts the profile in windows where its chromatin state differs from blood. What makes it fragile is that the same profile shifts with anything else that changes the cellular composition of plasma: infection, inflammation, exercise, recent surgery, and the pre-analytical handling of the tube. Fragment-length features are not calibrated across sample-collection protocols, and a classifier trained on one cohort's tube type and processing interval does not transfer without recalibration.

### End motifs

The terminal bases of a cfDNA fragment record which nuclease cut it. Counting the 4-mer at the fragment's 5' end gives a 256-dimensional profile, summarized by the **motif diversity score**, the Shannon entropy of that distribution normalized to $[0,1]$,

$$\mathrm{MDS} = -\sum_{j=1}^{256} p_j \log_{256} p_j .$$

DNASE1L3 cleaves chromatin preferentially and generates fragments ending in CCCA; DNASE1 preferentially cleaves naked DNA. In hepatocellular carcinoma, where DNASE1L3 is downregulated, the CCCA motif is depleted and overall motif diversity is increased (Jiang et al., *Cancer Discov.* 2020). The signal is therefore not tumour-specific in origin: it reports a change in the nuclease environment, which any liver pathology can produce.

### Nucleosome footprints

At sufficient depth the positions of nucleosomes can be read out directly. Snyder et al. define the **windowed protection score** at a genomic position as the number of fragments completely spanning a window centred there minus the number with an endpoint inside it, computed with window size $k = 120$ bp over fragments of 120 to 180 bp (L-WPS) and $k = 16$ bp over fragments of 35 to 80 bp (S-WPS). Positive scores mark protected, nucleosome-occupied intervals. The mode spacing between adjacent inferred nucleosome peaks is 185 bp, with median spacing 187 bp in open chromatin and 190 bp in closed chromatin, widening from about 190 bp to about 260 bp at CTCF and some DNase-hypersensitive sites where a bound factor displaces the array. Applying an FFT to the L-WPS over the first 10 kb of each gene body and correlating the 193 to 199 bp band with expression across 76 Human Protein Atlas datasets ranked lymphoid, myeloid and bone marrow references highest in healthy plasma, and non-haematopoietic references highest in some cancer samples (HepG2 for a hepatocellular carcinoma case, MCF7 for a breast cancer case).

The depth requirement is the obstacle. Those inferences used 96x to 231x coverage of plasma cfDNA (1.5 to 3.8 billion fragments), while the 44 cancer screening samples in the same study were sequenced to a median of 2.2x. Nucleosome-footprint tissue-of-origin inference is a deep-sequencing method, and claims made from shallow whole-genome data rest on coarser aggregate statistics, not on resolved nucleosome positions.

```python
"""Fragmentomic features from a coordinate-sorted, indexed cfDNA BAM:
5 Mb short/long coverage ratios, 4-mer 5'-end motif profile with the motif
diversity score, and the windowed protection score over a region.
"""

import collections
import math

import numpy as np
import pysam

SHORT = (100, 150)
LONG = (151, 220)
BASES = "ACGT"


def _proper_fragments(bam, contig, start=None, stop=None, min_mapq=30):
    """Yield (fragment_start, fragment_length) once per template, read-1 only."""
    for read in bam.fetch(contig, start, stop):
        if read.is_unmapped or read.mate_is_unmapped or read.is_secondary \
           or read.is_supplementary or read.is_duplicate:
            continue
        if not read.is_proper_pair or not read.is_read1:
            continue
        if read.mapping_quality < min_mapq:
            continue
        tlen = read.template_length
        if tlen == 0:
            continue
        length = abs(tlen)
        frag_start = read.reference_start if tlen > 0 else read.next_reference_start
        yield frag_start, length


def short_long_ratio(bam_path, contig, contig_length, bin_size=5_000_000):
    """DELFI-style per-bin short/long fragment ratio."""
    n_bins = math.ceil(contig_length / bin_size)
    short = np.zeros(n_bins, dtype=np.int64)
    long_ = np.zeros(n_bins, dtype=np.int64)
    with pysam.AlignmentFile(bam_path, "rb") as bam:
        for frag_start, length in _proper_fragments(bam, contig):
            b = frag_start // bin_size
            if b >= n_bins:
                continue
            if SHORT[0] <= length <= SHORT[1]:
                short[b] += 1
            elif LONG[0] <= length <= LONG[1]:
                long_[b] += 1
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(long_ > 0, short / long_, np.nan)
    return ratio, short, long_


def end_motifs(bam_path, reference_fasta, contig, start, stop, k=4):
    """5'-end k-mer profile over both fragment ends, taken from the reference
    at the fragment's outer coordinates."""
    counts = collections.Counter()
    fa = pysam.FastaFile(reference_fasta)
    with pysam.AlignmentFile(bam_path, "rb") as bam:
        for frag_start, length in _proper_fragments(bam, contig, start, stop):
            frag_end = frag_start + length
            left = fa.fetch(contig, frag_start, frag_start + k).upper()
            right = fa.fetch(contig, frag_end - k, frag_end).upper()
            # The right end's 5' motif is on the opposite strand.
            rc = right.translate(str.maketrans("ACGT", "TGCA"))[::-1]
            for motif in (left, rc):
                if len(motif) == k and set(motif) <= set(BASES):
                    counts[motif] += 1
    fa.close()
    return counts


def motif_diversity_score(counts, k=4):
    """Shannon entropy of the k-mer end-motif distribution, normalized to [0,1]
    by taking logarithms in base 4**k."""
    total = sum(counts.values())
    if total == 0:
        return float("nan")
    n_states = 4 ** k
    h = 0.0
    for n in counts.values():
        p = n / total
        h -= p * math.log(p, n_states)
    return h


def windowed_protection_score(bam_path, contig, start, stop,
                              window=120, frag_range=(120, 180)):
    """L-WPS: fragments spanning the window minus fragments with an endpoint
    inside it, assigned to the window centre."""
    span = stop - start
    spanning = np.zeros(span, dtype=np.int64)
    endpoints = np.zeros(span, dtype=np.int64)
    half = window // 2
    with pysam.AlignmentFile(bam_path, "rb") as bam:
        lo = max(0, start - 1000)
        for frag_start, length in _proper_fragments(bam, contig, lo, stop + 1000):
            if not (frag_range[0] <= length <= frag_range[1]):
                continue
            frag_end = frag_start + length
            # Centres whose full window lies inside the fragment.
            a = max(frag_start + half, start)
            b = min(frag_end - half, stop)
            if b > a:
                spanning[a - start:b - start] += 1
            for pos in (frag_start, frag_end - 1):
                a = max(pos - half, start)
                b = min(pos + half + 1, stop)
                if b > a:
                    endpoints[a - start:b - start] += 1
    return spanning - endpoints
```

## Methylation-based detection

DNA methylation is a better screening substrate than point mutation for an information-theoretic reason. A tumour-specific mutation occurs at one position, so one fragment carries at most one bit of evidence; a differentially methylated region carries the state of tens of CpGs, so one fragment carries a near-conclusive classification. Methylation is also tissue-specific by construction, so the same measurement that detects cancer localizes it, and it requires no tumour tissue.

The assay classes are bisulfite or enzymatic conversion with targeted capture, and cfMeDIP-seq (Shen et al., *Nature* 2018), which immunoprecipitates methylated fragments and so works at the low input characteristic of plasma. Bisulfite conversion fragments DNA further and destroys a substantial fraction of input, which matters when input is already the binding constraint; enzymatic conversion (TET2 oxidation followed by APOBEC deamination) avoids the depurination damage.

The largest validation is GRAIL's targeted-methylation classifier in the Circulating Cell-free Genome Atlas. In an independent validation set of 4,077 participants, specificity for cancer-signal detection was 99.5 percent (95% CI 99.0 to 99.8), overall sensitivity across cancer types and stages was 51.5 percent (49.6 to 53.3), and in 12 pre-specified cancer classes stage I-III sensitivity was 67.6 percent (64.4 to 70.6). By stage across all cancers: 16.8 percent (14.5 to 19.5) at stage I, 40.4 percent (36.8 to 44.1) at stage II, 77.0 percent (73.4 to 80.3) at stage III, 90.1 percent (87.5 to 92.2) at stage IV. Cancer signal origin was correct in 88.7 percent (87.0 to 90.2) of true positives (Klein et al., *Ann. Oncol.* 2021, PMID 34176681).

The stage gradient is the load-bearing observation, and it is a property of biology rather than of the assay: stage I sensitivity of 16.8 percent means that the modal early cancer sheds too little DNA to be detected at any specificity compatible with screening. No improvement in molecular technique removes a signal that is not in the tube.

## Tumour-informed and tumour-naive MRD

| | Tumour-informed | Tumour-naive |
| --- | --- | --- |
| Requires tumour tissue | yes, with 2 to 4 week assay build | no |
| Tracked variants | patient-specific, tens (Signatera) to thousands (PhasED-Seq) | fixed panel, plus methylation and fragmentomic features |
| Reported LOD class | at or below 0.01 percent allele fraction; parts-per-million for phased variants | about 0.1 percent for methylation; 0.2 percent in the quoted 6-mutation genotype-naive comparison |
| New variants after treatment | invisible, panel is frozen at build time | detectable |
| Clonal haematopoiesis | partly controlled, since tracked variants are tumour-verified | major confounder, requires matched buffy coat |
| Representative assays | Signatera, RaDaR, PhasED-Seq, personalized AVENIO | Guardant Reveal, methylation classifiers |

The pooled clinical performance, across the studies tabulated by Moding et al., separates sharply by sampling design. At a **landmark** draw, a single time point after definitive therapy, specificity exceeded 90 percent in most studies while median sensitivity for eventual recurrence was 56 percent, with a range across studies from 21 percent (bladder, amplicon NGS, Christensen et al. 2019) to 100 percent; the pooled hazard ratio for freedom from progression was 8.9 (95% CI 4.0 to 19.9). Under **surveillance**, counting any positive across serial draws, median sensitivity was 89 percent (range 67 to 100) with a pooled hazard ratio of 23.6 (13.0 to 42.9), and ctDNA detected residual disease a median of 5.8 months before standard imaging. Among patients who recurred, median allele fraction at the landmark draw ranged from not detected to 1.6 percent, and most were below 0.01 percent, which places the typical landmark sample at or beyond the limit derived above.

The practical reading is that a landmark negative is weak evidence and a surveillance negative is strong evidence, and that the difference is mostly sampling: serial draws multiply the number of independent chances to catch a tumour fraction fluctuating around the detection floor.

Tumour-informed assays inherit a defect from the biopsy they are built on. The tracked variant set comes from one region of one specimen, so variants that are subclonal and region-private are mistaken for clonal (Ch. 53) and a recurrence seeded by a different subclone may carry few or none of them. PhasED-Seq's own data show what residual signal is left after a conventional assay calls a sample clean: after two cycles of therapy in DLBCL, 59 percent of samples (52 of 88) were undetectable by CAPP-Seq, and PhasED-Seq detected ctDNA in 25 percent of those (13 of 52), with worse event-free survival in that group; at end of therapy it detected 5 of 5 progressors against 2 of 5 for CAPP-Seq.

## Clonal haematopoiesis as the dominant confounder

Haematopoietic stem cell clones carrying somatic mutations expand with age, and because blood cells are the principal source of cfDNA, their mutations appear in plasma at allele fractions indistinguishable from low-level ctDNA. Detection and population genetics of clonal haematopoiesis are (Ch. 45); what matters here is its effect on plasma assays.

Razavi et al. (*Nat. Med.* 2019) sequenced plasma, matched white blood cells and matched tumour from 124 patients with metastatic breast, lung or prostate cancer plus 47 non-cancer controls, at a target depth of at least 60,000x (achieved around 70,000x) over a 508-gene panel. More than half of the mutations detected in plasma in non-hypermutated cancer cases were also present in the matched white blood cells, and most variants below 1 percent allele fraction were white-blood-cell-matched; the published summary figures are 81.6 percent of plasma mutations in controls and 53.2 percent in cancer patients showing features consistent with clonal haematopoiesis, with 24.4 percent of plasma mutations in cancer patients confirmed in the matched tumour. The genes most often involved were *DNMT3A*, *TET2*, *PPM1D* and *TP53*, and truncating *PPM1D* mutations were more prevalent in patients who had received chemotherapy or radiation.

Three features make this harder than a generic contamination problem.

The gene overlap is not incidental. *TP53*, *ATM*, *CHEK2* and *PPM1D* are both common clonal-haematopoiesis genes and common targets on solid-tumour panels, so the confounded variants are exactly the ones a report would act on. A plasma *TP53* mutation at 0.4 percent allele fraction, with no matched blood sequencing, is uninterpretable.

The confounder is selected by the treatment being monitored. Cytotoxic chemotherapy and radiation expand clones with mutations in the DNA-damage-response genes, *PPM1D* above all, so serial monitoring during treatment sees clonal-haematopoiesis allele fractions rise for reasons that have nothing to do with the tumour, and in the direction that mimics progression.

Matched buffy-coat sequencing is the mitigation, and it is incomplete. It must be done at comparable depth, which doubles assay cost. It cannot resolve variants shared between a clonal-haematopoietic clone and the tumour, which occurs for *TP53* in haematologic malignancy and after therapy-related clonal expansion. And it does not address the symmetric error: a genuinely tumour-derived variant in a clonal-haematopoiesis gene will be discarded as clonal haematopoiesis if the blood clone happens to carry a different mutation in the same gene.

## Statistics of early-detection screening

A screening test's reported sensitivity and specificity say almost nothing about what a positive result means. Positive predictive value depends on prevalence,

$$\mathrm{PPV} = \frac{s\,\pi}{s\,\pi + (1-c)(1-\pi)},$$

for sensitivity $s$, specificity $c$ and prevalence $\pi$. Cancer prevalence in a one-year screening interval in an unselected population over 50 is on the order of 1 percent or below, so the $(1-c)(1-\pi)$ term dominates unless specificity is above about 99 percent, which is why multi-cancer early-detection assays are tuned to roughly 99.5 percent specificity at the cost of sensitivity rather than the reverse.

PATHFINDER measured this prospectively (Schrag et al., *Lancet* 2023, PMID 37805216). Of 6,662 participants enrolled and 6,621 with analysable results, 92 (1.4 percent) had a cancer signal detected, 35 of which were true positives, giving a positive predictive value of 38 percent (95% CI 28.8 to 48.3), specificity 99.1 percent (98.9 to 99.3) and negative predictive value 98.6 percent (98.3 to 98.9). Median time to diagnostic resolution was 79 days (IQR 37 to 219), 57 days for true positives and 162 days for false positives. Of 29 true-positive participants with a newly diagnosed cancer, 14 (48 percent) had stage I or II disease.

```python
"""Screening arithmetic: PPV against prevalence, and the number of people
investigated per cancer found."""

import numpy as np


def ppv(sensitivity, specificity, prevalence):
    tp = sensitivity * prevalence
    fp = (1.0 - specificity) * (1.0 - prevalence)
    return tp / (tp + fp)


def screening_table(sensitivity, specificity, prevalences, n_screened=100_000):
    rows = []
    for pi in prevalences:
        tp = sensitivity * pi * n_screened
        fp = (1.0 - specificity) * (1.0 - pi) * n_screened
        fn = (1.0 - sensitivity) * pi * n_screened
        rows.append((pi, tp, fp, fn, tp / (tp + fp), (tp + fp) / tp))
    return rows


if __name__ == "__main__":
    # CCGA substudy 3 operating point (Klein et al. 2021).
    s, c = 0.515, 0.995
    print(f"{'prevalence':>11}{'TP':>8}{'FP':>8}{'FN':>8}{'PPV':>8}{'worked up/ca':>14}")
    for pi, tp, fp, fn, p, w in screening_table(s, c, [0.02, 0.01, 0.005, 0.002]):
        print(f"{pi:>11.3%}{tp:>8.0f}{fp:>8.0f}{fn:>8.0f}{p:>8.1%}{w:>14.1f}")

    # Lowest specificity still giving PPV >= 50% at 0.5% prevalence.
    cs = 1.0 - np.logspace(-4, -2, 4000)
    need = cs[ppv(s, cs, 0.005) >= 0.5].min()
    print(f"\nspecificity for PPV >= 50% at 0.5% prevalence: {need:.4%}")
```

Three further distortions apply to any screening claim and none is removed by a larger study of the same design.

**Overdiagnosis.** A screen detects cancers in proportion to their sojourn time, the interval during which they are detectable but not yet clinically apparent. Indolent lesions have long sojourn times and are therefore over-represented among screen-detected cases relative to their share of clinically presenting cancers. Some of those lesions would never have become symptomatic. The resulting excess of diagnoses is not an error in the test: every detected lesion is a real cancer by histology. It is visible only as a persistent excess of cumulative incidence in the screened arm after long follow-up, which requires a randomized design with incidence, not just mortality, as an endpoint. A blood test that detects many cancer types at once has a broader exposure to this bias than a single-organ screen, because the sojourn-time distribution differs by organ and the test does not select on it.

**Lead-time bias.** Advancing the date of diagnosis by $\ell$ years increases measured survival-from-diagnosis by $\ell$ years even if the date of death is unchanged. Any comparison of survival between screen-detected and clinically detected cases is therefore uninterpretable, and so is a before-and-after comparison of five-year survival in a population where screening was introduced. The quantity that is not subject to the bias is cause-specific or all-cause mortality in a randomized comparison.

**Stage shift.** A favourable shift in the stage distribution of diagnosed cancers is consistent with mortality benefit but does not imply it, because the shift is produced in part by the same length-biased sampling that produces overdiagnosis: adding indolent early-stage lesions to the numerator shifts the distribution without preventing any death. The PATHFINDER observation that 48 percent of true positives were stage I or II is a description of what the test found, not evidence that finding them helped.

These are the reasons the field's outstanding question is not assay sensitivity but whether a mortality benefit exists, and why that question requires randomized trials with mortality endpoints rather than larger case-control validation sets. The false-positive cost is already quantified: 57 of 92 signal-detected participants in PATHFINDER had no cancer, and their median diagnostic workup took 162 days.
