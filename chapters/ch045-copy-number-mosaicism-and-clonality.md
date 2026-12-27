# Chapter 45 - Copy Number, Mosaicism, and Clonality

- [Copy number from read depth](#copy-number-from-read-depth)
- [B-allele frequency](#b-allele-frequency)
- [Segmentation](#segmentation)
  - [Circular binary segmentation](#circular-binary-segmentation)
  - [Hidden Markov models](#hidden-markov-models)
- [Mosaicism, clonality and the detection floor](#mosaicism-clonality-and-the-detection-floor)
- [Clonal haematopoiesis](#clonal-haematopoiesis)
- [Single-cell copy number](#single-cell-copy-number)
- [Detecting mosaic editing outcomes in engineered cell populations](#detecting-mosaic-editing-outcomes-in-engineered-cell-populations)
  - [Amplicon sequencing and its quantification model](#amplicon-sequencing-and-its-quantification-model)
  - [Allele dropout and the resulting bias](#allele-dropout-and-the-resulting-bias)
  - [Orthogonal depth-based detection in engineered populations](#orthogonal-depth-based-detection-in-engineered-populations)

Copy-number variation (CNV) is a change in the number of copies of a genomic interval, from a few hundred bases to a whole chromosome. Two orthogonal signals carry it in sequencing data: read depth, which measures total copies, and allelic imbalance at heterozygous sites, which measures the ratio between the two parental copies. Neither alone determines the state. Depth cannot distinguish two copies from one copy of each parental haplotype duplicated, and allelic imbalance cannot distinguish a deletion from a copy-neutral loss of heterozygosity (LOH). Both signals degrade toward zero as the fraction of cells carrying the event falls, and the fraction, not the event, is the quantity of interest in mosaicism, clonality and engineered cell populations alike.

Structural-variant discovery from split and discordant reads is (Ch. 42); somatic point mutation calling is (Ch. 43); tumour purity, ploidy and subclonal reconstruction are (Ch. 52). What remains is the depth and allele-balance measurement itself, its segmentation, and the regimes in which the event is present in only a minority of cells.

## Copy number from read depth

Divide the genome into bins, count reads whose alignment start falls in each, and model the count as proportional to copy number. The proportionality constant is not constant. Three biases dominate and must be removed before any segmentation:

**GC content.** Library preparation amplifies fragments non-uniformly as a function of GC fraction, producing a unimodal depth-versus-GC curve whose shape differs by protocol and PCR cycle count. The standard correction fits a smooth function $\hat{\lambda}(g)$ of bin GC content $g$ (loess in CNVkit, a learned covariate in GATK-gCNV) and divides it out.

**Mappability.** Bins whose sequence occurs elsewhere in the reference lose reads to MAPQ filtering. A $k$-mer uniqueness track at the read length in use gives a multiplicative correction, and bins below roughly 0.75 mappability are better excluded than corrected.

**Reference-panel effects.** Residual, systematic per-bin deviations survive both corrections and are reproducible across samples prepared identically. A panel of normals captures them: compute the per-bin median log-ratio across a reference cohort and subtract, or project out the leading principal components of the normal panel's bin matrix. For exome and targeted panels this step is not optional, since capture efficiency per probe varies by more than an order of magnitude.

The corrected statistic is the log ratio

$$r_b = \log_2\frac{c_b / \hat{\lambda}(g_b) m_b}{\bar{c}}, \qquad \mathbb{E}[r_b] = \log_2\frac{n_b}{2}$$

for a diploid baseline with $n_b$ copies in bin $b$. Counts are Poisson at best and overdispersed in practice, so $r_b$ has standard deviation approximately $1/(\sqrt{N_b}\ln 2)$ from counting alone, with an additive bias floor of a few percent that no correction removes.

Targeted panels gain a free genome-wide signal from off-target reads: CNVkit's "antitarget" bins pool the reads that fall outside capture probes into very large bins, giving low-resolution whole-chromosome arm coverage from data otherwise discarded. GATK-gCNV replaces the hand-built corrections with a hierarchical Bayesian model that learns per-sample bias factors jointly with copy-number states and reports per-call quality, which is what makes it usable for germline CNV in diagnostic exomes.

## B-allele frequency

At a site heterozygous in the germline, the fraction of reads carrying the alternate allele, the B-allele frequency (BAF), is $0.5$ when both parental copies are present in equal number. Under allele-specific copy number $(n_{\mathrm{maj}}, n_{\mathrm{min}})$ present in a cell fraction $\rho$, with the remainder of cells diploid heterozygous,

$$\mathbb{E}[\mathrm{BAF}] = \frac{\rho\, n_{\min} + (1-\rho)}{\rho\,(n_{\mathrm{maj}} + n_{\min}) + 2(1-\rho)}.$$

The pair $(r_b, \mathrm{BAF})$ identifies $(n_{\mathrm{maj}}, n_{\min})$ and $\rho$ up to the usual purity/ploidy degeneracies treated in (Ch. 52). Three consequences matter here:

- **Copy-neutral LOH is invisible to depth.** Uniparental disomy and mitotic recombination leave $n_{\mathrm{maj}} + n_{\min} = 2$, so $r_b = 0$ while BAF splits to $\{\rho/(2-\rho)\cdot\ldots\}$ away from 0.5. Any pipeline relying on depth alone reports these as normal.
- **BAF deviation is linear in $\rho$ near zero, while $r_b$ is logarithmic.** For a single-copy loss in fraction $\rho$, $r_b = \log_2(1 - \rho/2) \approx -0.72\rho$, whereas the BAF split is $\approx \rho/2$. At small $\rho$ the two have comparable magnitude, but BAF is measured only at heterozygous sites while depth is measured everywhere, so which signal wins depends on segment length.
- **Phasing converts an unsigned statistic into a signed one.** Without phase, the two BAF branches are indistinguishable and only $|\mathrm{BAF} - 0.5|$ is usable, a quantity whose expectation under the null is positive and whose variance is large. With haplotypes phased (Ch. 46), the deviation acquires a consistent sign along the haplotype, and averaging over $H$ heterozygous sites in a segment reduces noise by $\sqrt{H}$ rather than being swamped by the null's positive bias. Phase-informed mosaic chromosomal alteration (mCA) detection, as in MoChA, rests entirely on this and reaches cell fractions well below what unphased BAF supports.

## Segmentation

Segmentation partitions the bin sequence into intervals of constant copy number. Two formulations dominate.

### Circular binary segmentation

CBS (Olshen et al., 2004) tests, at each recursion, whether any contiguous arc of the current segment has a mean different from its complement. For a segment of $n$ bins with prefix sums $S_j = \sum_{b \le j} r_b$, the statistic is the maximum over all arcs:

$$T = \max_{0 \le i < j \le n} \left| \frac{S_j - S_i}{j - i} - \frac{S_n - (S_j - S_i)}{n - (j-i)} \right| \Big/ \sqrt{\frac{1}{j-i} + \frac{1}{n - (j-i)}}.$$

"Circular" refers to treating the segment's ends as joined, so a single pass detects an interior interval of changed mean rather than only a single change point, which is the shape most CNVs take. Prefix sums make the maximization $O(n^2)$ per recursion. The reference distribution of $T$ under the null of constant mean is obtained by permuting the bins, which is exact but expensive; Venkatraman and Olshen (2007) add a tail-probability approximation used in place of permutation when the result is unambiguous, plus early termination of permutation runs that cannot reach significance, and these two changes are what make CBS tractable at WGS bin counts. If $T$ exceeds the threshold, the segment is split at the maximizing $(i,j)$ and the procedure recurses on each piece.

CBS makes no assumption that segment levels are integer multiples of a baseline, which is its strength on data of unknown purity and its weakness as a caller: it returns boundaries and means, not copy numbers, and a separate calling step must map means to integers.

### Hidden Markov models

The HMM formulation makes copy number the latent state. States are integer total copy numbers $k \in \{0, \ldots, K\}$ with emission mean $\log_2(k/2)$, Gaussian or negative-binomial emission noise, and a transition matrix whose self-transition probability $p$ encodes the expected segment length $1/(1-p)$. Viterbi decoding returns a state per bin. HMMcopy, AneuFinder and ichorCNA are of this form; allele-specific extensions add a BAF emission conditioned on $(n_{\mathrm{maj}}, n_{\min})$.

The HMM's advantage is that it returns integer copy numbers directly and that the segment-length prior is explicit rather than implicit in a significance threshold. Its failure mode is ploidy identifiability: the mapping from the observed log-ratio distribution to $(\text{baseline}, \text{purity})$ is many-to-one, and the likelihood has local optima at integer multiples of the truth. In a controlled benchmark of single-cell CNA callers, HMMcopy assigned the wrong ploidy to 49.4% of cells under its default $\nu$ and $e$ parameters, typically choosing a multiple of the true value, and an incorrect ploidy then distorts the segmentation itself (Mallory et al., 2020).

```python
"""Bin-level copy-number segmentation: GC/mappability correction, circular
binary segmentation, and an integer-state copy-number HMM. JAX kernels with a
thin Python driver for the recursion."""

from functools import partial
import jax
import jax.numpy as jnp
import numpy as np


# ---------------------------------------------------------------- bias removal
def correct_bias(counts, gc, mappability, n_gc_bins=50, min_map=0.75):
    """Median-ratio GC correction plus linear mappability rescaling.

    Returns log2 ratios against the autosomal median, and a boolean mask of
    bins retained. Bins below `min_map` are dropped rather than corrected.
    """
    counts = np.asarray(counts, dtype=np.float64)
    keep = (mappability >= min_map) & (counts > 0)
    adj = np.where(keep, counts / np.maximum(mappability, 1e-9), np.nan)

    edges = np.quantile(gc[keep], np.linspace(0.0, 1.0, n_gc_bins + 1))
    edges[-1] += 1e-9
    idx = np.clip(np.digitize(gc, edges) - 1, 0, n_gc_bins - 1)
    global_med = np.nanmedian(adj[keep])
    for g in range(n_gc_bins):
        sel = keep & (idx == g)
        if sel.sum() >= 20:
            adj[sel] *= global_med / np.nanmedian(adj[sel])
    return np.log2(adj / global_med), keep


def remove_panel_effects(log2r, panel_log2r, n_components=4):
    """Project out the leading PCs of a normal panel's bin matrix.

    `panel_log2r` is (n_normals, n_bins), already bias-corrected. Returns the
    residual after removing the subspace spanned by the top components.
    """
    centred = panel_log2r - panel_log2r.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    basis = vt[:n_components]                       # (k, n_bins)
    proj = basis.T @ (basis @ (log2r - log2r.mean()))
    return log2r - log2r.mean() - proj


# ------------------------------------------------------------------------- CBS
def _max_arc(x):
    """Maximal two-sample statistic over all circular arcs of `x`.

    The common standard deviation cancels against the permutation null, so it
    is omitted. Returns (statistic, start, end) with the arc as x[start:end].
    """
    n = x.shape[0]
    s = jnp.concatenate([jnp.zeros(1, x.dtype), jnp.cumsum(x)])
    total = s[-1]
    i = jnp.arange(n + 1)
    lo, hi = i[None, :], i[:, None]                 # (end, start)
    length = hi - lo
    comp = n - length
    ok = (length > 0) & (comp > 0)
    arc = s[hi] - s[lo]
    ld = jnp.where(ok, length, 1).astype(x.dtype)
    cd = jnp.where(ok, comp, 1).astype(x.dtype)
    z = (arc / ld - (total - arc) / cd) / jnp.sqrt(1.0 / ld + 1.0 / cd)
    z = jnp.where(ok, jnp.abs(z), -jnp.inf)
    flat = jnp.argmax(z.reshape(-1))
    return z.reshape(-1)[flat], flat % (n + 1), flat // (n + 1)


@partial(jax.jit, static_argnames=("n_perm",))
def _arc_pvalue(x, key, n_perm=2000):
    obs, start, end = _max_arc(x)
    keys = jax.random.split(key, n_perm)
    null = jax.vmap(lambda k: _max_arc(jax.random.permutation(k, x))[0])(keys)
    p = (1.0 + jnp.sum(null >= obs)) / (1.0 + n_perm)
    return p, start, end


def cbs(x, alpha=0.01, min_width=5, n_perm=2000, seed=0):
    """Recursive circular binary segmentation. Returns sorted change points."""
    x = jnp.asarray(x, dtype=jnp.float32)
    key = jax.random.PRNGKey(seed)
    cuts, stack = set(), [(0, x.shape[0])]
    while stack:
        lo, hi = stack.pop()
        if hi - lo < 2 * min_width:
            continue
        key, sub = jax.random.split(key)
        p, s, e = _arc_pvalue(x[lo:hi], sub, n_perm=n_perm)
        s, e = int(s), int(e)
        if float(p) > alpha or (e - s) < min_width or (hi - lo) - (e - s) < min_width:
            continue
        for c in (lo + s, lo + e):
            if lo < c < hi:
                cuts.add(c)
        for a, b in ((lo, lo + s), (lo + s, lo + e), (lo + e, hi)):
            if b - a >= 2 * min_width:
                stack.append((a, b))
    return sorted(cuts)


# ------------------------------------------------------------------------- HMM
@partial(jax.jit, static_argnames=("max_cn",))
def copy_number_viterbi(log2r, max_cn=6, sigma=0.25, stay=0.9995, floor=0.05):
    """Viterbi decoding of integer total copy number from log2 ratios.

    State k emits N(log2(k/2), sigma^2); state 0 emits log2(floor/2) so that a
    homozygous deletion has finite likelihood. `stay` sets the geometric
    segment-length prior.
    """
    k = jnp.arange(max_cn + 1, dtype=log2r.dtype)
    mu = jnp.log2(jnp.maximum(k, floor) / 2.0)
    n_states = max_cn + 1
    off = (1.0 - stay) / (n_states - 1)
    log_a = jnp.log(jnp.where(jnp.eye(n_states, dtype=bool), stay, off))
    log_b = (-0.5 * ((log2r[:, None] - mu[None, :]) / sigma) ** 2
             - jnp.log(sigma * jnp.sqrt(2.0 * jnp.pi)))

    def step(delta, b):
        scores = delta[:, None] + log_a
        return jnp.max(scores, axis=0) + b, jnp.argmax(scores, axis=0)

    init = jnp.full(n_states, -jnp.log(float(n_states))) + log_b[0]
    final, ptrs = jax.lax.scan(step, init, log_b[1:])
    last = jnp.argmax(final)
    _, prefix = jax.lax.scan(lambda s, p: (p[s], p[s]), last, ptrs, reverse=True)
    return jnp.concatenate([prefix, last[None]])


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    truth = np.r_[np.full(300, 2), np.full(120, 1), np.full(280, 2),
                  np.full(100, 3), np.full(200, 2)]
    obs = np.log2(truth / 2.0) + rng.normal(0.0, 0.25, truth.size)
    print("change points:", cbs(obs, alpha=0.01, n_perm=500))
    called = np.asarray(copy_number_viterbi(jnp.asarray(obs, jnp.float32)))
    print("state concordance:", (called == truth).mean())
```

## Mosaicism, clonality and the detection floor

Mosaicism is the presence of two or more genotypes in one organism arising post-zygotically; clonality is the expansion of one such lineage to a detectable fraction. The computational content of both is the same: estimate a cell fraction $\rho$ from a diluted signal, and state the smallest $\rho$ the assay can distinguish from zero.

For a heterozygous point mutation in a fraction $\rho$ of cells, the expected variant allele fraction is $\rho/2$, and at depth $d$ the number of alternate reads is Binomial$(d, \rho/2)$. Distinguishing this from the sequencing error process requires that $d\rho/2$ exceed the expected error count $d\epsilon$ by enough to be significant, so the floor is set by $\epsilon$, not by $d$, once $d$ is large. Standard Illumina per-base error of roughly $10^{-3}$ places an uncorrected floor near 1% VAF, equivalently 2% cell fraction, which is exactly where the clinical definition of clonal haematopoiesis sits. Unique molecular identifiers push this down by forming a consensus over reads from one original molecule; duplex sequencing, which requires concordance between consensus calls from both strands of the same duplex, suppresses error by several further orders of magnitude at a large cost in yield (Schmitt et al., 2012; Kennedy et al., 2014), and is the basis of methods reporting VAFs in the $10^{-4}$ to $10^{-6}$ range.

For copy number the floor is bias-limited rather than count-limited. A single-copy loss of a 10 kb region in a cell fraction $\rho = 0.05$ shifts the log ratio by $\log_2(1 - 0.025) = -0.037$. Poisson counting noise alone would be overcome by about 6,000 reads in the region, roughly 90x local depth at 150 bp reads. Residual GC, mappability and capture bias contribute a bin-level standard deviation of a few percent that depth does not reduce, which is the same magnitude as the signal. Detecting low-fraction CNVs therefore depends on segment length (averaging over many bins beats per-bin bias only to the extent that the bias is independent across bins, which it partly is not) and on a matched panel of normals that removes the reproducible component.

## Clonal haematopoiesis

Clonal haematopoiesis of indeterminate potential (CHIP) is a somatic mutation in a leukaemia driver gene in blood cells at VAF at least 2%, in a person without a diagnosed haematological malignancy, cytopenia or dysplasia. Prevalence is strongly age-dependent: under 1% of healthy people below 40 and at least 10-20% of those aged 70 or above carry a clone at that threshold (Oren et al., 2024). The mutational spectrum is narrow. *DNMT3A*, *TET2* and *ASXL1* account for upward of 75% of single-driver carriers, a further roughly 15% carry a driver in *JAK2*, *PPM1D*, *SF3B1*, *SRSF2* or *TP53*, and about 40% of people with evidence of clonality have no defined point-mutation driver, their clones instead being marked by mosaic chromosomal alterations. In the TCGA normal-blood cohort of 2,728 individuals, loss-of-function mutations in *DNMT3A* and *TET2* constituted about two-thirds of CHIP.

Calling CHIP is a somatic-calling problem without a matched normal (Ch. 43), with three specific confounders. Germline variants at intermediate VAF from copy-number context must be excluded by population frequency and by segregation of the VAF with local copy number. Sequencing and alignment artefacts concentrate in the same genes that drive CHIP, because those genes contain the homopolymers and tandem repeats that generate artefactual indels, so a panel of normals built on the same chemistry is required. And exome-scale depth detects larger clones efficiently, above roughly 3% VAF, while smaller clones need targeted panels at depths of several thousandfold; ultrasensitive assays reach VAFs near $10^{-3}$ and below, at which point the clinical significance of a detected clone is unknown (Oren et al., 2024).

Clonal haematopoiesis is the dominant false-positive source in cell-free DNA assays, because leukocyte lysis contributes most cell-free DNA in a healthy donor; the consequences for minimal residual disease detection are (Ch. 55).

## Single-cell copy number

Single-cell DNA sequencing resolves clonal structure directly rather than inferring it from bulk mixtures, at the cost of extreme sparsity. Whole-genome amplification protocols (DOP-PCR, MALBAC, and the amplification-free DLP+) deliver per-cell coverage in the 0.01x to 0.1x range, so bins must be 0.2 Mb to 5 Mb wide and no per-cell signal exists below megabase scale. Amplification introduces non-uniformity far exceeding bulk library bias, varying between cells, which makes a per-cell bias correction necessary and poorly determined.

The controlled benchmark of Mallory et al. (2020) compared Ginkgo, HMMcopy and CopyNumber (with AneuFinder in the ploidy experiment) on simulations at 0.04x with 200 kb bins and on 7 real samples of median 47 cells:

| Method | Breakpoint detection | Absolute copy number | Characteristic failure |
|---|---|---|---|
| HMMcopy | best; recall ~0.8, precision ~0.7 | bimodal; wrong ploidy for 49.4% of cells at defaults | picks integer multiples of true ploidy, which then corrupts segmentation |
| Ginkgo | close second | more stable ploidy than HMMcopy | over-segments; precision below 0.4 at ploidy 2 and 3 |
| CopyNumber | worst | cannot report per-cell absolute copy number | misses breakpoints shared by few cells (mean 9.27 cells for detected vs 5.35 for missed) |
| AneuFinder | ploidy experiment only | precision below 0.2 at ploidy 4 and 5 | - |

On real sample 102, only 8% of calls were shared by all three methods, 47% of Ginkgo's calls overlapped the other two, and 76% of HMMcopy's overlapped Ginkgo's. The authors conclude that the best available method does not exceed 80% accuracy. Treating a single-cell CNV callset as ground truth for clonal structure is therefore unsupported; agreement across methods, and between single-cell and bulk allele-specific calls, is the available substitute.

Allele-specific single-cell calling partially escapes the coverage problem. CHISEL (Zaccaria and Raphael, 2020) phases germline heterozygous sites using a population panel, then aggregates the phased BAF signal across cells within a bin, so that the allelic information from thousands of cells at 0.02x combines into a usable per-bin estimate. This recovers copy-neutral LOH and whole-genome doubling, which total-copy-number methods at this coverage cannot see.

## Detecting mosaic editing outcomes in engineered cell populations

A nuclease-treated cell population is a mosaic by construction. Each allele in each cell independently resolved its double-strand break through one of several repair pathways (Ch. 418), so the population is a mixture over outcome classes: unmodified, small insertion, small deletion, microhomology-mediated deletion, templated insertion from a donor, large deletion, inversion, translocation, and loss of the entire locus or chromosome arm. The deliverable for a therapeutic programme is the full spectrum with per-class frequencies and an explicit detection floor, not an "editing efficiency" scalar. Prediction of the indel spectrum from sequence is (Ch. 424) and the genome-wide assays that establish off-target ground truth are (Ch. 422); the subject here is the measurement of on-target outcomes in the edited population.

### Amplicon sequencing and its quantification model

The default assay amplifies a few hundred bases around the cut site and sequences deeply. CRISPResso2 (Clement et al., 2019) aligns each read with a Needleman-Wunsch variant whose gap-placement penalties are modified to favour indels adjacent to the predicted cleavage position, which resolves the representational ambiguity that otherwise places an indel at an arbitrary position within a microhomologous window and causes other tools to mis-assign it. Reads are assigned to the closest allelic reference when more than one is supplied (reference, HDR donor, each haplotype), and each allele is then quantified independently. Base editing is handled by a substitution-type-specific mode that reports per-position conversion, and batch mode aligns many samples sharing an amplicon for per-position indel and nucleotide-frequency comparison. Simulation with varied mutation profiles and sequencing error gave a false-positive rate below 0.01.

A quantification window of a few bases either side of the cut site is the key parameter, and it trades the two error types directly: a wide window admits sequencing and PCR artefacts anywhere in the amplicon as "edits", while a narrow window misses MMEJ deletions whose boundaries lie outside it. Untreated controls processed identically give the background rate that must be subtracted, and that background is locus-specific because it is dominated by the local homopolymer and repeat content (Ch. 44).

For Sanger traces, TIDE and ICE solve the same problem as a linear deconvolution. The edited chromatogram $y$ in the region downstream of the cut is modelled as a non-negative combination of control traces shifted by each candidate indel size, $y \approx \sum_{k} w_k B_k$ with $w \ge 0$, and the weights are recovered by non-negative least squares:

```python
import numpy as np
from scipy.optimize import nnls

def deconvolve_indel_spectrum(edited, control, sizes=range(-30, 31)):
    """Decompose an edited Sanger trace into indel-size fractions.

    `edited` and `control` are (4, L) per-base signal matrices aligned on the
    same amplicon, restricted to the window downstream of the cut site.
    Returns a dict of indel size -> fraction, normalised to sum to one.
    """
    L = control.shape[1]
    cols, keys = [], []
    for k in sizes:
        shifted = np.zeros_like(control)
        if k >= 0:
            shifted[:, k:] = control[:, : L - k] if k else control
        else:
            shifted[:, : L + k] = control[:, -k:]
        cols.append(shifted.ravel())
        keys.append(k)
    basis = np.stack(cols, axis=1)
    w, _ = nnls(basis, edited.ravel())
    total = w.sum()
    if total <= 0:
        raise ValueError("deconvolution returned an all-zero weight vector")
    return {k: float(v / total) for k, v in zip(keys, w)}
```

The method is fast and requires no sequencing, and it fails whenever the true spectrum contains an outcome not representable as a uniform shift of the control trace: large deletions, inversions, and templated insertions all violate the basis. It is a screening tool, not a characterization tool.

### Allele dropout and the resulting bias

The central systematic error in amplicon-based outcome quantification is that alleles carrying a deletion long enough to remove a primer binding site do not amplify. They are not counted as "large deletion"; they are not counted at all. The remaining alleles are renormalized over a smaller denominator, which inflates every other class and, in clonal genotyping, converts heterozygous small-indel clones into apparent homozygotes.

The magnitude is large and has been measured directly by comparing short-range amplicon sequencing against PacBio SMRT sequencing with dual unique molecular identifiers over long amplicons (Park et al., 2022):

| Edit and cell type | Alleles with large deletion | Short-range NGS estimate | Corrected estimate |
|---|---|---|---|
| *HBB* R-66S RNP, sickle-cell HSPC colonies | 40.1 ± 0.8% of colonies carried large-deletion alleles, missed by short-range NGS | 87.6 ± 0.1% small-indel alleles | 72.4 ± 0.7% |
| *HBB* R-66S RNP, S-HUDEP2 clones | 42 of 46 clones called homozygous small-indel actually carried a large deletion | 97.8% small-indel alleles | 71% |
| *HBB* R-66S RNP + ssODN donor, HSPC colonies | 18.5 ± 2.9% of colonies | 35.4 ± 11.3% homozygous HDR | 27.2 ± 7.5% |

By cell type and guide, large deletions of at least 200 bp were 35.4% in sickle-cell HSPCs (donor 1, R-66S RNP), 11.7% for R-02 RNP and 14.3 ± 0.7% for SD-02 RNP in donor 2, 13 ± 2.7% for a *BCL11A* enhancer RNP, and 15.1 ± 2.6% for a *PD-1* RNP in primary human T cells. Intermediate deletions of 50-200 bp added a further 5.8% and large insertions 1.9% in the donor-1 experiment. A programme that reports only short-amplicon indel frequencies is therefore misreporting its product by tens of percentage points in both directions: understating large deletions and overstating the intended outcome.

Three mitigations, in increasing order of cost:

1. **Long amplicons.** LongAmp-seq extends the amplicon to several kilobases and reads it on short-read instruments by fragmentation, which captures deletions up to the amplicon length but still drops anything larger and introduces length-dependent amplification bias between the short and long alleles.
2. **Molecule-tagged long reads.** Dual UMIs attached before amplification allow per-molecule consensus and correct for PCR duplication, and HiFi or ONT reads span the whole amplicon, so deletion, insertion and inversion outcomes are read directly rather than inferred. This is the method the measurements above rest on.
3. **Assays that do not require two flanking primers.** UDiTaS and CAST-Seq use a single locus-specific primer with a tagmentation or adaptor-ligated second end, so an outcome that destroys the distal primer site is still captured, and translocations to other loci are detected because the second read end is unconstrained. Cas9-targeted nanopore enrichment and adaptive sampling (Ch. 25) give the same property with no amplification at all.

### Orthogonal depth-based detection in engineered populations

Amplicon methods, however long, cannot see an outcome that removes the primer site itself or that loses the whole chromosome arm. Depth and allele balance from WGS or from a dense locus tiling panel close that gap, applying bin-level depth correction, allele-balance estimation and segmentation at a known coordinate rather than genome-wide, which removes the multiple-testing burden and allows a much lower threshold.

Two estimators apply at the target locus:

- **Local depth deficit.** A mosaic single-copy loss spanning $W$ bases in a cell fraction $\rho$ gives $\mathbb{E}[r] = \log_2(1 - \rho/2)$ over the affected bins. The counting-noise limit is reached at a few thousand reads in the interval, so a 10 kb deletion at 5% cell fraction is detectable at 90x local depth from counting alone, and in practice the limit is the residual bias of a few percent, which matched unedited controls from the same cell type, electroporated without the nuclease, partially remove. Reported floors in the 1-5% range are credible for intervals of several kilobases with matched controls; sub-1% claims from depth alone are not.
- **Phased allele balance.** If a heterozygous SNP lies within the amplified or sequenced interval, its BAF reports the fraction of cells that lost one specific allele, which both increases sensitivity (the signal is linear in $\rho$ rather than logarithmic) and distinguishes allele-specific loss from biallelic loss. In a clonal line with a known phase this is the most sensitive available on-target assay, and it also directly quantifies allele dropout in the amplicon assay run on the same sample: a primer-site deletion shows as BAF skew at the internal SNP with no depth change in the amplicon.

Single-cell readouts resolve the remaining ambiguity that bulk measurements cannot: whether a population with 30% allele A deletion and 30% allele B deletion contains 60% monoallelic knockouts or 30% biallelic. Single-cell CNV at the coverages described above is too sparse for a kilobase-scale lesion, so the practical routes are clonal expansion with per-clone long-read genotyping (which is what the colony experiments above did, and which selects against lethal outcomes) and single-cell amplicon or targeted sequencing with the same dropout caveats applied per cell.

The summary that belongs in a programme's documentation is a table of outcome class against the assay that can see it and the fraction at which that assay's floor sits:

| Outcome class | Short amplicon | Long amplicon + UMI | Single-primer (UDiTaS) | Local depth / BAF | WGS |
|---|---|---|---|---|---|
| Small indel (< 50 bp) | yes, ~0.1% | yes | yes | no | yes, depth-limited |
| MMEJ deletion (50-200 bp) | partial, window-dependent | yes | yes | no | yes |
| Large deletion (0.2-10 kb) | **no, drops out** | yes to amplicon length | yes | yes, ~1-5% | yes |
| Inversion at target | no | yes if within amplicon | yes | no | yes |
| Translocation | no | no | yes | no | yes |
| Arm-level loss / chromosome loss | no | no | partial | yes | yes |
| Copy-neutral LOH from HDR-adjacent recombination | no | no | no | BAF only | yes |

No single assay fills a column. The defensible characterization of an engineered population pairs a long-read, molecule-tagged on-target assay with a depth-and-allele-balance readout over at least the surrounding megabase, run against an unedited control from the same donor and the same electroporation, with the detection floor of each stated in the same units as the reported efficiencies.
