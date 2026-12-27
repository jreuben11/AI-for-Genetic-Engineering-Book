# Chapter 50 - Mutational Signatures

- [The count matrix](#the-count-matrix)
- [Non-negative matrix factorisation](#non-negative-matrix-factorisation)
- [Choosing the number of signatures](#choosing-the-number-of-signatures)
- [DBS and ID channels](#dbs-and-id-channels)
- [Reference and de novo signatures](#reference-and-de-novo-signatures)
- [Single-sample assignment and why it is unstable](#single-sample-assignment-and-why-it-is-unstable)
- [Aetiology attribution](#aetiology-attribution)
- [Homologous recombination deficiency](#homologous-recombination-deficiency)
- [Mismatch-repair deficiency](#mismatch-repair-deficiency)
- [Commands](#commands)

A mutational signature is a probability distribution over mutation types, interpreted as the footprint of one mutational process: a DNA damage source, a repair or replication defect, or an enzymatic activity. The inferential claim is that a tumour's mutation catalogue is a non-negative mixture of a small number of such distributions, and that the mixture weights quantify how much each process contributed. Signature analysis is the main route from a passenger catalogue (Ch. 49) to mechanism, and two of its outputs, homologous recombination deficiency and mismatch-repair deficiency, are prescribing decisions.

## The count matrix

The 96-channel SBS classification is the canonical representation. Each single base substitution is described by the substituted base, its 5' neighbour and its 3' neighbour. Pyrimidine normalisation collapses the two strands: a substitution is recorded with a pyrimidine (C or T) at the mutated position, reverse-complementing where the reference base is a purine, since a double-strand lesion is indistinguishable from its complement in an unstranded assay. Six substitution classes (C>A, C>G, C>T, T>A, T>C, T>G) times four 5' bases times four 3' bases gives 96 channels.

For a cohort of $S$ samples the data is a non-negative integer matrix $V \in \mathbb{Z}_{\geq 0}^{96 \times S}$, column $s$ holding sample $s$'s channel counts. Three preprocessing decisions determine what the factorisation can recover:

**Opportunity normalisation.** The trinucleotide composition of the sequenced territory is not uniform, and exome capture territory has a composition markedly different from the whole genome (CpG-rich, and depleted in the AT-rich contexts). Comparing exome-derived counts with genome-derived signatures without renormalising by the ratio of trinucleotide frequencies between the two territories assigns spurious weight to CpG-driven signatures. COSMIC distributes separate genome and exome reference matrices for this reason, and `SigProfilerMatrixGenerator` computes the counts against the correct build.

**Clustered mutation removal.** Kataegis and other localised hypermutation events violate the independence assumption behind the Poisson model below, and a single kataegic locus with hundreds of TpC mutations distorts a whole-genome profile. Clustered events are extracted into their own catalogue and factorised separately.

**Artefact handling.** FFPE deamination (C>T at CpG and elsewhere, orientation-biased), oxidative damage (C>A at CCG), and bait-capture artefacts generate reproducible profiles that NMF extracts as genuine-looking signatures. The COSMIC catalogue contains an explicit artefact class for exactly this reason: in v3.6, SBS27, SBS43, SBS45 through SBS60 and SBS95 are labelled as possible sequencing artefacts.

## Non-negative matrix factorisation

The model is

$$V \approx W H, \qquad W \in \mathbb{R}_{\geq 0}^{96 \times K}, \quad H \in \mathbb{R}_{\geq 0}^{K \times S},$$

with $K$ signatures. Column $k$ of $W$ is a signature, constrained to sum to one so that it is a distribution over channels; row $k$ of $H$ is that signature's exposure, in mutations, across samples.

Mutation counts are counts, so the natural noise model is Poisson: $V_{cs} \sim \text{Poisson}\big((WH)_{cs}\big)$ independently. The negative log-likelihood, dropping terms free of $W$ and $H$, is the generalised Kullback-Leibler divergence

$$D_{\mathrm{KL}}(V \,\|\, WH) = \sum_{c,s} \left[ V_{cs} \log \frac{V_{cs}}{(WH)_{cs}} - V_{cs} + (WH)_{cs} \right],$$

minimised subject to $W, H \geq 0$ and $\sum_c W_{ck} = 1$. The Frobenius alternative, $\|V - WH\|_F^2$, corresponds to homoscedastic Gaussian noise and therefore under-weights the low-count channels that distinguish signatures in sparse samples; it remains in use because it is faster and because `SigProfilerExtractor` exposes it as an option, but KL is the default there and is the right objective for counts.

The problem is non-convex in $(W, H)$ jointly and convex in each separately, which is what the multiplicative update rules of Lee and Seung exploit. For the KL objective the updates are

$$H_{ks} \leftarrow H_{ks} \frac{\sum_c W_{ck} V_{cs} / (WH)_{cs}}{\sum_c W_{ck}}, \qquad W_{ck} \leftarrow W_{ck} \frac{\sum_s H_{ks} V_{cs} / (WH)_{cs}}{\sum_s H_{ks}}.$$

Each update is a gradient step with a per-coordinate step size chosen so that the multiplicative form preserves non-negativity exactly, and each monotonically decreases the objective. Non-negativity is the entire source of the method's interpretability: an unconstrained factorisation of the same rank fits at least as well while producing components with negative channel weights, which have no reading as a mutational process.

```python
import jax
import jax.numpy as jnp
from functools import partial

jax.config.update("jax_enable_x64", True)
EPS = 1e-10


@partial(jax.jit, static_argnames=("n_iter",))
def nmf_kl(V, W0, H0, n_iter=2000):
    """Poisson/KL NMF by multiplicative updates. V: (96, S) counts,
    W: (96, K) signatures, H: (K, S) exposures."""
    ones = jnp.ones_like(V)

    def step(carry, _):
        W, H = carry
        R = V / (W @ H + EPS)
        H = H * (W.T @ R) / (W.T @ ones + EPS)
        R = V / (W @ H + EPS)
        W = W * (R @ H.T) / (ones @ H.T + EPS)
        scale = W.sum(axis=0, keepdims=True) + EPS   # fix the scale gauge
        W = W / scale
        H = H * scale.T
        return (W, H), None

    (W, H), _ = jax.lax.scan(step, (W0, H0), None, length=n_iter)
    return W, H


def kl_divergence(V, W, H):
    L = W @ H + EPS
    return jnp.sum(V * jnp.log((V + EPS) / L) - V + L)


def factorize(V, k, key, n_iter=2000, n_restarts=20):
    """Best of n_restarts random initialisations, by generalised KL."""
    C, S = V.shape
    kW, kH = jax.random.split(key)
    W0 = jax.random.uniform(kW, (n_restarts, C, k), minval=0.1, maxval=1.0)
    W0 = W0 / W0.sum(axis=1, keepdims=True)
    H0 = jax.random.uniform(kH, (n_restarts, k, S), minval=0.1, maxval=1.0)
    H0 = H0 * V.sum(axis=0) / H0.sum(axis=0)
    Ws, Hs = jax.vmap(lambda w, h: nmf_kl(V, w, h, n_iter))(W0, H0)
    losses = jax.vmap(lambda w, h: kl_divergence(V, w, h))(Ws, Hs)
    best = jnp.argmin(losses)
    return Ws[best], Hs[best], losses[best]
```

The scale gauge matters. $WH = (W\Lambda)(\Lambda^{-1}H)$ for any positive diagonal $\Lambda$, so the factorisation is identifiable only up to per-signature scaling and permutation. Renormalising $W$'s columns at every iteration pins the scale, and matching across runs resolves the permutation.

Two consequences of non-convexity are practical rather than theoretical. Random initialisation lands in different local optima, so a single run is uninterpretable and every production tool runs many restarts. And even at a global optimum, if the true $W$ has highly correlated columns, the objective is nearly flat along the direction that trades one for the other, so the solution is poorly determined even when the fit is excellent.

## Choosing the number of signatures

$K$ is not identifiable from fit alone: reconstruction error decreases monotonically in $K$, and at $K = 96$ the factorisation is exact and meaningless. Every usable criterion trades fit against reproducibility.

`SigProfilerExtractor` (Islam et al., *Cell Genomics* 2022) formalises this. For each $K$ from 1 to 25 it runs 100 factorisations, each on an independently Poisson-resampled copy of $V$, with normalisation to limit the influence of hypermutated samples (GMM by default). The 100 solutions are matched by the Hungarian algorithm, cluster centroids become the consensus signatures, and silhouette values over the matched clusters measure each signature's stability. A solution is admissible for whole genomes when mean signature stability exceeds 0.80 and no individual signature falls below 0.20 (0.70 and 0.10 for exomes). Among admissible solutions, Wilcoxon rank-sum tests on the per-sample reconstruction errors ($p < 0.05$) select the simplest $K$ that fits as well as the most complex admissible one. The test is skipped for exomes. Convergence is at least 10,000 and at most 1,000,000 multiplicative updates with tolerance $10^{-15}$.

The benchmark behind that design: against 13 other tools across 34 scenarios on roughly 60,000 synthetic genomes and 20,000 synthetic exomes, SigProfilerExtractor found 10% to 37% more true-positive signatures with 2.7-fold to 16-fold fewer false positives than the next seven tools on the hard noiseless SBS-96 scenarios, and 20% to 50% more true positives with more than fivefold fewer false positives at 5% noise on genomes. On exomes with 5% noise every tool degraded: mean F1 across tools was 0.46, and only SigProfilerExtractor exceeded 0.60.

Stability and reconstruction error disagree, and the disagreement is informative. Factorising a synthetic cohort of 60 genomes built from SBS1, SBS2, SBS5 and SBS13 with Poisson noise, the stability criterion above peaks at $K = 3$ (mean stability 0.927) and drops to 0.770 at the true $K = 4$, while generalised KL falls from 80,177 at $K = 3$ to 2,681 at $K = 4$ and then barely moves (2,544 at $K = 5$). Stability alone under-calls by one; the joint criterion recovers four. The under-call is systematic: the flat signature SBS5 is the one whose recovery is unstable, so a stability-only rule discards precisely the signature that is hardest to fit and most ubiquitous.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment


def extract_with_stability(V, k, n_replicates=40, seed=0):
    """Poisson-resample V, factorise each replicate at rank k, match replicate
    signatures to a reference solution, return consensus signatures and a
    per-signature silhouette-style stability."""
    rng = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed)
    reps = []
    for _ in range(n_replicates):
        Vb = rng.poisson(V).astype(float)
        key, sub = jax.random.split(key)
        W, _, _ = factorize(jnp.asarray(Vb), k, sub, n_iter=1500, n_restarts=8)
        W = np.asarray(W)
        reps.append(W / np.linalg.norm(W, axis=0, keepdims=True))

    ref = reps[0]
    aligned = [ref]
    for W in reps[1:]:
        _, col = linear_sum_assignment(1.0 - ref.T @ W)
        aligned.append(W[:, col])
    A = np.stack(aligned)                              # (R, 96, k)
    centroid = A.mean(axis=0)
    centroid /= np.linalg.norm(centroid, axis=0, keepdims=True)
    within = np.einsum("rck,ck->rk", A, centroid).mean(axis=0)
    between = np.array([max(centroid[:, j] @ centroid[:, l]
                            for l in range(k) if l != j) for j in range(k)])
    stability = (within - between) / np.maximum(1.0 - between, within)
    return centroid, stability
```

## DBS and ID channels

**DBS-78.** Of the 16 possible reference dinucleotides, four (AT, TA, CG, GC) are their own reverse complements and the remaining twelve collapse into six strand-agnostic pairs, giving ten reference doublets. A self-complementary doublet admits only 6 substituted doublets, the other six admit $3 \times 3 = 9$, so the taxonomy has $4 \times 6 + 6 \times 9 = 78$ classes. COSMIC v3.6 lists 22 DBS signatures (DBS1-DBS13 and DBS15-DBS22 as proposed signatures, DBS14 as a possible artefact). The best-characterised are DBS1 (CC>TT, UV) and DBS2 (CC>AA, tobacco and acetaldehyde).

**ID-83.** Indels are classified by size, by the affected base for 1 bp events, by the length of the repeat tract containing them, and by the microhomology at the deletion breakpoints:

| Group | Classes | Definition |
|---|---|---|
| 1 bp deletion | 24 | C or T, at homopolymer length 1 to 5 and 6+ |
| 1 bp insertion | 24 | C or T, into homopolymer length 0 to 4 and 5+ |
| 2-5+ bp deletion at repeats | 24 | size 2, 3, 4, 5+ by repeat count 1 to 5 and 6+ |
| 2-5+ bp insertion at repeats | 24 | size 2, 3, 4, 5+ by repeat count 0 to 4 and 5+ |
| Deletion with microhomology | 11 | size 2 (MH 1); 3 (MH 1-2); 4 (MH 1-3); 5+ (MH 1-4, 5+) |

The first four groups overlap in the reference implementation's internal taxonomy; the ID-83 matrix takes the 1 bp classes, the repeat classes for deletions and insertions, and the 11 microhomology deletion classes, totalling 83. COSMIC v3.6 lists 25 ID signatures. The microhomology deletion classes carry the signal that matters clinically: ID6, deletions of 5+ bp with 2+ bp microhomology, is the indel footprint of double-strand break repair by microhomology-mediated end joining in the absence of homologous recombination, and it is HRDetect's highest-weighted feature.

Indel channels are the ones most sensitive to the caller. Homopolymer-length classes depend on correct indel left-alignment and on the caller's behaviour in repeat tracts, and a pipeline change that alters indel representation changes the ID profile without any change in biology.

## Reference and de novo signatures

Two workflows exist and conflating them is the commonest analysis error in the field.

*De novo* extraction factorises a cohort matrix and reports whatever components the data support. It can discover a process absent from the reference catalogue, which is the only way the catalogue ever grew, and it requires a cohort: tens of samples at minimum, hundreds for anything beyond the dominant processes. Its output is a set of anonymous components that must then be interpreted.

Reference fitting takes $W$ as fixed, equal to the COSMIC catalogue or a subset of it, and solves only for $H$. This is the operation performed on a single clinical sample, and it is a different and worse-posed problem than extraction.

The two are bridged by decomposition: `SigProfilerExtractor` maps each de novo signature onto a non-negative combination of COSMIC references by NNLS with an add-remove procedure, so a de novo component that is a blend of two reference signatures is reported as such. That step is where interpretive errors enter: forcing a genuinely novel component onto the reference basis produces a plausible two-signature blend and silently hides the discovery, while accepting a component that is an artefact admits a fictitious process.

The COSMIC SBS catalogue grew from 22 signatures in 2013 to 86 in v3.4 (October 2023) and 101 in v3.6 (May 2026), numbered to SBS113. Catalogue growth has a direct cost for fitting: Medo et al. (2024, arXiv:2310.01562) found that replacing COSMIC v3 (67 signatures) with v3.2 (78) increased the fitting error for most of the twelve tools they benchmarked, through overfitting.

## Single-sample assignment and why it is unstable

Reference fitting with a fixed $W$ reduces, for Gaussian noise, to non-negative least squares,

$$\hat{h} = \arg\min_{h \geq 0} \| v - W h \|_2^2,$$

or its Poisson analogue. The difficulty is a property of $W$, not of the solver.

The v3.6 GRCh37 SBS catalogue is a $96 \times 101$ matrix. It has more columns than rows: the dictionary is over-complete, the linear system is underdetermined, and without the non-negativity constraint the solution set would be an affine subspace of dimension at least 5. Non-negativity cuts that down to a polytope, which may still contain many points, and only the objective's curvature in the remaining directions makes one of them preferred. That curvature is weak: the condition number of the column-normalised v3.6 catalogue is roughly 2,180, with the five smallest singular values at 0.0019, 0.0017, 0.0014, 0.00072 and 0.00059 (computed from the catalogue shipped with `SigProfilerAssignment` v3.6). Twenty-five signature pairs have cosine similarity above 0.85, ten above 0.90, and the closest pair (SBS10d and SBS56) sits at 0.979.

Signature flatness compounds collinearity. Fitting difficulty correlates with the exponentiated Shannon index of a signature's profile (Spearman $\rho$ 0.78-0.84 depending on mutation count, rising to 0.86-0.90 when multiplied by a similarity measure against the other signatures; Medo et al. 2024). On the v3.6 catalogue the exponentiated Shannon index is 3.4 for SBS2 and 6.5 for SBS1, both sharply peaked and easily identified, against 73.4 for SBS5 and 80.2 for SBS3, both nearly uniform over the 96 channels. SBS3, the HRD signature and the one carrying therapeutic weight, has cosine similarity 0.79 with SBS5 and 0.75 to 0.83 with the three SBS40 components. Assigning SBS3 in a single sample means distinguishing one near-flat distribution from four others that are nearly the same flat distribution, using a multinomial sample of a few thousand draws.

The magnitude of the resulting instability is easy to measure. Take a sample whose true composition is 20% SBS1, 50% SBS5 and 30% SBS3, draw $N$ mutations multinomially, and solve NNLS against the full 101-signature catalogue:

```python
import numpy as np
import pandas as pd
from scipy.optimize import nnls

W = pd.read_csv("COSMIC_v3.6_SBS_GRCh37.txt", sep="\t", index_col=0)
cols = list(W.columns)
W = W.values / W.values.sum(axis=0, keepdims=True)

truth = {"SBS1": 0.20, "SBS5": 0.50, "SBS3": 0.30}
p = sum(w * W[:, cols.index(s)] for s, w in truth.items())
rng = np.random.default_rng(0)

for N in (300, 1_000, 10_000, 100_000):
    est = []
    for _ in range(200):
        x, _ = nnls(W, rng.multinomial(N, p).astype(float))
        est.append(x / max(x.sum(), 1e-9))
    E = np.array(est)
    active = (E > 0.01).sum(axis=1)
    row = {s: (np.median(E[:, cols.index(s)]),
               np.mean(E[:, cols.index(s)] > 0.01)) for s in truth}
    print(N, {k: (round(v[0], 3), round(v[1], 2)) for k, v in row.items()},
          "active:", int(np.median(active)))
```

At $N = 300$, roughly a whole-exome burden, SBS5 (true weight 0.50) receives zero weight in 76% of replicates and the median number of signatures carrying more than 1% weight is 18, against a truth of three. At $N = 1{,}000$ the median SBS5 estimate is 0.106 and it is still absent in a third of replicates. At $N = 10{,}000$ the median estimates are 0.195, 0.376 and 0.259 against truths of 0.20, 0.50 and 0.30, with nine active signatures. Only at $N = 100{,}000$, a hypermutator genome, do the estimates (0.198, 0.459, 0.286) and the active count (median 3) approach the truth, and even there the flat signature's mass is biased low because it leaks to its near-collinear neighbours. Sampling error alone accounts for the shape of this: fitting error scales as roughly $N^{-1/2}$ for every tool tested.

Four practical consequences follow.

Constraining the reference set helps, but only if the constraint is right. Restricting $W$ to the signatures previously seen in the tumour type plus artefact signatures reduces fitting error substantially for most tools; the methods insensitive to a large reference set (`SigProfilerSingleSample`, `SigProfilerAssignment`) benefit least, because they already prune. Constraining the set *ad hoc*, by dropping signatures that appear inactive in the samples at hand, produces inferior results.

An absent signature is worse than a redundant one. When a process active in the sample is not in the reference catalogue, its mutations are redistributed across the available signatures, and tool-to-tool disagreement grows with the out-of-reference contribution. Medo et al. report that at 20% out-of-reference activity both precision and sensitivity degrade considerably for all tools, and conclude that an incomplete catalogue is a larger problem than an over-large one.

Reconstruction similarity is not accuracy. The sample-level reconstruction cosine reported by `SigProfilerSingleSample` and `SigProfilerAssignment` depends strongly on the mutation count, so no universal threshold on it separates good fits from bad.

Report an interval. Bootstrapping the mutation catalogue and refitting, exactly as in the snippet above, is cheap and is the only honest way to present a single-sample exposure. A point estimate of "12% SBS3" from 400 exome mutations is not a measurement.

Tool choice follows the mutation count. Across eight cancer types' empirical exposure profiles, `SigProfilerSingleSample` had the lowest fitting error at 100 mutations per sample, `SigProfilerAssignment` at 2,000 (mean fitting error 0.055, with `mmsig` close), and `SigProfilerAssignment` with `MuSiCal` at 50,000. Tools that are plain NNLS, represented by `MutationalPatterns`, lose precision to overfitting at every count.

## Aetiology attribution

A signature's aetiology is an inference, not a measurement, and the evidence comes in four grades.

**Experimental induction.** Exposing a cell line or organoid to a mutagen and sequencing clonal descendants produces the signature directly. This is the only direct evidence, and it anchors the tobacco (SBS4), aristolochic acid (SBS22), UV (SBS7a-d) and platinum (SBS31, SBS35) attributions, among others.

**Genotype-phenotype association.** A signature co-occurs with a biallelic defect in a named gene: SBS3 with *BRCA1/BRCA2* loss, SBS6/14/15/20/21/26/44 with mismatch-repair deficiency, SBS10a/10b with *POLE* exonuclease-domain mutation, SBS36 with *MUTYH* loss. Strong when the defect is biallelic and verified, and weak otherwise, because a monoallelic variant of uncertain significance co-occurring with a signature is the kind of evidence that circularly justifies calling the variant pathogenic.

**Epidemiological correlation.** A signature's exposure correlates with an exposure variable across a cohort. Weakest grade, confounded by everything that correlates with the exposure.

**Mechanistic plausibility.** The channel pattern matches a known chemistry: APOBEC3A/B deaminate cytosine in TpC context on single-stranded DNA, which is SBS2 and SBS13; spontaneous 5-methylcytosine deamination gives C>T at CpG, which is SBS1 and is clock-like because the rate is proportional to time rather than to division in most tissues.

Three signatures with no accepted aetiology (SBS5, SBS40, SBS39 among them) carry a large share of the mutations in many tumour types, which bounds how much of a catalogue can be mechanistically explained at all. SBS5's clock-like behaviour and flat profile make it both the most ubiquitous and the least informative component of any fit.

## Homologous recombination deficiency

HRD is the clinically dominant application. Loss of *BRCA1*, *BRCA2* or another homologous recombination gene forces double-strand break repair onto error-prone pathways, and the resulting genome is both characteristically scarred and sensitive to PARP inhibition and platinum. Two classes of readout exist, and the distinction matters because they measure different things.

**Scar-based scores.** The Myriad myChoice CDx genomic instability score (GIS) combines three allele-specific copy-number measures: loss of heterozygosity (LOH), telomeric allelic imbalance (TAI) and large-scale state transitions (LST). The FDA-approved ovarian indication uses GIS $\geq 42$, a threshold set at the fifth percentile of scores in BRCA-deficient tumours; a lower cutoff of 33, the first percentile of BRCA-deficient ovarian and breast tumours, has been evaluated for breast cancer. BRCA1/2 status is assessed separately and reported alongside the GIS rather than entering it, with deficiency defined as a deleterious variant plus LOH of the affected gene, or multiple deleterious variants in the same gene. Scar scores are computable from SNP arrays or targeted panels, which is why they reached the clinic first, and they are cumulative and irreversible: a tumour that lost HR function, accumulated scars, and then restored function by a reversion mutation still scores positive while no longer being PARP-sensitive. Scar-based positivity is a statement about the tumour's history.

**Signature-based scores.** HRDetect (Davies et al., *Nat. Med.* 2017) is a lasso logistic regression with non-negative coefficients over six whole-genome features, trained on 77 BRCA1/BRCA2-null and 234 quiescent tumours:

| Feature | Weight |
|---|---|
| Microhomology-mediated deletions | 2.398 |
| SBS signature 3 | 1.611 |
| Rearrangement signature 3 (clustered tandem duplications) | 1.153 |
| Rearrangement signature 5 (deletions) | 0.847 |
| HRD index (the LOH-based scar score) | 0.667 |
| SBS signature 8 | 0.091 |

with intercept $-3.364$ on log-transformed standardised features, and a reported probability cutoff of 0.7. On the 560-breast-cancer cohort (371 samples with verifiable status) sensitivity was 98.7% at AUC 0.98. Generalisation is where the method's dependence on whole-genome data shows: applying the WGS-trained weights to exomes gave 46.8% sensitivity, and retraining on exome data recovered 73% (56/77) while calling 12 additional samples not previously identified as deficient. Low-coverage (10x) WGS gave 86%. The scar index alone gave 60%.

The ranking of features is the substantive result. The indel channel, not SBS3, carries most of the signal, which is consistent with mechanism: microhomology-mediated end joining produces a specific, sharply peaked indel profile, whereas SBS3 is nearly flat and therefore nearly unidentifiable in a single sample. An HRD call built on SBS3 exposure alone inherits every instability described above, which is why the published classifiers are composites and why a reported "SBS3-positive" result from a panel assay should be treated as uninterpretable.

## Mismatch-repair deficiency

MMR deficiency produces both a microsatellite phenotype and a signature phenotype, and clinical practice uses the former.

The signature phenotype is a group: SBS6, SBS14, SBS15, SBS20, SBS21, SBS26 and SBS44 on the substitution side, plus ID1 and ID2 (1 bp insertions and deletions at homopolymers) on the indel side. SBS14 and SBS20 are the combined phenotypes of MMR deficiency with concurrent polymerase proofreading defects, which separates them from the rest. The group is internally collinear, so the stable readout is the group's total exposure rather than any member's.

The microsatellite phenotype is measured directly. MSIsensor compares the read-length distribution at each microsatellite between tumour and matched normal and reports the percentage of unstable sites. MSIsensor-pro (Jia et al., *Genomics Proteomics Bioinformatics* 2020) removes the matched-normal requirement: it models polymerase slippage at each site as a multinomial and estimates a deletion probability $p$ per site by maximum likelihood, then calls a site unstable when $p$ exceeds $\mu_i + 3\sigma_i$ computed over 1,532 TCGA normal controls. The reported AUCs on those TCGA samples are 0.994 on discriminative sites and 0.993 on all 11,666 sites, against 0.989 for matched-normal MSIsensor, 0.986 for MANTIS and 0.594 for mSINGS, and runtime is 3-4 minutes per sample against 15 for MSIsensor and 119 for MANTIS. Those figures come from a design where the same 1,532 samples supplied the normal baseline, the discriminative-site selection and the evaluation, with no independent cohort, so they are optimistic and the gap over matched-normal MSIsensor is not tested for significance.

Three failure modes recur. Panel assays cover few microsatellites, so the percentage-unstable statistic has high variance and each panel needs its own threshold rather than a transferred one. Low purity pushes every site's length distribution toward the normal's and produces false MSS calls. And *MLH1* promoter hypermethylation, the commonest cause of sporadic MMR deficiency, is invisible to a DNA sequencing assay that does not interrogate methylation, so a negative germline and somatic variant search in the MMR genes does not contradict an MSI-high call.

## Commands

```bash
# 1. Build the SBS-96, DBS-78 and ID-83 matrices from VCFs or MAFs.
#    One directory of per-sample VCFs; the genome build must match the calls.
python - <<'PY'
from SigProfilerMatrixGenerator.scripts import SigProfilerMatrixGeneratorFunc as m
m.SigProfilerMatrixGeneratorFunc(
    "cohort", "GRCh38", "/data/vcfs",
    exome=False, bed_file=None, plot=True,
    tsb_stat=True,            # transcriptional strand bias test
    seqInfo=True)
PY
# -> /data/vcfs/output/SBS/cohort.SBS96.all, .../DBS/cohort.DBS78.all,
#    .../ID/cohort.ID83.all

# 2. De novo extraction with stability-based rank selection.
python - <<'PY'
from SigProfilerExtractor import sigpro as sig
sig.sigProfilerExtractor(
    "matrix", "sigpro_out",
    "/data/vcfs/output/SBS/cohort.SBS96.all",
    reference_genome="GRCh38",
    minimum_signatures=1, maximum_signatures=15,
    nmf_replicates=100,            # 100 factorisations per rank
    resample=True,                 # Poisson resampling per replicate
    nmf_init="random",
    objective_function="kullback-leibler",
    matrix_normalization="gmm",
    min_nmf_iterations=10000, max_nmf_iterations=1000000,
    nmf_tolerance=1e-15,
    cosmic_version=3.4, collapse_to_SBS96=True,
    cpu=16, gpu=False)
PY

# 3. Reference fitting for samples that cannot support extraction.
SigProfilerAssignment \
  --samples /data/vcfs/output/SBS/cohort.SBS96.all \
  --output  assign_out \
  --input_type matrix \
  --context_type 96 \
  --cosmic_version 3.4 \
  --genome_build GRCh38 \
  --collapse_to_SBS96 True \
  --exclude_signature_subgroups "['Artifact_signatures']" \
  --exome False

# 4. Microsatellite instability, matched-normal and tumour-only.
msisensor-pro scan -d GRCh38.fa -o microsatellites.list
msisensor-pro msi  -d microsatellites.list \
                   -n normal.bam -t tumour.bam -o msi_matched
msisensor-pro baseline -d microsatellites.list -i normal_bam_list.txt \
                       -o baseline_dir
msisensor-pro pro -d baseline_dir/microsatellites.list_baseline \
                  -t tumour.bam -o msi_tumour_only
```

Exome inputs require `exome=True` in step 1 and `--exome True` in step 3 so that the trinucleotide opportunity of the capture territory is used; omitting it is the single most common error in clinical signature pipelines and biases every CpG-driven exposure upward.
