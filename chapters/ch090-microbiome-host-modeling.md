# Chapter 90 - Microbiome–Host Modeling

A sequencing run returns a fixed number of reads, so what it measures is the composition of a sample, never the abundance of anything in it. The second constraint is the size of the effect being sought: in the largest careful meta-analysis of a disease signature, the study a sample came from explained 5.0% of the variance in overall microbiome composition and the disease explained 0.9% (Wirbel et al., *Nat. Med.* 2019, doi:10.1038/s41591-019-0406-6, figures from Fig. 1 and p. 680). Every method below is asked to recover a small, confounded effect from data that carry no absolute scale.

## Sequencing measures a composition

Write the observed vector of relative abundances as $p \in S^{D}$, the $(D-1)$-dimensional simplex $\{p : p_i > 0, \sum_i p_i = 1\}$. The constraint has an immediate consequence for covariance. From $\sum_i p_i = 1$,

$$
\sum_{j} \operatorname{cov}(p_i, p_j) = \operatorname{cov}\Big(p_i, \sum_j p_j\Big) = 0
\quad\Longrightarrow\quad
\sum_{j \neq i} \operatorname{cov}(p_i, p_j) = -\operatorname{var}(p_i) < 0.
$$

The off-diagonal covariances of any composition sum to a negative number for every part, so some correlations must be negative whatever the underlying biology does. For $D$ exchangeable parts the expected pairwise correlation is $-1/(D-1)$. Correlation networks built on proportions therefore report spurious mutual exclusion, and the effect is strongest where it is most often interpreted: between the few abundant taxa that dominate the total.

### Log-ratio transforms

Aitchison's resolution is to work with ratios between parts, which are invariant to the unknown total. Three transforms are standard.

- **Additive log-ratio**: $\mathrm{alr}(p)_i = \log(p_i / p_r)$ for a chosen reference part $r$, giving $D-1$ coordinates. Simple, interpretable, but not isometric — distances in alr coordinates depend on the reference.
- **Centred log-ratio**: $\mathrm{clr}(p)_i = \log\big(p_i / g(p)\big)$, with $g(p) = (\prod_j p_j)^{1/D}$ the geometric mean. Symmetric in the parts, but the coordinates sum to zero, so the clr covariance matrix has rank $D-1$ and is singular. Any method requiring an invertible covariance (linear discriminant analysis, Gaussian graphical models) fails on clr coordinates unless regularised, and a clr coordinate is still a ratio against a sample-specific denominator, so "taxon $i$ increased in clr" means "increased relative to the geometric mean of this sample", not "increased".
- **Isometric log-ratio**: $\mathrm{ilr}(p) = \mathrm{clr}(p) V$, with $V$ a $D \times (D-1)$ orthonormal basis of the clr hyperplane, typically constructed from a sequential binary partition. Full rank and isometric, at the cost that each coordinate is a balance between two groups of parts chosen by the analyst.

### Zeros

Log-ratios require strictly positive parts, and count tables are mostly zeros. The zeros are not one kind. A *structural* zero means the taxon is absent from the environment; a *count* zero means it is present below the detection limit set by sequencing depth; a *rounded* zero is a small true proportion recorded as zero. Only the first is a true zero, and the three are indistinguishable from a single sample.

Adding a pseudocount of 1 to every cell is the common fix and it distorts ratios among the observed parts, most severely in shallow samples where the pseudocount is a large fraction of the smallest counts. Bayesian multiplicative replacement does better: replace each zero with the Dirichlet posterior mean under a prior, then scale the observed parts down by the mass assigned to the zeros, which leaves every ratio among observed parts unchanged.

```python
"""Log-ratio transforms with Bayesian multiplicative zero replacement."""
import numpy as np

rng = np.random.default_rng(1)

def bayesian_multiplicative_replacement(counts, alpha=0.5):
    """Dirichlet posterior mean for zero parts, multiplicative rescaling for the rest.

    Zeros take t_i = (alpha) / (n + D*alpha); observed parts are scaled by
    (1 - sum t_zeros) so every ratio among observed parts is preserved exactly.
    """
    counts = np.asarray(counts, float)
    n = counts.sum(axis=1, keepdims=True)
    D = counts.shape[1]
    post = (counts + alpha) / (n + D * alpha)
    zero = counts == 0
    out = counts / n
    repl = np.where(zero, post, 0.0)
    out = np.where(zero, post, out * (1.0 - repl.sum(axis=1, keepdims=True)))
    return out

def clr(p):
    lp = np.log(p)
    return lp - lp.mean(axis=1, keepdims=True)

def helmert_basis(D):
    """Orthonormal basis of the clr hyperplane; columns are the ilr contrasts."""
    V = np.zeros((D, D - 1))
    for i in range(1, D):
        V[:i, i - 1] = 1.0 / i
        V[i, i - 1] = -1.0
        V[:, i - 1] *= np.sqrt(i / (i + 1.0))
    return V

def ilr(p):
    return clr(p) @ helmert_basis(p.shape[1])

# --- the Pearson-on-proportions artefact -------------------------------------
D, nsamp = 5, 400
absolute = rng.lognormal(mean=np.array([6.0, 5.5, 4.0, 3.0, 2.0]), sigma=0.6,
                         size=(nsamp, D))                 # independent by construction
depth = rng.integers(20_000, 60_000, size=(nsamp, 1))
props = absolute / absolute.sum(axis=1, keepdims=True)
counts = np.vstack([rng.multinomial(int(d), p) for d, p in zip(depth.ravel(), props)])

cor_abs = np.corrcoef(np.log(absolute).T)
cor_prop = np.corrcoef(props.T)
print("mean off-diagonal Pearson r")
off = ~np.eye(D, dtype=bool)
print(f"  log absolute abundance : {cor_abs[off].mean():+.3f}")
print(f"  proportions            : {cor_prop[off].mean():+.3f}")

# --- transforms on counts with structural zeros ------------------------------
counts[:, 4] = np.where(rng.random(nsamp) < 0.6, 0, counts[:, 4])   # a sparse taxon
p = bayesian_multiplicative_replacement(counts)
assert np.allclose(p.sum(axis=1), 1.0)
nz = counts[0] > 0
assert np.allclose(p[0, nz] / p[0, nz].sum(),
                   counts[0, nz] / counts[0, nz].sum())             # ratios preserved

Z, Y = clr(p), ilr(p)
print(f"\nclr rows sum to zero: {np.abs(Z.sum(axis=1)).max():.2e}")
print(f"rank of clr covariance : {np.linalg.matrix_rank(np.cov(Z.T)):d} of {D}")
print(f"rank of ilr covariance : {np.linalg.matrix_rank(np.cov(Y.T)):d} of {D - 1}")
print(f"clr(x) @ V == ilr(x)   : {np.allclose(Z @ helmert_basis(D), Y)}")

# rarefying does not change the geometry: it only lowers the count precision
rare = np.vstack([rng.multinomial(int(counts.sum(axis=1).min()), r)
                  for r in counts / counts.sum(axis=1, keepdims=True)])
print(f"\nmean |clr| difference after rarefying: "
      f"{np.abs(clr(bayesian_multiplicative_replacement(rare)) - Z).mean():.3f}")
print(f"mean off-diagonal r of rarefied proportions: "
      f"{np.corrcoef((rare / rare.sum(axis=1, keepdims=True)).T)[off].mean():+.3f}")
```

Independent absolute abundances give a mean off-diagonal correlation near zero; the same data as proportions give a negative one, and rarefying does not remove it.

### What rarefying does and does not do

Rarefying subsamples every library to a common depth. It equalises the count precision across samples, which matters for richness estimators that are strongly depth-dependent, and it throws away reads. It does not address compositionality, because a rarefied sample is still a composition — the sum is merely fixed at a smaller number. The claim that rarefying "normalises" the data confuses two problems: variable sequencing depth, which rarefying does address at the cost of power, and the absence of an absolute scale, which it does not touch.

### Absolute scale and reference frames

The missing scale can be restored experimentally, by flow cytometry of total cell counts or by spiking in a known quantity of an exogenous organism or oligonucleotide, and the consequences of not restoring it are measurable. Morton et al. analysed saliva before and after tooth brushing with paired flow cytometry (n = 32). Total load fell after brushing. On relative data *Actinomyces* appeared to increase (t = 3.74, p = 0.002), while absolute data showed only *Haemophilus* decreasing (t = −2.155, p = 0.0478); both taxa in fact fell, and *Haemophilus* fell more, so "it is incorrect to conclude that *Actinomyces* increases after tooth brushing" (Morton et al., *Nat. Commun.* 2019, 10, doi:10.1038/s41467-019-10656-5).

Their general argument is that differential abundance on relative data is unidentifiable: "Infinite different outcomes produce the same 2:1 ratio of orange to blue." The unknown bias is the ratio of total microbial loads between conditions, $\log(N_A/N_B)$, and its sign decides the error made — positive gives false negatives, negative gives false positives. A log-ratio against a chosen denominator cancels the bias exactly, because the constant appears in numerator and denominator alike: in the same data the *Actinomyces*:*Haemophilus* log-ratio reproduced the correct conclusion without any flow cytometry (t = 5.289, p = 9.07 × 10⁻⁵). That denominator is the *reference frame*, and the price is that it must be chosen: there are $2^N$ possible reference frames for $N$ microbes, and the authors concede that "picking a reference frame for hypothesis testing is still an outstanding challenge". Their Songbird implementation fits a multinomial regression in alr coordinates with a zero-centred normal prior on coefficients, estimated by MAP with stochastic gradient descent, and reports coefficients as rankings rather than per-taxon effects, with the explicit caveat that "a zero valued coefficient does not imply that the corresponding species abundance has not changed".

Count matrices, normalisation and the compositional nature of sequencing counts in general are Ch. 12.

## Differential abundance

```python
"""ALDEx2-style differential abundance: Dirichlet Monte-Carlo over clr coordinates."""
import numpy as np
from scipy.stats import ttest_ind, false_discovery_control

rng = np.random.default_rng(7)

def dirichlet_clr_instances(counts, n_mc=128, prior=0.5, rng=rng):
    """Draw n_mc posterior compositions per sample and clr-transform each.

    The Dirichlet(count + prior) posterior propagates counting error, so a taxon seen
    3 times in 30,000 reads carries a wide clr interval instead of a point estimate.
    """
    n_samp, n_tax = counts.shape
    out = np.empty((n_mc, n_samp, n_tax))
    for i in range(n_samp):
        draws = rng.dirichlet(counts[i] + prior, size=n_mc)
        out[:, i, :] = np.log(draws) - np.log(draws).mean(axis=1, keepdims=True)
    return out

def aldex_t(counts, group, n_mc=128):
    """Expected Welch p-value and effect size over Monte-Carlo instances."""
    inst = dirichlet_clr_instances(counts, n_mc)
    a, b = inst[:, group == 0, :], inst[:, group == 1, :]
    p = np.empty((n_mc, counts.shape[1]))
    eff = np.empty_like(p)
    for m in range(n_mc):
        p[m] = ttest_ind(a[m], b[m], axis=0, equal_var=False).pvalue
        diff = b[m].mean(axis=0) - a[m].mean(axis=0)
        # ALDEx2's effect size: between-group difference over the larger within dispersion
        disp = np.maximum(a[m].std(axis=0, ddof=1), b[m].std(axis=0, ddof=1))
        eff[m] = diff / np.maximum(disp, 1e-12)
    return p.mean(axis=0), eff.mean(axis=0)

# --- synthetic community: 2 of 30 taxa shift, total load also shifts ----------
n_per, n_tax = 25, 30
base = rng.lognormal(mean=3.0, sigma=1.0, size=n_tax)
group = np.repeat([0, 1], n_per)
base[0] *= 40.0                       # taxon 0 dominates the community
absolute = np.tile(base, (2 * n_per, 1)) * rng.lognormal(0, 0.4, (2 * n_per, n_tax))
absolute[group == 1, 0] *= 4.0        # the only true increase
absolute[group == 1, 1] *= 0.25       # the only true decrease
absolute[group == 1] *= 2.0           # whole-community load doubles in group 1

props = absolute / absolute.sum(axis=1, keepdims=True)
depth = rng.integers(8_000, 40_000, size=2 * n_per)
counts = np.vstack([rng.multinomial(int(d), p) for d, p in zip(depth, props)])

p, eff = aldex_t(counts, group)
q = false_discovery_control(p, method="bh")
flag = np.flatnonzero((q < 0.05) & (np.abs(eff) > 1.0))
print(f"{'taxon':>6}{'q':>12}{'effect':>9}")
for t in np.argsort(p)[:5]:
    print(f"{t:>6}{q[t]:>12.2e}{eff[t]:>9.2f}")
print(f"flagged (q<0.05 and |effect|>1): {flag.tolist()}  (planted: [0, 1])")

# A naive proportion t-test on the same data, for contrast.
naive = ttest_ind(props[group == 0], props[group == 1], axis=0, equal_var=False).pvalue
qn = false_discovery_control(naive, method="bh")
print(f"naive proportion t-test, q<0.05: {np.flatnonzero(qn < 0.05).tolist()}")
```

With a dominant taxon that genuinely quadruples, the proportion t-test flags all 30 taxa, because every other taxon's share is compressed; the Dirichlet-Monte-Carlo clr test, with an effect-size filter, flags the two that changed. That is the compositional false-positive mechanism in its purest form, and it is why ALDEx2 pairs a p-value with an effect size and advises filtering on the latter: the p-value measures confidence that a clr coordinate differs, the effect size measures whether the difference is large relative to within-group dispersion.

The methods in use fall into three families. Log-ratio methods (ALDEx2, ANCOM and ANCOM-BC, Songbird) model the constraint directly; ANCOM-BC adds an explicit per-sample sampling-fraction bias term estimated from the data, which recovers an absolute-abundance interpretation under the assumption that the bias is taxon-independent. Count models imported from RNA-seq (edgeR, DESeq2, limma-voom) assume a negative-binomial or transformed-Gaussian mean-variance relationship and normalise by a library-size factor, which is a compositional assumption in disguise. Non-parametric tests (Wilcoxon, LEfSe) make no distributional assumption and no compositional correction either.

Nearing et al. ran 14 of these on 38 16S datasets totalling 9,405 samples, and the results are the field's most useful calibration (*Nat. Commun.* 2022, 13, doi:10.1038/s41467-022-28034-z).

- **Disagreement in volume.** The mean share of ASVs called significant ranged across methods from 3.8% to 32.5% on 10%-prevalence-filtered data and from 0.8% to 40.5% unfiltered. ALDEx2 (mean 1.4%) and ANCOM-II (0.8%) were the most conservative unfiltered; filtered, ANCOM-II was most stringent at 3.8%, against edgeR at 32.5% and LEfSe at 27.5%.
- **Disagreement in identity.** Almost 40% of significant ASVs identified by ALDEx2 were shared across all other tools, while edgeR and LEfSe produced the highest fractions of calls no other tool made, 11.4% and 9.6%.
- **False positives under a null.** With labels permuted in eight of the datasets, limma-voom called more than 5% of ASVs significant on average in five of eight unfiltered datasets; on filtered data edgeR ranged from 0.69% to 27.9% and LEfSe from 3.4% to 5.1%; Wilcoxon on clr-transformed unfiltered data called more than 90% of ASVs significant in eight separate datasets. MaAsLin2 and Wilcoxon on rarefied data found nothing in most tested datasets (6/8 and 7/8).
- **Consistency across independent datasets.** On five diarrhoea datasets restricted to the 218 genera found in all of them, edgeR called a mean of 46.0 significant genera (SD 12.9) and ALDEx2 17.6, but ALDEx2's calls were 1.35-fold more consistent across datasets than chance against edgeR's 1.10-fold.

The authors recommend 10% prevalence filtering before testing and a consensus across methods, and decline to conclude that rarefaction-requiring tools are less reliable in general. The defensible reading is narrower and harder: a method's call count is not its power, several widely used tools do not control the false discovery rate at their nominal level on real microbiome count data, and the methods whose calls replicate across datasets are the conservative log-ratio ones.

## Disease signatures and whether they transfer

A disease-signature classifier is only as good as its performance on a cohort it was not trained on. Three evaluations differ, and conflating them is the commonest error in the literature: within-study cross-validation, study-to-study transfer (train on one cohort, test on another), and leave-one-study-out (train on all but one, test on the held-out one).

```python
"""Within-study CV, study-to-study transfer, and leave-one-study-out, with a batch control."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(3)
N_STUDY, N_PER, N_TAX = 6, 80, 300
SHARED_EFFECT, LOCAL_EFFECT, STUDY_EFFECT = 0.30, 0.75, 1.3   # clr-scale shifts

def simulate():
    """Case-control shift = a signature shared by all studies + one local to each.

    The local component is what within-study cross-validation can exploit and
    transfer cannot: cohorts differ in diet, medication and assay (Ch. 83).
    """
    shared = rng.choice(N_TAX, 20, replace=False)
    shared_sign = rng.choice([-1.0, 1.0], shared.size)
    X, y, s = [], [], []
    for k in range(N_STUDY):
        batch = rng.choice(N_TAX, 80, replace=False)
        local = rng.choice(N_TAX, 20, replace=False)
        local_sign = rng.choice([-1.0, 1.0], local.size)
        z = rng.normal(0, 1.0, (N_PER, N_TAX))                 # clr coordinates, as above
        z[:, batch] += rng.normal(0, STUDY_EFFECT, 80)         # study effect
        label = rng.integers(0, 2, N_PER)
        z[np.ix_(label == 1, shared)] += SHARED_EFFECT * shared_sign
        z[np.ix_(label == 1, local)] += LOCAL_EFFECT * local_sign
        X.append(z); y.append(label); s.append(np.full(N_PER, k))
    return np.vstack(X), np.concatenate(y), np.concatenate(s)

X, y, study = simulate()
CV = StratifiedKFold(5, shuffle=True, random_state=0)
model = lambda: make_pipeline(StandardScaler(),
                              LogisticRegression(alpha=5.0, max_iter=5000))

within = np.array([cross_val_score(model(), X[study == k], y[study == k],
                                   cv=CV, scoring="roc_auc").mean()
                   for k in range(N_STUDY)])

transfer = np.full((N_STUDY, N_STUDY), np.nan)
for k in range(N_STUDY):
    m = model().fit(X[study == k], y[study == k])
    for j in range(N_STUDY):
        if j != k:
            transfer[k, j] = roc_auc_score(y[study == j],
                                           m.predict_proba(X[study == j])[:, 1])

loso = np.array([roc_auc_score(y[study == k],
                               model().fit(X[study != k], y[study != k])
                               .predict_proba(X[study == k])[:, 1])
                 for k in range(N_STUDY)])

# Control: predict study of origin from the same features.
study_auc = np.array([cross_val_score(model(), X, (study == k).astype(int),
                                      cv=CV, scoring="roc_auc").mean()
                      for k in range(N_STUDY)])

print(f"{'study':>6}{'within CV':>11}{'transfer out':>14}{'LOSO':>8}")
for k in range(N_STUDY):
    print(f"{k:>6}{within[k]:>11.3f}{np.nanmean(transfer[k]):>14.3f}{loso[k]:>8.3f}")
print(f"{'mean':>6}{within.mean():>11.3f}{np.nanmean(transfer):>14.3f}{loso.mean():>8.3f}")
print(f"optimism of within-study CV over transfer: {within.mean() - np.nanmean(transfer):+.3f}")
print(f"mean AUC for predicting study of origin:   {study_auc.mean():.3f}")
```

The gap this harness reports is set by the ratio of local to shared effect, which is a modelling choice, not a measurement; the harness is for auditing a pipeline, and the empirical magnitudes come from meta-analyses. Note the control: the same features predict study of origin at AUC 1.000 here, and the point of reporting that number is that a classifier evaluated only within studies can be fitting batch structure whose label-correlation is accidental.

Wirbel et al. measured the real quantities for colorectal cancer across eight studies. Within-study cross-validation AUROC ranged from 0.69 to 0.92 for species-level models. Study-to-study transfer lost 0.07 ± 0.12 AUROC on average. Leave-one-study-out ranged from 0.71 to 0.91, or ≥0.83 with the United States study excluded as an outlier, and was 0.076 ± 0.03 better than pairwise transfer because it trains on more cohorts. On three external validation cohorts, species-based LOSO AUROCs were 0.79 to 0.81. Their conclusion — "one can expect a CRC detection accuracy ≥0.8 (AUROC) for any new CRC study using similarly generated metagenomic data" — is among the better-supported transfer claims in the field, and the qualifier "similarly generated" carries weight. (Their own sample counts are internally inconsistent: the abstract gives n = 768 while the introduction gives 386 cases and 392 controls, summing to 778; check the supplementary tables before reusing them.)

Confounding by medication is the clearest documented case of a signature that was not what it appeared to be. Forslund et al. reanalysed 784 human gut metagenomes across three cohorts in which metformin use ran at 21%, 38% and 77%, and found that the increase in *Escherichia* spp. and decrease in *Intestinibacter* previously read as a type-2-diabetes signature track metformin treatment, as does enhanced butyrate and propionate production potential; in metformin-naive patients the remaining disease association was a decrease in butyrate producers such as *Roseburia* and *Subdoligranulum*, and separating cases from controls required 63 distinct microbial features (*Nature* 2015, doi:10.1038/nature15766). Their verdict on the prior literature is that "treatment regimens were not controlled for and conclusions could thus be confounded". Several of those contrasts reversed in type 1 diabetes, which argues the shifts are not a generic consequence of dysglycaemia.

The other confounders with documented effects are stool consistency and transit time, diet, BMI, age, geography, and the laboratory protocol itself — DNA extraction method, storage and amplicon region. Design against them, including negative controls and contamination handling in low-biomass samples, is Ch. 83; batch effects in count matrices generally are Ch. 12. The operational rule is short: a signature that does not transfer to an independent cohort is not a biomarker, whatever its within-study AUROC, and the validation burden a biomarker must carry before it guides a decision is Ch. 411.

## Causal inference

Observational microbiome data cannot distinguish a community that causes a phenotype from one that responds to it, and the response pathways are concrete rather than hypothetical. Intestinal inflammation increases luminal oxygen and host-derived nitrate, which selectively favours facultative anaerobes, so an *Enterobacteriaceae* bloom is a predictable *consequence* of inflammation. Disease changes transit time, appetite, diet and medication, each of which reshapes the community. Any of these produces exactly the cross-sectional association that a case-control study reports.

**Gnotobiotic transfer** is the interventional standard: colonise germ-free animals with a defined community or with a human donor sample and measure the phenotype. It establishes sufficiency in the recipient and nothing more, and its limitations are severe enough to be the subject of a dedicated critical literature. The recipient's physiology, immune development and diet are not the donor's; human-derived taxa colonise mouse guts with low and non-uniform efficiency; one donor sample is a single draw from a within-subject distribution; and animals housed together share a microbiota, so cages rather than animals are the independent units — analysing animals as replicates is pseudoreplication and inflates significance. Neville, Forster and Lawley formalised the requirements as commensal Koch's postulates: the strain should be regularly identified in healthy hosts but less frequently in diseased ones, isolable in pure culture, able to ameliorate disease when introduced into a new host, and detectable afterward in the host where health was restored (*Curr. Opin. Microbiol.* 2018, 42:47-52).

**Mendelian randomisation** uses host germline variants as instruments for microbial abundance, exploiting the fact that genotype is fixed at conception and so cannot be a consequence of either the microbiome or the disease. The three instrumental-variable assumptions are relevance (the variant associates with the exposure), independence (no confounding of instrument and outcome), and the exclusion restriction (the variant affects the outcome only through the exposure). Relevance is where microbiome MR is weakest. MiBioGen analysed 16S profiles and genome-wide genotypes from 18,340 individuals across 24 cohorts over 211 taxa, finding 31 loci at genome-wide significance (p < 5 × 10⁻⁸) but only one, the lactase (*LCT*) locus, at the study-wide threshold of p < 1.95 × 10⁻¹⁰ (Kurilshikov et al., *Nat. Genet.* 2021, doi:10.1038/s41588-020-00763-1). Their own warning is explicit: "the limited impact of genetic variants on microbial taxa variability, require caution when performing and interpreting causality estimation using MR analysis." Their MR results, restricted to exposure-outcome pairs supported by three or more SNPs, give *Actinobacteria* with ulcerative colitis at OR 0.56 (95% CI 0.44-0.71) per SD of abundance, *Bifidobacterium* with ulcerative colitis at 0.51 (0.39-0.71), and *Oxalobacteraceae* with rheumatoid arthritis at 0.82 (0.74-0.91).

Two problems compound. Weak instruments bias two-sample MR estimates toward the null when samples are independent and toward the confounded observational estimate when they overlap, and overlapping biobank cohorts are the norm. And the one strong instrument is the worst candidate for the exclusion restriction: *LCT* genotype determines dairy consumption, which affects many outcomes by routes that have nothing to do with *Bifidobacterium* abundance. Instrumental variables and MR as general machinery are Ch. 478, and their use in human genetics pipelines Ch. 100.

**Mediation analysis** asks whether a microbial feature transmits an effect from an exposure to an outcome. Beyond the usual requirements (correct temporal ordering, no unmeasured exposure-outcome, exposure-mediator or mediator-outcome confounding, and no exposure-induced mediator-outcome confounder), the compositional case adds one that is always violated: a composition's parts are not separately manipulable, so the counterfactual "set taxon $i$ to value $v$, holding the others fixed" does not correspond to any intervention. Mediation on log-ratios or balances at least asks a well-posed question, at the cost that the mediator is a contrast between groups of taxa rather than a taxon.

## Community-scale metabolic modelling

A genome-scale metabolic model is a stoichiometric matrix $S$ over reactions inferred from an annotated genome, with flux bounds, solved under a steady-state assumption $Sv = 0$. Automated reconstruction from a MAG is standard: CarveMe carves a species model out of a curated universal model using gene-evidence scores in a mixed-integer program (Machado et al., *Nucleic Acids Res.* 2018), gapseq predicts pathways and transporters then gap-fills against a growth phenotype (Zimmermann et al., *Genome Biol.* 2021), and ModelSEED and RAVEN provide template-based alternatives, with MEMOTE as the standard quality report. Reconstruction itself is Ch. 445 and the FBA variants (parsimonious, dynamic, thermodynamic, enzyme-constrained) are Ch. 264, with the enzyme-constrained formulation itself in Ch. 251.

The first community-specific decision is compartmentalisation. A *lumped* model pools all organisms' reactions into one network, which is computationally trivial and biologically wrong: it allows any organism's enzymes to act on any other's intracellular metabolites. A *compartmentalised* model gives each organism its own internal metabolite set plus a shared extracellular pool, so exchange between members must pass through transporters that the models actually encode. Only the second can represent cross-feeding, auxotrophy or metabolic division of labour.

The second is the objective. Single-organism FBA maximises biomass flux on the argument that a lineage under selection approximates a growth-rate optimiser; no corresponding argument exists for a community, which is not a unit of selection. Joint FBA maximising summed biomass is the common default and it admits solutions no community could sustain. SteadyCom instead imposes that all members grow at the same specific rate, which is the condition for a time-averaged steady state in a chemostat: "is simplified into an identical specific growth rate for all organisms", applying "not at every time point but averaged over the time interval of the study". Although the resulting program is nonlinear, "SteadyCom becomes a linear program (LP) once the community growth rate μ is fixed", so it is solved by bisection on μ, generally in fewer than ten iterations for 10⁻⁶ accuracy (Chan, Simons and Maranas, *PLoS Comput. Biol.* 2017, 13:e1005539).

```python
"""SteadyCom-style community FBA: equal growth rate, abundances as variables."""
import numpy as np
from scipy.optimize import linprog

# Organism A: ferments glucose to acetate, is auxotrophic for an amino acid.
A_MET = ["glc", "ac", "atp", "aa"]
A_RXN = ["glc_in", "ferment", "ac_out", "aa_in", "BIO"]
S_A = np.array([                       # rows = metabolites, cols = reactions
    [ 1, -1,  0,  0,  0],              # glc
    [ 0,  2, -1,  0,  0],              # ac
    [ 0,  2,  0,  0, -2],              # atp
    [ 0,  0,  0,  1, -1],              # aa
], float)
UB_A = np.array([10.0, 100.0, 100.0, 100.0, 100.0])   # per gDW of A

# Organism B: respires acetate, secretes the amino acid A needs.
B_MET = ["ac", "atp", "aa"]
B_RXN = ["ac_in", "respire", "aa_synth", "aa_out", "BIO"]
S_B = np.array([
    [ 1, -1,  0,  0,  0],              # ac
    [ 0,  3, -2,  0, -1],              # atp
    [ 0,  0,  1, -1,  0],              # aa
], float)
UB_B = np.array([100.0, 100.0, 100.0, 100.0, 100.0])

GLC_SUPPLY = 5.0                       # mmol gDW_community^-1 h^-1
NA, NB = len(A_RXN), len(B_RXN)
N = NA + NB + 2                        # V_A, V_B, X_A, X_B
iA, iB, iXA, iXB = slice(0, NA), slice(NA, NA + NB), NA + NB, NA + NB + 1

def _blocks(mu):
    """Equalities and inequalities of the SteadyCom LP at fixed community rate mu.

    Fluxes V = X_k * v_k are abundance-weighted, so S_k V_k = 0 still holds and the
    growth coupling V_k[BIO] = mu * X_k is linear once mu is fixed.
    """
    A_eq = np.zeros((S_A.shape[0] + S_B.shape[0] + 3, N))
    A_eq[: S_A.shape[0], iA] = S_A
    A_eq[S_A.shape[0] : S_A.shape[0] + S_B.shape[0], iB] = S_B
    r = S_A.shape[0] + S_B.shape[0]
    A_eq[r, iA.start + A_RXN.index("BIO")] = 1.0        # V_A[BIO] - mu X_A = 0
    A_eq[r, iXA] = -mu
    A_eq[r + 1, iB.start + B_RXN.index("BIO")] = 1.0    # V_B[BIO] - mu X_B = 0
    A_eq[r + 1, iXB] = -mu
    A_eq[r + 2, [iXA, iXB]] = 1.0                       # abundances sum to 1
    b_eq = np.zeros(A_eq.shape[0]); b_eq[-1] = 1.0

    rows, rhs = [], []
    g = np.zeros(N); g[iA.start + A_RXN.index("glc_in")] = 1.0
    rows.append(g); rhs.append(GLC_SUPPLY)              # shared glucose supply
    x = np.zeros(N)                                     # acetate pool: uptake <= release
    x[iB.start + B_RXN.index("ac_in")] = 1.0
    x[iA.start + A_RXN.index("ac_out")] = -1.0
    rows.append(x); rhs.append(0.0)
    y = np.zeros(N)                                     # amino-acid pool
    y[iA.start + A_RXN.index("aa_in")] = 1.0
    y[iB.start + B_RXN.index("aa_out")] = -1.0
    rows.append(y); rhs.append(0.0)
    for j, ub in enumerate(UB_A):                       # V <= X_k * v_max
        row = np.zeros(N); row[iA.start + j] = 1.0; row[iXA] = -ub
        rows.append(row); rhs.append(0.0)
    for j, ub in enumerate(UB_B):
        row = np.zeros(N); row[iB.start + j] = 1.0; row[iXB] = -ub
        rows.append(row); rhs.append(0.0)
    return A_eq, b_eq, np.array(rows), np.array(rhs)

def feasible(mu):
    A_eq, b_eq, A_ub, b_ub = _blocks(mu)
    res = linprog(np.zeros(N), A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=[(0, None)] * N, method="highs")
    return res

def steadycom(lo=0.0, hi=20.0, tol=1e-6):
    best = feasible(lo)
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        res = feasible(mid)
        if res.status == 0:
            lo, best = mid, res
        else:
            hi = mid
    return lo, best

mu, res = steadycom()
V = res.x
print(f"community growth rate mu = {mu:.4f} /h")
print(f"abundances: X_A = {V[iXA]:.3f}, X_B = {V[iXB]:.3f}")
for name, v in zip(A_RXN, V[iA]):
    print(f"  A.{name:<9}{v:8.3f}")
for name, v in zip(B_RXN, V[iB]):
    print(f"  B.{name:<9}{v:8.3f}")

# Joint FBA: maximise summed biomass with no equal-rate constraint.
A_eq, b_eq, A_ub, b_ub = _blocks(0.0)
A_eq, b_eq = A_eq[:-3], b_eq[:-3]                       # drop growth coupling and sum(X)
c = np.zeros(N)
c[iA.start + A_RXN.index("BIO")] = -1.0
c[iB.start + B_RXN.index("BIO")] = -1.0
A_ub2 = np.vstack([A_ub, np.eye(N)[[iXA, iXB]].sum(0)[None, :]])
joint = linprog(c, A_ub=A_ub2, b_ub=np.append(b_ub, 1.0), A_eq=A_eq, b_eq=b_eq,
                bounds=[(0, None)] * N, method="highs")
jv = joint.x
bioA, bioB = jv[iA.start + A_RXN.index("BIO")], jv[iB.start + B_RXN.index("BIO")]
print(f"\njoint FBA total biomass flux = {-joint.fun:.3f}"
      f"  (X_A {jv[iXA]:.3f}, X_B {jv[iXB]:.3f})")
print(f"  implied per-organism rates: A {bioA / jv[iXA]:.2f} /h, B {bioB / jv[iXB]:.2f} /h")
```

The two formulations disagree about both the composition and the answer. SteadyCom returns a coexisting community at equal rates; joint FBA returns 2.5 times the total biomass flux by assigning organism B a per-gram growth rate sixteen times A's, which no chemostat sustains — B would wash A out, and with A gone there is no acetate and no community. This is the objective-function problem in concrete form: joint FBA's objective is not wrong for a reason the solver can detect, and the equal-rate constraint that fixes it is an ecological assumption imposed from outside, defensible for a well-mixed continuous culture and much less so for a gut with spatial structure and non-uniform washout. Dynamic formulations relax the steady state instead: BacArena places agents on a lattice and solves dFBA per cell per timestep, and COMETS does spatiotemporal dFBA with diffusion. Spatial and temporal community modelling is Ch. 290.

Two bounds limit the whole enterprise and neither is in the model. Reaction content comes from annotation, and a missing transporter makes a prototroph into a predicted auxotroph while a spurious one erases a real cross-feeding dependency; the persistently large unannotated fraction of community gene content is Ch. 87. And MAG completeness and contamination set the ceiling directly: an 80%-complete bin is missing a fifth of its reactions, and a contaminated bin contains another organism's pathways, which manifests as a model that can make everything. CheckM2 completeness and contamination estimates and the MIMAG standards are Ch. 86, and the binning that produced the bins is Ch. 85.

## Engineered consortia and containment

Splitting a function across strains is attractive for three reasons: metabolic burden per cell drops, incompatible reaction conditions or cofactor demands can be separated, and modules can be re-combined. Three design patterns recur. *Division of labour* assigns successive pathway steps to different strains, with the intermediate exchanged through the medium. *Obligate cross-feeding* makes each member auxotrophic for a metabolite another produces, which couples the populations and in principle stabilises the ratio. *Spatial structure* (biofilms, encapsulation, surface attachment) localises exchange.

The stability problem is that a designed composition is not automatically an attractor. A member that stops paying the cost of producing a public good grows faster than one that pays it, so in well-mixed culture the cheater rises and the function is lost; obligate auxotrophy mitigates this by making the good non-optional for the recipient but does not prevent loss-of-function mutants that consume without contributing where the good is secreted. Spatial structure is the main stabiliser, because it privatises benefit: a producer's neighbours are disproportionately its own descendants. Designed microbial and mammalian consortia and the synthetic communication channels they use are Ch. 353.

### Containment and escape frequency

Containment is either extrinsic (physical barriers, encapsulation) or intrinsic, encoded in the organism. Four intrinsic strategies are in use, in increasing order of measured robustness.

*Metabolic auxotrophy* deletes a biosynthetic gene so the strain requires a supplement. It is the weakest option because the supplement is often available: Mandell et al. found that metabolic (*asd*) auxotrophs were rescued by *E. coli* lysate, and that a *pgk* auxotroph could grow on pyruvate or succinate, which is why it was excluded from their design (*Nature* 2015).

*Synthetic auxotrophy* makes an essential protein depend on a non-standard amino acid (NSAA) absent from natural environments, by redesigning its active or structural core around the NSAA. Mandell et al. report detection limits of approximately 3.5 × 10⁻⁹ escapees per c.f.u. for single-enzyme synthetic auxotrophs, 8.3 × 10⁻¹¹ for double and 6.4 × 10⁻¹¹ for triple, with the final double- and triple-enzyme strains showing undetectable escape over 14 days at a limit of approximately 2.2 × 10⁻¹². Where escape did occur, in the *adk.d6_tyrS.d8* strain whose colonies appeared between 4 and 7 days, the escapees grew poorly and were outcompeted by prototrophs, and reducing BipARS activity gave a more than 200-fold reduction in 7-day escape frequency. Because no natural product supplies the NSAA, environmental metabolite rescue is closed off, which is the mechanistic advantage over metabolic auxotrophy. Horizontal transfer remains: conjugal escape frequency fell by at least two orders of magnitude going from one to three distributed auxotrophies, and all rapid conjugal escapees from multi-enzyme auxotrophs carried wild-type donor sequence at all 23 assayed alleles.

*Kill switches* express a toxin under a condition that signals escape. Chan et al. built two architectures: Deadman, which kills on removal of an input, and Passcode, which kills unless a combination of environmental inputs is satisfied. Toxin-only Deadman circuits gave 3 to 5 logs of killing within 6 hours; combining EcoRI with protease-mediated degradation of MurC drove survival below 1 × 10⁻⁷ at 6 hours after input removal, against below 1 × 10⁻⁴ for MurC degradation alone; Passcode circuits with both EcoRI and mf-Lon drove survival below 1 × 10⁻⁶ for all non-passcode conditions. Escape is predominantly mutational inactivation of the toxin gene, and deleting insertion-sequence elements and other mutagenic machinery from the host reduced the Passcode escapee rate by 3 to 5 logs after four days (*Nat. Chem. Biol.* 2016, doi:10.1038/nchembio.1979).

*Genetic firewalls* remove the shared genetic code or chemistry that makes exchange with wild organisms possible — codon reassignment in a genomically recoded organism, or xeno nucleic acid backbones that natural polymerases cannot copy. These are the only strategies that address horizontal gene transfer at its root; recoding is Ch. 345 and xenobiology Ch. 347.

Escape frequency is the number that decides deployability, and three things about it must be stated precisely. First, there is a regulatory benchmark: a Host-Vector 2 (EK2) system requires that "no more than one in 10(8) host cells should be able to perpetuate a cloned DNA fragment" "under the specified nonpermissive laboratory conditions designed to represent the natural environment" (NIH Guidelines Appendix I-I-B, as codified at 10 NYCRR §61-1.16(b)). Second, an "undetectable" escape frequency is not zero but a detection limit, set by the number of cells plated: a reported limit of 2.2 × 10⁻¹² means roughly 10¹² cells were assayed and no escapee appeared, and a stricter claim requires a larger assay. Third, the scale matters against the application. A 1-litre culture at 10⁹ cells/mL holds 10¹² cells, so a 10⁻⁸ escape frequency yields roughly 10⁴ escapees per litre; an environmental or therapeutic release at 10¹² to 10¹⁵ cells with the same frequency releases 10⁴ to 10⁷. A containment design is therefore not characterised by whether it passed a threshold but by its measured frequency against the population size of its intended use, under conditions resembling that use rather than a selective plate. Biocontainment as a design discipline, including semantic containment and escape rate as the only honest metric, is Ch. 359; layered safeguards, horizontal gene transfer risk and environmental release modelling are Ch. 360.
