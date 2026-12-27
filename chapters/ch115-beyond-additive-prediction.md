# Chapter 115 - Beyond Additive Prediction

- [Haplotypes as predictors](#haplotypes-as-predictors)
  - [What a haplotype adds](#what-a-haplotype-adds)
  - [Published comparisons](#published-comparisons)
  - [Haplotype libraries](#haplotype-libraries)
- [Structural variants and pangenomes](#structural-variants-and-pangenomes)
  - [Why they could matter](#why-they-could-matter)
  - [Measured gains](#measured-gains)
  - [Practice](#practice)
- [Models informed by causal variants](#models-informed-by-causal-variants)
  - [From sequence to causal variant](#from-sequence-to-causal-variant)
  - [Annotation as a prior](#annotation-as-a-prior)
  - [Selected variants on a panel](#selected-variants-on-a-panel)
  - [Constraint and sequence models as annotation](#constraint-and-sequence-models-as-annotation)
- [Transfer between populations](#transfer-between-populations)
  - [Three terms](#three-terms)
  - [What causal variants recover](#what-causal-variants-recover)
  - [Adding data from the target](#adding-data-from-the-target)
  - [Breeds, farmed strains and wild populations](#breeds-farmed-strains-and-wild-populations)
  - [Human ancestries](#human-ancestries)
  - [The next generation is another population](#the-next-generation-is-another-population)
- [Transfer between species](#transfer-between-species)
  - [What is shared](#what-is-shared)
  - [Evidence](#evidence)
  - [How it goes wrong](#how-it-goes-wrong)
- [Diagnosing failed transfer](#diagnosing-failed-transfer)
- [From prediction to editing](#from-prediction-to-editing)

Genomic prediction as set out in Ch. 110 sums the effects of single markers. The markers are mostly not causal. Each one stands in for causal variants through linkage disequilibrium (LD), the correlation between nearby alleles that persists because short chromosome segments are inherited intact. Within one population this works, since training and target individuals share segments and the correlations along them. It leaves three openings for improvement. Several markers together identify a segment better than one does. Variants that single-nucleotide markers tag poorly, mainly structural ones, can be genotyped directly. And if the causal variants were known, prediction would no longer depend on LD and could move to other populations. Models of interaction between loci are covered in Ch. 111.

## Haplotypes as predictors

### What a haplotype adds

A haplotype is the sequence of alleles along one chromosome copy, obtained by phasing (Ch. 46). With biallelic markers, a window of $w$ markers has up to $2^w$ haplotypes, of which a breeding population usually carries a few to a few dozen. Replacing marker dosages with haplotype counts changes the model in three respects.

- **Tagging.** A causal variant that arose on one background can be perfectly identified by a haplotype while correlating weakly with every marker in it.
- **Multiple alleles.** A gene with four functional versions is one multi-allelic predictor instead of a set of biallelic contrasts.
- **Local interaction.** The effect of a specific allele combination within the window is absorbed, including epistasis between neighbouring variants. The model remains additive between windows.

The cost is parameters. Splitting a marker allele into eight haplotypes leaves one eighth as many observations per effect, and the rare haplotypes are estimated almost entirely by the prior.

The linear mixed model accommodates haplotypes through its covariance matrix. Let $K_{ij}$ be the fraction of windows at which two gametes, one from individual $i$ and one from $j$, carry the same haplotype, summed over the four gamete pairs. Using $K$ in place of the marker relationship matrix is equivalent to ridge regression on haplotype counts. The experiment below hides all causal variants from the markers and compares kernels at two densities.

```python
import numpy as np

C, L = 10, 300                                                    # chromosomes, variants per chromosome, 0.2 cM apart

def evolve(H, n, gens, rng, r=0.002):
    """Random mating of n diploids for gens generations; H is (individual, gamete, chromosome, variant)."""
    for _ in range(gens):
        par = rng.integers(0, len(H), 2 * n)
        sw = rng.random((2 * n, C, L)) < r; sw[:, :, 0] = rng.random((2 * n, C)) < .5
        g = np.where(np.cumsum(sw, 2) % 2 == 0, H[par, 0], H[par, 1])
        H = np.stack([g[:n], g[n:]], 1)
    return H

def grm(Xa, Xb=None):
    """Genomic relationship of Xb (default Xa) with Xa, centred on allele frequencies in Xa."""
    p = Xa.mean(0) / 2; Za = Xa - 2 * p; Zb = Za if Xb is None else Xb - 2 * p
    return Zb @ Za.T / (2 * p * (1 - p)).sum()

def gblup(Ktt, Kst, y, h2=.5):
    return Kst @ np.linalg.solve(Ktt + (1 - h2) / h2 * np.eye(len(y)), y - y.mean())

def hap_kernel(H, mk, w):
    """Share of w-marker windows at which two gametes carry the same haplotype, summed over gamete pairs."""
    n = len(H); A = H[..., mk].transpose(1, 0, 2, 3).reshape(2 * n, C, -1); K = np.zeros((2 * n, 2 * n))
    for s in range(0, A.shape[2] - w + 1, w):
        code = A[:, :, s:s + w] @ (1 << np.arange(w))
        for c in range(C): K += code[:, c][:, None] == code[:, c]
    K = K[:n, :n] + K[:n, n:] + K[n:, :n] + K[n:, n:]; J = np.eye(n) - 1 / n; K = J @ K @ J
    return K / K.diagonal().mean()

def haplotype_trial(seed, step, ntr=700, nq=100):
    rng = np.random.default_rng(seed); p = rng.beta(.6, .6, (C, L)).clip(.03, .97); n = ntr + 200
    H = evolve((rng.random((100, 2, C, L)) < p).astype(np.int64), 100, 60, rng); H = evolve(H, n, 2, rng)
    mk = np.arange(0, L, step); X = H.sum(1).astype(float); f = X.mean(0) / 2; hidden = np.ones(L, bool); hidden[mk] = False
    q = rng.permutation(np.argwhere((np.minimum(f, 1 - f) > .02) & hidden))[:nq]             # causal variants are never markers
    g = X[:, q[:, 0], q[:, 1]] @ rng.normal(size=nq); g = (g - g.mean()) / g.std()
    y = np.sqrt(.5) * (g + rng.normal(size=n)); t, s = slice(0, ntr), slice(ntr, n)
    poly = lambda Z: Z[:, Z.std(0) > 0]
    Ks = [grm(poly(X[..., mk].reshape(n, -1)))] + [hap_kernel(H, mk, w) for w in (4, 8)] + [grm(poly(X.reshape(n, -1)))]
    return [np.corrcoef(gblup(K[t, t], K[s, t], y[t]), g[s])[0, 1] for K in Ks]

print("marker spacing   SNP kernel   4-marker haplotypes   8-marker haplotypes   all variants")
for step in (4, 15):
    a = np.mean([haplotype_trial(s, step) for s in range(4)], 0)
    print(f"{step*.2:11.1f} cM {a[0]:12.2f} {a[1]:21.2f} {a[2]:21.2f} {a[3]:14.2f}")
```
```text
marker spacing   SNP kernel   4-marker haplotypes   8-marker haplotypes   all variants
        0.8 cM         0.61                  0.61                  0.62           0.75
        3.0 cM         0.47                  0.50                  0.48           0.75
```

The population has an effective size of 100, so LD extends over several centimorgans. At one marker per 0.8 cM the SNP and haplotype kernels agree. At one per 3 cM the four-marker windows gain a few hundredths, within the variation expected from four replicates. The step from any chip to all variants is much larger than the step from SNPs to haplotypes. A haplotype kernel recombines information the markers already have, and with strong LD, ridge regression on neighbouring markers has recovered most of it.

### Published comparisons

Tong et al. (2026, bioRxiv 10.64898/2026.12.09.772776) compared three block definitions with SNPs in a wheat panel of 583 accessions, a resequenced chickpea panel of 300 and a commercial wheat population of 15,467 lines. For wheat leaf rust, the best haplotype model reached a predictive ability of 0.788 against 0.763 for SNPs with the same BayesB prior; for grain protein in the commercial population the best gain was 0.013. For stripe rust and both chickpea traits SNPs were best. The best haplotype result is the maximum over block definitions and LD thresholds, whereas the SNP model has one configuration, so the quoted gains are upper estimates.

The pattern across such studies follows from the experiment. Expect a gain when markers are sparse, when a few loci with several functional alleles have large effects, or when the population is a recent mixture of founders. Expect none with dense markers and a polygenic trait.

Block definition is a hyperparameter. Fixed windows of 2 to 10 markers, LD-based blocks, and fixed genetic lengths such as 0.5 cM are common. Choose within the training folds. Drop or pool haplotypes below about 1% frequency, and check that the haplotype catalogue is not built with test phenotypes.

### Haplotype libraries

In a breeding programme, today's lines are mosaics of a modest number of founders. If the founders are sequenced and assembled, every line can be described as a path through founder haplotypes. The Practical Haplotype Graph implements this: the genome is divided into reference ranges, usually anchored on genes; each range stores the distinct founder haplotypes; and a hidden Markov model finds the most likely path for a new line from sparse reads. This is the Li and Stephens model of Ch. 46 with a curated panel.

The benefit is mainly cost. In sorghum, Jensen et al. (2020, Plant Genome; bioRxiv 10.1101/775221) built a graph from 24 founders and imputed SNPs with 5.9% error from 0.01x sequence, against 2.9% at 8x. Genomic prediction from the imputed genotypes had accuracies of 0.57 to 0.73 across traits, the same as genotyping-by-sequencing, and using haplotype identities directly gave no gain with 207 training lines. Skim sequencing at that depth makes genotyping cheap enough to screen many more candidates, which raises selection intensity (Ch. 114) at unchanged accuracy.

A library fails for haplotypes it does not contain. An exotic introgression is forced onto the nearest founder path, and its value is predicted as that founder's. Monitor the per-range likelihood of the best path and assemble new founders when it falls.

## Structural variants and pangenomes

### Why they could matter

Structural variants (SVs) are insertions, deletions, duplications, inversions and translocations, by convention of 50 bp or more. Per variant they are more likely than single-nucleotide changes to disrupt a gene or its regulation. In a reporter assay of cattle DNA, Zhao et al. (2026, bioRxiv 10.64898/2026.05.06.723179) found variants longer than 100 bp more than four times as likely to change transcription as 1 bp insertions or deletions.

They are also poorly represented in marker data. Short reads that span an insertion absent from the reference do not align, and SNPs inside the inserted sequence have no coordinates. A pangenome graph (Ch. 34, Ch. 35) holds the alternative sequences as paths, and short reads from thousands of individuals can then be genotyped against SVs discovered in a few dozen long-read assemblies.

An SV contributes new information to prediction only to the extent that nearby SNPs do not already tag it. Three quantities separate: the variance SVs cause, the variance they capture beyond SNPs, and the increase in accuracy from including them. The first can be large while the third is near zero.

### Measured gains

| Study | Material | Result for heritability or fit | Result for prediction |
|---|---|---|---|
| Zhou et al. 2022, Nature 606:527 | tomato, graph from 838 genomes, 332 phenotyped accessions | mean estimated heritability 0.33 with a linear reference, 0.41 with the graph, over 20,323 traits, of which 19,353 are transcript levels | mean accuracy 0.11 with SVs, 0.10 with SNPs, over 191 metabolites |
| Zhao et al. 2025, bioRxiv 10.1101/2025.07.17.665377 | cucumber, 39 assemblies, 171,892 SVs, 374 phenotyped accessions | four of 21 traits correlate with SV count | SVs alone well below SNPs; SNPs plus SVs no substantial gain |
| Lu et al. 2026, bioRxiv 10.64898/2026.07.01.735728 | human, 430 samples, gene expression | | median $r^2$ 10.1% to 12.5% over 10,886 genes; 14.6% of genes gain more than 0.05 |

The tomato study is widely cited for recovering missing heritability, and its increase in estimated heritability is 24%. Its increase in genomic prediction accuracy is one hundredth, highly significant because it is averaged over many traits. The two are compatible. Heritability is estimated from variance explained in the panel, while accuracy with a few hundred accessions is limited by the error in estimated effects (Ch. 110), which additional variants do not reduce.

The gene expression result is the most favourable, for a reason that does not carry over to field traits. Expression of one gene depends strongly on a few nearby variants, so including the causal one matters. A trait with thousands of small effects spreads any improvement thinly.

The cucumber study reports a second approach: the count of derived SVs in a genome, its SV burden, added as a covariate. Accuracy rose by 4.5% to 19.4% in the four traits, which describe fruit shape, curvature and hollowness. Those four had been selected for their correlation with burden in the same panel, and the other 17 traits showed no significant improvement. In a panel spanning wild, landrace and cultivated material, a genome-wide burden can also track population membership, so the test that matters is within-group prediction.

### Practice

1. Estimate the fraction of SVs with $r^2>0.8$ to a SNP already on the panel. If it is high, stop.
2. Include SVs as a separate variance component, $\mathbf y=\mathbf X\mathbf b+\mathbf g_{SNP}+\mathbf g_{SV}+\mathbf e$, so that they receive their own shrinkage. Added to 500,000 SNPs in one matrix, 20,000 SVs are weighted by their number and disappear.
3. Compare against the SNP model on the same accessions and folds, with a control in which SVs are replaced by an equal number of SNPs matched for allele frequency.
4. Model genotyping error. SV genotypes from short reads are less accurate than SNP genotypes, particularly in repeats, and noise in a predictor attenuates its effect (Ch. 15).

## Models informed by causal variants

### From sequence to causal variant

With whole-genome genotypes, every common causal variant is in the predictor set. Prediction within a population then improves little, since the causal variant competes with hundreds of neighbours in near-perfect LD and the data cannot tell which is responsible. In Meuwissen, van den Berg and Goddard (2021, Genet Sel Evol, 10.1186/s12711-021-00607-4), replacing a 600K panel by imputed sequence hardly changed accuracy in Holstein and Jersey, the large training breeds, and added 3% in Australian Red, a small one. A variable selection prior on the sequence data gave 1.2% in Holstein and 16.5% in Australian Red. The gain is concentrated where the target population is least like the training data.

External evidence can break the tie. Information that a variant is likely to be functional does not come from LD, so it points to the same variant in all populations.

### Annotation as a prior

Assign each variant $j$ to classes by annotation and let the effect variance depend on the class:

$$\beta_j\sim N\big(0,\sigma^2_{c(j)}\big)\quad\Longleftrightarrow\quad \mathbf g\sim N\Big(0,\sum_c\sigma_c^2\,\mathbf G_c\Big),$$

where $\mathbf G_c$ is the relationship matrix built from class $c$. This is genomic feature BLUP. The class variances are estimated by REML from the training data, so an uninformative annotation gets a weight near its share of variants and costs little. Mixture versions put the annotation into the mixing proportions of BayesR (Ch. 110). BayesRC (MacLeod et al. 2016, BMC Genomics 17:144) gives each class its own proportions of zero, small, medium and large effects. SBayesRC (Zheng et al. 2024, Nat Genet, 10.1038/s41588-024-01704-y) works from summary statistics and lets many overlapping annotations shift the proportions through a regression.

SBayesRC gives the clearest account of what annotation contributes. In European-ancestry UK Biobank data, moving from about 1 million to 7 million SNPs without annotation raised accuracy by 2.8%; adding annotations to the 1 million raised it by 3.2%; doing both raised it by 14.2%. The annotations are useful only if the variants they describe are in the model, and the additional variants are useful only if something distinguishes them. Applied across ancestries, the gain grew with distance: 16.0% in South Asian, 22.6% in East Asian and 33.7% in African ancestry individuals. These are relative to SBayesR in the same target group, so they start from a lower base and leave most of the gap in place.

Livestock gains are smaller. Houston et al. (2020, Nat Rev Genet 21:389) describe the improvements from BayesRC-type models in livestock as mostly minor. Training sets there are close relatives of the candidates, functional maps are sparse, and long-range LD already gives accurate within-breed prediction.

### Selected variants on a panel

A programme can also put the evidence into the genotyping array. Xiang et al. (2021, Nat Commun 12:860) ranked 17.7 million cattle sequence variants by association with 34 traits in over 44,000 animals, adjusted by a score for functional and evolutionary evidence, and placed 46,511 on a custom panel, the XT-50K. Relative to the standard 50K array, accuracy with Australian training animals and New Zealand targets rose by 9% in Holsteins, 11% in Jerseys and 7.9% in crossbreds. With effects trained on United States Holsteins, the gain was 1.4% in Australian Holsteins, 60% in Australian Jerseys and 30% in Australian Reds. The 60% belongs to a comparison in which the standard array had almost no accuracy to begin with.

Relative gains need their baseline beside them. In cowpea, Olaoye et al. (2026, bioRxiv 10.64898/2026.08.08.743654) report an 86.7% improvement for one salt-tolerance index from SNPs near genes found by RNA sequencing in common bean. The correlation went from 0.056 to 0.104. For the three traits with a baseline above 0.4 the gain was 0.9% to 3.1%.

### Constraint and sequence models as annotation

Functional genomics is available for few species. Evolutionary constraint, the degree to which a position resists change over millions of years (Ch. 96), needs only genomes. So do language models of protein (Ch. 127) and DNA (Ch. 121) sequence. Both score individual variants without any phenotype.

- **Nucleotide conservation in maize.** Ramstein and Buckler (2022, Genome Biol 23:183) predicted conservation from genomic features and used it to weight variants for grain yield. Within one population of hybrids accuracy was 0.25 with the top 0.1% of variants and 0.24 with equal weights. From that population to a different panel it was 0.33 against 0.24. In the reverse direction there was no significant gain, and flowering time and plant height did not improve.
- **Protein language model in sorghum.** Johansen et al. (2026, bioRxiv 10.64898/2026.04.10.717708) grouped missense variants in 387 accessions into ten classes by ESM2 score. Scores agreed with signatures of selection in the population. The extended models did not consistently improve prediction; the largest gains, 7% to 8%, are the best among 240 combinations of twelve traits, ten classes and two models.
- **DNA language models in plants.** Kim et al. (2026, arXiv:2612.07703) decomposed an earlier claim that such scores enrich for trait associations. In the *Arabidopsis* association catalogue, the top 1% of variants ranked by a combination of GPN score and LD was enriched for associated variants with an odds ratio of 18.2, by LD alone 10.9 and by GPN alone 1.2. Random forests on the embeddings of three models predicted traits worse than GBLUP in *Arabidopsis* (0.57 to 0.60 against 0.76) and maize (0.36 to 0.37 against 0.51). The variants the models rate as most damaging are mostly rare, and panels of a few hundred lines carry little information about rare variants.

Constraint measures the fitness cost of a change over evolutionary time. Agronomic value is a different target. A shattering-resistant seed head, a dwarfing allele and a loss of bitterness are all harmful in the wild and selected in the field. Constraint is therefore more relevant to yield, which behaves like fitness under good husbandry, than to flowering time or height, where the optimum was moved by breeders. It gives the likely size of an effect; the training phenotypes have to supply the direction.

## Transfer between populations

### Three terms

Suppose training population A has unlimited data and each causal variant $q$ is read through one marker $m$. The fitted weight of the marker is $w=\beta_A\,r_A\sqrt{H_{q,A}/H_{m,A}}$, with $r_A$ the correlation between marker and causal variant in A and $H=2p(1-p)$ the genotype variance. For unlinked loci with random effects, the accuracy in population B is

$$\mathrm{cor}(\hat g,g)_B=r_g\;\frac{\sum_q r_A\,r_B\sqrt{\dfrac{H_{q,A}}{H_{m,A}}\,H_{m,B}\,H_{q,B}}}{\sqrt{\sum_q r_A^2\,\dfrac{H_{q,A}}{H_{m,A}}\,H_{m,B}\;\sum_q H_{q,B}}}.$$

- **LD phase, $r_Ar_B$.** Recombination and drift since the populations separated change the correlation between marker and causal variant. When $r_B$ has the opposite sign the locus contributes negatively.
- **Allele frequency, $H_{q,B}/H_{q,A}$.** Loci common in A and rare in B were estimated well and matter little. Loci absent from A are missing from the score.
- **Effect correlation, $r_g$.** The effect of the same variant can differ, since environment, genetic background and trait definition differ. This term multiplies the whole expression and no amount of sequencing removes it.

Finite training data adds estimation error on top, and removing close relatives between training and target raises it further.

The function below evaluates the expression on simulated populations that split and drift apart at an effective size of 100. It replaces the frequencies, the LD, or both, with those of B, holding effects equal.

```python
def two_populations(seed, T, n=600, n_b=400):
    """Split one population of 200 into two that drift separately at Ne = 100 for T generations."""
    rng = np.random.default_rng(seed); p = rng.beta(.5, .5, (C, L)).clip(.02, .98)
    H = evolve((rng.random((200, 2, C, L)) < p).astype(np.int8), 200, 40, rng)
    A, B = (evolve(evolve(H, 100, T, rng), m, 1, rng) for m in (n + 200, n_b))
    XA, XB = (h.sum(1).reshape(len(h), -1).astype(float) for h in (A, B))
    idx = np.arange(C * L); f = XA.mean(0) / 2; seg = np.minimum(f, 1 - f) > .02
    q = np.sort(rng.choice(np.flatnonzero(seg & (idx % 3 != 0)), 100, replace=False))         # causal, off the chip
    chip = np.flatnonzero(seg & (idx % 3 == 0))
    return rng, XA, XB, q, chip, np.flatnonzero(seg)

def ceiling(XA, XB, q, chip):
    """Accuracy with infinite training data: each causal variant is read through its best tag in population A."""
    sd = lambda X, j: X[:, j].std(0) + 1e-9
    def corr(X, i, j): return ((X[:, i] - X[:, i].mean(0)) * (X[:, j] - X[:, j].mean(0))).mean(0) / sd(X, i) / sd(X, j)
    near = [c[np.argmax(np.abs(corr(XA, np.full(len(c), k), c)))] for k in q for c in [chip[(np.abs(chip - k) < 30) & (chip // L == k // L)]]]
    m = np.array(near); rA, rB = corr(XA, q, m), corr(XB, q, m)
    var = lambda X, j: X[:, j].var(0)
    def acc(r, Hq, Hm):
        w = rA * np.sqrt(var(XA, q) / var(XA, m)); return (w * r * np.sqrt(Hq * Hm)).sum() / np.sqrt((w * w * Hm).sum() * Hq.sum())
    a, b = (var(XA, q), var(XA, m)), (var(XB, q), var(XB, m))
    return acc(rA, *a), acc(rA, *b), acc(rB, *a), acc(rB, *b)

print("generations   within A   frequencies of B   LD of B   both")
for T in (5, 25, 100):
    v = np.mean([ceiling(*two_populations(s, T)[1:5]) for s in range(6)], 0)
    print(f"{T:11d} {v[0]:10.2f} {v[1]:18.2f} {v[2]:9.2f} {v[3]:6.2f}")
```
```text
generations   within A   frequencies of B   LD of B   both
          5       0.48               0.46      0.32   0.33
         25       0.57               0.49      0.17   0.18
        100       0.64               0.41      0.05   0.08
```

At this level of drift the change in LD accounts for most of the loss. After 25 generations, about a century of cattle breeding, frequencies alone would cost 0.08 and LD costs 0.40.

### What causal variants recover

The next simulation fits real models with sampling error. Six hundred individuals of A train four predictors: a marker chip, all common sequence variants, sequence with an annotated class in which one variant in four is causal, and the causal variants alone.

```python
def reml_mix(y, K1, K2):
    """Weight on K1 against K2, and h2, by REML over a grid."""
    n = len(y); best = (-np.inf,)
    for w in np.linspace(0, 1, 11):
        lam, U = np.linalg.eigh(w * K1 + (1 - w) * K2); yr, x = U.T @ y, U.T @ np.ones(n)
        for h in (.3, .5, .7):
            v = h * lam + 1 - h; b = (x * yr / v).sum() / (x * x / v).sum(); s2 = ((yr - x * b)**2 / v).sum() / (n - 1)
            best = max(best, (-.5 * ((n - 1) * np.log(s2) + np.log(v).sum() + np.log((x * x / v).sum())), w, h))
    return best[1:]

def transfer(seed, T, rg=1.0, n=600):
    rng, XA, XB, q, chip, seq = two_populations(seed, T)
    eff = rng.normal(size=100); eff_b = rg * eff + np.sqrt(1 - rg**2) * rng.normal(size=100)
    gA, gB = XA[:, q] @ eff, XB[:, q] @ eff_b; y = np.sqrt(.5) * ((gA[:n] - gA.mean()) / gA.std() + rng.normal(size=n))
    ann = np.union1d(q, rng.choice(seq, 300, replace=False)); rest = np.setdiff1d(seq, ann)   # 1 in 4 annotated variants is causal
    K = {k: [grm(XA[:n, s]), grm(XA[:n, s], XA[n:, s]), grm(XA[:n, s], XB[:, s])]
         for k, s in dict(chip=chip, seq=seq, ann=ann, rest=rest, causal=q).items()}
    w, h = reml_mix(y, K["ann"][0], K["rest"][0]); K["mix"] = [w * a + (1 - w) * b for a, b in zip(K["ann"], K["rest"])]
    acc = lambda k, j, g, h2=.5: np.corrcoef(gblup(K[k][0], K[k][j], y, h2), g)[0, 1]
    return [acc("chip", 1, gA[n:]), acc("mix", 1, gA[n:], h), acc("chip", 2, gB), acc("seq", 2, gB), acc("mix", 2, gB, h), acc("causal", 2, gB)]

print("                 A to A            A to B\ngenerations    chip annotated    chip sequence annotated causal only")
for T, rg in ((5, 1.), (25, 1.), (100, 1.), (100, .6)):
    v = np.mean([transfer(s, T, rg) for s in range(6)], 0)
    print(f"{T:11d} {v[0]:7.2f} {v[1]:9.2f} {v[2]:7.2f} {v[3]:8.2f} {v[4]:9.2f} {v[5]:11.2f}" + ("   effect correlation 0.6" if rg < 1 else ""))
```
```text
                 A to A            A to B
generations    chip annotated    chip sequence annotated causal only
          5    0.63      0.83    0.26     0.51      0.71        0.90
         25    0.68      0.83    0.05     0.32      0.67        0.89
        100    0.69      0.84    0.01     0.42      0.64        0.87
        100    0.69      0.84    0.05     0.26      0.40        0.50   effect correlation 0.6
```

Four results generalise.

1. **The chip fails almost completely after 25 generations** while remaining accurate in A. Accuracy within a population contains no warning about transfer.
2. **Sequence helps more across than within**, but only partly. With equal prior variance on every variant the effect is spread over all variants in LD with the causal one in A, most of which have lost that LD in B.
3. **An imperfect annotation gives most of the benefit.** Three false positives for each causal variant leave accuracy near 0.65, since the false positives are scattered over the genome and rarely in LD with the causal ones.
4. **Effect correlation is a ceiling.** With $r_g=0.6$ the causal variants themselves reach 0.50 instead of 0.87.

The simulation is favourable to transfer in one respect. All causal variants were common in A at the start and new mutations are ignored, so B has no private variation.

### Adding data from the target

A small training set in the target population is usually affordable. It can be combined with the large foreign one.

```python
def augment(seed, T=25, n=600, m=200):
    """Predict 200 animals of B from A alone, from m animals of B alone, and from both."""
    rng, XA, XB, q, chip, seq = two_populations(seed, T); eff = rng.normal(size=100)
    X = np.vstack([XA[:n], XB]); pop = np.repeat([0, 1], [n, len(XB)]); g = X[:, q] @ eff
    ann = np.union1d(q, rng.choice(seq, 300, replace=False)); out = []
    for k in (0, 1): g[pop == k] = (g[pop == k] - g[pop == k].mean()) / g[pop == k].std()
    y = np.sqrt(.5) * (g + rng.normal(size=len(g))); test = np.arange(n + m, len(X))
    for s in (chip, ann):
        W = np.empty((len(X), len(s)))
        for k in (0, 1):                                          # centre and scale within population
            Z = X[pop == k][:, s]; f = Z.mean(0) / 2; W[pop == k] = (Z - 2 * f) / np.sqrt((2 * f * (1 - f)).sum())
        G = W @ W.T
        for tr in (np.arange(n), np.arange(n, n + m), np.arange(n + m)):
            r = y[tr].copy()
            for k in (0, 1): r[pop[tr] == k] -= r[pop[tr] == k].mean() if (pop[tr] == k).any() else 0
            out.append(np.corrcoef(gblup(G[np.ix_(tr, tr)], G[np.ix_(test, tr)], r), g[test])[0, 1])
    return out

v = np.mean([augment(s) for s in range(12)], 0)
print("training set          chip   annotated panel")
for i, k in enumerate(("600 of A", "200 of B", "600 of A + 200 of B")): print(f"{k:20s} {v[i]:5.2f} {v[i+3]:14.2f}")
```
```text
training set          chip   annotated panel
600 of A              0.12           0.65
200 of B              0.52           0.69
600 of A + 200 of B   0.45           0.82
```

On the chip, 200 animals of B predict better than 600 of A, and pooling is worse than using the 200 alone. The pooled model assumes that a marker has the same effect in both populations, and the larger set imposes the wrong one. With the annotated panel the assumption holds and pooling is the best option by a wide margin.

The general remedy is to model the two populations as correlated traits (Ch. 112). The genomic covariance between individuals of A and B is multiplied by an estimated marker effect correlation, $r_m$:

$$\mathrm{Var}\begin{pmatrix}\mathbf g_A\\ \mathbf g_B\end{pmatrix}=\begin{pmatrix}\sigma_A^2\mathbf G_{AA}& r_m\sigma_A\sigma_B\mathbf G_{AB}\\ r_m\sigma_A\sigma_B\mathbf G_{BA}&\sigma_B^2\mathbf G_{BB}\end{pmatrix}.$$

When the markers do not transfer, $r_m$ is estimated near zero and the foreign data are ignored. An estimate of $r_m$ below one does not show that causal effects differ, because imperfect LD lowers it too. PRS-CSx and related methods for human data (Ch. 100) apply the same principle to summary statistics.

### Breeds, farmed strains and wild populations

Breeds separated a few hundred years ago, each with an effective size near 100, are close to the simulated case.

- **Dairy cattle.** Kemper et al. (2015, Genet Sel Evol 47:29) predicted milk traits across breeds from high-density markers. The variable selection model BayesR was on average 7% more accurate than GBLUP, and 17% for fat percentage, where a mutation in *DGAT1* has a large effect in several breeds.
- **Atlantic salmon.** In Tsai et al. (2016, Genet Sel Evol 48:47), accuracy for resistance to sea lice was 0.34 to 0.61 within a farmed population and 0.05 to 0.11 between two.
- **Wild house sparrows.** Aase et al. (2025, bioRxiv 10.1101/2025.06.16.659953) predicted morphology across Norwegian islands, some connected by dispersal. Across-population accuracy ranged from near 0 to near 1. Training size, relatedness, LD differences and $F_{ST}$ together explained less than half of that variance, so accuracy in an unphenotyped population cannot be promised from genotypes alone.

Breeders have remedies unavailable in human genetics. They can phenotype and genotype a reference population in the target breed, include crossbreds that carry both sets of haplotypes, and retrain every year.

### Human ancestries

In human data, scores are used in people outside the training population permanently, and nobody is selected or mated on them. Relative to a held-out UK group, scores trained in the UK retained 65% of partial $r^2$ in people of Indian ancestry, 49% in Chinese, 25% in Caribbean and 18% in Nigerian ancestry (Privé et al. 2022, Am J Hum Genet 109:12). Ch. 100 covers the measurements, the confounding by environment and the multi-ancestry methods. The question here is which of the three terms is responsible.

Wang et al. (2020, Nat Commun 11:3865) derived a version of the expression above for genome-wide significant SNPs. With causal variants and effects shared across ancestries, simulated scores kept about 91% of their European accuracy in South Asian, 77% in East Asian and 46% in African ancestry samples. LD and frequency thus produce a large loss with identical biology. For the observed loss in African ancestry the abstract attributes 70% to 80% to LD and frequency for traits such as body mass index and type 2 diabetes, while the average over traits in the text is about 86% (standard error 7%). For height, Yengo et al. (2022, Nature 610:704) put the figure at up to about 84%.

The remainder includes differing effects, and direct estimates find those small when environment is shared. Hou et al. (2023, Nat Genet 55:549) compared African and European segments within the genomes of 53,001 people with both ancestries, which holds environment constant between the two. The correlation of causal effects over 38 traits was 0.95 (credible interval 0.93 to 0.97), for variants common in both.

Together these say that the drop for most traits is a property of the measurement, meaning which people were genotyped and which markers were used, more than of the biology. Better causal resolution should therefore recover part of it, as SBayesRC does. Causal variants that are rare in or absent from European samples can be found only by studying the people who carry them.

### The next generation is another population

A breeder predicting the offspring of selected parents faces a mild form of the same problem. Runcie (2026, bioRxiv 10.64898/2026.01.05.697784) simulated traits on maize hybrid genotypes so that cross-validation always gave a predictive ability of 0.5, trained GBLUP on 387 hybrids, and measured accuracy within full-sib families of selected parents. It averaged about 0.3 with common causal variants and 0.15 with rare ones, and was below 0.1 in about a quarter of cases. Among additional hybrids of the same generation the true accuracy was higher than cross-validation indicated.

The cause is population structure. In a diverse panel much of the measured accuracy comes from differences between subgroups, spread over all chromosomes. Those differences do not segregate within a cross. For narrow training populations, such as biparental families, cross-validation was close to unbiased. Runcie recommends computing expected accuracy analytically from the training genotypes and simulated offspring genotypes. The principle applies to all transfer: simulate or genotype the population to be predicted, and evaluate within its families.

## Transfer between species

### What is shared

Marker effects do not transfer between species. Polymorphisms are rarely shared, so there is no common predictor, and LD phase has no meaning. Prior information can transfer, at three levels.

1. **Gene function.** Orthologues, genes descended from one ancestral gene, tend to affect related traits. The transferable statement is that variants near these genes have larger effect variance.
2. **Constraint.** An alignment across species gives a per-base score in each of them (Ch. 96).
3. **Regulatory code.** The DNA motifs recognised by transcription factors change slowly, so a model that predicts regulatory activity from sequence can be trained in one species and applied to another.

All three enter as annotation classes, with their weight estimated in the target species.

### Evidence

**Cattle DNA in human cells.** Zhao et al. (2026, cited above) placed 1.5 billion fragments of cattle DNA in both bovine and human endothelial cells. Of 14.8 million single-nucleotide variants tested, 140,794 changed transcription in bovine cells. Where a variant was significant in both species, direction disagreed in 6 of 1,885 cases. Significance itself agreed less: 1,885 is 23% of the 8,123 variants detected in human cells. A formal test found 7,815 variants whose effect differed between species, enriched in motifs of the p53 family, and sites active only in human cells were concentrated in evolutionarily young cattle sequence. Both cell types received the same DNA, so sequence divergence is excluded and the differences reflect the cells, plus measurement error.

**Mammals to plants.** Johnson et al. (2026, bioRxiv 10.64898/2026.12.09.772491) applied Enformer (Ch. 120), trained on human and mouse data, to *Arabidopsis thaliana*. Without retraining, the best-matching human output for each of 176 plant datasets had a median correlation of 0.196, against 0.053 after shuffling. After fine-tuning the median was 0.75, compared with 0.645 for the same architecture trained from scratch on the plant data. Fine-tuning on two datasets gave 0.67. These correlations are across positions in the genome. Predicting the difference between two alleles at one position is a separate and harder task (Ch. 121).

**Bean to cowpea.** In the study of Olaoye et al. described above, gene sets derived from common bean were mapped to one-to-one orthologues in cowpea. SNPs near them beat 100 random sets of equal size in five of six traits for one gene list and two of six for the other. The control is well chosen: a comparison with all SNPs would confound the annotation with the change in marker number.

None of the three supplies a predictor that works in the new species without phenotypes there. They reduce the phenotype data needed, by an amount to be measured with a learning curve for each trait.

### How it goes wrong

- **Orthology is assumed.** Polyploidy and gene duplication give several copies whose functions have diverged. One-to-one mapping silently drops these families, which in crops include many disease resistance genes.
- **Traits are matched by name.** Drought tolerance measured as leaf chlorophyll in seedlings and as yield under rainfall deficit share a label and few loci.
- **Distance is confounded with annotation quality.** An apparent lack of conservation can be an assembly gap or a missing gene model.
- **Sequence models score rarity.** A language model trained mostly on one clade assigns low likelihood to normal sequence of another, so scores need to be compared within a species.
- **Leakage through homology.** Splitting by species or chromosome leaves near-identical genes on both sides. Split by gene family (Ch. 14).

## Diagnosing failed transfer

| Observation | Likely cause | Test |
|---|---|---|
| Accurate in A, near zero in B, on a chip | LD phase | correlation of marker pairwise $r$ between A and B, by distance |
| Low for sequence and annotated models alike | effects or trait definition differ | $r_g$ from a bivariate model using individuals phenotyped in both environments |
| Correct ranking, wrong scale | allele frequency, or shrinkage set for A | slope of phenotype on prediction in B |
| Correct mean difference between populations, no accuracy within | structure | correlation within families or subpopulations |
| Large relative gain, small absolute accuracy | weak baseline | report both, with a paired standard error |
| Gain vanishes against random variants matched in number and frequency | marker density | 100 matched random sets |
| Annotated variants chosen using test-population associations | leakage | repeat selection inside training folds (Ch. 14) |

Portability estimates also have an upper reference. Train on a subset of B of the same size as the A training set, where that is possible, and express cross-population accuracy relative to it. Otherwise a trait with low heritability in B looks like a transfer failure.

## From prediction to editing

Selection can use a marker that is only correlated with the trait, because marker and causal variant are inherited together. Editing breaks that connection. Changing the marker allele in place leaves the causal variant untouched and has no effect. The requirements on the model are therefore stricter, in the order of the evidence they need.

- **To select within a population:** accurate total genetic values. Marker chips suffice.
- **To predict in another population:** effects assigned mostly to causal variants or to variants in very close LD with them.
- **To edit:** a single causal variant with a high posterior probability (Ch. 100), an effect that holds in the recipient background, and an estimate of its effect on other traits.

Posterior effects from the models in this chapter are shrunken averages over variants in LD, so their sum over the genome can be accurate while each one is wrong. A list of the largest marker effects is not a list of edits. Validation is experimental: the edited allele and its original are compared in otherwise identical lines, across the target environments (Ch. 112), and the measured difference then enters the prediction model as a known effect. Ch. 490 covers crop trait engineering.
