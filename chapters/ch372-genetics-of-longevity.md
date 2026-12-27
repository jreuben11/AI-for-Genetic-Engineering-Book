# Chapter 372 - Genetics of Longevity

- [The power problem is intrinsic to the phenotype](#the-power-problem-is-intrinsic-to-the-phenotype)
- [What has replicated](#what-has-replicated)
- [Polygenic analyses](#polygenic-analyses)
- [Mendelian randomization for aging traits](#mendelian-randomization-for-aging-traits)
- [Comparative genomics of long-lived species](#comparative-genomics-of-long-lived-species)
- [What the genetics supports as a target hypothesis](#what-the-genetics-supports-as-a-target-hypothesis)

## The power problem is intrinsic to the phenotype

Human lifespan has a heritability of roughly 0.15–0.25 from classical twin studies, and recent pedigree analyses argue the true figure is lower still. Ruby et al. (*Genetics* 2018), analysing 54 million publicly available linked family trees from Ancestry.com, found that spousal correlations in lifespan were comparable to sibling correlations, and that correlations between relatives-in-law who share no genes were substantial. Correcting for assortative mating — people choose partners with correlated longevity-relevant traits — reduced the heritability estimate to below 10%, and plausibly to around 7%.

A phenotype with 7–15% heritability, polygenic architecture, and a measurement that requires the subject to have died is close to the worst case for GWAS. The consequences are mechanical:

- **Effective sample size.** Parental-lifespan GWAS use the parents' ages at death with the offspring's genotype, which halves the genotype–phenotype correspondence (each parent shares 50% of genome) and introduces a factor-of-four reduction in effective sample size relative to directly genotyping the deceased.
- **Survivorship in case definition.** "Extreme longevity" cohorts define cases as individuals surviving past a percentile threshold (often the 99th), giving case counts in the low thousands even in international consortia.
- **Birth-cohort confounding.** People who died at 95 were born 95 years ago, into different nutrition, infection and smoking environments than the controls. Age-at-death GWAS confounds genetic effects with birth-year effects unless birth year is modelled, and modelling it absorbs part of the signal.

## What has replicated

Only two loci reach genome-wide significance consistently across longevity GWAS:

**APOE.** The ε4 allele reduces survival probability and is depleted among centenarians; ε2 is enriched. The effect is substantial and is mediated largely through Alzheimer's disease and cardiovascular disease, which raises the interpretive question of whether APOE is a longevity gene or a disease gene whose disease happens to be lethal.

**FOXO3.** Common variants in intron 2 associate with longevity in Japanese-American, German, Italian, Chinese, Ashkenazi and other cohorts. The replication record is the strongest in the field. The mechanism — FOXO3 as the human orthologue of *daf-16*, the transcription factor required for the *daf-2* insulin/IGF-1 receptor mutant's doubled lifespan in *C. elegans* — is the cleanest cross-species story available, which is a reason to take it seriously and also a reason to be alert to confirmation bias in its reporting.

Everything else — *CHRNA3/5* (smoking behaviour), *LPA*, *CDKN2A/B*, *HLA-DQA1*, *SH2B3*, *IL6*, *USP2*, *EPHX2* — is either a known disease locus whose effect on lifespan runs through that disease, or replicates inconsistently. The *Nature Aging* and GenomeWide Association of Longevity consortium analyses converge on the reading that most longevity signal is the aggregate of disease-risk loci rather than a distinct lifespan-regulating architecture.

Healthspan GWAS (UK Biobank, defining healthspan as time to first major morbidity) recovers more loci than lifespan GWAS, for the straightforward reason that the event is more common. Its signal is correspondingly dominated by the common morbidities — cardiovascular disease, diabetes, COPD, cancer — and by smoking behaviour.

## Polygenic analyses

Because single loci are sparse, the field relies on genome-wide approaches:

**LD score regression** on lifespan and healthspan estimates SNP-heritability at 0.03–0.12 depending on definition — consistent with, and usually lower than, pedigree estimates. The genetic correlation between lifespan and healthspan is high (~0.7–0.8), and both correlate negatively with smoking-related traits, BMI and type 2 diabetes.

**Polygenic scores** for lifespan separate top and bottom deciles by roughly 4–5 years of median survival in validation cohorts. Useful for cohort stratification; not useful as individual prediction, and not a target-discovery tool.

**Rare-variant burden in centenarians.** Exome and genome sequencing of long-lived cohorts has identified candidate protective variants, notably in *IGF1R* among Ashkenazi centenarians and in *CETP* and *APOC3*. Sample sizes remain in the hundreds to low thousands, so these are hypotheses.

## Mendelian randomization for aging traits

MR with lifespan or healthspan as the outcome inverts the usual direction — instead of asking whether a target affects a disease, it asks whether a modifiable exposure affects lifespan. The results that replicate are unsurprising and worth stating because they calibrate the field's expectations: smoking reduces lifespan causally; adiposity and type 2 diabetes liability reduce it; educational attainment increases it (with the usual caveat that education instruments are suspected of broad pleiotropy).

Two uses relevant to drug development:

1. **Reverse MR for target safety.** Using *cis* instruments for a drug target and lifespan as the outcome tests whether lifelong modulation of that target has a net survival cost. This is a genuine and under-used safety design — a target whose LOF variants associate with shorter parental lifespan carries a signal that no toxicology study would surface.
2. **Pathway-level tests.** Instrumenting IGF-1, IGF-binding proteins, growth hormone axis components and inflammatory cytokines against longevity outcomes, to test the cross-species nutrient-sensing hypothesis in humans. Results have been mixed; the instruments are weak and the exposures are measured at single timepoints in middle age.

```python
import numpy as np
import pandas as pd

def steiger_direction(beta_exp, se_exp, beta_out, se_out, n_exp, n_out):
    """Steiger test: does the instrument explain more variance in the
    exposure than in the outcome? If not, the assumed direction is suspect."""
    # convert beta/se to approximate r via the t statistic
    def to_r2(b, s, n):
        t = b / s
        return t**2 / (t**2 + n - 2)
    r2_exp = to_r2(np.asarray(beta_exp), np.asarray(se_exp), n_exp)
    r2_out = to_r2(np.asarray(beta_out), np.asarray(se_out), n_out)
    return pd.DataFrame({"r2_exposure": r2_exp, "r2_outcome": r2_out,
                         "correct_direction": r2_exp > r2_out})

def f_statistic(beta_exp, se_exp):
    """Instrument strength. F < 10 indicates weak-instrument bias toward
    the confounded observational estimate."""
    return float(np.mean((np.asarray(beta_exp) / np.asarray(se_exp)) ** 2))
```

The $F$-statistic check matters more here than in most MR applications. Weak instruments bias two-sample MR toward the null and one-sample MR toward the confounded observational association; longevity instruments are frequently at $F < 20$, and a positive MR result on weak instruments in a one-sample design is close to uninformative.

## Comparative genomics of long-lived species

Maximum lifespan varies by more than three orders of magnitude across mammals — 2 years in shrews, over 200 in bowhead whales — at relatively modest genomic divergence. The comparative approach asks which genomic features covary with maximum lifespan after controlling for body mass and phylogeny.

Findings with mechanistic traction:

- **Peto's paradox and tumour suppression.** Large, long-lived animals do not have proportionally higher cancer rates. African elephants carry ~20 copies of *TP53* (one canonical plus ~19 retrogenes), and the retrogene products confer heightened apoptotic sensitivity to DNA damage. Bowhead whales show enhanced DNA repair, with *CIRBP* implicated.
- **Naked mole-rat.** Negligible actuarial senescence over 30 years, cancer resistance attributed partly to high-molecular-mass hyaluronan and to early contact inhibition, and unusually accurate translation.
- **Bats.** Multiple genera far exceed the lifespan predicted by body mass; comparative work implicates dampened inflammasome signalling and altered growth-hormone/IGF-1 axis genes.
- **Methylation clocks transfer across species.** Mammalian methylation arrays applied across ~340 species show that CpGs in conserved developmental regions change with age in a way that scales with maximum lifespan — the "universal mammalian clock" result (Lu et al., *Nature Aging* 2023). That a single clock built on conserved CpGs works across species of 100-fold different lifespans is the strongest evidence available that an epigenetic aging process is conserved rather than species-idiosyncratic.

The statistical pitfall is phylogenetic non-independence: closely related species share traits by descent, so a naive regression of a genomic feature on lifespan across species counts each clade once per species. Phylogenetically independent contrasts or PGLS with the species tree are required.

```python
import numpy as np

def pgls(X, y, tree_cov):
    """Phylogenetic generalized least squares via GLS whitening.

    tree_cov: expected covariance from the phylogeny (shared branch length
    from root to the MRCA of each species pair), species-ordered.
    """
    L = np.linalg.cholesky(tree_cov)
    Li = np.linalg.inv(L)
    Xw, yw = Li @ X, Li @ y
    beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid = yw - Xw @ beta
    dof = len(y) - X.shape[1]
    s2 = float(resid @ resid) / dof
    cov = s2 * np.linalg.inv(Xw.T @ Xw)
    return beta, np.sqrt(np.diag(cov))
```

A feature that is significant under OLS and not under PGLS is a clade effect. A substantial fraction of published "genes associated with longevity across species" claims do not report the phylogenetic control, and should be read as clade descriptions until they do.

## What the genetics supports as a target hypothesis

Little, directly. The honest position:

- No human longevity locus has produced a drug target with a credible mechanism-to-endpoint chain. FOXO3 is a transcription factor without a pocket, APOE acts through disease pathways already targeted for those diseases.
- The cross-species conservation of nutrient-sensing modulation (IGF-1/mTOR) is the strongest mechanistic signal, and the interventions it motivates — rapamycin and analogues — were discovered pharmacologically, not genetically.
- The most valuable genetic contribution to geroscience is negative and methodological: the low heritability estimate bounds how much of the variance any genetically-derived intervention could address, and directs attention to the modifiable exposures that MR does identify.
