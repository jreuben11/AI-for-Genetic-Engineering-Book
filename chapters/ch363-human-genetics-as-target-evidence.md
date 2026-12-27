# Chapter 363 - Human Genetics as Target Evidence

Human genetics is the only source of target evidence in which the organism is the right species, the perturbation is lifelong, the sample size is large, and the endpoint is the disease rather than a model of it. It is also noisy, direction-agnostic, concentrated in a handful of ancestries, and systematically biased toward targets that were already obvious. This chapter covers what each study design actually establishes.

## 1. The study designs and their inferential content

### Common-variant GWAS

A GWAS tests, for each of ~10⁷ common variants, the marginal association between genotype dosage and phenotype:

$$y = \mu + \beta g + \mathbf{c}^\top \boldsymbol{\gamma} + \varepsilon$$

with $g \in \{0,1,2\}$ the allele dosage and $\mathbf{c}$ covariates including genetic principal components. Significance at $5\times10^{-8}$ (Bonferroni on ~10⁶ effective independent tests) identifies a *locus*, not a gene. Because of linkage disequilibrium, the lead variant is usually not causal, and the causal gene is the nearest gene only about 60–70% of the time; the Open Targets locus-to-gene (L2G) model and similar approaches exist precisely because that assignment is the hard step.

What a GWAS hit establishes: common variation in this region alters disease risk in this population. What it does not establish: which gene, which direction of pharmacological intervention helps, which tissue, or what effect size a drug would produce. Typical per-allele odds ratios of 1.05–1.2 say nothing about achievable pharmacological effect sizes — *HMGCR* variants shift LDL by ~0.1 mmol/L, statins by 1–2 mmol/L.

### Rare-variant burden testing

Burden tests aggregate rare (MAF < 0.1–1%) putative loss-of-function and damaging-missense variants per gene and test the aggregate against phenotype. SKAT and SKAT-O extend this to allow mixed effect directions; the burden test is the special case where all variants are assumed to act in the same direction, and it is better powered when that assumption holds.

Rare-variant evidence is more interpretable than GWAS because the variant class carries a mechanistic annotation: a stop-gained in the first 80% of the coding sequence is a reasonable proxy for pharmacological inhibition. Genebass (UK Biobank exomes, ~400k individuals, ~4,500 phenotypes) and the AstraZeneca PheWAS Portal are the standard resources. The constraint is power: a gene with a cumulative LOF frequency of 10⁻⁴ yields ~40 carriers in 400,000 people, which supports detection only of large effects on common quantitative traits.

### Mendelian randomization

MR uses genetic variants as instruments for an exposure, exploiting random allele assortment at meiosis to approximate randomization. The Wald ratio estimator for a single instrument is

$$\hat{\beta}_{\text{MR}} = \frac{\hat{\beta}_{g \to \text{outcome}}}{\hat{\beta}_{g \to \text{exposure}}}$$

with inverse-variance weighting across instruments. Validity requires three assumptions: relevance (the instrument predicts exposure), independence (no confounding of instrument and outcome), and the exclusion restriction (the instrument affects the outcome only through the exposure). The third is untestable and is where MR fails.

*Cis*-MR — instruments restricted to variants in or near the gene encoding the drug target, with the exposure being the target's expression or circulating protein level — is the design relevant to target validation, because it restricts the pathway through which the instrument can act and so makes the exclusion restriction more defensible. Pleiotropy-robust estimators (MR-Egger, weighted median, MR-PRESSO) partly diagnose violations but each imposes its own assumptions; MR-Egger in particular has very low power with few instruments.

```python
import numpy as np
import statsmodels.api as sm

def ivw(beta_exp, se_exp, beta_out, se_out):
    """Inverse-variance-weighted MR with first-order SEs, plus Cochran's Q."""
    w = 1.0 / (se_out**2 / beta_exp**2)          # first-order delta-method weights
    ratios = beta_out / beta_exp
    beta = np.sum(w * ratios) / np.sum(w)
    se = np.sqrt(1.0 / np.sum(w))
    Q = np.sum(w * (ratios - beta) ** 2)          # heterogeneity -> pleiotropy signal
    return beta, se, Q, len(beta_exp) - 1

def egger(beta_exp, se_exp, beta_out, se_out):
    """MR-Egger: nonzero intercept indicates directional pleiotropy."""
    X = sm.add_constant(beta_exp)
    fit = sm.WLS(beta_out, X, weights=1.0 / se_out**2).fit()
    return fit.params[1], fit.bse[1], fit.params[0], fit.pvalues[0]
```

A large Cochran's $Q$ relative to its degrees of freedom, or an Egger intercept significantly different from zero, means the instruments disagree about the causal effect — the usual cause being that some of them act through a second pathway. In *cis*-MR with correlated instruments the standard errors must additionally account for LD, via the generalized IVW estimator with the LD matrix in the weighting.

### Allelic series

The most informative design. A gene with a graded set of variants spanning strong LOF, partial LOF, neutral and GOF, each mapped to a quantitative phenotype, yields a dose–response relationship between target function and outcome. This simultaneously establishes direction, monotonicity, and the required degree of modulation. *PCSK9*, *ANGPTL3*, *ANGPTL4*, *LPA*, *APOC3*, *NPC1L1* and *SLC30A8* are the worked examples; all but *SLC30A8* have produced approved or late-stage drugs. Allelic series are also the design most limited by data: constructing one needs large exome cohorts plus functional assays for each variant, which is why deep mutational scanning (Ch. 143 territory) is increasingly coupled to population genetics.

### Human knockouts

Homozygous LOF carriers model complete, lifelong target ablation. Consanguineous cohorts — notably the Pakistan Risk of Myocardial Infarction Study (PROMIS), which identified ~1,300 genes with homozygous LOF — and founder populations such as Iceland and Finland (FinnGen) are the main sources. A healthy human knockout is the strongest available safety evidence for a target, with one caveat: developmental compensation means a null from conception can be tolerated where acute adult ablation is not, and the inference does not run the other way.

## 2. The 2.6-fold statistic, read precisely

Minikel et al. (*Nature* 629:624–629, 2024) estimated that **the probability of success for drug mechanisms with genetic support is 2.6 times greater than for those without**. This updates and refines the earlier Nelson et al. (2015) estimate of ~2-fold. It is the single most cited rationale for genomics-driven target identification and it is routinely misquoted. The precise content:

- **Unit of analysis.** Target–indication (T–I) pairs from Citeline Pharmaprojects, monotherapy programmes initiated since 2000. 13,022 T–I pairs with "genetic insight" form the denominator of the main analysis.
- **Metric.** Relative success, $\mathrm{RS} = P(\text{success} \mid \text{genetic support}) / P(\text{success} \mid \text{no support})$ — a risk ratio, not an odds ratio. The Phase I→launch value is the product of per-phase RS values. A separately reported ordinal-logit analysis gives 82% higher odds of advancing a stage with genetic support ($P = 8.6 \times 10^{-73}$).
- **Dependence on evidence source.** RS exceeded 2 for every source examined. OMIM Mendelian evidence gave the highest value, RS ≈ 3.7; IntOGen somatic evidence in oncology gave 2.3. GWAS evidence was restricted to Open Targets Genetics associations with L2G share ≥ 0.5, and gene–trait to indication MeSH similarity ≥ 0.8.
- **Therapy-area heterogeneity.** Phase I→launch RS varied significantly across areas ($P < 10^{-15}$); 11 of 17 areas exceeded 2.

The limits, several of them stated by the authors:

- **It conditions on entering the clinic.** RS is the success rate of genetically supported mechanisms *that reached development*. It is not the probability that a genetically supported target yields a successful drug. Only 1.1% of possible genetically supported gene–indication pairs have ever reached clinical development, so the denominator for a prospective target-picking decision is unobserved.
- **Retrospective support contaminates it.** In one subset, 47% of launched T–I pairs acquired their genetic support only in or after the launch year. Genetic discovery is not independent of drug success: successful drugs motivate sequencing studies of their targets.
- **Direction is ignored.** The analysis is naive to effect direction, so a mechanism counts as supported whether the genetics implies agonism or antagonism.
- **Analytic sensitivity.** Both the 0.8 indication-similarity threshold and the L2G cutoff are choices; the authors report sensitivity analyses rather than a single robust number.
- **Coverage is thin.** Only 7.3% of T–I pairs (2,166 of 29,476) have genetic support at all, and development effort on unsupported indications outnumbered supported ones roughly 17:1, so the comparison is between a small selected set and a large heterogeneous remainder.
- **Effect size does not predict success.** Neither variant effect size, MAF nor discovery year associated with success, which argues against ranking targets by association strength.
- **Funding.** The study was funded by Deerfield, with several authors employed by or consulting for it.

The honest summary: genetic support roughly doubles to triples the conditional success rate of mechanisms already judged worth developing, with the strongest signal from Mendelian evidence, and tells you little about the base rate for any individual candidate.

## 3. Ancestry coverage and its consequences

As of the most recent GWAS Diversity Monitor tabulations, the large majority of GWAS participants are of European ancestry; individuals of African and Hispanic/Latin American ancestry each account for low single-digit percentages. Three consequences for target discovery:

1. **Missed targets.** *PCSK9* LOF was discovered in the African-ancestry arm of ARIC. Variants near-absent from European populations cannot be found in European cohorts at any sample size.
2. **Transferability failure.** Fine-mapping and L2G assignment depend on LD structure, which differs by ancestry. A causal-gene call made in a European cohort can be wrong in another.
3. **Unequal benefit.** Targets validated only in one ancestry carry unvalidated efficacy assumptions elsewhere.

Multi-ancestry meta-analysis (MR-MEGA, and the Global Biobank Meta-analysis Initiative) improves fine-mapping resolution precisely because LD differs between ancestries — shorter African haplotypes narrow credible sets. This is the rare case where a diversity argument is also a statistical-power argument.

## 4. Working with the data

The practical interface is the Open Targets Platform GraphQL API, which aggregates genetic, somatic, expression, pathway, drug and literature evidence per target–disease pair and exposes per-datasource scores.

```python
import requests

GQL = "https://api.platform.opentargets.org/api/v4/graphql"

QUERY = """
query Evidence($ensemblId: String!, $efoId: String!, $size: Int!) {
  disease(efoId: $efoId) {
    name
    evidences(ensemblIds: [$ensemblId], size: $size) {
      count
      rows {
        datasourceId
        score
        variantRsId
        targetFromSourceId
        studyId
        confidence
      }
    }
  }
}
"""

def evidence(ensembl_id: str, efo_id: str, size: int = 200):
    r = requests.post(GQL, json={"query": QUERY,
                                "variables": {"ensemblId": ensembl_id,
                                              "efoId": efo_id, "size": size}},
                      timeout=60)
    r.raise_for_status()
    payload = r.json()
    if "errors" in payload:
        raise RuntimeError(payload["errors"])
    return payload["data"]["disease"]["evidences"]["rows"]

# PCSK9 (ENSG00000169174) and hypercholesterolaemia (EFO_0004911)
rows = evidence("ENSG00000169174", "EFO_0004911")
by_source = {}
for row in rows:
    by_source.setdefault(row["datasourceId"], []).append(row["score"])
for src, scores in sorted(by_source.items(), key=lambda kv: -max(kv[1])):
    print(f"{src:<28} n={len(scores):<4} max={max(scores):.3f}")
```

Two cautions on using these scores. First, the overall association score is a harmonic-sum aggregation across datasources with fixed weights; it is a convenience ranking, not a calibrated probability, and changing the weights reorders the list. Second, `literature` and `europepmc` evidence is strongly confounded with existing drug programmes — a target already in development accumulates literature evidence, which then appears as evidence for developing it.

For *cis*-MR, the standard pipeline is: extract instruments from a pQTL study (UK Biobank Pharma Proteomics Project, deCODE, or the SCALLOP consortium for cardiovascular proteins) within ±500 kb of the gene; clump to $r^2 < 0.001$ or retain correlated instruments with an LD matrix; harmonize effect alleles against the outcome GWAS; run IVW with the LD-aware weighting; test heterogeneity and colocalization. Colocalization (`coloc`, SuSiE-coloc) is the step most often omitted and the one that distinguishes a shared causal variant from two distinct variants in LD — without it, a *cis*-MR estimate can be driven entirely by a neighbouring gene.

## 5. What human genetics cannot supply

- **Effect size at achievable exposures.** Lifelong modest perturbation and adult-onset strong perturbation are not interchangeable, and the mapping between them is not estimable from genetics.
- **Reversibility.** Genetics cannot distinguish a target whose modulation prevents disease from one whose modulation reverses established disease. This is the central failure mode in neurodegeneration, where the genetics is strong and the intervention window is the open question.
- **Tissue and timing.** Expression QTL colocalization narrows tissue, but the relevant tissue for a developmental phenotype is often not the one with the strongest eQTL in adults.
- **Combination effects.** Epistasis is poorly powered in current cohorts; polygenic architecture does not decompose into pharmacologically actionable nodes.
- **Non-genetic disease.** Infectious disease targets, most oncology resistance mechanisms, and anything driven by exposure rather than variation are outside the design.
