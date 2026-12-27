# Chapter 48 - From Variant to Interpretation

- [Functional annotation](#functional-annotation)
  - [Ensembl VEP](#ensembl-vep)
  - [SnpEff](#snpeff)
  - [The transcript problem](#the-transcript-problem)
- [Population filtering with gnomAD](#population-filtering-with-gnomad)
  - [Filtering allele frequency](#filtering-allele-frequency)
- [ClinVar](#clinvar)
- [The ACMG/AMP criteria as a rule system](#the-acmgamp-criteria-as-a-rule-system)
- [Rare-disease prioritization](#rare-disease-prioritization)
- [Phenotype-driven ranking](#phenotype-driven-ranking)
- [Diagnostic yield and the reanalysis problem](#diagnostic-yield-and-the-reanalysis-problem)

A human genome differs from the reference at roughly four to five million positions. A rare-disease diagnosis rests on one or two of them. Interpretation is the chain of filters and rankings that reduces the first number to the second, and every link trades recall for tractability in a way that must be stated rather than assumed. The chain has a fixed order, because cheap filters that remove most of the data must run before expensive annotations, and because some filters depend on the output of others.

| Stage | Typical surviving count (genome, one proband) | Primary discriminant |
|---|---|---|
| Called variants, PASS | $\sim$4-5 M | - |
| Consistent with an inheritance model | $10^4$-$10^5$ | trio or phase information |
| Below a frequency threshold for the model | $10^2$-$10^3$ | population reference database |
| Plausible functional consequence | $10$-$10^2$ | transcript annotation, in-silico prediction |
| In a gene with established disease validity | $1$-$10$ | gene-disease curation |
| Phenotype-consistent, ranked | $\sim$1 | ontology-based similarity |

The chain's weakest property is that a variant removed at any stage is invisible at every later stage, so the recall of the whole pipeline is the product of the recalls of its filters. Each stage is therefore better treated as a ranking that carries its score forward than as a hard cut, which is what the phenotype-driven tools described below do.

## Functional annotation

### Ensembl VEP

VEP (McLaren et al., 2016) emits one annotation unit per alternate allele per genomic feature, so a single VCF record generates several output rows. Consequences are drawn from Sequence Ontology terms rather than tool-specific labels, which gives them stable identifiers and a predicate hierarchy: querying a parent term such as *coding_sequence_variant* returns every child. The 2016 release defined 33 consequence classes.

Annotation is per transcript by default, with GENCODE as the default set for human and mouse. Transcript subsetting is available by GENCODE Basic, CCDS, Transcript Support Level and APPRIS, and `--pick` collapses to one annotation per variant by an explicit priority order (canonical transcript first, then protein-coding, then consequence severity), with `--per_gene` applying the same logic per gene. Clinical reporting now standardizes on MANE Select and MANE Plus Clinical transcripts, which postdate the original publication and remove most of the arbitrariness in that ordering.

Three annotation sources exist. The offline cache (about 5 GB for human GRCh38) stores per-megabase feature files and is the only option that is reproducible, because a database query returns whatever the server holds today. The Ensembl public database is slower by network transfer: a 175-variant VCF took 5 seconds from cache against 40 seconds from the database over a local network. A custom GTF or GFF plus FASTA builds a cache for a non-Ensembl annotation.

The plugin interface is the reason VEP is the hub of most interpretation pipelines. A plugin is a Perl module that runs after consequence calculation, receives the `VariationFeatureOverlapAllele` and through it the transcript, variation feature and genomic slice, and returns a structure merged into the output. CADD, dbNSFP, LOFTEE, MaxEntScan, SpliceAI and GWAVA are all plugins, so the pathogenicity predictors of (Ch. 121) attach at this point rather than in a separate pass.

Throughput on the full Platinum Genomes NA12878 callset (4,474,140 variants, GRCh37) was 62 minutes at 1,200 variants per second, reduced to 32 minutes using the GENCODE Basic subset; a typical exome of 100,000-200,000 variants completes in under 5 minutes.

### SnpEff

SnpEff builds its own annotation database from a GTF and annotates against it, reporting consequences plus a four-level `IMPACT` abstraction (HIGH, MODERATE, LOW, MODIFIER) that is convenient for coarse filtering and lossy by construction. On the same benchmark it processed the full callset in 46 minutes 39 seconds single-threaded (1,598 variants per second) and 10 minutes 28 seconds threaded (7,121 variants per second), the threaded runs producing multiple warnings and errors. SnpSift supplies the filtering and database-annotation operations that VEP pipelines delegate to `bcftools` and `filter_vep`.

The practical distinction is not accuracy but extensibility: SnpEff is faster and self-contained, VEP has the plugin ecosystem and the Sequence Ontology hierarchy, and clinical pipelines overwhelmingly use VEP for the second reason.

### The transcript problem

A variant's consequence is defined relative to a transcript, and transcripts disagree. The same substitution can be a stop-gain on one isoform, a missense on a second and intronic on a third, and the "most severe consequence" summary that most pipelines emit silently picks the worst across all annotated isoforms regardless of whether that isoform is expressed in the relevant tissue. Transcript annotation differences are a documented contributor to classification discordance between laboratories (Lazareva et al., 2024), and MANE adoption addresses the reporting inconsistency without touching the underlying biology, which is that isoform usage is tissue- and context-specific and no annotation set encodes it.

Variant nomenclature follows from this: an HGVS description is only well-formed relative to a versioned transcript accession (`NM_000546.6:c.743G>A`, `p.(Arg248Gln)`). A coding-sequence description without a transcript and version is not a variant identifier, and reconciling descriptions across versions is a recurring source of error in reanalysis.

```bash
vep --cache --offline --dir_cache "$VEP_CACHE" --assembly GRCh38 \
  --species homo_sapiens --fasta GRCh38.fa \
  --input_file proband.vcf.gz --output_file proband.vep.vcf.gz \
  --vcf --compress_output bgzip --fork 8 \
  --everything --mane --mane_select --hgvs --hgvsg --shift_hgvs 0 \
  --canonical --symbol --numbers --domains --total_length \
  --custom file=gnomad.genomes.v4.0.sites.vcf.bgz,short_name=gnomADg,format=vcf,type=exact,coords=0,fields=AF%AF_grpmax%nhomalt%faf95_grpmax \
  --custom file=clinvar.vcf.gz,short_name=ClinVar,format=vcf,type=exact,coords=0,fields=CLNSIG%CLNREVSTAT%CLNDN \
  --plugin LoF,loftee_path:"$LOFTEE",human_ancestor_fa:human_ancestor.fa.gz \
  --plugin dbNSFP,"$DBNSFP"/dbNSFP4.7a.gz,REVEL_score,AlphaMissense_score,CADD_phred \
  --plugin SpliceAI,snv=spliceai_scores.raw.snv.hg38.vcf.gz,indel=spliceai_scores.raw.indel.hg38.vcf.gz

# Consequence- and frequency-based reduction, retaining the discarded set.
filter_vep -i proband.vep.vcf.gz -o candidates.vcf \
  --filter "(gnomADg_faf95_grpmax < 0.0001 or not gnomADg_faf95_grpmax) and \
            (IMPACT is HIGH or REVEL_score > 0.6 or SpliceAI_pred_DS_AG > 0.2 or \
             SpliceAI_pred_DS_AL > 0.2 or SpliceAI_pred_DS_DG > 0.2 or \
             SpliceAI_pred_DS_DL > 0.2) and MANE_SELECT"
```

## Population filtering with gnomAD

The Genome Aggregation Database v4.0 comprises 807,162 individuals: 730,947 exomes, of which 416,555 come from the UK Biobank, and 76,215 genomes, all aligned to GRCh38, yielding 62,901,592 SNVs and 6,189,261 indels passing filters. Roughly 138,000 individuals are of non-European genetic ancestry. Sample QC assigns individuals to AFR, AMR, ASJ, EAS, FIN, MID, NFE and SAS groups with a residual "remaining individuals" bin for samples that cluster with none; the gnomAD documentation is explicit that these are constructed groupings rather than natural categories. v4.0 added exome CNV calls and genome SV calls, a combined filtering allele frequency across exomes and genomes, updated REVEL, CADD, phyloP, SpliceAI and Pangolin annotations, and the CHARR contamination estimator operating on genotype data rather than raw reads. Gene constraint, pext, variant co-occurrence and regional missense constraint were deferred to later minor releases, so a pipeline requiring LOEUF must pin which gnomAD version supplied it.

### Filtering allele frequency

Comparing a point allele frequency estimate to a fixed threshold is wrong twice over: the estimate has sampling error that is large for rare variants and small cohorts, and the appropriate threshold depends on the disease, not on convention. The principled statistic (Whiffin et al., 2017) compares the **filtering allele frequency**, the lower bound of the 95% confidence interval on the highest population-specific allele frequency, against a **maximum credible allele frequency** derived from the disease model. For a monoallelic condition in which each affected individual carries one pathogenic allele,

$$\mathrm{AF}_{\max} = \frac{\text{prevalence} \times \text{genetic heterogeneity} \times \text{allelic heterogeneity}}{2 \times \text{penetrance}},$$

where genetic heterogeneity is the maximum fraction of cases attributable to the gene and allelic heterogeneity the maximum fraction of that gene's cases attributable to a single variant. Under Hardy-Weinberg the biallelic form takes a square root, so recessive thresholds are far more permissive than dominant ones at the same prevalence: a variant at 0.5% frequency is incompatible with a dominant disease affecting 1 in 10,000 and entirely compatible with a recessive one. gnomAD v4 publishes `faf95_grpmax` so that the lower-bound statistic need not be recomputed.

Filtering on frequency fails in four specific ways. gnomAD is not a cohort of healthy people: it contains individuals with adult-onset disease and unascertained carriers, so a genuinely pathogenic late-onset or recessive allele can be present at appreciable frequency. For recessive conditions the informative statistic is the homozygote count (`nhomalt`), not the allele frequency, because a pathogenic allele's frequency may be unremarkable while its complete absence in homozygous form is strong evidence. Variants private to an ancestry group thinly represented in gnomAD appear novel and inflate the candidate list for exactly the patients whose variants are hardest to interpret. And the inclusion of 416,555 UK Biobank exomes makes non-Finnish European frequency estimates far more precise than any other group's, so the same numeric threshold applied across groups encodes different evidential strength, with the weakest evidence where the clinical need is greatest.

## ClinVar

ClinVar aggregates submitted clinical interpretations. Each submission (SCV) carries a classification, the submitter, an assertion method and supporting evidence; submissions for the same variant aggregate into variant-level records whose **review status** runs from no assertion criteria, through single submitter, multiple concordant submitters, ClinGen expert panel, to practice guideline. An expert panel assertion and a single unreviewed submission are both "ClinVar says pathogenic" to a naive parser and differ by orders of magnitude in reliability.

Conflicts are the defining structural feature. Between April 2018 and April 2024, 131,092 of 2,296,245 ClinVar variants (about 5.7%), spanning 3,703 of 4,731 genes, received a conflicting interpretation at least once (Lazareva et al., 2024). Only 6.44% of the conflicting variants were initially classified pathogenic or likely pathogenic; the dominant conflicts are VUS against benign/likely benign and VUS against pathogenic/likely pathogenic, so disagreement clusters at the boundaries of the uncertain category rather than between the extremes. For 129,953 of the 131,092 conflicting variants (99.1%), automated ACMG-based analysis found no public benign or pathogenic evidence at all, which is the more consequential finding: most disagreement is not between competing bodies of evidence but between differing default positions in the absence of evidence. The proportion of variants in conflict did not increase over the period despite rapid growth in total records. The authors attribute conflict to phenotypic heterogeneity (conflicting genes are disproportionately linked to multiple dominantly inherited diseases), gene complexity (longer canonical transcripts and more exons), transcript annotation differences, and ancestry gaps compounded by ClinVar's lack of ancestry metadata.

The operational rule follows directly: ClinVar is an index into evidence, not an oracle. The 2015 criteria PP5 and BP6, which allowed a reputable source's assertion to count as evidence in its own right, were deprecated by ClinGen precisely because they permit circular reasoning in which a classification supports itself through re-submission. A pipeline should surface a ClinVar record's review status, submitter count, condition and evidence, and treat one-star and no-criteria records as leads requiring independent assessment.

## The ACMG/AMP criteria as a rule system

The 2015 framework (Richards et al.) defines 28 evidence criteria, each with a code and a strength: pathogenic very strong (PVS1), strong (PS1-4), moderate (PM1-6) and supporting (PP1-5); benign stand-alone (BA1), strong (BS1-4) and supporting (BP1-7). A table of combining rules maps sets of satisfied criteria to five tiers: pathogenic, likely pathogenic, uncertain significance, likely benign, benign.

Tavtigian et al. (2018, 2020) showed the combining rules are closely approximated by a Bayesian model and replaced them with arithmetic. With a prior probability of pathogenicity of 0.10 and posterior boundaries at $P > 0.99$ (pathogenic), $0.90 < P \le 0.99$ (likely pathogenic), $0.10 \le P \le 0.90$ (uncertain), $0.001 \le P < 0.10$ (likely benign) and $P < 0.001$ (benign), the corresponding odds-of-pathogenicity thresholds are $>81{:}1$ for likely pathogenic and $>891{:}1$ for pathogenic. Setting one supporting-strength pathogenic criterion to $\mathrm{OP} = 81^{1/6} \approx 2.0801$ makes the strengths a geometric series, so points are proportional to log-odds and the odds for any point total are $2.0801^{\text{points}}$:

| Strength | Pathogenic points | Benign points |
|---|---|---|
| Supporting | +1 | −1 |
| Moderate | +2 | −2 |
| Strong | +4 | −4 |
| Very strong | +8 | −8 |

| Classification | Point total |
|---|---|
| Pathogenic | $\ge 10$ |
| Likely pathogenic | 6 to 9 |
| Uncertain significance | 0 to 5 |
| Likely benign | −1 to −6 |
| Benign | $\le -7$ |

Proportionality to log-odds is what makes the system composable. Expert panels can assign a criterion intermediate strength (a functional assay worth moderate rather than strong evidence) and the arithmetic absorbs it, whereas the 2015 combining table had no slot for it. A points-first revision of the standard (SVC v4), developed jointly by ACMG, AMP, CAP and ClinGen, was in pilot and unpublished at the time of writing; reported draft changes include making the point system foundational rather than an overlay, raising the benign probability boundary, consolidating evidence codes to prevent double-counting, and incorporating gene-disease validity into the classification itself.

Implementing the criteria in software exposes that most of them are not independently computable from a VCF.

- **PVS1** (null variant in a gene where loss of function is the mechanism) requires a decision procedure, not a predicate: whether the transcript is NMD-competent, whether the truncation removes a functionally important region, what fraction of the protein is lost, whether the exon is in a biologically relevant transcript. ClinGen's SVI published a decision tree assigning PVS1 at very strong, strong, moderate or supporting strength depending on the path taken, and LOFTEE's `HC`/`LC` flags implement part of the same logic.
- **PM2** (absent or at extremely low frequency) requires the per-gene-disease maximum credible allele frequency above, not a global threshold, and was downgraded to supporting strength by SVI recommendation.
- **PS3/BS3** (functional evidence) requires the assay to be calibrated: the OddsPath derived from the assay's behaviour on known pathogenic and known benign controls determines what strength the result carries. Multiplexed assays of variant effect supply this at scale and connect this criterion directly to (Ch. 121) and to deep mutational scanning.
- **PP3/BP4** (computational evidence) was uncalibrated in 2015 and now has published score thresholds per predictor and per strength tier (Pejaver et al., 2022), which converts an unbounded prediction score into a defined number of points.

An automated classifier that emits a tier therefore conceals the judgement it made. The useful output is the criteria it applied with the evidence for each, leaving the combination to a human who can see which calls are contestable.

## Rare-disease prioritization

With annotation in place, prioritization proceeds by inheritance model, since the model determines both the segregation filter and the frequency threshold:

**De novo.** Requires trio data. A joint trio caller is preferable to post-hoc subtraction, because the dominant false-positive source is a missed heterozygous call in a parent at marginal depth, which subtraction cannot detect and a joint model can. The expected number of coding de novo single-nucleotide variants per trio is small, so a filter returning dozens of candidates is reporting artefacts and should be recalibrated against the per-trio expectation rather than tuned on the candidate list.

**Autosomal recessive, homozygous.** Filter on `nhomalt` in the population reference rather than on allele frequency, and check for runs of homozygosity, which both raise the prior and identify consanguinity.

**Autosomal recessive, compound heterozygous.** Requires phase. Without a trio or read-backed phasing (Ch. 46), two heterozygous variants in one gene cannot be shown to be in trans, and unphased compound-heterozygote candidates are among the largest false-positive classes in singleton analysis. Read-backed phasing resolves it whenever both variants fall within one fragment's span, which for exome data is uncommon and for long-read genomes is usual.

**X-linked.** Hemizygosity in males changes both the expected allele balance and the frequency threshold.

Gene-level evidence then enters twice. **Constraint** metrics from gnomAD (LOEUF, the upper bound of the observed-over-expected loss-of-function ratio, now preferred to pLI because it is continuous and has a defined confidence interpretation) prioritize genes that tolerate loss of function poorly, and serve as a prior where no disease association is known. **Gene-disease validity**, curated by ClinGen on a definitive-to-disputed scale, is what separates a plausible candidate from a reportable one; the draft SVC v4 folds it into variant classification directly.

## Phenotype-driven ranking

The Human Phenotype Ontology encodes phenotypic abnormalities as a directed acyclic graph with subsumption edges, and diseases are annotated with term sets. Matching a patient's terms to a disease's terms is a semantic similarity problem over the DAG rather than a set-intersection problem, because "seizure" and "focal clonic seizure" should match partially.

The standard construction uses information content. For a term $t$ occurring in a fraction $p(t)$ of annotated diseases,

$$\mathrm{IC}(t) = -\log p(t), \qquad \mathrm{sim}(t_1, t_2) = \max_{a \in \mathrm{anc}(t_1) \cap \mathrm{anc}(t_2)} \mathrm{IC}(a),$$

so two terms are as similar as their most informative common ancestor is specific. Patient-disease similarity aggregates best matches symmetrically,

$$S(Q, D) = \tfrac{1}{2}\left[\frac{1}{|Q|}\sum_{q \in Q} \max_{d \in D} \mathrm{sim}(q, d) + \frac{1}{|D|}\sum_{d \in D} \max_{q \in Q} \mathrm{sim}(q, d)\right],$$

and the asymmetry matters: scoring only patient-to-disease rewards diseases with many annotations, scoring only disease-to-patient penalizes incompletely phenotyped patients.

Exomiser (Smedley et al.) combines a variant score (population frequency, predicted pathogenicity, fit to the inheritance model) with a phenotype score and returns a ranked gene list. Its phenotype component, hiPHIVE, extends human HPO matching with mouse and zebrafish phenotype ontologies mapped through cross-species phenotype alignment, plus proximity in a protein-protein interaction network, so a gene with no human disease annotation can still score through its mouse knockout phenotype or its interaction partners. LIRICAL instead reports a likelihood ratio per candidate, which is interpretable on the same scale as the ACMG/AMP odds above.

Benchmarked on 4,877 molecularly solved 100,000 Genomes Project cases spanning about 1,315 genes and 257 clinical indications, of which 1,591 were singletons (Jacobsen et al., 2022):

| Ranking | Diagnostic variant ranked first | Top 3 | Top 5 | Top 10 |
|---|---|---|---|---|
| Exomiser, combined | 82.6% | 91.3% | 92.4% | 93.6% |
| Variant score alone | ~33% | - | - | - |
| Phenotype score alone | ~55% | - | - | - |

For singletons alone, Exomiser placed 94.3% of diagnoses in the top 5 against LIRICAL's 85.2%. The roughly 49-percentage-point gain from adding phenotype to variant scoring is the central quantitative argument for phenotype-driven analysis.

Two caveats attach to those figures. The cases were solved, in a programme that used Exomiser, and HPO terms were recorded by clinicians who in many cases already suspected the causal gene, so the benchmark is optimistic by an unmeasured amount. Standardized, publication-derived benchmarks exist to address this: PhEval (Bridges et al., 2025) evaluates prioritizers against a corpus of 4,916 phenopackets covering 277 diseases and 2,872 unique pathogenic alleles drawn from 605 publications, and reports Exomiser's precision-recall AUC rising from 0.02 with phenotype alone to 0.76 with genomic data added. It also supplies a phenotype-scrambling utility for robustness testing without reporting results from it, so the sensitivity of these rankings to phenotype noise remains unquantified.

The practical failure mode is phenotype encoding. A patient annotated only with "global developmental delay" supplies almost no information content and the ranking collapses to the variant score. Genes with no model-organism phenotype and few interaction partners score poorly regardless of how damaging the variant is, which biases discovery toward already-studied genes.

```bash
java -Xmx8g -jar exomiser-cli-14.0.0.jar \
  --analysis analysis.yml --assembly hg38 \
  --vcf family.vcf.gz --ped family.ped --sample proband.phenopacket.json \
  --output-directory results --output-format HTML,JSON,TSV_GENE,TSV_VARIANT
```

with the analysis specifying the inheritance modes considered, the frequency cutoff, the pathogenicity sources and the prioritizer:

```yaml
analysis:
  genomeAssembly: hg38
  inheritanceModes:
    AUTOSOMAL_DOMINANT: 0.1
    AUTOSOMAL_RECESSIVE_HOM_ALT: 0.1
    AUTOSOMAL_RECESSIVE_COMP_HET: 2.0
    X_RECESSIVE_HOM_ALT: 0.1
    X_RECESSIVE_COMP_HET: 2.0
    X_DOMINANT: 0.1
    MITOCHONDRIAL: 0.2
  analysisMode: PASS_ONLY
  frequencySources: [GNOMAD_E_AFR, GNOMAD_E_AMR, GNOMAD_E_EAS, GNOMAD_E_NFE,
                     GNOMAD_E_SAS, GNOMAD_G_AFR, GNOMAD_G_AMR, GNOMAD_G_EAS,
                     GNOMAD_G_NFE, GNOMAD_G_SAS]
  pathogenicitySources: [REVEL, MVP, SPLICE_AI]
  steps:
    - failedVariantFilter: {}
    - variantEffectFilter:
        remove: [UPSTREAM_GENE_VARIANT, DOWNSTREAM_GENE_VARIANT,
                 INTERGENIC_VARIANT, SYNONYMOUS_VARIANT]
    - frequencyFilter: {maxFrequency: 0.1}
    - pathogenicityFilter: {keepNonPathogenic: false}
    - inheritanceFilter: {}
    - omimPrioritiser: {}
    - hiPhivePrioritiser: {runParams: "human,mouse,fish,ppi"}
```

## Diagnostic yield and the reanalysis problem

The 100,000 Genomes Project rare-disease pilot enrolled 4,660 participants from 2,183 families, comprising 2,183 probands and 2,477 relatives, and diagnosed 25% of probands (Smedley et al., 2021). Yield was strongly stratified: 40-55% for intellectual disability and several vision and hearing disorders, 6% for tumour syndromes, 35% for diseases judged likely monogenic against 11% for those judged likely complex. Of 533 genetic diagnoses, 134 (25%) were immediately clinically actionable, comprising 4 medication changes, 26 additions to surveillance, 13 clinical-trial eligibilities, 59 reproductive decisions and 32 other benefits.

The number that justifies genome over exome sequencing is in the variant classes: 13% of diagnoses involved noncoding or mitochondrial variants, tandem repeat expansions or structural variants, and a further 2% involved coding variants in regions of low exome coverage. That 15% maps directly onto (Ch. 42), (Ch. 44) and (Ch. 45), and it is the entirety of the marginal yield; for the other 85% an exome would have sufficed.

A diagnosis is a function of three arguments: the data, the knowledge base version, and the pipeline version. Two of the three change continuously, so a negative result decays. In a single-centre paediatric neurology cohort of 150, yield rose from 31% (47/150) to 53% (79/150) over about five years of ad hoc and systematic re-evaluation (Schobers et al., 2022). The 31 new diagnoses decomposed as:

| Driver | Share of new diagnoses |
|---|---|
| New or updated gene-disease associations | 42% (13/31) |
| Improved sequencing coverage after resequencing | 29% (9/31) |
| Reanalysis with improved bioinformatic pipelines | 19% (6/31) |
| Reclassification through segregation or functional follow-up | 10% (3/31) |

The latency figures from the same cohort are the sharper result: a mean of 3.3 years from the VUS report to publication of the relevant gene-disease association, and 4.4 years to final diagnosis. Eleven of the 14 diagnoses from the systematic arm came from patients who had not recontacted their referring clinician, so patient-initiated review would have missed them.

Aggregate figures across studies are not usable. A review of 27 reanalysis studies, summarized narratively rather than pooled statistically, found a median new-diagnosis rate of 15% with a range of 0.08% to 83.33% and a weighted average of 7%, over a median reanalysis interval of 22 months (Tan et al., 2020). The three-order-of-magnitude range reflects incomparable denominators (all referred patients, versus undiagnosed patients, versus patients selected for reanalysis) and incomparable intervals, which is why no meta-analytic pooled estimate exists.

Treating reanalysis as an engineering problem rather than a clinical courtesy follows from the decomposition above:

1. **Version-pin everything.** Transcript set, VEP cache, gnomAD release, ClinVar snapshot, gene-disease curation snapshot, predictor versions and thresholds. A reanalysis that cannot state what changed cannot attribute the new diagnosis.
2. **Persist the full candidate set, not the report.** The variants filtered out at each stage, with the reason, are the input to reanalysis. Re-running the pipeline from FASTQ is expensive and usually unnecessary; re-ranking a stored candidate set against a new knowledge base is cheap.
3. **Trigger on knowledge-base events, not the calendar.** A newly curated gene-disease association, a ClinVar reclassification affecting a stored candidate, a new HPO disease annotation or a changed gene constraint estimate are all machine-detectable events that identify exactly which cases to re-examine, which is what makes systematic reanalysis affordable at cohort scale.
4. **Resequence where coverage, not knowledge, was the limit.** Nearly a third of the new diagnoses above came from better data rather than better interpretation, and no amount of reanalysis recovers a variant in a region that was never covered.

The residual is the variant of uncertain significance, which is where most candidate variants terminate and where the burden falls unevenly: a variant from an under-represented ancestry has thinner frequency evidence, thinner segregation evidence and thinner functional evidence, so it is more likely to be called uncertain and to stay uncertain. Calibrated functional assays at scale (Ch. 121) are the only approach that addresses the VUS problem at its source rather than redistributing it.
