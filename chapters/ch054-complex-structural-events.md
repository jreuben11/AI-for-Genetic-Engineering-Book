# Chapter 54 - Complex Structural Events

- [Why the classes are identifiable only jointly](#why-the-classes-are-identifiable-only-jointly)
- [Chromothripsis](#chromothripsis)
  - [Criteria that separate catastrophe from progression](#criteria-that-separate-catastrophe-from-progression)
- [Chromoplexy](#chromoplexy)
- [Breakage-fusion-bridge cycles](#breakage-fusion-bridge-cycles)
- [Extrachromosomal DNA](#extrachromosomal-dna)
  - [Detection as a cycle in the junction graph](#detection-as-a-cycle-in-the-junction-graph)
  - [Long reads change the decomposition problem](#long-reads-change-the-decomposition-problem)
  - [Prevalence and oncogene content](#prevalence-and-oncogene-content)
  - [Random segregation and the copy-number distribution it produces](#random-segregation-and-the-copy-number-distribution-it-produces)
- [Whole-genome doubling](#whole-genome-doubling)
- [Reconstructing the structure](#reconstructing-the-structure)

The structural-variant callers of (Ch. 42) report junctions: pairs of breakpoints joined in the tumour that are not adjacent in the reference. A complex structural event is a hypothesis about how a set of junctions arose, and the hypothesis is never testable from any single junction. A deletion-like junction is a deletion-like junction whether it came from a replication slip, a double-strand break repaired by non-homologous end joining, or one of the two hundred breaks of a shattered chromosome. What distinguishes the classes is a *joint* pattern over junction orientations, junction copy numbers, and the segmental copy-number profile between them. Each class below is defined by that joint pattern, and each requires a different reconstruction algorithm because each leaves a different part of the structure unobserved.

## Why the classes are identifiable only jointly

Three measurements are available from short-read whole-genome sequencing: segmental copy number from read depth, junction presence from discordant and split reads, and junction copy number, which is not measured directly and must be inferred. The inferential object that ties them together is the **genome graph** (also breakpoint graph or junction graph): vertices are the two ends of each genomic segment, reference edges connect consecutive segment ends, and aberrant edges connect the ends joined by each called junction. Copy number becomes a flow on this graph, subject to **junction balance**: the copy number of every segment equals the sum of the junction copy numbers of the edges incident at each of its two ends (Hadi et al., JaBbA, *Cell* 2020, PMC7912537; Deshpande et al., AmpliconArchitect, *Nat. Commun.* 2019, PMC6344493).

Junction balance is what converts a list of junctions into a structure. It also exposes what is missing: when the incident junction copy numbers at a segment end cannot sum to the segment's copy number, either the depth estimate is wrong or a junction was not called. JaBbA models the second case explicitly as a **loose end**, an edge to a sink absorbing the unexplained copy number, and penalizes loose ends in its objective, so the fit reports how much of the structure it failed to explain rather than silently distributing the error.

The classes and their signatures:

| Event | Junction orientations | Junction copy number | Segmental copy number | Identifying feature |
| --- | --- | --- | --- | --- |
| Chromothripsis | all four types in roughly equal proportion | low, near-uniform | oscillating between 2 (sometimes 3) states | randomness of fragment order and orientation; clustered breakpoints in one or few chromosomes |
| Chromoplexy | predominantly translocation-like, balanced | low (1 copy) | unchanged except for small deletion bridges at junctions | chains across 3 or more chromosomes whose breakpoints co-localize beyond chance |
| Breakage-fusion-bridge | fold-back inversions (two ends nearly co-located) | elevated | stair-step ladder of gains toward a telomere-proximal boundary | fold-back inversions carrying a large share of the amplicon's copy number |
| Extrachromosomal DNA | any, but closing a cycle | high | focal, very high amplification, sharp boundaries | a cyclic path in the junction graph that explains the amplicon's copy number |
| Whole-genome doubling | none required | n/a | genome-wide doubling of the allele-specific state | synchronous molecular time across many independent gains; even-numbered major/minor states |
| Tyfonas | fold-back-rich plus many elevated junctions | high | very high, spanning more than 100 Mb | high fold-back burden with a dense junction network, unlike BFB alone |

Tyfonas, pyrgo (clustered low-copy duplication junctions) and rigma (clustered low-copy deletion junctions) are the three classes JaBbA added to the catalogue, defined operationally from 2,778 high-quality genome graphs across 31 tumour types (2,487 patients). The thresholds matter because they are the definitions: low junction copy number is at most 3, elevated is above 3, high is above 7; pyrgo and rigma are 1 Mb tiles at 500 kb stride enriched for low-copy duplication-like or deletion-like junctions against a gamma-Poisson background at FDR below 0.5. Tyfonas are amplicons at copy number at least twice ploidy containing at least one junction above copy number 7, with fold-back junction copy number summing to at least 0.50 of the maximal interval copy number and at least 26 elevated-copy junctions. They occurred in roughly 80 percent of dedifferentiated liposarcomas and 40 percent of acral melanomas but under 2 percent of fibrosarcomas and cutaneous melanomas.

## Chromothripsis

Chromothripsis is the shattering of one or a few chromosomal regions and the stitching of the fragments back together in near-random order and orientation, in one or a small number of cell divisions. The mechanistic route with the most direct evidence is micronucleation: a lagging chromosome is sequestered in a micronucleus with defective nuclear envelope, its DNA is pulverized, and the fragments rejoin on reincorporation.

The reason chromothripsis needs criteria at all is that a region rearranged progressively over many generations eventually accumulates many junctions too. The discriminating statistics come from the single-catastrophe hypothesis.

### Criteria that separate catastrophe from progression

Korbel and Campbell (2013, *Cell*) set out the statistical criteria, and ShatterSeek (Cortés-Ciriano et al., *Nat. Genet.* 2020, PMC7058534) implements and extends them. Four signatures carry the inference.

**Clustering of breakpoints.** Progressive rearrangement distributes breakpoints across the genome in proportion to the local break rate. A catastrophe confines them to the shattered region. ShatterSeek first finds candidate regions by building an undirected graph whose nodes are intrachromosomal SVs and whose edges connect *interleaved* pairs, two SVs whose bridged intervals overlap but are not nested. Nesting is the signature of sequential events (one rearrangement inside a region already rearranged); interleaving is the signature of simultaneous fragment exchange. The connected components of this graph are the candidate clusters, and the largest component per chromosome is carried forward. Enrichment is then tested per chromosome with a binomial test corrected for mappability. This test is explicitly unreliable for focal chromothripsis in an already highly rearranged genome, where other chromosomes carry comparable SV counts.

**Oscillating copy number.** Fragments that are reincorporated are retained at the parental copy number; fragments lost from the micronucleus drop by one. The result is a profile alternating between two states (or three, when a partial duplication follows). Progressive rearrangement produces a staircase of many states instead. Earlier array-based definitions required at least 10 contiguous segments oscillating between two states; ShatterSeek reports the maximum run length oscillating across 2 and across 3 states and sets its confidence thresholds on that number.

**Randomness of fragment order and orientation.** This is the criterion that most directly tests the single-catastrophe hypothesis, and the only one with a clean null. If fragments rejoin at random by non-homologous end joining, the four possible orientations of a junction between two fragments are equiprobable: deletion-like ($+/-$), duplication-like ($-/+$), head-to-head inversion ($+/+$) and tail-to-tail inversion ($-/-$). A progressive process driven by a specific mechanism is not balanced: replication-based duplication produces duplication-like junctions, and deletion-driven processes produce deletion-like ones. ShatterSeek tests the observed counts, including translocation breakpoints falling inside the cluster's span, against a multinomial with equal probabilities using a chi-squared goodness-of-fit test (the *fragment joins test*). A second test compares the breakpoint positions to an exponential distribution, the null for breaks placed uniformly at random, by a Kolmogorov-Smirnov goodness-of-fit test, reported per cluster (`pval_exp_cluster`) and per chromosome (`pval_exp_chr`). As implemented, this test applies the exponential CDF to absolute genomic coordinates with a rate fitted from the mean inter-breakpoint gap, so for any cluster at a non-trivial genomic position the fitted CDF is saturated across the cluster's span and the null is rejected almost regardless of how the breakpoints are arranged within it. Its practical role in the decision rule is therefore as a permissive alternative to the chromosomal enrichment test rather than as an independent discriminant, and conclusions about randomness of fragment order should rest on the fragment joins test.

**Interspersed loss of heterozygosity.** Lost fragments produce LOH interleaved with heterozygous retained fragments. ShatterSeek deliberately drops this criterion from its decision rule: in low-purity samples normal contamination pulls the B-allele frequency back toward 0.5 even in genuinely LOH segments, and in aneuploid tumours oscillation between high copy-number states produces little BAF change. It retains LOH only as a visualization, useful for distinguishing chromothripsis from chromoanasynthesis in near-diploid cases and for ordering the event in time.

The decision rule, after manual curation of hundreds of calls, is:

- **High confidence:** at least 6 interleaved intrachromosomal SVs, 7 contiguous segments oscillating between 2 copy-number states, the fragment joins test satisfied, and either the chromosomal enrichment test or the exponential-distribution test satisfied.
- **High confidence (interchromosomal route):** at least 3 interleaved intrachromosomal SVs and at least 4 interchromosomal SVs, 7 contiguous segments oscillating between 2 states, and the fragment joins test satisfied.
- **Low confidence:** at least 6 interleaved intrachromosomal SVs, 4 to 6 adjacent oscillating segments, the fragment joins test, and either enrichment or exponential distribution.

Multichromosomal events are assembled by linking chromothripsis regions whose intervals, extended by 10 kb, are joined by at least two interchromosomal SVs, with transitive closure across three or more chromosomes to compensate for incomplete SV sensitivity. The published rule states the three hypothesis tests as satisfied or not satisfied without naming significance cut-offs, so the 0.05 thresholds below are convention rather than quotation, and a cohort analysis should report which threshold it used.

```r
# ShatterSeek on PCAWG-format consensus calls. SVtype is encoded by breakpoint
# orientation: DEL (+/-), DUP (-/+), h2hINV (+/+), t2tINV (-/-). Chromosome
# names are Ensembl-style, without the "chr" prefix; adjacent CN segments must
# carry different total_cn values, so merge equal neighbours first.
library(ShatterSeek)
data(DO17373)

SV_data <- SVs(chrom1  = as.character(SV_DO17373$chrom1),
               pos1    = as.numeric(SV_DO17373$start1),
               chrom2  = as.character(SV_DO17373$chrom2),
               pos2    = as.numeric(SV_DO17373$end2),
               SVtype  = as.character(SV_DO17373$svclass),
               strand1 = as.character(SV_DO17373$strand1),
               strand2 = as.character(SV_DO17373$strand2))

CN_data <- CNVsegs(chrom    = as.character(SCNA_DO17373$chromosome),
                   start    = SCNA_DO17373$start,
                   end      = SCNA_DO17373$end,
                   total_cn = SCNA_DO17373$total_cn)

chromothripsis <- shatterseek(SV.sample = SV_data, seg.sample = CN_data)
s <- chromothripsis@chromSummary

# Intrachromosomal cluster size is the sum of the four intrachromosomal join
# types; clusterSize_including_TRA additionally counts translocations.
s$n_intra <- with(s, number_DEL + number_DUP + number_h2hINV + number_t2tINV)

# Clustering evidence: chromosome-level breakpoint enrichment (binomial test,
# mappability-corrected) or rejection of the exponential position model.
clustered <- with(s, (chr_breakpoint_enrichment <= 0.05) %in% TRUE |
                     (pval_exp_cluster <= 0.05) %in% TRUE |
                     (pval_exp_chr <= 0.05) %in% TRUE)
# Randomness of fragment joins: the equal-proportion null is NOT rejected.
random_joins <- with(s, (pval_fragment_joins >= 0.05) %in% TRUE)
osc2 <- s$max_number_oscillating_CN_segments_2_states
osc2[is.na(osc2)] <- 0L

hc_intra <- s$n_intra >= 6 & osc2 >= 7 & random_joins & clustered
hc_inter <- s$n_intra >= 3 & s$number_TRA >= 4 & osc2 >= 7 & random_joins
lc <- s$n_intra >= 6 & osc2 >= 4 & osc2 <= 6 & random_joins & clustered

s$call <- ifelse(hc_intra | hc_inter, "high", ifelse(lc, "low", "none"))
print(s[s$call != "none",
        c("chrom", "call", "n_intra", "number_TRA",
          "max_number_oscillating_CN_segments_2_states",
          "pval_fragment_joins")])
```

The fragment joins test is passed by *not* rejecting the equal-proportion null, so it is a test used in the direction opposite to its usual one: absence of evidence against randomness is taken as evidence of randomness. Power is therefore the issue. With 6 junctions distributed over 4 categories, the chi-squared test has almost no power to detect a real imbalance, which is why a minimum of 6 SVs is both the floor for calling and the regime where the criterion is weakest. The authors state directly that application to 2,600 whole genomes still produced false positives removed only by visual inspection, because multiple layers of rearrangement can sum to a pattern that satisfies the tests.

Applied to 2,543 PCAWG tumour-normal pairs from 37 cancer types that passed quality control (2,428 with any SV call), high-confidence chromothripsis appeared in 29 percent of samples (734 of 2,543), affecting 3.2 percent of chromosomes; including low-confidence calls, 40 percent of samples and 5.3 percent of chromosomes. Frequency by lineage spans nearly the full range: 100 percent of liposarcomas, 77 percent of osteosarcomas, above 50 percent in melanoma, glioblastoma and lung adenocarcinoma, against 3.3 percent in thyroid adenocarcinoma (n = 30), 1.2 percent in chronic lymphocytic leukaemia (n = 86) and none in pilocytic astrocytoma (n = 78). Among nearly diploid tumours, canonical events accounted for 50 percent of glioblastomas and 40 percent of lung adenocarcinomas.

## Chromoplexy

Chromoplexy is a chain of rearrangements, typically balanced translocations, whose breakpoints are mutually dependent: the chain closes or nearly closes, with each chromosome donating one end to the next. Copy number is almost unchanged, since the exchanges are balanced apart from short deletion bridges of tens to thousands of bases at the junctions. This is precisely why chromoplexy is invisible to any copy-number-based analysis and why it was found only once whole-genome sequencing made balanced junctions visible (Baca et al., *Cell* 2013, PMC3690918).

The inference is statistical rather than structural. ChainFinder tests whether two neighbouring breakpoints could plausibly have arisen as independent events. For breakpoints separated by $L$ bases on the reference, with local break rate $\mu$ per nucleotide estimated in 1 Mb windows, the probability that an independent process would place a second break that close is

$$P = 1 - (1 - 2\mu)^{L},$$

and the two are linked into a chain when the null is rejected at FDR below $10^{-2}$. Closed paths, cycles in which junctions re-fuse to complete a loop, are tested separately at family-wise error rate below $10^{-2}$, because a cycle is a stronger claim than a chain. In 57 prostate cancer genomes (55 primary adenocarcinomas and 2 neuroendocrine metastases), chains of five or more rearrangements (ten or more breakpoints) were found in 50 of 57 tumours (88 percent), with 121 closed chains; chains ranged from 3 fusions to more than 40 rearrangements, some spanning five or more chromosomes, and 39 percent of all rearrangements participated in a chain.

The dependence on $\mu$ is the weak point. The local break rate is estimated from the same genome in which chains are being sought, so a genome with many rearrangements inflates $\mu$ and loses power, while a quiet genome with one cluster of breaks deflates $\mu$ and turns a single local process into an apparent chain. Chromoplexy and chromothripsis are also not cleanly separable at the boundary: the same paper describes CHD1-deleted prostate tumours as showing a chromothripsis-like pattern, and the operational difference is that chromoplexy joins six or more chromosomes with relatively few rearrangements and no copy-number oscillation, while chromothripsis confines many rearrangements to one or two chromosomes with oscillation.

## Breakage-fusion-bridge cycles

A chromosome that loses a telomere has an unprotected end. In the following S phase the two sister chromatids fuse at that end, producing a dicentric chromosome; at anaphase the two centromeres are pulled to opposite poles, the chromatid bridge breaks at some point between them, and each daughter receives a chromosome that again lacks a telomere. Each cycle doubles the copy number of the sequence between the break and the centromere-proximal fusion point, and the cycle repeats until a telomere is acquired.

Two signatures follow directly and neither alone is sufficient. The fusion of two sister chromatids creates a junction whose two breakpoints are at nearly the same genomic position in opposite orientation, a **fold-back inversion**. And because each cycle amplifies a nested interval, copy number forms a **stair-step ladder** rising toward the fusion boundary, with each step bounded by a fold-back. A single fold-back inversion is common in many contexts; a ladder of fold-backs each carrying a substantial share of the amplicon's copy number is not.

JaBbA makes this quantitative: an amplicon is called a BFB cycle when the summed junction copy number of its fold-back inversions exceeds 0.5 of the maximal interval copy number, the number of elevated-copy junctions is below 26, and copy gains show the stair-step pattern. The upper bound on junction count is what separates BFB from tyfonas, which share the high fold-back burden but have a far denser junction network over a far larger span. The lower bound on fold-back share separates BFB from double minutes, which have high maximal junction copy number but little fold-back content.

Reconstructing the *number* of cycles and the order of breakage positions is a separate problem. The copy-number profile of a BFB amplicon is a BFB *count vector*, and the question of whether a given integer copy-number vector is realizable by some sequence of BFB cycles has a combinatorial characterization (Zakov, Kinsella and Bafna, 2013, *PNAS*), which allows candidate cycle histories to be enumerated and the implausible ones rejected. In practice BFB reconstructions are under-determined because the intermediate telomere-less chromosomes are not observed, only the end state, and because ecDNA formation and reintegration produce overlapping signatures.

## Extrachromosomal DNA

Extrachromosomal DNA is acentric, circular DNA carrying one or more genomic intervals, present at tens to hundreds of copies per cell. It matters for three reasons that no chromosomal amplification shares: it reaches far higher copy number, it lacks a centromere and therefore segregates randomly, and it places oncogenes in a chromatin context stripped of their normal long-range regulatory constraints.

### Detection as a cycle in the junction graph

The identifying signature is topological. AmpliconArchitect builds a breakpoint graph from a seed interval (focal amplifications called from read depth, originally copy number above 5 and size above 100 kb), assigning two breakpoint vertices to each segment plus a source vertex that absorbs amplicon boundaries and clusters whose mate is unmatched. Read counts are modelled as Poisson and segment and junction copy numbers are estimated by minimizing a convex objective subject to the balanced-flow constraints. The structure is then decomposed by a polynomial-time greedy heuristic: repeatedly extract the simple cycle of highest copy number and subtract it from the graph. A cyclic path that explains a large share of the amplicon's copy number is the evidence for ecDNA; a path that begins and ends at the source vertex is a linear structure.

The validation is informative about what the method can and cannot claim. Across 960 simulated amplicons the error rate was at most 11 percent, roughly one error per nine rearrangements, against 85 percent for a permutation predictor; 107 of 109 previously validated junctions were recovered, with 36 additional junctions predicted. Against cytogenetics, at a threshold of one ecDNA per cell, 11 of 17 cyclic reconstructions were FISH-positive versus 6 of 28 non-cyclic ones (Fisher's exact test, $p = 0.005$). A cyclic reconstruction is therefore enriched for, but not equivalent to, a visible extrachromosomal element: a reintegrated former ecDNA and a tandem head-to-tail amplification on a chromosome both present cycles to a short-read graph.

```bash
# AmpliconSuite-pipeline wraps seed calling (CNVkit), AmpliconArchitect and
# AmpliconClassifier. --run_AC has no effect without --run_AA.
AmpliconSuite-pipeline.py \
    -s TUMOR01 \
    -t 8 \
    --bam TUMOR01.bam \
    --ref GRCh38 \
    --run_AA --run_AC

# With externally supplied focal-amplification seeds rather than CNVkit:
AmpliconSuite-pipeline.py \
    -s TUMOR01 \
    -t 1 \
    --cnv_bed TUMOR01_focal_amps.bed \
    --bam TUMOR01.bam \
    --run_AA --run_AC

# Oncoviral amplicons: align to a hybrid human + viral reference and lower the
# minimum seed size, since integrated viral segments are short.
AmpliconSuite-pipeline.py \
    -s HPV_TUMOR \
    -t 8 \
    --fastqs sample_r1.fq.gz sample_r2.fq.gz \
    --ref GRCh38_viral \
    --cnsize_min 10000 \
    --run_AA --run_AC

# Reclassify a directory of completed AmpliconArchitect runs without re-running
# the graph construction (useful after an AmpliconClassifier version bump).
AmpliconSuite-pipeline.py \
    -s cohort_reclassified \
    -o reclassified/ \
    -t 1 \
    --completed_AA_runs aa_runs/ \
    --ref GRCh38 \
    --run_AA
```

AmpliconArchitect recommends 5 to 10x coverage and downsamples higher coverage to 10x by default, because the graph construction is limited by junction detection rather than by depth precision.

### Long reads change the decomposition problem

The short-read graph underdetermines segment *order*: many cyclic orderings of the same segment multiset satisfy junction balance equally well. A long read spanning two or more junctions resolves the order of the segments between them directly. CoRAL (*Genome Res.* 2024, 34:1344, doi:10.1101/gr.279131.124) exploits this by treating reads spanning multiple breakpoints as **subwalk constraints** that the extracted cycles must satisfy, estimating edge copy numbers by maximum likelihood under the balance constraint and solving the decomposition as a mixed-integer quadratically constrained program, falling back to greedy single-walk extraction when the graph exceeds roughly 100 edges. On 50 simulated datasets built from 75 synthetic amplicon structures, breakpoint-graph accuracy was 93 percent for CoRAL, 51 percent for Decoil (Giurgiu et al., *Genome Res.* 2024, 34:1355-1364) and 4 percent for AmpliconArchitect. The ordering is not uniform: chromothripsis-derived amplicons were hardest for both CoRAL and AmpliconArchitect, with Decoil modestly better there, while Decoil was weakest on amplicons containing two fold-backs. CoRAL's own stated limits are that heterogeneous ecDNA populations yield several coexisting structures of which the output reflects only the most abundant, that minimizing cycle count can fuse smaller cycles sharing a segment, that no reconstruction satisfied all subwalk constraints, and that chromosomal amplicons such as BFB and reintegrated ecDNA are out of scope.

### Prevalence and oncogene content

Across 15,832 tumour samples from 14,778 patients, 17.1 percent contained ecDNA, called with CNVkit v0.98, AmpliconArchitect v1.2 and AmpliconClassifier v0.4.12 (Bailey et al., *Nature* 2024, PMC11540846). Frequency by lineage: liposarcoma 54.9 percent (n = 82), glioblastoma 49.1 percent (n = 291), HER2-positive breast cancer 46.4 percent (n = 196), upper gastrointestinal adenocarcinoma 37.9 percent, bladder 24.6 percent, lung squamous carcinoma 22.4 percent, ovarian 20.4 percent, and none in oligodendroglioma (n = 57). Of ecDNA-positive tumours, 65.7 percent carried an oncogene on the ecDNA by the Bushman gene list and 51 percent by the Cancer Gene Census, so a third to a half of ecDNA elements are not explained by oncogene dosage at all. Immunomodulatory genes were present on ecDNA in 34 percent of ecDNA-positive tumours, usually co-amplified with a nearby oncogene, and after controlling for purity those tumours showed lower T-cell fractions (odds ratio 0.78); enhancer-only and promoter-only ecDNAs were found alongside oncogene-carrying ecDNA in 140 samples, smaller and at lower copy number. ecDNA detection was associated with prior chemotherapy (odds ratio 2.38) and prior targeted therapy (odds ratio 2.87), a cross-sectional association rather than a within-patient comparison.

### Random segregation and the copy-number distribution it produces

An ecDNA has no centromere, so it is not captured by the mitotic spindle. At division a cell with $n$ copies replicates them to $2n$ and partitions them between daughters as a binomial draw $B(2n, 1/2)$ (Lange et al., *Nat. Genet.* 2022, PMC9534767), a prediction that matched measured post-mitotic segregation fractions in several cancer cell lines (Kolmogorov-Smirnov $p > 0.05$). Under neutrality this random walk conserves the population mean copy number while the variance grows linearly with time and the fraction of ecDNA-positive cells decays roughly as $1/t$; under positive selection the positive fraction approaches 1 and the mean rises before levelling off.

The consequence is a form of intratumour heterogeneity that no chromosomal mechanism produces: a wide per-cell copy-number distribution, regenerated every division, with a tail of cells at very high copy number. Selection can therefore shift the population's copy number without any new mutation, simply by acting on the segregation variance already present. In an isogenic glioblastoma pair, the ecDNA-containing line lowered its *EGFRvIII* copy number under glucose restriction and erlotinib and became resistant within about two weeks, while the line carrying the same amplification in a chromosomal homogeneously staining region did not change copy number and remained sensitive.

Bulk sequencing of one region measures the mean of this distribution and discards the variance, so ecDNA copy number from bulk WGS is not a property of the tumour. The sampling consequence is measured: in tumours with multi-region sequencing, ecDNA was detected in only some regions in more than 60 percent of cases (Bailey et al. 2024). A single-region negative call is therefore weak evidence of absence, and comparisons of ecDNA copy number between a primary and a metastasis, or before and after treatment, confound genuine selection with the sampling variance of a randomly segregating element.

## Whole-genome doubling

Whole-genome doubling is an event, not a structure: a failed cytokinesis or endoreduplication that doubles every chromosome. It leaves no junctions, so it is invisible to SV callers and must be inferred from allele-specific copy number and from mutation multiplicity.

Two signatures identify it. The first is the allele-specific state distribution: after doubling, the modal major and minor copy numbers are even, and regions that were $1{+}0$ become $2{+}0$, which is the diagnostic state, since copy-neutral LOH at total copy number 2 with minor copy number 0 arises from doubling of a hemizygous region far more readily than from an independent gain plus loss. The second is synchrony in molecular time (Ch. 53): many independent-looking gains whose timing estimates coincide are one event, and PCAWG classified 542 samples as having synchronous WGD-associated gains against 149 asynchronous and 129 uninformative (Gerstung et al., *Nature* 2020).

Detection from copy number alone is a model-comparison problem, because a genome at ploidy 4 with 50 percent purity and a genome at ploidy 2 with 100 percent purity produce the same depth distribution. MEDICC2 (Kaufmann et al., *Genome Biol.* 2022) frames it as an event-count comparison: insert a WGD transducer, which doubles every non-zero segment across chromosome boundaries, and call WGD when doing so lowers the minimum-event distance to the diploid normal by at least one. With bootstrap resampling over segments (100 replicates, WGD called when at least 5 percent contain one), this recovered the PCAWG reference WGD status for 98.8 percent of 2,778 tumours, against 96.0 percent without bootstrapping. The residual disagreements concentrated on cases PCAWG itself labelled WGD-uncertain.

WGD frequency is lineage-specific to a degree that rules out a single mechanism: around 38 percent in colorectal adenocarcinoma, 40 percent in pancreatic adenocarcinoma, 60 percent in ovarian adenocarcinoma and 69 percent in squamous lung cancer. It also recurs within a tumour: TRACERx 421 found parallel subclonal WGD in 39 of 401 NSCLCs (10 percent), two independent doublings on separate branches of one tree, which is incompatible with treating WGD as a single truncal checkpoint.

## Reconstructing the structure

Every class above reduces to a question about paths in the junction graph: does a cyclic path explain the amplicon (ecDNA), does a ladder of fold-backs (BFB), does a chain across chromosomes close (chromoplexy), is the segment order random (chromothripsis). The shared machinery is therefore the graph, the copy-number fit under junction balance, and a walk-extraction procedure.

```rust
//! Junction graph with copy-number balance and greedy highest-copy cycle
//! extraction, the core of AmpliconArchitect-style amplicon decomposition.
//!
//! Each genomic segment contributes two vertices, its 5' and 3' ends. A
//! reference or aberrant junction is an edge between two ends, carrying an
//! integer junction copy number. Balance requires that, at each end of a
//! segment, the incident junction copy numbers sum to the segment copy number;
//! the shortfall is charged to a loose end.

use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum End {
    Five,
    Three,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Vertex {
    pub seg: usize,
    pub end: End,
}

#[derive(Clone, Debug)]
pub struct Segment {
    pub chrom: String,
    pub start: u64,
    pub end: u64,
    pub copy_number: u32,
}

impl Segment {
    pub fn length(&self) -> u64 {
        self.end.saturating_sub(self.start)
    }
}

#[derive(Clone, Debug)]
pub struct Junction {
    pub a: Vertex,
    pub b: Vertex,
    /// Inferred junction copy number.
    pub jcn: u32,
    /// True for reference adjacencies, false for rearrangement junctions.
    pub reference: bool,
}

pub struct JunctionGraph {
    pub segments: Vec<Segment>,
    pub junctions: Vec<Junction>,
    incident: HashMap<Vertex, Vec<usize>>,
}

impl JunctionGraph {
    pub fn new(segments: Vec<Segment>, junctions: Vec<Junction>) -> Self {
        let mut incident: HashMap<Vertex, Vec<usize>> = HashMap::new();
        for (i, j) in junctions.iter().enumerate() {
            incident.entry(j.a).or_default().push(i);
            if j.b != j.a {
                incident.entry(j.b).or_default().push(i);
            }
        }
        JunctionGraph { segments, junctions, incident }
    }

    /// Copy number charged to loose ends at every segment end: the amount of
    /// segment dosage not accounted for by incident junctions. A large total is
    /// the signal that junction calling, not depth, is the limiting factor.
    pub fn loose_end_burden(&self) -> u32 {
        let mut total = 0u32;
        for (s, seg) in self.segments.iter().enumerate() {
            for end in [End::Five, End::Three] {
                let v = Vertex { seg: s, end };
                let incoming: u32 = self
                    .incident
                    .get(&v)
                    .map(|js| js.iter().map(|&i| self.junctions[i].jcn).sum())
                    .unwrap_or(0);
                total += seg.copy_number.saturating_sub(incoming);
            }
        }
        total
    }

    /// Fold-back junctions: aberrant junctions joining two ends of the same
    /// orientation within `tol` bases. Their summed copy number relative to the
    /// amplicon maximum is the BFB discriminant.
    pub fn foldback_fraction(&self, tol: u64) -> f64 {
        let max_cn = self
            .segments
            .iter()
            .map(|s| s.copy_number)
            .max()
            .unwrap_or(0);
        if max_cn == 0 {
            return 0.0;
        }
        let fb: u32 = self
            .junctions
            .iter()
            .filter(|j| !j.reference && j.a.end == j.b.end)
            .filter(|j| {
                let (p, q) = (&self.segments[j.a.seg], &self.segments[j.b.seg]);
                p.chrom == q.chrom
                    && p.start.abs_diff(q.start) <= tol
                    && p.end.abs_diff(q.end) <= tol.max(p.length())
            })
            .map(|j| j.jcn)
            .sum();
        f64::from(fb) / f64::from(max_cn)
    }

    fn other(&self, ji: usize, v: Vertex) -> Vertex {
        let j = &self.junctions[ji];
        if j.a == v { j.b } else { j.a }
    }

    fn traverse(seg: usize, entered: End) -> Vertex {
        // Entering a segment at one end leaves it at the other.
        Vertex {
            seg,
            end: match entered {
                End::Five => End::Three,
                End::Three => End::Five,
            },
        }
    }

    /// Greedy extraction of the highest-copy simple cycle through `start`:
    /// depth-first walk that always takes the incident junction of greatest
    /// residual copy number, visiting each segment at most once. Returns the
    /// segment order and the cycle's copy number (the bottleneck residual).
    pub fn greedy_cycle(&self, residual: &[u32], start: usize)
        -> Option<(Vec<usize>, u32)>
    {
        let mut path = vec![start];
        let mut seen = vec![false; self.segments.len()];
        seen[start] = true;
        let mut bottleneck = self.segments[start].copy_number;
        let mut v = Self::traverse(start, End::Five);

        loop {
            let mut best: Option<(usize, u32)> = None;
            for &ji in self.incident.get(&v).map(|x| x.as_slice()).unwrap_or(&[]) {
                let w = self.other(ji, v);
                let r = residual[ji];
                if r == 0 {
                    continue;
                }
                if w.seg == start && path.len() > 1 {
                    // Closing edge: accept immediately at the best residual.
                    if best.is_none_or(|(_, br)| r > br) {
                        best = Some((ji, r));
                    }
                } else if !seen[w.seg] && best.is_none_or(|(_, br)| r > br) {
                    best = Some((ji, r));
                }
            }
            let (ji, r) = best?;
            bottleneck = bottleneck.min(r);
            let w = self.other(ji, v);
            if w.seg == start && path.len() > 1 {
                return Some((path, bottleneck));
            }
            seen[w.seg] = true;
            path.push(w.seg);
            bottleneck = bottleneck.min(self.segments[w.seg].copy_number);
            v = Self::traverse(w.seg, w.end);
        }
    }

    /// Repeatedly peel off the highest-copy cycle, as AmpliconArchitect does,
    /// returning cycles with their multiplicities.
    pub fn decompose(&self, max_cycles: usize) -> Vec<(Vec<usize>, u32)> {
        let mut residual: Vec<u32> = self.junctions.iter().map(|j| j.jcn).collect();
        let mut out = Vec::new();
        while out.len() < max_cycles {
            let mut best: Option<(Vec<usize>, u32)> = None;
            for s in 0..self.segments.len() {
                if let Some((path, cn)) = self.greedy_cycle(&residual, s) {
                    if cn > 0 && best.as_ref().is_none_or(|(_, b)| cn > *b) {
                        best = Some((path, cn));
                    }
                }
            }
            let Some((path, cn)) = best else { break };
            // Subtract the cycle's copy number from every junction it uses.
            for win in path.windows(2).chain(
                std::iter::once([*path.last().unwrap(), path[0]].as_slice()),
            ) {
                let (p, q) = (win[0], win[1]);
                for (i, j) in self.junctions.iter().enumerate() {
                    if (j.a.seg == p && j.b.seg == q) || (j.a.seg == q && j.b.seg == p) {
                        residual[i] = residual[i].saturating_sub(cn);
                    }
                }
            }
            out.push((path, cn));
        }
        out
    }
}

fn main() {
    // A three-segment circular amplicon at copy number 40, plus one
    // low-copy linear junction into flanking sequence.
    let seg = |chrom: &str, start, end, cn| Segment {
        chrom: chrom.to_string(),
        start,
        end,
        copy_number: cn,
    };
    let segments = vec![
        seg("8", 127_700_000, 127_760_000, 40), // MYC
        seg("8", 128_200_000, 128_320_000, 40),
        seg("8", 129_050_000, 129_110_000, 40),
        seg("8", 130_000_000, 130_200_000, 2),
    ];
    let j = |a: usize, ae, b: usize, be, jcn, reference| Junction {
        a: Vertex { seg: a, end: ae },
        b: Vertex { seg: b, end: be },
        jcn,
        reference,
    };
    let junctions = vec![
        j(0, End::Three, 1, End::Five, 40, false),
        j(1, End::Three, 2, End::Five, 40, false),
        j(2, End::Three, 0, End::Five, 40, false), // closes the circle
        j(2, End::Three, 3, End::Five, 2, false),
    ];
    let g = JunctionGraph::new(segments, junctions);
    println!("loose-end burden: {}", g.loose_end_burden());
    println!("fold-back fraction: {:.2}", g.foldback_fraction(10_000));
    for (path, cn) in g.decompose(4) {
        println!("cycle {:?} at copy number {}", path, cn);
    }
}
```

The decomposition is a heuristic, and its failure mode is intrinsic rather than implementational. Junction balance is a system of linear equations on the junction copy numbers, and for an amplicon with $k$ aberrant junctions it typically has a solution space of dimension greater than zero, so many distinct cycle decompositions reproduce the observed depth profile exactly. Choosing the highest-copy cycle first is a parsimony rule with no probabilistic justification, and it systematically merges separate small circles that share a segment into one large circle. Long reads constrain the solution space directly by asserting which segments are adjacent on one molecule, which is why the accuracy gap between long- and short-read reconstruction (93 percent against 4 percent on CoRAL's simulated breakpoint graphs) is far larger than any difference between short-read algorithms.
