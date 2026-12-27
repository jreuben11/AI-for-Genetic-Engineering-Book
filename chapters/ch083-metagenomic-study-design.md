# Chapter 83 - Metagenomic Study Design

- [What 16S amplicon sequencing measures](#what-16s-amplicon-sequencing-measures)
  - [Primer bias](#primer-bias)
  - [Copy number, and why amplicon abundance is not quantitative](#copy-number-and-why-amplicon-abundance-is-not-quantitative)
  - [ASVs replaced OTUs because labels have to be reusable](#asvs-replaced-otus-because-labels-have-to-be-reusable)
  - [ITS for fungi](#its-for-fungi)
- [Shotgun sequencing: what it buys and what it costs](#shotgun-sequencing-what-it-buys-and-what-it-costs)
  - [Host depletion](#host-depletion)
- [Contamination, which is the design problem](#contamination-which-is-the-design-problem)
  - [Controls, and what each one answers](#controls-and-what-each-one-answers)
  - [decontam, and the two signals it uses](#decontam-and-the-two-signals-it-uses)
  - [Where this has decided a scientific question](#where-this-has-decided-a-scientific-question)
- [Depth](#depth)
  - [Rarefaction and its critics](#rarefaction-and-its-critics)
- [Longitudinal design](#longitudinal-design)
- [What fixes the ceiling on a metagenomic result](#what-fixes-the-ceiling-on-a-metagenomic-result)

A 16S amplicon survey counts reads derived from one short stretch of one gene, amplified with primers that match some taxa better than others, from a gene that is present in 1 to 15 copies depending on the organism. It does not count cells, and no normalisation applied afterwards recovers cell counts from it. Shotgun sequencing counts DNA mass fractions instead, which is a different quantity with a different set of biases. Most of what a metagenomic dataset can and cannot support is fixed by choices made before sequencing: marker gene or shotgun, depth, host depletion, which negative controls were collected, and how samples are nested within subjects. Of those, the controls are the only ones that cannot be approximated later at any cost.

## What 16S amplicon sequencing measures

The 16S ribosomal RNA gene encodes the RNA scaffold of the small ribosomal subunit. It is universal in bacteria and archaea, about 1,500 bp long, and its secondary structure constrains some regions to near-invariance while leaving nine interspersed segments (V1-V9) free to drift. The conserved stretches provide PCR primer binding sites; the variable segments between them provide the taxonomic signal. Amplicon surveys amplify one or two adjacent variable regions and sequence the product.

Primer pairs in common use target V1-V2 (27F/338R), V3-V4 (341F/805R) and V4 (515F/806R). The V4 amplicon is about 253 bp and is fully covered with overlap by 2x250 paired-end reads; V3-V4 is about 460 bp and merges only across the read ends, which is where Illumina quality is lowest, so a V3-V4 run trades read-level confidence for region length. The choice is not neutral with respect to taxonomy either: discrimination between genera differs between regions, and a study that switches primers between batches has introduced a batch effect that is confounded with everything else.

### Primer bias

"Universal" describes the intent of the conserved-region primers, not their behaviour. A primer-template mismatch suppresses amplification, and a mismatch near the 3' terminus suppresses it far more than one in the middle, because extension initiates there. The effect is taxon-specific and multiplicative over cycles. Surveying SSU rRNA genes recovered directly from over 6,000 assembled metagenomes, Eloe-Fadrosh et al. (*Nat. Microbiol.* 2016, doi:10.1038/nmicrobiol.2015.32) estimated that roughly 10% of environmental microbial SSU sequences would be missed by classical PCR-based surveys, the missing fraction being dominated by the Candidate Phyla Radiation and uncharacterised archaea.

Two degenerate substitutions fix part of this. 515F-Y replaces a C with Y (C or T) to reduce bias against Crenarchaeota/Thaumarchaeota, and the modified 806R replaces an H with N to reduce bias against the aquatic SAR11 clade (Walters et al., *mSystems* 2016, 1:e00009-15). That paper's own validation was concordance rather than coverage: phylum-level agreement between original and modified 515F/806R had R² of roughly 0.83 to 0.98 across sample types, establishing that the degeneracies do not introduce new biases, not that they recover the missing taxa.

The practical reading is about which comparisons survive. Primer bias is a fixed per-taxon multiplier within one study using one primer pair, so it largely cancels when the same taxon is compared across samples, and does not cancel at all when two taxa are compared within a sample or when results from two primer sets are pooled. Cross-study meta-analysis of amplicon data is therefore meta-analysis of per-taxon effect directions, not of abundances.

### Copy number, and why amplicon abundance is not quantitative

The 16S gene occurs in multiple copies per genome. rrnDB reports a bacterial range of 1 to 15 (Stoddard et al., *Nucleic Acids Res.* 2015, 43:D593); within the 225 *Enterobacteriaceae* records the range is 1 to 9 with a bimodal distribution whose low-copy mode consists of insect symbionts. Within a species, copy number is largely stable: of 301 species with at least two records, 77% show no variation, 16% vary by one copy, and 3% vary by more than two, with a maximum spread of five. A read count is therefore proportional to cells multiplied by copy number, and a tenfold difference in read share between two genera can be entirely a difference in rRNA operon count.

Correcting for this requires knowing the copy number of each detected taxon, which for an uncultured organism means predicting it from phylogenetic placement. Louca, Doebeli & Parfrey (*Microbiome* 2018, 6:41) measured how well that prediction works over about 6,800 genomes: cross-validated R² reached 0.6 or above only at nearest-sequenced-taxon distances below roughly 15-30% depending on method, and fell below zero for all methods above about 40% divergence. Within a SILVA-derived tree, about 49% of OTUs had nearest-sequenced-taxon distance above 15% and about 30% above 30%. Comparing the established correction tools against each other across Greengenes, predictions from one explained at most 25% of the variance in another's (CopyRighter versus PICRUSt, R² = 0.23), and across 635 environmental communities R² between tools was below 0.5 for over 84% of samples. Their recommendation is to not correct by default, and to correct only where the nearest-sequenced-taxon index is low and true cell proportions are genuinely required.

Resolution has a similar ceiling. A 253 bp V4 fragment distinguishes most genera and a minority of species; congeneric species frequently share identical V4 sequences. Genus is the honest unit for amplicon data, and a species-level amplicon result is an assertion about the reference database, not about the sample.

### ASVs replaced OTUs because labels have to be reusable

Early pipelines clustered reads at 97% identity into operational taxonomic units. The threshold absorbed two unrelated jobs, approximating a species boundary and masking sequencing error, and did neither well. Denoising methods instead model the error process and infer the exact sequences present. DADA2 (Callahan et al., *Nat. Methods* 2016, 13:581) fits a parametric error model in which the probability of each substitution type is a function of the base quality score, then tests whether a candidate sequence's abundance exceeds what errors from a more abundant parent could produce. Deblur (Amir et al., *mSystems* 2017, 2:e00191-16) subtracts an expected error profile from the observed read distribution within a similarity neighbourhood. UNOISE3 applies a distance-dependent abundance skew criterion.

The argument that settled it was about labels, not resolution (Callahan, McMurdie & Holmes, *ISME J.* 2017, 11:2639). A de novo OTU is defined by the dataset that produced it, so two studies' OTU tables cannot be merged and a hypothesis generated in one cannot be tested in the other. An amplicon sequence variant is a DNA sequence, so it is the same label in every study using the same locus. Closed-reference OTUs also give stable labels but discard anything absent from the reference and shift when the reference is updated. The residual limitation of ASVs is that one genome with divergent rRNA operons yields several ASVs, and that merging ASV tables still requires the same primer set.

```python
# DADA2's abundance p-value: is this variant more abundant than error can explain?
import numpy as np
from scipy.stats import poisson

# Quality-dependent substitution rate, Phred -> per-base error probability,
# split across the three possible substitutions.
def lambda_transition(qualities: np.ndarray, n_mismatch: int) -> float:
    """Probability that the parent sequence is miscopied into this exact variant."""
    p_err = 10.0 ** (-qualities / 10.0) / 3.0
    mismatched = np.sort(p_err)[-n_mismatch:]       # errors land at the worst bases
    matched = np.delete(np.sort(p_err), np.s_[-n_mismatch:])
    return float(np.prod(mismatched) * np.prod(1.0 - 3.0 * matched))

def abundance_pvalue(n_variant: int, n_parent: int, lam: float) -> float:
    """P(>= n_variant reads | errors from parent), conditioned on at least one."""
    mu = n_parent * lam
    if mu <= 0.0:
        return 0.0
    return float(poisson.sf(n_variant - 1, mu) / (1.0 - np.exp(-mu)))

rng = np.random.default_rng(0)
quals = rng.integers(28, 38, size=253).astype(float)   # one 253 bp V4 amplicon

for n_var, dist in [(3, 1), (40, 1), (40, 2)]:
    lam = lambda_transition(quals, dist)
    p = abundance_pvalue(n_var, n_parent=10_000, lam=lam)
    print(f"{n_var:>4} reads, {dist} nt from parent: lambda={lam:.3e}  p={p:.3e}")
# 3 reads one base away from a 10,000-read parent is consistent with error;
# 40 reads is not, and 40 reads two bases away is not remotely.
# A 97% OTU would merge all four sequences and report one taxon.
```

### ITS for fungi

Fungal surveys target the internal transcribed spacers, ITS1 and ITS2, which flank the 5.8S rRNA gene between the 18S and 28S genes. The spacers are not under the structural constraint that holds the 16S gene near-constant in length, so they vary in length by hundreds of bases between taxa. Two consequences follow. Alignment-based methods and phylogenetic placement perform poorly on ITS, so ITS analysis is dominated by alignment-free assignment against curated references, principally UNITE. And length variation interacts with amplification and with read merging, so ITS amplicon abundances are biased by amplicon length in a way 16S abundances are not, which makes ITS useful for presence and composition and weak for quantitation. ITS1 and ITS2 are not interchangeable: they differ in primer coverage across fungal phyla.

## Shotgun sequencing: what it buys and what it costs

Shotgun metagenomics sequences total DNA. It resolves strains where enough coverage accumulates (Ch. 84), gives the functional gene content directly rather than by inference (Ch. 87), and sees viruses, plasmids and eukaryotes that no bacterial marker gene can reach. It also supports assembly and binning, which is the only route to genomes of uncultured organisms (Ch. 85).

The costs are host DNA and per-sample price. In a stool sample the host fraction is typically small; in saliva, biopsy, swab, sputum, blood or any tissue it dominates, and sequencing a tissue metagenome without depletion means paying for a human genome to obtain a handful of microbial reads. Marotz et al. (*Microbiome* 2018, 6:42) measured 89.29 ± 0.61% human reads in raw saliva shotgun libraries.

### Host depletion

Physical depletion exploits the difference between intact microbial cells and lysed or lysing host cells. Osmotic lysis in water ruptures mammalian cells, whose membranes lack a cell wall, while leaving bacteria intact; propidium monoazide then crosslinks the exposed free DNA under light so it cannot be amplified. Marotz et al. combined the two (lyPMA) and brought human reads in saliva from 89.29 ± 0.61% down to 8.53 ± 2.08%, roughly an order of magnitude more microbial sequence per run; preliminary qPCR attributed 7.82-fold to osmotic lysis and 13.4-fold to 10 µM PMA. Saponin-based protocols work the same way with a detergent that selectively permeabilises cholesterol-containing eukaryotic membranes. Methylation-based depletion instead uses an MBD2-Fc fusion protein to bind CpG-methylated DNA, which in a mammalian host is abundant and in most bacteria is not, and pulls the host fraction out after extraction.

Every physical method perturbs composition, and the perturbation is not random: it discriminates against organisms whose cells lyse easily, whose DNA is less methylated than assumed, or which are extracellular at sampling. Marotz et al. quantified this as Bray-Curtis distance from the untreated sample: 0.273 ± 0.011 for lyPMA against 0.115 for technical replicates of untreated samples, with other methods between 0.226 and 0.342. The distortion was smaller than between-subject variation and no taxon was consistently differentially abundant, which is the argument for treating depletion as acceptable rather than harmless. A protocol optimised for saliva does not transfer unvalidated to sputum or biopsy.

Computational depletion maps reads to a host reference and discards what aligns. It costs no wet-lab bias and no sample, but it cannot recover sequencing capacity already spent, and it introduces two errors of its own. Reads from host regions absent in the reference survive; use of a complete reference (T2T-CHM13v2.0) rather than a primary GRCh38 assembly removes a large fraction of the false-microbial calls that arise from unresolved satellite and segmental-duplication sequence. Conversely, aggressive host filtering removes genuine microbial reads from regions of host-microbe similarity and from any organism with a horizontally acquired host-like sequence. The two approaches are complementary rather than alternative: deplete physically to buy sequencing capacity, filter computationally to clean what remains, and report both.

## Contamination, which is the design problem

Every reagent used in a DNA extraction contains bacterial DNA. Salter et al. (*BMC Biol.* 2014, 12:87) established this by diluting a pure *Salmonella bongori* culture through successive tenfold steps and sequencing each: as template fell, the recovered profile shifted from *Salmonella* to a reproducible community of *Burkholderia*, *Ralstonia*, *Pseudomonas* and relatives, which differed between extraction kit lots and between sequencing runs. This reagent-derived background is the "kitome". It is not an artefact to be reduced by better technique; it is a fixed additive quantity whose relative contribution scales as the inverse of sample biomass.

Three other contamination routes matter.

**Well-to-well contamination** moves template between adjacent wells during extraction and library preparation. It is proportional to the abundance in the donor well, so a single high-biomass sample on a plate of low-biomass samples produces a gradient of its own taxa across the plate that is indistinguishable from biology unless the plate layout was randomised with respect to the study variable.

**Index hopping** reassigns reads between multiplexed libraries. On patterned flow cells with ExAmp clustering it is substantially worse than on random-cluster instruments: Costello et al. (*BMC Genomics* 2018, 19:332) measured mean swap rates of 3.01 ± 0.91% for PCR-free genomic libraries on HiSeq X/4000 and 4.85 ± 0.88% on NovaSeq, against 0.13 ± 0.08% on MiSeq, with PCR-plus libraries far lower (0.24 ± 0.06% on patterned flow cells). Non-redundant dual indexing does not reduce hopping; it makes hopped reads identifiable, and in their HiSeq X test cross-library contamination fell from 0.89% with a single i7 index to 0.13% with i7 plus i5. For a blank or a low-biomass sample sharing a lane with deeply sequenced high-biomass libraries, several percent of reads can be other people's samples.

**Carryover** from previous runs on the same instrument and from positive controls in the same batch produces taxa that match the laboratory's own history, which is why a positive control should be an organism not expected in any study sample.

### Controls, and what each one answers

A negative control is not a formality that can be dropped when sample material is limited; it is the measurement of the background that is added to every sample. Four distinct controls answer four distinct questions, and they are not substitutes:

- **Extraction blanks** carry no sample through the full extraction and library protocol. They measure the kitome for that lot of reagents. One per extraction batch, because the kitome changes between lots.
- **No-template PCR controls** enter at amplification. The difference between these and extraction blanks localises the contamination to extraction versus amplification reagents.
- **Field or sampling blanks** are exposed at collection. For a swab, biopsy or environmental sample these capture contamination the laboratory cannot see.
- **Positive controls** of defined composition (a mock community) measure extraction efficiency, primer bias and the pipeline's compositional accuracy end to end. de Goffau et al. spiked about 1,100 CFU of *Salmonella bongori* into each sample; it was detected in every sample by metagenomics and reached about 54% of 16S reads, which quantifies how little true biomass was there to compete with it.

Blanks must be sequenced, not merely collected, and they must be sequenced to comparable depth. A blank sequenced to a thousand reads cannot rule out a contaminant that appears at 0.1% in samples.

### decontam, and the two signals it uses

decontam (Davis et al., *Microbiome* 2018, 6:226) formalises two independent contamination signatures into statistical models over a feature table.

The **frequency model** uses the fact that contaminant DNA enters in a roughly constant absolute amount per sample while true sample DNA varies. A contaminant's *relative* frequency therefore scales as the inverse of total input DNA concentration, giving a slope of -1 in log frequency against log concentration, while a true feature's frequency is independent of concentration, giving slope 0. Both models are fitted per feature, the ratio of their residual sums of squares is formed, and its position in an F distribution is the score. This requires a DNA concentration measurement per sample, which is the single cheapest thing a low-biomass study can collect and the one most often missing.

The **prevalence model** compares presence/absence between true samples and negative controls with a chi-square statistic, or Fisher's exact test when counts are small. It needs only the controls, and remains valid when contaminants dominate the DNA, which is where the frequency model breaks down; the authors explicitly do not recommend the frequency model when contaminant DNA exceeds sample DNA.

The **combined** method merges the two tail probabilities by Fisher's method. The default threshold is P* = 0.1, and the paper is explicit that the score is a ranking statistic with no type I error guarantee. Performance on a 712-sample oral mucosa 16S dataset with 33 negative controls, 2,420 ASVs and 18,285,750 reads was ASV-level sensitivity/specificity of 0.33/1.00 for the frequency method, 0.61/0.95 for prevalence and 0.45/0.99 combined, with much higher per-read sensitivity (0.97, 0.77 and 0.98 respectively): contaminant ASVs are numerous but the ones that carry reads are the ones that get caught. Applied to Salter's dilution series the frequency method flagged over 50% of contaminant 16S reads and over 80% of contaminant shotgun reads while flagging no *S. bongori* reads. An independent evaluation on an eight-strain mock community recovered 74-91% of contaminant reads with no false positives (Karstens et al., *mSystems* 2019).

```python
# decontam's frequency model, fitted per feature.
import numpy as np
from scipy.stats import f as f_dist

def frequency_score(freq: np.ndarray, conc: np.ndarray) -> float:
    """Low score => frequency tracks 1/[DNA], the signature of a contaminant."""
    present = freq > 0
    x, y = np.log(conc[present]), np.log(freq[present])
    n = x.size
    # Contaminant model: slope fixed at -1, intercept free.
    r_contam = y + x - np.mean(y + x)
    # Non-contaminant model: slope fixed at 0, intercept free.
    r_free = y - np.mean(y)
    ss_contam, ss_free = np.sum(r_contam**2), np.sum(r_free**2)
    # Ratio < 1 means the contaminant model fits better; take the lower tail.
    return float(f_dist.cdf(ss_contam / ss_free, n - 1, n - 1))

rng = np.random.default_rng(1)
n_samples = 60
conc = 10 ** rng.uniform(-2, 1, n_samples)          # ng/uL, 1000-fold range
contaminant_mass = 0.02                            # constant per sample
true_mass = conc * rng.lognormal(0.0, 0.3, n_samples)

f_contaminant = contaminant_mass / (contaminant_mass + conc)
f_true = true_mass / (contaminant_mass + conc) * rng.lognormal(0.0, 0.15, n_samples)

print(f"reagent ASV : {frequency_score(f_contaminant, conc):.2e}")
print(f"real ASV    : {frequency_score(f_true, conc):.2e}")
# Default call: contaminant if score < 0.1. The separation collapses when the
# concentration range is narrow, which is why the dilution span of the cohort,
# not the number of samples, sets this test's power.
```

The sensitivity of the frequency model to the spread of input concentrations is a design consequence: a cohort whose samples all have similar biomass gives the model almost nothing to fit, so the prevalence model and well-designed blanks carry the entire burden.

### Where this has decided a scientific question

Low-biomass claims have repeatedly dissolved under proper controls. The placenta is the best-documented case. de Goffau et al. (*Nature* 2019, 572:329) sequenced 537 women's placentas, with 80 pre-labour caesarean deliveries by shotgun metagenomics at an average 424 million reads per sample plus V1-V2 16S, and 498 further samples by 16S with DNA extracted twice using two different kits. Almost every bacterial signal was traced to a source. *E. coli* appeared in eight of ten sequencing runs with all reads matching a single strain. *Bradyrhizobium* and *Rhodopseudomonas palustris* tracked individual sequencing runs. *Thiohalocapsa halophila* tracked specific PCR reagent lots. *Burkholderia* was elevated with one of the two extraction kits and was also common in negative controls. Vaginal lactobacilli and vaginosis-associated organisms tracked delivery mode, identifying acquisition during labour rather than a resident community. The one organism with evidence of pre-labour presence was *Streptococcus agalactiae*, in about 5% of samples taken before labour onset, confirmed by nested PCR/qPCR in 7 of 276 samples (about 2.5%) and in none of 47 negative controls, a finding with clinical significance for perinatal transmission precisely because the rest of the signal was eliminated. Lauder et al. (*Microbiome* 2016) had reached the same conclusion from control comparison, and in decontam's reanalysis of their data only six of 810 ASVs present in at least five samples were non-contaminants at FDR 0.5, five of which were *Homo sapiens* sequences.

The same pattern recurs for tumour and blood microbiomes, where the taxa reported as cancer-type-specific signatures have been traced to batch structure and database misassignment. A low-biomass result without blanks, a concentration measurement, randomised plate layout and unique dual indexes is not weak evidence; it is uninterpretable.

## Depth

Two questions set depth, and they have different answers.

For **detection of rare taxa**, required depth scales inversely with the abundance to be detected. Detecting an organism at relative abundance *a* with *k* expected reads requires roughly *k*/*a* classified reads, so 1 million reads reaches about 10⁻⁵ for presence/absence and nothing below. Depth cannot fix what depletion and extraction removed, and below the contamination floor established by the blanks, extra depth adds only better-sampled contaminants.

For **functional profiling and assembly**, depth is a coverage requirement on individual genomes. Assembling a 4 Mb genome at the 10x coverage needed for a usable short-read assembly takes about 40 Mb of reads from that organism; at 1% relative abundance that is 4 Gb of sequence from the sample. This is why assembly recovers abundant organisms and profiling detects rare ones, and why a design that wants both needs considerably more sequence than either alone (Ch. 85).

### Rarefaction and its critics

Libraries differ in depth, and richness estimates increase with depth, so uncorrected comparison of richness between samples measures sequencing effort. Rarefaction subsamples counts without replacement to a common depth, repeatedly, and averages. McMurdie & Holmes (*PLoS Comput. Biol.* 2014, 10:e1003531) argued the practice is statistically inadmissible: it discards data, and for differential abundance testing, models that use the full counts with their mean-variance relationship are strictly better. Their conclusion about differential abundance has held; the field uses count models or compositional methods for that question (Ch. 90).

The extension of that conclusion to diversity analysis did not hold. Schloss (*mSphere* 2024) reanalysed the 2014 simulations and identified eleven design choices that drove the result, principally the removal of the lowest-depth 15% of samples (which alone cost subsampling 15 percentage points of clustering accuracy, against a peak of 85%), the use of a single subsampling rather than averaging over many, the choice of PAM clustering (k-means beat PAM in 29 of 30 rarefaction comparisons), and the use of DESeq variance-stabilised values that can be negative with distance metrics that cannot accept negative values. Only 5 replicates per condition were simulated, against 100 in the reanalysis. On the reanalysis, rarefaction performed best among the tested normalisations for beta diversity under every distance metric, and when sequencing depth was confounded with treatment group it was the only approach that controlled type I error in PERMANOVA while also having the highest power; for richness and Shannon diversity its power was at least as high as the alternatives, and under confounded depth the alternatives declared nearly every replicate significant.

The resolution that matters for design: rarefy for diversity, model counts for differential abundance, and never let sequencing depth correlate with the study variable, because no normalisation reliably rescues that.

```python
# Rarefaction: Hurlbert's analytic expectation plus the subsampling estimate.
import numpy as np
from scipy.special import gammaln

def expected_richness(counts: np.ndarray, depth: int) -> float:
    """E[observed taxa] when drawing `depth` reads without replacement."""
    counts = counts[counts > 0]
    total = counts.sum()
    if depth > total:
        return float(np.nan)
    # P(taxon i absent) = C(N - n_i, depth) / C(N, depth), via log-gamma.
    def log_choose(n, k):
        return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    ok = (total - counts) >= depth
    log_p_absent = np.where(
        ok,
        log_choose(np.maximum(total - counts, depth), depth) - log_choose(total, depth),
        -np.inf,
    )
    return float(np.sum(1.0 - np.exp(log_p_absent)))

def rarefy(counts: np.ndarray, depth: int, iters: int, rng) -> dict[str, float]:
    richness, shannon = np.empty(iters), np.empty(iters)
    for i in range(iters):
        sub = rng.multivariate_hypergeometric(counts, depth)
        p = sub[sub > 0] / depth
        richness[i] = p.size
        shannon[i] = -np.sum(p * np.log(p))
    return {"richness": richness.mean(), "shannon": shannon.mean()}

rng = np.random.default_rng(7)
# Log-normal community, 400 taxa, 200,000 reads: the usual shape of a gut profile.
abund = rng.lognormal(0.0, 2.0, 400)
counts = rng.multinomial(200_000, abund / abund.sum())

for depth in (1_000, 10_000, 50_000, 200_000):
    r = rarefy(counts, depth, iters=25, rng=rng)
    print(f"depth {depth:>7}: richness {r['richness']:6.1f} "
          f"(analytic {expected_richness(counts, depth):6.1f})  "
          f"Shannon {r['shannon']:.3f}")
# Richness climbs across the whole depth range and only approaches the true 400
# at full depth; Shannon is stable from about 10,000 reads. Comparing richness
# between libraries of unequal depth compares the libraries, not the communities.
```

## Longitudinal design

Between-subject variation in microbiome composition is large enough that it dominates nearly every other effect. The design consequence is that repeated sampling of fewer subjects buys more power per sequencing dollar than single sampling of more subjects, for any within-subject question: response to an intervention, temporal dynamics, perturbation and recovery. The same structure makes between-subject contrasts underpowered relative to intuition from other assay types.

The analysis follows from the design. Observations within a subject are correlated, so a test that treats them as independent inflates its degrees of freedom by roughly the number of timepoints and produces p-values that cannot be trusted. The standard model puts subject in as a random intercept, which partitions variance into between-subject and within-subject components and reports the fixed effect of interest against the correct denominator. Where microbial state at one timepoint predicts the next beyond what the subject intercept explains, an autoregressive residual structure is needed in addition; a random intercept alone imposes compound symmetry, which assumes equal correlation between all pairs of timepoints regardless of their separation.

Three design details decide whether the model is estimable. Sampling intervals must be short relative to the dynamics being studied, and the gut microbiome's response to diet change is detectable within days, so weekly sampling aliases it. Baseline must include more than one pre-intervention timepoint, because a single baseline cannot distinguish an intervention effect from within-subject variability. And dropout must not be related to the outcome; mixed models handle unbalanced designs and missing timepoints under missing-at-random, and silently mislead when subjects who respond badly stop providing samples.

```r
# Repeated-measures model for one taxon's CLR-transformed abundance.
# Subject enters as a random intercept; the fixed effects are the question.
library(nlme)

set.seed(1)
n_subj <- 20; n_time <- 6
d <- expand.grid(time = seq_len(n_time), subject = factor(seq_len(n_subj)))
d$arm <- factor(ifelse(as.integer(d$subject) %% 2 == 0, "treated", "control"))
subject_effect <- rnorm(n_subj, 0, 1.5)[as.integer(d$subject)]   # the dominant term
d$clr <- 0.4 * (d$arm == "treated") * (d$time > 3) + subject_effect + rnorm(nrow(d), 0, 0.4)

# Random intercept plus an AR(1) residual correlation over equally spaced time.
m <- lme(clr ~ arm * I(time > 3), random = ~ 1 | subject,
         correlation = corAR1(form = ~ time | subject), data = d, method = "REML")
print(summary(m)$tTable)

# Intraclass correlation: the share of variance that is "which subject this is".
vc <- as.numeric(VarCorr(m)[, "StdDev"])
cat(sprintf("ICC = %.2f\n", vc[1]^2 / (vc[1]^2 + vc[length(vc)]^2)))

# Ignoring subject structure: the effect estimate survives, the standard error
# does not, because n is overstated by a factor of n_time.
print(summary(lm(clr ~ arm * I(time > 3), data = d))$coefficients)
```

An intraclass correlation above 0.7, routine for gut taxa, means that most of the variance in a cross-sectional cohort is identity, and that a paired design on the same total number of samples has several times the power.

## What fixes the ceiling on a metagenomic result

Three things set the limit on what any downstream model can extract, and all three are decided before sequencing.

The **unit of measurement** is reads from one locus under primer bias and copy-number variation (amplicon), or DNA mass fractions under extraction and depletion bias (shotgun). Neither is cell abundance. Methods that assume cell abundance, which includes most absolute-abundance modelling and most flux-balance work downstream, require spike-in standards of known cell count added at extraction, which is a design decision and not an analysis option.

The **contamination floor** is set by the reagent lots, the plate layout and the indexing scheme, and is measurable only with the blanks that were collected. Below it, nothing is interpretable; where it sits is unknown without controls.

The **confounding structure** is set by how samples were assigned to extraction batches, plates and sequencing runs. Batch is confounded with the study variable unless randomisation prevented it, and because reagent-derived taxa differ between lots, batch effects in low-biomass metagenomics are compositional rather than merely scalar and are not removable by standard batch correction. Randomisation at extraction, with blanks in each batch, is the only mitigation.

Evaluation of any model trained on these data inherits a further problem: samples from the same subject, the same plate or the same study share structure that makes random train/test splits optimistic, and the relevant protocol is subject-level and study-level holdout (Ch. 14).
