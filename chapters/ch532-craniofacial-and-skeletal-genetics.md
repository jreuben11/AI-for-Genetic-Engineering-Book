# Chapter 532 - Craniofacial and Skeletal Genetics

- [Human craniofacial shape](#human-craniofacial-shape)
- [Neural crest regulatory variation](#neural-crest-regulatory-variation)
- [Evolutionary signal in present-day faces](#evolutionary-signal-in-present-day-faces)
- [Syndromes and facial phenotyping](#syndromes-and-facial-phenotyping)
- [The canine system](#the-canine-system)
- [Breed and size are near-synonymous](#breed-and-size-are-near-synonymous)
- [Limb proportion](#limb-proportion)
- [Bone geometry](#bone-geometry)
- [What has replicated](#what-has-replicated)

The craniofacial and appendicular skeleton is where anatomical genetics has gone furthest, for three reasons: the phenotype is measurable from the surface or from a radiograph without a research MRI, the developmental biology of the cranial neural crest and the limb bud is better characterized than that of any other morphological system, and the domestic dog supplies a second population whose shape variation was produced deliberately within two centuries.

## Human craniofacial shape

The modern reference study extracted craniofacial surfaces from high-resolution MR images of 50,622 unrelated UK Biobank participants of self-reported White-British ethnicity, median age 65, mapped 14,903 dense homologous quasi-landmarks onto each, and decomposed the configuration into 67 hierarchical segments running from the whole craniofacial surface down to local regions (Goovaerts, Devine et al., 2026, bioRxiv 10.64898/2025.12.29.696848). Each segment was Procrustes superimposed, adjusted for sex, age, age², anthropometric measures, scanner parameters, assessment centre and date, size, and ten genomic principal components, and summarized into the principal components explaining 98% of its variance — 13 to 145 of them depending on the segment. A multivariate GWAS per segment tested the full component set against each of 8,922,008 variants with minor allele frequency above 1%.

The result is 2,579 conditionally independent genome-wide significant lead variants at 1,175 non-overlapping genomic regions, of which 2,108 (81.7%) were also study-wide significant at α = 1.04 × 10⁻⁹, a threshold derived by permutation from an effective test count of 48.2 across the 67 segments. LD-score intercepts ran 0.98 to 1.04 (mean 1.01). Common-variant heritability of craniofacial shape was 22.4%, with 23.4% for the whole face, 22.1% for the whole cranial vault, and up to 27.5% for the nose.

Two structural features of this architecture matter more than the locus count. Association signal clusters densely at a small number of craniofacial transcription factors — *TBX15*, *OSR1*, *MEIS1*, *RUNX2*, *SOX9*, with the highest density around *PAX3* at 19 independent signals — and 2,333 of 2,579 lead variants (90.5%) had at least one secondary signal in the same region. Allelic heterogeneity at a handful of developmental regulators, rather than a flat spread across the genome, is the picture. And the hierarchical segmentation attaches a location to each locus, so a variant acting on the nose is distinguishable from one acting on the whole face; this is the global-to-local design of Ch. 531 applied at higher resolution than the facial study that introduced it.

The earlier whole-face study by White et al. (*Nat. Genet.* 2021; preprint bioRxiv 10.1101/2020.05.12.090555) worked from 3D facial surface scans in cohorts totalling 8,246, segmented the face into 63 segments by hierarchical spectral clustering, and reported 203 lead signals showing consistent effects across its two meta-analysis directions, located in 138 cytogenetic bands. Its own breakdown of those 203 peaks is informative about what a locus count means: 86 overlapped prior normal-range facial association studies, 64 sat at loci with putative craniofacial genes not previously seen in normal-range facial GWAS, and 53 at loci with no previously known craniofacial role. The paper reports *p*-values rather than effect sizes for its lead variants, which is typical of this literature and a reason the per-variant magnitudes discussed in Ch. 531 are hard to compile.

## Neural crest regulatory variation

Most of the craniofacial skeleton derives from cranial neural crest cells, a transient multipotent population, and the regulatory evolution of that lineage is the mechanistic hypothesis the locus catalogue supports. Gene-regulatory divergence at human-accelerated regulatory elements active in cranial neural crest has been proposed as a major driver of craniofacial change, which makes a neural-crest accessibility map the natural annotation for a facial GWAS hit.

Goovaerts et al. pursued this directly: of their genome-wide significant variants, 1,635 fell within 750 bp of a cranial-neural-crest ATAC peak, and they scored those with sequence-to-function models built on ChromBPNet (Pampari et al., 2025, bioRxiv 10.1101/2024.12.25.630221) predicting steady-state accessibility in cranial neural crest, accessibility in chondrocytes at two differentiation days, and the effect of *SOX9* and *TWIST1* depletion at median effective dosage and full depletion. The functional predictions clustered, and the clusters differed in where on the face their variants acted — a direct link from predicted regulatory mechanism to anatomical location, and the strongest available answer to the locus-to-mechanism problem of Ch. 531 for this one tissue.

The limitation is the one the chapter structure implies. A sequence-to-function model is a prediction, the accessibility maps come from differentiated cell models rather than from a developing embryo, and the effect of a variant on accessibility is not the effect of accessibility on form. The model-organism route to closing that gap is Ch. 533.

## Evolutionary signal in present-day faces

Craniofacial genetics carries an evolutionary signal that no other anatomical system has at comparable resolution, because the hominin fossil record supplies external validation.

Goovaerts et al. constructed context-aware shape axes by evaluating a fitted multivariate model at specified allele states rather than reading principal components. Axes aligned to allele-frequency differences between British participants and each of 24 1000 Genomes populations captured 6.72–14.14% of shape variance against a mean of 0.69% for random axes, and projecting those 24 axes into a phenotypic subspace reproduced the triangular configuration of the first two genetic principal components. The reading the authors give is that the axes of craniofacial variation, like genetic variation, lie within populations rather than between them, with the phenotypic contrasts between populations being positions along axes already present inside a single cohort.

An axis built from the ancestral versus derived states of 1,958 quasi-independent facial GWAS variants placed a prominent chin together with a flatter, retrognathic midface at the derived end. Recomputing the axis from midface-associated variants alone (1,154) still increased chin prominence, and from chin-associated variants alone (247) still reduced midfacial projection. The authors read this bidirectional coupling as a resolution of the long-running question of whether the human chin is an adaptation: a mental eminence can emerge as an integrated byproduct of facial retraction, within a covarying developmental field, rather than requiring selection on the chin itself. That is an argument about modularity and integration, and Ch. 534 is where the comparative evidence on it sits.

A Neandertal-aligned axis built from 79 quasi-independent introgressed variants captured 4.65% of shape variance and reproduced features documented in Neandertal fossils — a prominent supraorbital torus, receding frontal bone, wider nose, more prognathic midface, flatter zygomatic arches, and an elongated vault with its greatest breadth positioned posteriorly. Vertex-wise *R*² peaked at 0.60% in the upper and midface and fell to 0.20% at the chin, which is consistent with Neandertals lacking a mental eminence. Projected into a canonical variate space built from 100 landmarks on 245 modern, 8 Neandertal and 15 other extinct *Homo* skulls, the Neandertal-aligned and composite axes aligned with the skull-based *Homo sapiens*–Neandertal difference at 21.0° and 3.42°.

The methodological care worth noting is that the authors model effect *directions* on a modern genetic background rather than predicting a Neandertal face from a polygenic model trained on present-day people, on the ground that projecting polygenic models across that evolutionary distance under divergent gene-environment contexts is unreliable. The vertex-wise *R*² values put the magnitude in proportion: these axes are real and small, and reporting 0.60% of local variance as the maximum is the honest form of the claim.

## Syndromes and facial phenotyping

Rare craniofacial syndromes supply the large-effect end of the same biology, and automated facial phenotyping is the tool that connects them to the normal-range work. The task has a clear difficulty gradient, and a benchmark of 26,990 3D facial scans from 18,785 subjects across six FaceBase cohorts measures it (Chen, Ahsan et al., 2026, bioRxiv 10.64898/2026.11.12.766227). Broad affected-versus-unaffected screening reached accuracy 0.893 and AUC 0.956 with PointNet++; binary cleft screening 0.872 and 0.914; four-class cleft subtyping dropped to macro AUC 0.683; and 49-class syndrome diagnosis to a scan-level top-1 accuracy of 0.248, with macro one-versus-rest AUC remaining at 0.808.

The gap between top-1 accuracy and class-wise AUC is the interpretable finding: the representation retains diagnostic information that single-label classification discards. Prototype inference over patient-averaged embeddings placed the correct syndrome among the top five for 0.652 of held-out patients across 49 diagnoses, and three reference patients per syndrome recovered 90% of the top-5 accuracy obtained with all training patients.

Two cautions from the same study generalize to every anatomical classifier in this book. Source-cohort membership alone was highly predictive of affected status, and discrimination fell in within-cohort and age- and sex-matched comparisons — the confound structure of Ch. 530, reappearing as apparent diagnostic skill. And subjects contributed up to 34 scans each, so a scan-level split places different acquisitions of the same person on both sides and inflates generalization; the partition has to be at the subject level.

## The canine system

The domestic dog varies in body size across two orders of magnitude and holds over 222 recognized breeds, most of which arose within the past 150–200 years (Roberts, Binfield et al., 2026, bioRxiv 10.64898/2026.03.22.713490). Breeds are closed populations with high within-breed relatedness and long linkage disequilibrium, which makes mapping powerful at small sample size and makes the mapped intervals large.

Two cranial loci illustrate what the system delivers. Schoenebeck et al. (*PLoS Genet.* 2012) digitized 51 landmarks on 533 skulls from 120 breeds and four gray wolf subspecies, used breed-sex averages of the first shape principal component — which accounts for 59.4% of shape variance — as the trait, and scanned 576 purebred dogs from 62 breeds under a mixed model, then genotyped a *BMP3* variant in 842 dogs from 113 breeds. The F452L missense change is nearly fixed in extreme brachycephalic breeds, and knockdown of *bmp3* in zebrafish caused craniofacial defects; the paper calls it "a compelling candidate for causality" rather than an established cause, and reports no variance-explained figure for the locus.

Marchant et al. (*Curr. Biol.* 2017) resequenced 28 brachycephalic dogs against 319 other canid genomes and found a 3′-truncated LINE-1 fragment of about 1.5 kb inside an intron of *SMOC2* that promotes use of cryptic splice sites. The fragment appears on 91.5% of chromosomes in brachycephalic dogs against 2.1% in non-brachycephalic dogs, and homozygous carriers showed roughly fivefold reduced total *SMOC2* mRNA by qPCR and a 3.1-fold change by RNA-seq. On variance explained, the paper is internally inconsistent: the summary states that the homozygous derived genotype accounts for "36% of facial length variation in the dogs we tested" (*R*² = 36% of viscerocranium PC1) while the Discussion gives "up to 38%". The split is the paper's own; a reader checking only the abstract will see 36%. The authors describe the insertion as "most likely causal" while acknowledging that four linked SNPs and other genes in *cis* could contribute.

Thirty-six per cent of one shape component from one variant is an effect size with no counterpart in human craniofacial genetics, where the largest single-variant effects are a small fraction of that. The difference is breeding, not biology: a variant driven to near-fixation in one closed population and near-absence in another will explain a large share of between-breed variance regardless of its molecular magnitude.

## Breed and size are near-synonymous

The confound that governs every canine shape mapping is that breed, skull shape and body size are collinear by construction. Most extreme brachycephalic breeds are also small, so regressing shape on a size covariate removes part of the signal along with the nuisance.

Schoenebeck et al. state the dilemma explicitly. They used log neurocranium centroid size as the size covariate, which removed associations on CFA10 and CFA15 near *HMGA2* and *IGF1* — the canonical body-size loci — and they note that including size in the mixed model may overcorrect precisely because of the brachycephalic-small correlation. Their response was to re-run the scan using only smaller breeds and again with brachycephalic breeds removed, which is the right shape of answer: a stratified analysis that breaks the collinearity within a stratum rather than a covariate that cannot distinguish the two sources.

```python
import numpy as np

def collinearity_diagnostics(size, group_labels):
    """How much of body size is explained by group membership.

    In a canine cohort, group is breed and size is (log) centroid size or body
    mass. When eta_squared approaches 1, a size covariate and a breed effect
    are not separately estimable, and 'adjusting for size' is adjusting for
    breed. The variance inflation factor states the same fact as a penalty on
    the standard error of the size coefficient.
    """
    size = np.asarray(size, dtype=float)
    labels = np.asarray(group_labels)
    grand = size.mean()
    ss_between = sum(
        (size[labels == g].size) * (size[labels == g].mean() - grand) ** 2
        for g in np.unique(labels)
    )
    ss_total = float(((size - grand) ** 2).sum())
    eta2 = ss_between / ss_total
    return {"eta_squared": float(eta2),
            "vif_size_given_group": float(1.0 / max(1.0 - eta2, 1e-12))}

def stratified_shape_scan(shape, genotype, size, group_labels, min_n=20):
    """Per-stratum association of one variant with one shape coordinate.

    Rather than adjusting for size across a cohort where size and group are
    collinear, estimate the genotype effect inside strata within which size
    varies and group structure is reduced. Reporting the per-stratum
    estimates separately, rather than pooling them, keeps visible the case
    where the effect exists in one stratum and not another -- which is what
    distinguishes a shape locus from a size locus.
    """
    shape = np.asarray(shape, dtype=float)
    genotype = np.asarray(genotype, dtype=float)
    size = np.asarray(size, dtype=float)
    labels = np.asarray(group_labels)
    out = {}
    for s in np.unique(labels):
        m = labels == s
        if m.sum() < min_n or np.ptp(genotype[m]) == 0:
            continue
        X = np.column_stack([np.ones(m.sum()), genotype[m], size[m]])
        beta, *_ = np.linalg.lstsq(X, shape[m], rcond=None)
        resid = shape[m] - X @ beta
        dof = m.sum() - X.shape[1]
        sigma2 = float((resid ** 2).sum()) / dof
        cov = sigma2 * np.linalg.pinv(X.T @ X)
        se = float(np.sqrt(cov[1, 1]))
        out[str(s)] = {"n": int(m.sum()), "beta_genotype": float(beta[1]),
                       "se": se, "t": float(beta[1] / se) if se > 0 else np.nan}
    return out
```

The dog's cranial literature is extensive enough that its postcranial counterpart is a useful control on how far the breed-and-size story generalizes. Applying landmark-free Deterministic Atlas Analysis to 743 elements from 213 dogs across 19 breeds — scapula, humerus, radius, ulna, pelvic girdle, femur, tibia, fibula — Roberts et al. found that limb bone shape is strikingly similar across most breeds, that the primary axis of variation across elements is largely allometric, and that once allometry is removed nearly every breed overlaps. Dachshunds are the exception, separating on every element except the pelvic girdle and occupying one to two orders of magnitude more morphospace than any other breed, a disparity the authors could not attribute to body mass, age or recorded pathology. Breed explained 32–40% of shape variance for the elements where it explained most, and integration between element pairs was high and statistically significant for all pairings except pelvic girdle–fibula.

The phenotype-first lesson the authors draw is the one worth carrying forward. The *FGF4* retrogene associated with chondrodysplasia is present in several sampled breeds including beagles, Yorkshire terriers, Jack Russell terriers and French bulldogs, yet only dachshunds and basset hounds show extreme appendicular morphology. A genotype shared across breeds with divergent phenotypes is an argument for quantifying the phenotype before interpreting the architecture, not after. The same dataset also records change over time: a late-1800s museum dachshund sits within the morphospace occupied by other breeds while 1950 specimens sit closer to modern dachshunds, so the trait being mapped in a modern cohort is roughly a century old.

## Limb proportion

Limb-bone proportion in dogs runs through *FGF4* retrogene insertions, which produce the short-legged chondrodysplastic phenotype and whose incomplete correspondence with limb shape is described above. In humans, limb proportion is a classical skeletal trait whose extremes are Mendelian — achondroplasia through activating *FGFR3* variants — and whose normal range is polygenic. The bridge between those regimes is syndrome-informed phenotyping: defining a normal-range trait by its resemblance to a Mendelian phenotype and then mapping it, which has been done for achondroplasia-like facial variation and identified a polygenic background for it in the general population (bioRxiv 10.1101/2023.12.07.570544).

That design is worth stating as a general method, because it addresses the phenotype-definition problem rather than the statistics. Rather than taking a principal component and hoping it is developmentally meaningful, it takes a direction in shape space defined by a known perturbation of a known pathway and asks what common variation moves the population along it. Its assumption — that the normal-range trait and the syndrome share a mechanism rather than merely a shape — is the thing to check, and it is checkable in a model organism (Ch. 533).

## Bone geometry

Skeletal geometry is measurable at biobank scale from DXA, which is cheaper and more widely acquired than MRI. A statistical shape model placing 85 outline points automatically around the proximal left femur, Procrustes-aligned and reduced to 10 hip shape modes explaining 86.3% of variance, was applied across 43,485 participants from UK Biobank (38,175) and Shanghai Changfeng (5,310), identifying 203 independent associations at *P* < 5 × 10⁻⁹ aggregating to 131 independent loci, with SNP heritability of 14–21% for most modes and 6% for one (Faber et al., *Hum. Mol. Genet.* 2024, doi 10.1093/hmg/ddae169).

That study is also the clearest successful application of Mendelian randomization to an anatomical trait, and worth setting against the pessimism of Ch. 531. Using hip fracture as a positive control, two modes showed causal effects: a more obtuse neck-shaft angle (inverse-variance weighted OR 1.27, *P* = 1.79 × 10⁻⁴) and a wider femoral neck (OR 0.74, *P* = 7.60 × 10⁻⁶). For hip osteoarthritis the result was negative in the forward direction and positive in reverse — no causal effect of any mode on osteoarthritis, but evidence that genetic predisposition to osteoarthritis causes a cam-type femoral head to develop. The authors' conclusion that interventions targeting hip shape in older adults to prevent hip osteoarthritis may prove ineffective is the kind of claim anatomical genetics is for, and it depends on the direction being testable, which required an outcome with its own large GWAS.

Bone mineral density is the companion phenotype and the most-powered skeletal trait in human genetics, largely because heel ultrasound was measured in the full UK Biobank cohort rather than the imaging subset. It serves throughout this literature as a negative control for skeletal leakage into other phenotypes: in the cardiac field-of-view study of Ch. 530, heel bone-mineral density enrichment at the learned loci fell from 24.0-fold to 2.3-fold once the representation was corrected (Pandey and Narasimhan, 2026, bioRxiv 10.64898/2026.09.01.26361959).

## What has replicated

The replication picture in craniofacial genetics is better documented than in most of anatomical genetics, because the later study tested the earlier one. Goovaerts et al. replicated their 2,579 lead variants against three independent datasets: 973 (38.6%) at *P* < 0.05 against the White et al. whole-face meta-analysis (*n* = 8,246), 728 (30.0%) against a Zhang et al. East Asian whole-face meta-analysis (*n* = 9,674), and 408 (16.1%) against a cranial vault GWAS (*n* = 4,198); at 5% FDR the counts fall to 652 (25.9%), 425 (17.5%) and 122 (4.8%).

Those are low numbers read as replication rates and reasonable ones read as a power comparison: the replication cohorts are six to twelve times smaller than the discovery cohort, so most non-replication is expected, and the authors report that non-replicating variants still showed strong enrichment of signal in both facial datasets. The East Asian comparison additionally bears on portability — 30.0% nominal replication of effects discovered in a White-British cohort indicates some direction-of-effect transfer across ancestries, which is more than polygenic scores for most complex traits achieve and considerably less than full portability (Ch. 505).

What has replicated at the level of mechanism is narrower than what has replicated at the level of association: a small set of transcription factors with repeated independent signals, the cranial neural crest as the tissue of action, and in the dog two variants with large effects on skull length whose causality rests on expression evidence and a model-organism knockdown rather than on an engineered allele.
