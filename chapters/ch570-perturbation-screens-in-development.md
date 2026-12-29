# Chapter 570 - Perturbation Screens in Development

- [What a developmental screen measures](#what-a-developmental-screen-measures)
- [Perturbing an embryo](#perturbing-an-embryo)
  - [F0 knockouts](#f0-knockouts)
  - [Mosaicism as a property, not a defect](#mosaicism-as-a-property-not-a-defect)
  - [Guide selection and the specificity controls](#guide-selection-and-the-specificity-controls)
  - [Pooled perturbation with single-cell readout](#pooled-perturbation-with-single-cell-readout)
- [The unit of replication](#the-unit-of-replication)
- [Compositional statistics](#compositional-statistics)
  - [The null that must be estimated first](#the-null-that-must-be-estimated-first)
  - [Testing a perturbation](#testing-a-perturbation)
  - [Compositional closure](#compositional-closure)
- [Developmental time as a covariate](#developmental-time-as-a-covariate)
  - [Staging the perturbed](#staging-the-perturbed)
  - [Arrest, delay, and loss](#arrest-delay-and-loss)
  - [Time-resolved designs](#time-resolved-designs)
- [Rare populations](#rare-populations)
- [Screens in organoids](#screens-in-organoids)
- [What a screen establishes](#what-a-screen-establishes)

A perturbation screen in development asks which genes a cell type requires, measured as a change in that type's abundance or state after the gene is removed. It is the causal complement to the descriptive atlas (Ch. 567) and the inferential trajectory (Ch. 569): the atlas says what exists, the trajectory proposes how it arose, and the screen tests whether a candidate regulator is necessary.

The methods are those of pooled CRISPR screening (Ch. 440 for design, Ch. 366 for the functional-genomics machinery) applied under three constraints specific to development. The readout is composition rather than survival. The unit of replication is the embryo rather than the cell. And developmental stage is both a covariate and a thing the perturbation can change.

## What a developmental screen measures

Three readouts are available and they answer different questions.

Abundance — how many cells of each type a perturbed embryo contains — is the primary developmental phenotype, because the characteristic consequence of losing a developmental regulator is that a population fails to form or forms in the wrong proportion.

State — what the cells of a type express when the gene is absent — detects perturbations that change character without changing number, and is the readout for regulators acting within an established type.

Position and morphology detect perturbations that leave composition and state intact while changing arrangement; these require imaging (Ch. 564) or spatial profiling, and are the readout under which many classical morphogenetic phenotypes are the only visible effect.

A screen scored on abundance alone will miss the second and third classes entirely, which is worth stating in any claim that a gene is dispensable.

## Perturbing an embryo

### F0 knockouts

Establishing stable mutant lines for hundreds of genes is not feasible at screen scale. The alternative is to inject CRISPR reagents into the zygote and phenotype the injected generation directly, as F0 knockouts — "crispants" — accepting mosaicism in exchange for throughput.

The design question is whether a crispant is a faithful substitute for a null mutant, and it has been tested rather than assumed. Comparing crispants against stage-matched nulls for *tbx16* and for *tbx16* with *msgn1*, nearly all crispants were indistinguishable from the nulls by gross morphology, showing the same disorganized tail somite formation and enlarged tail bud; at single-cell resolution across 28 individual embryos, both showed the same marked loss of slow and fast muscle and accumulation of mesodermal progenitor cells (Saunders et al., *Nature* 2023).

That is a validation for well-characterized loci with strong phenotypes. It does not license treating crispants as nulls for genes with partial, late or quantitative phenotypes, where mosaicism is more likely to matter.

### Mosaicism as a property, not a defect

A crispant is a mixture of genotypes: cells carrying biallelic frameshifts, cells carrying in-frame indels that may be functional, and unedited cells. The consequence is that a crispant phenotype is attenuated relative to a true null by an unknown factor, so the sign and location of an effect are more trustworthy than its magnitude.

Mosaicism is also usable. Where edited and unedited cells are distinguishable in the readout, the unedited cells within the same embryo are an internal control exposed to identical conditions, which removes between-embryo variation from the comparison. Classical mosaic analysis exploits exactly this, and the same logic recovers cell-autonomy: a gene required cell-autonomously depletes only the edited cells, while a non-autonomous requirement depletes both.

### Guide selection and the specificity controls

Two failure modes dominate and both are addressed before the screen. Insufficient editing produces a false negative; non-specific toxicity produces a phenotype attributable to the injection rather than the gene, and because dying cells are lost from the readout, toxicity mimics the depletion a screen is looking for.

The protocol that handles both designs several guides per gene, verifies editing efficiency at the target by a sequencing-based assay, and then selects guides on their ability to produce the expected phenotype *without* inducing non-specific cell death (Saunders et al., *Nature* 2023). Injection controls carry the same reagents without a targeting guide and quantify the baseline that selection is against — in that study, 159 of 98 total conditions were injection controls against 645 perturbation samples (Saunders et al., *Nature* 2023).

### Pooled perturbation with single-cell readout

Perturbing many genes requires either many separate embryo batches or a pooled design, and pooling requires that each cell's perturbation be readable in the same assay as its transcriptome. In cell culture this is done by capturing the guide barcode. In embryos, where injection is per-embryo rather than per-cell, the equivalent is to perturb each embryo singly and multiplex the embryos: hashing with sample-specific oligonucleotides lets hundreds of individually perturbed embryos be processed in one preparation, with every cell assignable back to its embryo and therefore to its perturbation.

The scale this reaches is substantial. One such screen profiled 804 uniquely barcoded embryos across 98 conditions and sequenced 2.7 million cells from a single experiment, within an atlas of 1,812 individually resolved embryos spanning 19 time points, 23 genetic perturbations and 3.2 million cells in total (Saunders et al., *Nature* 2023).

## The unit of replication

The statistical error that most often invalidates a developmental screen is treating cells as independent replicates. They are not: cells within an embryo share a genotype, a stage, a dissection and a dissociation, so the effective sample size is the number of embryos, not the number of cells.

The consequence is severe because cell counts are large. Testing a depletion with cells as the unit yields extremely small p-values from a single embryo, and the test is then measuring the difference between two animals.

Replication must therefore be designed in at the embryo level, which is what individual barcoding exists to deliver: the screen above collected eight embryos per condition at an average of three of five time points, with eight or more embryos per condition throughout (Saunders et al., *Nature* 2023).

## Compositional statistics

### The null that must be estimated first

A depletion is only interpretable against normal variation in that cell type's abundance, and cell types differ in how variable they are. Estimating this requires individually resolved wild-type embryos (Ch. 567).

The structure of the estimate is a mean–variance relationship borrowed from count-based sequencing analysis: abundance variance is modelled as a function of mean abundance, and types are tested for variance in excess of the model. Fitting a generalized linear model with a gamma-distributed response to cell-type count mean against variance, most types varied in line with expectation for count data, while specific ones did not — the enveloping layer, mesodermal progenitors and notochord at 20 hpf, and neural progenitors, optic cup, notochord and head mesenchyme at 36 hpf, all at *P* < 0.05 — and a beta-binomial model of the variance with significance testing of observed against expected gave the corresponding result (Saunders et al., *Nature* 2023).

These estimates are what perturbation effects are then scored against (Saunders et al., *Nature* 2023). A type with excess baseline variance requires a correspondingly larger effect, or more embryos, to call.

### Testing a perturbation

With the embryo as the unit and counts as the measurement, the natural model is a count regression per cell type with an offset for total cells recovered.

```python
import numpy as np
import statsmodels.api as sm

def test_abundance_shift(counts, totals, is_perturbed, stage, alpha=None):
    """Negative-binomial test for a change in one cell type's abundance.

    counts:       (n_embryos,) count of the cell type per embryo.
    totals:       (n_embryos,) total cells recovered per embryo (offset).
    is_perturbed: (n_embryos,) 0/1 condition indicator.
    stage:        (n_embryos,) categorical stage code, included as a covariate.
    alpha:        dispersion; if None it is estimated by a preliminary Poisson fit.
    Returns the log fold change and its two-sided p-value.
    """
    counts = np.asarray(counts, dtype=float)
    stages = np.unique(stage)
    X = [np.ones_like(counts), np.asarray(is_perturbed, dtype=float)]
    for s in stages[1:]:                      # first stage is the reference level
        X.append((np.asarray(stage) == s).astype(float))
    X = np.column_stack(X)
    offset = np.log(np.asarray(totals, dtype=float))

    if alpha is None:
        pois = sm.GLM(counts, X, family=sm.families.Poisson(), offset=offset).fit()
        mu = pois.fittedvalues
        resid = ((counts - mu) ** 2 - mu) / np.clip(mu, 1e-9, None)
        alpha = max(float(np.mean(resid / np.clip(mu, 1e-9, None))), 1e-6)

    fit = sm.GLM(counts, X,
                 family=sm.families.NegativeBinomial(alpha=alpha),
                 offset=offset).fit()
    return float(fit.params[1]), float(fit.pvalues[1])
```

Three features are not optional. The offset makes the test about proportion rather than about how many cells each embryo yielded. The stage covariate absorbs the dominant source of abundance variation. And overdispersion must be estimated rather than assumed, because a Poisson fit to embryo-level counts understates variance and produces confident false positives.

### Compositional closure

Proportions sum to one, so a genuine expansion of one population depletes every other proportionally. A per-type test run independently on proportions will therefore report many types as changed when one has changed.

Three handlings are standard. Testing counts with a total-cell offset, as above, partially sidesteps it but is still affected when the total itself shifts. Reference-based normalization assumes a set of types is unaffected and measures others against it, which is only as good as that assumption. Explicit compositional models place a distribution over the whole simplex and test the vector jointly, which is the principled option and the hardest to interpret per type. Whichever is used, reporting the direction and magnitude for every type rather than only the significant ones lets a reader see whether a single large change is driving the rest.

## Developmental time as a covariate

### Staging the perturbed

A perturbation can delay development, in which case a perturbed embryo collected at a fixed chronological age is compared against a wild type at a later developmental stage. Every abundance difference then reflects stage as well as genotype, and the analysis reports a developmental delay as a long list of compositional changes.

The fix is to stage perturbed embryos by their own morphology or molecular profile rather than by collection time (Ch. 568), and to report the inferred stage alongside the compositional result. A perturbation that shifts inferred stage is reporting its principal phenotype through that shift.

### Arrest, delay, and loss

Three distinct outcomes present similarly in a compositional readout and must be separated, because they have opposite interpretations.

A delay means the population will form, later. An arrest means development stopped at a point, so late types are absent and the types present are those of an earlier stage. A specific loss means one population failed while the rest proceeded on schedule. Only the third supports a claim that the gene is required for that cell type.

Distinguishing them requires more than one time point, which is the strongest argument for time-resolved designs.

### Time-resolved designs

Collecting each perturbation at several stages converts the readout from a snapshot into a trajectory of composition, which separates the three outcomes above and locates when a requirement becomes evident. The screen above collected each perturbation at an average of three of five stages — 18, 24, 36, 48 and 72 hpf — chosen to overlap the reference atlas so that perturbed composition could be compared against a stage-matched wild-type baseline rather than a pooled one (Saunders et al., *Nature* 2023).

Overlap with the reference is the design feature that makes the comparison possible. A screen sampled at stages the reference does not cover must interpolate its own baseline.

## Rare populations

Developmental screens often concern small populations, and detecting a change in a type comprising a fraction of a percent of the embryo requires enough cells per embryo that the count is not dominated by sampling noise.

The requirement is met by depth and replication rather than by enrichment, since sorting changes recovery and so changes the composition being measured. Where it is met, rare types are tractable: the screen above resolved developmental trajectories and genetic dependencies in cranial ganglia neurons, a population comprising less than 1% of the embryo (Saunders et al., *Nature* 2023).

A useful second result from the same work shows what time-resolved individual profiling adds beyond dependency mapping: profiling individual mutants across time identified a group of brachyury-independent cells with transcriptomes strikingly similar to notochord sheath cells, which generated a hypothesis about early skull origins (Saunders et al., *Nature* 2023). The finding is a population that persists where it was expected to be absent, which a single-stage pooled design would not have surfaced.

## Screens in organoids

Organoids and gastruloids (Ch. 578) permit cell-level pooled perturbation with guide capture, which embryos do not, and they scale to larger libraries at lower cost. Two differences constrain interpretation.

Inter-organoid heterogeneity is large and must be estimated for organoids exactly as inter-embryo variability is for embryos; without that baseline, a compositional difference between organoid batches is uninterpretable. And the structure being perturbed is a partial model: a cell type that forms in an organoid may do so by a different route than in vivo, so a requirement measured there is a requirement in that system.

The practical division of labour is to screen broadly in organoids and test the resulting candidates in embryos, with the organoid result treated as a hypothesis about the embryo rather than a measurement of it.

## What a screen establishes

A well-designed developmental screen establishes that removing a gene changes the abundance or state of a population, at a stage, in that species, under those conditions, with the embryo as the unit of replication and against a measured baseline of normal variation.

It does not establish where the gene acts, which requires mosaic or tissue-restricted perturbation; nor what the gene does, which requires the regulatory analysis of Ch. 571; nor that the population's absence is the cause of the morphological phenotype, which requires that the two be separated experimentally.

The most common overreach is the inference from depletion to requirement in a lineage. A population can be absent because it was never specified, because it was specified and died, because it differentiated into something else, or because it failed to be recovered. Lineage measurement (Ch. 566) and time-resolved sampling discriminate these; composition at one stage does not.
