# Chapter 560 - Livestock and Aquaculture Genomics

- [Breeding programmes as engineering systems](#breeding-programmes-as-engineering-systems)
- [What genomic selection changed in animal breeding](#what-genomic-selection-changed-in-animal-breeding)
  - [Single-step evaluation](#single-step-evaluation)
  - [Where machine learning helps](#where-machine-learning-helps)
- [Crossbreeding and non-additive effects](#crossbreeding-and-non-additive-effects)
- [Genotype-by-environment interaction](#genotype-by-environment-interaction)
- [Aquaculture: what differs](#aquaculture-what-differs)
- [Managing diversity and inbreeding](#managing-diversity-and-inbreeding)
- [Genome editing in food animals](#genome-editing-in-food-animals)
  - [The regulatory record](#the-regulatory-record)
- [What limits accuracy](#what-limits-accuracy)

Animal breeding is the oldest applied quantitative genetics and the largest ongoing genetic engineering programme by volume. Its distinguishing feature is that selection decisions are made on predicted breeding values in populations of hundreds of thousands of genotyped animals, under economic objectives, with the outcome realized over decades of cumulative genetic change. The prediction methods — relationship matrices, genomic best linear unbiased prediction, the Bayesian alphabet, kernel formulations, and the repeated finding that penalized linear models match or exceed deep learning for most traits — are developed in Part XIII (Ch. 109 to Ch. 115) and are not restated here. This chapter covers what is specific to animal programmes: their population structure, the traits they must predict, crossbreeding, aquaculture's distinctive constraints, and editing as an addition to selection rather than a replacement for it.

## Breeding programmes as engineering systems

A breeding programme is a closed loop: measure phenotypes, estimate breeding values, select parents, mate them, measure the next generation. Its output is the rate of genetic gain per year, which the breeder's equation decomposes into selection intensity, accuracy of selection, additive genetic standard deviation and generation interval. Everything a breeding technology can do acts on one of those four terms, and the dominant historical effect of genomic selection in livestock has been on the last two: it permits accurate selection of young animals before they have progeny or even phenotypes, collapsing the generation interval.

Several features distinguish animal from plant programmes.

- **Few offspring per mating.** A dairy bull can have very many progeny through artificial insemination, but a cow produces roughly one calf a year. Selection intensity is therefore highly asymmetric between sexes, and the male path dominates genetic change.
- **Sex-limited and late-expressed traits.** Milk yield, litter size and egg production cannot be measured on the selection candidate's own sex; longevity and disease resistance cannot be measured before selection would ideally occur. These traits drove the historical reliance on progeny testing, and they are where genomic prediction's benefit is largest.
- **Destructive and expensive phenotypes.** Carcass composition, meat quality and feed intake are measured on slaughtered or individually housed animals, so reference populations for them are small and expensive relative to production traits.
- **Continuous evaluation at scale.** National genetic evaluations are re-run on accumulating data, with genotyped and ungenotyped animals mixed and pedigrees spanning decades, which is a computational problem of a different character from a one-off research analysis.

## What genomic selection changed in animal breeding

### Single-step evaluation

The practical problem in livestock is that only part of the population is genotyped, while phenotypes and pedigree exist for far more animals. Single-step GBLUP solves this by combining the pedigree relationship matrix with the genomic relationship matrix into one matrix covering all animals, so genotyped and ungenotyped animals are evaluated together with no separate blending step.

```python
import numpy as np


def genomic_relationship(M, p=None):
    """VanRaden method 1 genomic relationship matrix.

    M: (n_animals, n_markers) genotypes coded 0/1/2.
    p: (n_markers,) reference allele frequencies. Using the current population's
    frequencies defines relationships relative to that population, which makes
    G and the pedigree matrix A refer to different base populations - the
    discrepancy that single-step blending below exists to reconcile.
    """
    p = M.mean(axis=0) / 2.0 if p is None else np.asarray(p)
    Z = M - 2.0 * p
    scale = 2.0 * np.sum(p * (1.0 - p))
    return (Z @ Z.T) / scale


def blend_G(G, A22, w: float = 0.05, alpha: float = 0.95, beta: float = 0.05):
    """Make G invertible and put it on the pedigree's scale.

    Two corrections, both necessary in practice and both arbitrary in degree:
    - A weight w on A22 regularizes G, which is singular whenever animals are
      genotyped identically or markers are fewer than animals.
    - Tuning alpha and beta so that the mean diagonal and mean off-diagonal of
      the blended matrix match those of A22 compensates for the base-population
      mismatch. Skipping this step biases the evaluation of genotyped animals
      relative to ungenotyped ones, which shows up as a trend in prediction bias
      rather than as a loss of accuracy.
    """
    Gw = (1.0 - w) * G + w * A22
    return alpha * Gw + beta * np.ones_like(Gw)


def h_inverse(A_inv, A22, G, genotyped_idx, n_total, w=0.05, tau=1.0, omega=1.0):
    """Single-step H-inverse: A-inverse plus a correction on genotyped animals.

    H^-1 = A^-1 + [[0, 0], [0, tau*G^-1 - omega*A22^-1]]

    tau and omega scale the genomic and pedigree contributions; both are 1 in the
    original derivation and are tuned in production evaluations to remove
    inflation of genomic breeding values. The whole matrix is never formed in a
    national evaluation - only its action on a vector inside a preconditioned
    conjugate-gradient solve - but the block structure is what the solver uses.
    """
    Gb = blend_G(G, A22, w=w)
    corr = tau * np.linalg.inv(Gb) - omega * np.linalg.inv(A22)
    H_inv = np.array(A_inv, dtype=float, copy=True)
    ix = np.ix_(genotyped_idx, genotyped_idx)
    H_inv[ix] += corr
    return H_inv


def mme_solve(X, Z, y, H_inv, lam):
    """Henderson's mixed model equations for fixed effects b and breeding values u.

    lam is the variance ratio sigma_e^2 / sigma_u^2. Solving the equations
    directly, rather than inverting the phenotypic covariance, is what makes
    evaluation of millions of animals feasible, because the coefficient matrix
    is sparse wherever the pedigree is.
    """
    C = np.block([[X.T @ X, X.T @ Z],
                  [Z.T @ X, Z.T @ Z + H_inv * lam]])
    rhs = np.concatenate([X.T @ y, Z.T @ y])
    sol = np.linalg.solve(C, rhs)
    n_fixed = X.shape[1]
    return sol[:n_fixed], sol[n_fixed:]
```

Accuracy of genomic prediction in livestock is governed by the effective population size, the size and relatedness of the reference population, and trait heritability, not by the modelling algorithm. The practical consequences are that accuracy decays as the selection candidates become less related to the reference population, so reference populations require continual refreshing; that accuracy is poor for numerically small breeds because reference populations cannot be assembled; and that multi-breed reference populations help far less than their combined size suggests, because marker-QTL linkage phase is not consistent across breeds.

### Where machine learning helps

The repeated finding across livestock traits is that penalized linear models are hard to beat, which follows from an additive architecture with many small effects. Where machine learning does win, the reason is usually identifiable: a trait with a few large-effect loci, non-additive structure, or a binary phenotype.

Genomic selection for dermo resistance in the eastern oyster is a well-documented example with all three features. Across three successive generations — 2,423 oysters genotyped on a 66K array, reduced by quality control to 2,357 individuals and 39,923 markers at a minor allele frequency threshold of 0.05, with 53% surviving laboratory challenge — nine models were compared, six conventional and three machine-learning. Gradient boosting had the highest correlation accuracy in every training scenario, exceeding the next best model by at least 10.5%, and reached 0.410 once 31 GWAS-identified markers were added at a 0.005 frequency threshold, against a previous best of 0.274 from a single-generation GBLUP model (Sun et al., bioRxiv preprint 10.64898/2026.09.08.750100).

Three details of that result generalize better than the headline.

**Pooling generations is not automatically better.** At the 0.05 frequency threshold, most conventional models were *less* accurate trained on all three generations than on the most recent generation alone, which the authors attribute to heterogeneity between generations; only gradient boosting and BayesB improved.

**Rare variants carried much of the signal.** Lowering the frequency threshold from 0.05 to 0.01 added 8,220 markers and raised accuracy for every model but one, by between 5.2% and 34.6%. Further lowering to 0.005 gave little more.

**Hyperparameter tuning was not optional.** All three machine-learning models improved by 8.5% to 25.1% under Bayesian optimization relative to library defaults — which is the size of the effect frequently reported as a difference *between* model classes in comparisons that tune one side and not the other.

A caution attaches to the same study: after the GWAS-selected markers were added, pairwise correlations between the models' predicted breeding values fell as low as 0.39. Models with similar accuracy were ranking animals differently, so the choice of model is a choice of which animals get selected, not only of how accurate the ranking is. The authors note that field evaluation of the genomically selected progeny is still in progress, which is the step that determines whether laboratory-challenge accuracy translates.

## Crossbreeding and non-additive effects

Commercial pig and poultry production is structured as crossbreeding: purebred nucleus lines are selected, and the animals sold are crosses. This makes the selection objective crossbred performance while the selection candidates are purebred, and the genetic correlation between the two is often well below one, so purebred selection does not deliver the expected crossbred gain. The standard responses are to include crossbred phenotypes in the reference population, and to use breed-specific marker effects where the lines are divergent enough that linkage phase differs.

Heterosis itself is the non-additive part. Dominance contributes directly to crossbred merit and not to purebred breeding values, so programmes that estimate only additive effects systematically under-exploit it. Dominance and epistatic terms can be included by adding the corresponding relationship matrices, at the cost of estimating more variance components from the same data, and the gain is consistently modest for production traits and larger for fitness-related ones — a pattern consistent with directional dominance for traits under long-term natural selection.

## Genotype-by-environment interaction

Animals are selected in nucleus environments and produce in commercial ones, which differ in climate, nutrition, housing and pathogen exposure. Where the genetic correlation between performance in two environments is below about 0.8, the trait is treated as two traits.

The reaction-norm model handles continuous environmental gradients by regressing an animal's performance on an environmental descriptor, with intercept and slope as correlated random effects. The descriptor is the modelling decision that matters: a herd-year mean captures everything about the environment including management, while a measured covariate such as a temperature-humidity index identifies a specific mechanism and therefore supports extrapolation to environments that have not been sampled.

```python
import numpy as np


def reaction_norm_design(animal_idx, env_value, n_animals, center=True):
    """Random regression design for intercept and slope per animal.

    env_value: continuous environmental descriptor per record, e.g. a
    temperature-humidity index at the test date. Centring it makes the intercept
    interpretable as performance at the mean environment and decorrelates the
    intercept and slope estimates; without centring, the estimated genetic
    correlation between level and slope is an artefact of the origin.
    """
    e = np.asarray(env_value, dtype=float)
    if center:
        e = e - e.mean()
    n = e.size
    Z0 = np.zeros((n, n_animals))
    Z1 = np.zeros((n, n_animals))
    Z0[np.arange(n), animal_idx] = 1.0
    Z1[np.arange(n), animal_idx] = e
    return np.hstack([Z0, Z1]), e


def reaction_norm_kronecker(A, G0):
    """Covariance of stacked (intercept, slope) effects: G0 kron A.

    G0 is the 2x2 genetic covariance between intercept and slope. A negative
    off-diagonal is the signature of a trade-off in which animals that perform
    best in good environments lose most in poor ones - the usual finding for
    high-production dairy genetics under heat stress, and the quantitative
    statement of why selection in a controlled nucleus can degrade commercial
    performance.
    """
    return np.kron(G0, A)


def predicted_performance(u_int, u_slope, env_value, env_mean):
    """Breeding value at a specified environment.

    Ranking animals at the environment where they will actually produce, rather
    than at the nucleus environment, is the entire point of fitting the model;
    reporting only the intercept reproduces the problem it was fitted to solve.
    """
    return u_int + u_slope * (np.asarray(env_value) - env_mean)
```

## Aquaculture: what differs

Aquaculture breeding programmes are younger than livestock ones — most began within the last few decades, so cumulative gain is smaller and the remaining additive variance larger — and they operate under different biological constraints.

**Fecundity is enormous.** A single female fish or shellfish produces thousands to millions of offspring, so selection intensity can be far higher than in mammals, and full-sibling family sizes are large enough to make family-based designs efficient.

**Individual identity is expensive.** Juveniles cannot be tagged, so families are reared separately until taggable size, which confounds family with tank environment, or are reared communally and assigned to families by genotype. Parentage assignment from markers is the standard solution and removes the common-environment confound entirely.

**Key traits are destructive or non-individual.** Disease resistance is measured by challenge test, which kills the challenged animals, so the candidates themselves cannot be phenotyped; fillet quality is likewise terminal. Programmes therefore rely on sibling testing, where the candidate's breeding value is predicted from relatives' phenotypes. Genomic prediction improves on pedigree-based sibling testing specifically because it captures within-family Mendelian sampling, which pedigree relationships cannot: all full siblings have the same pedigree-predicted value.

**Architecture varies sharply between resistance traits.** Some disease resistances are near-monogenic, which makes marker-assisted selection highly effective; others, such as the oyster dermo resistance above, are polygenic with a contribution from rare variants. The appropriate method follows from the architecture, which has to be established per species and per pathogen.

**Multiple species and shallow domestication.** Aquaculture spans finfish, molluscs and crustaceans with different genome sizes, ploidy histories and reproductive biology, and many farmed populations are only a few generations from wild. High genetic load in some molluscs is directly relevant: deleterious recessive variants at low frequency contribute to mortality, which is a mechanistic reading of why rare variants improved prediction in the oyster study.

## Managing diversity and inbreeding

Selection on accurate breeding values co-selects relatives, because accuracy comes partly from relatedness, so genomic selection increases the rate of inbreeding per unit of gain unless it is constrained. The accumulated consequences in intensively selected populations — inbreeding depression on fitness traits, and recessive lethal haplotypes segregating at appreciable frequency — are observable in dairy cattle and are why diversity management is a routine part of evaluation rather than an afterthought.

Optimal contribution selection formalizes the trade-off: maximize the expected genetic merit of the next generation subject to a constraint on its average relationship.

```python
import numpy as np
from scipy.optimize import minimize


def optimal_contributions(ebv, A, max_rel, max_contrib=0.1, sex=None):
    """Maximize merit subject to a ceiling on mean coancestry.

    ebv: (n,) estimated breeding values of candidates.
    A: (n, n) relationship matrix among candidates; use the genomic matrix,
       because pedigree relationships ignore the Mendelian sampling that
       genomic selection acts on and therefore understate the realized
       relationship between co-selected animals.
    max_rel: ceiling on c' A c / 2, the expected inbreeding of the progeny.
    sex: optional array of 0/1; contributions are constrained to sum to 0.5
       within each sex, as required when the two sexes contribute equally.

    Constraining relationship rather than counting ancestors is what makes this
    work on genomic data: two animals can be near-identical genomically while
    being distant in the pedigree.
    """
    n = ebv.size
    c0 = np.full(n, 1.0 / n)
    cons = [{"type": "ineq", "fun": lambda c: max_rel - 0.5 * c @ A @ c,
             "jac": lambda c: -(A @ c)}]
    if sex is None:
        cons.append({"type": "eq", "fun": lambda c: c.sum() - 1.0,
                     "jac": lambda c: np.ones(n)})
    else:
        for s in (0, 1):
            m = (np.asarray(sex) == s).astype(float)
            cons.append({"type": "eq", "fun": lambda c, m=m: c @ m - 0.5,
                         "jac": lambda c, m=m: m})
    res = minimize(lambda c: -(c @ ebv), c0, jac=lambda c: -ebv,
                   constraints=cons, bounds=[(0.0, max_contrib)] * n,
                   method="SLSQP", options={"maxiter": 500, "ftol": 1e-10})
    c = np.clip(res.x, 0.0, None)
    return {"contributions": c / c.sum(), "merit": float(c @ ebv),
            "progeny_relationship": float(0.5 * c @ A @ c), "ok": bool(res.success)}
```

Mate allocation adds a further step: given selected parents and their contributions, specific matings can be chosen to avoid pairing carriers of the same recessive lethal haplotype, which is a constraint satisfaction problem on top of the contributions.

## Genome editing in food animals

Editing addresses what selection cannot: a variant absent from the population, or present only in a breed whose other characteristics are commercially unacceptable. The targets pursued commercially fall into three groups.

**Disease resistance.** The clearest case is resistance to porcine reproductive and respiratory syndrome virus. Macrophages from pigs edited to lack the fifth scavenger receptor cysteine-rich domain of CD163 are fully resistant to both viral genotypes while retaining the receptor's other biological functions (Burkard et al., *PLoS Pathogens* 2017), and resistance was subsequently demonstrated in the animals. The engineering argument is strong: the edit removes a specific virus-binding domain rather than the whole receptor, and the trait is unreachable by selection because no resistant allele segregates.

**Welfare and management traits.** Polledness in dairy cattle removes the need for dehorning; the *PRLR* slick-coat allele shortens the hair coat and is associated with heat tolerance; sex determination edits avoid the culling of male layer chicks.

**Product composition.** Removal of alpha-gal sugars in pigs addresses alpha-gal syndrome in consumers and, separately, is foundational for xenotransplantation.

In all three, the edit is introduced into elite germplasm and then disseminated by conventional breeding, so editing is an input to a breeding programme rather than a substitute for one. That matters practically: the edited founder's genetic merit for every other trait is the merit of the animal it was made from, and introgressing an edit into other lines re-incurs the linkage drag that editing was supposed to avoid unless the edit is made directly in each line.

### The regulatory record

Regulatory treatment is the dominant practical constraint and differs by jurisdiction. In the United States, intentional genomic alterations in animals are regulated by the FDA's Center for Veterinary Medicine under the new animal drug provisions, which is the source of both the review burden and the approvals to date.

- **AquAdvantage salmon**, carrying a growth-hormone construct, was approved in 2017 through a full new animal drug application; sales began in June 2021.
- **GalSafe pigs**, engineered not to produce alpha-gal sugars, were approved in 2020, also through a full application.
- **PRLR-SLICK cattle** were cleared on 7 March 2022 by a different route: the agency exercised enforcement discretion and issued a low-risk determination rather than requiring a full application, on the reasoning that conventional breeding had already produced slick-coated cattle. A low-risk determination does not require an environmental review (National Agricultural Law Center summary of the FDA announcement).
- **PRRS-resistant pigs.** The FDA approved the gene edit used in PIC's PRRS-resistant pig on 30 April 2025. The company's own announcement states that Colombia and Brazil have issued positive determinations treating the pigs as conventional, that it is pursuing further national approvals before sales, and — the point most often lost in coverage — that "FDA approval does not automatically trigger commercialization in the U.S." (PIC, 30 April 2025).

Two generalizations are safe from this record. The route taken depends on whether an equivalent animal could have been produced by conventional breeding, which makes the regulatory question partly a question about the edit's novelty rather than its risk. And approval in one jurisdiction does not create a market: for an internationally traded commodity, the binding constraint is approval in the importing countries, and that is why approved products have reached consumers slowly or not at all.

## What limits accuracy

Four limits recur across species and traits, and none is addressed by changing the prediction model.

**Phenotype quality.** Prediction accuracy is bounded above by the repeatability of the measurement. Where the phenotype is a subjective score or a single observation on a noisy trait, no amount of genotyping recovers the lost information (Ch. 113).

**Reference population relatedness.** Accuracy falls as candidates diverge from the reference. This is the reason genomic selection works well in Holstein cattle and poorly in numerically small or structured populations, and it bounds cross-breed and cross-species transfer (Ch. 115).

**Trait architecture.** Accuracy is capped by heritability and by the extent to which markers capture the causal variation. For a trait with a long tail of rare causal variants, common-variant arrays miss much of it, which is the general form of the oyster result.

**Validation design.** Cross-validation within a reference population overstates the accuracy achievable on the next generation, because relatedness between folds is higher than between generations. Forward prediction on a later cohort is the only validation that estimates what the programme will actually achieve, and it is the one that takes a generation to produce.
