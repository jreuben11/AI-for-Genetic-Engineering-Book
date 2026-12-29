# Chapter 539 - Inverse Problems from Genotype to Form

- [What the programme requires](#what-the-programme-requires)
- [The forward model and its parameters](#the-forward-model-and-its-parameters)
- [Fitting a developmental simulator](#fitting-a-developmental-simulator)
- [Non-identifiability under a single objective](#non-identifiability-under-a-single-objective)
- [Inferring the rule, not only the parameter](#inferring-the-rule-not-only-the-parameter)
- [Compensation between geometry and parameters](#compensation-between-geometry-and-parameters)
- [Variance decomposition and what it resolves](#variance-decomposition-and-what-it-resolves)
- [Effect sizes against measurement error](#effect-sizes-against-measurement-error)
- [The geometry of the genotype-phenotype map](#the-geometry-of-the-genotype-phenotype-map)
- [Uncertainty over reachable forms](#uncertainty-over-reachable-forms)
- [What a validated morphological design would require](#what-a-validated-morphological-design-would-require)
- [What is not currently possible](#what-is-not-currently-possible)

## What the programme requires

The computer-aided design of organisms set out in Ch. 510 requires, for anatomy, a map from genotype to form that can be run backwards: given a target shape, name the genetic changes that produce it, with a stated uncertainty and a stated tolerance. Each earlier chapter of this track supplies one component — a representation of shape (Ch. 515, Ch. 518), a measurement pipeline and its error (Ch. 527, Ch. 529), population-scale phenotypes (Ch. 530), association statistics (Ch. 531, Ch. 532), developmental sources of variation (Ch. 535), a learned prior over anatomy (Ch. 536) and a mechanical evaluator (Ch. 537, Ch. 538). This chapter asks what the assembled chain can and cannot deliver, and the answer is more restrictive than the components individually suggest.

Four questions decide it. Is the forward model from parameters to form identifiable from the data one can collect? Can the variance in a shape be partitioned into genetic, environmental and developmental-noise contributions, and at what resolution? Given measurement error, what effect size is detectable at all? And is the target form reachable from any genotype the organism can occupy?

## The forward model and its parameters

A forward model turns parameters into a shape. There are three available kinds, and they identify different things. A mechanistic developmental simulator (Ch. 288) has parameters with biological referents — a binding threshold, a diffusion constant, a differentiation rule — and running it backwards infers those referents. A statistical model of shape variation (Ch. 520, Ch. 536) has parameters that are axes in a shape space, and running it backwards infers a position rather than a mechanism. A growth or remodelling law (Ch. 538) has parameters with mechanical referents and a reachability condition built in.

Only the first supports the design claim in its strong form, because only its parameters correspond to anything a genetic change could alter. The cost is that mechanistic models of development are high-dimensional, stochastic and spatially resolved, and the data available to constrain them is rarely granular enough: in developmental biology, faithful mechanistic descriptions require spatial-stochastic models with many parameters while quantitative empirical data lack the necessary granularity, which is why parameterization becomes the hardest step in building such a model (Ramirez-Sierra and Sokolowski, arXiv:2407.10938).

## Fitting a developmental simulator

Likelihood-free inference is the available tool, since the likelihood of a spatial-stochastic simulator is intractable. Ramirez-Sierra and Sokolowski compare a deep-learning workflow built on sequential neural posterior estimation against classical simulated annealing, on two complementary models of inner cell mass lineage differentiation in the blastocyst-stage mouse embryo, at equal computational budget — four rounds of 100,000 simulations each, with two independent complete runs of each workflow.

The verdicts are specific. On a four-parameter toy model stripped of cell–cell communication, the classical method held a small accuracy edge while precision was identical. On the biologically relevant model both workflows found parameter sets that recapitulated the target cell-fate proportions, but their inferred parameter sets and posteriors differed perceptibly — including between two runs of the same workflow. Agreement was strong among three of the four runs for the primary core gene-regulatory interaction parameters and weak for the secondary ones, which the authors read as compensation among parameters: distinct exploitable strategies reach the same target behaviour. In one case the relationship between two thresholds that intuitively must move together, the activation and repression half-saturation constants of the same promoter, reversed between runs.

The advantage of the neural workflow is not accuracy but the posterior itself. The classical run retained roughly 50,000 of a million samples per run consistent with high optimality scores, which cannot characterize a high-dimensional parameter space, while the trained network acts as a surrogate for the simulator and supplies effectively unlimited posterior samples — from which conditional parameter correlations can be read off without further simulation. That is what reveals the compensation mechanisms, and compensation is the finding that matters here: a posterior with several widely separated modes, all reproducing the data, is not a design specification.

## Non-identifiability under a single objective

The sharpest result on identifiability comes from pattern rather than from shape. Liu and Volkening infer parameters in an agent-based model of zebrafish skin patterns, quantifying each simulated pattern by persistent homology — computing persistence landscapes for a chosen cell type at a chosen time and taking the Euclidean distance between discretized mean landscapes as the fit statistic, over five stochastic replicates per parameter proposal (arXiv:2605.18685). Each combination of experiment, time, cell type and topological dimension defines one objective, and the four phenotypes available are wild type and three mutants, each lacking one pigment-cell population.

Their finding is that single objectives — one phenotype at the final simulation time — are insufficient to achieve practical identifiability, while combining a few objectives allows the parameters to be inferred accurately. Judged against one phenotype at one time, distinct parameter values produce indistinguishable patterns; judged against several conditions simultaneously, the posterior concentrates. The same structure appeared in the mouse embryo work, where a relationship between two parameters reversed between runs that each matched the target, and in the inverse-biomechanics setting of Ch. 537, where loading diversity was more influential than loading magnitude and additional observed configurations improved the constraint even in the same loading direction. The general statement is that identifiability is a property of the observation set rather than of the model, and that the observation set has to span conditions, not merely accumulate samples within one.

This is also the methodological bridge to the data of Ch. 533. A model-organism phenotyping programme that measures one genotype under one condition cannot constrain a developmental model however many animals it measures, which is an argument for the perturbation panels and multi-stage designs those pipelines already run, and against treating a single deep phenotype as the goal.

## Inferring the rule, not only the parameter

Where the model structure itself is unknown, the bottleneck question is not what the parameter values are but what the interaction rules are: which cell types communicate with which, at what range. Liu and Volkening reframe parameter inference as rule inference by introducing extended prior distributions whose extreme values switch signalling mechanisms off, and search across more than 80 candidate agent-based rules to identify an alternative, simpler model consistent with the same data. The method's cost is stated plainly: simulating the model once and computing the topological summaries across cell types, times and dimensions takes roughly five minutes on a desktop, which bounds how many proposals the pipeline can afford and is why the approach augments real simulations with pseudo-simulations drawn from a statistical surrogate.

That a simpler model fits the same data as the published one is the result to carry forward. It is the same observation as the compensation among parameters, one level up: the data underdetermine the mechanism, and a design derived from one mechanism is not supported by data that an alternative mechanism explains equally well.

## Compensation between geometry and parameters

The inverse problems of Ch. 537 exhibit the same failure in a continuum setting, and there the structure of the compensation is explicit: when only loaded configurations are observed, an error in the reconstructed unloaded geometry can partially compensate an error in the material parameters. Geometry and constitutive law trade against each other because the observable depends on both only through their combination in the equilibrium equations.

The anatomical version of this is that genotype, environment and the developmental trajectory all enter a measured form through the same channel, so an observation of the form alone cannot apportion them. Separating them requires either observations that break the degeneracy — the stage-resolved sampling that Ch. 535 argues for, or the perturbation panels above — or structural constraints imposed on the model. The latter is what the heterogeneous examples of Ch. 537 supply by assuming the material regions are known from segmentation, and it works there only because the segmentation is independent evidence.

## Variance decomposition and what it resolves

Before any inference about mechanism, there is the prior question of how much of the variance in a form is even attributable to genotype. Ch. 530 and Ch. 531 give the population answers: SNP heritabilities of anatomical measures running from 0.01 to 0.41 across brain phenotypes, 22.1% to 27.5% across craniofacial segments, and polygenic scores for subcortical shape explaining 1.2–5.6% of the variance in the corresponding embedding dimensions. Ch. 535 adds that developmental noise is a third term alongside genotype and environment, and that it is substantial — in the gecko pattern study the genotype-plus-environment component exceeded it, but the phenotype clouds generated by noise alone did not all overlap.

Whether the three can be separated at all is a question about the design, not about the sample size. The following demonstrates the distinction between a model that is imprecise and one that is structurally non-identifiable.

```python
import numpy as np

def simulate(n_fam, n_ind, n_side, n_rep, vg, ve, vd, vm, rng):
    """Shape measurements under a nested design.

    y[f, i, s, r] = mu + G_f + E_fi + D_fis + M_fisr, where G is the shared
    genotype of a family, E the individual's environment, D the developmental
    noise that makes one side of a bilateral structure differ from the other,
    and M the measurement error of one digitization of one side.
    """
    g = rng.normal(0, np.sqrt(vg), (n_fam, 1, 1, 1))
    e = rng.normal(0, np.sqrt(ve), (n_fam, n_ind, 1, 1))
    d = rng.normal(0, np.sqrt(vd), (n_fam, n_ind, n_side, 1))
    m = rng.normal(0, np.sqrt(vm), (n_fam, n_ind, n_side, n_rep))
    return g + e + d + m

def nested_mean_squares(y):
    a, b, c, n = y.shape
    gm = y.mean()
    mf, mi, ms = y.mean((1, 2, 3)), y.mean((2, 3)), y.mean(3)
    ss_f = n * c * b * ((mf - gm) ** 2).sum()
    ss_i = n * c * ((mi - mf[:, None]) ** 2).sum()
    ss_s = n * ((ms - mi[:, :, None]) ** 2).sum()
    ss_r = ((y - ms[..., None]) ** 2).sum()
    return {"family": ss_f / (a - 1), "individual": ss_i / (a * (b - 1)),
            "side": ss_s / (a * b * (c - 1)),
            "repeat": ss_r / (a * b * c * (n - 1)) if n > 1 else None}

def variance_components(y):
    """Estimate the four variance components from the nested mean squares.

    With n > 1 repeated digitizations the expected mean squares are
    MS_repeat = vm, MS_side = vm + n*vd, MS_individual = vm + n*vd + n*c*ve and
    MS_family = vm + n*vd + n*c*ve + n*c*b*vg, so all four separate. With a single
    digitization per side there is no MS_repeat, developmental noise and
    measurement error enter only as their sum, and no estimator of the design can
    tell them apart: the model is structurally non-identifiable, not merely
    imprecise, so more families do not help.
    """
    a, b, c, n = y.shape
    ms = nested_mean_squares(y)
    if n > 1:
        vm = ms["repeat"]
        vd = (ms["side"] - vm) / n
    else:
        vm, vd = None, None
    return {
        "vg": (ms["family"] - ms["individual"]) / (n * c * b),
        "ve": (ms["individual"] - ms["side"]) / (n * c),
        "vd": vd, "vm": vm,
        "vd_plus_vm": ms["side"] if n == 1 else None,
    }

rng = np.random.default_rng(7)
truth = dict(vg=0.20, ve=0.35, vd=0.25, vm=0.20)
print("truth                      ", truth, " vd+vm =", truth["vd"] + truth["vm"])
for n_rep in (2, 1):
    y = simulate(400, 4, 2, n_rep, **truth, rng=rng)
    v = variance_components(y)
    shown = {k: (None if x is None else round(x, 3)) for k, x in v.items()}
    print(f"n_rep={n_rep}  ", shown)
```

With two digitizations of each side the four components are recovered at 0.208, 0.316, 0.240 and 0.199 against true values of 0.20, 0.35, 0.25 and 0.20. With one digitization the genetic and environmental components are still recovered, at 0.211 and 0.332, but developmental noise and measurement error appear only as their sum, 0.439 against a true 0.45, and no amount of additional families changes that — the two terms do not enter the expected mean squares separately. Fluctuating asymmetry is therefore an estimate of developmental noise only in a design with repeated digitization, which is the same point Ch. 529 makes about test–retest reliability and the reason Ch. 535 warns that measurement error biases a canalization estimate upward.

## Effect sizes against measurement error

Even with the decomposition in hand, the design question is what effect a genetic change must have to be detectable. The empirical answers from earlier in this track bound it from below. Vertex-wise variance explained by the strongest craniofacial associations reached a maximum of 0.60% in the upper face and a minimum of 0.20% at the chin (Ch. 532). Across 17,580 imaging-derived phenotypes the median absolute correlation with mental-health phenotypes was 0.018 and the maximum 0.430, with 9.0% of discovery-significant associations replicating (Ch. 530). Subcortical shape heritabilities per embedding dimension ran from 0.007 to 0.306 (Ch. 531).

Against these, the measurement side: inter-operator segmentation variability propagates into simulated strain and stress distributions (Ch. 537), a segmentation parameter alone shifted a global mechanical response by about 4%, and landmark digitization error is the standard confound of geometric morphometrics (Ch. 516). A locus explaining 0.5% of the variance in a vertex position moves that vertex by a fraction of the measurement standard deviation, which is why the discovery designs of Ch. 531 need tens of thousands of subjects and why a design claim about an individual needs something else entirely. The gap between detecting an effect in a population and specifying it for an individual is several orders of magnitude in precision, and nothing in the current pipeline closes it.

## The geometry of the genotype-phenotype map

A further obstacle is structural rather than statistical. Ikeda, Kaneko and Hatakeyama reconstruct a stochastic genotype–phenotype map exhaustively — feasible only in a small abstract system of interacting Ising spins, with phenotype the spin configuration and genotype the interaction matrix — and characterize penetrance and fitness across the whole of genotype space rather than in the mutational neighbourhoods evolution happens to have visited (arXiv:2608.24704).

The geometry they find is a core-to-periphery organization. High-penetrance genotypes, whose phenotypic landscapes are funnel-like with large energy gaps between the dominant phenotype and the alternatives, occupy the interior of the high-fitness region for the current environment and are mutationally robust. Lower-penetrance genotypes, with rugged landscapes, lie near the boundary and have greater mutational access to the high-fitness regions of alternative environments. The resulting trade-off between penetrance and mutational adaptability is an emergent property rather than a consequence of the fitness definition: a genotype could in principle have high fitness while spreading probability across several adaptive full phenotypes and so have low dominant-phenotype penetrance, and the observed alignment is not imposed. Evolutionary simulations then show the two sides being selected under different conditions — stronger phenotypic noise in a fixed environment favours penetrance and mutational robustness, frequent environmental change favours accessibility at penetrance's expense — and the trends persisted in a larger system of 20 spins where exhaustive enumeration was infeasible.

The design consequence is direct. A genotype that expresses a target form reliably is, by this geometry, one from which neighbouring forms are hard to reach by mutation; a genotype from which alternatives are accessible expresses its own target less reliably. Reliability and editability of form trade against each other, and the trade is a property of the map rather than of the editing method. The model is abstract, and whether the same core-to-periphery organization survives the specific constraints of protein sequence space or regulatory-network topology is stated as open.

## Uncertainty over reachable forms

A target form is actionable only if some genotype produces it. Three results in this track bound the reachable set. Ch. 535's phenotype clouds define, for a given developmental mechanism, the region of phenotype space that a parameter neighbourhood generates, and the finding there was that small parameter changes can produce large phenotype changes and vice versa, that neutral regions and cloud sizes vary across parameter space, and that parameters just outside the natural region give preternatural patterns — forms the mechanism can make that no animal shows. Ch. 534 adds the cross-species constraint that a generative model fitted to shape without phylogenetic structure will interpolate through unoccupied morphospace and report the result as plausible. Ch. 538 adds that a form can be mechanically optimal and developmentally unreachable.

Taken together these say the reachable set is neither the support of a generative model nor the occupied region of morphospace. It is the image of the genotype space under the developmental map, and the only honest current characterization of it is the one the gecko study gives: simulate the mechanism across its parameter space and report which forms appear, with the caveat that the mechanism is itself inferred from a handful of animals and underdetermined by them.

## What a validated morphological design would require

Assembling the constraints gives a checklist that no published work satisfies. The forward model must be identifiable from the available observations, which the results above say requires several conditions and not merely a large sample, and whose satisfaction can be tested by the refutation experiments Ch. 538 lists for the Pareto account and by posterior predictive checks across held-out conditions. The variance in the target must be decomposed with developmental noise separated from measurement error, which requires repeated measurement, and the genetic share must be large enough that an intervention on it can move the form beyond the residual. The intended effect must exceed the measurement error of the pipeline that will verify it, which Ch. 529 quantifies and which the effect sizes above rarely clear for a single locus. The target must lie inside the reachable set as characterized by a mechanism, not inside the support of a statistical prior. And the designed form must be evaluated functionally, which is what Ch. 537's simulations provide and what Ch. 538's remodelling laws say will change after implantation.

The one item on that list routinely satisfied today is the last: given a geometry, its mechanics can be computed and, with the calibration caveats of Ch. 537, trusted. The chain breaks at the first and second items.

## What is not currently possible

Four claims should not be made from this material. No published model generates anatomy conditional on genotype; Ch. 536 sets out why, and the obstacle is that common-variant effects on shape are far smaller than the within-condition spread such a model would have to resolve. No analysis identifies the developmental parameters that produce a particular human anatomy; the inference methods above work on small mechanistic models of early embryogenesis and on pigment patterning in a model organism, and even there they return posteriors with separated modes and alternative rules that fit equally well. No study establishes the reachable set of forms for any vertebrate structure. And no pipeline specifies a genetic change expected to produce a named change in an individual's anatomy within a stated tolerance.

What does exist is each link considered separately: validated shape measurement with quantified error, replicated population associations with honest effect sizes, developmental mechanisms whose parameter-to-phenotype relation can be simulated and partially inferred, generative priors over anatomy with conditioning on covariates, and mechanical evaluation of a given geometry. The remaining work of Ch. 510's programme, for anatomy, is not a missing technique but the identifiability problem these chapters describe, and the designs of experiments that would resolve it: stage-resolved and perturbation-panel data in place of single-condition cohorts, repeated measurement in place of single digitization, and inference reported as a posterior over mechanisms rather than as a fitted parameter set.
