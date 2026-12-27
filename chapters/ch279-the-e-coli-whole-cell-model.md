# Chapter 279 - The *E. coli* Whole-Cell Model

- [The framing](#the-framing)
- [Simulation across conditions](#simulation-across-conditions)
- [The whole-colony extension](#the-whole-colony-extension)
  - [What it quantified](#what-it-quantified)
  - [What to be careful about](#what-to-be-careful-about)
- [What this instance establishes](#what-this-instance-establishes)

*Escherichia coli* has roughly 4,500 genes against *M. genitalium*'s 525, and it is the organism with the deepest measurement record. The model built on it is the programme's mature instance, and its framing is deliberately different: not a predictive oracle but an instrument for cross-evaluating heterogeneous datasets.

## The framing

Macklin and colleagues (*Science* 2020) presented the model as a mechanism for *simultaneous cross-evaluation of heterogeneous datasets*. The argument: the published measurements about *E. coli* — transcript abundances, protein abundances, synthesis rates, degradation rates, enzyme kinetics, growth physiology — were made in different laboratories under different conditions and have never been checked for mutual consistency. Assembling them into a simulation that must run and must reproduce growth forces the check, and the failures localize the inconsistencies.

This is a stronger epistemic position than claiming predictive accuracy, because it does not depend on the model being right. An inconsistency the model exposes is a fact about the measurements.

**What it exposed.** The model's construction surfaced cases where a measured mRNA abundance, a measured protein abundance and a measured protein half-life could not all hold simultaneously given the implied synthesis rate — and the inconsistencies clustered in specific gene classes rather than being uniform, which points at systematic error in particular assay types rather than noise.

The integrated structure also produces mechanisms of growth-rate control that no component model contains, since growth rate in the model is a consequence of ribosome allocation, metabolic flux, and the expression machinery's own cost interacting, rather than an imposed parameter (compare the proteome-allocation accounting of Ch. 251, which obtains the same relations from a much smaller model with far fewer parameters).

## Simulation across conditions

The model simulates growth in defined media, and conditions enter through nutrient availability, which propagates through metabolism to expression to growth. Validating across conditions is the strongest available test, because the parameters were fitted under one condition and the others are predictions. Condition-dependent validation remains partial: the model reproduces broad growth-rate and composition trends across media, and individual gene-level predictions are mixed.

The structural limitation is regulation. *E. coli*'s transcriptional regulatory network is the best-characterized in biology and remains incomplete, so a whole-cell model must either encode the curated regulation (and inherit its gaps) or fit expression levels per condition (and forfeit the ability to predict a new condition). The model takes the second route for much of the transcriptome, which is why condition-transfer is where its predictions are weakest.

## The whole-colony extension

The more informative result came from embedding the model in space and running many cells at once. Skalnik and colleagues (*PLoS Computational Biology* 2023, with Agmon and Covert) converted the Macklin model to the Vivarium interface (Ch. 281), added functions covering 8 genes, 63 parameters and 13 equations for antibiotic response, and ran colonies of whole-cell models in a shared spatial environment.

**Scale.** Each simulation ran 7.2 hours of cell time (26,000 s), with the colony growing for about eight generations; three replicate seeds per condition. Untreated colonies averaged 254 cells; under tetracycline, 63 cells. The compute was a 224-CPU, 896 GB virtual machine with simulation state in MongoDB — which is the honest cost of running a few hundred whole-cell models concurrently.

**Conditions.** Baseline glucose; tetracycline (bacteriostatic) at its MIC of 1.5 mg/L (3.375 µM); ampicillin (bactericidal) at its MIC of 2 mg/L (5.724 µM). Antibiotic runs resumed from a snapshot at 3.2 hours and continued about four hours further.

### What it quantified

The programme's "null model for heterogeneity" claim (Ch. 277) becomes concrete here, because the simulation generates the cell-to-cell variability that molecular stochasticity alone produces, with no fitted variability parameter.

**Sub-generational expression is the norm.** More than half of all *E. coli* genes are transcribed, on average, **less than once per generation**. The consequence for any single cell is that the gene is simply absent much of the time:

- The average cell had **no *ampC* mRNA for 91.4% of its lifetime**, and **59.0% of cells had none at all throughout their lifespan**.
- The average cell had **no *marR* mRNA for 86.0% of its lifetime**.

A population-average measurement of *ampC* expression therefore describes no cell. This is the quantitative content of the objection that bulk measurements of low-expression genes are not measurements of cells.

**Protein-level variability follows expression frequency.** End-of-simulation coefficients of variation: **AmpC 1.2, MarR 0.85, TolC 0.24, OmpF 0.14** — an order of magnitude spread across four proteins in the same pathway, ordered by how often their genes fire.

**The drug's mechanism determines whether heterogeneity matters.** Under tetracycline, periplasmic drug concentration varied by less than 0.01 CV within 8 seconds: entry was effectively uniform across cells, so cell-to-cell variation in uptake is not a source of differential survival. By the end of exposure, average growth rate was **35.1% (± 4.52%)** of untreated cells.

Under ampicillin the picture inverted. One minute after exposure, periplasmic ampicillin had a CV of **0.78** and AmpC a CV of **0.83**; the active fractions of the penicillin-binding proteins had CVs of **0.39** (PBP1A) and **0.30** (PBP1B). **AmpC was the only protein whose expression differed significantly between cells that died and cells that survived** ($p < 10^{-3}$), identifying it as the dominant determinant of survival in the model.

That last result is the kind of claim the whole-cell programme exists to make. It is not a statement about AmpC's biochemistry, which was known; it is a statement that the *stochastic expression* of AmpC, at the copy numbers and firing frequencies the integrated model produces, is sufficient to generate the observed survival heterogeneity without invoking persistence, resistance mutations or any additional mechanism. A focused model of β-lactamase kinetics cannot make that claim, because the thing being claimed is a property of the expression process interacting with the drug response.

### What to be careful about

**Three replicates.** Three seeds per condition, with the reported statistics computed across cells within colonies rather than across replicates. Cells within one colony share a lineage and are not independent, so the effective sample size for any colony-level statistic is small.

**The additions are fitted.** The 8 genes, 63 parameters and 13 equations added for antibiotic response were parameterized for this study. The survival heterogeneity result depends on AmpC's expression statistics, which depend on those parameters.

**MIC-level exposure only.** Both drugs were applied at their MIC, which is the concentration where survival is most sensitive to variation, and therefore where heterogeneity has its largest effect. The result does not extrapolate to high-dose exposure.

**Dead cells are a modelling decision.** What constitutes death in a simulated cell — a threshold on wall integrity, a failure to divide — is specified by the modeller, and the dead-versus-live comparison inherits that specification.

## What this instance establishes

The *E. coli* model demonstrates three things the single-cell *M. genitalium* model could not.

1. **The programme scales to a real organism**, at the cost of explicit incompleteness and heavy reliance on fitted expression.
2. **The data-consistency use is the robust one.** Framing the model as a cross-evaluation instrument makes its findings independent of its predictive accuracy.
3. **Population-scale whole-cell simulation generates quantitative, testable claims about heterogeneity** that neither bulk measurement nor focused modelling produces, and that are the strongest results the programme has delivered.

The cost, stated plainly: eight generations of one colony under three conditions required a 224-core machine, and the model's condition-transfer predictions remain weak because the regulatory layer is not predictive. The next chapters cover the spatially resolved alternative, which trades genome coverage for physical realism, and the engineering that makes any of these models composable.
