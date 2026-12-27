# Chapter 277 - The Whole-Cell Programme

- [What a whole-cell model claims to be](#what-a-whole-cell-model-claims-to-be)
- [The 2012 *Mycoplasma genitalium* model](#the-2012-mycoplasma-genitalium-model)
- [The four things a whole-cell model is actually for](#the-four-things-a-whole-cell-model-is-actually-for)
- [What it is not for](#what-it-is-not-for)
- [The scope problem](#the-scope-problem)

Crick proposed in 1973 that a single organism be solved completely — every molecule, every process, accounted for — as a deliberate concentration of effort on one system rather than a survey of many. The programme has one unambiguous realization, one mature bacterial instance, and a set of claims about what the resulting artefact is good for that deserve separate examination from the artefact itself.

## What a whole-cell model claims to be

A whole-cell model represents every annotated gene product and every molecular process in a single cell, integrated so that the cell's phenotype — growth rate, division time, composition, response to perturbation — emerges from the simulation rather than being imposed. The defining property is coverage: not that each process is modelled well, but that none is omitted.

That is a different objective from the models of Parts XXIX–XXXII. A kinetic model of glycolysis answers a question about glycolysis. A whole-cell model answers questions about the *interactions between* processes, which is the class of question no focused model can address, and it does so at the cost of representing each individual process worse than a focused model would.

## The 2012 *Mycoplasma genitalium* model

Karr and colleagues (*Cell* 2012) built the first whole-cell model of a free-living organism, choosing *M. genitalium* for having the smallest genome of any culturable bacterium: 525 genes.

The architecture is the contribution. Rather than one monolithic system, the model is **28 submodels**, each representing one cellular process — transcription, translation, replication, metabolism, protein folding, RNA degradation, cytokinesis — in whatever formalism suits it: ordinary differential equations for metabolism via flux balance analysis, stochastic simulation for gene expression, Boolean logic for some regulation, probabilistic models for complex assembly. The submodels are coupled by a loop that, at each 1-second time step, partitions the shared molecular pools among the submodels according to their requests, runs each independently over the step, and merges the results.

The one-second step and the pool-partitioning scheme are the two engineering decisions that made the model possible and that bound its validity. The step is short relative to most cellular processes and long relative to individual molecular events, so each submodel sees an approximately constant environment within a step; the partitioning prevents two submodels from spending the same ATP. Both are approximations whose error is not characterized.

Parameterization drew on roughly 1,900 experimentally observed parameters assembled from over 900 publications, which is the other half of what the project actually was: a data-integration exercise at a scale nobody had attempted.

**What it predicted.** Growth-rate distributions and cell-cycle variability matched measurements. Single-gene essentiality was predicted with substantial accuracy against the experimental knockout set. The result the paper is best known for was emergent and subsequently tested: the model predicted that the duration of DNA replication initiation and the duration of replication itself are inversely related across single cells, through competition for free dNTPs, and that the cell-cycle duration is consequently less variable than either phase — a prediction made by no submodel individually, arising from the interaction of metabolism with replication, and consistent with subsequent experiment. That is the existence proof for the programme's central claim.

**What it cost.** Roughly ten hours of CPU time per simulated cell cycle on a single core, so population-level studies required a cluster. Every *in silico* knockout screen is 525 simulations.

## The four things a whole-cell model is actually for

**A consistency check on heterogeneous data.** Assembling every measurement about an organism into one simulation that must run forces the measurements to be mutually compatible. Where they are not — a measured protein abundance inconsistent with a measured synthesis rate and a measured degradation rate — the model fails to run or produces a visible artefact, and the inconsistency is localized. This is the framing the *E. coli* effort adopted explicitly (Ch. 279), and it is the use that does not depend on the model being right: an inconsistency found is a real finding about the data.

**Emergent predictions at process intersections.** The dNTP-competition result above. These are the predictions a whole-cell model can make and a focused model cannot, and they are the programme's justification. They are also rare relative to the model's size.

**A null model for single-cell heterogeneity.** Simulating a population of cells with identical parameters and different random seeds gives the variability attributable to molecular stochasticity alone. Measured variability in excess of that requires another explanation. This is the use that the colony-scale work of Ch. 279 developed furthest.

**An integration substrate.** A place where a new measurement can be deposited in a form that connects to everything else. This is the use most often claimed and least often realized, because the engineering required to keep a whole-cell model runnable and modifiable exceeds what most groups sustain.

## What it is not for

**Arbitrary prediction.** A whole-cell model is not a general-purpose oracle. Its accuracy on any specific process is bounded by that process's submodel, which is coarser than a dedicated model of the same process. Asking a whole-cell model a question about one pathway gets a worse answer than asking a pathway model.

**Prediction outside the parameterized regime.** The parameters were measured under particular conditions; the model extrapolates by whatever its rate laws imply.

**Replacing mechanism with completeness.** A model containing every process does not thereby explain any of them, and a critique developed in Ch. 283 argues that increasing complexity changes what a model describes, predicts and explains, in ways that can make the biology less visible rather than more.

## The scope problem

The honest statement of where the programme stands: one organism with 525 genes was modelled completely in 2012; a second, *E. coli* with roughly 4,500 genes, has a mature model that is explicitly incomplete and explicitly framed as a data-integration instrument (Ch. 279); a minimal synthetic cell has been simulated with spatial resolution through a complete cell cycle (Ch. 280); no eukaryote has been attempted at this level, for reasons examined in Ch. 284.

The constraint is not compute. It is the parameters: a whole-cell model requires a rate or an abundance for every process, and for most genes in most organisms those numbers do not exist. The next chapter is about where they come from and where they are invented.
