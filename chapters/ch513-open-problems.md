# Chapter 513 - Open Problems

- [The labeled-data ceiling](#the-labeled-data-ceiling)
- [The oracle-circularity problem](#the-oracle-circularity-problem)
- [Wet-lab validation throughput](#wet-lab-validation-throughput)
- [Segmentation and measurement error as hidden limits](#segmentation-and-measurement-error-as-hidden-limits)
- [Generalization beyond evolution's sampled manifold](#generalization-beyond-evolutions-sampled-manifold)
- [Which measurements would change this most](#which-measurements-would-change-this-most)

The problems in this chapter are not gaps in coverage. Each is a measured constraint on what the methods in this book can achieve, and each binds independently of model capacity, compute and architecture.

## The labeled-data ceiling

A model is scored against measurements, and the measurements of a phenotype disagree with each other. That disagreement sets an exact upper bound on what any model can score, and the bound has been computed.

Liu derives a model-free ceiling from assay concordance: when one context-agnostic score is evaluated against a phenotype measured by several assays, the ceiling on the mean correlation across $k$ contexts is the square root of the mean of the $k^2$ entries of the inter-assay concordance matrix, reducing for $k = 2$ to Spearman's attenuation correction $\sqrt{r_{12}}$ (bioRxiv 10.64898/2026.08.24.746774). The measured ceilings are low. Across 136 within-gene assay pairs over 24 genes in MaveDB, concordance is 0.555 and the ceiling 0.745 [0.700, 0.791]; across 18 same-class pairs over 7 proteins in ProteinGym, concordance 0.681 and ceiling 0.825 [0.750, 0.867]. Across phenotype classes within one protein the agreement is far worse: activity against expression 0.319, implying a ceiling near 0.565; binding against expression 0.612; activity against organismal fitness 0.666.

Two further results determine what can be done about it. Protease-swap pairs across 541 domains give an assay reliability of 0.897, from which the analysis concludes that 70–90% of each ceiling reflects genuine biological difference between what the assays measure rather than measurement noise — so replication does not raise the ceiling, because the assays are measuring different things and a single score cannot match both. And the ceiling is metric-dependent in a way that reorders the field's apparent progress: across 19 proteins the ceiling is 0.866 for correlation, 0.950 for AUROC at 20% positives, and 0.525 for selecting the top 1%, against best published model performance of 0.550, 0.727 and 0.099 respectively. The field realizes 63% of the achievable correlation and 18% of the achievable top-1% selection. Across 20 held-out proteins no model exceeded its predicted ceiling, and the same structure appears beyond protein data: a compound-agnostic score is capped at 0.615 on GDSC2, and at 0.468 on 490 selectively essential genes in DepMap.

The actionable reading is that the headline metric is nearly exhausted while the metric that matters for a design campaign — ranking the top fraction — is barely touched, and the gap is not closed by better prediction of the mean. Refitting a feature bank to context counts rather than to the mean phenotype raised held-out precision at the top 5% from 0.175 to 0.235 across 18 of 18 targets, which indicates the ceiling is partly an artefact of asking one score to predict an average over incommensurable assays.

## The oracle-circularity problem

When a prediction becomes a label, or a simulator becomes the training distribution, evaluation measures agreement with the predictor rather than with biology. The instances are specific and recent.

In mass-spectrometry structure elucidation, MassSpecGym separates experimental training and test molecules by at least ten bond edits; augmenting training with simulated spectra reintroduces close test analogs, converting de novo elucidation into analog recall (arXiv:2612.31335). The split was designed correctly and the simulator defeated it, because the simulator can generate anything, including the neighbourhood the split excluded.

In spatial transcriptomics, measurements are routinely treated as ground truth for benchmarking methods that predict expression from histology, while each measurement is itself a noisy low-count observation — so there are regimes in which the in-silico prediction is closer to the underlying biology than the observation it is scored against (bioRxiv 10.64898/2026.12.11.773232). When that holds, a better model scores worse.

In variant interpretation the circularity is institutional: ClinVar classifications are sometimes assigned with help from computational predictors, so a predictor evaluated on ClinVar is partly evaluated against its own predecessors (Ch. 14). Structure prediction creates the same loop when predicted structures enter training sets for structure-derived tasks, and the biases are known to be non-uniform — AlphaFold's failure modes concentrate in non-globular proteins (arXiv:2611.24546), so a downstream model trained on predicted structures inherits a distribution of errors that correlates with protein class.

The general form: whenever a model's training or evaluation data is produced by another model, the split protocol must account for the generating model's reach, not only for sequence or structure similarity. No current practice does this, and homology-aware splitting (Ch. 14) does not detect it, because a simulated analog can be arbitrarily distant in sequence and arbitrarily close in the measured quantity.

A related confound appears when datasets are pooled across studies: contributing studies differ in their label-generating processes, so source becomes a nested confounder with the label (arXiv:2611.35330), and model performance partly measures source identification.

## Wet-lab validation throughput

The design methods in this book generate candidates faster than any laboratory can test them, and the rate-limiting resource is a plate of measurements rather than a GPU-hour.

The consequence has been measured directly. Zeng and Luo replayed 36 ProteinGym assays under a realistic campaign budget — 96 labels to start, 96 per round, six rounds, sealed test set — to ask whether reflective language-model feedback improves a biological predictor at that budget (arXiv:2611.01908). The pre-specified comparison of full model control against random edits detected no advantage in test rank correlation ($\Delta z = -0.008$, 95% CI $[-0.034, +0.018]$), and equivalence was also unestablished. Exploratory ablations located the benefit narrowly: with acquisition held random, model-proposed edits improved Fisher-transformed test Spearman by 0.043 over no edits, and with acquisition fixed to upper confidence bound they improved normalized top-variant recovery by 0.023; acquisition chosen by the model did not detectably beat fixed adaptive rules, and repeated feedback did not detectably beat a single initial recommendation.

The structure of that result generalizes. Benefits demonstrated at benchmark-scale label counts may not survive at campaign-scale label counts, and the quantity that matters is improvement per plate, not improvement per epoch. The same bottleneck appears at the top of the stack: every reported discovery from autonomous systems required human validation by re-running analyses or testing in independent data (Ch. 511), so generation was compressed and validation was not, and field throughput is now set by validation capacity.

## Segmentation and measurement error as hidden limits

Upstream processing choices that are treated as implementation detail propagate into biological conclusions, and the propagation has been quantified.

In imaging spatial transcriptomics, each segmented cell's expression includes some of its neighbours' RNA, so cell-type labels carry segmentation error (bioRxiv 10.64898/2026.11.23.768643). Niche analyses then ask how a cell's neighbours shape its expression beyond its own type — and label error inflates the neighbourhood effect. In simulated tissue with no planted neighbourhood signal, label error created one in 33 of 36 sections; in real tissue the own-label channel inflated the neighbourhood share in all seven cell populations examined across six datasets where identity could be transferred (bioRxiv 10.64898/2026.11.23.768633). On semi-synthetic colon data, label error reversed 75 of 8,506 robust claims, with reversals arising only when errors concentrated on one subtype — errors spread at random over subtypes reversed nothing at any dose, which is the diagnostic property.

The most consequential finding concerns standard practice. Calling labels and fitting the model on the same counts shrank the apparent label effect, by about sixfold in colon stroma, and reversed its sign in 15 of 20 crops in synovial myeloid cells. A pipeline that reuses one count matrix for both steps therefore understates the bias it contains, and the understatement is invisible from within the pipeline. Label stability is also condition-dependent: in mouse colon, estimated own-label bias was larger in every colitis-treated animal than in any control, so the bias is largest where the biology is most perturbed, which is where the claims are being made.

The same structure holds for ambient RNA in droplet assays, doublets, transcript spillover, and RNA leakage in high-resolution platforms. An error model exists for each and is rarely propagated into the final inference, which means published effect sizes in this area carry an unreported component attributable to the segmentation method.

## Generalization beyond evolution's sampled manifold

Every sequence model in this book is trained on sequences evolution produced. Evolution sampled a path through sequence space constrained by its history, by selection on whole organisms, and by the requirement that every intermediate be viable. A designed sequence intended to do something evolution never selected for is off that manifold by construction, which is the reason design is interesting and the reason the model's support does not cover it.

The empirical evidence that current models are nearer to retrieval than to extrapolation is accumulating. Protein foundation models' confident predictions frequently reflect recognition of similar training evidence rather than inference from the sequence in hand (arXiv:2605.16331). Across 57 genomic classification datasets, frozen representations from most DNA foundation models did not beat normalized $k$-mer frequencies (Ch. 14). Multimodal reasoning systems often do not use their biological input at all (Ch. 507). Perturbation predictors are contested against linear baselines (Ch. 508), and spurious correlation inflates their apparent performance (bioRxiv 10.64898/2026.05.07.723486). None of these is a statement that the models are useless; each is a statement that their demonstrated competence lies inside the distribution evolution sampled.

This is the problem for which a theoretical constraint would substitute for data (Ch. 512). A model fitted to observed organisms interpolates among them; a bound on which phenotypes are reachable, which trade-offs are unavoidable and which architectures are stable would apply to a designed system that no organism instantiates. The information-theoretic and thermodynamic bounds are the only such statements available, and they bind in a minority of cases. Until more exist, the honest description of a design campaign's generalization claim is that it rests on the assumption that the functional neighbourhood of a natural protein extends further than the training distribution shows — an assumption that directed evolution's successes support locally and that nothing supports at the distances de novo design aims for.

## Which measurements would change this most

Each constraint above is relieved by a measurement rather than by a method, and the relief is specific.

**Assays that agree.** The ceiling is set by inter-assay concordance, and 70–90% of it is biological difference rather than noise. The measurement that raises it is not a more precise assay but a phenotype defined so that different implementations measure the same quantity — or, failing that, models that predict the assay rather than an average over assays. The second is available now and the field does not do it.

**Throughput at campaign scale.** The binding limit is labels per cycle, so the technology that matters is the one that multiplies measurements per plate: higher-multiplex deep mutational scanning, pooled assays with sequencing readout for phenotypes currently requiring arrayed measurement, and cell-free systems that remove the transformation step. An order of magnitude here moves every active-learning result in this book.

**Segmentation-free spatial measurement.** The label-error problem exists because cells are inferred from images. A measurement that assigns transcripts to cells physically rather than computationally removes the dominant error source in the fastest-growing data modality.

**Kinetic parameters at scale.** Mechanistic simulation beyond the minimal cell is blocked on rate constants (Ch. 508), and prediction of them carries large out-of-distribution error (Ch. 228). High-throughput direct measurement of enzyme kinetics is the single measurement that would convert whole-cell modelling from a parameterization problem into a computational one.

**Prospective, pre-registered design campaigns with matched comparators.** Not a technology but a protocol, and the one that most of this book's claims would need in order to be evaluated at all (Ch. 468, Ch. 471). It is also the cheapest item on this list.

**Long-read, full-length, single-molecule multi-omics on the same cell.** Paired modalities are what multimodal models need (Ch. 507) and what existing data mostly lacks; measuring genome, transcript isoform and chromatin state on one molecule or one cell removes the alignment assumption that current integration methods are built on.

Each of these is a measurement constraint that computation cannot route around. The distribution of effort in this field does not currently match that fact.
