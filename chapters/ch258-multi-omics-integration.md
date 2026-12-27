# Chapter 258 - Multi-Omics Integration

- [The three integration points](#the-three-integration-points)
- [Matrix factorization](#matrix-factorization)
- [Graph-based intermediate integration](#graph-based-intermediate-integration)
- [Pathway- and biodomain-grounded integration](#pathway--and-biodomain-grounded-integration)
- [Unpaired and partially paired data](#unpaired-and-partially-paired-data)
- [Evaluating an integration method](#evaluating-an-integration-method)

Integration combines measurements of different molecular layers on the same samples into a representation that supports a task the layers cannot support separately. The representations themselves — count matrices, normalization, compositionality, modality alignment — are Ch. 12; this chapter is about what to do with several of them at once, and about the gap between reported benchmark gains and transferable performance.

## The three integration points

**Early (feature-level).** Concatenate features from all modalities and fit one model. Simple, and dominated by whichever modality has the most features or the largest variance. Requires all modalities present for every sample. Scaling per modality mitigates the dominance problem and does not solve it, because the number of features differs by orders of magnitude between, say, methylation arrays and metabolomics.

**Intermediate (representation-level).** Learn a joint latent representation across modalities, then predict from it. This is where almost all current methods sit, because it is the only point at which cross-modality structure can inform the representation.

**Late (decision-level).** Fit one model per modality and combine predictions. Robust to missing modalities and to modality-specific noise, and structurally incapable of using cross-modality interaction: if the signal requires that a methylation change and a transcript change co-occur, late integration cannot see it.

The choice is usually made by what the data permit rather than by what the biology requires. Late integration with unequal missingness is the honest default for clinical cohorts where modality availability correlates with site and with patient characteristics.

## Matrix factorization

**MOFA and MOFA+** (Argelaguet et al.) fit a sparse multi-view, multi-group linear factor model in which a shared factor matrix is read out through view-specific loadings, with per-view likelihoods and automatic relevance determination deciding in which views each factor is active (Ch. 64). For integration at the cohort level the relevant output is not the factors but the **variance decomposition**: how much variance each factor explains in each view and group.

That table answers the question an integration analysis is usually asked — is there shared structure across modalities, or does each modality have its own — and it answers it before any downstream model is fitted. A decomposition in which every retained factor is active in exactly one view is the finding that the modalities carry independent information, and it is worth more than a marginal AUC gain from a deep model on the same data. Run it first and let the result decide whether an integrated model is worth building.

```python
import mofax

def variance_decomposition_summary(path, min_r2=1.0):
    """Shared vs modality-specific factors from a fitted MOFA/MOFA+ model.

    min_r2 is the variance-explained threshold, on the scale get_r2 returns,
    below which a factor counts as inactive in that view.
    """
    m = mofax.mofa_model(path)
    r2 = m.get_r2().pivot_table(index="Factor", columns="View", values="R2")
    active = r2 > min_r2
    retained = active.any(axis=1)
    shared = active.sum(axis=1) > 1
    return dict(table=r2.round(2),
                n_retained=int(retained.sum()),
                n_shared=int(shared.sum()),
                n_modality_specific=int((retained & ~shared).sum()))
```

The threshold matters less than the shape of the table: a factor explaining under about one per cent of variance in every view is not evidence of anything, shared or specific.

Related: iCluster+ and iClusterBayes (latent-variable clustering across data types), DIABLO in mixOmics (supervised sparse multi-block discriminant analysis, which selects correlated features across blocks that also discriminate the outcome), MCIA and joint NMF. Similarity network fusion (Wang et al., *Nature Methods* 2014) takes the different route of building a patient-similarity network per modality and fusing the networks by iterative cross-diffusion, which is the ancestor of the graph methods below.

## Graph-based intermediate integration

Two distinct graph constructions appear under the same name and should not be confused.

**Patient-similarity graphs.** Nodes are samples; edges are similarities computed from one modality. Prediction is node classification. This is the construction used by SNF, MOGONET, SUPREME, IGCN and their successors. It converts a tabular problem into a graph problem, which helps when the sample count is small and the similarity structure is informative, and it carries a specific risk: the graph is derived from the same features used as node attributes, so message passing can propagate label information through the similarity structure in a transductive split. Report inductive or center-held-out performance before believing a large gain.

**Molecular graphs.** Nodes are genes, proteins or metabolites; edges come from a prior network or a pathway database. This grounds integration in known biology and limits what the model can express to what the prior encodes.

**MultiGEOmics** (Alipour Pijani, Rifat and Bozdag) is the current reference for the first construction done carefully. The design: a multigraph over patients with one edge type per modality; a GraphSAGE layer per modality producing omics-specific embeddings; then two attention stages between the layers — a lightweight feature-wise self-attention within each modality, and a **cross-omics attention restricted to biologically defined regulatory order**, so that modality embeddings attend only to their neighbours in the cascade. For a cohort with DNA methylation, miRNA and mRNA, the forward pass runs methylation → miRNA → mRNA, with the downstream modality as query and the upstream as key and value; a reverse pass runs mRNA → miRNA → methylation, motivated by documented reverse regulation such as miRNA control of DNA methylation. Forward and reverse representations are combined multiplicatively with the pre-attention embedding and fed to a second GraphSAGE layer.

Missing modalities are handled in the same mechanism: absent features are masked, and cross-omics attention propagates from observed modalities into the embedding slots of missing ones, supplemented by a VAE branch whose KL prior is hierarchical — the first modality's latent is regularized toward $\mathcal{N}(0, I)$ and each subsequent modality's toward $\mathcal{N}(\mu_p, I)$ with $\mu_p$ the preceding modality's latent mean, which couples adjacent latent spaces rather than treating them as independent. The training objective adds a triplet loss to cross-entropy, plus the cross-reconstruction and KL terms under missingness.

Reported results across eleven cancer and Alzheimer's datasets place it above the compared methods on most metrics: macro F1 0.973 ± 0.016 on ADNI against 0.842 ± 0.026 for the strongest baseline (IGCN), 0.929 against 0.823 on ROSMAP, 0.944 against 0.898 on TCGA-GBM, and 0.857 against 0.852 on TCGA-BRCA. Under simulated missingness of 10–80% it degrades more slowly than the multi-view baselines. A center-held-out test on TCGA-LIHC, excluding all samples from one collection centre, dropped F1 from 0.976 to 0.912.

Two things in the ablation deserve more attention than the headline numbers. Adding a reverse connection that is *not* biologically supported — lipidomics back to genomics in the ADNI configuration — collapsed macro F1 from 0.973 to 0.395, and removing cross-omics information sharing entirely gave 0.422. A model whose performance swings from 0.97 to 0.40 on the choice of one edge in the regulatory schema is extremely sensitive to a hand-specified prior, which is simultaneously the method's main contribution and its main fragility: the prior does the work, and specifying it wrongly is worse than not using it. The baseline figures were also taken from the prior publications rather than rerun, so the comparison inherits those papers' splits and preprocessing.

## Pathway- and biodomain-grounded integration

A second family constrains integration by biological structure on the feature side rather than the sample side: features are mapped onto pathways, gene modules or disease biodomains, and the model's architecture mirrors that hierarchy so that intermediate activations are pathway activities rather than arbitrary latents. Instances include biologically informed deep networks whose hidden units correspond to pathways, pathway-centric modular GNNs for survival prediction, and frameworks that attach a patient-similarity branch to a pathway-structured encoder so that both sample-level and feature-level structure enter.

The claimed advantage is interpretability without a post-hoc explainer: a high-weight unit *is* a named pathway. The limits are that pathway databases are incomplete and overlapping (Ch. 259), so a pathway unit's activation reflects gene membership decisions made by curators; that genes in multiple pathways couple units in ways that complicate attribution; and that constraining the architecture to known pathways precludes discovering structure outside them. Interpretability of this kind buys a vocabulary, not a mechanism.

## Unpaired and partially paired data

Much multi-omics data is not jointly measured on the same cells or samples. Three regimes:

- **Paired across samples, same assay batch.** The easy case; everything above applies.
- **Unpaired, same cell type, different cells.** Requires anchoring in a shared space. Seurat's anchor-based transfer and weighted nearest neighbours, Harmony for batch correction, and scvi-tools' multi-modal models (totalVI for protein plus RNA, MultiVI for RNA plus ATAC) are the standard tooling. GLUE (Cao and Gao, *Nature Biotechnology* 2022) uses an explicit *guidance graph* encoding prior regulatory relations between features of different modalities — ATAC peaks to the genes they may regulate — and learns a shared embedding with adversarial alignment, which makes the prior explicit rather than implicit in the anchoring heuristic.
- **Missing modalities per sample.** Imputation of a whole modality is prediction from the modalities present, and its accuracy is bounded by the cross-modality predictability, which is low for weakly coupled layers. Methods that impute and then analyse without propagating imputation uncertainty will report confidence the data do not support. Masking-based approaches that keep the missing modality's slot and propagate from observed ones, as in the graph-based integration above, are preferable because they do not manufacture values.

## Evaluating an integration method

The literature's reported gains are frequently not reproducible as transferable performance, for reasons that are structural rather than accidental.

- **Compare against single-modality baselines.** The relevant question is not whether an integrated model beats another integrated model, but whether integration beats the best single modality. In many cancer-subtype benchmarks, mRNA alone is close to the integrated result, and the headline comparison omits it.
- **Compare against concatenation plus a regularized linear model.** On small-$n$, large-$p$ clinical cohorts this is a strong baseline and frequently within noise of deep integration.
- **Hold out a centre or a cohort, not random samples.** The TCGA-LIHC centre-held-out drop from 0.976 to 0.912 above is the informative number; a random split overstates performance because batch and centre structure is shared between train and test.
- **Report per-modality ablations.** Which modality carries the signal, and does removing each one hurt? If removing a modality does not hurt, the integration is not using it.
- **State whether baselines were rerun.** Numbers copied from prior papers import those papers' preprocessing and splits, and a comparison across copied numbers is not a controlled experiment.
- **Check sensitivity to the biological prior.** Where the method embeds a regulatory order, pathway mapping or guidance graph, perturb it and report the result. A method that collapses under a wrong prior is reporting the prior's quality, and a method that is unaffected by the prior is not using it.

The defensible claim for current multi-omics integration: it improves prediction over single-modality baselines where the modalities are genuinely complementary and jointly measured, it provides a usable variance decomposition that says when they are not, and it has not yet demonstrated transfer across cohorts at the margins reported within cohorts.
