# Chapter 64 - Single-Cell Multi-Omics

- [scATAC-seq: data structure and sparsity](#scatac-seq-data-structure-and-sparsity)
- [Defining features: peak calling on pseudobulk](#defining-features-peak-calling-on-pseudobulk)
- [Binarization, and the case against it](#binarization-and-the-case-against-it)
- [TF-IDF and latent semantic indexing](#tf-idf-and-latent-semantic-indexing)
- [Paired assays](#paired-assays)
- [Modality integration](#modality-integration)
  - [MOFA+](#mofa)
  - [totalVI](#totalvi)
  - [MultiVI](#multivi)
- [Cross-modality imputation and when it fabricates signal](#cross-modality-imputation-and-when-it-fabricates-signal)
- [Single-cell methylation](#single-cell-methylation)
- [Single-cell Hi-C](#single-cell-hi-c)

Transcription is one readout of cell state. Chromatin accessibility reports which regulatory elements are available, surface protein reports what the cell presents to its environment, DNA methylation reports a comparatively stable epigenetic record, and chromosome conformation reports the physical organization that constrains all of them. Measuring more than one in the same cell removes the inference step that aligns separate experiments, and replaces it with the problem of modelling modalities whose noise structures have nothing in common.

The unifying statistical difficulty is that these assays differ by orders of magnitude in the number of molecules observed per cell. A transcriptome at standard depth gives tens of thousands of UMIs over thousands of detected genes. An accessibility profile gives tens of thousands of fragments over a feature space of hundreds of thousands of regions, so each region is observed at most once or twice. A single-cell Hi-C experiment gives around $10^5$ contacts against a possible contact space of $10^{10}$ bin pairs. Methods that work on RNA do not transfer.

## scATAC-seq: data structure and sparsity

ATAC-seq uses a hyperactive Tn5 transposase loaded with sequencing adaptors, which inserts into accessible chromatin and simultaneously fragments it. In the single-cell version each nucleus is barcoded, and the primary data object is a fragments file: one line per observed fragment with chromosome, start, end, cell barcode and a duplicate count.

```text
chr1    10021   10211   AAACGAAAGACTTGAA-1      2
chr1    10024   10208   AAACGAAAGTGTTCCA-1      1
chr1    181254  181425  AAACGAAAGACTTGAA-1      1
```

Two facts about this object govern everything downstream. Each diploid cell has two copies of each locus, so the maximum fragment count for a narrow region in one cell is two, and the observed counts are a thinning of that. And Tn5 inserts as a dimer, so paired-end reads come in pairs per fragment, which is why read counts and fragment counts differ by roughly a factor of two and why the distinction matters for any count model.

Typical yields are a few thousand to a few tens of thousands of unique fragments per cell. Against a peak set of 100,000 to 300,000 regions this gives a matrix well over 97% zero, and the non-zero entries are mostly ones.

Quality control uses two assay-specific signals in addition to fragment count: the fraction of fragments in peaks, and the TSS enrichment score, the ratio of insertion density at transcription start sites to flanking background. Low TSS enrichment indicates a nucleus whose chromatin was not intact. The fragment-length distribution carries nucleosome periodicity, with a sub-nucleosomal peak below about 100 bp and successive peaks near multiples of 150 to 200 bp; loss of that periodicity is the signature of over-digestion.

## Defining features: peak calling on pseudobulk

A per-cell profile is too sparse to call peaks from. The standard route aggregates cells into pseudobulk and calls peaks there.

MACS2, and its successor MACS3 (Zhang et al., *Genome Biol.* 2008; the MACS3 release adds the HMMRATAC-derived `hmmratac` subcommand and Cython acceleration), models background read density as a local Poisson whose rate $\lambda_{\mathrm{local}}$ is the maximum of a genome-wide rate and rates computed in windows of 1 kb, 5 kb and 10 kb around each candidate. The local maximum is the important part: it absorbs copy-number variation and mappability differences that a global background would turn into false peaks, which is why it matters in tumour data.

For ATAC the shift-model should be disabled, because the signal is an insertion point rather than a shifted read pileup. The conventional invocation treats each insertion as a fixed-width interval centred on the cut site:

```bash
# fragments -> insertion-site BED (both ends of each fragment)
awk 'BEGIN{OFS="\t"} {print $1, $2, $2+1, $4; print $1, $3-1, $3, $4}' \
    fragments.tsv > insertions.bed

macs3 callpeak -t insertions.bed -f BED -g hs \
    --nomodel --shift -75 --extsize 150 \
    --keep-dup all -q 0.01 --call-summits \
    -n cluster_CD8T --outdir peaks/
```

`--keep-dup all` is required because duplicate removal already happened at the barcode and UMI level, and discarding apparent duplicates here would discard the second allele.

Calling peaks on whole-sample pseudobulk biases the feature set toward abundant cell types: a population at 1% of cells contributes 1% of the signal and its specific elements fall below threshold. The standard remedy is to cluster first on a provisional feature set, call peaks per cluster, then merge. Merging by naive union produces a daisy-chain of overlapping intervals of unequal width that grows with the number of clusters. ArchR (Granja et al., *Nat. Genet.* 2021) resolves this with 501 bp fixed-width peaks and iterative overlap removal. Peaks are called per pseudobulk replicate; within a cell type the replicate peaks are pooled, ranked by significance, and the procedure keeps the most significant and deletes every peak directly overlapping it, repeating until none remain; peaks are then filtered for reproducibility across replicates; finally significance is renormalized across cell types and the same overlap removal is run on the per-type sets. Renormalization is necessary because MACS significance scales with sequencing depth, so raw values from differently sized pseudobulks are not comparable. Fixed width also makes per-peak counts comparable without a length normalization.

The procedure is circular. Peaks depend on clusters, clusters depend on features, and the features used for the provisional clustering are either genome-wide tiles or a peak set from a related experiment. Tiles (500 bp or 5 kb) avoid the circularity at the cost of a much larger and noisier feature space, and are what ArchR uses for its first dimensionality reduction pass.

## Binarization, and the case against it

For several years the convention was to binarize the peak-by-cell matrix, on the argument that with two alleles and sparse sampling, counts above one are not interpretable and reflect PCR or mapping artefacts. Methods built on that premise include cisTopic's latent Dirichlet allocation, PeakVI's Bernoulli likelihood, and SCALE.

Martens et al. (*Nat. Methods* 2024) argued the convention is wrong, and the argument turns on the read-versus-fragment distinction. Read counts have variance roughly twice the mean, inconsistent with a Poisson, which is what motivated discarding magnitude in the first place; fragment counts are approximately Poisson-consistent. Across datasets more than 65% of non-zero peaks had read counts above one, and in the NeurIPS multiome dataset 74% of non-zero peaks had a count of exactly two with 12% higher. A Poisson VAE on fragment counts outperformed both PeakVI and a binary VAE at reconstructing binarized counts on the 10x datasets and recovered the rare ID2-high myeloid progenitor population better, and improved cell-type separation over cisTopic and the binary VAE in three of four promoter-normalized comparisons. Supporting evidence from the other direction: in NeurIPS, 481 of 3,879 genes (12.4%) showed a significant correlation between promoter fragment count and expression, about 2.5 times the expected rate.

The benefit is depth-dependent. The sci-ATAC-seq3 dataset, roughly 50% sparser than the 10x data, showed no advantage from quantitative modelling, and downsampling confirmed that the gain scales with total fragments. The operational rule: count fragments rather than reads, use a Poisson likelihood where the model permits, and expect binarization to cost nothing on very sparse data.

## TF-IDF and latent semantic indexing

Before count-aware generative models, the standard dimensionality reduction for scATAC was imported from text retrieval, where the data has the same shape: a sparse document-by-term matrix with a long-tailed term frequency distribution (Cusanovich et al., *Science* 2015). Cells are documents, peaks are terms.

Term frequency-inverse document frequency reweights each entry by how informative the peak is. With $C_{ij}$ the count for peak $i$ in cell $j$, $n$ the number of cells, and $d_i = \sum_j \mathbb{1}[C_{ij} > 0]$ the number of cells where peak $i$ is observed:

$$\mathrm{TF}_{ij} = \frac{C_{ij}}{\sum_{i'} C_{i'j}}, \qquad \mathrm{IDF}_i = \log\!\left(1 + \frac{n}{d_i}\right), \qquad M_{ij} = \log\!\left(1 + 10^4\, \mathrm{TF}_{ij}\,\mathrm{IDF}_i\right)$$

The TF term divides out per-cell depth, the IDF term upweights peaks accessible in few cells, and the outer log compresses the result. Signac's default is this form; ArchR offers variants that differ in whether the log is applied inside or outside and whether IDF uses $\log(n/d_i)$ directly. LSI is then a truncated SVD of $M$, and the right singular vectors are the cell embedding.

The first component almost always correlates with sequencing depth. The TF normalization removes depth from the scale of each cell's vector but not from which peaks are observed at all: a deeply sequenced cell has non-zero entries at more peaks, and that pattern is the dominant source of variance. The convention is to drop components whose absolute correlation with $\log$ fragment count exceeds a threshold; ArchR does this automatically with a `corCutOff` parameter, and notes that the first dimension sometimes tracks other technical variation rather than depth, so dropping component 1 by reflex is not a substitute for checking.

```python
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds

def tfidf_lsi(C, n_components=50, scale=1e4, depth_cor_cutoff=0.75):
    """C: sparse (peaks x cells) fragment counts. Returns (cells x k) embedding."""
    C = sp.csc_matrix(C)
    depth = np.asarray(C.sum(axis=0)).ravel()                     # fragments per cell
    d_i = np.asarray((C > 0).sum(axis=1)).ravel()                 # cells per peak
    idf = np.log1p(C.shape[1] / np.maximum(d_i, 1))

    M = C @ sp.diags(1.0 / np.maximum(depth, 1.0))                # TF: scale columns
    M = sp.csr_matrix(sp.diags(idf) @ M) * scale                  # IDF: scale rows
    M.data = np.log1p(M.data)                                     # log on non-zeros only

    U, S, Vt = svds(M.asfptype(), k=n_components)
    order = np.argsort(-S)
    emb = (Vt[order].T * S[order])                                # cells x k

    keep = np.array([abs(np.corrcoef(emb[:, k], np.log1p(depth))[0, 1])
                     < depth_cor_cutoff for k in range(emb.shape[1])])
    return emb[:, keep], S[order], keep
```

Taking the log only on `M.data` keeps the matrix sparse; applying `np.log1p` to a densified matrix on a 300,000-by-100,000 problem is the usual way this pipeline runs out of memory.

The derived quantity used to connect accessibility to transcription is the gene activity score: a weighted sum of fragments over a gene body and some upstream window, with exponential distance weighting in ArchR and simple summation in Signac. It is a crude proxy. scIB found that scRNA integration methods applied to scATAC performed better on peak or window features than on gene activity scores (Ch. 62), which indicates that the score discards accessibility information rather than translating it. Gene activity should be used for label transfer and orientation, not as a stand-in for expression.

## Paired assays

| Assay | Modalities in the same cell | Mechanism | Principal limitation |
|---|---|---|---|
| CITE-seq (Stoeckius et al., *Nat. Methods* 2017) | RNA + surface protein | Oligo-tagged antibodies read as counts alongside cDNA | Ambient antibody background; panel-limited |
| 10x Multiome | RNA + ATAC | Nuclei, dual-indexed | Nuclear RNA only; lower RNA complexity |
| SHARE-seq (Ma et al., *Cell* 2020) | RNA + ATAC | Split-pool barcoding | Throughput traded against per-cell depth |
| ASAP-seq (Mimitou et al., *Nat. Biotechnol.* 2021) | ATAC + protein | Antibody tags compatible with the ATAC workflow | No RNA |
| DOGMA-seq | RNA + ATAC + protein | Permeabilization preserving both | Permeabilization conditions degrade one modality or the other |
| TEA-seq (Swanson et al., *eLife* 2021) | RNA + ATAC + protein | Trimodal on whole cells | Same trade-off, lower yield |
| scNMT-seq (Clark et al., *Nat. Commun.* 2018) | RNA + methylation + accessibility (GpC) | GpC methyltransferase footprinting plus bisulfite | Very low throughput; destructive |
| sn-m3C-seq (Lee et al., *Nat. Methods* 2019) | Methylation + chromosome conformation | In situ ligation followed by bisulfite | Low contact count per cell |

CITE-seq's protein modality has a noise structure unlike RNA. Antibody-derived tags are present in the ambient solution, so every cell receives background counts for every antibody in the panel irrespective of what it expresses, and the background rate is antibody-specific and batch-specific. A cell with zero true expression of a marker has a non-zero expected count. This is why protein data cannot be normalized like RNA and why thresholding on raw counts produces nonsense: the question is not how many counts but whether the count exceeds this cell's background for this antibody.

## Modality integration

### MOFA+

MOFA+ (Argelaguet et al., *Genome Biol.* 2020) is linear factor analysis extended along two axes. Data is organized into views (modalities) and groups (samples, conditions, donors), and for group $g$ and view $m$:

$$Y^{gm} = Z^{g} (W^{m})^{\top} + \varepsilon^{gm}$$

with $Z^g \in \mathbb{R}^{N_g \times K}$ the factor values for the cells in group $g$ and $W^m \in \mathbb{R}^{D_m \times K}$ the feature weights for view $m$, shared across groups. Two levels of sparsity act on these. An automatic relevance determination prior models differential factor activity across views and groups, so a factor can be active in one modality and inactive in another, and inactive factors are pruned; this is the extension over MOFA v1, where ARD applied to weights only. A spike-and-slab prior pushes individual weights and factor values toward zero, so each factor involves a small set of features.

The output that makes the model useful is the variance decomposition $R^2_{gmk}$, the fraction of variance in view $m$ and group $g$ explained by factor $k$. A factor loading on one modality only is modality-specific variation; a factor loading on several is shared, and is the structure that justifies calling the result integration. A factor explaining under about one per cent of variance in every view is noise; ARD usually prunes these, and a factor that survives at low variance is checked against technical covariates — batch, sequencing depth, sample age — before it is interpreted biologically.

Gaussian, Poisson and Bernoulli likelihoods are supported, but non-Gaussian ones use local variational bounds that slow training substantially, and the authors recommend transforming to approximate Gaussianity instead. Inference is mean-field variational Bayes with a GPU stochastic variant using step size $\rho(t) = \tau/(1+\kappa t)^{3/4}$, reported as up to roughly 20-fold faster than standard VI, and efficient only when cells greatly outnumber features.

The constraints are explicit in the paper. The model requires measurements from the same cells, unlike anchor-based methods that align through a shared feature space. It captures only moderate non-linearity. Priors assume feature independence. Highly variable feature selection per view is recommended to avoid one view dominating by sheer dimensionality, which is the practical point: 300,000 peaks against 2,000 genes will produce factors about chromatin regardless of biology.

```python
from mofapy2.run.entry_point import entry_point

ent = entry_point()
ent.set_data_options(scale_views=True, use_float32=True)
ent.set_data_matrix([[rna_g1, rna_g2], [atac_g1, atac_g2]],   # views x groups
                    views_names=["RNA", "ATAC"],
                    groups_names=["healthy", "disease"])
ent.set_model_options(factors=20, spikeslab_weights=True, ard_weights=True,
                      ard_factors=True, likelihoods=["gaussian", "gaussian"])
ent.set_train_options(iter=1000, convergence_mode="slow", gpu_mode=True, seed=1)
ent.build(); ent.run()
ent.save("mofa_model.hdf5")

# Read the variance decomposition before anything else: factor x view x group.
import mofax

m = mofax.mofa_model("mofa_model.hdf5")
print(m.get_r2().pivot_table(index="Factor", columns="View", values="R2").round(2))
```

### totalVI

totalVI (Gayoso et al., *Nat. Methods* 2021) handles CITE-seq by modelling protein background as part of the generative process rather than removing it beforehand. RNA follows the scVI negative binomial with no zero inflation. Each protein count is a two-component negative binomial mixture: a background component with mean $\beta_{nt}$ drawn from a protein-specific, batch-dependent log-normal prior, and a foreground component with mean $\alpha_{nt}\beta_{nt}$ where a network with a ReLU-plus-one output enforces $\alpha_{nt} \geq 1$. That inequality is the whole construction: it guarantees the foreground component has a larger mean than the background component, which is what makes the two components identifiable and lets one be read as background. A sigmoid network outputs the mixture probability $\pi_{nt}$ per cell and protein, so background is estimated per cell from the cell's full latent profile rather than from a global threshold.

The latent $z_n$ has a logistic-normal prior on the simplex (20 dimensions in the paper's experiments), and a single encoder takes RNA counts, protein counts and batch jointly. "Denoised" protein means the expected count with the background component set to zero while retaining foreground uncertainty; differential expression is computed over the distribution of denoised values rather than on a point-estimate matrix, which avoids the bias that denoise-then-test introduces. Reported foreground classification exceeded 0.97 ROC AUC for 9 of 11 markers, and totalVI beat a two-component Gaussian mixture on CD20 and CD28. On RNA alone it performs comparably to scVI, not better: the protein model is the contribution.

### MultiVI

MultiVI (Ashuach, Gabitto et al., *Nat. Methods* 2023) targets mosaic integration, where some cells have RNA and ATAC, some only RNA, and some only ATAC. Each modality has its own encoder producing a batch-corrected multivariate normal latent posterior: negative binomial for RNA with cell-specific scaling and per-gene dispersion, Bernoulli for ATAC with a cell-specific accessibility probability and a region-specific bias, and the totalVI two-component negative binomial for protein. For paired cells the modality latents are averaged into one joint state; unpaired cells use whichever latent they have. A symmetric KL (Jeffreys) penalty between modality latents forces them to align, and an adversarial batch classifier discourages cells from separating by modality. The authors report that alternative weightings and an MMD penalty gave highly similar results.

```python
import scvi, anndata as ad

mdata = scvi.data.organize_multiome_anndatas(adata_paired, adata_rna, adata_atac)
scvi.model.MULTIVI.setup_anndata(mdata, batch_key="modality",
                                 categorical_covariate_keys=["donor"])
m = scvi.model.MULTIVI(mdata,
                       n_genes=(mdata.var["modality"] == "Gene Expression").sum(),
                       n_regions=(mdata.var["modality"] == "Peaks").sum())
m.train(max_epochs=500, lr=1e-4)
mdata.obsm["X_multivi"] = m.get_latent_representation()
imputed_expr = m.get_normalized_expression()        # for ATAC-only cells too
imputed_acc  = m.get_accessibility_estimates()
```

The stated limitation is data volume: the model needs enough cells per modality for each encoder to learn, and underperforms on small datasets. On partially paired trimodal data, PCA achieved a better adjusted Rand index than MultiVI while MultiVI scored better on batch and graph connectivity and silhouette metrics, which is the batch-removal against bio-conservation trade-off from Ch. 62 appearing again.

## Cross-modality imputation and when it fabricates signal

Given a model that shares a latent space across modalities, predicting the unmeasured modality for a cell is a decoder call. The question is what the prediction means.

MultiVI's reported accuracy against raw held-out data is Spearman 0.57 for expression and AUPRC 0.41 for accessibility. Against smoothed reference data the same predictions reach 0.86 and 0.80. Both pairs of numbers come from the same predictions; the difference is entirely in what counts as truth. Raw single-cell data is so sparse that correlation against it is bounded well below one by sampling noise, and smoothing the reference removes variance the prediction was never going to capture. Neither number alone is interpretable, and quoting the smoothed figure as imputation accuracy overstates the case. In the trimodal setting the same paper reports Spearman 0.78 for RNA, 0.73 to 0.76 for ATAC and 0.53 for protein.

Imputation fabricates signal in three identifiable situations.

**The decoder reproduces the latent space, not the measurement.** An imputed value is a function of $z$, so imputed features are deterministic functions of each other given the latent state. Any analysis that treats imputed RNA and imputed ATAC as independent evidence for the same conclusion is counting one measurement twice. This is the mechanism behind spuriously high correlations between imputed accessibility and imputed expression at the same locus, and it is why correlating an imputed modality against the measured one it was imputed from is not a validation.

**Uncertainty is not calibrated where it matters.** MultiVI's uncertainty estimates do track error, but the authors note uncertainty is less informative for expression because it correlates strongly with mean expression level, which is to say it reports how abundant a gene is rather than whether this cell's value is right. About 0.5% of accessibility imputations were high-confidence and high-error; the authors suggest these may reflect false positives or negatives in the raw data, which is possible and also unfalsifiable from the data at hand.

**Features absent from training cannot be imputed, but values for them are still returned.** scArches requires the query to use the reference gene set, with absent genes zero-filled, and reports integration holding with 10 to 25% of genes missing (Ch. 62); for a protein whose expression pattern is not predictable from the transcriptome, the model returns the conditional mean given the latent state, which is a plausible value with no information in it.

The defensible uses are visualization, label transfer, and generating hypotheses to test on measured data. Imputed values should not enter a differential test, a correlation, a regulatory-network inference (Ch. 441) or a communication analysis (Ch. 66). MultiVI's own differential analysis without the observed modality reached Pearson 0.57 for expression log fold-changes and 0.67 for accessibility differences, with 75% of 1,621 significant genes and 86% of 922 significant regions recovered when the held-out data was used, which is a real result and also means a quarter of the gene calls were not reproducible against the measurement.

## Single-cell methylation

Bisulfite conversion deaminates unmethylated cytosine to uracil, read as thymine, leaving methylated cytosine as C. Single-nucleus methods (snmC-seq2 and snmC-seq3, Luo et al.) apply this after nuclei sorting, giving per-cell coverage of a few percent of cytosines at one to several million reads.

The data is a pair of counts per cytosine, methylated and total, which is a binomial observation rather than a count, so the natural feature is a methylation rate over a region with coverage as the weight. The mouse brain atlas (Liu et al., *Nature* 2021) clustered 103,982 nuclei (95,815 neurons: 67,472 excitatory and 28,343 inhibitory; 8,167 non-neuronal) from 45 dissected regions using non-overlapping 100-kb genomic bins with the top 3,000 variable features retained, and gene body ±2 kb regions for annotation. The bin size is set by coverage, not by biology.

The context distinction is load-bearing in brain. mCG is the dominant mammalian context and varies at regulatory elements across cell types. mCH, where H is A, C or T, is abundant in mouse and human brain and essentially neuron-specific. Gene-body mCH is anti-correlated with expression and highly heterogeneous across neuronal types, and Liu et al. report mCH correlating with expression more strongly than mCG, which makes mCH the better clustering feature in neurons and useless elsewhere. mCH also affects MeCP2 binding, the link to Rett syndrome. Pipelines that compute a single methylation rate without separating contexts discard this and, in neurons, throw away the more informative signal.

Methylation is a complementary rather than a redundant readout: it is comparatively stable, so it reports lineage history where transcription reports current state, and scNMT-seq and scM&T-seq exist to measure both in the same cell at the cost of throughput.

## Single-cell Hi-C

Hi-C crosslinks, digests, ligates proximal fragments and sequences the junctions, giving a contact map. The single-cell version (Nagano et al., *Nature* 2013) yields on the order of $10^5$ contacts per cell against a contact space of $\sim10^{10}$ bin pairs at 10 kb resolution, a sparsity regime in which the observed contact matrix per cell is almost entirely unobserved rather than zero, not sparse.

Dip-C (Tan et al., *Science* 2018) adds haplotype resolution by imputing the phase of each contact from linked SNPs and then solving for 3D coordinates, producing per-cell diploid structures rather than contact frequencies. sn-m3C-seq (Lee et al., *Nat. Methods* 2019) measures conformation and methylation in the same nucleus, which supplies the cell-type labels that a contact map alone cannot provide.

Because single-cell contact maps cannot be analysed directly, the field works with aggregated or imputed representations. scHiCluster (Zhou et al., *PNAS* 2019) imputes each cell's map with a linear convolution followed by a random-walk-with-restart over the contact graph, then clusters on the imputed maps. Higashi (Zhang, Zhang and Ma, *Nat. Biotechnol.* 2022) represents the dataset as a hypergraph with cells and genomic bins as nodes and contacts as hyperedges, and learns embeddings by hypergraph representation learning, which lets information be shared across cells without assuming a fixed neighbourhood; Fast-Higashi adds tensor decomposition for scale. Both are imputation methods, and the caveats above apply in full: an imputed contact that supports a loop call is not an observed contact, and the imputation borrows from cells assumed to be similar, which is the conclusion a structural analysis is usually trying to establish.

The honest summary of what single-cell conformation data currently supports is cell-type classification, compartment-level (A/B) assignment, and variability of large-scale organization between cells. Per-cell loop and TAD calls are not supported by the contact counts available.
