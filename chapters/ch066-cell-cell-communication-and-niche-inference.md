# Chapter 66 - Cell-Cell Communication and Niche Inference

- [Resources](#resources)
- [Inference methods](#inference-methods)
  - [CellPhoneDB: permutation on cluster labels](#cellphonedb-permutation-on-cluster-labels)
  - [CellChat: a mass-action score with cofactors](#cellchat-a-mass-action-score-with-cofactors)
  - [NicheNet: from receptor to downstream target genes](#nichenet-from-receptor-to-downstream-target-genes)
  - [Method disagreement](#method-disagreement)
- [Confounding by abundance and depth](#confounding-by-abundance-and-depth)
- [What an inferred interaction does and does not support](#what-an-inferred-interaction-does-and-does-not-support)
- [Niche inference](#niche-inference)

Cell-cell communication inference takes a dissociated single-cell expression matrix with cluster labels and returns a list of ligand-receptor pairs annotated with a sender cluster, a receiver cluster and a score. The computation is uncontroversial. What the output means is not, and the gap between the computation and the biological claim usually attached to it is the subject of this chapter.

The underlying biology has four modes with different physical requirements. Autocrine signalling needs only that a cell express both ligand and receptor. Juxtacrine signalling needs physical contact, so sender and receiver must be adjacent. Paracrine signalling needs the ligand to diffuse a distance set by its size, charge and the extracellular matrix, typically tens to a few hundred micrometres. Endocrine signalling acts through circulation and can connect cells in different organs. A dissociated experiment destroys the information distinguishing the first three and never contained the fourth. Every method below works on co-expression and assigns a mode by database annotation, not by measurement.

## Resources

A communication resource is a list of interactions: a ligand, a receptor, and in the better ones the subunit composition of each when either is a complex, plus a category (secreted, extracellular-matrix, contact) and a pathway assignment.

CellPhoneDB (Efremova et al., *Nat. Protoc.* 2020) is manually curated with explicit subunit composition for heteromeric complexes, which matters because an interaction annotated at the gene level is wrong whenever the functional receptor is a complex: IL-2 signals through a receptor whose composition determines affinity, and scoring *IL2RA* alone misrepresents it. Version 5 (Troulé et al., arXiv:2311.04567) expands the repository by about a third, adds interactions mediated by endocrine hormones and GPCR ligands, adds a differential-expression query mode, and adds the CellSign module, which prioritizes interactions whose downstream transcription-factor activity is detectable in the receiver.

CellChatDB (Jin et al., *Nat. Commun.* 2021) contains 2,021 validated interactions, approximately 60% secreted (paracrine or autocrine), 21% extracellular-matrix-receptor and 19% cell-cell contact, with 48% involving heteromeric complexes and 25% newly curated, organized into 229 signalling pathways. The pathway grouping is what enables its aggregate analyses.

LIANA (Dimitrov et al., *Nat. Commun.* 2022) assembled 16 resources into a common format and measured how much they actually differ. On average only 6.4% of receivers, 5.7% of transmitters and 10.4% of interactions were unique to a single resource, with Cellinker the outlier at 39.3% of its interactions found nowhere else. So the resources overlap heavily in content, yet the top-1000 Jaccard overlap between resources applied to the same data had medians from 0.085 to 0.132 across datasets, overall median 0.119. Modest differences in content produce large differences in output because the scoring functions are sensitive to which genes enter at all.

## Inference methods

### CellPhoneDB: permutation on cluster labels

CellPhoneDB's statistical mode computes, for each ligand-receptor pair and each ordered pair of clusters, the mean of the ligand's mean expression in the sender and the receptor's mean expression in the receiver, restricted to pairs where both genes are expressed in at least a threshold fraction (10% by default) of cells in the respective cluster. Cluster labels are then permuted uniformly at random (1,000 times by default) and the statistic recomputed, giving a null distribution. The p-value is the fraction of permutations whose statistic is at least the observed one.

For a complex, the subunit with the minimum mean expression is used, which encodes the assumption that a complex is limited by its scarcest component. That is the right assumption and it is also the reason dropout propagates: one undetected subunit zeroes the entire interaction.

The null hypothesis being tested is specific and narrow: that this pair's score is no higher than it would be if cluster labels carried no information. It is a test of cluster specificity. It is not a test of whether the interaction occurs.

### CellChat: a mass-action score with cofactors

CellChat computes a communication probability from a Hill function of the ligand-receptor product. Ligand level $L_i$ is the geometric mean of its subunits' expression, so any subunit at zero makes the ligand inactive; receptor level $R_j$ is formed the same way and is then modulated by co-stimulatory and co-inhibitory receptor expression through a linear function. Soluble agonists and antagonists enter through further Hill terms. A cell-proportion factor $n_i n_j / n^2$ weights the score by the sizes of sender and receiver populations. Expression summaries use a trimean, $\tfrac{1}{2}Q_2 + \tfrac{1}{4}(Q_1 + Q_3)$, rather than a mean. Significance comes from permuting group labels, with 100 permutations by default and a $p < 0.05$ cutoff.

Three of these choices have consequences the authors state. The Hill parameters ($K_h = 0.5$ by default, since inputs are scaled to $[0,1]$) lack biological grounding, though results were reported robust within a range. The trimean is more conservative than a truncated mean and drops about 15% more ligand-receptor pairs than a 10% truncated mean, which is why CellChat infers fewer interactions than CellPhoneDB; the authors' argument is that it captures stronger ones. And the explicit cell-proportion term means CellChat's score is by construction a function of cluster size, which is discussed below.

Beyond the per-pair scores, CellChat aggregates: non-negative matrix factorization of the probability array summed along one axis yields outgoing and incoming communication patterns ($W$ gives cell-group loadings, $H$ gives pathway loadings, default five patterns selected by cophenetic and silhouette criteria), and networks are compared by functional similarity (Jaccard overlap of the communications present) and structural similarity (a topology measure combining Jensen-Shannon divergence of network distance distributions and $\alpha$-centrality with weights 0.45, 0.45 and 0.1), then embedded by UMAP and grouped by k-means.

### NicheNet: from receptor to downstream target genes

NicheNet (Browaeys et al., *Nat. Methods* 2020) asks a different question. Rather than scoring co-expression of a ligand and a receptor, it asks whether the genes a ligand is known to regulate are differentially expressed in the receiver population.

A prior model is built by integrating ligand-receptor interactions, intracellular signalling networks and gene regulatory interactions from many sources into one weighted directed graph. A regulatory potential score from each ligand to each target gene is computed by a network-propagation procedure (personalized PageRank from the ligand node), so the score reflects how reachable a target is from a ligand across all paths rather than through one curated chain. Ligand activity is then scored by how well a ligand's vector of target regulatory potentials predicts the observed set of differentially expressed genes in the receiver, using correlation and area-under-the-precision-recall-curve statistics, with the ligands restricted to those expressed in the candidate sender populations.

The shift matters: NicheNet's evidence is a transcriptional response in the receiver, which is downstream of the event being claimed, whereas CellPhoneDB's and CellChat's evidence is only that the two genes are expressed. The cost is that NicheNet inherits the prior network's biases. Well-studied ligands have dense, well-annotated downstream networks and therefore more opportunities to score highly, so ligand activity rankings are correlated with how much literature exists about each ligand. And a transcriptional response consistent with a ligand's signature is consistent with every stimulus that converges on the same pathway.

### Method disagreement

LIANA applied 7 methods and a consensus across 16 resources to six datasets. The top-1000 Jaccard overlap between methods had medians from 0.045 to 0.112, overall median 0.080, with the top-1% comparison similar. Methods that nominally measure the same thing agree on roughly 8% of their top predictions. The authors attribute this mainly to different approaches for scoring cell-cluster-pair specificity, which is to say the disagreement is in the statistic, not the biology.

Robustness tests gave a more encouraging picture in one respect: methods were fairly robust to subsampling cells and to noise in the data and in the resources, with CellChat, CellPhoneDB and SingleCellSignalR highlighted as most robust. Cell-type mislabelling had a stronger effect, and non-selective replacement of resource interactions strongly affected all methods. ESICCC (Luo et al., *Genome Res.* 2023) subsampled from 90% down to 50% of cells across 14 datasets and found median Jaccard above 0.75 at 90% and above 0.5 at 50% for most methods, with methods that model downstream intracellular signalling less stable than those using ligand-receptor pairs alone, which the authors attribute to the greater sensitivity of intracellular signalling responses to cell number.

Because no gold standard exists, LIANA used indirect evaluations. Against cytokine activity in breast cancer (HER2+ and triple-negative), Connectome, the Crosstalk scores and NATMI showed consistent positive trends across both datasets while SingleCellSignalR, logFC Mean, CellChat, CellPhoneDB and the consensus showed negative or absent signal at higher ranks in HER2+. Against spatial co-localization in mouse brain cortex nearly all methods associated with adjacency, most strongly Connectome, logFC Mean and the consensus; in triple-negative breast cancer only the consensus and logFC Mean were consistently positive; in seqFISH data NATMI showed a clear association; in merFISH data no method showed a trend. All methods detected specifically expressed receptor proteins across seven CITE-seq datasets. The authors concluded their analyses cannot identify a definitively best method.

| Method | Statistic | Null | Complex handling | Evidence used |
|---|---|---|---|---|
| CellPhoneDB | Mean of cluster means, expression-fraction filter | 1,000 label permutations | Minimum subunit | Ligand and receptor co-expression |
| CellChat | Hill function of trimean product, cofactor and proportion terms | 100 label permutations | Geometric mean of subunits | Co-expression plus cofactors |
| NicheNet | Ligand activity predicting receiver DE genes | Ranking against other ligands | Via prior network | Downstream transcriptional response |
| NATMI | Expression product and specificity-weighted edges | None by default | Varies by resource | Co-expression |
| LIANA consensus | Robust rank aggregation over methods | Each method's own filter | Inherited | Aggregate |

## Confounding by abundance and depth

Two confounders are structural rather than incidental, and neither is addressed by the standard permutation test.

**Cluster size.** The permutation null preserves cluster sizes, so a size effect in the statistic is preserved in the null and does not inflate p-values directly. It does affect power asymmetrically: the sampling variance of a cluster mean scales as $1/n_k$, so a 50-cell cluster has a wide null distribution and a 5,000-cell cluster a narrow one, and the same true effect size reaches significance in the large cluster and not in the small one. The resulting interaction network is denser among abundant cell types for reasons of statistical power alone. CellChat additionally multiplies by $n_i n_j / n^2$, making the score itself monotone in cluster size, which is defensible as a model of mass action in tissue and indefensible when cluster sizes reflect dissociation survival rather than tissue composition. Neutrophils and adipocytes are systematically depleted by dissociation; their low abundance in the data is a protocol artefact and propagates into any abundance-weighted score.

**Sequencing depth.** This one does inflate significance, and the mechanism is worth stating precisely. Cell types differ systematically in total RNA content: plasma cells, hepatocytes and megakaryocytes have far more mRNA than lymphocytes, and median UMI count per cell differs several-fold between clusters in a typical dataset. Library-size normalization divides by the total, which removes the scale but not the detection asymmetry: a high-depth cell has non-zero counts at more genes, so its expression fraction is higher for every gene at a given true abundance. Both the expression-fraction filter and the mean over a cluster are therefore functions of depth.

Under the uniform label permutation, every permuted cluster receives a depth distribution drawn from the pooled population. For a genuinely high-depth cluster, the permuted null is built from cells with lower average depth than the real cluster, so the observed statistic exceeds the null partly because of depth. The result is that interactions involving high-RNA-content cell types are called significant more often, independently of biology, and the effect applies to the sender and receiver sides simultaneously.

The fix is to permute within strata of library size, so each permuted cluster has the same depth composition as the real one. The null then tests cluster identity holding depth fixed, which is the hypothesis of interest.

```python
import numpy as np

def _cluster_stats(X, labels, n_types):
    """X: (cells x genes) library-size-normalized, log1p. Returns means, fractions."""
    means = np.zeros((n_types, X.shape[1]), dtype=np.float32)
    frac = np.zeros((n_types, X.shape[1]), dtype=np.float32)
    for t in range(n_types):
        m = labels == t
        if m.sum() == 0:
            continue
        means[t] = X[m].mean(0)
        frac[t] = (X[m] > 0).mean(0)
    return means, frac

def _lr_statistic(means, lig, rec):
    """Mean-of-means score for every (sender, receiver, pair). Returns (T, T, P)."""
    L = means[:, lig]                               # (T, P) ligand in sender
    R = means[:, rec]                               # (T, P) receptor in receiver
    return 0.5 * (L[:, None, :] + R[None, :, :])

def _permute_stratified(labels, depth, n_strata, rng):
    """Permute labels within quantile strata of log library size."""
    ld = np.log1p(depth)
    edges = np.quantile(ld, np.linspace(0, 1, n_strata + 1))[1:-1]
    strat = np.searchsorted(edges, ld)
    out = np.empty_like(labels)
    for s in np.unique(strat):
        idx = np.flatnonzero(strat == s)
        out[idx] = labels[rng.permutation(idx)]
    return out

def lr_permutation_test(X, labels, depth, lig, rec, n_types,
                        n_perm=1000, min_frac=0.10, n_strata=1, seed=0):
    """Permutation test for ligand-receptor cluster specificity.

    n_strata=1 reproduces the uniform CellPhoneDB null.
    n_strata>1 gives a depth-matched null: labels are shuffled only within
    quantile strata of log library size, so each permuted cluster keeps the
    depth composition of the real cluster.
    Returns p-values (T, T, P) and the observed statistic.
    """
    rng = np.random.default_rng(seed)
    means, frac = _cluster_stats(X, labels, n_types)
    obs = _lr_statistic(means, lig, rec)

    # expressed-fraction filter, applied on the sender and receiver sides
    ok = (frac[:, lig][:, None, :] >= min_frac) & (frac[:, rec][None, :, :] >= min_frac)
    obs = np.where(ok, obs, 0.0)

    ge = np.zeros_like(obs, dtype=np.int32)
    for _ in range(n_perm):
        pl = (_permute_stratified(labels, depth, n_strata, rng) if n_strata > 1
              else labels[rng.permutation(len(labels))])
        pm, _ = _cluster_stats(X, pl, n_types)
        ge += (_lr_statistic(pm, lig, rec) >= obs)
    p = (ge + 1.0) / (n_perm + 1.0)
    return np.where(ok, p, 1.0), obs
```

Running the function with `n_strata=1` and `n_strata=20` on the same data and comparing the number of significant interactions per cell type against that cell type's median UMI count is a diagnostic worth performing once per dataset. A rank correlation between the two under the uniform null that disappears under the stratified null localizes the inflation.

Three further controls belong in any serious analysis.

Ambient RNA (Ch. 60) is the specific killer for this application. Highly expressed secreted ligands from an abundant population leak into every droplet, so a ligand appears expressed in clusters that never transcribed it, and the apparent sender-receiver pair is a soup artefact. Running the analysis before and after CellBender or SoupX correction, and discarding interactions whose significance does not survive, removes a category of false positive that no permutation test can detect, because the ambient signal is genuinely present in the counts.

Imputed or denoised expression must not be used. Smoothing over a kNN graph makes neighbouring cells more similar, which inflates co-expression within clusters and across clusters that are adjacent in expression space; the inference then recovers the smoothing kernel. The same applies to cross-modality imputation (Ch. 64).

A negative control of permuted cluster labels run through the whole pipeline, including the resource lookup, reveals how much of the output is produced by the procedure rather than the data.

## What an inferred interaction does and does not support

The claim an inference supports: in this dataset, under this clustering, the ligand's transcript is detected in cluster A at a level and frequency higher than expected if cluster labels were uninformative, and the receptor's transcript likewise in cluster B.

Everything beyond that requires additional evidence. The gaps, in order of severity.

**Co-expression in dissociated data is not contact.** For a juxtacrine interaction such as Notch-Delta or a contact-dependent checkpoint pair, the biological claim requires the two cells to touch. Dissociation destroys that information. Two clusters can co-express a contact-dependent pair and reside in different anatomical compartments, and nothing in the data distinguishes this from apposition. Of CellChatDB's interactions, 19% are annotated as cell-cell contact, and for those the dissociated inference is uninformative about the only condition that matters.

**Transcript is not protein.** All the resources' annotations are at the gene level and all the scores are over mRNA. Translation efficiency varies over orders of magnitude between transcripts; secreted ligands require processing, trafficking and often proteolytic activation; receptors require surface localization. CellChat's authors state this plainly as a limitation. CITE-seq (Ch. 64) can check the receptor side for the proteins in a panel, which is the evidence LIANA used, but the ligand side mostly cannot be checked this way because secreted proteins are not retained on the cell.

**Expression is not activity.** A receptor can be expressed and desensitized, internalized, or occupied by an antagonist. A ligand can be expressed and sequestered by decoy receptors or by the extracellular matrix. NicheNet's downstream-response formulation partly addresses this, at the cost of being unable to attribute the response to a specific ligand when several converge on one pathway.

**The statistic tests specificity, not occurrence.** A ubiquitously expressed ligand-receptor pair that mediates real and important signalling between every cell type in the tissue scores as non-significant, because the null hypothesis it fails to reject is that the pair is not cluster-specific. Absence from a significant-interaction list is not evidence of absence of signalling.

**The result is conditional on the clustering.** Every method operates on cluster-level summaries, so the clustering resolution determines what can be found (Ch. 61). Mislabelling had the strongest effect of any perturbation LIANA tested. A communication network computed at resolution 0.5 and one computed at resolution 2.0 are different networks, and neither is more correct.

**Distance is never modelled.** LIANA's authors note that the methods do not account for translation, processing, secretion or diffusion, and miss long-distance endocrine signalling entirely. There is no notion of how far a ligand travels, so a paracrine prediction between two populations separated by a millimetre is scored identically to one between adjacent cells.

**Benchmarks cannot separate co-expression from communication.** The LIANA authors state this of their own evaluations: the benchmarks "cannot distinguish simple co-expression from actual CCC events".

Stating the result in these terms is not pedantry. The usual failure is a figure of a circular interaction plot presented as a signalling network, with arrows implying directed causal flow that the underlying statistic does not support. The honest phrasing is that a set of ligand-receptor pairs shows cluster-specific co-expression consistent with the hypothesis of signalling between these populations, and that testing it requires spatial data, protein measurement, or perturbation.

## Niche inference

The route out of most of the problems above is spatial measurement, which supplies the one piece of information dissociation destroys. Spatial platforms and their resolution trade-offs are covered in Ch. 67, deconvolution of spot-level data into cell-type composition in Ch. 69, spatial domain detection in Ch. 70, and spatial foundation models in Ch. 71. What those methods change for communication inference is specific.

**A co-localization prior.** With cell positions available, an interaction can be restricted to cluster pairs that are actually adjacent, and the neighbourhood graph becomes a filter on the candidate list rather than an afterthought. CellChat v2 incorporates spatial proximity in this way, bounding paracrine interactions by a distance derived from the platform's spot or cell spacing.

**Explicit distance and competition.** COMMOT (Cang et al., *Nat. Methods* 2023) formulates communication as collective optimal transport over spatial positions: ligand amounts and receptor amounts at each spot are the marginals, the cost is a function of Euclidean distance (squared or exponential), each ligand-receptor pair carries its own spatial range beyond which the cost is infinite, non-binding pairs carry infinite cost, and heteromeric species are represented by their minimum subunit. Because the marginals are unnormalized amounts rather than probabilities and untransported mass is penalized, absolute abundance stays comparable across species and the total transported signal cannot exceed what is present. All pairs are optimized jointly, so competition is represented: a strong interaction with one partner reduces the signal available to others. Entropy regularization reduces the problem to a case of unbalanced optimal transport solved by stabilized Sinkhorn iteration. The authors state that false positives remain inherently possible because the measurement is mRNA, that protein modification and cleavage are not modelled, and that the per-pair spatial range is hard to estimate, recommending a uniform large limit for screening followed by refinement.

**Niche as a predictive covariate.** NCEM (Fischer, Schaar and Theis, *Nat. Biotechnol.* 2023) reframes the question as whether a cell's expression is predicted by the composition of its neighbourhood in the spatial graph, fitting node-centric expression models (linear and graph-neural-network variants) with the cell's own type and its neighbourhood as inputs and reading communication effects off the fitted dependence. This tests a consequence of signalling (neighbour-dependent expression) rather than a precondition (co-expression), which is a stronger design. MISTy (Tanevski et al., *Genome Biol.* 2022) decomposes the variance of each marker into an intraview (the cell's own other markers), a juxtaview (immediate neighbours) and a paraview (a distance-weighted broader neighbourhood), and reports how much each contributes, which quantifies whether neighbourhood matters at all before any interaction is named.

Spatial data does not remove the transcript-versus-protein gap, the dependence on resource content, or the clustering dependence, and image-based platforms add segmentation error (Ch. 68) as a new confounder that assigns transcripts to the wrong cell and thereby manufactures co-expression at exactly the boundaries where contact-dependent signalling would be claimed. Segmentation error and juxtacrine inference have the same spatial signature, which is the central open problem for spatially resolved communication analysis.
