# Chapter 60 - Single-Cell RNA-seq Preprocessing

- [Protocols and what they constrain](#protocols-and-what-they-constrain)
- [From reads to a count matrix](#from-reads-to-a-count-matrix)
  - [The alevin UMI-resolution graph](#the-alevin-umi-resolution-graph)
  - [Cell Ranger and alevin-fry in practice](#cell-ranger-and-alevin-fry-in-practice)
- [Empty-droplet calling](#empty-droplet-calling)
- [Ambient RNA correction](#ambient-rna-correction)
- [Doublet detection](#doublet-detection)
- [QC thresholds and their downstream effect](#qc-thresholds-and-their-downstream-effect)

A single-cell RNA-seq count matrix is not an observation. It is the output of a pipeline that decided which barcodes correspond to cells, which reads correspond to original molecules, how much of each cell's signal came from free-floating RNA in the suspension, and which barcodes contain two cells rather than one. Each decision has a default, each default is wrong for some samples, and the errors propagate into every downstream conclusion in a direction that is predictable once the mechanism is understood. Preprocessing is where most published single-cell artifacts are created.

## Protocols and what they constrain

Three families of protocol dominate, and the choice determines what the matrix can support.

**Droplet protocols** co-encapsulate a cell and a barcoded bead in a water-in-oil emulsion. 10x Genomics Chromium (Zheng et al., *Nat. Commun.* 2017), Drop-seq (Macosko et al., *Cell* 2015) and inDrop (Klein et al., *Cell* 2015) share the architecture: one read of the pair carries a cell barcode and a unique molecular identifier, the other carries cDNA from the 3' or 5' end of the transcript. Throughput is thousands to tens of thousands of cells per channel at a few tens of thousands of reads per cell. Coverage is confined to a few hundred bases at one end of the transcript, which makes isoform-level analysis impossible (Ch. 59) and makes the count a count of molecules, since UMIs remove amplification bias.

**Combinatorial indexing** replaces physical isolation with repeated split-pool barcoding of fixed cells or nuclei: sci-RNA-seq3 (Cao et al., *Nature* 2019), SPLiT-seq (Rosenberg et al., *Science* 2018) and the Parse Biosciences implementation. Barcode uniqueness is probabilistic rather than physical, scaling to millions of cells per experiment at low depth, with a collision rate set by the number of barcode rounds and the number of cells per well. Doublets here are barcode collisions rather than co-encapsulation events, and their rate is calculable from the loading design.

**Plate protocols** sort individual cells into wells. Smart-seq2 (Picelli et al., *Nat. Protoc.* 2014) gives full-length coverage with no UMI, so counts are read counts carrying amplification bias; Smart-seq3 (Hagemann-Jensen et al., *Nat. Biotechnol.* 2020) adds a 5' UMI tag to a tunable fraction of reads while keeping internal reads for full-length coverage, detecting up to 150,000 unique molecules in a HEK293T cell and roughly a thousand more genes per cell than Smart-seq2 in T and B cells sampled to 100k reads. The full-length coverage is what makes isoform-level single-cell analysis possible at all, though only partially: in mouse fibroblasts 53% of reconstructed molecules were assignable to a single isoform, falling to 41% for multi-isoform genes. Throughput is hundreds of cells and cost per cell is two to three orders of magnitude above droplet methods.

| Family | Cells per run | Coverage | UMI | Dominant artifact |
|---|---|---|---|---|
| Droplet (10x, Drop-seq, inDrop) | $10^3$-$10^5$ | 3' or 5' tag | yes | ambient RNA, empty droplets, co-encapsulation doublets |
| Combinatorial indexing (sci, SPLiT-seq, Parse) | $10^5$-$10^7$ | 3' tag (or random priming) | yes | barcode collisions, low depth per cell |
| Plate (Smart-seq2/3, CEL-seq2, mcSCRB-seq) | $10^2$-$10^3$ | full length (SS2/3) or 3' | SS3, CEL-seq2 yes; SS2 no | amplification bias (no UMI), well-level index hopping |

Nuclei rather than whole cells (snRNA-seq) are used where dissociation destroys the cell type, as for adult neurons, cardiomyocytes and adipocytes. The consequences for preprocessing are specific: nuclear RNA is dominated by unspliced pre-mRNA, so intronic reads must be counted rather than discarded; total RNA per nucleus is an order of magnitude below a whole cell, which compresses the separation between cell-containing and empty droplets; and the mitochondrial fraction is near zero, which inverts the usual QC heuristic.

## From reads to a count matrix

The read structure on 10x 3' v3 is a 16 bp cell barcode and a 12 bp UMI on read 1, cDNA on read 2. Three operations convert this to counts.

**Barcode correction.** Observed barcodes are matched against the protocol's fixed whitelist, distributed with Cell Ranger as `737K-august-2016.txt` for v2 and `3M-february-2018.txt` for v3. A barcode absent from the whitelist but within Hamming distance 1 of exactly one whitelist entry is corrected to it; where it is within distance 1 of several, the correction is weighted by the observed abundance of the candidates and the base-call quality at the mismatched position. Barcodes not correctable are discarded. Errors at this stage split a real cell's reads across several barcodes, creating low-count barcodes that look like ambient-only droplets.

**Alignment and gene assignment.** Cell Ranger uses STAR (Ch. 57) against a pre-built reference, then assigns reads to genes by overlap with annotated exons (and, with `--include-introns`, introns, which has been the default since Cell Ranger 7.0). alevin-fry uses salmon's selective alignment or a structurally constrained pseudoalignment mode against a transcriptome-space reference.

**UMI deduplication.** Reads sharing a cell barcode, a UMI and a gene are one molecule. The naive implementation, exact UMI matching, overcounts, because a sequencing error in a UMI creates a spurious second molecule, and the error rate times the number of reads per molecule makes this a percents-level inflation. UMI-tools (Smith et al., *Genome Res.* 2017) introduced the directional method: build a graph on UMIs within a gene, connect $u \to v$ when they are at edit distance 1 and $\mathrm{count}(u) \ge 2\,\mathrm{count}(v) - 1$, and count connected components rather than nodes, the asymmetry encoding that errors generate less abundant variants of more abundant molecules.

### The alevin UMI-resolution graph

Alevin (Srivastava et al., *Genome Biol.* 2019) generalizes this to the case where a read does not determine its gene. Vertices are pairs $(u, T_i)$ of a UMI and the transcript equivalence class that read mapped to, carrying a count $c_i$. A directed edge $v_i \to v_j$ is added when the counts satisfy the directional inequality, the transcript sets intersect ($|T_i \cap T_j| > 0$), and the UMIs are at Hamming distance 1; where no directed edge applies but the UMIs are within Hamming distance 1 and the sets intersect, a bidirected edge is added. After edge construction the counts are discarded.

A **monochromatic arborescence** is a rooted tree in this graph, reachable from its root along directed edges, whose vertices' transcript sets have a non-empty common intersection, so a single transcript can label the whole tree. Each such tree corresponds to one pre-PCR molecule. Deduplication is therefore a minimum cover of the graph by vertex-disjoint monochromatic arborescences, which is NP-hard: the paper gives a reduction from dominating set in which each undirected edge becomes bidirected and each node is labelled with its own index plus its neighbours', so that a dominating set of size $k$ corresponds exactly to a cover by $k$ monochromatic arborescences.

The heuristic is greedy, run independently on each weakly connected component: from every vertex and each of its candidate transcript labels, breadth-first search for the largest arborescence that label can form; take the largest found; remove its vertices and incident edges; repeat.

```rust
use std::collections::{HashSet, VecDeque};

pub struct Pug {
    /// Transcript-equivalence-class label set for each vertex, sorted.
    pub labels: Vec<Vec<u32>>,
    /// Directed adjacency (a bidirected edge appears in both directions).
    pub out: Vec<Vec<usize>>,
}

/// Greedy cover of one weakly connected component by monochromatic
/// arborescences. Returns one (root, transcript_label, vertices) per molecule.
pub fn greedy_cover(g: &Pug, component: &[usize]) -> Vec<(usize, u32, Vec<usize>)> {
    let mut alive: HashSet<usize> = component.iter().copied().collect();
    let mut molecules = Vec::new();

    while !alive.is_empty() {
        let mut best: Option<(usize, u32, Vec<usize>)> = None;

        for &root in alive.iter() {
            for &label in &g.labels[root] {
                // BFS over vertices that are alive and carry `label`.
                let mut seen: HashSet<usize> = HashSet::new();
                seen.insert(root);
                let mut queue = VecDeque::from(vec![root]);
                let mut tree = vec![root];
                while let Some(v) = queue.pop_front() {
                    for &w in &g.out[v] {
                        if seen.contains(&w) || !alive.contains(&w) {
                            continue;
                        }
                        if g.labels[w].binary_search(&label).is_err() {
                            continue;
                        }
                        seen.insert(w);
                        tree.push(w);
                        queue.push_back(w);
                    }
                }
                let better = match &best {
                    None => true,
                    Some((_, _, t)) => tree.len() > t.len(),
                };
                if better {
                    best = Some((root, label, tree));
                }
            }
        }

        let (root, label, tree) = best.expect("non-empty component has a cover");
        for v in &tree {
            alive.remove(v);
        }
        molecules.push((root, label, tree));
    }
    molecules
}
```

Each resolved arborescence is then assigned a gene: if the transcripts that could have coloured it all belong to one gene, that gene gets one deduplicated UMI; if they span several genes, the molecule enters an EM over gene-level equivalence classes, structurally the same as the transcript-level EM of Ch. 57 but without an effective-length correction, since 3'-tagged protocols show no length dependence.

### Cell Ranger and alevin-fry in practice

```bash
# Cell Ranger 8.x, 10x 3' v3/v4
cellranger count --id=sample_A \
    --transcriptome=/ref/refdata-gex-GRCh38-2024-A \
    --fastqs=/data/fastq/sample_A \
    --sample=sample_A \
    --create-bam=true \
    --include-introns=true \
    --localcores=16 --localmem=96
```

Cell Ranger emits `raw_feature_bc_matrix` (all whitelist barcodes) and `filtered_feature_bc_matrix` (called cells). Only the raw matrix is a valid input to empty-droplet calling or ambient correction, since both need the ambient-only barcodes that the filtered matrix removes. Since v3 the cell caller combines an order-of-magnitude threshold on the high-count barcodes with an EmptyDrops-style test on the remainder.

```bash
# alevin-fry with a splici reference (spliced transcripts + flanked introns)
pyroe make-splici /ref/GRCh38.primary_assembly.genome.fa \
    /ref/gencode.v47.annotation.gtf 91 splici_ref --flank-trim-length 5
salmon index -t splici_ref/splici_fl86.fa -i splici_idx -p 16 --sparse

salmon alevin -i splici_idx -l ISR -p 16 --chromiumV3 --sketch \
    -1 sample_R1.fq.gz -2 sample_R2.fq.gz \
    --tgMap splici_ref/splici_fl86_t2g_3col.tsv -o alevin_map

alevin-fry generate-permit-list -d fw -i alevin_map --unfiltered-pl 3M-february-2018.txt -o fry_quant
alevin-fry collate -r alevin_map -i fry_quant -t 16
alevin-fry quant -i fry_quant -m splici_ref/splici_fl86_t2g_3col.tsv \
    -r cr-like-em -t 16 --use-mtx -o fry_quant/counts
```

The splici reference (spliced transcripts plus flanking-trimmed intronic sequence) prevents intronic reads from being forced onto spliced transcripts, which matters for any nuclear or partly nuclear preparation. USA mode reports unspliced, spliced and ambiguous counts separately; in a mouse pancreas dataset the ratio was 0.125 : 0.806 : 0.069 (He et al., *Nat. Methods* 2022). UMI resolution strategies trade bias for completeness: `cr-like` discards a UMI with no unique top gene, matching Cell Ranger; `cr-like-em` allocates tied UMIs by EM over gene-and-splicing-status classes, recovering reads from paralogues at the cost of fractional counts.

Resource use differs by roughly an order of magnitude. On single-nucleus data with 16 threads on a 44-core Xeon E5-2699 v4, STARsolo 2.7.9a required about 2.6 times the runtime and 6.3 times the memory of alevin-fry 0.4.0 with a sparse index, and kallisto|bustools (kb\_python 0.26.0) about 4.1 times the runtime and 13.1 times the memory; the sparse splici index stayed under 8 GB across all datasets, against roughly 10 GB for the dense variant on a recent human reference. Cell Ranger was excluded from that benchmark as closed-source since v3 and more demanding than STARsolo, which produces nearly identical results.

## Empty-droplet calling

Most barcodes in a raw matrix contain no cell. At 10x loading concentrations, droplets outnumber cells by orders of magnitude, and every droplet contains ambient RNA from lysed cells, so every barcode has a non-zero count. The problem is separating barcodes whose counts are cell-derived from barcodes whose counts are ambient.

The historical approach is the **knee**: rank barcodes by total count, plot $\log$ total against $\log$ rank, and cut at the inflection. This works when cells have uniformly high RNA content and fails when they do not. A cell type with a tenth the RNA of its neighbours sits below the knee and is deleted, which is how entire populations (platelets, neutrophils, small lymphocytes, damaged-but-real cells) disappear from atlases.

**EmptyDrops** (Lun et al., *Genome Biol.* 2019) replaces the threshold with a test. Barcodes with total count $t_b \le T$ (default $T = 100$) are assumed empty and their counts summed per gene to form the ambient vector $A$, converted to proportions $\tilde{p}_g$ by Good-Turing estimation (edgeR's `goodTuringProportions`), which assigns non-zero proportion to genes absent from the ambient pool and so avoids infinite log-likelihood terms. Conditional on its total $t_b$, a barcode's counts under the null follow a Dirichlet-multinomial with $\alpha_g = \alpha \tilde{p}_g$, where $\alpha$ is fitted by maximum likelihood on the low-count barcodes with $\tilde{p}$ treated as known:

$$P(\mathbf{y}_b \mid t_b) = \frac{t_b!\,\Gamma(\alpha)}{\Gamma(t_b + \alpha)}\prod_g \frac{\Gamma(y_{bg} + \alpha\tilde{p}_g)}{y_{bg}!\,\Gamma(\alpha \tilde{p}_g)}.$$

The test statistic is the barcode's own null log-likelihood $L_b$: a barcode whose composition deviates from ambient has low likelihood under it. Since the null distribution of $L_b$ depends on $t_b$ and has no closed form, the $p$-value is Monte Carlo. For $R$ iterations, simulate $\mathbf{y}'_{bi}$ from the Dirichlet-multinomial at size $t_b$, compute $L'_{bi}$, and set

$$P_b = \frac{R_b + 1}{R + 1}, \qquad R_b = \#\{i : L'_{bi} \le L_b\},$$

with the $+1$ terms following Phipson and Smyth so that no $p$-value is exactly zero. Separately, a spline is fitted to $\log t_b$ against log-rank and the knee located at minimum signed curvature; barcodes with $t_b$ above the knee value $U$ are retained regardless of their $p$-value, with their $p$-values set to zero so they enter multiple testing as known positives. Benjamini-Hochberg is applied at a default FDR of 0.1% over barcodes with $t_b > T$ only.

```python
import numpy as np
from scipy.special import gammaln

def good_turing_proportions(ambient_counts):
    """Simple Good-Turing smoothing of per-gene ambient proportions."""
    counts = np.asarray(ambient_counts, dtype=np.int64)
    total = counts.sum()
    # Frequency of frequencies; N1 is the mass reserved for unseen genes.
    freq = np.bincount(counts)
    n1 = freq[1] if freq.size > 1 else 0
    unseen_mass = n1 / total if total > 0 else 0.0
    n_zero = int((counts == 0).sum())
    p = np.empty(counts.shape, dtype=np.float64)
    nz = counts > 0
    p[nz] = counts[nz] / total * (1.0 - unseen_mass)
    p[~nz] = (unseen_mass / n_zero) if n_zero else 0.0
    return p / p.sum()

def dm_loglik(y, alpha_p, total):
    """Dirichlet-multinomial log-likelihood, dropping the constant log(t!)."""
    a0 = alpha_p.sum()
    nz = y > 0
    return (gammaln(a0) - gammaln(total + a0)
            + np.sum(gammaln(y[nz] + alpha_p[nz]) - gammaln(alpha_p[nz])
                     - gammaln(y[nz] + 1.0)))

def fit_alpha(low_counts, p_hat, grid=None):
    """ML estimate of the Dirichlet concentration from ambient barcodes."""
    if grid is None:
        grid = np.exp(np.linspace(np.log(0.01), np.log(1e4), 60))
    best, best_ll = grid[0], -np.inf
    for a in grid:
        ap = a * p_hat
        ll = sum(dm_loglik(y, ap, y.sum()) for y in low_counts)
        if ll > best_ll:
            best, best_ll = a, ll
    return best

def emptydrops_pvalue(y, p_hat, alpha, n_iter=10000, rng=None):
    """Monte Carlo p-value for one barcode under the ambient null."""
    rng = rng or np.random.default_rng(0)
    total = int(y.sum())
    obs = dm_loglik(np.asarray(y, dtype=np.float64), alpha * p_hat, total)
    hits = 0
    for _ in range(n_iter):
        probs = rng.dirichlet(alpha * p_hat)
        sim = rng.multinomial(total, probs).astype(np.float64)
        if dm_loglik(sim, alpha * p_hat, total) <= obs:
            hits += 1
    return (hits + 1) / (n_iter + 1)
```

In the published simulations, EmptyDrops recovered more cells than both the knee rule and Cell Ranger's quantile method in large and small populations, while holding the false discovery rate at or below nominal; Cell Ranger and the knee method detected large cells but failed to recover small ones. On real data the barcodes EmptyDrops uniquely recovered formed coherent clusters, including monocytes and platelet-like cells in PBMCs and a putative interneuron population in a 900-cell brain dataset, with over a thousand additional cells recovered in neuronal datasets.

The method's failure mode is structural. The ambient profile is estimated from low-count barcodes, so a sample where the ambient pool is dominated by one lysed cell type produces an ambient profile resembling that type, and real cells of that type have *high* likelihood under the null and are rejected as empty. The same logic applies to a population whose expression profile is close to the suspension average. In snRNA-seq, where total counts per nucleus are low, the separation between the ambient regime and the cell regime narrows and $T = 100$ may exceed real nuclei, so the threshold has to be lowered and the result inspected.

## Ambient RNA correction

Calling a barcode a cell does not remove the ambient RNA inside it. In species-mixing experiments, cross-species transcripts are roughly 1% of a droplet's counts (Young and Behjati, *GigaScience* 2020), which the authors describe as a lower bound since only cross-species contamination is detectable; the correlation between a channel's background profile and its cell profiles ranged from 0.71 to 0.96 with median 0.86, so most ambient counts are indistinguishable from real expression by composition alone.

**SoupX** estimates the contamination fraction directly. The background profile is the pooled gene proportions of droplets below an empty threshold (any threshold below 100 UMIs correlated well with the true background, best below 10). Observed counts in a cell are modelled as endogenous plus background, with background following the same gene proportions in every cell, and the contamination fraction $\rho_c$ is estimated from genes with assumed zero endogenous expression in that cell, haemoglobin genes in non-erythroid cells being the canonical example. The automated procedure finds cluster markers, estimates $\rho$ from cells of clusters where each strong marker is not a marker, and takes the mode of the pooled estimates, the reasoning being that incorrect estimates scatter while correct ones concentrate. Correction subtracts the expected background counts, carried out at cluster level and redistributed to cells in proportion to size when cluster labels are available. After correction, cross-species expression fell by at least twofold and usually about tenfold.

**CellBender** `remove-background` (Fleming et al., *Nat. Methods* 2023) replaces the point estimate with a generative model fitted by stochastic variational inference. Each droplet $n$ carries a latent low-dimensional cell state $z_n$ mapped by a decoder network to an expression prior $\chi_{ng}$ with a global overdispersion $\Phi$; a cell-presence indicator $y_n \in \{0,1\}$ with posterior probability $q_n$; a droplet capture efficiency $\epsilon_n$; separate cell and droplet size factors; a learnable ambient profile; and a barcode-swapping rate $\rho_n$ modulated by the droplet's total captured molecules and the dataset-wide pseudo-bulk profile. Noise counts are Poisson with a rate combining the ambient and barcode-swapping terms; cell counts are negative binomial with a rate depending on $\epsilon_n$, $(1-\rho_n)$, $y_n$, the cell size factor and $\chi_{ng}[z_n]$. Output counts never exceed the raw counts and are taken from the noise posterior; because the MAP estimator underestimates noise for genes at low ambient levels, the default estimator solves a constrained multiple-choice knapsack problem. Denoising aggressiveness is set by a nominal false positive rate that upper-bounds aggregate removed signal. On the hgmm12k human-mouse mixing dataset, the median off-target counts per cell fell from 225 raw to 19 at the default nFPR of 0.01 and to 4 at nFPR 0.1. Cell calling is performed jointly, which is why CellBender both replaces and subsumes an EmptyDrops step. Doublets did not noticeably degrade denoising in simulation (TPR 0.750, FPR 0.041), and gains were smaller on already-clean data.

Both methods remove real signal when the ambient profile resembles a real cell type, which is the usual case. SoupX's correction is proportional, so a gene that is both highly expressed in the suspension and genuinely expressed in a rare population loses signal from that population in proportion to its ambient abundance; CellBender's per-gene over-removal is precisely what its posterior regularization is designed to bound, and what the nFPR parameter trades against. Neither should be run and then followed by a differential-expression test treating the corrected matrix as raw counts: the corrected values are posterior estimates, not counts, and their variance structure no longer matches a negative-binomial likelihood (Ch. 58).

## Doublet detection

A doublet is two cells in one droplet. The expected number grows as the square of the number of cells captured, since the probability that a droplet containing one cell contains a second is proportional to the cell concentration; 10% to 20% doublets is common in current experiments (Germain et al., *F1000Research* 2021). Doublets form apparent intermediate cell types, which is the worst possible artifact: an intermediate state between two lineages is exactly what a trajectory analysis (Ch. 65) is looking for.

The useful distinction is **heterotypic** versus **homotypic**. A doublet of two different cell types produces a transcriptome unlike either and can present as a spurious population; a doublet of two cells of the same type looks like a singlet with twice the library size and is both hard to detect and largely harmless.

All current methods share one idea: simulate doublets by summing pairs of observed cells, embed real and simulated cells together, and score each real cell by its proximity to simulated doublets.

**Scrublet** (Wolock et al., *Cell Syst.* 2019) simulates doublets from random pairs, projects real and simulated cells into a shared PCA space, and sets each cell's score to the fraction of its $k$ nearest neighbours that are simulated doublets, adjusted for the simulation ratio. The threshold is read off the bimodality of the score histogram, which requires that the histogram actually be bimodal; where it is not, the automatic threshold is arbitrary and should be set manually.

**DoubletFinder** (McGinnis et al., *Cell Syst.* 2019) computes an analogous proportion of artificial nearest neighbours (pANN), selects the neighbourhood size by a sweep maximizing a bimodality coefficient, and requires the expected doublet rate as an input, which it uses to convert scores into calls. Supplying the wrong expected rate shifts the calls directly.

**scDblFinder** (Germain et al., 2021) adds supervision. Artificial doublets are generated from droplets with library sizes between the 5th and 95th percentiles, about 75% by summing two droplets' counts and the rest by Poisson resampling of the halved sum, with cluster-based reweighting by cluster median library size. Features per droplet are the proportion of artificial doublets among its nearest neighbours at several neighbourhood sizes plus a distance-weighted ratio, principal component projections, library size, number of detected features, and co-expression scores. Gradient-boosted trees are trained to separate artificial doublets from real droplets, iteratively, with two to three iterations performing best; removing the iteration in favour of direct classification reduced accuracy on real data. Across the 16 benchmark datasets of Xi and Li, the two scDblFinder variants had the top two mean areas under the precision-recall curve, at a fraction of the runtime of the next best methods.

The limits are measurable and they bound what doublet removal can accomplish. In a Kang et al. sample, restricting evaluation to heterotypic doublets raised scDblFinder's AUPRC from 0.64 to 0.82, and at the automatic threshold 87% of heterotypic doublets were identified with a real false discovery rate of 17%. The RNA contribution of the two cells in a doublet is typically unequal, so one type dominates: at least one originating cell type was correctly identified in 73% of doublets but both in only 20%. Homotypic doublets remain essentially undetectable from the transcriptome. Where the experiment permits, genetic demultiplexing of pooled donors (souporcell, vireo, Demuxlet) or hashtag oligos identify cross-donor and cross-sample doublets directly and should be preferred, with a computational method applied afterward for the within-sample remainder.

## QC thresholds and their downstream effect

The standard filters are total counts per cell, number of detected genes, and mitochondrial fraction, usually applied as fixed cutoffs copied from a tutorial. Each filter removes a specific real population.

**Mitochondrial fraction** is intended to flag cells whose membrane ruptured, releasing cytoplasmic mRNA while retaining mitochondrial transcripts. A fixed 5% or 10% cutoff removes cardiomyocytes, renal proximal tubule cells, brown adipocytes and skeletal myocytes, whose genuine mitochondrial content exceeds that by a wide margin, and removes nothing in snRNA-seq, where nuclei carry almost no mitochondrial RNA by construction. The threshold must be set per tissue, and the diagnostic is the joint distribution of mitochondrial fraction against total counts: a dying-cell population forms a cluster at high mitochondrial fraction and low count, which a scatter plot shows and a marginal histogram does not.

**Total counts and detected genes** remove small cells. Neutrophils, platelets, erythroid cells and small resting lymphocytes have genuinely low RNA content, and a cutoff set to remove ambient-only barcodes removes them too. Where the empty-droplet step was done properly, a hard lower count threshold is largely redundant and mostly harmful.

**Adaptive thresholds** replace fixed values with a median-absolute-deviation rule on log-transformed metrics, typically three MADs from the median, computed per batch so that a low-quality sample does not set the threshold for a good one. This is better calibrated but not safe: a sample consisting mostly of one low-RNA cell type has its median set by that type, and a sample with a large dying fraction has its median contaminated by it. The MAD rule assumes the majority of cells are good, exactly as the normalization methods of Ch. 57 assume the majority of genes are unchanged, and fails in the same way.

The effect on conclusions runs in a consistent direction. Every threshold is monotone in cell size and RNA content, so filtering systematically depletes small, low-RNA, high-mitochondrial populations, and the depletion is strongest for the populations least represented to begin with. A cell-type proportion comparison between conditions is therefore confounded by any condition-associated difference in cell fragility: if the treated samples dissociate less well, the treated samples lose their fragile populations, and the resulting "loss of population X on treatment" is a dissociation artifact. The minimum defence is to report the filtering statistics per sample, check that the fraction removed does not correlate with the condition, and re-run the central analysis at a second threshold setting to see whether the conclusion survives. Dissociation itself induces a stress-response signature (immediate-early genes FOS, JUN, JUNB, EGR1, HSPA1A/B) whose magnitude varies by protocol and by cell type, and which a threshold on mitochondrial fraction does not remove; scoring it as a module and checking that it does not drive a cluster of interest is a necessary step before interpreting any cluster as a biological state.

Every one of these decisions is made before the matrix reaches normalization and clustering (Ch. 61), and none of them is visible in the matrix afterward. Recording the parameters, the software versions and the counts removed at each stage is what distinguishes an analysis that can be audited from one that cannot.
