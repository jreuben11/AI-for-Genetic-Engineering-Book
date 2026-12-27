# Chapter 440 - Designing Perturbation Experiments

- [The experimental platforms](#the-experimental-platforms)
- [The cell budget](#the-cell-budget)
- [Which perturbations: selection and active learning](#which-perturbations-selection-and-active-learning)
- [Combinatorial perturbation](#combinatorial-perturbation)
- [Budget allocation across the whole design](#budget-allocation-across-the-whole-design)
- [Harmonized resources](#harmonized-resources)
- [What a screen should report](#what-a-screen-should-report)

Perturbation data are the training signal for everything in Part LV and the validation for everything in Part LVII. Designing the screen is therefore the highest-leverage computational decision in the loop, and it is made before any model exists. The constraint is a cell budget: a Perturb-seq experiment measures a fixed number of cells, and every design choice allocates them.

## The experimental platforms

**Perturb-seq / CROP-seq / CRISP-seq.** A pooled CRISPR library is delivered to cells, and single-cell RNA-seq reads out both the transcriptome and the guide identity. CROP-seq places the guide in the 3′ LTR so it is transcribed by Pol II and captured by standard poly-A single-cell chemistry; direct-capture Perturb-seq modifies the guide scaffold with a capture sequence. The readout difference matters: guide assignment rates and multiplet handling differ between chemistries, and a well-designed analysis reports the fraction of cells with a confident single-guide assignment.

**Modality.** CRISPR knockout (Cas9, frameshift-mediated), CRISPRi (dCas9-KRAB, transcriptional repression — Ch. 427), and CRISPRa (transcriptional activation) answer different questions. CRISPRi is preferred for genome-scale expression screens because it gives graded knockdown without the mosaic allele spectrum of cutting, acts on non-coding elements as well as genes, and avoids the DNA-damage response that confounds a cutting screen's transcriptome. CRISPR knockout remains the modality where loss of function must be complete.

**Multiplexing.** Cell hashing and lipid- or oligo-tagged antibody multiplexing let many conditions share a lane, which is how dose series and time courses are made affordable.

## The cell budget

The core arithmetic. Detecting a perturbation's transcriptional effect requires enough cells per perturbation to estimate the mean expression change above the Poisson and biological noise floor. Published genome-scale screens operate at roughly 100-200 cells per perturbation; well-powered focused screens use 500-2,000.

```python
import numpy as np

def cells_per_perturbation(budget: int, n_perturbations: int, n_controls_frac=0.1,
                           capture_rate=0.65, singlet_rate=0.85, assign_rate=0.80):
    """Usable cells per perturbation after the losses a screen actually incurs.

    capture_rate: cells recovered as usable libraries
    singlet_rate: fraction that are not multiplets
    assign_rate:  fraction with a confident single-guide assignment
    """
    usable = budget * capture_rate * singlet_rate * assign_rate
    perturbed = usable * (1 - n_controls_frac)
    return perturbed / n_perturbations

def detectable_lfc(n_cells: int, mean_counts: float, dispersion: float = 0.5,
                   alpha: float = 0.05, power: float = 0.80) -> float:
    """Minimum detectable log fold-change per gene under a negative-binomial model.

    Two-sample comparison of n_cells perturbed against a large control pool.
    Variance of the log mean ~ 1/(n*mu) + dispersion/n (Poisson + overdispersion).
    """
    from scipy.stats import norm
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    var_log = 1.0 / (n_cells * mean_counts) + dispersion / n_cells
    return float(z * np.sqrt(2.0 * var_log) / np.log(2))

# A 1M-cell budget over a 2,000-gene focused library:
n = cells_per_perturbation(1_000_000, 2_000)        # ~=   199 usable cells each
detectable_lfc(int(n), mean_counts=1.0)             # per-gene detectable |log2FC|
```

Two consequences follow. A genome-scale screen at 100-200 cells per perturbation is powered to detect strong effects on well-expressed genes and underpowered for everything else, which is why most perturbations in a genome-wide screen have small *measured* effects and why restricting models to reliably measured perturbations both explains baseline competitiveness and improves performance (Ch. 439). And library size trades directly against per-perturbation power: halving the library doubles the detectable effect resolution. The design choice "genome-scale, weakly powered" versus "focused, well-powered" is the choice that determines what the data can train.

## Which perturbations: selection and active learning

For a focused library the selection problem is a subset-selection problem over ~20,000 genes, and several criteria compete.

**Coverage of functional space.** Choose genes to span pathways, complexes and expression modules, so the resulting data support a model that generalizes across function rather than within one pathway. In practice: cluster genes by an embedding (GO, co-expression, or a protein-language-model embedding of the product), and sample across clusters.

**Expected informativeness.** Prefer perturbations whose effects the current model is most uncertain about. This is the active-learning formulation (Ch. 455) and it is well suited here because the screen is naturally batched and iterative — a pilot screen, a model, then a main screen.

**Expected effect size.** Prefer perturbations likely to produce a measurable effect: expressed in the target cell type, with evidence of essentiality or regulatory role. This maximizes usable signal per cell and biases the resulting dataset toward strong effects, which is a real cost for model training.

```python
import numpy as np

def select_library(gene_emb, expressed_mask, model_uncertainty, n_select,
                   w_div=1.0, w_unc=1.0):
    """Greedy diversity + uncertainty selection over candidate perturbations.

    gene_emb: (G, D) functional embedding; model_uncertainty: (G,) predictive sd
    Maximises a submodular objective: marginal gain falls as similar genes
    are added, so the result spans function rather than clustering.
    """
    cand = np.where(expressed_mask)[0]
    E = gene_emb[cand] / (np.linalg.norm(gene_emb[cand], axis=1, keepdims=True) + 1e-9)
    u = model_uncertainty[cand]
    u = (u - u.mean()) / (u.std() + 1e-9)
    chosen, best_sim = [], np.full(len(cand), -1.0)
    for _ in range(n_select):
        gain = w_unc * u - w_div * np.clip(best_sim, 0, None)
        gain[chosen] = -np.inf
        i = int(np.argmax(gain))
        chosen.append(i)
        best_sim = np.maximum(best_sim, E @ E[i])
    return cand[chosen]
```

## Combinatorial perturbation

Pairs are the frontier and the budget problem is acute: 2,000 genes give ~2 × 10⁶ pairs, and no screen measures them. Selection strategies:

- **Pathway-informed pairs.** Enumerate pairs within and across pathways expected to interact, which biases toward finding interactions and against estimating the base rate of interaction.
- **Anchor designs.** Fix one gene and vary the partner across a library. Cheap, gives clean epistasis measurements for a few anchors, says nothing about pairs not involving them.
- **Model-guided pairs.** Predict interaction from single-perturbation effects and measure the pairs where predicted interaction is largest or most uncertain. This is the design that most directly serves the unseen-combination task of Ch. 438, and the benchmark finding that combinatorial effects are genuinely non-additive (Ch. 439) means those pairs carry information no single-perturbation screen supplies.
- **Random pairs** as a calibration arm. A random subset is required to estimate the base rate of interaction, without which an enriched design's hit rate is uninterpretable.

The last point is routinely omitted and it matters: a pathway-enriched pair library that finds many interactions cannot distinguish "pathways interact" from "pairs generally interact" without a random comparator.

## Budget allocation across the whole design

The allocation decision spans library size, cells per perturbation, number of cell contexts, number of time points, and replication. Replication is the one most often cut and the one most expensive to omit, because without it the measured effect's reliability cannot be estimated, and reliability filtering is what makes the data trainable.

A workable default for a screen intended to train a model rather than to nominate hits: two biological replicates, 300-500 cells per perturbation, a focused library of 500-2,000 perturbations selected for coverage and expression, one well-characterized cell context, a single endpoint, and a control fraction of 10-15% distributed as non-targeting guides across the library rather than concentrated. Non-targeting controls distributed across the library let batch and plate effects be estimated per position, which is otherwise confounded with perturbation identity.

## Harmonized resources

Two resources carry most of the public perturbation data in analysis-ready form.

**scPerturb** harmonizes dozens of single-cell perturbation datasets — genetic, chemical and cytokine — to a common AnnData schema with consistent perturbation annotation, and supplies the energy-distance statistics used to quantify perturbation effect size. It is the substrate for VCBench and for most cross-dataset work.

**PerturBase** aggregates single-cell perturbation datasets with a processing pipeline and a browsable interface, aimed at retrieval of specific perturbation effects.

Using them is not free of the heterogeneity problem. Cross-study merging degrades model performance in ways not explained by dataset scale (Ch. 439), and the order of operations — selecting highly variable genes before or after merging — changes which metrics improve: selecting before merging preserves perturbation-related signal and improves correlation metrics, while selecting after merging better aligns global expression distributions and improves distributional distances. There is no neutral preprocessing choice, so the choice must be stated.

## What a screen should report

Guide assignment rate and multiplet rate; cells per perturbation as a distribution, not a mean; the non-targeting control design and its spatial distribution; replicate concordance per perturbation, which is the basis of any reliability filter; the energy distance or equivalent effect-size statistic per perturbation, so downstream users can filter; and the gene universe and normalization. A dataset released without replicate-level concordance cannot support the reliability filtering that Ch. 439 shows is necessary, and that is the single most useful thing a screen can publish beyond the counts.
