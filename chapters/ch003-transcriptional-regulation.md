# Chapter 3 - Transcriptional Regulation

- [The control problem](#the-control-problem)
- [Elements](#elements)
- [Transcription factors and the recognition problem](#transcription-factors-and-the-recognition-problem)
  - [Position weight matrices](#position-weight-matrices)
- [Chromatin](#chromatin)
- [Three-dimensional organization](#three-dimensional-organization)
- [The cis-regulatory code](#the-cis-regulatory-code)
- [Where regulation modelling fails](#where-regulation-modelling-fails)

## The control problem

Every cell in a body carries the same genome and expresses a different subset of it. Transcriptional regulation is the mechanism, and it is the layer most genomic machine learning tries to model: given a stretch of DNA and a cellular context, predict whether and how much a gene is transcribed.

The machinery has two interacting parts. **Trans-acting factors** are diffusible proteins — transcription factors (TFs) and cofactors — whose concentrations define the cell state. **Cis-regulatory elements** are DNA sequences that those factors bind, which are fixed in the genome and therefore the part a sequence model can see. The same cis sequence produces different output in different cells because the trans environment differs. This is the fundamental identifiability constraint: sequence alone cannot determine expression, and every sequence-to-expression model implicitly conditions on a cell type, whether by training per-cell-type heads, by a cell-state embedding, or by restricting to one context.

## Elements

**Core promoter.** The ~100 bp around the transcription start site where RNA polymerase II and the general transcription factors assemble. Human promoters fall into two broad classes: CpG-island promoters (GC-rich, unmethylated, broad and dispersed start sites, typical of housekeeping genes) and focused promoters with a TATA box ~30 bp upstream and a sharply defined start site, typical of tissue-specific genes. Other motifs — Inr, DPE, BRE — occur in subsets. The core promoter sets a baseline and determines which enhancers can act on it (promoter-enhancer compatibility is partial, not universal).

**Enhancers.** Short regions, typically 200-1000 bp, carrying clusters of TF binding sites, that increase transcription of a target promoter. They act at distance — tens of kilobases is typical, hundreds of kilobases is common, and megabase-range interactions are documented — and are orientation-independent. They can lie upstream, downstream, or in introns of the target or of an unrelated gene. The mapping from enhancer to target gene is not nearest-neighbour and is the single largest source of error in interpreting non-coding variants. Clusters of enhancers with unusually high cofactor and Mediator occupancy are termed super-enhancers; they are enriched at cell-identity genes and at oncogenes, and the distinction from ordinary enhancer clusters is quantitative and contested.

**Silencers.** Elements that repress, by recruiting corepressors or by competing for the same sites. They are substantially less well-annotated than enhancers because the standard assays identify activity but not sign, and because reporter assays measure a different quantity than endogenous repression.

**Insulators.** Boundary elements that block enhancer-promoter communication across them. In vertebrates these are bound by CTCF, usually together with cohesin, and the CTCF motif is strongly orientation-dependent in its boundary function.

**Locus control regions** are composite elements that confer position-independent, copy-number-dependent expression on a whole locus — the beta-globin LCR is the canonical case and remains the design reference for therapeutic constructs.

## Transcription factors and the recognition problem

Human cells express on the order of 1,600 sequence-specific TFs, grouped into structural families (zinc fingers — by far the largest in human — homeodomain, bHLH, bZIP, nuclear receptors, forkhead, ETS). Each recognizes a short degenerate motif, typically 6-12 informative positions, through direct contacts with bases in the major groove (base readout) and through sensitivity to the local shape and flexibility of the backbone (shape readout). Because motifs are short and degenerate, a typical TF has millions of matches genome-wide and occupies a small fraction of them. Specificity in vivo comes from:

- **Cooperativity and composite elements.** Factors bind as dimers and in fixed-spacing composite arrangements; occupancy is a function of the site cluster, not of single sites.
- **Chromatin accessibility.** Most of the genome is inaccessible; a motif inside a closed nucleosome array is invisible to most factors.
- **Pioneer factors.** A subset (FOXA1, GATA, OCT4, SOX2, PU.1, Zelda in fly) can engage their motifs on nucleosomal DNA and initiate opening, which makes them the entry point for regulatory reprogramming and the usual ingredient of transdifferentiation cocktails (Ch. 6).
- **Concentration and competition.** Binding is a thermodynamic equilibrium, so occupancy depends on nuclear concentration and on the total sequence capacity competing for the factor.

### Position weight matrices

The standard motif model is a position weight matrix: independent per-position base frequencies, scored as a log-odds against a background. It ignores positional dependencies and shape, and it is nevertheless the baseline every learned model must beat.

```python
import numpy as np

BASE_IDX = {b: i for i, b in enumerate("ACGT")}

def pwm_from_counts(counts: np.ndarray, background=(0.25,) * 4,
                    pseudocount: float = 0.25) -> np.ndarray:
    """counts: (L, 4) observed base counts. Returns (L, 4) log2 odds."""
    f = counts + pseudocount
    f = f / f.sum(axis=1, keepdims=True)
    return np.log2(f / np.asarray(background))

def encode(seq: str) -> np.ndarray:
    """(4, N) one-hot; ambiguous bases become all-zero columns."""
    x = np.zeros((4, len(seq)), dtype=np.float32)
    for i, b in enumerate(seq.upper()):
        j = BASE_IDX.get(b)
        if j is not None:
            x[j, i] = 1.0
    return x

def scan(seq: str, pwm: np.ndarray) -> np.ndarray:
    """Max score over both strands at every offset. pwm: (L, 4)."""
    x = encode(seq)
    L = pwm.shape[0]
    n = x.shape[1] - L + 1
    # sliding windows without materializing copies
    windows = np.lib.stride_tricks.sliding_window_view(x, L, axis=1)  # (4, n, L)
    fwd = np.einsum("bnl,lb->n", windows, pwm)
    rc_pwm = pwm[::-1, ::-1]          # reverse positions and complement bases
    rev = np.einsum("bnl,lb->n", windows, rc_pwm)
    return np.maximum(fwd, rev)

def max_score(pwm: np.ndarray) -> float:
    return float(pwm.max(axis=1).sum())
```

The `rc_pwm = pwm[::-1, ::-1]` line is the reverse-complement operation in matrix form, given `ACGT` ordering: reversing the base axis maps A↔T and C↔G, reversing the position axis flips the strand. The same trick underlies reverse-complement-equivariant convolutional layers (Ch. 10).

JASPAR and HOCOMOCO are the standard curated motif collections; CIS-BP aggregates and infers by family. Motifs derived from SELEX or protein-binding microarrays reflect intrinsic affinity, those derived from ChIP-seq reflect in vivo occupancy including cooperative effects, and the two disagree in ways that matter when you use a motif as a prior.

## Chromatin

DNA is wrapped in nucleosomes: ~147 bp around a histone octamer (two each of H2A, H2B, H3, H4), with linker DNA between. Nucleosome occupancy and histone chemistry determine whether a regulatory element is usable.

**Histone modifications** mark functional states, and the associations are strong enough to be used as labels:

| Mark | Association |
|---|---|
| H3K4me3 | active or poised promoters |
| H3K4me1 | enhancers (primed or active) |
| H3K27ac | active enhancers and promoters |
| H3K36me3 | transcribed gene bodies |
| H3K27me3 | Polycomb-repressed, facultative heterochromatin |
| H3K9me3 | constitutive heterochromatin, repeats, ZNF genes |

These are correlations with transcriptional state, not proven causes of it, and the causal direction has been experimentally separated for several marks. A model that predicts H3K27ac is predicting a measurement, not a mechanism.

**DNA methylation.** 5-methylcytosine at CpG, maintained through replication by DNMT1 and placed de novo by DNMT3A/B, removed via TET-mediated oxidation. Promoter CpG-island methylation is associated with stable silencing; gene-body methylation correlates with transcription. Methylation is the main carrier of mitotically heritable regulatory state (Ch. 1), is the readout for epigenetic clocks, and is measured by bisulfite conversion or directly from nanopore signal (Ch. 25).

**Accessibility.** ATAC-seq (Tn5 transposase inserting preferentially into nucleosome-free DNA), DNase-seq and MNase-seq report which DNA is open (Ch. 8). Accessibility is the single most informative covariate for whether a candidate element is active in a given cell type, and the accessibility atlas — ENCODE, plus single-cell ATAC at scale (Ch. 64) — is the backbone of cell-type-specific regulatory annotation.

## Three-dimensional organization

Regulation at distance requires physical proximity, and the genome's folding is measured by proximity-ligation assays — Hi-C and its derivatives, Micro-C at nucleosome resolution, and targeted variants (Ch. 8).

**Compartments.** At megabase scale, chromatin segregates into A (gene-rich, accessible, active) and B (gene-poor, closed) compartments, recovered as the first principal component of the normalized contact matrix. Compartments correspond to phase-separated nuclear environments and change between cell types.

**Topologically associating domains (TADs).** Contiguous regions, typically 100 kb to a few Mb, with elevated internal contact frequency and depleted contact across their boundaries. Boundaries are enriched for CTCF sites in convergent orientation and for housekeeping genes. The mechanistic model is **loop extrusion**: cohesin loads onto chromatin and reels DNA through its ring, extruding a progressively larger loop until it is blocked by CTCF bound in the correct orientation. Acute depletion experiments support it — removing cohesin eliminates TADs and loops while leaving compartments intact, and removing CTCF eliminates boundaries — and the asymmetry of CTCF's block explains the orientation dependence of insulators.

TADs constrain which enhancers can reach which promoters, so TAD boundaries are a usable prior for assigning non-coding variants to target genes, and boundary disruption by structural variants causes enhancer hijacking: a deletion that removes a boundary lets an enhancer activate a gene it normally cannot reach, a documented mechanism in limb malformations and in oncogene activation. The caveat is that TADs are population-average features of a contact matrix; single-cell Hi-C and imaging show highly variable per-cell structures, so a TAD is a statistical statement, not a stable compartment present in each cell.

## The cis-regulatory code

The question is what function maps sequence to regulatory output. The evidence says the code is combinatorial and partially flexible: enhancer activity depends on the composition of TF sites, with some dependence on their number, affinity, spacing and order. The strict "enhanceosome" model (fixed arrangement required, as in the interferon-beta enhancer) and the "billboard" model (sites contribute near-independently) are both realized in different elements, and most enhancers lie in between. Affinity is not maximized — low-affinity sites are frequently essential for specificity, because high-affinity sites are promiscuously occupied.

Massively parallel reporter assays (MPRAs) and their variants (STARR-seq, lentiMPRA) measure the activity of 10^4-10^6 synthetic or native sequences at once, and are the primary source of training data for learned cis-regulatory models (Ch. 15 for the merging problem, Track B for the models). Their limitation is episomal context: a reporter construct lacks the chromatin and 3D environment of the endogenous locus, so MPRA activity and endogenous activity agree only partially. CRISPR interference screens tiling candidate elements measure endogenous requirement directly and are the better validation, at much lower throughput.

The state of sequence-to-function modelling, in brief: convolutional and dilated-convolutional models (DeepSEA, Basset, Basenji) established that accessibility and marks are predictable from sequence; transformer and hybrid long-context models (Enformer, Borzoi, and the genomic foundation models of Ch. 10) extended the receptive field to hundreds of kilobases and improved cross-cell-type prediction; and the consistent finding is that these models predict *across loci* within a cell type far better than they predict *the effect of a variant* at a fixed locus, which is the quantity that actually matters for interpretation. Benchmarks that score correlation across genes conflate the two, and the variant-effect gap is the active frontier.

```python
# Loop-extrusion-style boundary prior: distance-decay-corrected contact
# enrichment, the standard first transform applied to a Hi-C matrix.
import numpy as np

def observed_over_expected(contact: np.ndarray) -> np.ndarray:
    """contact: (N, N) symmetric, balanced counts at fixed bin size."""
    n = contact.shape[0]
    oe = np.ones_like(contact, dtype=np.float64)
    for d in range(n):
        diag = np.diagonal(contact, offset=d)
        mu = diag[diag > 0].mean() if np.any(diag > 0) else 1.0
        idx = np.arange(n - d)
        oe[idx, idx + d] = oe[idx + d, idx] = diag / mu
    return oe

def insulation_score(contact: np.ndarray, window: int) -> np.ndarray:
    """Mean contact within a square window straddling each bin; minima mark
    boundaries (Crane et al., Nature 2015)."""
    n = contact.shape[0]
    out = np.full(n, np.nan)
    for i in range(window, n - window):
        block = contact[i - window:i, i + 1:i + 1 + window]
        out[i] = block.mean()
    return np.log2(out / np.nanmean(out))
```

## Where regulation modelling fails

Four failure modes recur and are worth naming before Track B builds on this.

**Target assignment.** Linking an element to its gene remains unsolved. Nearest-gene assignment is wrong often enough to matter; activity-by-contact and similar scores improve on it; CRISPR-based ground truth exists for a limited set of loci and is the only direct evidence.

**Cell-type transfer.** Models trained on a panel of cell types degrade on held-out types, and the degradation is largest exactly where the biology is most distinctive. Benchmarks that hold out loci but not cell types overstate transferability.

**Variant effects.** Predicted effect sizes for single nucleotide changes are weakly correlated with measured effects in most published evaluations, and the models' ranking of variants within a locus is typically much worse than their ranking of loci. Deep mutational scanning of regulatory elements and large eQTL panels are the benchmarks that expose this.

**Correlated covariates.** Accessibility, GC content, conservation and gene density covary, so a model can reach a respectable score without using any regulatory grammar at all. The control is to evaluate against compositional baselines, not against zero (Ch. 14).
