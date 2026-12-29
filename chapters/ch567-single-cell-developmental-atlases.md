# Chapter 567 - Single-Cell Developmental Atlases

- [What a developmental atlas is for](#what-a-developmental-atlas-is-for)
- [Sampling design](#sampling-design)
  - [Temporal resolution](#temporal-resolution)
  - [Pooling and the individual](#pooling-and-the-individual)
  - [Dissociation bias](#dissociation-bias)
- [The confound that defines the problem](#the-confound-that-defines-the-problem)
  - [Why developmental time is adversarial to batch correction](#why-developmental-time-is-adversarial-to-batch-correction)
  - [Multiplexing as the fix](#multiplexing-as-the-fix)
- [Annotating a moving target](#annotating-a-moving-target)
  - [Transient and intermediate states](#transient-and-intermediate-states)
  - [Doublets that look like transitions](#doublets-that-look-like-transitions)
  - [Hierarchical labels](#hierarchical-labels)
- [Integration across stages](#integration-across-stages)
- [Reference mapping and label transfer](#reference-mapping-and-label-transfer)
- [Cross-species atlases](#cross-species-atlases)
- [Abundance as the measured quantity](#abundance-as-the-measured-quantity)
- [What an atlas does not contain](#what-an-atlas-does-not-contain)

A developmental atlas enumerates the cell states present across a developmental period, with each state placed in time. It is the reference against which perturbations are scored (Ch. 570), the substrate for trajectory and fate inference (Ch. 569), and the annotation source for imaging-derived references (Ch. 568).

The methods are those of single-cell analysis generally — preprocessing (Ch. 60), normalization and clustering (Ch. 61), integration (Ch. 62), annotation (Ch. 63) — applied under one structural difficulty that does not arise elsewhere: the biological variable of interest is time, and time is also the thing that most strongly determines which experiment a cell came from.

## What a developmental atlas is for

Three uses, with different requirements. As a catalogue, the atlas answers which cell types exist when, and needs breadth and reliable annotation. As a reference, it supports mapping new data onto it, and needs calibration and a stable coordinate system. As a measurement of composition, it supports claims that a perturbation depleted or expanded a population, and needs replication — which the catalogue and reference uses do not.

The third requirement is the one most often missing. A catalogue built from one pooled sample per stage can be excellent as a catalogue and useless for composition, because it has no estimate of how much composition varies between normal individuals.

## Sampling design

### Temporal resolution

The sampling interval must be short relative to the transitions being resolved. Early atlases of vertebrate embryogenesis covered wide windows coarsely; in zebrafish, existing atlases spanned 3.3 h post-fertilization to 5 days, but intervals after late segmentation at 18 hpf were sparse and therefore poorly resolved for differentiation events during organogenesis (Saunders et al., *Nature* 2023). A dedicated reference built to fix this sampled 19 time points (Saunders et al., *Nature* 2023).

The cost of coarse sampling is specific: a state occupied for less than the sampling interval may be absent from the atlas entirely, and a transition sampled at its endpoints only is indistinguishable from a direct conversion.

### Pooling and the individual

Pooling embryos per time point is the default because it is cheaper and yields more cells per state. It also destroys the quantity needed for composition claims. In the zebrafish atlases that preceded individual-resolved profiling, each time point was a pool, which masked heterogeneity between individuals (Saunders et al., *Nature* 2023).

Individual resolution is obtained by hashing: each embryo is labelled with an oligonucleotide barcode before pooling, so cells can be assigned back to their embryo after sequencing. This recovers the embryo as the unit of replication at nearly the cost of a pooled experiment, and it is what makes an organism-wide estimate of normal variation in cell-type abundance possible at all.

### Dissociation bias

Every state's representation in the atlas is its true abundance multiplied by a recovery efficiency that depends on how the tissue dissociates. Neurons with extensive processes, tightly adherent epithelia and large or fragile cells are systematically under-recovered, and the bias is stage-dependent because tissue cohesion changes with development.

This has a hard consequence for interpretation: a compositional change across stages is a change in abundance times recovery, and the two are not separable within the assay. Nucleus-based protocols change the bias rather than removing it. Claims about absolute abundance require an orthogonal measurement — imaging (Ch. 564) or spatial profiling (Ch. 67 to Ch. 73) — while claims about *relative* change between conditions profiled identically are much safer, since the efficiency largely cancels.

## The confound that defines the problem

### Why developmental time is adversarial to batch correction

Batch correction removes variation attributable to the experiment. When each developmental stage is a separate experiment, stage and batch are confounded, and a correction strong enough to remove the batch effect removes the developmental signal with it. There is no purely computational solution: the confound is in the design.

The failure is not always visible. Integration methods are evaluated on their ability to mix batches while preserving cell-type separation, and both criteria can be satisfied while developmental ordering between stages is flattened, because cell type is preserved and time is not a label the metrics use.

### Multiplexing as the fix

The design fix is to break the confound by processing several stages together. Hashing enables this directly: embryos from different time points carry different barcodes, are pooled into one library preparation, and so share a batch. The zebrafish perturbation atlas used sci-Plex hashing for exactly this purpose, with eight or more embryos per condition and conditions spanning several time points in one preparation (Saunders et al., *Nature* 2023).

Where full multiplexing is impossible, the usable mitigation is overlap: include bridging samples processed in more than one batch, which makes the batch effect estimable separately from the stage effect.

## Annotating a moving target

### Transient and intermediate states

An adult atlas annotates stable types. A developmental atlas annotates a population in motion, where many clusters correspond to transitory states that are not types in any stable sense. Three distinct objects get conflated: a committed cell type, a progenitor defined by what it will become, and a transitional state passing between them.

The distinction is not recoverable from expression alone, because a progenitor is defined by its descendants and expression does not record descendants. It therefore requires lineage information (Ch. 566) or live observation (Ch. 565), which is the argument for the joint approaches of Ch. 569.

### Doublets that look like transitions

A droplet containing one cell of type A and one of type B produces a profile intermediate between A and B. So does a genuine A-to-B transitional cell. Standard doublet detectors score cells against simulated artificial doublets, which works when transitional states are rare and fails exactly where they are common — in a developing embryo.

Two checks discriminate them. A genuine transitional state has a characteristic total count and gene-count distribution similar to singlets, while doublets are inflated in both. And in a hashed experiment, a doublet of cells from different embryos carries two hash barcodes, which identifies it directly; this gives a measured doublet rate that can be extrapolated to within-embryo doublets.

### Hierarchical labels

Annotation is more stable at coarse resolution than fine, and different analyses need different resolutions. Maintaining an explicit hierarchy — tissue, broad type, subtype — lets a compositional analysis run at the level where counts are adequate while keeping fine labels available, and it makes disagreement between annotators localizable to a level rather than a label.

```python
import numpy as np
import pandas as pd

def collapse_to_level(labels, hierarchy, level):
    """Map fine labels to an ancestor level.

    hierarchy: DataFrame indexed by fine label, with one column per level.
    """
    return pd.Series(labels).map(hierarchy[level]).to_numpy()

def composition_matrix(embryo_ids, labels, all_labels=None):
    """Counts of each label per embryo: the unit of replication is the embryo."""
    embryos = pd.unique(embryo_ids)
    labs = np.asarray(all_labels if all_labels is not None else pd.unique(labels))
    M = np.zeros((len(embryos), len(labs)), dtype=np.int64)
    lab_index = {l: j for j, l in enumerate(labs)}
    for i, e in enumerate(embryos):
        sel = embryo_ids == e
        u, c = np.unique(np.asarray(labels)[sel], return_counts=True)
        for lab, cnt in zip(u, c):
            if lab in lab_index:
                M[i, lab_index[lab]] = cnt
    return pd.DataFrame(M, index=embryos, columns=labs)
```

## Integration across stages

Integrating stages into one representation is what makes an atlas rather than a series of snapshots, and the question it must answer is which states at stage $t$ correspond to which at $t+1$. Latent-variable models (Ch. 62) provide the shared space; the correspondence itself is the subject of Ch. 569.

One point belongs here because it constrains integration directly. The snapshot problem is underconstrained: multiple distinct dynamics produce identical sequences of marginal distributions, so no integration of snapshots determines the transitions between them without an added assumption (Gowri et al., arXiv:2610.40447). Most methods supply that assumption as a transport cost favouring short paths in expression space — defensible, and wrong wherever molecular similarity is a poor proxy for ancestry.

Integrated atlases are now assembled at a scale where this matters: combining 1.4 million lineage-traced cells with non-traced cells from the same study and from a separate mouse atlas yielded a roughly 4-million-cell integrated reference spanning E7.5 to E10.0, integrated in a single latent-variable model (Gowri et al., arXiv:2610.40447).

## Reference mapping and label transfer

Once an atlas exists, new data are placed on it rather than clustered afresh, which keeps annotation comparable across studies. Architectural surgery on a trained latent model, nearest-neighbour transfer in the shared space, and classifier-based assignment are all used, and all share the same weakness: a query state absent from the reference is assigned the nearest reference label with high confidence rather than flagged.

For developmental data this is the principal risk, because a perturbation may produce a state no normal embryo occupies — which is precisely the interesting result. Mapping must therefore report a distance or density in the reference space alongside the label, and treat low reference support as a finding rather than noise.

## Cross-species atlases

Comparison across species requires a gene-level correspondence and a stage-level correspondence, and both are approximations. Orthology is many-to-many and expression of an ortholog pair need not be homologous in function. Stage correspondence is worse: developmental events are not uniformly rescaled between species, so no single time-warp aligns them, and the comparison is only as good as the landmarks used to anchor it (Ch. 559 covers the evolutionary framing; Ch. 93 to Ch. 101 are canonical for comparative genomics).

Where it works, it works because cell types are compared rather than time points, and the conclusion is about which types exist and in what proportion rather than about when.

## Abundance as the measured quantity

For many developmental questions the quantity of interest is not expression but composition, and composition is count data with a mean–variance relationship that must be modelled rather than assumed.

An individual-resolved atlas makes this estimable. Modelling variance in cell-type abundance across individual embryos — by a generalized linear model with a gamma-distributed response, and separately by beta-binomial modelling with significance testing of observed against expected variance — showed that most cell types vary in line with what count data predict, while specific types show excess variance: the enveloping layer, mesodermal progenitors and notochord at 20 hpf, and neural progenitors, optic cup, notochord and head mesenchyme at 36 hpf (*P* < 0.05) (Saunders et al., *Nature* 2023).

That null distribution is what a perturbation must be tested against. Without it, a depletion of a type that is naturally variable is indistinguishable from a phenotype, which is why the compositional statistics of Ch. 570 depend on an atlas built with replication.

## What an atlas does not contain

An atlas contains states and their abundances. It does not contain transitions, because transcriptomic measurement is destructive and each cell is observed once; it does not contain position, unless spatially resolved; and it does not contain rates.

Treating an atlas as if it contained transitions is the standard overreach of this literature. A path through a cluster graph is a hypothesis about transitions, and the evidence standard for converting it into a claim is the subject of Ch. 569.
