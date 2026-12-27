# Chapter 488 - Safety Assessment

- [The event taxonomy](#the-event-taxonomy)
- [Assays that see the blind spot](#assays-that-see-the-blind-spot)
- [Genotoxicity: the specific concern](#genotoxicity-the-specific-concern)
- [Off-target assessment in the therapeutic cell type](#off-target-assessment-in-the-therapeutic-cell-type)
- [Reporting a negative](#reporting-a-negative)
- [The computational contribution, stated plainly](#the-computational-contribution-stated-plainly)

Safety assessment for a genome-editing therapy answers one question: what else did the editor change, and does it matter. The question is harder than off-target prediction (Ch. 420) because the events that matter most are the ones amplicon sequencing cannot see, and because a negative result is a statement about a limit of detection rather than about absence.

## The event taxonomy

Ordered by how readily each is detected, which is inversely related to how consequential it can be.

**Small indels at the intended site.** Measured by amplicon sequencing. These are the intended outcome.

**Small indels at off-target sites.** Nominated by an unbiased assay (Ch. 422), confirmed and quantified by targeted deep sequencing. Detected routinely.

**Large deletions at the cut site.** Kilobase-scale deletions arise at a measurable frequency at a single blunt cut and are *invisible to the standard amplicon*, because the primer binding sites are removed. Every reported editing efficiency from a short amplicon is a frequency among alleles that retained both primers.

**Translocations.** Joining of two concurrent breaks — two guides, or an off-target plus the on-target. Frequency scales with the number of simultaneous cuts (Ch. 486), and detection requires a junction-specific or unbiased structural assay.

**Chromosome-arm loss, micronuclei and chromothripsis.** A single break can cause loss of the distal arm, and the resulting micronucleus can undergo catastrophic rearrangement. Detected only by single-cell karyotyping or single-cell sequencing.

**Insertional events.** Vector or donor sequence integrated at the cut, and AAV genome integration at breaks. Detected by sequencing with the vector as a reference contig (Ch. 428).

**Clonal expansion.** An edited cell with a growth advantage outcompeting others over time. Detected only longitudinally, by clonal tracking.

```python
def amplicon_blind_spot(amplicon_start, amplicon_end, cut_position):
    """What the standard assay cannot see.

    Any deletion extending past either primer removes the amplicon, so the
    measured indel spectrum is conditional on both primers surviving. Report
    the window explicitly alongside any efficiency figure.
    """
    return {"detectable_deletion_bp": (cut_position - amplicon_start,
                                       amplicon_end - cut_position),
            "max_detectable_deletion": amplicon_end - amplicon_start,
            "blind_to": "deletions beyond the amplicon, translocations, "
                        "arm loss, vector integration",
            "reported_efficiency_is": "frequency among alleles retaining both primers"}
```

## Assays that see the blind spot

**Long-read amplicon or targeted enrichment.** Cas9-mediated enrichment followed by nanopore sequencing of the locus resolves large deletions, insertions and local rearrangements in single reads spanning the whole region.

**UDiTaS** and related tagmentation-based methods capture structural outcomes at a locus — large deletions, inversions and translocations — in one assay, by tagmenting and sequencing from a locus-specific primer so that any junction is readable regardless of where the other end is.

**Unbiased structural detection.** Whole-genome long-read sequencing of the edited population or of clonal derivatives. The only assay supporting a genome-wide negative claim, with sensitivity bounded by the number of clones or the depth.

**Single-cell karyotyping and single-cell DNA sequencing.** Required for arm-level loss and aneuploidy, because a population-level assay averages them away.

**Clonal tracking.** Integration-site or barcode-based lineage tracking over time. For integrating products this is a regulatory expectation and the basis of the fifteen-year follow-up requirement.

```python
import numpy as np
from scipy import stats

def structural_variant_sensitivity(n_cells_assayed, coverage, event_frequency):
    """What frequency of a structural event an assay can exclude.

    A negative result is a statement about this number, and reporting it is the
    difference between 'no events detected' and 'no events occurred'.
    """
    expected = n_cells_assayed * event_frequency
    p_zero = stats.poisson.pmf(0, expected)
    # Frequency excludable at 95% confidence given zero observations.
    excludable = 3.0 / max(n_cells_assayed, 1)
    return {"expected_events": float(expected),
            "p_observing_none": float(p_zero),
            "frequency_excluded_at_95pct": float(excludable),
            "statement": f"zero observations exclude frequencies above "
                         f"{excludable:.2e}, not all frequencies"}

def clonal_expansion_test(clone_abundances_t0, clone_abundances_t1, fdr=0.05):
    """Detect clones expanding faster than drift explains.

    The null is neutral drift with multinomial sampling; a clone exceeding it
    is the signal that insertional mutagenesis or a growth-advantageous edit
    would produce.
    """
    from statsmodels.stats.multitest import multipletests
    n0, n1 = sum(clone_abundances_t0.values()), sum(clone_abundances_t1.values())
    pvals, clones = [], []
    for c, a0 in clone_abundances_t0.items():
        a1 = clone_abundances_t1.get(c, 0)
        expected_p = a0 / n0
        pvals.append(stats.binomtest(a1, n1, expected_p, alternative="greater").pvalue)
        clones.append(c)
    rej, q, *_ = multipletests(pvals, alpha=fdr, method="fdr_bh")
    return [{"clone": c, "q": float(qq), "expanding": bool(r)}
            for c, qq, r in zip(clones, q, rej) if r]
```

## Genotoxicity: the specific concern

The concern is not DNA damage as such but a damage event that produces a cell with a growth advantage, which then expands. Three routes.

**Disruption of a tumour suppressor** by an off-target indel. Risk is assessed by intersecting nominated off-target sites with cancer gene censuses, and it is the reason a therapeutic off-target panel is prioritized by *genomic location* and not only by predicted activity. An off-target in an intergenic desert and one in *TP53* are the same prediction and very different risks.

**Insertional activation of an oncogene** by vector or donor integration near a proto-oncogene. The historical precedent is the gammaretroviral SCID-X1 trials, where integration near *LMO2* caused leukaemia, and it is why integration-site distribution is assessed and why self-inactivating vector designs exist.

**Selection of a pre-existing clone.** Editing can select for cells with an existing advantageous mutation — notably *TP53*-mutant cells, which tolerate the DNA damage response better than wild-type cells and are therefore enriched by a cutting editor. This is a selection effect rather than a mutagenic one and it is detectable by sequencing the edited product for known driver mutations.

```python
def off_target_risk_prioritisation(nominated_sites, annotation, cancer_census,
                                   essential_genes):
    """Rank nominated off-targets by consequence, not by predicted activity.

    A predicted-weak site in a tumour suppressor outranks a predicted-strong
    site in an intergenic region for panel inclusion.
    """
    rows = []
    for s in nominated_sites:
        g = annotation.gene_at(s["chrom"], s["pos"])
        ctx = annotation.context(s["chrom"], s["pos"])      # exon/intron/UTR/intergenic
        tier = 0
        if g and g in cancer_census.tumour_suppressors:
            tier = 3
        elif g and g in cancer_census.oncogenes:
            tier = 3
        elif g and g in essential_genes:
            tier = 2
        elif g and ctx in ("exon", "splice_site"):
            tier = 2
        elif g:
            tier = 1
        rows.append({**s, "gene": g, "context": ctx, "risk_tier": tier,
                     "panel_priority": tier * 10 + min(s.get("predicted_score", 0), 10)})
    return sorted(rows, key=lambda r: -r["panel_priority"])
```

## Off-target assessment in the therapeutic cell type

The regulatory expectation, and the scientific reason for it, is that nomination must be done in a cell type relevant to the product. A cell-free assay nominates sites that are never cut in cells; an in-cell assay in an immortalized line nominates a chromatin-filtered set that differs from the primary cell's (Ch. 422). For an *ex-vivo* product the relevant cell type is the product itself, which is available — so there is no excuse for nominating elsewhere.

The sequence that constitutes a defensible package: computational enumeration to define the search space; an unbiased experimental nomination assay in the therapeutic cell type; targeted deep sequencing of every nominated site plus every computationally predicted site above a threshold plus every site in a cancer gene regardless of score, with a stated limit of detection per site; structural assessment at the on-target locus and at the highest-ranked off-targets; and, for integrating or multiplexed products, genome-wide structural and clonal analysis.

Computational prediction's role is to make the panel complete, not to replace the measurement. The cohort arithmetic of Ch. 423 is the formal statement of why: with ten validated guides in the public record, no distribution-free certificate over a computational prediction is attainable, and the safety claim rests on the assay.

## Reporting a negative

The commonest error in this literature is reporting "no off-target editing detected" without the limit of detection. The statement that can be supported has four parts: which sites were examined, at what sequencing depth, giving what limit of detection per site, in which cell type. A site sequenced to 10,000× supports exclusion above roughly 0.1% with a well-controlled error model; one sequenced to 1,000× does not, and the difference is invisible in a table of zeros.

```python
def lod_per_site(depth, background_error_rate=1e-3, confidence=0.95):
    """Limit of detection for an indel at a site, given depth and background.

    The background error rate of the amplicon and the sequencer sets the floor;
    depth sets how far above the floor a real event must be to be called.
    """
    from scipy import stats
    k = stats.poisson.ppf(confidence, depth * background_error_rate) + 1
    return {"depth": depth, "min_detectable_reads": int(k),
            "lod_fraction": float(k / depth),
            "statement": f"editing below {k/depth:.2%} at this site is not excluded"}

def safety_package_summary(sites, depths, cell_type, structural_assays, clones_sequenced):
    """The table a safety claim should carry."""
    lods = {s: lod_per_site(d)["lod_fraction"] for s, d in zip(sites, depths)}
    return {"cell_type": cell_type,
            "n_sites_assessed": len(sites),
            "worst_lod": max(lods.values()),
            "median_lod": sorted(lods.values())[len(lods) // 2],
            "structural_assays": structural_assays,
            "clones_sequenced": clones_sequenced,
            "structural_frequency_excluded":
                structural_variant_sensitivity(clones_sequenced, 30, 1e-3)
                ["frequency_excluded_at_95pct"],
            "claim": f"No editing detected above {max(lods.values()):.2%} at "
                     f"{len(sites)} assessed sites in {cell_type}; structural "
                     f"events excluded above "
                     f"{3.0/max(clones_sequenced,1):.2e} by clonal sequencing."}
```

## The computational contribution, stated plainly

Computation defines the search space, prioritizes the panel by consequence, designs the assays' sensitivity, analyses the structural data, and performs the clonal statistics. It does not establish safety. Every quantitative safety claim in an approved product's package rests on a measurement with a stated limit of detection in a relevant cell type, and the honest framing of the computational role is that it determines whether the right things were measured — which is a substantial contribution and a different one from prediction.
