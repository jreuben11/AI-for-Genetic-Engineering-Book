# Chapter 373 - Cellular Senescence

- [Why senescence has no marker](#why-senescence-has-no-marker)
- [Heterogeneity by inducer and cell type](#heterogeneity-by-inducer-and-cell-type)
- [The SASP](#the-sasp)
- [Senolytic target identification](#senolytic-target-identification)
- [Distinguishing senescence from adjacent states](#distinguishing-senescence-from-adjacent-states)
- [The trade-off that constrains the field](#the-trade-off-that-constrains-the-field)

Senescence is a stable cell-cycle arrest accompanied by resistance to apoptosis and a secretory programme. It is the aging hallmark with the strongest intervention evidence in mice and the weakest definition — there is no single marker, and the computational problem is mostly a problem of defining the class.

## Why senescence has no marker

The canonical markers each fail in a characteristic way:

| Marker | What it measures | Failure mode |
|---|---|---|
| SA-β-gal | lysosomal β-galactosidase activity at pH 6.0 | lysosomal mass, so positive in confluent, serum-starved and macrophage populations |
| p16^INK4a (*CDKN2A*) | CDK4/6 inhibitor | expressed in some non-senescent cells; the locus also encodes p14^ARF and p15 from overlapping transcripts, so transcript-level quantification is ambiguous |
| p21^CIP1 (*CDKN1A*) | CDK inhibitor | transient in ordinary DNA-damage response; not specific to the stable state |
| Lamin B1 loss | nuclear envelope remodelling | also lost in quiescence and some differentiation |
| γH2AX foci | DNA double-strand breaks | present in any damaged cell |
| Ki-67 absence | non-proliferation | shared with quiescence, terminal differentiation, post-mitotic cells |

Each marker individually is shared with quiescence or with terminal differentiation; neither of which is senescence, because quiescent cells re-enter the cycle on stimulation and differentiated cells lack the secretory phenotype. The field's working definition is therefore conjunctive — stable arrest *and* apoptosis resistance *and* a secretory programme *and* absence of proliferation markers — and the International Cell Senescence Association guidance recommends a minimum of three orthogonal markers with a non-senescent control of the same cell type.

The computational consequence: a "senescence signature" scored on a transcriptome is scoring a correlate of an undefined class. Signature scores correlate with inflammation, with proliferative state, and with cell-type composition, and most reported senescence-score differences between conditions survive none of those adjustments.

## Heterogeneity by inducer and cell type

Senescence programmes differ systematically by trigger — replicative exhaustion, oncogene activation (OIS), DNA damage, oxidative stress, mitochondrial dysfunction (MiDAS), therapy-induced — and by cell type. A fibroblast OIS programme and a hepatocyte therapy-induced programme share arrest and little else. SenMayo, the CellAge database, and the SenNet consortium's reference atlases are the main curated resources; SenNet is explicitly building multi-omic maps across tissues and inducers because single signatures do not transfer.

The practical rule for single-cell analysis: score multiple signatures, report them separately, and control for cell type and cell cycle before interpreting any difference.

```python
import numpy as np
import scanpy as sc

SIGNATURES = {
    # Illustrative gene sets; use the curated versions (SenMayo, CellAge,
    # Fridman-Tainsky) rather than hand-assembled lists in real analysis.
    "arrest": ["CDKN1A", "CDKN2A", "CDKN2B", "RB1", "TP53"],
    "sasp_core": ["IL6", "IL1A", "IL1B", "CXCL8", "CXCL1", "CXCL2",
                  "MMP3", "MMP1", "IGFBP7", "SERPINE1"],
    "antiapoptotic": ["BCL2L1", "BCL2L2", "BCL2", "MCL1", "XIAP"],
    "lysosomal": ["GLB1", "LAMP1", "CTSB", "CTSD"],
    "proliferation": ["MKI67", "TOP2A", "CCNB1", "PCNA", "BIRC5"],
}

def score_senescence(adata, signatures=SIGNATURES, ctrl_size=100):
    """Per-cell signature scores, reported separately, with cell-cycle
    covariates retained so they can be adjusted for downstream."""
    for name, genes in signatures.items():
        present = [g for g in genes if g in adata.var_names]
        if len(present) < 3:
            continue
        sc.tl.score_genes(adata, present, score_name=f"sen_{name}",
                          ctrl_size=min(ctrl_size, adata.n_vars // 10))
    # A conjunctive call: arrested, secretory, apoptosis-resistant,
    # and NOT proliferating. Thresholds are dataset-specific; quantiles
    # make the arbitrariness explicit rather than hiding it in a cutoff.
    q = lambda k, p: adata.obs[k].quantile(p)
    adata.obs["senescent_call"] = (
        (adata.obs["sen_arrest"] > q("sen_arrest", 0.80)) &
        (adata.obs["sen_sasp_core"] > q("sen_sasp_core", 0.80)) &
        (adata.obs["sen_antiapoptotic"] > q("sen_antiapoptotic", 0.60)) &
        (adata.obs["sen_proliferation"] < q("sen_proliferation", 0.40))
    )
    return adata
```

Reporting the four components separately, rather than a single composite, is the part that matters. A composite that rises because `sen_sasp_core` rose in macrophages is reporting inflammation.

## The SASP

The senescence-associated secretory phenotype is the functional output: pro-inflammatory cytokines (IL-6, IL-1α, IL-1β, IL-8), chemokines (CXCL1/2, CCL2), matrix metalloproteinases, growth factors, and extracellular vesicles. It is regulated by NF-κB, C/EBPβ, mTOR, GATA4 and the cGAS–STING pathway, the last activated by cytoplasmic chromatin fragments extruded from senescent nuclei. The SASP is what makes a small number of senescent cells pathologically consequential — the paracrine effect converts a local population into a tissue-level inflammatory state and can induce senescence in neighbours.

Characterization is by secretome proteomics on conditioned medium, with two methodological requirements: serum-free or defined-medium conditioning to avoid serum protein masking, and normalization to cell number rather than to total protein, since senescent cells are hypertrophic and total protein per cell rises.

The SASP Atlas (Basisty et al., *PLoS Biology* 2020) is the reference resource, and its main finding is relevant to signature construction: the secretome differs substantially by inducer, with only a core subset shared.

## Senolytic target identification

The therapeutic logic is that senescent cells resist apoptosis through specific survival pathways, and blocking the pathway a given senescent population depends on kills it selectively. The dependency is cell-type-specific, which is why no senolytic is general.

Established senolytic classes:

- **BCL-2 family inhibitors.** Navitoclax (ABT-263) inhibits BCL-2/BCL-xL/BCL-w and clears senescent cells in multiple tissues. On-target thrombocytopenia from BCL-xL inhibition in platelets limits it; BCL-xL-selective PROTACs were developed specifically to spare platelets, which lack the E3 machinery to execute the degradation.
- **Dasatinib + quercetin.** Dasatinib (a promiscuous tyrosine-kinase inhibitor) plus quercetin (a flavonoid with broad activity) clears senescent cells in mice. The combination was identified by transcriptomic analysis of senescent-cell anti-apoptotic pathways; it is the most-studied combination in human trials and its mechanism remains poorly resolved.
- **FOXO4-DRI peptide.** A retro-inverso peptide disrupting the FOXO4–p53 interaction, releasing p53 to the cytoplasm and triggering apoptosis.
- **Cardiac glycosides.** Ouabain and digoxin are broadly senolytic, exploiting the depolarized membrane potential and acidified cytoplasm of senescent cells.

Computational contribution is largely in screening and in the dependency mapping that identifies which anti-apoptotic node a given senescent population uses. The screening problem is unusual in that the assay — selective killing of senescent over non-senescent cells of the same type — requires paired populations, which makes high-throughput screens expensive and makes the senescence call, which has no marker, load-bearing.

## Distinguishing senescence from adjacent states

The computational discrimination problem, stated precisely: given a transcriptome or multi-omic profile, assign a cell to senescence, quiescence, terminal differentiation, or stress response.

Features that separate the classes:

- **Senescence vs quiescence.** Quiescent cells retain proliferative potential and lack the SASP. The distinguishing axis is secretory output plus anti-apoptotic upregulation, not arrest markers. Serum restimulation is the functional discriminator; transcriptionally, the SASP module is the signal.
- **Senescence vs terminal differentiation.** Differentiated cells express lineage programmes and lack DNA-damage signalling. The discriminator is lineage-marker expression plus γH2AX/53BP1.
- **Senescence vs acute DNA-damage response.** Both show p21 and γH2AX. The discriminator is persistence (days versus hours) and the subsequent p16 induction, so a single-timepoint measurement cannot distinguish them. This is why longitudinal or lineage-traced data is necessary and why cross-sectional senescence calls in human tissue are weak.
- **Senescence vs macrophage.** Macrophages are SA-β-gal positive, express p16, and secrete much of the SASP. A substantial fraction of apparent senescent cells in tissue sections are macrophages, and in single-cell data a senescence score computed without cell-type stratification will peak in the myeloid compartment. This specific confound invalidates a nontrivial body of published tissue-senescence quantification.

## The trade-off that constrains the field

Senescence is a tumour-suppressive mechanism: oncogene-induced senescence halts the proliferation of cells that have acquired an activating mutation, and p16/p21 are among the most frequently inactivated loci in cancer. Chronic systemic senolysis therefore removes a brake on transformation, and the effect of removing it over decades is unmeasured — mouse senolysis studies run for months, over which the tumour-suppression cost cannot manifest.

The field's responses are intermittent dosing (hit-and-run senolysis, exploiting the days-to-weeks timescale of senescent-cell re-accumulation), tissue-targeted delivery, and senomorphics (SASP suppression without killing, e.g. JAK inhibitors, rapamycin, metformin) which leave the arrest intact. Each is a schedule or delivery problem rather than a target problem, which is the general shape of geroscience interventions (Ch. 369).
