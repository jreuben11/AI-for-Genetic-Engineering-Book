# Chapter 430 - The Delivery Bottleneck

- [Why delivery is the binding constraint](#why-delivery-is-the-binding-constraint)
- [The modality matrix](#the-modality-matrix)
- [What is a prediction problem here](#what-is-a-prediction-problem-here)
- [The measurement that would change the field](#the-measurement-that-would-change-the-field)

The editing chemistry of Part LIII works. In cell culture, with electroporated ribonucleoprotein, 80-95% indel frequency at a well-chosen site is routine, base editing reaches comparable purity-adjusted efficiency, and prime editing reaches tens of percent. The gap between that and a therapy is delivery: getting the editor into the right cells, in enough copies, in enough cells, without an immune response, at a manufacturable dose. Almost every *in-vivo* genetic-medicine programme that has failed has failed here.

## Why delivery is the binding constraint

Four quantities set the ceiling, and none of them is an editing quantity.

**Tropism.** A vector reaches the cells its receptors and its biodistribution allow. Systemically administered AAV9 goes predominantly to liver; LNPs go overwhelmingly to hepatocytes via ApoE adsorption and LDL-receptor uptake. For a liver indication this is a gift — it is why transthyretin amyloidosis was the first systemic *in-vivo* CRISPR indication. For anything else it is the problem, and no editing improvement addresses it.

**Dose and the therapeutic window.** Systemic AAV doses in the 1-2 × 10¹⁴ vector genomes per kilogram range have produced complement activation, thrombotic microangiopathy, hepatotoxicity and deaths. The window between an efficacious dose and a toxic one is narrow and, for some indications, has not been shown to exist. A capsid that is tenfold more potent per vector genome is therefore worth more than a tenfold more efficient nuclease, because it moves the dose rather than the editing rate.

**Pre-existing and induced immunity.** A substantial fraction of the adult population carries neutralizing antibodies to common AAV serotypes, which excludes those patients from trials. Administration induces both humoral and T-cell responses, which is why AAV redosing is generally not possible. The editor protein itself is bacterial, so Cas9-specific T cells pre-exist in many people from *S. pyogenes* and *S. aureus* exposure, and sustained Cas9 expression from a vector presents a continuing target.

**Manufacturability.** A capsid that works and cannot be produced at yield and purity is not a vector. Production fitness — the ability to fold, assemble, package and survive purification — is a first-class design objective, not a downstream concern, and it is the objective that machine-learning capsid engineering has handled best (Ch. 431).

## The modality matrix

| | AAV | LNP / mRNA | RNP (ex vivo) | VLP |
|---|---|---|---|---|
| Cargo limit | ~4.7 kb | large | protein, no limit | protein + RNA |
| Duration of expression | months-years | days | hours | hours |
| Redosing | generally no | yes | n/a | likely yes |
| Dominant tropism | serotype-dependent, liver-biased systemically | hepatocyte | n/a | engineerable |
| Pre-existing immunity | common | minimal | n/a | depends on envelope |
| Integration risk | low but nonzero | none | none | none |

The duration row explains most modality choices. A nuclease needs to act once; sustained expression only adds off-target exposure (Ch. 425's guide-independent channel is dose-and-duration dependent) and immunogenicity. So for nuclease editing, a transient modality is strictly better if it can reach the tissue — which is why LNP/mRNA displaced AAV for liver editing, and why RNP electroporation dominates *ex-vivo* cell therapy. AAV retains the indications where transient delivery cannot reach: central nervous system, retina, muscle, and any application needing gene *addition* rather than editing.

The cargo row explains the rest. A prime editor at ~6.3 kb does not fit in AAV at all and requires dual-AAV split-intein reconstitution, which multiplies the dose requirement and adds a reconstitution-efficiency term; base editors at ~5.2 kb are in the same position. This is what drives the compaction campaigns of Ch. 429. Ch. 434 reads this table off as a decision procedure for the non-viral vehicles.

## What is a prediction problem here

Delivery decomposes into tasks with very different degrees of tractability.

**Production fitness from capsid sequence.** Well-posed, data-rich, and solved to a useful standard. A library of capsid variants is produced, the packaged-genome representation is sequenced against the plasmid-pool representation, and the log-ratio is a direct fitness measurement for every variant simultaneously. Hundreds of thousands of labels from one experiment, with a label that is a real physical quantity. Sequence-to-fitness regression works (Ch. 431).

**Tropism from capsid sequence.** Well-posed but data-limited per tissue and species. The same pooled design works — inject the library, sequence the recovered genomes per tissue — but each animal is expensive, non-human primate data are scarce, and the readout confounds biodistribution with transduction unless an mRNA-level readout is used.

**Formulation-to-biodistribution for LNPs.** Harder, because the design space is not a sequence. An LNP is a four-component formulation (ionizable lipid, helper phospholipid, cholesterol, PEG-lipid) at specified molar ratios with a specified N/P ratio, prepared by a specified mixing process. The ionizable lipid is a small molecule, so Track C's representations apply; the ratios and process are continuous and categorical variables; and the readout depends on all of them jointly. The search space is combinatorial over chemistry × composition × process, and barcoded pooled screens are the only way to sample it at scale (Ch. 433).

**Immunogenicity.** Partly tractable. MHC class I and II binding prediction is mature and accurate; what follows binding — processing, presentation, T-cell repertoire, and whether a response is clinically consequential — is much less so (Ch. 435).

**Dose-response in a human tissue.** Not predictable from preclinical data with useful accuracy. This is the honest statement, and it is why the dose-escalation design of early-phase trials carries the risk rather than the modelling.

## The measurement that would change the field

For capsid engineering, the limiting measurement is transduction in human tissue. Mouse tropism transfers to primates unreliably — the engineered BBB-crossing capsids selected in mouse (PHP.eB and relatives) work through a receptor, Ly6a, that primates do not have, and did not transfer. Human-cell and organoid assays, and the cross-species-transfer designs of Ch. 432, exist because of that failure.

For LNPs, the limiting measurement is extrahepatic delivery with a quantitative, functional readout. Biodistribution of the particle and functional delivery of the payload diverge, often by a lot: a particle can accumulate in an organ and release nothing into the cytosol, because endosomal escape — the step that determines functional delivery — is roughly 1-2% efficient and is the least-measured step in the whole pipeline.

Both gaps are measurement gaps, not model gaps. A delivery model is a fit to a pooled screen in a species, and the species is the assumption that matters.

```python
def vector_genome_dose(target_cells: float, mois: float, transduction_eff: float,
                       body_weight_kg: float = 70.0) -> dict:
    """Back-of-envelope dose arithmetic that frames every in-vivo programme.

    target_cells: number of cells to transduce (e.g. ~1.4e11 hepatocytes in an adult human)
    mois: vector genomes that must reach a cell's nucleus for the desired effect
    transduction_eff: fraction of administered vector genomes reaching a target nucleus
    """
    total_vg = target_cells * mois / transduction_eff
    return {"total_vg": total_vg, "vg_per_kg": total_vg / body_weight_kg}

# A 1% whole-body transduction efficiency into hepatocytes at MOI 10:
d = vector_genome_dose(1.4e11, 10.0, 0.01)
# ~1.4e14 vg total, ~2e12 vg/kg — within the clinical range.
# At 0.1% efficiency the same requirement lands at ~2e13 vg/kg, above the
# doses associated with serious toxicity. A tenfold potency gain moves a
# programme across that line; a tenfold editing-efficiency gain does not.
```

That arithmetic is the chapter. Editing efficiency enters the dose calculation once, linearly, and is already near its ceiling. Transduction efficiency enters as a denominator, spans three orders of magnitude across capsids and tissues, and is the quantity machine learning can actually move.
