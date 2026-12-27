# Chapter 404 - Cancer Immunotherapy Targets

- [Neoantigens and the prediction pipeline](#neoantigens-and-the-prediction-pipeline)
- [The measured validation rate](#the-measured-validation-rate)
- [Tumour antigen classes beyond neoantigens](#tumour-antigen-classes-beyond-neoantigens)
- [TCR engineering and cross-reactivity safety](#tcr-engineering-and-cross-reactivity-safety)
- [The link to engineered cell circuits](#the-link-to-engineered-cell-circuits)

## Neoantigens and the prediction pipeline

A neoantigen is a peptide arising from a tumour-specific alteration — a non-synonymous SNV, an indel, a frameshift, a gene fusion, an aberrant splice junction, a retained intron, or an endogenous retroelement — that is presented on MHC and recognized by T cells. Because the sequence is absent from the normal proteome, the T-cell repertoire against it has not been deleted by central tolerance, which is the mechanistic basis of the whole approach.

The pipeline:

```
WES/WGS tumour + normal → somatic variant calling
RNA-seq tumour          → expression, allele-specific expression, fusions, splicing
                        → HLA typing (from normal WES or RNA-seq)
                        → mutant peptide enumeration (8-11mers spanning each variant)
                        → MHC binding / presentation prediction per patient allele
                        → filters: expression, VAF, clonality, self-similarity
                        → ranking → synthesis → T-cell assay
```

Each step has a characteristic failure that propagates:

- **Variant calling.** Tumour purity below ~30% and subclonal variants are missed; FFPE artefacts (C>T deamination) generate false positives that become false neoantigens. Calling with two callers and requiring agreement is standard and reduces the false-positive neoantigen rate materially.
- **Phasing.** Two variants in the same codon or within 11 residues produce a peptide neither variant alone predicts. Phasing from reads or from a haplotype-aware caller is required and is often omitted.
- **Expression.** A variant in an unexpressed gene produces no peptide. Allele-specific expression matters further: a heterozygous variant on the silenced allele is invisible.
- **HLA loss of heterozygosity.** Tumours lose HLA alleles under immune pressure. Predicting presentation on an allele the tumour has deleted is a systematic error, and LOHHLA-class tools detect it from the same sequencing data.

## The measured validation rate

The decisive dataset is the Tumor Neoantigen Selection Alliance (Wells et al., *Cell* 2020;183:818–834.e13), a prospective consortium benchmark. Its design: six patients (three metastatic melanoma, three NSCLC), 28 teams submitting ranked peptide–MHC predictions (25 analysed), and experimental testing of the top predictions by multimer staining and functional assays.

The results, which should be quoted precisely because they are routinely rounded in the wrong direction:

- **608 peptides tested** (median 97 per patient, range 73–144).
- **37 were immunogenic.** A **6% validation rate** overall; each team had a median of 51 peptides tested with a median of 3 (6%) immunogenic.
- **Median overlap between teams' top-100 lists was 13%.** Twenty-five pipelines applied to the same data largely disagreed about which peptides to prioritize.
- **No team included more than 20 of the 37 immunogenic peptides in its top 100.** The best pipeline missed nearly half of what was there.
- A **validation cohort of 310 pMHC in three further melanoma patients yielded 4 immunogenic peptides.**

The consortium then derived an integrated model from the pooled data, identifying five parameters associated with immunogenicity:

| Parameter | Threshold | Category |
|---|---|---|
| MHC binding affinity | < 34 nM | presentation |
| Tumour abundance | > 33 TPM | presentation |
| Binding stability | > 1.4 h | presentation |
| Agretopicity (mutant/wild-type affinity ratio) | < 0.1 | recognition |
| Foreignness (dissimilarity to self, similarity to pathogen epitopes) | $> 10^{-16}$ | recognition |

Peptide hydrophobicity and mutation position were **not** useful for optimal filtering, contrary to several prior reports. The gain from the two filter stages is reported as a precision–recall ladder: ranking by measured binding affinity alone held precision below 20%; ranking presented peptides first and then by affinity gave optimal precision near 50% at 55% recall; adding the recognition criterion — agretopicity below 0.1 **or** foreignness above $10^{-16}$, an odds ratio of 14.3 for immunogenicity — gave precision above 70% at 45% recall, filtering out 98% of non-immunogenic peptides. The authors state that the features account for roughly 50% of immunogenic tumour epitopes.

Both recognition features carry structural limitations. Agretopicity requires a wild-type affinity prediction as well as a mutant one, so it inherits the predictor's error on both, and it is undefined for frameshift, fusion and splice-derived neoantigens that have no wild-type counterpart, the frameshift and indel classes flagged below as disproportionately immunogenic among them. Tumour abundance was the most common reason a genuinely immunogenic peptide was discarded, so the 33 TPM threshold trades recall for precision in both directions.

Read that carefully. The improved filter is a genuine advance — a 98% reduction in false positives is what makes a 20-peptide vaccine feasible — and it still retains under half of the real epitopes and explains about half the immunogenicity. **Binding affinity thresholds in the field are commonly set at 500 nM; TESLA's data puts the useful threshold at 34 nM**, more than an order of magnitude tighter, which alone reframes how most published neoantigen lists should be read.

The three presentation parameters are measurable or predictable; the two recognition parameters are proxies:

```python
import numpy as np

def agretopicity(mutant_affinity_nM, wildtype_affinity_nM):
    """TESLA's agretopicity: mutant over wild-type binding affinity, in nM.
    Below 0.1 the mutant binds more than ten-fold more tightly than the
    wild-type peptide, so the epitope is newly presented and the repertoire
    was not tolerized against it. Undefined without a wild-type peptide."""
    return float(mutant_affinity_nM / max(wildtype_affinity_nM, 1e-9))

def foreignness(peptide, pathogen_epitope_db, blosum, gap_open=11, gap_extend=1,
                k=4.86876, a=26.0):
    """Richman/Lukza-style foreignness: a softmax over alignment scores to
    known pathogen epitopes, i.e. how much the neoepitope resembles something
    the repertoire has seen. k and a are the published logistic parameters."""
    from Bio import Align
    aligner = Align.PairwiseAligner(mode="local", substitution_matrix=blosum,
                                    open_gap_score=-gap_open,
                                    extend_gap_score=-gap_extend)
    scores = np.array([aligner.score(peptide, e) for e in pathogen_epitope_db])
    binding_probs = 1.0 / (1.0 + np.exp(k * (a - scores)))
    return float(1.0 - np.prod(1.0 - binding_probs))

def tesla_filter(candidates, aff_cut=34.0, tpm_cut=33.0, stability_cut=1.4,
                 agret_cut=0.1, foreign_cut=1e-16):
    """The TESLA-derived filter. Presentation criteria are conjunctive;
    recognition requires either low agretopicity or high foreignness."""
    kept = []
    for c in candidates:
        presented = (c["affinity_nM"] < aff_cut
                     and c["tpm"] > tpm_cut
                     and c["stability_h"] > stability_cut)
        recognized = (c["agretopicity"] < agret_cut
                      or c["foreignness"] > foreign_cut)
        if presented and recognized:
            kept.append(c)
    return kept
```

## Tumour antigen classes beyond neoantigens

| Class | Example | Tumour specificity | Tolerance |
|---|---|---|---|
| Neoantigen (SNV) | patient-specific | absolute | none; fully foreign |
| Neoantigen (frameshift/indel) | MSI-high tumours | absolute | none; and more foreign per event |
| Cancer-testis antigen | NY-ESO-1, MAGE-A4, PRAME | high (testis is immune-privileged) | partial |
| Lineage antigen | gp100, MART-1, CD19, BCMA | shared with normal lineage | substantial; on-target off-tumour toxicity |
| Overexpressed self | HER2, mesothelin, survivin | quantitative only | substantial |
| Viral antigen | HPV E6/E7, EBV LMP1/2 | absolute | none |
| Public neoantigen | KRAS G12D, TP53 R175H on specific HLA | shared across patients | none |

**Frameshift and indel neoantigens** are disproportionately immunogenic per event, because the downstream sequence is entirely novel rather than a single-residue change, and this is part of why MSI-high tumours respond to checkpoint blockade across histologies.

**Public neoantigens** are the strategically important class: a recurrent driver mutation presented on a common HLA allele gives an off-the-shelf target rather than a bespoke one. KRAS G12D on HLA-C*08:02 and TP53 R175H on HLA-A*02:01 are the worked cases, both with TCRs isolated and clinical activity reported. The constraint is the intersection of mutation frequency and allele frequency, which is small — HLA-C*08:02 is present in roughly 8% of the US population — so each public neoantigen addresses a defined and narrow patient subset.

**Viral antigens** are the best targets in principle: absolutely tumour-specific, no tolerance, and shared across patients. HPV-driven cancers are the demonstrated case.

## TCR engineering and cross-reactivity safety

A TCR-engineered T-cell therapy redirects T cells against an intracellular antigen via MHC, reaching targets that CAR-T (which requires a surface antigen) cannot. The safety problem is specific and severe, with two well-documented failure modes that define the field's testing requirements.

**On-target off-tumour.** The antigen is present on normal tissue. An affinity-enhanced MAGE-A3 TCR caused fatal neurotoxicity through recognition of MAGE-A12 in brain; a carbonic anhydrase IX CAR caused cholangiotoxicity from bile-duct expression. Prevention requires expression profiling of the target across all human tissues at protein level, including tissues usually omitted from panels, and recognition that RNA-level absence does not establish protein-level absence.

**Off-target cross-reactivity.** An affinity-enhanced MAGE-A3 TCR recognized an unrelated peptide from titin presented on the same HLA, causing fatal cardiac toxicity in two patients. The peptide shared limited sequence identity with the intended target; the TCR's degeneracy — a single TCR recognizes on the order of 10⁴–10⁶ distinct peptides — made the cross-reaction possible and unpredictable from sequence similarity alone.

The resulting testing requirement, which affinity enhancement makes mandatory rather than advisable:

```python
from itertools import product

def alanine_scan_motif(peptide, tcr_reactivity_fn, threshold=0.2):
    """Define the TCR's recognition motif by positional alanine scanning,
    then search the proteome for other peptides matching that motif.
    This, not sequence similarity to the target, is the correct search."""
    base = tcr_reactivity_fn(peptide)
    tolerant = {}
    for i in range(len(peptide)):
        mutated = peptide[:i] + "A" + peptide[i + 1:]
        retained = tcr_reactivity_fn(mutated) / base
        tolerant[i] = retained >= threshold      # position tolerates change
    return tolerant

def proteome_motif_search(peptide, tolerant_positions, proteome,
                          mhc_predictor, allele, rank_cut=2.0):
    """Peptides in the human proteome matching at every intolerant position,
    and predicted to be presented on the same allele."""
    fixed = [i for i, tol in tolerant_positions.items() if not tol]
    L = len(peptide)
    hits = []
    for protein_id, seq in proteome.items():
        for s in range(len(seq) - L + 1):
            cand = seq[s:s + L]
            if cand == peptide:
                continue
            if all(cand[i] == peptide[i] for i in fixed):
                if mhc_predictor(cand, allele) <= rank_cut:
                    hits.append({"protein": protein_id, "peptide": cand,
                                 "position": s})
    return hits
```

Full affinity-enhancement safety packages additionally require: X-scan (every position substituted to every residue, defining the full motif), testing against a panel of primary human cells from all major organs including cardiomyocytes — the assay that would have caught the titin cross-reaction — and testing against a panel of HLA-mismatched cells for alloreactivity.

**The affinity trade-off is the design decision.** Natural tumour-reactive TCRs have micromolar affinity for pMHC, because thymic selection removes high-affinity self-reactive clones. Affinity enhancement improves potency and *removes the safety margin that selection provided*. Both fatal cases above involved affinity-enhanced TCRs. The current preference in the field is for natural-affinity or modestly enhanced TCRs with improved signalling or co-stimulation instead, which is a deliberate retreat from the enhancement strategy.

## The link to engineered cell circuits

Where antigen specificity alone cannot provide a therapeutic window, the alternative is to make recognition conditional. The circuit designs of Part XLIII supply the logic, and the target-selection question this Part asks determines which logic is needed:

- **AND gates** (synNotch-driven CAR expression, or split CARs requiring two antigens for signalling) for pairs of antigens each individually present on normal tissue. Requires two targets whose co-expression is tumour-restricted, which is a computable question from single-cell atlases.
- **NOT gates** (inhibitory CARs against an antigen present on normal tissue and lost in tumour) exploit LOH. HLA loss in the tumour is the natural substrate, and this is the one place where tumour HLA LOH is an asset rather than a liability.
- **Logic for antigen escape**: dual-antigen or tandem CARs addressing the CD19-loss relapse mechanism (Ch. 396).
- **Conditional activation** by tumour microenvironment features — hypoxia-responsive promoters, protease-activated masked binders — where no antigen combination suffices.

The target-selection input to all of these is the same: single-cell expression across tumour and all normal tissues, at protein level where possible, with the specific question being not "is this antigen tumour-specific" but "what Boolean function of available antigens is tumour-specific". That is a well-posed computational problem on atlas data, and it is the most direct contribution computation makes to this field.
