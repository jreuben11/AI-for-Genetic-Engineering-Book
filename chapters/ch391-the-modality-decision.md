# Chapter 391 - The Modality Decision

- [The decision is made at target selection, not after](#the-decision-is-made-at-target-selection-not-after)
- [Perturbation type](#perturbation-type)
- [Tissue reach](#tissue-reach)
- [The computational question each modality poses](#the-computational-question-each-modality-poses)
- [A worked decision procedure](#a-worked-decision-procedure)

## The decision is made at target selection, not after

Modality determines where a drug can act, what perturbation it can perform, and which tissues it reaches. Choosing it after a target is nominated inverts the dependency: a target that requires intracellular inhibition of a pocketless protein in the kidney is not a target with a modality problem, it is a target that no current modality addresses, and that should be known before capital is committed (Ch. 362).

The primary partition is compartment.

| Target location | Available modalities |
|---|---|
| Extracellular / secreted | antibody, scaffold, peptide, aptamer, trap/decoy receptor, small molecule |
| Cell surface, extracellular domain | antibody, ADC, CAR/TCR cell therapy, bispecific engager, scaffold, peptide |
| Cell surface, transmembrane or intracellular domain | small molecule, degrader, oligonucleotide, glue |
| Cytosolic | small molecule, degrader, glue, macrocycle (if permeable), oligonucleotide, intrabody (research only) |
| Nuclear | small molecule, degrader, oligonucleotide, gene editing |
| Mitochondrial | small molecule with a targeting motif, mitochondrially targeted oligonucleotide (hard) |
| Lysosomal | enzyme replacement, LYTAC, small molecule |
| Not a protein (RNA, DNA) | ASO, siRNA, RNA-targeting small molecule, editing |

Antibodies do not enter cells at therapeutic exposure, by any format. Oligonucleotides do not reach most tissues. Small molecules reach everywhere and require a pocket. These three facts generate most of the decision.

## Perturbation type

Within a compartment, the required perturbation narrows further:

**Inhibit catalytic activity** — small molecule at the active site; antibody if the active site is extracellular.

**Block a protein–protein interaction** — depends on interface size and character. Interfaces under ~800 Å² with a hot spot can sometimes be addressed by small molecules (the BCL-2 family, MDM2–p53, KRAS–SOS1). Larger, flatter interfaces need antibodies, macrocycles, or a glue that stabilizes an alternative complex.

**Remove the protein** — degrader (if a ligandable surface exists anywhere, not necessarily functional), siRNA/ASO (if the tissue is reachable), or editing (if permanent removal is acceptable). The degrader route is why "no functional pocket" stopped being a terminal objection.

**Restore lost function** — enzyme replacement, gene therapy, splice-switching ASO (nusinersen), readthrough agent, or a chaperone that stabilizes a misfolded variant (ivacaftor/lumacaftor for CFTR). This category has nothing to do with inhibition and is where most rare-disease programmes sit.

**Change localization or form a new complex** — molecular glue or bifunctional. The only modality class that creates an interaction rather than blocking one.

**Reduce transcript level in one tissue** — siRNA for liver (GalNAc), ASO for CNS (intrathecal), neither for most other tissues.

## Tissue reach

The constraint that most often overrides everything else. Approximate accessibility as of late 2026:

| Tissue | Small molecule | Antibody | siRNA | ASO | AAV |
|---|---|---|---|---|---|
| Liver | yes | yes | **yes (GalNAc, routine)** | yes | yes |
| Kidney | yes | limited | emerging | limited | limited |
| CNS | if BBB-permeable | ~0.1% of dose without a shuttle | intrathecal only | **intrathecal, established** | yes, with capsid selection |
| Muscle | yes | limited | emerging (conjugates) | emerging | yes, high dose |
| Eye | yes | **intravitreal, established** | intravitreal | intravitreal | subretinal/intravitreal |
| Lung | inhaled | inhaled, limited | inhaled, difficult | inhaled, difficult | limited |
| Tumour | yes | yes, heterogeneous | no | no | limited |
| Immune cells | yes | yes | ex vivo or LNP | limited | limited |

The liver entry for siRNA is the single most consequential fact in modality selection for the last decade. GalNAc conjugation to the asialoglycoprotein receptor gives hepatocyte-selective delivery with subcutaneous dosing every 3–6 months (inclisiran) and has produced a succession of approvals. No comparable conjugate exists for any other tissue, and that asymmetry explains why the siRNA pipeline is overwhelmingly hepatic.

## The computational question each modality poses

Each modality has a distinct central prediction problem, and the methods do not transfer:

| Modality | Central computational problem | Current state |
|---|---|---|
| Small molecule | binding affinity and selectivity from structure; ADMET | mature; FEP ~1 kcal/mol in-series |
| Antibody | epitope-conditioned CDR design; developability | hit rates 1–14%, affinity modest (Ch. 387) |
| Macrocycle/peptide | passive membrane permeability from conformational ensemble | the hard problem (Ch. 392) |
| ASO/siRNA | on-target potency and off-target hybridization | thermodynamics tractable; off-target prediction imperfect |
| RNA-targeting small molecule | pocket definition in a dynamic RNA; transcriptome selectivity | immature (Ch. 394) |
| Degrader | ternary complex geometry and cooperativity | partially tractable (Ch. 395) |
| Molecular glue | prediction of a neo-interface that does not exist in either partner | largely unsolved |
| Cell therapy | potency assay design; dose–expansion–response | empirical (Ch. 396) |
| Gene editing | guide efficiency and off-target editing | the best-predicted problem in this table |

## A worked decision procedure

Given a validated target hypothesis, in order:

1. **Where is the target protein?** Determines the compartment row.
2. **What perturbation does the biology require, and to what depth?** From the graded-depletion experiment (Ch. 366). If >90% knockdown is needed, reversible occupancy-based inhibition is excluded; degradation or nucleic acid required.
3. **What tissue?** From the expression atlas and the disease mechanism. Intersect with the tissue-reach table. This step eliminates most options.
4. **Is there a site?** Fragment screening or ensemble pocket prediction (Ch. 365) for small molecules; surface accessibility for antibodies; any ligandable surface for degraders; sequence uniqueness for oligonucleotides.
5. **What exposure duration?** Chronic daily oral, chronic quarterly subcutaneous, acute intravenous, or one-time. Sets format and modality jointly.
6. **What is the precedent?** A modality with no approved product in that tissue carries a development risk independent of the molecule.

Worked examples:

*PCSK9.* Secreted, hepatic origin, requires near-complete suppression, chronic. Antibody (extracellular, established) and siRNA (hepatic, GalNAc) both work and both are approved. Oral small molecules against the PCSK9–LDLR interface required a macrocycle, which is where enlicitide and related programmes sit — the interface is large and flat, so the modality follows from the interface rather than from preference.

*KRAS G12C.* Intracellular, cytosolic, requires covalent engagement of a cryptic pocket present only in the GDP state. Only a small molecule can do this. No antibody format and no oligonucleotide addresses the mutant protein selectively, and the allele-specific covalent chemistry is the entire mechanism.

*Transthyretin amyloidosis.* Hepatic production, extracellular aggregation. Three modalities are approved against the same target: a small-molecule tetramer stabilizer (tafamidis), an siRNA (patisiran, vutrisiran), and an ASO (inotersen, eplontersen) — plus a one-time CRISPR knockout (NTLA-2001/nex-z) in trials. This is the rare case where the modality choice is a commercial and dosing-convenience question rather than a feasibility one, and it is instructive precisely because the target permits all of them.

*A nuclear transcription factor in the kidney.* Intracellular, no pocket, tissue not reachable by oligonucleotides. Degrader is the only candidate, and it requires a ligandable surface and E3 expression in the relevant kidney cell type. If neither exists, the honest answer is that there is no modality, and the programme should not start.
