# Chapter 123 - RNA Models

- [RNA language models](#rna-language-models)
- [Secondary structure prediction and the generalisation gap](#secondary-structure-prediction-and-the-generalisation-gap)
- [Tertiary structure](#tertiary-structure)
- [Splice site prediction](#splice-site-prediction)
- [Translation efficiency and UTR design](#translation-efficiency-and-utr-design)
- [Coding sequence optimisation](#coding-sequence-optimisation)

RNA differs from DNA as a modelling target in three ways that change the architecture. It is single-stranded, so there is no reverse-complement symmetry to exploit (Ch. 118) and base pairing is intramolecular rather than between strands. Its function usually depends on a folded structure, so sequence alone underdetermines behaviour to a greater degree than for DNA. And its functional classes are heterogeneous: an mRNA of 2 kb with a 5' UTR, coding sequence and 3' UTR, a tRNA of 76 nt with a fixed cloverleaf, a lncRNA of 100 kb with no known structure, and a ribozyme with a catalytic core are different objects that happen to share an alphabet.

## RNA language models

The masked and autoregressive objectives transfer directly. RNA-FM, RiNALMo (arXiv:2403.00043), ERNIE-RNA and successors train on Rfam, RNAcentral and nt, typically at single-nucleotide resolution, and produce embeddings used for structure prediction, function classification and interaction prediction. RiNALMo's claim is that general-purpose pretraining generalises to structure prediction tasks, which is the RNA analogue of the protein-LM result that masked pretraining recovers structural information (Ch. 127).

The crucial limitation is corpus size. UniProt holds hundreds of millions of protein sequences and GenBank holds $10^{13}$ nucleotides of DNA; the non-redundant non-coding RNA universe is far smaller once structural redundancy is removed. CHANRG (arXiv:2603.22330) curated 170,083 structurally non-redundant ncRNAs from more than 10 million sequences in Rfam 15.0 — a 60-fold reduction, with structure-aware deduplication using bpRNA-CosMoS similarity removing about 33-fold more redundancy than sequence-identity filtering alone. An RNA language model therefore sits in a much tighter data regime than its DNA and protein counterparts, and the consequences show up in generalisation.

Context length is the second constraint. Full-length mRNAs commonly exceed the windows used to pretrain RNA foundation models, so a model pretrained at 1 kb cannot see a transcript's 5' UTR and 3' UTR simultaneously — and regulatory interaction between them is a known determinant of translation and stability. Long-context RNA models (RIBOSPAN, arXiv:2608.22849) and hybrid state-space architectures for full-length mRNA (Helix-mRNA, arXiv:2502.13785) address this with the same operator substitutions used in Ch. 118. A related evaluation finding: benchmarks that mean-pool token embeddings over a whole transcript discard regional structure, and regional pooling over UTR and CDS segments recovers signal that global pooling destroys (bioRxiv 10.64898/2026.11.12.766253).

## Secondary structure prediction and the generalisation gap

Secondary structure is the set of base pairs, conventionally represented in dot-bracket notation or as a binary contact matrix. Three method classes exist: thermodynamic folding by dynamic programming over a nearest-neighbour free-energy model (RNAfold, Vienna), learned thermodynamic parameters with a structured decoder (EternaFold, CONTRAfold), and direct neural prediction of the contact matrix (SPOT-RNA, UFold, bpFold) or a neural head on a foundation model.

The headline accuracies of the neural methods do not survive distribution shift. Across 29 predictors evaluated on CHANRG's hierarchical out-of-distribution splits — unclassified architectures, evolutionary clans absent from training, and families with sparse phylogenetic coverage — foundation-model methods had the highest held-out accuracy and lost most of it out of distribution: mean base-pair F1 of 0.6731 on the standard test split against 0.1796 across the OOD splits, retaining 26.7%. Structured decoders scored 0.3015 on the test split and retained 92.3%; the direct neural predictor bpFold retained 82.5%. Restricting to sequences of 50-200 nt, foundation models fell from 0.7016 to 0.2074, so sequence length does not explain the gap.

The interpretation is uncomfortable and should be stated plainly: on familiar families, a learned model substantially beats a thermodynamic one; on an unfamiliar family — which is the case for any novel designed RNA or newly discovered ncRNA class — the thermodynamic model is more reliable, and the learned model's advantage is largely family recognition. For design work in Part XVII, where the target is by construction not a member of a known family, this reverses the default tool choice. Hybrid strategies that use a learned model's predictions as soft constraints on a thermodynamic decoder, or on-policy iterative refinement of a decoder over a frozen foundation model, are the current attempts to keep the accuracy and recover the robustness.

```python
# Thermodynamic baseline and ensemble diversity; run this before trusting a learned model
# on an unfamiliar family. ViennaRNA exposes partition-function quantities that a
# single MFE structure hides.
import RNA

def fold_report(seq: str):
    fc = RNA.fold_compound(seq)
    mfe_struct, mfe = fc.mfe()
    fc.exp_params_rescale(mfe)
    _, ensemble_free_energy = fc.pf()
    bppm = fc.bpp()                                   # 1-indexed upper-triangular
    n = len(seq)
    paired = [sum(bppm[i][j] for j in range(i + 1, n + 1)) +
              sum(bppm[j][i] for j in range(1, i)) for i in range(1, n + 1)]
    return {
        "mfe_structure": mfe_struct,
        "mfe": mfe,
        "ensemble_free_energy": ensemble_free_energy,
        "ensemble_diversity": fc.mean_bp_distance(),   # high means ill-defined fold
        "unpaired_prob": [1.0 - p for p in paired],    # accessibility per position
    }
```

Ensemble diversity is the quantity most often omitted. A sequence with a low MFE but high ensemble diversity does not have a single structure, and a predicted dot-bracket string for it is misleading regardless of which method produced it.

## Tertiary structure

RNA 3D structure prediction has not had its AlphaFold2 moment. The reasons are structural rather than methodological: the PDB contains roughly two orders of magnitude fewer RNA structures than protein structures, RNA tertiary folds depend strongly on divalent cations and solution conditions that sequence does not encode, and the backbone has more rotatable degrees of freedom per residue than a protein backbone. All-atom co-folding models (AlphaFold 3, Boltz, Chai; Ch. 130) predict protein-RNA complexes and standalone RNA, and dedicated methods (RhoFold, DRfold, Nucleo, bioRxiv 10.64898/2026.12.07.771142) continue to improve global accuracy, but accuracy for a novel RNA fold remains well short of what protein structure prediction delivers, and CASP RNA categories continue to show large error bars.

For engineering, the practical consequence is that RNA design is done against secondary structure and sequence-level oracles, not against predicted 3D coordinates, except where a protein-RNA interface is the target and the protein side carries the structural burden (Ch. 144).

## Splice site prediction

SpliceAI (Jaganathan et al., *Cell* 2019) reframed splicing as per-nucleotide classification: for each position in a pre-mRNA, predict the probability that it is a donor, an acceptor, or neither, from a stack of dilated residual convolution blocks with 5,000 bp of flanking context on each side (10 kb total). Long context is what distinguishes it from earlier motif-based predictors — a splice site's usage depends on exonic and intronic splicing enhancers and silencers distributed over kilobases, not on the 9-mer at the junction.

Pangolin (Zeng & Li, *Genome Biol.* 2022, bioRxiv 2021.07.06.451243) extends this in the direction that matters clinically. Its network is 16 stacked dilated residual blocks with skip connections, architecturally close to SpliceAI, with final layers producing per-tissue outputs; inputs are at least 10,001 bp, drawing on up to 5,000 bp either side of the target. It predicts not only whether a dinucleotide is a splice site but the *usage* of that site, in heart, liver, brain and testis, trained on RNA-seq from human, rhesus macaque, rat and mouse with usage quantified by SpliSER after STAR mapping (up to 8 samples per species per tissue, 4 for testis in non-human species).

Reported gains over SpliceAI: top-1 accuracy 79% against 75% and top-0.5 accuracy 94% against 87% on test chromosomes, with AUPRC 0.85 against 0.77; on the MFASS rare-variant splicing assay, AUPRC 0.49 against 0.47, with precision at 25% recall 87% against 81% and at 50% recall 46% against 39%; on sQTLs, 57% with a predicted causal SNP within one order of magnitude of the lead SNP's p-value against 53%; on ClinVar extended splice regions, AUPRC 0.88 against 0.84.

The MFASS precision figures are the ones to carry. At 50% recall, the better model is right 46% of the time. Splice-disruption prediction is not a solved problem, and the gap between a strong ClinVar AUPRC (0.88) and a weak MFASS precision reflects that ClinVar variants are enriched for canonical, easily-predicted disruptions while MFASS saturates a region with variants of every kind.

AlphaGenome's splicing heads (Ch. 120) are state of the art on 6 of 7 splicing benchmarks, with ClinVar deep-intronic/synonymous auPRC 0.66 against Pangolin's 0.64 — and Pangolin still leading on MFASS, 0.54 to 0.51. The pairwise donor-acceptor representation is the architectural reason: a junction is a relation between two positions, and a per-position track cannot express which donor pairs with which acceptor, only that both are used.

A further systematic weakness: splicing predictors are sensitive to the three-nucleotide periodicity that codon usage creates in coding regions and that is largely absent from introns, so a model can separate exonic from intronic context by reading frame rather than by splicing signal. Training that includes non-coding RNA reduces this reading-frame bias and improves splice-variant prediction (LORIS, bioRxiv 10.64898/2026.12.14.773968). Gene-specific evaluation also matters: for genes where splicing is a dominant disease mechanism, genome-wide predictors miss exon-edge variants that gene-specific rules catch (bioRxiv 10.64898/2026.12.08.772101), which is an argument for routing by gene as well as by variant class (Ch. 121).

## Translation efficiency and UTR design

The 5' UTR controls translation initiation through its length, secondary structure near the cap, upstream open reading frames and start-codon context (Kozak). The quantity usually predicted is mean ribosome load (MRL) from polysome profiling or translation efficiency (TE) from ribosome profiling. Optimus 5-Prime established the approach by training a CNN on MRL measured for a library of random 50-mers; UTR-LM and successors replaced the CNN with a pretrained RNA language model and added structure features.

Design in this space has become a benchmark for guided generative modelling. The objective is multi-objective and constrained: maximise MRL or TE while preserving naturalness, avoiding spurious uAUGs, controlling cap-proximal structure, and — for therapeutic mRNA — remaining valid under N1-methylpseudouridine substitution, which changes base-pairing thermodynamics and therefore invalidates structure predictions computed for unmodified RNA. Conditional diffusion over discrete sequence (UTR-Diffusion, bioRxiv 10.64898/2026.08.25.746997), structure-aware conditional transformers for m1$\Psi$-modified UTRs (arXiv:2608.21696), masked autoregressive models with continuous guidance (UTRMAR, arXiv:2612.22580), and controlled comparisons of guidance mechanisms (HydraFlow, arXiv:2612.03343) are the current method families; the discrete generative machinery is the same as in Ch. 139 and Ch. 150.

The 3' UTR controls stability, localisation and miRNA targeting and has its own dedicated models (EukaUTR, bioRxiv 10.64898/2026.09.07.749809).

## Coding sequence optimisation

For a therapeutic mRNA the amino acid sequence is fixed and the nucleotide sequence is free up to synonymous substitution — roughly $3^{300}$ choices for a 300-residue protein. The objective combines codon adaptation to the host tRNA pool, avoidance of destabilising secondary structure, GC content within a synthesisable range, removal of cryptic splice sites and polyadenylation signals, and avoidance of restriction sites and repeats that defeat synthesis (Ch. 145).

LinearDesign (Zhang et al., *Nature* 2023) solves the structure-and-codon-usage objective exactly in linear time by intersecting the lattice of synonymous sequences with a stochastic context-free grammar for RNA folding, so the joint optimum of minimum free energy and codon adaptation index is obtained by dynamic programming rather than search. This is the rare case in this book where a design problem has an exact polynomial algorithm, and it should be preferred to a learned sampler for the objectives it covers. Learned codon models (CodonBERT and successors) address objectives the grammar cannot express — context-dependent codon preferences, ribosome pausing, tissue-specific tRNA availability — and have been assessed specifically for context-aware codon optimisation in nucleic-acid medicines (bioRxiv 10.64898/2026.08.11.744178). Evo 2's failure to capture codon usage bias (Ch. 122) is a direct warning against using a general nucleotide model for this task.

```python
# Codon adaptation index: the baseline every codon optimiser must beat, and the
# constraint a learned model should be checked against.
from collections import defaultdict
from math import exp, log

def relative_adaptiveness(reference_cds: list[str], table: dict[str, str]):
    """w_c = f(c) / max_{c' synonymous with c} f(c'), from a host reference gene set."""
    counts = defaultdict(int)
    for cds in reference_cds:
        for i in range(0, len(cds) - 2, 3):
            counts[cds[i:i + 3]] += 1
    by_aa = defaultdict(list)
    for codon, aa in table.items():
        by_aa[aa].append(codon)
    w = {}
    for aa, codons in by_aa.items():
        m = max(counts[c] for c in codons) or 1
        for c in codons:
            w[c] = max(counts[c], 1) / m
    return w

def cai(cds: str, w: dict[str, float]) -> float:
    codons = [cds[i:i + 3] for i in range(0, len(cds) - 2, 3)]
    codons = [c for c in codons if c in w]
    return exp(sum(log(w[c]) for c in codons) / len(codons))
```

CAI is a weak objective on its own — it ignores structure, ignores position, and saturates — but it is cheap, interpretable and a necessary sanity check on any learned optimiser, which should not be producing sequences with CAI below the host's own median.
