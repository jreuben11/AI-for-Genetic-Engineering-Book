# Chapter 1 - The Central Dogma as an Information System

- [The three polymers](#the-three-polymers)
- [Encoding](#encoding)
- [Transcription](#transcription)
- [Translation](#translation)
- [Where the abstraction leaks](#where-the-abstraction-leaks)
- [Why this matters for modelling](#why-this-matters-for-modelling)

## The three polymers

Biology runs on three linear heteropolymers. Each is a string over a small alphabet, and each string is read by machinery that is itself built from one of the three.

**DNA** is a sequence over `{A, C, G, T}`, stored as two antiparallel strands held together by base pairing: A pairs with T, G with C. The pairing is the error-correction and the replication mechanism at once — either strand determines the other, so a damaged strand can be rebuilt from its partner, and separating the strands yields two templates. Chemically the backbone has a direction, conventionally written 5′→3′ (the numbers index carbon atoms in the sugar). The two strands run opposite ways, so the complement of `5'-ATGC-3'` on the partner strand is `5'-GCAT-3'`, read in its own 5′→3′ direction. This is the **reverse complement**, and it is the single most consequential symmetry in the field: a double-stranded DNA molecule is the same physical object whether you read it forward or read its reverse complement, which means any model of DNA that gives different answers for a sequence and its reverse complement is wrong by construction (Ch. 10).

**RNA** is a sequence over `{A, C, G, U}` — uracil replaces thymine — with a 2′-hydroxyl on the sugar that DNA lacks. That one extra oxygen makes RNA chemically reactive and thermodynamically less stable, which is why DNA is used for storage and RNA for transient working copies. RNA is usually single-stranded, so it folds back on itself into structure (Ch. 4), and that structure can be catalytic.

**Protein** is a sequence over 20 standard amino acids, with a backbone of repeating N-Cα-C units and a side chain hanging off each Cα. The side chains differ in size, charge, polarity and hydrogen-bonding capacity, and it is their interaction with each other and with water that drives the chain to fold into a specific three-dimensional structure (Ch. 5). Proteins do nearly all the mechanical and catalytic work in a cell.

## Encoding

The map from nucleotide triplets to amino acids is the **genetic code**. 64 codons encode 20 amino acids plus a stop signal, so the code is degenerate: most amino acids have multiple codons, and the redundancy is concentrated in the third position. The standard code is nearly universal, with documented variants in mitochondria, ciliates and some bacteria; NCBI maintains them as numbered translation tables.

```python
from itertools import product

BASES = "TCAG"
# NCBI translation table 1, in codon order TTT, TTC, TTA, ... GGG
AA1 = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON_TABLE = {"".join(c): aa for c, aa in zip(product(BASES, repeat=3), AA1)}

COMPLEMENT = str.maketrans("ACGTN", "TGCAN")

def revcomp(seq: str) -> str:
    return seq.translate(COMPLEMENT)[::-1]

def translate(seq: str, table=CODON_TABLE) -> str:
    seq = seq.upper().replace("U", "T")
    n = len(seq) - len(seq) % 3
    return "".join(table.get(seq[i:i + 3], "X") for i in range(0, n, 3))

def orfs(seq: str, min_aa: int = 50):
    """Open reading frames in all six frames, as (strand, offset, protein)."""
    for strand, s in (("+", seq.upper()), ("-", revcomp(seq.upper()))):
        for frame in range(3):
            protein = translate(s[frame:])
            start = None
            for i, aa in enumerate(protein):
                if aa == "M" and start is None:
                    start = i
                elif aa == "*" and start is not None:
                    if i - start >= min_aa:
                        yield strand, frame + 3 * start, protein[start:i]
                    start = None
```

Two properties of this encoding matter for modelling. First, the degeneracy means that synonymous substitutions change the DNA string without changing the protein string — so a model trained on DNA sees variation that a model trained on protein does not, and that variation is not noise: codon choice influences translation speed, mRNA structure and stability (Ch. 4), and synonymous-site patterns carry the signal that selection tests exploit (Ch. 96). Second, the code has no punctuation between codons, so the reading frame must be established externally. A single-nucleotide insertion or deletion shifts every downstream codon — a **frameshift** — which typically destroys the protein. This asymmetry, where indels not divisible by three are catastrophic and substitutions are usually tolerable, shapes the mutational spectra that variant interpretation relies on (Ch. 48).

## Transcription

Transcription copies a DNA segment into RNA. RNA polymerase binds a **promoter**, melts the duplex locally, and synthesizes an RNA strand complementary to the template strand — therefore identical to the other strand (the "coding" or "sense" strand) with U for T. Which strand is the template is determined by the promoter's orientation, which is why genes have a strand and why genomic coordinates are intervals with a sign (Ch. 2).

In eukaryotes the primary transcript is then processed: a 7-methylguanosine cap is added at the 5′ end, introns are excised and exons ligated by the spliceosome, and the 3′ end is cleaved and polyadenylated. Because splice-site choice is combinatorial, one gene yields many mature mRNAs (Ch. 4). Transcription is also the dominant point of regulation — the rate at which a gene is transcribed is set by transcription factors binding nearby regulatory DNA, by the accessibility of that DNA within chromatin, and by the three-dimensional proximity of distal enhancers (Ch. 3).

## Translation

The ribosome reads mRNA in triplets and polymerizes the corresponding amino acids. Transfer RNAs supply the adapter: each tRNA has an anticodon that base-pairs with a codon and carries the amino acid that an aminoacyl-tRNA synthetase has charged onto it. The synthetases are where the code is physically implemented — the correspondence between codon and amino acid is enforced by 20 enzymes that each recognize one amino acid and its cognate tRNAs. Initiation typically begins at an AUG in a favourable sequence context, elongation proceeds until a stop codon enters the ribosome's A site, and release factors hydrolyse the finished chain.

Translation is not uniform in speed. Codons read by abundant tRNAs are decoded faster, and the resulting rhythm affects co-translational folding — so codon optimization for heterologous expression (Ch. 133; see Ch. 7 for the classical practice) is a real engineering lever and not merely cosmetic.

## Where the abstraction leaks

The clean picture — DNA stores, RNA transmits, protein acts — is a useful first-order model and is wrong in specific, important ways. Crick's original statement was narrower than the textbook version: it asserted only that sequence information cannot flow *out of* protein back into nucleic acid. That restriction has held. Nearly everything else in the popular formulation has exceptions.

**Reverse transcription.** Retroviruses, including HIV, carry RNA genomes and an enzyme that synthesizes DNA from an RNA template. The same chemistry operates endogenously: retrotransposons constitute a large fraction of mammalian genomes and are still mobile (Ch. 2), and telomerase is a reverse transcriptase that extends chromosome ends from an internal RNA template. Reverse transcriptase is also the foundation of RNA-seq and of every cDNA-based assay (Ch. 8), and the molecular basis of prime editing.

**Catalytic RNA.** Ribozymes catalyse chemistry, which breaks the protein monopoly on function. The peptidyl transferase centre of the ribosome — the site where the peptide bond is actually formed — is RNA, not protein, which makes the ribosome itself a ribozyme and implies that translation evolved in an RNA-dominated world. Self-splicing introns, RNase P and the spliceosome's catalytic core are RNA. Riboswitches are mRNA segments that bind small molecules and change their own structure to gate expression, making them regulatory elements encoded in the transcript rather than in DNA, and useful as engineered sensors.

**Information in structure, not sequence.** Prions are proteins that propagate a conformational state: a misfolded form templates the misfolding of correctly folded copies of the same protein. The heritable information is the fold, not a nucleic acid sequence — a mode of inheritance with no sequence representation at all. Established for the mammalian PrP protein and for several fungal prions, where prion states act as heritable epigenetic switches.

**Epigenetic inheritance.** DNA methylation (5-methylcytosine at CpG dinucleotides in mammals) and histone modifications carry heritable regulatory state that is copied through cell division without altering the underlying sequence. Genomic imprinting makes expression depend on parental origin. This is why a cell type is not predictable from genome sequence alone, and why cell identity needs its own representation (Ch. 6, Ch. 12), and it is the reason methylation is measured directly by bisulfite sequencing or inferred from nanopore raw signal (Ch. 25).

**One-to-many and many-to-one mappings.** The gene-to-protein relationship is not a function in either direction. Alternative splicing, alternative promoters and alternative polyadenylation produce multiple transcripts per locus; RNA editing (ADAR-mediated A-to-I, read as G by the ribosome) changes codons post-transcriptionally; programmed ribosomal frameshifting and stop-codon readthrough produce proteins the annotated reading frame does not predict; proteolytic processing cuts one translated chain into several functional peptides; and post-translational modification creates distinct **proteoforms** from one sequence (Ch. 79). Conversely, upstream open reading frames and overlapping genes mean one stretch of DNA can encode more than one product. Any pipeline that assumes one gene, one protein will silently mis-handle a substantial minority of loci.

**Non-coding function.** A large share of transcription produces RNA that is never translated: ribosomal and transfer RNAs, small nuclear and nucleolar RNAs, microRNAs and small interfering RNAs that repress targets by complementarity, and long non-coding RNAs with a range of scaffolding and regulatory roles (Ch. 4). Treating "gene" as synonymous with "protein-coding gene" discards most of the transcriptome.

## Why this matters for modelling

Each leak in the abstraction corresponds to a modelling decision. Reverse transcription and transposition mean the genome contains near-duplicate sequence at high copy number, which is the direct cause of both mapping ambiguity (Ch. 23) and the homology-driven leakage that inflates benchmarks when splits are random (Ch. 14). Degeneracy of the code means DNA-level and protein-level models see different things and are not interchangeable. Epigenetic state means that sequence-to-phenotype models are underdetermined without a measurement of cell state. And the fact that function is carried by folded structure, not by the string, is what motivates the entire structural-representation apparatus of Ch. 11 and the structure-prediction literature of Track B.

The practical summary: the central dogma gives the data types and the arrows between them, and every arrow in the diagram has a well-characterized exception that someone will eventually encounter in a dataset.
