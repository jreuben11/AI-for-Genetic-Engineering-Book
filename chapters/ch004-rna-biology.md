# Chapter 4 - RNA Biology

- [Splicing](#splicing)
  - [Alternative splicing](#alternative-splicing)
- [3′ end formation](#3-end-formation)
- [Structure and stability](#structure-and-stability)
- [Small RNAs](#small-rnas)
- [Long non-coding RNAs](#long-non-coding-rnas)
- [RNA modification](#rna-modification)
- [Engineering handles](#engineering-handles)

## Splicing

The spliceosome excises introns and ligates exons. It is a ribonucleoprotein machine built from five small nuclear RNAs (U1, U2, U4, U5, U6) plus over a hundred proteins, and it recognizes its substrate through short, degenerate signals:

- the **5′ splice site** (donor), consensus `MAG|GTRAGT` with the `GT` dinucleotide nearly invariant,
- the **branch point**, an adenosine 18-40 nt upstream of the 3′ end, weakly specified in mammals,
- the **polypyrimidine tract**, and
- the **3′ splice site** (acceptor), ending in a near-invariant `AG`.

A minor spliceosome (U11/U12) handles a small class of introns with `AT-AC` termini. Catalysis proceeds by two transesterifications: the branch-point 2′-OH attacks the 5′ splice site to form a lariat, then the freed 5′ exon attacks the 3′ splice site.

The signals carry nowhere near enough information to specify splice sites: the human genome contains vastly more `GT` and `AG` dinucleotides in favourable context than there are real splice sites. Discrimination comes from **splicing regulatory elements** — exonic and intronic splicing enhancers and silencers bound by SR proteins and hnRNPs — from exon and intron length, from the kinetics of co-transcriptional splicing, and from secondary structure occluding or exposing sites. This is why splice-site prediction was one of the first genomics problems where deep learning decisively beat hand-built models: SpliceAI (Jaganathan et al., *Cell* 2019) takes 10 kb of flanking sequence and predicts per-nucleotide donor/acceptor probability, and its variant-effect scores became the de facto standard for splice-disrupting variant interpretation (Ch. 48). Successors (Pangolin, SpliceTransformer, and splice-aware probes of genomic foundation models) extend to tissue-specific usage and longer context.

### Alternative splicing

Most human multi-exon genes are alternatively spliced. The event classes, which are also the units every quantification tool reports:

| Event | Description |
|---|---|
| Cassette exon (SE) | exon included or skipped |
| Mutually exclusive exons | exactly one of two exons included |
| Alternative 5′ / 3′ splice site | shifted donor or acceptor within an exon |
| Intron retention | intron retained in the mature transcript |
| Alternative first / last exon | coupled to alternative promoter / polyadenylation |

Inclusion is quantified as **percent spliced in** (PSI, Ψ): the fraction of transcripts containing the feature, estimated from junction-spanning reads. Differential splicing is a change in Ψ between conditions, and the dominant tools are rMATS, LeafCutter (which works on intron clusters rather than annotated events, so it detects unannotated splicing) and MAJIQ (Ch. 59).

Intron retention deserves separate mention: it is common, frequently coupled to nonsense-mediated decay as a regulatory mechanism (detained introns), and it is systematically confounded with pre-mRNA contamination and with DNA contamination in short-read data, so apparent retention requires careful controls.

Splicing is a major disease mechanism. Roughly 10-30% of pathogenic variants are estimated to act through splicing, including many that look synonymous or intronic and are therefore missed by coding-centric filters. Therapeutically it is also tractable: antisense oligonucleotides that redirect splicing are approved drugs (nusinersen for spinal muscular atrophy, which promotes *SMN2* exon 7 inclusion; eteplirsen-class exon-skipping for Duchenne muscular dystrophy), and small molecules that modulate the spliceosome (risdiplam) work by the same logic.

## 3′ end formation

Cleavage and polyadenylation requires a `AAUAAA` hexamer (or a weaker variant) 10-30 nt upstream of the cleavage site and a downstream GU-rich element. Most human genes have multiple polyadenylation sites, and **alternative polyadenylation** shifts 3′ UTR length, changing the complement of microRNA and RNA-binding-protein sites and therefore the transcript's stability and localization. Proliferating and transformed cells systematically shorten 3′ UTRs, which removes repressive elements and raises protein output without changing transcription. Standard 3′-end-counting RNA-seq protocols (10x Genomics and similar) are sensitive to this and insensitive to everything else in the transcript, a bias worth remembering when interpreting single-cell data (Ch. 60).

## Structure and stability

Single-stranded RNA folds. Watson-Crick pairs plus the GU wobble generate helices; unpaired regions form hairpin loops, internal loops, bulges and multiloops; helices stack coaxially. The free energy of a secondary structure is modelled additively from experimentally measured nearest-neighbour stacking and loop-penalty parameters (the Turner rules), and minimum-free-energy folding is a dynamic program over that model — ViennaRNA's `RNAfold`, `mfold`/UNAFold and RNAstructure are the standard implementations. The partition function (McCaskill's algorithm) gives base-pair probabilities, which are far more useful than a single MFE structure because the MFE structure is frequently not the dominant conformation.

The Nussinov recursion is the instructive core: maximize pairs, ignore energetics.

```python
from functools import lru_cache

PAIRS = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")}

def nussinov(seq: str, min_loop: int = 3) -> str:
    """Maximum-pairing secondary structure in dot-bracket notation. O(n^3)."""
    seq = seq.upper().replace("T", "U")
    n = len(seq)
    dp = [[0] * n for _ in range(n)]

    for span in range(min_loop + 1, n):
        for i in range(n - span):
            j = i + span
            best = dp[i + 1][j]                        # i unpaired
            if (seq[i], seq[j]) in PAIRS:
                best = max(best, dp[i + 1][j - 1] + 1)  # i pairs j
            for k in range(i + 1, j):                   # bifurcation
                best = max(best, dp[i][k] + dp[k + 1][j])
            dp[i][j] = best

    structure = ["."] * n

    def traceback(i: int, j: int) -> None:
        if j - i <= min_loop:
            return
        if dp[i][j] == dp[i + 1][j]:
            return traceback(i + 1, j)
        if (seq[i], seq[j]) in PAIRS and dp[i][j] == dp[i + 1][j - 1] + 1:
            structure[i], structure[j] = "(", ")"
            return traceback(i + 1, j - 1)
        for k in range(i + 1, j):
            if dp[i][j] == dp[i][k] + dp[k + 1][j]:
                traceback(i, k)
                traceback(k + 1, j)
                return

    traceback(0, n - 1)
    return "".join(structure)
```

Nussinov is not used in practice — it has no energy model and produces biologically implausible structures — but it exposes the recursion shape that every real folder extends, and the O(n^3) cost that motivated linear-time approximations (LinearFold, LinearPartition) for transcript-length RNA. Thermodynamic folding also ignores pseudoknots, which are excluded for tractability and are functionally important (ribosomal frameshifting elements, telomerase RNA, riboswitches); predicting them is NP-hard under general energy models and is handled by restricted-class algorithms or learned models.

Experimental structure probing (SHAPE, DMS-MaPseq, PARS) measures per-nucleotide flexibility transcriptome-wide and is used both as a validation set and as a soft constraint in folding. Learned structure predictors (SPOT-RNA, UFold, and RNA foundation models) improve on thermodynamic folding for families represented in training and have been repeatedly shown to generalize poorly to novel folds — the same homology-leakage problem as elsewhere (Ch. 14), aggravated here because the number of structurally distinct RNA families with solved structures is small.

**Stability** is set by the cap, the poly(A) tail and its binding proteins, 3′ UTR elements, codon composition (codon optimality couples translation elongation to deadenylation), and m6A-dependent decay. Degradation runs through deadenylation followed by decapping and 5′→3′ exonucleolysis (XRN1) or 3′→5′ exosome activity. **Nonsense-mediated decay** degrades transcripts with a stop codon more than ~50 nt upstream of the last exon-exon junction; it is a quality-control pathway, a determinant of whether a truncating variant produces a truncated protein or no protein at all (which changes the predicted consequence of a variant, Ch. 48), and a regulated process that targets a few percent of normal transcripts.

## Small RNAs

**microRNAs** are ~22 nt, processed from hairpin precursors by Drosha and Dicer, loaded into Argonaute, and direct the RISC complex to transcripts with complementarity to the miRNA's **seed** (nucleotides 2-7). Repression is by translational inhibition and deadenylation-coupled decay. A human miRNA has hundreds of predicted targets and each is typically repressed modestly, so miRNA regulation is a broad, shallow dampening rather than a switch. Target prediction (TargetScan, miRanda, and learned successors) is driven primarily by seed match quality, site context and conservation, and its precision against measured repression remains limited — a standing example of a problem where the sequence determinants are known and the quantitative model still underperforms.

**siRNAs** are perfectly complementary and direct Argonaute-2 to cleave the target. This is the basis of RNAi as an experimental tool and as a drug class: siRNA therapeutics with GalNAc conjugation for hepatocyte delivery are approved (patisiran, givosiran, inclisiran, lumasiran, vutrisiran), and design now centres on chemical modification patterns for stability and on off-target seed effects, which are the main liability. Off-target prediction is a sequence-matching problem with a thermodynamic component and has its own leakage pathology: public siRNA efficacy datasets contain far fewer distinct molecules than rows, so random splits over rows place duplicates on both sides.

**piRNAs** silence transposable elements in the germline, and are the reason TE mobilization is restricted rather than runaway (Ch. 2).

## Long non-coding RNAs

Transcripts over 200 nt with no substantial ORF. Tens of thousands are annotated in human; a small minority have demonstrated function, and for those the mechanisms are diverse: *XIST* coats the inactive X and recruits silencing machinery; *HOTAIR* and similar act as scaffolds for chromatin complexes; some lncRNAs function as microRNA sponges; others act in cis through the act of transcription rather than through the RNA product. The field's methodological problem is that transcription is pervasive and a transcript's existence is weak evidence of function; lncRNA conservation is low at the sequence level and sometimes retained at the level of synteny and structure. Many annotated lncRNAs also contain small ORFs that are translated into micropeptides detectable by ribosome profiling and proteomics, so the coding/non-coding boundary is softer than the annotation implies.

## RNA modification

Over 170 chemical modifications are catalogued across RNA classes (MODOMICS). The ones that matter for modelling:

- **m6A** (N6-methyladenosine), the most abundant internal mRNA modification, deposited by the METTL3/METTL14 complex in a `DRACH` context, removed by FTO and ALKBH5, read by YTH-domain proteins. It affects splicing, export, translation efficiency and stability, and its mapping (MeRIP-seq, miCLIP, and direct detection from nanopore signal) is still contested in precision.
- **m5C**, **pseudouridine** (Ψ), **m1A**, and 2′-O-methylation, enriched in rRNA and tRNA and present in mRNA at lower stoichiometry.
- **A-to-I editing** by ADAR, read as G by the ribosome and by sequencing. It is extremely abundant in primate *Alu* elements (Ch. 2), mostly in UTRs and introns, and occasionally recodes proteins (the *GRIA2* Q/R site is essential). Because inosine reads as G, editing appears as apparent A→G variants in RNA-seq that are absent from DNA, which is both a confounder for RNA-based variant calling and the basis for editing detection.

Modification matters for engineering: substituting N1-methylpseudouridine for uridine reduces innate immune sensing and raises translation of synthetic mRNA, which is a core element of the approved mRNA vaccine platform, and modification chemistry is a standard design axis for siRNA and ASO drugs.

## Engineering handles

RNA is the most tractable layer for intervention, which is why it carries a disproportionate share of current therapeutics and synthetic-biology parts.

- **Antisense oligonucleotides** redirect splicing or trigger RNase H cleavage.
- **siRNA** silences by sequence.
- **Riboswitches and aptamers** sense small molecules through structure and can be designed as regulatory parts.
- **Self-cleaving ribozymes** (hammerhead, pistol, twister) serve as insulators and as controllable degrons in synthetic circuits.
- **Internal ribosome entry sites** and 2A peptides allow polycistronic expression from one transcript.
- **5′ UTR design** for translation efficiency is now a learned-model problem with large MPRA-style training sets, and is directly relevant to mRNA therapeutic yield.
- **RNA-targeting CRISPR** (Cas13, Cas7-11) and **RNA base editing** (recruiting endogenous ADAR with a guide) provide edits that do not touch the genome and therefore do not persist.

The common thread is that RNA function depends jointly on sequence, structure and modification state, and that most available training data measures only sequence. Where models of RNA underperform models of DNA or protein, missing structural and chemical state is usually the reason.
