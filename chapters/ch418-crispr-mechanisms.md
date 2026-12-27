# Chapter 418 - CRISPR Mechanisms

- [The effector families](#the-effector-families)
- [Genome search and R-loop formation](#genome-search-and-r-loop-formation)
- [Repair, which decides the outcome](#repair-which-decides-the-outcome)
- [What determines outcome, as a factorization](#what-determines-outcome-as-a-factorization)
- [Where the abstraction leaks](#where-the-abstraction-leaks)

Everything in Part LIII is a prediction problem conditioned on a molecular mechanism. A model that predicts editing outcome from a 20-nucleotide spacer is implicitly modelling a sequence of physical events: nuclease loading, genome search, R-loop formation, cleavage, and host repair. Each event has its own sequence dependence, its own kinetics, and its own failure mode, and the features that predict one are largely useless for another. The mechanism is therefore not background; it is the factorization that determines which model is identifiable from which assay.

## The effector families

**Cas9** (type II-A, canonically *Streptococcus pyogenes* SpCas9, 1368 aa) is a bilobed RNA-guided DNA endonuclease. The guide is a 20-nt spacer fused to a scaffold — natively a crRNA:tracrRNA duplex, engineered as a single guide RNA (sgRNA). Cas9 requires a protospacer-adjacent motif (PAM) immediately 3′ of the protospacer on the non-target strand: 5′-NGG for SpCas9, recognized by base-specific contacts from two arginines in the PAM-interacting domain. Cleavage is blunt, 3 bp 5′ of the PAM, by two nuclease domains acting one per strand: HNH cuts the target strand (the one base-paired to the guide), RuvC cuts the non-target strand.

**Cas12a** (type V-A, formerly Cpf1; AsCas12a, LbCas12a) uses a T-rich PAM 5′ of the protospacer (5′-TTTV), a ~23-nt spacer, and a single RuvC-like domain that cleaves both strands sequentially, producing a staggered cut with 5-nt 5′ overhangs distal to the PAM. It processes its own crRNA array from a single transcript, which makes multiplexing cheap: one Pol II transcript, one array, *n* guides. The distal cut site matters for repair-outcome design, because an indel at a PAM-distal position does not destroy the PAM, so Cas12a re-cuts until the product is non-cleavable — a processivity that biases the indel spectrum toward larger deletions.

**Cas13** (type VI) targets RNA, not DNA. Two HEPN domains form a composite ribonuclease active site on the enzyme surface; target recognition activates *collateral* cleavage of bystander RNAs in *cis* and *trans*. Collateral activity is the basis of SHERLOCK-class diagnostics and the chief liability of Cas13 knockdown in mammalian cells, where measured transcriptome-wide collateral effects have repeatedly been mistaken for on-target biology. Cas13 has no PAM but many orthologs have a protospacer-flanking site (PFS) preference.

Beyond these, type V effectors span a large size range — Cas12f/Cas14 at ~400-700 aa, small enough for single-AAV packaging with a promoter (Ch. 429, Ch. 430) — and the IscB/TnpB ancestors of Cas9/Cas12 are smaller still, at the cost of activity.

## Genome search and R-loop formation

The rate-limiting step for Cas9 in a mammalian nucleus is not catalysis but search. Single-molecule work shows three-dimensional collisional sampling rather than sliding: Cas9 interrogates a candidate by PAM contact first, and only a PAM-licensed site proceeds to duplex unwinding. This ordering is why PAM is a hard constraint rather than a soft score, and why the number of PAM-adjacent near-matches in a genome dominates total off-target burden (Ch. 420, Ch. 423).

After PAM engagement, the RNA-DNA heteroduplex nucleates at the PAM-proximal end and propagates toward the PAM-distal end — a directional zipper. The *seed* region, roughly positions 1-10 counting from the PAM, must base-pair for propagation to continue; mismatches there abort the R-loop. PAM-distal mismatches (positions 11-20) are tolerated at a cost, which is the mechanistic origin of the position-weighted mismatch scores of Hsu et al. (2013) and the cutting-frequency determination (CFD) matrix of Doench et al. (2016), and of the position-dependent structure that every learned off-target model rediscovers.

Full R-loop formation docks HNH into its catalytically competent conformation. This conformational checkpoint, not binding affinity, is the specificity filter: Cas9 binds many sites it never cuts, which is why ChIP-based binding maps overestimate cleavage and why binding-based and cleavage-based assays produce different label distributions (Ch. 422). High-fidelity variants (SpCas9-HF1, eSpCas9, HypaCas9) work by raising the energy barrier to that checkpoint — neutralizing non-target-strand phosphate contacts or REC3 interactions — so that a partially mismatched R-loop fails to trigger cleavage. The practical consequence for modelling is that an efficacy predictor trained on wild-type SpCas9 transfers poorly to engineered nucleases: this is concept shift under matched inputs, and covariate reweighting does not fix it (Ch. 476).

Chromatin modulates search. Nucleosome-occluded sites are cut at reduced efficiency *in cellulo* and not at all *in vitro* on reconstituted nucleosomes unless the target overlaps a linker or the nucleosome is remodelled. This is the physical justification for the chromatin-accessibility channels in DeepCRISPR-class multi-modal models (Ch. 419) and for cell-type-conditioned off-target models (Ch. 420): the same spacer has different accessible off-target sets in different cell types.

## Repair, which decides the outcome

Cas9 produces a double-strand break (DSB); the *edit* is produced by the cell. Four pathways compete, and their relative flux sets the outcome distribution a model must predict.

**Classical NHEJ** (Ku70/80, DNA-PKcs, LIG4/XRCC4) religates ends. Most religation is precise and therefore invisible — the site is re-cut until an imprecise product forms, so measured indel frequency is a steady-state quantity, not a per-cut quantity. Imprecise cNHEJ yields small indels, with a strongly non-uniform spectrum: single-base insertions dominate at many sites, and the identity of the inserted base is usually a templated duplication of position -4 relative to the PAM, explained by staggered RuvC cleavage producing a 1-nt 5′ overhang that is filled in before ligation. This single mechanistic fact accounts for a large fraction of what inDelphi and FORECasT predict (Ch. 424).

**MMEJ / alt-EJ** (POLQ, PARP1) anneals microhomologies of 2-20 bp flanking the break and deletes the intervening sequence plus one copy of the microhomology. The product is deterministic given the microhomology pair, so an indel spectrum is partly computable from sequence alone: enumerate microhomology pairs, score each by length and GC content and deletion length, normalize. This is the microhomology-predictor component of outcome models and the reason some target sites are far more "precise" than others.

**HDR** uses a homologous template — sister chromatid, or a supplied donor — and is the only pathway that installs an arbitrary designed sequence at a DSB. It is restricted to S/G2 phase and is typically 1-10% efficient in primary cells, often an order of magnitude below NHEJ at the same site. The entire design burden of HDR-based knock-in — donor homology arm length, silent PAM mutations to prevent re-cutting, phosphorothioate or AsCas12a-staggered ends, cell-cycle synchronization, small-molecule NHEJ inhibition — exists because this ratio is unfavourable. Prime editing and base editing (Ch. 425, Ch. 426) exist to avoid the DSB entirely.

**Single-strand annealing** and large-scale outcomes matter at the tail. A DSB can produce kilobase deletions, chromosome-arm loss, micronuclei, and chromothripsis; translocations arise when two breaks are present. These events are invisible to the amplicon sequencing that produces nearly all training labels, because the primer binding sites are deleted. Every indel-spectrum model is therefore conditioned on the subset of outcomes that retain both amplicon primers, and reported "editing efficiency" in the literature is a frequency among sequenced alleles, not among cells (Ch. 488).

## What determines outcome, as a factorization

Collecting the above, the probability of a designed outcome *o* at target *t* with guide *g* in cell type *c* factors approximately as

```
P(o | g, t, c) = P(load)                        # RNP formation, guide stability, expression
              × P(reach | t, c)                  # chromatin accessibility, nuclear concentration
              × P(cut | g, t)                    # PAM, seed complementarity, R-loop checkpoint
              × P(o | break geometry, t, repair(c))
```

Each factor is measured by a different assay and modelled by a different class of model. On-target activity models (Ch. 419) fit the product of the first three against indel frequency, and consequently cannot separate "the guide is bad" from "the locus is closed". Off-target models (Ch. 420) fit the third factor for mismatched *t*. Repair-outcome models (Ch. 424) fit the fourth, conditioned on a cut having occurred, which is why they are trained on a different experimental design — libraries of integrated synthetic target sites, where the cut is assured and the local sequence is the only variable. Mixing these labels without a hierarchical formulation is the heterogeneity problem of Ch. 15, and it is the single most common source of inflated performance in this literature.

A minimal implementation of the two sequence-computable pieces — the position-weighted mismatch penalty and the microhomology enumeration — needs no training data and is the baseline every learned model in this Part must beat (Ch. 473).

```python
import numpy as np

# Hsu et al. 2013 position weights, PAM-proximal position 20 last.
# Distributed with CRISPRseek; indices 1..20 with 20 adjacent to the PAM.
HSU_W = np.array([0.000, 0.000, 0.014, 0.000, 0.000, 0.395, 0.317, 0.000,
                  0.389, 0.079, 0.445, 0.508, 0.613, 0.851, 0.732, 0.828,
                  0.615, 0.804, 0.685, 0.583])

def mit_score(spacer: str, protospacer: str) -> float:
    """MIT/Hsu-Zhang specificity score for one 20-nt guide/site pair."""
    mm = [i for i, (a, b) in enumerate(zip(spacer, protospacer)) if a != b]
    if not mm:
        return 1.0
    term1 = np.prod(1.0 - HSU_W[mm])
    d = (max(mm) - min(mm)) / (len(mm) - 1) if len(mm) > 1 else 19.0
    term2 = 1.0 / ((19.0 - d) / 19.0 * 4.0 + 1.0)
    term3 = 1.0 / len(mm) ** 2
    return float(term1 * term2 * term3)

def microhomologies(seq: str, cut: int, min_len: int = 2, max_len: int = 20):
    """Enumerate MMEJ-compatible microhomology pairs flanking a blunt cut.

    seq: local genomic context; cut: index of the cut position in seq.
    Yields (left_start, right_start, length, deletion_length).
    """
    left, right = seq[:cut], seq[cut:]
    for L in range(min_len, max_len + 1):
        for i in range(len(left) - L + 1):
            motif = left[i:i + L]
            j = right.find(motif)
            while j != -1:
                # deletion spans from end of left copy to end of right copy
                yield (i, cut + j, L, (cut + j + L) - (i + L))
                j = right.find(motif, j + 1)

def mmej_pattern_score(seq: str, cut: int) -> dict:
    """Bae et al. style microhomology scores, keyed by deletion length."""
    out = {}
    for i, rs, L, dl in microhomologies(seq, cut):
        motif = seq[i:i + L]
        gc = sum(c in "GC" for c in motif)
        # length term favours long MH; deletion-length term penalises long deletions
        score = 100.0 * np.exp(-dl / 20.0) * ((L - gc) + 2.0 * gc)
        out[dl] = out.get(dl, 0.0) + score
    return out
```

`mit_score` is the comparator of Ch. 423; `mmej_pattern_score` is the deterministic backbone of Ch. 424. Neither saw a training example.

## Where the abstraction leaks

Three leaks recur in later chapters. First, "the guide" is not the unit of the molecule that acts: chemical modification of the sgRNA (2′-O-methyl, phosphorothioate) changes stability and therefore effective dose by an order of magnitude, and no sequence-only model sees it. Second, the PAM is a property of the effector variant, and PAM-relaxed engineered variants (SpCas9-NG, SpRY, xCas9) trade specificity for access — their off-target site sets are not subsets of wild-type's, so a wild-type-trained off-target screen is not conservative for them. Third, repair is a cell-state property, not a cell-type label: MMEJ flux varies with POLQ expression, HDR with cycling fraction, and primary cells differ from the immortalized lines where nearly all outcome libraries were measured (Ch. 439, Ch. 476).
