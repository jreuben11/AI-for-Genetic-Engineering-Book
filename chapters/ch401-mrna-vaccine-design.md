# Chapter 401 - mRNA Vaccine Design

- [Construct anatomy](#construct-anatomy)
- [Codon optimization](#codon-optimization)
- [UTR selection and structure](#utr-selection-and-structure)
- [Antigen design within the construct](#antigen-design-within-the-construct)
- [Unified design protocols](#unified-design-protocols)

An mRNA vaccine is a nucleoside-modified, capped, polyadenylated transcript encoding an antigen, formulated in a lipid nanoparticle. Every element outside the coding sequence is engineered, and the coding sequence itself is one of ~10^(0.5·L) synonymous options for a protein of length L.

## Construct anatomy

```
Cap1 — 5'UTR — Kozak — ORF — 3'UTR — poly(A)
```

| Element | Design decision | Effect |
|---|---|---|
| Cap | Cap1 (2′-O-methylated first nucleotide), co-transcriptional (CleanCap) or enzymatic | Cap0 is sensed by IFIT1 and RIG-I; Cap1 is not. Required. |
| 5′ UTR | length 20–100 nt, low structure near the cap, no upstream AUG | ribosome loading efficiency |
| Kozak | GCCACC**AUG**G (purine at −3, G at +4 are the critical positions) | translation initiation fidelity |
| ORF | codon usage, GC content, structure, uridine depletion | translation rate, stability, innate sensing |
| 3′ UTR | commonly tandem α- and β-globin derived, or AES/mtRNR1 | transcript stability |
| poly(A) | 100–150 nt, often with a linker interruption to stabilize the plasmid | stability, translation |
| Nucleoside | N1-methylpseudouridine (m1Ψ) | abolishes TLR7/8 and RIG-I sensing; raises translation |

The m1Ψ substitution is the single modification that made the modality viable: unmodified mRNA is a potent innate agonist that shuts down its own translation via PKR and OAS/RNase L, and Karikó and Weissman's demonstration that pseudouridine substitution suppresses this is why both approved COVID-19 mRNA vaccines are nucleoside-modified.

One consequence of m1Ψ deserves note because it bears on design: m1Ψ increases ribosomal frameshifting at slippery sequences, and +1 frameshifted products from BNT162b2 have been detected as off-target T-cell responses in vaccinees. Designing out slippery sites (runs that permit tandem-slip, particularly U-rich tracts) is therefore part of ORF optimization and not merely a stability concern.

## Codon optimization

The objective is not simply "use frequent codons". Four quantities trade off.

**Codon adaptation index** measures how closely the sequence's codon usage matches a reference set of highly expressed genes:

$$\mathrm{CAI} = \left(\prod_{i=1}^{L} w_{c_i}\right)^{1/L}, \qquad
w_c = \frac{f_c}{\max_{c' \in \text{syn}(c)} f_{c'}}$$

**GC content** correlates with mRNA stability and expression; GC3 (third-position GC) in particular. mRNA vaccine ORFs are typically GC-enriched relative to the native sequence.

**Uridine content** is reduced deliberately, because uridine is the residue TLR7/8 and RIG-I recognize. Both approved COVID-19 vaccine ORFs are substantially U-depleted relative to the native spike sequence, which is a design choice independent of the m1Ψ modification.

**Secondary structure.** Stronger global folding increases in-solution stability (fewer accessible phosphodiester bonds for in-line hydrolysis), while strong structure immediately after the start codon impedes initiation. The objective is therefore structured globally and unstructured locally at the 5′ end.

```python
import numpy as np
from collections import defaultdict
from Bio.Data import CodonTable
from Bio.SeqUtils import gc_fraction

TABLE = CodonTable.unambiguous_dna_by_id[1]
SYN = defaultdict(list)
for codon, aa in TABLE.forward_table.items():
    SYN[aa].append(codon)

def cai(sequence: str, reference_weights: dict):
    codons = [sequence[i:i+3] for i in range(0, len(sequence) - 2, 3)]
    w = [reference_weights[c] for c in codons
         if c in reference_weights and reference_weights[c] > 0]
    return float(np.exp(np.mean(np.log(w)))) if w else 0.0

def build_weights(reference_cds_list):
    """Relative adaptiveness w_c from a reference set of highly expressed CDS."""
    counts = defaultdict(int)
    for cds in reference_cds_list:
        for i in range(0, len(cds) - 2, 3):
            counts[cds[i:i+3]] += 1
    weights = {}
    for aa, codons in SYN.items():
        m = max(counts.get(c, 0) for c in codons) or 1
        for c in codons:
            weights[c] = counts.get(c, 0) / m
    return weights

def optimize_orf(protein: str, weights: dict, n_iter=20_000,
                 w_cai=1.0, w_gc=0.5, w_u=1.0, w_struct=0.5,
                 gc_target=0.60, five_prime_window=45, seed=0):
    """Multi-objective synonymous-codon search.

    Score = w_cai*CAI - w_gc*|GC - target| - w_u*U_fraction
            + w_struct*(global MFE magnitude) - penalty(5' structure, motifs)
    """
    import RNA
    rng = np.random.default_rng(seed)

    def seq_from(choices):
        return "".join(choices)

    def score(seq):
        rna = seq.replace("T", "U")
        mfe_global = RNA.fold(rna)[1]
        # 5' accessibility: local MFE of the first window should be weak
        mfe_5p = RNA.fold(rna[:five_prime_window])[1]
        u_frac = rna.count("U") / len(rna)
        s = (w_cai * cai(seq, weights)
             - w_gc * abs(gc_fraction(seq) - gc_target)
             - w_u * u_frac
             + w_struct * (-mfe_global / len(seq))
             + 0.02 * mfe_5p)                      # less 5' structure is better
        # hard penalties
        for motif in ("AAUAAA", "UUUUU", "GGGGG"):   # polyA signal, slippery, G-quad
            s -= 0.5 * rna.count(motif)
        return s

    choices = [SYN[aa][int(np.argmax([weights[c] for c in SYN[aa]]))]
               for aa in protein]
    best, best_s = list(choices), score(seq_from(choices))
    cur, cur_s = list(best), best_s
    for step in range(n_iter):
        i = int(rng.integers(len(protein)))
        options = SYN[protein[i]]
        if len(options) == 1:
            continue
        old = cur[i]
        cur[i] = options[int(rng.integers(len(options)))]
        s = score(seq_from(cur))
        T = max(0.01, 1.0 - step / n_iter)
        if s > cur_s or rng.random() < np.exp((s - cur_s) / T):
            cur_s = s
            if s > best_s:
                best, best_s = list(cur), s
        else:
            cur[i] = old
    return {"sequence": seq_from(best), "score": best_s,
            "cai": cai(seq_from(best), weights),
            "gc": gc_fraction(seq_from(best))}
```

Two points on this. The weight vector is the design: changing `w_u` relative to `w_struct` produces materially different sequences, and there is no principled way to set them — they are fitted to an organization's measured expression data or chosen by precedent. And the motif penalties matter more than the continuous terms: a cryptic polyadenylation signal or a splice site in the ORF truncates the product entirely, and that is a binary failure rather than an efficiency loss.

The strongest published result in this area is LinearDesign (Zhang et al., *Nature* 2023), which casts joint codon optimization and structure minimization as a lattice-parsing problem and solves it in linear time, producing mRNAs with substantially increased half-life and antibody response in mice relative to a codon-optimized baseline. Its framing — that the objective is a *joint* optimum of CAI and MFE rather than either alone — is the useful contribution.

## UTR selection and structure

5′ UTR requirements: short, unstructured near the cap, no upstream AUG (which would initiate translation of an upstream ORF and reduce main-ORF output), and no upstream ORF overlapping the start codon. Synthetic 5′ UTRs selected by massively parallel reporter assays — screening 10⁴–10⁵ UTR variants for polysome loading or protein output, then modelling the sequence-to-expression map — outperform natural UTRs and are the current approach.

3′ UTR: the tandem β-globin/α-globin arrangement used in the approved vaccines derives from the stability of globin transcripts in reticulocytes. Alternatives selected by the same MPRA approach (AES–mtRNR1 in some constructs) are in use. The design constraint is to avoid AU-rich destabilizing elements and miRNA seed matches for miRNAs expressed in the target tissue.

**Accessibility of the start codon** is the structural quantity with the clearest mechanistic link to output. Compute it as the probability that the region around the AUG is unpaired, as in Ch. 393:

```python
import RNA

def start_codon_accessibility(mrna: str, start_index: int, window: int = 15):
    """Unpaired probability of the window spanning the start codon.
    Strong structure here reduces initiation regardless of codon usage."""
    rna = mrna.replace("T", "U")
    fc = RNA.fold_compound(rna)
    fc.pf()
    bpp = fc.bpp()
    unpaired = []
    for i in range(max(1, start_index - window // 2),
                   min(len(rna), start_index + window // 2) + 1):
        paired = sum(bpp[min(i, j)][max(i, j)]
                     for j in range(1, len(rna) + 1) if j != i)
        unpaired.append(1.0 - paired)
    return {"mean_unpaired": sum(unpaired) / len(unpaired),
            "min_unpaired": min(unpaired)}
```

## Antigen design within the construct

The mRNA encodes a protein, and the protein-engineering decisions dominate the immunogenicity outcome (Ch. 399, Section 5):

- **Conformational stabilization.** The 2P substitutions (K986P/V987P) in the SARS-CoV-2 spike lock the prefusion conformation and were carried into both approved vaccines; the same strategy stabilized RSV F as DS-Cav1. This has had a larger effect on neutralizing titres than any sequence-optimization decision.
- **Trafficking signals.** A signal peptide directs secretion; a transmembrane anchor retains the antigen at the surface for B-cell recognition; MHC class II targeting signals (LAMP1, Ii/CD74, DC-LAMP) route the antigen into the endosomal pathway and enhance CD4⁺ responses. The choice sets which arm of the response is favoured.
- **Multimerization.** Fusion to ferritin, lumazine synthase or a designed nanoparticle scaffold presents the antigen multivalently, which increases B-cell receptor crosslinking and germinal-centre output.
- **Encoded adjuvants.** Co-encoding a cytokine (IL-12, GM-CSF), a STING agonist pathway component, or a constitutively active innate signalling protein (such as a TRIF or MAVS variant) in the same or a second transcript. Self-amplifying mRNA (replicons derived from alphavirus nsP1–4) is adjuvanting by a different route: the double-stranded replication intermediates are themselves innate agonists, which both lowers the required dose and raises reactogenicity.
- **Signal peptide choice.** Native versus heterologous (tPA, IgE) signal peptides change secretion efficiency measurably and are a cheap optimization.

## Unified design protocols

Protocols spanning epitope selection through construct optimization are now published as end-to-end pipelines: antigen or epitope selection (Ch. 399, Ch. 400), fusion with trafficking and adjuvant elements, codon and structure optimization, UTR selection, and in-silico evaluation. They are useful as checklists of the decisions that must be made, and they inherit the evaluation problem of Ch. 402 — a pipeline that terminates in predicted antigenicity and a simulated immune response has not evaluated anything.

The measurements that should terminate such a pipeline, in order:

1. **In vitro transcription yield, capping efficiency, and integrity** (capillary electrophoresis; dsRNA content by dot blot or ELISA, because residual dsRNA is the main innate-agonist contaminant and the main source of batch-to-batch reactogenicity differences).
2. **Protein output per µg mRNA** in a relevant cell type, which is the quantity all the sequence optimization is for.
3. **Antigen conformation**, by binding of conformation-specific monoclonal antibodies to the expressed protein. For a prefusion-stabilized antigen this is the critical release assay.
4. **Immunogenicity in a relevant animal model**, as neutralizing rather than binding titre, and as T-cell response by ELISPOT or intracellular cytokine staining.
5. **Protection** in a challenge model where one exists.

Steps 1–3 are cheap and routinely skipped in computational papers; step 2 in particular is the direct readout of everything in Sections 2 and 3 and would falsify or confirm the optimization in a week.
