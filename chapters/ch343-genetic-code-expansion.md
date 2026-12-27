# Chapter 343 - Genetic Code Expansion

- [The machinery](#the-machinery)
- [Amber suppression and its ceiling](#amber-suppression-and-its-ceiling)
- [Raising efficiency](#raising-efficiency)
- [Context dependence](#context-dependence)
- [Mammalian cells](#mammalian-cells)
- [Applications that depend on efficiency](#applications-that-depend-on-efficiency)

## The machinery

Adding a noncanonical amino acid (ncAA) to a genetic code requires four things to hold simultaneously:

1. An **aminoacyl-tRNA synthetase (aaRS)** that charges the ncAA onto a tRNA and does not charge any canonical amino acid.
2. A **tRNA** that the aaRS charges and that no host synthetase charges, with an anticodon reading a codon that is otherwise unused or has been vacated.
3. The charged tRNA must be accepted by **EF-Tu** and delivered to the ribosome.
4. The target codon must be available — not read efficiently by a release factor or a host tRNA.

The pair (1,2) must be *orthogonal in both directions*: the aaRS must not charge host tRNAs, and host aaRSs must not charge the orthogonal tRNA. Orthogonality is obtained by taking the pair from a distant organism, which is why the workhorses are archaeal.

| Pair | Source | Native amino acid | Characteristic |
|---|---|---|---|
| PylRS/tRNA^Pyl | *Methanosarcina mazei*, *M. barkeri* | pyrrolysine | anticodon-independent recognition; tolerates many lysine derivatives |
| PylRS/tRNA^Pyl | *Methanomethylophilus alvus* | pyrrolysine | smaller, single-domain; mutually orthogonal to the *Methanosarcina* pair |
| TyrRS/tRNA^Tyr | *Methanocaldococcus jannaschii* | tyrosine | the original pair for *E. coli*; not orthogonal in eukaryotes |
| TyrRS/tRNA^Tyr | *E. coli* | tyrosine | used in eukaryotes, where it is orthogonal |
| LeuRS/tRNA^Leu | *E. coli* | leucine | large binding pocket; evolvable to diverse ncAAs in eukaryotes |
| TrpRS/tRNA^Trp | archaeal | tryptophan | opal (TGA) suppression; enables a third channel in mammalian cells |

The pyrrolysyl pair's dominance has a mechanistic basis: PylRS recognizes its tRNA through elements outside the anticodon, so the anticodon can be changed freely to read any codon without losing charging. Every other pair requires re-engineering when the codon changes.

## Amber suppression and its ceiling

The standard implementation reassigns the amber stop codon TAG. The ncAA's codon is introduced at the target position in the gene of interest, and the orthogonal pair suppresses it.

The efficiency is set by a kinetic competition at the ribosomal A site between the charged orthogonal tRNA and release factor 1 (RF1 in bacteria, eRF1 in eukaryotes, which reads all three stop codons). Suppression efficiency at a single site is commonly in the range of tens of percent of wild-type expression, and for $n$ sites it falls approximately as the single-site efficiency to the $n$-th power — which is why multi-site incorporation is hard rather than merely inefficient.

```python
import numpy as np

def suppression_efficiency(k_sup, k_release, n_sites=1,
                           context_factors=None):
    """Competition model for stop-codon suppression.

    At each in-frame stop codon, the charged orthogonal tRNA competes with
    release factor. Per-site efficiency is k_sup/(k_sup + k_release), modulated
    by local sequence context; full-length yield is the product over sites.
    """
    if context_factors is None:
        context_factors = [1.0] * n_sites
    per_site = [(k_sup * c) / (k_sup * c + k_release) for c in context_factors]
    full_length = float(np.prod(per_site))
    return dict(per_site=[round(p, 4) for p in per_site],
                full_length_yield=full_length,
                truncated_fraction=1.0 - full_length)

def required_single_site(target_full_length, n_sites):
    """Per-site efficiency needed for a target full-length yield."""
    return target_full_length ** (1.0 / n_sites)

for n in (1, 2, 3, 5, 10):
    print(f"{n:2d} sites: need per-site "
          f"{required_single_site(0.5, n):.3f} for 50% full-length; "
          f"at 0.40 per-site -> {0.40 ** n:.4f}")

def release_factor_knockout_gain(k_sup, k_release, f_residual=0.0):
    """Gain from removing or engineering the competing release factor."""
    base = suppression_efficiency(k_sup, k_release)["per_site"][0]
    reduced = suppression_efficiency(k_sup, k_release * f_residual
                                     if f_residual > 0 else 1e-9)["per_site"][0]
    return dict(baseline=base, with_rf_removed=reduced,
                fold_gain=reduced / base)
```

The arithmetic is decisive: at a realistic 40% per-site efficiency, three sites give 6.4% full-length product and ten sites give $10^{-4}$. Multi-site incorporation therefore requires raising per-site efficiency, not accepting the product.

## Raising efficiency

**Remove the competitor.** In *E. coli*, deleting RF1 is possible once all genomic TAG codons have been reassigned to TAA, because RF1's essential function is then gone (Ch. 345). This is the clean solution and it requires a recoded genome.

**Engineer the competitor.** In eukaryotes, eRF1 reads all three stop codons and cannot be deleted. The route taken instead is to engineer eRF1 variants with reduced termination activity at the suppressed codon while retaining function at the others. An engineered eRF1 has been shown to suppress disease-causing nonsense mutations and to enable multi-site nonstandard amino acid incorporation (bioRxiv 10.64898/2025.12.24.695955), and high-throughput screening of eRF1 variants specifically to enhance ncAA incorporation (bioRxiv 10.1101/2025.09.10.675417) addresses the same competition. The framing is worth noting: the therapeutic readthrough problem (nonsense mutations underlie a substantial share of human genetic disease) and the genetic-code-expansion problem are the same kinetic competition, so advances transfer between them.

**Optimize the machinery's expression.** Suppression efficiency scales with charged orthogonal tRNA concentration, so tRNA copy number, promoter strength and processing all matter. Genomically integrating the expansion machinery rather than delivering it on a plasmid gives more consistent stoichiometry across a population, and dual stop-codon suppression in mammalian cells has been demonstrated with genomically integrated machinery (bioRxiv 10.1101/2023.03.26.534279).

**Engineer the ribosome.** An orthogonal ribosome (Ch. 342) can be altered in its decoding centre to favour suppression, which a host-essential ribosome cannot.

**Improve EF-Tu compatibility.** A charged orthogonal tRNA must be delivered by EF-Tu, whose affinity depends on both the tRNA body and the amino acid. Mismatched affinity is a hidden efficiency loss, and EF-Tu variants selected for a particular ncAA/tRNA combination recover it.

## Context dependence

Suppression efficiency at a given site varies over an order of magnitude with the surrounding sequence. The determinants:

| Determinant | Effect |
|---|---|
| +4 nucleotide (immediately 3′ of the stop) | strongest single effect; purines favour termination, so C at +4 favours suppression |
| Upstream codon identity | the P-site tRNA influences A-site selection |
| mRNA secondary structure near the codon | structure slows the ribosome and changes the competition |
| Distance from the start and from the stop | proximity effects at both ends |
| Codon usage in the surrounding region | recently identified as a determinant |

The codon-usage finding is the one that changes design practice. Codon usage has been identified as a previously unrecognized determinant of incorporation efficiency at non-native codons: the identity of the *surrounding* codons, through their effect on local elongation rate and on the tRNA pool the ribosome is drawing from, modulates how efficiently a non-native codon is suppressed. The design consequence is that synonymous recoding around the incorporation site is a tunable parameter — a free variable that does not change the protein and does change the yield.

```python
def site_context_score(cds, site_index, plus4_weights=None):
    """Heuristic context score for an amber site at codon `site_index`.

    Returns factors multiplying the baseline suppression efficiency; refit
    against measured data for the host and pair in use.
    """
    import RNA
    if plus4_weights is None:
        plus4_weights = {"C": 1.6, "U": 1.2, "T": 1.2, "A": 0.7, "G": 0.5}
    nt = site_index * 3
    plus4 = cds[nt + 3] if nt + 3 < len(cds) else "N"
    upstream_codon = cds[max(0, nt - 3):nt]
    window = cds[max(0, nt - 30):nt + 33].replace("T", "U")
    dg = RNA.fold(window)[1] if len(window) > 10 else 0.0
    structure_factor = 1.0 if dg > -10.0 else 0.7
    return dict(plus4=plus4,
                plus4_factor=plus4_weights.get(plus4.upper(), 1.0),
                upstream_codon=upstream_codon,
                local_dg=round(dg, 2),
                structure_factor=structure_factor,
                combined=plus4_weights.get(plus4.upper(), 1.0) * structure_factor)

def recode_context(cds, site_index, codon_table, window_codons=5):
    """Propose synonymous changes around an incorporation site to improve
    the context score without altering the protein."""
    import itertools
    best = (site_context_score(cds, site_index)["combined"], cds)
    lo = max(0, site_index - window_codons)
    hi = min(len(cds) // 3, site_index + window_codons + 1)
    for ci in range(lo, hi):
        if ci == site_index:
            continue
        codon = cds[ci * 3:ci * 3 + 3]
        aa = codon_table.get(codon)
        if aa is None:
            continue
        for alt in [c for c, a in codon_table.items() if a == aa and c != codon]:
            cand = cds[:ci * 3] + alt + cds[ci * 3 + 3:]
            s = site_context_score(cand, site_index)["combined"]
            if s > best[0]:
                best = (s, cand)
    return dict(score=best[0], sequence=best[1])
```

## Mammalian cells

Genetic code expansion in mammalian cells is harder than in bacteria for reasons that are structural rather than technical:

- eRF1 cannot be deleted; it must be engineered around.
- Nonsense-mediated decay degrades transcripts with premature termination codons, so an amber-containing mRNA is destroyed before it can be fully suppressed. Mitigations: place the amber codon in the last exon or in an intronless construct, or inhibit NMD, which has pleiotropic effects.
- tRNA expression and processing differ: an orthogonal tRNA must be transcribed by Pol III from an appropriate promoter with correct 5′ and 3′ processing, and the tRNA must be exported to the cytoplasm.
- Delivery of the whole machinery, with controlled stoichiometry, to a cell type of interest.

The approaches that work: the *M. alvus* and *M. mazei* pyrrolysyl pairs as mutually orthogonal channels; genomic integration for stoichiometric consistency; engineered eRF1; and optimized tRNA expression cassettes. Efficiency remains below bacterial systems, and multi-site incorporation in mammalian cells is a small number of sites rather than many.

## Applications that depend on efficiency

The achievable number of sites determines which applications are open:

| Sites required | Applications |
|---|---|
| 1 | site-specific conjugation, photo-crosslinking, fluorophore attachment, bioorthogonal handles (Ch. 348) |
| 1–2 | photocaged residues for optical control; covalent warheads for targeted protein engineering |
| 3–10 | multi-point conjugation, expanded-chemistry enzyme active sites |
| >10 | polymers of noncanonical monomers; genuinely non-protein biopolymers (Ch. 346) |

The first row is where the technology is mature and in routine use. The last row is the field's stated objective and the one that per-site efficiency currently forecloses: a 50-residue polymer of a noncanonical monomer requires essentially complete suppression at 50 sites, and the exponential in the arithmetic above makes that a different problem from the one amber suppression solves.
