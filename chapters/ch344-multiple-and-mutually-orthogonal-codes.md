# Chapter 344 - Multiple and Mutually Orthogonal Codes

- [The requirement](#the-requirement)
- [Mutually orthogonal pyrrolysyl pairs](#mutually-orthogonal-pyrrolysyl-pairs)
- [Two noncanonical amino acids in an animal](#two-noncanonical-amino-acids-in-an-animal)
- [Quadruplet codons](#quadruplet-codons)
- [Unnatural base pairs](#unnatural-base-pairs)
- [Blank codons by recoding](#blank-codons-by-recoding)
- [Chimeric synthetase families](#chimeric-synthetase-families)

## The requirement

Incorporating two distinct noncanonical amino acids at defined, different positions requires two synthetase/tRNA pairs that are orthogonal to the host *and to each other*: pair 1's synthetase must not charge pair 2's tRNA, and vice versa. It also requires two available codons, each read by one pair and not the other.

Mutual orthogonality is the harder condition. The pyrrolysyl pairs dominate single-ncAA work because PylRS recognizes its tRNA outside the anticodon (Ch. 343), but that same property means two PylRS variants will cross-charge each other's tRNAs unless their recognition elements have been deliberately separated.

## Mutually orthogonal pyrrolysyl pairs

The solution that opened multi-ncAA work: PylRS/tRNA^Pyl pairs from phylogenetically distant methanogens with divergent tRNA recognition. The *Methanomethylophilus alvus* Mx1201 pair is a single-domain synthetase lacking the N-terminal domain of the *Methanosarcina* enzymes, and the corresponding tRNA differs enough that the two pairs do not cross-charge, providing the basis for mutually orthogonal pyrrolysyl pairs in mammalian cells (bioRxiv 10.1101/371757).

With two mutually orthogonal pairs available, the remaining requirement is two codons. The realized combinations:

| Channel 1 | Channel 2 | Channel 3 | Context |
|---|---|---|---|
| TAG (amber) | TGA (opal) | — | the standard two-channel arrangement |
| TAG | TGA | TAA (ochre) | three stop codons; TAA is the hardest because it is the most used |
| TAG | quadruplet (e.g. AGGA) | — | frameshift suppression as a second channel |
| TAG | unnatural base pair codon | — | a genuinely new codon rather than a reassigned one |

An efficient opal-suppressor tryptophanyl pair has been reported that creates routes for incorporating up to three distinct ncAAs simultaneously in mammalian cells (bioRxiv 10.1101/2022.08.02.502539), which is the current ceiling for simultaneous distinct ncAAs in a mammalian context.

## Two noncanonical amino acids in an animal

Multicellular organisms add delivery, tissue-specific expression and whole-organism viability to the requirements. Expanding the genetic code of an animal with two ncAAs has been achieved in *C. elegans* (bioRxiv 10.64898/2026.01.20.700547), reported as the first double ncAA incorporation in an animal. The construction:

- **Pairs and codons.** Boc-lysine (BocK) incorporated by the *M. alvus* PylRS/tRNA^Ma10 pair reading TGA; photocaged lysine (PCK) incorporated by the *M. mazei* PCKRS/tRNA^M15 pair reading TAG. TAG decoded by the *Methanosarcina* pair and TGA by the *M. alvus* pair were identified as the most efficient mutually orthogonal blank codons.
- **Efficiency.** In single-ncAA experiments the *M. alvus* PylRS/tRNA^Ma10 pair reached 205% of the *M. mazei* reference pair's incorporation level. Double incorporation was shown qualitatively, by mCherry fluorescence in animals fed both ncAAs; the paper does not give a quantified efficiency for the double case.
- **Demonstration.** Co-expression of photocaged FLP and Cre recombinases, so that the choice of ncAA and the illumination wavelength determined which of two target genes was activated. For the photocaged recombinases, PC-FLP(C189PCC2) using engineered *M. alvus* PCC2RS1/tRNA^Ma10 reached near-complete activation at both 365 nm and 435 nm, while PC-Cre(Y324NPY) using *M. mazei* NPYRS/tRNA^M15 reached about 46% at 365 nm with no activation at 435 nm.

The honest reading: two orthogonal channels operate in an animal and the wavelength-selective control works, with one of the two caged recombinases substantially less efficient than the other, and with the double-incorporation efficiency itself unquantified. That is a capability demonstration rather than a quantitative platform, and the limiting factor is the same per-site suppression efficiency as in Ch. 343, now compounded across two channels in a whole organism.

## Quadruplet codons

A four-base codon read by a tRNA with an expanded anticodon loop is, in principle, an unlimited source of new codons: 256 quadruplets exist and most are unused.

The mechanism is frameshift suppression. A tRNA with a four-nucleotide anticodon pairs with a four-nucleotide codon, so the ribosome advances four nucleotides and the downstream frame is preserved only if the mRNA was designed with the quadruplet in place.

The problems, in order of severity:

1. **Competition with the triplet reading.** The first three bases of the quadruplet are read by a normal tRNA, which decodes them as a triplet and continues in the shifted frame, producing a frameshifted product. Efficiency is the ratio of quadruplet to triplet decoding at that site.
2. **Ribosome compatibility.** The ribosome's decoding centre is built for triplets; quadruplet decoding is inefficient on a wild-type ribosome. Orthogonal ribosomes evolved for quadruplet decoding (Ch. 342) raise it substantially, and this is the main argument for ribosome engineering.
3. **Mutual orthogonality among quadruplets.** Quadruplet codons sharing three bases cross-react.
4. **Codon availability.** A quadruplet overlaps triplets that occur in the host, so decoding it depletes the pool for those triplets unless the host is recoded.

The achievable efficiency for a single quadruplet, on an evolved orthogonal ribosome in a recoded host, is usable; using several simultaneously remains limited.

## Unnatural base pairs

A third route: add letters to the alphabet. An unnatural base pair (UBP) — a pair of synthetic nucleobases that pair with each other and not with A, T, G or C — expands the genetic alphabet from four letters to six, and a codon containing a UBP letter is genuinely new rather than reassigned.

The two realized systems: hydrophobic pairs (d5SICS–dNaM and the improved dTPT3–dNaM) that pair by shape and hydrophobic packing rather than hydrogen bonding, and hydrogen-bonding pairs (dZ–dP and the Hachimoji set) that use alternative donor–acceptor patterns.

Requirements for use in vivo, each of which is a separate engineering problem:

| Requirement | Status |
|---|---|
| The pair is replicated faithfully by host polymerase | yes, with fidelity that depends on sequence context |
| The triphosphates are available in the cell | requires a nucleoside triphosphate transporter from an algal source, expressed in the host |
| The pair is transcribed into RNA | yes, with the corresponding ribonucleotides supplied |
| The resulting codon is decoded | requires a tRNA with the complementary unnatural anticodon letter and a charging pair |
| The pair is retained over generations | loss occurs without continuous triphosphate supply; retention is a measured quantity, not a property |

Retention is the practical constraint and also the containment opportunity: an organism carrying a UBP loses it when the synthetic triphosphates are withdrawn, so the UBP is a synthetic auxotrophy by construction (Ch. 347, Ch. 359).

## Blank codons by recoding

The cleanest route to new codons is to empty existing ones. A genomically recoded organism from which every instance of a codon has been removed, together with the tRNA and release factor that read it, has a *blank* codon: one with no meaning, no competing decoder, and no cost to reassigning it (Ch. 318, Ch. 345).

The difference between a blank codon and a suppressed stop codon is the competition term in the suppression-efficiency model (Ch. 343). With the release factor deleted, $k_{\text{release}} \to 0$ and per-site efficiency approaches 1, so the exponential penalty for multiple sites disappears. This is why recoding is the enabling technology for multi-site and multi-monomer work rather than a parallel line of research, and why the *C. elegans* result above describes its codons as "blank" even though they are reassigned stop codons in an organism whose release factors remain.

## Chimeric synthetase families

Scaling the number of channels requires scaling the number of mutually orthogonal pairs, and mining distant organisms yields only a handful. The approach that extends this is chimeric synthetase/tRNA families: recombining the domains of pyrrolysyl synthetases from different sources to produce enzymes with distinct amino-acid binding pockets and distinct tRNA recognition, so that a family of mutually orthogonal pairs is constructed rather than discovered. The design logic separates the two specificities — tRNA recognition determines orthogonality between pairs, amino-acid binding determines which monomer each channel carries — and recombination can vary them independently.

```python
import itertools
import numpy as np

def pair_orthogonality_matrix(charging_data):
    """charging_data[(synthetase, tRNA)] = relative charging (1.0 = cognate).

    Returns the matrix and the maximal mutually orthogonal set.
    """
    syns = sorted({s for s, _ in charging_data})
    trnas = sorted({t for _, t in charging_data})
    M = np.array([[charging_data.get((s, t), 0.0) for t in trnas] for s in syns])
    return syns, trnas, M

def max_orthogonal_pairs(syns, trnas, M, cross_threshold=0.05):
    """Largest set of (synthetase, tRNA) pairs with no cross-charging."""
    cognate = [(i, j) for i in range(len(syns)) for j in range(len(trnas))
               if M[i, j] > 0.5]
    best = []
    for r in range(len(cognate), 0, -1):
        for subset in itertools.combinations(cognate, r):
            ok = True
            for (i1, j1), (i2, j2) in itertools.permutations(subset, 2):
                if M[i1, j2] > cross_threshold:
                    ok = False
                    break
            if ok:
                return [(syns[i], trnas[j]) for i, j in subset]
        if best:
            break
    return best

def channel_capacity(n_pairs, per_site_efficiency, sites_per_channel=1):
    """Expected full-length yield for a multi-channel construct."""
    total_sites = n_pairs * sites_per_channel
    return dict(channels=n_pairs, total_sites=total_sites,
                full_length_yield=per_site_efficiency ** total_sites,
                note="blank codons raise per-site efficiency toward 1 (Ch. 345)")
```

`channel_capacity` states the composition problem for codes in the same form as for circuits: channels multiply, so the capability is bounded by the weakest channel raised to the number of sites, and the only intervention that changes the exponent's base is removing the competing decoder.
