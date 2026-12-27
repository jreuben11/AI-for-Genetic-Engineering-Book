# Chapter 145 - From Design to Wet Lab

- [The funnel](#the-funnel)
- [Gene synthesis constraints](#gene-synthesis-constraints)
- [Host and construct](#host-and-construct)
- [Assays that falsify a design](#assays-that-falsify-a-design)
- [Negative controls that should be standard](#negative-controls-that-should-be-standard)
- [Reporting](#reporting)

## The funnel

A design campaign is a funnel, and every published success rate quotes one stage of it. The stages, with representative attrition from the campaigns in Ch. 136-144:

| Stage | Typical retention | Failure mode |
|---|---|---|
| Generated candidates to in-silico pass | 1-10% | Backbone not designable; sequence does not refold |
| In-silico pass to synthesisable DNA | 90-99% | Repeats, GC extremes, hairpins |
| Synthesised to expressed | 70-90% | Toxicity, misfolding, inclusion bodies |
| Expressed to soluble | 30-90% | Aggregation; falls sharply below ~40% identity to natural |
| Soluble to correct oligomeric state | 30-90% | Wrong assembly, non-specific association |
| Correct state to binding | 10-50% | Interface wrong |
| Binding to catalysis | 1-10% | Geometry held, chemistry absent |

Multiplying through: a binder campaign from $10^4$ generated candidates reaches tens of validated binders; an enzyme campaign from the same start reaches a handful of weak catalysts. The arithmetic determines the design of the campaign more than any individual method choice.

## Gene synthesis constraints

Design happens in protein space; the deliverable is DNA. A sequence that is perfect as a protein can be unsynthesisable as a gene, and synthesis vendors reject or surcharge sequences on criteria that are mechanical consequences of oligonucleotide assembly.

```python
import re
from collections import Counter

def synthesis_check(dna: str, window=100):
    """Vendor-style screen for a coding sequence. Each criterion maps to a failure
    mode in oligo synthesis or assembly, not to a biological property."""
    dna = dna.upper()
    gc = (dna.count("G") + dna.count("C")) / len(dna)
    win_gc = [ (dna[i:i+window].count("G") + dna[i:i+window].count("C")) / window
               for i in range(0, len(dna) - window + 1, 10) ]
    homopolymer = max((len(m.group()) for m in re.finditer(r"(.)\1+", dna)), default=1)

    # Direct repeats >= 20 bp defeat assembly by mispriming.
    k = 20
    seen, repeats = {}, []
    for i in range(len(dna) - k + 1):
        s = dna[i:i+k]
        if s in seen:
            repeats.append((seen[s], i, s))
        else:
            seen[s] = i

    # Hairpins: reverse-complement palindromes with >= 10 bp stems.
    comp = str.maketrans("ACGT", "TGCA")
    rc = lambda s: s.translate(comp)[::-1]
    hairpins = [i for i in range(len(dna) - 20)
                if rc(dna[i:i+10]) in dna[i+10:i+60]]

    return {
        "gc": round(gc, 3),
        "gc_window_min": round(min(win_gc), 3) if win_gc else None,
        "gc_window_max": round(max(win_gc), 3) if win_gc else None,
        "max_homopolymer": homopolymer,
        "n_direct_repeats_20bp": len(repeats),
        "n_hairpin_starts": len(hairpins),
        "pass": (0.35 <= gc <= 0.65
                 and (not win_gc or (min(win_gc) >= 0.25 and max(win_gc) <= 0.75))
                 and homopolymer <= 8
                 and len(repeats) == 0),
    }
```

Window GC matters more than global GC: a sequence averaging 50% GC with a 100 bp window at 85% will fail at that window. Direct repeats are the commonest cause of outright rejection, and they arise naturally from designed symmetric oligomers and repeat proteins, where identical protein sequence implies identical DNA unless codons are deliberately varied between copies. Codon diversification across repeats is therefore a required step for any symmetric design, and it conflicts with codon optimisation, which pushes every copy toward the same optimal codons.

Codon optimisation itself follows Ch. 123: LinearDesign for the exact joint optimum of codon adaptation and mRNA structure, with the host's tRNA pool setting the weights, plus removal of restriction sites used in the assembly strategy, of cryptic splice sites and polyadenylation signals for eukaryotic hosts, and of internal ribosome-binding-site-like motifs for prokaryotic ones.

## Host and construct

| Host | Suits | Fails on |
|---|---|---|
| *E. coli* cytoplasm | Small soluble domains, de novo designs | Disulfides, glycosylation, large multidomain |
| *E. coli* periplasm (SEC/TAT) | Disulfide-bonded designs, nanobodies | Yield, toxicity |
| Cell-free (PURE, lysate) | Toxic products, rapid screens, proteolysis assays (Ch. 133) | Cost at scale |
| Insect cells | Complex eukaryotic proteins | Glycan structure differs from human |
| HEK293/CHO | Human-like PTMs, secreted therapeutics | Cost, throughput |
| Yeast display | Library screening with surface presentation | Not for purified-protein assays |

Construct design decisions have as much effect on success as the design itself: tag choice and placement (N- versus C-terminal, cleavable versus not), fusion partners, signal peptides, and whether the assay requires purified protein at all. Yeast- and phage-display formats let $10^7$-$10^9$ designs be screened without purification, which is why the DNA-binding-protein campaign of Ch. 144 could test $10^5$ designs — the screening format, not the generative model, set the scale.

## Assays that falsify a design

A design claim is only as good as the assay that could have refuted it. Weak assays produce the recurring failure of this literature: a measured signal attributed to the designed mechanism when it comes from something else.

**Binding.** Biolayer interferometry and surface plasmon resonance give $k_{\mathrm{on}}$, $k_{\mathrm{off}}$ and $K_d$; isothermal titration calorimetry gives $K_d$ plus the enthalpy/entropy split, which distinguishes a designed hydrogen-bond network from a hydrophobic smear. Single-point BLI at 10 µM — the criterion behind RFdiffusion's 19% figure — is a screen, not an affinity measurement.

**Specificity.** Almost never reported and almost always the property that decides usability. For a binder: competition against the target's closest homologs. For a DNA-binding protein: an unbiased binding microarray over all $k$-mers, not a competition against the designer's own hypothesis (Ch. 144).

**Catalysis.** Michaelis-Menten parameters, not initial-rate measurements at one substrate concentration. A boiled-enzyme control and an active-site knockout control are both required: the first excludes contaminating activity, the second establishes that the activity comes from the designed site. The H52A knockout in RFdiffusion's Ni$^{2+}$ designs, which abolished binding in all 17 cases tested (Ch. 137), is the model.

**Structure.** Crystallography or cryo-EM is the only direct test of the design model. The quoted RMSDs in this Part — 0.6 Å for the HA binder over the binder alone, 0.64 Å C$\alpha$ for DBP 48, 1.2 Å over two subunits for a nanoparticle, 2.35 Å for a redesigned monomer — are the field's hard evidence. The DBP 48 case also shows what a structure reveals that nothing else does: a designed direct hydrogen bond turned out to be water-mediated.

**Function in context.** A $K_d$ does not establish that a binder inhibits, that a designed transcription factor regulates, or that an enzyme works in a pathway. The cell-based results in Ch. 142 and Ch. 144 — enterotoxin protection, IgE blocking, reduced genome editing, 20-fold transcriptional repression — are what distinguish a reagent from a measurement.

## Negative controls that should be standard

Three controls separate a demonstrated design from a correlation, and their absence is the commonest weakness in design papers.

**Scrambled or non-cognate design.** A design generated for a different target, carried through the same pipeline and assayed identically. The eGFP-fragment control library in the BoltzGen GyrA campaign — 0.45% inhibition against the designs' 19.5% — is what makes that number interpretable.

**Active-site or interface knockout.** Mutate the designed functional residues and show the activity disappears.

**Natural comparator.** The ProGen lysozyme campaign measured 72% expression and 59% functional rates for *natural* proteins alongside its designs (Ch. 140). Without that comparator, the designs' 72% and 73% would have no scale.

## Reporting

Enough information for a reader to compute the funnel:

```python
def campaign_report(stages: dict[str, int]):
    """stages in order, e.g. {'generated': 50000, 'in_silico_pass': 2100,
    'synthesised': 96, 'expressed': 73, 'soluble': 50, 'bound': 18, 'active': 4}"""
    keys = list(stages)
    rows, prev = [], None
    for k in keys:
        n = stages[k]
        rows.append({"stage": k, "n": n,
                     "step_retention": None if prev is None else round(n / prev, 3),
                     "cumulative": round(n / stages[keys[0]], 6)})
        prev = n
    return rows
```

The number that makes campaigns comparable is retention from *synthesised* to *functional*, since that is the stage a reader's own wet-lab budget buys. In-silico pass rates are a property of the thresholds chosen, and a campaign reporting only "41 of 41 benchmark cases solved" or "46.3% success" without the stage those refer to cannot be compared with anything.
