# Chapter 318 - Designing Synthetic Genomes

- [Refactoring versus recoding](#refactoring-versus-recoding)
- [Why synonymous is not neutral](#why-synonymous-is-not-neutral)
- [A recoder](#a-recoder)
- [Removing mobile elements, introns and repeats](#removing-mobile-elements-introns-and-repeats)
- [Codon compression](#codon-compression)
- [Fidelity to wild type versus programmability](#fidelity-to-wild-type-versus-programmability)

## Refactoring versus recoding

Two distinct operations, often conflated.

**Refactoring** reorganizes a genome's architecture without changing what it encodes: separating overlapping genes, replacing native regulatory elements with characterized standard parts, grouping genes by function, removing cryptic promoters and regulatory RNAs, standardizing intergenic spacing. The goal is predictability — a refactored region behaves as the sum of annotated parts, so that modelling and redesign become possible. The canonical early demonstration was the T7 bacteriophage genome; the canonical failure mode is that refactored systems are usually *less fit* than wild type, because the removed complexity was doing something.

**Recoding** changes codon usage without changing protein sequence. Stop-codon reassignment (TAG → TAA throughout, freeing TAG for noncanonical amino acid incorporation, Ch. 343) and sense-codon compression (removing all instances of one or more synonymous codons, freeing them for reassignment) are the two forms. Recoding creates *orthogonal translational capacity* and, by removing codons that a virus's genome depends on, confers virus resistance and a genetic firewall (Ch. 345, Ch. 359).

The reference result is Syn61 (Fredens et al., *Nature* 2019): a four-megabase *E. coli* with a defined recoding and refactoring scheme in which 18,214 codon occurrences were changed, removing the serine codons TCA and TCG and the stop codon TAG genome-wide, yielding an organism with a 61-codon genome. It was built from roughly 100-kb synthetic fragments, each integrated by REXER (CRISPR–Cas9 and λ-Red mediated replacement), with GENESIS chaining integrations iteratively to build recoded sections, and the sections combined by conjugative assembly. The fitness cost is explicit: in LB with 2% glucose, Syn61 doubles in 90.1 min against 57.6 min for its parent MDS42, about 1.6× slower. Subsequent derivatives deleted the now-redundant tRNA genes and release factor, making the removal of the codons permanent rather than merely statistical, and recoded descendants show resistance to viral infection and blocked horizontal gene transfer (Robertson et al., *Science* 2021; Nyerges et al., *Nature* 2023).

The 1.6× fitness cost is the central empirical fact about recoding at scale. It is also why recoding is done once and then repaired by laboratory evolution rather than designed to be cost-free: the causes of individual fitness defects are distributed across thousands of synonymous changes and cannot be predicted from first principles.

## Why synonymous is not neutral

A synonymous substitution changes, at minimum: mRNA secondary structure, codon-anticodon wobble kinetics and therefore local elongation rate, tRNA pool demand, any overlapping reading frame, any cis-regulatory element embedded in the coding sequence, and the ribosome binding site strength if the change is near a start codon. Each has documented phenotypic consequences.

The design-relevant constraints, in rough order of how often they are the cause of a recoding defect:

| Constraint | Mechanism | Detection |
|---|---|---|
| Overlapping genes | changing one frame's codon changes the other's amino acid | annotation overlap analysis |
| Internal RBS of a downstream gene in an operon | SD sequence lies inside the upstream CDS | SD motif scan in the recoded window |
| Start-codon-proximal structure | first ~35 nt determine translation initiation (Ch. 311) | fold the 5′ region before and after |
| Elongation-rate-dependent co-translational folding | rare-codon pauses set folding checkpoints | codon-usage profile change |
| Embedded regulatory RNA or terminator | structure inside a CDS | structure and terminator scan (Ch. 311) |
| Promoter or operator inside a CDS | internal transcription initiation | motif scan; RNA-seq of the recoded strain |
| Essential small ORFs not in the annotation | unannotated reading frames disrupted | ribosome profiling of the parent |

A genome recoder must enforce all of these simultaneously, which makes recoding a constrained-optimization problem rather than a substitution.

## A recoder

```python
from collections import defaultdict
import re
import RNA

STANDARD = {
    'TTT':'F','TTC':'F','TTA':'L','TTG':'L','CTT':'L','CTC':'L','CTA':'L','CTG':'L',
    'ATT':'I','ATC':'I','ATA':'I','ATG':'M','GTT':'V','GTC':'V','GTA':'V','GTG':'V',
    'TCT':'S','TCC':'S','TCA':'S','TCG':'S','CCT':'P','CCC':'P','CCA':'P','CCG':'P',
    'ACT':'T','ACC':'T','ACA':'T','ACG':'T','GCT':'A','GCC':'A','GCA':'A','GCG':'A',
    'TAT':'Y','TAC':'Y','TAA':'*','TAG':'*','CAT':'H','CAC':'H','CAA':'Q','CAG':'Q',
    'AAT':'N','AAC':'N','AAA':'K','AAG':'K','GAT':'D','GAC':'D','GAA':'E','GAG':'E',
    'TGT':'C','TGC':'C','TGA':'*','TGG':'W','CGT':'R','CGC':'R','CGA':'R','CGG':'R',
    'AGT':'S','AGC':'S','AGA':'R','AGG':'R','GGT':'G','GGC':'G','GGA':'G','GGG':'G',
}
SYNONYMS = defaultdict(list)
for c, aa in STANDARD.items():
    SYNONYMS[aa].append(c)

SD_MOTIFS = ["AGGAGG", "GGAGG", "AGGAG", "GAGG", "AGGA"]

class Recoder:
    """Remove target codons genome-wide subject to structural constraints."""

    def __init__(self, genome, features, forbidden_codons, usage_weights=None):
        """features: list of dicts with start, end, strand, type, locus_tag
        (1-based inclusive, as in GenBank)."""
        self.g = list(genome.upper())
        self.features = features
        self.forbidden = set(forbidden_codons)
        self.usage = usage_weights or {}
        self.overlaps = self._overlap_map()

    def _overlap_map(self):
        cds = [f for f in self.features if f["type"] == "CDS"]
        ov = defaultdict(list)
        for i, a in enumerate(cds):
            for b in cds[i + 1:]:
                if a["start"] <= b["end"] and b["start"] <= a["end"]:
                    lo, hi = max(a["start"], b["start"]), min(a["end"], b["end"])
                    for pos in range(lo, hi + 1):
                        ov[pos].extend([a["locus_tag"], b["locus_tag"]])
        return ov

    def _translate_region(self, start, end, strand):
        s = "".join(self.g[start - 1:end])
        if strand == "-":
            s = s.translate(str.maketrans("ACGT", "TGCA"))[::-1]
        return "".join(STANDARD.get(s[i:i + 3], "X") for i in range(0, len(s) - 2, 3))

    def _creates_sd(self, start, end):
        """Does the edited window create a Shine-Dalgarno-like motif?"""
        window = "".join(self.g[max(0, start - 12):min(len(self.g), end + 12)])
        return any(m in window for m in SD_MOTIFS)

    def _structure_delta(self, start, end, span=45):
        lo = max(0, start - span)
        hi = min(len(self.g), end + span)
        seq = "".join(self.g[lo:hi]).replace("T", "U")
        return RNA.fold(seq)[1]

    def recode_cds(self, feature, protect_start_nt=36):
        """Replace forbidden codons in one CDS. Returns a report."""
        start, end, strand = feature["start"], feature["end"], feature["strand"]
        tag = feature["locus_tag"]
        original_protein = self._translate_region(start, end, strand)
        report = {"locus_tag": tag, "changed": [], "skipped": []}

        seq = "".join(self.g[start - 1:end])
        if strand == "-":
            seq = seq.translate(str.maketrans("ACGT", "TGCA"))[::-1]

        for ci in range(0, len(seq) - 2, 3):
            codon = seq[ci:ci + 3]
            if codon not in self.forbidden:
                continue
            nt_offset = ci if strand == "+" else len(seq) - ci - 3
            gpos = start + nt_offset                    # 1-based genome position
            if any(p in self.overlaps for p in range(gpos, gpos + 3)):
                report["skipped"].append((gpos, codon, "overlapping_gene"))
                continue
            if ci < protect_start_nt:
                report["skipped"].append((gpos, codon, "start_proximal"))
                continue

            aa = STANDARD[codon]
            options = [c for c in SYNONYMS[aa]
                       if c not in self.forbidden and c != codon]
            if not aa or not options:
                report["skipped"].append((gpos, codon, "no_synonym"))
                continue

            before_dg = self._structure_delta(gpos, gpos + 3)
            scored = []
            for cand in options:
                saved = self.g[gpos - 1:gpos + 2]
                repl = cand if strand == "+" else \
                    cand.translate(str.maketrans("ACGT", "TGCA"))[::-1]
                self.g[gpos - 1:gpos + 2] = list(repl)
                penalty = 0.0
                if self._creates_sd(gpos, gpos + 3):
                    penalty += 5.0
                after_dg = self._structure_delta(gpos, gpos + 3)
                penalty += abs(after_dg - before_dg) * 0.2
                penalty -= self.usage.get(cand, 0.0)       # prefer frequent codons
                scored.append((penalty, cand, repl))
                self.g[gpos - 1:gpos + 2] = saved
            penalty, cand, repl = min(scored)
            self.g[gpos - 1:gpos + 2] = list(repl)
            report["changed"].append((gpos, codon, cand, round(penalty, 3)))

        assert self._translate_region(start, end, strand) == original_protein, \
            f"{tag}: protein sequence changed"
        return report

    def recode_genome(self):
        reports = [self.recode_cds(f) for f in self.features if f["type"] == "CDS"]
        n_changed = sum(len(r["changed"]) for r in reports)
        n_skipped = sum(len(r["skipped"]) for r in reports)
        return "".join(self.g), dict(codons_changed=n_changed,
                                     codons_skipped=n_skipped, per_gene=reports)
```

The `skipped` list is the output that matters. Every skipped codon is a position where the target codon survives, and if the design intent is to delete the decoding machinery for that codon (as in a genomically recoded organism, Ch. 345), each survivor is lethal. Overlapping genes are therefore not merely a nuisance but a hard blocker, and the standard resolution is to *separate the overlap first* — duplicate the shared region so each gene has its own copy — which is a refactoring step required before recoding can complete. Syn61's scheme necessarily did the equivalent, which is part of why it is described as a recoding *and refactoring* scheme rather than a recoding alone.

## Removing mobile elements, introns and repeats

Deletions performed in synthetic-genome designs, with their rationale:

- **Insertion sequences and transposons.** The dominant source of spontaneous mutation in *E. coli* and the dominant mechanism by which a burdensome construct is inactivated (Ch. 356). Removing them is the single change with the clearest engineering payoff and essentially no fitness cost.
- **Prophages.** Lysogenic phage remnants can excise or induce, killing cultures. Removal improves process reliability.
- **Introns (in yeast).** Sc2.0 removed introns to simplify the genome and reduce the design space; the tRNA neochromosome likewise removed introns to reduce complexity. Spliceosomal introns in yeast are few and mostly in ribosomal protein genes, so the cost is bounded, and some removals do carry a fitness penalty.
- **Subtelomeric and repeat regions.** Sources of recombination-driven instability. Removal reduces structural variation but eliminates the recombination-based adaptive mechanisms that live there.
- **Transfer RNA genes.** Relocated rather than deleted in Sc2.0, onto a dedicated neochromosome (Ch. 319), because tRNA genes are replication-fork barriers and recombination hotspots in their native positions.

## Codon compression

Sense-codon compression removes all instances of $k$ synonymous codons so that those codons can be reassigned. The combinatorics constrain what is achievable: a codon can only be removed if every occurrence has a usable synonym, and the number of codons that can be simultaneously removed is limited by the degeneracy of the affected amino acids and by tRNA sharing. Serine, with six codons in two disjoint families (`TCN` and `AGY`), is the most compressible, which is why Syn61 targeted `TCA`/`TCG`.

The downstream value is counted in free codons: each vacated codon is a channel for a noncanonical amino acid (Ch. 343, Ch. 344). The cost is counted in fitness and in synthesis — the recoded genome must be written, not edited, because the number of changes exceeds what editing can deliver.

## Fidelity to wild type versus programmability

The design tension stated directly. Every departure from wild-type sequence buys a capability (a loxPsym site buys SCRaMbLE, a vacated codon buys an orthogonal channel, a removed IS element buys stability, a standard part replacing a native promoter buys predictability) and risks a fitness defect whose cause is unlocalizable without a dedicated search. The Sc2.0 experience quantifies this indirectly: the consortium's debugging programme exists because the design changes produced defects that had to be traced individually, and identified bug classes include loxPsym sites placed in the 3′ UTRs of essential genes. The design lesson that produced is architectural — restrict the density of inserted recombination sites and keep them out of sequence that is functional even though it is non-coding.

A defensible design discipline that follows:

1. Make changes that are known to be near-free first (IS and prophage removal).
2. Make changes whose cost is bounded and whose benefit is specific (stop-codon swap for one orthogonal channel).
3. Make high-density architectural changes (recombination sites, wholesale regulatory replacement) only where the payoff is a capability nothing else provides, and expect to pay for them in debugging.
4. Reserve the ability to revert: keep the wild-type sequence recoverable for every region, so a defect can be localized by replacement rather than by inference.

Point 4 is why PCRtag-style differential markers and chromosome-repair workflows (Ch. 319) are part of the design rather than part of the troubleshooting: a genome that cannot be partially reverted cannot be debugged.
