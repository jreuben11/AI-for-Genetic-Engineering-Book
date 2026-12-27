# Chapter 347 - Xenobiology

- [Scope](#scope)
- [Xeno nucleic acids](#xeno-nucleic-acids)
- [Alternative base pairs](#alternative-base-pairs)
- [Non-canonical backbones in cells](#non-canonical-backbones-in-cells)
- [Orthogonal genetic systems as containment](#orthogonal-genetic-systems-as-containment)
- [What xenobiology is actually used for](#what-xenobiology-is-actually-used-for)

## Scope

Xenobiology replaces the chemical substrate of heredity rather than its content. Where genetic code expansion changes what codons mean (Ch. 343) and recoding changes which codons exist (Ch. 345), xenobiology changes the molecules: alternative backbones, alternative base pairs, alternative sugars. The resulting systems are orthogonal to natural biology at the level of chemistry, which makes them simultaneously a capability — new polymer properties, new catalytic scaffolds — and a containment strategy (Ch. 359).

## Xeno nucleic acids

An XNA differs from DNA or RNA in the sugar-phosphate backbone while retaining Watson–Crick base pairing. The established set:

| XNA | Backbone modification | Properties |
|---|---|---|
| HNA (1,5-anhydrohexitol) | six-membered sugar | nuclease-resistant; pairs with DNA and RNA |
| CeNA (cyclohexenyl) | cyclohexene sugar | similar duplex stability to DNA |
| TNA (threose) | four-carbon threose | smallest backbone repeat; base-pairs with RNA |
| FANA (2′-fluoroarabino) | fluorinated arabinose | high duplex stability; nuclease-resistant |
| LNA (locked, 2′-O,4′-C-methylene bridge) | conformationally locked ribose | very high affinity; used widely in antisense |
| PNA (peptide nucleic acid) | neutral peptide backbone | no charge repulsion; very high affinity; not polymerase-replicable |
| GNA (glycol) | acyclic three-carbon | simplest; pairs with itself |

Replication is the requirement that makes an XNA a genetic material rather than a chemical curiosity. Natural polymerases do not accept XNA substrates, so the system needs:

1. A **DNA→XNA polymerase** (synthetase) to write XNA from a DNA template.
2. An **XNA→DNA polymerase** (reverse transcriptase) to read XNA back into DNA for sequencing and amplification.

Both have been obtained by directed evolution from archaeal B-family polymerases, using compartmentalized self-tagging and related selections, for several XNA chemistries. With both activities in hand, an XNA can be subjected to in vitro selection: encode a library in DNA, transcribe to XNA, select for binding or catalysis, reverse-transcribe the winners, amplify, repeat. The products — **XNA aptamers (xenomers)** and **XNAzymes** — demonstrate that heredity and catalysis are not properties of ribose and deoxyribose in particular.

```python
import numpy as np

def xna_selection_round(library_dna, transcribe_efficiency, rt_efficiency,
                        pcr_efficiency, selection_stringency,
                        pool_size=1e14):
    """Molecules surviving one round of XNA in vitro selection.

    Each step loses material, and XNA rounds lose far more than SELEX rounds
    because transcription and reverse transcription are inefficient.
    """
    after_tx = pool_size * transcribe_efficiency
    after_sel = after_tx * selection_stringency
    after_rt = after_sel * rt_efficiency
    after_pcr = after_rt * pcr_efficiency
    return dict(start=pool_size, after_transcription=after_tx,
                after_selection=after_sel, after_reverse_transcription=after_rt,
                recovered=after_pcr,
                retained_fraction=after_pcr / pool_size)

def rounds_to_enrichment(enrichment_per_round, target_fold=1e6):
    return int(np.ceil(np.log(target_fold) / np.log(enrichment_per_round)))

print(xna_selection_round(None, transcribe_efficiency=0.1, rt_efficiency=0.05,
                          pcr_efficiency=1e3, selection_stringency=1e-4))
```

The retained fraction is what distinguishes XNA selection from conventional SELEX: each round loses one to two orders of magnitude more material at the transcription and reverse-transcription steps, so the starting library diversity that can actually be interrogated is far below the nominal $10^{14}$, and the number of feasible rounds is limited. Improving polymerase efficiency is therefore not an optimization but the determinant of what can be selected.

## Alternative base pairs

Covered as a coding mechanism in Ch. 344; as chemistry, the two families are hydrophobic pairs that pair by shape complementarity and packing (dNaM–dTPT3 and predecessors) and hydrogen-bonding pairs using alternative donor–acceptor patterns (dZ–dP, and the eight-letter Hachimoji system combining the natural four with Z, P, B and S).

Hachimoji is the clearest demonstration that the four-letter alphabet is not uniquely capable: the eight-letter system forms predictable duplexes whose stability can be computed from sequence with the same nearest-neighbour formalism as natural DNA, and it can be transcribed into an eight-letter RNA that folds into a functional aptamer. The implication is that pairing rules, not the specific bases, carry the information-storage property.

For in-cell use the requirement list from Ch. 344 applies, with the triphosphate transporter being the step that makes the system dependent on supplied precursors — which is the containment property.

## Non-canonical backbones in cells

An XNA inside a living cell requires everything an XNA requires in vitro, plus: nucleoside triphosphate precursors supplied or synthesized, a transporter if supplied, polymerases expressed in the cell, and the XNA genome to be maintained and segregated. No organism with an XNA genome exists. The realized in-cell systems are partial: plasmids containing a single unnatural base pair maintained in *E. coli*; XNA oligonucleotides delivered as therapeutics and tools rather than replicated.

The gap between "XNA can store and transmit information in vitro" and "an organism uses XNA" is the same closure problem as in bottom-up synthetic cells (Ch. 339): everything required is available and nothing yet produces more of itself.

## Orthogonal genetic systems as containment

The containment argument, stated precisely:

**Semantic containment.** The information is written in a code the environment cannot read. A gene using reassigned or expanded codons transferred into a wild organism is mistranslated (Ch. 345). Protects the engineered function, not the organism.

**Chemical containment.** The information is written in a molecule the environment cannot replicate. An XNA genome in a cell that escapes cannot be copied by any wild polymerase, and an XNA gene transferred horizontally is inert. Stronger than semantic containment because it does not depend on the code.

**Synthetic auxotrophy.** The organism depends on a molecule absent from the environment — a noncanonical amino acid (Ch. 346), an unnatural nucleoside triphosphate, or an XNA precursor. The dependency is metabolic, so escape requires acquiring a biosynthetic pathway rather than a single mutation.

The three are complementary and are usually layered. Their quantitative comparison:

| Strategy | Escape route | Expected escape frequency | Measurable? |
|---|---|---|---|
| Kill switch | mutation inactivating the toxin or its regulation | $10^{-6}$–$10^{-8}$ per cell per generation, design-dependent | yes, by plating |
| Synthetic auxotrophy for an ncAA | reversion of the dependent essential genes; environmental supply of the ncAA | reported below detection in large-population assays | yes, with population-size bounds |
| Semantic containment (recoding) | horizontal acquisition of the missing tRNA or release factor | not well quantified | in principle, by selection in a transfer-permissive environment |
| Chemical containment (XNA genome) | none identified; no organism exists to test | — | not yet, for lack of a system |

The honest position is that the last two rows are arguments rather than measurements. Semantic and chemical containment are the strongest *mechanisms* proposed, and the escape rate of the only one implemented in an organism — recoding — has not been measured with the rigour applied to kill switches. Ch. 359 treats escape rate as the only honest metric, and that applies to firewalls as much as to switches.

## What xenobiology is actually used for

Separating demonstrated utility from the programme's aspiration:

**In routine use.** Modified-backbone oligonucleotides as therapeutics and research tools — LNA, 2′-O-methyl, 2′-fluoro and phosphorothioate chemistries in antisense oligonucleotides, siRNA and gapmers — where nuclease resistance and binding affinity are the properties being bought. This is a mature industry and is xenobiology in the chemical sense, though it is rarely labelled as such.

**Established research capability.** XNA aptamers and XNAzymes from in vitro selection; nuclease-resistant aptamers for diagnostics and imaging; strand-displacement circuits using non-natural base pairs to avoid competition with cellular nucleic acids (Ch. 324).

**Demonstrated but not deployed.** Unnatural base pairs replicated in *E. coli*; an expanded alphabet transcribed into functional RNA; XNA systems with full replication cycles in vitro.

**Aspirational.** An organism with an XNA genome; chemical containment as a deployed biosafety mechanism; a parallel genetic system running alongside the natural one in the same cell.

The gap between the second and fourth categories is where the field's claims most often outrun its results, and the distinction that keeps it honest is whether the system replicates — because without replication an XNA is a material, not a genetic system.
