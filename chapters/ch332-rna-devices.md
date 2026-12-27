# Chapter 332 - RNA Devices

- [Why RNA](#why-rna)
- [Riboswitches](#riboswitches)
- [Toehold switches](#toehold-switches)
- [Ribozymes and aptazymes](#ribozymes-and-aptazymes)
- [Small RNA regulators and antisense](#small-rna-regulators-and-antisense)
- [Guide RNA regulation](#guide-rna-regulation)
- [Design-tool accuracy](#design-tool-accuracy)
- [RNA circuits in cells versus in tubes](#rna-circuits-in-cells-versus-in-tubes)

## Why RNA

RNA regulators have three structural advantages over protein regulators. Their specificity is base-pairing, so a new orthogonal regulator is a new sequence rather than a new protein — the same advantage CRISPRi has (Ch. 328) without the shared-protein bottleneck. They act within seconds to minutes rather than over a protein's synthesis-and-dilution timescale. And they impose much lower burden: a 100 nt RNA costs roughly two orders of magnitude less resource than a 300-residue protein.

The disadvantages are equally structural. RNA regulators have lower dynamic range than protein repressors, their function depends on folding that prediction gets only partly right, and they are degraded on a minutes timescale, so sustained function requires sustained transcription.

## Riboswitches

A riboswitch is a cis-acting element in the 5′ UTR with two parts: an **aptamer** that binds a small molecule, and an **expression platform** whose structure is switched by aptamer occupancy. Natural riboswitches regulate transcription (by forming or disrupting an intrinsic terminator, Ch. 311) or translation (by sequestering or exposing the Shine–Dalgarno sequence).

Engineering a riboswitch for a new ligand requires an aptamer for that ligand and a working coupling between aptamer and platform, and the second is harder than the first. Aptamer selection by SELEX routinely produces high-affinity binders; converting binding into a conformational change that switches a downstream element requires that the aptamer's two states differ in a way the platform can read, which SELEX does not select for. The standard remedies:

- **Communication-module libraries.** Randomize the few nucleotides joining aptamer to platform and screen; the coupling is empirical.
- **Known-switching aptamers.** Reuse a small set of aptamers (theophylline, TPP, adenine, tetracycline) whose switching behaviour is characterized, accepting their ligands.
- **Selection for switching, not binding.** Dual selection — positive selection with ligand, negative selection without — directly selects the switch rather than the binder.

## Toehold switches

The design that made RNA translational control programmable. A toehold switch is a 5′ UTR with a hairpin that sequesters the RBS and start codon. A separate *trigger* RNA binds an exposed single-stranded toehold at the hairpin's base and opens it by branch migration (Ch. 324), exposing the RBS and switching translation on.

Its key property: the trigger's sequence is almost entirely decoupled from the switch's functional elements. The RBS and start codon live in the loop, the trigger-binding region is the stem plus toehold, and the trigger therefore does not have to contain an RBS-like or start-codon-like sequence. This is what distinguishes toehold switches from earlier riboregulators, where the trigger had to pair with the RBS itself and so was heavily sequence-constrained. The consequence is that the trigger can be *any* RNA sequence of interest, including a fragment of a viral genome — which is what makes toehold switches the sensing element for nucleic acid diagnostics (Ch. 337).

Reported performance: large orthogonal libraries with high dynamic range for the best members, and a long tail of designs that do not work. The practical workflow is to design many candidate switches for a target and screen, because the predictors are not accurate enough to pick one.

```python
import RNA
import re

def design_toehold_switch(trigger_rna, toehold_len=12, stem_len=18,
                          loop_rbs="AACAGAGGAGA", linker="AACCTGGCGGCAGCGCAAAAG"):
    """Series B-style toehold switch complementary to a trigger region.

    The switch's 5' region is reverse-complementary to the trigger: the
    toehold is single-stranded, the stem is base-paired, and the RBS sits
    in the loop with the start codon in the ascending stem.
    """
    t = trigger_rna.replace("T", "U")
    comp = t.translate(str.maketrans("ACGU", "UGCA"))[::-1]
    a_region = comp[:toehold_len]                    # single-stranded toehold
    b_region = comp[toehold_len:toehold_len + stem_len]   # descending stem
    # Ascending stem is the reverse complement of b, interrupted by AUG
    b_star = b_region.translate(str.maketrans("ACGU", "UGCA"))[::-1]
    switch = (a_region + b_region + loop_rbs + b_star[:len(b_star) // 2]
              + "AUG" + b_star[len(b_star) // 2:] + linker)
    return switch

def evaluate_toehold(switch, trigger):
    """Thermodynamic diagnostics that correlate with measured ON/OFF."""
    s = switch.replace("T", "U")
    t = trigger.replace("T", "U")

    ss_struct, dg_switch = RNA.fold(s)
    _, dg_trigger = RNA.fold(t)
    duplex = RNA.duplexfold(s, t)
    dg_duplex = duplex.energy

    # RBS accessibility in the OFF state: fraction of RBS positions unpaired
    m = re.search("AGGAGA", s)
    rbs_slice = slice(m.start(), m.end()) if m else slice(0, 0)
    rbs_unpaired = (ss_struct[rbs_slice].count(".") / max(1, m.end() - m.start())
                    if m else 0.0)

    # Toehold accessibility: first toehold_len bases should be unpaired
    toe = ss_struct[:12]
    toe_unpaired = toe.count(".") / len(toe)

    dg_open = dg_duplex - (dg_switch + dg_trigger)      # drive for opening
    return dict(dg_switch=round(dg_switch, 2),
                dg_duplex=round(dg_duplex, 2),
                dg_open=round(dg_open, 2),
                toehold_accessibility=round(toe_unpaired, 3),
                rbs_sequestration=round(1 - rbs_unpaired, 3),
                predicted_good=bool(toe_unpaired > 0.8
                                    and (1 - rbs_unpaired) > 0.7
                                    and dg_open < -10.0))

def scan_trigger_windows(target_rna, window=36, step=3, top_k=10):
    """Rank candidate trigger windows along a target transcript."""
    cands = []
    for i in range(0, len(target_rna) - window + 1, step):
        trig = target_rna[i:i + window]
        sw = design_toehold_switch(trig)
        ev = evaluate_toehold(sw, trig)
        # penalize triggers that are themselves strongly structured
        _, dg_t = RNA.fold(trig.replace("T", "U"))
        ev.update(start=i, trigger=trig, switch=sw, dg_trigger=round(dg_t, 2))
        cands.append(ev)
    good = [c for c in cands if c["predicted_good"] and c["dg_trigger"] > -8.0]
    return sorted(good, key=lambda c: c["dg_open"])[:top_k]
```

`scan_trigger_windows` is the real design procedure: the target sequence is fixed, so the design freedom is *where along it* to place the trigger, and the selection is on the switch's predicted folding plus the trigger's own lack of structure. The `dg_trigger > -8.0` filter is the one most often neglected — a trigger region locked in its own hairpin cannot open the switch, no matter how good the switch is.

## Ribozymes and aptazymes

A ribozyme is a catalytic RNA; the hammerhead and hairpin ribozymes self-cleave. Two uses in circuit design:

**Insulators.** A self-cleaving ribozyme between promoter and RBS defines the transcript's 5′ end, removing promoter-dependent context effects (Ch. 311).

**Aptazymes.** Fusing an aptamer to a ribozyme so that ligand binding switches cleavage on or off makes a ligand-responsive element that works in any context where the transcript's integrity matters — including in eukaryotes, where it is one of the few compact ligand-responsive elements available, because it needs no protein and no RBS. Placed in a 3′ UTR, an aptazyme's cleavage destabilizes the transcript, so ligand binding controls mRNA stability directly.

## Small RNA regulators and antisense

Trans-acting small RNAs that pair with a target mRNA's 5′ region block translation initiation or recruit degradation machinery. In bacteria, Hfq-dependent sRNAs are the natural version; engineered versions use a designed pairing region plus an Hfq-binding scaffold. Dynamic range is modest (typically under 10-fold repression) but the regulator is cheap, fast, and orthogonal by sequence, so sRNAs are used for fine metabolic tuning and for multiplexed knockdown rather than for logic.

STARs (small transcription activating RNAs) invert the logic: a terminator hairpin in the 5′ UTR is prevented from forming by a trans-acting RNA, so the RNA *activates* transcription. This gives RNA-only activation, which base-pairing repression cannot, and allows RNA-only cascades.

## Guide RNA regulation

A guide RNA is itself a regulatable element, which makes CRISPR circuits RNA circuits. Mechanisms:

- **Extended-gRNA switches.** Appending a sequence that folds back onto the spacer blocks Cas binding until a trigger RNA removes the block.
- **Ribozyme-flanked gRNA.** Self-cleaving ribozymes liberate a precise gRNA from a longer transcript, allowing gRNAs to be expressed from Pol II promoters and from within an mRNA.
- **Csy4/Cas6 processing.** A short hairpin recognized by Csy4 is cleaved, releasing multiple gRNAs from one transcript — the standard route to multiplexing.
- **Aptamer-decorated gRNA.** MS2 or PP7 hairpins added to the gRNA scaffold recruit effector fusions, so the gRNA specifies both location and recruited activity.

The last is the basis of mammalian synthetic transcription platforms (Ch. 349) and converts a gRNA from an address into an address plus an instruction.

## Design-tool accuracy

RNA device design rests on secondary-structure prediction, and its accuracy bounds the design success rate.

| Quantity | Tool | Reliability for design |
|---|---|---|
| MFE secondary structure of a short RNA | ViennaRNA, NUPACK, mfold | good for short, well-behaved sequences; degrades with length |
| Partition function and base-pair probabilities | ViennaRNA, NUPACK | better than MFE alone; accessibility is the useful output |
| Hybridization of two RNAs | RNAduplex, RNAcofold, NUPACK multi-strand | good for the duplex energy; poor at kinetics |
| Co-transcriptional folding | Kinefold, CoFold, kinetic simulators | qualitative |
| Pseudoknots | limited support | unreliable |
| ON/OFF ratio of a designed switch | thermodynamic proxies, learned models | weak; screening is required |

The gap between "structure predicted correctly" and "device works" is mostly co-transcriptional folding and kinetic trapping: an RNA folds as it is transcribed, so the structure it reaches is not necessarily the minimum-free-energy structure of the full-length molecule, and switches depend on the accessible kinetic state rather than on the thermodynamic ground state. Learned models trained on large switch libraries predict measured performance better than thermodynamic features alone, and the training data are the libraries screened for exactly this reason.

## RNA circuits in cells versus in tubes

A toehold switch in a cell-free reaction (Ch. 335) and the same switch in a cell behave differently in ways that matter:

- **Transcription rate and transcript concentration.** In cell-free TXTL with T7 polymerase, transcript levels are far higher than in a cell, driving the switch further toward its ON state.
- **RNase complement.** Cellular RNases degrade switch and trigger with different half-lives; in a lysate they may be partly depleted.
- **Crowding and divalent cations.** Folding depends on Mg²⁺ and on macromolecular crowding, both different between lysate and cytoplasm.
- **Competing transcriptome.** In a cell, the trigger has $10^4$–$10^5$ other RNA species to interact with; the orthogonality screen must be against the host transcriptome, not only against the device library.

Genetically encoded RNA strand-exchange circuits — the cellular counterpart of the *in vitro* systems of Ch. 324 — confront all four at once, which is why *in vitro* strand-displacement performance has translated to cells only partially, and why the translation effort has focused on circuits transcribed in the cell rather than delivered to it.
