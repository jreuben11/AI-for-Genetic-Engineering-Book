# Chapter 393 - Oligonucleotide Therapeutics

- [Mechanisms](#mechanisms)
- [Target-site selection](#target-site-selection)
- [Off-target hybridization prediction](#off-target-hybridization-prediction)
- [Chemistry and its functional consequences](#chemistry-and-its-functional-consequences)
- [Delivery determines the addressable target space](#delivery-determines-the-addressable-target-space)
- [Prediction quality, summarized](#prediction-quality-summarized)

## Mechanisms

**Antisense oligonucleotides (ASOs)**, 16–25 nt single strands, act by three distinct mechanisms, and the mechanism determines the chemistry:

- *RNase H1 cleavage.* A DNA–RNA duplex is a substrate for RNase H1, which cleaves the RNA. Requires a central DNA window, hence the gapmer design: 5 modified nucleotides, a 10-DNA gap, 5 modified nucleotides. Acts on nuclear and cytoplasmic transcripts, including pre-mRNA and nuclear-retained lncRNA.
- *Steric block.* A fully modified oligonucleotide that binds without recruiting a nuclease, blocking splice-site recognition, translation initiation, or a regulatory element. Nusinersen (SMN2 exon 7 inclusion) and eteplirsen (DMD exon 51 skipping) are the approved splice-switching examples.
- *Occupancy of a regulatory site* — upstream open reading frames, polyadenylation signals — to increase rather than decrease protein output.

**siRNA**, 19–23 bp duplexes, load the guide strand into Argonaute 2 within RISC, which cleaves perfectly complementary mRNA catalytically. Cytoplasmic only; the catalytic mechanism gives long duration of effect from a small amount of loaded guide. Chemistry is heavily modified (2′-O-methyl, 2′-F, phosphorothioate at the termini) in a pattern constrained by what Ago2 tolerates.

The duration difference is the practical consequence: a single GalNAc-siRNA dose suppresses hepatic target expression for 3–6 months, because loaded RISC persists, whereas ASOs require more frequent dosing.

## Target-site selection

The accessibility problem: a transcript is folded and protein-bound in the cell, and most positions are not available for hybridization. Three inputs:

**Thermodynamic accessibility.** The free energy to open a window of the target structure, computable from a folding partition function. Reported as the probability that a window is unpaired:

```python
import RNA   # ViennaRNA
import numpy as np

def unpaired_probability(sequence: str, window: int = 20, span: int = 150):
    """Probability that each window of length `window` is fully unpaired,
    from the partition function. `span` limits base-pair distance, which
    better reflects co-transcriptional folding than global folding."""
    md = RNA.md()
    md.max_bp_span = span
    md.window_size = max(span * 2, 300)
    fc = RNA.fold_compound(sequence, md, RNA.OPTION_WINDOW)
    # pfl_fold_up returns, per position, prob of being unpaired in a stretch of u
    up = fc.probs_window(window, RNA.PROBS_WINDOW_UP, lambda *_: None)
    return up

def hybridization_energy(target_window: str, oligo: str):
    """Duplex free energy plus the cost of opening the target structure.
    The net quantity, not the duplex energy alone, ranks sites."""
    duplex = RNA.duplexfold(target_window, oligo)
    return {"duplex_dG": duplex.energy, "structure": duplex.structure}
```

**Sequence constraints.** Avoid runs of four or more guanines (G-quadruplex formation, and phosphorothioate G-runs aggregate), avoid CpG motifs (TLR9 agonism, an immunostimulation liability for phosphorothioate chemistry), target GC content of 40–60%, and avoid known SNPs in the binding site.

**Empirical rules for siRNA.** Thermodynamic asymmetry governs which strand loads: the strand whose 5′ end is less tightly paired is selected as guide. The classical Reynolds and Ui-Tei rules encode this plus positional nucleotide preferences. Modern practice relies more on measured screens, because the rules explain a modest fraction of the variance in potency.

In practice, computational site selection produces 50–200 candidate sequences and a tiling screen measures them. The models rank; they do not select. The reported correlation between predicted and measured knockdown is modest enough that a programme skipping the screen is gambling.

## Off-target hybridization prediction

Two mechanistically distinct off-target classes, requiring different predictions.

**Full or near-complement hybridization.** The oligonucleotide base-pairs with an unintended transcript with 0–3 mismatches. Predictable by sequence search against the transcriptome, and this is the tractable half of the problem. For gapmers, RNase H1 cleaves with a tolerance for mismatches that makes two- and three-mismatch hits genuinely active, and hepatotoxicity from gapmer off-target cleavage is a documented, programme-killing phenomenon.

```python
import pandas as pd

def transcriptome_offtargets(oligo: str, transcriptome_fasta: str,
                             max_mismatch: int = 3, bowtie_index: str = None):
    """Exhaustive near-complement search. bowtie with -v for end-to-end
    mismatch-count alignment is the right tool; BLAST misses short hits."""
    import subprocess, tempfile, os
    rc = oligo[::-1].translate(str.maketrans("ACGTU", "TGCAA"))
    with tempfile.NamedTemporaryFile("w", suffix=".fa", delete=False) as fh:
        fh.write(f">oligo\n{rc}\n")
        query = fh.name
    try:
        out = subprocess.run(
            ["bowtie", "-f", "-a", "-v", str(max_mismatch), "--sam",
             bowtie_index, query],
            capture_output=True, text=True, check=True).stdout
    finally:
        os.unlink(query)
    rows = []
    for line in out.splitlines():
        if line.startswith("@"):
            continue
        f = line.split("\t")
        if f[2] == "*":
            continue
        nm = next((int(t.split(":")[2]) for t in f[11:] if t.startswith("NM:i:")), None)
        rows.append({"transcript": f[2], "pos": int(f[3]), "mismatches": nm})
    return pd.DataFrame(rows).sort_values("mismatches")
```

Mitigations once an off-target is identified: move the site, or reduce the gap length in a gapmer (shorter DNA gaps reduce RNase H1 activity on mismatched duplexes disproportionately), or introduce a 2′-modification at the mismatch-tolerant position.

**Seed-based microRNA-like repression.** For siRNA, positions 2–8 of the guide strand constitute a seed that can drive Ago2-mediated translational repression of hundreds of transcripts with only seed complementarity in their 3′ UTR. This is the harder problem: the effect is modest per transcript, the prediction is the same problem as microRNA target prediction (which is not solved), and the consequence is a broad transcriptional perturbation rather than a single cleavage event.

The engineering solution is chemical rather than computational: a 2′-O-methyl or glycol nucleic acid (GNA) modification at guide position 7 attenuates seed-mediated off-targeting substantially while preserving on-target potency, and this is now standard in clinical siRNA design.

## Chemistry and its functional consequences

| Modification | Position | Effect |
|---|---|---|
| Phosphorothioate (PS) | backbone | nuclease resistance, plasma protein binding (hence tissue uptake), pro-inflammatory, hepatotoxicity at high load; chirality affects potency |
| 2′-O-methyl (2′-OMe) | ribose | nuclease resistance, raised T_m, blocks RNase H |
| 2′-O-methoxyethyl (2′-MOE) | ribose | stronger than OMe on both counts; the standard gapmer wing |
| 2′-fluoro (2′-F) | ribose | raises T_m, Ago2-compatible, used in siRNA |
| Locked nucleic acid (LNA) | ribose bridge | very high T_m, permits short oligos; associated with hepatotoxicity |
| Constrained ethyl (cEt) | ribose bridge | LNA-like affinity, better tolerability |
| Phosphorodiamidate morpholino (PMO) | backbone + sugar | uncharged, very low toxicity, no RNase H, poor uptake |
| Peptide nucleic acid (PNA) | full replacement | very high affinity, poor pharmacokinetics |
| GNA at guide position 7 | sugar | attenuates siRNA seed off-targeting |

Two general rules. Raising T_m increases potency and increases mismatch tolerance, so the same modification that improves on-target activity worsens off-target specificity — the affinity–specificity trade-off is built into the chemistry. And phosphorothioate content governs tissue distribution: PS binds plasma proteins, which prevents immediate renal clearance and drives uptake into liver and kidney. Reducing PS content to improve tolerability reduces tissue uptake.

## Delivery determines the addressable target space

**Liver.** Triantennary GalNAc conjugation binds the asialoglycoprotein receptor, expressed at ~10⁶ copies per hepatocyte with rapid recycling. Subcutaneous administration, hepatocyte-selective, and the basis of every approved siRNA except patisiran (which uses a lipid nanoparticle). This single conjugate is why the siRNA field is a liver field.

**CNS.** Intrathecal administration gives broad CNS distribution for PS-containing ASOs, with a rostro-caudal gradient and better spinal cord than cortical exposure. Nusinersen and tofersen are approved on this route. siRNA has been harder; conjugate approaches are in development.

**Eye.** Intravitreal injection; local and well tolerated.

**Muscle, kidney, lung, immune cells.** Active development. Antibody–oligonucleotide conjugates (targeting transferrin receptor for muscle), peptide conjugates, and alternative receptor ligands. None has an approval.

**Everything else.** Not reachable. The constraint is absolute enough that target selection for oligonucleotide programmes begins with the tissue (Ch. 391) and not with the biology.

Within a reachable tissue, the second constraint is the endosome. The large majority of internalized oligonucleotide is trafficked to the lysosome and degraded; productive release to the cytoplasm or nucleus is estimated at a small percentage of what enters the cell. Endosomal escape is the dominant inefficiency in the field and has no good computational model.

## Prediction quality, summarized

| Quantity | Predictability |
|---|---|
| Duplex thermodynamics | excellent; nearest-neighbour parameters are accurate |
| Target structural accessibility | moderate; folding models are approximate and in-cell structure differs from in-vitro |
| On-target knockdown potency | poor to moderate; screen required |
| Full-complement off-targets | good; a sequence search problem |
| Seed-based off-targets | poor; solved chemically rather than computationally |
| Immunostimulation | moderate; CpG and sequence motifs are known |
| Hepatotoxicity | poor; correlates with chemistry class and off-target count but is not predictable per sequence |
| Tissue distribution | determined by conjugate and chemistry, not by sequence |
| Endosomal escape | not predictable |

The honest summary is that oligonucleotide design is the most thermodynamically tractable modality and the least predictable in the properties that determine success. The calculations that are exact — hybridization energetics — govern a step that is rarely limiting, and the steps that limit are delivery and endosomal escape, where no model exists.
