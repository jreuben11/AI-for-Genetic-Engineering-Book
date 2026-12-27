# Chapter 394 - RNA-Targeting Small Molecules

- [The premise and the record](#the-premise-and-the-record)
- [Why RNA is a hard target](#why-rna-is-a-hard-target)
- [Pocket definition in RNA](#pocket-definition-in-rna)
- [Docking and scoring performance](#docking-and-scoring-performance)
- [Screening artefacts](#screening-artefacts)
- [Risdiplam: what the one success actually is](#risdiplam-what-the-one-success-actually-is)

## The premise and the record

Roughly 1.5% of the human genome encodes protein, while the great majority is transcribed. If small molecules could bind RNA selectively, the addressable target space would expand by orders of magnitude, reaching transcripts of undruggable proteins, non-coding regulatory RNAs, and repeat expansions.

Against that premise, the record is thin. **The FDA has approved exactly one small molecule targeting non-ribosomal RNA: risdiplam, in 2020** (Cai et al., *MedComm* 2025, DOI 10.1002/mco2.70342). The ribosome-targeting antibiotics — aminoglycosides, tetracyclines, macrolides, oxazolidinones — bind rRNA and long predate the field, but the ribosome is an unusually structured and unusually abundant RNA, and its druggability does not generalize.

The gap between premise and record is the subject of this chapter, and the specific reasons are worth enumerating because each is a tractable research problem rather than a fundamental barrier.

## Why RNA is a hard target

**It is flexible.** A protein binding site is a persistent cavity in a folded domain. An RNA adopts an ensemble of conformations with low barriers between them, and a small-molecule-binding pocket is often a minor conformational state. The conformational-selection penalty of Ch. 365 applies with much larger magnitude.

**It is uniformly charged and uniformly polar.** The phosphodiester backbone presents one negative charge per residue and the bases present hydrogen-bond donors and acceptors in a repeating pattern. There is little hydrophobic surface to bury, so the ligand-efficiency arithmetic that governs protein pockets works out badly: the available interactions are electrostatic and stacking, both of which are strong in isolation and poorly differentiated between RNA sites.

**Cations and water are part of the site.** Mg²⁺ ions are structural components of most folded RNAs, and ordered water mediates many base contacts. A docking calculation that treats the RNA as a rigid solute in implicit solvent omits two of the three participants.

**Structural data is sparse.** Of 230,083 PDB structures as of January 2025, 8,331 contain RNA — about 3.6%. The HARIBOSS curation of RNA–small-molecule complexes contains 862 entries, 650 from crystallography. Compare the ~10⁵ protein–ligand complexes available for training and benchmarking affinity models. Every data-hungry method in Track C is operating here on three orders of magnitude less data.

**Selectivity is against the whole transcriptome.** A ligand recognizing a three-base-pair bulge recognizes every such bulge in every transcript. The review above states plainly that even approved RNA-targeting drugs "interact pervasively with the human transcriptome", which may contribute to side effects, and that target engagement studies predominantly examine proteins and overlook RNA-mediated mechanisms — so the off-target footprint is largely unmeasured rather than measured and found acceptable.

## Pocket definition in RNA

What counts as a pocket in RNA is structurally different from a protein cavity. The recurring motifs that bind small molecules:

- **Internal loops and bulges.** Non-canonical base pairs create widened grooves and expose base edges. The targets of most designed RNA binders.
- **Three-way and four-way junctions.** Coaxially stacked helices meeting at a junction form clefts with defined geometry.
- **Riboswitch aptamers.** The one RNA class evolved to bind small molecules, with genuine enclosed pockets. Riboswitches are the proof that RNA can form drug-like sites and the reason the field believes the general problem is solvable.
- **Triple helices and G-quadruplexes.** Well-defined stacking surfaces, frequently targeted, with the recurring problem that ligands for them are planar polycyclic cations with poor selectivity and poor physicochemistry.
- **Repeat expansions.** r(CUG)ⁿ, r(CAG)ⁿ, r(GGGGCC)ⁿ form stable hairpins with repeating non-canonical pairs. Attractive because the repeat is a disease-specific sequence; difficult because the binding unit repeats, so a ligand binds multivalently and non-selectively against the normal-length allele.

Computational pocket detection on RNA uses adapted versions of the protein tools (fpocket with RNA-tuned parameters, Rsite, RNAsite, and learned predictors trained on HARIBOSS), with the important difference that the prediction must be made over an ensemble. Single-structure pocket detection on an RNA reports the pockets of one conformer.

```python
"""Ensemble pocket detection on an RNA target.
Sample conformers (MD or a generative ensemble model), detect cavities per
frame, and report persistence. A pocket present in 5% of frames is a
conformational-selection problem, not a binding site."""
import numpy as np
import MDAnalysis as mda
from collections import Counter

def pocket_persistence(topology, trajectory, pocket_detector,
                       residue_overlap=0.5):
    u = mda.Universe(topology, trajectory)
    frame_pockets = []
    for ts in u.trajectory:
        rna = u.select_atoms("nucleic")
        frame_pockets.append(pocket_detector(rna.positions, rna.resids))

    # Cluster pockets across frames by residue-set overlap
    clusters = []
    for frame_idx, pockets in enumerate(frame_pockets):
        for p in pockets:
            rs = set(p["resids"])
            for c in clusters:
                inter = len(rs & c["resids"])
                if inter / max(len(rs | c["resids"]), 1) >= residue_overlap:
                    c["frames"].add(frame_idx)
                    c["resids"] |= rs
                    c["volumes"].append(p["volume"])
                    break
            else:
                clusters.append({"resids": rs, "frames": {frame_idx},
                                 "volumes": [p["volume"]]})

    n = len(u.trajectory)
    RT = 0.593  # kcal/mol at 298 K
    out = []
    for c in clusters:
        p_open = len(c["frames"]) / n
        out.append({
            "resids": sorted(c["resids"]),
            "p_open": p_open,
            "mean_volume": float(np.mean(c["volumes"])),
            "conformational_penalty_kcal": float(-RT * np.log(max(p_open, 1e-6))),
        })
    return sorted(out, key=lambda d: -d["p_open"])
```

The `conformational_penalty_kcal` column is the decision-relevant output: a pocket open 2% of the time costs 2.3 kcal/mol — about 1.7 log units of affinity — before any favourable interaction is counted.

## Docking and scoring performance

Benchmarked on 173 RNA–small-molecule structures, rDock achieved a 48% top-pose success rate (63% within the top five). AutoDock Vina reached about 27% without a prior ligand-bound structure. Affinity correlation is worse: PLANTS gave the best of the methods tested at Pearson $R_p = -0.461$, which the review characterizes as low. Learned pose predictors do better on geometry — RNAPosers identified poses within 2.5 Å with about 80% accuracy — without resolving the affinity problem.

Read against protein–ligand docking, where top-pose success rates of 60–80% and affinity correlations around 0.5–0.6 are routine, and where the real work is done by FEP rather than by docking scores anyway: RNA docking is roughly where protein docking was two decades ago, with a far smaller dataset to improve on.

Two technical pitfalls that generate a disproportionate share of false results:

**Protonation and tautomer states.** Many RNA ligands are polyamines, aminoglycosides or planar heterocycles with multiple ionizable centres. An incorrect protonation assignment changes the electrostatic complementarity entirely. Branaplam, for instance, has multiple tautomers and high rotational freedom, which may permit several binding conformations — a property that defeats single-state docking.

**Metal and water placement.** Mg²⁺ positions must be either taken from the structure or sampled; placing them wrong moves the electrostatic landscape by kilocalories.

## Screening artefacts

RNA screening has its own characteristic false positives, and the evidentiary bar in this field has been repeatedly cleared too low:

- **Electrostatic non-specificity.** Polycationic compounds bind any polyanion. A screen without a counter-screen against an unrelated RNA of similar size reports polycation binding.
- **Intercalation and groove binding.** Planar polycyclic compounds bind duplex regions generically. The relevant control is an RNA with the same duplex content and a different loop.
- **Weak affinities.** Fragment-based RNA hits bind at high micromolar to millimolar, and the review notes that weak transient binding is often missed by assays while the assays that do detect it are buffer-sensitive.
- **DEL false positives** and immobilization constraints in small-molecule microarrays, both named in the review as specific liabilities of the screening platforms applied to RNA.
- **Target engagement is rarely demonstrated in cells.** The central weakness. A compound that binds an RNA in vitro and produces a phenotype in cells has not been shown to produce that phenotype by binding that RNA. Chem-CLIP and related RNA-targeted chemoproteomic approaches (small-molecule–RNA crosslinking followed by sequencing) are the right experiment, and are run in a minority of published campaigns.

A reported hit rate of 9% — 28 hits from an RNA-focused library screened against r(CUG)ᵉˣᵖ — is typical of the field's primary screens and should be read with the above in mind.

## Risdiplam: what the one success actually is

Risdiplam does not inhibit an RNA. It binds a pre-mRNA 5′ splice site and *stabilizes* a weak interaction between that splice site and the U1 snRNP, promoting inclusion of SMN2 exon 7 and raising full-length SMN protein. Mechanistically it is closer to a molecular glue (Ch. 395) acting at an RNA–protein interface than to an occupancy-based RNA inhibitor, and recent work implicates the U1 snRNP protein U1C and helix H of U1 snRNA as required for splicing-modulator function.

Branaplam acts on the same splice site by a related but distinct mechanism, and the comparison illuminates the selectivity problem. Risdiplam's specificity appears to derive from a single recognition motif (ANGA/GUHDNN). Branaplam recognizes 5′ splice sites through two modes — a risdiplam-like motif and a "hyper-activation" motif (NAGA/GUNNNN) — giving broader and less selective targeting, which is why it was repurposed as an *HTT*-lowering agent (the huntingtin transcript contains a susceptible pseudoexon splice site) and why its development was discontinued on peripheral neuropathy.

Three generalizable lessons:

1. **The successful mechanism was interface stabilization, not blockade.** Promoting an existing weak RNA–protein interaction asks less of the ligand than creating an enclosed binding site, and the splice site provides the sequence specificity that the ligand alone could not.
2. **Specificity came from a sequence motif plus a protein partner**, not from an RNA tertiary pocket. The ligand reads a short sequence at a defined structural context, which is a much more tractable recognition problem.
3. **Selectivity determines the therapeutic window, and the mechanism that broadens target scope also broadens off-target scope.** Branaplam's two recognition modes gave it a second indication and the toxicity that ended it.

The honest statement of the field's position: RNA-targeting small molecules have one approval, in a mechanism that is splice-site modulation rather than general RNA binding, and the general problem — selective, high-affinity engagement of a specified RNA structure in cells, demonstrated by direct target engagement — has not yet been solved for any second target. Claims to the contrary in the literature should be checked against whether a cellular target-engagement experiment was performed.
