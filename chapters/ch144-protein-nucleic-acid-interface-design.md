# Chapter 144 - Protein–Nucleic Acid Interface Design

- [Why this interface is harder](#why-this-interface-is-harder)
- [Designed sequence-specific DNA-binding proteins](#designed-sequence-specific-dna-binding-proteins)
- [Natural modular systems as the comparison](#natural-modular-systems-as-the-comparison)
- [RNA-binding protein design](#rna-binding-protein-design)
- [Evaluating a designed interface](#evaluating-a-designed-interface)

## Why this interface is harder

A protein-protein interface is two irregular surfaces to be made complementary. A sequence-specific protein-DNA interface is a different problem: B-DNA presents an approximately uniform exterior whose only sequence-dependent variation is the hydrogen-bond donor/acceptor pattern at the floor of the major groove, plus subtle shape variation — minor-groove width, roll, propeller twist — that is sequence-dependent but weakly so.

Specificity therefore has to come from a small set of direct contacts. The canonical readout is bidentate: an arginine guanidinium donating two hydrogen bonds to a guanine's O6 and N7, or an asparagine or glutamine reading an adenine's N6 and N7. Each such contact reads one base pair and contributes modestly to affinity, so recognising $n$ base pairs requires $n$ correctly-positioned contacts with sub-angstrom geometry, and a single misplaced side chain costs a base pair of specificity rather than a fraction of the binding energy.

Affinity and specificity also come from different sources: most of the affinity is electrostatic attraction to the phosphate backbone, which is sequence-independent, so a designed protein can bind DNA tightly and read nothing. Measuring specificity separately from affinity is not optional in this field.

## Designed sequence-specific DNA-binding proteins

The reference result (*Nat. Struct. Mol. Biol.* 2025, s41594-025-01669-4) designs small, sequence-specific DNA-binding proteins of about 50-65 residues — deliberately small, because the stated goal is readily deliverable DNA-binding domains for gene regulation and editing (Ch. 427, Ch. 429).

**Method.** A library of ~26,000 small (<65 aa) helix-turn-helix scaffolds was assembled from metagenomic sequences with structures predicted by AlphaFold2. RIFdock, extended to protein-DNA interactions, docked these scaffolds onto target DNA so that side chains could contact major-groove bases while main-chain groups hydrogen-bonded to phosphates. Interfaces were designed with Rosetta or with LigandMPNN, whose DNA-atom context raises median sequence recovery near nucleotides from ~34% to 50.5% (Ch. 132), and loops were resampled by motif grafting and RoseTTAFold inpainting. DNA was modelled as ideal B-DNA of the target sequence, or taken from cocrystal structures. RFdiffusion was not used for the primary design — it built the linkers, homodimers and heterodimers that position multiple binding modules along DNA.

Harvesting natural HTH scaffolds rather than generating backbones de novo is the notable choice, and it reflects the geometry problem: the spatial relationship between a recognition helix and the major groove is tightly constrained, natural HTH domains already satisfy it, and docking a library of them is a better-posed search than generating a backbone that happens to present a helix at the right angle.

**Specificity by design.** Three principles were favoured: preorganised interface side chains (paying the conformational entropy in folding rather than in binding, the same argument as the p53-helix result in Ch. 142), hydrogen bonds to the phosphate backbone for affinity, and bidentate base contacts for readout.

**Measurement.** Specificity was assayed three ways, and the combination is the model for this kind of work: yeast-display competition against all single base substitutions of the target site; universal protein-binding microarrays covering all 7-mers, which give an unbiased specificity landscape rather than a test of the designer's hypothesis; and all-by-all orthogonality matrices across 13 DNA targets, which test cross-reactivity between designs.

**Yields.** Roughly 33,000 designs in the first two sets and 100,000 more in a third set against 11 B-DNA targets; 97 enriched by sorting; 44 bound their target in clonal yeast display; 14 showed specificity closely matching their models, covering five unique DNA sequences. Purified designs bound at ~30-500 nM by biolayer interferometry.

The funnel is the result worth internalising: $10^5$ designs to 14 with model-matching specificity. Protein-DNA interface design has a success rate orders of magnitude below protein-protein binder design (Ch. 142), for the geometric reasons above.

**Optimisation.** An engineered variant, DBP 35opt (R33N, K18V, P42Q), reached ~150 pM in yeast display and extended its specificity from three to seven base-pair positions. Three mutations more than doubled the number of bases read — consistent with specificity being carried by a small number of individually decisive contacts, so a single additional correct contact is a large fractional gain.

**Structure.** The cocrystal of DBP 48 with DNA at 2.34 Å (PDB 8TAC) matches the design model at 0.64 Å C$\alpha$ RMSD for the binder and 1.907 Å all-atom for the complex. Two predicted contacts differed: D43 makes a water-mediated hydrogen bond rather than the designed direct one. Water-mediated recognition is pervasive in natural protein-DNA complexes and is absent from the design models, which is a systematic blind spot rather than an isolated error — ordered water at an interface is not represented by any current design method.

**Function.** In *E. coli*, single DBPs did not repress transcription; designed homodimers and heterodimers (18 of 192 de novo designs) gave more than 2-fold repression, up to 20-fold for cognate targets. In HEK293T, DBPs fused to GCN4 and VP64 activation domains gave 3-5-fold activation for four designs as measured by ENGRAM.

That single domains do not repress while dimers do is mechanistically informative. A 50-65-residue domain reading 3-7 base pairs binds too weakly and too non-specifically to occlude a promoter against the competition of genomic DNA; two modules joined by a designed linker multiply specificity and affinity. Modular composition, rather than single-domain improvement, is the route to usable specificity — which is how zinc-finger and TALE arrays reached usable specificity too, with the caveat that their modules are not independent of each other (Ch. 220).

## Natural modular systems as the comparison

**Zinc fingers** recognise 3 bp each through a $\beta\beta\alpha$ fold with a structural zinc, and arrays of 3-6 fingers recognise 9-18 bp. Context dependence between adjacent fingers is the long-standing difficulty: a finger's specificity depends on its neighbours, so arrays cannot be composed from independently characterised modules without empirical selection.

**TALEs** solved the composition problem with a one-repeat-one-base code set by two variable residues per 34-residue repeat, making arrays genuinely modular at the cost of ~34 residues per base — a 20 bp target needs ~680 residues, which is large for viral delivery.

**CRISPR effectors** recognise DNA by RNA base pairing rather than by protein-DNA contacts, which is why they displaced both: reprogramming requires changing an RNA, not redesigning a protein.

Designed compact DBPs are therefore competing in a solved-by-other-means space, and their argument is size and deliverability — 50-65 residues against ~680 for a TALE array or ~1,400 for SpCas9 — plus the absence of a PAM requirement and of the immunogenicity of bacterial nucleases. Whether 3-7 base pairs of readout per domain can be composed into genome-unique specificity is the open question; a human genome needs ~16 bp for uniqueness.

## RNA-binding protein design

Designing proteins that bind specific RNA sequences is harder still. RNA structure rather than sequence is often the recognition determinant, structures are poorly predicted (Ch. 123), RNA is conformationally heterogeneous, and the structural training data are sparse. All-atom co-folding models improve most on RNA and protein-DNA complexes (Boltz-2, bioRxiv 2025.06.14.659707; Ch. 130), and RFdiffusion3's explicit all-atom representation handles nucleic acids directly (Ch. 138), but no campaign comparable to the DNA-binding work above has been reported.

## Evaluating a designed interface

```python
import numpy as np
from collections import defaultdict

# Bidentate major-groove readout: the contacts that carry specificity.
READOUT = {("ARG", "G"): [("NH1", "O6"), ("NH2", "N7")],
           ("ASN", "A"): [("ND2", "N7"), ("OD1", "N6")],
           ("GLN", "A"): [("NE2", "N7"), ("OE1", "N6")],
           ("GLU", "C"): [("OE1", "N4")],
           ("LYS", "G"): [("NZ", "O6")]}

def readout_contacts(prot_atoms, dna_atoms, max_d=3.4):
    """Count satisfied bidentate base contacts per DNA position.
    prot_atoms: [(resname, resid, atomname, xyz)]. dna_atoms: [(base, pos, atom, xyz)].
    A position read by two hydrogen bonds is specific; one is ambiguous."""
    per_pos = defaultdict(list)
    for rn, ri, an, px in prot_atoms:
        for base, pos, dan, dx in dna_atoms:
            pair = READOUT.get((rn, base))
            if not pair or (an, dan) not in pair:
                continue
            if np.linalg.norm(np.asarray(px) - np.asarray(dx)) <= max_d:
                per_pos[pos].append((ri, rn, an, dan))
    return {p: {"contacts": c, "bidentate": len(c) >= 2} for p, c in per_pos.items()}

def specificity_from_pbm(pbm_scores: dict[str, float], motif: str):
    """Z-score of k-mers containing the designed motif against the full k-mer set.
    A uPBM gives an unbiased specificity landscape; single-substitution competition
    only tests the designer's own hypothesis."""
    vals = np.array(list(pbm_scores.values()))
    hit = np.array([v for k, v in pbm_scores.items() if motif in k])
    if hit.size == 0:
        return {"n_motif_kmers": 0}
    return {"n_motif_kmers": int(hit.size),
            "z": float((hit.mean() - vals.mean()) / (vals.std() + 1e-9)),
            "motif_rank_frac": float((vals > hit.max()).mean())}
```

`motif_rank_frac` is the number to report: the fraction of all $k$-mers scoring higher than the best motif-containing $k$-mer. A design whose designed site is not in the top percentile of an unbiased binding microarray is not specific, whatever its competition assay against single substitutions shows.
