# Chapter 142 - Binder Design

- [The problem and its specification](#the-problem-and-its-specification)
- [Diffusion-based binder design](#diffusion-based-binder-design)
- [Hallucination through a structure predictor: BindCraft](#hallucination-through-a-structure-predictor-bindcraft)
- [Universal binder design: BoltzGen](#universal-binder-design-boltzgen)
- [Affinity maturation in silico](#affinity-maturation-in-silico)
- [Closed-loop campaigns](#closed-loop-campaigns)
- [What is and is not solved](#what-is-and-is-not-solved)

## The problem and its specification

Design a protein that binds a specified surface of a specified target with high affinity and specificity. Unlike enzyme design, no chemistry is required — only molecular recognition — and the functional threshold is lower, which is why binder design has the highest wet-lab success rates in the field.

The specification is a target structure plus a site. Site specification takes three forms in current practice: **hotspot residues**, a short list of target residues the binder must contact, which is RFdiffusion's conditioning; **epitope patches**, a contiguous surface region; and **no specification**, leaving the model to find its own site, which BoltzGen demonstrates is now viable.

Hotspot selection is a modelling decision made by a human and it dominates outcomes. A hotspot set on a flat, polar, solvent-exposed surface yields few binders; one on a hydrophobic groove or a protruding loop yields many. Choosing hotspots at a functionally meaningful site — a ligand-binding pocket, a receptor interface — is what makes a binder an inhibitor rather than merely a binder.

## Diffusion-based binder design

RFdiffusion fine-tuned on complexes and conditioned on hotspots produced binders to influenza HA, IL-7R$\alpha$, PD-L1, insulin receptor and TrkA at 95 designs per target, with a 19% overall experimental success rate by single-point BLI at 10 µM, binders found for all five targets, nanomolar affinities without optimisation (~30 nM for HA and IL-7R$\alpha$), and a 2.9 Å cryo-EM structure of the top HA binder (28 nM) matching the design at 0.6 Å RMSD over the binder (Ch. 137). This was roughly two orders of magnitude above the preceding Rosetta-based pipeline.

The p53-MDM2 result from the same work illustrates the easier sub-problem: scaffolding a *known* binding element. The native p53 peptide binds MDM2 at ~600 nM; designs presenting the same helix on a rigid scaffold bound at 0.5-0.7 nM, with 55 of 96 designs binding at 10 µM. Pre-organising a known epitope removes the conformational entropy penalty the free peptide pays, and it requires no recognition to be designed. Where a binding element is known, scaffolding it is both easier and more effective than de novo interface design.

## Hallucination through a structure predictor: BindCraft

BindCraft (Pacesa et al., *Nature* 2025, bioRxiv 2024.09.30.615802) takes the other route. Instead of a generative model trained on complexes, it backpropagates through AlphaFold2-multimer (all five weight sets) to optimise a binder sequence directly, with losses on AF2 confidence, intra- and intermolecular contacts, helical content and radius of gyration. A negative-helicity loss option reduces purely helical designs and can produce $\beta$-sheet binders at lower in-silico success. The complex is re-predicted at every iteration, so target and binder both move — unlike fixed-backbone diffusion conditioning, which holds the target rigid. MPNN_sol then redesigns the binder's core and surface while preserving the interface, improving expression, and designs are re-predicted with AF2 monomer and filtered on AF2 confidence plus Rosetta physics scores.

Reported experimental results across 12 targets:

| Target | Tested | Confirmed | Best affinity |
|---|---|---|---|
| PD-1 | 53 | 13 | $K_d$ < 1 nM (bivalent Fc fusion) |
| PD-L1 | 9 | 7 | 615 nM |
| IFNAR2 | 9 | 3 | 260 nM (SPR) |
| CD45 | 16 | 4 | 14.7 nM |
| CLDN1 (soluble analogues) | 7 | 6 | nanomolar |
| BBF-14 (de novo $\beta$-barrel) | 11 | 6 | 20.9 nM |
| SAS-6 (*C. reinhardtii*) | 9 | - | 5.7 µM monomer |
| Der f7 (dust mite allergen) | 10 | 4 | 12.8 nM |
| Der f21 | 7 | 4 | 793 nM |
| Bet v1 (birch allergen) | 7 | 2 | 120 nM |
| SpCas9 REC1 domain | 6 | 6 | ~300 nM |
| CbAgo (Argonaute) | 12 | 2 inhibitory | 5 nM (BLI) |

Average success rate 46.3% across the 12 targets, range 10-100%, with most affinities nanomolar. Functional consequences were demonstrated beyond binding: CLDN1 binders blocked *C. perfringens* enterotoxin cytotoxicity; a Bet v1 binder blocked IgE binding in patient sera by up to 50% in two of three donors; SpCas9 REC1 binders reduced genome editing in cells; a CbAgo binder occupied the guide DNA channel and inhibited cleavage; designed binders re-targeted AAV vectors to HER2 and PD-L1. A crystal structure of a BBF-14 binder matched the design at 1.7 Å backbone RMSD.

The authors' own caveats are the important part: current in-silico metrics do not predict affinity well, and AF2 monomer filtering may miss true binders. The 46.3% figure is a *binding* success rate at the tested concentration, and the affinity range spans three orders of magnitude within it, so a high hit rate does not imply useful affinity. The Cas9 and Argonaute results are directly relevant to this book — a designed binder that inhibits a nuclease is a genome-editing control element (Ch. 198).

## Universal binder design: BoltzGen

BoltzGen (bioRxiv 2025.11.20.689494) is an all-atom generative model unifying design and structure prediction in one network, which also reaches state-of-the-art folding performance. Each designed residue is represented with 14 atoms, with auxiliary-atom geometry encoding amino-acid identity, so residue identity and all-atom structure are generated together in a continuous representation. A design specification language sets binding-site labels, structural constraints, secondary structure and covalent bonds.

Target modalities span nanobodies, mini-proteins, disulfide-bonded peptides, disordered protein regions and small molecules. Per-design times for a 200-residue case: ~6 s design, ~1 s inverse folding, ~36 s refolding, ~17 s affinity prediction, ~2 s analysis — the post-generation pipeline (redesign, refolding, affinity prediction, analysis, ranking, filtering, diversity selection) dominating cost.

**Experimental validation** spans eight campaigns across 26 targets. The most informative component: ten targets with under 30% sequence identity to any protein observed bound in the PDB (reported identities 1% to 27.9%), with **no binding site specified**; for each, 60,000 nanobodies and 60,000 mini-proteins were generated and the top 15 of each modality advanced to testing. Nanobody screening hits appeared for 6 of 10 targets, several later confirmed as one-to-one binders. A screening hit is not a confirmed binder, and 6 of 10 is target coverage, not a per-design success rate.

The GyrA campaign gives the cleanest statistics: of 1,808 designs in an in-cell growth assay, 352 (19.5%) substantially inhibited growth; under a looser interface-specificity threshold 99 (5.5%), under a stricter one 54 (3.0%); a control library of eGFP fragments inhibited at 0.45%. Because 91% of interface-specific designs dropped out of the population entirely, the authors treat these as lower bounds.

Across 110 targets, designs that refold close to their proposed structures show higher Vendi-score diversity than RFdiffusion and RFdiffusionAA at matched quality, read as evidence the model attends more to the target — a computational proxy, not a binding measurement.

Two things make this a step change. Designing without a specified binding site removes the human hotspot decision, which was both a bottleneck and an unacknowledged source of success-rate variance. And the targets were selected for having no close bound homolog in the PDB, which tests generalisation rather than retrieval — the standing concern of Ch. 122 and Ch. 136.

## Affinity maturation in silico

Once a binder exists, improving it is a local optimisation around a known structure, which is the regime where models work best.

```python
import numpy as np
from itertools import product

AA = "ACDEFGHIKLMNPQRSTVWY"

def interface_positions(coords, chain_ids, cutoff=5.0):
    """Binder residues within cutoff of any target atom: the mutable set."""
    b = np.where(chain_ids == "B")[0]; t = np.where(chain_ids == "A")[0]
    d = np.linalg.norm(coords[b][:, None] - coords[t][None], axis=-1)
    return b[(d < cutoff).any(axis=1)]

def saturation_scan(seq, positions, score_fn, batch=32):
    """Single-mutant scan over interface positions with a structure-aware scorer
    (Boltz-2 affinity, Ch. 130, or a co-folding ipTM). Returns ranked singles."""
    muts = [(p, a) for p in positions for a in AA if a != seq[p]]
    out = []
    for i in range(0, len(muts), batch):
        chunk = muts[i:i + batch]
        seqs = [seq[:p] + a + seq[p + 1:] for p, a in chunk]
        for (p, a), s in zip(chunk, score_fn(seqs)):
            out.append({"pos": int(p), "wt": seq[p], "mut": a, "score": float(s)})
    return sorted(out, key=lambda r: -r["score"])

def combine_top(seq, ranked, k=4, max_combo=3, min_sep=4):
    """Stack top singles into combinatorial variants, excluding pairs that are close
    in space or sequence, where additivity is least likely to hold (Ch. 135)."""
    top = [r for r in ranked[:k * 4]][:k]
    out = []
    for r in range(2, max_combo + 1):
        for combo in product(top, repeat=r):
            pos = [c["pos"] for c in combo]
            if len(set(pos)) < r or min(abs(a - b) for a in pos for b in pos if a != b) < min_sep:
                continue
            s = list(seq)
            for c in combo:
                s[c["pos"]] = c["mut"]
            out.append("".join(s))
    return sorted(set(out))
```

Combining individually-favourable mutations is where this fails, for the reason established in Ch. 135: epistasis is of the same order as the main effects, and interface residues are precisely the ones most likely to interact. The `min_sep` filter is a crude guard; measuring the combinations is the only reliable route, which is what makes affinity maturation a closed-loop problem.

## Closed-loop campaigns

Nanomolar-to-picomolar binders now come from iterating design, measurement and retraining rather than from a single generative pass. One round yields binders in the 10 nM-1 µM range; measuring a few hundred of them gives a target-specific dataset; a fitness model fitted to that data (Ch. 135) proposes the next library; two or three rounds reach picomolar. This is the esmGFP pattern (Ch. 131) and the ProGen pattern (Ch. 140) applied to affinity, and Ch. 462 covers the automation.

The seeding problem for hard targets — polar, solvent-exposed epitopes and small flexible ligands, where surface-complementarity design fails because the surface is hydrated and mobile — is addressed by latent generative search (bioRxiv 10.64898/2026.09.12.751118) and by reusable molecular-surface seed platforms (BindSeed, arXiv:2612.31412). For these targets the limitation is not the generator but the premise that a rigid complementary surface exists to design against.

## What is and is not solved

Binding to a structured, hydrophobic-patched epitope of a folded target with a known structure is approaching routine: tens of designs, 20-50% hit rates, nanomolar affinities, no site specification strictly required. What remains hard: affinity better than ~1 nM without iteration; specificity against homologs, which is almost never measured in these papers and is what determines whether a binder is usable therapeutically; polar and flat epitopes; disordered targets; membrane proteins in their native lipid environment; and the step from binding to function, where the Bet v1, CLDN1 and Cas9 results above are the useful precedents precisely because they measured a functional consequence rather than a $K_d$.
