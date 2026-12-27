# Chapter 427 - Epigenome Editing

- [The effector catalogue](#the-effector-catalogue)
- [Durability, which is the design question](#durability-which-is-the-design-question)
- [Design and modelling](#design-and-modelling)
- [Design pipeline](#design-pipeline)
- [Where this modality is going](#where-this-modality-is-going)

Epigenome editors change transcription without changing sequence. A catalytically dead Cas9 (dCas9, D10A+H840A) carries an effector to a target locus; the effector either sterically blocks the transcriptional machinery, recruits it, or writes a covalent chromatin mark. The genome is unaltered, which removes genotoxicity from the risk profile and replaces it with a different question: how long does the change last, and what else did it change.

## The effector catalogue

**CRISPRi.** dCas9 alone sterically blocks transcription when targeted to the promoter or the first ~100 bp of the gene body; fusing the KRAB domain of ZNF10 recruits KAP1 and the SETDB1/HP1 machinery, depositing H3K9me3 and producing much stronger and more reliable repression. The ZIM3-KRAB domain outperforms ZNF10-KRAB in systematic comparisons and is the current default. Targeting is sharply position-dependent: the effective window is roughly −50 to +300 relative to the TSS, which makes accurate TSS annotation the dominant source of CRISPRi design failure.

**CRISPRa.** VP64 (four tandem VP16 domains) is the minimal activator; the strong systems are multi-component — SAM (dCas9-VP64 plus an MS2-aptamer-modified sgRNA recruiting p65-HSF1), SunTag (a GCN4 peptide array recruiting multiple scFv-VP64), and VPR (VP64-p65-Rta fused in tandem). Effective targeting windows sit upstream of the TSS, roughly −400 to −50, and activation magnitude is inversely related to basal expression: silent genes can be induced by orders of magnitude, already-expressed genes barely at all.

**Targeted DNA methylation.** dCas9-DNMT3A, usually as the DNMT3A-DNMT3L fusion that is catalytically more active, writes 5mC at CpGs near the target. Demethylation uses dCas9-TET1. Methylation is the modality with genuine heritability potential, because 5mC is copied by DNMT1 through replication — which is also why it carries the largest off-target risk of the family.

**Histone modifiers.** dCas9-p300 (acetyltransferase core) deposits H3K27ac and activates from enhancers as well as promoters, which VP64 does poorly; dCas9-LSD1 removes H3K4me1/2 and is used to interrogate enhancers by decommissioning them.

**Combination silencers.** CRISPRoff fuses a KRAB domain with DNMT3A/3L and a DNMT3L recruitment module in one transient construct; a single transient delivery produces silencing maintained through hundreds of cell divisions and through differentiation, reversible by dCas9-TET1 (CRISPRon). This is the clearest demonstration that a transient epigenetic edit can be made durable by design rather than by continuous expression.

## Durability, which is the design question

The useful partition is by maintenance mechanism, not by effector.

*Not maintained.* VP64-, p65- and bare-dCas9-mediated effects decay with effector concentration. Removing the editor restores the original state within days. This is the right modality for interrogation and the wrong one for therapy.

*Maintained by a self-reinforcing mark.* H3K9me3 recruits HP1, which recruits SETDB1, which deposits more H3K9me3; 5mC recruits MBD proteins and DNMT1 copies it at replication. Both loops can hold a silenced state after the editor is gone. Whether they do is locus-dependent and in practice bimodal: a given target either locks or reverts, with little in between, and which it does correlates with CpG island density and the pre-existing chromatin state.

*Actively reversed.* Loci under strong activating regulation — housekeeping promoters, loci bound by pioneer factors — revert regardless of mark deposition.

Durability is therefore a prediction target in its own right, distinct from the magnitude of the immediate effect, and it is the one with the least training data. The measurement requires a time course after editor withdrawal, over weeks, which few screens perform.

## Design and modelling

Three prediction tasks, in order of how well they are solved.

**Guide efficacy within the window.** Given a TSS and a modality, which guides repress or activate. This is the best-served task: large CRISPRi/a screens (the Weissman hCRISPRi-v2 and hCRISPRa-v2 libraries, and successors) provide tens of thousands of measured guides, and the predictive features are position relative to TSS, nucleosome occupancy, local accessibility, and the same sequence features that govern Cas9 binding (Ch. 418). CRISPRi guide efficacy is predicted well by position plus accessibility; sequence adds less than it does for cleavage, because binding rather than cleavage is required and the conformational checkpoint is absent.

```python
import numpy as np, jax.numpy as jnp, flax.linen as nn

class CRISPRiEfficacy(nn.Module):
    """Position-aware repression predictor: TSS offset + accessibility + sequence."""
    @nn.compact
    def __call__(self, seq, tss_offset, atac, nucleosome):
        # seq: (B, 30, 4); tss_offset: (B,) signed bp; atac/nucleosome: (B,) signal
        h = seq
        for w, k in ((48, 3), (48, 7)):
            h = nn.relu(nn.Conv(w, (k,), padding="SAME")(h))
        h = h.mean(axis=1)
        # Offset enters through a smooth basis: the window is unimodal, not linear.
        centres = jnp.linspace(-200.0, 400.0, 13)
        rbf = jnp.exp(-((tss_offset[:, None] - centres) ** 2) / (2 * 60.0 ** 2))
        x = jnp.concatenate([h, rbf, atac[:, None], nucleosome[:, None]], axis=-1)
        x = nn.relu(nn.Dense(128)(x))
        return nn.Dense(1)(x).squeeze(-1)        # predicted log2 fold-change
```

The radial basis over TSS offset is the detail that matters: a linear or one-hot offset term fails because the response is a unimodal window whose shape differs between CRISPRi and CRISPRa.

**Off-target transcriptional effects.** Two channels. Guide-dependent: dCas9 binds mismatched protospacers more permissively than nuclease Cas9 cleaves them, since no cleavage checkpoint filters the R-loop, so cleavage-trained off-target models under-predict here. Guide-independent: an overexpressed DNMT3A or p300 methylates or acetylates genome-wide at a low rate, and a KRAB domain titrates endogenous KAP1 away from its normal targets. The second channel is dose-dependent and invisible to sequence models; it is measured by RNA-seq and whole-genome bisulfite sequencing of the editor-only control, which is the control most published epigenome-editing work omits.

**Durability.** Predicting whether a silenced locus stays silenced after editor withdrawal. Features that correlate: CpG island presence and density, baseline H3K9me3 and H3K27me3, baseline expression level, and replication timing. Data are sparse enough that this remains descriptive rather than predictive.

## Design pipeline

```python
def design_crispri(tss: int, strand: int, genome, atac_track,
                   window=(-50, 300), n=5):
    """Enumerate and rank CRISPRi guides in the effective window around a TSS."""
    lo, hi = window
    cands = []
    for off in range(lo, hi):
        pos = tss + off * strand
        for g, ps in genome.pam_sites(pos, pam="NGG", window=1):
            if "TTTT" in g:
                continue
            n_near = genome.count_sites(g, max_mm=2)        # free specificity filter
            if n_near > 3:
                continue
            cands.append({"guide": g, "offset": off,
                          "atac": atac_track.mean(pos - 100, pos + 100),
                          "n_near": n_near})
    # Rank by a fitted efficacy model; keep guides spread across the window
    # so a position-annotation error does not disable the whole set.
    ranked = sorted(cands, key=lambda c: -predict_efficacy(c))
    chosen, used = [], []
    for c in ranked:
        if all(abs(c["offset"] - u) > 40 for u in used):
            chosen.append(c); used.append(c["offset"])
        if len(chosen) == n:
            break
    return chosen
```

Spreading guides across the window is deliberate: TSS annotations are wrong often enough — alternative promoters, misannotated 5′ ends — that a set of guides clustered at one predicted-optimal position fails together when the annotation is wrong. Diversity here is insurance against a known annotation error rate, not an optimization heuristic.

## Where this modality is going

Two directions carry most of the current effort. The first is designing effectors rather than picking them: protein-language-model-guided search over KRAB-family and DNMT variants for stronger, more compact or more locus-selective silencing, which is a protein-design problem (Track B) wearing an epigenetics label. The second is delivery, where epigenome editors face a harder constraint than nucleases: the effector fusions are large (dCas9 alone is 4.1 kb of coding sequence, and CRISPRoff-class fusions considerably more), so single-AAV packaging is impossible without compact orthologs, and the modality's durability advantage only pays off if a transient delivery suffices (Ch. 430, Ch. 434).

The honest comparison with nuclease editing: epigenome editing avoids genotoxicity and is reversible, which is an advantage for indications where reversibility is wanted and a liability where permanence is the point. Its efficacy data in primary cells and *in vivo* are thinner than for base and prime editing, its guide-independent off-target channel is less characterized, and its durability is locus-dependent in a way that is not yet predictable. For interrogation — functional screens over regulatory elements — it is the method of choice and is used at scale (Ch. 440).
