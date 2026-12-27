# Chapter 434 - Non-Viral and Protein Delivery

- [Virus-like particles for ribonucleoprotein delivery](#virus-like-particles-for-ribonucleoprotein-delivery)
- [Engineered delivery peptides](#engineered-delivery-peptides)
- [Direct ribonucleoprotein delivery](#direct-ribonucleoprotein-delivery)
- [Protein-engineered nanocages](#protein-engineered-nanocages)
- [Choosing a modality](#choosing-a-modality)

AAV and LNP cover most clinical delivery, and both have structural limits: AAV's cargo ceiling and single-dose immunity, LNP's hepatic default and surfactant toxicity. The approaches in this chapter address one or both, and share a property that makes them computationally interesting — the delivery vehicle is itself a designed protein or peptide, so protein-design methods (Track B) apply directly rather than by analogy.

## Virus-like particles for ribonucleoprotein delivery

A VLP packages protein instead of nucleic acid. The engineered-virus-like-particle (eVLP) designs built on retroviral Gag deliver base and prime editor ribonucleoproteins: Gag-editor fusions separated by a protease cleavage site are packaged into budding particles along with the guide RNA, the viral protease liberates the editor inside the particle, and fusion with the target cell releases active RNP into the cytosol. Pseudotyping with VSV-G or an engineered envelope sets tropism, and that envelope is independently engineerable.

Why this matters: the editor is delivered as protein with a half-life of hours rather than as a transcription unit expressed for months. Editing happens once; guide-independent deamination (Ch. 425), sustained immunogenic presentation, and off-target exposure all scale with duration, so a transient delivery of the same editor is a strictly better safety profile at equal on-target efficiency. Reported eVLP editing efficiencies *in vivo* reach useful levels in liver and retina, and the engineering history is instructive: the first-generation constructs were poor, and successive versions fixed packaging stoichiometry, protease site accessibility, and nuclear localization — all of which are protein-engineering problems rather than delivery-biology problems.

```python
def evlp_cargo_budget(editor_aa: int, gag_aa: int = 536, max_fusion_aa: int = 2600):
    """Whether an editor fits a Gag fusion without disrupting particle assembly.

    Gag polyprotein tolerates a fusion partner up to roughly the size of Gag
    itself before assembly efficiency falls sharply; beyond that, split
    architectures or aptamer-mediated recruitment are required.
    """
    total = gag_aa + editor_aa
    return {
        "total_aa": total,
        "direct_fusion_feasible": total <= max_fusion_aa,
        "strategy": "Gag-editor fusion" if total <= max_fusion_aa
                    else "aptamer recruitment (MS2/PP7) or split editor",
    }
```

## Engineered delivery peptides

Cell-penetrating peptides (TAT, penetratin, poly-arginine) enter cells but are trapped in endosomes, so the useful class is endosomolytic peptides: amphipathic sequences that insert into and destabilize membranes at endosomal pH. The design objective — pH-dependent membrane activity with low activity at pH 7.4 — is a well-posed sequence-design problem, and the measurable properties (helicity, hydrophobic moment, pH-dependent charge) are computable from sequence.

```python
import numpy as np

KD = {"A":1.8,"R":-4.5,"N":-3.5,"D":-3.5,"C":2.5,"Q":-3.5,"E":-3.5,"G":-0.4,
      "H":-3.2,"I":4.5,"L":3.8,"K":-3.9,"M":1.9,"F":2.8,"P":-1.6,"S":-0.8,
      "T":-0.7,"W":-0.9,"Y":-1.3,"V":4.2}
PKA = {"D":3.9,"E":4.3,"H":6.0,"C":8.3,"Y":10.1,"K":10.5,"R":12.5}

def hydrophobic_moment(seq: str, angle_deg: float = 100.0) -> float:
    """Eisenberg mean hydrophobic moment; 100 deg/residue = alpha-helix."""
    a = np.deg2rad(angle_deg)
    h = np.array([KD.get(c, 0.0) for c in seq])
    i = np.arange(len(seq))
    return float(np.hypot((h * np.sin(a * i)).sum(), (h * np.cos(a * i)).sum()) / len(seq))

def net_charge(seq: str, pH: float) -> float:
    """Henderson-Hasselbalch net charge, used to score pH-switchable peptides."""
    q = 0.0
    for c in seq:
        if c in ("K", "R", "H"):
            q += 1.0 / (1.0 + 10 ** (pH - PKA[c]))
        elif c in ("D", "E"):
            q -= 1.0 / (1.0 + 10 ** (PKA[c] - pH))
    return float(q)

def ph_switch_score(seq: str) -> float:
    """Favour peptides that gain charge and amphipathicity on endosomal acidification."""
    dq = net_charge(seq, 5.5) - net_charge(seq, 7.4)
    return float(dq * hydrophobic_moment(seq))
```

Histidine is the residue that does the work: its side-chain pKa near 6.0 sits between cytosolic and endosomal pH, so histidine-rich amphipathic peptides are near-neutral in circulation and cationic in the endosome. The `ph_switch_score` above is a crude composite, and its value is as a filter over a generated library rather than as a ranker — generation from a protein language model or a helical-peptide generator, filtered on pH switching and predicted haemolysis, then measured.

Targeting peptides are the complementary class: short sequences that bind a tissue-specific receptor and are conjugated to a vector. ML-guided design of peptide-targeted vectors for tissue-specific knockdown of non-coding RNA is one demonstrated application, and the design loop is the same as for capsid peptides — pooled selection, sequence-to-enrichment regression, model-guided next library (Ch. 431).

## Direct ribonucleoprotein delivery

For *ex-vivo* cell therapy, electroporation of pre-assembled Cas9 RNP is the standard and it works: 80-95% editing in primary human T cells and CD34+ HSPCs, with the editor cleared within a day. Chemical modification of the synthetic sgRNA (2′-O-methyl and phosphorothioate at the terminal residues) is required for stability against cellular nucleases and raises efficiency substantially, which is a reminder that the guide is a chemical entity whose properties no sequence-only activity model represents (Ch. 419).

The limits are cell-type specific: electroporation is toxic to some primary cells, it requires cells in suspension, and it does not work *in vivo*. Nucleofection parameter optimization per cell type is a small, cheap design-of-experiments problem that is usually done by grid search over the manufacturer's pulse programmes.

## Protein-engineered nanocages

Self-assembling protein cages — ferritin, encapsulins, computationally designed cages — can package nucleic acid and are fully genetically encoded, so the vehicle's sequence is the design variable. The attraction over viral vectors is immunological: a cage built from a human protein should avoid the pre-existing immunity problem that limits AAV. AI-driven discovery and engineering of human endogenous nanocage proteins for mRNA delivery pursues exactly this, searching the human proteome for assembly-competent cage scaffolds and engineering cargo loading into them.

The engineering problems are concrete and unsolved at the level AAV has reached: loading efficiency (a cage must package cargo rather than exclude it), stability in serum, cell entry (a cage has no fusion machinery, so an endosomolytic module or a targeting-plus-escape design must be added), and endosomal escape again. Each is a protein-design subproblem with a measurable objective, which is why this area is attracting design effort, and none has a demonstrated *in-vivo* efficacy result comparable to LNP or AAV.

## Choosing a modality

The decision is driven by cargo, duration, tissue and dosing, which the modality matrix of Ch. 430 sets out across all four vehicles. Reading it off for the non-viral cases:

- **Transient editor into an accessible cell type, *ex vivo*** → RNP electroporation. Highest efficiency, lowest duration, no vector.
- **Transient editor into liver, *in vivo*** → LNP/mRNA. Redosable, no pre-existing immunity, hepatic by default.
- **Transient editor into a non-liver tissue, *in vivo*** → eVLP with an engineered envelope, or a targeted LNP. Both are at an earlier stage than the two above.
- **Sustained gene addition, any tissue** → AAV, with capsid choice from Ch. 432, accepting single-dose constraint.
- **Cargo above 4.7 kb needing sustained expression** → dual AAV with split intein, lentivirus for integrating applications, or AAV-conjugate approaches that physically couple a large cargo to a targeting vector.

The modality determines which prediction problems matter. A sequence-engineered vehicle — capsid, VLP envelope, peptide, nanocage — is a protein-design task with a pooled assay, which is the regime where machine learning has delivered. A formulated vehicle is a mixed continuous-categorical design-of-experiments task, which is the regime where interpretable regression and active learning deliver (Ch. 455). Neither addresses endosomal escape, which both share and neither measures.
