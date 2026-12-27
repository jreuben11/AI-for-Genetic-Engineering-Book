# Chapter 213 - Cryptic Pockets and Allosteric Sites

- [Simulation-based prediction](#simulation-based-prediction)
  - [CryptoSite](#cryptosite)
  - [The class-imbalance problem](#the-class-imbalance-problem)
- [Learned prediction from a single structure](#learned-prediction-from-a-single-structure)
  - [PocketMiner](#pocketminer)
  - [AE-PocketMiner](#ae-pocketminer)
  - [Generate-then-detect](#generate-then-detect)
- [Benchmarks](#benchmarks)
- [Allosteric-site prediction](#allosteric-site-prediction)
- [Reading a prediction](#reading-a-prediction)

A cryptic pocket is absent from the apo structure and present in the holo structure: the ligand paid for it. The prediction problem is to identify, from the closed structure alone, which surface regions can open. The allosteric-site problem is adjacent but distinct — which pockets, open or cryptic, are coupled to a functional site — and the two are routinely conflated because a method that predicts one is often evaluated on data labelled for the other.

Both matter for engineering because the druggable and the engineerable surface of a protein is larger than its apo structure suggests, and because allosteric control is the mechanism by which a designed switch works (Ch. 198).

## Simulation-based prediction

### CryptoSite

CryptoSite is the reference baseline and remains competitive. It is a support vector machine with a quadratic kernel on 58 residue features, reduced by greedy forward selection to three: an AllosMod-MD pocket score, sequence conservation, and a fragment-docking score (Cimermancic et al., *J. Mol. Biol.* 2016). The training data is 84 cryptic sites across 92 binding pockets and 705 concave patches; the paper's Methods and Results give inconsistent counts of the underlying apo-holo pairs, so cite the table rather than the abstract.

Reported performance: AUC 0.83 on test and cross-validation. At a score threshold of 0.05, TPR 79% and FPR 29% in the text against 73% and 29% in the abstract. At a 33%-sensitivity threshold the method identified 14 of 14 test and 75 of 79 training proteins, a 96% recall at low sensitivity. A simulation-free fast variant reaches AUC 0.74. For context on the geometric baselines, fpocket found about 45% of cryptic-site residues and FTFlex about 80%.

Two failures define the method's boundary. Large rearrangements are missed — 6% sensitivity on a Ca-ATPase site, 0% on an HCV polymerase allosteric site. And runtime is one to two days per protein because the MD step dominates, which rules out proteome-scale use and motivated everything after it.

### The class-imbalance problem

Cryptic-site residues are about 5% of the positive class in CryptoSite's data. Every predictor in this area is therefore in a regime where accuracy and ROC-AUC are both flattering, and precision-recall is the informative curve. The literature's habit of quoting ROC-AUC alone obscures how often a top-ranked prediction is wrong.

## Learned prediction from a single structure

### PocketMiner

PocketMiner replaces the simulation with a graph neural network trained on simulation output (Meller et al., *Nat. Commun.* 2023). The architecture is a geometric vector perceptron GNN — four encoding layers, 30-nearest-neighbour edges, dropout 0.1 — producing a per-residue score; a 3D CNN was tested and performed slightly worse. Training used 37 proteins, 2,400 simulations of at least 40 ns each (at least 96 µs aggregate) and 941,650 labelled residues, with labels from LIGSITE and fpocket pocket-volume changes.

Five-fold simulation cross-validation gives PR-AUC 0.44 ± 0.12 and ROC-AUC 0.83 ± 0.04 (3D CNN: 0.41 ± 0.05 and 0.79 ± 0.02). On a held-out experimental test set of 563 cryptic-pocket against 1,283 non-pocket residues, ROC-AUC is 0.87 — against 0.85 for CryptoSite on the same set, a margin of about 0.02 with no variance reported. The decisive figure is speed: more than 1000× faster than CryptoSite, under one second per prediction, which made the proteome-scale screen possible. Across 10,806 human structures, 29.4% had no ground-state pocket but a predicted cryptic one.

The limitations are stated by the authors and are substantial. PR-AUC 0.44 is modest precision. The 0.7 hotspot threshold was set on 24 positives and 4 negatives. Labels depend on pocket-detector settings and 40 ns observation windows, so a pocket that opens on a slower timescale is labelled negative in training. Evaluation covered only monomeric ordered proteins. Niemann-Pick C2 never opened a pocket in simulation at all.

### AE-PocketMiner

AE-PocketMiner adds a two-head self-attention block to the GVP-GNN — row-normalized attention, residual connection, LayerNorm, feed-forward, sigmoid output — and reads the attention out as a candidate allosteric-coupling signal (bioRxiv 10.64898/2026.05.21.726899). Training expanded from 38 proteins, 131.6 µs and about 0.9M labels to 124 proteins, 346.4 µs and about 2.3M labels, with the 86 added proteins chosen where PocketMiner had mislabelled residues, and labels assigned in two phases, LIGSITE then fpocket druggability.

On CryptoBank — 18,250 proteins, 744,622 apo-holo pairs — recall at threshold 0.5 is 76.0% against PocketMiner's 56.7% on all annotated cryptic residues, and 72.6% against 47.2% on high-confidence sites; Youden-optimal thresholds are 0.64 and 0.53 respectively. Case studies: the CB1 GPCR, where 29 of 30 pocket residues scored above 0.5 and PocketMiner missed two; VP35, 5 of 5 against 1 of 5. Experimental thiol labelling of VP35 open-state populations gave V327A 67.0 ± 1.0%, E262A 28.6 ± 1.9% and wild type 25.2 ± 1.3%.

No ROC-AUC or PR-AUC appears in the main text; those are in the supplement. The documented weaknesses bear on interpretation: only one membrane protein (CH25H) is in training; attention is dominated by sequence-adjacent residues, which had to be excluded before reading it as coupling; false positives on CryptoBank cannot be separated from undiscovered pockets, so recall is measurable and precision is not; $\delta$-secretase C50 scored 0.57 and stayed buried throughout simulation. The authors are explicit that attention is correlational rather than mechanistic — V327's side chain points away from the pocket it is implicated in.

### Generate-then-detect

Gibbs (Ch. 209) inverts the problem: generate the ensemble, then run a geometric pocket detector on it. On 1,292 apo-holo pairs, 97.5% of holo states were reproduced within 2 Å C$\alpha$, and LIGSITE applied to Gibbs ensembles reaches ROC-AUC 0.933 against 0.878 for AE-PocketMiner. If an ensemble generator covers the open state, detecting a pocket geometrically is easier than predicting it from the closed structure. The caveat is the one from Ch. 210: generating the state is not establishing its population, and a pocket that opens in 0.1% of configurations is a different proposition for a medicinal chemist than one that opens in 20%. The thiol-labelling numbers above are what that measurement looks like.

## Benchmarks

CryptoBench is the current construction (Škrhák et al., *Bioinformatics* 2024, 41(1):btae745). It is built from AHoJ-DB, filtered from 4,683,968 apo-holo pairs; a site counts as cryptic if its binding residues — within 4.5 Å of the ligand in holo — shift by at least 2 Å RMSD between apo and holo; sites with at least 75% residue overlap are merged; the 80:20 split is clustered at 10% sequence identity, with the training portion in four folds.

Two results from it are important. A protein-language-model baseline on ESM2-3B embeddings matches or surpasses PocketMiner, which raises the question of how much of the task is representational content rather than geometric reasoning. And P2Rank performs better on holo than apo structures — a geometric detector finds pockets that are already there, which is the correct and unhelpful behaviour for this problem.

The 2 Å RMSD threshold deserves attention: it defines what "cryptic" means operationally, and a different threshold changes the label set. Benchmarks in this area are not interchangeable.

## Allosteric-site prediction

The allosteric literature uses smaller and differently constructed datasets, and reports top-$k$ accuracy rather than AUC, because the task is usually "find the site" rather than "score every residue".

AlloPred combines fpocket detection with elastic-network normal-mode perturbation — pocket-residue spring constants multiplied by 1.5, then the effect on active-site motion measured — plus fpocket descriptors, into an SVM on seven $\chi^2$-selected features (Greener and Sternberg, *BMC Bioinformatics* 2015). On ASBench Core-Diversity, 147 sites across 127 proteins reduced to 119 and split 79 train / 40 test, with 2,201 fpocket pockets (about 18.5 per protein) of which 389 (about 18%) contained an allosteric residue: top-1 correct in 23 of 40 (57.5%), top-2 in 28 of 40, mean 23.6 of 40 over 20 random splits. AlloSite reached 21 of 40 and PARS 10 of 40, though PARS uses a different hit criterion (within 10 Å of a modulator atom), so the comparison is not clean. No AUC is reported.

PASSer averages an XGBoost on 19 fpocket descriptors with a two-layer GCNN on pocket atomic graphs at a 10 Å edge cutoff (Tian et al., *Mach. Learn. Sci. Technol.* 2021). From 1,946 ASD entries reduced to 90 proteins, 2,246 pockets of which 119 are allosteric (5.3% positive): top-1 60.7%, top-2 81.6%, top-3 84.9%, and binary classification accuracy 0.974 over ten runs. That last number is the class-imbalance artefact in its purest form — predicting "not allosteric" everywhere scores 94.7%.

P2Rank, DeepSite, BiteNet and TRAPP are all in use and none of their figures were verifiable against primary sources for this chapter; the claim to carry forward is that the field's own reviews quote PocketMiner's 0.87 and little else.

A note on nomenclature: protein-language-model allosteric predictors exist and are an active line, including an entry using multi-modal protein language models with ensemble learning (PubMed 42752417). Names circulating in secondary sources — "AlloPoc", "AlloPED" — could not be matched to verifiable primary publications, and should be confirmed before citation.

```python
"""Pocket-opening analysis over a conformational ensemble.

Runs a geometric detector per frame and reports, per residue, the fraction of
frames in which it lines a detected pocket. This is the quantity that
generate-then-detect produces and that site-prediction methods approximate.
"""
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import MDAnalysis as mda


def fpocket_residues(pdb_path: Path, min_score: float = 0.2) -> set[int]:
    """Residue numbers lining fpocket pockets above a druggability score."""
    out = Path(tempfile.mkdtemp())
    work = out / pdb_path.name
    work.write_bytes(pdb_path.read_bytes())
    subprocess.run(["fpocket", "-f", str(work)], check=True, capture_output=True)
    info = work.with_suffix("") .parent / (work.stem + "_out") / (work.stem + "_info.txt")
    pockets_dir = info.parent / "pockets"
    keep: set[int] = set()
    scores = {}
    for block in info.read_text().split("Pocket ")[1:]:
        pid = int(block.split(":")[0])
        for line in block.splitlines():
            if "Druggability Score" in line:
                scores[pid] = float(line.split(":")[1])
    for pid, score in scores.items():
        if score < min_score:
            continue
        atoms = pockets_dir / f"pocket{pid}_atm.pdb"
        if atoms.exists():
            for line in atoms.read_text().splitlines():
                if line.startswith(("ATOM", "HETATM")):
                    keep.add(int(line[22:26]))
    return keep


def pocket_opening_frequency(topology, trajectory, stride=10, min_score=0.2):
    """Fraction of frames in which each residue lines a druggable pocket."""
    u = mda.Universe(topology, trajectory)
    protein = u.select_atoms("protein")
    counts: Counter[int] = Counter()
    n = 0
    tmp = Path(tempfile.mkdtemp())
    for ts in u.trajectory[::stride]:
        frame = tmp / f"f{ts.frame:06d}.pdb"
        protein.write(str(frame))
        counts.update(fpocket_residues(frame, min_score=min_score))
        frame.unlink()
        n += 1
    resids = np.unique(protein.resids)
    return {int(r): counts.get(int(r), 0) / n for r in resids}
```

## Reading a prediction

The field's own framing, which the CryptoBench authors make explicit, is the right one: there is a difference between probing whether a representation contains information about cryptic pockets and delivering a predictor someone can act on. A ROC-AUC near 0.87 with PR-AUC near 0.44 on a 5%-positive problem is the former.

Three questions decide whether a specific prediction is usable. Is the pocket predicted to open, or observed to open in an ensemble whose populations were measured? Is the protein in the class the predictor was trained on — monomeric, ordered, soluble, since membrane proteins are essentially absent from training? And is there an orthogonal measurement available, such as thiol labelling of the open-state population, before the site enters a design campaign?
