# Chapter 201 - Enzyme-Substrate and Biocatalysis Chemistry

- [Three different substrate questions](#three-different-substrate-questions)
- [The evaluation problem, measured](#the-evaluation-problem-measured)
- [Promiscuity](#promiscuity)
- [Kinetics](#kinetics)
- [Transition states and theozymes](#transition-states-and-theozymes)
- [Cofactor chemistry](#cofactor-chemistry)
- [Mechanism](#mechanism)
- [What to require](#what-to-require)

Enzyme design (Part XVI) produces sequences; biocatalysis (Part LVI) runs reactions. Between them sits the chemistry: which substrates an enzyme accepts, what transition state it stabilizes, which cofactor it needs, and why a designed active site is typically orders of magnitude slower than a natural one.

## Three different substrate questions

They are routinely conflated and have different difficulty:

1. **Does enzyme E act on substrate S?** A binary classification over a pair.
2. **Given a reaction, which enzyme catalyzes it?** A ranking over candidates, often hundreds within one family in one organism.
3. **What is enzyme E's full scope?** A set-valued prediction, requiring negatives that are almost never published.

The second is the one that matters for retrobiosynthesis (Ch. 202) and biocatalyst retrieval, and it is where published models have been weakest. The reason is structural: global sequence similarity does not imply substrate similarity. Enzymes with high sequence identity can have distinct substrate preferences, and similar reactions are catalyzed by sequence-divergent enzymes — so homology gives a starting point and not an answer, while the candidates to be discriminated are precisely the close homologues.

## The evaluation problem, measured

Mahood, Komorníková, Pluskal and Chatterjee (arXiv:2607.05084) benchmarked four recent enzyme–substrate and enzyme–reaction models under discovery-relevant conditions, and the results are worth stating plainly. Two representative enzyme–substrate models performed **near random baselines** across two enzyme families once enzymes and substrates absent from training were required. The authors then assembled the largest cytochrome P450 reaction dataset to date — 2,922 reactions across 768 enzymes — and built a ranking benchmark requiring the correct enzyme to be prioritized among all CYPs in its native organism. **Most models did not outperform a BLAST baseline, even after fine-tuning.**

The one approach that did: adapting the bimolecular structure-prediction model Boltz to the task by training supervised classifiers on residue–ligand pair embeddings consistently surpassed BLAST on the CYP ranking benchmark. The interpretation offered — that interaction-aware representations from full biomolecular complexes provide a better basis than separate protein and ligand encodings — is consistent with the co-folding results of Ch. 166 and with independent work using co-folding foundation models to map enzyme–substrate specificity (bioRxiv 10.64898/2026.07.30.741672).

Two lessons generalize. First, a model that beats BLAST only on a random split has not been shown to be useful, since BLAST is free; report the homology-aware split and the sequence-similarity baseline together (Ch. 14). Low-homology shift is the regime that matters, and methods designed for it — retrieval-augmented multimodal learning over enzyme–substrate pairs (arXiv:2606.22823) — are addressing the right problem. Second, the benchmark has to pose the question the application poses: prioritization among plausible candidates in one organism, not classification over an unconstrained pair set.

Current work on the ranking problem includes mixed-attention models for enzyme–reaction matching (MAERM, bioRxiv 10.64898/2026.07.06.736902), evidence-guided multi-agent retrieval (RIVER, arXiv:2611.07757), and conditional generation over enzyme function that predicts not only acceptance but which bonds change (bioRxiv 10.64898/2026.09.09.750355) — the last being the more informative output, since a scope prediction without a mechanism cannot be checked.

## Promiscuity

Three kinds, with different engineering consequences:

- **Substrate promiscuity**: the same chemistry on different substrates. The basis of most biocatalysis — a transaminase accepting a non-natural ketone is substrate promiscuity exploited.
- **Catalytic promiscuity**: different chemistry in the same active site, usually at low rate. The raw material of evolution, and the usual starting point for engineering a new activity, since a weak side activity under selection improves far faster than a new activity appears.
- **Condition promiscuity**: activity retained outside the native pH, temperature, or solvent. Industrially decisive and rarely modelled.

Promiscuity is not a defect to be engineered out. Specialization trades generality for rate, and the relationship is close to a conservation law: highly specialized enzymes are poor engineering starting points precisely because their active sites are tightly complementary to one substrate.

## Kinetics

$k_{\text{cat}}$, $K_M$, and $k_{\text{cat}}/K_M$ are what a pathway model (Ch. 202, and Part XXIX onward) actually needs, and predicting them is harder than predicting acceptance because the label is a continuous quantity measured under conditions that vary between papers.

Multimodal protein language models that combine sequence with substrate representation are the current approach (arXiv:2603.12845), with architectural attention to how residue-level information is pooled — pooling residues uniformly discards the active site, which is the only part that matters, and substrate-conditioned residual readout addresses this directly (KineCouple, arXiv:2611.09377).

The data problem dominates. BRENDA and SABIO-RK aggregate values measured at different pH, temperature, ionic strength, and with different assay chemistries; the same enzyme–substrate pair often appears with values differing by an order of magnitude. Any model's achievable accuracy is bounded by that spread, in the same way as for degraders (Ch. 200). Leakage in these datasets is treated in Ch. 14 and the enzyme-kinetics instance specifically in Ch. 228. Family-specific curated benchmarks with explicit metrics — such as one for medium-chain dehydrogenases/reductases (bioRxiv 10.64898/2026.11.13.766581) — are the practical response: a smaller, consistent dataset supports a conclusion that a large inconsistent one does not.

## Transition states and theozymes

Catalysis is transition-state stabilization. An enzyme binds the transition state more tightly than the substrate by a factor equal to the rate enhancement, so designing a catalyst means designing a binding site for a species that exists for a femtosecond and cannot be crystallized.

The workflow:

1. **Compute the transition state** for the uncatalyzed reaction at an adequate level of theory (Ch. 192 — barriers need 1–2 kcal mol⁻¹, so a semi-local functional is not enough), locating the saddle point and confirming it by a single imaginary frequency and an intrinsic reaction coordinate calculation.
2. **Build a theozyme**: place idealized catalytic functional groups — a general base, an oxyanion-stabilizing hydrogen-bond donor, a metal, a $\pi$-stacking residue — around the transition state and optimize their positions quantum-mechanically. The result is a geometric specification: distances, angles, and dihedrals between catalytic atoms and transition-state atoms, each with a tolerance.

   The alternative provenance is extraction rather than construction: take a characterized active site from the PDB or M-CSA and keep the catalytic residues' functional-group atoms, which fixes the arrangement to one that demonstrably works and restricts the design to chemistry some enzyme already performs. Quantum-chemical construction is the only route for a reaction no natural enzyme catalyzes, and the price is that the arrangement rests on the computed transition state alone: nothing outside the calculation establishes that the groups placed there are sufficient, or that no further group is needed.
3. **Match the theozyme into a scaffold**, finding backbone positions whose side chains can adopt the prescribed geometry (RosettaMatch and its successors), then design the surrounding sequence.
4. **Validate** the designed geometry, then the mechanism (Ch. 196), then experimentally.

```python
import numpy as np

def check_catalytic_geometry(coords, constraints, tol_dist=0.5, tol_ang=20.0):
    """Score a designed active site against a theozyme specification.

    coords: dict name -> xyz (angstroms), covering catalytic atoms and the
    transition-state atoms placed in the site.
    constraints: list of dicts, each
        {"type": "distance", "atoms": ("GLU_OE1", "TS_C1"), "target": 2.8}
      or {"type": "angle",  "atoms": (a, b, c), "target": 109.5}
      or {"type": "dihedral", "atoms": (a, b, c, d), "target": 180.0}
    Returns per-constraint deviations and whether all are satisfied.
    """
    def ang(a, b, c):
        v1, v2 = coords[a] - coords[b], coords[c] - coords[b]
        cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))

    def dih(a, b, c, d):
        b0 = coords[a] - coords[b]
        b1 = coords[c] - coords[b]
        b2 = coords[d] - coords[c]
        b1 /= np.linalg.norm(b1)
        v = b0 - np.dot(b0, b1) * b1
        w = b2 - np.dot(b2, b1) * b1
        return np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))

    report, ok = [], True
    for c in constraints:
        atoms = c["atoms"]
        if c["type"] == "distance":
            val = float(np.linalg.norm(coords[atoms[0]] - coords[atoms[1]]))
            dev, tol = abs(val - c["target"]), c.get("tol", tol_dist)
        elif c["type"] == "angle":
            val = ang(*atoms)
            dev, tol = abs(val - c["target"]), c.get("tol", tol_ang)
        else:
            val = dih(*atoms)
            dev = abs((val - c["target"] + 180.0) % 360.0 - 180.0)
            tol = c.get("tol", tol_ang)
        satisfied = dev <= tol
        ok &= satisfied
        report.append({"constraint": c, "value": val,
                       "deviation": dev, "satisfied": bool(satisfied)})
    return {"all_satisfied": bool(ok), "constraints": report,
            "worst": max(report, key=lambda r: r["deviation"] / r["constraint"].get(
                "tol", tol_dist if r["constraint"]["type"] == "distance" else tol_ang))}
```

Report per-constraint deviations rather than an aggregate RMSD over the catalytic atoms. A design meeting a 1.5 Å mean catalytic RMSD can carry a 2.5 Å error in the general-base geometry alone, which is the difference between a catalyst and a binder, and the aggregate hides exactly that.

Geometric satisfaction is necessary and far from sufficient, which is the central fact about computational enzyme design: designs that satisfy their constraints to within tolerance are typically $10^3$–$10^6$ slower than natural enzymes catalyzing comparable reactions, and directed evolution closes much of the gap without changing the designed geometry much. What evolution adds is the part the design did not specify:

- **Preorganization and electrostatics.** The active site's electric field along the reacting bond contributes directly to barrier lowering, and evolution of a designer enzyme has been shown to promote transition-state-like conformations in the *substrate* complex, with enhanced basicity and stronger fields (bioRxiv 10.64898/2026.09.09.750330). A static geometry specification does not encode this.
- **Dynamics and conformational population.** The fraction of time the site spends in the catalytically competent configuration is a free energy, not a distance.
- **Multiple transition states.** Most reactions have more than one, and designing for a single one leaves the others unstabilized. Multistate enzyme design — targeting successive transition states in one site — has produced efficient and stereoselective multistep catalysis (bioRxiv 10.64898/2026.09.11.750617), and this is the clearest structural improvement over single-state design.
- **Scaffolding complexity.** Active sites coupling several catalytic residues, a cofactor, and the substrate are hard to realize; iteratively detuned catalytic guidance is one approach to generating backbones that reproduce such geometries (bioRxiv 10.64898/2026.10.02.756307).

Generative approaches now condition on the pocket and substrate directly (EnzyPGM, arXiv:2601.19205) rather than matching a fixed theozyme into a scaffold library, and catalytic-knowledge-guided systems aim at the discovery-plus-evolution loop as a whole (AlphaEnzyme, bioRxiv 10.64898/2026.11.04.764416).

## Cofactor chemistry

Most interesting enzymatic chemistry is cofactor chemistry, and the cofactor constrains both what the enzyme can do and what a process can afford.

| Cofactor | Chemistry | Design and process consequence |
|---|---|---|
| NAD(P)H | hydride transfer | redox reactions; stoichiometric and expensive, so regeneration is mandatory (Ch. 188) |
| FAD / FMN | one- and two-electron, O₂ activation | monooxygenases, oxidases; uncoupling wastes reductant and makes H₂O₂ |
| PLP | stabilizes carbanions at Cα | transaminases, decarboxylases, racemases; the workhorse of chiral amine synthesis |
| ThDP | umpolung at a carbonyl carbon | C–C bond formation (benzoin, acyloin) |
| SAM | methyl, and radical SAM chemistry | methyltransferases; radical SAM enzymes do otherwise impossible chemistry but consume SAM stoichiometrically |
| Heme | O₂ activation via compound I | P450 hydroxylation at unactivated C–H; needs a reductase partner and electron supply |
| Non-heme Fe/α-KG | high-valent Fe(IV)=O | hydroxylation, halogenation, ring formation; co-substrate 2-oxoglutarate |
| Metal ions (Zn, Mg, Mn, Cu) | Lewis acid, redox | hydrolases, isomerases, oxidases |
| Biotin, THF, cobalamin | carboxyl, one-carbon, radical rearrangement | carboxylases, one-carbon metabolism, mutases |

Two design consequences. The cofactor is part of the active-site geometry, so a theozyme for a PLP-dependent reaction specifies the cofactor's position as well as the residues' — and this is exactly where scaffolding is hardest. And cofactor *specificity* is itself a prediction target: switching an enzyme from NADPH to the cheaper NADH is a standard engineering objective, and predicting protein–cofactor selectivity by transferring from protein–ligand interaction data (MINT, bioRxiv 10.64898/2026.10.08.757560) addresses the sparse-annotation problem that makes it hard.

## Mechanism

Knowing that an enzyme acts on a substrate says nothing about how. Mechanism prediction — which bonds break, in what order, with which residue acting as base — has moved from rule-based systems keyed to EC class toward learned approaches: template-free prediction of polar enzymatic mechanisms by bidirectional flow matching and search (EZSolver, bioRxiv 10.64898/2026.07.08.737313) generates mechanisms rather than retrieving them, which is necessary for reactions with no characterized precedent.

A predicted mechanism is a hypothesis to be tested by the quantum machinery of Ch. 196, where the barrier for each proposed elementary step distinguishes the viable paths from the drawn ones. Mapping and probing a substrate scope by computational design, then testing it — as done for a ketoamide-forming splicease (bioRxiv 10.64898/2026.11.03.763875) — is the full loop, and the measured scope is the only thing that settles it.

## What to require

- For a specificity or scope model: a **homology-aware split**, a **BLAST baseline**, and the task posed as ranking among plausible candidates where that is the application.
- For a kinetics model: the assay conditions behind the labels, and the inter-source spread as a stated bound on achievable accuracy.
- For a designed enzyme: the catalytic constraints and their deviations, the reference level used for the transition state, and the measured $k_{\text{cat}}/K_M$ against the uncatalyzed rate — not just a reported activity.
- For a scope claim: which substrates were tested and which failed. A scope reported only as the set of successes is a list of hits.
