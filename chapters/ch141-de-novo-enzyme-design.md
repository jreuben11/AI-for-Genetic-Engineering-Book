# Chapter 141 - De Novo Enzyme Design

## What catalysis requires

An enzyme accelerates a reaction by stabilising its transition state more than its ground state. The rate enhancement is

$$\frac{k_{\mathrm{cat}}/K_M}{k_{\mathrm{uncat}}} = \frac{K_{\mathrm{S}}}{K_{\mathrm{TS}}}$$

where $K_{\mathrm{TS}}$ is the enzyme's dissociation constant for the transition state. Natural enzymes achieve $10^{10}$-$10^{17}$ in rate enhancement with $k_{\mathrm{cat}}/K_M$ typically $10^5$-$10^8$ M$^{-1}$s$^{-1}$, approaching the diffusion limit at the top end. This is accomplished by electrostatic preorganisation (a pocket whose field is complementary to the transition state's charge distribution, paid for in folding rather than in binding), precise positioning of general acids and bases, desolvation, and conformational dynamics that gate substrate entry and product release.

Design must supply all of these. Current methods supply the second reliably, the first partially, and the last two hardly at all, and the measured $k_{\mathrm{cat}}/K_M$ values of designed enzymes reflect that ordering.

## Theozymes

A theozyme is a minimal quantum-chemical model of the catalytic arrangement: the transition-state structure plus the functional groups that stabilise it, optimised by quantum chemistry (DFT or higher, Ch. 192) to give the geometry those groups must occupy. It is the specification that a scaffolding method consumes.

Two sources. **Extraction from a natural enzyme**: take a characterised active site from the PDB or M-CSA and keep the catalytic residues' functional-group atoms — the route used for RFdiffusion2's retroaldolase (from PDB 5AN7) and cysteine hydrolase (from 1PPN) designs (Ch. 138). **Construction by quantum chemistry**: compute the transition state for the desired reaction, place candidate catalytic groups, and optimise, which is the only route for a reaction no natural enzyme performs — used for RFdiffusion2's zinc hydrolases.

The theozyme is the design's binding constraint, and the clearest evidence is the glutamate experiment: adding a glutamate general base to the zinc hydrolase theozyme raised functional designs from a handful to 11 of 96 and best $k_{\mathrm{cat}}/K_M$ to 53,000 M$^{-1}$s$^{-1}$, with no change to the generative model. The authors' own conclusion is that theozymes may omit interactions needed for high activity. Scaffolding a 3-atom specification perfectly produces a protein that holds 3 atoms; the remaining $10^2$-$10^5$-fold of rate enhancement lives in interactions nobody specified.

Multistate design (bioRxiv 10.64898/2026.09.11.750617) addresses one systematic omission. A multistep reaction passes through successive transition states, and a design optimised for one of them is unlikely to be optimal for the others; designing against the ensemble of states yields more efficient and stereoselective multistep catalysts.

## Scaffolding pipelines

The RFdiffusion2 + LigandMPNN pipeline is the current reference (Ch. 138, Ch. 132): specify the theozyme as atomized, unindexed motif atoms; diffuse a backbone around it with the ligand present as real atoms; design sequence with LigandMPNN conditioned on the ligand; filter on catalytic-residue heavy-atom RMSD below 1.5 Å after backbone alignment and absence of ligand clashes; predict structures with Chai-1 or an equivalent co-folding model.

Its measured output across four reactions — 4 of 96 active retroaldolases, 11 of 96 active zinc hydrolases with best $k_{\mathrm{cat}}/K_M$ 53,000 M$^{-1}$s$^{-1}$, a cysteine hydrolase at ~248 M$^{-1}$s$^{-1}$ — is simultaneously the field's best result and a demonstration that geometric scaffolding is not the remaining obstacle, since the in-silico benchmark is solved 41 of 41.

**Riff-Diff** addresses rigid motif scaffolding where the catalytic arrangement must be held without distortion, and **iteratively detuned catalytic guidance** (bioRxiv 10.64898/2026.10.02.756307) targets the specific failure of complex sites that couple multiple catalytic residues, cofactors and substrate: guidance toward the exact catalytic geometry is relaxed progressively over the trajectory, so the model first finds a scaffold roughly compatible with the site and then tightens it, rather than being forced to satisfy an exact constraint from a random start. This is a general technique for hard geometric constraints — anneal the constraint, not just the noise.

**Pocket inpainting with ESM3** is the sequence-side counterpart. Rather than designing the whole sequence, mask only the non-catalytic positions and let a multimodal model fill them conditioned on the fixed site (Ch. 131). GENzyme's EnzymeESM is exactly this: ESM3 fine-tuned on enzyme-reaction data with a two-stage masking curriculum that first masks residues across whole structures and then masks only non-catalytic residues, so that the fine-tune cannot learn to overwrite active sites.

## Reaction-conditioned design

The pipelines above require a theozyme, which requires knowing the mechanism. Reaction-conditioned models take the reaction itself as input.

**EnzymeFlow** (arXiv:2410.00327) generates catalytic pockets by flow matching over SE(3) backbone frames and amino-acid types, conditioned on substrate and product graphs (a 3D GNN for the substrate, a 2D GNN for the product), on EC class through a discrete flow, and on enzyme-reaction co-evolution processed by a transformer (coEvoFormer) over a co-evolution matrix built from aligned enzymes and their reactions. Training proceeds in three stages: protein backbones, then PDBBind protein-ligand complexes, then enzyme catalytic pockets. The EnzymeFill dataset holds 328,192 enzyme-reaction pairs assembled by collecting EC-annotated pairs, finding structural homologs, transplanting ligands and extracting pockets; data thin out at finer EC levels. Reported performance exceeds RFdiffusionAA and PocketFlow on cRMSD, TM-score and EC accuracy, with amino-acid recovery comparable.

**GENzyme** (arXiv:2411.16694) builds on EnzymeFlow as a three-module reaction-first pipeline: pocket generation and sequence co-design (EnzymeFlow plus a PiFold inverse-folding head and AlphaFold-style geometric losses), pocket inpainting and enzyme inverse folding (EnzymeESM), and substrate binding by Uni-Mol Docking v2, the last stage not trained end-to-end for want of binding-pose data. Reaction input is substrate and product SMILES processed as 2D graphs rather than precomputed conformers. On EC1, pocket generation reaches mean RMSD 2.41 Å and TM-score 0.59 against 4.19 Å / 0.26 for EnzymeFlow and 4.18 Å / 0.25 for RFdiffusionAA; full enzyme structures reach ~4.83 Å mean RMSD.

The reaction-first argument is sound — enzyme-substrate interaction is often induced-fit rather than lock-and-key, so designing a pocket to fit a ground-state substrate conformer is designing for the wrong state. But every result above is computational, including the reported pH optima, turnover numbers and mutational robustness, and the authors name the gap themselves: there is no reliable virtual screen for whether a design will catalyse the reaction, and no dynamic or transition-state modelling in the pipeline. A pocket RMSD of 2.41 Å is a good structural number and a poor catalytic one, since catalytic geometry tolerances are a few tenths of an angstrom.

Variants of the reaction-conditioning idea now include sequence-level translation of reactions into enzyme sequences (applied to formate dehydrogenase engineering, bioRxiv 10.64898/2026.11.04.764151), conditional generation that predicts which bonds change and how the sequence effects it (bioRxiv 10.64898/2026.09.09.750355), and pocket-conditioned models for substrate specificity (EnzyPGM, arXiv:2601.19205).

## What designed enzymes achieve

| Design | Reaction | Best $k_{\mathrm{cat}}/K_M$ (M$^{-1}$s$^{-1}$) |
|---|---|---|
| RFdiffusion2 zinc hydrolase + Glu base | 4MU-ester hydrolysis | 53,000 |
| RFdiffusion2 zinc hydrolase | 4MU-phenylacetate | 16,000 |
| RFdiffusion2 cysteine hydrolase | ester hydrolysis | ~248 |
| RFdiffusion2 zinc hydrolase | 4MU-butyrate | 77 |
| ProGen L056/L070 (family-conditioned, Ch. 140) | lysozyme | comparable to HEWL |
| Natural enzymes | - | $10^5$-$10^8$ |

Two readings. Designed catalysts of genuinely new reactions sit 1-4 orders of magnitude below natural enzymes, and the best ones are the ones with the most elaborate theozymes. And the ProGen lysozymes reach natural-level efficiency — because they are lysozymes, generated from a family that already solved the problem, which is a different and much easier task than designing catalysis.

Several 2026 results extend the frontier in specification rather than in scaffolding: enantioselective photoenzymes by scaffolding mirror-image catalytic sites (bioRxiv 10.64898/2026.10.16.759720), programmed-selectivity C-H hydroxylation enzymes (bioRxiv 10.64898/2026.11.12.766315), allosterically controlled enzymes (bioRxiv 10.64898/2026.09.08.750245), and de novo ligases for site-specific ubiquitylation (bioRxiv 10.64898/2026.11.08.765184).

## Design plus evolution

The most reliable route to a proficient de novo enzyme is design followed by directed evolution. A designed starting point with any measurable activity is a viable parent; evolution then supplies the interactions no theozyme specified. Analysis of a highly proficient de novo enzyme optimised this way (bioRxiv 10.64898/2026.05.29.728685) identifies the features underlying its efficiency as a specific interplay of stability and dynamics — properties absent from any design specification, acquired in evolution.

The division of labour is now explicit in the literature as design-evolution synergy (bioRxiv 10.64898/2026.10.01.754751): design accesses chemistry that evolution cannot start from (new-to-nature reactions have no parent scaffold with residual activity), and evolution supplies the proficiency design cannot specify. For a project, this means the target of a design campaign should be a *detectable* starting activity in a *stable, expressible* scaffold, not maximal predicted activity — which changes what to optimise in the filtering stack (Ch. 136) toward stability and expression and away from predicted catalytic geometry alone.

```python
# Theozyme specification as it enters a scaffolding run: the functional-group atoms
# and the geometric constraints between them. This file is the design.
THEOZYME = {
    "ligand": "substrate.sdf",                 # transition-state analogue or substrate
    "catalytic_atoms": [
        {"res": "HIS", "atom": "NE2", "role": "general_base"},
        {"res": "CYS", "atom": "SG",  "role": "nucleophile"},
        {"res": "ASP", "atom": "OD2", "role": "base_orienter"},
        {"res": "ZN",  "atom": "ZN",  "role": "lewis_acid"},
    ],
    # Distances from the QM-optimised model; tolerances are the design's error budget.
    "constraints": [
        {"a": ("CYS", "SG"), "b": ("ligand", "C1"), "dist": 3.0, "tol": 0.4},
        {"a": ("HIS", "NE2"), "b": ("CYS", "SG"),   "dist": 3.4, "tol": 0.4},
        {"a": ("ASP", "OD2"), "b": ("HIS", "ND1"),  "dist": 2.7, "tol": 0.3},
        {"a": ("ZN", "ZN"),   "b": ("ligand", "O2"), "dist": 2.1, "tol": 0.2},
    ],
    "ligand_burial": 0.8,                      # RASA control; trades access for geometry
}

def constraint_violations(coords, theozyme, name_to_idx):
    """Check a predicted structure against the theozyme. Report per-constraint
    deviation, not a single RMSD: one violated hydrogen bond kills catalysis while
    leaving an aggregate RMSD acceptable."""
    import numpy as np
    out = []
    for c in theozyme["constraints"]:
        d = float(np.linalg.norm(coords[name_to_idx[c["a"]]] - coords[name_to_idx[c["b"]]]))
        out.append({"pair": (c["a"], c["b"]), "target": c["dist"],
                    "observed": round(d, 2), "ok": abs(d - c["dist"]) <= c["tol"]})
    return out
```

Reporting per-constraint satisfaction rather than an aggregate RMSD is the practical point. A design meeting a 1.5 Å mean catalytic RMSD can have one 2.5 Å error in the general-base geometry, which is the difference between a catalyst and a binder.
