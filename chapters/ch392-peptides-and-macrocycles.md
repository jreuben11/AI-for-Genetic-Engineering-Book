# Chapter 392 - Peptides and Macrocycles

- [Why macrocycles](#why-macrocycles)
- [Permeability is the central obstacle](#permeability-is-the-central-obstacle)
- [The chameleonic regime](#the-chameleonic-regime)
- [mRNA display and its pairing with design](#mrna-display-and-its-pairing-with-design)
- [Generative macrocycle design](#generative-macrocycle-design)
- [The other properties](#the-other-properties)

## Why macrocycles

A macrocycle occupies the space between small molecules and biologics: 500–2,000 Da, enough surface area to engage a flat protein–protein interface, enough conformational restriction to pay a smaller entropic penalty than a linear peptide, and — in a minority of cases — enough passive permeability to reach intracellular targets and be dosed orally.

The approved precedent is almost entirely natural products: cyclosporin A, the rapamycins, the echinocandins, polymyxins, vancomycin, romidepsin. The two that matter most for design are cyclosporin A, an orally bioavailable 11-residue cyclic peptide with 1,202 Da and five N-methylations, and the rapamycins, which are macrolides rather than peptides. Synthetic macrocyclic peptides have reached approval primarily as parenteral agents, and the oral programmes — notably the MK-0616/enlicitide class against PCSK9 — are the test of whether the design principles below generalize.

## Permeability is the central obstacle

A peptide's amide backbone is the problem. Each backbone NH is a hydrogen-bond donor that must be desolvated to cross a membrane, at a cost of roughly 1–2 kcal/mol per donor. A linear hexapeptide has five such donors and is effectively impermeable.

The quantitative framing: passive permeability correlates with the number of *exposed* hydrogen-bond donors in the membrane-bound conformation, not with the total count. Three structural strategies reduce the exposed count:

**N-methylation.** Removes a donor outright. Cyclosporin A has five. N-methylation also restricts backbone conformational space and biases toward specific ring conformations, so the effect is both direct and conformational. The methylation pattern matters more than the number — the same count at different positions gives permeabilities differing by orders of magnitude.

**Intramolecular hydrogen bonding.** A donor satisfied by an internal acceptor is not available for solvation. This is the basis of the chameleonic behaviour below.

**Backbone modification.** D-amino acids, β-amino acids, peptoids, aza-peptides, and thioamide substitution change both the donor count and the preferred conformation, and generally also improve protease stability.

## The chameleonic regime

Cyclosporin A's permeability is not explained by its structure in water or by its structure bound to cyclophilin. It is explained by a conformational interconversion: in aqueous solution the molecule adopts an open conformation with exposed polar groups; in a low-dielectric environment it closes, forming four intramolecular hydrogen bonds and burying the polar surface. The molecule presents a hydrophilic face to water and a lipophilic face to membrane — hence "molecular chameleon".

This has a direct consequence for any permeability model: **a single conformation cannot predict the permeability of a chameleonic macrocycle.** The relevant descriptors are properties of the conformational ensemble in a low-dielectric medium, specifically the ensemble-averaged exposed polar surface area and the fraction of the ensemble in a closed, internally hydrogen-bonded state.

The practical prediction pipeline is therefore conformational sampling followed by descriptor calculation on the low-dielectric ensemble:

```python
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors, rdFreeSASA

def macrocycle_ensemble(smiles, n_confs=500, chloroform_eps=4.8, seed=0xf00d):
    """Conformational ensemble with ETKDGv3's macrocycle handling, then
    MMFF minimization. Chloroform-like dielectric approximates the membrane
    interior for descriptor purposes."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.useMacrocycleTorsions = True      # macrocycle-specific torsion prefs
    params.useSmallRingTorsions = True
    params.randomSeed = seed
    params.pruneRmsThresh = 0.5
    AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, params=params)
    props = AllChem.MMFFGetMoleculeProperties(mol)
    results = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=2000)
    energies = np.array([e for _, e in results])
    return mol, energies

def exposed_polar_surface(mol, conf_id):
    """3D polar SASA for one conformer: SASA restricted to N, O and
    polar hydrogens. This is the conformation-dependent analogue of TPSA."""
    radii = rdFreeSASA.classifyAtoms(mol)
    rdFreeSASA.CalcSASA(mol, radii, confIdx=conf_id)
    polar = 0.0
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        is_polar_h = (sym == "H" and
                      atom.GetNeighbors()[0].GetSymbol() in ("N", "O"))
        if sym in ("N", "O") or is_polar_h:
            polar += float(atom.GetProp("SASA"))
    return polar

def count_internal_hbonds(mol, conf_id, dist_cut=2.5, angle_cut=120.0):
    """Donor-H...acceptor contacts within one conformer."""
    conf = mol.GetConformer(conf_id)
    pos = conf.GetPositions()
    donors_h = [(a.GetIdx(), a.GetNeighbors()[0].GetIdx())
                for a in mol.GetAtoms()
                if a.GetSymbol() == "H"
                and a.GetNeighbors()[0].GetSymbol() in ("N", "O")]
    acceptors = [a.GetIdx() for a in mol.GetAtoms()
                 if a.GetSymbol() in ("N", "O") and a.GetTotalNumHs() == 0]
    n = 0
    for h_idx, d_idx in donors_h:
        for a_idx in acceptors:
            if a_idx == d_idx:
                continue
            v_ha = pos[a_idx] - pos[h_idx]
            if np.linalg.norm(v_ha) > dist_cut:
                continue
            v_hd = pos[d_idx] - pos[h_idx]
            cos = np.dot(v_ha, v_hd) / (np.linalg.norm(v_ha) * np.linalg.norm(v_hd))
            if np.degrees(np.arccos(np.clip(cos, -1, 1))) > angle_cut:
                n += 1
                break
    return n

def permeability_descriptors(smiles, kT=0.593):
    """Boltzmann-weighted ensemble descriptors. The closed fraction and the
    minimum exposed polar surface are the quantities that track permeability."""
    mol, energies = macrocycle_ensemble(smiles)
    e = energies - energies.min()
    w = np.exp(-e / kT)
    w /= w.sum()

    eps = np.array([exposed_polar_surface(mol, i) for i in range(mol.GetNumConformers())])
    hb = np.array([count_internal_hbonds(mol, i) for i in range(mol.GetNumConformers())])

    return {
        "tpsa_2d": rdMolDescriptors.CalcTPSA(mol),
        "eps_boltzmann_mean": float(np.sum(w * eps)),
        "eps_min": float(eps.min()),
        "internal_hbonds_mean": float(np.sum(w * hb)),
        "closed_fraction": float(w[hb >= 2].sum()),
        "n_confs": int(mol.GetNumConformers()),
    }
```

`eps_min` and `closed_fraction` are the informative outputs. 2D TPSA is nearly useless for macrocycles — it counts polar atoms without regard to whether they are internally satisfied — and the field's persistent use of it is why bRo5 compounds appear to violate permeability rules that they in fact satisfy conformationally. The distinction is measurable: NMR in chloroform or in membrane-mimetic micelles reveals which amide NHs are solvent-shielded, and comparing that to the predicted ensemble is the validation step.

## mRNA display and its pairing with design

mRNA display (and the RaPID system in particular) generates and selects libraries of 10¹²–10¹⁴ cyclic peptides. The mechanics: a DNA library is transcribed, the mRNA is ligated to a puromycin linker, translated in a reconstituted system (PURE) so that each peptide stays covalently attached to its own message, cyclized — typically by a chloroacetyl group on the initiator residue reacting with a downstream cysteine thiol — and selected against immobilized target. Reverse transcription and PCR regenerate the library for the next round.

Flexizyme-mediated incorporation of non-canonical amino acids is what makes the output drug-like rather than peptidic: N-methyl amino acids, D-amino acids, β-amino acids and non-proteinogenic side chains all enter through charged tRNAs prepared by the flexizyme ribozyme.

The output is high-affinity binders at hit rates far above any de novo design method, with essentially no permeability. The productive division of labour is therefore: display finds the pharmacophore, computation optimizes permeability while holding the pharmacophore fixed. That is a constrained optimization problem of exactly the kind generative models handle well — fix the residues making the critical contacts, vary N-methylation pattern, backbone modification and non-contacting residues, score on ensemble permeability descriptors.

## Generative macrocycle design

Three framings in use:

**Sequence-space generation with non-canonical alphabets.** Autoregressive or diffusion models over an extended residue alphabet, conditioned on target or on a pharmacophore. The constraint is data: measured activity for non-canonical macrocycles is sparse outside proprietary display campaigns.

**Structure-based generation into a defined site.** RFdiffusion and its successors generate macrocyclic backbones with specified cyclization topology; recent work extends de novo binder design to macrocyclic peptides with experimental validation. These reach useful hit rates against well-defined sites and inherit the general binder-design caveats of Ch. 387.

**Property-conditioned optimization of a known binder.** The permeability problem above, as a constrained search. This is where the methods are most reliable, because the starting point is a validated binder and only the periphery changes.

A specific caution for all three: synthesizability. A macrocycle with five non-canonical residues and two backbone modifications is a multi-week synthesis, and generated designs routinely specify residues that no supplier sells. Conditioning generation on an available building-block set, as in small-molecule design (Ch. 379), is the fix.

## The other properties

Permeability dominates the discussion and is not the only failure mode.

**Protease stability.** Cyclization removes the exopeptidase substrate; endopeptidases remain. D-amino acids, N-methylation and non-canonical residues at the scissile positions are the remedies, identified by incubation in plasma or intestinal fluid with LC-MS peptide mapping.

**Oral absorption beyond permeability.** Solubility at the gut pH range, stability in gastric acid and intestinal fluid, and efflux. Macrocycles are frequently P-glycoprotein substrates; cyclosporin A is the textbook example, and efflux is why measured Caco-2 permeability can be far below PAMPA for the same compound.

**Metabolic clearance.** High lipophilicity and multiple oxidizable positions give high hepatic clearance, which combines with modest bioavailability to produce the large doses characteristic of oral macrocycle programmes.

**The size–permeability–potency triangle.** More residues give more interface contact and more potency against a flat interface, and more backbone donors to hide. Each added residue must either contact the target or be conformationally neutralized. This is the design constraint that makes macrocycle optimization qualitatively different from small-molecule optimization, where adding atoms has no comparable systematic cost.
