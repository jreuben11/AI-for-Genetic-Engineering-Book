# Chapter 380 - Structure-Guided Optimization

## 1. SAR by structure

The loop: solve the complex, identify an unexploited feature of the site, design a modification to exploit it, synthesize, measure, re-solve. Its value is that it converts an uninterpretable potency difference into a mechanistic one, and its cost is the structure — days to weeks per complex for a well-behaved crystal system, longer for cryo-EM.

What makes the loop productive is throughput at the structure step. Crystallographic fragment screening at synchrotron beamlines (XChem at Diamond, the equivalent platforms at ESRF and SLS) solves hundreds of soaked complexes per campaign with automated data processing (DIMPLE, PanDDA for weak partial occupancy) and has changed the economics: structures are no longer the rate-limiting step for systems that crystallize.

PanDDA deserves specific mention because it addresses a statistical problem that defeats conventional refinement. A fragment at 30% occupancy produces difference density indistinguishable from noise in a single dataset. PanDDA computes a statistical ground-state map from many apo datasets, subtracts it, and reveals the partially occupied ligand. Fragment hits that conventional analysis would call absent are routinely found this way, which is why reported crystallographic fragment hit rates rose substantially after its introduction.

## 2. Water displacement

Ordered water molecules in a binding site are either structural — bridging ligand and protein with a favourable hydrogen-bond network — or displaceable, occupying a hydrophobic enclosure at an entropic and enthalpic cost. Displacing the latter with a ligand atom is one of the most reliable sources of potency gain in structure-based design, worth up to 1–2 kcal/mol per water in favourable cases.

The computational methods estimate per-site water thermodynamics from MD:

**Inhomogeneous solvation theory** (WaterMap, SZMAP, and the open GIST implementation in cpptraj) decomposes the solvation free energy of a site into local enthalpy and entropy contributions on a grid:

$$\Delta G_{\text{site}} = \Delta E_{\text{sw}} + \Delta E_{\text{ww}} - T\Delta S_{\text{trans}} - T\Delta S_{\text{orient}}$$

A site with high $\Delta G$ relative to bulk — poor hydrogen bonding and restricted orientation, typical of a small hydrophobic enclosure — is a displacement opportunity. A site with a favourable $\Delta G$ and multiple protein hydrogen bonds should be retained and, where possible, hydrogen-bonded to rather than displaced.

```python
"""Per-water occupancy and hydrogen-bond census from an MD trajectory.
A cheap first pass before running GIST: waters that are both persistent and
poorly hydrogen-bonded to protein are the displacement candidates."""
import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis import hydrogenbonds

def site_waters(topology, trajectory, site_selection, cutoff=5.0):
    u = mda.Universe(topology, trajectory)
    site = u.select_atoms(site_selection)
    counts, hbond_counts = {}, {}
    protein_polar = u.select_atoms("protein and (name N* or name O*)")

    for _ in u.trajectory:
        near = u.select_atoms(
            f"resname HOH and name OW and around {cutoff} group site",
            site=site, updating=False)
        for ow in near:
            counts[ow.resid] = counts.get(ow.resid, 0) + 1
            d = np.linalg.norm(protein_polar.positions - ow.position, axis=1)
            hbond_counts.setdefault(ow.resid, []).append(int((d < 3.4).sum()))

    n_frames = len(u.trajectory)
    rows = []
    for resid, c in counts.items():
        occ = c / n_frames
        mean_hb = float(np.mean(hbond_counts[resid]))
        rows.append({"resid": resid, "occupancy": occ, "mean_protein_hbonds": mean_hb,
                     "displacement_candidate": occ > 0.5 and mean_hb < 1.5})
    return sorted(rows, key=lambda r: -r["occupancy"])
```

A caution that applies to every water-thermodynamics method: the estimates are sensitive to the water model, the force field, the protonation assignment and the sampling length. Treat a predicted displacement reward of 1.5 kcal/mol as a ranking, not a magnitude, and never as a substitute for making the compound.

## 3. Selectivity through structural divergence

Selectivity is designed against the *differences* between the target site and the anti-target site, which means the anti-target structures are as important as the target's.

The kinase case is the worked example. The ATP site is conserved; selectivity comes from non-conserved features:

- **Gatekeeper residue.** Small gatekeepers (Thr, Ala) open the hydrophobic back pocket; large ones (Met, Phe) close it. A back-pocket-occupying inhibitor is automatically selective against the large-gatekeeper subset.
- **DFG-out / type II binding.** Inhibitors that stabilize the inactive DFG-out conformation exploit a conformational preference that varies across the kinome, giving selectivity that is conformational rather than sequence-based.
- **Allosteric pockets.** The MEK allosteric site, the ABL myristoyl pocket (asciminib), and the αC-helix-out pockets are non-conserved by construction.
- **Covalent targeting of a non-conserved cysteine.** The strongest selectivity mechanism available, because it depends on a residue present in only a handful of kinases — the basis of ibrutinib (BTK C481), osimertinib (EGFR C797) and the KRAS G12C inhibitors.

The design procedure is a structural alignment of the binding sites, not the full proteins, followed by identification of positions that differ, followed by a modification that contacts a differing position.

```python
from Bio.PDB import PDBParser, Superimposer
import numpy as np

def binding_site_divergence(target_pdb, antitarget_pdb, target_ligand_resname,
                            radius=6.0):
    """Residues lining the target site, with the structurally equivalent
    residue in the anti-target. Positions that differ are the handles."""
    p = PDBParser(QUIET=True)
    t = p.get_structure("t", target_pdb)[0]
    a = p.get_structure("a", antitarget_pdb)[0]

    lig = [r for r in t.get_residues() if r.get_resname() == target_ligand_resname]
    lig_coords = np.array([at.coord for r in lig for at in r])

    site = []
    for res in t.get_residues():
        if res.get_resname() == target_ligand_resname or res.id[0] != " ":
            continue
        coords = np.array([at.coord for at in res])
        if np.min(np.linalg.norm(coords[:, None] - lig_coords[None], axis=-1)) < radius:
            site.append(res)

    # Align on CA of the whole chain, then find nearest anti-target residue per site residue
    t_ca = {r.id[1]: r["CA"] for r in t.get_residues() if "CA" in r}
    a_ca = {r.id[1]: r["CA"] for r in a.get_residues() if "CA" in r}
    shared = sorted(set(t_ca) & set(a_ca))
    sup = Superimposer()
    sup.set_atoms([t_ca[i] for i in shared], [a_ca[i] for i in shared])
    sup.apply([at for at in a.get_atoms()])

    out = []
    a_res = [r for r in a.get_residues() if "CA" in r]
    for res in site:
        if "CA" not in res:
            continue
        d = [np.linalg.norm(res["CA"].coord - r["CA"].coord) for r in a_res]
        j = int(np.argmin(d))
        out.append({"target_res": f"{res.get_resname()}{res.id[1]}",
                    "antitarget_res": f"{a_res[j].get_resname()}{a_res[j].id[1]}",
                    "ca_distance": float(d[j]),
                    "differs": res.get_resname() != a_res[j].get_resname()})
    return out
```

## 4. Resistance mutation anticipation

For any target under selection pressure — oncogenic kinases, viral proteases and polymerases, bacterial enzymes — resistance is the expected endpoint, and anticipating it at the design stage changes the molecule.

The computable components:

**Which positions can mutate.** Residues whose substitution is tolerated by the protein's function. Deep mutational scanning gives this directly where it exists; otherwise, evolutionary couplings and family sequence conservation give a prior, and stability predictions (FoldX, ThermoMPNN-class models) exclude substitutions that would destabilize the fold.

**Which mutations reduce drug binding more than substrate binding.** The quantity that matters is the differential: a mutation that reduces both equally does not confer resistance because the enzyme loses function. The "substrate envelope" framework formalizes this — an inhibitor that stays within the volume occupied by the natural substrate cannot be escaped by a mutation that preserves substrate processing, because any mutation affecting the inhibitor affects the substrate. This was developed for HIV protease and is the clearest design principle available for resistance-resistant inhibitors.

**Which mutations are accessible by single nucleotide change.** A resistance substitution requiring two base changes is much less likely to arise. Enumerate the codon neighbours of the wild-type codon.

```python
from itertools import product

BASES = "ACGT"
CODON_TABLE = {}  # populate from Bio.Data.CodonTable.standard_dna_table.forward_table

def single_nucleotide_neighbours(codon: str, table: dict):
    """Amino acids reachable from this codon by one substitution."""
    out = {}
    for i, base in enumerate(codon):
        for b in BASES:
            if b == base:
                continue
            mut = codon[:i] + b + codon[i + 1:]
            aa = table.get(mut, "*")
            if aa != "*":
                out.setdefault(aa, []).append(f"{codon}->{mut}")
    return out
```

Combining the three gives a ranked list of candidate resistance mutations before the drug enters the clinic, and the design response — occupying the substrate envelope, adding contacts to invariant residues, or preparing a second-generation compound against the predicted mutation — is then a deliberate choice rather than a reaction. The EGFR series (gefitinib → T790M → osimertinib → C797S) is the canonical sequence, and each step was predictable from the preceding structure.

## 5. Deploying affinity methods in practice

The methods of Parts XVI and XXII have distinct operating regimes, and misapplying them is the commonest error in computational medicinal chemistry.

| Method | Cost per compound | Regime | Expected accuracy |
|---|---|---|---|
| Docking score | seconds | 10⁶–10⁹ triage | rank-ordering only; no quantitative meaning |
| MM/GBSA, MM/PBSA | minutes | 10³–10⁵ rescoring | ~1.5–2.5 kcal/mol, better for ranking within a series |
| Relative FEP | 2–10 GPU-hours | 10¹–10² congeneric analogues | ~1.0 kcal/mol RMSE on well-behaved systems |
| Absolute binding FEP | 10–100 GPU-hours | scaffold comparison, 10⁰–10¹ | ~1.5 kcal/mol, higher variance |
| Co-folding affinity models | seconds | triage; cross-series ranking | highly variable; validate per target |

Relative FEP is the method that changes decisions in lead optimization, and its deployment requirements are specific:

- **A reliable binding mode.** FEP perturbs within a fixed pose. If the pose is wrong, or the analogue binds in a different pose, the result is confidently wrong. A crystal structure of a close analogue is close to a precondition.
- **A congeneric series.** Perturbations should be small — adding a methyl, changing a halogen, closing a ring. Perturbations across scaffolds or involving net charge change require special handling and have much larger errors.
- **A well-connected perturbation map.** Cycle closure provides the only internal consistency check available: the free energies around a closed cycle must sum to zero, and the deviation estimates the method's error on that system.
- **Retrospective validation.** Run FEP on 10–20 compounds with measured affinities spanning ≥2 log units before trusting it prospectively on the same target. A system where retrospective RMSE exceeds 1.5 kcal/mol will not rank prospective designs usefully.

```python
import numpy as np
import networkx as nx

def cycle_closure_errors(edges):
    """edges: {(A, B): (ddG_AB, sigma_AB)} from relative FEP.
    Hysteresis around independent cycles bounds the method error."""
    g = nx.Graph()
    for (a, b), (ddg, sigma) in edges.items():
        g.add_edge(a, b, ddg=ddg, sigma=sigma)
    out = []
    for cycle in nx.cycle_basis(g):
        total, var = 0.0, 0.0
        for i in range(len(cycle)):
            a, b = cycle[i], cycle[(i + 1) % len(cycle)]
            if (a, b) in edges:
                ddg, s = edges[(a, b)]
            else:
                ddg, s = edges[(b, a)]
                ddg = -ddg
            total += ddg
            var += s ** 2
        out.append({"cycle": cycle, "closure_error_kcal": total,
                    "propagated_sigma": float(np.sqrt(var))})
    return out
```

A closure error substantially larger than the propagated statistical uncertainty indicates a sampling problem — usually an unconverged protein conformational change or a mis-assigned protonation state — and is the signal to investigate rather than to report the numbers.
