# Chapter 216 - Electrostatics and Protonation

- [Continuum electrostatics](#continuum-electrostatics)
- [pKa prediction](#pka-prediction)
  - [What a wrong protonation costs](#what-a-wrong-protonation-costs)
- [Beyond fixed charges](#beyond-fixed-charges)
- [The practical hierarchy](#the-practical-hierarchy)

Electrostatics dominates biomolecular energetics at every length scale: it sets protonation states, it is the largest term in most force fields, and it is screened by water and ions in a way no pairwise function fully captures. Protonation in particular is a silent error source — a wrongly assigned histidine changes the charge of a binding site, and nothing in a docking or free-energy pipeline reports the mistake.

## Continuum electrostatics

The Poisson-Boltzmann equation treats solvent as a dielectric continuum with mobile ions:

$$\nabla \cdot \left[\varepsilon(\mathbf{r}) \nabla \phi(\mathbf{r})\right] = -4\pi\rho_{\text{fixed}}(\mathbf{r}) - 4\pi \sum_i c_i^\infty q_i e^{-q_i \phi(\mathbf{r})/k_B T}$$

Linearized for small potentials, the ionic term becomes $\bar{\kappa}^2 \phi$ with the Debye screening length $\kappa^{-1} \approx 8$ Å at 150 mM monovalent salt. APBS and DelPhi solve this on a grid; the solvation free energy follows from the reaction-field potential.

Three parameters determine the answer and none is measurable. The solute dielectric constant is conventionally 2 to 4 for a rigid interior and 8 to 20 when it is being used to absorb the reorganization a rigid model cannot express — a reported PB energy without its $\varepsilon_{\text{in}}$ is not reproducible. The dielectric boundary definition (van der Waals, solvent-excluded, or a smoothed Gaussian) shifts energies by kcal/mol. And the nonpolar term is usually a surface-area model whose coefficient is fitted, not derived.

Generalized Born approximates the PB result with a pairwise analytic form, parameterized by per-atom effective Born radii. GBn2 is the current standard in AMBER. The speed advantage is one to two orders of magnitude, which is why implicit-solvent MD exists; the systematic errors are well known qualitatively — salt bridges are over-stabilized because the desolvation penalty of bringing two charges together is underestimated, and there are no discrete desolvation barriers because there are no discrete waters. Quantitative benchmarks isolating the magnitude of the salt-bridge error were not verifiable for this chapter, and specific kcal/mol figures should not be quoted without a primary source.

## pKa prediction

The pKa of an ionizable group in a protein is shifted from its solution value by desolvation, by interactions with nearby charges, and by hydrogen bonding. The shift can exceed 4 units and is what makes a catalytic aspartate a general acid or a general base.

The most informative available benchmark covers 408 experimental protein pKa values — 141 Asp, 177 Glu, 41 His, 49 Lys (Wei et al., *J. Chem. Inf. Model.* 2023, doi 10.1021/acs.jcim.3c00165). RMSE in pKa units:

| Method | RMSE |
|---|---|
| DeepKa | 0.81 |
| PROPKA3 | 0.93 |
| PKAI+ | 0.94 |
| H++ | 1.01 |
| MCCE2 | 1.08 |
| PKAI | 1.09 |
| DelPhiPKa | 1.24 |
| Null: average pKa per residue type | 0.98 |
| Null: solution pKa | 1.02 |
| DeepKa + PROPKA3 consensus | 0.76 |

The authors' conclusion is the figure to remember: no method outperformed the average-pKa null model convincingly, and no method beat the null on glutamate by any metric. Errors concentrate on buried groups and on shifts larger than 2.5 units — precisely the catalytically interesting cases. MCCE2 is the most input-structure-sensitive. Experimental uncertainty is about ±0.1 units, so the methods are roughly ten times worse than the measurement.

Constant-pH MD treats protonation as a dynamical variable, alternating MD with Monte Carlo moves in protonation space, which captures coupling between protonation and conformation that a fixed assignment cannot. It is the correct formulation for a group whose pKa is near the simulation pH and is expensive enough that it is rarely used in production pipelines.

Small-molecule pKa prediction is a separate and better-posed problem, since the microstate space is enumerable. Uni-pKa models the protonation ensemble explicitly rather than predicting a single value, and AcepKa (arXiv:2604.00841) reports matching state-of-the-art accuracy on public benchmarks without giving numbers in its abstract. Error metrics for Uni-pKa, MolGpKa and AcepKa were not verifiable for this chapter.

### What a wrong protonation costs

SAMPL6's pKa challenge supplies the conversion factor: a 1-unit pKa underestimate can cause binding free-energy errors up to 1.2 kcal/mol (Işık et al., *J. Comput. Aided Mol. Des.* 2021). Given that the best protein pKa methods have RMSE near 0.8-1.0 units, protonation alone places a floor near 1 kcal/mol on structure-based affinity prediction for any system with a titratable group in the site.

The challenge also documented the harder failure: submissions got the *number* of ionization states wrong, not merely the values. Sulfur heterocycles and iodo/bromo substituents were worst, and dominant-tautomer assignment was the main microscopic error. SAMPL8's cucurbit[8]uril results showed guest pKa shifts on binding going largely unmodelled, and SAMPL9 flagged questionable protonation states for several WP6 guests.

```python
"""Protonation-state handling before any energetic calculation.

PROPKA3 via pdb2pqr, then a report of the groups whose predicted pKa sits
close enough to the simulation pH that a single fixed assignment is unsafe.
"""
import re
import subprocess
from pathlib import Path


def assign_protonation(pdb_in: Path, pqr_out: Path, ph: float = 7.4, forcefield: str = "AMBER"):
    """Run pdb2pqr with PROPKA to assign protonation states at a given pH."""
    log = pqr_out.with_suffix(".propka")
    subprocess.run(
        ["pdb2pqr", "--ff", forcefield, "--titration-state-method", "propka",
         "--with-ph", str(ph), "--pka-method-output", str(log),
         str(pdb_in), str(pqr_out)],
        check=True, capture_output=True,
    )
    return pqr_out, log


def ambiguous_groups(propka_log: Path, ph: float = 7.4, window: float = 1.0):
    """Groups whose predicted pKa is within `window` of pH: a fixed assignment
    misrepresents these, and they need constant-pH MD or an explicit both-states run."""
    rows = []
    pattern = re.compile(r"^\s*(\w{2,3})\s+(\d+)\s+(\w)\s+(-?\d+\.\d+)")
    for line in propka_log.read_text().splitlines():
        m = pattern.match(line)
        if not m:
            continue
        resname, resid, chain, pka = m.group(1), int(m.group(2)), m.group(3), float(m.group(4))
        if abs(pka - ph) <= window:
            rows.append({"residue": resname, "resid": resid, "chain": chain,
                         "pka": pka, "delta_from_ph": round(pka - ph, 2)})
    return sorted(rows, key=lambda r: abs(r["delta_from_ph"]))


def net_charge(pqr: Path) -> float:
    """Sum of partial charges in a PQR file. Compare against the expected formal
    charge: a mismatch means a titratable group was assigned unexpectedly."""
    total = 0.0
    for line in pqr.read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            total += float(line.split()[-2])
    return round(total, 3)
```

Running the pipeline at pH 7.4 and reporting `ambiguous_groups` is the minimum due diligence before a free-energy calculation. A histidine at predicted pKa 7.2 in the binding site is a coin flip, and the correct response is to compute both states and report both results, not to pick one.

## Beyond fixed charges

Fixed-charge force fields assign one partial charge per atom type, independent of environment. The approximation fails where the local field is strong or changes: ions in a selectivity filter, charged groups at a low-dielectric interface, aromatic rings polarized by a nearby cation.

**Explicit polarizable force fields** — AMOEBA with induced dipoles and permanent multipoles, Drude with auxiliary charged particles on springs — solve for induced polarization self-consistently at each step. The cost is roughly an order of magnitude and the benefit is system-dependent. SAMPL6 log P is a cautionary data point: polarizable force fields scored RMSE 1.85-2.86 against 0.38 for the best submission and 0.74 for the best fixed-charge molecular-mechanics entry. Polarization is not a free improvement, and a polarizable model with unconverged parameters is worse than a well-parameterized fixed-charge one.

Where polarizable alchemy has been done carefully it performs: $\lambda$-ABF-OPES with AMOEBA on BRD4 across 11 ligands reports $r = 0.81$, RMSE 1.1 and MAE 0.90 kcal/mol, and benzamidine-trypsin $\Delta G = -6.2 \pm 0.65$ against an experimental −6.3 kcal/mol, with convergence speedups of 5-9× on the electrostatic leg (Ansari et al., arXiv:2502.17233).

**Electronic continuum correction** is the cheap alternative: scale ionic charges by $1/\sqrt{\varepsilon_{\text{el}}} \approx 0.75$ to represent electronic screening in a mean-field way, with no added cost. The measured case is potassium-channel conductance. Unmodified fixed-charge force fields give conductance roughly an order of magnitude below experiment across NaK2K, TRAAK and MthK, for both CHARMM36m and Amber14sb (Hui et al., *PNAS* 2025, 122(21):e2423866122). For NaK2K at +150 mV, CHARMM36m gives 9.2 ± 1.7 pS; ECC-CHARMM36m with charge scaling 0.75 gives 122.4 ± 10.1 pS against roughly 120 pS measured — a 13-fold increase. Amber14sb stays near 20 pS at any scaling factor, and reaches 88.0 ± 3.2 pS only with a modified S3 carbonyl charge (−0.5679 to −0.53).

The result is partial in an instructive way. Conductance is fixed and selectivity is not: computed K$^+$/Na$^+$ conductance ratios of 2.5-16.1 against measured values above 10:1. And no single scaling factor fits all three channels. The physical reading is that fixed-charge electrostatics under-screens ion-carbonyl interactions, which slows permeation; correcting the screening fixes the rate without fixing the discrimination, which depends on the detailed geometry of the filter.

**Machine-learned polarizable electrostatics** is the 2026 entry. MACE-POLAR-1 augments MACE with a non-self-consistent spin-resolved residual charge density and a learnable Fukui-function charge equilibration, with two long-range update iterations, trained on OMol25 (arXiv:2602.19411). Reported: S30L supramolecular interaction MAE falling from 7.31 to 3.52-4.78 kcal/mol against local MACE-OMOL; PLA15 complete protein-ligand active sites at MAE about 3.5 against about 29.9 kcal/mol — an order of magnitude; X23-DMC molecular-crystal lattice energies at 0.46 kcal/mol MAE, the only sub-1 model; ionic hydrogen-bond errors cut three-fold; dipoles to about 0.2 D and polarizabilities to about 2 Å$^3$ MAE *without training on them*; aqueous M$^{2+}$ and M$^{3+}$ redox potentials to about 0.6 V MAE where local models fail outright.

The argument the paper makes explicitly is the one worth carrying: physics-based long range beats enlarging the receptive field. A message-passing network can in principle learn long-range interactions by stacking layers, and in practice an explicit electrostatic term does it better and transfers further. Failure modes: liquid water density overestimated by 5-10%, organic-liquid densities systematically high (best variant 0.077 g/cm$^3$ MAE), no explicit three-body dispersion.

## The practical hierarchy

For a given task, the question is which electrostatic failure dominates.

Protonation assignment dominates whenever a titratable group sits in the site, and no amount of downstream rigour repairs a wrong assignment. Check it first.

Screening dominates for ions and highly charged systems — nucleic acids (Ch. 232), ion channels (Ch. 221), condensates, whose charge patterning is Ch. 238 — and charge scaling is the cheapest useful correction.

Polarization dominates at interfaces between media of different dielectric, in metal coordination (Ch. 230), and in cation-$\pi$ interactions. Explicit polarizable models or an ML potential with long-range electrostatics are the options, and the ML route now has a measured advantage on complete protein-ligand active sites.
