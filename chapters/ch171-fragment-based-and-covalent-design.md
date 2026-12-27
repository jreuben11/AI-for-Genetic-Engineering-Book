# Chapter 171 - Fragment-Based and Covalent Design

- [Fragment-based drug discovery](#fragment-based-drug-discovery)
  - [The thermodynamic argument](#the-thermodynamic-argument)
  - [Detection](#detection)
  - [Crystallographic campaigns and their analysis](#crystallographic-campaigns-and-their-analysis)
  - [Growing, linking, merging](#growing-linking-merging)
  - [Why scoring functions fail on fragments](#why-scoring-functions-fail-on-fragments)
- [Covalent inhibitors](#covalent-inhibitors)
  - [Mechanism and the quantity to predict](#mechanism-and-the-quantity-to-predict)
  - [Warheads](#warheads)
  - [Reactivity prediction](#reactivity-prediction)
  - [Covalent docking](#covalent-docking)
  - [Chemoproteomics](#chemoproteomics)
- [Binding kinetics and residence time](#binding-kinetics-and-residence-time)
- [Protocol notes](#protocol-notes)

Two strategies that start from weak binding and engineer it into potency by different means: fragments start small and grow; covalent inhibitors start reversible and add a bond. Both change what the modelling problem is — fragments because affinity is below the detection limit of most assays and below the resolution of any scoring function, covalent inhibitors because the quantity to predict is a rate rather than an equilibrium constant.

## Fragment-based drug discovery

### The thermodynamic argument

A fragment of 12–18 heavy atoms binds weakly — $K_d$ from 10 μM to 10 mM, i.e. $\Delta G$ from −7 to −3 kcal mol⁻¹ — but binds *efficiently*. Ligand efficiency (Ch. 379),

$$\mathrm{LE} = \frac{1.37 \times \mathrm{p}K_d}{N_{\text{heavy}}},$$

for a 15-heavy-atom fragment at 1 mM is 0.37 kcal mol⁻¹ per heavy atom, which, maintained to 30 heavy atoms, reaches 10 nM. The argument for fragments is that this efficiency is achievable because a small molecule can satisfy the best sub-pocket completely, whereas a larger screening compound must compromise across the whole site.

The empirical support: the hit rate of a fragment screen against a tractable site is 1–10%, one to two orders of magnitude above a conventional HTS campaign, because a library of 1,000–2,000 fragments samples the available chemical space of 15-heavy-atom molecules far more densely than $10^6$ drug-sized compounds sample theirs. The rule of three (MW < 300, cLogP ≤ 3, HBD ≤ 3, HBA ≤ 3, rotatable bonds ≤ 3) defines the regime.

### Detection

Potency below 100 μM is invisible to a standard biochemical assay at normal compound concentrations, so fragment screening uses biophysics:

- **X-ray crystallography.** Soak crystals with fragments at 10–100 mM, collect, and look for ligand density. The only method that gives the binding mode directly, and now the dominant primary screen at synchrotron facilities with automated pipelines (XChem at Diamond and equivalents) running thousands of crystals per campaign.
- **NMR.** Ligand-observed (STD, WaterLOGSY, CPMG relaxation) or protein-observed (¹⁵N-HSQC chemical-shift perturbation, which maps the site). SAR by NMR was the original method.
- **SPR** and **biolayer interferometry**: $K_d$ and kinetics, requires immobilization.
- **Thermal shift (DSF)**: cheap, high throughput, high false-positive and false-negative rates.
- **Native mass spectrometry**, **ITC** for a small number of confirmations.

### Crystallographic campaigns and their analysis

A crystallographic fragment screen produces hundreds of datasets of which a few percent contain a bound fragment at partial occupancy. The analytical problem is detecting weak difference density against a noisy background, and it is the campaign's rate-limiting step.

PanDDA (pan-dataset density analysis) is the method that made these campaigns practical: it builds a statistical model of the ground-state electron density from the unbound datasets in the same campaign, then computes an *event map* — the difference between each dataset and that ground state, corrected for partial occupancy — which reveals fragment density that a conventional $F_o - F_c$ map does not. Subsequent tooling continues in this direction: FoXSight addresses computational hit identification where electron density is ambiguous (bioRxiv 10.64898/2026.11.01.763443), and room-temperature *in situ* pipelines remove the cryo-cooling step that can alter binding (bioRxiv 10.64898/2026.12.07.771690).

Published campaigns give the scale and the character of the output: fragment screens against *M. tuberculosis* FtsZ revealed novel and conformationally dynamic binding sites (bioRxiv 10.64898/2026.09.01.748605); SARS-CoV-2 nsp14 was mapped across both its exonuclease and methyltransferase domains (bioRxiv 10.64898/2026.10.21.760455); ERK2 and enterovirus D68 3D polymerase campaigns delivered new lead chemotypes. A useful, consistent finding across these: fragment screening finds *sites*, including cryptic and allosteric ones, which is a different and often more valuable output than finding ligands.

### Growing, linking, merging

- **Growing**: extend the fragment into adjacent sub-pockets, one vector at a time, keeping ligand efficiency. The reliable strategy, and the one that structure-based methods support well — each growth step is a small perturbation of a known pose, which is the regime where docking and relative FEP (Ch. 168) are most accurate.
- **Linking**: join two fragments bound in adjacent sub-pockets with a linker. The theoretical payoff is super-additive ($\Delta G_{AB} = \Delta G_A + \Delta G_B - \Delta G_{\text{linker strain}} + \Delta G_{\text{rigid-body entropy saved}}$), since the rigid-body translational and rotational entropy penalty is paid once rather than twice — worth 2–5 kcal mol⁻¹ in principle. In practice linking rarely achieves it: the linker must hold both fragments in exactly their bound geometries, and any strain or suboptimal geometry consumes the gain. Linking failures are common and under-reported.
- **Merging**: combine overlapping fragments into a single molecule that captures both binding motifs. Lower risk than linking and the most productive use of a dense crystallographic fragment map, since the map shows which fragments overlap.

Computationally, the key enabling capability is *scaffold-constrained generation* and 3D-conditional linker design, which is Ch. 177.

```python
# Fragment growing: enumerate single-atom-vector extensions of a bound fragment,
# keeping the core atoms fixed to the crystallographic pose.
from rdkit import Chem
from rdkit.Chem import AllChem

def grow_from_pose(core_mol_with_conf, attachment_idx, substituent_smiles):
    """Attach a substituent at `attachment_idx` and embed with the core constrained."""
    core = Chem.RWMol(core_mol_with_conf)
    sub = Chem.MolFromSmiles(substituent_smiles)
    combo = Chem.RWMol(Chem.CombineMols(core, sub))
    combo.AddBond(attachment_idx, core.GetNumAtoms(), Chem.BondType.SINGLE)
    prod = combo.GetMol()
    Chem.SanitizeMol(prod)
    prod = Chem.AddHs(prod, addCoords=True)

    cmap = {i: core_mol_with_conf.GetConformer().GetAtomPosition(i)
            for i in range(core.GetNumAtoms())}
    params = AllChem.ETKDGv3(); params.randomSeed = 0xBEEF
    AllChem.EmbedMolecule(prod, params, coordMap=cmap)
    mp = AllChem.MMFFGetMoleculeProperties(prod)
    ff = AllChem.MMFFGetMoleculeForceField(prod, mp)
    for i in range(core.GetNumAtoms()):
        ff.MMFFAddPositionConstraint(i, 0.1, 1000.0)   # hold the crystal pose
    ff.Minimize(maxIts=500)
    return prod
```

### Why scoring functions fail on fragments

Every weakness of empirical scoring (Ch. 164) is amplified. The affinity range is 3–4 kcal mol⁻¹ wide rather than 12; desolvation is a larger fraction of a small ligand's binding free energy; fragments often bind at multiple sites and in multiple orientations; and the molecular-weight bias means a scoring function ranks every fragment near the bottom of the list. Docking *fragments* for pose prediction works acceptably; docking fragments for hit selection does not, and crystallography is used instead precisely because prediction is unreliable at this size.

What does help computationally: hot-spot mapping (FTMap, SiteMap, MixMD and the co-solvent MD family) to identify where fragments should bind before screening, and PanDDA-style analysis to find them after.

## Covalent inhibitors

### Mechanism and the quantity to predict

A targeted covalent inhibitor binds reversibly, then its electrophilic warhead reacts with a nucleophilic residue — most often cysteine thiol, occasionally lysine, serine, tyrosine, or (recently, and with difficulty) aspartate and glutamate. The two-step kinetics:

$$\mathrm{E} + \mathrm{I} \overset{K_i}{\rightleftharpoons} \mathrm{E}\!\cdot\!\mathrm{I} \overset{k_{\text{inact}}}{\longrightarrow} \mathrm{E}\text{–}\mathrm{I}$$

The quantity that characterizes a covalent inhibitor is **$k_{\text{inact}}/K_i$** (M⁻¹s⁻¹), the second-order rate constant of inactivation — not an IC₅₀, which for an irreversible inhibitor is a function of incubation time and therefore not a property of the compound. An IC₅₀ reported for a covalent inhibitor without its incubation time is uninterpretable, and this is a frequent error in the literature and in datasets.

The design problem decomposes:

- **$K_i$** is reversible recognition, which is the ordinary structure-based problem (Ch. 164–168).
- **$k_{\text{inact}}$** depends on the warhead's intrinsic reactivity *and* on whether the bound pose places the electrophile within reaction geometry of the nucleophile — distance ~3–4 Å and the correct trajectory (the Bürgi–Dunitz angle, ~105°, for addition to a carbonyl; near-linear backside approach for SN2).

Selectivity comes from $K_i$, not from the warhead. A highly reactive warhead reacts with everything, which is why covalent-drug design minimizes intrinsic reactivity and relies on proximity. Sotorasib and adagrasib targeting K-Ras G12C are the canonical demonstration: a mild acrylamide, and a mutant-specific cysteine that only exists in the oncogenic protein.

### Warheads

| Warhead | Target residue | Reversibility | Notes |
|---|---|---|---|
| Acrylamide | Cys | irreversible | the workhorse; tunable by α/β substitution |
| Chloro/fluoro-acetamide | Cys | irreversible | more reactive than acrylamide, higher off-target burden |
| Vinyl sulfone, vinyl sulfonamide | Cys | irreversible | reactive |
| Cyanoacrylamide | Cys | **reversible covalent** | tunable $k_{\text{off}}$; the design that decouples residence time from permanence |
| 2-Cyanoacrylate / nitrile | Cys, Ser | reversible covalent | thioimidate/imidate adducts |
| Aldehyde, ketoamide | Ser, Cys | reversible covalent | protease inhibitors (nirmatrelvir) |
| Boronic acid | Ser, Thr | reversible covalent | proteasome, β-lactamase inhibitors |
| β-lactam / β-lactone | Ser | irreversible | the original covalent drugs |
| Sulfonyl fluoride, fluorosulfate | Tyr, Lys, Ser, His | irreversible | SuFEx chemistry; promiscuous, used as a probe |
| NHS ester, activated aryl ester | Lys | irreversible | probe chemistry |
| Sulfamate acetamide | Asp, Glu | irreversible | recent; acidic residues are weakly nucleophilic and abundant, hence hard (bioRxiv 10.64898/2026.12.09.772459) |

**Reversible covalent** warheads deserve emphasis because they change the risk profile. A cyanoacrylamide forms a covalent adduct that slowly reverses, so the compound achieves long residence time without permanent modification, and off-target adducts clear. Tuning the α-substituent shifts $k_{\text{off}}$ over orders of magnitude.

### Reactivity prediction

The empirical measurement is **glutathione (GSH) reactivity**: the half-life of the warhead in excess glutathione, which proxies intrinsic electrophilicity and correlates with off-target burden and idiosyncratic toxicity risk. A warhead with a GSH half-life of minutes is too reactive to be a drug; hours to tens of hours is the useful range.

Computational approaches, in increasing cost and accuracy:

1. **Substructure and Hammett-style models.** Warhead class plus electronic substituent constants. Cheap, interpretable, adequate for ranking within a warhead class.
2. **QSAR on measured GSH reactivity.** The datasets are small (hundreds of compounds) and mostly proprietary.
3. **DFT descriptors.** LUMO energy, the electrophilicity index $\omega = \mu^2/2\eta$ (with $\mu$ the chemical potential and $\eta$ the hardness), and Fukui functions for the electrophilic site; these correlate well with reactivity within a mechanistic class and poorly across classes.
4. **Explicit transition-state calculation** for the thiol-addition step, which is the only approach that distinguishes mechanisms. Expensive, and the level of theory matters (Ch. 192).

The electronic-structure accuracy limit for this specific quantity has become a touchstone problem: a PsiQuantum analysis uses glutathione reactivity of covalent warheads as the experimentally grounded target for assessing where fault-tolerant quantum computing would add value to drug discovery (arXiv:2612.16840), which is a precise statement of the claim that classical electronic structure is the bottleneck here. Ch. 197 assesses that claim.

```python
# Electrophilicity descriptors from a semi-empirical or DFT calculation.
import numpy as np

def electrophilicity_index(e_homo_ev: float, e_lumo_ev: float) -> dict:
    """Parr electrophilicity from frontier orbital energies (Koopmans approximation).
    Use consistent level of theory; absolute values are not transferable across methods."""
    mu = 0.5 * (e_homo_ev + e_lumo_ev)          # chemical potential
    eta = e_lumo_ev - e_homo_ev                  # hardness (=2*eta in some conventions)
    omega = mu ** 2 / (2.0 * eta)
    return {"mu_eV": mu, "eta_eV": eta, "omega_eV": omega}
```

### Covalent docking

Covalent docking constrains the ligand so that its warhead atom sits at bonding distance from the target residue, then optimizes the rest. Implementations: AutoDock4 covalent mode, CovDock (Schrödinger), GOLD covalent, rDock tethered, and `covalent` extensions to Vina. All of them score the *non-covalent* part and treat the bond as a geometric constraint, so a covalent docking score is a $K_i$ proxy and says nothing about $k_{\text{inact}}$.

The developments that address this:

- **BCover** (arXiv:2607.18177) scores reaction-competent geometry explicitly with electronic-structure-based terms, ranking compounds on both non-covalent recognition and their ability to adopt a reaction-competent pose with an appropriately reactive warhead. This is the correct decomposition.
- **CovSite** (bioRxiv 10.64898/2026.07.17.739288) performs blind covalent screening — detecting reactive sites without prior knowledge of which residue is targeted, which is what a chemoproteomics-driven campaign needs.
- **Multi-objective RL for covalent generation** (arXiv:2604.20019) optimizes affinity, selectivity and electrophilic reactivity jointly; this is Ch. 180's framework applied to the covalent case, and reactivity is a particularly good fit for multi-objective treatment because it must be *minimized subject to* sufficiency rather than maximized.

### Chemoproteomics

The experimental method that makes covalent discovery tractable: activity-based protein profiling with a broadly reactive probe (iodoacetamide-alkyne for cysteines) quantifies the engagement of thousands of cysteines across the proteome, and competition with a test compound gives both target engagement and off-target profile in one experiment. This is the data source for proteome-wide covalent ligandability, and the reason covalent discovery has a selectivity measurement that non-covalent discovery lacks (Ch. 172, Ch. 205).

A representative application: chemoproteomic characterization of GPX4 covalent ligands, a target whose selenocysteine site is structurally constrained enough that conventional approaches fail (bioRxiv 10.64898/2026.04.29.721679).

## Binding kinetics and residence time

Equilibrium affinity is not efficacy. The pharmacologically relevant quantity is often the **residence time** $\tau = 1/k_{\text{off}}$, because under non-equilibrium conditions *in vivo* — where free drug concentration falls as the drug is cleared — target occupancy persists for as long as the complex survives rather than for as long as the drug circulates. Drugs with long residence time show duration of action decoupled from plasma half-life.

$$K_d = \frac{k_{\text{off}}}{k_{\text{on}}}$$

Two compounds with identical $K_d$ can differ 1000-fold in $k_{\text{off}}$, and structure-based affinity prediction cannot distinguish them, because it computes a free-energy difference between end states and $k_{\text{off}}$ is determined by the barrier.

**Kinetic selectivity** is the corresponding selectivity argument: a compound with similar affinity for target and anti-target but much longer residence time on the target achieves functional selectivity that an affinity panel does not show.

Computational prediction is hard because dissociation is a rare event. The approaches:

- **Enhanced sampling** (Ch. 191): metadynamics along a dissociation coordinate, adaptive sampling, τ-RAMD (random acceleration MD, which gives relative ranking cheaply), weighted ensemble, and Markov state models built from many short trajectories.
- **Memory-resolved approaches**, which treat the non-Markovian dynamics of the bound state explicitly and extend predictions to the minutes timescale (arXiv:2610.20271, FU Berlin) — the timescale that matters pharmacologically and that conventional MSM approaches do not reach.
- **Hybrid simulation plus ML**: fragment-based frameworks that decompose the dissociation into learned per-fragment contributions (DCBK, bioRxiv 10.1101/2025.11.01.685950) to avoid simulating every unbinding event.
- **QSAR on measured $k_{\text{off}}$**, limited by data: SPR-derived kinetic datasets are small and inconsistently reported.

Structural determinants that are reliable enough to design against: buried hydrogen bonds with no water access (water must be excluded for the bond to break, which is an entropic barrier); induced-fit conformational change that must reverse on dissociation; occlusion of the exit path; and ligand rigidity, which reduces the entropic driving force for dissociation.

## Protocol notes

For a fragment campaign: run a crystallographic screen if crystals permit, analyse with PanDDA-class event maps, treat the resulting map as a site map rather than a hit list, merge overlapping fragments before attempting to link, and validate every growth step by structure rather than by score.

For a covalent campaign: measure $k_{\text{inact}}/K_i$, never a time-unspecified IC₅₀; measure GSH half-life for every warhead and treat it as a constraint rather than an objective; profile selectivity by chemoproteomics rather than by a kinase panel alone, because warhead reactivity creates off-targets that a panel of the usual anti-targets will not contain; and keep $K_i$ as the source of selectivity, with the warhead chosen as the least reactive one that achieves adequate $k_{\text{inact}}$ in the bound geometry.
