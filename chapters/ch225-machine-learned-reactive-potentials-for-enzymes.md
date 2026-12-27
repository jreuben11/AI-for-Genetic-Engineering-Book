# Chapter 225 - Machine-Learned Reactive Potentials for Enzymes

- [ML/MM with electrostatic embedding](#mlmm-with-electrostatic-embedding)
  - [Measured accuracy](#measured-accuracy)
  - [Transferability across variants](#transferability-across-variants)
  - [A designed-enzyme application](#a-designed-enzyme-application)
  - [Documented failure modes](#documented-failure-modes)
- [Range-corrected Δ-machine learning](#range-corrected-delta-machine-learning)
- [Universal potentials at enzyme scale](#universal-potentials-at-enzyme-scale)
- [Foundation potentials and their domain](#foundation-potentials-and-their-domain)
- [Related infrastructure](#related-infrastructure)

A machine-learned interatomic potential (Ch. 193) trained on reactive configurations evaluates energies and forces at near-DFT accuracy for the cost of a classical force field. Applied to enzymes, this removes the sampling bottleneck that limits QM/MM free-energy calculations to tens of picoseconds per window, and removes the per-system choice of QM region and boundary. What it adds is a training-data problem: the potential must cover the reactive configurations the simulation will visit, and it fails silently outside that coverage.

## ML/MM with electrostatic embedding

The architecture mirrors QM/MM: an ML region described by a reactive potential, an MM environment, and an embedding that lets the environment polarize the ML region. EMLE implements the embedding by predicting the ML region's electrostatic response rather than solving for it.

A Gaussian-process model predicts the ML region's monopoles and atomic polarizabilities as a function of geometry; MM point charges then polarize the ML region through a Thole-type model with no self-consistent field (Zinovjev, *JCTC* 2023, 19:1888, doi 10.1021/acs.jctc.2c00914; Zinovjev et al., *JCTC* 2024, 20:4514, doi 10.1021/acs.jctc.4c00248). An MLIP such as MACE or ANI supplies the in-vacuo energetics, and static plus induction embedding energies are added. Implementation is in `emle-engine` with `sire`, OpenMM and sander.

### Measured accuracy

The widely repeated claim of agreement with QM/MM barriers to about 0.5 kcal/mol does not match the primary data, and the correct figures are more informative (Gradisteanu et al., *Chem. Sci.* 2026, 17:8542-8556, doi 10.1039/D6SC01156J, Table 1). Against a DFT/MM reference at B3LYP/6-31G(d):

| System | DFT/MM $\Delta G^\ddagger$ | EMLE, flexible $\alpha$/$v$ | EMLE, fixed $\alpha$/$v$ |
|---|---|---|---|
| Water | 23.3 ± 1.1 | 25.6 ± 0.8 | 27.3 |
| *E. coli* chorismate mutase | 10.8 ± 0.2 | 12.8 ± 0.6 | 15.7 |

So absolute barriers agree to about 2.0-2.3 kcal/mol with flexible polarizabilities and 4.0-4.9 kcal/mol with fixed ones. The **catalytic effect** $\Delta\Delta G^\ddagger$ — the difference between the enzyme and water — is −12.8 ± 1.0 for EMLE against −12.5 ± 1.1 kcal/mol for DFT/MM, agreeing to about 0.3 kcal/mol. That is almost certainly the origin of the 0.5 kcal/mol figure in circulation, and the distinction matters: the method reproduces the *catalytic effect* far better than either absolute barrier, because the systematic error largely cancels between the two environments.

This is the same cancellation that makes relative binding free energies easier than absolute ones (Ch. 222), and it has the same implication: use the method for differences within a consistent setup and treat absolute numbers as carrying several kcal/mol of systematic error.

### Transferability across variants

A model trained on gas-phase chorismate mutase data, applied to *B. subtilis* chorismate mutase and to the Arg90Cit variant with no retraining, predicts a barrier increase of +3.4 kcal/mol against +3.3 kcal/mol from prior QM/MM. This is the result that makes the approach useful for engineering: a potential trained once on the chemistry transfers across mutations that do not change the chemistry, so a mutant panel costs sampling rather than retraining.

### A designed-enzyme application

MACE plus EMLE on Kemp eliminases, with a 22-atom ML region, M06-2X/6-31G(d) training data, query-by-committee active learning at a force-deviation cutoff of 0.005 Ha/Bohr over three rounds, and umbrella sampling across five replicas (Lear et al., bioRxiv 10.64898/2026.09.14.751485):

| Variant | Computed $\Delta G^\ddagger$ | Experimental |
|---|---|---|
| 1A53-2 | 20.7 ± 2.9 | 20.5 |
| 1A53-2.5 | 16.8 ± 1.9 | 16.1 |
| $\Delta\Delta G^\ddagger$ | 3.9 | 4.4 |

Both within 1 kcal/mol of experiment, with the variants differing by six mutations and $k_{\text{cat}}$ by a factor of about 1700 (0.0058 to 10 s$^{-1}$). Trained on one variant only. PM6/MM barriers on the same system were significantly worse relative to experiment.

The error bars are the thing to notice: ±2.9 and ±1.9 kcal/mol, with replicate-to-replicate barrier spread reported up to 7 kcal/mol. The agreement with experiment is better than the replicate spread would suggest, which means the central estimates benefit from averaging and a single replicate would not have been trustworthy.

### Documented failure modes

From the same work: the static monopole-only embedding energy is the largest non-systematic error source, which motivates higher multipoles; the Thole model struggles with long conjugated systems and with high charge transfer; dispersion and repulsion are left to MM with fixed Lennard-Jones parameters, which breaks down for atoms whose character changes during the reaction; fixed polarizabilities underestimate transition-state polarization; and the AbyU Diels-Alderase training required manual intervention when seven umbrella windows produced unphysical structures, with the final training set only 704 structures.

Speed: at least 2000× faster than DFT/MM per energy call, but only about 1000× for MD because of file-based I/O, rising to about 3200× with a serverless interface. The Kemp work measured about 500× against DFT/MM with the older server architecture. GPU-native ML/MM with electrostatic embedding addresses exactly this bottleneck (arXiv:2611.02315).

## Range-corrected $\Delta$-machine learning

A $\Delta$-potential learns the *difference* between a cheap base method and a high-level target, which is a smaller and smoother function than the total energy and therefore learnable from less data.

$\Delta$NAzyme applies this to nucleic acid enzymes with a 6 Å cutoff, base method DFTB3/3ob and target PBE0/6-31G* (McCarthy et al., *JCTC* 2026, 22(20):11037-11055, doi 10.1021/acs.jctc.6c01635). The NAzyme v1.0 dataset is about 369,000 structures across 11 systems and 46 reaction mechanisms — hepatitis delta virus ribozyme, Varkud satellite ribozyme, hammerhead, pistol, the 8-17 DNAzyme, twister, non-enzymatic reference, twister sister, MTR1, SAM-ribozyme and RNase A — with 233,125 having unique atomic compositions inside the cutoff.

The architecture comparison is the paper's most transferable result. $\Delta$MACE, an equivariant many-body model, beats $\Delta$DP (DeepPot-SE) on every training system:

| Quantity | $\Delta$MACE | $\Delta$DP | Raw DFTB3 |
|---|---|---|---|
| Non-enzymatic forces RMSE (MAE), kcal/mol/Å | 0.33 (0.19) | 0.56 (0.30) | — |
| Non-enzymatic energies RMSE (MAE), kcal/mol | 1.79 (1.40) | 2.57 (2.10) | — |
| HDVr energies RMSE (MAE), kcal/mol | 1.53 (1.22) | 5.16 (4.53) | — |
| Test forces, trained windows, RMSE (MAE) | 0.25 (0.11) | 0.43 (0.17) | 5.22 (1.17) |

Fine-tuning to a new system is cheap: for the SAMURI ribozyme, transfer learning from $\Delta$MACE at 25 samples per window (800 total over 32 windows) gives force RMSE 0.21 and energy RMSE 0.53 kcal/mol, beating training from scratch (0.24 and 0.84). The recommended operating point is about 100 samples per window (3,200 total). On-the-fly active learning for the Varkud satellite ribozyme needed 811 high-level evaluations in total.

The failure modes are the instructive part. Direct application to unseen chemistry — the SAMURI ribozyme with a positively charged sulfur and Mg$^{2+}$ — produced **distorted bonding, including a methyl proton bonding to another carbon**, and SCF convergence failures. $\Delta$MACE overstabilized a Varkud satellite metastable state by about 3 kcal/mol relative to PBE0, giving a barrier of 15.1 against $\Delta$DP's 16.9 and an experimental value near 16-17 kcal/mol. MTR1 was off by about 1 kcal/mol at the intermediate and product. $\Delta$DP proved less transferable under active learning, with the accepted fraction collapsing at iterations 7 and 14. Dispersion corrections gave no barrier improvement. $\Delta$MACE is much slower than $\Delta$DP on CPU.

Two general lessons: equivariant many-body architectures transfer better than descriptor-based ones for reactive chemistry, and a reactive potential outside its training chemistry does not degrade gracefully — it produces structurally impossible configurations, which is at least detectable.

## Universal potentials at enzyme scale

The most aggressive current approach abandons the ML/MM partition entirely and treats all atoms with one potential (Gao et al., arXiv:2609.09293). `eSEN-omol`, a UMA-based model trained on OMol25 at $\omega$B97M-V/def2-TZVPD — a higher level than the B3LYP or PBE typical of QM/MM — runs on the whole chain with explicit solvent, up to 54,000 atoms, on 8-32 H200 GPUs, with about 1.0 µs aggregate sampling and roughly 1000× the speed of typical QM/MM.

The validation chain is worth copying, because it tests the three things a partition-free potential has to get right. Forces on about 350-atom chorismate mutase clusters along the reaction coordinate matched the $\omega$B97M-V reference at $R^2 = 0.9998$ with MAE 0.006 eV/Å. Unbiased 2 ns simulations of the three enzymes in explicit solvent stayed folded at C$\alpha$ RMSD below 1 Å, and 1FME — a peptide with 14 of 28 residues charged, included precisely because implicit long-range electrostatics are the obvious failure point — stayed within 1.76 Å. And the implicitly encoded long-range behaviour was checked against three independent references: the dipole density correlation function of bulk water, and NaCl potentials of mean force in water and in hexane, the latter giving a hexane dielectric constant of 1.87 ± 0.17 out to 20 Å from a 6 Å model cutoff.

Coupled to off-the-shelf enhanced sampling — replica-exchange umbrella sampling, well-tempered metadynamics, OPES and OPES flooding — the results and their comparisons:

| System | Computed $\Delta G^\ddagger$ (kJ/mol) | Reference |
|---|---|---|
| Chorismate mutase | 75.21 ± 2.72 | 64.43 experimental |
| Same reaction in water | 119.81 ± 6.24 | 102.55 experimental |
| Same, gas phase | 169.0 | 169.8 QM |
| PETase acylation (6EQE + BHET, 54k atoms) | 79.03 ± 4.2 | 75.19 ± 0.4 from $k_{\text{cat}}$ |
| PETase deacylation | 60.72 ± 3.0 | — |
| NDPK (1KDN, 32k atoms), step 1, proton hop from doubly protonated His122 | 27.49 ± 1.05 | — |
| NDPK, rate-limiting step 2, S$_\text{N}$2-like phosphoryl transfer | 73.05 ± 1.86 | 55.6 from $k_{\text{cat}}$; 148.4 prior AM1 cluster |

Rate constants from OPES flooding give $k_{\text{enz}}/k_{\text{water}} = 3.2 \times 10^7$ for chorismate mutase against an experimental $10^6$-$10^7$, and the kinetic activation energies agree with the thermodynamic barriers to within about 1.5 kJ/mol — two estimates by independent routes, which is the available consistency check on a biased free-energy surface.

Three mechanistic findings came out of the ability to sample properly. PETase acylation rather than deacylation is rate-limiting, against the QM/MM study using the same collective variables and umbrella protocol at DFTB3. Both half-reactions proceed in two steps through tetrahedral intermediates, agreeing with the higher-level M06-2X QM/MM work and against the DFTB3 result of a single concerted step — consistent with the general finding that PBE and DFTB3 smooth free-energy surfaces while functionals carrying exact exchange localize charge along the breaking bond. And in NDPK the two-step path displaces a previously hypothesized concerted proton-plus-phosphoryl transfer whose transition state sits about 100 kJ/mol above the reactant, with Mg$^{2+}$ adopting octahedral hexacoordination with no ion-specific corrections.

Absolute barriers run above experiment throughout, and the paper's own accounting of why is the transferable part: $\omega$B97M-V/def2-TZVPD overestimates the chorismate mutase gas-phase barrier by about 10 kJ/mol against DLPNO-CCSD(T)/def2-QZVPPD, which is the size of the enzyme-barrier discrepancy, while the *relative* barrier reduction between water and enzyme differs from experiment by only about 6.5 kJ/mol. The systematic error is in the reference functional and largely cancels in a difference — the same cancellation as in the EMLE case above, and the same operating rule: mechanism, ordering and $\Delta\Delta G^\ddagger$, not absolute $k_{\text{cat}}$. The NDPK comparison is weaker still on the experimental side: $k_{\text{cat}}$ reports the full catalytic cycle, which is diffusion-limited, so 55.6 kJ/mol bounds the chemical barrier from above rather than measuring it. The umbrella-sampling estimate exceeds that bound by about 17 kJ/mol, a roughly fivefold reduction in deviation from the prior AM1 cluster model.

Stated limitations: the model inherits DFT systematic error; it is untested on strong charge transfer or multiple spin and electronic states (which is Ch. 230's entire subject); long-range electrostatics and polarization are implicit and not modifiable — there is no embedding parameter to adjust, which removes a knob and also removes a correction route; and it remains far slower than a classical force field, so enhanced sampling and its attendant complexities are mandatory rather than optional.

The PETase comparison is worth holding against the QM/MM literature: a QM/MM acylation barrier of 12.1 kcal/mol for FAST-PETase against 16.5 for wild type (Ch. 231) is roughly 50 and 69 kJ/mol, against this work's 79.03 kJ/mol for the wild-type enzyme. Comparing wild type against wild type, the methods differ by about 10 kJ/mol; the larger apparent gap comes from differencing a five-mutation variant against wild type, which is a mutational effect and not a method disagreement (Ch. 231).

## Foundation potentials and their domain

MACE-OFF covers organic molecules, trained on SPICE at $\omega$B97M-D3(BJ)/def2-TZVPPD over about 951,800 configurations, with RMSE 0.5-1.0 meV/atom and 15-20 meV/Å, torsion-barrier MAE 0.3-0.5 kcal/mol and sublimation enthalpy MAE 1.8 kcal/mol (Kovács et al., *JACS* 2025, 147:17598, doi 10.1021/jacs.4c07099). It is explicitly restricted to neutral, nonradical and nonreactive systems — so it is not a reactive potential, and the 5 Å cutoff overestimates water density by about 20%, corrected to about 2% at 6 Å.

AIMNet2 adds charge and ion handling (Anstine, Zubatyuk and Isayev, *Chem. Sci.* 2025, 16:10228, doi 10.1039/d4sc08572h). SO3LR targets long-range and dispersion for biomolecules; Orb and Egret-1 are further entries. Figures for these were not verified for this chapter.

The structural point: a universal potential's domain is the chemistry in its training set, and for enzyme reactions that means charged, radical and reactive species that general organic datasets exclude by construction. A potential advertised as universal and trained on neutral closed-shell molecules will not describe a phosphoryl transfer.

```python
"""An ML/MM reactive free-energy calculation with committee uncertainty.

Committee disagreement on forces is the only available in-flight detector that
the potential has left its training domain, which is where it produces
structurally impossible configurations rather than large errors.
"""
import numpy as np
from ase import Atoms
from mace.calculators import MACECalculator


class CommitteeReactivePotential:
    """Several models trained on the same data with different seeds. Disagreement
    flags configurations for high-level recomputation (active learning)."""

    def __init__(self, model_paths, device="cuda", default_dtype="float64"):
        self.calcs = [
            MACECalculator(model_paths=p, device=device, default_dtype=default_dtype)
            for p in model_paths
        ]

    def forces_and_spread(self, atoms: Atoms):
        per_model = []
        for calc in self.calcs:
            a = atoms.copy()
            a.calc = calc
            per_model.append(a.get_forces())
        f = np.stack(per_model)
        mean = f.mean(axis=0)
        spread = np.sqrt(np.mean(np.var(f, axis=0), axis=1)).max()  # eV/Angstrom
        return mean, float(spread)

    def flag(self, atoms: Atoms, cutoff_ev_per_ang: float = 0.257):
        """0.005 Ha/Bohr ~= 0.257 eV/Angstrom, the cutoff used in the Kemp study."""
        _, spread = self.forces_and_spread(atoms)
        return spread > cutoff_ev_per_ang, spread


def umbrella_free_energy(window_centres, window_samples, force_constants, kT=0.593, bins=200):
    """WHAM over umbrella windows along a one-dimensional reaction coordinate.

    window_samples: list of arrays of the collective variable per window.
    force_constants: kcal/mol per CV unit squared.
    """
    all_samples = np.concatenate(window_samples)
    edges = np.linspace(all_samples.min(), all_samples.max(), bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    hist = np.stack([np.histogram(s, bins=edges)[0] for s in window_samples]).astype(float)
    n_k = hist.sum(axis=1)

    bias = np.stack([
        0.5 * k * (centres - c) ** 2 for c, k in zip(window_centres, force_constants)
    ])
    f_k = np.zeros(len(window_samples))
    for _ in range(10000):
        denom = np.sum(n_k[:, None] * np.exp((f_k[:, None] - bias) / kT), axis=0)
        p = hist.sum(axis=0) / np.where(denom > 0, denom, np.inf)
        new = -kT * np.log(np.sum(p[None, :] * np.exp(-bias / kT), axis=1))
        new -= new[0]
        if np.max(np.abs(new - f_k)) < 1e-8:
            f_k = new
            break
        f_k = new
    pmf = -kT * np.log(np.where(p > 0, p, np.nan))
    return centres, pmf - np.nanmin(pmf)
```

## Related infrastructure

Several 2026 entries address the components above directly. A hybrid message-passing and electric-field representation for electrostatic QM/MM embedding with MLIPs (arXiv:2610.41523) targets the monopole-only error EMLE identifies as its largest. Enerzyme (arXiv:2607.01362) provides a framework for training reactive networks on QM-cluster enzyme models. NepoIP/MM (arXiv:2502.02801) is polarization-aware ML/MM. The same machinery has been applied to relative binding free energies rather than catalysis (arXiv:2608.13355), and native neural-network-potential support now exists in GROMACS (arXiv:2604.21441).
