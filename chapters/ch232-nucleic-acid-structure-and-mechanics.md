# Chapter 232 - Nucleic Acid Structure and Mechanics

- [Duplex mechanics](#duplex-mechanics)
- [Supercoiling](#supercoiling)
- [Non-canonical structures](#non-canonical-structures)
- [Force-field deficiencies](#force-field-deficiencies)
- [Coarse-grained alternatives](#coarse-grained-alternatives)

DNA is a charged semiflexible polymer, and most of what it does mechanically follows from that description plus sequence-dependent corrections. The corrections matter: nucleosome positioning, protein-induced bending and supercoiling response all depend on them, and the force fields that should supply them are the least reliable in biomolecular simulation.

## Duplex mechanics

The worm-like chain treats the duplex as an inextensible rod with bending stiffness, characterized by the persistence length $L_p$ — the contour distance over which tangent directions decorrelate:

$$\langle \hat{t}(0) \cdot \hat{t}(s) \rangle = e^{-s/L_p}$$

For double-stranded DNA at physiological monovalent salt, $L_p \approx 50$ nm, which is about 150 bp. The stretch modulus is roughly 1,000-1,200 pN and the torsional persistence length roughly 100 nm, with reported values from 75 to 120 nm depending on whether twist-bend coupling is included in the fit. These are standard literature values rather than figures verified against primary sources here, and each should carry a primary citation.

Salt dependence is substantial: $L_p$ falls to about 30 nm at high salt and rises to 60-80 nm below about 10 mM, as electrostatic repulsion between phosphates adds an effective stiffness. The Odijk-Skolnick-Fixman decomposition

$$L_p = L_p^0 + \frac{\ell_B}{4\kappa^2 a^2}$$

fits above about 10 mM and overestimates the low-salt rise.

The Marko-Siggia interpolation formula is the standard fit for force-extension data:

$$\frac{F L_p}{k_B T} = \frac{1}{4(1 - x/L_0)^2} - \frac{1}{4} + \frac{x}{L_0}$$

**Twist-stretch coupling is negative**, which is the counterintuitive result worth stating explicitly: DNA *overwinds* when stretched, by roughly +0.5 turns per µm at about 30 pN, with a coupling constant around −90 pN·nm. The naive wound-rope picture predicts the opposite sign. The accepted explanation is twist-diameter coupling — the duplex narrows as it overwinds, and narrowing permits extension.

```python
"""Worm-like chain fitting and the elastic quantities read from tweezer data."""
import numpy as np
from scipy.optimize import brentq, curve_fit

KT_PN_NM = 4.114  # k_B T at 298 K, in pN*nm


def marko_siggia_force(extension, contour_length, persistence_length, kT=KT_PN_NM):
    """Force (pN) at a given extension under the interpolated WLC."""
    x = np.asarray(extension, float) / contour_length
    x = np.clip(x, 0.0, 0.9999)
    return (kT / persistence_length) * (0.25 / (1.0 - x) ** 2 - 0.25 + x)


def extensible_wlc_extension(force, contour_length, persistence_length,
                             stretch_modulus=1200.0, kT=KT_PN_NM):
    """Extension at a given force, including enthalpic stretching.
    Solves the WLC numerically, then adds the Hookean term."""
    def residual(x_frac, f):
        return (kT / persistence_length) * (0.25 / (1.0 - x_frac) ** 2 - 0.25 + x_frac) - f

    out = []
    for f in np.atleast_1d(force):
        frac = brentq(residual, 1e-6, 0.99999, args=(f,))
        out.append(contour_length * (frac + f / stretch_modulus))
    return np.array(out)


def fit_persistence_length(forces_pn, extensions_nm, contour_guess_nm):
    """Fit L_p and L_0 to a force-extension curve. Fitting below ~0.1 pN or above
    ~10 pN biases L_p: the low-force end is dominated by bead fluctuations and the
    high-force end by enthalpic stretching the inextensible WLC does not model."""
    mask = (np.asarray(forces_pn) > 0.1) & (np.asarray(forces_pn) < 10.0)
    popt, pcov = curve_fit(
        lambda x, l0, lp: marko_siggia_force(x, l0, lp),
        np.asarray(extensions_nm)[mask], np.asarray(forces_pn)[mask],
        p0=(contour_guess_nm, 50.0), maxfev=20000,
    )
    err = np.sqrt(np.diag(pcov))
    return {"contour_length_nm": float(popt[0]), "contour_sd": float(err[0]),
            "persistence_length_nm": float(popt[1]), "persistence_sd": float(err[1]),
            "n_points_used": int(mask.sum())}


def odijk_salt_dependence(ionic_strength_mM, lp0_nm=45.0, temperature=298.15):
    """OSF electrostatic contribution. Valid above ~10 mM; overestimates the rise
    below that."""
    i = np.asarray(ionic_strength_mM, float) * 1e-3  # M
    bjerrum_nm = 0.7
    debye_nm = 0.304 / np.sqrt(i)  # nm, monovalent
    a_nm = 1.0  # effective charge spacing along the duplex
    return lp0_nm + bjerrum_nm * debye_nm**2 / (4.0 * a_nm**2)
```

## Supercoiling

A closed circular or torsionally constrained duplex has a fixed linking number $Lk = Tw + Wr$, so over- or underwinding partitions between twist and writhe. The partition depends on tension.

Below about 0.5 pN, twist is absorbed by plectonemes — interwound superhelices — and the torque reaches a near-constant plateau once plectoneme formation begins, because adding more linking number extends the plectoneme at constant torque rather than increasing the twist. Reported plateau torques are about 5-8 pN·nm at 0.5 pN and about 1 pN·nm at 0.25 pN. Above about 1 pN the negatively supercoiled branch denatures rather than buckling, which produces the characteristic asymmetric "hat curve" in magnetic tweezers: extension falls symmetrically with $\pm$ turns at low force, and asymmetrically at high force. These values are standard literature figures and were not verified against primary sources here.

The biological consequence is that negative supercoiling, the physiological state in bacteria, stores free energy that assists strand separation at promoters and origins — the hat curve's asymmetric branch is the mechanism.

Supercoiling also couples to recognition. Supercoiling has been reported to alter Cas9 off-target discrimination for both nicking and cleavage (bioRxiv 10.64898/2026.04.01.715559), which links duplex mechanics directly to editing specificity (Ch. 234).

## Non-canonical structures

**G-quadruplexes** form from four guanine tracts stacking as Hoogsteen-bonded tetrads around a central monovalent cation, strongly stabilized by K$^+$. Topologies vary — parallel, antiparallel, hybrid — and depend on loop length and cation. Reported optical-tweezer unfolding forces are typically 20-40 pN at about 100 nm/s loading, with human telomeric G4 stability around 3-7 kcal/mol by topology; unverified here.

**i-motifs** are the cytosine counterpart, built on hemiprotonated C·C$^+$ pairs with a pK$_a$ near 6.5, so they require acidic pH, molecular crowding or negative superhelical stress. Reported unfolding forces are lower, about 5-25 pN.

Both show substantial hysteresis in force spectroscopy (Ch. 591), meaning unfolding and refolding curves do not coincide, so equilibrium fitting is invalid and Jarzynski or Crooks fluctuation-theorem analysis is required instead (Ch. 239).

## Force-field deficiencies

Nucleic acid force fields are the least reliable component of biomolecular simulation, and the failure is well documented rather than suspected. The reference assessment combines about 2.5 ms of standard MD with 1.2 ms of enhanced sampling on the UUCG RNA tetraloop and other systems (Mlýnský, Šponer et al., bioRxiv 2024.10.08.617195; PMC12020377). The experimental reference for the 8-mer is a native population of 75-94% and $\Delta G^\circ_{\text{fold}}$ between −1.6 and −0.7 kcal/mol.

| Force field | UUCG tetraloop outcome |
|---|---|
| OL3 (ff99bsc0$\chi_{\text{OL3}}$) | Native lifetime near 10 µs, no refolding; $\Delta G^\circ_{\text{fold}}$ +6.7 ± 0.2; native population 0.0% |
| OL3CP-gHBfix19 | Native state lost in all ten 20 µs runs |
| OL3CP-gHBfix21 | Best available: $\Delta G^\circ_{\text{fold}}$ 0.0 ± 0.6; native population 42.2-58.6% |
| DESRES | 4 of 10 kept native at 20 µs; $\Delta G^\circ_{\text{fold}}$ 5.1 ± 0.1; native 0.0%; collapses kink-turn 7 and the L1 stalk |
| DES-Amber | $\Delta G^\circ_{\text{fold}}$ 2.4 ± 0.8; kink-turn A-minor broken; L1 stalk collapses in ~500 ns; hairpins under-stabilized by 3-5 kcal/mol |
| OL3R2.7 | $\Delta G^\circ_{\text{fold}}$ 7.4 ± 0.2, native 0.0% — stabilizes the fold *kinetically* but not thermodynamically; considerable sampling of spurious intercalated structures |
| CHARMM36 | G9 flips out within the first few ns; frequent loss of canonical stem pairs |
| CHARMM-Drude, AMOEBA (polarizable) | Reversible native loss with no refolding after G9 leaves its pocket; native not dominant |

The most important methodological finding in that work is not in the table. NMR $\chi^2$ agreement spanned 0.90 to 2.57 across simulations and **did not correlate well with loop dynamics** — so passing an NMR $\chi^2$ test does not validate an RNA force field. A paper reporting agreement with NMR observables has established that one forward-modelled average matches, which Ch. 246 explains is a weak constraint.

Two further results sharpen the picture. The kink-turn is a discriminating stress test (bioRxiv 2025.05.13.653794). And OPC and TIP4P-D water models **destabilize** structured RNAs (bioRxiv 2025.09.18.677163) — which is the exact water-model modification introduced to fix over-compaction of disordered proteins (Ch. 237). The fix for one problem is a liability for the other, and no single water model currently serves both.

Polarizable force fields do not resolve this. CHARMM-Drude and AMOEBA both lose the native state, which means the deficiency is not primarily a missing-polarization problem.

For DNA, OL21 with a hydrogen-bond modification produces spurious CH···O contacts in the human telomeric G-quadruplex (PDB 1KF1), including within the quadruplex stem. Sugar-pucker torsion refinement for AMBER DNA is an active correction (bioRxiv 2024.08.21.609021), and the C-to-A transition is a standard DNA force-field test (arXiv:2211.10711).

The Bergonzo and Cheatham tetranucleotide result — spurious intercalated states in r(GACC) and r(CCCC) — is the origin story for this whole literature; the specific populations were not verified here, but the Šponer and Mlýnský work independently confirms considerable sampling of spurious intercalated RNA structures for OL3R2.7.

## Coarse-grained alternatives

Where all-atom force fields fail at the thermodynamics, coarse-grained models parameterized directly on duplex thermodynamics perform better within their domain. oxDNA represents each nucleotide as a rigid body with stacking, hydrogen-bonding and excluded-volume interactions fitted to melting temperatures and mechanical properties. oxDNA2 provides sequence-averaged mechanics only; oxDNA3 adds sequence-dependent intrinsic curvature and elasticity (arXiv:2612.17236), which is the property that matters for nucleosome positioning and protein-induced bending.

The division of labour that follows: use coarse-grained models for mechanics, melting and large-scale structure, where they were parameterized; use all-atom for local interactions and interfaces, where they are adequate; and treat all-atom RNA folding free energies as unreliable regardless of force field.
