# Chapter 245 - NMR, HDX, and Solution Methods

- [Chemical shift prediction](#chemical-shift-prediction)
- [Relaxation and order parameters](#relaxation-and-order-parameters)
- [Automated assignment](#automated-assignment)
- [Hydrogen-deuterium exchange](#hydrogen-deuterium-exchange)
- [Small-angle scattering](#small-angle-scattering)
- [Which measurement for which claim](#which-measurement-for-which-claim)

Solution methods report on molecules in solution at equilibrium, without a lattice or a vitrification step, and each reports a specific average over a specific timescale window (Ch. 206). Their value to the ensemble methods of this Part is as restraints and as validation, and using them correctly means knowing what each average contains.

## Chemical shift prediction

A chemical shift is exquisitely sensitive to local environment and therefore informative about structure, which makes shift prediction the basis of shift-based structure validation and of restrained modelling.

UCBShift is the reference modern predictor and its evaluation contains the most important methodological result in this area (Li, Bennett and Head-Gordon, *J. Biomol. NMR*; PMC8152569). RMSE in ppm on the uncurated 200-protein test set:

| Nucleus | SPARTA+ | SHIFTX2 | UCBShift |
|---|---|---|---|
| H | 0.51 | 0.44 | **0.31** |
| H$\alpha$ | 0.27 | 0.23 | **0.19** |
| C′ | 1.25 | 1.16 | **0.84** |
| C$\alpha$ | 1.16 | 1.05 | **0.81** |
| C$\beta$ | 1.35 | 1.27 | **1.00** |
| N | 2.72 | 2.40 | **1.81** |

On the low-homology test set of 100 proteins at under 30% identity to training, the advantage nearly vanishes:

| Nucleus | SPARTA+ | SHIFTX2 | UCBShift |
|---|---|---|---|
| H | 0.49 | 0.49 | 0.45 |
| H$\alpha$ | 0.27 | 0.26 | 0.26 |
| C′ | 1.16 | 1.20 | 1.14 |
| C$\alpha$ | 1.13 | 1.15 | 1.09 |
| C$\beta$ | 1.36 | 1.37 | 1.34 |
| N | 2.73 | 2.73 | 2.61 |

The decomposition explains it. The transfer module UCBShift-Y, which operates only where sequence and structural alignments to a known shift set exist, reaches H 0.21, H$\alpha$ 0.17, C′ 0.64, C$\alpha$ 0.57, C$\beta$ 0.67 and N 1.25 ppm. The pure machine-learning module UCBShift-X reaches H 0.44, H$\alpha$ 0.25, C′ 1.17, C$\alpha$ 1.08, C$\beta$ 1.28 and N 2.49 ppm — essentially SPARTA+ performance. **Essentially all of UCBShift's headline gain is homology transfer, not better physics.**

This is the same pattern as the kinetic-parameter leakage in Ch. 228 and the stability out-of-distribution gap in Ch. 218, and it recurs because the same mechanism produces it (Ch. 14): a model that can look up a near-neighbour does, and the lookup dominates the reported metric.

Two further cautions from the same paper. **Four of SHIFTX2's 61 original test proteins had 100% identity with its training set**, which may have inflated its published accuracy — so SHIFTX2's own reported values (H 0.17, H$\alpha$ 0.12, C′ 0.53, C$\alpha$ 0.44, C$\beta$ 0.52, N 1.12 ppm) are **not comparable** to the tables above. And the authors state they may be reaching the limit of accuracy achievable with extracted structural features plus alignment transfer, having found that more complex neural networks did not beat SPARTA+ and SHIFTX+ on their data. No disordered-protein evaluation was performed, and decoy discrimination was tested on only two proteins.

The practical consequence for ensemble validation: a predicted shift carries about 1 ppm of error for C$\alpha$ and about 2.6 ppm for N on a protein without close homologues, which bounds how tightly shifts can restrain an ensemble.

## Relaxation and order parameters

Lipari-Szabo model-free analysis factorizes a bond-vector autocorrelation into overall tumbling and an internal part with amplitude $S^2$ and effective correlation time $\tau_e$, fitted from $^{15}$N $R_1$, $R_2$ and heteronuclear NOE. $S^2 = 1$ is rigid and 0 isotropic, and the window is **picoseconds to nanoseconds** — motions faster than overall tumbling, with $\tau_c$ about 1-20 ns for a small protein.

The window is the thing most often ignored. $S^2$ is blind to microsecond-to-millisecond exchange, which is the regime of allostery, loop closure and most functional conformational change. CPMG relaxation dispersion, $R_{1\rho}$ and CEST report that regime, and they are the experiments that bear on the predictions of Part XXIV. A generative model validated against $S^2$ has been validated against fast local librations.

Residual dipolar couplings report orientational order integrated up to about milliseconds, which makes them a complementary restraint, at the cost of depending on the alignment medium. The formalism and the alignment-medium dependence were not verified against primary sources for this chapter.

## Automated assignment

Assignment — mapping peaks to atoms — is the bottleneck that kept NMR structure determination a specialist activity. ARTINA automates it end to end (Klukowski, Riek and Güntert, *Nat. Commun.* 2022, 13:6151).

Scope: **100 proteins, 1,329 2D/3D/4D spectra** at 5-20 per protein, across 25 experiment types, for proteins of 35-175 residues, with 26 datasets including 4D CC-NOESY.

Chemical-shift assignment, final refined cycle, medians: **all-atom 91.36%, backbone 97.22%, side-chain 88.04%**. The Results text gives averages of 90.39%, 96.03% and 86.50%, and the paper reports both without reconciling them. Weakest side chains: Lys and Arg at 79.97%, aromatics at 76.87%. **Without NOESY, on a 45-protein subset, side-chain accuracy falls from 86.00% to 73.70%.**

Structures: median backbone RMSD **1.44 Å** and heavy-atom 2.02 Å, distributed as 26% at or below 1 Å, 51% at 1-2 Å, 20% at 2-3 Å and 3% above 3 Å. Predicted-versus-actual RMSD has a mean deviation of 0.35 Å with $r = 0.77$, and the true RMSD never exceeded the predicted by more than 1 Å. Runtime is 4-20 hours per protein.

Failure modes: shift tolerances of 0.03 ppm for $^1$H and 0.4 ppm for $^{13}$C and $^{15}$N mean that larger deviations from multiple samples, pH changes, degradation or poor referencing "can be detrimental"; the authors state that ARTINA, like a human expert, will progressively miss real signals as spectral quality falls; errors concentrate in displaced terminal secondary structure and inaccurate loops; **for 2M47 the model-selection step ranked a 4.72 Å model above a 1.66 Å one** (the Figure 5 caption says 4.47 Å — the paper is internally inconsistent); restraint count correlates only weakly with RMSD at $r = -0.38$; and 4D CC-NOESY gave only a modest mean gain, from 1.88 to 1.73 Å.

The 2M47 failure is worth dwelling on. The method produced a correct model and did not select it. Automated pipelines in this area should report the ensemble of candidate models and the selection criterion, not only the selected model.

## Hydrogen-deuterium exchange

HDX-MS measures backbone amide exchange with solvent deuterium, reporting the free energy of local opening rather than a geometry. The timescale is milliseconds to hours, and the interpretation depends on the exchange regime: under EX2, exchange is slow relative to refolding and the protection factor reports an equilibrium constant; under EX1 it reports an opening rate.

PIGEON-FEATHER extracts site-resolved energetics (bioRxiv 10.1101/2024.08.04.606547). PIGEON resolves peptide identities from MS/MS through calibration correction, consensus matching by fragment coverage, removal of duplicates lacking fragment support, and user-selectable handling of co-eluting peptides. FEATHER is Bayesian: it fits **full isotopic mass envelopes** to assign per-residue $\Delta G_{\text{op}}$ by MCMC with peptide subtraction, log protection-factor swap-sampling, and optional structural and uptake priors.

The resolution claim is appropriately qualified: it is **not uniformly single-amide**. For *E. coli* DHFR, 86% of positions reached single-site resolution, 6% resolved as dipeptides, covering 92% of the sequence in total. On synthetic data, $R \approx 1$ across protein sizes, outperforming BayesianHDX, PyHDX, ExPfact and HDsite. On real data the agreements are lower: the two PIGEON modes agree at $R = 0.90$ on ecDHFR, singlicate against pooled at $R = 0.79$, and **FEATHER protection factors against a phenomenological model at only $R = 0.48$**.

Systems: synthetic, ecDHFR and human DHFR with and without inhibitor, and LacI with and without DNA and IPTG. Back-exchange from chromatography is corrected at each timepoint before the isotopic envelope is computed.

Limitations: multimodal distributions are unsupported, which excludes EX1 behaviour and bimodal populations; **EX2 at equilibrium is assumed**; prolines are excluded, having no amide hydrogen; peptide-level exchange is not quantitatively comparable between different sequences, so only absolute $\Delta G_{\text{op}}$ for structurally aligned regions can be compared; removing timepoints beyond 4 hours lowers $R$ by about 0.05; and free energies are reported in kJ/mol with no kcal/mol or RMSE figures given for real datasets.

## Small-angle scattering

SAXS and SANS report the orientationally averaged scattering of the solute, from which the radius of gyration (Guinier region), the pair-distance distribution $P(r)$ and the flexibility signature (Kratky plot) follow. The information content is low-dimensional — a handful of independent Shannon channels — so SAXS constrains overall size and shape and does not determine a structure.

This low information content is exactly why SAXS is useful as an ensemble restraint and dangerous as an ensemble validation: many different ensembles reproduce one scattering curve. The SAXS-FRET dispute of Ch. 237 turned on the forward model converting an ensemble to a curve, and the resolution came from making that conversion explicit.

Calculators (CRYSOL, FoXS, Pepsi-SAXS) differ in how they treat the hydration shell and the excluded volume, which are fitted parameters; two calculators on the same ensemble give different curves, and fitting those parameters per-ensemble absorbs ensemble error into the forward model. Their accuracy-versus-speed characteristics were not verified for this chapter.

```python
"""Forward models and the comparison statistic.

Comparing a predicted ensemble to a solution measurement requires a forward
model, and the chi-squared it produces conflates ensemble error with
forward-model error. These helpers make the ensemble average explicit.
"""
import numpy as np


def ensemble_chi_squared(predicted_per_member, weights, experimental, experimental_error):
    """Chi-squared of a weighted ensemble average against experiment.

    predicted_per_member: (n_members, n_observables). The average is taken over
    members BEFORE comparison, which is not the same as averaging per-member
    chi-squared - a nonlinear observable differs between the two.
    """
    p = np.asarray(predicted_per_member, float)
    w = np.asarray(weights, float)
    w = w / w.sum()
    avg = np.einsum("i,ij->j", w, p)
    y = np.asarray(experimental, float)
    s = np.asarray(experimental_error, float)
    residual = (avg - y) / s
    return {"chi_squared": float(np.sum(residual**2)),
            "reduced_chi_squared": float(np.sum(residual**2) / len(y)),
            "ensemble_average": avg, "residuals": residual}


def guinier_analysis(q, intensity, intensity_error=None, q_rg_max=1.3):
    """Rg from the Guinier region, with the qRg limit enforced.

    Fitting beyond qRg ~ 1.3 biases Rg; for a flexible chain the valid window is
    narrower still, which is one source of the SAXS/FRET discrepancy in Ch. 237.
    """
    q = np.asarray(q, float)
    i = np.asarray(intensity, float)
    rg = 20.0
    for _ in range(50):
        mask = (q * rg) <= q_rg_max
        if mask.sum() < 4:
            return {"rg_angstrom": float("nan"), "reason": "insufficient points in Guinier region"}
        slope, intercept = np.polyfit(q[mask] ** 2, np.log(i[mask]), 1)
        new_rg = float(np.sqrt(max(-3.0 * slope, 1e-12)))
        if abs(new_rg - rg) < 1e-3:
            rg = new_rg
            break
        rg = new_rg
    mask = (q * rg) <= q_rg_max
    slope, intercept = np.polyfit(q[mask] ** 2, np.log(i[mask]), 1)
    return {"rg_angstrom": rg, "i0": float(np.exp(intercept)),
            "n_points": int(mask.sum()), "q_rg_max_used": float((q[mask] * rg).max())}


def kratky(q, intensity, rg=None, i0=None):
    """Kratky plot. Dimensionless form where Rg and I0 are available.

    A folded globule gives a peak near qRg ~ 1.7; a disordered chain gives a
    plateau or rise, which is the qualitative flexibility readout.
    """
    q = np.asarray(q, float)
    i = np.asarray(intensity, float)
    if rg is None or i0 is None:
        return q, q**2 * i
    x = q * rg
    return x, (x**2) * i / i0


def order_parameter_from_ensemble(bond_vectors_per_member, weights=None):
    """S^2 from a weighted ensemble of bond vectors, (n_members, 3).

    Comparing this to an experimental S^2 tests the ps-ns amplitude only. An
    ensemble that matches S^2 has not been tested on us-ms exchange.
    """
    u = np.asarray(bond_vectors_per_member, float)
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    w = np.ones(len(u)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    m = np.einsum("t,ti,tj->ij", w, u, u)
    return float(0.5 * (3.0 * np.square(m).sum() - 1.0))
```

## Which measurement for which claim

| Claim about an ensemble | Appropriate measurement | What it does not test |
|---|---|---|
| Fast local flexibility amplitudes | NMR $S^2$ | Anything slower than tumbling |
| A minor state exists at a few percent | CPMG, CEST, $R_{1\rho}$ | Its geometry, without further modelling |
| Local stability and solvent accessibility | HDX-MS | Geometry; multimodal populations |
| Overall dimensions and shape | SAXS | Which of many ensembles is correct |
| A specific distance distribution | smFRET | The rest of the molecule |
| Discrete alternate rotamers | Room-temperature crystallography, qFit (Ch. 241) | Anything beyond about 2.0 Å resolution |
| Populations of large conformational states | Cryo-EM heterogeneity (Ch. 243) | Equilibrium weighting (Ch. 244) |

The mismatch to watch for is a method validated on the first row and claimed for the last.
