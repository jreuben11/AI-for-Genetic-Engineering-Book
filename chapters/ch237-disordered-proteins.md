# Chapter 237 - Disordered Proteins

Roughly a third of eukaryotic proteome residues are in regions that do not fold, and their function depends on the ensemble rather than on a structure. A disordered region is described by distributions — of radius of gyration, of end-to-end distance, of transient secondary structure and contact — and the sequence-to-ensemble map is the prediction problem.

## Polymer scaling

A disordered chain's dimensions follow a scaling law in chain length:

$$R_g = R_0 N^{\nu}$$

The exponent $\nu$ reports the solvent quality: $\nu \approx 0.59$ in good solvent (self-avoiding walk), $\nu = 0.5$ at theta conditions where chain-chain and chain-solvent interactions balance, $\nu \approx 1/3$ for a collapsed globule. Most intrinsically disordered regions in water sit at $\nu \approx 0.50$ to 0.56, and $\nu$ correlates strongly with charge decoration — the $\kappa$ patterning parameter, sequence charge decoration, fraction of charged residues and net charge per residue. These are standard literature values and were not verified against primary sources here.

The physical content is that charge patterning, not just composition, sets dimensions. Two sequences with identical amino-acid composition but with charges segregated into blocks rather than mixed differ substantially in $R_g$, because segregated charges attract across the chain.

## The SAXS-FRET controversy

Two measurements of the same quantity disagreed for a decade, and the resolution is the most instructive case in this chapter about forward models.

FRET generally showed denaturant-induced expansion of unfolded and disordered chains; most SAXS studies found no statistically significant change in $R_g$. One influential SAXS analysis reported a scaling exponent $\nu \approx 1/2$ in water rising to about 3/5 in denaturant, with measured $\nu$ in water and low denaturant of 0.48-0.54 and $R_g$ increasing 10-20% depending on sequence, and argued that hydrophobic fluorophores compact the chain (Riback et al., *Science* 2017, 358:238-241).

The rebuttal made three points (Best, Zheng, Borgia, Schuler et al., *Science* 2018, 361:eaar7101). Those $\nu$ values fall within the range already obtained by ensemble refinement of prior FRET data. Earlier SAXS underestimated expansion because the unfolded state of a foldable sequence is only accessible above a denaturant threshold, and Guinier $R_g$ extraction for disordered chains is difficult. And **polymer models overstate $\Delta R_g$ relative to what FRET measures, because $R_g$ changes less than the end-to-end distance that FRET actually reports** — so comparing the two requires a model converting between them, and the conversion is where the discrepancy lived. Only extremely hydrophobic dyes cause additional compaction; commonly used hydrophilic dyes agree with SAXS.

The stated consensus: after ensemble refinement, SAXS and FRET on the same proteins give consistent distributions within statistical error.

The general lesson is the one Ch. 246 formalizes. This was a disagreement about forward models and observable-to-ensemble inversion, not about raw data. Both experiments were correct about what they measured; the dispute was over what each measurement implies about the ensemble, and resolving it required making the inversion explicit. A continuum-scattering-model analysis makes the remaining modelling error quantitative and notes that force fields tuned to describe folded proteins predict overly compact structures for disordered proteins (arXiv:2404.07289).

## Simulation

### All-atom

Standard protein force fields produce IDP ensembles that are too compact, because they were parameterized on folded proteins where the relevant balance is protein-protein rather than protein-water. Two fixes are in use: a99SB-disp, paired with its own TIP4P-D-like water, and CHARMM36m with increased protein-water Lennard-Jones $\epsilon$ — the "water scaling" correction.

Both were parameterized partly on IDP radii of gyration, and both carry a documented cost elsewhere: OPC and TIP4P-D water models **destabilize structured RNAs** (bioRxiv 2025.09.18.677163; Ch. 232). The water modification that expands disordered proteins also loosens RNA tertiary structure, and no current water model serves both. A simulation of a protein-RNA complex with a disordered region therefore has no correct water model available, which should be stated when one is chosen.

### Coarse-grained

Residue-level models are the practical tool. CALVADOS is the reference lineage, with an OpenMM implementation covering the family (arXiv:2504.10408); CALVADOS 3 extends to multi-domain proteins, and AF-CALVADOS uses AlphaFold models to define rigid domains for proteome-scale multi-domain simulation (bioRxiv 2025.10.19.683306; *Protein Science* 2026, doi 10.1002/pro.70694). Mpipi is the competing residue-level field, with explicit $\pi$-$\pi$ and cation-$\pi$ terms in a Wang-Frenkel functional form.

Both assign each residue a "stickiness" parameter plus charge, with electrostatics by a Debye-Hückel term. The stickiness scale is the model: it is fitted to reproduce single-chain dimensions and condensate properties, and it is where the chemistry enters. Work on a stickiness scale for disordered proteins continues (10.64898/2026.01.25.701651), as does cross-taxon work on architecture-independent generalization (10.64898/2026.08.18.745604).

Three documented limitations apply to all of them.

**Coarse-grained time is not physical time.** Removing fast degrees of freedom removes the friction they supplied, so dynamics are accelerated by a system-dependent factor. The rescaling needed differs between single-molecule and condensate regimes (10.64898/2026.09.01.748708), which means one factor cannot serve both — directly relevant to the dynamics claims in Ch. 238.

**Interaction range matters and is not well constrained.** Tuning the interaction range changes aggregation behaviour; the magnitude of the effect reported for synapsin (10.64898/2026.08.16.745062) could not be verified from the available abstract and should be checked against the preprint before being quoted.

**Martini 3 has limitations for long disordered proteins** specifically (10.64898/2026.07.17.739185), so a model's performance on short IDRs does not transfer to long ones.

```python
"""Ensemble descriptors for a disordered region.

Scaling exponent, the Rg-to-end-to-end relationship at the centre of the
SAXS/FRET dispute, and the charge-patterning parameters that predict dimensions.
"""
import numpy as np
from scipy.optimize import curve_fit

KYTE_DOOLITTLE_POSITIVE = set("KR")
KYTE_DOOLITTLE_NEGATIVE = set("DE")


def radius_of_gyration(coords: np.ndarray) -> np.ndarray:
    """Rg per frame from (n_frames, n_residues, 3) coordinates."""
    c = coords - coords.mean(axis=1, keepdims=True)
    return np.sqrt(np.mean(np.sum(c**2, axis=-1), axis=1))


def internal_scaling_exponent(coords: np.ndarray, min_sep: int = 5):
    """Fit nu from internal distances: <R_ij> = R0 |i-j|^nu.

    Internal scaling uses every subchain and is better conditioned than fitting
    Rg across a set of different proteins, which confounds nu with composition.
    """
    n = coords.shape[1]
    seps, means = [], []
    for s in range(min_sep, n):
        i = np.arange(0, n - s)
        d = np.linalg.norm(coords[:, i + s, :] - coords[:, i, :], axis=-1)
        seps.append(s)
        means.append(d.mean())
    seps = np.array(seps, float)
    means = np.array(means, float)
    popt, pcov = curve_fit(lambda x, r0, nu: r0 * x**nu, seps, means, p0=(5.5, 0.55))
    return {"R0": float(popt[0]), "nu": float(popt[1]),
            "nu_sd": float(np.sqrt(np.diag(pcov))[1]),
            "solvent_quality": "good" if popt[1] > 0.56 else
                               "theta" if popt[1] > 0.48 else "poor"}


def rg_to_end_to_end_ratio(coords: np.ndarray):
    """<Ree^2>/<Rg^2>. Equals 6 for an ideal chain; deviations report how far the
    chain is from Gaussian. FRET reports Ree and SAXS reports Rg, so this ratio
    is the conversion that the SAXS/FRET dispute turned on."""
    rg = radius_of_gyration(coords)
    ree = np.linalg.norm(coords[:, -1, :] - coords[:, 0, :], axis=-1)
    return {
        "mean_rg": float(rg.mean()), "mean_ree": float(ree.mean()),
        "ratio_of_mean_squares": float(np.mean(ree**2) / np.mean(rg**2)),
        "ideal_chain_value": 6.0,
    }


def charge_patterning(sequence: str):
    """kappa-like descriptors: fraction charged, net charge per residue, and
    sequence charge decoration, which reports blockiness."""
    s = sequence.upper()
    n = len(s)
    q = np.array([1.0 if c in KYTE_DOOLITTLE_POSITIVE else
                  -1.0 if c in KYTE_DOOLITTLE_NEGATIVE else 0.0 for c in s])
    fplus = float((q > 0).sum() / n)
    fminus = float((q < 0).sum() / n)

    scd = 0.0
    for i in range(1, n):
        for j in range(i):
            scd += q[i] * q[j] * np.sqrt(i - j)
    scd /= n

    return {
        "fraction_positive": fplus, "fraction_negative": fminus,
        "fraction_charged": fplus + fminus,
        "net_charge_per_residue": float(q.sum() / n),
        "sequence_charge_decoration": float(scd),
    }
```

Sequence charge decoration is negative for well-mixed charges and positive for segregated ones, and its sign predicts whether electrostatics expands or compacts the chain.

## Restrained ensemble generation

Where an ensemble must be consistent with measurement, the approach is to generate a broad prior ensemble and reweight it against SAXS, NMR residual dipolar couplings, paramagnetic relaxation enhancements or chemical shifts. ENSEMBLE and Bayesian maximum entropy (BME) are the established tools, and the Protein Ensemble Database (PED) is the deposition resource. The machinery and its overfitting diagnostics are Ch. 246; the key point here is that a restrained ensemble reproduces its restraints by construction and so cannot be validated by them.

## Sequence-to-ensemble prediction

ALBATROSS and SPARROW predict ensemble dimensions directly from sequence, trained on simulated ensembles. The accuracy ceiling is therefore the coarse-grained model that generated the training data, which is the same inheritance problem as in Ch. 209: a model trained on simulation output cannot exceed the simulation except by accident.

For proteome-scale screening — identifying which regions are expanded, which are compact, which are likely to phase separate (Ch. 238) — this is adequate and fast. For a quantitative ensemble of one protein, the chain runs back through the coarse-grained model's stickiness scale to the experiments that fitted it, and the uncertainty at each stage compounds.
