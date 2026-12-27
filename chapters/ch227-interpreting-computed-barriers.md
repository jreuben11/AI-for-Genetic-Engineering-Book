# Chapter 227 - Interpreting Computed Barriers

- [Conformational sampling dominates](#conformational-sampling-dominates)
  - [Why the spread is so large](#why-the-spread-is-so-large)
- [Electronic-structure sensitivity](#electronic-structure-sensitivity)
- [Semi-empirical methods](#semi-empirical-methods)
- [The experimental side](#the-experimental-side)
- [How to judge a published mechanism](#how-to-judge-a-published-mechanism)

A published enzyme mechanism arrives as a barrier in kcal/mol compared against an experimental value derived from $k_{\text{cat}}$. Agreement is reported as support for the mechanism. This chapter establishes what the error bars on both sides actually are, and the conclusion is that conformational sampling, not electronic structure, is the dominant error — which inverts the usual order of methodological concern.

## Conformational sampling dominates

The clearest documented cases come from a 2026 review that tabulated barrier spreads across starting conformations (Neves et al., *Chem. Sci.* 2026, 17:16108, doi 10.1039/d6sc02180h).

**HIV-1 protease:** 40 conformations drawn from replicate nanosecond MD gave activation free energies from **14.5 to 41.1 kcal/mol** — a spread of 26.6 kcal/mol. The apparent (averaged) barrier was 16.5 kcal/mol against an experimental 15.9. With an enlarged QM region and two candidate mechanisms, the range was 17.3-32.2 kcal/mol.

**HIV-1 integrase:** 5 snapshots gave 7.6 to 17.4 kcal/mol, a spread of about 10 kcal/mol.

A 26.6 kcal/mol spread is larger than the entire catalytic effect of most enzymes. A single-conformation barrier is therefore a sample from a distribution whose width exceeds the quantity being measured, and its agreement with experiment is close to uninformative.

The review's own guidance is that about ten starting conformations are often enough for a stable barrier estimate. On averaging schemes it distinguishes arithmetic, Boltzmann-weighted, minimum-energy and exponential averaging, and cites Ryde's result that **exponential averaging does not converge reliably**, because a few low-energy conformers dominate the sum — the same effective-sample-size pathology as in Ch. 212 and Ch. 222.

A verified glycosylation case makes the point with a mutant comparison. For a glycoside hydrolase under QM-cluster calculations at B3LYP-D3BJ/6-31G(d′)/CPCM, wild-type conformer A gives 19.5 kcal/mol against an experimental 19.1; the E217Q mutant's conformers span **26.5-34.6 kcal/mol** against an experimental 22.7-22.9 — an 8.1 kcal/mol conformer spread and an error of up to +11.7 kcal/mol on the mutant (Cheng and DeYonker, *Front. Chem.* 2022, 10:854318, doi 10.3389/fchem.2022.854318).

A figure circulates in secondary sources describing a glycosylation barrier ranging across roughly 9 to 28 kcal/mol over 19 enzyme-substrate conformations. That specific case could not be located in the primary literature and should not be cited. The HIV-1 protease 40-conformation result and the glycoside hydrolase mutant case above carry the same argument and are verifiable.

### Why the spread is so large

A barrier is an exponential of a difference between two points on a high-dimensional surface, and the surface's shape depends on the positions of every active-site residue and water. Conformations differ in hydrogen-bond networks around the transition state, in the active-site electric field (Ch. 223), and in whether a catalytic water is present. Each is worth kcal/mol, and they compound.

This is also why the conformational and the electronic errors are not separable in practice: the QM region's electronic structure depends on the geometry it was given, so a converged level of theory on an unrepresentative conformation produces a well-converged wrong answer.

## Electronic-structure sensitivity

Functional and basis-set choice contribute less than conformational sampling but are not negligible, and for one class of reaction the mechanism of the error is identified.

For enzymatic Kemp elimination, DFT charge delocalization error is reported to determine computed activation barriers (Muriel-Olaya et al., *ChemBioChem* 2026, doi 10.1002/cbic.70468). The title claim is verifiable; the barrier spread across functionals and its dependence on the fraction of Hartree-Fock exchange were not, and the paper's own table should be consulted before quoting a number. The mechanism is understandable from first principles: Kemp elimination moves charge from a localized to a delocalized distribution, and functionals with insufficient exact exchange over-stabilize delocalized densities, lowering the barrier systematically.

That generalizes. Any reaction whose transition state differs from its reactant in charge localization is sensitive to the exact-exchange fraction, and the sign of the error is predictable from the direction of delocalization. Reactions involving charge separation, radical character or metal-centred redox (Ch. 230) are the sensitive classes.

## Semi-empirical methods

The frequently repeated claim that semi-empirical methods systematically underestimate barriers is not supported in that general form. The review position is that AM1, PM6 and SCC-DFTB have been used with a good degree of success and are not universally transferable.

The verified failures are specific. PM6/MM barriers on Kemp eliminases were significantly worse than ML/MM relative to experiment, with the exact values in a figure rather than the text (Lear et al., bioRxiv 10.64898/2026.09.14.751485). GFN2-xTB was rejected outright as a $\Delta$-machine-learning base method for ribozymes because of SCF convergence failures on the hepatitis delta virus ribozyme and under-sampling of highly negative regions. And raw DFTB3 force RMSE on nucleic-acid-enzyme reactions was 5.22 kcal/mol/Å against 0.25 for the corrected potential (McCarthy et al., *JCTC* 2026, 22(20):11037).

The usable summary: semi-empirical methods are adequate for sampling and inadequate for the final energetics, which is exactly the division of labour that $\Delta$-machine-learning and reference-potential schemes formalize (Ch. 224, Ch. 225).

## The experimental side

The comparison target is also uncertain. A barrier from $k_{\text{cat}}$ via transition state theory assumes that the chemical step is rate-limiting, that the transmission coefficient is 1, and that the measured $k_{\text{cat}}$ corresponds to the modelled step. Each can fail.

If a conformational change or product release is rate-limiting, $k_{\text{cat}}$ reports that step and not the chemistry, so a computed chemical barrier *below* the $k_{\text{cat}}$-derived value may be correct. The diagnostic is a pre-steady-state burst: a burst phase with amplitude equal to the enzyme concentration indicates that chemistry is fast and a later step is rate-limiting.

Kinetic isotope effects, pH dependence and viscosity dependence are the standard discriminators. Published $k_{\text{cat}}$ values also vary by more than an order of magnitude for the same enzyme across laboratories (Ch. 228), which is 1.4 kcal/mol of uncertainty in the target before any of this.

```python
"""Barrier estimation from an ensemble of starting conformations.

Four averaging schemes with their failure modes. Exponential averaging is
included because it appears in the literature and because its effective sample
size usually shows it should not be used.
"""
import numpy as np

R_KCAL = 0.001987204259


def average_barriers(barriers_kcal, energies_kcal=None, temperature=298.15):
    """barriers_kcal: per-conformation activation free energies.
    energies_kcal: per-conformation reactant-state relative energies, if a
    Boltzmann weighting over starting conformations is intended."""
    b = np.asarray(barriers_kcal, float)
    kT = R_KCAL * temperature
    out = {
        "arithmetic": float(b.mean()),
        "minimum": float(b.min()),
        "spread": float(b.max() - b.min()),
        "n": int(b.size),
        "sem": float(b.std(ddof=1) / np.sqrt(b.size)) if b.size > 1 else float("nan"),
    }

    # Apparent barrier from rate averaging: average the rates, not the barriers.
    rates = np.exp(-b / kT)
    out["apparent_from_rate_average"] = float(-kT * np.log(rates.mean()))

    # Exponential (free-energy) averaging over conformations.
    w = np.exp(-b / kT)
    w_norm = w / w.sum()
    out["exponential"] = float(-kT * np.log(np.mean(np.exp(-b / kT))))
    out["exponential_relative_ess"] = float(1.0 / (b.size * np.square(w_norm).sum()))

    if energies_kcal is not None:
        e = np.asarray(energies_kcal, float)
        p = np.exp(-(e - e.min()) / kT)
        p /= p.sum()
        out["boltzmann_weighted"] = float(np.sum(p * b))
        out["boltzmann_relative_ess"] = float(1.0 / (b.size * np.square(p).sum()))
    return out


def barriers_needed(barriers_kcal, target_sem=1.0):
    """How many conformations are needed for a given standard error, from the
    observed spread. Reports the gap against what was actually sampled."""
    b = np.asarray(barriers_kcal, float)
    s = b.std(ddof=1)
    return {"observed_sd": float(s), "n_sampled": int(b.size),
            "n_for_target_sem": int(np.ceil((s / target_sem) ** 2))}
```

`exponential_relative_ess` is the diagnostic that disqualifies exponential averaging in most cases: with a 26 kcal/mol spread, the weight concentrates on the single lowest-barrier conformation and the relative ESS approaches $1/n$.

The `apparent_from_rate_average` entry is the physically correct aggregation when the conformations interconvert faster than the reaction: the measured rate is the average of the rates, so the apparent barrier is $-k_BT \ln \langle e^{-\beta\Delta G^\ddagger}\rangle$, which the HIV-1 protease result (16.5 against an experimental 15.9) exemplifies. When the conformations interconvert *slower* than the reaction, each contributes its own rate and the kinetics are not single-exponential — a distinction that should be checked before averaging.

## How to judge a published mechanism

Six questions, in descending order of how often they are the problem.

**How many starting conformations, and what was the spread?** A single-conformation barrier with no spread reported is uninterpretable, whatever the level of theory.

**How were conformations averaged?** Arithmetic averaging of barriers is not the apparent barrier; exponential averaging is dominated by outliers; Boltzmann weighting requires reactant-state energies on a consistent footing.

**Was the QM region converged?** A region-size series, preferably by a charge-shift criterion (Ch. 224).

**Is the chemical step rate-limiting?** If the paper compares a computed barrier to $k_{\text{cat}}$ without addressing this, the comparison may be against the wrong experimental number.

**Does the reaction involve a change in charge delocalization?** If so, the functional's exact-exchange fraction matters and a sensitivity check is required.

**Is the mechanism distinguished from alternatives by more than the barrier?** Two mechanisms within 3 kcal/mol are not distinguished by a calculation with a 5 kcal/mol error bar. Kinetic isotope effects, pH dependence, mutational effects on the barrier and the structure of the computed transition state all provide orthogonal evidence, and a mechanism supported by a barrier alone is a hypothesis.
