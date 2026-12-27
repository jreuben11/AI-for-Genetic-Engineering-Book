# Chapter 217 - Binding Kinetics

- [Why rates are harder than free energies](#why-rates-are-harder-than-free-energies)
- [Measured accuracy of computed *k*<sub>off</sub>](#measured-accuracy-of-computed-k_textoff)
- [The methods](#the-methods)
- [Kinetic selectivity as a design objective](#kinetic-selectivity-as-a-design-objective)

Affinity is a ratio of rates, $K_d = k_{\text{off}}/k_{\text{on}}$, and the two factors are independently tunable. Two compounds with identical $K_d$ can differ hundred-fold in residence time $\tau = 1/k_{\text{off}}$, and for a target whose occupancy must persist after the free drug has cleared, residence time is the property that matters. Making $k_{\text{off}}$ a design objective requires computing it, which is harder than computing a free energy by a wide margin.

## Why rates are harder than free energies

A free energy is a ratio of state populations and depends only on the endpoints. A rate depends on the barrier between them, which is a measure-zero region of configuration space that equilibrium sampling visits rarely by construction. Transition state theory gives

$$k = \kappa \frac{k_B T}{h} e^{-\beta \Delta G^\ddagger}$$

with the transmission coefficient $\kappa \le 1$ correcting for barrier recrossing. Three error sources compound. The barrier height enters exponentially, so a 1.4 kcal/mol error is a factor of ten in the rate. The transmission coefficient requires committor analysis to compute and is routinely set to 1. And force fields are fitted to properties of minima, not of barrier tops, so there is no reason to expect the barrier to be as accurate as the well depth — the single most important structural reason that computed kinetics lag computed thermodynamics.

## Measured accuracy of computed $k_{\text{off}}$

The honest summary of this field comes from a review that tabulated predictions against experiment across methods and force fields (Ahmad et al., *Front. Mol. Biosci.* 2022, 9:899805). About one third of tabulated $k_{\text{off}}$ predictions land within an order of magnitude of experiment; for most cases the discrepancy is one to two orders of magnitude, regardless of method and force field.

Specific entries, as reported there:

| System and method | Computed $k_{\text{off}}$ (s$^{-1}$) | Experiment (s$^{-1}$) |
|---|---|---|
| Isoniazid, $\tau$RAMD | $2.8 \pm 3.7 \times 10^{-2}$ | $2.0 \pm 0.3 \times 10^{-2}$ |
| p38 inhibitor, metadynamics | $0.020 \pm 0.011$ | 0.14 |
| Benzene / T4 lysozyme, various | ~100-fold low | $950 \pm 20$ |
| Benzene / T4 lysozyme, SEEKR milestoning | $83 \pm 14$ | $600 \pm 300$ |
| Benzene / T4 lysozyme, MMVT-SEEKR | $174 \pm 9$ | $600 \pm 300$ |
| Benzene / T4 lysozyme, weighted-ensemble WEM | $791 \pm 197$ | $600 \pm 300$ |
| Benzene / T4 lysozyme, WExplore | one order high | $600 \pm 300$ |
| Benzene / T4 lysozyme, REVO | 2660 | $600 \pm 300$ |
| Trypsin-benzamidine, MSM | $131 \pm 109 \times 10^2$ | — |
| Trypsin-benzamidine, dcTMD | $270 \pm 40$ | — |
| Trypsin-benzamidine, AMS | $260 \pm 240$ | — |

Note the spread *within* one system: five methods on benzene/T4 lysozyme span 83 to 2660 s$^{-1}$ against a measured 600 ± 300. Method choice moves the answer by more than an order of magnitude on a system chosen for its simplicity.

The review names the causes: force fields fitted to minima rather than transition states, with CHARMM22 versus CHARMM36 — a difference of a few dihedral terms — changing benzene $k_{\text{off}}$; charge-redistribution corrections worth 1.9-4.7 kcal/mol; infrequent metadynamics requiring that no bias be deposited on the transition state, which is unverifiable in advance; MSM rate-matrix estimators differing by an order of magnitude on the same data. Almost all published studies are retrospective.

## The methods

**$\tau$RAMD** (random acceleration MD) applies a randomly directed force of fixed magnitude to the ligand centre of mass, re-randomized periodically, and measures the time to dissociate. It computes a *relative* residence time, not an absolute rate, and its usefulness rests on that relative ranking being preserved.

The calibration is the strongest result in the field. Across 94 N-terminal HSP90$\alpha$ inhibitors, relative residence times give $R^2 = 0.75$ with MAE 0.39 ± 0.06 log units on 80 compounds with outliers removed; an earlier 70-compound set gave $R^2 = 0.86$ with mean prediction uncertainty of 2.3$\tau$ (Kokh et al., *Front. Mol. Biosci.* 2019). The protocol: at least four equilibration replicas, each with 10-20 dissociation trajectories, random force 14 kcal mol$^{-1}$ Å$^{-1}$ re-randomized every 100 fs, stopping at 30 Å separation. The authors state that the dataset rather than model complexity limits accuracy.

Within one congeneric series with a consistent dissociation mechanism, $\tau$RAMD is a usable ranking tool. Across chemotypes with different exit routes, it is not, because the applied force selects whichever pathway offers least resistance to that force.

**Infrequent metadynamics** deposits bias slowly enough that the system remains in the basin between barrier crossings, then rescales the observed first-passage times by the accumulated bias. Validity requires that no bias lands on the transition state, which is checked post hoc by a Kolmogorov-Smirnov test against a Poisson distribution of escape times — a necessary condition that passing does not make sufficient.

**Milestoning and SEEKR** partition the reaction coordinate into cells bounded by milestones, run short trajectories within each, and compose the first-passage statistics. Markovian milestoning (MMVT) replaces the hard milestone crossing with a Voronoi tessellation. The method is efficiently parallel and its accuracy depends on the cell boundaries being placed so that trajectories decorrelate between them.

**Weighted ensemble** runs many replicas with weights, splitting replicas that advance along a progress coordinate and merging those that lag, so the total weight is conserved and the estimate remains unbiased. It makes no assumption about the reaction coordinate beyond needing one for binning, which is both its strength and the source of its failures.

The 2025 stress test is the entry to read before using it. On Eg5-ADP — a charged ligand, PDB 1II6 — 43.8 µs of aggregate sampling across 44 protocols left the authors unable to estimate rate constants from the pathways obtained (Bogetti et al., *ACS Omega* 2025, doi 10.1021/acsomega.5c03809). Four documented pathologies: RMSD alone is insufficient as a progress coordinate for a charged ligand, because electrostatic steering makes distance a poor proxy for progress; replicas become trapped in encounter-like states at 10-13 Å RMSD; *oversplitting* drives weights so low that steady state, a prerequisite for rate estimation, is never reached; and a merge rule that selected survivors by progress rather than weight created an unphysical fast track. Each is a tuning error that produces a plausible-looking result.

**Transition path sampling** harvests reactive trajectories by shooting from existing ones and accepting those that connect the basins, generating an unbiased ensemble of transition paths without a reaction coordinate. It is the method of choice for *mechanism*, since committor analysis on the harvested paths identifies which degrees of freedom actually control the crossing, and it is expensive enough that rates from it are reported for model systems.

```python
"""Residence time from an ensemble of dissociation trajectories.

Two estimators with different assumptions: the exponential-fit estimator
assumes single-exponential escape, which the KS test checks; the
Kaplan-Meier estimator handles trajectories that did not dissociate
within the simulation window and makes no shape assumption.
"""
import numpy as np
from scipy import stats


def exponential_residence_time(escape_times):
    """MLE of tau for single-exponential escape, with its standard error."""
    t = np.asarray(escape_times, dtype=float)
    tau = t.mean()
    return tau, tau / np.sqrt(len(t))


def poisson_check(escape_times, n_boot=2000, rng=None):
    """KS test of escape times against an exponential with the fitted mean.

    Required for infrequent metadynamics: a small p-value means bias was
    deposited on the transition state and the rescaled times are invalid.
    """
    rng = np.random.default_rng() if rng is None else rng
    t = np.asarray(escape_times, dtype=float)
    tau = t.mean()
    observed = stats.kstest(t, "expon", args=(0.0, tau)).statistic
    null = np.array([
        stats.kstest(rng.exponential(tau, len(t)), "expon", args=(0.0, tau)).statistic
        for _ in range(n_boot)
    ])
    return {"ks_statistic": float(observed), "p_value": float((null >= observed).mean()), "tau": float(tau)}


def kaplan_meier_residence_time(times, dissociated):
    """Median residence time with right-censoring for trajectories still bound.

    Reporting only the dissociated subset overestimates k_off, since the slowest
    ligands are exactly the ones that fail to dissociate in the window.
    """
    t = np.asarray(times, dtype=float)
    d = np.asarray(dissociated, dtype=bool)
    order = np.argsort(t)
    t, d = t[order], d[order]
    n_at_risk = len(t)
    survival, curve = 1.0, []
    for i, (ti, di) in enumerate(zip(t, d)):
        if di:
            survival *= (1.0 - 1.0 / n_at_risk)
        curve.append((ti, survival))
        n_at_risk -= 1
    median = next((ti for ti, s in curve if s <= 0.5), float("inf"))
    return {"median_residence_time": float(median), "curve": curve,
            "censored_fraction": float((~d).mean())}
```

The censoring point is practical and routinely mishandled: a campaign that runs 20 trajectories and analyses the 14 that dissociated has selected against slow dissociation, and the resulting $k_{\text{off}}$ is biased fast by an amount that grows with the censored fraction.

## Kinetic selectivity as a design objective

Two targets with similar binding sites can have different residence times for the same ligand if their dissociation pathways differ, and selecting on $k_{\text{off}}$ rather than $K_d$ can therefore discriminate where thermodynamics cannot. The mechanism is usually a gating motion on the exit route: a loop that must open for the ligand to leave, whose opening free energy differs between the targets.

This connects directly to Part XXIV. The exit pathway is a conformational transition of the protein, so a kinetic design objective is an ensemble property, and the cryptic-pocket and gating machinery of Ch. 213 is the structural vocabulary for it. It also explains why $\tau$RAMD's relative rankings transfer within a chemotype: the chemotype fixes the exit route, and what varies is the friction along it.

The design rule that follows from the error magnitudes in this chapter: use computed kinetics to rank within a series and to generate mechanistic hypotheses about the exit route, and do not use an absolute computed $k_{\text{off}}$ as a decision threshold. The measurement — surface plasmon resonance, stopped flow, or a washout assay — remains the only source of an absolute rate worth acting on.
