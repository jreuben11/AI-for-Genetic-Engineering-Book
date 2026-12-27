# Chapter 222 - Free Energy Methods in Practice

Alchemical free-energy calculation is the most accurate structure-based affinity method in routine use, and its reported accuracy is quoted far more often than the conditions under which it was obtained. This chapter establishes what the numbers mean, what breaks them, and what a blind challenge shows when the same methods meet a problem nobody has tuned on.

## The construction

Relative binding free energy (RBFE) computes $\Delta\Delta G$ between two ligands by transforming one into the other in both the bound and the solvated state, closing a thermodynamic cycle:

$$\Delta\Delta G_{\text{bind}} = \Delta G_{\text{bind}}(L_2) - \Delta G_{\text{bind}}(L_1) = \Delta G_{\text{complex}}(L_1 \to L_2) - \Delta G_{\text{solvent}}(L_1 \to L_2)$$

The alchemical transformation proceeds through unphysical intermediates parameterized by $\lambda \in [0,1]$, with soft-core potentials to avoid singularities as atoms appear and disappear. Free-energy differences between adjacent $\lambda$ windows come from BAR or MBAR (Ch. 212).

Absolute binding free energy (ABFE) decouples the ligand from the site entirely, with restraints to keep it in place and an analytic correction for their removal plus the standard-state term. It needs no reference compound and no atom mapping, and it is harder: the perturbation is larger, the restraint treatment introduces its own error, and the protein must reorganize to the apo state within the simulation.

## What the accuracy figures mean

The familiar "about 1 kcal/mol" originates in Wang et al., *JACS* 2015, 137:2695-2703, which states that the RMSE of FEP/REST is about 1.1 kcal/mol, with per-system Table 2 values spanning 0.93-1.41 kcal/mol over 8 datasets and 199 ligands. The introduction claims over 200 ligands and 10 targets; cite the table.

The best-characterized current number comes from a much larger retrospective analysis: FEP+ over 1,237 ligands, 13 datasets and 13,732 pairwise predictions gives pairwise RMSE 1.25 kcal/mol [1.17, 1.33] and MUE 0.98 [0.91, 1.05]; edgewise RMSE 1.17 and MUE 0.91 (Ross et al., *Commun. Chem.* 2023, 6:222).

The same paper supplies the context that makes those numbers interpretable. A survey of experimental reproducibility gives pairwise RMSE 0.91 kcal/mol [0.83, 1.11] and MUE 0.67 — *between measurements of the same quantity in different laboratories*. And the distributional comparison: 57.5% of FEP+ predictions fall within 1 kcal/mol and 12.9% are off by more than 2, against 83.0% and 2.1% for experiment-versus-experiment.

So the method is roughly 40% worse than the measurement it predicts, and about one prediction in eight is wrong by more than 2 kcal/mol — a factor of 30 in $K_d$. A workflow that acts on individual predictions without regard to that tail will be badly surprised at a rate of about 13%.

### Open-source and force-field comparisons

Non-equilibrium switching with GAFF and CGenFF on the Merck/Schindler benchmark gives a consensus AUE of 1.1 kcal/mol [1.1-1.3] with Pearson 0.59, against FEP+ at AUE 1.1 and Pearson 0.66, over 552 computed and 526 analysed $\Delta\Delta G$ values (Gapsys et al., *JCIM* 2022). Note AUE, not RMSE: the two are not interchangeable and AUE is the smaller.

A broader open-force-field benchmark over 1,116 edges and 22 targets gives open force fields RMSE 1.7 [1.6-1.9] with MUE 1.2, OPLS3e/FEP+ 1.3, and a consensus 1.5 (Hahn et al., ChemRxiv 10.26434/chemrxiv-2023-ml7gd). The methodological choice there is worth adopting: raw $\Delta\Delta G$ with **no cycle-closure correction**, on the argument that corrections mask force-field error. Cycle closure improves reported statistics by redistributing error around a closed loop; it does not make any individual edge more accurate.

The OMSF 2025 industry benchmark covered a public set of 59 systems, 876 ligands and about 1,200 edges over more than 7,000 calculations, plus a private partner set of 37 systems and 864 ligands across 15 pharmaceutical partners. The text reports that FEP+ shows superior low-error performance over OpenFE while ranking metrics are much more similar, with the caveat that FEP+ was tuned per system and OpenFE used defaults, and that the error bars are not the same statistic — triplicate standard deviations against cycle-closure errors. The RMSE values exist only in figures and should not be quoted. One failure is worth recording: a PFKFB3 edge erred by more than 28 kcal/mol because an atom-mapping bug broke and created bonds. Setup errors, not sampling, produce the catastrophic tail.

### Absolute binding free energy at scale

A 2026 toolkit benchmark covers 43 targets and 859 ligands (998 configurations) curated from the Ross 2023 set, strictly zero-shot (Liu et al., arXiv:2603.22274). ABFE at 3-5 ns per window with three replicas commonly reaches Spearman about 0.6 and Kendall about 0.4, against FEP+ RBFE at 20 ns reaching about 0.7 and 0.5.

Two details are load-bearing. The errors are reported **debiased** — predictions mean-shifted per ligand series — which means raw ABFE carries a systematic offset the authors attribute to protein reorganization. An ABFE number quoted without stating whether it was debiased is not comparable. And convergence can be slow in a way that looks converged: for KRAS(G12D), MRTX1133's $\Delta G$ only stabilizes near 8 ns at about −24.7 kcal/mol, and a 10 ns protocol gives Spearman 0.76 and Kendall 0.64.

Water sampling produced the sharpest single result: on one system, deleting crystallographic waters moved Kendall's $\tau$ from −0.05 to 0.714 and RMSE from 2.39 to 1.10 kcal/mol. Buried waters that cannot exchange on the simulation timescale are a trapped degree of freedom, and whether they are present is a setup decision that dominates the result. AM1-BCC against ABCG2 charges showed no significant difference in the same study — the charge model was not the problem.

## Convergence diagnostics

Four quantities should accompany any reported alchemical result.

**Phase-space overlap** between adjacent $\lambda$ windows, from the MBAR overlap matrix. Poor overlap means the free-energy difference between those windows is estimated from the tail of a distribution. One published protocol uses an overlap parameter threshold $\alpha < 0.8$ together with a standard deviation over three repeats below 1.5 kcal/mol; converged edges by that criterion had $\sigma = 1.35$ kcal/mol against **2.54** for non-converged ones (Hahn et al.).

**Hysteresis** between forward and reverse transformations. Nonzero hysteresis is a direct measure of incomplete relaxation, and it cannot be removed by averaging the two directions.

**Cycle closure.** Around a closed loop of edges the free energies must sum to zero. Non-closure bounds the error. It should be reported as a diagnostic, not silently applied as a correction.

**Replicate spread.** Three independent repeats from different initial velocities. A single run reports precision of nothing.

```python
"""Alchemical analysis with the diagnostics that decide admissibility."""
import numpy as np
from pymbar import MBAR
from pymbar.other_estimators import bar


def mbar_free_energies(u_kln, n_k, kT_kcal=0.593):
    """u_kln: reduced potentials, (n_states, n_states, max_samples). Returns
    cumulative free energies in kcal/mol, their uncertainties, and the overlap matrix."""
    mbar = MBAR(u_kln.reshape(u_kln.shape[0], -1), n_k)
    res = mbar.compute_free_energy_differences()
    df = res["Delta_f"][0, -1] * kT_kcal
    ddf = res["dDelta_f"][0, -1] * kT_kcal
    overlap = mbar.compute_overlap()["matrix"]
    return df, ddf, overlap


def minimum_adjacent_overlap(overlap_matrix):
    """Smallest overlap between consecutive lambda windows. Below ~0.03 the
    intervening free-energy difference is estimated from distribution tails."""
    o = np.asarray(overlap_matrix, float)
    return float(min(o[i, i + 1] for i in range(len(o) - 1)))


def hysteresis(work_forward, work_reverse, kT_kcal=0.593):
    """Forward/reverse discrepancy. Nonzero means incomplete relaxation; averaging
    the directions hides it rather than fixing it."""
    fwd = bar(np.asarray(work_forward) / kT_kcal, np.asarray(work_reverse) / kT_kcal)
    exp_fwd = -kT_kcal * np.log(np.mean(np.exp(-np.asarray(work_forward) / kT_kcal)))
    exp_rev = kT_kcal * np.log(np.mean(np.exp(np.asarray(work_reverse) / kT_kcal)))
    return {
        "bar_kcal_per_mol": float(fwd["Delta_f"] * kT_kcal),
        "exponential_forward": float(exp_fwd),
        "exponential_reverse": float(exp_rev),
        "hysteresis_kcal_per_mol": float(abs(exp_fwd - exp_rev)),
    }


def cycle_closure_errors(edges):
    """edges: {(ligand_i, ligand_j): ddG}. Returns the closure residual of every
    independent 3-cycle, in kcal/mol."""
    nodes = sorted({n for e in edges for n in e})
    lookup = {}
    for (a, b), v in edges.items():
        lookup[(a, b)] = v
        lookup[(b, a)] = -v
    out = {}
    for i, a in enumerate(nodes):
        for b in nodes[i + 1:]:
            for c in nodes[nodes.index(b) + 1:]:
                if all(k in lookup for k in [(a, b), (b, c), (c, a)]):
                    out[(a, b, c)] = float(lookup[(a, b)] + lookup[(b, c)] + lookup[(c, a)])
    return out
```

## Blind challenges

Retrospective benchmarks are tuned on, consciously or not. The SAMPL series is the honest test, and its numbers are considerably worse.

Host-guest binding, where the receptor is a rigid synthetic macrocycle with no protonation ambiguity in the host and no conformational reorganization, should be the easy case. It is not. SAMPL7 TrimerTrip: 30 submissions from 6 groups, best ranked AMOEBA double-decoupling with BAR at RMSE 2.76 kcal/mol [1.83, 3.98], best overall non-ranked 1.58, category mean 4.15. SAMPL8: 51 submissions from 11 groups, cucurbit[8]uril best ranked RMSE 2.46 [1.26, 3.94], with other ranked methods at 3.77-6.64 and some predictions more than 8 kcal/mol too favourable; the Gibb deep-cavity cavitands best ranked DDM/AMOEBA/BAR at RMSE 0.88 and MAE 0.72. GAFF2 against Parsley differed by 3.00 kcal/mol RMS on CB8 alone. SAMPL9: WP6 best ranked RMSE 2.04 [1.17, 3.03] with the best overall being a docking score at RMSE 1.70 and $R^2 = 0.14$; cyclodextrins best ranked at RMSE 1.86 and MAE 1.60, with the ranked range extending to **27.26** kcal/mol and $R^2$ between 0.00 and 0.14.

The summary for the whole series: in host-guest blind tests the state of the art is roughly 1.5-2.5 kcal/mol RMSE with near-zero rank correlation — an order worse than congeneric protein-ligand RBFE on retrospective sets. Documented causes include slowly interconverting host conformers, poor replica mixing for charged guests, finite-size electrostatic artefacts, unmodelled guest pKa shifts on binding, and unparameterized elements (silicon guest G4 in OpenFF 2.0.0).

The reconciliation with the 1.25 kcal/mol figure is that congeneric RBFE on a well-behaved protein benefits from cancellation: the same protein, the same binding mode, the same waters, a small perturbation. Host-guest removes the protein and keeps the charges, and what remains is the part that does not cancel.

## What a reported FEP $\Delta\Delta G$ establishes

It establishes a prediction with an expected error around 1-1.3 kcal/mol *for a ligand pair in a congeneric series, at a site with an established binding mode, under a protocol validated on that target*. It does not establish anything about a different binding mode, a different protonation state, a change in buried water occupancy, or a scaffold hop, and it carries a roughly one-in-eight chance of being wrong by more than 2 kcal/mol.

A reproducible report names the force field and version, the water model, the charge model, the ion treatment and concentration, the protonation assignment and its source (Ch. 216), the handling of crystallographic waters, the $\lambda$ schedule and soft-core parameters, the sampling per window, the number of independent replicates, and the four diagnostics above. Ligand and protein preparation — the step responsible for the >28 kcal/mol outlier above — is where most irreproducibility actually lives.
