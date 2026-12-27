# Chapter 240 - Integrative Structural Biology

- [The Bayesian formulation](#the-bayesian-formulation)
- [The archive](#the-archive)
- [Sampling exhaustiveness](#sampling-exhaustiveness)
- [Reporting](#reporting)

No single experiment determines the structure of a large assembly. Crystallography gives atomic detail on fragments, cryo-EM gives the envelope and increasingly the detail, SAXS gives overall shape, crosslinking gives distance bounds between specific residues, and FRET gives distance distributions. Integrative modelling combines them into models with stated precision, and the methodological content is almost entirely about how that precision is established.

## The Bayesian formulation

Given data $D$ and a model $M$ comprising coordinates and nuisance parameters, the posterior is

$$p(M \mid D) \propto p(D \mid M) \, p(M)$$

The likelihood encodes each experiment's forward model and its uncertainty; the prior encodes excluded volume, connectivity, known subcomplex structures and any other physical restraint. Sampling the posterior yields an ensemble of models consistent with everything, and the spread of that ensemble is the answer's precision.

Nuisance parameters are what make the formulation work rather than merely sound rigorous. A crosslink restraint carries an uncertainty, a false-positive rate and a crosslinker length; treating these as unknowns to be inferred rather than as fixed constants lets the data determine how much to trust each restraint. The Integrative Modeling Platform exposes them explicitly: crosslink metadata in the archive includes the threshold, the psi and the two sigma parameters alongside the observed distance (Vallat et al., *Nucleic Acids Res.* 2026, 54(D1):D489-D498).

## The archive

PDB-Dev was unified with the PDB and renamed **PDB-IHM** in 2024. Integrative entries now receive PDB accession codes and live in the `pdb_ihm` archive directory, with legacy PDB-Dev identifiers retained in the mmCIF `database_2` category. Entries are flagged by `_struct.structure_determination_methodology = "integrative"`.

The data standard is **IHMCIF**, a PDBx/mmCIF extension covering multiscale, multistate and ordered-state models plus spatial restraints from 3DEM, crosslinking mass spectrometry, FRET, small-angle scattering and EPR, together with references to external data. Each entry carries two validation reports, full and summary, generated following wwPDB Integrative/Hybrid Methods Task Force recommendations.

One figure from that paper deserves attention for what it implies about the boundary between integrative and conventional structures. A preliminary analysis of 2023 publications suggested that **about 25% of lower-resolution (better than 3.5 Å) 3DEM PDB structures may actually be integrative** — that is, they used additional data without being deposited as integrative. The authors call this a likely overestimate. Either way, the practice is more widespread than the archive category suggests, which is an argument for reading the methods rather than the deposition category.

The roadmap has a PDB-IHM beta archive planned, with extended PDB identifiers becoming primary by 2028.

## Sampling exhaustiveness

The central methodological question is whether the model ensemble reflects everything consistent with the data or only what the sampling happened to find. A four-test protocol answers it, implemented as `IMP.sampcon` (Viswanath, Chemmama, Cimermancic and Sali, *Biophys. J.* 2017, 113(11):2344-2353).

**Test 1, convergence of the best score.** Resample score subsets at 20, 40, 60, 80 and 100% and check that the mean best score converges.

**Test 2, similarity of score distributions.** Two-sample Kolmogorov-Smirnov between two independent samples; pass if $p > 0.05$, or if $p < 0.05$ with effect size $D < 0.30$.

**Test 3, proportional cluster membership.** A $\chi^2$ test for homogeneity of proportions across the two samples, with effect size Cramér's $V = \sqrt{\chi^2/n}$. Pass requires $p > 0.05$ and **$V < 0.10$**, with clusters holding fewer than 10 models per sample dropped and at least 80% of models retained.

**Test 4, structural similarity.** Cross-correlation of the two samples' localization density maps, per cluster.

Precision is then defined operationally. **Sampling precision** is the radius of the *finest* threshold-based clustering — Daura-style on pairwise RMSD, stepped in 2.5 Å increments — at which test 3 passes. **Cluster precision** is the weighted RMSF of cluster members, empirically about 1.4 times the sampling precision.

The benchmark makes the numbers concrete. On PDB 1AVX: 3,369 good-scoring models split 1,896 and 1,473; KS $D = 0.02$; an RMSD range of 0.43-42.93 Å scanned; **sampling precision 12.93 Å** at $p = 0.3$ and $V = 0.0$ with 98.7% of models in the contingency table. At 10.4 Å the test fails, at $p = 0.0$ and $V = 0.1$. Test 4 density cross-correlation was 0.99 in all three clusters.

Validation against exhaustive enumeration is the part that establishes the protocol's meaning: **506 of 510 (99.2%)** enumerated good-scoring ZDOCK models fall within the sampling precision of a significant cluster centre, and the four exceptions are less than one grid spacing (about 1.2 Å) beyond. Across other cases, coverage reached 100%, with the largest shortfalls 1.52 Å (1I2M), 3.96 Å (1SYX), 1.56 Å (2IDO) and 0.96 Å (7CEI).

The authors' own limitation is the one to quote: passing is **necessary but not sufficient** for exhaustive sampling, and the protocol does not apply to non-stochastic methods or to methods too expensive to generate enough independent models.

```python
"""Sampling exhaustiveness tests for an integrative model ensemble.

These are the tests that convert a set of models into a precision figure.
Passing is necessary, not sufficient: two samples can agree because both
missed the same region.
"""
import numpy as np
from scipy.stats import ks_2samp, chi2_contingency


def score_convergence(scores, fractions=(0.2, 0.4, 0.6, 0.8, 1.0), n_resamples=100, rng=None):
    """Mean best score over resampled subsets. Should plateau."""
    rng = np.random.default_rng() if rng is None else rng
    s = np.asarray(scores, float)
    out = {}
    for f in fractions:
        k = max(1, int(f * len(s)))
        bests = [s[rng.choice(len(s), k, replace=False)].min() for _ in range(n_resamples)]
        out[f] = {"mean_best": float(np.mean(bests)), "sd": float(np.std(bests))}
    return out


def score_distribution_test(scores_a, scores_b):
    """Test 2: KS between two independent samples' score distributions."""
    res = ks_2samp(np.asarray(scores_a, float), np.asarray(scores_b, float))
    return {"ks_d": float(res.statistic), "p_value": float(res.pvalue),
            "pass": bool(res.pvalue > 0.05 or res.statistic < 0.30)}


def cluster_population_test(labels_a, labels_b, min_models_per_sample=10):
    """Test 3: chi-squared homogeneity of cluster proportions, with Cramer's V."""
    a = np.asarray(labels_a)
    b = np.asarray(labels_b)
    clusters = sorted(set(a.tolist()) | set(b.tolist()))
    table, kept = [], []
    for c in clusters:
        na, nb = int((a == c).sum()), int((b == c).sum())
        if na >= min_models_per_sample and nb >= min_models_per_sample:
            table.append([na, nb])
            kept.append(c)
    if len(table) < 2:
        return {"pass": False, "reason": "fewer than two sufficiently populated clusters"}
    table = np.array(table)
    chi2, p, _, _ = chi2_contingency(table)
    n = table.sum()
    v = float(np.sqrt(chi2 / n))
    retained = float(n / (len(a) + len(b)))
    return {"chi2": float(chi2), "p_value": float(p), "cramers_v": v,
            "fraction_retained": retained, "clusters_tested": kept,
            "pass": bool(p > 0.05 and v < 0.10 and retained >= 0.80)}


def sampling_precision(rmsd_matrix, labels_a_indices, labels_b_indices,
                       step=2.5, max_threshold=None):
    """Finest clustering threshold at which test 3 passes, in Angstrom.

    Cluster precision is empirically about 1.4x this value.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    d = np.asarray(rmsd_matrix, float)
    z = linkage(squareform(d, checks=False), method="average")
    thresholds = np.arange(step, (max_threshold or d.max()) + step, step)

    for t in thresholds:
        labels = fcluster(z, t=t, criterion="distance")
        result = cluster_population_test(labels[labels_a_indices], labels[labels_b_indices])
        if result.get("pass"):
            return {"sampling_precision_angstrom": float(t),
                    "estimated_cluster_precision": float(1.4 * t),
                    "test_result": result}
    return {"sampling_precision_angstrom": None,
            "reason": "no threshold up to the maximum passed; sampling is not exhaustive"}
```

## Reporting

Three quantities belong in any integrative structure report, and their absence is the usual deficiency.

The **sampling precision**, with the test that established it. A model reported with coordinates and no precision figure is an unsupported assertion about one member of an ensemble.

The **restraint inventory**, with each experiment's forward model, uncertainty treatment and whether its nuisance parameters were inferred or fixed.

**Cross-validation of restraints** — held-out data not used in the modelling. Reproducing the data you fitted is not evidence (Ch. 246).

The precision figures above also set expectations: 12.93 Å sampling precision on a two-protein complex benchmark is typical, not poor. Integrative models of large assemblies are routinely precise to tens of ångströms, which is adequate for architecture and inadequate for mechanism at the level of a side chain. A paper that illustrates such a model with an all-atom rendering invites a misreading, and the localization density rather than a single representative structure is the honest depiction.
