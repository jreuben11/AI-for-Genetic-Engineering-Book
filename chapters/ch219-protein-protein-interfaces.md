# Chapter 219 - Protein-Protein Interfaces

- [Hot spots](#hot-spots)
- [SKEMPI and the noise floor](#skempi-and-the-noise-floor)
- [Predicting ΔΔ*G* at interfaces](#predicting-deltadelta-g-at-interfaces)
- [Co-folding models as affinity predictors](#co-folding-models-as-affinity-predictors)
- [Coevolutionary signals and their limits](#coevolutionary-signals-and-their-limits)
- [Specificity against affinity](#specificity-against-affinity)

A protein-protein interface buries 1,200-2,000 Å$^2$ of surface in a typical complex, and the binding free energy is not distributed over it uniformly. A small subset of residues — hot spots — contributes most of the affinity, which is what makes interfaces targetable by small molecules and designable by substitution.

## Hot spots

Alanine scanning mutagenesis measures each residue's contribution as $\Delta\Delta G$ on substitution to alanine. The empirical pattern: a hot spot is conventionally a residue whose alanine substitution costs more than 2 kcal/mol, hot spots are a minority of interface residues, and they cluster rather than scatter — forming an O-ring geometry in which a solvent-excluded core of hot spots is surrounded by a rim of residues that contribute little individually but exclude water from the core.

The mechanistic content of the O-ring is that burial is a prerequisite for a polar interaction to be worth anything. A hydrogen bond at a solvent-exposed interface position competes with hydrogen bonds to water and nets close to zero; the same bond in a desolvated core nets several kcal/mol. This is why mutating a rim residue to alanine sometimes destroys a distant hot spot's contribution.

Tryptophan, arginine and tyrosine are over-represented among hot spots. The usual reading is that each combines large buried surface with directional interaction capacity — arginine can make bidentate hydrogen bonds and a cation-$\pi$ contact, tryptophan stacks and buries a great deal of nonpolar area.

## SKEMPI and the noise floor

SKEMPI 2.0 is the reference dataset: 7,085 mutations (about 6,187 unique) across 237 interactions, 345 PDB entries and 295 papers, with association and dissociation rates for 1,844 and $\Delta H$/$\Delta S$ for 443, plus 440 entries recording non-binding or a measurement limit (Jankauskaitė et al., *Bioinformatics* 2019, 35:462-469).

Two of its reported statistics should be read before any model trained on it. Standard errors on reported $K_d$ are about 50%, which is about 0.25 kcal/mol. And for 84% of 1,741 pairs measuring the same mutation in different papers, the $\Delta\Delta G$ values agree within 1 kcal/mol — meaning 16% do not. That is the noise floor: a predictor reporting RMSE below about 1 kcal/mol on this data is fitting disagreement between laboratories.

The composition biases matter as much. Protease-inhibitor, antibody-antigen and pMHC/TCR complexes make up almost half the data, and requiring a structure excludes complexes held together by disordered regions entirely (Ch. 237). A model's reported performance is a weighted average over those classes.

## Predicting $\Delta\Delta G$ at interfaces

Two 2025 evaluations give incompatible-looking pictures, and reconciling them is instructive.

A systematic evaluation on an independent set of 1,753 PPI mutations, of which 921 are antibody-antigen, reports Pearson correlation (PPI / antibody-antigen) of DDMut-PPI 0.4408 / 0.4701, Light-DDG 0.4372 / 0.4254, Prompt-DDG 0.3162 / 0.3822, GearBind 0.3105 / 0.2160, FoldX 5.0 0.0216 / 0.1789 and DDAffinity −0.0440 / −0.1467, with RMSE from 1.61 to 3.51 kcal/mol (Zhang et al., *Brief. Bioinform.* 2025, 26(6):bbaf645). No predictor exceeded $r = 0.5$. Five of eight systematically overestimate destabilization, consistent with about 61% of SKEMPI v2 being destabilizing mutations, and recall of stabilizing mutations below $-0.5$ kcal/mol is **under 0.1** — which is fatal for affinity maturation, the main application.

A second paper reports FoldX per-interface Pearson of 0.49 ± 0.03 on SKEMPI v2, with Flex ddG at 0.45 and its own STAB-ddG at 0.49; per-interface RMSE 1.63, 1.93 and 1.41, and overall RMSE 1.92, 3.98 and 1.72 (Deng et al., ICML 2025, arXiv:2507.05502). A FoldX-plus-STAB-ddG ensemble reaches 0.56 and 1.32. Runtime: 0.2 s against 210 s for FoldX and roughly 15 CPU-hours per mutation for Flex ddG.

The reconciliation is in the word *per-interface*. Pooling mutations across interfaces lets a model score well by learning which complexes are generally tolerant, and scores FoldX near zero because it has no such cross-interface calibration. Grouping by interface removes that confound and FoldX recovers to 0.49. The second paper argues explicitly that earlier work under-tuned FoldX and Flex ddG. The usable conclusion: per-interface correlation near 0.5 is the state of the art, pooled correlations are not comparable across papers, and a published comparison should state which it reports.

STAB-ddG's own limits: a static single backbone; RMSE rising from 0.94 kcal/mol for complexes under 150 residues to 1.50 for those under 1,000; multi-point mutation Spearman 0.42 against 0.69 for single points; and a TCR-mimic case study at Spearman 0.13 ± 0.39 over 30 points.

## Co-folding models as affinity predictors

Boltz-2 adds an affinity module to a co-folding architecture (bioRxiv 2025.06.14.659707). On a four-target FEP+ subset — CDK2, TYK2, JNK1, p38 — it reports average Pearson 0.66, with TYK2 at $R = 0.83$ against 0.95 for physics-based absolute binding FEP on the same set. On eight blinded Recursion assays, Pearson exceeded 0.55 on only three of eight. MF-PCBA enrichment factor is 18.4 at 0.5%. The cost claim is at least 1000× cheaper than FEP.

The stated limitations define the use case. Affinity varies strongly by assay for reasons the authors do not explain. Large conformational changes still fail. The affinity module handles no ions, no water and no multimeric partners. Crop size can exclude allosteric pockets. And the TYK2 screening results "might be optimistic."

For binder design specifically, ProtDBench makes the sharper point (ICML 2026, arXiv:2605.04118): on retrospective RFdiffusion binders, AF2 interface-score filtering gives precision 0.252 and recall 0.754, while Protenix-Mini gives 0.479 and 0.420, and no single verifier dominates coverage of the true binder space. Verifier choice, not design method, dominates reported success rates — which means a published binder-design hit rate is partly a statement about the filter used to select what was tested.

```python
"""Interface analysis: buried surface, contact decomposition and per-interface
evaluation of a ddG predictor.

Pooled correlation across interfaces is not comparable between papers.
Group by complex.
"""
import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis import contacts
from scipy.stats import pearsonr


def buried_surface_area(universe, sel_a: str, sel_b: str, probe: float = 1.4):
    """BSA in Angstrom^2 via Shrake-Rupley on each partner and the complex.
    Requires MDAnalysis >= 2.8 for the sasa analysis module."""
    from MDAnalysis.analysis.sasa import SASA

    a = universe.select_atoms(sel_a)
    b = universe.select_atoms(sel_b)
    ab = a + b
    s_a = SASA(a, probe_radius=probe).run().results.total_area
    s_b = SASA(b, probe_radius=probe).run().results.total_area
    s_ab = SASA(ab, probe_radius=probe).run().results.total_area
    return float(s_a + s_b - s_ab)


def interface_residues(universe, sel_a: str, sel_b: str, cutoff: float = 5.0):
    """Residues of A within cutoff of B, and vice versa."""
    a = universe.select_atoms(sel_a)
    b = universe.select_atoms(sel_b)
    near_a = universe.select_atoms(f"({sel_a}) and around {cutoff} ({sel_b})")
    near_b = universe.select_atoms(f"({sel_b}) and around {cutoff} ({sel_a})")
    return sorted(set(near_a.resids.tolist())), sorted(set(near_b.resids.tolist()))


def per_interface_evaluation(records):
    """records: iterable of dicts with keys 'complex', 'ddg_true', 'ddg_pred'.

    Returns the mean per-complex Pearson (the comparable statistic) alongside
    the pooled value (which is inflated by between-complex variance).
    """
    by_complex: dict[str, list[tuple[float, float]]] = {}
    for r in records:
        by_complex.setdefault(r["complex"], []).append((r["ddg_true"], r["ddg_pred"]))

    per = {}
    for name, pairs in by_complex.items():
        if len(pairs) < 3:
            continue
        t, p = map(np.array, zip(*pairs))
        if t.std() == 0 or p.std() == 0:
            continue
        per[name] = float(pearsonr(t, p).statistic)

    t_all = np.array([r["ddg_true"] for r in records], float)
    p_all = np.array([r["ddg_pred"] for r in records], float)
    return {
        "per_interface_mean_pearson": float(np.mean(list(per.values()))) if per else float("nan"),
        "per_interface_n": len(per),
        "pooled_pearson": float(pearsonr(t_all, p_all).statistic),
        "rmse": float(np.sqrt(np.mean((t_all - p_all) ** 2))),
    }
```

## Coevolutionary signals and their limits

Residues in contact across an interface coevolve, and the inter-protein coupling extracted from paired MSAs was the basis for complex prediction before end-to-end models. It remains the signal those models learn from, which bounds them: a complex whose partners have no shared evolutionary history — a designed binder, a host-pathogen interaction, an antibody-antigen pair — has no coevolutionary signal, and this is the structural reason antibody-antigen complexes remain the hardest class for co-folding models.

Paralogue matching is the practical difficulty. Pairing orthologues across two protein families requires deciding which copy in one species corresponds to which in another, and mispairing injects noise that looks like a weak coupling.

## Specificity against affinity

A binding site optimized for maximum affinity to one target tends to bind related targets well, because the features that confer affinity — shape complementarity, buried hydrophobic surface — are shared across homologues. Specificity requires *negative* design: features that are favourable for the target and unfavourable for competitors, which usually means a polar contact that the competitor cannot satisfy, paid for by a desolvation penalty that reduces absolute affinity.

The consequence is that affinity and specificity trade off, and that a design objective stated as affinity alone will produce promiscuous binders. Affinity maturation in vivo navigates this by selecting against self-reactivity as well as for antigen binding, which is a negative-design term the computational analogue usually lacks.

Two further considerations make the trade concrete. Hot spots inherited from a conserved core bind the whole family; specificity determinants sit at variable positions, which are typically at the rim where their individual $\Delta\Delta G$ contribution is small. And kinetic selectivity (Ch. 217) is a partial escape, since a ligand can achieve discrimination through $k_{\text{off}}$ on a gated exit route even where the thermodynamic sites are near-identical.
