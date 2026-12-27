# Chapter 388 - Affinity Maturation and Specificity

- [The maturation problem](#the-maturation-problem)
- [Epistasis and the limits of additivity](#epistasis-and-the-limits-of-additivity)
- [Polyreactivity and off-target binding](#polyreactivity-and-off-target-binding)
- [Epitope binning](#epitope-binning)
- [Species cross-reactivity for toxicology](#species-cross-reactivity-for-toxicology)
- [Escape resistance for anti-infectives](#escape-resistance-for-anti-infectives)

## The maturation problem

A primary hit at 1 μM must usually reach 0.1–10 nM. That is 2–4 log units of affinity, or 3–5.5 kcal/mol, obtained by mutating a handful of interface residues. The search space for even 10 mutable positions over 19 alternatives is $20^{10}$; the experimental budget is 10²–10⁴ variants.

Three regimes, distinguished by the data available:

**Single-mutant scan then combine.** Make all single mutants at the interface (or a selected subset), measure each, and combine the beneficial ones. Relies on approximate additivity, which holds reasonably for spatially separated mutations and fails for contacting pairs. Origin-1's two-round protocol is this — a first round of single mutants relative to the parent, giving up to 68-fold improvement, then a second round combining beneficial singles into higher-order mutants, producing 14 sub-nanomolar binders from a micromolar parent (Ch. 386).

**Deep mutational scanning with display.** Yeast or phage display of a library covering all single mutants (and sometimes double mutants) of the CDRs, sorted by affinity, sequenced before and after. Gives a complete single-mutant fitness landscape in one experiment, which is the right input for a model.

**Model-guided iteration.** Train on measured variants, predict the next batch, measure, retrain. The batch size and the number of rounds are set by the assay throughput.

```python
import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel

def one_hot_variants(parent: str, variants, positions):
    """Encode variants relative to a parent at the mutable positions."""
    AA = "ACDEFGHIKLMNPQRSTVWY"
    aa_idx = {a: i for i, a in enumerate(AA)}
    X = np.zeros((len(variants), len(positions) * 20), dtype=float)
    for r, seq in enumerate(variants):
        for c, p in enumerate(positions):
            X[r, c * 20 + aa_idx[seq[p]]] = 1.0
    return X

def expected_improvement(mu, sigma, best, xi=0.01):
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (mu - best - xi) / sigma
        ei = (mu - best - xi) * norm.cdf(z) + sigma * norm.pdf(z)
    return np.where(sigma > 0, ei, 0.0)

def propose_batch(parent, measured_seqs, measured_dG, candidate_seqs,
                  positions, batch_size=96):
    """Batch Bayesian optimization over variants. dG in kcal/mol, higher
    is better (use -dG_binding so that maximization is the objective)."""
    Xtr = one_hot_variants(parent, measured_seqs, positions)
    Xte = one_hot_variants(parent, candidate_seqs, positions)
    kernel = (ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5)
              + WhiteKernel(noise_level=0.1))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                  n_restarts_optimizer=3).fit(Xtr, measured_dG)
    mu, sigma = gp.predict(Xte, return_std=True)
    ei = expected_improvement(mu, sigma, best=np.max(measured_dG))

    # Greedy batch with diversity: suppress candidates close to those picked
    picked, remaining = [], np.argsort(-ei).tolist()
    while len(picked) < batch_size and remaining:
        i = remaining.pop(0)
        if all(np.sum(np.abs(Xte[i] - Xte[j])) / 2 >= 1 for j in picked):
            picked.append(i)
    return [candidate_seqs[i] for i in picked], mu[picked], sigma[picked]
```

A Matérn kernel on one-hot features is a deliberately plain choice: with 10²–10³ measured variants, a Gaussian process on one-hot encodings is competitive with sequence models and gives calibrated uncertainty, which is what the acquisition function needs. Learned embeddings help when transferring across related campaigns, and hurt when their uncertainty is miscalibrated.

## Epistasis and the limits of additivity

The additive assumption is $\Delta\Delta G_{AB} = \Delta\Delta G_A + \Delta\Delta G_B$. Measured double-mutant cycles show deviations of 0.5–2 kcal/mol when the two positions contact each other or contact the same antigen residue. Positive epistasis, where the combination exceeds the sum, is what makes multi-round maturation productive; negative epistasis is why naive combination of all beneficial singles frequently produces a worse variant than the best single.

The double-mutant cycle is the measurement:

$$\Delta\Delta G_{\text{int}} = \Delta\Delta G_{AB} - \Delta\Delta G_A - \Delta\Delta G_B$$

A non-zero interaction energy identifies a coupled pair and localizes it structurally. Measuring a sparse set of cycles between positions predicted to interact (by contact distance in the model) is far more informative per experiment than measuring more singles.

## Polyreactivity and off-target binding

An antibody that binds many unrelated molecules has fast clearance, poor tissue distribution and a higher immunogenicity risk. Polyreactivity is also the most common artefact in de novo design validation — the AbGround reassessment found that 21 of 46 independently confirmed binders showed nonspecific signals in the initial screen, in some cases exceeding the on-target response (Ch. 387).

**Assays**, each measuring a slightly different thing:

| Assay | Probe | Reads out |
|---|---|---|
| Baculovirus particle (BVP) ELISA | insect-cell-derived viral particles | general stickiness; correlates with fast clearance |
| PSR (polyspecificity reagent) | solubilized membrane protein preparation | membrane-protein cross-reactivity |
| ELISA panel | dsDNA, ssDNA, insulin, LPS, cardiolipin, KLH | autoreactivity-type polyreactivity |
| AC-SINS | self-interaction via gold nanoparticle plasmon shift | self-association, viscosity predictor |
| CSI-BLI | cross-interaction with a polyclonal IgG layer | self-association and cross-interaction |
| HIC retention | hydrophobic interaction chromatography | surface hydrophobicity, clearance risk |

**Sequence and structure determinants.** Positive charge in the CDRs, particularly arginine, is the strongest sequence correlate of polyreactivity; so are large solvent-exposed hydrophobic patches and high CDR-H3 hydrophobicity. The Therapeutic Antibody Profiler (TAP, Raybould et al., *PNAS* 2019; extended in 2024 for lambda light chains) implements five computational guidelines benchmarked against clinical-stage antibodies: total CDR length, patches of surface hydrophobicity, patches of positive and of negative charge, and the asymmetry of charges between VH and VL. A candidate outside the clinical-stage distribution on any metric is flagged.

```python
import numpy as np
from Bio.PDB import PDBParser, ShrakeRupley

KD = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5,
      "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
      "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
      "Y": -1.3, "V": 4.2}
CHARGE = {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1}
THREE_TO_ONE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
                "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
                "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
                "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}

def cdr_surface_descriptors(pdb_path, cdr_residue_ids, patch_radius=7.5):
    """Hydrophobic and charge patches over the CDR surface, in the spirit of
    the TAP guidelines. Requires a structure; a predicted Fv suffices here
    because these quantities are insensitive to CDR-H3 conformational error."""
    structure = PDBParser(QUIET=True).get_structure("ab", pdb_path)[0]
    ShrakeRupley().compute(structure, level="R")

    res = [r for r in structure.get_residues()
           if (r.get_parent().id, r.id[1]) in cdr_residue_ids and "CA" in r]
    coords = np.array([r["CA"].coord for r in res])
    aas = [THREE_TO_ONE.get(r.get_resname(), "G") for r in res]
    sasa = np.array([r.sasa for r in res])

    d = np.linalg.norm(coords[:, None] - coords[None], axis=-1)
    neighbours = d < patch_radius

    hydro = np.array([KD[a] for a in aas]) * sasa
    charge = np.array([CHARGE.get(a, 0.0) for a in aas]) * sasa

    return {
        "cdr_total_length": len(res),
        "total_cdr_sasa": float(sasa.sum()),
        "max_hydrophobic_patch": float(np.max(neighbours @ np.clip(hydro, 0, None))),
        "max_positive_patch": float(np.max(neighbours @ np.clip(charge, 0, None))),
        "max_negative_patch": float(np.max(neighbours @ np.clip(-charge, 0, None))),
        "net_cdr_charge": float(np.sum([CHARGE.get(a, 0.0) for a in aas])),
        "n_cdr_arg": sum(1 for a in aas if a == "R"),
    }
```

The arginine count is separated out deliberately: it is the single most actionable sequence feature, and substituting surface CDR arginines for lysine or a neutral residue frequently reduces polyreactivity with modest affinity cost.

## Epitope binning

Epitope binning groups antibodies by competition for overlapping epitopes, without determining the epitope structurally. The experiment is pairwise competition — classical sandwich, premix, or tandem format on an SPR/BLI array — producing a competition matrix that is clustered into bins.

Interpretation requires care on two points. Competition implies steric overlap or allosteric interference, not identical epitopes; two antibodies in the same bin can have non-overlapping contact residues on a large antigen. And the format matters: a classical sandwich assay and a premix assay give different matrices for the same panel, because the former depends on the order of binding.

What binning is actually for: ensuring that a lead panel covers multiple epitopes before any structural work, selecting a pair for a sandwich diagnostic or a biparatopic construct, and detecting that an entire de novo design panel has converged on one epitope — which the controlled benchmark of Ch. 387 found to be the common case.

## Species cross-reactivity for toxicology

A toxicology programme requires a pharmacologically relevant species: one in which the antibody binds the orthologous target with comparable affinity and produces the same functional effect. Absent that, the toxicology study measures the molecule's non-specific effects and nothing about on-mechanism safety, and the regulatory path requires a surrogate antibody against the animal target, which is a second molecule with its own properties.

Designing for cross-reactivity means selecting an epitope conserved between human and the toxicology species. This is computable at epitope-selection time and is much cheaper than discovering the failure after lead selection:

```python
from Bio import Align

def epitope_conservation(human_seq, ortholog_seqs: dict, epitope_positions):
    """Fraction of epitope residues conserved in each orthologue, by
    pairwise alignment. Run before committing to an epitope."""
    aligner = Align.PairwiseAligner(mode="global", open_gap_score=-10,
                                   extend_gap_score=-0.5, substitution_matrix=None)
    out = {}
    for species, seq in ortholog_seqs.items():
        aln = aligner.align(human_seq, seq)[0]
        # map human index -> ortholog residue through the alignment
        h, o = str(aln[0]), str(aln[1])
        hi, mapping = 0, {}
        for ch, co in zip(h, o):
            if ch != "-":
                mapping[hi] = co
                hi += 1
        identical = sum(1 for p in epitope_positions
                        if mapping.get(p) == human_seq[p])
        out[species] = {
            "epitope_identity": identical / len(epitope_positions),
            "divergent_positions": [p for p in epitope_positions
                                    if mapping.get(p) != human_seq[p]],
        }
    return out
```

Origin-1's IL36RA programme is the worked example of getting this right by construction: the selected epitope had >90% identity between human and mouse orthologues, and the matured binders were active in both, enabling mouse functional confirmation without a surrogate.

## Escape resistance for anti-infectives

For a target under selection — a viral surface glycoprotein, a bacterial toxin — the antibody's useful lifetime is set by how quickly escape variants arise. Design responses:

**Target a conserved, functionally constrained epitope.** The receptor-binding site itself, or a fusion-machinery epitope, where escape costs fitness. Epitope conservation across circulating variants is computable from sequence surveillance data (GISAID for influenza and SARS-CoV-2, Nextstrain for phylogeny-aware analysis).

**Measure the escape landscape directly.** Deep mutational scanning of the antigen under antibody selection gives a per-site, per-mutation escape map. The Bloom laboratory's escape-calculator approach for SARS-CoV-2 RBD is the reference implementation; it converts escape maps plus variant frequencies into a prediction of residual neutralization.

**Combine.** A cocktail of antibodies binding non-overlapping epitopes requires simultaneous escape at two sites, which is exponentially less probable, provided the epitopes are genuinely independent — hence the dependence on correct epitope binning (Section 4). The clinical record is instructive: every monoclonal authorized against SARS-CoV-2 lost activity against subsequent variants, including the cocktails, because the epitopes chosen were immunodominant and therefore under the strongest selection. Choosing a subdominant but conserved epitope sacrifices potency for durability, and that trade-off is the central design decision in this application.

**Forecast.** Recent work designs antibodies against both observed and forecasted antigenic evolution, treating the escape landscape as a moving target rather than a fixed one. This is the right framing and its predictive accuracy is unestablished.
