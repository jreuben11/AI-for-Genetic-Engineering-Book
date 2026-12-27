# Chapter 385 - Antibody Structure Prediction

- [The problem decomposes unevenly](#the-problem-decomposes-unevenly)
- [Antibody-specific predictors](#antibody-specific-predictors)
- [General structure predictors on antibodies](#general-structure-predictors-on-antibodies)
- [Antibody–antigen co-folding](#antibodyantigen-co-folding)
- [The accuracy threshold that separates interpretation from design](#the-accuracy-threshold-that-separates-interpretation-from-design)

## The problem decomposes unevenly

An Fv has ~230 residues. The framework regions are nearly deterministic given the germline assignment — sequence identity to a solved structure is typically above 80%, and homology modelling alone reaches sub-Ångström accuracy. Five of the six CDRs cluster into canonical conformations determined by length and a few key residues, catalogued in PyIgClassify, and are predicted to 0.4–1.0 Å RMSD.

CDR-H3 is the exception, for the reasons in Ch. 384: no evolutionary history, large length range, and a conformation that depends on the VH–VL orientation and sometimes on the antigen. It is predicted to roughly 2.4–3.0 Å RMSD by the best current methods. That number has moved slowly — ABodyBuilder2 reported 2.54 Å, ABodyBuilder3 with ProtT5 embeddings 2.40 Å on a 100-structure test set — against framework RMSDs of 0.57–0.58 Å in the same evaluation.

An unpaired comparison of whole-Fv RMSD between methods is therefore uninformative: it is dominated by the framework, which everything gets right. **Report CDR-H3 RMSD separately, stratified by loop length, or report nothing.**

## Antibody-specific predictors

| Method | Approach | Reported CDR-H3 RMSD |
|---|---|---|
| ABodyBuilder (2016) | homology modelling with FREAD loop grafting | ~3 Å |
| DeepAb (2022) | attention over inter-residue geometries, Rosetta realization | ~2.9 Å |
| ABlooper (2022) | E(3)-equivariant GNN on backbone atoms, with per-loop accuracy estimate | ~2.9 Å |
| IgFold (2023) | AntiBERTy embeddings + invariant point attention, Rosetta refinement | ~2.9 Å |
| ABodyBuilder2 (2023) | AlphaFold-Multimer-style structure module, 4-model ensemble | 2.54 Å |
| ABodyBuilder3 (2024) | same architecture, ProtT5 embeddings, YASARA2 refinement, pLDDT head | 2.40 Å |

The ABodyBuilder3 design decisions are instructive beyond this specific model:

- **General PLM beats antibody-specific PLM.** ProtT5 embeddings outperformed IgT5 and IgBert, which the authors attribute to contamination of the antibody-specific pretraining corpus with test-set sequences.
- **Refinement in explicit water matters.** YASARA2 minimization in explicit solvent improved all regions over in-vacuo OpenMM, most markedly in the framework.
- **A pLDDT head replaces the ensemble.** ABodyBuilder2 estimated uncertainty from the spread of four independently trained models; ABodyBuilder3 predicts per-residue lDDT directly, with a small parameter cost and no ensemble. Pearson correlation between predicted uncertainty and CDR-H3 RMSD rose from 0.57 (ensemble) to 0.73 (pLDDT with PLM embeddings).

The uncertainty estimate is what makes these models usable, and the calibration is specific and quotable: **thresholding at CDR-H3 pLDDT ≥ 85 retains about 32% of structures, of which over 80% have CDR-H3 RMSD below 2 Å.** This converts an unreliable predictor into a reliable one over a known subset, which is exactly what a downstream design pipeline needs.

```python
from abodybuilder3.utils import add_atom37_to_output, string_to_input
from abodybuilder3.lightning_module import LitABB3
import torch

def predict_fv(heavy: str, light: str, ckpt: str,
               cdrh3_plddt_cut: float = 85.0):
    module = LitABB3.load_from_checkpoint(ckpt)
    model = module.model.eval()
    ab_input = string_to_input(heavy=heavy, light=light)
    batch = {k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else v)
             for k, v in ab_input.items()}
    with torch.no_grad():
        out = model(batch, ab_input["aatype"])
    out = add_atom37_to_output(out, ab_input["aatype"])

    plddt = out["plddt"].squeeze(0)          # per-residue
    # IMGT CDR-H3 is positions 105-117 of the heavy chain
    h3_idx = ab_input["cdr_h3_index"]        # supplied by string_to_input
    h3_plddt = float(plddt[h3_idx].mean())
    return {
        "coords": out["atom37"].squeeze(0).cpu().numpy(),
        "cdrh3_plddt": h3_plddt,
        "usable_for_design": h3_plddt >= cdrh3_plddt_cut,
        "note": "below the cut, the H3 conformation should be treated as unknown",
    }
```

## General structure predictors on antibodies

AlphaFold2 and AlphaFold-Multimer predict antibody Fv frameworks accurately and CDR-H3 no better than the specialist models, despite a much larger compute budget. The reason is the MSA: antibody MSAs are dominated by germline-similar sequences that carry no information about the somatically generated loop, so the co-evolutionary signal AlphaFold relies on is absent exactly where it is needed.

AlphaFold3, Boltz-1/Boltz-2, Chai-1, Protenix and OpenFold3 improve antibody–antigen complex prediction over AlphaFold-Multimer, and remain substantially worse on antibody–antigen interfaces than on general protein–protein interfaces. The structural reason is the same: an antibody's binding mode is not determined by co-evolution with its antigen, because the pair has no shared evolutionary history. A general protein complex can be predicted from the covariation between the two partners' sequences; an antibody–antigen pair has none.

## Antibody–antigen co-folding

The practically important question is not "what is the Fv structure" — which is nearly solved to the limit set by CDR-H3 — but "where and how does this antibody bind this antigen". Performance here is the gate on design.

**Measured accuracy.** Across benchmarks of antibody–antigen complexes, current co-folding models produce acceptable predictions (DockQ ≥ 0.23) for a minority of unseen complexes without epitope information, with success concentrated in cases homologous to training examples. Providing the epitope as a constraint improves this substantially, which is why every production antibody design pipeline specifies the epitope rather than predicting it.

**Confidence scores do not separate binders from non-binders reliably.** This is the single most consequential finding for design. Models assign high ipTM to designed complexes that do not bind, and the relationship between interface confidence and experimental binding is weak at the individual-design level even where it is strong at the method level. The large-scale nanobody design benchmark whose binding rates Ch. 387 reports quantifies both halves: Mol-1 ipTM separated binders from non-binders across 2,445 designs with AUROC 0.80, and binding probability in the highest ipTM bin (>0.95) was 44.1% against 7.3% overall — useful enrichment, far from a reliable oracle — while *mean* ipTM across a method's designs correlated with that method's experimental success rate at $r = 0.78$ (per-design) and $r = 0.92$ (fraction of targets hit). Confidence metrics are good at ranking methods and mediocre at ranking individual designs.

```python
import numpy as np

def confidence_calibration(iptm, bound, n_bins=10):
    """Empirical P(bind | ipTM bin). Run this per target and per method;
    the calibration differs between them."""
    iptm = np.asarray(iptm, dtype=float)
    bound = np.asarray(bound, dtype=bool)
    edges = np.quantile(iptm, np.linspace(0, 1, n_bins + 1))
    edges[-1] += 1e-9
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (iptm >= lo) & (iptm < hi)
        if m.sum() == 0:
            continue
        k, n = int(bound[m].sum()), int(m.sum())
        # Wilson interval, because k is often 0 or small
        z, p = 1.96, k / n
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
        centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
        rows.append({"iptm_lo": lo, "iptm_hi": hi, "n": n, "n_bound": k,
                     "p_bind": p, "ci_low": max(0.0, centre - half),
                     "ci_high": min(1.0, centre + half)})
    return rows
```

## The accuracy threshold that separates interpretation from design

Different downstream uses require different accuracy, and conflating them produces both unwarranted optimism and unwarranted dismissal.

| Use | Required accuracy | Currently achievable |
|---|---|---|
| Developability surface analysis (patches, charge) | framework + canonical CDRs correct; CDR-H3 approximate | yes |
| Epitope binning interpretation | paratope residues identified | mostly, with caveats |
| Humanization / germlining | framework and CDR grafting geometry | yes |
| Explaining an observed SAR | CDR-H3 within ~1.5 Å | only for high-pLDDT cases |
| Designing a point mutation for affinity | side-chain-level accuracy at the interface, ~1 Å | no, except from an experimental structure |
| De novo CDR design | the model must rank designs it generated | not reliably (Ch. 387) |

The practical boundary sits between rows 4 and 5. Predicted Fv structures are routinely and correctly used for developability (Ch. 389), where the quantities of interest — hydrophobic patch area, charge distribution, framework surface — are insensitive to CDR-H3 error. They are not a substitute for a crystal structure when the question is which residue to mutate at the interface. The pLDDT ≥ 85 threshold is the operative filter: inside it, CDR-H3-dependent reasoning is defensible; outside it, the loop conformation should be treated as unknown and the design decision made another way.
