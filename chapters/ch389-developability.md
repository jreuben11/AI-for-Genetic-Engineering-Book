# Chapter 389 - Developability

- [The property set](#the-property-set)
- [Chemical liability motifs](#chemical-liability-motifs)
- [Aggregation and viscosity prediction](#aggregation-and-viscosity-prediction)
- [Protein language models for developability](#protein-language-models-for-developability)
- [Distribution shift at deployment](#distribution-shift-at-deployment)
- [The screening cascade](#the-screening-cascade)

Developability is whether a binder can become a drug product: expressed at titre, purified, formulated at concentration, stored for two years, and administered. It is assessed on properties that have nothing to do with binding, and a substantial fraction of otherwise excellent binders fail on them.

## The property set

| Property | Measured by | Failure consequence |
|---|---|---|
| Expression titre | fed-batch CHO yield (g/L) | cost of goods; <1 g/L is a problem |
| Monomer purity | SEC-HPLC, AUC | aggregates are immunogenic |
| Thermal stability | nanoDSF (T_m, T_onset), DSC per domain | shelf life, process robustness |
| Aggregation onset | DLS (T_agg), accelerated stability at 40 °C | visible particles, loss of potency |
| Self-association | AC-SINS, CSI-BLI, DLS k_D | viscosity at high concentration |
| Viscosity | cone-and-plate or microfluidic rheometry at 100–150 mg/mL | subcutaneous administration impossible above ~20 cP |
| Polyreactivity | BVP ELISA, PSR, HIC | fast clearance (Ch. 388) |
| Chemical liabilities | forced degradation plus peptide mapping | heterogeneity, potency loss |
| Solubility | PEG-induced precipitation, salting-out | formulation at 100+ mg/mL |
| Isoelectric point | cIEF, calculated pI | clearance; pI > 9 accelerates it |

Two thresholds set the ambition. Subcutaneous administration in a 1 mL autoinjector requires ~100–150 mg/mL, and at that concentration viscosity is the binding constraint — above roughly 20 cP the formulation cannot be injected through a standard needle. And a candidate must be stable for a two-year shelf life, which is assessed by accelerated studies whose extrapolation is itself a modelling assumption.

## Chemical liability motifs

Sequence motifs that degrade, with the positions that matter being those in CDRs where modification affects binding:

| Motif | Reaction | Rate drivers |
|---|---|---|
| **NG**, NS, NT, NA, NH | asparagine deamidation to Asp/isoAsp | n+1 residue (G worst), flexibility, pH > 6 |
| **DG**, DS, DD | aspartate isomerization to isoAsp | n+1 residue, low pH, flexibility |
| **M**, W | oxidation to sulfoxide / kynurenine | solvent exposure, peroxide in excipients, light |
| **DP** | acid-catalysed backbone cleavage | low pH |
| **N-x-S/T** | N-linked glycosylation | sequon in a CDR gives heterogeneity |
| unpaired **C** | disulfide scrambling, dimerization | any |
| N-terminal **Q**/E | pyroglutamate formation | charge heterogeneity (usually benign) |
| C-terminal **K** | clipping | charge heterogeneity (benign) |

Motif detection is trivial; the judgement is which motifs matter. An NG in framework 3 pointing into the core is inert; an NG in CDR-H3 at the paratope is a programme risk. Three factors modulate the rate: the n+1 residue, local backbone flexibility (deamidation requires formation of a succinimide intermediate, which needs backbone rotation), and solvent accessibility.

```python
import re
from Bio.PDB import PDBParser, ShrakeRupley

LIABILITIES = {
    "deamidation_high":   (r"N[GS]",        "Asn deamidation, fast"),
    "deamidation_medium": (r"N[THAND]",     "Asn deamidation, moderate"),
    "isomerization":      (r"D[GSTDH]",     "Asp isomerization"),
    "oxidation_met":      (r"M",            "Met oxidation"),
    "oxidation_trp":      (r"W",            "Trp oxidation"),
    "fragmentation":      (r"DP",           "acid-catalysed cleavage"),
    "glycosylation":      (r"N[^P][ST]",    "N-linked sequon"),
    "free_cysteine":      (r"C",            "verify disulfide pairing"),
}

def liability_scan(sequence, cdr_ranges, structure_path=None, chain_id="H",
                   sasa_cut=25.0):
    """Motifs annotated by region and, where a structure is given, by
    solvent exposure. Buried motifs in framework regions are usually inert."""
    sasa = {}
    if structure_path:
        s = PDBParser(QUIET=True).get_structure("ab", structure_path)[0]
        ShrakeRupley().compute(s, level="R")
        sasa = {r.id[1]: r.sasa for r in s[chain_id].get_residues() if "CA" in r}

    def region(pos):
        for name, (lo, hi) in cdr_ranges.items():
            if lo <= pos <= hi:
                return name
        return "framework"

    hits = []
    for name, (pattern, note) in LIABILITIES.items():
        for m in re.finditer(f"(?={pattern})", sequence):
            p = m.start()
            exposed = sasa.get(p + 1)
            hits.append({
                "motif": name, "position": p + 1,
                "residues": sequence[p:p + 2], "region": region(p + 1),
                "note": note,
                "sasa": exposed,
                "priority": ("high" if region(p + 1) != "framework"
                             and (exposed is None or exposed > sasa_cut)
                             else "low"),
            })
    return sorted(hits, key=lambda h: (h["priority"] != "high", h["position"]))
```

Remediation is a conservative substitution that removes the motif without losing binding: NG → QG, NG → NA, DG → EG, M → L, and removing a CDR glycosylation sequon by substituting the S/T. Each requires a binding re-test, and the single-mutant data from affinity maturation (Ch. 388) usually already contains the answer.

## Aggregation and viscosity prediction

**Aggregation** proceeds by partial unfolding followed by association through exposed hydrophobic surface, or by native-state self-association through complementary surface patches. Predictors:

- **Spatial aggregation propensity (SAP)** — per-atom SASA in MD-sampled conformations weighted by residue hydrophobicity, averaged over a spatial window. Requires a structure and benefits from an ensemble.
- **Aggrescan3D** — structure-based extension of the sequence-based Aggrescan, with a dynamic mode using short MD.
- **TAP hydrophobic patch metric** — the practical version, computable from a predicted Fv (Ch. 388).
- **Developability Index** — combines SAP with net charge: $\mathrm{DI} = \mathrm{SAP} - \beta \cdot q^2$, capturing that charge repulsion suppresses aggregation.

**Viscosity** at high concentration arises from reversible self-association through electrostatic and hydrophobic complementarity. The strongest sequence-level correlates are a low Fv net charge (near-neutral Fv charge maximizes self-association) and an asymmetric charge distribution between VH and VL. The relationship is non-monotonic in a way that defeats naive models: adding charge of either sign generally reduces viscosity, so the useful predictor is the magnitude of net charge rather than its direction.

AC-SINS and CSI-BLI are the measured proxies, available at microgram scale, and both have been shown to correlate with high-concentration viscosity across clinical-stage panels. They are the right early filter precisely because measuring viscosity requires 100 mg/mL material, which does not exist at hit stage.

## Protein language models for developability

Two distinct uses, with different evidence behind them.

**Supervised property prediction.** Fine-tune a PLM on measured developability assays. Works where there is enough data, which means where the organization has run the assay on hundreds to thousands of molecules. The published open implementations — DELPHI (an interpretable open platform for sequence-based developability prediction), kitAb (assay-specific modelling), AbLab (multi-instance multi-task across biophysical assays), and sequence–structure fusion models for self-association centred on CSI-BLI — all report that assay-specific modelling outperforms a single generic "developability" score, because the assays measure different physics and their correlations with each other are modest.

**Unsupervised screening on perplexity.** Score a candidate by its likelihood under a model trained on natural antibody repertoires, and treat low likelihood as a developability risk. The rationale is that natural repertoires are filtered by expression, folding and tolerance in B cells, so a sequence the model finds improbable is one that natural selection on those properties would not have produced. This requires no labelled data and is therefore available at the design stage.

Both approaches have been shown to support real industrial discovery pipelines. The residual gap is specific and worth stating: **computed developability correlates with assay outcomes, and assay outcomes correlate imperfectly with manufacturing reality.** A molecule that passes AC-SINS, nanoDSF and HIC can still fail at 2,000 L scale on a column-loading problem, a viral-clearance validation issue, or a host-cell-protein co-purification that no sequence-level property predicts. The in-silico-to-assay gap has largely been closed; the assay-to-process gap has not, and is not a modelling problem.

A practical caution on the unsupervised route: perplexity under an antibody language model is dominated by framework regions (Ch. 384), so a de novo designed CDR grafted onto a clinical framework will score well on whole-sequence perplexity regardless of the CDR. Compute region-restricted perplexity, and compare CDR perplexity against the distribution for natural CDRs of the same length rather than against a global threshold.

## Distribution shift at deployment

Developability models are trained on an organization's historical molecules — mostly humanized murine and phage-derived antibodies — and deployed on de novo designed candidates whose CDR composition is outside that distribution. Both the sequence distribution and the class balance shift.

Transductive and domain-adaptive approaches adapt the model to the unlabelled candidate pool at deployment, which is the correct framing of the problem: the candidate pool is available before any labels are, so its distribution can be used. The practical minimum, short of that, is to report the distance from each candidate to the training distribution and to withhold predictions outside it, exactly as in Ch. 367.

## The screening cascade

Ordered by material requirement, which is the binding constraint at early stages:

1. **Sequence liabilities and TAP-style structural flags** — micrograms of nothing; compute on the sequence and a predicted structure.
2. **Expression and purity** — 0.1–1 mg from transient HEK or CHO; SEC and SDS-PAGE. The AbGround campaigns show this stage removes little (99.1% of 221 designs gave soluble protein) while the subsequent binding stage removes nearly everything, which is the opposite of the usual assumption.
3. **nanoDSF, DLS, AC-SINS, BVP ELISA** — 0.1–0.5 mg each, all microgram-scale.
4. **HIC retention, cIEF** — 0.5 mg.
5. **Accelerated stability (2–4 weeks at 40 °C), forced degradation with peptide mapping** — 5–20 mg.
6. **High-concentration viscosity and solubility** — 100+ mg; the first stage where material is genuinely limiting.
7. **Stable pool expression, process fit** — gram scale.

Steps 1–4 can be run on a panel of 50–200 candidates and should be, because they are cheap relative to the cost of carrying a single molecule to step 6 and discovering a viscosity problem. The common failure is running a full biophysical panel on one lead, discovering a liability, and having no backup from a different chemotype — which is the biologics analogue of the backup-series problem in Ch. 382.
