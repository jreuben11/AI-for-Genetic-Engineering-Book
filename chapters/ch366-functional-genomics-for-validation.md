# Chapter 366 - Functional Genomics for Validation

- [The perturbation menu and what each models](#the-perturbation-menu-and-what-each-models)
- [Screen design and analysis](#screen-design-and-analysis)
- [Dependency maps](#dependency-maps)
- [Isogenic models and orthogonal perturbation](#isogenic-models-and-orthogonal-perturbation)
- [The genetic–pharmacological discordance](#the-geneticpharmacological-discordance)

Functional genomics tests the target hypothesis by perturbing the gene and measuring a phenotype. Its central problem is that the perturbations available at scale — knockout, knockdown, transcriptional repression — are not the perturbation a drug performs, and the discrepancy is large enough to invert conclusions.

## The perturbation menu and what each models

| Perturbation | Molecular effect | Drug analogue | Timescale |
|---|---|---|---|
| CRISPR knockout (Cas9 + indel) | frameshift, NMD, complete protein loss | irreversible degrader, lifelong null | 5–10 days to protein depletion |
| CRISPRi (dCas9-KRAB) | transcriptional repression, 70–95% mRNA loss | sustained partial inhibition | 2–4 days |
| CRISPRa (dCas9-VP64/SAM/p300) | transcriptional activation | agonist, overexpression | 2–4 days |
| Base editing (CBE/ABE) | point mutation, allele-specific | allele-selective inhibitor, LOF modelling | 5–10 days |
| Prime editing | arbitrary small edit | precise variant modelling | 7–14 days |
| RNAi (siRNA/shRNA) | mRNA degradation, 50–90% loss | partial inhibition, with seed-based off-targets | 2–3 days |
| Degron tag (dTAG, AID, SMASh) | acute protein depletion, reversible | acute pharmacological inhibition | 30 min – 4 h |
| Small-molecule tool | occupancy-based inhibition of one function | the actual drug | minutes |

The ordering matters. A gene essential in a knockout screen may be dispensable to acute inhibition, because the knockout phenotype reflects ten days of cumulative loss plus any scaffolding function of the protein. Conversely, a gene with no knockout phenotype may show one under acute depletion, if the ten-day window permitted transcriptional compensation. Degron systems are the closest genetic analogue of a drug and are the right orthogonal arm when a genetic and pharmacological result disagree.

## Screen design and analysis

A pooled CRISPR screen transduces a library of 4–10 sgRNAs per gene at low MOI, selects, cultures under the condition of interest, and sequences the integrated guide cassette at two or more timepoints. The readout per guide is a log fold change in abundance; the per-gene statistic aggregates guides.

Two analytic concerns dominate.

**Copy-number artefact.** Cas9 cutting at an amplified locus produces many double-strand breaks, triggering a DNA-damage arrest independent of the gene's function. In cancer cell lines with focal amplifications this manifests as apparent essentiality across the entire amplicon. CRISPRcleanR corrects it by detecting and unbiasing contiguous genomic segments of correlated depletion; CERES and its successor Chronos model copy number explicitly as a per-cell-line term. Any dependency analysis on cancer lines that has not applied one of these is reporting amplicons.

**Guide efficiency heterogeneity.** sgRNAs differ by orders of magnitude in editing efficiency; a gene scored with four guides where two are inert looks half-essential. Rule Set 2/Azimuth and more recent efficiency models are used at library design; at analysis, MAGeCK's robust rank aggregation and BAGEL's Bayesian factor approach both downweight inconsistent guides.

```python
import numpy as np
import pandas as pd
from scipy import stats

def gene_scores(counts: pd.DataFrame, gene_col="gene",
                t0="plasmid", tf="final", pseudo=1.0, n_perm=10_000, seed=0):
    """Per-gene depletion from a pooled screen.

    counts: index = sgRNA id, columns include gene_col, t0, tf (raw read counts).
    Returns per-gene mean guide LFC and an empirical p-value from a
    permutation null that preserves the guide LFC distribution.
    """
    cpm = lambda col: (counts[col] + pseudo) / (counts[col] + pseudo).sum() * 1e6
    lfc = np.log2(cpm(tf) / cpm(t0))
    df = pd.DataFrame({gene_col: counts[gene_col], "lfc": lfc})

    obs = df.groupby(gene_col)["lfc"].agg(["mean", "count"])
    rng = np.random.default_rng(seed)
    pool = df["lfc"].to_numpy()

    # Null distribution of the mean, per guide-count stratum.
    pvals = {}
    for n in obs["count"].unique():
        null = rng.choice(pool, size=(n_perm, int(n)), replace=True).mean(axis=1)
        null.sort()
        sel = obs.index[obs["count"] == n]
        # left-tailed: depletion
        pvals.update(dict(zip(sel, np.searchsorted(null, obs.loc[sel, "mean"]) / n_perm)))

    obs["p"] = pd.Series(pvals)
    # Benjamini-Hochberg
    order = obs["p"].rank(method="first")
    obs["fdr"] = (obs["p"] * len(obs) / order).clip(upper=1.0)
    return obs.sort_values("mean")
```

The permutation null stratified by guide count is the part worth copying. Genes with fewer surviving guides have noisier means, and an unstratified null calls them significant at the tails.

## Dependency maps

DepMap (Broad) and Project Score (Sanger) are genome-wide CRISPR knockout screens across ~1,100 and ~350 cancer cell lines respectively, with matched omics. Two derived quantities are used constantly in target assessment:

- **Common essentiality.** Genes depleted across nearly all lines. These are poor targets: inhibition will be toxic to normal proliferating tissue. The `CRISPRInferredCommonEssentials` list is the standard filter, and its presence in a target package as a *positive* ("essential in 95% of lines!") is a reliable sign that the author has inverted the logic.
- **Selective dependency.** Genes depleted in a subset of lines, with the subset explained by a biomarker. This is the signal that supports a stratified oncology hypothesis. Gene effect scores are scaled so that 0 is non-essential and −1 is the median of common essentials; a selective dependency is conventionally a gene with effect < −0.5 in a biomarker-defined subset and > −0.2 elsewhere.

```python
import pandas as pd

# DepMap public release files (CRISPRGeneEffect.csv, Model.csv, OmicsSomaticMutations.csv)
eff = pd.read_csv("CRISPRGeneEffect.csv", index_col=0)
eff.columns = [c.split(" (")[0] for c in eff.columns]      # strip Entrez suffix
models = pd.read_csv("Model.csv", index_col=0)

def selective_dependency(gene: str, group_mask: pd.Series,
                         dep_cut=-0.5, nondep_cut=-0.2):
    s = eff[gene].dropna()
    grp = s[s.index.intersection(group_mask[group_mask].index)]
    rest = s[s.index.intersection(group_mask[~group_mask].index)]
    return {
        "gene": gene,
        "n_in": len(grp), "n_out": len(rest),
        "median_in": grp.median(), "median_out": rest.median(),
        "frac_dependent_in": (grp < dep_cut).mean(),
        "frac_nondependent_out": (rest > nondep_cut).mean(),
        "delta": rest.median() - grp.median(),
    }

lung = models["OncotreeLineage"].eq("Lung").reindex(eff.index).fillna(False)
print(selective_dependency("KRAS", lung))
```

Cell lines are the limiting assumption. A dependency measured in 2D culture of an immortalized line reflects that line's rewired metabolism, absent stroma, absent immune compartment and absent drug exposure history. Organoid and in vivo CRISPR screens narrow the gap at one to two orders of magnitude lower throughput.

## Isogenic models and orthogonal perturbation

Isogenic pairs — the same genetic background with and without the edit — remove the confounding that makes cross-line comparisons weak. Constructing them with prime or base editing, including the specific patient variant rather than a knockout, converts a gene-level hypothesis into a variant-level one and is the right design when the human genetic evidence is an allelic series (Ch. 363).

Orthogonality is the discipline that makes a validation package credible. Four axes, and a serious package varies at least three:

1. **Perturbation modality.** CRISPR KO, CRISPRi, degron and a tool compound target the same gene through different mechanisms with different off-target spectra. Agreement across modalities is strong evidence; the common single-modality package is weak.
2. **Guide/reagent identity.** Multiple independent sgRNAs, non-overlapping siRNA sequences, two chemically distinct tool compounds.
3. **Rescue.** Re-expression of a guide-resistant cDNA should restore the phenotype. This is the single most informative control and the one most often omitted. A catalytically dead rescue construct additionally separates catalytic from scaffolding function.
4. **Model system.** Cell line, primary cell, organoid, in vivo.

## The genetic–pharmacological discordance

The recurring observation, documented most cleanly in Lin et al. (*Sci Transl Med* 2019;11:eaaw8412), who examined **10 anti-cancer drugs in clinical trials, directed at 6 proteins** — CASP3 (1541B, PAC-1), HDAC6 (citarinostat, ricolinostat), MAPK14/p38α (ralimetinib, SCIO-469), PAK4 (PF-3758309), PBK/TOPK (OTS514, OTS964) and PIM1 (SGI-1776). CRISPR knockout of the nominal target left cells at wild-type sensitivity to the corresponding inhibitor in every case: PF-3758309 had a GI₅₀ of ~9 nM in both control and PAK4-knockout melanoma cells. The targets were not required for the killing the drugs produced.

The paper also shows what the correct follow-up looks like. The authors selected OTS964-resistant HCT116 clones, found heterozygous mutations in *CDK11B* including a G579S substitution at the xDFG motif, introduced that mutation to confirm it conferred resistance, and measured direct binding of OTS964 to CDK11B at K_D 40 nM. A resistance-selection experiment identified the real target where the knockout experiment had only excluded the nominal one. The earlier MELK case (Lin et al., *eLife* 2017) established the same pattern for a different target.

Mechanisms of discordance, each with a different remedy:

- **RNAi off-target effects.** Seed-region complementarity causes microRNA-like repression of hundreds of transcripts. Much of the pre-2015 target-validation literature rests on single-shRNA experiments and does not replicate under CRISPR. Remedy: CRISPR or degron arm.
- **Compound polypharmacology.** The tool compound hits something else. Remedy: chemoproteomics (Ch. 367), a structurally distinct second chemotype, and a resistance-mutation rescue.
- **Timescale.** Knockout permits compensation that acute inhibition does not, or vice versa. Remedy: degron.
- **Scaffolding versus catalysis.** Knockout removes both; an active-site inhibitor removes only catalysis. Remedy: catalytically dead rescue construct, or a degrader-versus-inhibitor comparison. This is the design question behind most degrader programmes that follow a failed inhibitor.
- **Partial versus complete loss.** Drugs achieve 70–90% target occupancy for part of a dosing interval. Knockout achieves 100% continuously. Remedy: CRISPRi titration or a dose–response in the degron system, establishing the depletion threshold at which the phenotype appears. If the phenotype requires >90% depletion, the programme needs a degrader or a covalent inhibitor, not a reversible one.

The last point deserves to be an explicit experiment in every validation package: measure the phenotype as a function of graded target depletion, and report the depletion threshold. Target packages that report only the binary knockout result have not established that a drug-achievable degree of modulation does anything.
