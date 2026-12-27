# Chapter 204 - Oligonucleotide Chemistry

- [Backbone chemistry](#backbone-chemistry)
- [Sugar chemistry and the RNase H constraint](#sugar-chemistry-and-the-rnase-h-constraint)
- [Conjugates](#conjugates)
- [mRNA chemistry](#mrna-chemistry)
- [Predicting potency from sequence and chemistry](#predicting-potency-from-sequence-and-chemistry)
- [What to require](#what-to-require)

An unmodified oligonucleotide is degraded in serum within minutes, is cleared by the kidney, does not enter cells, and triggers innate immune sensors. Every approved oligonucleotide drug is therefore a chemically modified molecule, and the modification pattern — which positions carry which backbone and sugar chemistry — is as much the drug as the sequence is. This chapter is about that pattern: what each modification does, what it costs, and what can be predicted about it.

## Backbone chemistry

| Backbone | Effect | Cost |
|---|---|---|
| Phosphodiester (PO) | native | nuclease-labile, no protein binding |
| **Phosphorothioate (PS)** | nuclease resistance; plasma-protein binding drives tissue uptake | ~0.5 °C $T_m$ per linkage; a chirality centre at phosphorus; class toxicities |
| Phosphorodiamidate morpholino (PMO) | uncharged, highly stable, steric block only | no RNase H recruitment, poor uptake without conjugation |
| Peptide nucleic acid (PNA) | uncharged, very high affinity | solubility and delivery |
| Phosphoryl guanidine and other neutral linkages | tunable charge | newer, less validated |

Phosphorothioate is the enabling modification and the source of most problems. It is what makes an antisense oligonucleotide take up into liver, kidney, and other tissues after subcutaneous injection, by binding plasma proteins rather than by any targeting mechanism — so PS content is simultaneously a pharmacokinetic parameter and a toxicity parameter. Each PS linkage also creates a stereocentre: a 20-mer fully PS-modified is a mixture of $2^{19}$ diastereomers, and those diastereomers differ in nuclease stability, RNase H activation, and protein binding. Stereopure synthesis, specifying Rp/Sp at each position, converts a mixture into a defined molecule, and the stereochemical pattern becomes another design variable.

## Sugar chemistry and the RNase H constraint

2′ modifications — 2′-O-methyl (2′-OMe), 2′-O-methoxyethyl (2′-MOE), 2′-fluoro (2′-F) — and conformationally locked sugars (LNA, constrained ethyl) all raise duplex affinity and nuclease resistance by pre-organizing the sugar into the C3′-endo pucker.

They also abolish RNase H recruitment, which is the mechanism most antisense drugs use. The resolution is the **gapmer**: a central DNA window of 8–10 nucleotides, which RNase H1 recognizes as a DNA·RNA heteroduplex and cleaves, flanked by modified wings that provide affinity and stability. A 5-10-5 MOE gapmer is the canonical design. Shortening the gap below about eight nucleotides loses activity; lengthening it loses stability and raises hepatotoxicity, because RNase H1-dependent cleavage of partially complementary off-targets scales with gap length and affinity.

This is the central tension of ASO design. Higher affinity gives potency and also gives off-target cleavage, because a higher-affinity oligonucleotide tolerates more mismatches. LNA gapmers are more potent and more hepatotoxic than MOE gapmers for the same sequence, and the toxicity is hybridization-dependent — predictable, in principle, from transcriptome-wide mismatch analysis (Ch. 393).

For **siRNA** the constraint is different, because the effector is Argonaute rather than RNase H and the duplex can be almost fully modified. Modern designs alternate 2′-OMe and 2′-F along both strands, place PS at the termini only, stabilize the antisense 5′-phosphate (5′-(E)-vinylphosphonate resists phosphatase while remaining Ago2-compatible), and set thermodynamic asymmetry so that the intended guide strand is loaded. A 2′-OMe at seed position 7 of the guide reduces miRNA-like off-targeting — the principal siRNA off-target mechanism, in which seed complementarity alone silences unintended transcripts. Seed chemistry is still an active design axis: site-specific incorporation of deoxyribonucleotide stereoisomers in the seed region tunes specificity directly (bioRxiv 10.64898/2026.01.13.699368).

## Conjugates

The largest single advance in oligonucleotide delivery was not a modification but a ligand. Trivalent **N-acetylgalactosamine** binds the asialoglycoprotein receptor, which is expressed at very high density on hepatocytes and recycles rapidly. A GalNAc-conjugated siRNA given subcutaneously reaches hepatocytes efficiently enough to support quarterly or twice-yearly dosing, and this one conjugate underlies most approved siRNA drugs.

Nothing comparable exists for other tissues. Antibody–oligonucleotide conjugates are the leading attempt to extend the principle, and their chemical architecture — linker, conjugation site, drug-to-antibody ratio, oligonucleotide chemistry — jointly determines efficacy in ways that are being worked out empirically (bioRxiv 10.64898/2026.09.23.753708). Lipid conjugates, peptides, and aptamer conjugates are the other routes, and LNP encapsulation (Ch. 203) remains the alternative for hepatic and, with SORT-type formulation, extrahepatic delivery.

## mRNA chemistry

mRNA is a different problem: a long transcript whose chemistry is set by the transcription reaction and capping strategy rather than by solid-phase synthesis.

- **Cap.** Cap 0 (m7G-ppp-N) is recognized by RIG-I and IFIT proteins as non-self; **Cap 1**, with 2′-O-methylation of the first transcribed nucleotide, is not. Co-transcriptional capping reagents install Cap 1 directly and give high capping efficiency in one step, which is why they displaced the older anti-reverse cap analogue plus post-transcriptional methylation route.
- **Nucleoside modification.** Replacing uridine with **N1-methylpseudouridine** both reduces innate immune activation through TLR and RIG-I sensing and increases translation; this is the modification in the approved mRNA vaccines and the single most consequential chemical choice in the molecule.
- **Poly(A) tail**, typically 100–150 nucleotides, encoded in the template or added enzymatically; length and heterogeneity affect stability.
- **UTRs and codon usage**, optimized for translation and stability — a sequence-design problem rather than a chemical one.
- **Purity.** Double-stranded RNA byproducts of *in vitro* transcription are potent interferon inducers, and their removal (cellulose adsorption, reversed-phase or ion-pair HPLC) is as important to tolerability as the nucleoside modification.

## Predicting potency from sequence and chemistry

A large literature predicts siRNA and ASO activity from sequence. The field has moved from hand-derived rules (GC content, terminal thermodynamic asymmetry, seed composition) to transformers and graph models: ASOFormer (bioRxiv 10.64898/2026.09.18.752788) and ASOCompass (bioRxiv 10.64898/2026.08.03.742461) for ASOs, with the latter explicitly conditioning on chemistry, target-RNA context, dose, and cellular environment rather than on sequence alone; siDPT (arXiv:2509.15664), RNAiSpline (bioRxiv 10.64898/2026.02.14.705949), OligoGraph (bioRxiv 10.64898/2026.02.23.707354) and FENNEC (bioRxiv 10.64898/2026.06.13.732049) for siRNA, the last addressing chemically modified siRNA specifically. Generative design has followed: efficacy-guided discrete masked diffusion (siDiff, bioRxiv 10.64898/2026.08.11.744092) and position-proposal-plus-guide-generation pipelines (siProGenA, bioRxiv 10.64898/2026.08.31.748303).

Three structural problems limit all of it.

**Mechanistic modelling is usually absent.** ASO efficacy depends on RNase H1's actual requirements and on target accessibility, and models that represent the cleavage mechanism explicitly perform differently from pure sequence regressors (bioRxiv 10.1101/2025.10.29.685292).

**Labels are heterogeneous and noisy.** Potency is measured at different concentrations, in different cell types, with different delivery methods, at different timepoints. Modelling the label noise and heterogeneity rather than averaging over it (siGMA, bioRxiv 10.64898/2026.11.20.768048) is the appropriate response, and transfer from the much larger miRNA interaction data (DuplexFM, bioRxiv 10.64898/2026.08.06.743413) exploits the shared Argonaute mechanism to compensate for siRNA data scarcity.

**The datasets leak badly, in a way specific to this field.** Public potency tables join one molecule to many measurements, so the row count vastly exceeds the molecule count. An audit of one curated human siRNA table (alphaXiv AI Track preprint, 2611.sirna-sequence-duplication-leak) found 4,008 records covering only 352 unique guide sequences across 28 target genes, with a median of 3 records per sequence and a maximum of 204. Measuring leakage directly across four split schemes at a 25% test fraction over 20 repetitions gave: random split by record leaks 97.2% of test sequences into training; splitting by sequence *within each gene* still leaks 9.0% globally, because a sequence associated with one gene in training can appear with another in test; a global sequence split removes leakage but drops 9.7 of the 28 genes from the test set; and a greedy stratified group split achieves zero leakage with no gene loss, leaving a test set of 271 records. Under that leak-free protocol the sequence-to-efficiency correlation was $\rho = 0.114 \pm 0.110$ over 20 splits ($t = 4.61$), with a per-split range from $-0.092$ to $+0.449$ — a real but small signal whose standard deviation across splits equals its mean, so a single split supports any conclusion one wants. These numbers are from one table and the authors say so; the audit procedure is what transfers.

```python
import numpy as np
import pandas as pd

def duplication_census(df, molecule_col="guide_sequence", target_col="gene"):
    """Report the effective size of a potency table. Run this before any split:
    the number of distinct molecules, not the number of rows, is the dataset size."""
    per_mol = df.groupby(molecule_col).size()
    return {
        "records": len(df),
        "unique_molecules": int(per_mol.size),
        "records_per_molecule_median": float(per_mol.median()),
        "records_per_molecule_mean": float(per_mol.mean()),
        "records_per_molecule_max": int(per_mol.max()),
        "targets": int(df[target_col].nunique()),
        "top5_molecule_counts": per_mol.nlargest(5).tolist(),
    }

def measure_leakage(train_df, test_df, molecule_col="guide_sequence",
                    target_col="gene", all_targets=None):
    """Leakage as a measured number, not a promise. Report alongside target
    coverage, so a low-leakage split is not silently a narrowed-target split."""
    train_mols = set(train_df[molecule_col])
    leaked = test_df[molecule_col].isin(train_mols)
    targets = set(all_targets if all_targets is not None
                  else pd.concat([train_df, test_df])[target_col])
    return {
        "leakage_fraction": float(leaked.mean()),
        "n_test": len(test_df),
        "targets_missing_from_test": sorted(targets - set(test_df[target_col])),
    }

def group_split_scores(df, splitter, fit_predict, n_repeats=20, **kw):
    """With sd approximately equal to mean, one split is not a measurement.
    Report the distribution over repetitions and the t-statistic."""
    rhos = []
    for seed in range(n_repeats):
        tr, te = splitter(df, seed=seed, **kw)
        pred = fit_predict(tr, te)
        rhos.append(np.corrcoef(pred, te["efficacy"].to_numpy())[0, 1])
    rhos = np.asarray(rhos)
    se = rhos.std(ddof=1) / np.sqrt(n_repeats)
    return {"rho_mean": float(rhos.mean()), "rho_sd": float(rhos.std(ddof=1)),
            "rho_se": float(se), "t": float(rhos.mean() / se),
            "rho_min": float(rhos.min()), "rho_max": float(rhos.max()),
            "n_repeats": n_repeats}
```

The structure generalizes to every dataset that joins a molecule to measurements across conditions — ASOs, CRISPR guides, aptamers, peptide potency tables — and the audit costs nothing: counting distinct molecules per column and measuring a proposed split's leakage requires no model (Ch. 14).

Off-target prediction has the same discipline problem and more consequence. DeepRNAi (bioRxiv 10.64898/2026.11.12.766311) predicts on- and off-target siRNA activity together and establishes a benchmark for it, which is the right pairing because a potency model that ignores off-targets selects for seed-promiscuous guides. Toxicity prediction for chemically modified siRNAs exists as a usable service (TOXsiRNA, bioRxiv 10.64898/2026.02.12.705521), and interpretability claims in this area need their own validation before saliency maps are used to motivate sequence edits (arXiv:2602.10152).

Representation is the remaining open question. Most models encode a predefined molecular representation and leave the biology of the RNA target outside it; OligoBench (arXiv:2612.36282) benchmarks foundation models on biological feature discovery in oligonucleotide design, testing whether target context learned from sequence models adds what hand-built representations omit. Auto-evolved design kits (arXiv:2612.13014) address the related problem that validating a nucleic-acid design is itself expensive.

Analytical chemistry is a quiet but real bottleneck: retention-time prediction for ASOs supports the purification and characterization that manufacturing requires (arXiv:2511.15753), and an oligonucleotide's impurity profile — n−1 deletions, diastereomer distribution, residual protecting groups — is a regulatory object.

## What to require

- The **full modification pattern**, position by position, not "modified siRNA". Two molecules with the same sequence and different patterns are different drugs.
- **Stereochemistry** where PS linkages are present: mixture or stereopure, and if stereopure, the configuration at each position.
- For a potency model: the **duplication census** of the training table, the **measured leakage** of the split, **target coverage** of the test set, and a mean over repetitions with its spread. A single-split $\rho$ at these dataset sizes is not a measurement.
- **Off-target assessment alongside potency**, since the two trade against each other through affinity.
- For an *in vivo* claim: the route, the conjugate or formulation, and the tissue — hepatic delivery via GalNAc does not generalize to anywhere else.
