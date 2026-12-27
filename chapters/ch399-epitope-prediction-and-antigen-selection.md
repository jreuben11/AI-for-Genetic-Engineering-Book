# Chapter 399 - Epitope Prediction and Antigen Selection

- [B-cell epitopes: linear and conformational](#b-cell-epitopes-linear-and-conformational)
- [T-cell epitopes](#t-cell-epitopes)
- [Conservancy](#conservancy)
- [Antigenicity and allergenicity scoring](#antigenicity-and-allergenicity-scoring)
- [Selecting an antigen](#selecting-an-antigen)
- [Reading an epitope-prediction result](#reading-an-epitope-prediction-result)

## B-cell epitopes: linear and conformational

A B-cell epitope is the surface an antibody contacts. Two classes, with very different predictability.

**Linear (continuous) epitopes** are contiguous stretches of 5–20 residues recognized in denatured or unfolded form. Predictors — BepiPred-3.0 (ESM-2 embeddings plus a shallow network), ABCpred, LBtope, iBCE-EL — use propensity scales (hydrophilicity, flexibility, surface accessibility, β-turn propensity) or learned sequence representations. Reported AUCs cluster around 0.6–0.7 on independent test sets.

**Conformational (discontinuous) epitopes** are assembled from residues distant in sequence and adjacent in structure. They comprise the large majority — commonly estimated at ~90% — of epitopes recognized by antibodies against native protein antigens, because antibodies raised against a folded protein see the folded surface. Structure-based predictors: DiscoTope-3.0 (inverse-folding structure representation plus a model trained on antigen structures from SAbDab, and notably usable on predicted structures), ElliPro (protrusion index on the antigen surface), SEPPA, Epitope3D.

**Conformational prediction is substantially weaker than linear prediction**, which is the inverse of what the therapeutic question requires. The reason is not primarily methodological: almost the entire antigen surface is a potential epitope. An antibody can be raised against nearly any exposed patch of a folded protein; which patches are *used* depends on the immunizing repertoire, the adjuvant, the species and chance. The prediction target — "is this patch an epitope" — is poorly defined because the positive class is nearly the whole surface and the negative class is mostly buried residues, which are trivially separable on accessibility alone. Reported AUCs of 0.7 are frequently recoverable from relative solvent accessibility with no model at all, and papers that do not report that baseline have not demonstrated anything.

```python
import numpy as np
from Bio.PDB import PDBParser, ShrakeRupley
from sklearn.metrics import roc_auc_score

THREE_TO_ONE = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q",
                "GLU":"E","GLY":"G","HIS":"H","ILE":"I","LEU":"L","LYS":"K",
                "MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W",
                "TYR":"Y","VAL":"V"}
MAX_ASA = {"A":129,"R":274,"N":195,"D":193,"C":167,"Q":225,"E":223,"G":104,
           "H":224,"I":197,"L":201,"K":236,"M":224,"F":240,"P":159,"S":155,
           "T":172,"W":285,"Y":263,"V":174}

def rsa_baseline(pdb_path, epitope_resids, chain_id="A"):
    """The baseline every conformational-epitope predictor must beat:
    relative solvent accessibility alone."""
    s = PDBParser(QUIET=True).get_structure("ag", pdb_path)[0]
    ShrakeRupley().compute(s, level="R")
    resids, rsa, label = [], [], []
    for r in s[chain_id].get_residues():
        aa = THREE_TO_ONE.get(r.get_resname())
        if aa is None or "CA" not in r:
            continue
        resids.append(r.id[1])
        rsa.append(r.sasa / MAX_ASA[aa])
        label.append(int(r.id[1] in epitope_resids))
    if len(set(label)) < 2:
        return None
    return {"n_residues": len(resids), "n_epitope": sum(label),
            "auc_rsa_only": float(roc_auc_score(label, rsa))}
```

## T-cell epitopes

**CTL (class I) epitopes** for CD8⁺ responses: the pipeline of Ch. 398 — presentation prediction, then immunogenicity. Immunogenicity predictors beyond binding (IEDB's immunogenicity tool, PRIME, DeepImmuno, and the "foreignness" and "agretopicity" features of Ch. 404) add modest discrimination over binding rank, and the modesty is the point.

**HTL (class II) epitopes** for CD4⁺ help: NetMHCIIpan-4.0 for binding, with the register-inference problem making the predictions weaker. These matter more than their treatment in the literature suggests, because CD4⁺ help is required for durable CD8⁺ memory and for class-switched antibody responses. A vaccine construct with CTL epitopes and no HTL epitopes is a construct designed to produce a transient response.

## Conservancy

For a pathogen target, an epitope must be conserved across circulating genotypes or the vaccine covers only the strains it was designed against.

```python
import numpy as np
from collections import Counter

def epitope_conservancy(epitope: str, aligned_sequences, start_in_alignment,
                        identity_thresholds=(1.0, 0.9, 0.8)):
    """Fraction of sequences in which the epitope is present at or above
    each identity threshold. Requires a proper MSA; naive substring search
    over unaligned sequences misses indel-shifted matches."""
    k = len(epitope)
    out, variants = {}, Counter()
    for seq in aligned_sequences:
        window = seq[start_in_alignment:start_in_alignment + k].replace("-", "")
        if len(window) != k:
            variants["<gapped>"] += 1
            continue
        variants[window] += 1
    total = sum(variants.values())
    for thr in identity_thresholds:
        n = sum(c for v, c in variants.items()
                if v != "<gapped>"
                and sum(a == b for a, b in zip(v, epitope)) / k >= thr)
        out[f"conserved_at_{thr:.0%}"] = n / total
    out["n_sequences"] = total
    out["distinct_variants"] = len(variants)
    out["most_common_variants"] = variants.most_common(5)
    return out
```

Two cautions. Sequence databases are sampling-biased — GISAID over-represents sequences from high-surveillance countries and from outbreak clusters — so a "99% conserved" figure reflects the sampled population, not the circulating one. And conservancy must be computed over the period and geography where the vaccine will be used, not over all sequences ever deposited; an epitope conserved across 20 years of accumulated sequences may be under active selection now.

## Antigenicity and allergenicity scoring

These two scores appear in essentially every multi-epitope vaccine paper and deserve specific scrutiny, because they carry much less information than their routine presentation implies.

**VaxiJen** classifies proteins as antigen or non-antigen from auto-cross-covariance transforms of physicochemical property sequences, with a default threshold of 0.4 (bacteria) or 0.5. Its training sets are whole proteins — known protective antigens against non-antigen proteins — and its validation was on whole proteins. Applying it to a 9- or 25-residue epitope, or to a concatenated multi-epitope construct, is an application outside its training distribution, and the output in that regime has no established meaning. The score is nonetheless reported to three decimal places throughout the immunoinformatics literature.

**AllerTOP / AllergenFP / AlgPred** predict allergenicity by similarity to known allergens. These are more defensible, because the underlying biology — cross-reactivity with IgE raised against a known allergen — genuinely is a sequence-similarity question, and the FAO/WHO criteria (35% identity over 80 residues, or an exact 6-residue match) are the regulatory standard the tools approximate. Use the FAO/WHO criteria directly and report the matched allergen; a bare "non-allergen" classification is not actionable.

**ToxinPred** and similar toxicity predictors have the same character: a similarity search presented as a classifier.

The general rule for all of these: report what was matched and at what identity, not the classifier output. A reviewer can assess "no match above 25% identity to any allergen in the AllergenOnline database"; nobody can assess "AllerTOP: non-allergen".

## Selecting an antigen

For a pathogen, the question precedes epitope prediction: which protein?

**Criteria**, in order of how often they decide the outcome:

1. **Surface exposure and accessibility to antibody.** Determined from topology prediction (SignalP for secretion signals, TMHMM/DeepTMHMM for membrane topology, LipoP for lipoproteins) plus experimental surface proteomics. An intracellular protein cannot be neutralized by antibody, regardless of how antigenic it scores.
2. **Essentiality and conservation.** Escape is cheap if the protein is dispensable.
3. **Functional role.** Antibodies against a receptor-binding domain or a fusion machine neutralize; antibodies against a surface protein with no essential function bind without neutralizing. The distinction between binding and neutralizing titre is the one that predicts protection.
4. **Conformational state.** Class I fusion glycoproteins are metastable, and the prefusion conformation carries the potent neutralizing epitopes while the postfusion conformation carries immunodominant non-neutralizing ones. The RSV F prefusion stabilization (DS-Cav1: a disulfide plus cavity-filling substitutions) raised neutralizing titres by an order of magnitude over postfusion F and is the basis of the approved RSV vaccines; the SARS-CoV-2 spike 2P substitutions are the same strategy. **Stabilizing the correct conformation has mattered more than epitope selection in every recent successful viral vaccine**, and it is a protein-design problem, not an epitope-prediction problem.
5. **Immunodominance and its drawbacks.** The immunodominant epitope is the one most readily recognized and therefore the one under strongest selection. Designing to focus the response on a subdominant conserved epitope — epitope-focused immunogen design, germline-targeting, resurfacing — is the approach taken for HIV and universal influenza vaccines, and it is harder because the response must be redirected against its natural hierarchy.

## Reading an epitope-prediction result

Questions that discriminate an informative result from a routine one:

1. **Which step of the cascade was predicted?** Binding, presentation, or immunogenicity (Ch. 398).
2. **Which alleles, and what is the population coverage calculation's assumption set?**
3. **Was conformational epitope prediction benchmarked against relative solvent accessibility alone?**
4. **Was conservancy computed on a proper alignment, over the relevant time and geography?**
5. **Are the antigenicity and allergenicity scores being used inside or outside their tools' training distributions?**
6. **Is there experimental confirmation of presentation** — immunopeptidomics detecting the peptide on the relevant cells — or only prediction?
7. **Is there experimental confirmation of recognition** — a T-cell assay with the peptide and matched HLA?

Items 6 and 7 are the ones that convert a prediction into evidence, and Ch. 402 covers what the literature looks like when they are absent.
