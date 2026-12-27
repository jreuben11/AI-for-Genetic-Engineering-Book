# Chapter 400 - Reverse Vaccinology and Multi-Epitope Design

- [Reverse vaccinology](#reverse-vaccinology)
- [Multi-epitope construct design](#multi-epitope-construct-design)
- [Population coverage analysis](#population-coverage-analysis)
- [Structural and immune-simulation evaluation](#structural-and-immune-simulation-evaluation)
- [What a construct design establishes](#what-a-construct-design-establishes)

## Reverse vaccinology

Classical vaccinology cultures the pathogen, fractionates it, and tests fractions for protection. Reverse vaccinology starts from the genome: predict the proteome, filter for surface-exposed and conserved proteins, express the candidates, and test them. Rappuoli's group established it against serogroup B *Neisseria meningitidis*, where the capsule is a self-antigen and classical approaches had failed for decades; the approach yielded the antigens in 4CMenB (Bexsero), the first vaccine developed this way and an approved product.

The genome-to-candidate filter:

```python
"""Reverse-vaccinology triage over a predicted proteome.
Each filter is a separate tool; the pipeline is the ordering, which puts the
cheap high-specificity filters first."""
from dataclasses import dataclass

@dataclass
class ProteinCandidate:
    protein_id: str
    sequence: str
    signal_peptide: bool          # SignalP 6.0
    n_transmembrane: int          # DeepTMHMM
    subcellular: str              # PSORTb / pLoc
    is_lipoprotein: bool          # LipoP
    host_homology_identity: float # BLASTP vs human proteome, max identity
    conservation: float           # fraction of strains carrying an ortholog
    essential: bool               # DEG / transposon screen
    expressed_in_vivo: bool       # RNA-seq or proteomics from infection

def triage(c: ProteinCandidate,
           max_tm_for_vaccine=1,
           max_host_identity=0.35,
           min_conservation=0.90):
    reasons = []
    surface = (c.signal_peptide or c.is_lipoprotein
               or c.subcellular in {"OuterMembrane", "Extracellular",
                                    "CellWall", "CytoplasmicMembrane"})
    if not surface:
        reasons.append("not predicted surface-exposed or secreted")
    if c.n_transmembrane > max_tm_for_vaccine:
        reasons.append(f"{c.n_transmembrane} TM helices: hard to express soluble")
    if c.host_homology_identity > max_host_identity:
        reasons.append("human homology: autoimmunity risk")
    if c.conservation < min_conservation:
        reasons.append("not conserved across strains")
    if not c.expressed_in_vivo:
        reasons.append("no evidence of expression during infection")
    return {"protein_id": c.protein_id, "pass": not reasons, "reasons": reasons,
            "priority": "high" if (not reasons and c.essential) else "normal"}
```

The ordering matters: the human-homology filter is cheap and removes candidates that would be both ineffective (tolerized) and dangerous (autoimmune), and the transmembrane-count filter removes candidates that are good antigens and impossible to manufacture. The in-vivo expression filter is the one most often omitted and the one that most improves the hit rate, because a protein not expressed during infection is not a target whatever its surface localization.

What reverse vaccinology delivers is a shortlist of 10–50 proteins from a proteome of thousands, for experimental testing. 4CMenB's development required expressing ~350 candidates and testing them in bactericidal assays. The computation reduced the experiment by two orders of magnitude; it did not replace it.

## Multi-epitope construct design

The design: select epitopes (Ch. 399), concatenate them with linkers, add an adjuvant moiety and tags, and express as a single recombinant protein or encode as mRNA/DNA.

**Linkers** are not spacers; they determine whether the epitopes are liberated correctly:

| Linker | Composition | Purpose |
|---|---|---|
| AAY | Ala-Ala-Tyr | between CTL epitopes; the C-terminal Tyr matches proteasomal cleavage preference |
| GPGPG | Gly-Pro-Gly-Pro-Gly | between HTL epitopes; prevents junctional epitope formation and provides flexibility |
| KK | Lys-Lys | between B-cell epitopes; cathepsin B cleaves after basic residues |
| EAAAK | rigid α-helical | between an adjuvant domain and the epitope string, to keep them independently folded |
| (G₄S)ₙ | flexible | general-purpose spacer |

**Adjuvant moieties** fused at the N-terminus: β-defensin-2 or -3 (CCR6 agonist, recruits immature dendritic cells), flagellin (TLR5 agonist), HBHA (heparin-binding haemagglutinin, TLR4), the 50S ribosomal protein L7/L12, RS09 peptide (TLR4). The choice determines which innate pathway is engaged and therefore the polarization of the response, and most published constructs select one without stating why.

**The junctional epitope problem** is specific to this design and under-addressed. Concatenating epitope A and epitope B creates new sequence at the junction, which can itself be a binder — an epitope that exists in the construct and not in the pathogen. Consequences: the response is diverted to a sequence with no counterpart in the target, and the junctional epitope may cross-react with a human sequence. The GPGPG linker exists to suppress this. A construct should be re-scanned across its junctions after assembly:

```python
def junctional_epitopes(epitopes, linkers, mhc_predictor, lengths=(8, 9, 10, 11)):
    """Scan the assembled construct for binders that span a junction, i.e.
    epitopes created by the assembly and absent from the source antigen."""
    construct, boundaries, pos = "", [], 0
    for i, ep in enumerate(epitopes):
        construct += ep
        pos += len(ep)
        if i < len(linkers):
            boundaries.append((pos, pos + len(linkers[i])))
            construct += linkers[i]
            pos += len(linkers[i])

    spans_junction = lambda s, e: any(not (e <= b0 or s >= b1)
                                      for b0, b1 in boundaries)
    hits = []
    for L in lengths:
        for s in range(len(construct) - L + 1):
            e = s + L
            pep = construct[s:e]
            if not spans_junction(s, e):
                continue
            pred = mhc_predictor(pep)
            if pred["best_el_rank"] <= 2.0:
                hits.append({"peptide": pep, "start": s,
                             "el_rank": pred["best_el_rank"],
                             "allele": pred["best_allele"]})
    return {"construct": construct, "length": len(construct),
            "junctional_binders": sorted(hits, key=lambda h: h["el_rank"])}
```

## Population coverage analysis

The design target is that a high fraction of the intended population presents at least one construct epitope. The calculation is in Ch. 398; the design problem is to select an epitope set maximizing coverage subject to a length budget, which is a weighted maximum-coverage problem — NP-hard, well approximated by the greedy algorithm with its standard $(1 - 1/e)$ guarantee.

```python
import numpy as np

def greedy_epitope_selection(candidates, allele_frequencies, budget_residues,
                             coverage_fn):
    """candidates: [{'peptide':..., 'alleles': set(...)}]. Greedily add the
    epitope giving the largest marginal coverage gain per residue."""
    selected, used, covered = [], 0, set()
    remaining = list(candidates)
    base = coverage_fn(covered, allele_frequencies)["coverage"]
    while remaining:
        best, best_gain = None, 0.0
        for c in remaining:
            cost = len(c["peptide"])
            if used + cost > budget_residues:
                continue
            gain = (coverage_fn(covered | c["alleles"],
                                allele_frequencies)["coverage"] - base) / cost
            if gain > best_gain:
                best, best_gain = c, gain
        if best is None:
            break
        selected.append(best)
        covered |= best["alleles"]
        used += len(best["peptide"])
        base = coverage_fn(covered, allele_frequencies)["coverage"]
        remaining.remove(best)
    return {"selected": selected, "residues_used": used,
            "coverage": base, "n_epitopes": len(selected)}
```

Coverage must be computed for each target population separately. A construct giving 97% coverage in a European-ancestry population can give substantially less in a West African or East Asian population, because HLA allele frequencies differ sharply, and reporting a single global figure obscures this. The coverage calculation is also the step where the chapter's whole exercise is most vulnerable to the presentation-versus-immunogenicity gap: the computed coverage assumes every predicted binder is presented and recognized.

## Structural and immune-simulation evaluation

Standard practice in the published literature is to follow construct assembly with:

1. **Structure prediction** of the construct (AlphaFold2/3, I-TASSER, trRosetta), refinement, and validation by Ramachandran statistics and ERRAT/Verify3D scores.
2. **Molecular docking** of the construct against TLR4, TLR2 or another innate receptor, scored by a docking function.
3. **Molecular dynamics** of the docked complex, reported as RMSD, RMSF, radius of gyration and hydrogen-bond counts over 50–200 ns.
4. **Normal mode analysis** (iMODS) reporting deformability and eigenvalues.
5. **In-silico immune simulation** (C-ImmSim, or an agent-based alternative) reporting predicted antibody titres, B- and T-cell population dynamics, interferon and interleukin levels over simulated days, usually with three doses four weeks apart.
6. **Codon optimization** and in-silico cloning into pET-28a, reported with CAI and GC content.

Each of these computes something. What they jointly establish about whether the construct protects is the subject of Ch. 402, and the short answer is: very little. Taking them in turn — a predicted structure of a linker-joined epitope concatemer is a prediction of a largely disordered chain, for which confidence metrics are low and the predicted fold has no particular meaning; docking a whole protein construct to TLR4 with a scoring function parameterized on small-molecule and protein–protein complexes is outside every validated regime; and C-ImmSim's output is the behaviour of a parameterized ODE/agent model whose parameters were not fitted to this construct, so its predicted titre curve is a property of the model, not of the vaccine.

The evaluations that do carry information at this stage, and that are run far less often:

- **Expression and solubility prediction**, followed by actual expression. A construct that cannot be expressed solubly is not a candidate, and this is the most frequent practical failure.
- **Junctional epitope scanning**, as in the construct design above.
- **Human proteome cross-reactivity**: BLASTP of every epitope and every junction against the human proteome, with hits above the FAO/WHO-style identity criteria reported.
- **Aggregation prediction** on the assembled construct.
- **Population coverage stratified by ancestry**, as in the coverage analysis above.
- **Immunopeptidomics confirmation** that the selected epitopes are actually presented by the relevant cells.

## What a construct design establishes

A designed multi-epitope construct is a hypothesis of the form: *this concatenation, expressed and adjuvanted, will elicit T- and B-cell responses against conserved epitopes of the target in a high fraction of the population.*

The computation supports the parts in the following order of confidence:

| Claim | Support |
|---|---|
| These peptides bind these HLA alleles | good; well-validated predictors (Ch. 398) |
| These peptides are presented | moderate; EL-trained predictors, better with immunopeptidomics |
| The epitopes are conserved across strains | good, with sampling caveats |
| No epitope resembles a human sequence | good; it is a sequence search |
| Population coverage is X% | conditional on every binder being presented and recognized |
| These peptides are immunogenic | weak; ~6% of predicted neoepitopes validated in TESLA (Ch. 404) |
| The construct expresses solubly | untested until it is expressed |
| The construct elicits the simulated titres | not established by the simulation |
| The construct protects | not addressed at all |

Designing the construct is legitimate and useful work. Presenting rows 7–10 as supported by the computation is where the literature of Ch. 402 goes wrong.
