# Chapter 435 - Immunogenicity Prediction

- [What has to be predicted](#what-has-to-be-predicted)
- [Mapping epitopes on a therapeutic protein](#mapping-epitopes-on-a-therapeutic-protein)
- [Class II and CD4 help](#class-ii-and-cd4-help)
- [Deimmunization as protein design](#deimmunization-as-protein-design)
- [Pre-existing immunity to capsids and editors](#pre-existing-immunity-to-capsids-and-editors)
- [What the predictions are good for](#what-the-predictions-are-good-for)

Every component of a genetic medicine is foreign: the capsid is viral, the editor is bacterial, the guide RNA is a pathogen-associated molecular pattern, and a designed protein is novel by construction. Immunogenicity prediction asks which of these will provoke a response that matters, and it is the one delivery problem where the computational tools are genuinely mature — for one step of the pathway, and markedly less so for the rest.

## What has to be predicted

A T-cell response requires every step of the presentation cascade (Ch. 398) — uptake and degradation, proteasomal cleavage, TAP transport, MHC binding with sufficient affinity and stability, surface display — and then a T cell with a matching receptor that exists in the repertoire and is not tolerized. MHC binding is one link, and it is the link that is accurately predicted. The others are modelled poorly or not at all, which sets the precision ceiling: a predicted binder is a candidate epitope, and the fraction of predicted binders that are immunogenic *in vivo* is low.

B-cell (antibody) responses depend on conformational surface epitopes, which have no comparably accurate predictor. Pre-existing antibodies to AAV capsids are measured, not predicted, by neutralization assay against patient serum.

## Mapping epitopes on a therapeutic protein

NetMHCpan and MHCflurry are the reference predictors; their pan-allele architecture, the binding-affinity versus eluted-ligand distinction that separates what they predict, and the percentile-rank convention for thresholding them are (Ch. 398). Use the eluted-ligand or presentation output, since presentation rather than affinity is the quantity a programme cares about. What differs here is the object: not a tumour's mutant peptides but a complete therapeutic protein, tiled exhaustively, scored against a defined allele panel, and summarized as a per-residue epitope burden that a redesign can act on.

```python
import numpy as np

def tile_peptides(protein: str, lengths=(8, 9, 10, 11)):
    """All candidate class-I peptides from a protein sequence."""
    return [(i, protein[i:i + L]) for L in lengths
            for i in range(len(protein) - L + 1)]

def epitope_burden(protein: str, alleles, predict_rank, rank_cut=0.5):
    """Count and locate predicted strong binders across a patient-relevant allele set.

    predict_rank(peptide, allele) -> percentile rank (NetMHCpan / MHCflurry EL rank).
    Returns per-residue burden, which is what a deimmunisation design targets.
    """
    burden = np.zeros(len(protein))
    hits = []
    for start, pep in tile_peptides(protein):
        for a in alleles:
            r = predict_rank(pep, a)
            if r <= rank_cut:
                burden[start:start + len(pep)] += 1.0
                hits.append({"start": start, "peptide": pep, "allele": a, "rank": r})
    return burden, hits
```

The programme-level quantity is not per-allele binding but the fraction of the intended patient population presenting any of the epitopes found, computed from allele frequencies over the whole panel (Ch. 398). Burden is the design objective; coverage is the risk statement.

## Class II and CD4 help

MHC class II prediction (NetMHCIIpan) is markedly less accurate than class I, for reasons that are structural and not fixable by more training data (Ch. 398). Class II matters because CD4 help is required for a durable antibody response, so class II epitope content predicts the anti-drug-antibody risk that determines whether redosing is possible. The accuracy gap means class II predictions are used as a coarse filter rather than as a quantitative risk estimate.

## Deimmunization as protein design

Given an epitope map, the design task is to remove epitopes while retaining function — a constrained protein-design problem, and one where the two objectives are directly in tension because epitope-dense regions are often structurally important.

Three approaches, in increasing sophistication:

**Point substitution at anchor residues.** Class I binding depends heavily on anchor positions (typically P2 and the C-terminus), so substituting an anchor abolishes binding for that allele. Cheap, local, and liable to break function or create a new epitope in a different register.

**Humanization by germline reversion.** For antibody-derived or human-homologous components, revert non-human residues to the closest human germline. Not applicable to bacterial editors or viral capsids.

**Joint design with an immunogenicity objective.** Run a sequence-design model (ProteinMPNN-class inverse folding, or a generative pLM) with an added penalty on predicted epitope content, so function and immunogenicity are optimized together rather than sequentially. Recent work designs proteins with reduced CD8⁺ T-cell epitopes via policy optimization over a generative model, and reports function-preserving immunogenicity minimization — the key claim being that the function constraint is satisfied, since epitope removal alone is trivial.

```python
def deimmunise_objective(seq, fold_score_fn, predict_rank, alleles,
                         lam=1.0, rank_cut=0.5):
    """Scalarised design objective: structural plausibility minus epitope burden.

    Used as the reward in policy optimisation over a sequence generator, or as
    the acceptance criterion in a Metropolis search over substitutions.
    """
    burden, _ = epitope_burden(seq, alleles, predict_rank, rank_cut)
    return float(fold_score_fn(seq)) - lam * float(burden.sum())

def mutate_accept(seq, pos, aa, score_fn, T=1.0, rng=None):
    """One Metropolis step over single substitutions."""
    import math, random
    rng = rng or random
    cand = seq[:pos] + aa + seq[pos + 1:]
    d = score_fn(cand) - score_fn(seq)
    return (cand, True) if d > 0 or rng.random() < math.exp(d / T) else (seq, False)
```

Two failure modes recur. Removing an epitope for the alleles in the model's panel can create one for an allele outside it, so the objective must cover a population-representative allele set, not a convenient one. And an epitope score on a designed sequence is extrapolation from a predictor fitted to natural peptides (Ch. 398), so the burden being optimized against is itself uncalibrated.

## Pre-existing immunity to capsids and editors

**Capsids.** The clinical picture this sits inside — anti-drug antibodies, their determinants and the assay cascade that measures them — is Ch. 403. Neutralizing antibodies to AAV serotypes are prevalent in adults — seroprevalence varies by serotype and geography and is high enough for common serotypes to exclude a substantial share of candidate patients. The assay is a cell-based neutralization titre against patient serum; prediction from capsid sequence is not reliable, because cross-reactivity is driven by conformational surface epitopes. Capsid engineering that changes a surface loop can change the neutralization profile, and screening engineered capsids against pooled human immunoglobulin is a cheap and informative counter-screen that is frequently skipped.

**Editors.** Anti-Cas9 antibodies and Cas9-reactive T cells pre-exist in a substantial fraction of people, from exposure to *S. pyogenes* and *S. aureus*. The clinical consequence depends on duration: a transiently delivered RNP or mRNA presents briefly, while an AAV-expressed nuclease presents continuously and can lead to clearance of edited cells. This is one more argument for transient delivery of editors (Ch. 434), and it is a direct interaction between the delivery and immunogenicity axes.

**Guide RNA.** Synthetic sgRNAs with 5′ triphosphate activate RIG-I; this is removed by using 5′-hydroxyl synthetic guides or chemically modified termini, and is a formulation rather than a design question.

## What the predictions are good for

MHC class I presentation prediction is accurate enough to be load-bearing in neoantigen selection, where the relevant question is ranking, and the same accuracy transfers to epitope *mapping* of a therapeutic protein. It is not accurate enough to certify that a protein is non-immunogenic: the step from presented peptide to clinical immune response involves repertoire and tolerance, which the models do not represent. The defensible claim from a deimmunization campaign is that predicted epitope burden was reduced by a stated amount against a stated allele panel with function retained, verified by an *ex-vivo* assay — peripheral blood mononuclear cell restimulation, or HLA-transgenic mouse immunization. The claim that cannot be made computationally is that the protein will not provoke a response in a patient.
