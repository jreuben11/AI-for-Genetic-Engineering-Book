# Chapter 435 - Immunogenicity Prediction

Every component of a genetic medicine is foreign: the capsid is viral, the editor is bacterial, the guide RNA is a pathogen-associated molecular pattern, and a designed protein is novel by construction. Immunogenicity prediction asks which of these will provoke a response that matters, and it is the one delivery problem where the computational tools are genuinely mature — for one step of the pathway, and markedly less so for the rest.

## What has to be predicted

A T-cell response requires a chain of events: the protein is taken up and degraded, a peptide survives proteasomal cleavage, is transported by TAP, binds an MHC molecule with sufficient affinity and stability, the complex reaches the cell surface, and a T cell with a matching receptor exists in the repertoire and is not tolerized. MHC binding is one link, and it is the link that is accurately predicted. The others are modelled poorly or not at all, which sets the precision ceiling: a predicted binder is a candidate epitope, and the fraction of predicted binders that are immunogenic *in vivo* is low.

B-cell (antibody) responses depend on conformational surface epitopes, which have no comparably accurate predictor. Pre-existing antibodies to AAV capsids are measured, not predicted, by neutralization assay against patient serum.

## MHC class I binding and presentation

NetMHCpan and MHCflurry are the reference predictors. Both are trained on two label types that it is important to distinguish:

**Binding affinity** data, measured *in vitro* as IC₅₀ against purified MHC, cover thousands of alleles via a pan-allele architecture that encodes the MHC molecule's binding-groove pseudosequence alongside the peptide, enabling prediction for alleles with no training data.

**Eluted-ligand** data, from mass spectrometry of peptides eluted from MHC on cells, measure what is actually presented — which folds in processing, transport and expression. Models trained on eluted ligands (the "EL" output of NetMHCpan-4.x, and MHCflurry's presentation predictor, which combines a binding-affinity model with an antigen-processing model) outperform affinity-only models at the task that matters, because presentation is the quantity, not affinity.

The standard operating convention is percentile rank rather than raw affinity: a peptide's score is its rank within a background distribution of random peptides for that allele, with 0.5% commonly taken as the strong-binder threshold and 2% as weak. Ranks are used because raw affinity scales differ between alleles, so a fixed nM threshold selects very different numbers of peptides per allele.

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

def population_coverage(hits, allele_freqs):
    """Fraction of a population carrying at least one allele that presents some epitope.

    Assumes independence across the two haplotypes at each locus; this
    over-counts for alleles in linkage disequilibrium, so report it as an
    approximation and state the reference population.
    """
    presenting = {h["allele"] for h in hits}
    p_none = 1.0
    for a, f in allele_freqs.items():
        if a in presenting:
            p_none *= (1.0 - f) ** 2
    return 1.0 - p_none
```

Population coverage is the quantity a programme needs, not per-allele binding. An epitope presented only by an allele at 0.5% frequency is a different risk from one presented by HLA-A\*02:01 at roughly 25-30% in European-ancestry populations. Reporting coverage requires stating the reference population, and allele frequencies differ substantially across ancestries — which is one of the concrete ways that representation in reference datasets propagates into unequal performance (Ch. 505).

## Class II and CD4 help

MHC class II prediction (NetMHCIIpan) is markedly less accurate than class I: the binding groove is open at both ends so register is ambiguous, peptides are longer and variable in length, and eluted-ligand data are sparser. Class II matters because CD4 help is required for a durable antibody response, so class II epitope content predicts the anti-drug-antibody risk that determines whether redosing is possible. The accuracy gap means class II predictions are used as a coarse filter rather than as a quantitative risk estimate.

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

Two failure modes recur. Removing an epitope for the alleles in the model's panel can create one for an allele outside it, so the objective must cover a population-representative allele set, not a convenient one. And the class I predictors are trained on natural peptide distributions; a designed sequence is out of that distribution, so predictions on designed proteins are extrapolation and their calibration is unverified (Ch. 476).

## Pre-existing immunity to capsids and editors

**Capsids.** Neutralizing antibodies to AAV serotypes are prevalent in adults — seroprevalence varies by serotype and geography and is high enough for common serotypes to exclude a substantial share of candidate patients. The assay is a cell-based neutralization titre against patient serum; prediction from capsid sequence is not reliable, because cross-reactivity is driven by conformational surface epitopes. Capsid engineering that changes a surface loop can change the neutralization profile, and screening engineered capsids against pooled human immunoglobulin is a cheap and informative counter-screen that is frequently skipped.

**Editors.** Anti-Cas9 antibodies and Cas9-reactive T cells pre-exist in a substantial fraction of people, from exposure to *S. pyogenes* and *S. aureus*. The clinical consequence depends on duration: a transiently delivered RNP or mRNA presents briefly, while an AAV-expressed nuclease presents continuously and can lead to clearance of edited cells. This is one more argument for transient delivery of editors (Ch. 434), and it is a direct interaction between the delivery and immunogenicity axes.

**Guide RNA.** Synthetic sgRNAs with 5′ triphosphate activate RIG-I; this is removed by using 5′-hydroxyl synthetic guides or chemically modified termini, and is a formulation rather than a design question.

## What the predictions are good for

MHC class I presentation prediction is accurate enough to be load-bearing in neoantigen selection, where the relevant question is ranking, and the same accuracy transfers to epitope *mapping* of a therapeutic protein. It is not accurate enough to certify that a protein is non-immunogenic: the step from presented peptide to clinical immune response involves repertoire and tolerance, which the models do not represent. The defensible claim from a deimmunization campaign is that predicted epitope burden was reduced by a stated amount against a stated allele panel with function retained, verified by an *ex-vivo* assay — peripheral blood mononuclear cell restimulation, or HLA-transgenic mouse immunization. The claim that cannot be made computationally is that the protein will not provoke a response in a patient.
