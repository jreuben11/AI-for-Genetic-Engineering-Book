# Chapter 450 - Enzyme Discovery and Biocatalysis

- [Retrobiosynthesis and pathway search](#retrobiosynthesis-and-pathway-search)
- [Enzyme-reaction matching](#enzyme-reaction-matching)
- [Generative design of industrial biocatalysts](#generative-design-of-industrial-biocatalysts)
- [Experimental feedback loops that improve both enzyme and model](#experimental-feedback-loops-that-improve-both-enzyme-and-model)
- [What is reliable](#what-is-reliable)

A pathway is a sequence of chemical transformations; an enzyme is required for each. Enzyme discovery asks which enzyme performs a needed transformation, and biocatalysis asks whether it performs it well enough — fast enough, stable enough, at the required concentration, in the required solvent — to be used industrially. The two questions have different methods and a shared bottleneck: activity on a non-natural substrate is not predictable from sequence to useful accuracy, so measurement is required and the method's value lies in how few measurements it needs.

## Retrobiosynthesis and pathway search

Given a target molecule and a host's native metabolites, find a sequence of enzymatic reactions connecting them. The structure is identical to retrosynthesis in Track C, with the reaction vocabulary replaced by enzymatic reaction rules.

**Reaction rules** are generalized transformations extracted from known enzymatic reactions, and their generality is the parameter that decides whether the search proposes few known reactions or many that no enzyme performs. The rule systems and their construction are Ch. 202; what matters for a production host is that a loose rule set shifts the burden onto the enzyme-matching step below, because most of what it proposes has no catalyst.

**Search.** Apply rules in reverse from the target, expanding a retrosynthetic tree until reaching host metabolites. The branching factor is large, so the search needs a heuristic: enzyme availability, thermodynamic feasibility, pathway length, and the number of non-native steps.

**Thermodynamics as a filter.** A proposed pathway must be thermodynamically feasible at physiological concentrations. Component-contribution $\Delta_r G'^\circ$ estimates and max-min driving force analysis, which returns the maximum achievable value of the smallest driving force across a pathway's steps and the reactions that sit at it, are Ch. 249. A route whose MDF is below a few kJ/mol per step is not operable however good the enzymes are, so the filter runs before enzyme matching and removes a large fraction of rule-generated proposals at negligible cost.

## Enzyme-reaction matching

Given a desired transformation, which sequence catalyses it? Three approaches with different coverage.

**EC-number and similarity-based retrieval.** Match the transformation to an EC class, retrieve sequences annotated with it. Reliable for known reactions, useless for novel ones, and limited by EC's coarseness — one EC number can cover enzymes with very different substrate scopes.

**Learned enzyme-reaction scoring.** Train a model to score (sequence, reaction) compatibility, using known enzyme-reaction pairs as positives. CLEAN and similar contrastive approaches embed sequences and EC classes into a shared space, improving functional annotation over BLAST-based transfer, particularly for under-characterized families. The models predict *annotation*, which is a weaker claim than activity on a specific non-natural substrate.

**Active-site and docking-based scoring.** Model the substrate in the predicted active site and score complementarity. Expensive per pair, and the accuracy of docking scores for catalytic competence (as opposed to binding) is low (Track G), but it has the advantage of applying to substrates no enzyme has been reported to accept.

```python
def shortlist_enzymes(target_reaction, rule_matches, sequence_db,
                      ec_model, structure_model, k=50):
    """Compose cheap and expensive scores: retrieve broadly, re-rank narrowly."""
    # 1. Broad retrieval by predicted EC compatibility (cheap, whole database)
    ec = ec_model.predict_ec(target_reaction)
    cands = sequence_db.query(ec_prefix=ec[:3], max_n=5000)
    # 2. Embedding similarity to known catalysts of the same transformation
    known = [m.enzyme_seq for m in rule_matches if m.enzyme_seq]
    if known:
        q = np.mean([ec_model.embed(s) for s in known], axis=0)
        sims = np.array([q @ ec_model.embed(c.seq) for c in cands])
        cands = [cands[i] for i in np.argsort(-sims)[:500]]
    # 3. Structural re-ranking of the shortlist only
    scored = [(c, structure_model.score(c.seq, target_reaction.substrate))
              for c in cands[:200]]
    return sorted(scored, key=lambda t: -t[1])[:k]
```

## Generative design of industrial biocatalysts

Beyond retrieval, generation: design an enzyme sequence for a transformation. The capability that exists is generation *within* a family — a generative protein language model or an inverse-folding model conditioned on a scaffold produces sequences that fold, are soluble, and retain the family's activity, often with improved stability. The capability that does not exist is designing a catalyst for a transformation no natural enzyme performs, at industrially relevant rates; *de novo* enzyme design has produced catalysts with measurable activity many orders of magnitude below natural enzymes, improvable by directed evolution.

For industrial biocatalysis the practically important generative applications are therefore the ones where a starting enzyme exists:

**Thermostability.** The best-served objective. Stability is predictable from sequence and structure to useful accuracy — consensus design (substitute each position with the family's most common residue), ΔΔG predictors, and protein-language-model likelihood all raise melting temperature reliably, and they stack. Stability gains also buy evolvability, because a stabilized scaffold tolerates the destabilizing mutations that change activity.

```python
def consensus_design(msa, wt_seq, min_freq=0.5, max_muts=15, exclude=()):
    """Consensus substitutions: the most reliable stability gain available.

    Positions where the family consensus differs from the wild type and the
    consensus is well supported. Excludes active-site and interface positions,
    which must be supplied — consensus does not know what is catalytic.
    """
    import numpy as np
    from collections import Counter
    props = []
    for i in range(len(wt_seq)):
        if i in exclude:
            continue
        col = Counter(s[i] for s in msa if s[i] != "-")
        if not col:
            continue
        aa, n = col.most_common(1)[0]
        f = n / sum(col.values())
        if aa != wt_seq[i] and f >= min_freq:
            props.append({"pos": i, "wt": wt_seq[i], "mut": aa, "freq": f})
    return sorted(props, key=lambda p: -p["freq"])[:max_muts]
```

**Substrate-scope expansion.** Change which substrates an enzyme accepts. Active-site redesign guided by structure plus a measured small library; the design narrows the library, measurement does the rest.

**Cofactor engineering.** Switching an enzyme's cofactor preference — most commonly NADPH to NADH, because NADH is cheaper and more abundant in the cell and because a pathway's redox balance is a stoichiometric constraint the GEM represents exactly (Ch. 445). The structural determinants of cofactor specificity are a small, well-characterized set of residues contacting the 2′-phosphate, so this is one of the few enzyme-engineering objectives where rational design has a high success rate.

**Solvent and process tolerance.** Activity in organic co-solvent, at non-physiological pH, at high substrate concentration. Poorly predicted, measured directly, and frequently the property that determines industrial viability.

## Experimental feedback loops that improve both enzyme and model

The loop is Ch. 458's: design a library, measure activity, fit a sequence-to-activity model, design the next library. Enzyme engineering is the setting where this is best demonstrated, because the assays are quantitative and parallelizable (plate-based kinetics, growth coupling, fluorescence-activated sorting of displayed variants) and the design space is a protein.

Two campaign-design choices determine the outcome.

**Library diversity versus depth.** A library of many single mutants gives a clean additive model and no information about epistasis; a library of combined mutations gives epistatic information and poorer coverage. The productive compromise is a single-mutant scan in round one to identify beneficial positions, then combinations of the top positions in round two — which is also the design that the measured data support, since single-mutant effects are mostly additive and the deviations are concentrated among the beneficial ones.

**Assay fidelity.** A high-throughput proxy assay (growth, fluorescence) measures something correlated with the objective, not the objective. The correlation must be measured on a calibration set, and the campaign optimizes the proxy — so a proxy whose correlation with true activity breaks down at high activity, which is common for growth-coupled assays that saturate, caps the campaign at that point.

## What is reliable

Thermodynamic feasibility filtering: reliable and cheap, use it on every proposed pathway. Enzyme retrieval for known transformations: reliable. Thermostability engineering: reliable, with measured success rates across many campaigns. Cofactor switching: reliable. Substrate-scope expansion with a measured library: works, at a cost of hundreds to thousands of variants. *De novo* catalyst design for a novel transformation at industrial rates: not available. Predicting k<sub>cat</sub> on a non-natural substrate from sequence: ranking only, and poorly (Ch. 447).

The pattern across this chapter matches the rest of Track H: computation reliably narrows a search space that would otherwise be intractable, and measurement does the selection. Pathways proposed and filtered computationally, enzymes retrieved and shortlisted computationally, libraries designed computationally, and the activity determined experimentally.
