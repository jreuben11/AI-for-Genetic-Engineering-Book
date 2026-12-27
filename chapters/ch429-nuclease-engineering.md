# Chapter 429 - Nuclease Engineering

- [Discovery from metagenomes](#discovery-from-metagenomes)
- [Compaction for delivery](#compaction-for-delivery)
- [PAM engineering](#pam-engineering)
- [Specificity engineering](#specificity-engineering)
- [Protein-language-model-guided variant design](#protein-language-model-guided-variant-design)
- [Closed-loop campaigns](#closed-loop-campaigns)

The effectors in use are natural proteins with engineered modifications. Nuclease engineering addresses four constraints simultaneously: PAM availability restricts which sites are targetable; size restricts delivery; specificity sets the safety margin; and activity in the relevant cell type sets efficacy. These objectives conflict, and the engineering campaigns of the last decade are a record of which trades are available.

## Discovery from metagenomes

The CRISPR-Cas diversity in sequenced microbial and viral genomes vastly exceeds what is characterized. Discovery pipelines mine assembled metagenomes for the structural signature of a CRISPR locus: a repeat array detected by self-similarity, with adjacent open reading frames whose domain composition matches a known effector family. The pipeline is a bioinformatics problem of the kind Track A covers, applied at the scale of petabase-level public archives.

```python
def find_cas_loci(contigs, hmm_profiles, min_repeats=3):
    """Locate candidate CRISPR-Cas loci: repeat array + adjacent effector ORF."""
    out = []
    for c in contigs:
        arrays = detect_repeat_arrays(c.seq, min_repeats=min_repeats)   # MinCED/PILER-CR class
        if not arrays:
            continue
        orfs = call_orfs(c.seq)
        for arr in arrays:
            near = [o for o in orfs if abs(o.start - arr.end) < 20_000
                    or abs(arr.start - o.end) < 20_000]
            for o in near:
                hits = hmmscan(o.aa, hmm_profiles)       # RuvC, HNH, HEPN, TnpB, IscB
                if not hits:
                    continue
                out.append({
                    "contig": c.id, "orf": o.id, "aa_len": len(o.aa),
                    "domains": [h.name for h in hits],
                    "repeat_consensus": arr.consensus,
                    # Spacer-derived PAM hypothesis: align spacers to their protospacer
                    # sources in viral databases, read flanking composition.
                    "pam_hypothesis": infer_pam_from_spacers(arr.spacers),
                })
    return out
```

`infer_pam_from_spacers` is the step that makes discovery computationally productive: spacers in a natural array were acquired from phage and plasmid genomes, so aligning them against viral sequence databases and reading the flanking nucleotide composition of the matched protospacers yields a PAM hypothesis before any biochemistry. The hypothesis is then tested with a PAM-depletion library — a plasmid library randomized at the candidate PAM positions, depleted by the purified effector, sequenced to produce a PAM wheel.

This pipeline produced Cas12f/Cas14 (the compact type V effectors), Cas13 variants with reduced collateral activity, and the IscB and TnpB ancestral families. Its yield is high in novel *orthologs* and low in novel *functions*: most discovered effectors do what a characterized relative does, with different PAM and size.

## Compaction for delivery

SpCas9 is 4.1 kb of coding sequence. An AAV genome holds about 4.7 kb including ITRs, promoter, polyadenylation signal and the sgRNA cassette, so SpCas9 does not fit in a single AAV with its own guide and a useful promoter. Base and prime editors are larger still — a prime editor is roughly 6.3 kb — and require dual-AAV split-intein reconstitution, which halves effective dose and adds a reconstitution efficiency term.

Compaction options and their costs:

| Effector | Size (aa) | PAM | Trade |
|---|---|---|---|
| SpCas9 | 1368 | NGG | reference; does not fit single AAV |
| SaCas9 | 1053 | NNGRRT | fits single AAV; restrictive PAM |
| Nme2Cas9 | 1082 | N₄CC | fits; high intrinsic specificity (24-nt guide) |
| CjCas9 | 984 | N₄RYAC | smallest characterized Cas9; very restrictive PAM |
| Cas12f/Cas14 | ~400-700 | T-rich | very small; low activity before engineering |
| IscB / TnpB | ~400-500 | TAM | smallest; substantial engineering needed |

Engineering campaigns on Cas12f (enCas12f, and successive variants) raised activity by orders of magnitude from the wild-type baseline through sgRNA scaffold engineering and protein mutation, bringing it into the usable range while preserving single-AAV packageability. The pattern generalizes: the small effectors are not weak because they are small but because they are weakly adapted to the mammalian nuclear environment, and both the guide scaffold and the protein respond to engineering.

## PAM engineering

PAM specificity is determined by a small number of residues in the PAM-interacting domain, which makes it an unusually tractable engineering target. Structure-guided mutation plus directed evolution produced SpCas9-VQR, -EQR, -VRER (altered PAMs), xCas9 (broadened via phage-assisted continuous evolution), SpCas9-NG (NG PAM), and SpRY (near-PAMless, NRN > NYN). The cost is systematic: relaxed PAM recognition means more candidate off-target sites, and the off-target set of a PAM-relaxed variant is not a subset of wild-type's, so a wild-type-trained off-target screen is not conservative for it (Ch. 420).

## Specificity engineering

The high-fidelity variants — SpCas9-HF1 (alanine substitution of four non-target-strand phosphate contacts), eSpCas9(1.1) (neutralizing the positively charged non-target-strand groove), HypaCas9 (REC3 mutations), evoCas9, Sniper-Cas9 — all operate on the conformational checkpoint of Ch. 418, raising the barrier to HNH docking so that an imperfect R-loop does not progress to cleavage. They reduce off-target cleavage substantially and reduce on-target activity at some sites, particularly those with truncated or mismatched guides, and their activity profiles across guides are different enough from wild-type that the DeepHF panel treats each as a separate prediction task (Ch. 419). A wild-type-calibrated efficacy predictor under-covers badly on engineered nucleases — 0.182 coverage for eSpCas9 and 0.509 for SpCas9-HF1 at nominal 0.90 — and because these panels share over 93% of their guide sets with wild-type, the shift is concept shift at matched inputs, which covariate reweighting cannot address. Recalibrating on 50 in-domain labels restores coverage (Ch. 475, Ch. 476).

## Protein-language-model-guided variant design

The modern alternative to structure-guided point mutation is to treat the nuclease as a protein-design target (Track B, Part XVI). The recipe:

1. Build an MSA of the effector family from the metagenomic discovery pipeline.
2. Score candidate variants with a protein language model — zero-shot log-likelihood ratios for ESM-class models, or an MSA-conditioned model for family-specific signal.
3. Filter structurally: predicted structure (an AlphaFold- or Boltz-class model) must retain the fold and the catalytic residue geometry; mutations at the DNA interface are scored separately against a docked complex.
4. Synthesize a library of a few hundred to a few thousand variants, measure activity and specificity in a pooled assay, fit a regression model, and iterate (Ch. 458).

```python
import numpy as np

def zero_shot_variant_scores(plm, wt_seq: str, positions, alphabet="ACDEFGHIKLMNPQRSTVWY"):
    """Masked-marginal zero-shot scores for single mutants at given positions.

    Returns {(pos, aa): log p(mut) - log p(wt)} using the model's masked
    distribution at each position — the standard ESM zero-shot protocol.
    """
    scores = {}
    logits = plm.masked_logits(wt_seq, positions)        # (len(positions), 20) log-probs
    for row, pos in zip(logits, positions):
        wt_lp = row[alphabet.index(wt_seq[pos])]
        for aa in alphabet:
            if aa == wt_seq[pos]:
                continue
            scores[(pos, aa)] = float(row[alphabet.index(aa)] - wt_lp)
    return scores

def propose_library(scores, n=2000, max_muts=3, exclude_positions=()):
    """Combinatorial library from top-ranked single mutants, excluding catalytic sites."""
    singles = sorted((s for s in scores.items() if s[0][0] not in exclude_positions),
                     key=lambda kv: -kv[1])[:60]
    rng = np.random.default_rng(0)
    lib = set()
    while len(lib) < n:
        k = rng.integers(1, max_muts + 1)
        pick = rng.choice(len(singles), size=k, replace=False)
        muts = tuple(sorted(singles[i][0] for i in pick))
        if len({p for p, _ in muts}) == len(muts):        # one mutation per position
            lib.add(muts)
    return sorted(lib)
```

Excluding the catalytic residues is not optional: a language model trained on natural sequences will happily propose substitutions at RuvC and HNH catalytic aspartates and histidines, because those positions vary across the family in ways that correlate with function the model does not represent.

## Closed-loop campaigns

The full loop — design a library, measure it, refit the model, design the next library — is the directed-evolution-with-a-model pattern of Ch. 458 applied to nucleases, and it is one of the better-documented application areas because the assays are pooled and quantitative. A nuclease campaign has a convenient property: on-target activity and off-target activity can be measured in the same pooled experiment using matched and mismatched target libraries, so the multi-objective signal arrives at the same cost as the single-objective one. Autonomous Science Bench (Ch. 468) budgets design-build-test-learn campaigns of this shape for exactly this reason: the objective is measurable, the design space is well-defined, and the budget is countable.

What such campaigns reliably deliver is modest multiplicative improvement in a measured objective over a handful of rounds. What they have not delivered is a nuclease with a genuinely new capability — a new PAM class, a new substrate, or specificity beyond what the high-fidelity variants already achieve. The engineering frontier is where it has been: compaction without activity loss, and PAM breadth without specificity loss. Both are trade-offs with measured exchange rates rather than problems awaiting a better optimizer.
