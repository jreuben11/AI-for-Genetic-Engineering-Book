# Chapter 317 - Assembly Methods

- [Choosing a hierarchy](#choosing-a-hierarchy)
- [Overhang selection is the controlling variable in Golden Gate](#overhang-selection-is-the-controlling-variable-in-golden-gate)
- [Junction design for homology-based assembly](#junction-design-for-homology-based-assembly)
- [Error correction](#error-correction)
- [Verification sequencing](#verification-sequencing)
- [Assembly of sequences that resist it](#assembly-of-sequences-that-resist-it)
- [Automation](#automation)

The chemistry of restriction cloning, PCR, Gibson and Golden Gate is Ch. 7. This chapter is about assembly as a *design problem*: choosing a hierarchy, selecting junctions that will not misassemble, correcting errors introduced by synthesis, and verifying the result at a cost that scales.

## Choosing a hierarchy

Assembly methods differ in the number of fragments joined per reaction and the size they tolerate.

| Method | Fragments/reaction | Size range | Junction requirement | Scar |
|---|---|---|---|---|
| Golden Gate (Type IIS) | 2–25 | 0.1–10 kb | 4-nt overhangs, designed | 0–4 nt, designable |
| Gibson / SLIC / CPEC | 2–6 | 0.2–30 kb | 20–40 bp homology | none |
| Yeast homologous recombination (TAR) | 5–40+ | up to several hundred kb | 30–60 bp homology | none |
| *In vivo* λ-Red recombineering | 1–2 per round | up to ~100 kb per integration | 40–50 bp homology | none |
| RecET / CAGE conjugative assembly | 1 per round | megabase, by halving | native homology | none |

The hierarchy that genome-scale projects converge on is: oligos → 1–3 kb verified "building blocks" by PCR assembly or Golden Gate → 10–50 kb "minichunks" by yeast assembly or hierarchical Golden Gate → chromosome-scale by yeast recombination or iterative *in vivo* replacement. The design decision at each level is where to put the verification step, because verification cost dominates (Ch. 315). Verifying at 1–3 kb is cheapest per error caught, since an error found at 50 kb costs the whole minichunk.

MoClo and the Golden Gate standards formalize this as fixed levels with reserved overhang sets: Level 0 parts (promoter, RBS/5′UTR, CDS, terminator), Level 1 transcription units, Level 2 multigene constructs, each level using a different Type IIS enzyme (BsaI, BpiI/BbsI, BsmBI/Esp3I) so that a level's assembly does not cut the next level's sites. The constraint this imposes on every part is *domestication*: internal recognition sites for all enzymes in the standard must be removed by synonymous substitution before a sequence can enter the hierarchy.

## Overhang selection is the controlling variable in Golden Gate

A Type IIS assembly's error rate is set by whether T4 DNA ligase joins mismatched overhangs. Comprehensive profiling of all four-base overhangs by SMRT sequencing of ligation products (Potapov et al., *ACS Synth. Biol.* 2018; preprint bioRxiv 10.1101/322297) quantifies this directly, with counts normalized to 100,000 ligation events. The findings that drive design:

- Fidelity falls with overhang GC content; `GNNN` and `GGNN` overhangs are overrepresented among low-fidelity overhangs, with `GGCG` and `GGCC` yielding mostly mismatched products, while `AAGA` and `CCAA` show very few.
- The dominant mismatch is G:T, followed by T:T and purine:purine.
- Ligation *efficiency* has a separate sequence dependence: `TNNA` overhangs dominate the low-yield Watson–Crick pairs, and `AAAA` and `TTTT` are reduced.
- At 37 °C overall fidelity improves markedly while sequence bias worsens, with AT-rich overhangs underrepresented. Yield at 25 °C was 56 ± 6% at 1 h and 82 ± 3% at 18 h; at 37 °C, 45 ± 2% and 69 ± 3%.

The practical payoff is large and measurable. With a 10-fragment high-fidelity overhang set, 99.9% of assemblies had correct Watson–Crick pairings and 99.9% of full-length assemblies were correct in order and orientation; with a deliberately low-fidelity 10-fragment set, 74.1% of assemblies contained at least one erroneous junction under cycled conditions. For *lacZ* cassette assemblies scored by blue/white colonies, a 12-fragment high-fidelity set gave 99.2 ± 0.6% correct against a predicted 99%, a deletion-prone 12-fragment set gave 45 ± 5% against a predicted ~31–33%, and a 24-fragment high-fidelity set gave 84 ± 5% against a predicted 91%. Recommended orthogonal sets of 15, 20 and 25 overhang pairs — for cycled assembly within the MoClo constraint, cycled assembly without it, and static overnight 37 °C incubation respectively — are each predicted to exceed 98% overall fidelity when every overhang and its complement is used.

Selecting an overhang set from a measured ligation matrix:

```python
import numpy as np
from itertools import product

BASES = "ACGT"

def revcomp(s):
    return s.translate(str.maketrans("ACGT", "TGCA"))[::-1]

def set_fidelity(overhangs, L):
    """Predicted fidelity of an overhang set given a ligation count matrix.

    L[a][b] = observed ligation events between overhang a and overhang b.
    An assembly is correct only if every overhang ligates to its own
    complement rather than to any other overhang in the pool (or its
    complement), so fidelity is the product over overhangs of the
    correct-partner share.
    """
    pool = list(overhangs) + [revcomp(o) for o in overhangs]
    f = 1.0
    for o in pool:
        correct = L[o][revcomp(o)]
        total = sum(L[o][p] for p in pool)
        if total == 0:
            return 0.0
        f *= correct / total
    return f

def select_overhang_set(n, L, forbidden=(), palindromic_ok=False,
                        iters=200000, seed=0):
    """Greedy-plus-annealing search for an n-member high-fidelity set."""
    import random
    rng = random.Random(seed)
    candidates = ["".join(c) for c in product(BASES, repeat=4)]
    candidates = [c for c in candidates if c not in forbidden]
    if not palindromic_ok:
        candidates = [c for c in candidates if revcomp(c) != c]
    # seed greedily by self-ligation purity
    purity = {c: L[c][revcomp(c)] / max(sum(L[c].values()), 1) for c in candidates}
    cur = sorted(candidates, key=purity.get, reverse=True)[:n]
    best, best_f = list(cur), set_fidelity(cur, L)
    T0 = 0.05
    for it in range(iters):
        T = T0 * (1 - it / iters) + 1e-9
        trial = list(cur)
        i = rng.randrange(n)
        trial[i] = rng.choice(candidates)
        if len(set(trial)) < n or len({revcomp(x) for x in trial} & set(trial)):
            continue                      # no duplicates, no self-complementary pairs
        f = set_fidelity(trial, L)
        if f > best_f or rng.random() < np.exp((f - best_f) / T):
            cur = trial
            if f > best_f:
                best, best_f = list(trial), f
    return best, best_f
```

The `set_fidelity` product form is the reason sets do not compose: a set that is 99% fidelity at 10 members is not 99% at 20, because each additional overhang adds mismatch partners for every existing one. This is why published orthogonal sets are enumerated by size rather than extended incrementally, and why the predicted fidelity for a 24-fragment set is lower than for a 12-fragment set drawn from the same matrix.

## Junction design for homology-based assembly

For Gibson and yeast assembly, the junction is a homology arm rather than an overhang, and the failure modes are different: misassembly requires spurious homology, so the design constraints are uniqueness and thermodynamics rather than a ligation matrix.

```python
import RNA

def check_homology_junctions(fragments, arm=40, max_cross_identity=15):
    """Validate homology arms for Gibson/yeast assembly.

    fragments: list of sequences in intended order (circular).
    Returns problems that cause misassembly or low efficiency.
    """
    n = len(fragments)
    problems = []
    arms = []
    for i in range(n):
        left = fragments[i][-arm:]
        right = fragments[(i + 1) % n][:arm]
        arms.append((i, left, right))

    for i, left, right in arms:
        gc = (left.count("G") + left.count("C")) / len(left)
        if not (0.40 <= gc <= 0.65):
            problems.append((i, "arm_gc", round(gc, 3)))
        dg = RNA.fold(left.replace("T", "U"))[1]
        if dg < -6.0:
            problems.append((i, "arm_structure_dg", round(dg, 2)))

    # cross-homology: any k-mer shared between non-adjacent junctions
    for i in range(n):
        for j in range(i + 1, n):
            a, b = arms[i][1], arms[j][1]
            shared = {a[k:k + max_cross_identity]
                      for k in range(len(a) - max_cross_identity + 1)} & \
                     {b[k:k + max_cross_identity]
                      for k in range(len(b) - max_cross_identity + 1)}
            if shared:
                problems.append(((i, j), "cross_homology", sorted(shared)[0]))
    return problems
```

Cross-homology is the dominant cause of wrong-order assemblies in multi-fragment Gibson reactions, and it arises systematically when a part library reuses the same terminator or RBS at multiple junctions — the same repeat problem that creates recombination instability (Ch. 310, Ch. 356). Sequence-divergent functional equivalents solve both at once.

## Error correction

Synthesis errors (Ch. 315) enter at the oligo level and are carried into every assembly. Three removal strategies:

**Mismatch cleavage.** Denature and reanneal the assembled double-stranded pool; a strand carrying an error pairs with a correct strand to form a heteroduplex with a mismatch. A mismatch-specific endonuclease (T7 endonuclease I, CEL/Surveyor nuclease, the commercial ErrASE preparation, or MutS-based binding followed by removal) cleaves or captures the heteroduplex, and the remaining full-length product is enriched for correct sequence. One round typically reduces error rate several-fold; two rounds give diminishing returns because the enzyme also cleaves correctly paired AT-rich and structured regions, consuming correct product.

**Consensus from sequencing.** Clone the assembly, sequence many clones, and select a correct one. The number of clones needed is set by the error rate and length (Ch. 315). This is exact but expensive, and it is where most of the cost of a verified gene sits.

**Sequencing-based retrieval.** Sequence a pool of clones in bulk with barcodes, identify which barcodes carry perfect sequence, and retrieve those physically — by printing, by picking indexed colonies, or by barcode-targeted PCR from the pool. This decouples the verification cost from the picking cost and is what makes high-throughput gene synthesis economic; it is the industrial realization of the DropSynth-class approach (Plesa et al., *Science* 2018; DropSynth 2.0, bioRxiv 10.1101/740977) of partitioning a pool before assembly so that each partition contains the oligos for one gene.

```python
def error_correction_plan(length_bp, e_raw, rounds_mce=1, mce_fold=4.0,
                          n_clones=96):
    """Choose between mismatch cleavage and clonal screening."""
    e = e_raw / (mce_fold ** rounds_mce)
    p_perfect = (1 - e) ** length_bp
    expected = n_clones * p_perfect
    return dict(e_corrected=e, p_perfect=p_perfect,
                expected_perfect_in_96=expected,
                verdict=("screen 96 clones" if expected >= 3 else
                         "add MCE round or shorten building block"))

for L in (1000, 3000, 10000):
    print(L, error_correction_plan(L, 3e-3))
```

The rule this encodes: if a 96-clone screen does not return at least a few perfect clones, the correct response is to shorten the building block, not to screen more clones, because the cost of screening scales linearly while the probability of success falls exponentially with length.

## Verification sequencing

What to sequence, and how, differs by level.

| Level | Method | Catches | Misses |
|---|---|---|---|
| Oligo pool | amplicon NGS of the pool | aggregate error rate, dropout | per-molecule structure |
| Building block (1–3 kb) | Sanger from both ends, or amplicon NGS | substitutions, small indels | large rearrangements beyond read |
| Plasmid (5–20 kb) | whole-plasmid nanopore or Illumina | rearrangements, repeat collapse, backbone mutations | low-frequency heterogeneity if coverage is low |
| Minichunk / chromosome | long-read WGS plus optical or Hi-C scaffolding | large structural variation, copy number | base-level errors in homopolymers if ONT-only |

Junction-only PCR verification is the practice to abandon: it confirms that the intended junctions exist and says nothing about whether an internal repeat collapsed or an IS element inserted, which are precisely the failures that matter (Ch. 314). Whole-plasmid long-read sequencing is now cheap enough per sample that there is no economic argument for junction PCR on a construct that will be characterized.

For synthetic chromosomes, verification is additionally a *design* feature: Sc2.0 embeds PCRtags — synonymous recoding of short stretches that lets a PCR distinguish synthetic from wild-type sequence at defined positions — so the replacement can be tracked during stepwise assembly without sequencing (Ch. 319).

## Assembly of sequences that resist it

Three recurring pathologies and their standard handling:

- **High GC or strong structure.** Fragment PCR fails or stalls. Handling: raise the fragment count and shorten each, use additives (DMSO, betaine), choose a polymerase tolerant of GC, or move the junction out of the structured region. Design-side: constrain GC windows before ordering (Ch. 315).
- **Repeats.** Assembly collapses the repeat or produces a mixture of copy numbers. Handling: assemble repeats as a separate unit in a recombination-deficient host, or use unique synonymous variants of the repeat unit. Precise compaction of large repeat regions is a specific achievement of the synthetic-chromosome programme rather than a routine capability.
- **Toxic inserts.** The construct kills the cloning host before it can be propagated. Handling: tight repression during cloning (low-copy backbone, strong repressor, no leaky inducible promoter), a host lacking the relevant sigma factor, or assembly in yeast followed by direct transfer.

## Automation

Acoustic liquid handling (Kanigowska et al., arXiv:2310.00325) reduces Golden Gate reactions to sub-microlitre volumes, cutting reagent cost by one to two orders of magnitude and making combinatorial assembly of hundreds of variants per plate routine. The design flow that exploits this is combinatorial rather than one-shot: rather than designing one construct and verifying it, generate the full combinatorial set of part variants at each position, assemble all of them, and select by measurement (Ch. 314). This converts a design problem the models cannot solve — predicting composite behaviour from part data (Ch. 334) — into a screening problem, and it is currently the most reliable route to a working multi-gene construct.
