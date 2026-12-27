# Chapter 315 - Chemical DNA Synthesis

- [The phosphoramidite cycle](#the-phosphoramidite-cycle)
- [Why 200–300 nucleotides is the ceiling](#why-200300-nucleotides-is-the-ceiling)
- [Error profile](#error-profile)
- [Array synthesis and oligo pools](#array-synthesis-and-oligo-pools)
- [Synthesizability constraints](#synthesizability-constraints)
- [Cost, and where the curve flattened](#cost-and-where-the-curve-flattened)
- [What this means for genome-scale design](#what-this-means-for-genome-scale-design)

## The phosphoramidite cycle

Solid-phase synthesis, introduced in 1981, builds DNA 3′→5′ on a controlled-pore-glass or polystyrene support, one nucleotide per four-step cycle:

1. **Detritylation** — acid (dichloroacetic or trichloroacetic acid in dichloromethane) removes the 5′ dimethoxytrityl (DMT) protecting group, exposing a 5′-OH. The released trityl cation is orange and its absorbance at 495 nm is the per-cycle yield readout.
2. **Coupling** — the incoming nucleoside phosphoramidite, activated by tetrazole or a derivative, attacks the free 5′-OH, forming a phosphite triester. This is the yield-limiting step, 20–60 s.
3. **Capping** — acetic anhydride plus N-methylimidazole acetylates any unreacted 5′-OH, so failure sequences are terminated rather than extended out of register. Capping converts deletion errors into truncations, which purification can remove.
4. **Oxidation** — iodine/water/pyridine converts the phosphite triester to the stable phosphate triester.

After the last cycle, ammonia or methylamine cleaves the product from the support and removes the base-protecting groups (benzoyl on A and C, isobutyryl on G) and the cyanoethyl phosphate protection.

## Why 200–300 nucleotides is the ceiling

Full-length yield is the product of stepwise yields. At stepwise efficiency $\eta$, an $n$-mer's full-length fraction is $\eta^{n-1}$:

| $\eta$ | 60-mer | 150-mer | 200-mer | 300-mer |
|---|---|---|---|---|
| 0.990 | 0.555 | 0.222 | 0.134 | 0.049 |
| 0.995 | 0.745 | 0.472 | 0.370 | 0.224 |
| 0.998 | 0.888 | 0.741 | 0.672 | 0.550 |

The second, harder limit is **depurination**: the repeated acid exposure during detritylation protonates purine N7, labilizing the glycosidic bond, and an abasic site breaks on the final ammonia deprotection. Depurination probability accumulates with the number of acid exposures, so it scales with $n$ and is sequence-dependent (dA > dG). This produces internal strand breaks that capping cannot convert to removable truncations, and it is the reason that raising $\eta$ alone does not extend the practical length. Array synthesis, which uses lower reagent volumes and often shorter deprotection, trades a lower $\eta$ for massive parallelism rather than for length.

## Error profile

The distinguishing feature of chemical synthesis for downstream design is *which* errors it makes.

| Error | Mechanism | Rate (order of magnitude) | Removable by |
|---|---|---|---|
| Truncation / failure sequence | incomplete coupling, then capping | $1-\eta$ per cycle | PAGE or HPLC purification; polyacrylamide for short oligos |
| Single-base deletion | coupling failure without capping | $10^{-3}$–$10^{-4}$ per base | sequencing-based selection only |
| Abasic site / strand break | depurination | increases with length and purine content | nothing; it is a break |
| Base substitution | side reactions, oxidation damage | $10^{-4}$–$10^{-3}$ per base | error correction (Ch. 317) or clonal sequencing |
| Depyrimidination, N-acylation adducts | incomplete deprotection | low | extended deprotection |

Column synthesis reaches roughly 1 error per $10^{3}$ bases in purified product; array synthesis is typically an order of magnitude worse, around 1 per $10^{2}$–$10^{3}$ bases depending on platform and whether the array uses electrochemical, photolithographic or inkjet deprotection. For gene assembly this matters directly: the probability that a 1 kb gene assembled from array oligos is perfect is $(1-e)^{1000}$, which at $e = 10^{-3}$ is 0.37 and at $e = 10^{-2}$ is $4 \times 10^{-5}$.

```python
import numpy as np

def assembly_success(length_bp, per_base_error, n_clones=96):
    """Probability a construct is error-free, and expected perfect clones."""
    p_perfect = (1.0 - per_base_error) ** length_bp
    return dict(p_perfect=p_perfect,
                expected_perfect_clones=n_clones * p_perfect,
                clones_for_95pct=int(np.ceil(np.log(0.05) / np.log(1 - p_perfect)))
                if p_perfect < 1 else 1)

for L in (500, 1000, 3000, 10000):
    for e in (1e-3, 3e-3, 1e-2):
        r = assembly_success(L, e)
        print(f"{L:6d} bp  e={e:.0e}  P(perfect)={r['p_perfect']:.3e}  "
              f"clones for 95% = {r['clones_for_95pct']}")
```

The output is why error correction and sequence verification are not optional above a few kilobases: at $10^{-2}$ per base a 10 kb construct requires more clones than any reasonable screen, so the workflow must either reduce $e$ (error correction, Ch. 317) or shift to enzymatic synthesis with a different error profile (Ch. 316).

## Array synthesis and oligo pools

Array synthesis places $10^4$–$10^6$ distinct sequences on one surface, with per-feature addressing by photolithographic deprotection (Affymetrix-lineage), electrochemical acid generation at individual electrodes (CustomArray/GenScript lineage), or inkjet delivery of phosphoramidites to discrete spots (Agilent and Twist lineages). Cleaving the array yields a *pool*: all sequences mixed, at femtomole-scale per species, with a concentration distribution spanning one to two orders of magnitude because per-feature yield varies.

Design consequences specific to pools:

- **No individual access.** A pool member is retrieved by PCR with sequence-specific primers or by subpool barcodes. Reserving orthogonal primer-binding sites costs 40–50 nt of the oligo's length budget.
- **Amplification bias.** PCR over a pool distorts the abundance distribution, strongly for GC-extreme and structured members. Low cycle counts and emulsion PCR reduce but do not remove it.
- **Cross-hybridization during assembly.** Thousands of oligos in one tube will anneal to unintended partners; this is what DropSynth-class methods solve by partitioning the pool into droplets by barcode before assembly, so that each droplet contains only the oligos for one gene.
- **Length budget.** Usable payload is the oligo length minus primer sites minus assembly overlaps, typically leaving 100–200 nt of design sequence from a 200–300 nt oligo.

## Synthesizability constraints

Vendors reject or fail on sequences with certain features. A design flow should check these before submission, because a rejected or silently failed fragment costs a build cycle.

```python
import re
import RNA

def synthesis_risk(seq, max_homopolymer=8, gc_window=50,
                   gc_lo=0.25, gc_hi=0.75, repeat_k=20, hairpin_dg=-15.0):
    """Flags that predict chemical-synthesis and assembly failure."""
    s = seq.upper()
    flags = {}

    hp = max((len(m.group(0)) for m in re.finditer(r"(.)\1+", s)), default=1)
    if hp > max_homopolymer:
        flags["homopolymer"] = hp

    gc_global = (s.count("G") + s.count("C")) / len(s)
    if not (gc_lo <= gc_global <= gc_hi):
        flags["gc_global"] = round(gc_global, 3)
    worst = None
    for i in range(0, max(1, len(s) - gc_window + 1)):
        w = s[i:i + gc_window]
        gc = (w.count("G") + w.count("C")) / len(w)
        if gc < gc_lo or gc > gc_hi:
            if worst is None or abs(gc - 0.5) > abs(worst[1] - 0.5):
                worst = (i, gc)
    if worst:
        flags["gc_window"] = dict(start=worst[0], gc=round(worst[1], 3))

    kmers = {}
    for i in range(len(s) - repeat_k + 1):
        kmers.setdefault(s[i:i + repeat_k], []).append(i)
    rep = {k: v for k, v in kmers.items() if len(v) > 1}
    if rep:
        flags["direct_repeat"] = {"k": repeat_k, "n_repeated": len(rep)}

    rc = s.translate(str.maketrans("ACGT", "TGCA"))[::-1]
    for i in range(len(s) - repeat_k + 1):
        if s[i:i + repeat_k] in rc:
            flags["inverted_repeat"] = i
            break

    dg = RNA.fold(s.replace("T", "U"))[1]
    if dg < hairpin_dg:
        flags["secondary_structure_dg"] = round(dg, 2)

    purine_runs = max((len(m.group(0)) for m in re.finditer(r"[AG]{6,}", s)), default=0)
    if purine_runs:
        flags["depurination_risk_run"] = purine_runs

    return flags
```

The `inverted_repeat` and `secondary_structure_dg` checks matter for both synthesis and for the enzymatic alternative: a hairpin stalls the extending chain in enzymatic synthesis (Ch. 316) and causes truncation and misassembly in chemical synthesis. The `depurination_risk_run` flag has no vendor-stated threshold and is a heuristic; the mechanistic basis is that purine-rich runs accumulate acid damage faster.

## Cost, and where the curve flattened

Three price points, each with a different underlying driver:

- **Column oligos** (one sequence per column, 25–100 nmol scale) are dominated by reagent and instrument-time cost per coupling. List prices sit in the range of a few cents to tens of cents per base depending on scale and purification. This has been roughly flat for over a decade.
- **Array oligos in pools** amortize reagent cost across $10^5$ features, giving per-base costs several orders of magnitude lower, but delivered at femtomole scale and only as a mixture.
- **Double-stranded gene synthesis** prices reflect oligo cost plus assembly plus sequence verification plus the reject rate of difficult sequences. Published list prices fell steeply through the 2000s and have been approximately flat since the mid-2010s in the $0.05–0.20/bp range for standard-complexity sequences, with surcharges for high GC, repeats and long constructs.

The flattening has a structural cause: in a modern gene-synthesis workflow, oligo synthesis is no longer the dominant cost. Assembly, clonal isolation and verification sequencing are, and those scale with the *error rate* rather than with the cost per base. Reducing the price of a base therefore does not reduce the price of a correct gene. This is the economic argument for enzymatic synthesis and for improved error correction, and it is why claims that "DNA synthesis follows a Moore's law" stopped being true for the quantity that matters — correct, verified, long double-stranded DNA — well before they stopped being quoted.

A second structural cost is screening. Commercial synthesis providers screen orders against sequences of concern, and the screening step, its false-positive handling and its customer-verification requirements add latency that is invisible in per-base pricing. Ch. 500 and Part LXIII treat what that screening does and does not catch.

## What this means for genome-scale design

For a project writing megabases (Ch. 318, Ch. 319, Ch. 321), chemical synthesis supplies the bottom of the hierarchy only: oligos of 50–200 nt, assembled to verified building blocks and then to minichunks by yeast or *in vitro* assembly, with the tier sizes and methods in Ch. 317, then integrated. The cost model that matters is therefore per *verified* kilobase at each level, and the dominant term at genome scale is the sequencing and rework burden of the lowest level propagating upward. Designs that reduce error-correction load — avoiding repeats, keeping GC in range, avoiding structure — pay off multiplicatively, which is the practical reason the constraint checker above runs before anything is ordered rather than after a fragment fails.
