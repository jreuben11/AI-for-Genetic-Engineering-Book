# Chapter 316 - Enzymatic DNA Synthesis

- [The premise](#the-premise)
- [Three control strategies](#three-control-strategies)
- [Engineering TdT](#engineering-tdt)
- [Modelling the cycle](#modelling-the-cycle)
- [Secondary-structure stalling](#secondary-structure-stalling)
- [Platform integration](#platform-integration)
- [Where enzymatic synthesis stands against chemical synthesis](#where-enzymatic-synthesis-stands-against-chemical-synthesis)

## The premise

Terminal deoxynucleotidyl transferase (TdT) is a template-independent DNA polymerase, discovered in the 1960s, that extends a single-stranded 3′ end with any dNTP. Biologically it generates junctional diversity during V(D)J recombination. For synthesis, it offers what phosphoramidite chemistry cannot: aqueous conditions at near-neutral pH, no acid detritylation and therefore no depurination (Ch. 315), no organic solvent waste, and in principle no length ceiling imposed by cumulative acid damage.

The engineering problem is control. Native TdT adds nucleotides processively and indiscriminately; synthesis requires exactly one addition per cycle, of a specified base.

## Three control strategies

**Reversible terminators.** Supply dNTPs bearing a 3′ blocking group that permits one incorporation and prevents the next. After washing, a deblocking step removes the group and the next cycle begins. The two chemistries in use are 3′-O-amino (3′-ONH₂, cleaved by nitrite) and 3′-O-azidomethyl (cleaved by phosphine), both borrowed from sequencing-by-synthesis. This is the closest analogue to the phosphoramidite cycle and inherits its cycle structure: couple, wash, deblock, wash.

The difficulty is that wild-type TdT incorporates 3′-blocked nucleotides poorly — the active site evolved for unmodified dNTPs, and a bulky 3′ substituent clashes. Every reversible-terminator platform therefore depends on an engineered TdT.

**TdT–nucleotide conjugates.** Tether a single nucleotide covalently to the enzyme. The enzyme incorporates its payload and then remains bound to the extended 3′ end, sterically blocking further addition until it is released by cleaving the linker. The enzyme is the terminator, so no 3′ modification is needed and the incorporated base is native. The cost is stoichiometric enzyme consumption — one conjugate molecule per added base — which sets a reagent cost floor well above that of a small-molecule terminator and makes the approach most attractive where fidelity, not cost, dominates.

**Terminator-free kinetic control.** Exploit the difference between the first incorporation's rate and subsequent incorporations' rates, controlling exposure time, temperature and nucleotide concentration so that the modal addition is one. This avoids both blocking chemistry and stoichiometric enzyme, and it gives a distribution rather than a single product: the realized homopolymer run length per cycle is Poisson-like. It is viable for applications tolerant of run-length uncertainty — DNA data storage with run-length-insensitive codecs (Ch. 326) — and not for applications requiring a defined sequence.

| Strategy | Per-cycle accuracy | Reagent cost driver | Native base? | Suited to |
|---|---|---|---|---|
| Reversible terminators | highest; set by stepwise incorporation efficiency | modified dNTP synthesis | after deblocking, yes | gene and genome synthesis |
| Enzyme–nucleotide conjugate | high | stoichiometric protein | yes | high-fidelity, low-volume |
| Kinetic control, no terminator | run-length distribution, not single-base | catalytic enzyme only | yes | data storage with tolerant codecs |

## Engineering TdT

Two distinct objectives: incorporate 3′-modified substrates efficiently, and express as soluble, stable, recyclable protein at manufacturing scale.

**Catalytic engineering.** Zhang et al. (bioRxiv 10.64898/2025.12.29.696827) identified *Bos taurus* TdT (BtTdT) by mining 226 TdT homologues in UniProt (all pairwise identities above 40%) and characterizing a selected subset for pH, temperature, metal-ion dependence and substrate specificity. Truncating the BRCT domain raised activity relative to wild-type BtTdT. Guided by AlphaFold3 structural models, a quintuple mutant (`Bt15AA R336L/K338G/L397M/E456S/D395G`, designated M5) optimized for 3′-ONH₂-dNTP incorporation showed a 30-fold activity increase over the triple mutant M3 (`R336L/K338G/L397M`) and achieved stepwise incorporation efficiency exceeding 98% in *de novo* synthesis of a 10-nt single-stranded product. M5 completely converted all 16 initiator sequences differing in their terminal dinucleotide with all four 3′-ONH₂-dNTPs, and was active against nearly all terminal-trinucleotide combinations tested, failing on two (`GTC` followed by 3′-ONH₂-dGTP or 3′-ONH₂-dCTP).

Two generalizable observations from that campaign: homologue mining across a 40%-identity family is a cheap way to find a better starting scaffold than the standard one, and domain truncation of the non-catalytic BRCT region is a free activity gain for synthesis purposes because the domain's biological role is irrelevant *in vitro*.

**Expression engineering.** The second objective is independent of catalysis. TdT variants are prone to aggregation, and structure-guided redesign targeting aggregation-prone regions has been pursued specifically to reach gram-per-litre soluble expression while retaining polymerization efficiency and writing fidelity — the three properties that must hold simultaneously for an industrial process, since an enzyme that is fast and accurate but expresses at milligram scale cannot supply a synthesizer. Companion structural work on engineered TdTs (bioRxiv 10.64898/2025.12.25.696546) resolves single-stranded DNA recognition and the basis of modified-substrate tolerance, which converts further engineering from screening into design.

**Directed evolution.** High-throughput selection remains the complement to rational design. Massively parallel *in vivo* assays of TdT mutant libraries have yielded variants with altered nucleotide insertion bias (bioRxiv 10.1101/2024.06.11.598561), and evolution campaigns have produced high-performance variants for enzymatic synthesis (bioRxiv 10.1101/2024.06.24.600205). The division of labour is the usual one: evolution finds variants in regions the structure does not explain, and structure explains them afterward well enough to recombine them.

## Modelling the cycle

A reversible-terminator cycle has three failure modes with different downstream consequences: non-incorporation (the strand lags one position, producing a deletion when later cycles proceed), incomplete deblocking (the strand lags the same way on the following cycle), and multiple incorporation (the blocking group failed, producing an insertion). A product-distribution model is the design tool for choosing cycle parameters.

```python
import numpy as np

def cycle_distribution(n_cycles, p_incorporate=0.985, p_deblock=0.995,
                       p_overaddition=1e-4):
    """Distribution over synthesized length after n_cycles.

    State: (position, blocked?). A strand advances only if it incorporates
    and is subsequently deblocked. Over-addition advances it by two.
    """
    # state vector over (length, blocked) with length 0..n_cycles+n_cycles
    L = n_cycles + 2
    state = np.zeros((L, 2))
    state[0, 0] = 1.0                      # all strands at length 0, unblocked

    for _ in range(n_cycles):
        nxt = np.zeros_like(state)
        for pos in range(L - 2):
            # unblocked strands can couple
            u = state[pos, 0]
            if u > 0:
                nxt[pos + 1, 1] += u * p_incorporate * (1 - p_overaddition)
                nxt[pos + 2, 1] += u * p_incorporate * p_overaddition
                nxt[pos, 0] += u * (1 - p_incorporate)
            # blocked strands cannot couple; they may deblock this cycle
            b = state[pos, 1]
            if b > 0:
                nxt[pos, 0] += b * p_deblock
                nxt[pos, 1] += b * (1 - p_deblock)
        state = nxt

    length_dist = state.sum(axis=1)
    full = length_dist[n_cycles]
    return dict(p_full_length=float(full),
                p_short=float(length_dist[:n_cycles].sum()),
                p_long=float(length_dist[n_cycles + 1:].sum()),
                mean_length=float((np.arange(L) * length_dist).sum()))

for eta in (0.98, 0.985, 0.99, 0.995, 0.999):
    for n in (100, 300, 1000):
        r = cycle_distribution(n, p_incorporate=eta)
        print(f"eta={eta:.3f} n={n:5d}  full-length={r['p_full_length']:.4f}  "
              f"mean={r['mean_length']:.1f}")
```

At 98.5% stepwise efficiency, a 1000-nt product's full-length fraction is below 10⁻⁶, which is the quantitative statement of why kilobase-scale enzymatic synthesis requires either very high $\eta$ or assembly from shorter enzymatic products. The reported >98% figure for a 10-nt synthesis is therefore a demonstration of the chemistry, not a demonstration of long-product capability, and the distinction is routinely blurred in how such results are reported.

## Secondary-structure stalling

The underexplored bottleneck. A growing single strand folds. When the 3′ end is sequestered in a hairpin stem, TdT cannot engage it, and the strand stalls — not permanently, but with a cycle-dependent probability that produces a position- and sequence-dependent efficiency. This is qualitatively different from the phosphoramidite case, where structure affects purification and assembly but not coupling, because coupling there occurs on a support in organic solvent where the strand does not fold.

Three consequences. First, stepwise efficiency is not a single number: it is a function of the sequence already synthesized. Second, the error profile is sequence-correlated, so errors cluster at structured regions rather than distributing uniformly, which breaks the independent-error assumption that assembly and error-correction models rest on (Ch. 315, Ch. 317). Third, mitigation is thermal — higher operating temperature melts structure — so thermostability becomes a synthesis-relevant property rather than merely a convenience, and it is the property on which engineered TdTs remain inferior to thermostable PCR polymerases.

A design-side mitigation is to constrain synthesized sequence against predicted structure, which for genes competes with the coding requirement and for storage codecs is free:

```python
import RNA

def stalling_risk_profile(seq, window=30, dg_threshold=-8.0):
    """3'-end accessibility along the synthesis trajectory.

    For each cycle i, fold the 3'-terminal window of the partial product and
    report whether the final base is paired.
    """
    risks = []
    for i in range(10, len(seq) + 1):
        partial = seq[max(0, i - window):i].replace("T", "U")
        structure, dg = RNA.fold(partial)
        terminal_paired = structure[-1] != "."
        risks.append(dict(cycle=i, dg=dg, terminal_paired=terminal_paired,
                          at_risk=bool(terminal_paired and dg < dg_threshold)))
    n_risk = sum(r["at_risk"] for r in risks)
    return risks, n_risk / len(risks)
```

The quantity `n_risk / len(risks)` is the fraction of cycles at which the extending end is predicted to be occluded, and it is the correct objective to minimize when a codec or a synonymous-codon choice has freedom (Ch. 318, Ch. 326).

## Platform integration

End-to-end writing requires more than the chemistry: fluid handling for four nucleotide reagents plus deblocking and wash, per-feature addressing if more than one sequence is being written, and a readout for cycle quality. Digital microfluidics — electrowetting-driven droplet manipulation on an electrode array — has been used for end-to-end enzymatic writing, with each droplet a reaction vessel moved over fixed reagent reservoirs. The attraction is that reagent volumes drop to nanolitres, which matters because the modified dNTPs and engineered enzyme are the dominant consumable cost, and that individual droplets can carry different sequences without a lithographic mask. Bead–droplet reactors (Pandey et al., arXiv:2211.06799) implement solid-phase enzymatic synthesis in the same spirit, immobilizing the growing strand on a bead that is shuttled between droplets.

Immobilization chemistry is the quiet constraint: the initiator strand must be anchored so that washes do not remove it and so that the enzyme can still reach the 3′ end, and the linker must be cleavable under conditions that do not damage the product. The initiator itself has to be supplied, usually by chemical synthesis, so an enzymatic platform does not eliminate phosphoramidite chemistry — it changes what fraction of the product it is responsible for.

## Where enzymatic synthesis stands against chemical synthesis

| Criterion | Phosphoramidite | Enzymatic (reversible terminator) |
|---|---|---|
| Stepwise efficiency | 0.99–0.998, routine | ~0.98–0.99 reported for engineered TdTs on short products |
| Practical length | 200–300 nt | demonstrated at tens of nt; kilobase claims rest on assembly |
| Length ceiling mechanism | depurination from acid cycles | structure-induced stalling, enzyme fidelity |
| Error profile | uniform, independent | sequence-correlated, clustered at structure |
| Waste | organic solvents, hazardous | aqueous |
| Reagent cost driver | phosphoramidites, solvents | modified dNTPs, engineered enzyme |
| Maturity | 45 years of industrial process | pre-industrial; process variables still being set |

The honest summary is that enzymatic synthesis has solved the chemistry demonstration and not the process. Its decisive advantages — no depurination, aqueous conditions — are real and would matter most at exactly the lengths where it has not yet been demonstrated. The dependency runs the other way too: DNA data storage economics (Ch. 326) are usually projected on the assumption that enzymatic synthesis will reach a cost per base that phosphoramidite chemistry cannot, so a storage cost model is a forecast about enzyme engineering.
