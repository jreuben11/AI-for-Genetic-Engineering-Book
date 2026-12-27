# Chapter 328 - Logic and Combinatorial Circuits

- [Transcriptional gates](#transcriptional-gates)
- [Signal matching](#signal-matching)
- [Orthogonal repressor families](#orthogonal-repressor-families)
- [CRISPR-based logic](#crispr-based-logic)
- [Layered composition and fan-out](#layered-composition-and-fan-out)
- [Distributing logic across cells](#distributing-logic-across-cells)
- [Why combinational logic is the solved part](#why-combinational-logic-is-the-solved-part)

## Transcriptional gates

A transcriptional logic gate maps input promoter activities to an output promoter activity. The physical realization that dominates bacterial circuit design: a repressor protein whose gene is driven by the input promoter, binding operator sites in the output promoter.

- **NOT.** One input promoter drives a repressor; the output promoter carries that repressor's operator. Output is high when input is low.
- **NOR.** Two input promoters, each driving the same repressor, or an output promoter carrying operators for two different repressors. Output is high only when both inputs are low.
- **NAND, AND, OR.** Constructed from NOR and NOT by De Morgan's laws, which is why compilers map to a NOR/NOT library (Ch. 310).

Direct AND implementations exist — split-protein complementation, two-component systems requiring both a sigma factor and its cognate activator, hetero-dimerizing activators — and are used where layer depth matters, since a direct AND saves two inverter layers and therefore saves the time, resource load and leak accumulation they cost.

The transfer function is a Hill function in relative promoter units (Ch. 309), with four parameters: $y_{\min}$, $y_{\max}$, $K$, $n$. All four matter and they matter differently:

| Parameter | Design role | Typical failure |
|---|---|---|
| $y_{\max}/y_{\min}$ (dynamic range) | sets how many layers can be cascaded | below ~20 the gate cannot restore a degraded signal |
| $K$ | must lie between the driving layer's ON and OFF levels | mismatch makes the gate constitutively on or off |
| $n$ | steepness; sets noise margin | $n < 1.5$ gives a gate that is an attenuator, not a switch |
| $y_{\min}$ (leak) | sets the floor of a cascade | leak of an upstream gate exceeds $K$ of a downstream one |

## Signal matching

A gate is usable in a cascade only if its output range drives the next gate across its threshold. Formally, with gate $i$ feeding gate $i+1$:

$$y_i^{\text{OFF}} < K_{i+1} < y_i^{\text{ON}}$$

with margins on both sides large enough to absorb cell-to-cell variation and measurement uncertainty (~1.5-fold, Ch. 309). The *noise margin* is the usual digital-design quantity:

$$\mathrm{NM}_{\text{high}} = y_i^{\text{ON}} - V_{\text{IH},i+1}, \qquad \mathrm{NM}_{\text{low}} = V_{\text{IL},i+1} - y_i^{\text{OFF}}$$

where $V_{\text{IL}}$ and $V_{\text{IH}}$ are the input levels at which the gate's slope reaches $-1$ on a log–log plot — the points beyond which the gate attenuates rather than restores noise.

```python
import numpy as np
from scipy.optimize import brentq

def hill(x, ymin, ymax, K, n):
    return ymin + (ymax - ymin) / (1.0 + (x / K) ** n)

def unity_gain_points(params, lo=1e-6, hi=1e3):
    """V_IL and V_IH: inputs where d(log y)/d(log x) = -1."""
    def slope(x):
        h = 1e-4
        return ((np.log(hill(x * (1 + h), **params)) - np.log(hill(x, **params)))
                / np.log(1 + h))
    xs = np.logspace(np.log10(lo), np.log10(hi), 2000)
    s = np.array([slope(x) for x in xs])
    crossings = np.where(np.diff(np.sign(s + 1.0)))[0]
    if len(crossings) < 2:
        return None
    vil = brentq(lambda x: slope(x) + 1.0, xs[crossings[0]], xs[crossings[0] + 1])
    vih = brentq(lambda x: slope(x) + 1.0, xs[crossings[-1]], xs[crossings[-1] + 1])
    return float(vil), float(vih)

def noise_margins(upstream, downstream, input_on, input_off):
    """Noise margins for a two-gate cascade, in RPU."""
    y_on = hill(input_off, **upstream)      # inverter: low in -> high out
    y_off = hill(input_on, **upstream)
    pts = unity_gain_points(downstream)
    if pts is None:
        return dict(valid=False, reason="downstream gate has no restoring region")
    vil, vih = pts
    return dict(valid=(y_off < vil and y_on > vih),
                nm_high=y_on - vih, nm_low=vil - y_off,
                y_on=y_on, y_off=y_off, vil=vil, vih=vih,
                dynamic_range=y_on / y_off)
```

A gate with no unity-gain crossings has $n$ too shallow to restore a signal: cascading it degrades the logic level monotonically, and depth is bounded at one or two layers regardless of other parameters. This is the quantitative criterion a library curator applies when deciding which candidate repressors enter a usable library (Ch. 309), and it is why usable libraries are small.

## Orthogonal repressor families

A circuit with $m$ gates needs $m$ mutually orthogonal repressors: each must bind its own operator and no other. The sources:

**TetR-family homologues.** The largest set in use. Mining bacterial genomes for TetR-family transcription factors and their cognate operators yields candidates; screening for orthogonality and for usable transfer functions reduces hundreds of candidates to tens. These are the backbone of the Cello libraries (PhlF, SrpR, BM3R1, AmtR, QacR, LitR, BetI, HlyIIR, IcaRA, PsrA and relatives).

**LacI-family homologues.** Similar mining strategy, with a different DNA-binding fold and therefore an operator set orthogonal to TetR-family operators by construction.

**Phage repressors and sigma/anti-sigma pairs.** Sigma factor–anti-sigma pairs give activation rather than repression, and extracytoplasmic function (ECF) sigma factors provide a large orthogonal activator set, mined and characterized the same way.

**Engineered zinc fingers and TALEs.** Programmable DNA-binding domains fused to a repression domain, so the operator is designed rather than discovered. In principle unlimited orthogonality; in practice limited by off-target binding in a genome and by the expression burden of large proteins.

Orthogonality is measured, not assumed:

```python
def crosstalk_matrix(measurements, threshold_fold=2.0):
    """measurements[(repressor, reporter_promoter)] = fold repression.

    Returns the maximal orthogonal subset by greedy removal of the
    repressor involved in the most off-diagonal interactions.
    """
    repressors = sorted({r for r, _ in measurements})
    def offdiag(subset):
        bad = []
        for r in subset:
            for p in subset:
                if r != p and measurements.get((r, p), 1.0) > threshold_fold:
                    bad.append((r, p))
        return bad
    subset = set(repressors)
    while True:
        bad = offdiag(subset)
        if not bad:
            return sorted(subset), []
        from collections import Counter
        counts = Counter([r for r, _ in bad] + [p for _, p in bad])
        worst, _ = counts.most_common(1)[0]
        subset.discard(worst)
        if len(subset) < 2:
            return sorted(subset), bad
```

Crosstalk is not binary. A repressor that represses another's promoter twofold is unusable as an independent gate but may be usable if the circuit never has both ON simultaneously, which is why compilers reject *assignments* rather than *parts* (Ch. 310) and why the group annotation in a UCF carries family membership.

## CRISPR-based logic

dCas9 with a guide RNA is a programmable repressor: the operator is specified by 20 nt of guide sequence, so orthogonal gates are generated by writing guide sequences rather than by mining proteins. CRISPRi gates give, in principle, unlimited orthogonality from one protein.

The trade-offs are substantial and specific:

| Property | Protein repressor | dCas9/gRNA |
|---|---|---|
| Orthogonal gate supply | tens, mined and screened | thousands, designed |
| Protein burden | one protein per gate | one protein total |
| gRNA burden | none | each gRNA competes for the shared dCas9 pool |
| Dynamic range | 10–1000-fold | typically lower in bacteria; strong in some eukaryotic contexts |
| Cooperativity $n$ | 1.5–4 | near 1 unless multiple gRNA sites are used |
| Layer composability | good | poor: $n \approx 1$ gives no signal restoration |
| Cross-talk | operator-specific | off-target guide binding across the genome |

The shared-dCas9 pool is a resource-competition problem of exactly the Ch. 313 kind: each additional gRNA reduces the dCas9 available to every other gate, so gates interact through the shared protein even when their guides are perfectly orthogonal. Measured consequence: adding gates de-represses existing ones. Mitigations are to express dCas9 in excess (which costs growth), to use orthogonal Cas proteins for separate layers, or to accept the coupling and model it.

The near-unity Hill coefficient is the deeper limit. A CRISPRi gate does not restore logic levels, so CRISPRi circuits are wide and shallow — many parallel single-layer operations — rather than deep. Tandem gRNA sites, gRNA arrays processed from one transcript, and cooperative recruitment partially address this.

## Layered composition and fan-out

**Depth.** Bounded by leak accumulation, signal restoration and total time. Each transcriptional layer adds roughly the protein's maturation plus dilution time constant, so a 4-layer circuit settles over hours. Published bacterial circuits reach depths of 3–5 layers.

**Width.** Bounded by orthogonal part supply and by total burden.

**Fan-out.** One gate driving several downstream gates loads the driver through retroactivity (Ch. 308, Ch. 313): the repressor is sequestered by multiple operator arrays, raising the effective $K$ and slowing the response. Fan-out of 2–3 is routine; higher fan-out needs either an amplification stage or acceptance of threshold shift.

```python
def effective_K_with_fanout(K, repressor_total, n_operators_per_target,
                            fanout, Kd_operator):
    """Threshold shift from operator sequestration (retroactivity).

    Free repressor is reduced by binding to downstream operators, so the
    input level required to reach half-maximal repression rises.
    """
    sites = n_operators_per_target * fanout
    # solve R_free + sites*R_free/(Kd + R_free) = R_total
    from scipy.optimize import brentq
    f = lambda Rf: Rf + sites * Rf / (Kd_operator + Rf) - repressor_total
    R_free = brentq(f, 1e-12, repressor_total)
    return dict(K_effective=K * repressor_total / R_free,
                free_fraction=R_free / repressor_total,
                shift_fold=repressor_total / R_free)
```

The `shift_fold` returned is the factor by which the compiler's threshold estimate is wrong for a gate with that fan-out, and it is the quantitative gap between what Cello predicts and what a fan-out-2 circuit does.

## Distributing logic across cells

When a circuit exceeds what one cell supports, the alternative is to split it: each cell type implements a sub-circuit, and cells communicate through diffusible signals (Ch. 353). The benefits are real — each cell carries less burden, resource competition between modules becomes competition between populations rather than within a cell, and the orthogonal-part requirement drops because parts can be reused in different cells. The costs are also real: communication is slow (diffusion plus transcription), signal levels depend on population ratios, and the consortium's composition drifts under differential growth. Ch. 353 treats this as its own design problem rather than as a fallback.

## Why combinational logic is the solved part

Combinational transcriptional logic is the subfield where design automation works: a specification compiles, the truth table is usually right on first build, and the failures are quantitative rather than qualitative. The reasons are that the part libraries are curated for composability on exactly the criteria above, that the host is one of two or three well-characterized strains, and that the output is a steady state rather than a trajectory. Everything in the rest of Part XL — memory, dynamics, feedback control — lacks at least one of those, and that is where the predictability gap of Ch. 334 lives.
