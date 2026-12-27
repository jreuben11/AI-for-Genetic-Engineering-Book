# Chapter 356 - Evolutionary Instability

- [The mechanism](#the-mechanism)
- [Where the mutations come from](#where-the-mutations-come-from)
- [Measuring evolutionary robustness](#measuring-evolutionary-robustness)
- [Designing for persistence rather than peak performance](#designing-for-persistence-rather-than-peak-performance)
- [Evolutionary instability as a measurement problem](#evolutionary-instability-as-a-measurement-problem)

## The mechanism

A synthetic construct imposes a fitness cost: expression consumes resources, slowing growth (Ch. 313). In a growing population, any mutant that reduces or abolishes that cost grows faster and its lineage expands. Given enough generations, the non-functional mutant dominates, and the population stops doing what it was built to do.

This is not a failure of the design. It is the expected outcome of putting a costly function into a replicating system, and it is governed by three quantities: the fitness cost $s$, the rate $\mu$ at which function-destroying mutations arise, and the number of generations $g$.

$$f(g) \approx \frac{f_0}{f_0 + (1 - f_0)e^{sg}}, \qquad f_0 \approx \frac{\mu}{s} \text{ at mutation–selection balance}$$

The functional fraction falls sigmoidally with a characteristic time of roughly $\ln(1/f_0)/s$ generations. For a 10% fitness cost and a mutation rate of $10^{-6}$, that is about 140 generations — three or four days of continuous culture, or less than one fermentation campaign.

```python
import numpy as np

def escape_dynamics(s, mu, generations=500, f0=1.0):
    """Fraction of the population retaining function over generations.

    s  : selective advantage of the broken mutant (= fitness cost of the circuit)
    mu : per-cell per-generation rate of function-destroying mutation
    """
    f = f0
    traj = [f]
    for _ in range(generations):
        f = f * (1 - mu)                      # new mutants arise
        broken = 1 - f
        # selection: broken grows (1+s)-fold faster
        f = f / (f + broken * (1 + s))
        traj.append(f)
    return np.array(traj)

def functional_lifetime(s, mu, threshold=0.5):
    """Generations until the functional fraction falls below `threshold`."""
    traj = escape_dynamics(s, mu, generations=5000)
    below = np.where(traj < threshold)[0]
    return int(below[0]) if len(below) else None

print(f"{'cost s':>8} {'mu':>10} {'gens to 50%':>12} {'days at 30 min/gen':>20}")
for s in (0.02, 0.05, 0.10, 0.30):
    for mu in (1e-8, 1e-6, 1e-4):
        g = functional_lifetime(s, mu)
        days = g * 0.5 / 24 if g else None
        print(f"{s:8.2f} {mu:10.0e} {str(g):>12} "
              f"{f'{days:.1f}' if days else '-':>20}")
```

The table that prints makes the design constraint concrete: at a 30% fitness cost — not unusual for a strongly expressed multi-gene circuit — function is lost within tens of generations regardless of the mutation rate, because selection rather than mutation supply is limiting. At a 2% cost, the construct survives hundreds of generations, and the mutation rate becomes the determining factor.

## Where the mutations come from

The relative contributions in *E. coli*, which determine which mitigation matters:

| Source | Mechanism | Relative contribution | Mitigation |
|---|---|---|---|
| Insertion sequences | IS elements transpose into the construct, inactivating it | often dominant for plasmid constructs | IS-free host (MDS strains, Ch. 312) |
| Homologous recombination between repeats | identical terminators, RBSs or promoters recombine, deleting the intervening DNA | dominant for constructs with reused parts | sequence-divergent functional equivalents (Ch. 310, Ch. 317) |
| Point mutations in promoters and RBSs | reduce expression, reducing cost | steady background | redundancy; coupling to an essential function |
| Slipped-strand mispairing in homopolymers | frameshift in a coding sequence | sequence-dependent | avoid homopolymer runs > 4 |
| Plasmid loss | partitioning failure without selection | high for plasmids without a partition system | chromosomal integration; toxin–antitoxin |
| Large deletions | RecA-dependent and RecA-independent | moderate | *recA*-deficient host for propagation only |

The first two dominate and both are addressable at design time, which is why the single most effective evolutionary-robustness measure is a construct with no internal repeats in an IS-free host. The Cello circuits' documented instability from homologous recombination between reused parts (Ch. 310) and the resulting move to sequence-diverse terminators and insulators is the canonical example.

## Measuring evolutionary robustness

The measurement has to be a propagation experiment, because the quantity is a rate per generation.

```python
import numpy as np

def robustness_assay_design(expected_s, expected_mu, target_precision=0.2,
                            generations_per_passage=10):
    """Plan a serial-passage assay: passages, replicates, and readout."""
    g_to_half = None
    traj = escape_dynamics(expected_s, expected_mu, 5000)
    below = np.where(traj < 0.5)[0]
    if len(below):
        g_to_half = int(below[0])
    passages = max(5, int(1.5 * (g_to_half or 500) / generations_per_passage))
    # replicates needed to estimate a frequency f with relative precision p:
    # n >= (1-f)/(f p^2) colonies scored
    f = 0.5
    colonies = int(np.ceil((1 - f) / (f * target_precision ** 2)))
    return dict(passages=passages,
                generations_total=passages * generations_per_passage,
                colonies_to_score_per_timepoint=colonies,
                readouts=["functional fraction by reporter (flow cytometry)",
                          "construct integrity by long-read sequencing of the "
                          "population",
                          "growth rate of functional vs non-functional isolates "
                          "(gives s directly)"])

def fit_cost_and_rate(generations, functional_fraction):
    """Estimate s and mu from a measured decay curve."""
    from scipy.optimize import curve_fit
    g = np.asarray(generations, float)
    f = np.asarray(functional_fraction, float)

    def model(g, s, log_mu):
        mu = 10 ** log_mu
        f0 = 1.0
        out = []
        for gi in g:
            traj = escape_dynamics(s, mu, int(gi), f0=f0)
            out.append(traj[-1])
        return np.array(out)

    popt, pcov = curve_fit(model, g, f, p0=[0.1, -6.0],
                           bounds=([1e-4, -10], [2.0, -3]))
    return dict(fitness_cost=float(popt[0]), mutation_rate=float(10 ** popt[1]),
                sd=[float(x) for x in np.sqrt(np.diag(pcov))])
```

Three readouts are needed because each answers a different question. The functional fraction gives the decay curve. Long-read population sequencing identifies *which* mutation dominated — IS insertion, deletion between repeats, or point mutation — which is what tells the designer what to change. And the growth-rate comparison between functional and escaped isolates measures $s$ directly rather than inferring it from the curve, which decouples the two fitted parameters.

What is almost never reported: any of these. A circuit publication typically characterizes the construct within a day of transformation, which is before the decay curve has moved, so the stability question is not asked. The Cello circuits are an exception in having reported recombination-driven instability at all.

## Designing for persistence rather than peak performance

The design principle that follows: a circuit's useful output is the integral of its activity over the time it survives, not its peak activity. A high-expression circuit that dies in 40 generations may deliver less total product than a moderate-expression circuit that persists for 400.

| Strategy | Mechanism | Cost |
|---|---|---|
| Lower the burden | weaker promoters, lower copy number, degradation-tag removal | lower peak output |
| Dynamic regulation | burden-sensor feedback limiting expression (Ch. 313) | more components; lower peak |
| Couple function to an essential gene | the circuit's output is required for growth, so losing it is lethal | requires an essential-function link, which constrains the design |
| Addiction / toxin–antitoxin | plasmid loss kills the cell | the TA system itself mutates; adds burden |
| Remove mutational substrates | IS-free host, no repeats, no homopolymers | host and sequence constraints |
| Reduce the number of generations | integrated rather than amplified production; shorter campaigns | process constraint rather than design |
| Redundancy | two copies of the construct at distinct loci with divergent sequence | double the burden; recombination between copies if not divergent |

Coupling to an essential function is the strongest and the least often available. The clearest realizations make the product of the engineered pathway itself essential — an auxotrophic host that requires the pathway's intermediate — so that a cell losing the circuit cannot grow. Where that is possible, the mutation–selection dynamics invert: escapes are removed rather than enriched, and the construct is stable for as long as selection operates.

Model-guided design for genetic stability (bioRxiv 10.1101/2024.09.01.610672) formalizes this by treating stability as a design objective alongside function, so the circuit chosen is the one maximizing integrated output rather than peak output.

## Evolutionary instability as a measurement problem

The deeper issue is that evolutionary robustness is a property of a construct *in a host over time*, and it is not a property of any part. A part datasheet (Ch. 309) cannot carry it, because the same part in a different construct has a different cost and a different mutational target size. The quantities that could be carried are the construct-level ones: fitness cost relative to an empty-vector control, and the repeat and homopolymer content that determines mutational target size. Both are cheap to measure or compute, and neither is conventionally reported.

For living therapeutics (Ch. 355) and environmental applications (Ch. 360), this stops being a performance concern and becomes a safety and regulatory one: a containment mechanism that imposes a cost is under selection to be lost, so a containment claim requires exactly the propagation measurement above, carried out to a population size and duration that bound the escape frequency (Ch. 359).
