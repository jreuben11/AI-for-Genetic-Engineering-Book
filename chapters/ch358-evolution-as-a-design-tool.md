# Chapter 358 - Evolution as a Design Tool

- [Beyond single parts](#beyond-single-parts)
- [Diversification at system scale](#diversification-at-system-scale)
- [Selections for multi-gene systems](#selections-for-multi-gene-systems)
- [Compartmentalized partnered replication](#compartmentalized-partnered-replication)
- [Combining design and evolution](#combining-design-and-evolution)
- [Evolving circuits rather than enzymes](#evolving-circuits-rather-than-enzymes)

## Beyond single parts

Classical directed evolution optimizes one protein against one assay. The circuits and pathways of this track are multi-gene systems whose performance depends on the relative activity, expression level and ordering of many components — a space that part-by-part optimization does not reach, because the optimum for each part in isolation is not the optimum in the system (Ch. 308, Ch. 334).

Evolving the system rather than the part requires the same three ingredients as Ch. 357 — targeted diversification, a selection coupled to replication, and continuous replication — applied to a whole pathway or circuit.

## Diversification at system scale

| Method | What it varies | Scale |
|---|---|---|
| Multiplex genome engineering (MAGE) | many loci simultaneously by oligo-mediated recombineering | tens of loci, combinatorially |
| Combinatorial assembly libraries | promoter, RBS and gene-order variants | $10^3$–$10^6$ constructs; assembly methods are Ch. 317 |
| SCRaMbLE | gene content, copy number and order on a synthetic chromosome | genome architecture (Ch. 320) |
| Transposon-mediated insertion libraries | insertion position and orientation of a cassette | genome-wide |
| OrthoRep on a multi-gene p1 | all genes on the orthogonal replicon | whole pathway, continuously |
| Error-prone replication of a plasmid-borne pathway | all genes on the plasmid | whole pathway |
| Genome-wide mutagenesis plus selection | everything | genome |

The distinction that matters is targeted versus genome-wide. Genome-wide mutagenesis finds host adaptations that improve the system — relieving a precursor bottleneck, removing a competing pathway, changing a global regulator — and simultaneously accumulates mutations unrelated to the objective, so the winning strain is a mystery that must be re-sequenced and reverse-engineered. Targeted mutagenesis restricted to the construct keeps the host clean and cannot find host adaptations. A thorough campaign uses both, in that order: evolve the construct on an orthogonal replicon, then evolve the host around the fixed construct, then re-sequence.

## Selections for multi-gene systems

The hard part. For a single enzyme, the selection links its activity to growth. For a pathway, the link is usually to the pathway's product, and constructing it is the design work:

- **Auxotrophic complementation.** Delete the host's route to a metabolite and require the pathway to supply it. Direct and strong, and limited to pathways whose product is a metabolite the host needs.
- **Toxic-substrate detoxification.** The pathway consumes a compound that otherwise inhibits growth. Works for degradation pathways.
- **Biosensor-driven selection.** A transcription factor responding to the pathway's product drives an antibiotic-resistance gene or an essential gene, so product concentration sets growth. General, and limited by the availability of a sensor for the product (Ch. 337) and by the ease of cheating — mutations that activate the sensor without making the product are the dominant escape.
- **Growth coupling by metabolic design.** Deleting reactions so that flux through the engineered pathway is the only route to a required cofactor balance, making product formation obligatory for growth. The most robust against cheating, because the link is stoichiometric rather than regulatory, and it requires a genome-scale model to design (Part LVI).

```python
import numpy as np

def cheat_pressure(selection_type, generations=200, p_cheat=1e-7,
                   s_cheat=0.3, p_improve=1e-8, s_improve=0.1):
    """Race between cheats and genuine improvements under a selection.

    Cheats are usually more mutationally accessible (higher p) and often
    confer a larger advantage (higher s) because they avoid the pathway's
    burden entirely.
    """
    accessibility = dict(
        biosensor=dict(p_cheat=1e-6, s_cheat=0.4),      # sensor activation is easy
        auxotrophy=dict(p_cheat=1e-9, s_cheat=0.2),     # needs a new route
        growth_coupling=dict(p_cheat=1e-10, s_cheat=0.1),  # stoichiometric
    )[selection_type]
    pc, sc = accessibility["p_cheat"], accessibility["s_cheat"]

    f_cheat, f_improve, f_wt = 0.0, 0.0, 1.0
    for _ in range(generations):
        new_c = f_wt * pc
        new_i = f_wt * p_improve
        f_cheat += new_c
        f_improve += new_i
        f_wt -= (new_c + new_i)
        w = np.array([f_wt, f_cheat * (1 + sc), f_improve * (1 + s_improve)])
        w = w / w.sum()
        f_wt, f_cheat, f_improve = w
    return dict(selection=selection_type, wt=float(f_wt),
                cheat=float(f_cheat), improved=float(f_improve),
                cheat_dominates=bool(f_cheat > f_improve))

for sel in ("biosensor", "auxotrophy", "growth_coupling"):
    print(cheat_pressure(sel))
```

The ordering this produces is the empirical ordering: biosensor-driven selections are overrun by sensor-activating cheats, auxotrophic complementation is substantially more robust, and stoichiometric growth coupling is the most robust. The design response to a cheat-prone selection is not a stronger selection but a *different* one — alternating two selections with different cheat routes, or adding a negative selection against the known cheat.

## Compartmentalized partnered replication

A general method for linking an arbitrary enzymatic activity to the replication of its own gene, without needing a growth-coupled selection.

The mechanism: emulsify cells, each droplet containing a single cell expressing one library variant plus the reagents for PCR. The enzyme's activity is required for the PCR to amplify the gene — because the enzyme *is* the polymerase being evolved, or because its product is required for amplification. Thermal cycling lyses the cells and runs the PCR inside each droplet, so only droplets whose enzyme worked yield amplified gene. Pooling and re-transforming completes the round.

Why it generalizes: the selection is physical and local rather than physiological, so it does not require the activity to help the cell. It has been used to evolve polymerases — including the XNA polymerases of Ch. 347, where the selection is that the polymerase must synthesize the XNA that encodes it — and reverse transcriptases, ligases and other nucleic-acid enzymes.

Its limits: the activity must be linkable to amplification, so it works for nucleic-acid-acting enzymes and not for arbitrary chemistry; the emulsion step is a manual round, so the method is batch rather than continuous; and droplet-to-droplet variation in cell number sets the achievable library size.

## Combining design and evolution

The division of labour, by what each is good at:

| Task | Computational design | Evolution |
|---|---|---|
| Finding a starting point with the right fold and rough activity | strong (Track B, Part XVI) | weak; requires an active starting point |
| Optimizing a measurable activity by many small changes | weak; small effects are below prediction error | strong |
| Navigating epistasis | poor; interaction terms are the hardest to predict | handles it implicitly by stepwise fixation |
| Satisfying constraints the assay does not measure (stability, solubility, expression) | strong; these can be designed for | weak; evolution optimizes only the selected property |
| Finding solutions with no selectable intermediate | possible | not possible (Ch. 357) |
| Balancing a multi-gene pathway | requires a model that does not exist | strong, given a selection |

The productive pattern, realized in several published campaigns: design generates a starting variant or a focused library; evolution optimizes it; sequencing of the evolved variants feeds back into the model as training data. The last step is the one that compounds — an evolution campaign produces thousands of sequence–function pairs in the region of sequence space that matters, which is exactly the data a predictor needs and the data that random libraries do not provide.

Machine-learning-guided evolution formalizes this as an active-learning loop: train on the current round's measurements, propose the next library by acquisition function, measure, retrain. The acquisition decision — exploit the predicted optimum or explore uncertain regions — is the same one as in any Bayesian optimization, and in this setting exploration is relatively cheap because library construction is cheap and measurement is the cost.

```python
import numpy as np

def evolution_design_loop(rounds, library_size, model_accuracy_r2,
                          measurement_noise, exploration_fraction=0.3,
                          seed=0):
    """Expected improvement from a model-guided evolution campaign.

    Alternates exploitation of the model's predicted optimum with exploration
    of uncertain regions; model accuracy improves as data accumulate.
    """
    rng = np.random.default_rng(seed)
    best = 0.0
    r2 = model_accuracy_r2
    n_data = 0
    history = []
    for rd in range(rounds):
        n_exploit = int(library_size * (1 - exploration_fraction))
        n_explore = library_size - n_exploit
        # exploitation: gains scale with model accuracy
        exploit_gain = rng.normal(0.4 * r2, measurement_noise, size=n_exploit)
        # exploration: higher variance, model-independent
        explore_gain = rng.normal(0.1, 3 * measurement_noise, size=n_explore)
        round_best = max(exploit_gain.max(), explore_gain.max())
        best += max(0.0, round_best)
        n_data += library_size
        r2 = min(0.9, model_accuracy_r2 + 0.3 * np.log10(1 + n_data / 1000))
        history.append(dict(round=rd + 1, cumulative_improvement=round(best, 3),
                            model_r2=round(r2, 3)))
    return history

for row in evolution_design_loop(6, 500, 0.3, 0.1):
    print(row)
```

## Evolving circuits rather than enzymes

Applying this to a genetic circuit rather than a pathway runs into a specific obstacle: a circuit's specification is usually a *logic function* or a *dynamic behaviour*, and neither is a scalar that selection can act on directly. Selecting for "oscillates with a 14-generation period" has no growth-coupled realization.

The workarounds:

- **Select on a proxy at each logic state separately.** Alternate selection for growth in state A and against growth in state B, which selects for the difference and therefore for the logic. Slow and effective for small circuits.
- **Screen rather than select.** Sorting by flow cytometry gives a scalar per cell per state, and sequencing the sorted bins gives the genotype–phenotype map for the whole library in one experiment. This is the method that actually produces working circuits (Ch. 334).
- **Evolve the parts in the circuit's context.** Fix the topology, diversify the parts, and select on the output in the assembled circuit, so the parts are optimized for composition rather than in isolation. This addresses the composition problem directly and is the most defensible use of evolution in circuit engineering.
- **Evolve robustness rather than performance.** Propagate under conditions that stress the circuit and select for retained function, which selects against the mutational and burden liabilities of Ch. 356.

The last is underused and is where evolution has an advantage no design method matches: evolutionary robustness is a property of a construct in a replicating population over time, so it can be selected for directly and cannot be computed. A construct propagated for hundreds of generations under selection for retained function has been tested against the exact failure mode that defeats designed circuits in practice.
