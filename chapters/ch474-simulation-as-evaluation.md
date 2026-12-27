# Chapter 474 - Simulation as Evaluation

- [What is simulated, and what each simulator is for](#what-is-simulated-and-what-each-simulator-is-for)
- [What simulators get right](#what-simulators-get-right)
- [The biases simulators encode](#the-biases-simulators-encode)
- [Limits on the conclusions](#limits-on-the-conclusions)
- [Hybrid designs](#hybrid-designs)
- [Reading a simulation-based claim](#reading-a-simulation-based-claim)

Simulation supplies ground truth that experiments cannot: the true variant set of a simulated genome, the true composition of a simulated community, the true demographic history of a simulated population, the true optimum of a simulated design landscape. Where the truth is known, a method can be scored exactly. What a simulator cannot supply is the part of reality it does not model, and the question for any simulation-based evaluation is which conclusions survive that gap.

## What is simulated, and what each simulator is for

**Sequencing reads.** ART, pbsim, NanoSim, and badread generate reads from a reference with platform-specific error profiles — substitution and indel rates, quality-score distributions, read-length distributions, and for long reads the chimera and adapter artefacts. Used to benchmark mappers, assemblers and variant callers against a known truth set. The error models are fitted to real runs and are the simulator's main content.

**Metagenomic communities.** CAMI2 and similar efforts simulate communities with specified composition, strain-level diversity and abundance distributions. The known composition is what makes binning and profiling scoreable at all, since real community composition is unknown.

**Population demography.** msprime simulates coalescent genealogies under specified demographic models with high efficiency; SLiM simulates forward-in-time evolution with selection, recombination and spatial structure; stdpopsim supplies standardized, curated demographic models and genetic maps for many species so that methods are compared under the same assumptions; tskit provides the tree-sequence data structure that makes the whole stack tractable at genome scale.

This stack is the field's best example of simulation done well, and the reason is stdpopsim: a community-curated catalogue of models means that a method's evaluation is reproducible and that the assumptions are explicit and criticizable, rather than being whatever the authors coded.

**DBTL campaigns.** Covered in Ch. 460: a mechanistic or surrogate oracle, a noise model, and a construction model, used to compare campaign configurations.

**Molecular and cellular dynamics.** Covered in Track D and Track E; used here as oracles when a design method needs a cheap ground truth.

```python
import msprime, tskit

def simulate_cohort(n_diploid=1000, seq_len=5e6, mu=1.29e-8, r=1.2e-8,
                    model="OutOfAfrica_3G09", seed=1):
    """Coalescent simulation with a curated demography; truth is exact.

    The genealogy is known, so a method's inference can be scored against the
    true tree sequence rather than against a proxy. The assumption being
    tested is the demographic model, and stdpopsim makes it explicit.
    """
    import stdpopsim
    species = stdpopsim.get_species("HomSap")
    demog = species.get_demographic_model(model)
    contig = species.get_contig(length=seq_len, mutation_rate=mu)
    samples = {"YRI": n_diploid // 3, "CEU": n_diploid // 3, "CHB": n_diploid // 3}
    engine = stdpopsim.get_engine("msprime")
    ts = engine.simulate(demog, contig, samples, seed=seed)
    return ts

def score_against_truth(inferred_calls, ts: tskit.TreeSequence, sample_set):
    """Exact precision/recall against the simulated truth."""
    true_sites = {int(v.site.position) for v in ts.variants()
                  if any(v.genotypes[sample_set])}
    called = set(inferred_calls)
    tp = len(true_sites & called)
    return {"precision": tp / max(len(called), 1),
            "recall": tp / max(len(true_sites), 1),
            "n_true": len(true_sites), "n_called": len(called)}
```

## What simulators get right

**Error-model-driven conclusions.** When the question is how a method handles a known error profile — can this caller distinguish a homopolymer indel from a real one at 10% error — the simulator's error model is the thing being tested and the conclusion is sound.

**Relative comparisons under matched assumptions.** Ranking methods under the same simulation is valid for the simulated regime, which is the main legitimate use.

**Coverage of regimes that data do not cover.** Simulation can produce the high-coverage, low-coverage, high-diversity and high-contamination conditions that no real dataset spans, which is how a method's operating range is mapped.

**Ablation of a single factor.** Holding everything constant and varying one parameter is possible only in simulation, and it is how causal statements about method behaviour are established.

## The biases simulators encode

Each simulator's omissions are specific and known to its users, and are routinely forgotten by downstream consumers of its benchmarks.

**Read simulators** produce errors that are independent across positions and reads, drawn from a fitted marginal distribution. Real errors are correlated — context-dependent (homopolymers, GC extremes), clustered along a read, correlated across reads at the same locus (which is what produces systematic false positives), and batch-dependent. A caller tuned on simulated data is tuned against independent noise and will see correlated artefacts it has never encountered. This is the main reason simulated variant-calling benchmarks overstate accuracy relative to GIAB.

**Metagenome simulators** draw genomes from reference databases, so they cannot represent the unculturable majority, and strain-level diversity is simulated by mutating a reference rather than by real population structure. A binner evaluated this way is evaluated on the database it will later be applied against.

**Population simulators** are correct given their model, and the model is the claim. A method validated under a neutral coalescent is validated under neutrality; selection, background selection, population structure and ascertainment all change the answer. stdpopsim's value is making this explicit rather than eliminating it.

**DBTL simulators** encode the oracle's smoothness and omit the mechanism that produced most of the measured gains in real campaigns — the expansion of the design space between rounds (Ch. 460).

```python
def correlated_error_check(caller, simulate_reads_fn, real_bam, locus_set):
    """Does the caller's performance survive correlated artefacts?

    Simulated reads carry independent errors; real data carry systematic ones.
    Scoring on both and reporting the gap is the minimum honesty for any
    simulation-based claim about a variant caller.
    """
    sim = caller.run(simulate_reads_fn(locus_set))
    real = caller.run(real_bam, regions=locus_set)
    return {"simulated_fdr": sim["fdr"], "real_fdr": real["fdr"],
            "optimism": real["fdr"] - sim["fdr"],
            "note": "gap attributable to error correlation and batch artefacts"}
```

## Limits on the conclusions

Three statements that a simulation can and cannot support.

**Can support:** "Method A outperforms method B under conditions X, where X is the simulated regime." This is the claim to make, and stating the regime is what makes it checkable.

**Cannot support:** "Method A outperforms method B." Unqualified superiority requires the regime to be representative, which cannot be established from inside the simulation.

**Cannot support:** "Method A achieves accuracy *p*." An absolute performance figure from simulation is an upper bound on real performance, because the simulator omits the hard cases. Reported simulated accuracies are systematically optimistic and the optimism is not a constant offset — it varies by method, because methods differ in how much they rely on the structure the simulator omits.

The practical rule: use simulation for ranking and ablation, use real benchmarks with truth sets for absolute performance, and report both with the gap.

## Hybrid designs

The strongest evaluations combine them.

**Spike-in.** Insert known variants, known organisms or known molecules into a real sample. The background is real with its real artefacts, and the spiked entities have known truth. This is the design behind variant-calling validation with synthetic controls, metagenomic spike-ins and mass-spectrometry standards, and it dominates pure simulation wherever it is feasible.

**Simulation conditioned on real data.** Fit the error model, the abundance distribution and the batch structure from the actual experiment being modelled, rather than from a published profile. Narrows the gap and does not close it, because the omitted structure is the structure nobody has modelled.

**Truth-set construction from orthogonal measurement.** GIAB's approach: build the truth from the consensus of many technologies and many pipelines, restricted to regions where they agree, and score only there. Real data, real artefacts, confident truth, and an explicit statement of where truth is unavailable.

```python
def spike_in_design(real_sample, known_entities, levels, replicates=3):
    """Spike-in: real background, known truth, measurable detection limit.

    Returns the plan and, after measurement, the per-level recovery that
    gives an empirical limit of detection in the actual matrix — which is
    what a safety or a sensitivity claim needs (Ch. 422, Ch. 488).
    """
    plan = [{"sample": real_sample, "entity": e, "level": lv, "replicate": r}
            for e in known_entities for lv in levels for r in range(replicates)]
    return {"plan": plan, "n_runs": len(plan),
            "analysis": "recovery vs level per entity; LOD = lowest level "
                        "detected in all replicates"}
```

## Reading a simulation-based claim

1. Which simulator, which version, and which parameters — and were they fitted to the data in question or taken from a publication?
2. Is the conclusion relative (ranking) or absolute (accuracy)? Only the first is supportable.
3. What does the simulator omit that bears on the claim — correlated errors, unculturable taxa, selection, design-space expansion?
4. Is there a real-data comparison, and what is the gap?
5. Was the method developed against the same simulator it is evaluated on? If so, the evaluation is in-sample.

Question 5 is the one specific to this area: a method and a simulator developed by the same group, or a method tuned until its simulated performance was satisfactory, produces an evaluation whose relationship to reality is unestablished and whose appearance of rigour is complete.
