# Chapter 357 - Continuous Directed Evolution

- [What makes evolution continuous](#what-makes-evolution-continuous)
- [PACE](#pace)
- [OrthoRep](#orthorep)
- [Automation and feedback-controlled evolution](#automation-and-feedback-controlled-evolution)
- [Continuous evolution of translation machinery and monomer biosynthesis](#continuous-evolution-of-translation-machinery-and-monomer-biosynthesis)
- [When continuous evolution is the wrong tool](#when-continuous-evolution-is-the-wrong-tool)

## What makes evolution continuous

Classical directed evolution is a batch cycle: build a library, screen or select, isolate winners, rebuild. Each round takes days to weeks and the diversification step is a separate laboratory operation.

Continuous evolution puts mutagenesis, selection and replication into the same self-sustaining system, so rounds happen at the pace of replication without intervention. The requirements:

1. **Mutagenesis targeted to the gene of interest**, so the host genome is not also mutated into dysfunction.
2. **A selection coupling the gene's desired activity to replication**, so better variants replicate more.
3. **Continuous replication**, so the cycle repeats autonomously.

The second requirement is the design work: it is always a link from a molecular activity to the propagation of the gene encoding it.

## PACE

Phage-assisted continuous evolution runs the gene of interest on an M13 bacteriophage genome in which gene III — essential for producing infectious phage — has been deleted. The host cells carry gene III on an accessory plasmid whose expression depends on the desired activity of the evolving protein. A phage encoding an active variant induces gene III, produces infectious progeny, and propagates; an inactive variant does not.

The system runs in a continuous-flow "lagoon" fed by a turbidostat of fresh host cells. Host cells wash out faster than they can be infected to establish a resident population, so the phage population is the only thing that persists and evolves. Mutagenesis comes from an arabinose-inducible mutagenesis plasmid that raises the phage's mutation rate during replication.

Characteristics:

| Property | Value |
|---|---|
| Generation time | ~10–20 minutes (one phage life cycle) |
| Rounds per day | dozens |
| Mutation rate | tunable by inducer; roughly $10^{-7}$ to $10^{-5}$ per base per generation |
| Library size | set by the lagoon volume and titre; $10^{9}$–$10^{11}$ |
| Selection pressure | tunable continuously by changing the accessory plasmid's stringency, flow rate and small-molecule modulators |
| Host requirement | *E. coli* |

The selection linkages that have been built determine what PACE can evolve:

- **Polymerases** — gene III expression made dependent on the polymerase recognizing a new promoter, used to evolve T7 polymerase variants with altered promoter specificity and with the ability to transcribe DNA templates of altered chemistry.
- **Proteases** — gene III fused behind a protease cleavage site, so cleavage releases an activator; used to evolve proteases with new substrate specificities, including proteases retargeted to therapeutically relevant substrates.
- **Base editors and other genome editors** — editing activity linked to gene III expression by repairing a defect in an essential element; used to improve editor activity, PAM compatibility and specificity.
- **Protein–protein and protein–DNA interactions** — a bacterial two-hybrid linkage, so binding drives gene III.
- **tRNA synthetases and translation components** — amber suppression in gene III, so a working orthogonal pair propagates the phage (Ch. 343).

**PANCE** (phage-assisted *non*-continuous evolution) runs the same selection in serial batch passages rather than continuous flow. The stringency is lower and the campaign tolerates variants that cannot yet support continuous propagation, so PANCE is the standard entry point: start in PANCE until the activity is detectable, then transfer to PACE for high-stringency optimization.

## OrthoRep

A different architecture: rather than evolving a gene on a phage in a flow reactor, evolve it on an orthogonal replicon inside a yeast cell, replicated by a dedicated error-prone polymerase.

The system is an orthogonal DNA polymerase–plasmid pair in *Saccharomyces cerevisiae*: a terminal-protein DNA polymerase (TP-DNAP1) replicates a linear, high-copy, cytoplasmic plasmid (p1), and replicates nothing else. Engineering the polymerase for high error rate therefore mutagenizes only the genes on p1.

The measured figures (Ravikumar et al., *Cell* 2018; preprint bioRxiv 10.1101/313338): the best engineered variant, TP-DNAP1-4-2, has an error rate of about $1 \times 10^{-5}$ substitutions per base, with a measured range of $7.19 \times 10^{-6}$ to $1.88 \times 10^{-5}$, against a yeast genomic rate of about $10^{-10}$ substitutions per base — roughly 100,000-fold faster than the host genome. Genomic mutation rates remain unchanged in the presence of p1 replication by TP-DNAP1-4-2.

The demonstration campaign evolved *Plasmodium falciparum* dihydrofolate reductase (PfDHFR) for pyrimethamine resistance: 90 independent 0.5 mL cultures were passaged 13 times, about 87 generations, and 78 of the surviving populations adapted to the maximum soluble pyrimethamine concentration of 3 mM, with resistant variants supporting growth at concentrations more than 40,000-fold above what the wild-type enzyme tolerates.

| Property | PACE | OrthoRep |
|---|---|---|
| Host | *E. coli* | *S. cerevisiae* |
| Replicon | M13 phage | cytoplasmic linear plasmid p1 |
| Mutagenesis target | the phage genome | p1 only |
| Host genome mutation rate | raised by the mutagenesis plasmid | unchanged |
| Generation time | 10–20 min | yeast doubling, ~90 min |
| Selection linkage | gene III expression | any growth-coupled selection in yeast |
| Parallelism | one or a few lagoons | many independent cultures in parallel |
| Eukaryotic protein folding and modification | no | yes |
| Infrastructure | continuous-flow apparatus | ordinary passaging |

The practical division: PACE is faster per round and requires dedicated apparatus and a bacterial host; OrthoRep is slower per round and runs in 96-well plates, so it buys parallelism and eukaryotic expression instead of speed. For a protein that does not fold in *E. coli* — many eukaryotic enzymes, anything requiring eukaryotic post-translational modification — OrthoRep is the only option of the two.

```python
import numpy as np

def continuous_evolution_design(target_mutations, gene_length_bp,
                                error_rate_per_base, generations_per_day,
                                population_size, days=14):
    """Does the campaign sample the required mutational combination?

    target_mutations: how many simultaneous substitutions the solution needs.
    """
    mut_per_genome_per_gen = error_rate_per_base * gene_length_bp
    total_generations = generations_per_day * days
    # expected number of genomes carrying k specific co-occurring mutations
    from math import comb
    p_specific_single = error_rate_per_base / 3.0      # one specific substitution
    p_combo = p_specific_single ** target_mutations
    sampled = population_size * total_generations * p_combo
    return dict(mutations_per_genome_per_generation=mut_per_genome_per_gen,
                total_generations=total_generations,
                expected_genomes_with_combination=sampled,
                reachable=bool(sampled >= 1.0),
                note=("stepwise accumulation under selection reaches combinations "
                      "that single-step sampling cannot; this figure is the "
                      "single-step bound"))

print("PACE   ", continuous_evolution_design(3, 1200, 1e-6, 48, 1e10))
print("OrthoRep", continuous_evolution_design(3, 1200, 1e-5, 16, 1e8))
```

The note in that output is the substantive point: both systems reach mutational combinations far beyond the single-step bound, because selection fixes intermediate improvements and the population then explores from there. The single-step bound matters only when no selectable intermediate exists — a solution requiring three simultaneous mutations with no advantage from any one or two — which is the case where continuous evolution genuinely fails and rational design or a designed library is required.

## Automation and feedback-controlled evolution

Coupling continuous evolution to automated culture hardware closes a control loop around the campaign. eVOLVER-class systems provide many parallel, individually controlled continuous cultures with real-time optical density and fluorescence monitoring, programmable dilution, and arbitrary feedback rules.

Coupling OrthoRep to eVOLVER gives automated continuous evolution: many parallel OrthoRep cultures with stringency adjusted automatically in response to each culture's measured growth. The control logic that this enables is what distinguishes it from parallel passaging:

- **Adaptive stringency.** Raise selection pressure when a culture's growth recovers, so the population is always at the edge of what it can tolerate. This maximizes the selective gradient throughout the campaign rather than imposing a fixed pressure that is too weak early and too strong late.
- **Mutation-rate control.** Raise the mutagenesis inducer when a population stagnates and lower it when it is adapting, keeping the population near its error threshold.
- **Escape detection.** Detect and discard cultures that have found a cheat — a variant satisfying the selection without the desired activity — which is the dominant failure mode of any selection-based campaign.

```python
def adaptive_stringency_controller(od_history, stringency, target_growth=0.6,
                                   step=1.3, max_stringency=1e4,
                                   stagnation_window=5):
    """Feedback rule for a continuous-evolution culture.

    od_history: recent relative growth rates (1.0 = unselected rate)
    Returns the next stringency and the mutagenesis setting.
    """
    recent = od_history[-stagnation_window:]
    mean_growth = sum(recent) / len(recent)
    trend = recent[-1] - recent[0]

    if mean_growth > target_growth and trend >= 0:
        new_stringency = min(stringency * step, max_stringency)
        mutagenesis = "baseline"
        action = "population adapted; raise pressure"
    elif mean_growth < 0.15:
        new_stringency = stringency / step
        mutagenesis = "high"
        action = "population collapsing; relieve pressure, raise mutagenesis"
    elif abs(trend) < 0.02:
        new_stringency = stringency
        mutagenesis = "high"
        action = "stagnant; raise mutagenesis at constant pressure"
    else:
        new_stringency = stringency
        mutagenesis = "baseline"
        action = "adapting; hold"
    return dict(stringency=new_stringency, mutagenesis=mutagenesis, action=action)
```

The "population collapsing" branch is the one that matters most in practice: a selection stringency raised past what the population can tolerate extinguishes it, and the campaign is lost. A manual campaign sets stringency conservatively to avoid this; a feedback-controlled campaign can run at the edge because it detects collapse and retreats.

## Continuous evolution of translation machinery and monomer biosynthesis

The application that closes a loop with Part XLII. Aminoacyl-tRNA synthetases have been evolved by in vivo hypermutation (bioRxiv 10.1101/2024.09.27.615507), and noncanonical amino acid synthases — the biosynthetic enzymes that make the monomer rather than the enzymes that charge it — by continuous hypermutation and evolution (bioRxiv 10.64898/2026.03.11.711232). Together these address the two halves of making genetic code expansion autonomous (Ch. 346): the cell makes its own noncanonical monomer and charges it with an evolved synthetase, with both enzymes obtained by continuous evolution rather than by design.

The selection linkage in these campaigns is unusually clean, which is why they work: an orthogonal pair's function is directly coupled to the expression of a gene containing the reassigned codon, so a reporter or an essential gene with an in-frame blank codon is the selection, and the coupling needs no engineering (Ch. 345).

## When continuous evolution is the wrong tool

- **No selectable link.** If the desired activity cannot be coupled to replication, there is no continuous selection. Screening — including high-throughput screening and machine-learning-guided design — is the alternative.
- **The solution requires many simultaneous changes with no advantageous intermediate.** The single-step bound above applies, and designed libraries informed by structure or by a model cover such combinations directly.
- **Cheating is easy.** A selection that can be satisfied without the desired activity will be, and the population finds the cheat faster than the solution. Designing a selection that cannot be cheated is the main intellectual work in a PACE or OrthoRep campaign, and the usual approach is layered or alternating selections, with negative selection against the known cheats.
- **The activity is toxic to the host.** A variant that kills the host does not propagate, so the campaign selects against exactly the high-activity variants it is meant to find.

The complementarity with computational design is the productive framing rather than a competition: a designed starting point that is weakly active but folds and is non-toxic is the ideal input to a continuous campaign, and continuous evolution supplies the optimization that design is worst at (Ch. 358).
