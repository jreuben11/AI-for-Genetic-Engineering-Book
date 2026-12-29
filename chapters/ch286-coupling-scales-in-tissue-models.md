# Chapter 286 - Coupling Scales in Tissue Models

- [Logical models inside agents](#logical-models-inside-agents)
- [Synchronizing the clocks](#synchronizing-the-clocks)
- [Mechanics coupled to signalling](#mechanics-coupled-to-signalling)
- [Benchmarks for coupled models](#benchmarks-for-coupled-models)
- [The seven challenges](#the-seven-challenges)
- [What the data constrain](#what-the-data-constrain)

A tissue model couples at least three scales: an intracellular network that decides what a cell is doing, an agent whose mechanics and phenotype carry that decision into space, and a diffusive field that carries signals between agents. Each of the three has its own natural time step, spanning four orders of magnitude, and most of the real difficulty in multiscale tissue modelling lies not in any one scale but in the interfaces: what a continuous concentration means to a Boolean node, what a Boolean node means to a continuous rate, and how often each side should look at the other.

## Logical models inside agents

The dominant pattern puts a continuous-time Boolean model (Ch. 262) inside every agent. PhysiBoSS is the reference implementation: an add-on to PhysiCell (Ch. 285) that instantiates a MaBoSS engine per agent. Each cell carries its own copy of a Boolean network — the same network for all cells of a type, different networks for different types — and its own stochastic trajectory through that network's state space.

The coupling is declared, not coded, through two kinds of mapping drawn from PhysiCell's signal and behaviour dictionaries.

*Input mapping* links a PhysiCell signal to a Boolean input node through an activation threshold. A local TNF concentration above a threshold sets the `TNF` node to 1. Contact with a cell of a given type sets a receptor node. This is where continuous information is discretized, and the threshold is a free parameter with no measurement behind it.

*Output mapping* links a Boolean output node to a PhysiCell behaviour through values for the node's two states. In the cell-fate model of Calzone et al., the `Apoptosis` node maps to PhysiCell's apoptosis rate: 0 when the node is inactive and $10^6$ when it is active, so that apoptosis fires deterministically at the next phenotype step. A node mapped to a rate that way is a switch, not a rate; mapping it to a physiologically plausible rate instead would make the Boolean decision probabilistic at the agent scale, and the two choices give different population dynamics from the same network.

```python
# Continuous-time Boolean update as MaBoSS implements it: a Gillespie walk
# (Ch. 250) over single-node flips. Each node i has an activation rate
# up[i] and an inactivation rate down[i]; the propensity of flipping node i
# from its current value is whichever rate applies, but only when the logical
# rule disagrees with the current value. Nodes whose rule agrees with their
# value have propensity zero, so fixed points are absorbing.
import numpy as np


def maboss_step(state, rules, up, down, t, t_end, rng):
    """Advance one agent's Boolean state from t to t_end.

    state: (n,) uint8. rules: list of callables f(state) -> 0/1, the logical
    rule for each node. up, down: (n,) transition rates, units 1/time of the
    *network's* clock. Returns (state, t) with t >= t_end or a fixed point.
    """
    n = state.shape[0]
    while t < t_end:
        target = np.fromiter((r(state) for r in rules), dtype=np.uint8, count=n)
        disagree = target != state
        if not disagree.any():
            return state, t_end                      # fixed point, no more events
        # propensity: rising nodes use `up`, falling nodes use `down`
        a = np.where(disagree, np.where(target == 1, up, down), 0.0)
        a0 = a.sum()
        tau = rng.exponential(1.0 / a0)
        if t + tau > t_end:
            return state, t_end
        t += tau
        i = rng.choice(n, p=a / a0)
        state = state.copy()
        state[i] = target[i]
    return state, t
```

The network's clock is not the tissue's clock, which is the first coupling parameter.

## Synchronizing the clocks

PhysiBoSS exposes three parameters, and getting them wrong is the commonest way a coupled model goes quietly wrong.

`scaling` converts the Boolean model's time unit to the agent model's. PhysiCell works in minutes; a Boolean model written in hours needs `scaling = 60`.

`intracellular_dt` sets how often an agent runs its network forward. Setting it to the time at which the network reaches its asymptotic behaviour — 1440 min for a cell-fate model that settles within 24 h — treats the network as a decision function evaluated once per day. Setting it to the phenotype step treats the network as a dynamical system running alongside the tissue. These are different models of the same network.

`time_stochasticity` jitters each agent's update times so that a population does not respond to a step change in synchrony. Without it, every cell in a TNF-treated population dies on the same time step, which is an artefact of shared update phase.

The Sizek cell-cycle model shows how little these parameters can be trusted to transfer. It is an 87-node Boolean model of growth signalling, cell cycle and apoptosis that captures PI3K/AKT1 activity and its role in deregulating PLK1 and FOXO3. A full cycle takes 24 units of MaBoSS time, so `scaling = 60` should give a 24-hour cycle in PhysiCell. It gives 39 hours, partly because the network admits incomplete cycles in which Cyclin E and Cyclin A activate without a subsequent Cyclin B activation; the reported working values are `scaling = 37.5` with `intracellular_dt = 2.5`. The parameter that converts between two clocks had to be refit to a value with no interpretation, because the network's effective period is not its nominal period. Any coupled model whose intracellular layer was characterized in isolation is exposed to this.

With the Sizek network driving PhysiCell's three-phase flow-cytometry cycle through read-out nodes `G0G1_entry`, `S_entry` and `G2M_entry`, the published mutant simulations give: `p110` knock-in, which inactivates the apoptosis pathway through raised AKT activity, reaching 520 cells at 96 h against 310 in wild type; `FOXO3` knock-out, which fails cytokinesis, at 22 cells after 48 h; and `PLK1` knock-out leaving the majority of cells stuck in G2/M with sustained Cyclin B and no apoptosis. The three read-out nodes were added to the network specifically to give one Boolean node per cycle transition; they do not change its behaviour but they are the interface, and a different choice of which cyclins gate which transition is a different coupled model.

For the TNF cell-fate network, MaBoSS alone gives about 95% apoptosis, 3% non-apoptotic cell death and 2% NF-κB-driven survival under continuous receptor activation. In PhysiBoSS the same network under prolonged treatment kills most of the population by day 2 and then lets the surviving resistant fraction proliferate into a large population by day 8 — a population-level outcome that the single-cell fate proportions do not contain, because it depends on the survivors' growth and on space. That gap is the argument for coupling at all.

```text
<!-- PhysiBoSS mapping, as it appears in the PhysiCell configuration. The
     intracellular block belongs to a cell_definition's phenotype. -->
<intracellular type="maboss">
  <bnd_filename>./config/cellfate.bnd</bnd_filename>
  <cfg_filename>./config/cellfate.cfg</cfg_filename>
  <settings>
    <intracellular_dt>1440</intracellular_dt>   <!-- minutes between updates -->
    <time_stochasticity>0.5</time_stochasticity>
    <scaling>60</scaling>                        <!-- MaBoSS hours -> minutes -->
  </settings>
  <mapping>
    <!-- input: substrate concentration above threshold drives a node -->
    <input physicell_name="tnf" intracellular_name="TNF">
      <settings><action>activation</action><threshold>0.5</threshold></settings>
    </input>
    <!-- output: node state sets a behaviour's value -->
    <output physicell_name="apoptosis" intracellular_name="Apoptosis">
      <settings>
        <action>activation</action>
        <value>1e6</value>        <!-- node active: fire at next phenotype step -->
        <base_value>0</base_value><!-- node inactive -->
      </settings>
    </output>
    <output physicell_name="necrosis" intracellular_name="NonACD">
      <settings>
        <action>activation</action>
        <value>1e6</value><base_value>0</base_value>
      </settings>
    </output>
  </mapping>
</intracellular>
```

The `Survival` node is deliberately left unmapped: it is the complement of the two death phenotypes, so a cell in which it is active simply does nothing special, which is what resistance means here.

## Mechanics coupled to signalling

The intracellular-to-agent direction is the easy one. The reverse — mechanics feeding back into signalling — is where most tissue models are thin.

PhysiCell's signal dictionary includes mechanical quantities: `pressure`, computed from the sum of a cell's repulsive overlaps, `damage`, and contact with each cell type. These let a behaviour rule or a Boolean input depend on confinement, which is how contact inhibition of proliferation is usually implemented: pressure above a threshold suppresses cycle entry. That is a real mechanical feedback and it changes spheroid growth qualitatively, producing a quiescent core without any nutrient gradient.

What is mostly missing is feedback through the cytoskeleton and adhesion machinery: a cell that is stretched changing its adhesion molecule expression, which changes the tissue's mechanics, which changes the stretch (Ch. 594). Representing that requires the agent to carry mechanical state beyond a scalar pressure — stress tensor, orientation, junction-level tension — which center-based formalisms do not have. Vertex and SEM models do (Ch. 285, Ch. 288), and the coupling there is usually written directly into the energy rather than through a signal dictionary, which makes it less portable and less auditable.

The practical rule is that the mechanics-to-signalling channel in most published tissue models is one scalar, and any conclusion that rests on mechanotransduction richer than "crowded cells stop dividing" is resting on machinery the model does not have.

## Benchmarks for coupled models

PhysiBench is the first systematic benchmark resource for this class. It contains 1,995 executable intracellular Boolean regulatory network variants plus 1,800,000 time-resolved multiscale stochastic simulations — 30,000 per each of 60 selected models — at about 50 MB and 90 GB respectively, built on PhysiCell 1.14.2 with PhysiBoSS 2.2.3. The variants derive from seven published PhysiBoSS-compatible networks: a 10-node mammalian cell-cycle restriction-point model, a 52-node *Drosophila* segment-polarity model, a 28-node EGF/TNF signalling model, an 83-node gastric cancer model, a 157-node macrophage activation model, a 133-node prostate cancer model, and a 31-node TNF cell-fate model. Each is fitted with a common interface of one input node and three output nodes, then mutated — median 103 mutation operations per variant, drawn log-uniformly between 10 and 2,000 — and filtered by online behavioural selection across 48 stimulation protocols and offline sensitivity screening across 215 simulation contexts drawn from a 2,000-context strength-3 covering array.

What PhysiBench is for is method development: surrogate modelling (Ch. 267), parameter estimation (Ch. 269), simulation-based optimization of stimulation protocols, and algorithmic comparison, with paired inputs and outputs at a scale that ad hoc examples cannot provide. What it is explicitly not for is biology. The authors are unusually direct: the variants are synthetic constructs from stochastic mutation and selection, never calibrated or validated against experimental data, and should not be used to infer mechanism or predict cell-line-specific or pharmacological responses. Preservation of the source models' attractors or state-transition distributions under the interface construction and mutation is not established. Where a source model had no node matching an interface role, the node assigned to that role was picked by a constrained random procedure and is a computational coupling variable, not a receptor. Simulations are two-dimensional, so three-dimensional architecture, matrix mechanics and out-of-plane diffusion are absent, and the external stimulus is an abstract network input rather than a model of exposure or binding.

One finding from the technical validation is worth carrying beyond the resource: screening on four purely behavioural metrics ended up selecting structurally distinguishable models. Recommended models had a similar median size to non-recommended ones (52 versus 53 nodes) but fewer arcs (207 versus 252), fewer functionally changed rules (25 versus 28) and fewer mutation operations (86.5 versus 126), and the difference in output was large — median final-to-initial live-cell ratio 0.19 against 0.007, with non-recommended models going extinct in about a quarter of contexts. Heavily rewired networks mostly kill their populations, so any selection on "produces interesting dynamics" is also a selection on "is not too far from the original network", whether or not that was intended.

PhysiBoSS-Models is the complementary resource, a curated database of published PhysiBoSS models; BioModels (Ch. 268) holds the SBML-qual versions of many of the source networks.

## The seven challenges

Fletcher and Osborne's survey remains the standing statement of what is unsolved in this area, and each of their challenges maps onto a concrete gap above.

1. **Model construction.** Choosing the level of detail for subcellular processes, cell interactions and tissue-scale transport, trading precision, generality and realism against each other.
2. **Model calibration.** Setting parameters and initial or boundary conditions — including initial cell geometry — from data that is partial, qualitative or absent, with inference that does not require thousands of repeated simulations.
3. **Numerical solution.** Solving multiscale models efficiently, stably and accurately, given that cross-scale coupling can destabilize and that numerical choices change predictions.
4. **Software and hardware implementation.** Code reuse, parallel and high-performance execution, usability through GUIs and APIs, and the near-absence of cross-validation between implementations.
5. **Model validation.** Testing predictions against data at several scales and deciding how to weigh information from each, with coarse-grained surrogates as a partial route whose validity for the full model is open.
6. **Data and code standards and benchmarks.** Standards for sharing spatial model definitions and benchmark problems so that implementations can be compared. SBML and CellML largely solved exchange for reaction kinetics; MultiCellML is the attempt for spatial models, and the authors note that no profiling benchmark problems existed for each model type, proposing them on the model of the cardiac electrophysiology N-version benchmark.
7. **Comparing modelling assumptions and approaches.** How robust model behaviour is to the choice of paradigm — the question Osborne et al. opened with five paradigms across four exemplars (Ch. 285), and the one that matters most where these models inform clinical practice.

Progress since has been uneven across the seven. Challenges 4 and 6 have moved: PhysiCell Studio and Morpheus's GUI address usability, the 2026 cross-tool benchmark initiative addresses cross-validation, and PhysiBench provides executable benchmark problems for the coupled case. Challenge 2 has moved less than it appears: surrogate-accelerated inference and Bayesian calibration with Gaussian process surrogates are available, but they accelerate fitting without making unmeasured mechanical parameters identifiable. Challenges 5 and 7 are substantially where they were.

## What the data constrain

Three parameter groups in a coupled model have distinct identifiability status, and reports rarely separate them.

*The intracellular network's logic* is usually inherited from a published model and treated as fixed. It is identifiable only in the weak sense that it reproduces a set of known mutant phenotypes — the Sizek model's PLK1, FOXO3 and p110 results are of that kind. A logical rule set that matches those phenotypes is one of many that would.

*The network's transition rates* are rarely fitted at all. Most published Boolean models leave them at unity, which makes the continuous-time trajectory a function of network topology alone. When rates are tuned — as when lowering the activation rate of `NFKB` to raise the Treg fraction, or of `FOXP3_2` to lower it — they are being used as effective knobs on output proportions, and the proportions they fit do not constrain them individually.

*The interface parameters* — activation thresholds, output values, `scaling`, `intracellular_dt`, `time_stochasticity` — are the ones created by the coupling itself, and they are the least constrained of all. The Sizek `scaling` refit from 60 to 37.5 is the clearest case: a parameter with a derivable value had to be changed by a third to make the coupled model behave, and nothing in the data says whether the right fix was that parameter or the network's incomplete cycles.

A coupled tissue model is therefore best read as a hypothesis-stating device, which is how its developers describe it. Its value is that the mechanism is written down explicitly enough to be simulated, compared against alternatives and refined before an experiment, not that the fit to a growth curve has established it. Separating structural from practical identifiability in models of this shape is taken up in Ch. 583, and the comparison against a measured embryo in Ch. 577.
