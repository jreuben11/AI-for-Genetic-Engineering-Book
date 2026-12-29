# Chapter 557 - Neuroethology and Comparative Neuroscience

- [Behaviour as the unit of analysis](#behaviour-as-the-unit-of-analysis)
- [Recording from behaving animals](#recording-from-behaving-animals)
- [What a wiring diagram determines](#what-a-wiring-diagram-determines)
  - [Running a connectome untrained](#running-a-connectome-untrained)
  - [What the diagram leaves out](#what-the-diagram-leaves-out)
- [Comparing circuits across species](#comparing-circuits-across-species)
  - [Cell types as the comparative currency](#cell-types-as-the-comparative-currency)
  - [Circuit motifs and their null models](#circuit-motifs-and-their-null-models)
- [Model systems and what each buys](#model-systems-and-what-each-buys)
- [What generalizes](#what-generalizes)
- [Genetic access as the binding constraint](#genetic-access-as-the-binding-constraint)

Neuroethology studies nervous systems through the behaviours they evolved to produce, in species chosen because a behaviour is tractable in them rather than because the species is convenient. Its comparative programme asks which circuit solutions recur across lineages and which are particular. For genetic engineering the question is narrower and sharper: when a circuit is modified, what in the resulting behaviour is predictable from anatomy, what requires physiology, and what transfers from the species where the work was done to the species where it is wanted.

## Behaviour as the unit of analysis

The organizing discipline is to specify the behaviour before the mechanism. A behaviour is defined by its releasing stimulus, its motor pattern, its variability and its ecological function. Barn owl sound localization, electric fish jamming avoidance, cricket phonotaxis, bat echolocation and fly escape became canonical because each is a well-posed computation performed by an identifiable circuit in an animal that will perform it under instrumentation.

Behavioural quantification is covered elsewhere — markerless pose tracking, 3D reconstruction and unsupervised segmentation of behaviour into syllables (Ch. 551), and the analysis of recorded neural activity (Ch. 297). What neuroethology adds is the requirement that the measured behaviour be the animal's own. Head-fixed, reduced and operant preparations trade naturalness for access, and the trade is not neutral: a circuit's dynamics under a closed sensorimotor loop differ from its dynamics when the loop is open, because the animal's movement determines its next input.

That difference is measurable. In an embodied simulation of a fly connectome, replaying the same motor commands with sensory feedback removed collapsed odour-source finding from 95% of sources to 2%, while the commands themselves were unchanged (Minnick et al., 2026, arXiv:2610.33881). Nothing about the nervous system differed between the two conditions; only the loop did.

## Recording from behaving animals

Four methods dominate, each with a characteristic bias.

**Electrophysiology** gives spike timing at sub-millisecond resolution from tens to thousands of units. High-density silicon probes extended this to simultaneous recording across depth, and the selection bias is toward larger, more active neurons near the shank.

**Calcium imaging** gives cellular resolution over large populations with a temporal resolution limited by indicator kinetics, and its relation to spiking is nonlinear and saturating. For comparative work its advantage is that genetically encoded indicators can be targeted to identified cell types.

**Voltage imaging** resolves subthreshold dynamics and spikes but demands high frame rates and photon budgets that restrict field of view and duration.

**Wireless and miniaturized recording** permits freely moving and field work, including in species where tethering is impossible, at the cost of channel count and signal quality.

In all four, the comparative use is constrained by what can be expressed, implanted or imaged in a given species. The result is that comparative neuroscience's dataset is dense in a few species and sparse everywhere else, which is itself a bias in every cross-species conclusion drawn from it.

## What a wiring diagram determines

Complete synapse-resolution connectomes now exist for *C. elegans*, the *Drosophila* larva, large parts and then the whole of the adult fly brain, and the adult ventral nerve cord. Two datasets cover brain and nerve cord in a single animal — a female brain-and-nerve-cord reconstruction (Bates et al., *Nature* 2026) and the male central nervous system (Berg et al., *Cell* 2026) — so a path can be traced from a sensory neuron to a motor neuron within one individual. Descending and ascending neurons have been matched across datasets, which is what makes comparison between individuals and sexes possible (Stürner et al., *Nature* 2025).

### Running a connectome untrained

The cleanest test of what wiring alone explains is to fit nothing. A spiking model built from the brain-and-nerve-cord connectome — 172,433 neurons, 11,752,828 connections, 35,733,096 synapses — used leaky integrate-and-fire units with every parameter kept at the published value of a prior whole-brain model (Shiu et al., *Nature* 2024), signed each connection by the transmitter predicted from the electron-microscopy images (Eckstein et al., *Cell* 2024), and coupled it to a physics-based fly body through two hand-written rules (Minnick et al., 2026, arXiv:2610.33881). The results bound what anatomy buys.

Driven outside the body, a pathway with a known behavioural role conducts when it supplies roughly 2% or more of its target's input synapses, and fails at a hundredth of that. Inside the body, the network reached 30 of 32 odour sources across nine arenas. A rewired null that preserved every neuron's in-degree, out-degree, connection signs and synapse counts while randomizing partners reached 18% of sources, and valence — the balance between approach-driving and avoidance-driving mushroom-body output neurons — fell from 1.41 to 0.11 under that shuffle. Lesioning the mushroom body removed approach while leaving walking and wall avoidance intact, where a random lesion of the same size left approach mostly intact. Dopamine-gated depression of one class of mushroom-body output synapse, run inside the loop, converted approach into avoidance.

The input-share result is the portable one, and it is cheap to compute for any connectome.

```python
import numpy as np
import scipy.sparse as sp


def signed_adjacency(conn, transmitter, n_neurons, weight_per_synapse=0.275e-3):
    """Build a signed synaptic weight matrix from a connectome edge list.

    conn: structured array with fields pre, post, n_synapses.
    transmitter: (n_neurons,) array of predicted transmitter strings.
    Synapse count stands in for contact area, which is the usual assumption and
    the main place a connectome-derived weight can be wrong: the same count can
    represent different physiological strengths depending on synapse size and
    location on the dendrite.
    """
    excitatory = {"acetylcholine", "dopamine", "serotonin", "octopamine", "tyramine"}
    inhibitory = {"gaba", "glutamate", "histamine"}  # glutamate inhibitory in fly
    sign = np.ones(n_neurons)
    for i, t in enumerate(transmitter):
        key = str(t).lower()
        if key in inhibitory:
            sign[i] = -1.0
        elif key not in excitatory:
            sign[i] = 1.0  # unpredicted: default excitatory, and report the count
    w = sign[conn["pre"]] * conn["n_synapses"] * weight_per_synapse
    return sp.csr_matrix((w, (conn["pre"], conn["post"])), shape=(n_neurons, n_neurons))


def input_share(conn, n_neurons, pathway, target):
    """Fraction of a target's total input synapses supplied by a pathway.

    Below roughly 1% of a target's input, an untrained connectome model does not
    propagate; a few percent suffices. This ratio is therefore the first thing to
    compute before asking whether anatomy can explain a behavioural effect, and
    it requires no simulation.
    """
    pathway = np.asarray(pathway)
    target = np.asarray(target)
    into_target = np.isin(conn["post"], target)
    total = conn["n_synapses"][into_target].sum()
    from_pathway = into_target & np.isin(conn["pre"], pathway)
    return float(conn["n_synapses"][from_pathway].sum()) / float(total)
```

```python
import jax
import jax.numpy as jnp
from functools import partial


@partial(jax.jit, static_argnames=("steps",))
def lif_run(w_dense, drive, steps: int, dt=1e-4,
            v_rest=-52e-3, v_th=-45e-3, tau_m=20e-3, tau_s=5e-3, refrac_steps=22):
    """Leaky integrate-and-fire dynamics on a connectome weight matrix.

    w_dense: (n, n) signed weights in volts added to the postsynaptic synaptic
        variable per presynaptic spike.
    drive: (steps, n) externally imposed excitatory input in volts per step.
    Parameters are the published fly brain model's; none is fitted here, which is
    the point - once parameters are optimized against a task, the question of
    what the wiring alone explains can no longer be asked.
    Returns the spike raster. For whole-connectome scale use a sparse matmul and
    a chunked scan; the dense form is shown because it is the readable version of
    the same recurrence.
    """
    n = w_dense.shape[0]

    def step(carry, u_t):
        v, g, cooldown = carry
        g = g + (-g) * (dt / tau_s) + u_t
        v = v + (v_rest - v + g) * (dt / tau_m)
        spike = (v > v_th) & (cooldown <= 0)
        v = jnp.where(spike, v_rest, v)
        g = jnp.where(spike, 0.0, g)
        cooldown = jnp.where(spike, refrac_steps, cooldown - 1)
        return (v, g, cooldown), spike

    def scan_body(carry, u_t):
        (v, g, cd), spike_prev = carry
        recurrent = spike_prev.astype(w_dense.dtype) @ w_dense
        (v, g, cd), spike = step((v, g, cd), u_t + recurrent)
        return ((v, g, cd), spike), spike

    init = ((jnp.full(n, v_rest), jnp.zeros(n), jnp.zeros(n)), jnp.zeros(n, bool))
    _, spikes = jax.lax.scan(scan_body, init, drive)
    return spikes


def degree_preserving_null(conn, seed=0):
    """Permute postsynaptic partners, preserving degrees, signs and counts.

    This is the null that matters for claims about measured wiring: it holds
    every per-neuron statistic fixed and destroys only which neuron connects to
    which. An effect that survives it was not about the specific wiring.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    out = conn.copy()
    out["post"] = rng.permutation(conn["post"])
    return out
```

### What the diagram leaves out

The same study is explicit about the pathways the wiring could not drive, and the reasons are the general ones.

**Electrical synapses.** The giant fibre failed to drive its motor neuron, because the two are coupled by gap junctions in the animal and the connectome records only chemical synapses. Adding one connection by hand on each side restored the pathway.

**Ongoing activity.** Steering descending neurons act by *suppressing* leg drive on one side, and a silent network has nothing to suppress. The effect appeared only once background activity was supplied.

**Transmitter assignment.** Reading each antennal-lobe local-neuron synapse as full-strength excitation closed a self-sustaining loop, so two thirds of Kenyon cells fired to every odour; scaling that one synapse class to 0.15 of face value brought the sparse code into the measured range. Associative learning in the model was associative only in the corrected variant.

**Synapse detection.** The reconstruction found about a fifth as many output synapses per Kenyon cell as an earlier whole-brain volume, and the quantitative results were obtained with the lower count.

**Neuromodulation and parameter degeneracy.** Modulators reconfigure what fixed wiring does, and very different parameter sets produce indistinguishable network activity (Prinz et al., *Nat. Neurosci.* 2004). Measured signal propagation in *C. elegans* departs from the anatomical prediction (Randi et al., *Nature* 2023), and connectome-constrained recurrent models are formally under-determined where neuron properties are unknown (Beiran and Litwin-Kumar, *Nat. Neurosci.* 2025).

The productive reading is that a connectome is a strong prior rather than a model. Where its unknown parameters are optimized against recordings, connectome-constrained networks predict activity across the fly visual system accurately (Lappalainen et al., *Nature* 2024) — and at that point the wiring's own contribution is no longer separable from the fit.

## Comparing circuits across species

### Cell types as the comparative currency

Homology at the level of a whole brain region is often ambiguous, so comparison has moved to cell types defined by transcriptome, morphology and physiology. Single-cell atlases of matched brain regions across species, mapped through orthologous genes, let types be matched or shown to have no counterpart. Cell-type definition and the clustering machinery behind it are developed elsewhere (Ch. 296); the comparative step is the alignment.

```python
import numpy as np


def cross_species_type_similarity(expr_a, expr_b, ortholog_pairs, n_hvg=2000):
    """Correlate cross-species cell-type means over one-to-one orthologs.

    expr_a, expr_b: (n_types, n_genes) mean log-normalized expression per type.
    ortholog_pairs: (k, 2) integer index pairs into the two gene axes.

    Restricting to one-to-one orthologs discards lineage-specific duplications,
    which is a real loss: an expanded gene family can be the species difference
    of interest. Ranking within species before correlating removes the global
    scale difference between protocols, which otherwise dominates the
    similarity and makes every type look alike.
    """
    a = expr_a[:, ortholog_pairs[:, 0]]
    b = expr_b[:, ortholog_pairs[:, 1]]
    var = a.var(axis=0) + b.var(axis=0)
    keep = np.argsort(-var)[:n_hvg]
    a, b = a[:, keep], b[:, keep]

    def rank_z(x):
        order = np.argsort(np.argsort(x, axis=1), axis=1).astype(float)
        return (order - order.mean(axis=1, keepdims=True)) / order.std(axis=1, keepdims=True)

    az, bz = rank_z(a), rank_z(b)
    return az @ bz.T / az.shape[1]


def reciprocal_best_match(sim, min_sim=0.2, margin=0.05):
    """Match types only where each is the other's best hit by a clear margin.

    A best hit alone will match every type in species A to something in species
    B, including types with no counterpart. Requiring reciprocity, a floor on
    similarity, and a margin over the runner-up leaves types unmatched, which is
    the informative outcome when a lineage has types the other lacks.
    """
    matches = []
    for i in range(sim.shape[0]):
        j = int(np.argmax(sim[i]))
        if sim[i, j] < min_sim:
            continue
        second_i = np.partition(sim[i], -2)[-2]
        if sim[i, j] - second_i < margin:
            continue
        if int(np.argmax(sim[:, j])) != i:
            continue
        second_j = np.partition(sim[:, j], -2)[-2]
        if sim[i, j] - second_j < margin:
            continue
        matches.append((i, j, float(sim[i, j])))
    return matches
```

Transcriptomic similarity is evidence of homology, not proof of it. Convergent types can share expression programmes, and homologous types can diverge in expression while retaining function. The strong comparative claims combine transcriptomic matching with shared developmental origin, position in a conserved circuit, and physiological role. Foundation models trained on neural population activity are now used to test whether a representation learned in one species transfers to another (Ch. 298); a transfer that works shows the representations are compatible, not that the circuits are homologous.

### Circuit motifs and their null models

Claims that a wiring pattern matters rest entirely on the null model, and the answer changes with what the randomization preserves. Degree-preserving rewiring, which holds every neuron's connection count and signs fixed, is the usual and the demanding choice. Work on embodied agents shows that the treatment of the sensory-motor boundary in constructing a null changes the conclusion of an evolutionary connectome comparison (arXiv:2609.39248). A motif that is enriched against a sparse random graph and unremarkable against a degree-preserving null is a statement about degree distribution.

A second confound is specific to connectome-constrained models used as tests of whether wiring provides a computational advantage: where sensory encoding differs between the wired and control networks, the comparison conflates wiring with input statistics, and the apparent advantage depends on the learning rule assumed (bioRxiv preprint 10.64898/2026.12.09.772337). A related result is that treating each neuron as a single electrical unit is itself an assumption that can be checked: the spread of voltage within fly visual neurons, and the spatial arrangement of their synapses, determine whether the single-compartment simplification holds (bioRxiv preprint 10.64898/2026.12.16.774666).

## Model systems and what each buys

Species are chosen for a combination of circuit tractability, genetic access and behavioural richness, and no species scores well on all three.

- ***C. elegans***: 302 neurons, complete connectome, full lineage, whole-nervous-system imaging in behaving animals, strong genetics. Few neurons means little redundancy and limited generalization to larger brains; measured propagation departs from anatomy.
- ***Drosophila***: complete adult connectomes, the largest cell-type-specific driver line collection of any animal, rich innate and learned behaviour, and a validated biomechanical body (Ch. 556). The limitation is distance from vertebrate circuit architecture.
- **Zebrafish larva**: optically transparent, whole-brain cellular imaging at behavioural timescales, vertebrate body plan, tractable transgenesis. The behaviour is simpler than the adult's, and the adult is not transparent.
- **Mouse**: the deepest molecular toolkit of any vertebrate, dense cell-type atlases, viral circuit tracing, and cortical architecture. Nocturnal, with sensory ecology dominated by whiskers and olfaction rather than vision, which limits inference about primate vision.
- **Songbird**: vocal learning with a discrete, well-delimited circuit and a critical period, supporting comparison with human speech learning that no rodent offers.
- **Non-human primate**: closest to human cortical organization, with the strongest ethical constraints, longest timelines, smallest sample sizes and weakest genetic access.
- **Non-standard species**: electric fish, bats, cephalopods, naked mole-rats and cichlids are studied because a behaviour or sensory modality is exceptional in them. They generally lack genetic tools, which restricts work to anatomy, recording and pharmacology.

## What generalizes

Several circuit solutions recur widely enough to be treated as design patterns rather than species facts.

**Centre-surround and divisive normalization** appear in vertebrate retina, fly optic lobe and insect antennal lobe, performing contrast enhancement and gain control under varying input intensity.

**Ring attractors for heading.** The fly central complex maintains a single activity bump encoding heading, and the same computational structure appears in rodent head-direction cells. The anatomies are not homologous; the computation and the connectivity motif that implements it are shared.

**Sparse expansion followed by associative read-out.** The mushroom body projects a dense odour code onto many Kenyon cells with sparse activity, then reads it out through a small number of output neurons with modifiable synapses. The cerebellar granule-Purkinje architecture has the same form. The function — making arbitrary patterns separable before associating them with valence — is the same in both, and the depression-based learning rule is the same.

**Command and modular descending control.** A small set of descending neurons carries behavioural commands from brain to motor centres in both insects and vertebrates, with local pattern generators producing the rhythm. The analysis of the brain-and-cord connectome describes exactly this: local sensory-to-effector loops linked by ascending and descending neurons, supervised by learning and navigation centres (Bates et al., *Nature* 2026), and connectome simulations have identified a central pattern generator for fly walking (Pugliese et al., *Nature* 2026).

What generalizes poorly is parameter detail. Transmitter identity, channel complement, modulatory state and synaptic strength differ between homologous circuits in related species, so quantitative models do not transfer even where the motif does.

## Genetic access as the binding constraint

For an engineering programme the practical limit is not knowledge but access. Circuit-level intervention requires cell-type-specific expression, which requires either a transgenic toolkit or a viral vector with the right tropism and a promoter that drives the right cells.

Three consequences follow. First, species choice is largely determined by tool availability rather than by biological suitability, which is why conclusions cluster in a handful of species. Second, extending tools to a new species means identifying enhancers that mark homologous cell types there — a comparative-genomics problem rather than a neuroscience one (Ch. 444), and the route by which cross-species cell-type atlases become actionable. Third, a circuit modification validated in one species must be re-validated in the target species at the level of which cells express the construct, because enhancer activity is among the least conserved features of a homologous cell type.
