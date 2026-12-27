# Chapter 284 - Toward Whole-Cell Eukaryotes

- [What changes](#what-changes)
- [The data gap](#the-data-gap)
- [The compute gap](#the-compute-gap)
- [What has been attempted](#what-has-been-attempted)
- [The contest with learned virtual cells](#the-contest-with-learned-virtual-cells)
- [What would have to be true](#what-would-have-to-be-true)

Every completed whole-cell model is a bacterium with a small genome, and the gap to a eukaryote is not one of degree. A yeast cell has roughly ten times the genome, a thousand times the volume, a nucleus, a dozen membrane-bounded compartments, a cytoskeleton that reorganizes, chromatin that regulates by structure, and organelles that fuse and divide. Each of those is a modelling problem the bacterial models do not have.

## What changes

**Compartmentalization is not a bookkeeping term.** In a bacterial model, "cytosol" and "extracellular" are two pools with a transport flux between them. A eukaryote has nucleus, endoplasmic reticulum, Golgi, mitochondria, peroxisomes, lysosomes, vacuoles and endosomes, each with its own composition, pH, redox state and membrane potential, each connected by trafficking rather than by simple transport — vesicles bud, move, tether and fuse, carrying cargo in discrete quanta. Modelling that as a flux between pools loses the mechanism entirely, and modelling it mechanistically requires representing membranes as dynamic objects, which no whole-cell framework currently does.

**The nucleus adds a transport bottleneck with its own kinetics.** Nucleocytoplasmic transport through nuclear pore complexes is selective, directional, energy-dependent, and rate-limiting for signalling: the transcriptional response to a signal is delayed and filtered by import kinetics. The bacterial models have no analogue, because transcription and translation are co-located; in a eukaryote the separation is a core feature and it means that mRNA must be followed through export as a spatial process.

**Chromatin regulates by structure.** Bacterial transcription in the whole-cell models is a polymerase binding a promoter at a rate. Eukaryotic transcription depends on nucleosome occupancy, histone modification state, enhancer–promoter contacts across hundreds of kilobases, and compartmentalization into A/B domains (Ch. 3). Representing that mechanistically means representing the polymer, its modification state and its contact structure as dynamical variables — not as a transcription rate.

**Organelles have dynamics.** Mitochondria fuse and fission on a timescale of minutes, and the network's morphology affects respiratory function; the ER is a continuously remodelling network; the cytoskeleton reorganizes through the cell cycle. These are not boundary conditions, they are state.

**Cell-cycle architecture is more complex.** Checkpoints, licensing, the spindle assembly checkpoint, and nuclear envelope breakdown and reformation are discrete structural transitions that a continuous simulation must represent as events restructuring the model's own geometry (Ch. 281).

## The data gap

The bacterial models were possible because the organisms chosen had near-complete parts lists and substantial parameter coverage. For a eukaryote:

- **Absolute quantification** per compartment is sparse. Proteome-wide copy numbers exist for yeast; per-organelle localization is partial and per-organelle concentration — the quantity a model needs — mostly absent.
- **Compartment volumes and surface areas** vary with cell state and are measured in few conditions.
- **Transport rates** across each membrane for each metabolite are largely unmeasured; genome-scale metabolic reconstructions assign transport reactions by inference.
- **Trafficking kinetics** — budding rates, vesicle cargo loads, fusion probabilities — are known for a handful of routes.
- **Chromatin state** is measured in bulk and increasingly in single cells (Ch. 3, Track A), but the mapping from state to transcription rate is statistical, not mechanistic.
- **Turnover numbers** are the same problem as in bacteria, over a larger enzyme set (Ch. 247).

The parameter-to-constraint ratio therefore worsens, which is the condition Ch. 283 identifies as the one under which identifiability is lost. A eukaryotic whole-cell model built on current data would sit further into the regime where free parameters outrun the measurements available to constrain them.

## The compute gap

Scaling the spatial models of Ch. 280 to a yeast cell illustrates the problem arithmetically. A 20 nm voxel spans about 35³ lattice sites across a *Prochlorococcus* cell of 0.7 µm diameter. A yeast cell of 4 µm diameter at the same resolution needs roughly 200³ voxels — a 190-fold increase in lattice sites — and a mammalian cell of 15 µm needs about 750³, nearly 10,000-fold. Particle counts scale with volume: a 1,000-fold larger cell holds proportionally more molecules.

Against the measured baseline of roughly 80 GPU-hours for two simulated hours of a sub-micron bacterium with 15 spatially resolved gene products, and six GPU-days for one 105-minute minimal-cell cycle, a spatially resolved eukaryotic cell cycle at comparable resolution and coverage is three to four orders of magnitude beyond current practice. That is not closed by hardware improvement on any near timescale, and it is why the realistic path is selective resolution — resolve the nucleus, the ER, or one organelle in space, keep the rest well-mixed — rather than uniform treatment.

## What has been attempted

Eukaryotic modelling has advanced in pieces rather than as whole cells. Genome-scale metabolic reconstructions of yeast and of human cell types are mature and compartmentalized (Ch. 445). Spatially resolved models of individual processes — nucleocytoplasmic transport, mitochondrial network dynamics, ER morphology, synaptic vesicle cycling in MCell — are well developed within their scope. Cell-cycle models with checkpoint structure are among the best-validated dynamical models in biology (Ch. 283). Virtual Cell has supported compartmental and image-derived eukaryotic geometry for two decades.

What does not exist is the integration: no model couples a compartmentalized metabolic network, a chromatin-dependent expression layer, organelle dynamics and the cell cycle in one simulation with declared parameter provenance. The engineering to do it is the composition problem of Ch. 281, which is tractable; the parameters are not.

## The contest with learned virtual cells

The alternative programme learns the cell's input–output behaviour from data rather than simulating its mechanism: train a model on large perturbation and single-cell atlases and predict the response to an unseen perturbation (Ch. 436). The two approaches differ in what they need and what they deliver.

| | Mechanistic whole-cell | Learned virtual cell |
|---|---|---|
| Needs | Parameters for every process | Large perturbation and expression atlases |
| Delivers | Trajectories, internal state, counterfactuals by construction | Predicted responses within the measured distribution |
| Extrapolation | Follows the encoded mechanism, as far as it is right | Within the training distribution |
| Interpretability | Mechanistic by construction, if identifiable (Ch. 283) | Requires post-hoc attribution |
| Scaling obstacle | Parameters and compute | Data coverage of perturbation space |
| Eukaryote-ready | No | Being attempted now |

The contest is real and the framing of it as a contest is partly a mistake, because the two have complementary failure modes. A learned model predicts a perturbation response and cannot say why or what would happen in a condition unlike its training data; a mechanistic model says why and is wrong wherever its parameters are invented. The KU Leuven argument of Ch. 283 applies to both and sharpens with the learned models: prediction is increasingly available without mechanistic understanding, which raises rather than lowers the analytical demand on the mechanistic side — if a learned model predicts as well or better, the mechanistic model's justification has to be the explanation it provides, and that justification is only good if the identifiability and interpretability criteria are met.

The hybrid position of Part XXXII is the obvious synthesis and is largely unexplored at whole-cell scale: a mechanistic skeleton for the processes where structure is known and conservation matters, with learned components for the processes where it is not — chromatin state to transcription rate being the obvious candidate, since it is the layer with the most data and the least mechanism. The identifiability analysis of Ch. 276 would then apply to the learned components, and the model hierarchy of Ch. 283 to the whole.

## What would have to be true

For a eukaryotic whole-cell model to be worth building:

1. **Per-compartment absolute quantification** of the proteome and metabolome, in at least two conditions, with compartment volumes measured in the same cells.
2. **Transport kinetics** for the major carriers across each membrane, or a defensible method for inferring them with stated uncertainty.
3. **A mechanistic or well-constrained statistical map** from chromatin state to transcription rate, which currently does not exist.
4. **A composition framework that handles structural change** — organelle fusion and fission, envelope breakdown, cytoskeletal reorganization — as first-class events rather than as parameter changes (Ch. 281).
5. **Selective spatial resolution** with a principled criterion for which processes get it, and a matched well-mixed control for each claim that resolution mattered.
6. **A parameter provenance discipline** from the start (Ch. 278), because retrofitting it to a model of this size is not feasible.
7. **A reduction and dynamical-analysis programme planned alongside construction**, not deferred — the deferral being precisely what Ch. 283 identifies as the bacterial models' unmet obligation.

Items 1 through 3 are measurement programmes, not modelling decisions, and they are the binding constraint. The honest assessment is that eukaryotic whole-cell simulation is limited by data rather than by method or hardware, and that the intervening years are better spent on compartment-resolved measurement and on the model hierarchies that would make such a model interpretable than on attempting the integration now.
