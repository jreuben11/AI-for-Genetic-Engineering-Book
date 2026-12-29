# Chapter 575 - Multiscale Embryo Simulation

- [What published embryo simulations compute](#what-published-embryo-simulations-compute)
- [Choosing the formalism by the question](#choosing-the-formalism-by-the-question)
- [Boundary and initial conditions from imaging](#boundary-and-initial-conditions-from-imaging)
- [Coupling regulation, signal and mechanics](#coupling-regulation-signal-and-mechanics)
- [Time-step coupling can create a pattern](#time-step-coupling-can-create-a-pattern)
- [Numerical stability and cell events](#numerical-stability-and-cell-events)
- [Cost and where tractability ends](#cost-and-where-tractability-ends)
- [Hybrid and adaptive resolution](#hybrid-and-adaptive-resolution)
- [Making the simulation answerable](#making-the-simulation-answerable)

A whole-embryo simulation differs from a tissue simulation in four ways. The boundary is the embryo's own envelope, so forces and tissue displaced in one place return in another. The cell number changes by orders of magnitude within one run. The initial condition is a particular anatomy, not a generic sheet or spheroid. And the output can be checked against a complete record of the same object, because small embryos can be imaged and segmented in full (Ch. 564, 565). Agent-based formalisms, their simulators and their scaling are treated in Ch. 285, 286 and 287; the physics of the forces in Ch. 573; the regulatory networks in Ch. 571.

No published simulation computes gene regulation, signalling, cell mechanics and growth for an entire animal embryo from cleavage through organ formation. The studies below each compute part of that list and take the rest from measurement, which is what makes them tractable and is also the first thing to read off when judging one.

## What published embryo simulations compute

| Study | Embryo and span | Units | Computed | Supplied from data or by rule |
| --- | --- | --- | --- | --- |
| Miao et al., arXiv:2105.05795 | *C. elegans*, 4 to 330 cells | one particle per cell | positions under repulsion, attraction and shell confinement | division order, asymmetric volume ratios, shell size; division axes by rule |
| Kuang et al., npj Systems Biology and Applications, 2023, PMC9938209 | *C. elegans*, 1 to 102 cells | one 3D phase field per cell | cell shape, contacts, positions | division programme from the observed lineage |
| Thiels et al., bioRxiv, 2026, 10.64898/2026.03.30.715391 | *C. elegans*, ingression of two endodermal precursors | triangulated deformable cells in a rigid shell | shapes and ingression under apical tension | cell geometry and cortical protein distributions from segmented recordings |
| Delile et al., Nature Communications, 2017, PMC5264012 | zebrafish, 3.7 to 5.3 hours after fertilization, 1,548 to 3,095 deep cells | one particle per cell, plus yolk and enveloping-layer particles | gene network, ligand diffusion, polarization, protrusive force, spreading | yolk and enveloping layer as custom passive bodies |
| Fierling et al., Nature Communications, 2022, PMC9187723 | *Drosophila*, ventral furrow | elastic surface with no cells | furrow formation and propagation | embryo shape, enclosed volume, contractile region |
| Guignard et al., Science, 2020 (preprint 10.1101/238741) | ascidian, 64-cell stage to early gastrula for the fitted model | measured cells and contact areas | inductive signalling state of each cell | the whole geometry over time |

Two patterns hold across the rows. Where cell shape is resolved, the count is low; where the count is high, each cell is a point or absent. And only MecaGen, the simulator of Delile and colleagues, runs a regulatory network, a diffusible ligand and mechanics together across an embryo, for an episode of about an hour and a half.

"Virtual embryo" is also used for something else. Xian et al. (bioRxiv, 2026, 10.64898/2026.12.18.775063) register live recordings of many mouse embryos into one reference from E5.5 to E8.5 carrying six transcription factor reporters. They describe it as an observational construct whose lineage forest is a set of inferred correspondences and not a validated prediction of any cell's fate. It is a canonical embryo in the sense of Ch. 568: a target for a simulation, with no dynamics that could be perturbed.

## Choosing the formalism by the question

The choice among particle, vertex, deformable-cell, phase-field and continuum descriptions (Ch. 285) is usually framed as accuracy against cost. At embryo scale it is better framed as which observable has to be an output.

- **Cell positions and neighbour order.** Particles suffice. Miao and colleagues found that isotropic attraction and repulsion inside an ellipsoidal shell produce spontaneous internalization of cells as division proceeds.
- **Contact areas.** These need resolved shapes. In the ascidian embryo a model in which any touching neighbour induces explained 4 of 14 known differential inductions, whereas one in which signal scales with contact area identified an inducer for all known events while over-predicting differential induction in 12 of 56 symmetric divisions (Guignard et al., preprint 10.1101/238741). A particle model has no contact area to offer that calculation.
- **Epithelial packing and extrusion.** A vertex or deformable-cell mesh is required (Ch. 573).
- **Global folds and flows.** A continuum surface may be enough. The cell-free elastic shell of Fierling and colleagues forms a ventral furrow that deepens first in the middle and propagates to the poles, as the embryo does, which shows that surface stress on the right geometry is sufficient in that model. It does not show that lateral and basal forces are absent in the animal.

A coarse formalism that omits the disputed quantity cannot adjudicate it. Conversely, a fine formalism spends its budget on degrees of freedom that no measurement constrains.

## Boundary and initial conditions from imaging

An embryo supplies three kinds of condition, each with its own error.

**The envelope.** Eggshell, vitelline membrane, yolk and enveloping layer do mechanical work. They confine, resist and transmit. In the *C. elegans* particle model the semi-axes of 27, 18 and 18 µm come from measurements on 17 embryos, and the authors note that mounting compresses the imaged embryo, so the measured shell is not the shell of an undisturbed one.

**The initial configuration.** A segmented first frame gives positions and shapes, not stresses. Starting a mechanical model from an imaged geometry with rest lengths copied from that geometry declares the embryo to be stress-free at that moment, which it generally is not. The alternatives are to infer relative tensions from junction angles (Ch. 573), or to let the model relax and accept that the relaxed state no longer matches the image. Either choice should be reported, because the first minutes of simulated movement are otherwise partly the release of an initialization error.

**Programmes imposed over time.** Division order, division orientation and differentiation events are commonly read from a lineage and imposed. Each one imposed removes a prediction. When the division sequence comes from the embryo, the correct cell number at every stage is not a result.

The same caution applies to agreement in timing. Miao and colleagues report first internalization at the 46-cell stage with parameters tuned to embryo structures between 4 and 51 cells, and compare it with ingression that begins at 26 to 28 cells and ends at 44. They also ran five further settings that changed attraction, division asymmetry, orientation and sequence; internalization occurred in all six, at stages from 44 to 87 cells. The robust finding is that crowding in a shell favours an inner layer. The numerical match in timing carries less weight, because the settings that remove the biology still land within a factor of two.

## Coupling regulation, signal and mechanics

Three processes exchange state in a coupled embryo model, and each has a characteristic time.

$$
\tau_{\mathrm{mech}} \sim \frac{\gamma}{k}, \qquad
\tau_{\mathrm{sig}} \sim \frac{1}{\mu}\ \text{or}\ \frac{L^2}{D}, \qquad
\tau_{\mathrm{reg}} \sim \frac{1}{\delta},
$$

where $\gamma$ is friction, $k$ junction stiffness, $\mu$ ligand clearance, $L$ the distance to be signalled across, $D$ the diffusion coefficient and $\delta$ the decay rate of the regulatory protein. Growth and division add a fourth, the cell cycle.

**Eliminating the fast process.** If one time is much shorter than the rest, the corresponding equation can be replaced by its steady state. Steady diffusion is the usual case: jax-morph, for example, solves for steady concentrations on the cell graph at every division (Deshpande et al., arXiv:2407.06295). The approximation is local and has to be rechecked at embryo scale. With $D = 10\ \mu\mathrm{m}^2/\mathrm{s}$, diffusion across 200 µm takes of order $L^2/D = 4000$ s, or 67 minutes, which is longer than a zebrafish segmentation cycle. For a gradient with uniform clearance the time to approach steady state at distance $x$ grows as $(1 + x/\lambda)/2\mu$, with $\lambda$ the decay length (Berezhkovskii et al., Biophysical Journal, 2010), so a gradient that is steady beside its source may still be rising where the decision is taken.

**Exchanging state.** The remaining processes are normally advanced in separate modules that swap state at intervals. The splitting error this introduces is governed by the interval between exchanges and not by the step inside any module (Ch. 267 covers operator splitting in general). Every module can be converged while the coupled answer is wrong.

**Checking that the submodels fit.** Hester et al. (PLoS Computational Biology, 2011, PMC3188485) assembled published submodels of the segmentation clock, the signalling wavefront, determination and adhesion into one cell-based simulation of chick somite formation. They report that existing submodels contained inconsistencies that prevented integration and that others were missing, and had to supply a clock readout of their own. The assembly was informative before any simulation was run: a set of models that each explain one scale need not agree at their interfaces.

## Time-step coupling can create a pattern

In Hester and colleagues' simulation one Monte Carlo step of the cell lattice stands for 0.015 minutes, and the period of the clock was varied by changing how many clock iterations were run per lattice step. That is a legitimate control when deliberate. It also shows that the exchange schedule is a biological parameter in all but name.

The following program isolates the effect. An axis elongates at 0.4 cells per minute. Cells within 40 cells of the tail receive a signal and run a limit-cycle oscillator with a 30-minute period; when a cell leaves the signal its state collapses to on or off. The clock is always integrated at 0.05 minutes. Only the interval at which growth and signal are updated changes. The parameters are illustrative.

```python
import numpy as np

PERIOD, SPEED = 30.0, 0.4        # clock period (min); axis growth (cells per min)
T, PSM = 600, 40                 # simulated time (min); length of the signalling zone (cells)

def clock_step(z, exposed, dt=0.05):
    """Signal on: limit-cycle oscillator. Signal off: bistable switch on Re(z)."""
    w = 2 * np.pi / PERIOD
    osc = z * (1 + 1j * w - np.abs(z)**2)
    x = z.real
    return z + dt * np.where(exposed, osc, 0.5 * (x - x**3) - 1j * z.imag)

def embryo(H):
    """Growth and signal are advanced every H minutes, the clock every 0.05 min."""
    z = np.full(PSM, 1 + 0j)
    for k in range(int(T / H)):
        grown = round(SPEED * H * (k + 1)) - round(SPEED * H * k)
        z = np.r_[z, np.full(grown, z[-1])]            # new cells inherit the tail state
        exposed = np.arange(len(z)) >= len(z) - PSM    # signal reaches PSM cells from the tail
        for _ in range(round(H / 0.05)):
            z = clock_step(z, exposed)
    on = z.real[:int(SPEED * T)] > 0                   # cells that have left the signal
    edges = np.flatnonzero(np.diff(on.astype(int)) == 1)
    return len(edges), (np.median(np.diff(edges)) if len(edges) > 2 else np.nan)

print("expected:", int(T / PERIOD), "segments of", SPEED * PERIOD, "cells")
for H in (2.5, 5, 10, 15, 20, 25, 30, 40):
    n, size = embryo(H)
    print(f"update every {H:4} min: {n:2d} segments, median length {size:4.0f} cells")
```

The output is:

```text
expected: 20 segments of 12.0 cells
update every  2.5 min: 20 segments, median length   12 cells
update every    5 min: 20 segments, median length   12 cells
update every   10 min: 19 segments, median length   12 cells
update every   15 min: 19 segments, median length   12 cells
update every   20 min:  9 segments, median length   24 cells
update every   25 min:  4 segments, median length   60 cells
update every   30 min:  0 segments, median length  nan cells
update every   40 min:  4 segments, median length   48 cells
```

Up to an interval of 15 minutes the segment length is right, and the count differs from 20 only by the incomplete segment at the end of the run. At 20 minutes the embryo has half the segments at twice the length. At 30 minutes it has none, because every batch of cells leaves the signal at the same clock phase. This is aliasing: sampling a cycle of period $P$ every $H$ gives an apparent period $1/|1/H - 1/P|$, which is 60 minutes at $H = 20$, 150 at $H = 25$ and 120 at $H = 40$, and multiplying by the growth rate reproduces the segment lengths of 24, 60 and 48 cells.

Three lessons transfer to larger models.

- The wrong answers look like phenotypes. Regular segments of double length would be read as biology.
- Agreement between two runs is not convergence. Intervals of 25 and 40 minutes both give four segments. Convergence needs a sequence of halvings that settles, as 10, 5 and 2.5 do for segment length.
- The error follows the fastest cycle that crosses an interface, whichever module contains it. A mechanical solver exchanging state with a pulsatile actomyosin network has the same exposure as one coupled to a segmentation clock.

## Numerical stability and cell events

Explicit schemes have a step limit in each module: about $h^2/6D$ for three-dimensional diffusion on a grid of spacing $h$, and of order $\gamma/k$ for overdamped mechanics. In a multiscale embryo the smallest of these can control the entire run. Kuang and colleagues identified the stability restriction on the time step as the barrier to accelerating their phase-field code after coarsening the grid had helped only slightly. A stabilized semi-implicit scheme that permits longer steps supplied much of the gain in their MorphoSim framework.

Refinement does not cure every problem, because cells are discrete.

- **Division and death change the state dimension.** The state jumps at each event, so an adaptive integrator must stop there, and a formal order of accuracy applies only between events.
- **Daughter placement injects energy.** Two overlapping daughters repel, and the size of the kick depends on the initial separation. Miao and colleagues place daughters at 1.16 mother radii, a ratio taken from segmented embryos, and wait for motion to subside before the next division group. That gives a sequence of equilibria, valid only if relaxation is faster than the cell cycle.
- **Neighbour exchange uses a threshold length.** The threshold sets the yield behaviour of the tissue as well as its resolution (Ch. 573).
- **Small cells can disappear.** Kuang and colleagues modified the volume constraint in part to prevent phase fields from vanishing.
- **Stochastic timing hides splitting error.** Reruns differ through random division order, so a convergence study has to hold the event sequence fixed, or compare distributions over enough replicates to resolve the difference.

## Cost and where tractability ends

Published timings give fixed points. They were measured on different hardware and different problems, and are not a ranking.

| Resolution per cell | Reported run | Source |
| --- | --- | --- |
| Phase field on a 3D grid | equilibrating the 100-cell stage: 93.8 min on a Tesla P100, 706 min on CPU; 50-cell stage 29.8 min on the same GPU | Kuang et al., PMC9938209 |
| Triangulated surface, 121 nodes on average | growth from one cell to 125,000 in one day on eight CPU cores; cost scaling as $N^{4/3}$ | Runser et al., Nature Computational Science, 2024, PMC11052725 |
| Finely resolved active surface | 4 cells in one day, in the comparison run by the same authors | Runser et al., PMC11052725 |
| Coarser particle-mesh cells (CellSim3D) | 75,000 cells in one day, same comparison | Runser et al., PMC11052725 |
| Subcellular elements, about 14 per cell | 435,661 cells on 8 GPUs | Moisseyev et al., arXiv:2608.25890 |

The reach of these numbers follows from embryo size. A *Drosophila* embryo recorded at gastrulation by Stern et al. (Current Biology, 2022, PMC9221752) started with 6,085 blastoderm cells. Extrapolating the $N^{4/3}$ law from the 125,000-cell run gives about 25 minutes for that count and 16 days for $10^6$ cells on the same processor. This is arithmetic on a growth benchmark with no regulatory network and no signalling field, so a coupled model costs more. The gastrulating fly at full cell-shape resolution is therefore within reach on cell number, while an organ-stage mammalian embryo is not without partitioning across many devices (Ch. 287).

One run is rarely the unit of work. Calibrating a stochastic model takes $10^3$ to $10^5$ runs (Ch. 583), so the affordable size for an inferred model is set by a run of minutes, not of days. A simulation that fits in the budget once can be shown. It cannot be fitted, tested for sensitivity, or compared against an alternative.

Happel and Voigt (arXiv:2506.19475) locate a second limit. Their model resolves each cell as a phase field on a surface whose bending stiffness depends on local cell topology, and they stop at 92 cells. They name the numerics, specifically the effort of resolving surface geometry accurately enough for a stable scheme, as the largest obstacle to simulating gastrulation. For models with two-way feedback between cell arrangement and embryo shape, stability runs out before cell count does.

## Hybrid and adaptive resolution

Three strategies extend the range.

**Resolve locally, coarsen elsewhere.** Thiels and colleagues follow two ingressing cells and their neighbours in detail inside a simplified embryo. The boundary between fine and coarse must transmit force correctly, and their own discrepancy shows the difficulty. The simulation reproduces ingression but not the embryo-wide rotational flow seen in recordings, which they attribute to overdamped cell contacts dissipating force too close to its source. A model can be right at the site of interest and wrong about how that site moves the rest of the embryo.

**Change formalism over developmental time.** Few large cells with distinctive shapes early, many small cells in sheets later, continuum fields later still. Each switch needs a map between state descriptions, and what the map discards, usually cell identity and stress history, is unavailable afterwards.

**Replace the expensive module with a surrogate.** A learned approximation can stand in for a diffusion solve or a mechanical relaxation. What it may be trusted for is the subject of Ch. 576.

## Making the simulation answerable

Differentiable simulators add a way of working backwards. Jax-morph propagates gradients through mechanics, diffusion and an intracellular network, and uses a score-function estimator for the random choice of dividing cell. The published examples are clusters of 60 to 200 cells, with one trained branching rule run on to 630, optimized towards targets such as elongation or a V-shaped mask. They show that local rules producing a chosen form can be found. They do not show that an embryo uses them, and several rule sets can meet one target (Ch. 585).

The MecaGen study shows the same issue in a model fitted to imaging. The authors scored simulated zebrafish epiboly with three shape curves, normalized yolk height, margin height and margin diameter, against live recordings, and scanned protrusive force against polarization noise. The best fits lie along a curved valley: more force with more noise scores as well as less of both. The shape data constrain a combination of the two and neither one alone. Tracks of single cells, which separate directed force from noise, would be the measurement that breaks the tie.

A reader can place any embryo simulation with six questions.

1. Which processes are computed, and which are imposed from the same recording used for comparison?
2. What stress state was assumed at the start?
3. Was the interval between modules varied, and did the result settle over successive halvings?
4. How many runs could be afforded, and does the paper report a parameter region or a single setting?
5. Which feature of the embryo does the model fail to reproduce? A study that lists none has usually not compared enough.
6. Was a perturbation predicted that was not used in tuning (Ch. 577)?
