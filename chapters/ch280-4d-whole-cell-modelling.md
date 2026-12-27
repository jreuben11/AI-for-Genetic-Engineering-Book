# Chapter 280 - 4D Whole-Cell Modelling

- [The spatially resolved minimal cell](#the-spatially-resolved-minimal-cell)
- [The minimal autotroph](#the-minimal-autotroph)
  - [The numbers](#the-numbers)
  - [The architecture](#the-architecture)
  - [The result](#the-result)
- [What 4D buys and what it costs](#what-4d-buys-and-what-it-costs)
- [The requirements this sets](#the-requirements-this-sets)

The models of Ch. 277 and Ch. 279 are well-mixed: a molecule is a count, not a position. A cell is roughly a micron across, diffusion takes milliseconds to cross it, and mRNA copy numbers are often of order one — so where a molecule is determines what it can react with. Spatially resolved whole-cell modelling trades genome coverage for physical geometry, and two models now demonstrate what that buys.

## The spatially resolved minimal cell

JCVI-syn3A is a synthetic minimal bacterium with fewer than 500 genes, chosen for the same reason *M. genitalium* was: it is the smallest complete system available. Its whole-cell model simulates the **complete 105-minute cell cycle in three spatial dimensions plus time** (*Cell* 2026, doi:10.1016/j.cell.2026.02.009), covering expression of all its genes, the kinetics of the entire metabolic network, ribosome biogenesis, DNA replication and chromosome dynamics, and growth through to division.

The simulated cycle averaged within two minutes of the measured cell cycle — a figure that is validation of the integrated timing rather than of any component, since no single process was tuned to produce it. Compute was six days of wall clock on two GPUs of the NSF/Illinois/NCSA Delta system, with one GPU dedicated to DNA replication and the other to all remaining cellular dynamics.

The model class extends in several directions: assembly of the macromolecular complexes that support expression, metabolism and chromosome handling has been modelled within the same framework (bioRxiv 2025.07.02.662439), virtual viruses have been constructed inside the spatial minimal cell to link gene expression and genome replication to particle formation (bioRxiv 2026.09.22.753465), and the model has been used to explain why *syn3A*'s nucleoid is expanded and its ribosomes distributed differently from other bacteria (bioRxiv 2025.08.16.670686) — the last being an emergent structural prediction rather than an input.

## The minimal autotroph

The second instance extends the programme to a photosynthetic organism, where the uncertain biology is regulation across a light–dark cycle rather than growth. Johnson, Chan, Rozum and colleagues (PNNL and UIUC, bioRxiv 2026.01.21.700212) built the first 4D whole-cell model of a photoautotroph: the marine picocyanobacterium *Prochlorococcus marinus* MED4, the smallest known free-living photosynthetic autotroph at 0.6–0.7 µm diameter, 1.66 Mbp genome, roughly 1,700 genes.

### The numbers

| Quantity | Value |
|---|---|
| Spatial resolution | 20 nm |
| Time step | 8 µs |
| Lattice | 64 × 64 × 64 voxels; cell as a 32 × 28 × 28-voxel ellipsoid (720 × 560 × 560 nm) |
| Geometry source | Cryo-ET reconstructed at 10 nm |
| Spatially resolved genes | 15, plus RNAP–genome binding across the whole genome |
| Metabolic layer | 994 reactions, 802 metabolites, 595 metabolic genes |
| Simulated duration | 2 hours, four light conditions, 3 RDME replicates each |
| Non-spatial baseline | 100 well-mixed CME replicates per condition |
| Compute | ~80 hours wall clock per spatial replicate on an NVIDIA A100 |
| Write-out | 1 s |

The two resolutions are coupled choices and the paper states the reasoning. The 20 nm voxel was selected as coarse as possible for efficiency while still distinguishing the cell wall from the thylakoid — the geometry sets the resolution floor. The 8 µs step was then set so that the root-mean-square displacement of the fastest diffusing tracked object within one step stays below the voxel width, which is the stability condition for the reaction–diffusion master equation discretization (Ch. 250, Ch. 282). Resolution and time step are not independent knobs.

### The architecture

Lattice Microbes 2.4 runs the RDME on GPU: the volume is divided into cubic voxels, each assigned a site type (cytosol, extracellular, thylakoid, carboxysome); large structures — ribosomes, carboxysomes, DNA — are represented as voxels or voxel groups, while proteins and transcripts are particles that diffuse stochastically between voxels and react within them.

The metabolic layer is a genome-scale model evaluated by flux balance analysis in CobraPy at 1-second intervals, with **enzyme usage constraints derived in real time from the spatial simulation** — so spatially resolved protein abundance and post-translational modification state feed directly into metabolic capacity. Optimization is multi-step, prioritizing a maintenance reaction, then biomass accumulation, then glycogen storage, followed by a parsimonious pass (Ch. 264). RuBisCO in the carboxysome is capped at 4.7 mmol gDW⁻¹ h⁻¹ in light; glycogen consumption is capped at 0.3 mmol gDW⁻¹ h⁻¹ in dark.

The parameterization chain is worth recording as a template, because every link is a separate tool: cryo-ET segmentation (MemBrain-seg, ColabSeg, ChimeraX, crYOLO for ribosome picking) to geometry; Brownian dynamics in `btree_chromo` for DNA packing; HYDROPRO for structure-based diffusion estimates; Markov binding models for genetic-information-processing rates; literature and DLKcat for enzyme parameters; and the authors' own time-series proteomics and transcriptomics for initial conditions.

Gene selection for spatial resolution was explicit and restrictive: enzymes from the connected component spanning photosynthesis, carbon fixation and glycolysis, filtered to those diffusing slower than 100 µm² s⁻¹ in water, with turnover numbers below 500 s⁻¹ and estimated protein counts below 2,000 — that is, the ones where spatial effects and low copy number can matter. Six regulatory genes were added: *ntcA*, *phoR* and *rer4* for nitrogen, phosphate and light usage; *trxB* as a redox indicator; *rpaA*, the master circadian regulator; and *fusA* as an RpaA target, included because RpaA's circadian state is set by its phosphorylation rather than its abundance and therefore cannot be read from a count.

### The result

The biology under test is the "dark complex", a regulatory node in the Calvin–Benson cycle. Under oxidizing (dark) conditions, oxidized CP12 binds phosphoribulokinase and glyceraldehyde-3-phosphate dehydrogenase into the enzymatically inactive megacomplex Gap₈CP12₄Prk₄, shutting the cycle down; under reducing (light) conditions CP12 becomes disordered, the complex dissociates, and active Prk₂ and Gap₄ are released.

Four light scenarios were simulated: Dark-to-Light and Light-to-Dark (the normal dawn and dusk transitions) and Dark-to-Dark and Light-to-Light (circadian disruptions), each over two hours, with matched time-series omics for validation. Agreement with measurement was $R^2 > 0.8$ on absolute protein counts at two hours and $R^2 = 0.73$ on the change in protein counts over those two hours.

The finding that required the spatial model is the comparison against the **equivalently parameterized well-mixed stochastic model**. Noisy diffusion of RNA polymerase to individual promoter regions *amplifies* transcriptional noise relative to the well-mixed case — so adding space makes the transcriptional layer noisier, not smoother. But that noise is then buffered at the level of active enzyme abundance, PTM-mediated complex formation and the metabolic fluxes those enzymes constrain: transcript counts fluctuate greatly while proteoform counts and fluxes remain comparable between the two models. The authors describe this as spatiotemporal canalization — post-translational regulation stabilizing phenotype against spatially generated transcriptional noise.

That is a well-posed emergent claim of the kind Ch. 277 identified as the programme's justification. It is made possible precisely by having a matched non-spatial control, and it would be unavailable from either model alone.

## What 4D buys and what it costs

**Buys.** Low-copy-number effects located in space rather than averaged; compartmentalization as a physical consequence of geometry rather than a modelled compartment; emergent structural predictions (nucleoid extent, ribosome distribution); the ability to ask whether spatial organization matters, by comparison with a matched well-mixed model.

**Costs.** Genome coverage: 15 spatially resolved genes out of ~1,700, with the rest at the FBA layer. Simulated duration: two hours for the autotroph, one cell cycle for *syn3A* — against eight generations for the well-mixed colony model of Ch. 279. Compute: ~80 GPU-hours per replicate, six GPU-days per cell cycle. And replicate count: three, which bounds every statistical statement.

**The design rule that follows.** Spatial resolution is worth its cost for the processes where position changes the outcome — polymerase finding a promoter, an enzyme finding its substrate in a compartment, a complex assembling — and not for the rest. Both models make exactly that trade explicitly, resolving a selected subnetwork in space and leaving the remainder well-mixed, and that hybrid is the current state of the art rather than a compromise awaiting more compute.

## The requirements this sets

For a spatially resolved whole-cell model to be constructible, an organism needs: a complete and curated annotation; cryo-ET at a resolution finer than the intended voxel; absolute proteomics and transcriptomics with time resolution matching the perturbation; a genome-scale metabolic model; and diffusion estimates for the tracked species. The autotroph work describes this as organism-agnostic requirements, and the list is short enough to be actionable and long enough to explain why only three organisms have been attempted.
