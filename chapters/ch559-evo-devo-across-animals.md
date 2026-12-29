# Chapter 559 - Evo-Devo Across Animals

- [Development as the generator of form](#development-as-the-generator-of-form)
- [The conserved toolkit and the hourglass](#the-conserved-toolkit-and-the-hourglass)
- [Axial patterning and segmentation](#axial-patterning-and-segmentation)
  - [The clock and the wavefront](#the-clock-and-the-wavefront)
- [Gene regulatory network evolution](#gene-regulatory-network-evolution)
  - [Where in the network change accumulates](#where-in-the-network-change-accumulates)
  - [Inferring divergence from single-cell data](#inferring-divergence-from-single-cell-data)
- [Heterochrony and developmental tempo](#heterochrony-and-developmental-tempo)
- [Comparing developmental trajectories quantitatively](#comparing-developmental-trajectories-quantitatively)
- [Implications for engineering form](#implications-for-engineering-form)

Evolutionary developmental biology asks how changes in development produce changes in form. Its central finding is that the genetic toolkit of animal development is largely shared across phyla, so morphological diversity arises mostly from changes in when, where and how much toolkit genes are deployed rather than from new genes. For an engineering programme this is the enabling result and the limiting one at once: the levers are conserved and therefore portable between species, and they are embedded in networks whose outputs are buffered, coupled and timing-dependent in ways that make a single intervention's morphological consequence hard to predict.

## Development as the generator of form

Three mechanisms generate morphological difference, and distinguishing them is the discipline's main empirical task.

**Change in a regulatory input.** A gene's expression domain shifts in space or time because an enhancer has gained or lost a binding site. The protein is unchanged, so pleiotropic cost is low, which is the standard argument for why regulatory change dominates morphological evolution.

**Change in a protein.** A transcription factor's DNA-binding specificity, a signalling ligand's affinity or an enzyme's activity changes. These are rarer in morphological evolution precisely because the protein acts in every context where it is expressed.

**Change in initial conditions.** Developmental processes are coupled in space and time, so altering the state a process starts from can produce morphological difference without modifying the process itself. This is a distinct route to diversity from modifying a developmental mechanism, and it accounts for cases where a derived form arises with no detectable change in the patterning network (bioRxiv preprint 10.64898/2026.04.01.715779).

Morphogenesis simulation — the mechanics and reaction-diffusion dynamics by which patterned gene expression becomes tissue shape — is developed elsewhere (Ch. 288), as is shape quantification (Track I). This chapter covers the comparative and evolutionary side: what differs between species and how that difference is measured.

## The conserved toolkit and the hourglass

Homeobox genes, the major signalling pathways — Wnt, Hedgehog, Notch, TGF-β, FGF, JAK-STAT, nuclear receptors — and the core differentiation factors for muscle, neuron, blood and gut are shared across bilaterians, with much of the complement present in cnidarians and some in sponges. The same genes pattern a fly leg and a mouse limb, an insect eye and a vertebrate eye.

Against that background, the *developmental hourglass* describes how similarity varies across developmental time: embryos of different species within a phylum are most similar at a mid-embryonic phylotypic stage, and more divergent both earlier and later. The model was built from morphological comparison and from transcriptome-age indices, and it has now been recovered from single-cell data without reference to anatomy or cell-type labels. Matching mouse and rabbit gastrulation atlases at the level of cell neighbourhoods located a bottleneck of molecular similarity connecting rabbit gestational day 8 to mouse embryonic day 7.75 — at the onset of organogenesis, immediately before cells commit to downstream lineages (Jacques, Göttgens and Marioni, bioRxiv preprint 10.64898/2026.02.18.706600).

The explanation that analysis supports is specific: the bottleneck coincides with the formation of the germ layers through epithelial-to-mesenchymal transition, and the transcription-factor programmes conserved across mouse, rabbit and macaque in matched cell states are dominated by EMT regulators. Extra-embryonic tissues, by contrast, are identifiable across species but transcriptionally more distinct than embryo-proper tissues — which is consistent with the hourglass, since extra-embryonic structures vary most between mammals.

## Axial patterning and segmentation

The anteroposterior axis of bilaterians is patterned by Hox genes, which in many lineages are arranged in clusters whose genomic order corresponds to their expression order along the axis. Spatial collinearity, and temporal collinearity where it occurs, tie expression to cluster architecture, which is why cluster disruption has morphological consequences out of proportion to the sequence change involved. Hox cluster organization itself varies: intact in vertebrates and amphioxus, split in *Drosophila*, dispersed in some nematodes and tunicates, duplicated with the vertebrate whole-genome duplications.

Segmentation arose independently in annelids, arthropods and chordates, and the mechanisms differ. Long-germ insects pattern all segments nearly simultaneously through a gap-and-pair-rule cascade; short-germ insects and vertebrates add segments sequentially from a posterior growth zone. Where the mechanism is sequential, a clock is involved.

### The clock and the wavefront

Vertebrate somitogenesis is produced by a molecular oscillator in the presomitic mesoderm interacting with a posteriorly regressing determination front set by opposing FGF/Wnt and retinoic acid gradients. Each oscillation cycle translates into one somite boundary, so the clock period sets segment number for a given axis elongation rate. The oscillator is a delayed negative-feedback loop on Notch pathway genes, and its period differs between species in a way that tracks overall developmental tempo.

```python
import jax
import jax.numpy as jnp
from functools import partial


@partial(jax.jit, static_argnames=("n_cells", "n_steps"))
def clock_and_wavefront(params, n_cells: int, n_steps: int, dt=0.5):
    """Delayed negative-feedback oscillator plus a regressing wavefront.

    State per cell: her/hes mRNA m and protein p. Repression is by delayed
    protein, which is what makes a single negative loop oscillate at all - an
    instantaneous loop reaches a stable fixed point instead. Oscillation period
    is set mainly by the delay, which is why intron length and transcript
    processing time are candidate species-level period determinants.

    params: dict with
      tau_steps  transcriptional + translational delay, in integration steps
      k_m, k_p   synthesis rates (1/min)
      d_m, d_p   degradation rates (1/min)
      p0, n      repression threshold and Hill coefficient
      v_front    wavefront regression speed, cells per minute
      coupling   Notch-mediated coupling strength to immediate neighbours
    Returns (m_history, somite_boundaries): boundaries are cell indices frozen
    as the wavefront passes a cell while its clock phase is in the rising half.
    """
    tau = params["tau_steps"]
    m = jnp.full(n_cells, 0.5)
    p = jnp.full(n_cells, 0.5)
    hist_p = jnp.full((tau, n_cells), 0.5)
    determined = jnp.zeros(n_cells, dtype=bool)

    def step(carry, i):
        m, p, hist_p, determined = carry
        p_delayed = hist_p[0]
        # Notch coupling synchronizes neighbours; without it, independent
        # oscillators desynchronize and boundaries become ragged.
        p_neigh = 0.5 * (jnp.roll(p_delayed, 1) + jnp.roll(p_delayed, -1))
        p_eff = (1.0 - params["coupling"]) * p_delayed + params["coupling"] * p_neigh
        repression = 1.0 / (1.0 + (p_eff / params["p0"]) ** params["n"])
        # Cells posterior to the front oscillate; determined cells freeze.
        front = i * dt * params["v_front"]
        posterior = jnp.arange(n_cells) > front
        dm = (params["k_m"] * repression - params["d_m"] * m) * posterior
        dp = (params["k_p"] * m - params["d_p"] * p) * posterior
        m = m + dt * dm
        p = p + dt * dp
        newly_determined = (~posterior) & (~determined)
        determined = determined | newly_determined
        hist_p = jnp.concatenate([hist_p[1:], p[None, :]], axis=0)
        return (m, p, hist_p, determined), (m, newly_determined & (m > 0.5))

    _, (m_hist, boundary) = jax.lax.scan(
        step, (m, p, hist_p, determined), jnp.arange(n_steps))
    return m_hist, boundary.any(axis=0)
```

Two results constrain how period differences should be interpreted. Across mammals, the rate at which matched cell types progress through differentiation differs intrinsically and is retained by cells cultured under identical conditions, so tempo is substantially cell-autonomous (Lázaro et al., *Cell Stem Cell* 2023). But it is not wholly so: cross-species axial trunk organoids show non-cell-autonomous regulation of developmental timing, meaning the tissue environment also sets the rate (bioRxiv preprint 10.64898/2026.11.30.770183). In ectotherms, temperature changes tempo directly, and the finding that morphogen patterning remains correct under that change implicates reaction-dominated rather than diffusion-dominated patterning, because reaction rates and tempo scale together while diffusion does not (bioRxiv preprint 10.64898/2026.10.06.757014). Robustness of the clock itself is an active target: connexin-43-mediated coupling has been linked to segmentation clock robustness through neuromesodermal progenitor state (bioRxiv preprint 10.64898/2026.08.27.747369), and species-specific Wnt requirements shape somite morphogenesis in stem-cell-based mammalian embryo models (bioRxiv preprint 10.64898/2026.11.03.763751).

## Gene regulatory network evolution

### Where in the network change accumulates

Developmental networks are not uniformly evolvable. The classical partition distinguishes *kernels* — small, highly recursive subcircuits that specify a body part's identity, whose perturbation is catastrophic and which are consequently conserved over hundreds of millions of years — from *plug-ins* and *differentiation gene batteries*, the peripheral modules that are redeployed, duplicated and modified freely. The prediction is that morphological novelty arises in the periphery and that body-plan conservation reflects kernel rigidity.

Against this, enhancer sequences themselves turn over rapidly. Orthologous enhancers frequently lack recognizable sequence similarity while driving equivalent expression, through compensatory gain and loss of binding sites — so conservation of output does not imply conservation of sequence, and alignment-based enhancer identification systematically misses functional orthologs in distant species. This is why cross-species transfer of a regulatory element is unreliable even between species whose coding genes are near-identical, and it is the practical obstacle to extending cell-type-specific genetic tools to new species (Ch. 557).

Two further mechanisms deserve naming because they are the usual explanation when a strong genotype change produces a weak phenotype change. *Buffering* distributes a perturbation's effect across redundant inputs, so network output is robust to loss of one. *Developmental system drift* lets the mechanism producing a conserved structure change while the structure does not, with the result that homologous structures in related species can depend on different genes — directly observable in allele-resolved hybrid embryos, where the fate of each parent's regulatory variants can be followed through embryonic lineages (bioRxiv preprint 10.64898/2026.09.11.750430).

### Inferring divergence from single-cell data

Network divergence is now measured by inferring regulatory networks per species at single-cell resolution and comparing them. Applied to limb development across species, this approach identifies morphoregulatory divergence together with multilayered buffering, which is the combination the kernel-and-periphery model predicts (bioRxiv preprint 10.64898/2026.11.07.765081). Comparative single-cell transcriptomics has similarly linked expression divergence to genital morphogenesis across *Drosophila* species (bioRxiv preprint 10.64898/2026.10.18.760012), and whole-embryo atlases of *Astyanax mexicanus*, with its surface and cave forms, provide a developmental-microevolution comparison within one species (bioRxiv preprint 10.64898/2026.10.07.757402).

The reproducibility of these inferences is weaker than their presentation usually suggests. Two analyses of the same mouse-rabbit comparison, differing in whether conservation was assessed from transcription-factor expression or from target-gene expression, produced largely non-overlapping conserved transcription-factor lists: 20 of 156 overlapped with the 76 identified by the other method, with part of the gap attributable to regulon databases lacking entries and to insufficient one-to-one orthologs (Jacques et al., bioRxiv preprint 10.64898/2026.02.18.706600). A conserved-regulator list should be read as conditional on the definition of conservation used.

## Heterochrony and developmental tempo

Heterochrony is change in the relative timing of developmental events, and it is the most economical explanation for many morphological differences, because a shift in timing requires no new mechanism. The standard categories — neoteny, where somatic development is retarded relative to reproductive maturity, as in the axolotl; progenesis, where maturity is accelerated; and peramorphosis, where development is extended — are descriptions of outcome rather than mechanism.

The mechanistic programme is now to map specific timing shifts to specific phenotypes quantitatively (bioRxiv preprint 10.64898/2026.06.15.732302) and to identify what sets the rate. Candidate rate-setting mechanisms with evidence behind them include protein and mRNA stability, metabolic rate, and chromatin state: a single epigenetic repressor has been reported to control opposing developmental tempos in human neural and cranial neural crest lineages (bioRxiv preprint 10.64898/2026.10.09.758088), and primate astrocyte evolution has been implicated in controlling the tempo of neuronal maturation, the cellular basis proposed for human neoteny (bioRxiv preprint 10.64898/2026.07.08.736743).

For comparative analysis the methodological consequence is that developmental stage, not chronological time, is the correct alignment variable, and that establishing stage correspondence between species is itself an inference. Comparing two species at matched absolute times when their tempos differ produces apparent expression divergence that is entirely an artefact of misalignment.

## Comparing developmental trajectories quantitatively

Two computations recur in cross-species developmental analysis: matching cell states between atlases, and aligning developmental time.

```python
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata


def neighbourhood_expression(counts, knn_index):
    """Mean expression per cell neighbourhood.

    counts: (n_cells, n_genes) log-normalized expression.
    knn_index: (n_nhoods, k) cell indices forming each neighbourhood, built
        per species on that species' own integrated embedding.

    Working at neighbourhood rather than cell resolution suppresses sequencing
    noise while keeping local structure that pseudo-bulking by cell type would
    destroy - and cell-type labels are exactly what a cross-species comparison
    should not have to assume.
    """
    return counts[knn_index].mean(axis=1)


def match_atlases(expr_a, expr_b, ortholog_pairs, n_perm: int = 200,
                  alpha: float = 0.05, rng=None):
    """One-to-one matching of cell neighbourhoods across two species.

    Similarity is Spearman correlation of neighbourhood mean expression over
    one-to-one orthologs: gene ranking is better conserved across species than
    absolute transcript level, and ranking is also insensitive to differences in
    library preparation between the two datasets.

    Edges are kept only where the observed similarity exceeds what the same
    neighbourhood achieves against resampled, identity-scrambled neighbourhoods
    of the other atlas, tested in both directions and combined.

    The final assignment maximizes total matched similarity rather than pairing
    each neighbourhood with its own best hit. Nearest-neighbour matching between
    unintegrated atlases clumps: only neighbourhoods on the facing surfaces of
    two offset clusters get paired, which collapses within-cluster structure and
    turns a continuous trajectory correspondence into a step function.
    """
    rng = np.random.default_rng() if rng is None else rng
    a = rankdata(expr_a[:, ortholog_pairs[:, 0]], axis=1)
    b = rankdata(expr_b[:, ortholog_pairs[:, 1]], axis=1)

    def corr(x, y):
        xc = x - x.mean(axis=1, keepdims=True)
        yc = y - y.mean(axis=1, keepdims=True)
        return (xc @ yc.T) / (np.linalg.norm(xc, axis=1)[:, None]
                              * np.linalg.norm(yc, axis=1)[None, :])

    sim = corr(a, b)
    exceed_a = np.zeros_like(sim)
    exceed_b = np.zeros_like(sim)
    for _ in range(n_perm):
        exceed_a += (corr(a, b[rng.permutation(b.shape[0])]) >= sim)
        exceed_b += (corr(a[rng.permutation(a.shape[0])], b) >= sim)
    p_a = (exceed_a + 1.0) / (n_perm + 1.0)
    p_b = (exceed_b + 1.0) / (n_perm + 1.0)
    # Simes' combination of the two directional p-values.
    stacked = np.sort(np.stack([p_a, p_b]), axis=0)
    p = np.minimum(2.0 * stacked[0], stacked[1])
    cost = np.where(p < alpha, -sim, 0.0)
    rows, cols = linear_sum_assignment(cost)
    keep = p[rows, cols] < alpha
    return {"pairs": np.stack([rows[keep], cols[keep]], axis=1),
            "similarity": sim[rows[keep], cols[keep]], "p": p[rows[keep], cols[keep]]}


def align_stages(sim_by_stage):
    """Dynamic time warping between two species' developmental stages.

    sim_by_stage: (n_stages_a, n_stages_b) mean cross-species similarity, e.g.
        the fraction of significant neighbourhood edges between each pair of
        stages. The warping path is the stage correspondence, and its
        off-diagonal course is the heterochrony: a path that runs below the
        diagonal means species A reaches each stage later in its own staging
        series than species B does.
    """
    s = np.asarray(sim_by_stage, dtype=float)
    n, m = s.shape
    d = np.full((n + 1, m + 1), -np.inf)
    d[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = s[i - 1, j - 1] + max(d[i - 1, j - 1], d[i - 1, j], d[i, j - 1])
    path, i, j = [], n, m
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        moves = {(i - 1, j - 1): d[i - 1, j - 1], (i - 1, j): d[i - 1, j],
                 (i, j - 1): d[i, j - 1]}
        i, j = max(moves, key=moves.get)
    return list(reversed(path)), float(d[n, m])
```

In the mouse-rabbit application, matching was run over 13,968 one-to-one orthologs for the two-species comparison and 12,121 for the three-way comparison with macaque, over 3,448 mouse, 5,254 rabbit and 2,063 macaque neighbourhoods, and every mouse neighbourhood found a rabbit match — itself a statement about how conserved mammalian gastrulation is.

## Implications for engineering form

Four consequences follow for deliberate modification of animal morphology, which is treated as a design problem elsewhere (Ch. 510).

**Regulatory targets are the right ones, and the hardest to port.** Changing where and when a toolkit gene is expressed is how evolution changes form, and it is how a designer should. But enhancer sequence turns over fast, so an element validated in one species may be inert in another even where the trans environment is conserved. Enhancer function must be re-established empirically in the target species.

**Timing is a lever with wide reach.** Because tempo is partly cell-autonomous and partly environmental, altering it changes the relative duration of every process that competes for the same window — segment number for a given elongation rate, the extent of neuronal maturation, the size reached before maturity. This makes heterochrony efficient at producing coordinated morphological change and correspondingly hard to restrict to one structure.

**Buffering sets the floor on detectable effect.** A single-input perturbation to a buffered network frequently produces no phenotype, and the usual response — perturbing harder or in combination — crosses from the buffered regime into the catastrophic one with little warning in between. Measuring network output, rather than phenotype, is how that transition is tracked.

**Initial conditions are an under-used route.** Where a morphological difference between species traces to the state a process starts from rather than to the process itself, the corresponding engineering intervention is to change that state — a size, a cell number, a timing offset at the start of a process — rather than to rewire the process. This is generally less disruptive, and it is the mechanism least represented in current design practice.
