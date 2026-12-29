# Chapter 568 - Spatiotemporal Atlases and the Canonical Embryo

- [The object being built](#the-object-being-built)
- [Staging](#staging)
  - [Chronological age is not developmental time](#chronological-age-is-not-developmental-time)
  - [Landmark-based temporal alignment](#landmark-based-temporal-alignment)
  - [Measuring whether alignment worked](#measuring-whether-alignment-worked)
- [Spatial registration of embryos](#spatial-registration-of-embryos)
  - [Why anatomy, not intensity](#why-anatomy-not-intensity)
  - [Compartment-aware deformation](#compartment-aware-deformation)
  - [Measuring whether registration worked](#measuring-whether-registration-worked)
- [Aggregation into a reference](#aggregation-into-a-reference)
  - [Metacells and specimen weighting](#metacells-and-specimen-weighting)
  - [Provenance](#provenance)
- [Mapping measurements onto the frame](#mapping-measurements-onto-the-frame)
  - [Reporters imaged in separate specimens](#reporters-imaged-in-separate-specimens)
  - [Spatial transcriptomics by optimal transport](#spatial-transcriptomics-by-optimal-transport)
  - [Validating a mapped signal](#validating-a-mapped-signal)
- [Inferred ancestry within a reference](#inferred-ancestry-within-a-reference)
- [Variability as signal](#variability-as-signal)
- [What a canonical embryo is evidence for](#what-a-canonical-embryo-is-evidence-for)

A spatiotemporal atlas places measurements in a shared frame of developmental time and anatomical position, so that data from different specimens, modalities and laboratories can be compared at corresponding places and stages. The anatomical machinery is that of Ch. 521 to Ch. 529 — registration, template estimation, common coordinate frameworks — applied to a reference whose anatomy is itself changing, which is the difficulty specific to development.

The output has acquired a name: the virtual embryo. The name invites a misreading worth settling first. Such a reference is an aggregate of registered specimens, and a correspondence it asserts between cells at successive stages is statistically inferred, not observed.

## The object being built

Three things are distinct, and the distinction governs what each supports.

A spatial expression atlas gives expression as a function of position at one or more stages. A molecular fate-trajectory model gives transitions between cell states without anatomy. A spatiotemporal reference aligns developmental time, three-dimensional anatomy, molecular state and representative lineage relationships in one coordinate system, which is what allows a question of the form "where and when does this lineage emerge" to be asked at all (Xian et al., 2026, bioRxiv 10.64898/2026.12.18.775063).

The third is harder to build and easier to over-read than the first two, because it looks like an embryo.

## Staging

### Chronological age is not developmental time

Specimens collected at the same chronological age are not at the same developmental stage. Rate varies between individuals, between clutches and with culture conditions, and the variance grows with the length of the observation. Treating collection time as developmental time therefore introduces a smearing that is indistinguishable from biological variability in the timing of events.

The size of the problem is measurable where a continuous imaging reference exists to align against: before temporal alignment, independently imaged specimens deviated from the reference by a median absolute deviation of 83 frames at the mid-streak stage and 82 frames at the late-streak stage (Xian et al., 2026, bioRxiv 10.64898/2026.12.18.775063). Specimens nominally matched by age were tens of frames apart in developmental progress.

### Landmark-based temporal alignment

Alignment uses morphological and anatomical landmarks — events whose order is conserved even when their timing is not. Specimens are matched on event order rather than on elapsed time, which permits differences in developmental rate while preserving the sequence. Mechanically this is a monotone warp of each specimen's time axis onto a reference axis, fitted to landmark correspondences.

```python
import numpy as np

def fit_monotone_time_warp(specimen_frames, reference_frames, n_frames):
    """Piecewise-linear monotone map from a specimen's frame index to reference time.

    specimen_frames, reference_frames: frame indices of the same ordered landmarks,
    in the specimen and in the reference. Both must be strictly increasing.
    """
    s = np.asarray(specimen_frames, dtype=float)
    r = np.asarray(reference_frames, dtype=float)
    if np.any(np.diff(s) <= 0) or np.any(np.diff(r) <= 0):
        raise ValueError("landmarks must be strictly ordered in both specimen and reference")
    # anchor the ends so extrapolation stays monotone
    s_full = np.concatenate(([0.0], s, [n_frames - 1.0]))
    r_full = np.concatenate(([r[0] - s[0]], r, [r[-1] + (n_frames - 1 - s[-1])]))
    grid = np.arange(n_frames, dtype=float)
    return np.interp(grid, s_full, r_full)

def alignment_deviation(warp, specimen_landmarks, reference_landmarks):
    """Median absolute deviation, in reference frames, after warping. Held-out
    landmarks give an honest figure; landmarks used to fit the warp do not."""
    mapped = np.interp(np.asarray(specimen_landmarks, dtype=float),
                       np.arange(len(warp), dtype=float), warp)
    return float(np.median(np.abs(mapped - np.asarray(reference_landmarks, dtype=float))))
```

The distinction in the second function is the whole of the method's honesty. Landmarks used to fit the warp will align by construction; only landmarks held out measure anything.

### Measuring whether alignment worked

On held-out landmarks, the alignment above reduced median absolute deviation from 83 to 2 frames at mid-streak and from 82 to 3 frames at late-streak (Xian et al., 2026, bioRxiv 10.64898/2026.12.18.775063). A reported figure of this kind, against manually annotated landmarks, is the minimum a staged reference should carry, because every downstream comparison depends on it.

## Spatial registration of embryos

### Why anatomy, not intensity

Intensity-based registration (Ch. 522) assumes corresponding structures have corresponding intensities. Across specimens carrying different reporters, imaged on different days, this does not hold — and worse, driving a deformation by intensity when the reporters differ will deform one expression domain onto another, manufacturing the correspondence the atlas is supposed to measure.

Registration between specimens therefore uses geometry and tissue labels, not reporter intensity, and the reporter is carried passively by the resulting transform. This ordering is what keeps a mapped expression pattern from being an artefact of its own registration.

### Compartment-aware deformation

A similarity alignment fixes global pose and scale; a non-rigid stage follows. The useful constraint is that the deformation respect compartment identity, so that ectoderm maps to ectoderm rather than to whatever happens to be nearby. Germ-layer-aware non-rigid registration parameterized by radial basis functions is one such formulation (Xian et al., 2026, bioRxiv 10.64898/2026.12.18.775063); the general machinery of diffeomorphic registration (Ch. 523) applies, with the caveat that an embryo changing topology — a cavity opening, a streak forming — is not a diffeomorphic deformation of its earlier self, so a diffeomorphism assumed across such an event is wrong in a way no residual will reveal.

### Measuring whether registration worked

Overlap between a registered specimen and the stage-matched reference, computed for the whole embryo and separately per compartment, is the standard figure. Dice coefficients improved across the whole embryo and in ectoderm, mesoderm and endoderm separately at E6.5, E7.0 and E7.5 after spatial registration (Xian et al., 2026, bioRxiv 10.64898/2026.12.18.775063).

Per-compartment reporting matters because whole-embryo overlap is dominated by the largest compartment, and a registration can score well overall while placing a small, scientifically central structure in the wrong place (Ch. 529).

## Aggregation into a reference

### Metacells and specimen weighting

Registered cells from many specimens are aggregated into reference units. Two biases arise. Aggregating within a specimen before aggregating across specimens prevents a heavily sampled specimen from dominating a region; weighting specimens equally rather than cells equally prevents one specimen from dominating the reference. The construction used in the mouse reference does both: cells are aggregated within embryos and then across embryos with embryo-balanced weights (Xian et al., 2026, bioRxiv 10.64898/2026.12.18.775063).

The granularity of the units is a real choice. Coarse units average away the variability the atlas was built to measure; fine units leave each unit supported by few cells and import registration error directly into the reference.

### Provenance

Each reference unit should retain the observations that produced it, so that an integrated value can be traced back to its source datasets. Without provenance a reference becomes unfalsifiable: a surprising pattern cannot be checked against the specimens it came from, and a specimen later found to be mis-staged cannot be removed.

## Mapping measurements onto the frame

### Reporters imaged in separate specimens

A reference's practical payoff is that measurements which cannot be made simultaneously can be compared as if they had been. Six transcription-factor reporters — Sox2, Otx2, T, Eomes, Foxa2 and Sox17 — were imaged in separate embryos and computationally positioned within one developmental reference spanning E5.5 to E8.5 (Xian et al., 2026, bioRxiv 10.64898/2026.12.18.775063).

What this licenses is bounded, and the authors state the bound: the resulting programmes are not simultaneous measurements of all six factors in the same living cell (Xian et al., 2026, bioRxiv 10.64898/2026.12.18.775063). Spatial relations between domains are supported; co-expression in a single cell is not. Any inference requiring joint distribution over the six factors — a regulatory-logic claim, for instance (Ch. 571) — needs a measurement that actually observed them together.

### Spatial transcriptomics by optimal transport

Sections profiled by spatial transcriptomics are mapped onto the imaging-derived reference by establishing probabilistic correspondences between profiled cells and reference units. A tissue-aware unbalanced optimal transport formulation, with a composite cost combining spatial discrepancy, neighbourhood consistency and tissue-label mismatch, assigns transport mass and maps expression as a transport-mass-weighted mean (Xian et al., 2026, bioRxiv 10.64898/2026.12.18.775063).

Unbalanced transport is the right choice because the two measurements do not sample the same populations: a section covers a subset of the embryo and recovers cell types with its own efficiency, so mass need not be conserved between source and target. Imposing balance would force every profiled cell to be placed somewhere, which is how a spatial atlas acquires signal in regions it never sampled.

### Validating a mapped signal

A mapped signal is a prediction and should be checked against something independent. The check used was regional: the reference was partitioned into 63 retained regions by intersecting four anatomical sectors with sixteen compartments, and imaging-derived reporter fluorescence was compared against transport-mapped spatial-transcriptomic expression region by region, on a log relative-expression scale with agreement assessed against a twofold band (Xian et al., 2026, bioRxiv 10.64898/2026.12.18.775063).

Agreement at regional resolution is the claim that structure supports. It does not establish agreement at single-cell resolution, and reporting the resolution at which agreement was assessed is what separates a validated mapping from an asserted one.

## Inferred ancestry within a reference

A reference that spans time invites the construction of lineage relationships across it: candidate ancestral relations between units at consecutive stages, scored by motion consistency, change in expression, compartment correspondence and evidence from directly tracked parent–daughter trajectories, with constrained sequential assignment selecting representative connections (Xian et al., 2026, bioRxiv 10.64898/2026.12.18.775063).

The resulting structure is a cross-embryo statistical correspondence, not an observed genealogy of one embryo. Three further limits follow and are stated in the source: tracking accuracy, alignment and compartment annotation all affect it; retrospective fate-bias measures based on the distribution of reconstructed descendants do not demonstrate irreversible commitment; and identified founders are high-scoring reconstructed ancestors rather than proven exclusive ones (Xian et al., 2026, bioRxiv 10.64898/2026.12.18.775063). In the notochord analysis, tracing 378 E8.5 notochord cells backward identified 41 E5.5 ancestors, of which a single cell met the high-scoring founder criterion — a hypothesis about origin, and an unusually specific one, which prospective labelling would be required to test.

This is where a spatiotemporal reference and a molecular recorder (Ch. 566) are complementary rather than redundant. The recorder observes ancestry and infers position; the reference observes position and infers ancestry.

## Variability as signal

An atlas built by aggregation treats deviation from the reference as error. For development, much of it is not.

Variation between individuals in the timing of events is a measurable property of the developmental programme, and one of the quantities a reference exists to estimate: temporal alignment of four independently imaged reporter specimens showed differences in developmental rate that the warp absorbs and can therefore report (Xian et al., 2026, bioRxiv 10.64898/2026.12.18.775063). The same holds for composition (Ch. 567), where excess variance in specific cell types is a finding rather than noise.

The design consequence is that the registration pipeline should preserve what it corrects for. A reference that stores only the aggregate has discarded the variability; one that stores the per-specimen transforms and residuals retains it, and can be asked how variable the thing it averaged actually was.

## What a canonical embryo is evidence for

A spatiotemporal reference supports claims about where and when: that a domain occupies this region at this stage, that two domains overlap or abut, that a tissue's geometry changes thus. These rest directly on the registered measurements.

It supports claims about correspondence more weakly, in proportion to how well staging and registration were validated, and the figures for both should accompany any such claim.

It does not by itself support claims about ancestry, commitment or causation. Those require lineage measurement, perturbation, or both — which is why a reference's value is largely as the frame in which such experiments are designed and their results placed, rather than as a substitute for them.
