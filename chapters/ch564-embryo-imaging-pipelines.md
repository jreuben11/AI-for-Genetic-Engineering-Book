# Chapter 564 - Embryo Imaging Pipelines

- [What an embryo imaging experiment is optimizing](#what-an-embryo-imaging-experiment-is-optimizing)
- [Light-sheet geometries](#light-sheet-geometries)
  - [Single and dual illumination](#single-and-dual-illumination)
  - [Multi-view acquisition](#multi-view-acquisition)
  - [Single-objective geometries](#single-objective-geometries)
- [The dose budget](#the-dose-budget)
  - [Photobleaching](#photobleaching)
  - [Phototoxicity](#phototoxicity)
  - [Spending the budget](#spending-the-budget)
- [Adaptive and tiled acquisition](#adaptive-and-tiled-acquisition)
- [Registration across views and across time](#registration-across-views-and-across-time)
  - [Multi-view fusion](#multi-view-fusion)
  - [Drift over hours](#drift-over-hours)
- [Deconvolution](#deconvolution)
- [Storage](#storage)
  - [Chunking](#chunking)
  - [Formats](#formats)
  - [What the rate implies](#what-the-rate-implies)
- [Confocal and two-photon time-lapse](#confocal-and-two-photon-time-lapse)

An embryo imaging experiment produces the substrate for everything downstream: the detections that become tracks (Ch. 565), the geometry that becomes a developmental reference (Ch. 568), the boundary conditions a simulation is initialized from (Ch. 575). Its failure modes therefore propagate. A segmentation that cannot resolve two adjacent nuclei produces a missed division; a drift of a few micrometres between time points produces a linking error; a photobleaching curve that falls below the detection threshold at hour six truncates every lineage at hour six.

The engineering problem is a constrained optimization. Spatial resolution, temporal resolution, field of view, signal-to-noise and the total light the specimen absorbs cannot be improved together. Light-sheet fluorescence microscopy (LSFM) changes the constraint rather than removing it, by illuminating only the plane being detected.

## What an embryo imaging experiment is optimizing

Four quantities trade against one another.

Spatial sampling must resolve the object being counted. Nuclei in a gastrulating zebrafish or mouse embryo are of order 5 to 10 μm; resolving their boundaries in dense tissue requires sampling well below that, and the axial direction is the limiting one in any single-objective geometry.

Temporal sampling must be fast relative to the motion being tracked. This is the hard constraint on tracking: linking algorithms that assume a cell's nearest neighbour in the next frame is itself (Ch. 565) fail when displacement between frames approaches inter-nuclear spacing. In a gastrulating embryo this sets intervals of a few minutes at most, and mitotic events require finer sampling still, because a division that occurs between two frames is indistinguishable from a detection error.

Field of view must cover the embryo, which grows. A mouse embryo imaged continuously from E5.5 to E8.5 changes size, shape and optical properties over the experiment, which is why in toto acquisition at this scale requires mounting that accommodates growth — in one such study the ectoplacental cone was embedded in Matrigel within an agarose–gelatin assembly while the embryonic body remained in medium inside a fluorinated ethylene propylene tube (Xian et al., 2026, bioRxiv 10.64898/2026.12.18.775063).

Dose must leave the embryo developing normally. This is the quantity that makes the others non-negotiable, and the one most often reported loosely.

## Light-sheet geometries

Selective plane illumination microscopy (SPIM) decouples illumination from detection: a sheet of light is formed in the focal plane of an orthogonal detection objective, so only the plane being recorded is excited. The practical consequences are a camera-limited frame rate, near-isotropic dose per plane, and an axial resolution set by sheet thickness rather than by the detection point spread function alone.

### Single and dual illumination

A single sheet attenuates and scatters as it crosses the specimen, so the far side of an embryo is dimmer and blurrier than the near side. Illuminating alternately from both sides and fusing the halves removes most of this gradient. Inverted SPIM (iSPIM) demonstrated the configuration for a small embryo, imaging a 360 × 360 × 40 pixel volume at 1 volume per second, roughly thirty times faster than spinning-disk confocal on the same specimen (Wu et al., *PNAS* 2011).

### Multi-view acquisition

Rotating the specimen and imaging from several angles recovers axial information that no single view contains: the axially blurred direction differs between views, so a fusion can approach isotropy. Dual-view SPIM (diSPIM) achieves this with two orthogonal objectives that each both illuminate and detect, reported at 200 frames per second with 330 nm isotropic resolution, and a reflective variant reaches 400 frames per second using four views (figures collated in Wang, Liu & Fei, *Biophys. Rep.* 2026, DOI 10.52601/bpr.2025.250013).

Multi-view acquisition is where the computational cost begins. Each time point is now several stacks that must be registered to one another before anything else happens, and the registration must hold as the embryo grows.

### Single-objective geometries

Oblique-plane and swept-sheet designs illuminate and detect through one objective, which simplifies mounting and allows conventional sample holders. These reach very high volume rates — SCAPE 2.0 exceeding 300 volumes per second — and large volumes at moderate rates, as in DaXi, reported at 5 Hz sampling across nine zebrafish embryos within a 3000 × 800 × 300 μm³ volume (figures collated in Wang, Liu & Fei, *Biophys. Rep.* 2026). The trade is an oblique detection geometry that requires a shear transform before the data are on a Cartesian grid, which is cheap but must be applied consistently to images and to any coordinates derived from them.

## The dose budget

### Photobleaching

Fluorophore destruction is cumulative and roughly first order in absorbed photons. Over a long time-lapse the signal decays, and because detection thresholds are usually set once, decay is indistinguishable in its downstream effect from cells disappearing: the detector stops finding nuclei, the tracker reports track ends, and the lineage tree is silently truncated.

Two mitigations are standard and both are computational as much as optical. The first is to raise excitation over the experiment on a schedule calibrated to the decay, which keeps mean intensity roughly constant but increases dose exactly when the embryo is largest. The second is to normalize per time point before detection, which costs nothing and removes the slow component.

```python
import numpy as np

def bleach_normalize(stack_t, mask_t, reference_quantile=0.995):
    """Rescale each time point so a high quantile of in-sample voxels is constant.

    stack_t: (T, Z, Y, X) float32 array of one channel.
    mask_t:  (T, Z, Y, X) bool array marking specimen voxels (not background).
    Returns the rescaled stack and the per-time-point gain actually applied.
    """
    T = stack_t.shape[0]
    levels = np.empty(T, dtype=np.float64)
    for t in range(T):
        vals = stack_t[t][mask_t[t]]
        levels[t] = np.quantile(vals, reference_quantile)
    gain = levels[0] / levels
    out = stack_t * gain[:, None, None, None].astype(stack_t.dtype)
    return out, gain
```

The mask matters. Taking the quantile over the whole volume lets a growing specimen change the background fraction and so change the normalization for reasons unrelated to bleaching.

### Phototoxicity

Phototoxicity is distinct from bleaching: it is damage to the specimen, not to the dye, and it is the constraint that actually bounds an experiment. LSFM's claim on this point is quantitative — it delivers three to five orders of magnitude less light energy to the specimen than confocal microscopy for the same volume, because out-of-focus planes are not excited (Wang, Liu & Fei, *Biophys. Rep.* 2026). The resulting observation windows are long: iSPIM imaged *C. elegans* embryos for 14 h with no detectable phototoxicity (Wu et al., *PNAS* 2011), and open-top SPIM sustained developmental observation for 12 h with minimal photodamage (McGorty et al., 2015).

"No detectable phototoxicity" is a claim about a specific readout, usually developmental timing or hatching rate, and it does not transfer between specimens, wavelengths or exposure schedules. The defensible version of the claim is a measured one: image a cohort at the intended settings, score a developmental endpoint against unimaged controls, and report the endpoint. The study above reports exactly this structure for culture rather than light — the proportion of embryos classified as developing normally declined with culture duration across five experiments, and embryos cultured 60 h were slightly longer than freshly dissected E8.0 embryos (*P* = 0.001) while 24 h cultures did not differ from fresh E6.5 embryos (*P* = 0.79) (Xian et al., 2026, bioRxiv 10.64898/2026.12.18.775063). An experiment without such a control has no evidence that what it imaged was development.

### Spending the budget

Given a total tolerable dose, the allocation question is where to spend it. Dose per time point multiplied by the number of time points is roughly fixed, so temporal resolution is purchased with signal-to-noise. The decision should be made against the downstream task: tracking tolerates noisy detections far better than it tolerates coarse time sampling, because a missed detection costs one node while a missed division costs an entire subtree (Ch. 565).

## Adaptive and tiled acquisition

A growing embryo changes where the signal is, and a fixed acquisition wastes dose on volume that holds no specimen and underexposes tissue that has moved into a scattering region. Adaptive schemes close the loop: they measure image quality during acquisition and adjust sheet position, focus or correction, which is a control problem running on the microscope rather than an analysis problem running afterwards. Wavefront correction of this kind reduced RMS error from 256–377 nm to 34–37 nm, meeting a λ/15 diffraction-limited criterion (Hubert et al., as collated in Wang, Liu & Fei, *Biophys. Rep.* 2026).

Tiling extends the field beyond one camera frame by acquiring overlapping sub-volumes. The overlap is not optional: it is what makes stitching solvable, and too little overlap turns a stitching problem into a guess. Tiles acquired sequentially are also acquired at different times, so a tiled "time point" is not an instant — for a fast-moving tissue the within-time-point skew must be either modelled or kept small relative to the motion.

## Registration across views and across time

### Multi-view fusion

Multi-view fusion proceeds in two stages. Interest points — usually fluorescent beads in the mounting medium, or nuclei themselves — are detected in each view and matched across views, giving an affine or rigid transform per view. The views are then fused, either by weighted averaging or by joint deconvolution that treats each view as an observation of one underlying volume through a different point spread function. The BigStitcher family of tools implements this pipeline over the BigDataViewer image model (Ch. 521 covers the general registration machinery; Ch. 522 and Ch. 526 cover the intensity- and surface-based methods it draws on).

Bead-based registration has the useful property that its error is measurable: target registration error on held-out beads is a direct estimate of how well the transform generalizes, and should be reported in the same units as the biological measurement that depends on it (Ch. 529).

### Drift over hours

Thermal drift, medium flow and specimen growth all move the embryo relative to the objective over hours. Correcting it requires separating rigid motion of the whole specimen, which is an artefact, from tissue motion, which is the signal. Estimating a global translation from phase correlation and subtracting it is the standard first pass.

```python
import numpy as np

def phase_correlation_shift(a, b, upsample=1):
    """Estimate the integer voxel shift that best aligns b onto a."""
    A = np.fft.fftn(a - a.mean())
    B = np.fft.fftn(b - b.mean())
    cross = A * np.conj(B)
    denom = np.abs(cross)
    denom[denom == 0] = 1.0
    r = np.fft.ifftn(cross / denom).real
    peak = np.unravel_index(np.argmax(r), r.shape)
    shift = np.array(peak, dtype=np.int64)
    # wrap negative shifts
    for i, (s, n) in enumerate(zip(shift, r.shape)):
        if s > n // 2:
            shift[i] = s - n
    return shift

def cumulative_drift(volumes):
    """Per-time-point drift relative to the first volume, by chaining pairwise shifts."""
    drift = [np.zeros(volumes[0].ndim, dtype=np.int64)]
    for t in range(1, len(volumes)):
        step = phase_correlation_shift(volumes[t - 1], volumes[t])
        drift.append(drift[-1] + step)
    return np.stack(drift)
```

Chaining pairwise estimates accumulates error. Where the experiment is long, registering every time point to a common reference, or to a sliding template, bounds the accumulation at the cost of tolerating larger per-pair displacement.

Cross-embryo registration is a different problem and is treated in Ch. 568; the quality figures reported there — temporal alignment reducing median absolute deviation from 83 to 2 frames at the mid-streak stage, and Dice coefficients improving in every germ-layer compartment after spatial registration (Xian et al., 2026, bioRxiv 10.64898/2026.12.18.775063) — indicate what registration contributes when specimens, rather than views, are being aligned.

## Deconvolution

The recorded volume is the specimen convolved with a point spread function plus noise. Deconvolution inverts this, and in multi-view data the inversion is overdetermined: several views with different PSFs constrain one volume, so joint Richardson–Lucy deconvolution both fuses and sharpens. The cost is iterations over large volumes, which is why acceleration matters — an Airy-beam deconvolution method was reported about 20× faster than standard methods on mouse brain tissue (Stockhausen et al., 2023, as collated in Wang, Liu & Fei, *Biophys. Rep.* 2026).

Deconvolution changes intensity statistics. Any threshold, normalization or learned detector calibrated on raw data will behave differently on deconvolved data, so the choice belongs upstream of detector training rather than between training and inference.

## Storage

### Chunking

An embryo time-lapse is read in patterns the acquisition order does not match: a tracker reads small spatial neighbourhoods across consecutive time points; a viewer reads whole planes at low resolution. Storing one volume per file forces a full read for either. Chunked array storage — fixed-size blocks, compressed independently, with a multi-resolution pyramid — matches both patterns, and the chunk shape is a real performance decision rather than a default.

```python
import zarr
import numcodecs

def create_timelapse_store(path, shape_tzyx, dtype="uint16", chunk_zyx=(32, 256, 256)):
    """Create a chunked, compressed store for a 4D time-lapse.

    One time point per chunk along T keeps per-time-point writes independent,
    while the spatial chunk is sized so a tracker's neighbourhood read touches
    few blocks.
    """
    root = zarr.open_group(path, mode="w")
    arr = root.create_dataset(
        "0",
        shape=shape_tzyx,
        chunks=(1,) + tuple(chunk_zyx),
        dtype=dtype,
        compressor=numcodecs.Blosc(cname="zstd", clevel=5, shuffle=numcodecs.Blosc.BITSHUFFLE),
    )
    arr.attrs["axes"] = ["t", "z", "y", "x"]
    return arr
```

Bit-shuffled Zstandard compression is the usual choice for 16-bit microscopy: the shuffle groups the high bytes together, which compress well because the top bits of a 12-bit-depth camera reading stored in 16 bits are mostly constant.

### Formats

HDF5 with the BigDataViewer layout, N5, and OME-Zarr all provide chunked multi-resolution storage; OME-Zarr additionally stores well on object storage, because each chunk is a separate key rather than an offset into one large file. Analysis platforms have followed: Mastodon extended BigDataViewer to N5 and OME-Zarr backends including remote cloud-hosted datasets (Girstmair et al., 2025, bioRxiv 10.64898/2025.12.10.693416).

Track and lineage data have their own interchange problem, since detectors and linkers are predominantly Python while much visualization tooling is Java. The practical consequence is file-based exchange through CSV or tool-specific formats, with emerging standardized graph formats intended to replace it (Girstmair et al., 2025, bioRxiv 10.64898/2025.12.10.693416).

### What the rate implies

Volume rate multiplied by voxel count multiplied by bytes per voxel gives a write rate, and for a multi-view embryo time-lapse this is the number that determines whether an experiment is feasible. A multi-view acquisition at a few volumes per second over a volume of a few hundred megavoxels writes faster than a single spinning disk sustains, which forces either on-the-fly compression, striped storage, or acquisition-side reduction. Reduction is the dangerous option: cropping, binning or maximum-intensity projection applied during acquisition is irreversible, and projections in particular destroy exactly the axial information that tracking in dense tissue depends on.

## Confocal and two-photon time-lapse

Light-sheet is not always the right instrument. Confocal remains preferable where the specimen is thin, where the required resolution exceeds what a given sheet thickness supports, or where existing mounting and staining protocols are the binding constraint. Two-photon imaging penetrates scattering tissue further than single-photon excitation and confines excitation to the focal volume, which matters for an opaque embryo or for deep tissue in a late-stage specimen, at the cost of volume rate.

The decision follows from the measurement. A sparse reporter in a thin explant imaged every twenty minutes does not need a light sheet. A dense nuclear label across a whole embryo imaged every two minutes for a day cannot be acquired any other way.
