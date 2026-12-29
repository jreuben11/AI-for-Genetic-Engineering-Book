# Chapter 521 - Anatomical Imaging Data

- [What each modality measures](#what-each-modality-measures)
  - [Preparation changes the anatomy](#preparation-changes-the-anatomy)
- [The voxel grid and its coordinate system](#the-voxel-grid-and-its-coordinate-system)
  - [DICOM](#dicom)
  - [NIfTI](#nifti)
  - [BIDS and chunked formats](#bids-and-chunked-formats)
- [Resolution, anisotropy and partial volume](#resolution-anisotropy-and-partial-volume)
- [Intensity correction](#intensity-correction)
  - [Bias fields](#bias-fields)
  - [Normalization across scans](#normalization-across-scans)
- [Artefacts that imitate biology](#artefacts-that-imitate-biology)
- [Public collections and their terms](#public-collections-and-their-terms)
- [What the acquisition bounds](#what-the-acquisition-bounds)

An anatomical image is a sampled, blurred and noisy record of a physical body, and every shape measurement derived from it inherits the sampling. The quantities that matter are geometric before they are photometric: where each voxel sits in millimetres, how large it is along each axis, how much of the surrounding tissue leaks into it, and which direction is left. An error in any of these passes silently through registration (Ch. 522), segmentation (Ch. 527) and association testing (Ch. 531), because the downstream software has no other source of truth.

## What each modality measures

| Modality | Signal | Typical grid | Characteristic geometric error |
|---|---|---|---|
| Structural MRI | Proton density and relaxation | About 1 mm isotropic for human brain | Gradient nonlinearity, susceptibility distortion, motion |
| Clinical CT | X-ray attenuation, calibrated in Hounsfield units | Sub-millimetre in plane, thicker between slices | Slice anisotropy, metal streaks, beam hardening |
| Micro-CT | X-ray attenuation, usually uncalibrated | Micrometres, isotropic | Beam hardening, contrast-agent shrinkage of soft tissue |
| Light-sheet fluorescence | Fluorophore density in cleared tissue | Micrometres, anisotropic along the detection axis | Clearing-induced shrinkage or swelling, axial blur |
| Serial-section histology | Stain absorbance on cut sections | Sub-micrometre in plane, tens of micrometres between sections | Independent tearing and rotation of each section |
| Structured light, laser | Surface position by triangulation | Mesh, no interior | Occlusion in concavities, reflective surfaces |
| Photogrammetry | Surface position by multi-view stereo | Mesh, scale undetermined without a reference | Scale error, texture-poor regions |

Two distinctions follow. A tomographic modality returns interior structure and therefore supports volumetric registration; a surface scanner returns only the outer boundary and is restricted to the mesh methods of Ch. 526. And CT values have a physical calibration, so a fixed bone threshold means the same thing on two scanners of the same energy, whereas MRI intensities are in arbitrary units that change with coil, sequence and reconstruction, so no fixed MRI threshold means anything.

### Preparation changes the anatomy

*Ex vivo* imaging measures the specimen after chemistry has acted on it. Across seven clearing protocols applied to 2 mm mouse brain sections, 3DISCO and uDISCO reduced linear size by up to 30 to 35%, CUBIC and Clear$^{\text{T2}}$ shrank it by less than 7%, SeeDB and ScaleS expanded it by about 10 to 12%, and PACT and ScaleSQ(5) expanded it by 20 to 30% (Wan et al., *Neurophotonics* 2018). A linear factor of 0.7 is a volume factor of 0.34. The developmental mouse common coordinate framework handles this by registering its light-sheet templates to MRI templates acquired before the brain was removed from the skull, taking cellular contrast from one and geometry from the other (Kronman et al., *Nat. Commun.* 2024).

Iodine-stained micro-CT of embryos has the same problem from a different cause: the hypertonic stain dehydrates soft tissue. Stabilizing the embryo in a hydrogel before staining reduced inter-sample variation in normalized brain and lung volume by 20% and 50% respectively (Wong et al., *PLoS One* 2013), which means that a large share of the apparent biological variance in unstabilized specimens was preparation. A knockout and its control must share a protocol, a batch and a fixation time, or the comparison is between chemistries.

## The voxel grid and its coordinate system

An image is an array plus an affine that sends array indices to millimetres. The array alone has no size, no orientation and no left.

$$
\begin{pmatrix} x \\ y \\ z \end{pmatrix} = M \begin{pmatrix} i \\ j \\ k \end{pmatrix} + t,
\qquad \text{spacing}_a = \lVert M_{:,a} \rVert
$$

Integer indices refer to voxel centres in both NIfTI and DICOM. A half-voxel convention error therefore shifts a segmentation by half a voxel relative to its image, which is invisible on screen and is a systematic bias in every surface distance (Ch. 529).

The two dominant formats disagree about sign. NIfTI world axes increase toward Right, Anterior and Superior (RAS). DICOM's patient axes, for a biped, increase toward Left, Posterior and Head (LPS), and ITK-based tools, ANTs and 3D Slicer among them, follow DICOM internally. The DICOM standard also defines a separate set of directions for quadrupeds, selected by the Anatomical Orientation Type attribute; animal scans recorded with the bipedal default have axis labels that do not match the animal's anatomy, and the header alone does not reveal it.

```python
import numpy as np
from scipy.ndimage import affine_transform


def index_to_world(affine: np.ndarray, ijk: np.ndarray) -> np.ndarray:
    """Voxel indices (n, 3) to world millimetres; integer indices are voxel centres."""
    return ijk @ affine[:3, :3].T + affine[:3, 3]


def spacing_and_handedness(affine: np.ndarray) -> tuple[np.ndarray, str]:
    M = affine[:3, :3]
    return np.linalg.norm(M, axis=0), "right" if np.linalg.det(M) > 0 else "left"


def lps_to_ras(affine_lps: np.ndarray) -> np.ndarray:
    """DICOM and ITK count x toward Left and y toward Posterior; NIfTI counts the
    other way. The conversion negates the first two world axes, not the voxel axes."""
    return np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine_lps


def resample_to_grid(moving: np.ndarray, moving_affine: np.ndarray,
                     fixed_affine: np.ndarray, fixed_shape: tuple[int, ...],
                     world_map: np.ndarray = np.eye(4), order: int = 1) -> np.ndarray:
    """Pull `moving` onto the fixed grid through one composed matrix.

    world_map takes fixed-space millimetres to moving-space millimetres. The three
    affines are multiplied first, so the image is interpolated once.
    """
    ijk_f_to_ijk_m = np.linalg.inv(moving_affine) @ world_map @ fixed_affine
    return affine_transform(moving, ijk_f_to_ijk_m[:3, :3], ijk_f_to_ijk_m[:3, 3],
                            output_shape=fixed_shape, order=order)


# A 1 x 1 x 3 mm acquisition of a 12 mm-radius sphere centred at world origin.
aniso = np.diag([1.0, 1.0, 3.0, 1.0]); aniso[:3, 3] = [-20, -20, -21]
ijk = np.stack(np.meshgrid(np.arange(41), np.arange(41), np.arange(15), indexing="ij"), -1)
r = np.linalg.norm(index_to_world(aniso, ijk.reshape(-1, 3)), axis=1).reshape(41, 41, 15)
img = (r < 12).astype(float)

iso = np.eye(4); iso[:3, 3] = -20
out = resample_to_grid(img, aniso, iso, (41, 41, 41))
true_ml = 4 / 3 * np.pi * 12**3 / 1000
print("spacing, handedness:", *spacing_and_handedness(aniso))
print(f"true {true_ml:.2f} mL, voxel count x voxel volume {img.sum() * 3 / 1000:.2f} mL")
print(f"spacing ignored: {img.sum() / 1000:.2f} mL")
print(f"flipped if LPS read as RAS: {index_to_world(aniso, np.array([[0, 20, 7]]))[0]}"
      f" -> {index_to_world(lps_to_ras(aniso), np.array([[0, 20, 7]]))[0]}")
# spacing, handedness: [1. 1. 3.] right
# true 7.24 mL, voxel count x voxel volume 7.04 mL
# spacing ignored: 2.35 mL
# flipped if LPS read as RAS: [-20.   0.   0.] -> [20.  0.  0.]
```

Ignoring spacing costs a factor of three here, and it is an error software will not catch. A sign error in $x$ is worse, because the result is a plausible mirror-image anatomy. In any study of asymmetry (Ch. 535) or of a lateralized phenotype such as situs inversus, orientation has to be verified physically, with a fiducial marker on a known side.

### DICOM

DICOM stores one file per slice, or an enhanced multi-frame object, with acquisition parameters and patient identity in the header. The affine has to be assembled: *Pixel Spacing* gives the in-plane step, *Image Orientation (Patient)* the row and column direction cosines, and *Image Position (Patient)* the centre of the first voxel of each slice. *Slice Thickness* is a nominal excitation or collimation width, not the distance between slices, which must be computed from successive positions projected on the slice normal. Using thickness as spacing is wrong whenever slices overlap or have gaps. Slices missing from a series produce a non-uniform step that a single affine cannot represent, so a converter has to reject or resample them.

### NIfTI

NIfTI collapses the series into one volume with a compact header. It carries two transforms. The *qform*, a quaternion plus offsets, is rigid up to voxel scaling and records the scanner's own geometry; the *sform*, a general affine, records alignment to some other space such as a template. Integer codes state what each means. Tools differ in which they prefer when both are set, so writing two transforms that disagree is a defect that surfaces only when a second package opens the file. The format discards most acquisition metadata, which is why the next layer exists.

### BIDS and chunked formats

The Brain Imaging Data Structure fixes directory layout and filenames and puts the lost acquisition parameters in a JSON sidecar beside each compressed NIfTI file (Gorgolewski et al., *Sci. Data* 2016). Its value is mechanical: a pipeline can find every subject's T1-weighted image, repetition time and session without a study-specific script, and a validator rejects malformed datasets before compute is spent.

NIfTI assumes the volume fits in memory. A cleared mouse brain at micrometre resolution does not, and OME-Zarr stores such volumes as independently compressed chunks at several resolutions, so that a coarse alignment reads the coarse level only (Moore et al., *Histochem. Cell Biol.* 2023). This matches the multi-resolution structure of registration directly (Ch. 522).

## Resolution, anisotropy and partial volume

Voxel size is the sampling interval. Resolution is the width of the point-spread function, set by the optics, the detector, the reconstruction kernel or the $k$-space extent. The two are independent: interpolating a 3 mm acquisition to 1 mm produces 1 mm voxels and 3 mm resolution. A header reports only the first, so upsampled data are indistinguishable from native data unless the acquisition record is kept.

*Anisotropy* makes measurement error direction-dependent. A surface facing the thick axis is located far less precisely than one facing the thin axes, so an oblique structure is measured differently according to how the subject lay in the scanner. The Allen CCFv3 template has 10 µm voxels, built by averaging 1,675 serial two-photon volumes sampled at 100 µm along $z$ (Wang et al., *Cell* 2020); averaging many differently positioned brains recovers through-plane detail that no single acquisition contains, a property that holds for the average and not for any individual registered to it.

*Partial volume* is the mixing of tissues within a voxel. At a boundary the recorded value is approximately

$$
I = \alpha I_{\text{A}} + (1-\alpha) I_{\text{B}} + \epsilon,
$$

with $\alpha$ the fraction of the voxel occupied by tissue A. Hard labelling rounds $\alpha$ to 0 or 1. For a large convex object the rounding errors cancel over the surface. For a thin plate, a cortical ribbon or a trabecula, both boundaries fall within a voxel or two of each other and they do not.

The simulation below images a 50 µm bone plate at increasing voxel size, with blur scaled to the voxel, and compares counting voxels above threshold with integrating the signal.

```python
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter


def scan_plate(thickness_um: float, voxel_um: float, blur_um: float,
               noise: float, rng: np.random.Generator) -> np.ndarray:
    """Image a bone plate on a fine 1 um line, blur by the system PSF, then average
    into detector voxels at a random sub-voxel phase."""
    n = 1200
    x = np.arange(n) - n / 2 + rng.uniform(-voxel_um / 2, voxel_um / 2)
    fine = (np.abs(x) < thickness_um / 2).astype(float)
    fine = gaussian_filter(fine, blur_um)
    v = int(voxel_um)
    m = n // v
    coarse = fine[: m * v].reshape(m, v).mean(1)
    return coarse + rng.normal(0, noise, m)


def threshold_thickness(line: np.ndarray, voxel_um: float, thr: float = 0.5) -> float:
    return float((line > thr).sum() * voxel_um)


def integral_thickness(line: np.ndarray, voxel_um: float, bone: float = 1.0) -> float:
    """Partial-volume estimate: total signal divided by the pure-bone signal."""
    mid = len(line) // 2
    w = int(150 / voxel_um) + 2
    return float(line[mid - w: mid + w].sum() * voxel_um / bone)


rng = np.random.default_rng(0)
print("voxel  thr mean  thr sd  detected | integral mean  sd      (true 50 um)")
for voxel in (5, 10, 20, 30, 50, 100):
    scans = [scan_plate(50, voxel, blur_um=0.6 * voxel, noise=0.03, rng=rng)
             for _ in range(800)]
    t = np.array([threshold_thickness(s, voxel) for s in scans])
    p = np.array([integral_thickness(s, voxel) for s in scans])
    print(f"{voxel:5d} {t.mean():9.1f} {t.std():7.1f} {np.mean(t > 0):9.2f} |"
          f" {p.mean():13.1f} {p.std():4.1f}")
# voxel  thr mean  thr sd  detected | integral mean  sd      (true 50 um)
#     5      50.0     0.7      1.00 |          50.1  1.2
#    10      50.0     2.6      1.00 |          50.0  1.8
#    20      49.6    10.0      1.00 |          50.1  2.6
#    30      49.5    14.3      1.00 |          49.9  3.4
#    50      29.4    24.6      0.59 |          49.9  4.9
#   100       0.0     0.0      0.00 |          49.6  7.1
```

Three regimes appear. With five or more voxels across the plate, thresholding is accurate. With two to three, it is unbiased on average but its per-specimen spread is a fifth to nearly a third of the thickness itself. At one voxel across, the plate is lost in two scans of five, and beyond that it does not exist. The integral estimator stays unbiased throughout, because total signal is conserved under blurring and averaging; its cost is that the pure-tissue intensities must be known and the structure must be isolated from its neighbours. Real structures fail in the same order. In mouse vertebral trabecular bone scanned at 6 to 30 µm, connectivity density, trabecular thickness and tissue mineral density depended strongly on voxel size, while trabecular number and separation were stable up to 20 µm; at 30 µm, about the thickness of a mouse trabecula, results were poor throughout (Christiansen, *Bone Rep.* 2016). The same study found that two reasonable threshold rules agreed at small voxels and diverged at large ones, so the segmentation choice matters most exactly where the data are weakest.

## Intensity correction

### Bias fields

Receive-coil sensitivity and dielectric effects multiply an MRI volume by a smooth field, so white matter near the coil can be brighter than white matter at the centre of the head. The model is $v(x) = u(x) f(x) + n(x)$, additive after a logarithm once noise is ignored. N3 exploits the fact that convolving the log-intensity histogram with the distribution of the field blurs it: the method iteratively seeks the smooth field that maximizes the high-frequency content of the corrected histogram. N4 keeps the principle and replaces the smoothing step with a fast multi-resolution B-spline fit (Tustison et al., *IEEE Trans. Med. Imaging* 2010), and is the default in current pipelines.

The ambiguity is intrinsic. Any smooth biological gradient, such as the change in cortical myelination from primary to association areas, is indistinguishable from bias at the same spatial scale, and a spline mesh that is too fine removes it. The final knot spacing is therefore a statement about the smallest gradient regarded as real.

### Normalization across scans

Because MRI units are arbitrary, scans must be put on a common scale before intensities are compared or averaged. Options run from *z*-scoring within a brain mask, through matching histogram landmarks, to normalizing on a reference tissue such as normal-appearing white matter. Each assumes something is constant across subjects. Whole-brain *z*-scoring assumes tissue proportions are constant, which is false under atrophy or across development: a brain with enlarged ventricles has a lower mean, so its white matter is scaled up. Similarity metrics that are invariant to local intensity changes reduce the dependence on this step (Ch. 522), and learned methods trained on fixed preprocessing increase it (Ch. 525).

Intensity correction operates on images. Differences between scanners that survive into derived measurements are handled statistically on the measurements (Ch. 529).

## Artefacts that imitate biology

Noise widens confidence intervals. Artefacts correlated with the variable of interest create effects. Head motion is the established case: in twelve healthy volunteers scanned while still and while moving on instruction, estimated cortical grey-matter volume fell by roughly 0.7% per mm/min of motion, and the effect remained significant after scans failing a rigorous quality check were removed (Reuter et al., *NeuroImage* 2015). Since children, older adults and patients with movement disorders move more, motion produces apparent atrophy in those groups.

Acquisition parameters act the same way. Changing from an anisotropic to an isotropic MRI sequence left test–retest reliability high for most measures and introduced significant bias in thickness across all cortical regions (Wonderlick et al., *NeuroImage* 2009). High reliability within each sequence gave no warning that the two could not be pooled.

Across modalities the picture is better for gross surface geometry than for fine structure. For four human pelves, clinical CT, structured light and photogrammetry agreed to an average of 100 to 200 µm, although only one of thirteen photogrammetry packages produced usable complete models (Waltenberger et al., *Am. J. Phys. Anthropol.* 2021). For the crania of a very small rodent, a surface scanner reproduced sexual-dimorphism classification from micro-CT but with lower repeatability, and its authors advise extreme caution with the asymmetric component of shape (Marcy et al., *PeerJ* 2018). Large differences survive a change of instrument; small ones, asymmetry above all, do not.

## Public collections and their terms

Access terms determine what an analysis can become, since a model trained on restricted data may not be redistributable (Ch. 498).

- **Open by default.** OpenNeuro releases BIDS datasets under a CC0 public-domain dedication (Markiewicz et al., *eLife* 2021). Atlas resources such as CCFv3 and the developmental framework are downloadable (Ch. 528).
- **Open to registered users under agreement.** Clinical and ageing cohorts typically require a data-use agreement, review of the scientific question, and in some cases authorship or acknowledgement terms. Biobank-scale imaging with linked genotypes is accessed by application and analysed on the provider's platform (Ch. 530).
- **Per-item terms.** Museum scan repositories attach terms to each media file. The openVertebrate project had deposited more than 29,000 media files from over 13,000 specimens by November 2023, with institutions choosing between Creative Commons licences and contractual user agreements, partly because machine-generated CT data may not qualify for copyright in the United States (Blackburn et al., *BioScience* 2024). A comparative dataset assembled from such sources (Ch. 534) needs a licence column, not a licence statement.

Facial surfaces reconstructed from head MRI can identify people (Ch. 493). Defacing is standard before release and is itself a processing step: it removes voxels that some skull-stripping and registration tools use, so defaced and intact scans should not be mixed within one analysis.

## What the acquisition bounds

The smallest anatomical difference a study can detect is bounded below by three quantities fixed before any algorithm runs.

**Sampling.** Boundary position within a voxel is recoverable only through partial-volume intensity, and only while the structure is wider than about two voxels.

**Point spread.** Features narrower than the blur are attenuated regardless of voxel size.

**Preparation and acquisition variance.** Shrinkage, motion and sequence differences enter as variance if random with respect to group and as bias if not.

Averaging over subjects reduces the random part of each and none of the systematic part. A genetic study with a very large sample and a scanner change halfway through recruitment has high power to detect the scanner. The practical consequence is an order of operations: verify geometry, record the native resolution, compare acquisition parameters between groups, and only then compute shape.
