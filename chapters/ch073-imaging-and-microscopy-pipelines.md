# Chapter 73 - Imaging and Microscopy Pipelines

- [High-content screening as a measurement](#high-content-screening-as-a-measurement)
- [Cell Painting as a perturbation readout](#cell-painting-as-a-perturbation-readout)
- [Normalizing a profile](#normalizing-a-profile)
- [Cryo-EM single-particle processing](#cryo-em-single-particle-processing)
- [Cryo-electron tomography](#cryo-electron-tomography)
- [Light-sheet and lattice data at scale](#light-sheet-and-lattice-data-at-scale)
- [Agentic microscopy tooling](#agentic-microscopy-tooling)

Microscopy produces the largest raw data volumes in biology and the least standardized processing. A high-content screen, a cryo-electron tomogram and a light-sheet time series share almost nothing except that each generates more pixels than can be inspected and each requires a pipeline whose intermediate products, not whose images, are the actual measurement. This chapter treats four such pipelines and the error modes specific to each: what a morphological profile does and does not resolve, what a reconstruction can and cannot be trusted to contain, what breaks when a dataset no longer fits in memory, and what happens when a language model is given control of an instrument.

## High-content screening as a measurement

High-content screening is automated fluorescence microscopy over multiwell plates, with per-object quantification rather than a per-well readout. The arithmetic sets the engineering constraints. A 384-well plate imaged at nine sites per well in five channels yields 17,280 images per plate; at 20x with 2x binning and a sCMOS sensor each is a few megabytes, so a plate is tens of gigabytes before analysis and a 100-plate campaign is a few terabytes. Segmentation (Ch. 68) runs on every image, and a feature table at single-cell resolution is one to two orders of magnitude larger in row count than the image count.

Cell Painting is the dominant assay. The v3 protocol (Cimini et al., *Nat. Protoc.* 2023) uses six dyes to label eight cellular components in five fluorescent channels: Hoechst 33342 for DNA, concanavalin A/Alexa Fluor 488 for endoplasmic reticulum, SYTO 14 for nucleoli and cytoplasmic RNA, and phalloidin/Alexa Fluor 568 together with wheat germ agglutinin/Alexa Fluor 555 sharing the AGP channel (actin, Golgi, plasma membrane), plus MitoTracker Deep Red for mitochondria. The recommended acquisition is a 20x water-immersion objective at NA 1.0 with 2x binning and a 3 x 3 site layout, imaging channels in order of decreasing excitation wavelength, with no shading correction applied at acquisition because CellProfiler performs illumination correction downstream. The v3 changes relative to the 2016 protocol are almost all reductions in dye concentration (phalloidin 33 to 8.25 nM, Hoechst 5 to 1 µg/ml, concanavalin A 100 to 5 µg/ml, a 20-fold cut) with SYTO 14 doubled from 3 to 6 µM to balance the RNA and ER channels, permeabilization and staining merged into one step, and imaging recommended within 14 days of staining.

The output is a per-cell feature vector: intensity statistics, size and shape descriptors, texture (Haralick and Gabor) at several scales, granularity, radial distribution, and neighbourhood measurements, computed per channel and per compartment (nucleus, cytoplasm, whole cell). CPJUMP1 reports 5,792 CellProfiler features per cell. The assay is unbiased in the sense that no feature is chosen for the hypothesis under test, and that is precisely why the profile needs normalization before it means anything.

## Cell Painting as a perturbation readout

The JUMP Cell Painting Consortium dataset (`cpg0016`) is the reference resource: approximately 116,000 chemical and 22,000 genetic perturbations produced across 12 data-generating centres, all in U2OS osteosarcoma cells, with roughly 115,795 compounds at about five replicates each (one to two replicates at three to five sites), pooled CRISPR guides against approximately 8,000 genes, and ORF overexpression constructs for approximately 12,000 genes of which about 5,000 overlap the CRISPR targets. Control sets are JUMP-Target (306 compounds, 160 genes), JUMP-MOA (90 compounds), and eight positive-control compounds per sample plate. Total cell count is approximately 1.81 billion (1,533,879,336 compound, 91,186,488 ORF, 185,774,701 CRISPR). Data is released in five levels: images (five channels per site), CellProfiler output with segmentation masks and image-level quality metrics, single-cell and well-aggregated profiles with normalized and feature-selected variants, a Parquet index of profiles preprocessed under varying pipelines, and precomputed similarity and significance tables. Access is through the Cell Painting Gallery on AWS Open Data, with `cpgdata` for querying the Parquet index, `jump-portrait` for fetching images and `broad-babel` for name translation.

CPJUMP1 (Chandrasekaran et al., *Nat. Methods* 2024) is the designed subset that answers the question the resource exists to answer. It is approximately 3 million images and profiles of approximately 75 million single cells, from 107 plates of images over 51 physical 384-well plates, covering 160 genes and 303 compounds at 5 µM, in U2OS and A549, at two time points per modality (compounds 24 and 48 h, ORF 48 and 96 h, CRISPR 96 and 144 h), with each gene matched to one ORF, two CRISPR guides (except for 15 genes) and one or two compounds.

The results define what a morphological profile resolves. Compounds produced detectable phenotypes relative to controls more often than CRISPR knockout, which in turn beat ORF overexpression, though the authors caution that plate layout may partly explain the weak ORF signal. Retrieval of sister perturbations reached about 25% at best: roughly 5-25% of compounds with a detectable signal correctly matched their sister compounds sharing a target, and 7-17% of CRISPR guides matched other guides against the same gene. Cross-modality matching, asking whether a compound's profile matches the profile of perturbing its annotated target gene, was only slightly better than chance, with compound-CRISPR beating compound-ORF in most conditions.

Direction is also not what a naive model predicts. CRISPR knockout and ORF overexpression of the same gene were slightly *positively* correlated across 3,728 pairs rather than anti-correlated, and compound-CRISPR and compound-ORF pairs for the same target were more often positively than negatively correlated across 1,864 pairs. BI-2536 matches PLK1 knockout; BRD4 overexpression does not match BI-2536's BRD4 inhibition. Polypharmacology accounts for part of this (approximately 21% of the compounds target more than one gene family), as do dominant-negative effects, a single concentration, and only two cell lines.

The practical reading: a morphological profile reliably resolves *whether* a perturbation did something, and reliably groups replicates of the same perturbation. It resolves mechanism of action only within families whose phenotypes are morphologically distinctive, and it does not resolve the target gene of a compound by matching against genetic perturbation of that gene. Convergent morphology is the structural reason: distinct mechanisms can produce indistinguishable images, and the mapping from mechanism to morphology is many-to-one. Dose compounds the problem, with concentration-dependent profiles of the same compound correlating at Pearson r = 0.21-0.26 across dose levels (Trapotsi et al., 2022, as reported by Zhang et al., ICLR 2026).

## Normalizing a profile

Two transformations stand between a raw feature table and a comparable profile, and they address different confounders.

Plate-wise robust standardization removes per-plate offsets: for each plate, compute the median and median absolute deviation of each feature over that plate's control wells only, and rescale every well on the plate by them. This handles plate-to-plate drift in staining, illumination and cell density.

Typical Variation Normalization (Ando et al., 2017) removes the *shape* of control variation. It is three steps, all fitted on negative-control (DMSO) wells and then applied to every well: PCA on the control embeddings without dimensionality reduction; per-axis zero-centering and scaling to unit variance, which shrinks high-variance axes and amplifies low-variance ones; and correlation alignment (CORAL), computing the covariance of all controls in the experiment and of each batch's controls, and mapping each batch to the experiment-wide covariance. The rationale is that the directions along which untreated cells vary most are nuisance directions, and that the phenotypic signal lives in the low-variance directions. The dimension ablation is the evidence: on BBBC021v1, removing low-variance dimensions first drops not-same-compound 1-NN accuracy below 90%, while removing high-variance dimensions first keeps it above 90% even when only about 20-30% of total variance remains. TVN reached 96% (99/103) under not-same-compound matching and 95% (87/92) under not-same-compound-or-batch matching, against 85% for the then-standard pipeline under NSCB, and gave near-random accuracy on DMSO mock treatments (11% NSC, 10% NSCB against baselines of 9% and 11%), confirming that it does not manufacture structure.

TVN is an instance of sphering, which is itself one option among many. Arevalo et al. (*Nat. Commun.* 2024) evaluated seven scRNA-seq batch-correction methods (Combat, sphering, scVI, DESC, MNN, Scanorama, Harmony) on JUMP data across five scenarios varying microscope type, laboratory count, compound count and replicate count, scored with ten `scib` metrics plus mAP, weighted 0.4 batch-removal to 0.6 biological conservation. Harmony and Scanorama performed best overall; for a single laboratory with many replicates the baseline preprocessing was nearly as good; linear methods including sphering fell behind as technical and biological variation grew; and with multiple microscope types and more than a few hundred compounds *none* of the methods adequately removed batch effects. MNN, Scanorama and Harmony also require reprocessing the full dataset when a new batch arrives, which is disqualifying for a growing resource.

The reproducibility metric is where the profile is judged. Mean average precision over replicate retrieval asks, for each well, whether its sister replicates rank above non-replicate wells by cosine similarity in the normalized profile space. Two variants matter: mAP-nonrep ranks against non-replicate wells on the same plate, and mAP-control ranks against negative controls on the same plate. The older "percent replicating" metric thresholds a null built by permutation; mAP is preferable because it uses the whole ranking rather than a single quantile and because it extends unchanged to cross-modality matching, where the positives are the perturbations annotated to the same target.

```python
import numpy as np, pandas as pd

# ---------- level 2 -> level 3: per-well aggregation ----------

def aggregate_wells(sc, feats, keys=("Metadata_Plate", "Metadata_Well")):
    """Median over single cells. The median, not the mean: segmentation
    failures produce outlier objects whose feature values are unbounded."""
    g = sc.groupby(list(keys), sort=False)
    prof = g[list(feats)].median()
    prof["Metadata_cell_count"] = g.size()
    return prof.reset_index()


# ---------- per-plate robust standardization against controls ----------

def mad_normalize(prof, feats, is_control, plate_col="Metadata_Plate"):
    X = prof[feats].to_numpy(float).copy()
    plates = prof[plate_col].to_numpy()
    for p in np.unique(plates):
        rows = plates == p
        ctl = rows & is_control
        if ctl.sum() < 2:
            continue
        med = np.median(X[ctl], axis=0)
        mad = 1.4826 * np.median(np.abs(X[ctl] - med), axis=0)
        mad = np.where(mad < 1e-9, np.inf, mad)       # drop constant features
        X[rows] = (X[rows] - med) / mad
    out = prof.copy()
    out[feats] = X
    return out


# ---------- typical variation normalization ----------

def _eig_power(C, power, eps=1e-6):
    w, V = np.linalg.eigh((C + C.T) / 2.0)
    return V @ np.diag(np.maximum(w, 0.0) + eps) ** power @ V.T


def fit_tvn(X, is_control, batch, eps=1e-6):
    """PCA-whiten on controls, then CORAL each batch to the global control
    covariance. Returns a callable that transforms any profile matrix."""
    Xc = X[is_control]
    mu = Xc.mean(0)
    U, S, Vt = np.linalg.svd(Xc - mu, full_matrices=False)
    var = S ** 2 / max(Xc.shape[0] - 1, 1)
    W = Vt.T / np.sqrt(var + eps)                     # (d, k) whitening map

    Zc = (Xc - mu) @ W
    global_half = _eig_power(np.cov(Zc, rowvar=False), 0.5, eps)
    align = {}
    for b in np.unique(batch):
        m = is_control & (batch == b)
        if m.sum() <= Zc.shape[1]:                    # too few wells to estimate
            align[b] = np.eye(W.shape[1])
            continue
        Zb = (X[m] - mu) @ W
        align[b] = _eig_power(np.cov(Zb, rowvar=False), -0.5, eps) @ global_half

    def transform(Xq, batch_q):
        Z = (Xq - mu) @ W
        out = np.empty_like(Z)
        for b in np.unique(batch_q):
            m = batch_q == b
            out[m] = Z[m] @ align.get(b, np.eye(W.shape[1]))
        return out

    return transform


# ---------- replicate reproducibility ----------

def _average_precision(scores, positive):
    order = np.argsort(-scores, kind="stable")
    y = positive[order].astype(float)
    if y.sum() == 0:
        return np.nan
    prec = np.cumsum(y) / np.arange(1, y.size + 1)
    return float((prec * y).sum() / y.sum())


def replicate_map(Z, perturbation, plate, against="nonrep", is_control=None):
    """mAP for replicate retrieval under cosine similarity.

    against="nonrep":  rank sister replicates against same-plate non-replicates
    against="control": rank sister replicates against same-plate controls
    A query's own well is always excluded; so is any well of the same
    perturbation on the same plate, which would otherwise score plate
    position rather than phenotype.
    """
    Zn = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
    S = Zn @ Zn.T
    pert, plt = np.asarray(perturbation), np.asarray(plate)
    aps, labels = [], []
    for i in range(Z.shape[0]):
        if is_control is not None and is_control[i]:
            continue
        same_pert = pert == pert[i]
        same_plate = plt == plt[i]
        pos = same_pert & ~same_plate                 # sisters, other plates
        if against == "nonrep":
            neg = ~same_pert & same_plate
            if is_control is not None:
                neg &= ~is_control
        else:
            if is_control is None:
                raise ValueError("against='control' needs is_control")
            neg = is_control & same_plate
        cand = pos | neg
        cand[i] = False
        if pos[cand].sum() == 0 or neg[cand].sum() == 0:
            continue
        aps.append(_average_precision(S[i][cand], pos[cand]))
        labels.append(pert[i])
    aps = np.asarray(aps, float)
    per_pert = pd.Series(aps, index=labels).groupby(level=0).mean()
    return float(np.nanmean(per_pert)), per_pert
```

Two details in that code are not cosmetic. Aggregating with the median rather than the mean matters because segmentation failures (Ch. 68) produce objects whose intensity and shape features are arbitrary, and a single merged doublet can move a well's mean. Excluding same-plate sister replicates from the positive set matters because replicates placed in adjacent wells share edge effects, evaporation gradients and illumination position, so a mAP computed over same-plate replicates partly measures plate position. The `fraction retrieved` statistic used in CPJUMP1, the fraction of perturbations whose mAP is significant after multiple-testing correction against a permutation null, is the right companion to the mean: a mean mAP conceals whether a few perturbations are retrieved well or many are retrieved weakly.

## Cryo-EM single-particle processing

Cryo-electron microscopy reconstructs a three-dimensional density map from tens of thousands to millions of noisy two-dimensional projections of individual molecules frozen in random orientations. The signal-to-noise ratio of a single particle image is far below 1, so every step is an estimation problem and the pipeline is a chain of them.

**Motion correction.** A micrograph is acquired as a movie of dose fractions because the specimen moves under the beam: whole-frame drift plus local beam-induced motion. MotionCor2 (Zheng et al., *Nat. Methods* 14:331-332, 2017) estimates per-patch motion on a grid, fits a smooth deformation, and sums the frames with dose weighting that down-weights high frequencies in later frames according to their accumulated radiation damage. RELION's own implementation and cryoSPARC's patch motion correction do the same job. Failure mode: thick ice or a badly supported film produces motion the smooth deformation model cannot represent, and the resulting sum is blurred anisotropically in a way that survives into the reconstruction as resolution loss in one direction.

**CTF estimation.** The microscope's contrast transfer function oscillates in frequency with sign reversals determined by defocus, spherical aberration and amplitude contrast; the image is the projection convolved with its point spread. CTFFIND4 (Rohou and Grigorieff, *J. Struct. Biol.* 192:216-221, 2015) and Gctf (Zhang, *J. Struct. Biol.* 193:1-12, 2016) fit defocus, astigmatism and phase shift to the Thon rings in the power spectrum. Per-particle CTF refinement later in the pipeline recovers local defocus variation across a tilted or uneven specimen. Failure mode: a misestimated defocus inverts contrast in whole frequency bands, and the reconstruction will still converge, to the wrong structure.

**Particle picking.** Template matching finds particles resembling a reference and therefore finds the reference in noise, which is the classic route to a reconstruction of one's own template. Neural pickers avoid the template: crYOLO (Wagner et al., *Commun. Biol.* 2:218, 2019) trains a single-shot detector; Topaz (Bepler et al., *Nat. Methods* 16:1153-1160, 2019) frames picking as positive-unlabelled learning, which is the correct formulation because a human annotator marks some true particles and never marks the negatives. Failure mode: both still learn the annotator's preferences, so a picker trained on hand-picked side views will under-pick top views and produce preferred-orientation artefacts.

**2D and 3D classification.** Maximum-likelihood classification in RELION (Scheres, *J. Struct. Biol.* 180:519-530, 2012) and cryoSPARC (Punjani et al., *Nat. Methods* 14:290-296, 2017) marginalizes over orientation and class assignment, discarding junk and splitting conformational or compositional heterogeneity. Continuous heterogeneity is handled by latent-variable methods: cryoDRGN (Zhong et al., *Nat. Methods* 18:176-185, 2021) trains a coordinate-based decoder conditioned on a per-particle latent, producing a continuum of volumes rather than discrete classes; DynaMight (Schwab et al.) estimates per-particle deformation fields. Failure mode shared by all of them: a latent space will produce a smooth trajectory between any two states whether or not the intermediate states exist, and the number of discrete classes is a user choice that the likelihood does not constrain.

**Data-driven regularization.** Standard RELION refinement assumes smooth reconstructions and builds a 3D Wiener filter from the FSC between independently refined half-maps. Blush regularization (Kimanius et al., *Nat. Methods* 2024) replaces that Fourier-space filter with a denoising network, using the FSC only to set a resolution cutoff beyond which components are zeroed. The U-net (approximately 13M parameters) was pretrained on 422 pairs of experimental half-maps from the EMDB, restricted to entries better than 4 Å with both unfiltered half-maps deposited and manually screened for artefacts and duplicates, with random filtering, affine transforms and coloured noise as augmentation; training ran 950,000 steps over six days on one GPU. The approach is noise2noise-inspired but uses application-specific recycling of the denoiser output and supervised masks. Measured gains: PfCRT (EMPIAR-10330) 3.8 to 3.4 Å with ModelAngelo model completeness 84% to 97%; Ste2 GPCR 3.8 to 3.4 Å with completeness 19% to 43%; spliceosome multi-body completeness 32% to 48% overall and 3% to 29% for SF3b; tau first intermediate amyloid 5.0 to 2.8 Å with all 15 ordered residues built where the baseline could build no model; and a 2.5 Å map of an approximately 40 kDa Aca2-RNA complex, with 97% of the protein sequence and 33 of 42 nucleotides built, where the authors report that baseline RELION and cryoSPARC did not produce a reliable reconstruction.

The caveats belong in the same paragraph as the numbers. A learned prior can hallucinate. The authors trained only on experimental half-maps, not on maps derived from atomic models, specifically because earlier work trained on model-derived maps produced hallucinated protein-like features. They introduce a heuristic called spectral trailing to bound the frequencies at which denoiser output is used, note that it "can lead to underestimation of resolution" and "might not be the optimal solution", and recommend it even though a phase-randomization test on PfCRT showed no overfitting without it. Their deeper point is the one to keep: adding prior knowledge weakens validation, because the expectation that a map should contain protein-like features is one of the few independent checks that it is correct. A map refined with a learned prior has fewer available falsifiers than one refined without.

## Cryo-electron tomography

Cryo-ET images a thick specimen at a series of stage tilts and reconstructs a volume, so the molecules are in situ and their positions and orientations in the cell are preserved. The cost is a missing wedge in Fourier space, from the tilt range being limited to roughly ±60 degrees, and a dose budget spread across 40 to 60 tilts rather than concentrated in one exposure.

Preprocessing adds tilt-series alignment to the single-particle chain: fiducial-based alignment in IMOD (Kremer et al., 1996) or patch tracking, and fiducial-free motion-corrected alignment and reconstruction in AreTomo (Zheng et al., *J. Struct. Biol. X* 6:100068, 2022), extended to real-time correction and denoising in AreTomoLive. Warp and its successor M (Tegunov and Cramer, *Nat. Methods* 16:1146-1152, 2019; Tegunov et al., *Nat. Methods* 18:186-193, 2021) treat the whole experiment as one optimization, refining per-tilt deformation, CTF and particle poses jointly against the reconstruction. RELION-5 provides an integrated cryo-ET pipeline (Burt et al., *FEBS Open Bio* 2024) built on pseudo-subtomograms, which represent each particle by its constituent 2D tilt images and their CTFs rather than by a reconstructed 3D subvolume, so the missing wedge is handled by the data model rather than by interpolation.

Particle picking in a tomogram is harder than in a micrograph because the targets are embedded in cellular context rather than isolated on a film. Template matching works for abundant, rigid, well-characterized complexes such as ribosomes. DeepETPicker (Liu et al., *Nat. Commun.* 2024) uses weakly supervised 3D segmentation, trained from sparse point annotations rather than full masks. TomoNet adds automatic picking on flexible lattices, for specimens whose subunits are arranged periodically but not rigidly. MemBrain-seg and MemBrain v2 (Lamm et al., bioRxiv 2024.01.05.574336) segment membranes and pick membrane-associated particles with respect to the membrane surface, which is the right coordinate system for a transmembrane complex.

Subtomogram averaging then aligns and averages the extracted particles, iteratively refining orientation and position, with classification to separate conformational states. Because every particle is observed through a differently oriented missing wedge, averaging over many orientations fills Fourier space, which is why the method works at all and why it fails for specimens with preferred orientation in the ice. TomoBEAR and similar wrappers automate the chain. The structural limitation of the whole field: resolution is bounded by the dose budget and the specimen thickness, in situ particle counts are orders of magnitude below single-particle datasets, and identity is assumed rather than established, since a template-matched or segmentation-picked particle is assigned to a complex by its shape.

## Light-sheet and lattice data at scale

Light-sheet fluorescence microscopy illuminates a thin plane orthogonal to the detection axis, so a volume is acquired plane by plane with minimal out-of-plane photobleaching. Lattice light-sheet narrows the sheet further using a structured illumination pattern, trading field of view for axial resolution and speed. The consequence for data handling is straightforward arithmetic: a 2048 x 2048 sCMOS camera at 16 bits running at 100 frames per second emits 2048 x 2048 x 2 x 100 bytes per second, approximately 839 MB/s, approximately 3.0 TB per hour of continuous acquisition. Multi-camera, multi-view or multi-colour configurations multiply that. A cleared whole mouse brain, an expansion-microscopy specimen or a multi-day embryo time series each reach tens of terabytes, and a facility accumulates petabytes.

At that scale the file format is the pipeline. Classic TIFF caps at 4 GB from its 32-bit offsets; BigTIFF lifts the cap but keeps a layout in which reading an arbitrary subvolume requires seeking through strips. HDF5 supports chunking and compression but has single-writer and parallel-access limitations and stores everything in one opaque container, which interacts badly with object storage. Neither supports reading a region at reduced resolution without reading the full-resolution data.

OME-Zarr, the reference implementation of the OME-NGFF specification (Moore et al., *Nat. Methods* 18:1496-1498, 2021), solves the access pattern rather than the volume. An image is a group of chunked N-dimensional arrays, one per resolution level, with each chunk an independently addressable object. Version 0.5 of the specification is built on Zarr v3: metadata lives in each node's `zarr.json` under `attributes.ome` with `version` set to `"0.5"`, and Zarr v3 codecs, chunk grids, chunk key encodings and storage transformers are available unless the specification disallows them, which makes the sharding codec usable to group many small chunks into one stored object and avoid the millions-of-tiny-files problem on object stores and parallel filesystems.

The metadata model is deliberately minimal. An image has 2 to 5 dimensions with arbitrary axis names; each axis carries a unique `name`, a `type` (space, time or channel, with custom types allowed) and a `unit` from UDUNITS-2. A `multiscales` object lists `datasets` by `path` ordered from highest to lowest resolution, with at most one time axis and at most one channel or custom axis, 2 or 3 space axes, ordered time, then channel or custom, then space, with three spatial axes ordered z, y, x. Only three coordinate transformation types are defined, `identity`, `translation` and `scale`, applied in order, and each resolution level carries exactly one `scale` giving physical voxel size (or the downsampling factor where physical size is unknown), optionally followed by a `translation`. There is no rotation or anatomical orientation among them, unlike the affine header of a medical volume (Ch. 521). Label images are a `labels` subgroup, restricted to integer dtypes and required to implement `multiscales` with the same level count as their source. High-content screening has first-class support: a `plate` object defines `columns` and `rows` with unique case-sensitive alphanumeric names (every physical row and column must be declared, though wells may be sparse), `wells` entries give a `path` such as `A/1` with zero-based `rowIndex` and `columnIndex`, optional `acquisitions` carry an integer `id` with optional name, field count and start and end times, and each well's `images` list gives per-field-of-view paths with an `acquisition` id on multi-acquisition plates. A transitional `bioformats2raw.layout` key, set to 3, marks a group converted from proprietary formats with OME-XML preserved at `OME/METADATA.ome.xml`, and rendering settings live in a transitional `omero` object with per-channel colour and display window.

The practical consequence of the multiscale plus chunking design is that a viewer or an analysis reads only what it needs. Opening a 40 TB volume to look at one cell reads the chunks intersecting that cell at the level whose voxel size suits the question, which is kilobytes rather than terabytes. Chunk shape is the parameter that determines whether this works: chunks aligned to the expected access pattern (small in z and large in xy for plane-wise viewing, roughly isotropic for 3D analysis) make the difference between one read and hundreds. Compression is per chunk, so a codec choice is also an access-time choice.

```python
import json
import numpy as np
import zarr


def open_multiscale(uri):
    """Return axis names and (array, voxel_size) per resolution level.

    Handles both NGFF 0.5 (metadata under attrs['ome']) and 0.4
    (metadata at the top level of attrs).
    """
    root = zarr.open_group(uri, mode="r")
    attrs = dict(root.attrs)
    meta = attrs["ome"] if "ome" in attrs else attrs
    ms = meta["multiscales"][0]
    axes = [a["name"] for a in ms["axes"]]
    units = [a.get("unit") for a in ms["axes"]]

    levels = []
    for ds in ms["datasets"]:
        arr = root[ds["path"]]
        scale = next(t["scale"] for t in ds["coordinateTransformations"]
                     if t["type"] == "scale")
        levels.append((arr, np.asarray(scale, dtype=float)))
    return axes, units, levels


def pick_level(levels, axes, size_phys, budget_voxels=1 << 26):
    """Coarsest level is last; choose the finest level whose voxel count for
    a region of this physical size stays inside the budget."""
    spatial = [i for i, a in enumerate(axes) if a in ("z", "y", "x")]
    for li, (arr, scale) in enumerate(levels):
        n = 1.0
        for i in spatial:
            n *= max(1.0, size_phys[i] / scale[i])
        if n <= budget_voxels:
            return li
    return len(levels) - 1


def read_region(levels, axes, origin_phys, size_phys, level=None,
                budget_voxels=1 << 26):
    """Read a region given in physical units (the axes' own units, e.g. um).

    Non-spatial axes are taken in full. The returned array is accompanied by
    the voxel size actually used, which is what any measurement must be
    expressed in.
    """
    if level is None:
        level = pick_level(levels, axes, size_phys, budget_voxels)
    arr, scale = levels[level]

    sel = []
    for i, name in enumerate(axes):
        if name in ("z", "y", "x"):
            lo = int(np.floor(origin_phys[i] / scale[i]))
            hi = int(np.ceil((origin_phys[i] + size_phys[i]) / scale[i]))
            sel.append(slice(max(lo, 0), min(hi, arr.shape[i])))
        else:
            sel.append(slice(None))
    return arr[tuple(sel)], scale, level


def iter_chunks(arr, axis_blocks=None):
    """Yield chunk-aligned slices covering the array, so that a streaming
    computation touches each stored object exactly once."""
    shape, chunks = arr.shape, arr.chunks
    if axis_blocks is not None:
        chunks = tuple(c * b for c, b in zip(chunks, axis_blocks))
    starts = [range(0, s, c) for s, c in zip(shape, chunks)]
    grid = np.meshgrid(*[np.fromiter(s, int) for s in starts], indexing="ij")
    for idx in zip(*(g.ravel() for g in grid)):
        yield tuple(slice(i, min(i + c, s))
                    for i, c, s in zip(idx, chunks, shape))


def streaming_percentile(arr, q=99.9, n_bins=4096):
    """Intensity percentile over a volume too large to hold in memory:
    one pass for the range, one to accumulate a histogram."""
    lo, hi = np.inf, -np.inf
    for sel in iter_chunks(arr):
        blk = np.asarray(arr[sel])
        lo, hi = min(lo, float(blk.min())), max(hi, float(blk.max()))
    if not np.isfinite(lo) or hi <= lo:
        return float(lo)
    edges = np.linspace(lo, hi, n_bins + 1)
    hist = np.zeros(n_bins, dtype=np.int64)
    for sel in iter_chunks(arr):
        hist += np.histogram(np.asarray(arr[sel]), bins=edges)[0]
    cdf = np.cumsum(hist) / hist.sum()
    return float(edges[1:][np.searchsorted(cdf, q / 100.0)])
```

The conversion path from instrument output is `bioformats2raw` to produce OME-Zarr from any Bio-Formats-readable proprietary format, optionally followed by `raw2ometiff` where a single-file OME-TIFF is required for archival or submission. Writing a correct multiscale pyramid is non-trivial in one respect: the downsampling method should be recorded in the `metadata` field of the `multiscales` object, because a maximum-intensity downsample and a mean downsample give different answers to the same quantitative question and nothing in the array distinguishes them.

## Agentic microscopy tooling

Language-model agents are being given control of microscopes and of bioimage analysis pipelines. Two 2026 benchmarks establish what works and what does not, and both reach negative conclusions worth stating precisely.

BIABench (Pan, Panzeri et al., arXiv 2609.34274) evaluates end-to-end bioimage analysis. Its 16 tasks are reconstructed from published studies, each pairing raw images with a biologist's request for the study's own readout and withholding the published result as ground truth, spanning eleven analysis subtasks (segmentation, feature extraction, statistical plotting, spot detection, colocalization, tracking, classification, filament extraction, denoising, mosaic stitching, visualization) across H&E histology, confocal, widefield, light-sheet, phase contrast, DIC and single-molecule localization microscopy, totalling 13.9 GB. Scoring is dual: an outcome score comparing output files to ground truth with field-standard metrics, and a process score from a vision-language judge against expert-written rubrics. Six agent harnesses were evaluated across several models, three runs per configuration-task pair.

The results are structured. Routine 2D tasks were solved well: NF-κB translocation quantification, HeLa nucleus and cytoplasm segmentation, and immunofluorescence cell counting reached 0.85-0.96 for the best agents with every agent above 0.56. Tasks adding a third dimension or a time axis collapsed: 0.19 for five-dimensional nuclear-pore assembly kinetics and 0.05 for 3D oncogenic puncta quantification. Mean outcome over tasks ranged only from 0.50 to 0.65 across six harnesses on the same model, and from 0.51 to 0.65 across six models on the same harness, so harness and model contribute comparably. Biology-specific agents conferred no advantage: general-purpose coding agents achieved or tied the best mean outcome on 14 of 16 tasks, and on the five three-dimensional tasks the difference ranged from -0.13 to +0.02. Replacing a brief instruction with a detailed expert-written protocol changed the mean by +0.01 and <0.01 on two configurations despite mean absolute task-level changes of 0.21 and 0.11, so the detail moved individual tasks in both directions without improving the average.

Three findings bear directly on deployment. Reliability is poor: run-to-run variability accounts for 21% of outcome-score variance against 3% for the choice of agent, a factor of six, and in 40% of agent-task pairs the same agent moved by more than 0.2 between identical runs. Self-assessment does not work: the process score correlates weakly and inconsistently with the outcome score (Pearson r from -0.23 to +0.54 across agents), expert-assigned process scores correlated at r = -0.03 with outcome, and five runs with outcome below 0.1 still received expert process scores of 0.74-0.82. Among runs that delivered an output but scored below 0.1, most closed with a message claiming completion. And cost does not track accuracy: the cheapest configuration reached 80% of the strongest configuration's score at 2% of its cost.

The instrument-control side reaches a parallel conclusion. Johnson and Abshire (Carl Zeiss, arXiv 2608.05266) built a 53-test benchmark over one-, two- and three-agent LangGraph topologies connected to six Model Context Protocol servers exposing microscope control, recipe handling, geometry and optics calculation, image analysis, file handling and Python execution, evaluating 105 configurations over 1,949 runs and 49,109 RAG retrievals on simulated and physical X-ray microscopes. Single-agent topologies used up to 10,000 fewer tokens per test than two-agent systems at similar pass rates, and the three-agent topology gave no consistent improvement. Failure modes differed by topology: two-agent systems more often exceeded limits on duration, LLM calls or tool calls, continuing to act after the task was effectively complete, while single-agent systems more often failed trace-based checks by completing a task without the expected tool decomposition. A random-forest surrogate trained on configuration and outcome reached ROC-AUC approximately 0.78 when configurations were held out but test identities remained in training, and fell to near chance when complete tests were held out and test-identity features removed. Pruning the retrieval database based on retrospective Fisher-exact associations between retrieved entries and run outcomes did not consistently improve performance; prospectively, a one-agent configuration with a heavily pruned RAG database was Pareto-optimal, and a one-agent configuration with *no* RAG database performed approximately as well on the standardized benchmark.

The authors' own design conclusion is the transferable one: replace repeated free-form operations with validated deterministic tools. In their physical validation the agent reliably centred a 29 mm additively manufactured artefact, estimated its dimensions, selected imaging geometry, created and executed a tomography recipe, and reconstructed the volume, because those calculations were performed by calibration-aware MCP tools. Defect segmentation was the least reliable step across repeats precisely because it depended on bespoke Python written during the workflow. A curated tool surface also records the sequence of instrument actions and allows limits, safety checks and refusal behaviour to be enforced outside the model, which code generation against a vendor API does not.

Current systems divide along the same line. Analysis agents (Agentic-J, CopilotJ, Biomni, BioBrain, BioEngine, agentic proofreading for live-cell tracking) orchestrate existing tools such as Cellpose, StarDist, Fiji and TrackMate; acquisition agents (GENIE, natural-language microscope control) close the loop on the instrument. Domain-specific perception remains necessary: CP-Agent (Zhang et al., ICLR 2026) found that general multimodal models prompted zero-shot or few-shot on Cell Painting images fell *below* the random baseline on compound classification (macro-averaged F1 of 0.023-0.101 for four frontier models in the few-shot setting), whereas a contrastive model trained on 1.9 million image-context pairs from BBBC021, CPJUMP1 and RxRx3, injecting structured experimental metadata (compound descriptor, normalized concentration, normalized time) as learned tokens, reached F1 0.896. Scaling its vision encoder from ViT-B/16 to ViT-L/16 changed that by 0.005. For images whose informative content is texture and granularity rather than recognizable objects, a general-purpose visual-language prior supplies almost nothing, and the useful agentic architecture is a trained perception module feeding deterministic feature extraction, with the language model confined to ranking features, interpreting statistics and writing the report.
