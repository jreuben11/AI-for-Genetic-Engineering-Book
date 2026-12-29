# Chapter 68 - Cell Segmentation

- [Instance segmentation from stains](#instance-segmentation-from-stains)
  - [Watershed and its failure mode](#watershed-and-its-failure-mode)
  - [StarDist](#stardist)
  - [Cellpose](#cellpose)
  - [Mesmer](#mesmer)
- [Foundation-model encoders](#foundation-model-encoders)
  - [SAM and its adaptation](#sam-and-its-adaptation)
  - [VISTA2D and VISTA3D](#vista2d-and-vista3d)
  - [CellViT++ and decoupled classification](#cellvit-and-decoupled-classification)
  - [Mask2Former-style decoupling](#mask2former-style-decoupling)
- [Joint staining and transcript models](#joint-staining-and-transcript-models)
  - [RNA2seg](#rna2seg)
- [Transcript-first and segmentation-free methods](#transcript-first-and-segmentation-free-methods)
  - [Baysor](#baysor)
  - [SSAM](#ssam)
  - [Segger](#segger)
- [Segmentation is the dominant error source](#segmentation-is-the-dominant-error-source)
- [Measuring segmentation quality without ground truth](#measuring-segmentation-quality-without-ground-truth)
- [Running the tools](#running-the-tools)
- [Where all of this fails](#where-all-of-this-fails)

Image-based spatial transcriptomics (Ch. 67) returns a point cloud of decoded molecules, each a tuple $(x, y, z, g)$ of position and gene identity, together with one or more stained image channels. Nothing in that output says which molecule belongs to which cell. Producing the cell $\times$ gene matrix that every downstream method consumes requires partitioning the point cloud into cells, and the partition is inferred, not measured.

Two formulations exist. *Image-first* methods segment instance masks from the stains and then assign each molecule to the mask containing it. *Transcript-first* methods model the point cloud directly, treating cell membership as a latent variable, optionally conditioned on an image-derived prior. The distinction matters because the stains and the molecules carry different information: the stains delimit nuclei and membranes but say nothing about transcriptional identity, while the molecules carry identity but are sparse and have no boundary.

## Instance segmentation from stains

### Watershed and its failure mode

The default in early pipelines was a marker-controlled watershed on DAPI: threshold the nuclear channel, take connected components or local intensity maxima as markers, and flood outward. This remains the baseline because it is fast and has no training requirement, but it segments nuclei, not cells. In a tissue where most mRNA is cytoplasmic, assigning molecules by nuclear mask discards the majority of the data; Petukhov et al. (*Nat. Biotechnol.* 2023, bioRxiv 2020.10.05.326777) report that watershed produces systematically smaller cells than either image-based or transcript-based alternatives for exactly this reason, and performs worst on expression-correlation benchmarks. Dilating nuclear masks by a fixed radius, the usual patch, replaces one bias with another: it over-assigns in sparse regions and still cannot separate touching cells.

### StarDist

StarDist (Schmidt et al., MICCAI 2018; Weigert and Schmidt, 2022) predicts, for every pixel, an object probability and a set of $n$ radial distances to the object boundary along fixed angular directions. The predicted shape is therefore a star-convex polygon centred on the pixel, and instance extraction is non-maximum suppression over candidate polygons ranked by object probability. Representing shape as a fixed-length distance vector removes the touching-objects problem that per-pixel semantic segmentation has: two adjacent nuclei produce two high-probability centres with two distinct polygons, with no reliance on a learned boundary class.

The constraint is in the name. A star-convex polygon requires that the whole boundary be visible from the centre, which holds for nuclei and for round cells and fails for neurons, elongated fibroblasts, muscle fibres and any cell with a concave outline. StarDist is therefore the strongest option for nuclear segmentation and a poor one for whole-cell segmentation in most tissue.

### Cellpose

Cellpose (Stringer et al., *Nat. Methods* 2021) removes the shape prior. For each training mask, a vector field is constructed by simulated heat diffusion from a point inside the mask, and the network is trained to regress the normalized gradient of that field, plus a binary cell-probability map. At inference, pixels are advanced by following the predicted flow until they converge; pixels converging to the same fixed point form one instance. Because the representation is a gradient field rather than a parametric outline, arbitrarily concave and elongated shapes are recovered, and the convergence step performs the instance separation.

Cellpose 2 added human-in-the-loop retraining, and Cellpose 3 added an image-restoration front end that denoises, deblurs and upsamples before segmentation, so that one set of weights handles degraded acquisitions.

### Mesmer

Mesmer (Greenwald et al., *Nat. Biotechnol.* 2022) targets multiplexed tissue imaging specifically. It takes a two-channel input, a nuclear channel and a membrane or cytoplasmic channel, and predicts both nuclear and whole-cell masks, trained on TissueNet, an annotation set of over one million labelled cells spanning MIBI-TOF, CODEX, CyCIF, IMC and Vectra acquisitions. The contribution is as much the dataset as the architecture: whole-cell segmentation in tissue is bounded by the availability of consistent whole-cell ground truth, which is far more expensive to produce than nuclear ground truth and far less consistent between annotators.

## Foundation-model encoders

### SAM and its adaptation

The Segment Anything Model (Kirillov et al., ICCV 2023) is a promptable class-agnostic segmenter: a ViT image encoder, a prompt encoder for points, boxes and masks, and a lightweight mask decoder, trained on 1.1 billion masks over 11 million natural images. Applied zero-shot to microscopy it underperforms specialist models, because the training distribution contains almost no densely packed near-identical objects and because "cell" is not a prompt SAM was trained to resolve. Its value is as a pretrained encoder.

Cellpose-SAM (Pachitariu et al., 2025, bioRxiv 2025.04.28.651001) takes that route directly: it keeps the SAM ViT-L image encoder (about 305M of 312M parameters, initialized from SA-1B weights), discards the prompt and mask decoders, and attaches the Cellpose flow prediction to the encoder output with no intermediate module, recovering masks by the usual gradient tracking. Three changes adapt the encoder to microscopy: the input is 256 $\times$ 256 with 8 $\times$ 8 patches rather than 1024 $\times$ 1024 with 16 $\times$ 16 (position embeddings and patch filters subsampled accordingly), SAM's local attention is replaced throughout by global ViT-L attention, and training adds degradations. Training used about 22,826 images with about 3.34 million ROIs. Channel order is randomly permuted during training, making the model channel-order invariant, so a user does not have to declare which channel is nuclear. Cell diameters are sampled over 7.5 to 120 pixels, removing the diameter-estimation step that Cellpose 2 required. Poisson noise, downsampling and (an)isotropic blur are injected, which removes the need for a separate restoration pass.

The reported error rates on the Cellpose test set put the result in context: Cellpose-SAM 0.163, Cellpose 3 0.292, CellSAM 0.328, against a second human annotator scoring 0.257 against the first and an estimated human consensus of 0.128. The gap between 0.163 and 0.128 is the remaining headroom; the gap between 0.163 and 0.257 is the sense in which the model outperforms a single human annotator. Independent evaluation across 36 datasets in four modalities using mean segmentation accuracy over IoU thresholds 0.5 to 0.95 places Cellpose-SAM consistently in the top group alongside prompt-generating μSAM variants, ahead of CellSAM, SAM and SAM3 (Archit and Pape, 2026, arXiv:2603.17845).

### VISTA2D and VISTA3D

MONAI's VISTA2D packages a transformer-based cell segmenter built from Segment Anything and Cellpose components, trained on roughly 15,000 public annotated microscopy images drawn from TissueNet, LIVECell, Omnipose, DeepBacs and the Cellpose datasets, and reports average precision at IoU 0.5 against specialist models trained per dataset (NVIDIA NGC model card). Its practical contribution is deployment rather than accuracy: TensorRT FP16 reduces model computation from about 39.7 ms to about 17.3 ms per image on an A100 80GB, a 2.29$\times$ speedup, which matters when a single Xenium run covers hundreds of square millimetres. VISTA3D (He et al., CVPR 2025, arXiv:2406.05285) is the volumetric counterpart, a unified promptable and automatic segmenter for 3D medical imaging, where the target is an organ rather than a cell (Ch. 527); its relevance to spatial omics is for light-sheet and expansion volumes (Ch. 73) rather than for 2D tissue sections.

### CellViT++ and decoupled classification

CellViT (Hörst et al., 2024) is a UNETR-style architecture: a ViT encoder with skip connections into a U-shaped decoder carrying three HoVer-Net-style branches, predicting a binary nucleus map, horizontal and vertical distance maps for separating touching nuclei, and a nucleus type map. Swapping in pathology foundation-model encoders raises panoptic quality on PanNuke (19 tissue types, approximately 190,000 annotated nuclei): mean PQ of 0.4417 for a vanilla ViT-S baseline, 0.4846 for HIPT$_{256}$, and 0.49803 for the SAM-H encoder, the best of the set.

CellViT++ (Hörst et al., 2025, arXiv:2501.05269) makes the architectural move that matters here. Because a ViT token at 0.25 µm/px and patch size 14-16 px covers roughly 4 µm, comparable to a nucleus, each detected nucleus can be assigned the corresponding token from the final transformer layer (averaged over tokens if the nucleus spans several). Those tokens are cell embeddings, available in the same forward pass as the masks, with no second crop-and-encode stage. Adapting to a new cell-type scheme then means training a single-hidden-layer classifier on frozen embeddings rather than retraining a segmentation network, which is what makes the claimed reduction in energy and annotation cost possible. The same framework generates training labels without pathologist annotation, by segmenting H&E and transferring the instances onto thresholded registered immunofluorescence masks; classifiers trained on those automatically derived labels matched pathologist-annotated performance for lymphocytes and exceeded it for plasma cells.

### Mask2Former-style decoupling

The general form of that idea is mask classification. Per-pixel segmentation predicts a class distribution at every pixel and must then reconstruct instances. MaskFormer and Mask2Former (Cheng et al., CVPR 2022, arXiv:2112.01527) instead predict a fixed set of $N$ queries, each producing one binary mask over the image and one class distribution over $K+1$ labels, where the extra label is "no object". Training matches predicted masks to ground-truth masks by bipartite assignment (Hungarian matching) and applies a mask loss and a classification loss only to matched pairs. Mask2Former's specific addition is masked attention: cross-attention from each query is restricted to the foreground region of that query's mask prediction from the previous decoder layer, which concentrates gradient on the object rather than the whole image and substantially shortens convergence.

Two properties transfer to cell segmentation. First, instance separation is intrinsic, since two queries produce two masks regardless of adjacency, with no watershed or flow-tracking postprocess. Second, class prediction is architecturally separate from mask generation, so the label set can be changed without touching the mask branch, which is exactly what CellViT++ exploits with its token classifier. The cost is the fixed query budget: $N$ queries cannot represent more than $N$ instances per tile, and a Xenium field of view routinely contains thousands of nuclei, so tiling becomes mandatory and cells crossing tile seams must be merged afterwards.

## Joint staining and transcript models

### RNA2seg

RNA2seg (Defard et al., 2025, bioRxiv 2025.03.03.641259) is the clearest instance of using both signals in one network. Inputs are DAPI, an arbitrary number $K$ of membrane staining channels, and an *RNA image* in which each pixel carries the count of molecules at that position irrespective of gene identity, passed through a max filter and Gaussian smoothing. A small ChannelNet encoder compresses the $K+1$ staining channels to a fixed 3-channel representation, so the same model accepts platforms with different stain panels. The fused staining image is concatenated with the RNA image and passed to a U-Net, either a CNN adapted from Cellpose (6.6M parameters) or a Mamba-U-Net (44.2M), which outputs cell probability plus horizontal and vertical gradients, with masks recovered by Cellpose-style gradient tracking. The loss is cross-entropy on cell probability plus mean squared error on the gradients, computed only on labelled pixels.

Ground truth at this scale does not exist, so training uses teacher-generated pseudo-labels: Cellpose `cyto3` on each membrane channel and the Cellpose nuclei model on DAPI, filtered by cell-nucleus overlap consistency (cells with multiple nuclei removed, nuclei substituted where the teacher missed a cell), with background declared where a Gaussian KDE of RNA density ($\sigma = 10$ px) falls below the 5th percentile of in-nucleus density. Cells overlapping that background by more than 5% are discarded, and unlabelled pixels are excluded from the loss. Training covered over 4 million cells across breast, colon, lung, melanoma, uterine, prostate and ovarian tissue on MERFISH (Vizgen VHFI) and CosMx. Membrane channels are dropped at random with probability 0.25 during training, so the model degrades gracefully to RNA-plus-DAPI when membrane staining fails.

Evaluation used 724 manually annotated cells across five held-out datasets, scored by best-matched pixel IoU for staining-based methods and best-matched RNA IoU for point-cloud methods. RNA2seg outperformed Cellpose, the Vizgen pipeline, Baysor and ComSeg, with the largest margin on the dataset with the worst staining, which is the informative result: the RNA channel carries most of the boundary information precisely where the stains do not. Fine-tuning to a new species took 742 automatically labelled images and under 10 minutes on a P100.

## Transcript-first and segmentation-free methods

### Baysor

Baysor (Petukhov et al., *Nat. Biotechnol.* 2023) models the dataset as a mixture of cell-specific distributions over molecule position and gene identity, fitted as a Bayesian mixture with a Markov random field prior that encourages spatially contiguous assignment, and a bivariate normal (ellipsoidal) prior on cell shape. An image-derived segmentation enters as a probabilistic prior with a tunable `prior-segmentation-confidence` in $[0, 1]$: at 0 the image is ignored, at 1 molecules already assigned by the image cannot be reassigned. For sparse panels the authors recommend supplying only DAPI-derived centres plus an approximate cell size at low confidence.

Baysor assigns a larger fraction of molecules to cells than vendor segmentations, by roughly twofold on osmFISH, and the overlapping-region expression-correlation benchmark favours its assignments on every protocol tested except in situ sequencing. The downstream consequences are large: on osmFISH the published segmentation contained only 8% of the vascular and astrocytic cells Baysor detects, and on MERFISH it contained 51% fewer endothelial cells. Those are not marginal differences in a boundary metric; they are differences in which cell types the experiment is reported to contain.

### SSAM

SSAM (Park et al., *Nat. Commun.* 2021) abandons instances altogether. It places a Gaussian kernel at every molecule, producing a continuous per-gene density field over the tissue, normalizes the resulting local expression vectors, and identifies cell-type signatures from local maxima of total density. Each pixel is then labelled by correlation to the signature set, yielding a cell-type map with no cell boundaries. For questions posed at the level of tissue composition and domain structure (Ch. 70), this is sufficient and avoids segmentation error entirely. For anything requiring a per-cell count vector, including differential expression, trajectory inference or ligand-receptor analysis at single-cell resolution, it provides nothing.

### Segger

Segger (Heidari et al., 2025, bioRxiv, PMC11952575) poses assignment as link prediction on a heterogeneous graph with transcript nodes and cell nodes, where cells carry geometric features derived from stain masks, genes carry learned or scRNA-seq-derived embeddings, and transcript-transcript edges encode spatial proximity. An attention-based GNN is trained with positive edges from transcripts inside an initial boundary and negative edges from neighbouring boundaries; transcripts left unassigned are clustered into *fragments*. On whole-section breast Xenium it ran about 30$\times$ faster than untiled Baysor and more than 3$\times$ faster than BIDCell. On membrane-stained lung data, contamination of epithelial cells by non-epithelial transcripts fell from about 10% under the 10x cell segmentation to about 5% under Segger. Mutually exclusive co-expression rate on 236 gene pairs in breast tissue was comparable to nucleus-only segmentation and less than half that of the 10x whole-cell output or BIDCell. Approximately 8.4M of 12.2M unassigned transcripts were regrouped into about 120K fragments with a median of 20 transcripts each, against 50 per nucleated cell.

## Segmentation is the dominant error source

The claim is supported by the variance in results produced by changing nothing except the segmentation.

**Cell counts.** On the same Xenium section, Baysor called up to five times more cells than there were stained nuclei, while BIDCell consistently called fewer (Heidari et al., 2025). A fivefold disagreement in the number of objects precedes any question about their expression.

**Cell sizes.** On the same lung data, mean epithelial cell area was approximately 160 µm² under Cellpose, 140 µm² under Segger, 180 µm² under the 10x pipeline and 90 µm² under Baysor, with Baysor producing at least two overlapping cells per Cellpose epithelial cell on average (Heidari et al., 2025). Area scales counts, so library size per cell, and therefore every normalization decision (Ch. 61), is a function of the segmenter.

**Contamination.** The 10%-to-5% contamination reduction above quantifies the spillover directly. Hartman and Satija (2024, bioRxiv 2024.01.11.575135) attribute non-specific signal in in situ data largely to molecules misassigned from neighbouring cells, and find the fraction of molecules assigned to cells strongly associated with mutually exclusive co-expression rate across platforms. Raising Baysor's assignment confidence threshold to 0.99 on Xenium sharply reduced that rate while cutting molecules per cell roughly threefold, which is the trade in its purest form: purity is bought with sensitivity, and the exchange rate is set by a parameter with no principled default.

**Cell types.** The 8% and 51% figures from Baysor are the end of the chain. Spillover of markers from an abundant neighbour into a rare cell shifts that cell's profile toward the neighbour's, which merges clusters, and the direction of the shift depends on what the cell is next to. Spurious expression correlation between adjacent cell types also manufactures ligand-receptor hits (Ch. 66), because the inference reads a segmentation artefact as co-expression. Neither effect is reduced by sequencing deeper or imaging more rounds, and neither is visible in any quality-control statistic computed on the segmented matrix alone.

## Measuring segmentation quality without ground truth

Manually annotated whole-cell boundaries in tissue exist only in the hundreds, so routine evaluation uses reference-free proxies. Three are standard. *Mutually exclusive co-expression rate* takes gene pairs known not to be co-expressed in any single cell type and counts cells expressing both; spillover inflates it. *Positive marker purity* takes the markers of each assigned type and measures what fraction of a cell's counts they account for. *Transcript-assignment purity* scores each cell's count vector against a single-cell reference, asking how well it is explained by one cell type rather than a mixture.

```python
import numpy as np
from scipy.optimize import nnls
from scipy.spatial import cKDTree


def type_assignment_purity(counts: np.ndarray,
                           signatures: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Purity of each segmented cell: the weight on its dominant reference type.

    counts:     (n_cells, n_genes) integer counts from one segmentation.
    signatures: (n_types, n_genes) reference mean expression per type (Ch. 63).

    Each cell's composition profile is fitted as a non-negative mixture of
    reference profiles. Purity is the normalised weight of the largest
    component, so a cell built from two types scores near 0.5 and a cell whose
    transcripts all came from one cell scores near 1.
    """
    sig = signatures / signatures.sum(axis=1, keepdims=True)
    prof = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    A = sig.T                                          # (n_genes, n_types)
    best = np.zeros(len(counts), dtype=np.int64)
    purity = np.full(len(counts), np.nan)
    for c in range(len(counts)):
        w, _ = nnls(A, prof[c])
        s = w.sum()
        if s <= 0:                                     # empty cell
            continue
        w /= s
        best[c] = int(w.argmax())
        purity[c] = float(w.max())
    return best, purity


def mecr(counts: np.ndarray, pairs: list[tuple[int, int]]) -> float:
    """Mutually exclusive co-expression rate over gene-index pairs.

    Of the cells detecting at least one gene of a mutually exclusive pair, the
    fraction detecting both. Spillover drives this up.
    """
    both = total = 0
    for i, j in pairs:
        gi = counts[:, i] > 0
        gj = counts[:, j] > 0
        both += int(np.sum(gi & gj))
        total += int(np.sum(gi | gj))
    return both / total if total else float("nan")


def neighbour_spillover(counts: np.ndarray,
                        centroids: np.ndarray,
                        labels: np.ndarray,
                        signatures: np.ndarray,
                        k: int = 6) -> np.ndarray:
    """Per-cell weight on the modal neighbouring type, a direct spillover estimate.

    Each cell is fitted as a two-component mixture of its own assigned type and
    the modal type among its k nearest neighbours. The weight on the second
    component is the share of the cell's profile attributable to its
    surroundings rather than to itself.
    """
    sig = signatures / signatures.sum(axis=1, keepdims=True)
    prof = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    _, idx = cKDTree(centroids).query(centroids, k=k + 1)   # column 0 is self
    out = np.zeros(len(counts))
    for c in range(len(counts)):
        nb = labels[idx[c, 1:]]
        other = int(np.bincount(nb, minlength=sig.shape[0]).argmax())
        if other == labels[c]:
            continue
        A = np.stack([sig[labels[c]], sig[other]], axis=1)
        w, _ = nnls(A, prof[c])
        out[c] = w[1] / max(w.sum(), 1e-12)
    return out


rng = np.random.default_rng(0)
n_genes, n_types, n_cells = 300, 8, 1500
sig = rng.gamma(0.4, 1.0, size=(n_types, n_genes))
sig /= sig.sum(axis=1, keepdims=True)
labels = rng.integers(0, n_types, n_cells)
centroids = rng.uniform(0, 1000, size=(n_cells, 2))
excl = [(i, j) for i in range(0, 40, 2) for j in (i + 1,)
        if sig[:, i].argmax() != sig[:, j].argmax()]
_, nn = cKDTree(centroids).query(centroids, k=2)
donor = labels[nn[:, 1]]                           # spillover comes from the neighbour

for contamination in (0.0, 0.1, 0.3):
    mix = (1 - contamination) * sig[labels] + contamination * sig[donor]
    counts = rng.poisson(200 * mix)
    _, pur = type_assignment_purity(counts, sig)
    print(f"spillover {contamination:.1f}  median purity {np.nanmedian(pur):.3f}  "
          f"MECR {mecr(counts, excl):.3f}  "
          f"neighbour weight "
          f"{np.mean(neighbour_spillover(counts, centroids, labels, sig)):.3f}")
# spillover 0.0  median purity 0.938  MECR 0.204  neighbour weight 0.015
# spillover 0.1  median purity 0.859  MECR 0.222  neighbour weight 0.050
# spillover 0.3  median purity 0.666  MECR 0.238  neighbour weight 0.139
```

All three statistics move monotonically with injected spillover in the simulation above, which is what makes them usable for comparing segmentations of the same section: run each segmenter, score each resulting matrix against a common reference, and prefer the one with higher purity at equal or greater molecules assigned. Their sensitivities differ. Purity responds strongly because the mixture fit sees the whole profile. The mutually exclusive co-expression rate moves least, because detection of a gene at all is a low bar once library sizes are in the hundreds, which is why reported differences in that statistic between methods are small even when the underlying contamination differs twofold. Reporting any of them without the assigned-molecule fraction is meaningless, since nucleus-only segmentation maximizes purity by discarding most of the data.

## Running the tools

```bash
# Cellpose-SAM (cellpose >= 4): nuclei + membrane, no diameter argument needed
python -m cellpose --dir ./morphology_focus --savedir ./masks \
  --pretrained_model cpsam --chan 0 --chan2 1 \
  --save_tif --no_npy --use_gpu --flow_threshold 0.4 --cellprob_threshold 0.0

# StarDist 2D on a nuclear channel
python -c "
from stardist.models import StarDist2D
from csbdeep.utils import normalize
import tifffile, numpy as np
m = StarDist2D.from_pretrained('2D_versatile_fluo')
img = tifffile.imread('dapi.tif')
lab, _ = m.predict_instances(normalize(img, 1, 99.8), n_tiles=m._guess_n_tiles(img))
tifffile.imwrite('nuclei.tif', lab.astype(np.uint32))
"

# Baysor on a Xenium molecule table, seeded with a Cellpose prior
baysor run --x-column x_location --y-column y_location --z-column z_location \
  --gene-column feature_name \
  --min-molecules-per-cell 15 --scale 8.0 --scale-std 25% \
  --prior-segmentation-confidence 0.7 \
  --n-clusters 6 --output ./baysor_out/segmentation.csv \
  transcripts.csv :cell_id

# Segger: build the transcript-cell graph, train, then assign
segger create_dataset --base_dir ./xenium_outs --data_dir ./segger_data \
  --k_bd 3 --dist_bd 15.0 --k_tx 3 --dist_tx 5.0 --tile_width 120 --tile_height 120
segger train --dataset_dir ./segger_data --models_dir ./segger_model \
  --epochs 100 --batch_size 4 --num_workers 8
segger predict --dataset_dir ./segger_data --models_dir ./segger_model \
  --score_cut 0.33 --use_cc --save_dir ./segger_out
```

`--scale` in Baysor is the expected cell radius in coordinate units and is the single most consequential parameter: set too small it fragments cells, set too large it merges them, and it is not learned from the data. `--prior-segmentation-confidence` controls how much the image is trusted, and the sweep from 0 to 1 traces out the sensitivity-purity curve described above. Vendor defaults sit at one point on that curve chosen for a different tissue.

## Where all of this fails

**Two dimensions through three-dimensional cells.** A 5 µm FFPE section cuts cells at arbitrary planes. A plane through the cytoplasm of a tall epithelial cell contains no nucleus, so every nucleus-seeded method either discards those molecules or awards them to a neighbour. No 2D segmenter can fix this; the information is not in the image.

**Staining quality in archival tissue.** Membrane markers in FFPE blocks stored for years are frequently absent or non-specific, which is why RNA2seg's gains concentrate on the worst-stained dataset and why vendor pipelines that assume a usable membrane channel degrade silently rather than visibly.

**Dense, non-round, and multinucleate cells.** Lymphocyte-rich regions place nuclei within a micron of each other with almost no cytoplasm; skeletal muscle fibres are multinucleate; adipocytes are nearly all lipid. Star-convex priors fail on the second and third, flow-based methods fail on the first, and Markov-random-field contiguity priors in transcript-first methods fail on all three because the underlying shape assumption is a compact blob.

**Extracellular and ambient RNA.** A fraction of molecules genuinely belongs to no cell: degraded transcripts, extracellular vesicles, and mRNA released during permeabilization. Methods that force every molecule into a cell convert this into contamination; Segger's fragments and Baysor's background class exist to absorb it, but the split between "true extracellular molecule" and "molecule whose cell was missed" is not identifiable from the data.

**Evaluation circularity.** Every reference-free metric above presupposes the thing being tested. Mutually exclusive co-expression rate requires a list of pairs that are exclusive, which comes from scRNA-seq on dissociated tissue with its own biases (Ch. 60). Purity against a reference rewards segmentations that reproduce the reference's cell types and penalizes the discovery of states absent from it. A segmenter tuned to maximize these metrics is tuned to agree with dissociated single-cell data, which is not the same as being correct.
