# Chapter 67 - Spatial Technologies

- [Combinatorial barcoded FISH](#combinatorial-barcoded-fish)
  - [The error-correcting codebook](#the-error-correcting-codebook)
  - [Pseudocolour expansion and optical crowding](#pseudocolour-expansion-and-optical-crowding)
  - [Commercial image-based platforms](#commercial-image-based-platforms)
- [Spatially barcoded capture](#spatially-barcoded-capture)
  - [Printed and patterned arrays](#printed-and-patterned-arrays)
  - [Bead arrays](#bead-arrays)
  - [DNA nanoball patterned arrays](#dna-nanoball-patterned-arrays)
- [The trade-off, stated precisely](#the-trade-off-stated-precisely)
- [Reading the outputs](#reading-the-outputs)

Spatially resolved transcriptomics measures RNA abundance while retaining the coordinates at which each measurement was taken. Two physically distinct readouts dominate, and the choice between them fixes what every downstream algorithm (Ch. 68, Ch. 69, Ch. 70, Ch. 71, Ch. 72) is required to do.

Image-based platforms detect individual RNA molecules in situ by repeated fluorescence hybridization, resolving transcripts to a diffraction-limited spot inside an intact cell. Sequencing-based platforms capture RNA onto a spatially barcoded surface and read it out by next-generation sequencing, resolving transcripts to the capture feature they landed on. The first gives subcellular spatial precision over a predefined panel; the second gives unbiased transcriptome coverage over a capture area that usually contains more than one cell. Neither currently gives both.

## Combinatorial barcoded FISH

Single-molecule FISH localizes one RNA species by tiling it with ~20-50 short oligonucleotide probes, each carrying a fluorophore, so that a single transcript appears as a diffraction-limited punctum of summed intensity. Multiplexing by colour alone caps out at four or five species because fluorophore emission spectra overlap. Combinatorial barcoding removes that cap by spreading the identity of a gene across imaging *rounds* rather than across wavelengths.

The construction has two layers. *Encoding probes* hybridize to the target RNA and carry, on 5' and 3' overhangs, *readout sequences* drawn from an orthogonal set. Each readout sequence corresponds to one bit position. In round $r$, a fluorescently labelled readout probe complementary to bit $r$ is hybridized, imaged, and then photobleached or chemically cleaved. A transcript whose gene has a 1 in bit $r$ appears as a punctum in round $r$ and is dark otherwise. After $N$ rounds, each punctum has an observed binary word of length $N$, and the word is looked up in a codebook.

### The error-correcting codebook

Hybridization is lossy and non-specific binding is common, so raw words contain bit errors. MERFISH (Chen et al., *Science* 2015) handles this by restricting the codebook to a Hamming code rather than using all $2^N$ words. The original scheme uses $N=16$ bits with every codeword of Hamming weight exactly 4 and minimum pairwise Hamming distance 4, written MHD4. Fixing the weight equalizes the number of 1 bits per gene, so that genes are not differentially penalized by the dropout rate. Minimum distance 4 means a single-bit error leaves the observed word within distance 1 of exactly one codeword, so single errors are correctable and double errors are detectable but not correctable. The MHD4 construction admits 140 codewords, of which the original experiment used 130 for RNA species and 10 as misidentification controls (5 blank, 5 no-target).

Measured per-bit error rates in that work were roughly 10% for $1 \to 0$ (dropout, from failed hybridization or a missed punctum) and 4% for $0 \to 1$ (spurious, from non-specific probe binding). With a 16-bit weight-4 code, the probability that a molecule produces an exactly correct word is low; error correction raised the number of detected molecules roughly 4-fold and the number of detected species roughly 2-fold, giving a final calling rate near 80%, with 91% of the 130 species exceeding the control-derived confidence threshold.

Dropping to minimum distance 2 (MHD2, 14 bits, weight 4) expands the codebook to 1001 words but removes correction entirely: a single-bit error can land equidistant from two codewords, so only exact matches are assignable. The same study measured a roughly 3-fold lower calling rate under MHD2, with 73% of 985 species passing the confidence threshold against 91% under MHD4. The trade-off between panel size and per-molecule reliability is therefore intrinsic to the code, not an implementation detail.

A minimal codebook generator and decoder makes the geometry concrete.

```python
import itertools
import numpy as np


def mhd4_codebook(n_bits: int = 16, weight: int = 4) -> np.ndarray:
    """Greedy maximal set of weight-`weight` words with pairwise Hamming distance >= 4."""
    words = [np.array(w, dtype=np.uint8)
             for w in itertools.product([0, 1], repeat=n_bits)
             if sum(w) == weight]
    chosen: list[np.ndarray] = []
    for w in words:
        if all(int(np.sum(w ^ c)) >= 4 for c in chosen):
            chosen.append(w)
    return np.stack(chosen)


def decode(observed: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    """Return codeword index per observed word, or -1 if the word is uncorrectable.

    observed: (M, n_bits) uint8. Distance 0 or 1 to a unique codeword -> that codeword.
    """
    # (M, C) Hamming distances
    dist = (observed[:, None, :] != codebook[None, :, :]).sum(axis=2)
    best = dist.argmin(axis=1)
    best_d = dist[np.arange(dist.shape[0]), best]
    # uniqueness: no other codeword within distance 1
    n_close = (dist <= 1).sum(axis=1)
    ok = (best_d <= 1) & (n_close == 1)
    return np.where(ok, best, -1)


cb = mhd4_codebook()
print(cb.shape)                                    # (140, 16)
d = (cb[:, None, :] != cb[None, :, :]).sum(axis=2)
print(d[~np.eye(len(cb), dtype=bool)].min())       # 4

rng = np.random.default_rng(0)
truth = rng.integers(0, len(cb), size=20000)
obs = cb[truth].copy()
drop = (rng.random(obs.shape) < 0.10) & (obs == 1)   # 1 -> 0 at 10%
gain = (rng.random(obs.shape) < 0.04) & (obs == 0)   # 0 -> 1 at 4%
obs[drop] = 0
obs[gain] = 1
call = decode(obs, cb)
print(f"call rate {np.mean(call >= 0):.3f}, "
      f"accuracy among calls {np.mean(call[call >= 0] == truth[call >= 0]):.3f}")
# call rate 0.807, accuracy among calls 0.975
```

The greedy construction returns exactly 140 words at minimum distance 4, matching the published codebook size. Under the published per-bit error rates the simulation calls 80.7% of molecules at 97.5% accuracy, which is the operative property of a distance-4 code under asymmetric error: roughly a fifth of molecules are discarded in exchange for a low misidentification rate among those kept. Panels that abandon correction trade in the opposite direction.

### Pseudocolour expansion and optical crowding

Codebook size is not the binding constraint at high plex; optical crowding is. Each imaging round renders a fraction of the panel simultaneously, and in a round where thousands of species are lit, puncta overlap within the diffraction limit and cannot be localized. seqFISH+ (Eng et al., *Nature* 2019) addresses this by splitting each fluorescent channel into 20 *pseudocolours*, sequential hybridizations within one physical channel, giving 60 pseudocolours across three channels. Three barcoding rounds of 20 pseudocolours yield $20^3 = 8000$ barcodes per channel, with a fourth round reserved for error correction, so each gene is barcoded entirely within one channel to avoid chromatic registration error. The published experiment profiled 10,000 genes split as 3,333/3,333/3,334 across channels. Because any single pseudocolour image lights only about 1/20 of the genes in that channel, puncta are sparse enough for Gaussian centroid fitting, and the fits are recombined into a super-resolved composite. The cost is imaging time: 240 images per field of view (60 pseudocolours $\times$ 4 rounds), across 81 total hybridizations. Reported detection efficiency was about 49% of smFISH on a 60-gene comparison, with 0.22 $\pm$ 0.07 off-target calls per barcode and $R = 0.80$ correlation to bulk RNA-seq.

### Commercial image-based platforms

Xenium (10x Genomics) replaces direct probe tiling with signal amplification. Padlock probes hybridize to the target, are circularized by ligation only when both arms match, and are then amplified by rolling-circle amplification into a dense concatemer of readout binding sites. Ligation-gated circularization supplies specificity; rolling-circle amplification supplies brightness, which shortens exposure and permits thicker tissue. Readout proceeds over roughly 15 rounds of fluorescent probe hybridization. Panel sizes have scaled from 247-480 genes in the first chemistry to the Xenium Prime 5K panels at 5,006 genes plus up to 100 custom genes (10x Genomics product documentation), covering up to 472 mm² of tissue per run (GEN, 2024).

CosMx (NanoString, now Bruker) uses branched readout probes and cyclic reporter exchange with a reported subcellular localization accuracy. The Human 6K Discovery Panel measures 6,175 genes plus 20 control targets with up to 200 custom additions, announced at AGBT 2024; a whole-transcriptome configuration was announced for 2025 (GEN, 2024). MERSCOPE is the commercial MERFISH implementation; panels in published comparisons run around 483-500 genes (Hartman and Satija, 2024, bioRxiv 2024.01.11.575135).

Cross-platform comparison on serial sections is the only defensible way to compare sensitivity, because panel composition and tissue state confound everything else. Hartman and Satija found that all six in situ datasets they examined reported higher counts than scRNA-seq for the same genes, with the largest inflation on lowly expressed genes, and that average transcripts per cell ranged from 42 (EEL FISH) to 297 (Xenium) using author-provided outputs. After controlling for specificity via mutually exclusive co-expression rate, MERSCOPE showed roughly twofold higher sensitivity than Xenium in that comparison. Both halves of that statement matter: raw counts per cell are not a sensitivity metric, because a permissive segmentation inflates them by absorbing neighbours' transcripts (Ch. 68).

## Spatially barcoded capture

Sequencing-based platforms invert the problem. Rather than interrogating a chosen panel in place, they lyse the tissue over a surface carrying positionally encoded oligo-dT or random-primer capture probes, reverse transcribe in situ, and sequence the resulting library. Each read carries a spatial barcode identifying the capture feature and a UMI, so the output is a gene $\times$ feature count matrix plus a barcode-to-coordinate lookup. Panel design does not arise: coverage is whole-transcriptome by construction, limited only by capture efficiency and sequencing depth.

### Printed and patterned arrays

Visium (10x Genomics) descends from Spatial Transcriptomics (Ståhl et al., *Science* 2016). Capture features are 55 µm spots on a 100 µm centre-to-centre hexagonal lattice, about 5,000 spots over a 6.5 $\times$ 6.5 mm capture area. The 45 µm gap between spots means that a substantial fraction of the tissue is not sampled at all. A 55 µm spot contains on the order of 1-10 cells in human cortex and tens in denser tissue, so each measurement is a mixture, which is the entire motivation for deconvolution (Ch. 69). Visium HD removes the gaps: the capture surface is a continuous lattice of 2 $\times$ 2 µm barcoded squares over the same 6.5 $\times$ 6.5 mm area, aggregated in practice to 8 µm or 16 µm bins because per-square counts are extremely sparse.

### Bead arrays

Slide-seq (Rodriques et al., *Science* 2019) and Slide-seqV2 (Stickels et al., *Nat. Biotechnol.* 2021) pack 10 µm barcoded beads randomly onto a 3 $\times$ 3 mm rubber-coated coverslip. Because placement is random, bead positions are not known a priori and must be recovered by in situ sequencing of the barcodes themselves before the experiment, producing a barcode-to-coordinate table. A 10 µm bead approaches but does not reach single-cell resolution, and the random packing means bead density varies across the puck. Curio Seeker is the commercial implementation.

### DNA nanoball patterned arrays

Stereo-seq (Chen et al., *Cell* 2022; bioRxiv 2021.01.17.427004) achieves the smallest features of the three. A patterned silicon chip carries etched nanowells; each is loaded with a single DNA nanoball, a rolling-circle concatemer of a barcoded template, giving a spot approximately 220 nm in diameter at 500 or 715 nm centre-to-centre spacing. Barcode positions are again determined by in situ sequencing. Chip sizes of 50, 100 and 200 mm² were used, with patterned chips demonstrated up to 42.25 cm², which is what makes whole-embryo and whole-brain sections feasible on a single capture area.

The nanometre feature size does not translate into nanometre-resolution biology, because a 220 nm spot captures almost nothing. The published sensitivity figures make the sparsity explicit: averaging over bin 200 (a 143 µm square) gives 9,342 genes and 34,435 transcripts, while bin 20 (14 µm, approximately one cell) gives 275 genes and 346 transcripts. Analysis therefore proceeds on *bins*, and bin size is a free parameter traded against counts per observation. Binning on a fixed grid cuts across cell boundaries, which is why cell-aware binning matters on Stereo-seq even though no cell image is strictly required.

## The trade-off, stated precisely

| Platform | Readout | Feature size | Panel | Whole-transcriptome | Source for figures |
|---|---|---|---|---|---|
| MERFISH / MERSCOPE | Combinatorial FISH, MHD4/MHD2 codebook | Diffraction-limited puncta, cells segmented | 130-1,147 genes | No | Chen et al. 2015; Hartman and Satija 2024 |
| seqFISH+ | Pseudocolour-expanded FISH | Super-resolved centroids | 10,000 genes (24,000 capacity) | No | Eng et al. 2019 |
| Xenium | Padlock ligation + RCA, ~15 readout rounds | Subcellular puncta | 247-5,006 + 100 custom | No | 10x documentation; GEN 2024 |
| CosMx | Cyclic branched reporter exchange | Subcellular puncta | 6,175 + 20 controls, + 200 custom | Announced | GEN 2024 |
| Visium | Barcoded printed array, polyA capture | 55 µm spots, 100 µm pitch, ~5,000 spots | n/a | Yes | OSTA; 10x documentation |
| Visium HD | Continuous barcoded lattice | 2 µm squares, binned to 8/16 µm | n/a | Yes | 10x documentation |
| Slide-seqV2 / Curio | Random barcoded bead monolayer | 10 µm beads, 3 $\times$ 3 mm | n/a | Yes | Stickels et al. 2021; OSTA |
| Stereo-seq | DNB-patterned nanowell array | 220 nm spots, 500/715 nm pitch | n/a | Yes | Chen et al. 2021, bioRxiv |

Three consequences follow, and they determine the structure of the next five chapters.

**Resolution without identity forces segmentation.** Image-based data arrive as a point cloud of $(x, y, z, \text{gene})$ tuples with no cell assignment. Converting that point cloud into a cell $\times$ gene matrix requires deciding which transcripts belong to which cell, from nuclear and membrane stains that are frequently poor in archival FFPE tissue. Every error in that boundary moves counts between adjacent cells, and the resulting expression profiles are mixtures whose composition depends on local tissue architecture rather than on biology (Ch. 68). The Segger evaluation measured non-epithelial transcript contamination of epithelial cells at approximately 10% under the vendor default on membrane-stained lung Xenium data (Heidari et al., 2025, PMC11952575), an error scale that exceeds most of the biological effects such studies are powered to detect.

**Identity without resolution forces deconvolution.** Sequencing-based data arrive as a count vector per capture feature, with a known coordinate and an unknown mixture of cells. Recovering per-cell-type abundance requires an external single-cell reference and an explicit mixture model, plus an explicit model of the systematic difference in capture chemistry between the reference and the spatial assay (Ch. 69).

**Panel truncation breaks reference transfer and marker-based reasoning.** A 300-gene panel cannot support the clustering, annotation and gene-set reasoning developed for whole-transcriptome single-cell data (Ch. 61, Ch. 63, Ch. 259). Panel composition also biases every measured covariance: two genes are mutually exclusive in a panel only relative to the other genes that happen to be in it, and cell types absent from the panel's design brief are invisible in the resulting embedding. Methods that impute the unmeasured transcriptome from the panel, or that predict expression from the paired histology image, exist precisely because of this truncation (Ch. 72).

A fourth consequence is often ignored. The two families fail in opposite directions on the same biological question. Asked whether two cell types are in contact, image-based data answer from segmented boundaries that spill transcripts between the very cells under test, inflating apparent co-expression and therefore inferred interaction (Ch. 66). Sequencing-based data answer from spots that physically average over the neighbourhood, so apparent co-localization is guaranteed at a spot and says nothing about contact. Neither artefact is removed by more sequencing depth or more imaging rounds.

## Reading the outputs

Practitioner-facing output formats differ enough that the first hour of any spatial project is spent on ingestion. Xenium writes a Zarr-backed bundle with `transcripts.parquet` (one row per decoded molecule, with quality value and assigned `cell_id`), `cell_boundaries.parquet`, a `cells.zarr.zip` and a `morphology_focus` OME-TIFF; `cell_feature_matrix.h5` is the vendor-segmented matrix, which is a derived product of a segmentation decision, not raw data. Visium writes `filtered_feature_bc_matrix.h5` plus a `spatial/` directory holding `tissue_positions.csv`, the downsampled images and `scalefactors_json.json`, the last of which is required to map matrix barcodes to full-resolution image pixels. Stereo-seq writes a GEF/GEM table of per-DNB counts that must be binned before anything else.

```bash
# Xenium: molecules as a point cloud, independent of any segmentation
python -c "
import pyarrow.parquet as pq
t = pq.read_table('outs/transcripts.parquet',
                  columns=['x_location','y_location','feature_name','qv','cell_id'])
print(t.num_rows, t.schema.names)
"

# Visium: load counts plus the image-registration scale factors
python -c "
import scanpy as sc
a = sc.read_visium('outs/', count_file='filtered_feature_bc_matrix.h5')
print(a.shape, a.uns['spatial'][list(a.uns['spatial'])[0]]['scalefactors'])
"

# Stereo-seq: bin a GEM table to 50 x 50 DNB (~25 um at 500 nm pitch)
awk 'NR>6 {print int($2/50)"_"int($3/50)"\t"$1"\t"$4}' OFS='\t' chip.gem \
  | sort -k1,1 -k2,2 \
  | awk '{k=$1"\t"$2; s[k]+=$3} END {for (i in s) print i"\t"s[i]}' > bin50.tsv
```

The `qv` column in the Xenium transcript table is the decoding confidence, the direct analogue of the codebook distance used in the decoder above; filtering at `qv >= 20` is standard and discards the molecules whose observed word was recoverable only under a permissive match. Keeping the molecule table rather than only the vendor matrix is what makes resegmentation (Ch. 68) possible at all.
