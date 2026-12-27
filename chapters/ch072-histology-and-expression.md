# Chapter 72 - Histology and Expression

- [HEST-1k](#hest-1k)
- [Pathology foundation models as frozen encoders](#pathology-foundation-models-as-frozen-encoders)
- [The regression head, and what the aggregate metric hides](#the-regression-head-and-what-the-aggregate-metric-hides)
- [Which genes are predictable](#which-genes-are-predictable)
- [Single-cell prediction from spot supervision: sCellST](#single-cell-prediction-from-spot-supervision-scellst)
- [Single-cell prediction from single-cell supervision](#single-cell-prediction-from-single-cell-supervision)
- [Visual-omics foundation models](#visual-omics-foundation-models)
- [Efficient large-panel inference](#efficient-large-panel-inference)
- [The ceiling](#the-ceiling)

Haematoxylin and eosin staining costs a few dollars a slide and has been clinical routine for over a century; spatial transcriptomics costs hundreds to thousands of dollars a section and exists for a few thousand published samples. If morphology encoded expression, every archival slide would become a spatial transcriptome. The literature on predicting expression from H&E is driven by that arbitrage, and the central question is not which architecture wins but how much of the transcriptional variation morphology can carry at all. The answer, established by several independent evaluations, is: a substantial fraction of between-gene variation, a small fraction of within-slide spatial variation, and almost none of it for sparse genes at single-cell resolution.

## HEST-1k

Before 2024 the field had no shared data. Methods were trained on one to ten patients, formats and resolutions were inconsistent, and reported correlations were not comparable across papers. HEST-1k (Jaume, Doucet et al., NeurIPS 2024) fixed this. It is 1,229 paired spatial-transcriptomics and whole-slide-image samples assembled from 153 public and internal cohorts, spanning 26 organs, human and mouse, with 367 cancer samples across 25 cancer types unified under the OncoTree taxonomy. Technology breakdown: 602 Visium, 552 legacy ST v1, 65 Xenium, 10 Visium HD. Processing produced 2.1 million expression-morphology pairs and over 76 million segmented nuclei (CellViT trained on PanNuke, averaging 62.1k nuclei per slide, classified into neoplastic epithelial, non-neoplastic epithelial, inflammatory, stromal and necrotic).

The engineering that made this possible is worth naming because it is the part that does not generalize from a method paper. Legacy spatial transcriptomics was not produced for computation: images arrive as JPG or TIFF at inconsistent magnification, alignment files are missing or wrong, pixel resolutions are misreported. HEST re-estimated magnification, re-derived spot-to-image alignment, discarded anything coarser than 1.15 µm/px, normalized every section to a pyramidal TIFF readable by OpenSlide, and fine-tuned a DeepLabV3 with an ImageNet ResNet-50 backbone for tissue-versus-background segmentation that tolerates pen marks, fiducials, multiple stains and artefacts. Xenium sections were converted to "pseudo-Visium" spots by pooling transcripts over non-overlapping 55 x 55 µm patches, which is how a subcellular assay is made commensurable with a spot assay.

HEST-Benchmark defines nine patch-level tasks: predict the log1p expression of the top 50 highly variable genes from a 112 x 112 µm H&E region (224 x 224 px at 20x) centred on each spot, for invasive ductal carcinoma (Xenium, 4 patients), prostate adenocarcinoma (Visium, 2 patients, 23 samples), pancreatic adenocarcinoma (Xenium), skin cutaneous melanoma (Xenium), colonic adenocarcinoma (Xenium), rectal adenocarcinoma (Visium), clear cell renal cell carcinoma (Visium, 24 patients), lung adenocarcinoma (Xenium), and axillary lymph nodes in IDC (Visium). Splits are patient-stratified k-fold with k equal to the patient count, so leakage through a patient's own slides is excluded. Evaluation is Pearson correlation between predicted and measured expression.

## Pathology foundation models as frozen encoders

The benchmark's first use was to rank eleven pathology encoders. Scale varies by three orders of magnitude.

| Model | Backbone | Pretraining | Params | Recipe |
|---|---|---|---|---|
| ResNet50 (IN) | ResNet-50 | ImageNet, 1.2M images | 23M | supervised |
| CTransPath | Swin-T | 32k slides, 17M patches | 28M | MoCo v3 |
| Phikon | ViT-B | 6k slides, 43.3M patches | 86M | iBOT |
| CONCH | ViT-B | 16M image-text pairs + 1.17M fine-tune | 86M | CoCa |
| Remedis | ResNet-152 | 10k slides, 10M patches | 232M | SimCLR |
| UNI | ViT-L | 100k slides, 100M patches | 307M | DINOv2 |
| Virchow | ViT-H | 1.5M slides, 2B patches | 632M | DINOv2 |
| Virchow2 | ViT-H | 3.1M slides, 1.9B patches | 632M | DINOv2 |
| Prov-GigaPath | ViT-g | 171,189 slides, 1.39B tiles | 1.13B | DINOv2 + LongNet |
| H-Optimus-0 | ViT-g | 500k slides, 273M patches | 1.13B | DINOv2 |
| UNIv1.5 | ViT-g | 350k slides, 432M patches | 1.13B | DINOv2 |

UNI is Chen et al., *Nat. Med.* 30:850-862 (2024); Virchow is Vorontsov et al., *Nat. Med.* 30:2924-2935 (2024); Prov-GigaPath is Xu et al., *Nature* 630:181-188 (2024), trained on slides from over 30,000 patients across 28 centres in the Providence network and pairing a DINOv2 tile encoder with a LongNet slide encoder using dilated self-attention and masked-autoencoder pretraining; CONCH is a vision-language model (Lu et al.) trained with CoCa on captions from publications and educational material. Successors continue to appear (Phikon-v2, Filiot et al., arXiv 2409.09173; Atlas 2, Alber et al., 2026; PLUTO-4, Padigela et al., 2025), with the same architectural family and larger proprietary corpora.

On HEST-Benchmark with ridge regression over frozen embeddings, the averages across nine tasks are: CONCH 0.3541, UNI 0.2981, Phikon 0.2974, CTransPath 0.2963, ResNet50 (IN) 0.2842, Virchow 0.2801, Virchow2 0.2762, H-Optimus-0 0.2754, UNIv1.5 0.2719, GigaPath 0.2652, Remedis 0.2651. An ImageNet-pretrained ResNet-50 at 23M parameters beats every one of the billion-parameter pathology models in this setting. With XGBoost instead of ridge the ordering changes and the spread compresses: H-Optimus-0 0.3956, UNIv1.5 0.3887, Virchow 0.3839, UNI 0.3806, Virchow2 0.3799, down to ResNet50 (IN) 0.3260. The benchmark's own scaling analysis reports a Pearson correlation of R = 0.81 (P < 0.01) between log parameter count and average performance, and R = 0.48 (P = 0.13, not significant) between log pretraining-patch count and performance. Reading the two tables together: the gradient with scale exists but is shallow, logarithmic, and small relative to the choice of regression head, and the ranking is not stable to that choice. Per-task performance also varies more than per-model performance; ccRCC and READ sit near 0.1 for every encoder, which HEST's authors attribute either to morphology genuinely not reflecting expression in those cancers, or to cohort-specific noise from batch effects, low sensitivity, dropout and spot-to-spot spillover.

## The regression head, and what the aggregate metric hides

Nguyen et al. (arXiv 2609.32857) decomposed squared-error on this task into a slide-level component and a within-slide component, and the decomposition explains most of the confusion in the literature. A predictor that assigns each gene its training mean at every location, with no spatial variation whatsoever, scores well when all spot-gene entries are pooled and correlated, because differences in average expression *across genes* dominate the pooled correlation. Flat Pearson correlation over the vectorized spot-by-gene matrix is therefore a measure largely of whether the model has learned which genes are highly expressed.

Define, over rows grouped by slide, the slide-mean projector $P$ and the within-slide centering projector $C = I - P$. For residual $R = XA - Y_c$ on centred features $X$ and centred targets $Y_c$, the decomposition is $\|R\|_F^2 = \|PR\|_F^2 + \|CR\|_F^2$. Component-Guided Loss up-weights the second term, $E_\lambda(A) = \|PR\|_F^2 + (1+\lambda)\|CR\|_F^2 = \langle R, (I + \lambda C) R \rangle_F$, which for a shared affine readout on frozen features has the closed form

$$A_{\lambda,\alpha} = \big(X^\top (I + \lambda C) X + \alpha I\big)^{-1} X^\top (I + \lambda C) Y_c$$

recovering ordinary ridge at $\lambda = 0$ with the same predictor class and parameter count. Both $P$ and $C$ act blockwise within a slide, so neither is ever materialized.

```python
import numpy as np, torch, timm
from torch.utils.data import DataLoader


@torch.no_grad()
def embed_tiles(loader, model_name="hf-hub:MahmoodLab/UNI",
                device="cuda"):
    """Frozen pathology encoder -> CLS embeddings for 224x224 tiles at 20x.

    `loader` yields float tensors (B, 3, 224, 224) already normalized with the
    encoder's own mean/std. Gated hubs require `huggingface-cli login`.
    """
    enc = timm.create_model(model_name, pretrained=True,
                            init_values=1e-5, dynamic_img_size=True)
    enc.eval().to(device)
    out = []
    for x in loader:
        out.append(enc(x.to(device, non_blocking=True)).float().cpu().numpy())
    return np.concatenate(out, 0)


def _within_slide_center(M, slide):
    """Apply C = I - P: subtract each slide's own mean from its rows."""
    out = np.empty_like(M)
    for s in np.unique(slide):
        m = slide == s
        out[m] = M[m] - M[m].mean(0, keepdims=True)
    return out


def fit_cgl_linear(Q, Y, slide, lam=1.0, alpha=1e3):
    """Closed-form affine readout with up-weighted within-slide supervision.

    Q      (n, d)  frozen tile embeddings
    Y      (n, g)  log1p expression targets
    slide  (n,)    slide identifier, needed only for fitting
    lam=0 reduces exactly to affine ridge regression.
    """
    mu_q, mu_y = Q.mean(0), Y.mean(0)
    X, Yc = Q - mu_q, Y - mu_y
    WX = X + lam * _within_slide_center(X, slide)
    WY = Yc + lam * _within_slide_center(Yc, slide)
    G = X.T @ WX
    G[np.diag_indices_from(G)] += alpha * np.trace(G) / G.shape[0]
    A = np.linalg.solve(G, X.T @ WY)
    return {"A": A, "mu_q": mu_q, "mu_y": mu_y}


def predict(head, Q_star):
    """Pointwise at inference: slide membership is not needed."""
    return head["mu_y"] + (Q_star - head["mu_q"]) @ head["A"]


def report(Y, Yhat, slide):
    """The three numbers that should always be reported together."""
    def pcc(a, b):
        a, b = a - a.mean(), b - b.mean()
        den = np.sqrt((a * a).sum() * (b * b).sum())
        return float((a * b).sum() / den) if den > 0 else 0.0

    flat = pcc(Y.ravel(), Yhat.ravel())
    gene = float(np.mean([pcc(Y[:, g], Yhat[:, g]) for g in range(Y.shape[1])]))
    Yc, Rc = _within_slide_center(Y, slide), _within_slide_center(Y - Yhat, slide)
    local_r2 = float(1.0 - (Rc ** 2).sum() / (Yc ** 2).sum())
    return {"PCC_flat": flat, "PCC_gene": gene, "R2_local": local_r2}
```

Over ten organ-level HEST-1k cohorts (brain, breast, colon, heart, kidney, liver, lung, prostate, skin, uterus) with patient-stratified 70/15/15 splits and nested panels of 500 to 2,000 highly variable genes, the three metrics diverge sharply. With frozen UNI features at G = 1000, macro flat PCC is 0.747 for CGL-Linear, 0.734 for HiST, 0.733 for HistoPrism, 0.738 for SEPAL and 0.716 for plain ridge. Macro gene-wise PCC over the same predictions is 0.152, 0.126, 0.121, 0.119 and 0.124. Macro within-slide $R^2$ is 0.118, 0.087, 0.098, 0.079 and -0.017. A plain ridge regression on a frozen 307M-parameter pathology encoder has *negative* within-slide $R^2$: it explains less of the spatial variation inside a slide than that slide's own mean does. Adding the within-slide term as an auxiliary loss to HiST, HistoPrism, HEXST, STFlow and SEPAL improves local $R^2$ for every method and every panel size, without changing any architecture.

Wang et al. (*Nat. Commun.* 16:1544, 2025) reach the same place from the other direction, benchmarking eleven methods (ST-Net, HisToGene, DeepPT, Hist2ST, DeepSpaCE, GeneCodeR, EGNv1, EGNv2, TCGN, THItoGene, iStar) on five datasets with 28 metrics, with external validation against TCGA-BRCA bulk expression. All methods averaged below 0.25 correlation on ST data; the most architecturally complex methods were not superior, and single-patch CNNs such as DeepPT and EGNv2 matched or beat methods that add neighbourhood or global context. Gene-level accuracy correlated negatively with zero fraction for every method. Predictions discriminated high from low expression (AUC 0.65) better than zero from non-zero (AUC 0.57). Survival models built on predicted expression generally fell short of an RNA-seq baseline and mostly lost significance under cross-validation.

## Which genes are predictable

The predictable set is characterized consistently across evaluations, and it is narrow. Tsang et al. (Genentech, arXiv 2611.13649) stratified performance on Xenium 5K human colon (176 ulcerative colitis tissue-microarray cores, 117 donors, 10 blocks, approximately 8.6M cells, block-level five-fold cross-validation, 5,101 non-zero-variance genes) by four gene panels: all 5K, the 50 top highly variable genes by normalized dispersion, the 50 top spatially variable genes by Moran's I, and 76 literature-derived IBD genes. Their adapted model reaches mean per-gene Pearson 0.643 on SVG50, 0.356 on the IBD set, 0.338 on HVG50 and 0.174 on the full 5K panel. The ordering is the finding: genes selected for *spatial autocorrelation* are predicted roughly 3.7 times better than the panel average, and genes selected merely for variance are not. Performance also declines monotonically with expression sparsity, steeply at single-cell resolution.

This is mechanistically unsurprising and it bounds the method. A tile of H&E records tissue architecture: which cell types are present, in what arrangement, at what density, with what nuclear morphology. A gene whose expression tracks that architecture is a gene whose spatial pattern has long-wavelength structure, which is exactly what a high Moran's I measures. A gene expressed at 0.3 counts per cell, or one whose variation within a cell type is regulatory rather than morphological, has no morphological correlate to find. The predictable set is therefore dominated by high-expression, spatially autocorrelated genes, and spatially variable gene detection (Ch. 70) is the right prior for selecting a panel to predict. Note also the circularity this creates in evaluation: SVGs are chosen because their expression is spatially smooth, and smooth targets are easy to predict from any spatially smooth predictor, including the local tissue mean.

## Single-cell prediction from spot supervision: sCellST

Spot assays average over multiple cells; image-based assays resolve single cells but over restricted panels (Ch. 67). Inferring the per-cell contributions to a spot is deconvolution (Ch. 69) when cell-type references are available; predicting them from morphology is a different problem. sCellST (Chadoutaud et al., *Nat. Commun.* 17:1194, 2026) bridges this with multiple instance learning. A Visium spot is a bag of the cells inside it, and the spot's measured expression is the bag's only label. A feed-forward network predicts a per-cell expression vector with a softplus output; per-cell predictions are averaged to give the spot estimate, trained against the measured spot profile. Loss is MSE on library-size-normalized, log-transformed counts; a negative binomial loss gave no advantage in simulation.

The cell representation is the part that does the work. CellViT detects and classifies nuclei, each nucleus is cropped at 12 µm and resized to 48 x 48 px, and embeddings come from a ResNet-50 trained with MoCo v3 per cancer type using H&E-adapted augmentations. Self-supervised embeddings beat ImageNet features (mean PCC 0.16 against 0.13). Training used HEST Visium slides: kidney (8), prostate (5), plus 10x breast (TENX39) and ovarian (TENX65). Validation against nine Xenium breast cancer samples, training on a single breast Visium slide, gave median per-gene PCC between 0.06 and 0.15 depending on slide, with individual markers higher (KRT8 0.41, EPCAM 0.47, PTPRC 0.45, CD3E 0.33). The authors caution explicitly that these values depend heavily on which slide is used for training and which for validation.

Simulation bounds what the MIL formulation can recover. With cells assigned to spots at random the correlation is approximately zero, as it must be. In the idealized case where a spot's expression is a single cell's, correlation is 0.93. In the realistic partial-link case it is 0.20 over highly variable genes and 0.68 when restricted to marker genes. The gap between 0.93 and 0.20 is the cost of bag-level supervision, and the gap between 0.20 and 0.68 restates the gene-selection finding above. Stated limitations: nucleus segmentation errors, staining and scanning variation between slides, cell embeddings that do not transfer across domains without retraining, a requirement for high-resolution FFPE images, and the fact that Visium HD's 2 µm bins do not align with cells and need their own training.

## Single-cell prediction from single-cell supervision

With Xenium or CosMx supervision the bag disappears and the problem becomes direct regression, but the targets become sparse counts. Tsang et al. established what has to change relative to the spot-level recipe, and the magnitude of the gap. Their baseline is the HEST linear-probe protocol applied to cells: frozen H-Optimus-0, final-layer class token, 112 x 112 µm tile at 20x centred on the cell centroid, linear head, MSE on log1p. Constructing 55 x 55 µm pseudo-spots from the same Xenium data and predicting pooled expression gives mean per-gene PCC 0.375 over the 5K panel and 0.428 over HVG50, matching HEST's reported spot-level performance. The identical encoder and probe applied to single cells gives 0.065. Tile-level self-supervised objectives produce representations that localize regional morphology, not individual cells.

Five changes recover most of the gap, cumulatively, from 0.065 to 0.174 on the 5K panel:

- A two-layer MLP head with a 512-unit hidden layer in place of the linear probe: 0.065 to 0.110. Frozen embeddings retain expression-relevant information a linear map cannot extract.
- Cell-localized token pooling in place of the class token: 0.110 to 0.135. Mean-pool the patch tokens whose spatial centres fall inside the cell mask, falling back to the nearest token when none does. Centroid-based variants requiring no boundary mask (mean or distance-weighted pooling within 5 µm) lose only 7.3% and 4.6% respectively against mask-based pooling while still beating the class token by 16.4% and 20.2%, which makes the method deployable on H&E alone with nuclei detected by CellViT++ (Ch. 68).
- 40x input over a 47.6 x 47.6 µm field of view in place of 20x over 112 x 112 µm: 0.135 to 0.146. Both extremes are worse: a 10x field loses 19.8% because surrounding tissue dilutes the target cell's signal, and an isolated single-cell crop loses 15.5% because it removes microenvironmental context and is poorly matched to the encoder's pretraining distribution.
- Poisson negative log-likelihood on raw counts in place of MSE on log1p: 0.146 to 0.161, with the largest gain on HVG50.
- LoRA adapters (rank 16, $\alpha$ = 32, dropout 0.05) on the query, key and value projections of every attention block, fitted on a disjoint cohort: 0.161 to 0.174.

```python
import torch, torch.nn as nn, torch.nn.functional as F


class CellLocalizedPoissonHead(nn.Module):
    """Mask-pooled patch tokens -> Poisson rates over a large gene panel.

    tokens  (B, T, D)  patch-token embeddings from a frozen ViT tile encoder
    member  (B, T)     1 where the token centre lies inside the target cell
    counts  (B, G)     raw transcript counts for that cell
    """

    def __init__(self, d_in: int, n_genes: int, d_hidden: int = 512):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d_in, d_hidden), nn.ReLU(),
                                 nn.Linear(d_hidden, n_genes))

    @staticmethod
    def pool(tokens, member, centre_idx):
        w = member.clone()
        empty = w.sum(1) == 0                       # no token inside the mask
        if empty.any():                             # fall back to nearest token
            w[empty] = F.one_hot(centre_idx[empty], w.shape[1]).to(w.dtype)
        return (tokens * w.unsqueeze(-1)).sum(1) / w.sum(1, keepdim=True)

    def forward(self, tokens, member, centre_idx):
        z = self.pool(tokens, member, centre_idx)
        return F.softplus(self.mlp(z)) + 1e-6       # per-gene rate lambda

    @staticmethod
    def loss(rate, counts):
        # Poisson NLL without the constant log(y!) term; mean over cells, genes.
        return (rate - counts * torch.log(rate)).mean()
```

The adapted model's results against prior single-cell methods on the 5K panel: mean per-gene PCC 0.174 ± 0.014 against SpatialEx 0.094 ± 0.009, GHIST 0.081, BLEEP 0.065 and zero-shot OmiCLIP 0.029; mean per-cell PCC 0.280 ± 0.033 against SpatialEx 0.242 ± 0.031; detection AUROC (binarizing counts at > 0) 0.800 ± 0.009 against 0.642 ± 0.005. The adaptations transfer across backbones, holding for Prov-GigaPath and even for a DINOv3 model distilled on non-pathology LVD-1689M data. The authors are explicit that 0.174 across 5,101 genes at single-cell resolution is a weak absolute result, that it partly reflects the sparsity and variable probe-detection efficiency of Xenium rather than only model error, and that enrichment analyses over the least-improved genes should be read as hypothesis-generating rather than as evidence that particular programmes are morphologically unpredictable. GHIST (Fu et al., *Nat. Methods* 22:1900-1910, 2025) takes the alternative route of multi-task learning with auxiliary cell-type and neighbourhood-composition heads and a scRNA-seq reference; in this comparison those components were disabled for an H&E-only match.

## Visual-omics foundation models

Contrastive alignment of histology and transcriptomics treats the two modalities as views of the same tissue rather than as input and target. OmiCLIP (Chen W. et al., *Nat. Methods* 22:1568-1582, 2025) encodes a Visium spot's transcriptome *as text*: Ensembl IDs are mapped to gene symbols, housekeeping genes removed, the remainder ranked by expression, and the top 50 symbols concatenated into a space-separated sentence. Image and gene-sentence encoders plus a multimodal fusion decoder are trained with CoCa, with a contrastive loss pulling paired embeddings together in a shared 768-dimensional space. ST-bank holds 2,185,571 paired image-transcriptomics pairs from 1,007 samples across 32 organs and 113 studies, covering healthy, cancer, heart failure and Alzheimer's tissue, filtered for duplicates and images below 2,000 x 2,000 px.

Loki, the platform built on it, exposes five tasks: aligning ST-to-ST and H&E-to-ST sections by coherent point drift over the embeddings (median Pearson 0.88 and 0.86 on ovarian carcinosarcoma, against 0.26 to 0.71 for baselines); annotating H&E regions from bulk RNA-seq profiles or marker lists (marker-gene F1 0.59 to 0.96, against 0.03 to 0.34 for OpenAI CLIP, best when combined with PLIP); estimating cell-type composition from H&E or ST against an scRNA-seq reference; retrieving transcriptomic profiles matching a query image (Recall@5% 0.117, Recall@10% 0.208, roughly three times CLIP and PLIP); and predicting expression (best MSE in 28 of 39 heart samples, best PCC in 16 of 39).

The retrieval numbers deserve attention because they are the model's native task. Recall@10% of 0.208 means that for roughly four queries in five, the matching profile is not in the top decile of a ranked corpus. The authors name the structural limit: OmiCLIP is contrastive, not generative, so it retrieves similar profiles and cannot produce a query image's transcriptome. Alignment, where two sections of the same tissue are being matched, is the task the embedding geometry actually supports well, and it is the one with the highest reported numbers. The other stated limits are a corpus three orders of magnitude smaller than general vision-language pretraining, underrepresentation of rare conditions among 32 organs, and the possibility that fusing two modalities adds noise when one dominates. As an expression predictor OmiCLIP evaluated zero-shot reaches 0.029 on a 5K single-cell panel, so the alignment-trained embedding does not transfer to cell-resolved regression.

## Efficient large-panel inference

Most published methods predict 50 to 250 genes, chosen as the top highly variable set, because the prediction head scales with panel size and because generative pipelines scale worse. Clinical use wants 1,000 or more. GeneFlow (Zhang et al., KDD 2027; arXiv 2611.17899) addresses the cost directly. Gene expression is mapped into a fixed number $h$ of latent *gene module tokens* by a learned projection, $Z^{(k)} = \phi(x^{(k)}W + b) + P$ with $W \in \mathbb{R}^{G \times (hd)}$, so the token count is decoupled from $G$ and the per-spot sequence length stays constant as the panel grows. A 12-block DiT with 6-head attention is conditioned on a pathology-foundation-model embedding and a sinusoidal time embedding via adaLN-Zero modulation.

The generative formulation is flow matching with an endpoint parameterization. On the linear path $x_t = (1-t)x_0 + t x_1$ the conditional velocity is $v = x_1 - x_0 = (x_1 - x_t)/(1-t)$, so a network predicting the terminal expression $\hat{x}_1$ rather than the velocity yields $v_\theta(x_t, t, c_I) = (\mathrm{net}_\theta(x_t,t,c_I) - x_t)/(1-t)$, with training supervised in velocity space. The argument for predicting the endpoint is that the intermediate state $x_t$ generally lies off the low-dimensional manifold of real expression profiles, and anchoring the predicted velocity to an explicitly supervised clean endpoint points the flow toward biologically plausible regions. The prior is zero-inflated negative binomial rather than Gaussian, matching the sparsity and overdispersion of count data. Implementation details that matter for stability on sparse inputs: parameter-free RMSNorm throughout, squared ReLU in the MLP blocks, and query-key normalization.

Measured on four HEST-1k cohorts (kidney, HER2ST, PRAD Visium, mouse brain), PCC at panel sizes 10, 50, 200 and 1,000 improves over ST-Net, EGN, BLEEP, TRIPLEX, Stem and STFlow, with the largest relative gains at the largest panel: PCC-1000 of 0.3159 on kidney against 0.1923 for the next best (TRIPLEX), 0.4307 on PRAD against 0.3910 (Stem), 0.6738 on HER2ST against 0.6564 (STFlow), 0.2882 on mouse brain against 0.2827 (TRIPLEX). The efficiency figures are the point of the method: 7.3M parameters, 0.31 GFLOPs and 0.61 s profiled inference, against Stem at 35.0M, 42.79 GFLOPs and 554 s, and STFlow at 8.1M, 53.35 GFLOPs and 1.02 s. Two orders of magnitude of FLOPs separate a diffusion pipeline from a single-pass endpoint prediction at comparable or better accuracy.

The same efficiency conclusion appears in the component-decomposition work from the opposite extreme. CGL-Linear is a single linear solve: on 50k spots it trains in roughly 2 s and infers in under 0.25 s, against SEPAL at 28.6 s training, BLEEP at 99.4 s and HistoPrism at 125.3 s, with parameter counts from 0.39M (BLEEP) to 37.2M (HEXST). A closed-form affine readout on frozen features achieves the best macro flat PCC, gene PCC and local $R^2$ of any method tested across ten HEST-1k cohorts at four panel sizes.

## The ceiling

Four independent evaluations converge on the same picture, and the practical implications follow from it rather than from any single number.

Morphology carries between-gene variation well and within-slide spatial variation poorly. Flat correlations of 0.7 to 0.9 on cohorts like liver and brain are real and almost entirely attributable to the model learning which genes are highly expressed; within-slide $R^2$ for the same predictions is near zero and frequently negative. Any paper reporting only a pooled correlation has reported a number whose dominant term is a property of the gene panel.

The predictable set is small and identifiable in advance: high-expression genes with high Moran's I. Within that set, performance is genuinely useful (per-gene PCC 0.643 on 50 SVGs at single-cell resolution). Outside it, a 5,000-gene panel at single-cell resolution reaches 0.174, and detection (expressed or not) at AUROC 0.800 is a more honest claim than quantification.

Architectural complexity has not paid. Single-patch CNNs match neighbourhood- and context-aware architectures; a closed-form linear readout beats hierarchical transformers, graph predictors and flow models on frozen features; an ImageNet ResNet-50 is within noise of billion-parameter pathology encoders under a ridge head. What does pay is matching the objective and the representation to the data: within-slide supervision, cell-localized pooling, 40x inputs, and a count likelihood.

Resolution is the hard wall. The same frozen encoder and probe move from 0.375 at 55 µm pseudo-spot resolution to 0.065 at single-cell resolution on identical underlying measurements. Part of that is encoder mismatch and is recoverable by adaptation; part of it is that a sparse count in one cell is not predictable from the appearance of that cell, and no amount of adaptation recovers it.

Finally, the ground truth is itself noisy in ways that cap the achievable correlation. Spot-level data carries dropout, spillover between adjacent spots, and batch effects across cohorts; single-cell imaging data carries transcript spillover, segmentation error (Ch. 68) and gene-specific probe detection efficiency. A reported PCC of 0.17 against a measurement whose own replicate reproducibility is unknown is not interpretable as 17% of the biological signal, in either direction.
