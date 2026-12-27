# Chapter 243 - Heterogeneity as Signal

- [The statistical antecedents](#the-statistical-antecedents)
- [cryoDRGN](#cryodrgn)
  - [The cautions](#the-cautions)
- [cryoDRGN-AI](#cryodrgn-ai)
- [Benchmarks](#benchmarks)
- [Other parameterizations](#other-parameterizations)

Conventional reconstruction averages particles, treating their differences as noise. A cryo-EM dataset of a flexible or compositionally varying complex contains a distribution of states, and the variation is the biology. The methods in this chapter recover that distribution, and they are the experimental counterpart to the generative ensemble models of Part XXIV.

## The statistical antecedents

**3D classification** partitions particles into a fixed number of discrete classes, each independently refined. It works for compositional heterogeneity with well-separated states and fails for continuous motion, where discretizing a continuum into $k$ classes produces $k$ arbitrary snapshots.

**3D variability analysis** in cryoSPARC fits a linear subspace to the particle variation, finding principal components of density variation. Its internals were not verified for this chapter. Being linear, it represents a continuous motion as a straight line in density space, which is correct only for small displacements.

**Multi-body refinement** in RELION treats the complex as rigid bodies, each with its own soft mask, subtracting the signal of all other bodies from each particle image and recomputing that subtraction every iteration (Nakane and Scheres, *eLife* 2018, 7:e36861). Each body's orientation is stored relative to the consensus pose under Gaussian priors, and `relion_flex_analyse` runs PCA on the relative body orientations — three Euler angles and two in-plane translations per body — to produce motion movies and to split particles along an eigenvector.

The measured gains: for the *Plasmodium* ribosome with three bodies, the head improved from 4.0 to 3.7 Å, the large subunit 3.2 to 3.1 Å and the small subunit 3.3 to 3.2 Å, and the first eigenvector was **bimodal**, so splitting on it gave discrete states at 4.4 and 3.2 Å. For the yeast spliceosome B complex with four bodies, consensus resolutions of 3.9, 4.2, 4.6 and 9.2 Å improved to 3.8, 4.0, 4.5 and 5.1 Å in a first run and 3.7, 4.0, 4.5 and **4.4 Å** in a second.

The failure modes define the method's domain. Performance degrades progressively **below about 100 kDa per body**, with the smallest body tested, the spliceosome foot, at about 290 kDa. The rigid-body assumption breaks when a domain's internal structure changes, and combining the independently refined atomic models misrepresents the interfaces — in the spliceosome **a helix appeared broken**, which is chemically impossible. Sharp mask edges cause Fourier artefacts, and larger bodies must be listed first.

## cryoDRGN

cryoDRGN replaces the discrete or linear treatment with a variational autoencoder over a continuous latent space (Zhong, Bepler, Berger and Davis, *Nat. Methods* 2021, 18:176). An image encoder maps each particle to a Gaussian over a latent $z$ with a standard normal prior; the decoder is a **coordinate-based positionally-encoded MLP** taking a 3D Cartesian coordinate *and* $z$, evaluated on Fourier central slices at the particle's known orientation.

Two architectural choices matter. The decoder is a function of coordinates rather than a voxel grid, so the representation is resolution-independent and smooth in $z$. And **poses come from a prior consensus reconstruction and are not learned** — which is the limitation cryoDRGN-AI removes.

Simulated data used a one-dimensional latent; most real analyses use **10 dimensions**, recommended because it trained faster than lower dimensions. The latent encodes discrete and compositional heterogeneity, continuous conformational heterogeneity, **and** non-biological variation — impurities, ice artefacts and other out-of-distribution images, which were filtered.

Results: on EMPIAR-10076, where the original study's expert hierarchical 3D classification gave 13 structures in 4 major assembly states, cryoDRGN recovered the 4 major and the reported minor states **plus a new intermediate class C4 from about 1,100 particles — roughly 1% of the dataset** — confirmed by separate homogeneous refinement. On the EMPIAR-10180 spliceosome, traversing PC1 gives continuous SF3b and helicase motion matching multi-body refinement and 3DVA, **without** multi-body's rigid-body boundary artefacts.

### The cautions

The paper's own warnings are the canonical statement of this method class's interpretive limits, and they are quoted directly because paraphrase weakens them:

- Structures reconstructed from unoccupied regions of the latent space "will not in general correspond" to physical structures.
- The objective "does not guarantee that the latent space layout (or its 2D visualization) will produce interpretable features of the underlying energy landscape" — the authors offer "pseudo-conformational landscape" as the honest reading.
- "The parameterization of a reaction coordinate is non-unique" — latent distance need not track distance along the true coordinate.
- Trajectories through latent space "do not necessarily reveal the kinetically preferred path."
- "The interpretation of the cryoDRGN latent space is highly dataset-dependent."

The paper **never invokes a Boltzmann distribution**, and that claim should not be attributed to it.

## cryoDRGN-AI

cryoDRGN-AI makes reconstruction fully ab initio by removing the dependence on prior poses, and the architectural reason is worth stating: it is an **autodecoder**, not an autoencoder. Latent variables are stored and optimized directly by gradient descent, motivated by the finding that an encoder trained to predict poses **overfits at SNR below about −10 dB**, which prevents true amortization (Levy, Raghu, Feathers, Zhong et al., bioRxiv 10.1101/2024.05.30.596729).

Pose estimation runs in two stages: hierarchical pose search over increasingly fine SO(3) × R$^2$ grids, then a switch to stochastic gradient descent refinement, with a default switch point of $\max(2N, 500{,}000)$ images; at 128 × 128, SGD is 20× faster than hierarchical search.

All results below are **single-shot, fully ab initio on the deposited unfiltered stacks**:

- **Pre-catalytic spliceosome** (EMPIAR-10180): recovers the continuous bending motion and clusters broken or denatured particles separately in latent space.
- **Assembling bacterial large ribosomal subunit** (EMPIAR-10076): recovers the compositional assembly states and groups previously discarded particles.
- **SARS-CoV-2 spike** (below 500 kDa): recovers closed and open states and the RBD transition.
- **DSL1/SNARE** (EMPIAR-11846, 255 kDa): the published workflow needed iterative classification to reach a 6.2 Å consensus from 49,947 of 214,511 particles; cryoDRGN-AI selected 75,854 particles by k-means in latent space and a second run revealed a continuous hinging motion. cryoSPARC multiclass ab initio and 2D classification failed to recover the full variability.
- **V-ATPase** (EMPIAR-10874): from 267,216 particles, filtered junk to 177,481, found three rotary states, and identified a **new state — mEAK-7 bound to the back of rotary state 3** — not previously described.
- **Ankyrin-1 complex** (EMPIAR-11043, more than 700,000 picked particles): reproduced all six published classes, and sampling 100 k-means centroids revealed the hypothesized-but-unshown **supercomplex** state — Rh heterotrimer plus aquaporin-1 plus three band-3 I-II-III dimers plus an unknown protein Y — validated by independent homogeneous refinement on 20,000 particles and reproduced in 1 of 80 cryoSPARC 3D classes using cryoDRGN-AI poses.
- **Ab initio subtomogram averaging**: the *M. pneumoniae* 70S ribosome (EMPIAR-10499) with 11 tilts per particle, recovering the P state, the EF-Tu·P state and the A,P state in one step, plus polysome neighbours.

The pattern across these is consistent and is the argument for the approach: states exist in deposited data that the original curation discarded, and a method that reconstructs from the unfiltered stack finds them.

## Benchmarks

CryoBench provides ground truth, which real data cannot (Jeon, Raghu, Cossio, Zhong et al., arXiv:2408.05526).

| Dataset | Heterogeneity | Images | SNR |
|---|---|---|---|
| IgG-1D | 100 conformers, 3.6° dihedral steps (1-D circular Fab rotation) | 100k | 0.01 |
| IgG-1D-noisier / -noisiest | same | 100k | 0.005 / 0.001 |
| IgG-RL | 100 random 5-residue linker conformations | 100k | 0.01 |
| Spike-MD | 46,789 MD snapshots of activating SARS-CoV-2 spike, 2 collective variables | 100k | 0.1 |
| Ribosembly | 16 bacterial ribosome assembly states, non-uniform populations | 335,240 | 0.01 |
| Tomotwin-100 | 100 cellular complexes | — | 0.01 |

Metrics: neighbourhood similarity, **information imbalance** (asymmetric, 0-1, with (0,0) meaning locally equivalent), ARI and AMI from k-means at $k$ equal to the ground-truth state count, and Per-Image FSC summarized as FSC-AUC — the authors argue AUC is more sensitive to structural differences than a single FSC cutoff.

Ten methods were compared. By mean FSC-AUC, **RECOVAR is best on IgG-1D (0.386), IgG-RL (0.363), Ribosembly (0.429) and Spike-MD (0.362)**; cryoDRGN wins Tomotwin-100 (0.316); 3D classification ab initio is worst everywhere (0.032-0.206). On clustering, Ribosembly ARI gives RECOVAR 0.968 > Opus-DSD 0.891 > cryoDRGN 0.873 ≫ cryoDRGN2 0.529, while Tomotwin-100 ARI gives **cryoDRGN 0.956** (AMI 0.983) ≫ Opus-DSD 0.500 > RECOVAR 0.315 ≫ 3DVA 0.058, cryoDRGN-AI 0.086 and 3D classification 0.046.

The rank reversal between the two clustering datasets is the result to take seriously: a linear method wins on one and loses by an order of magnitude on the other. There is no uniformly best method, and benchmark choice determines the ranking.

Documented failures: 3DFlex does not capture the rotating Fab on IgG-1D. Ab initio methods **fail entirely at the lowest SNR (0.001)**. On Spike-MD, neighbourhood similarity is **below 35%** at small to intermediate radii for every method, and neither ground-truth collective variable correlates well with any UMAP — **continuous MD-scale flexibility remains unsolved**. On Tomotwin-100, all ab initio and 3D classification methods fail; linear methods have limited capacity for roughly 200 kDa complexes; and the authors caveat that fixed-pose heterogeneous reconstruction on a 100-species mixture is an unrealistic setting. Benchmark limitations: simple Gaussian noise, with a more realistic multislice simulation giving qualitatively similar rankings at minutes per image, and compositional and conformational heterogeneity never combined.

**CAHRA** is the community blind assessment, and it is the development this area most needed (Feathers, Cossio, Zhong et al., bioRxiv 10.64898/2026.09.15.751515). Announced 25 July 2025, datasets released 1 November 2025, a seven-month blind evaluation closing 13 June 2026, winners notified July 2026, review workshop September 2026.

- **Challenge 1, compositional:** 1,613,664 experimental particles at 1.01 Å/pixel, box 288, poses withheld. Four targets of similar size and overlapping symmetry — ADH, aldolase, GDH, PKM2 — plus two decoys: $\gamma$-globulin, too heterogeneous, and $\beta$-amylase, which unexpectedly formed a 2D lattice giving good 2D classes but no isotropic 3D reconstruction. Composition: PKM2 40.7%, aldolase 14.8%, GDH 11.5%, ADH 13.2%, $\gamma$-globulin 10.0%, $\beta$-amylase 9.8%. Difficulty was tuned by **radiation damage** — particles re-extracted from the first or last 30 frames — and identities obscured by reordering, regrouping by defocus, renaming micrographs and perturbing the CTF angle.
- **Challenge 2, conformational plus atomic modelling:** 1,753,470 simulated particles at 1.0 Å/pixel from **100 reference conformations drawn from the first 200 ns of a 1 µs MD run of human presequence protease (PDB 6XOU)**, simulated with Roodmus and Parakeet into 6,668 micrographs. Participants had to submit **10-100 atomic models**, chosen because volume-comparison metrics for conformationally varying maps are not established or standardized.
- **Challenge 3, pose entanglement:** 30,000 particles from CALHM2 open and closed structures (6UIV, 6UIW) at a fixed 0.185:0.815 ratio with a strongly side-view-biased orientation distribution — only 3% uniformly oriented — testing whether conformational state estimates become entangled with pose when the conformational change lies along the under-sampled axis.

Data are at EMPIAR-13973, EMPIAR-14006 and EMPIAR-13991. **Full competition results are promised in a follow-up manuscript** and were not in the paper read here.

## Other parameterizations

Several families compete with the coordinate-MLP decoder. cryoSTAR and CryoDyna use deformation fields; Gaussian-mixture and deformable 3D-Gaussian parameterizations have become a distinct subfield in 2026 (CryoSplat, arXiv:2508.04929; CryoGaussian, arXiv:2611.26128; CryoSHARP, arXiv:2612.09739, unifying homogeneous and heterogeneous reconstruction; deformable 3D Gaussians, arXiv:2512.21599; hierarchical Gaussian mixtures with part discovery, arXiv:2506.09063). DeepHEMNMA and MDSPACE take a normal-mode approach, and tomoDRGN and cryoDRGN-ET extend to tomography. None of these was verified in detail for this chapter.

Two further directions change the problem's shape. Fold'EM infers atomic structure **directly from particles, bypassing the map** (arXiv:2610.01358), and CryoHype reconstructs on the order of a thousand structures with transformer hypernetworks (arXiv:2512.06332). CryoJAX is the JAX image simulator now used as the simulation backend for CAHRA's Challenge 3 (O'Brien, Astore et al., *Biological Crystallography* 2026, 82(3)).
