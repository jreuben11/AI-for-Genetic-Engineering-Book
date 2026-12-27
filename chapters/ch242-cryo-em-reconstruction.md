# Chapter 242 - Cryo-EM Reconstruction

- [Particle picking](#particle-picking)
- [Particle sorting](#particle-sorting)
- [Resolution estimation](#resolution-estimation)
- [De novo model building](#de-novo-model-building)

Single-particle cryo-EM reconstructs a three-dimensional density from tens to hundreds of thousands of noisy two-dimensional projections of individual molecules in random orientations. Every step is an inference problem: which image regions contain particles, what orientation each particle had, what contrast transfer function applied, and which particles are of the same object. This chapter covers the homogeneous pipeline and model building; heterogeneity is Ch. 243.

## Particle picking

Topaz reframes picking as positive-unlabeled learning, since a human annotator marks some particles and leaves the rest unlabeled rather than marking negatives (Bepler et al., *Nat. Methods* 2019, 16:1153). Its GE-binomial objective matches per-minibatch positive counts to a binomial with parameter $\pi$, the known positive fraction, with $\lambda = 1$; $\pi$ per dataset ranged 0.012-0.1.

The head-to-head on a Toll receptor is the informative comparison. Topaz trained on **686 labelled particles** kept 1,006,089 of 1,010,937 picks after a single round of 2D classification — about a 0.5% false-positive rate — and reached **3.70 Å with sphericity 0.731**. Difference-of-Gaussians picking gave 3.86 Å and sphericity 0.652 after four rounds of 2D classification; template picking 3.92 Å and 0.706; crYOLO found 131,300 particles reaching 6.8 Å; DeepPicker found nothing even at threshold 0.

Particle-count gains over published sets: **3.22×** for the T20S proteasome (EMPIAR-10025), 1.72× for the 80S ribosome (EMPIAR-10028), 3.68× for aldolase (EMPIAR-10215), with T20S resolution improving about 0.15 Å and aldolase reaching 2.63 Å at FSC 0.143. GE-binomial beat GE-KL significantly at 10 positives and at 1000 on EMPIAR-10234, and was equivalent elsewhere.

The two results to carry: a learned picker trained on a few hundred particles reduces the 2D classification burden from four rounds to one, and the low false-positive rate matters more than the raw count, because cleanup is the expensive part.

## Particle sorting

More particles is not monotonically better. CryoSieve tests this directly with iterative sieving: reconstruct from the retained particles, score each particle on high-frequency agreement with a reference projection, and discard the lowest 20% per iteration with a linearly rising highpass cutoff (Zhu et al., *Nat. Commun.* 2023, 14:7971).

The headline result: the **finest subset is 21.0-32.8% of each published final stack** — CryoSieve discards 67.2-79.0% of particles without degrading the map.

| Dataset (EMPIAR) | Final stack | Subset (%) | Subset half-map | Rosenthal B-factor (Å$^2$) |
|---|---|---|---|---|
| TRPA1 (10024) | 43,585 | 11,426 (26.2%) | 3.90 Å | 198.5 → 147.3 |
| Haemagglutinin (10097) | 130,000 | 34,078 (26.2%) | 3.62 Å | 226.9 → 146.4 |
| LAT1-CD98hc (10264) | 250,712 | 65,687 (26.2%) | 3.11 Å | 147.3 → 94.9 |
| pfCRT (10330) | 16,905 | 4,429 (26.2%) | 3.37 Å | 235.8 → **66.8** |
| TSHR-Gs (11120) | 41,054 | 13,465 (32.8%) | 2.96 Å | 96.9 → 62.4 |
| TRPM8 (11233) | 42,040 | 13,789 (32.8%) | 2.98 Å | 110.1 → 82.2 |
| Apoferritin (10200) | 382,391 | 80,194 (**21.0%**) | **1.81 Å** | 81.6 → 49.2 |
| Streptavidin (10269) | 23,991 | 7,772 (32.4%) | 2.99 Å | 90.4 → 69.3 |

B-factor reductions span 21.1-169.0 Å$^2$, the largest being pfCRT's 169.0.

The interpretation is that published final stacks contain a majority of particles that contribute noise at high frequency — damaged, partially denatured, or compositionally different — and that removing them improves the amplitude falloff. The authors report that CryoSieve removes wrong-pose and wrong-CTF particles with more than 90% accuracy, while noting these are also removable by non-alignment classification, and that the discarded particles retain information that does not improve the finest subset.

Documented limitations: the score depends on reconstruction *amplitudes*, so cryoSPARC could not be used for the sieving reconstructions. Streptavidin, collected with a phase plate, failed ab initio reconstruction and 2D comparison was ineffective. And residual gaps to the theoretical particle limit remain large — 21.9× for TRPA1, attributed to an older microscope, 35.6× for haemagglutinin with tilted collection and thicker ice, 9.8× for LAT1 and 6.3× for TRPM8.

## Resolution estimation

The Fourier shell correlation between two independently refined half-maps, thresholded at 0.143, is the standard resolution figure. It is a self-consistency measure between two halves of the same data, not an accuracy measure against ground truth, and it is sensitive to masking — a tight mask raises the apparent resolution by excluding disordered density. Critiques of the 0.143 criterion exist and were not read for this chapter.

Local resolution varies within a map, often by more than an ångström between a rigid core and a peripheral domain, so a single global figure describes the best-ordered part. Any mechanistic claim about a specific region should quote that region's local resolution.

Map-model validation is separate from resolution. **Q-score** measures how closely an atom's radial density profile matches a reference Gaussian (Pintilie et al., *Nat. Methods* 2020, 17:328). For each atom, map values are sampled on spherical shells from 0 to 2.0 Å with 8 points per shell, using only points nearer to this atom than to any other, and correlated against $y = A\exp\{-\frac{1}{2}((x-\mu)/\sigma)^2\} + B$ with $\mu = 0$, $\sigma = 0.6$ Å, $A = \text{avg}_M + 10\sigma_M$ and $B = \text{avg}_M - 1\sigma_M$.

Its use is descriptive: Q ≥ 0.8 to call a water resolved in a cryo-EM map, ≥ 0.9 for solvent in a 1.5 Å X-ray map, and **the paper recommends no formal cutoff**. The limitations are specific and important. Q assumes a correctly fitted model, so a misplaced atom also scores low and the score cannot distinguish the two cases. Q can be negative. **Q starts to decrease beyond about 1.30 Å resolution**, because very sharp density profiles become narrower than the reference Gaussian — so the score is non-monotonic in resolution at the high end. Average Q approaches 0 around 6-7 Å, making the score useful only better than about 5-6 Å. It is sensitive to grid step size and to over-sharpening, correlates weakly with B-factors, and says nothing about stereochemistry.

EMRinger and CaBLAM thresholds were not verified for this chapter.

## De novo model building

**ModelAngelo** builds protein models into cryo-EM density automatically (Jamali, Käll, Scheres et al., *Nature* 2024, 628:450). Trained on 3,715 map-model pairs better than 4 Å, tested on 177 structures at 4 Å or better released between 1 April 2022 and 9 February 2023.

It **built 77% of 410,585 test residues**, where the criterion is a C$\alpha$ within 3 Å of the deposited position *and* the correct amino acid; 85% excluding the 51,446 residues with Q-score below 0.4. Backbone RMSD stays below 1.0 Å even at Q-score 0.4. On a 27-structure subset, DeepTracer reaches about 80% completeness only at 2.5-3 Å local resolution while **ModelAngelo reaches about 80% down to 3.5-4 Å**, with Phenix, Demo-EM and Buccaneer considerably lower. Runtime ranges from 2 minutes for 54.7 kDa to 53 minutes for 1.85 MDa on one A100, with a 110,742-residue phycobilisome taking 23 hours.

The hidden-Markov-model sequence identification is the capability that changes workflows. On PDB 7Y5E it identified **all six** unknown chains, with E-values from $5.8\times10^{-66}$ to $6.4\times10^{-2}$, where findMySequence found two; on the *Chlamydomonas* axoneme it identified RSP24-27, FAP92 and FAP374 — RSP27 from a 33-residue fragment — where findMySequence found none. Identifying an unknown chain from its density is a different operation from building into known density, and it is how unexpected components of a complex get named.

Nucleic acids: backbone RMSD from about 2 Å at worst to below 0.5 Å at best, sequence completeness from about 80% to 20%, and the model **cannot reliably distinguish the two purines or the two pyrimidines at 2.5 Å or worse**. Limitations: output needs refinement with Servalcat or Phenix and manual checking below 3.5-4.0 Å; the test set excluded structures above 30,000 residues and icosahedral viruses; and an HMM constant $d = 0.5$ was set arbitrarily and never optimized.

**CryoREAD** handles nucleic acids specifically with a cascaded two-stage U-Net detecting phosphate, sugar and base positions, then mean-shift clustering, a vehicle-routing formulation for backbone tracing, and dynamic programming plus constraint programming for sequence assignment (Wang, Terashi and Kihara, *Nat. Methods* 2023, 20:1739). Across 68 experimental maps from 2.0 to 5.0 Å: coverage 85.7% of atoms within 5 Å; **backbone recall 0.857** (sugar 0.910, phosphate 0.814); **sequence recall 0.525**; base-type identification A 55.0%, U/T 53.0%, C 65.4%, **G 80.7%**; backbone RMSD 3.29 Å improving to 3.19 Å after refinement, base RMSD 3.10 Å.

Against Phenix `map_to_model`, backbone recall 0.438 (0.536 masked) and sequence recall 0.174 (0.208 masked). Against auto-DRRAFTER on 11 RNA maps, 0.509 and 0.218 versus CryoREAD's 0.910 and 0.580; on 6 DNA maps, 0.135 and 0.053 versus 0.827 and 0.391.

The guanine asymmetry — 80.7% against about 55% for the others — reflects the physical fact that G is the largest base with the most distinctive density, and the general problem that purine-purine and pyrimidine-pyrimidine discrimination needs resolution the maps do not have. Failure modes: base-type assignment degrades with resolution and limits sequence matching; large structures emerge with backbone gaps and wrong base-pairing; predicted secondary structure was deliberately *not* used, judged insufficiently accurate (consistent with Ch. 233); and the output is intended as a starting model.

DeepMainmast is a separate tool and was not verified for this chapter.

```python
"""Map-model validation that reports what the figures mean.

A single global resolution describes the best-ordered part of a map. Local
resolution and per-residue Q are what a mechanistic claim about a specific
region needs.
"""
import numpy as np
import mrcfile


def fourier_shell_correlation(half_map_a: str, half_map_b: str, voxel_size_angstrom: float,
                              n_shells: int = 100):
    """FSC between two half-maps, and the resolution at the 0.143 threshold.

    This is self-consistency between two halves of the same data. A tight mask
    raises the apparent resolution by excluding disordered density, so the mask
    must be reported with the figure.
    """
    with mrcfile.open(half_map_a, permissive=True) as f:
        a = np.array(f.data, dtype=np.float32)
    with mrcfile.open(half_map_b, permissive=True) as f:
        b = np.array(f.data, dtype=np.float32)

    fa, fb = np.fft.fftn(a), np.fft.fftn(b)
    n = a.shape[0]
    freq = np.fft.fftfreq(n)
    kx, ky, kz = np.meshgrid(freq, freq, freq, indexing="ij")
    k = np.sqrt(kx**2 + ky**2 + kz**2)

    edges = np.linspace(0, k.max(), n_shells + 1)
    fsc, resolutions = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        shell = (k >= lo) & (k < hi)
        if shell.sum() < 10:
            continue
        num = np.real(np.sum(fa[shell] * np.conj(fb[shell])))
        den = np.sqrt(np.sum(np.abs(fa[shell]) ** 2) * np.sum(np.abs(fb[shell]) ** 2))
        fsc.append(num / den if den > 0 else 0.0)
        mid = 0.5 * (lo + hi)
        resolutions.append(voxel_size_angstrom / mid if mid > 0 else np.inf)

    fsc = np.array(fsc)
    resolutions = np.array(resolutions)
    below = np.flatnonzero(fsc < 0.143)
    resolution = float(resolutions[below[0]]) if len(below) else float(resolutions[-1])
    return {"resolution_angstrom_fsc_0143": resolution,
            "fsc_curve": list(zip(resolutions.tolist(), fsc.tolist()))}


def rosenthal_henderson_b_factor(particle_counts, resolutions_angstrom):
    """B-factor from the Guinier-like plot of ln(N) against 1/d^2.

    This is the quantity CryoSieve reduces: it measures how fast the signal
    falls off with resolution, so a lower B means fewer particles are needed
    for the same resolution.
    """
    n = np.asarray(particle_counts, float)
    d = np.asarray(resolutions_angstrom, float)
    x = 1.0 / d**2
    slope, intercept = np.polyfit(x, np.log(n), 1)
    return {"b_factor_angstrom_squared": float(2.0 * slope),
            "intercept": float(intercept)}
```
