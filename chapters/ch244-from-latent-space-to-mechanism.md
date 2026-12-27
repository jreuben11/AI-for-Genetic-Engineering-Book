# Chapter 244 - From Latent Space to Mechanism

- [What a latent density is](#what-a-latent-density-is)
- [The four gaps](#the-four-gaps)
- [Combining density with generated ensembles](#combining-density-with-generated-ensembles)
- [What a latent analysis can support](#what-a-latent-analysis-can-support)

A heterogeneity method returns a cloud of points in a learned latent space and a decoder that turns any point into a density. The temptation is to read the cloud as a free-energy landscape and a path through it as a reaction pathway. This chapter establishes what that reading can and cannot support, because the inferential gap is where most over-claiming in this area occurs.

## What a latent density is

The latent embedding's density reflects how many particles occupy each region, which depends on the equilibrium populations of the states *and* on everything the experiment did to them. Taking the second part seriously is the whole difficulty.

A relative free energy can be written from the embedding density:

$$\Delta G_{AB} = -k_B T \ln \frac{\rho_A}{\rho_B}$$

and this is what the current state of the art computes. The 2026 work that attempts the latent-to-free-energy step most directly is explicit about its scope: it computes **only relative free energies**, with pathway cost as the negative log-density, and states that the latent density **has not been directly linked to a physical energy function** (*Cryo-EM as latent structural landscape microscopy*, Dai, Chen, Li, Zhang, Yu et al., bioRxiv 10.64898/2026.04.10.717737).

That work's pipeline: a self-supervised encoder, CryoUNI, pretrained on about 22.6 million particles and adapted per dataset as a VAE; kernel density estimation over the embeddings; then WAVE, which finds density peaks as discrete states, draws watershed boundaries and traces transition pathways.

Its results establish that the latent axes can correspond to physical coordinates. For integrin $\alpha_v\beta_8$, latent axes against MD leg angles give **PC1-$\theta$ $r = 0.982$ and PC2-$\phi$ $r = 0.963$**, referenced to 20 × 1 µs of MD (160,000 snapshots). On Ribosembly, 16 peaks with **99.4% state accuracy** and a latent-distance versus structural-similarity Mantel $r = -0.887$. On Tomotwin-100, accuracies of 99.96% (WAVE), 99.98% (k-means) and 99.97% (GMM). On IgG-1D, mean AUC-FSC 0.368. For LIS1-dynein (EMPIAR-12715), 12 sub-states at 2.75-6.44 Å including a claimed new Straight/2x state with a second LIS1 copy, not independently validated in the text. For KCTD5/CUL3$^{\text{NTD}}$/G$\beta\gamma$ (EMPIAR-11734), four states at above 91% per-class agreement and two pathways, A→D→C and A→B→C.

Its stated cautions are the ones that bound every claim in this chapter. The observed state distribution **may not equal equilibrium occupancy** because of preferred orientation, uneven ice thickness and particle curation. And the latent space is learned from noisy 2D projections, so **membrane or detergent density can dominate over conformational signal** — a latent axis that correlates with nothing biological may be tracking micelle size.

## The four gaps

**Occupancy is not population.** Air-water interface denaturation, preferred orientation, ice-thickness variation and every curation step applied before embedding all reweight the particle distribution. A state that adsorbs preferentially to the interface is depleted; a state with a preferred orientation is over-represented in some views and may be discarded by orientation-balancing. None of this is corrected by the embedding, and the correction factors are not generally known.

**Latent distance is not physical distance.** cryoDRGN's authors state that the parameterization of a reaction coordinate is non-unique (Ch. 243), and the integrin result above shows what the favourable case looks like — $r > 0.96$ against known coordinates. The favourable case is not the general one, and establishing it required 160,000 MD snapshots as a reference.

**A latent trajectory is not a pathway.** A path through latent space visits intermediate embeddings, and the structures decoded from them may not be physical: cryoDRGN's authors warn that structures from unoccupied regions "will not in general correspond" to physical structures. Even where every point on the path is occupied, the path is a line drawn through a cloud and not a kinetic route — "trajectories through latent space do not necessarily reveal the kinetically preferred path."

**Discrete and continuous are a modelling choice.** Whether a dataset is described as $k$ discrete states or a continuous coordinate depends on the clustering applied, and the same embedding supports both descriptions. Ribosembly's 16 states are genuinely discrete because the states differ compositionally; the spliceosome's bending is genuinely continuous. Most datasets are in between, and the reported description is partly a decision.

```python
"""Reading a latent embedding: relative free energies, watershed state
assignment, and the diagnostics that say whether the reading is supportable.
"""
import numpy as np
from scipy.ndimage import label, maximum_filter
from scipy.stats import gaussian_kde, spearmanr

KT_KCAL = 0.001987204259 * 277.0  # cryo-EM samples are vitrified; T is not meaningful


def latent_density(embeddings, grid_points=64, bandwidth=None):
    """KDE over a 2D projection of the latent space."""
    z = np.asarray(embeddings, float)[:, :2].T
    kde = gaussian_kde(z, bw_method=bandwidth)
    lo, hi = z.min(axis=1), z.max(axis=1)
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], grid_points),
                         np.linspace(lo[1], hi[1], grid_points), indexing="ij")
    rho = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    return gx, gy, rho


def relative_free_energy(rho, kT=KT_KCAL):
    """-kT ln(rho), zeroed at the maximum.

    This is a relative quantity over the embedding density, and the density is
    not a Boltzmann density: it is particle occupancy, which carries every
    experimental bias listed in this chapter. Report it as a pseudo-landscape.
    """
    r = np.asarray(rho, float)
    with np.errstate(divide="ignore"):
        g = -kT * np.log(r / r.max())
    return np.where(np.isfinite(g), g, np.nan)


def find_states(rho, neighbourhood=3, min_relative_density=0.05):
    """Density peaks as candidate discrete states, with watershed-style labelling."""
    r = np.asarray(rho, float)
    peaks = (r == maximum_filter(r, size=neighbourhood)) & (r > min_relative_density * r.max())
    labels, n = label(peaks)
    centres = [tuple(np.mean(np.argwhere(labels == i + 1), axis=0)) for i in range(n)]
    return {"n_states": int(n), "peak_indices": centres,
            "peak_densities": [float(r[tuple(np.round(c).astype(int))]) for c in centres]}


def latent_physical_correspondence(embeddings, physical_coordinate):
    """Correlation between latent axes and a known physical coordinate.

    This is the only evidence that a latent axis means anything physical. Without
    an independent coordinate - from MD, from a measured distance, from a
    compositional label - a latent axis is an unlabelled direction.
    """
    z = np.asarray(embeddings, float)
    c = np.asarray(physical_coordinate, float)
    return {
        f"axis_{i}": {
            "pearson": float(np.corrcoef(z[:, i], c)[0, 1]),
            "spearman": float(spearmanr(z[:, i], c).statistic),
        }
        for i in range(min(z.shape[1], 5))
    }


def path_occupancy_check(embeddings, path_points, rho_threshold_quantile=0.1,
                         bandwidth=None):
    """Whether every point on a proposed pathway lies in an occupied region.

    Points below the threshold decode to structures the data does not support.
    A path that passes through them is an interpolation artefact.
    """
    kde = gaussian_kde(np.asarray(embeddings, float)[:, :2].T, bw_method=bandwidth)
    occupied = kde(np.asarray(embeddings, float)[:, :2].T)
    threshold = np.quantile(occupied, rho_threshold_quantile)
    path_density = kde(np.asarray(path_points, float)[:, :2].T)
    unsupported = path_density < threshold
    return {
        "fraction_unsupported": float(unsupported.mean()),
        "unsupported_indices": np.flatnonzero(unsupported).tolist(),
        "min_path_density": float(path_density.min()),
        "threshold": float(threshold),
        "path_is_supported": bool(not unsupported.any()),
    }
```

`path_occupancy_check` is the minimum diligence before publishing a latent trajectory as a mechanism, and `latent_physical_correspondence` is the minimum before labelling a latent axis.

The temperature in `relative_free_energy` is annotated deliberately: a vitrified sample has no meaningful temperature, and the particle distribution was frozen from whatever state the solution was in before plunging. Converting a density ratio to kcal/mol requires assuming the distribution reflects equilibrium at the pre-plunge temperature, which is an assumption and not a measurement.

## Combining density with generated ensembles

The complementary direction uses experimental density to constrain a generative model rather than reading mechanism out of density alone. Test-time supervision of Boltz-2 on cryo-EM density maps generates atomic conformational ensembles fitted to the data at inference (arXiv:2605.09832), and cryoWEight derives conformational ensembles from particle images using weighted ensemble simulations (bioRxiv 10.64898/2026.09.28.755042). Flexible fitting — MDFF, ReMDFF, ISOLDE — is the established version of the same idea, biasing a simulation toward the density.

All of these share one interpretive property, and it is the subject of Ch. 246: a restrained ensemble reproduces its restraint by construction, so the restraint cannot validate it. A model fitted to a density map agrees with that map because it was made to, and the evidence that it is right must come from held-out data.

A second caution applies specifically here. Fitting an ensemble to a density map inherits the map's biases — a map reconstructed from a curated particle subset reflects that curation, so an ensemble fitted to it reflects the curation too, one level further removed from the measurement.

## What a latent analysis can support

Three claims are well supported by the results in Ch. 243 and this chapter.

**That a state exists.** cryoDRGN's 1%-population intermediate on EMPIAR-10076, cryoDRGN-AI's V-ATPase mEAK-7 state and ankyrin-1 supercomplex are existence claims validated by independent homogeneous refinement on the assigned particles. This is the strongest use of these methods, and the validation step — refine the subset independently — is what makes it strong.

**That states are ordered along a coordinate.** Where an independent physical coordinate exists, correlation with a latent axis can be measured, as the integrin case shows at $r > 0.96$.

**That a dataset contains more variation than a consensus reconstruction shows.** This is now routine and is the reason to run a heterogeneity analysis at all.

Two claims are not supported without additional evidence: that the observed state frequencies are equilibrium populations, and that a latent trajectory is a physical pathway. Both require something the cryo-EM experiment does not provide — an independent measurement of populations, or kinetic data — and in their absence the honest term is the one cryoDRGN's authors proposed: a pseudo-conformational landscape.
