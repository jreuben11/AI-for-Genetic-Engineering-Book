# Chapter 514 - What Computational Anatomy Is

- [The orbit model](#the-orbit-model)
- [Actions on different kinds of anatomy](#actions-on-different-kinds-of-anatomy)
- [The observation model](#the-observation-model)
- [What the model excludes](#what-the-model-excludes)
- [How it differs from generic image analysis](#how-it-differs-from-generic-image-analysis)
- [One framework across scales](#one-framework-across-scales)
- [The measurement-to-inference chain](#the-measurement-to-inference-chain)
- [Choosing an entry point](#choosing-an-entry-point)

D'Arcy Thompson's *On Growth and Form* (1917) drew a grid over one fish, deformed the grid, and obtained another. Computational anatomy makes that drawing a computation: an anatomy is described by the transformation that carries a reference form onto it, and variation between individuals, species or genotypes is variation between transformations. The programme was assembled by Grenander and Miller out of Grenander's pattern theory (Grenander and Miller, *Q. Appl. Math.* 1998), in parallel with the landmark statistics of Kendall and Bookstein (Ch. 515), and the two lines now share most of their mathematics.

For genetic engineering the interest is the output. A genotype-to-phenotype model at organism scale (Ch. 444) needs a phenotype that is quantitative, comparable between individuals and rich enough to separate mechanisms. A femur length is the first two and not the third; a CT volume is the third and neither of the others. The methods of this track convert the volume into coordinates on a space where differences, averages, covariances and heritabilities are defined.

## The orbit model

Fix a **template** $m_0$: an image, a surface, a labelled volume or a set of points representing a canonical anatomy. Fix a group $G$ of transformations of the ambient space $\Omega \subset \mathbb{R}^d$, usually diffeomorphisms, that is, smooth maps with smooth inverses. The population of anatomies is modelled as the **orbit**

$$\mathcal{M} = G \cdot m_0 = \{\varphi \cdot m_0 : \varphi \in G\}$$

Three properties follow, and each does work later.

**Every element is comparable to every other.** For $m_1 = \varphi_1\cdot m_0$ and $m_2 = \varphi_2 \cdot m_0$, the transformation $\varphi_2 \circ \varphi_1^{-1}$ carries the first onto the second. Correspondence is not an annotation added to the data; it is what membership of the orbit means.

**Topology is constant.** A diffeomorphism neither tears nor glues, so every member of the orbit has the template's components, holes and adjacencies. This is the model's strongest assumption and the one biology breaks first.

**The metric on anatomy is inherited from the group.** A right-invariant distance $d_G$ on $G$ induces

$$d(m_1, m_2) = \inf\{d_G(\mathrm{id}, \varphi) : \varphi\cdot m_1 = m_2\}$$

so the difference between two anatomies is the length of the shortest transformation relating them. Miller, Trouvé and Younes identify the orbit structure, the embedding of shape in the physics of deformable continua, and the metrization of the space as the three components of the subject (*Annu. Rev. Biomed. Eng.* 2015). Which $d_G$ to choose is the subject of Ch. 519, and computing the infimum is the subject of Ch. 523.

The representation is overcomplete. All $\varphi$ in the coset $\varphi\,\mathrm{Stab}(m_0)$ produce the same anatomy, where $\mathrm{Stab}(m_0)$ is the set of transformations leaving the template unchanged. For a uniform region of an image, any motion inside the region is invisible. A deformation estimated there is produced by the regularizer, not by the data, and a statistic computed on it is a statistic of the prior.

## Actions on different kinds of anatomy

The same $\varphi$ acts differently on different objects, and using the wrong action is a silent quantitative error.

| Object | Action of $\varphi$ | What is conserved |
|---|---|---|
| Landmarks $q = (q_1,\dots,q_n)$ | $\varphi(q_i)$ | Labels |
| Image of a tissue property $I$ | $I\circ\varphi^{-1}$ | Intensity along the flow |
| Label map | $L\circ\varphi^{-1}$, nearest-neighbour or by probability channels | Set of labels |
| Mass density $\rho$ (counts, tracer) | $\lvert D\varphi^{-1}\rvert\,\rho\circ\varphi^{-1}$ | Total mass |
| Surface $S$ | $\varphi(S)$ | Topology, orientation |
| Surface normal, area-weighted | $\lvert D\varphi\rvert\, D\varphi^{-\top} n$ | Orientation; area changes with the map |
| Velocity field $v$ | $(D\varphi\, v)\circ\varphi^{-1}$ | Trajectories |

Images move by the *inverse* map because $\varphi\cdot(\psi\cdot I) = (\varphi\circ\psi)\cdot I$ must hold, and $I \mapsto I\circ\varphi$ composes in the wrong order. The practical consequence is that software stores $\varphi^{-1}$ to resample images and needs $\varphi$ to move points, and the two are routinely confused. Applying an image-resampling field to landmarks displaces them in the wrong direction, and for small deformations the result looks plausible.

The density row separates two meanings of a voxel. If a voxel holds a concentration, warping leaves its value alone; if it holds an amount, expansion dilutes it. Voxel-based morphometry distinguishes the same two cases as unmodulated and modulated grey-matter maps, and they answer different questions.

```python
import numpy as np
from scipy.ndimage import map_coordinates

n = 256
ax = np.linspace(0, 1, n)
X, Y = np.meshgrid(ax, ax, indexing="ij")
grid = np.stack([X, Y])                           # (2, n, n)

def phi(p, c=(0.5, 0.45), a=(0.10, 0.06), s=0.18):
    """Forward map: a smooth bump displacement. Invertible because the
    displacement's Lipschitz constant, about 0.6 * |a| / s, is below 1."""
    c = np.reshape(c, (2,) + (1,) * (p.ndim - 1))
    a = np.reshape(a, c.shape)
    return p + a * np.exp(-((p - c) ** 2).sum(0) / (2 * s ** 2))

def phi_inv(p, iters=60):
    """Fixed-point inverse y = p - u(y); converges for a contractive u."""
    y = p.copy()
    for _ in range(iters):
        y = p - (phi(y) - y)
    return y

def sample(img, p):
    return map_coordinates(img, p * (n - 1), order=3, mode="constant")

blob = np.exp(-((X - 0.5) ** 2 + (Y - 0.4) ** 2) / (2 * 0.07 ** 2))
Pinv = phi_inv(grid)
J = (np.gradient(Pinv[0], ax, axis=0) * np.gradient(Pinv[1], ax, axis=1)
     - np.gradient(Pinv[0], ax, axis=1) * np.gradient(Pinv[1], ax, axis=0))

as_image = sample(blob, Pinv)                     # intensity travels, mass does not
as_density = J * as_image                         # mass travels

peak = np.array([[0.5], [0.4]])                   # a landmark on the blob's peak
moved = phi(peak)[:, 0]                           # points use the forward map
found = grid[:, *np.unravel_index(as_image.argmax(), as_image.shape)]
print("peak:", moved, "found at", found)
print("mass: template %.1f, image action %.1f, density action %.1f"
      % (blob.sum(), as_image.sum(), as_density.sum()))
```

Under the image action the integral changes, because the map expands the region under the blob; under the density action it is preserved to numerical precision. Landmark and image agree only because one used $\varphi$ and the other $\varphi^{-1}$.

## The observation model

A scan is not an anatomy. The orbit supplies the prior; a noise model supplies the data:

$$I^{D} = \varphi\cdot I_0 + \varepsilon, \qquad p(\varphi \mid I^{D}) \propto \exp\!\Big(-\tfrac{1}{2\tau^2}\, d_G(\mathrm{id},\varphi)^2\Big)\, p(I^{D}\mid \varphi\cdot I_0)$$

Registration (Ch. 522, Ch. 523) is the maximum a posteriori estimate of $\varphi$ under this model. The regularization weight is therefore the ratio of two variances, that of the noise and that of the population, and not a free cosmetic parameter. A weight tuned until warped images look sharp corresponds to a population more variable than the real one, and attributes noise to anatomy.

The template is itself unknown, and estimating it jointly with the deformations (Ch. 528) introduces a coupling worth stating early. Subject-level deformations are measured from the template, so a template drawn from one group gives that group systematically smaller deformations. A case-control difference can be manufactured this way with no biological difference present.

## What the model excludes

The orbit fails where anatomies are not deformations of one another.

- **Change of topology.** Fused digits, a cleft palate, an extra vertebra, a missing gyrus or a tumour is not reachable by a diffeomorphism. The registration still returns an answer: extreme compression that hides the missing structure in a thin shell, or extreme expansion of whatever lay nearest.
- **Change of content.** Tissue whose intensity changes with age or disease violates conservation along the flow. *Metamorphosis* models add a second, additive evolution of the image to the deformation, at the cost of a trade-off parameter between moving tissue and changing it.
- **Sliding interfaces.** Lungs move along the chest wall and tendons along bone; the true displacement is discontinuous across the interface and any smooth map blurs it. Piecewise-diffeomorphic formulations replace the group with a groupoid (arXiv:2603.11806).
- **Serial and branched structures.** Vertebral counts, airway trees and vascular networks vary combinatorially, and are better treated as graphs with geometry attached.

These cases are common in engineered organisms, since an intervention strong enough to matter often changes the parts list. A knockout phenotype should be screened for topological change before any deformation-based statistic is computed on it (Ch. 533).

## How it differs from generic image analysis

| | Image analysis | Computational anatomy |
|---|---|---|
| Unit of analysis | Pixel, patch, object | Transformation relative to a template |
| Correspondence | Not required | The primary estimate |
| Typical output | Label, mask, embedding | Point on a metric space of forms |
| Nuisance variables | Learned by augmentation | Removed by a quotient or modelled in the group |
| Averaging | Of features | Of forms, giving a form |
| Error of interest | Prediction error | Bias and variance of a phenotype |

An embedding from a self-supervised image model can predict genotype better than any geometric descriptor and still answer fewer questions, because a direction in it has no anatomical reading and a distance in it has no units. The converse also holds. Geometric descriptors discard texture and signal intensity, so a phenotype carried by tissue composition instead of form is invisible to them. Learned and defined phenotypes are compared at cohort scale in Ch. 530.

## One framework across scales

The orbit model does not depend on the object being an organ. Molecular computational anatomy represents tissue as a **varifold**, a measure on the product of position and feature, so that a cell or a transcript is a weighted Dirac mass $w_i\,\delta_{x_i}\otimes\delta_{f_i}$ and a bulk image is the same object with a continuous marginal (Miller, Tward and Trouvé, *BME Front.* 2022). The natural action there is neither of the two in the table: positions move by $\varphi$ and weights are multiplied by $\lvert D\varphi\rvert$, called the *copy and paste* action. A tissue extended over a larger area holds proportionally more cells at unchanged density, so total mass is not conserved, unlike in optimal transport.

This choice is a biological assumption. Between two individuals whose organ sizes differ because cell numbers differ, copy and paste is right. Between a section and its own stretched replicate, mass is conserved and the density action is right. Alignment of spatial transcriptomic sections (Ch. 67, Ch. 70) has to make the same decision, though its software rarely names it.

## The measurement-to-inference chain

A genetic conclusion about anatomy passes through at least six stages.

| Stage | Produces | Characteristic error | Chapter |
|---|---|---|---|
| Acquisition | Volume or surface scan | Resolution, partial volume, gradient distortion, shrinkage in fixative | Ch. 521 |
| Segmentation | Labels, mesh | Boundary bias correlated with contrast and size | Ch. 527 |
| Correspondence | Landmarks or deformation field | Misregistration, template bias | Ch. 516, Ch. 522 to Ch. 526 |
| Representation | Point in shape space | Loss of size, dependence on metric | Ch. 515, Ch. 518, Ch. 519 |
| Statistics | Effect, component, distance | Curvature, dimension above sample size | Ch. 520 |
| Genetics | Locus, heritability, prediction | Confounding, winner's curse | Ch. 100, Ch. 531 |

Errors propagate in two ways, and only one of them is forgiving.

**Random error attenuates.** If a trait with phenotypic variance $\sigma_P^2$ is measured with independent error variance $\sigma_E^2$, the heritability estimated from the measurement is $h^2 r$, where $r = \sigma_P^2/(\sigma_P^2+\sigma_E^2)$ is the reliability. The association statistic falls by the same factor, so the sample needed to detect a locus rises by $1/r$. The reliability can be measured cheaply by scanning and processing a subset twice, and it is the most useful single number a phenotyping pipeline can report (Ch. 529).

**Systematic error creates signal.** Error that depends on genotype does not attenuate; it adds. The route is usually indirect. A variant changes tissue contrast, contrast moves the segmentation boundary, and the boundary shift is reported as a volume effect. Replication does not catch this, since the same pipeline makes the same error in the replication cohort.

```python
import numpy as np
rng = np.random.default_rng(0)

def chain(n, h2_snp=0.004, sigma_e=0.0, leak=0.0, reps=400, maf=0.3):
    """Mean association chi-square for one SNP acting on a unit-variance trait.
    sigma_e: s.d. of random pipeline error.
    leak: effect of the SNP on the pipeline (contrast, motion), not on anatomy."""
    out = np.empty(reps)
    for r in range(reps):
        g = rng.binomial(2, maf, n).astype(float)
        g = (g - g.mean()) / g.std()
        anatomy = np.sqrt(h2_snp) * g + np.sqrt(1 - h2_snp) * rng.normal(size=n)
        measured = anatomy + leak * g + sigma_e * rng.normal(size=n)
        rho = np.corrcoef(g, measured)[0, 1]
        out[r] = n * rho ** 2 / (1 - rho ** 2)
    return out.mean()

n = 10_000
print("true effect, perfect pipeline  chi2 = %.1f" % chain(n))
print("true effect, reliability 0.5   chi2 = %.1f" % chain(n, sigma_e=1.0))
print("  same, with twice the sample  chi2 = %.1f" % chain(2 * n, sigma_e=1.0))
print("no effect, pipeline leak 0.06  chi2 = %.1f" % chain(n, h2_snp=0.0, leak=0.06))
```

With reliability one half, doubling the sample recovers the lost signal. In the last line no anatomical effect exists, and the test statistic is as strong as the genuine one.

The dispute over voxel-based morphometry was about this distinction. Bookstein (*NeuroImage* 2001) argued that a voxelwise test on imperfectly registered images responds to registration residuals as readily as to tissue. Ashburner and Friston's reply in the same volume accepted that findings can pertain to systematic registration error, and located the problem in interpretation: a detected difference is real, but it is not necessarily a difference in grey-matter density. Both positions survive in current practice as one rule. A shape difference is a property of the whole chain until an experiment that varies one stage, such as a second registration method, a second template or a phantom, has excluded the others.

## Choosing an entry point

The representation should follow from what can be placed in correspondence and from what the hypothesis is about.

- **Discrete homologous points exist and the question is evolutionary or developmental.** Landmarks and Procrustes methods (Ch. 515, Ch. 516). The statistics are the most developed and the homology assumption is explicit.
- **Smooth surfaces, one structure, one population.** Dense surface correspondence or landmark-free surface metrics (Ch. 518, Ch. 526).
- **Whole volumes with internal contrast.** Deformation of a template image, analysed by its velocity or its Jacobian (Ch. 523, Ch. 524).
- **Large cohort, pre-specified structures.** Segmentation-derived volumes and thicknesses (Ch. 527, Ch. 530), which give up shape for robustness.
- **Topology varies.** Counts, graphs and topological summaries first; geometry afterwards, within topological classes.

Where two entry points are feasible, running both on a subset is informative, because agreement between methods with different failure modes is evidence that neither failure dominates.
