# Chapter 527 - Segmentation for Anatomical Measurement

- [Error in the boundary becomes error in the phenotype](#error-in-the-boundary-becomes-error-in-the-phenotype)
  - [A density allele that looks like a thickness allele](#a-density-allele-that-looks-like-a-thickness-allele)
- [Networks trained on labels](#networks-trained-on-labels)
  - [nnU-Net and what it settled](#nnu-net-and-what-it-settled)
  - [Pretrained whole-body models](#pretrained-whole-body-models)
  - [Contrast-independent networks](#contrast-independent-networks)
  - [Promptable models in three dimensions](#promptable-models-in-three-dimensions)
- [Atlas propagation and label fusion](#atlas-propagation-and-label-fusion)
- [The loss function sets the bias](#the-loss-function-sets-the-bias)
- [Topology](#topology)
- [Partial volume and thin structures](#partial-volume-and-thin-structures)
- [Parcellation finer than the data](#parcellation-finer-than-the-data)
- [Quality control without a reference](#quality-control-without-a-reference)
- [How large the error is](#how-large-the-error-is)

A segmentation assigns each voxel to a structure, and nearly every anatomical phenotype is computed from one: a volume counts the labelled voxels, a thickness measures between two label boundaries, and a shape is the boundary itself. A segmentation judged adequate for display or diagnosis can still be inadequate for measurement, because measurement depends on where the boundary sits to a fraction of a voxel and on whether its error is the same in every specimen.

## Error in the boundary becomes error in the phenotype

Let $e(s)$ be the signed distance, along the outward normal, between the segmented and the true boundary at surface point $s$, on a structure of volume $V$ and surface area $A$. For small errors,

$$
\Delta V\approx\int e\,dA,\qquad
\Delta t(s)= e_1(s)+e_2(s),\qquad
\text{Dice}\approx 1-\frac{A\,\overline{|e|}}{2V},
$$

where $\Delta t$ is the error of a thickness bounded by two surfaces. Split $e$ into a constant $\delta$ and a fluctuation with standard deviation $\sigma$ that is correlated over patches of area $a_c$. The phenotypes respond differently.

| Phenotype | Response to the constant part $\delta$ | Response to the fluctuation $\sigma$ |
|---|---|---|
| Volume | $A\delta$, a relative error of $A\delta/V$ | $\sigma\sqrt{A\,a_c}$, averaged down over the surface |
| Regional mean thickness | $2\delta$ | $\sigma\sqrt{2a_c/A_{\text{region}}}$, averaged over the region |
| Vertex thickness | $2\delta$ | $\sigma\sqrt2$, not averaged |
| Size-corrected shape | Partly removed as size | Retained, since a smooth fluctuation is a shape change |

Three consequences follow. Dice depends on $\overline{|e|}$, so it cannot tell a constant offset from a fluctuation of equal magnitude. Under a constant offset the relative volume error is $2(1-\text{Dice})$, so a Dice of 0.95 is compatible with a 10% bias in volume or with almost none. And Dice falls with $A/V$, so small or thin structures score worse for the same boundary error. Shifting expert annotations by 1 mm in 50 adults gave Dice of 0.97 for liver and lungs and 0.72 for the right adrenal gland, and a mean difference of 0.03 between men and women for small organs that came only from organ size (Häntze et al., arXiv:2509.19778).

A constant offset common to all specimens is harmless to a genetic association, since it moves the intercept. The damaging case is an offset that depends on something correlated with genotype: tissue density, contrast, age, scanner, or size.

### A density allele that looks like a thickness allele

A global threshold is the simplest segmentation, and still the usual one for bone in micro-CT. A plate of density $D$ imaged with Gaussian blur $\sigma_b$ crosses a fixed threshold $\tau$ at a distance $\sigma_b\,\Phi^{-1}(\tau/D)$ inside its true edge, so the measured thickness is

$$
\hat t = t-2\sigma_b\,\Phi^{-1}\!\left(\tau/D\right),
$$

for a plate thick enough that its two edges do not overlap. Thickness has become a function of density. The simulation gives an allele an effect on density alone and tests it against thickness.

```python
import numpy as np
from scipy.stats import norm


def profile(thickness, density, blur, voxel, rng, noise=0.03, length=600.0):
    """Line profile across a mineralized plate: blurred edges, voxel noise."""
    x = np.arange(0, length, voxel) + rng.uniform(0, voxel)
    lo, hi = (length - thickness) / 2, (length + thickness) / 2
    signal = density * (norm.cdf((x - lo) / blur) - norm.cdf((x - hi) / blur))
    return x, signal + noise * rng.normal(size=x.size)


def width_at(x, y, level):
    """Distance between the outermost crossings of `level`, linearly interpolated."""
    above = np.flatnonzero(y > level)
    i, j = above[0], above[-1]
    left = x[i] - (y[i] - level) / (y[i] - y[i - 1]) * (x[i] - x[i - 1])
    right = x[j] + (y[j] - level) / (y[j] - y[j + 1]) * (x[j + 1] - x[j])
    return right - left


rng = np.random.default_rng(1)
n, lines, blur, voxel = 1000, 10, 15.0, 10.0
dosage = rng.binomial(2, 0.3, n)
print("allele lowers mineral density 4% per copy and leaves thickness unchanged")
print("true thickness  threshold        mean (um)   per allele (um)      z")
for mean_thickness in (200.0, 40.0):
    thickness = mean_thickness * (1 + 0.05 * rng.normal(size=n))
    density = 1.0 - 0.04 * dosage + 0.04 * rng.normal(size=n)
    fixed, half = np.zeros(n), np.zeros(n)
    for i in range(n):
        for _ in range(lines):
            x, y = profile(thickness[i], density[i], blur, voxel, rng)
            peak = np.sort(y)[-3:].mean()
            fixed[i] += width_at(x, y, 0.45) / lines
            half[i] += width_at(x, y, peak / 2) / lines
    for name, t in (("fixed at 0.45", fixed), ("half maximum", half)):
        slope, intercept = np.polyfit(dosage, t, 1)
        se = np.std(t - slope * dosage - intercept, ddof=2) / (dosage.std() * np.sqrt(n))
        print(f"{mean_thickness:9.0f} um    {name:14s} {t.mean():9.1f} {slope:14.2f} {slope / se:12.1f}")
```

```text
allele lowers mineral density 4% per copy and leaves thickness unchanged
true thickness  threshold        mean (um)   per allele (um)      z
      200 um    fixed at 0.45      203.2          -1.20         -2.4
      200 um    half maximum       198.8           0.28          0.6
       40 um    fixed at 0.45       42.6          -1.66        -12.9
       40 um    half maximum        49.8          -0.04         -0.8
```

With a fixed threshold the density allele is associated with thickness, weakly for the thick plate and overwhelmingly for the thin one, whose blurred peak falls with density. Half-maximum thresholding, which sets the level per specimen, removes the artefact in both cases. It leaves a different error: once a plate is about as thin as the blur is wide, half-maximum overestimates it, here 50 µm for a true 40. That bias is nearly constant across genotypes and so does not create an association, though it compresses real differences in thickness. When a genome-wide scan returns a known mineral-density locus for a thickness phenotype, this mechanism has to be excluded first.

The size of such effects in practice is large. Rescanning mouse trabecular bone at 30 instead of 6 µm voxels raised measured trabecular thickness by 126% and cut connectivity density by 90%. Choosing the threshold from the histogram rather than by an expert's eye raised bone volume fraction by 47 to 109% at voxel sizes of 15 to 30 µm, while the expert's choice left it unchanged (Christiansen, *Bone Rep.* 2016). Voxel size and threshold rule therefore have to be fixed for a whole study and reported.

## Networks trained on labels

### nnU-Net and what it settled

nnU-Net is a U-Net whose patch size, voxel spacing, network depth, normalization, batch size and post-processing are derived by fixed rules from a fingerprint of the training set, with the remaining choices made by cross-validation (Isensee et al., *Nat. Methods* 2021). Its importance is as a control. Re-evaluating architectures published as improvements, its authors found that convolutional U-Nets inside the framework remained the most accurate and that the claimed gains of transformer and state-space designs disappeared when configuration, compute and validation were matched. On one widely used abdominal data set the variation between folds of a single method exceeded the variation between methods (Isensee et al., MICCAI 2024, arXiv:2404.09556).

```bash
nnUNetv2_plan_and_preprocess -d 1 -pl nnUNetPlannerResEncL --verify_dataset_integrity
for fold in 0 1 2 3 4; do
  nnUNetv2_train 1 3d_fullres $fold -p nnUNetResEncUNetLPlans
done
nnUNetv2_predict -i images -o labels -d 1 -c 3d_fullres -p nnUNetResEncUNetLPlans --save_probabilities
```

Frozen pretrained encoders have since come close. With a decoder designed for plain vision transformers, one generalist encoder reached a mean Dice of 82.5 over ten MRI tasks against 82.9 for nnU-Net trained from scratch on each. With the usual decoder the same authors' other transformer encoder trailed by six points, so earlier comparisons had largely measured the decoder (Thiagarajan et al., arXiv:2612.25821).

### Pretrained whole-body models

TotalSegmentator applied nnU-Net to 1,204 clinical CT examinations and 104 structures, reaching a mean Dice of 0.943 on its held-out set (Wasserthal et al., *Radiol. Artif. Intell.* 2023, arXiv:2208.05868). Four facts from the paper bear on measurement.

- **The labels were grown iteratively.** A model trained on a few cases proposed labels that annotators corrected, and the cycle was repeated. Agreement with such a reference partly measures agreement with the model's own habits.
- **The coarse model scores the same on surfaces.** The 3 mm version has a lower Dice (0.840) and the same normalized surface distance at 3 mm tolerance (0.966). For volume the difference matters, and a tolerance-based score hides it.
- **Failures are anatomical.** Missing pieces of colon and iliac artery, and neighbouring vertebrae or ribs exchanged. An exchanged label is a gross error in every per-bone phenotype and costs little in mean Dice.
- **The authors' own application needed exclusion rules.** Their study of ageing in 4,004 patients discarded segmentations below a volume cut-off as failed.

### Contrast-independent networks

A network trained on one MRI sequence fails on another. SynthSeg avoids this by training only on synthetic images: label maps are deformed, each structure receives a random intensity, and blur, bias field and slice thickness are randomized beyond the realistic range. It reached a Dice of 0.88 on the T1 data where supervised networks reached 0.91, and gave the best score on all nine other data sets, which included T2, FLAIR and CT. The measurement result is more telling than the overlap. The effect size of Alzheimer's disease on hippocampal volume was 1.38 with FreeSurfer on 1 mm scans, and 1.24 with SynthSeg on 5 mm FLAIR scans of the same people, where a Bayesian method retained 0.53 (Billot et al., *Med. Image Anal.* 2023, arXiv:2107.09559). Preservation of a known biological contrast is the test closest to a phenotype's use.

### Promptable models in three dimensions

Models descended from SAM (Ch. 68) segment whatever a point, box or scribble indicates. Trained on more than 120 data sets, nnInteractive reached a Dice of 64.6 from a single point, against 46.4 for MedSAM2 and 25.5 to 35.8 for three other volumetric models, and 89.6 against at most 58.5 after ten simulated corrections (Isensee et al., arXiv:2503.08373). Its test data included micro-CT and mouse scans.

For measurement, a promptable model is an annotation tool and not a pipeline. Its output depends on the prompt, so two operators produce two phenotypes, and prompt placement joins the list of variables that can correlate with batch. The sound use is to build a labelled set quickly, train a fixed automatic model on it, and measure with that.

## Atlas propagation and label fusion

Registering a labelled atlas to a specimen and warping the labels gives a segmentation with the atlas's topology. It needs one annotated specimen where a network needs dozens, which keeps it standard for rare species and mutant lines. Its error is registration error (Ch. 529). Propagating several atlases and fusing the results averages out the independent part of that error.

- **Majority vote** gives each atlas equal weight.
- **STAPLE** treats the true label as hidden and estimates each rater's sensitivity and specificity by expectation-maximization (Warfield et al., *IEEE Trans. Med. Imaging* 2004). Marginalizing its parameters analytically shows that with many raters, or when large regions of agreement are included, the result is a thresholded average of the votes. With few raters the estimate depends on initialization (Van Leemput and Sabuncu, MICCAI 2014; reproduced on synthetic phantoms by He, arXiv:2607.19402).
- **Joint label fusion** uses the images. It estimates for each pair of atlases how likely they are to err together at a voxel, from the product of their local intensity differences to the target, $M_{ij}=\big\langle|I-I_i|,\,|I-I_j|\big\rangle^{\beta}$, and takes the weights that minimize expected error, $w=M^{-1}\mathbf 1/(\mathbf 1^\top M^{-1}\mathbf 1)$ (Wang et al., *IEEE Trans. Pattern Anal. Mach. Intell.* 2013).

The difference shows when atlases are redundant, as when several come from one strain or were registered through the same intermediate template.

```python
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter

SIZE = 96
GRID = np.stack(np.meshgrid(*[np.arange(SIZE, dtype=float)] * 2, indexing="ij"))


def smooth_noise(rng, sigma, shape=(SIZE, SIZE)):
    f = gaussian_filter(rng.normal(size=shape), sigma, mode="wrap")
    return f / f.std()


def staple(votes, iterations=50):
    """Binary STAPLE: EM over the hidden label and each rater's (sensitivity, specificity)."""
    sens = spec = np.full(len(votes), 0.95)
    prior = votes.mean()
    for _ in range(iterations):
        a = np.log(prior) + np.tensordot(np.log(sens), votes, 1) + np.tensordot(np.log(1 - sens), 1 - votes, 1)
        b = np.log(1 - prior) + np.tensordot(np.log(1 - spec), votes, 1) + np.tensordot(np.log(spec), 1 - votes, 1)
        w = 1 / (1 + np.exp(b - a))
        sens = np.clip((votes * w).sum((1, 2)) / w.sum(), 0.01, 0.999)
        spec = np.clip(((1 - votes) * (1 - w)).sum((1, 2)) / (1 - w).sum(), 0.01, 0.9999)
    return w > 0.5


def joint_fusion(target, images, votes, patch=7, beta=2.0, alpha=0.1):
    """Weights minimizing expected label error given pairwise joint error estimates."""
    e = np.abs(images - target)
    m = np.stack([[uniform_filter(a * b, patch) for a in e] for b in e]) ** beta
    m = np.moveaxis(m, (0, 1), (-2, -1))
    m = m / np.trace(m, axis1=-2, axis2=-1)[..., None, None] * len(e) + alpha * np.eye(len(e))
    w = np.linalg.solve(m, np.ones(m.shape[:-1])[..., None])[..., 0]
    w = w / w.sum(-1, keepdims=True)
    return (np.moveaxis(w, -1, 0) * votes).sum(0) > 0.5


def dice(a, b):
    return 2 * (a & b).sum() / (a.sum() + b.sum())


rng = np.random.default_rng(0)
results = {}
for _ in range(40):
    field = smooth_noise(rng, 7) + 2.2 - np.hypot(*(GRID - SIZE / 2)) / 12
    truth, image = field > 0, 1 / (1 + np.exp(-4 * field)) + 0.25 * smooth_noise(rng, 2)
    shared = 2.5 * np.stack([smooth_noise(rng, 10) for _ in range(2)])
    images, votes = [], []
    for atlas in range(9):                             # five of nine share one registration error
        own = 2.5 * np.stack([smooth_noise(rng, 10) for _ in range(2)])
        u = shared + 0.2 * own if atlas < 5 else own
        at = GRID + u
        images.append(map_coordinates(image, at, order=1, mode="nearest") + 0.1 * rng.normal(size=truth.shape))
        votes.append(map_coordinates(field, at, order=1, mode="nearest") > 0)
    images, votes = np.array(images), np.array(votes, float)
    target = image + 0.1 * rng.normal(size=truth.shape)
    fused = {"single atlas": votes[8] > 0.5, "majority vote": votes.mean(0) > 0.5,
             "STAPLE": staple(votes), "joint fusion": joint_fusion(target, images, votes)}
    for name, label in fused.items():
        results.setdefault(name, []).append((dice(label, truth), 100 * (label.sum() / truth.sum() - 1)))
print("nine atlases, five sharing one registration error")
for name, r in results.items():
    d, v = np.array(r).T
    print(f"{name:14s}  Dice {d.mean():.3f}   volume error: mean {v.mean():+5.1f}%  sd {v.std():4.1f}%")
```

```text
nine atlases, five sharing one registration error
single atlas    Dice 0.889   volume error: mean  -1.1%  sd  6.2%
majority vote   Dice 0.892   volume error: mean  -1.9%  sd  7.1%
STAPLE          Dice 0.885   volume error: mean  -0.2%  sd  7.9%
joint fusion    Dice 0.956   volume error: mean  +0.0%  sd  1.6%
```

Five atlases with a common error outvote four with independent ones, so majority voting over nine is no better than a single atlas. STAPLE does no better, since it scores raters by agreement with the consensus and the redundant group is the consensus. Joint fusion recognizes the shared error in the images and brings the standard deviation of the volume error down from about 7% to under 2%. Adding atlases helps only in proportion to the independent information they bring.

## The loss function sets the bias

Most networks are trained on soft Dice, alone or summed with cross-entropy. The two have different optima where the image does not determine the label. Cross-entropy is minimized by the true probability at each voxel, so summed probabilities give an unbiased volume. Soft Dice is maximized by predictions of 0 or 1, with a switching point that depends on the rest of the structure. The function below finds the optimum exactly for a certain core beside an uncertain region.

```python
import numpy as np
from scipy.stats import binom


def soft_dice_optimum(p: float, regions: int, mu: float) -> float:
    """Best prediction q for `regions` equal regions, each truly foreground with
    probability p, beside a certain core of volume 1. Total uncertain volume is mu."""
    k = np.arange(regions + 1)
    weight = binom.pmf(k, regions, p)
    q = np.linspace(0, 1, 1001)[:, None]
    dice = 2 * (1 + mu * q * k / regions) / (2 + mu * q + mu * k / regions)
    return float(q[(dice @ weight).argmax(), 0])


print("volume bias (%) of the soft-Dice optimum, uncertain volume = core volume")
print("P(foreground)      " + "".join(f"{p:7.2f}" for p in (0.1, 0.3, 0.45, 0.55, 0.7, 0.9)))
for regions in (1, 4, 64):
    bias = [100 * (soft_dice_optimum(p, regions, 1.0) - p) / (1 + p)
            for p in (0.1, 0.3, 0.45, 0.55, 0.7, 0.9)]
    print(f"{regions:3d} independent    " + "".join(f"{b:+7.0f}" for b in bias))
```

```text
volume bias (%) of the soft-Dice optimum, uncertain volume = core volume
P(foreground)         0.10   0.30   0.45   0.55   0.70   0.90
  1 independent         -9    -23    -31    +29    +18     +5
  4 independent         -9    -23    +38    +29    +18     +5
 64 independent         -9    -23    +38    +29    +18     +5
```

Regions that are probably background vanish and regions that are probably foreground are filled in, which gives a volume bias of up to 38% in this example. When the uncertainty is spread over many independent places the switch moves below one half, and overestimation becomes the common outcome. Bertels et al. observed this in trained networks: soft Dice gave higher overlap and significantly biased volumes on two stroke-lesion tasks with high inherent uncertainty, while on two low-uncertainty tasks a full U-Net trained on it showed no significant bias (arXiv:1911.02278). The bias depends on image quality, so a cohort in which quality varies with age or site acquires a volume difference between groups.

Two practices limit the damage. Volume should be computed from calibrated probabilities, $\hat V=v\sum_i p_i$, rather than from the thresholded mask, which also recovers partial-volume information (Ch. 521). And the regression of predicted on reference volume should be reported beside Dice, as slope and intercept, since a slope below one shrinks genetic effects by that factor.

## Topology

A vessel tree broken in one place, or a cortex with a bridge across a sulcus, has an excellent Dice and the wrong topology, and every connectivity, path-length or surface-based phenotype computed from it is wrong. clDice compares each mask with the other's skeleton: topology precision is the fraction of the predicted skeleton that lies in the true mask, topology sensitivity the fraction of the true skeleton that lies in the prediction, and the score is their harmonic mean. A differentiable version replaces the skeleton with iterated min- and max-pooling (Shit et al., CVPR 2021, arXiv:2003.07311).

```python
from skimage.measure import label
from skimage.morphology import skeletonize, dilation, disk

def cl_dice(pred, truth):
    sp, st = skeletonize(pred), skeletonize(truth)
    precision, sensitivity = (sp & truth).sum() / sp.sum(), (st & pred).sum() / st.sum()
    return 2 * precision * sensitivity / (precision + sensitivity)


line = np.zeros((SIZE, SIZE), bool)
rows = (48 + 14 * np.sin(np.arange(8, 88) / 11)).astype(int)
line[rows, np.arange(8, 88)] = True
vessel = dilation(line, disk(3))
thin = dilation(line, disk(2))
cut = vessel.copy()
cut[:, 46:49] = False
print("vessel             Dice   clDice   components")
for name, m in (("one voxel thinner", thin), ("three-voxel gap", cut)):
    print(f"{name:17s} {dice(m, vessel):.3f}   {cl_dice(m, vessel):.3f}   {label(m).max()}")
```

```text
vessel             Dice   clDice   components
one voxel thinner 0.766   1.000   1
three-voxel gap   0.984   0.982   2
```

The two scores rank the errors in opposite orders. A uniformly thin vessel is topologically perfect and wrong in calibre by a quarter to a third, which clDice ignores. A gap leaves Dice near 0.98. It leaves clDice near 0.98 too, because the missing length is short, and only the component count registers the break. Persistent-homology losses act on such events directly. Betti matching pairs each topological feature of the prediction with its spatial counterpart in the reference and penalizes the unmatched ones (Stucki et al., ICML 2023; in three dimensions, arXiv:2407.04683).

Topological scores depend on conventions that papers seldom state. Whether diagonal neighbours count as connected changes the number of foreground components in the DRIVE vessel labels from 132 to 18,850. On a neuron data set, switching the convention reversed the ranking of six losses, with a mean rank correlation of −0.63 (Berger et al., arXiv:2412.14619). Connectivity should be chosen for the anatomy, stated, and used in both training and evaluation.

Where the topology is known in advance, as for one liver, two kidneys or a cortical sheet equivalent to a sphere, it can be guaranteed instead of encouraged, by deforming a template of the right topology onto the image (Ch. 523) or by correcting the surface afterwards (Ch. 526).

## Partial volume and thin structures

A voxel-counting volume and a thresholded thickness both fail as a structure approaches the resolution (Ch. 521). Remedies act at different points.

- **Fractional labels.** Predicting the tissue fraction per voxel keeps the information that a hard label discards.
- **Sub-voxel surfaces.** An isosurface of a probability or intensity map places the boundary between voxel centres. Running marching cubes on a binary mask does not, and produces the staircase that later appears as curvature.
- **Model fitting.** Fitting the expected blurred profile across a plate estimates thickness, density and blur together, and separates density from thickness until the plate is thinner than the blur, where only their product is determined.
- **Explicit limits.** Below about two voxels across, a local thickness should be reported as unresolved instead of as a number.

A physical phantom shows how these errors appear in standard scores. Printed models scanned at 90 µm gave a Dice of 0.98 for a face mask and 0.84 for a thin-walled aneurysm under the same Otsu segmentation, whose volumes agreed with the reference almost equally well (similarity 0.993 and 0.992). The authors attribute the low overlap to the thin wall together with small residual misalignment (Kumar and Raut, arXiv:2602.07658).

## Parcellation finer than the data

Software returns a value for every label in its atlas, including boundaries that are invisible in the image and placed by the prior. Hippocampal subfields from a standard-resolution scan are the best studied case. In 638 adults, 36 subfield volumes had a condition number of 1,727 and one component held 42% of their variance. With effects planted at known subfields, correlation among the volumes raised the sample size needed to name the right ones by a factor of 1.5 to 3.1. At an effect explaining 2% of the outcome's variance neither the real design nor a decorrelated copy recovered them adequately at any size studied (Debona and Walz, bioRxiv 10.64898/2026.08.19.745596). The authors recommend reporting sets of indistinguishable labels in place of a single winner, which is the credible-set convention of statistical fine-mapping (Ch. 100) applied to anatomy.

## Quality control without a reference

A cohort of tens of thousands cannot be inspected by eye, and failures are concentrated in unusual specimens, which are often the carriers of interest. Automated checks form a sequence.

1. **Rules of anatomy.** Expected component count, plausible left-right ratio, no label outside its neighbour, volume within a wide range.
2. **Disagreement.** Variance between cross-validation folds or between two unrelated methods.
3. **Reverse classification accuracy.** The predicted segmentation is treated as a labelled atlas and propagated to a set of images that have true labels. If it segments at least one of them well, it was probably good. Across 15 structures in 35 whole-body MRI scans, the best score obtained this way with a single-atlas propagator correlated with the true Dice at 0.95 to 0.97, with a mean absolute error of 0.05 to 0.07 (Valindria et al., *IEEE Trans. Med. Imaging* 2017, arXiv:1702.03407). It flagged failures well except for the bladder, whose appearance is so distinctive that a bad label sufficed to teach it.
4. **Calibrated intervals.** Conformal prediction converts the errors on a labelled calibration set into an interval for each new volume (Ch. 475). For atlas-based segmentation, scaling the interval by features of the deformation, such as Jacobian quantiles, kept 90% coverage and narrowed whole-brain intervals by about a fifth against the best alternative, though on one lung data set it gave no gain (Cheung et al., arXiv:2603.00798). Coverage holds on average over exchangeable cases, and not for a mutant line absent from calibration.

Exclusion is itself a source of bias. Discarding segmentations with implausible volumes truncates the phenotype, and discarding poor scans removes older, sicker and larger participants. The number excluded should be reported by genotype group, and the association repeated with the exclusions restored or weighted.

## How large the error is

For cells, the choice of segmentation method can change downstream conclusions more than any later step (Ch. 68). For organs the evidence points the same way. Nine travelling volunteers were scanned at nine sites and processed with one pipeline. Over five days on one scanner a participant's left hippocampal volume varied with a standard deviation of 0.01 cm³. Across scanners it was 0.10 cm³ in a structure of 4.4 cm³, and right amygdala values ran from 1.50 to 1.85 cm³. Applied to another person's 73 scans over 17 years, two current networks disagreed about mean hippocampal volume by about 11% (Kondrateva et al., arXiv:2504.15931; the text is inconsistent about which network gave the larger value).

The scale of the effects sought is smaller. A common variant shifts a brain volume by a small fraction of a standard deviation (Ch. 531), or well under 1% of the volume. An error of several percent that is independent of genotype costs power, which sample size can restore. An error of 1% that tracks genotype, through contrast, density, head size or site, is an association, and sample size makes it more significant. Segmentation for genetics is therefore validated on three points in addition to overlap: the regression of measured on true volume, the repeatability on rescanned specimens (Ch. 529), and the independence of the residual from every variable that could stand in for genotype.
