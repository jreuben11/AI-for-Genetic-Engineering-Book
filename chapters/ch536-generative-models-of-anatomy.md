# Chapter 536 - Generative Models of Anatomy

- [What the models are for](#what-the-models-are-for)
- [From statistical shape models to learned priors](#from-statistical-shape-models-to-learned-priors)
- [Choosing the representation](#choosing-the-representation)
- [Latent diffusion on meshes](#latent-diffusion-on-meshes)
- [Flow matching and one-step generation](#flow-matching-and-one-step-generation)
- [Conditioning on covariates](#conditioning-on-covariates)
- [Conditioning on genotype](#conditioning-on-genotype)
- [Guidance at inference instead of conditional training](#guidance-at-inference-instead-of-conditional-training)
- [Geometric and topological validity](#geometric-and-topological-validity)
- [Evaluating a synthetic cohort](#evaluating-a-synthetic-cohort)
- [Memorization of training subjects](#memorization-of-training-subjects)
- [What the cohorts support](#what-the-cohorts-support)

## What the models are for

A generative model of anatomy samples whole organs rather than scalar measurements. Three uses motivate the construction. The first is a virtual cohort for in silico device and imaging trials, where a device must be exercised across the range of geometries it will meet rather than against a single mean anatomy. The second is data sharing: a model trained on a restricted cohort can in principle be distributed where the image-derived meshes cannot, a claim the memorization results below qualify sharply. The third is counterfactual editing, in which one substructure of a real patient's anatomy is altered and the biomechanical consequence simulated (Ch. 537) while everything else is held fixed.

Each use imposes a different requirement. A virtual cohort needs the tails of the distribution, because rare-but-plausible configurations are where a device fails. Data sharing needs a guarantee that no sample is a training subject. Counterfactual editing needs precise, local, interpretable control over one attribute at a time. No single model satisfies all three, and the evaluation sections below show that the metrics commonly reported do not distinguish among them.

## From statistical shape models to learned priors

The point-distribution model is the baseline that learned priors must beat: establish correspondence, superimpose (Ch. 515), take tangent principal components (Ch. 520), and sample Gaussian coefficients. It is interpretable, cheap, has closed-form conditioning, and generalizes from small samples. Its limits are that it is confined to a linear subspace of a single tangent space, cannot change topology, and produces Gaussian marginals whatever the data look like.

Deep generative models relax these constraints at a cost in interpretability. The cost is not always repaid. In the first application of latent diffusion to cardiac meshes, Mozyrska, Beetz and colleagues trained MeshLDM on the mesh variational autoencoder of Beetz et al. (*Front. Cardiovasc. Med.* 9:983868, 2022) as its autoencoder and compared the two directly; the paper's own conclusion is that "neither method consistently outperforms the other across all metrics" (arXiv:2508.14122). On clinical measures the diffusion model was closer in the mean for end-diastole and the autoencoder for end-systole; on coverage the autoencoder was closer to the training distribution. A learned prior earns its place through conditioning, topology and locality, not through unconditional sample quality alone.

## Choosing the representation

Representation choice (Ch. 518) determines what can be controlled and what must be post-processed. A mesh with fixed, consistently ordered vertices lets the vertex coordinates be treated as a fixed-size feature vector, gives vertex-wise correspondence across subjects and time points for free, and feeds mesh-based simulation directly; it fixes topology by construction. A voxel label map handles multiple tissue classes and arbitrary topology and is what segmentation pipelines already emit (Ch. 527), but needs meshing before simulation and admits disconnected components. An implicit field represents surfaces as the zero level set of a learned signed distance function and so supports genuine topological variation, at the price of marching-cubes extraction at sampling time.

The thyroid makes the topological case concrete. Up to 33% of patients show agenesis of the isthmus, giving two separate lobes rather than one connected gland (Ranade et al., *Singapore Med. J.* 49(10):831, 2008), so a template-based mesh model cannot represent a third of the population. De Wilde, Rietberg and colleagues fitted a DeepSDF-style coordinate network (Park et al., CVPR 2019) to 353 thyroids drawn from TotalSegmentator (Wasserthal et al., *Radiol. Artif. Intell.* 5(5):e230024, 2023) after discarding 62 of 415 annotated cases on connected-component and watertightness checks, and reconstructed training shapes to a mean Chamfer distance of 1.56 ± 0.38 mm (arXiv:2504.03313).

A fourth option represents each anatomy not directly but by the deformation that carries a template onto it. CAN-FLOW encodes biventricular surfaces as LDDMM initial momenta (Ch. 523) at 720 control points and compresses those to a 44-dimensional latent code, then recovers surfaces by geodesic shooting (Kevopoulos, Moscoloni et al., arXiv:2608.09460). Generation in momentum space inherits the metric's guarantee that the template is never torn, which is why the samples remain anatomically coherent without an explicit validity constraint.

## Latent diffusion on meshes

MeshLDM trains the autoencoder first, encodes the training set, normalizes the resulting codes, and runs a denoising diffusion model in that 16-dimensional space. The denoiser is six fully connected layers of input and output dimension 16 with Swish-1 activations and a sinusoidal timestep embedding added at each layer, under a 1,000-step schedule with the noise variance rising linearly from 0.0001 to 0.02. The dataset is 1,034 left-ventricular meshes at end-diastole and 1,034 at end-systole from patients after ST-elevation and non-ST-elevation myocardial infarction, split roughly 70/5/25.

Two models were trained rather than one, and the stated reason is instructive: a single model fitted to the pooled phases "would attempt to learn an average representation of both cardiac phases, likely resulting in the generation of anatomically unrealistic shapes blending the ED and ES characteristics (e.g., a partially contracted ventricle with a large volume)". A generative model has no notion of which regions of its support are physiologically occupied, so a bimodal training distribution yields samples in the valley between the modes. This is the same failure that Ch. 534 identifies for cross-species morphospace, in a within-subject guise.

Against 285 held-out meshes, the generated end-diastolic cavity volume was 155.8 ± 29.2 ml against 156.3 ± 43.0 ml and the myocardial mass 123.1 ± 17.6 g against 123.0 ± 30.6 g; end-systolic volume was 78.0 ± 19.6 ml against 83.9 ± 39.6 ml, a 7.03% error in the mean, with the average across all four measures at 2.4%. The standard deviations are the finding. They are lower than the reference in both phases and on both measures, and the point-cloud metrics agree: coverage fell from 51.05% between training and test sets to 30.77% at end-diastole and 23.08% at end-systole, with 1-nearest-neighbour accuracy rising from 49.48% to 63.46% and from 49.13% to 72.20%. The model reproduces the population mean and contracts its spread.

## Flow matching and one-step generation

Flow matching learns a velocity field along a straight interpolation between noise and data, which avoids the variational autoencoder's trade-off between reconstruction fidelity and latent diversity and permits far fewer sampling steps (Lipman et al., ICLR 2023; Liu et al., ICLR 2023). Cardiac Mesh Flow applies it to 3D+t four-chamber meshes by generating multi-scale free-form deformation fields that warp a template through a cardiac cycle (Ma, Meng et al., arXiv:2605.01884). Trained on 1,200 UK Biobank multi-view sequences of 50 frames each, split 600/100/500, it reached a volume Fréchet inception distance of 0.439 against 5.239 for HybridVNet, 5.035 for MeshHeart and 4.431 for 4D CardioSynth, and a conditional root-mean-square deviation of 2.816 ± 1.877 against the best baseline's 4.952 ± 2.792, in 0.440 s and 1.27 GB.

Three ablations carry the methodological content. Sampling the flow time uniformly rather than from a Beta(0.1, 2.0) distribution gave the worst fidelity, vFID 17.01, together with the *best* periodic consistency, 0.017 — because it generated static hearts and so trivially matched the first and last frames. Replacing the learnable embedding with Gaussian noise gave vFID 4.583, since straight trajectories from noise to multi-scale deformation fields are hard to learn in one step. And raising the integration from one step to two or five moved vFID from 0.439 to 0.465 and 0.490: more steps did not help. A periodicity-aware temporal encoding beat one-hot (0.471) and non-periodic Gaussian (0.502) encodings, with the advantage degrading at large kernel width (0.777 at σ = 5) as the sequence over-smoothed.

## Conditioning on covariates

CAN-FLOW addresses what a conditional variational autoencoder does to subgroup variance. In the standard formulation the prior is shared across anatomies and does not vary with the conditioning variables, which supports sampling but constrains how far the latent distributions of distinct metadata groups may diverge. CAN-FLOW instead leaves the autoencoder's latent space unregularized and fits a Glow-style conditional normalizing flow of 15 blocks, with an affine injector and a learnable metadata-dependent Gaussian base density, to the distribution of codes given sex, age and body-mass index. Training used 2,208 UK Biobank participants selected for absence of cardiovascular, respiratory, metabolic, renal, rheumatologic and malignant disease, never-smoking status and body-mass index below 30.

The comparison against conditional autoencoders at two regularization strengths inverts the usual reading of the metrics. The autoencoder baselines achieved *lower* minimum matching distance — closer nearest-neighbour agreement with individual real anatomies — but consistently lower coverage, lower node-wise positional variability, and compressed distributions of the leading shape-momentum principal components, over the 65 coefficients that carry more than 95% of real variance. For a subgroup of 674 males over 58 the baselines produced uniformly lower spatial variability than the real subgroup across the outflow regions, ventricular apex and ventricular surfaces. The authors state the consequence plainly: "a cohort of highly average anatomies may appear realistic while still underrepresenting the anatomical variability required for representative in silico clinical studies."

Steerability on a small cohort behaves similarly. Conditioning the thyroid network on volume, isthmus area and symmetry as fixed latent dimensions gave Pearson correlations between requested and realized attributes of 0.98, 0.88 and 0.32; adding a loss penalizing correlation between fixed and trainable latent dimensions raised the latter two to 0.93 and 0.43. Global size conditions easily, a local feature less so, and a relational feature barely at all. Varying the symmetry setting also moved the isthmus area, which the authors attribute to the midsagittal cross-section widening as the gland tilts — the attributes are not independent in the anatomy, so no latent arrangement can fully disentangle them.

## Conditioning on genotype

Conditioning a generative model of anatomy on genotype is the step that would connect this chapter to the rest of Part LXVII, and no published model does it. The obstacle is effect size rather than architecture. Common variants explain a few per cent of the variance in a shape phenotype, and polygenic scores built from a subcortical shape GWAS accounted for 1.2–5.6% of the variance in the corresponding embedding dimensions (Ch. 531). A model conditioned on such a score would be asked to shift its output by far less than the within-condition spread, and the conditioning fidelity metrics reported above — root-mean-square deviations on chamber volumes, Pearson correlations on thyroid attributes — have no resolution at that scale.

Two partial routes exist. The first conditions on a measured phenotype that is itself heritable, so that the genetic axis enters through its expression rather than directly; the normative-reference use described below is this route in reverse. The second conditions on an ancestry- or locus-aligned direction in shape space, which Ch. 532 shows can be constructed and validated independently of any generative model. The honest statement of the current position is that genotype-to-form generation is an open problem, and Ch. 539 sets out what would have to hold for it to be solvable at all.

## Guidance at inference instead of conditional training

Conditional training fixes the conditioning interface at training time. An alternative measures the desired property of the partially denoised sample and steers the trajectory by the gradient of a penalty, leaving the unconditional model untouched. CardioComposer applies this to multi-class cardiac label maps using voxel-wise geometric moments: zeroth-order mass, first-order centroid, and the trace-normalized second-order covariance that carries aspect ratio and orientation independently of scale (Kadry et al., arXiv:2509.08015). The denoiser output is displaced by σ² times a guidance weight times the gradient of the moment loss with respect to the noised latent, and the targets are visualized as ellipsoids over the substructure.

The comparison against conditionally trained baselines on 596 TotalSegmentator cardiac label maps reveals a structural weakness of the conditional approach. With six substructures constrained, implicit concatenation with classifier-free guidance was competitive — Fréchet morphological distance 31.1 against 35.5 and precision 0.82 against 0.80. With none constrained it collapsed to 1622 and 0.00, against 34.6 and 0.70 for guidance, because independent dropout over six conditioning channels makes the fully unconditional configuration the rarest state the model ever sees. A model trained to accept a conditioning vector degrades when the vector is withheld, which is exactly the regime a virtual cohort needs.

Guidance also disentangles cleanly: orientation-only guidance reduced the orientation error from 0.21 to 0.0064 while leaving extent and stretch fidelity near their unconditional values. It does not extrapolate. Editing a seed anatomy to halve the right-ventricular mass gave size fidelity 19.95 and precision 0.55; doubling it gave 18.55 and 0.16; quadrupling it gave 732.10, morphological distance 1690.0 and precision 0.00. Guidance moves samples within the learned support and fails outside it.

Anatomica extends the framework along two axes (Kadry, Abdelwahed et al., arXiv:2511.20587). Substructures are parsed from cuboidal control domains of varying dimensionality — volumetric, planar along a vessel centreline, linear emanating from a centroid — placed in Cartesian, curvilinear, cylindrical or spherical coordinates, so that attributes are localized rather than defined over a whole label class, which was CardioComposer's stated limitation. And a neural field decoder is queried on a coarse or locally transformed point grid rather than decoding the full volume, giving a tenfold sampling speedup at low resolution with mass fidelity of 16.43 against 11.95 for full convolutional decoding; wall-clock time at the highest decoding resolution was about 50 s per sample on a 40 GB A100.

## Geometric and topological validity

A sample can be geometrically close to the data and still be anatomically impossible. CardioComposer names the failure: diffusion models of anatomy "can generate topologically incorrect substructures-such as disconnected aortas or several left atria, making the resulting simulation physics inaccurate", and the remedy offered there is to filter such samples out at the cost of wasted computation.

Anatomica instead constrains topology during sampling, measuring Betti numbers through persistent homology on super-level sets of the segmentation treated as a cubical complex and penalizing deviation from a target. On four tasks across four organ systems, the precision with which samples carry the correct number of connected components rose from 7.81% to 78.9% for separating the two atria, from 55.5% to 77.3% for keeping the ascending aorta and its branches as one component, from 28.9% to 74.2% for five thoracic vertebrae, and from 0.00% to 60.9% for generating exactly two coronary calcium deposits. Loops improved on three of the four tasks. Voids did not: for the vertebral task the precision on the second Betti number fell from 12.5% to 7.03%, which the paper attributes to single-voxel voids that coarse-resolution measurement does not detect. Computing persistent homology at high resolution is also the binding cost, limiting the decoding resolution available to topological guidance.

The remaining validity question is whether a topologically correct, geometrically plausible sample is dimensionally trustworthy. It is not, beyond the accuracy of the pipeline that produced the training data. CAN-FLOW states that all its generated anatomies "inherit the assumptions of the upstream cardiac magnetic resonance imaging to mesh and diffeomorphic registration pipeline, including potential segmentation, mesh-fitting, and correspondence errors"; the validation machinery of Ch. 529 bounds what a synthetic cohort can be asked to resolve.

## Evaluating a synthetic cohort

Three point-cloud metrics are standard: coverage, the fraction of reference shapes matched as nearest neighbour by at least one generated shape (Achlioptas et al., ICML 2018); minimum matching distance, the mean distance from each reference shape to the nearest generated one; and 1-nearest-neighbour accuracy, a two-sample test statistic whose ideal value is 50% (Lopez-Paz and Oquab, ICLR 2017; Yang et al., 2019). Reporting them against the training-versus-test value rather than against a nominal ideal is what makes them interpretable: MeshLDM's 1-NNA of 63.46% means little until the training-test baseline of 49.48% is given alongside.

The metrics trade off against each other in a way that a single number hides, and the CAN-FLOW comparison shows which way the trade runs for an over-regularized model: better minimum matching distance, worse coverage. The following implementation computes all three, and alongside them the audit of the next section.

```python
import numpy as np

def _chamfer(X, Y):
    d = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
    return d.min(1).mean() + d.min(0).mean()

def chamfer_matrix(A, B):
    """Pairwise Chamfer distance between two stacks of point sets (n, p, 3)."""
    return np.array([[_chamfer(a, b) for b in B] for a in A])

def cohort_metrics(generated, reference):
    """Coverage, minimum matching distance and 1-NN accuracy for a synthetic cohort.

    Coverage is the fraction of reference shapes that are the nearest reference to
    at least one generated shape; MMD averages, over reference shapes, the distance
    to the nearest generated shape; 1-NNA is the leave-one-out accuracy of a
    nearest-neighbour two-sample test and is best at 0.5. Compare each against the
    value obtained between two disjoint real subsets, not against a nominal ideal.
    """
    d_gr = chamfer_matrix(generated, reference)
    coverage = len(np.unique(d_gr.argmin(1))) / len(reference)
    mmd = d_gr.min(0).mean()
    d_gg = chamfer_matrix(generated, generated)
    d_rr = chamfer_matrix(reference, reference)
    np.fill_diagonal(d_gg, np.inf)
    np.fill_diagonal(d_rr, np.inf)
    own_g = np.minimum(d_gg.min(1), d_gr.min(1)) == d_gg.min(1)
    own_r = np.minimum(d_rr.min(1), d_gr.min(0)) == d_rr.min(1)
    nna = (own_g.sum() + own_r.sum()) / (len(generated) + len(reference))
    return {"coverage": coverage, "mmd": mmd, "one_nna": nna}

def memorization_audit(generated, train, holdout):
    """Compare how close generated shapes come to training shapes against a baseline.

    For every training shape the nearest generated shape is a copy candidate. The
    same statistic between training and held-out real shapes sets the scale that
    genuine inter-subject variation produces, so a candidate distribution shifted
    below it is evidence of memorization rather than of a well-fitted model.
    """
    d_syn = chamfer_matrix(train, generated).min(1)
    d_real = chamfer_matrix(train, holdout).min(1)
    thresh = np.quantile(d_real, 0.05)
    return {
        "median_nearest_synthetic": float(np.median(d_syn)),
        "median_nearest_real": float(np.median(d_real)),
        "ratio": float(np.median(d_syn) / np.median(d_real)),
        "fraction_below_real_5th_pct": float((d_syn < thresh).mean()),
    }

rng = np.random.default_rng(0)
base = rng.normal(size=(24, 3))

def cohort(n, scale, jitter):
    return np.stack([base * (1 + scale * rng.normal())
                     + jitter * rng.normal(size=base.shape) for _ in range(n)])

real = cohort(40, 0.25, 0.08)
train, holdout = real[:25], real[25:]
candidates = {"broad": cohort(25, 0.25, 0.08),
              "narrow": cohort(25, 0.05, 0.08),
              "copies": train + 0.002 * rng.normal(size=train.shape)}

for name, gen in candidates.items():
    m = cohort_metrics(gen, holdout)
    a = memorization_audit(gen, train, holdout)
    print(f"{name:7s} coverage {m['coverage']:.2f}  mmd {m['mmd']:.3f} "
          f"1-NNA {m['one_nna']:.2f}  copy-ratio {a['ratio']:.3f} "
          f"below-5th {a['fraction_below_real_5th_pct']:.2f}")
```

The three candidate cohorts separate as expected on spread: the broad cohort reaches coverage 0.67 with minimum matching distance 0.069, the variance-contracted cohort only 0.47 with 0.153, reproducing the pattern that both MeshLDM and the conditional autoencoder baselines show. The third cohort consists of near-copies of the training set, and it scores the *best* coverage, 0.73, and the lowest minimum matching distance, 0.067, of the three. Distributional metrics reward memorization. Only the audit separates it, at a copy ratio of 0.000 against 0.919 and 1.069, with every training subject's nearest synthetic neighbour below the fifth percentile of real inter-subject distance.

## Memorization of training subjects

That a latent diffusion model of medical volumes reproduces training subjects is established empirically, not hypothetically. Dar, Ghanaat and colleagues trained 3D latent diffusion models on 242 photon-counting coronary CT angiography sub-volumes around annotated plaques from 65 patients, and on 904 knee MRI volumes from MRNet, then generated roughly four times the training set size — 1,000 and 3,600 samples — and matched them to training volumes in a contrastively learned 32-dimensional embedding (arXiv:2307.01148). Their definition of a copy includes flipped and rotated versions, which pixel-space correlation misses and which data augmentation makes likely.

Two users annotated the nearest-neighbour candidates by consensus. On the coronary dataset 59% of the training set was memorized; on the larger knee dataset 33% of 150 randomly selected candidates were copies. The paper notes that the 59% figure comes from only 1,000 synthesized samples and that generating more could raise it. Training with augmentation reduced memorization on the coronary data from 59% to 41%, which the authors explain as augmentation reducing the number of times any identical form of a sample is seen, but 41% is not a safe number. The dependence on dataset size matches the computer-vision finding that unconditional models memorize primarily in low-data regimes (Somepalli et al., CVPR 2023), and anatomical cohorts, outside the population biobanks, are low-data regimes.

The consequence for the data-sharing motivation is direct: releasing samples from a model trained on a few hundred subjects is not a privacy-preserving substitute for releasing the subjects. An audit of the kind implemented above, against a held-out baseline rather than an absolute threshold, is the minimum before release, and it must be run on a sample count several times the training set size.

## What the cohorts support

The payoff is counterfactual simulation at the level of a single substructure. Inpainting a patient's right ventricle to double or halve its mass while holding the remaining chambers fixed, then meshing and pressurizing the result, changed mean right-ventricular wall displacement by +12% when enlarged and by −34%, with a 48% reduction in the maximum, when shrunk; the left ventricle was retained throughout, so the comparison isolates the effect of one chamber's size on the biomechanics (Ch. 537).

A second payoff is normative: a model that has learned the distribution of healthy anatomy conditional on sex, age and body size yields a metadata-matched reference against which an individual heart can be scored, generalizing the scalar centiles of Ch. 530 to full shape. CAN-FLOW proposes this and is careful about what it has shown — the model "learns a normative distribution of end-diastolic biventricular anatomy within this source population rather than a universal reference for healthy cardiac anatomy", the study evaluates no diagnostic performance, and validation would require independent diseased cohorts with clinical labels and outcomes.
